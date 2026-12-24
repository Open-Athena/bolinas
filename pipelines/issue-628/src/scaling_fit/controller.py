"""Durable SQLite + JSONL async BoTorch controller and multi-peer H100x8 pool manager."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sqlite3
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scaling_fit.bo import (
    fit_decoupled_gps,
    propose_kriging_believer_batch,
    sobol_points,
)
from scaling_fit.s3_bus import BusClient, CoreWeaveS3Session, SsoExpiredError
from scaling_fit.search_space import (
    PINNED_SEED,
    TrialSpec,
    build_stage1_trial_spec,
)
from scaling_fit.submit import (
    build_worker_pod_submit_argv,
    compute_lock_sha256,
    compute_staged_source_sha256,
    resolve_git_sha,
    resolve_repo_root,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("scaling_fit.controller")

PEER_PREFERENCE: tuple[str, ...] = ("cw-rno2a", "cw-us-east-02a", "cw-us-west-01a")
POD_FAULT_CORDON_THRESHOLD = 2
HEARTBEAT_STALE_SECONDS = 300.0
POD_LAUNCH_GRACE_SECONDS = 1200.0
SSO_EXPIRED_EXIT_CODE = 42


class TrialLedger:
    """Durable SQLite + append-only JSONL ledger of pods, trials, and BO batches."""

    def __init__(self, db_path: Path, jsonl_path: Path) -> None:
        self.db_path = db_path
        self.jsonl_path = jsonl_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pods (
                pod_id TEXT PRIMARY KEY,
                job_name TEXT NOT NULL,
                peer TEXT NOT NULL,
                num_slots INTEGER NOT NULL,
                status TEXT NOT NULL,
                fault_count INTEGER NOT NULL DEFAULT 0,
                launched_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trials (
                trial_id TEXT PRIMARY KEY,
                stage TEXT NOT NULL,
                source TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                status TEXT NOT NULL,
                pod_id TEXT,
                slot INTEGER,
                unit_coords_json TEXT,
                spec_json TEXT NOT NULL,
                primary_loss REAL,
                primary_loss_unweighted REAL,
                reason TEXT,
                result_json TEXT,
                assigned_at REAL NOT NULL,
                finished_at REAL
            );

            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        rec = {"ts": time.time(), "event": event_type, **payload}
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self._conn.commit()

    def next_seq(self, key: str) -> int:
        cur = int(self.get_meta(key, "0") or "0")
        nxt = cur + 1
        self.set_meta(key, str(nxt))
        return nxt

    def record_pod(
        self,
        *,
        pod_id: str,
        job_name: str,
        peer: str,
        num_slots: int,
        status: str = "launching",
    ) -> None:
        now = time.time()
        self._conn.execute(
            """
            INSERT INTO pods(pod_id, job_name, peer, num_slots, status, fault_count, launched_at, updated_at)
            VALUES(?, ?, ?, ?, ?, 0, ?, ?)
            ON CONFLICT(pod_id) DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at
            """,
            (pod_id, job_name, peer, num_slots, status, now, now),
        )
        self._conn.commit()
        self._log_event(
            "pod_recorded",
            {"pod_id": pod_id, "job_name": job_name, "peer": peer, "status": status},
        )

    def update_pod_status(self, pod_id: str, status: str) -> None:
        self._conn.execute(
            "UPDATE pods SET status = ?, updated_at = ? WHERE pod_id = ?",
            (status, time.time(), pod_id),
        )
        self._conn.commit()
        self._log_event("pod_status", {"pod_id": pod_id, "status": status})

    def increment_pod_fault(self, pod_id: str) -> int:
        self._conn.execute(
            "UPDATE pods SET fault_count = fault_count + 1, updated_at = ? WHERE pod_id = ?",
            (time.time(), pod_id),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT fault_count FROM pods WHERE pod_id = ?", (pod_id,)
        ).fetchone()
        cnt = int(row["fault_count"]) if row is not None else 0
        self._log_event("pod_fault", {"pod_id": pod_id, "fault_count": cnt})
        return cnt

    def list_pods(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM pods ORDER BY launched_at ASC").fetchall()
        return [dict(r) for r in rows]

    def record_trial_assigned(
        self,
        *,
        spec: TrialSpec,
        source: str,
        pod_id: str,
        slot: int,
    ) -> None:
        now = time.time()
        self._conn.execute(
            """
            INSERT INTO trials(
                trial_id, stage, source, attempt, status, pod_id, slot,
                unit_coords_json, spec_json, assigned_at
            ) VALUES(?, ?, ?, ?, 'running', ?, ?, ?, ?, ?)
            """,
            (
                spec.trial_id,
                spec.stage,
                source,
                spec.attempt,
                pod_id,
                slot,
                json.dumps(list(spec.unit_coords)) if spec.unit_coords is not None else None,
                json.dumps(spec.to_dict()),
                now,
            ),
        )
        self._conn.commit()
        self._log_event(
            "trial_assigned",
            {
                "trial_id": spec.trial_id,
                "source": source,
                "pod_id": pod_id,
                "slot": slot,
                "muonh_lr": spec.muonh_lr,
            },
        )

    def record_trial_finished(
        self,
        *,
        trial_id: str,
        status: str,
        primary_loss: float | None,
        primary_loss_unweighted: float | None,
        reason: str,
        result_payload: dict[str, Any],
    ) -> None:
        now = time.time()
        self._conn.execute(
            """
            UPDATE trials
            SET status = ?, primary_loss = ?, primary_loss_unweighted = ?,
                reason = ?, result_json = ?, finished_at = ?
            WHERE trial_id = ?
            """,
            (
                status,
                primary_loss,
                primary_loss_unweighted,
                reason,
                json.dumps(result_payload),
                now,
                trial_id,
            ),
        )
        self._conn.commit()
        self._log_event(
            "trial_finished",
            {
                "trial_id": trial_id,
                "status": status,
                "primary_loss": primary_loss,
                "reason": reason,
            },
        )

    def list_trials(self, *, status: str | None = None) -> list[dict[str, Any]]:
        if status is None:
            rows = self._conn.execute("SELECT * FROM trials ORDER BY assigned_at ASC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM trials WHERE status = ? ORDER BY assigned_at ASC", (status,)
            ).fetchall()
        return [dict(r) for r in rows]

    def count_bo_observed(self) -> tuple[int, int]:
        """Return (valid_completed_count, diverged_count) for GP observations."""
        rows = self._conn.execute(
            "SELECT status, COUNT(*) as c FROM trials WHERE status IN ('completed', 'diverged') GROUP BY status"
        ).fetchall()
        counts = {str(r["status"]): int(r["c"]) for r in rows}
        return counts.get("completed", 0), counts.get("diverged", 0)


def query_peer_free_h100s(
    iris_bin: str = "iris", *, include_scavenger: bool = True
) -> dict[str, int]:
    """Query live available (+ optional scavenger) H100 counts per Iris peer."""
    proc = subprocess.run(
        [iris_bin, "--cluster=marin", "rpc", "controller", "list-peers"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"list-peers failed (rc={proc.returncode}): {proc.stderr.strip()}")
    idx = proc.stdout.find("{")
    if idx < 0:
        raise RuntimeError("list-peers output did not contain JSON")
    data = json.loads(proc.stdout[idx:])
    out: dict[str, int] = {}
    for p in data.get("peers", []):
        if not p.get("reachable", False):
            continue
        pid = str(p.get("peer_id", ""))
        free_h100 = 0
        for b in p.get("backends", []):
            av = b.get("availability", {})
            amounts = av.get("amounts", {})
            if "h100" in amounts:
                free_h100 += int(amounts["h100"])
            if include_scavenger:
                for band in av.get("held_by_band", []):
                    if band.get("band") == "PRIORITY_BAND_SCAVENGER":
                        free_h100 += int(band.get("amounts", {}).get("h100", 0))
        out[pid] = free_h100
    return out


def choose_peer_for_pod(
    free_by_peer: dict[str, int],
    *,
    num_slots: int = 8,
    peer_preference: tuple[str, ...] = PEER_PREFERENCE,
) -> str:
    """Choose best H100 peer: first preferred peer with >= num_slots free, else max free/preferred."""
    for peer in peer_preference:
        if free_by_peer.get(peer, 0) >= num_slots:
            return peer
    ranked = sorted(
        peer_preference,
        key=lambda p: (-free_by_peer.get(p, 0), peer_preference.index(p)),
    )
    return ranked[0]


@dataclass
class Stage1ControllerConfig:
    """Configuration for the durable Stage 1 async BoTorch controller."""

    bus_root: str
    ledger_db: Path
    ledger_jsonl: Path
    target_trials: int = 512
    min_trials_floor: int = 384
    target_pods: int = 16
    slots_per_pod: int = 8
    priority: str = "batch"
    grad_accum_steps: int = 4
    seed: int = PINNED_SEED
    coalesce_min_seconds: float = 60.0
    coalesce_max_seconds: float = 180.0
    max_refill_batch: int = 16
    poll_interval: float = 15.0
    pod_timeout_seconds: int = 57600
    pod_drain_after_seconds: int = 48600
    pod_idle_exit_seconds: int = 600
    total_steps_override: int | None = None
    max_val_windows_per_stratum: int | None = None
    iris_bin: str = "iris"
    manage_pods: bool = True
    peer_override: str | None = None
    stage_label: str = "s1"


class Stage1Controller:
    """Elastic multi-peer async BoTorch controller backed by SQLite + single-writer S3 bus."""

    def __init__(
        self,
        cfg: Stage1ControllerConfig,
        *,
        bus: BusClient,
        ledger: TrialLedger,
    ) -> None:
        self.cfg = cfg
        self.bus = bus
        self.ledger = ledger
        self._sobol_cache = sobol_points(max(256, cfg.target_trials), seed=cfg.seed)
        self._coalesce_started_at: float | None = None
        self._requeue_queue: list[dict[str, Any]] = []
        self._repo_root = resolve_repo_root()
        self._git_sha = resolve_git_sha(self._repo_root)
        self._lock_sha = compute_lock_sha256(
            self._repo_root / "pipelines" / "issue-628" / "uv.lock"
        )
        self._source_sha = compute_staged_source_sha256(self._repo_root)

    def _sobol_warmup_target(self, active_slots: int) -> int:
        # Elastic Sobol warmup: min(128, max(64, active_slots)) clamped to target_trials.
        stored = self.ledger.get_meta("sobol_warmup_target")
        if stored is not None:
            return int(stored)
        target = min(128, max(64, active_slots), self.cfg.target_trials)
        if active_slots >= 8 or target == self.cfg.target_trials:
            self.ledger.set_meta("sobol_warmup_target", str(target))
        return target

    def _collect_results_and_update_faults(self) -> int:
        """Ingest newly arrived bus/results/*.json files into SQLite ledger."""
        running_trials = {t["trial_id"]: t for t in self.ledger.list_trials(status="running")}
        newly_finished = 0
        for tid, row in running_trials.items():
            res = self.bus.read_result(tid)
            if res is None:
                continue
            status = str(res.get("status", "failed"))
            reason = str(res.get("reason", ""))
            p_loss = res.get("primary_loss")
            p_loss_f = float(p_loss) if isinstance(p_loss, (int, float)) and math.isfinite(p_loss) else None
            p_unw = res.get("primary_loss_unweighted")
            p_unw_f = float(p_unw) if isinstance(p_unw, (int, float)) and math.isfinite(p_unw) else None
            self.ledger.record_trial_finished(
                trial_id=tid,
                status=status,
                primary_loss=p_loss_f,
                primary_loss_unweighted=p_unw_f,
                reason=reason,
                result_payload=res,
            )
            newly_finished += 1

            pod_id = str(row["pod_id"] or "")
            if status in ("requeued", "failed", "preempted"):
                # Re-queue exact same unit coords on another healthy slot (excluded from GP).
                if row["unit_coords_json"]:
                    self._requeue_queue.append(
                        {
                            "unit_coords": json.loads(row["unit_coords_json"]),
                            "source": str(row["source"]),
                            "prev_trial_id": tid,
                            "attempt": int(row["attempt"]) + 1,
                        }
                    )
                if status in ("requeued", "failed") and pod_id:
                    faults = self.ledger.increment_pod_fault(pod_id)
                    if faults >= POD_FAULT_CORDON_THRESHOLD:
                        log.warning(
                            "Cordoning pod %s after %d hardware/straggler faults",
                            pod_id,
                            faults,
                        )
                        self.ledger.update_pod_status(pod_id, "cordoned")
                        self.bus.write_stop_sentinel(pod_id)

        return newly_finished

    def _discover_slot_states(self) -> tuple[list[tuple[str, int]], int, list[float]]:
        """Read bus heartbeats and return (idle_slots, active_total_slots, step_durations)."""
        now = time.time()
        pods = {p["pod_id"]: p for p in self.ledger.list_pods()}
        running_by_slot: set[tuple[str, int]] = set()
        for t in self.ledger.list_trials(status="running"):
            if t["pod_id"] is not None and t["slot"] is not None:
                running_by_slot.add((str(t["pod_id"]), int(t["slot"])))

        hbs = self.bus.list_heartbeats()
        hb_by_pod_slot: dict[tuple[str, int], dict[str, Any]] = {}
        latest_hb_by_pod: dict[str, float] = {}
        step_durations: list[float] = []

        for hb in hbs:
            pid = str(hb.get("pod_id", ""))
            slot = int(hb.get("slot", -1))
            ts = float(hb.get("timestamp", 0.0))
            if pid and slot >= 0:
                hb_by_pod_slot[(pid, slot)] = hb
                latest_hb_by_pod[pid] = max(latest_hb_by_pod.get(pid, 0.0), ts)
                dur = hb.get("rolling_step_sec")
                if (
                    hb.get("state") == "running"
                    and isinstance(dur, (int, float))
                    and math.isfinite(dur)
                    and dur > 0.0
                    and (now - ts) < HEARTBEAT_STALE_SECONDS
                ):
                    step_durations.append(float(dur))

        # Reconcile pod health: mark stale/stopped/draining pods accurately.
        for pid, pod in pods.items():
            if pod["status"] in ("cordoned", "stopped", "draining"):
                continue
            last_ts = latest_hb_by_pod.get(pid, 0.0)
            if last_ts == 0.0:
                if (now - float(pod["launched_at"])) > POD_LAUNCH_GRACE_SECONDS:
                    log.warning("Pod %s never reported heartbeat; marking dead", pid)
                    self.ledger.update_pod_status(pid, "stopped")
                continue
            if (now - last_ts) > HEARTBEAT_STALE_SECONDS:
                log.warning("Pod %s heartbeat stale (%.0fs); marking stopped", pid, now - last_ts)
                self.ledger.update_pod_status(pid, "stopped")
                # Requeue any trials still marked running on this dead pod.
                for t in self.ledger.list_trials(status="running"):
                    if t["pod_id"] == pid:
                        self.ledger.record_trial_finished(
                            trial_id=t["trial_id"],
                            status="preempted",
                            primary_loss=None,
                            primary_loss_unweighted=None,
                            reason="pod_heartbeat_lost",
                            result_payload={"trial_id": t["trial_id"], "status": "preempted"},
                        )
                        if t["unit_coords_json"]:
                            self._requeue_queue.append(
                                {
                                    "unit_coords": json.loads(t["unit_coords_json"]),
                                    "source": str(t["source"]),
                                    "prev_trial_id": t["trial_id"],
                                    "attempt": int(t["attempt"]) + 1,
                                }
                            )
                continue

            # Check if pod transitioned to draining or stopped.
            slot_states = [
                hb_by_pod_slot[(pid, s)].get("state")
                for s in range(int(pod["num_slots"]))
                if (pid, s) in hb_by_pod_slot
            ]
            if slot_states and all(st in ("stopped", "exiting_idle") for st in slot_states):
                self.ledger.update_pod_status(pid, "stopped")
            elif any(
                hb_by_pod_slot.get((pid, s), {}).get("draining", False)
                for s in range(int(pod["num_slots"]))
            ):
                self.ledger.update_pod_status(pid, "draining")
            elif pod["status"] == "launching":
                self.ledger.update_pod_status(pid, "active")

        # Refresh pods after reconciliation.
        pods = {p["pod_id"]: p for p in self.ledger.list_pods()}
        idle_slots: list[tuple[str, int]] = []
        active_slots = 0
        for (pid, slot), hb in sorted(hb_by_pod_slot.items()):
            pod_rec = pods.get(pid)
            if pod_rec is not None and pod_rec["status"] in ("cordoned", "stopped", "draining"):
                continue
            ts = float(hb.get("timestamp", 0.0))
            if (now - ts) > HEARTBEAT_STALE_SECONDS:
                continue
            if hb.get("draining", False):
                continue
            st = str(hb.get("state", ""))
            if st in ("idle", "running"):
                active_slots += 1
            if st == "idle" and (pid, slot) not in running_by_slot:
                idle_slots.append((pid, slot))

        return idle_slots, active_slots, step_durations

    def _publish_fleet_median(self, step_durations: list[float]) -> None:
        if len(step_durations) < 3:
            return
        med = float(statistics.median(step_durations))
        self.bus.write_fleet_median(
            {
                "median_step_sec": med,
                "num_samples": len(step_durations),
                "updated_at": time.time(),
            }
        )

    def _ensure_pod_pool(self, remaining_trials: int) -> None:
        if not self.cfg.manage_pods or remaining_trials <= 0:
            return
        pods = self.ledger.list_pods()
        healthy_pods = [p for p in pods if p["status"] in ("launching", "active")]
        needed_pods = min(
            self.cfg.target_pods,
            max(1, math.ceil(remaining_trials / float(self.cfg.slots_per_pod))),
        )
        deficit = needed_pods - len(healthy_pods)
        if deficit <= 0:
            return

        pref: tuple[str, ...]
        if self.cfg.peer_override:
            free_map = {self.cfg.peer_override: 999}
            pref = (self.cfg.peer_override,)
        else:
            free_map = query_peer_free_h100s(self.cfg.iris_bin)
            pref = PEER_PREFERENCE

        for _ in range(deficit):
            peer = choose_peer_for_pod(
                free_map, num_slots=self.cfg.slots_per_pod, peer_preference=pref
            )
            seq = self.ledger.next_seq("pod_seq")
            pod_id = f"{self.cfg.stage_label}-pod{seq:03d}"
            job_name = f"mdna-exp628-{pod_id}"
            argv = build_worker_pod_submit_argv(
                job_name=job_name,
                pod_id=pod_id,
                bus_root=self.cfg.bus_root,
                target_cluster=peer,
                priority=self.cfg.priority,
                num_slots=self.cfg.slots_per_pod,
                timeout_seconds=self.cfg.pod_timeout_seconds,
                drain_after_seconds=self.cfg.pod_drain_after_seconds,
                idle_exit_seconds=self.cfg.pod_idle_exit_seconds,
                git_sha=self._git_sha,
                lock_sha=self._lock_sha,
                source_sha=self._source_sha,
                iris_bin=self.cfg.iris_bin,
                no_wait=True,
            )
            proc = subprocess.run(
                argv,
                cwd=self._repo_root,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0:
                log.error(
                    "Failed launching pod %s on %s (rc=%d): %s",
                    pod_id,
                    peer,
                    proc.returncode,
                    proc.stderr.strip(),
                )
                break
            self.ledger.record_pod(
                pod_id=pod_id,
                job_name=job_name,
                peer=peer,
                num_slots=self.cfg.slots_per_pod,
                status="launching",
            )
            if peer in free_map:
                free_map[peer] = max(0, free_map[peer] - self.cfg.slots_per_pod)
            log.info("Submitted H100x%d pod %s on %s", self.cfg.slots_per_pod, pod_id, peer)

    def _propose_new_points(
        self, count: int, *, active_slots: int
    ) -> list[tuple[np.ndarray, str]]:
        """Propose `count` new Stage 1 points using Sobol warmup then decoupled BoTorch KB."""
        out: list[tuple[np.ndarray, str]] = []
        warmup_target = self._sobol_warmup_target(active_slots)
        sobol_used = int(self.ledger.get_meta("sobol_used", "0") or "0")

        # 1. Fill Sobol warmup first.
        while len(out) < count and sobol_used < warmup_target:
            out.append((self._sobol_cache[sobol_used], "sobol"))
            sobol_used += 1
        self.ledger.set_meta("sobol_used", str(sobol_used))
        if len(out) >= count:
            return out

        rem = count - len(out)
        # 2. Gather all observed (completed + diverged) trials and pending running trials.
        all_trials = self.ledger.list_trials()
        X_obs: list[list[float]] = []
        Y_raw: list[float] = []
        is_fail: list[bool] = []
        X_pend: list[list[float]] = []

        for t in all_trials:
            if not t["unit_coords_json"]:
                continue
            coords = json.loads(t["unit_coords_json"])
            st = str(t["status"])
            if st == "completed" and t["primary_loss"] is not None:
                X_obs.append(coords)
                Y_raw.append(float(t["primary_loss"]))
                is_fail.append(False)
            elif st == "diverged":
                X_obs.append(coords)
                Y_raw.append(float("nan"))
                is_fail.append(True)
            elif st == "running":
                X_pend.append(coords)

        valid_count = sum(1 for f in is_fail if not f)
        if valid_count < 16:
            # Not enough valid observations yet; draw extra scrambled Sobol points.
            for _ in range(rem):
                idx = sobol_used % len(self._sobol_cache)
                out.append((self._sobol_cache[idx], "sobol_fallback"))
                sobol_used += 1
            self.ledger.set_meta("sobol_used", str(sobol_used))
            return out

        # Add already chosen Sobol points in this batch to pending set.
        for u_pt, _ in out:
            X_pend.append(u_pt.tolist())

        t0 = time.perf_counter()
        fit = fit_decoupled_gps(
            np.asarray(X_obs, dtype=np.float64),
            np.asarray(Y_raw, dtype=np.float64),
            np.asarray(is_fail, dtype=bool),
        )
        bo_batch_seq = self.ledger.next_seq("bo_batch_seq")
        cands, warn_cnt = propose_kriging_believer_batch(
            fit,
            np.asarray(X_pend, dtype=np.float64) if X_pend else np.empty((0, 7)),
            rem,
            seed=self.cfg.seed + 37 * bo_batch_seq,
        )
        elapsed = time.perf_counter() - t0
        log.info(
            "BoTorch KB batch #%d: proposed %d points from %d valid / %d diverged / %d pending in %.2fs (warnings=%d, best=%.5f)",
            bo_batch_seq,
            len(cands),
            valid_count,
            sum(is_fail),
            len(X_pend),
            elapsed,
            fit.warnings_count + warn_cnt,
            fit.best_valid_loss,
        )
        for pt in cands:
            out.append((pt, f"botorch_kb_b{bo_batch_seq:03d}"))
        return out

    def _assign_to_slot(
        self,
        *,
        pod_id: str,
        slot: int,
        unit_coords: np.ndarray | list[float],
        source: str,
        attempt: int = 1,
    ) -> TrialSpec:
        seq = self.ledger.next_seq("trial_seq")
        trial_id = f"{self.cfg.stage_label}-t{seq:04d}"
        spec = build_stage1_trial_spec(
            trial_id=trial_id,
            unit_coords=unit_coords,
            attempt=attempt,
            grad_accum_steps=self.cfg.grad_accum_steps,
            total_steps_override=self.cfg.total_steps_override,
            max_val_windows_per_stratum=self.cfg.max_val_windows_per_stratum,
            stage=self.cfg.stage_label,
            tags={"source": source, "pod_id": pod_id, "slot": slot},
        )
        self.bus.write_assignment(
            pod_id,
            slot,
            trial_id,
            {"trial_id": trial_id, "assigned_at": time.time(), "trial_spec": spec.to_dict()},
        )
        self.ledger.record_trial_assigned(
            spec=spec, source=source, pod_id=pod_id, slot=slot
        )
        return spec

    def step_once(self) -> dict[str, Any]:
        """Run one controller tick (results ingest, pod pool check, coalesced dispatch)."""
        self._collect_results_and_update_faults()
        idle_slots, active_slots, step_durations = self._discover_slot_states()
        self._publish_fleet_median(step_durations)

        n_valid, n_div = self.ledger.count_bo_observed()
        n_obs = n_valid + n_div
        running = self.ledger.list_trials(status="running")
        n_running = len(running)
        remaining_budget = max(0, self.cfg.target_trials - n_obs - n_running)

        if n_obs >= self.cfg.target_trials:
            if n_running == 0:
                log.info(
                    "Stage 1 trial budget reached (%d valid + %d diverged = %d); issuing GLOBAL_STOP",
                    n_valid,
                    n_div,
                    n_obs,
                )
                self.bus.write_stop_sentinel(None)
                return {
                    "done": True,
                    "valid": n_valid,
                    "diverged": n_div,
                    "running": 0,
                    "active_slots": active_slots,
                }
            return {
                "done": False,
                "valid": n_valid,
                "diverged": n_div,
                "running": n_running,
                "active_slots": active_slots,
            }

        self._ensure_pod_pool(remaining_budget + len(self._requeue_queue))

        # Dispatch immediately during Sobol warmup or when requeuing; coalesce BO refills 60-180s.
        warmup_target = self._sobol_warmup_target(active_slots)
        sobol_used = int(self.ledger.get_meta("sobol_used", "0") or "0")
        in_warmup = sobol_used < warmup_target

        # Always dispatch requeued trials immediately without waiting for BO coalescing.
        while idle_slots and self._requeue_queue:
            pod_id, slot = idle_slots.pop(0)
            req = self._requeue_queue.pop(0)
            self._assign_to_slot(
                pod_id=pod_id,
                slot=slot,
                unit_coords=req["unit_coords"],
                source=f"{req['source']}_requeue",
                attempt=int(req["attempt"]),
            )
            n_running += 1

        remaining_budget = max(0, self.cfg.target_trials - n_obs - n_running)
        if not idle_slots or remaining_budget <= 0:
            self._coalesce_started_at = None
            return {
                "done": False,
                "valid": n_valid,
                "diverged": n_div,
                "running": n_running,
                "active_slots": active_slots,
            }

        now_m = time.monotonic()
        should_dispatch = False
        if in_warmup:
            should_dispatch = True
        else:
            if self._coalesce_started_at is None:
                self._coalesce_started_at = now_m
            waited = now_m - self._coalesce_started_at
            k_ready = min(len(idle_slots), remaining_budget, self.cfg.max_refill_batch)
            if (
                k_ready >= self.cfg.max_refill_batch
                or waited >= self.cfg.coalesce_max_seconds
                or (waited >= self.cfg.coalesce_min_seconds and k_ready >= 1)
                or remaining_budget <= k_ready
            ):
                should_dispatch = True

        if should_dispatch:
            k = min(
                len(idle_slots),
                remaining_budget,
                len(idle_slots) if in_warmup else self.cfg.max_refill_batch,
            )
            proposals = self._propose_new_points(k, active_slots=active_slots)
            for (u_pt, src), (pod_id, slot) in zip(proposals, idle_slots[:k], strict=True):
                self._assign_to_slot(
                    pod_id=pod_id, slot=slot, unit_coords=u_pt, source=src
                )
                n_running += 1
            self._coalesce_started_at = None

        return {
            "done": False,
            "valid": n_valid,
            "diverged": n_div,
            "running": n_running,
            "active_slots": active_slots,
        }

    def run_until_done(self) -> int:
        log.info(
            "Starting Stage 1 controller: target=%d trials, pods=%dx%d, bus=%s",
            self.cfg.target_trials,
            self.cfg.target_pods,
            self.cfg.slots_per_pod,
            self.cfg.bus_root,
        )
        while True:
            try:
                status = self.step_once()
                log.info(
                    "Tick: valid=%d diverged=%d running=%d active_slots=%d",
                    status["valid"],
                    status["diverged"],
                    status["running"],
                    status["active_slots"],
                )
                if status["done"]:
                    return 0
            except SsoExpiredError as exc:
                log.error(
                    "SSO expired (%s). Leaving running GPU pods untouched and exiting rc=%d.",
                    exc,
                    SSO_EXPIRED_EXIT_CODE,
                )
                return SSO_EXPIRED_EXIT_CODE
            except Exception:
                log.exception("Transient controller tick error (continuing)")
            time.sleep(self.cfg.poll_interval)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 async BoTorch controller")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--ledger-db", required=True, type=Path)
    parser.add_argument("--ledger-jsonl", required=True, type=Path)
    parser.add_argument("--target-trials", type=int, default=512)
    parser.add_argument("--target-pods", type=int, default=16)
    parser.add_argument("--slots-per-pod", type=int, default=8)
    parser.add_argument("--priority", default="batch")
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--coalesce-min", type=float, default=60.0)
    parser.add_argument("--coalesce-max", type=float, default=180.0)
    parser.add_argument("--poll-interval", type=float, default=15.0)
    parser.add_argument("--pod-timeout", type=int, default=57600)
    parser.add_argument("--pod-drain-after", type=int, default=48600)
    parser.add_argument("--pod-idle-exit", type=int, default=600)
    parser.add_argument("--total-steps-override", type=int, default=None)
    parser.add_argument("--max-val-windows-per-stratum", type=int, default=None)
    parser.add_argument("--iris-bin", default="iris")
    parser.add_argument("--no-manage-pods", action="store_true")
    parser.add_argument("--peer-override", default=None)
    parser.add_argument("--stage-label", default="s1")
    args = parser.parse_args()

    s3_session = (
        CoreWeaveS3Session(iris_bin=args.iris_bin)
        if args.bus_root.startswith("s3://")
        else None
    )
    bus = BusClient(args.bus_root, s3_session=s3_session)
    ledger = TrialLedger(args.ledger_db, args.ledger_jsonl)
    cfg = Stage1ControllerConfig(
        bus_root=args.bus_root,
        ledger_db=args.ledger_db,
        ledger_jsonl=args.ledger_jsonl,
        target_trials=args.target_trials,
        target_pods=args.target_pods,
        slots_per_pod=args.slots_per_pod,
        priority=args.priority,
        grad_accum_steps=args.grad_accum_steps,
        coalesce_min_seconds=args.coalesce_min,
        coalesce_max_seconds=args.coalesce_max,
        poll_interval=args.poll_interval,
        pod_timeout_seconds=args.pod_timeout,
        pod_drain_after_seconds=args.pod_drain_after,
        pod_idle_exit_seconds=args.pod_idle_exit,
        total_steps_override=args.total_steps_override,
        max_val_windows_per_stratum=args.max_val_windows_per_stratum,
        iris_bin=args.iris_bin,
        manage_pods=not args.no_manage_pods,
        peer_override=args.peer_override,
        stage_label=args.stage_label,
    )
    ctrl = Stage1Controller(cfg, bus=bus, ledger=ledger)
    try:
        rc = ctrl.run_until_done()
    finally:
        ledger.close()
        if s3_session is not None:
            s3_session.close()
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
