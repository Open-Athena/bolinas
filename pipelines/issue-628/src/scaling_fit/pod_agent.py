"""Persistent H100x8 worker-pool pod agent for single-GPU trials on Iris."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

from marin_dna.training.validation import load_decontaminated_validation_dataset
from marin_dna.training.validation_config import ValidationConfig

from scaling_fit.s3_bus import BusClient
from scaling_fit.search_space import (
    PINNED_EVAL_SEED,
    PINNED_NODE_RG_CACHE_DIR,
    PINNED_REPEAT_WEIGHT,
    PINNED_VAL_PREFIX,
    TrialSpec,
)
from scaling_fit.trial_runner import ensure_python_include_path, summarize_metrics_jsonl
from scaling_fit.watchdog import (
    STRAGGLER_MIN_ELAPSED_SECONDS,
    STRAGGLER_MIN_STEPS,
    supervise_trial_process,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("scaling_fit.pod_agent")

DEFAULT_DRAIN_AFTER_SECONDS = 13.5 * 3600.0
DEFAULT_IDLE_EXIT_SECONDS = 600.0
DEFAULT_POLL_INTERVAL = 5.0


class PodAgent:
    """Manages N single-GPU worker slots on one persistent H100x8 Iris pod."""

    def __init__(
        self,
        *,
        pod_id: str,
        bus: BusClient,
        num_slots: int = 8,
        drain_after_seconds: float = DEFAULT_DRAIN_AFTER_SECONDS,
        idle_exit_seconds: float = DEFAULT_IDLE_EXIT_SECONDS,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        straggler_min_elapsed: float = STRAGGLER_MIN_ELAPSED_SECONDS,
        straggler_min_steps: int = STRAGGLER_MIN_STEPS,
        work_root: Path = Path("/tmp/mdna_exp628_slots"),
        pipeline_dir: Path | None = None,
    ) -> None:
        self.pod_id = pod_id
        self.bus = bus
        self.num_slots = int(num_slots)
        self.drain_after_seconds = float(drain_after_seconds)
        self.idle_exit_seconds = float(idle_exit_seconds)
        self.poll_interval = float(poll_interval)
        self.straggler_min_elapsed = float(straggler_min_elapsed)
        self.straggler_min_steps = int(straggler_min_steps)
        self.work_root = work_root
        self.pipeline_dir = (
            pipeline_dir
            if pipeline_dir is not None
            else Path(__file__).resolve().parents[2]
        )
        self.hostname = socket.gethostname()
        self.start_monotonic = time.monotonic()
        self.start_wall = time.time()
        self._stop_event = threading.Event()
        self._fleet_median_lock = threading.Lock()
        self._fleet_median_step_sec: float | None = None
        self._slot_idle_since: dict[int, float] = {}
        self._slot_lock = threading.Lock()
        self._completed_assignments: set[str] = set()

    def uptime_seconds(self) -> float:
        return time.monotonic() - self.start_monotonic

    def is_draining(self) -> bool:
        if self._stop_event.is_set():
            return True
        if self.uptime_seconds() >= self.drain_after_seconds:
            return True
        try:
            if self.bus.has_stop_sentinel(self.pod_id):
                return True
        except OSError as exc:
            log.warning("Failed checking STOP sentinel: %s", exc)
        return False

    def _get_fleet_median(self) -> float | None:
        with self._fleet_median_lock:
            return self._fleet_median_step_sec

    def _refresh_fleet_median_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                data = self.bus.read_fleet_median()
                if data is not None and data.get("median_step_sec") is not None:
                    val = float(data["median_step_sec"])
                    with self._fleet_median_lock:
                        self._fleet_median_step_sec = val if val > 0.0 else None
            except (OSError, ValueError) as exc:
                log.debug("Fleet median poll failed: %s", exc)
            self._stop_event.wait(30.0)

    def _write_slot_heartbeat(
        self,
        *,
        slot: int,
        state: str,
        trial_id: str | None = None,
        step: int = -1,
        rolling_step_sec: float | None = None,
    ) -> None:
        payload = {
            "pod_id": self.pod_id,
            "slot": slot,
            "hostname": self.hostname,
            "state": state,
            "draining": self.is_draining(),
            "uptime_seconds": round(self.uptime_seconds(), 1),
            "trial_id": trial_id,
            "step": step,
            "rolling_step_sec": rolling_step_sec,
            "timestamp": time.time(),
        }
        try:
            self.bus.write_heartbeat(self.pod_id, slot, payload)
        except OSError as exc:
            log.warning("Slot %d heartbeat write failed: %s", slot, exc)

    def _next_unprocessed_assignment(self, slot: int) -> tuple[str, dict[str, Any]] | None:
        try:
            files = self.bus.list_slot_assignments(self.pod_id, slot)
        except OSError as exc:
            log.warning("Slot %d list assignments failed: %s", slot, exc)
            return None
        for rel in files:
            if rel in self._completed_assignments:
                continue
            payload = self.bus.read_json(rel)
            if payload is None:
                continue
            trial_id = str(payload.get("trial_id", Path(rel).stem))
            # Skip if already has a result on the bus (idempotent across restarts).
            if self.bus.read_result(trial_id) is not None:
                self._completed_assignments.add(rel)
                continue
            return rel, payload
        return None

    def _execute_slot_trial(
        self, slot: int, rel_assign: str, assign_payload: dict[str, Any]
    ) -> None:
        spec = TrialSpec.from_dict(assign_payload["trial_spec"])
        trial_id = spec.trial_id
        log.info(
            "Slot %d starting trial %s (stage=%s, lr=%.5g, steps=%d)",
            slot,
            trial_id,
            spec.stage,
            spec.muonh_lr,
            spec.total_steps,
        )

        slot_dir = self.work_root / f"gpu{slot}" / trial_id
        if slot_dir.exists():
            shutil.rmtree(slot_dir, ignore_errors=True)
        slot_dir.mkdir(parents=True, exist_ok=True)

        spec_path = slot_dir / "trial_spec.json"
        spec_path.write_text(json.dumps(spec.to_dict(), indent=2) + "\n", encoding="utf-8")
        metrics_path = slot_dir / "metrics.jsonl"
        metadata_path = slot_dir / "metadata.json"
        run_output_path = slot_dir / "run_output.json"
        stderr_path = slot_dir / "trial.log"

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(slot)
        env["PYTHONUNBUFFERED"] = "1"
        ensure_python_include_path()
        if "C_INCLUDE_PATH" in os.environ:
            env["C_INCLUDE_PATH"] = os.environ["C_INCLUDE_PATH"]

        cmd = [
            sys.executable,
            "-m",
            "scaling_fit.trial_runner",
            "run",
            "--spec-json",
            str(spec_path),
            "--work-dir",
            str(slot_dir),
            "--ep",
            "1",
        ]

        self._write_slot_heartbeat(slot=slot, state="running", trial_id=trial_id, step=0)

        outcome = supervise_trial_process(
            cmd,
            env=env,
            cwd=self.pipeline_dir,
            metrics_path=metrics_path,
            stderr_log_path=stderr_path,
            warmup_steps=spec.warmup_steps,
            trial_id=trial_id,
            bus=self.bus,
            poll_interval=self.poll_interval,
            heartbeat_cb=lambda st, med: self._write_slot_heartbeat(
                slot=slot,
                state="running",
                trial_id=trial_id,
                step=st,
                rolling_step_sec=med,
            ),
            fleet_median_provider=self._get_fleet_median,
            should_abort_cb=self._stop_event.is_set,
            straggler_min_elapsed=self.straggler_min_elapsed,
            straggler_min_steps=self.straggler_min_steps,
        )

        # Upload local telemetry files to S3 bus before publishing final result record.
        metrics_uri = None
        metadata_uri = None
        log_uri = None
        if metrics_path.is_file() and metrics_path.stat().st_size > 0:
            try:
                metrics_uri = self.bus.upload_file(metrics_path, f"runs/{trial_id}/metrics.jsonl")
            except OSError as exc:
                log.warning("Slot %d failed uploading metrics.jsonl for %s: %s", slot, trial_id, exc)
        if metadata_path.is_file():
            try:
                metadata_uri = self.bus.upload_file(
                    metadata_path, f"runs/{trial_id}/metadata.json"
                )
            except OSError as exc:
                log.warning("Slot %d failed uploading metadata.json for %s: %s", slot, trial_id, exc)
        if stderr_path.is_file():
            try:
                log_uri = self.bus.upload_file(stderr_path, f"runs/{trial_id}/trial.log")
            except OSError as exc:
                log.debug("Slot %d failed uploading trial.log for %s: %s", slot, trial_id, exc)

        metrics_summary = summarize_metrics_jsonl(metrics_path)
        run_output: dict[str, Any] = {}
        if run_output_path.is_file():
            try:
                run_output = json.loads(run_output_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("Slot %d failed parsing run_output.json: %s", slot, exc)
                run_output = {}

        val_wsm = metrics_summary.get("val_wsm", {})
        primary_loss = None
        primary_loss_unweighted = None
        if spec.primary_horizon in val_wsm:
            h_dict = val_wsm[spec.primary_horizon]
            primary_loss = h_dict.get("loss")
            primary_loss_unweighted = h_dict.get("loss_unweighted")
        elif spec.lr_schedule_kind == "wsd" and metrics_summary.get("val_live"):
            primary_loss = metrics_summary["val_live"].get("loss")
            primary_loss_unweighted = metrics_summary["val_live"].get("loss_unweighted")

        final_status = outcome.status
        final_reason = outcome.reason
        if final_status == "completed" and (
            primary_loss is None or not isinstance(primary_loss, (int, float))
        ):
            final_status = "failed"
            final_reason = f"missing_primary_val_loss({spec.primary_horizon})"

        result_payload: dict[str, Any] = {
            "trial_id": trial_id,
            "stage": spec.stage,
            "attempt": spec.attempt,
            "wandb_run_id": spec.wandb_run_id,
            "pod_id": self.pod_id,
            "slot": slot,
            "hostname": self.hostname,
            "status": final_status,
            "reason": final_reason,
            "return_code": outcome.return_code,
            "last_step": outcome.last_step,
            "wall_seconds": round(outcome.wall_seconds, 2),
            "rolling_median_duration": outcome.rolling_median_duration,
            "primary_horizon": spec.primary_horizon,
            "primary_loss": primary_loss,
            "primary_loss_unweighted": primary_loss_unweighted,
            "val_wsm": val_wsm,
            "val_live": metrics_summary.get("val_live", {}),
            "tripwire_summary": metrics_summary.get("summary", {}),
            "grouped_mm_calls": run_output.get("grouped_mm_calls"),
            "metrics_uri": metrics_uri,
            "metadata_uri": metadata_uri,
            "log_uri": log_uri,
            "trial_spec": spec.to_dict(),
            "finished_at": time.time(),
        }
        self.bus.write_result(trial_id, result_payload)
        self._completed_assignments.add(rel_assign)
        log.info(
            "Slot %d finished trial %s: status=%s reason=%s primary_loss=%s wall=%.1fs",
            slot,
            trial_id,
            final_status,
            final_reason,
            primary_loss,
            outcome.wall_seconds,
        )
        # Clean local per-trial scratch to keep pod disk bounded across ~10+ trials/slot.
        shutil.rmtree(slot_dir, ignore_errors=True)

    def _slot_loop(self, slot: int) -> None:
        idle_start = time.monotonic()
        with self._slot_lock:
            self._slot_idle_since[slot] = idle_start
        last_hb = 0.0

        while not self._stop_event.is_set():
            draining = self.is_draining()
            now = time.monotonic()
            if draining:
                self._write_slot_heartbeat(slot=slot, state="draining")
                log.info("Slot %d draining cleanly; exiting slot loop", slot)
                return

            assignment = self._next_unprocessed_assignment(slot)
            if assignment is not None:
                rel_assign, payload = assignment
                with self._slot_lock:
                    self._slot_idle_since.pop(slot, None)
                try:
                    self._execute_slot_trial(slot, rel_assign, payload)
                except Exception:
                    log.exception("Slot %d unexpected error executing %s", slot, rel_assign)
                idle_start = time.monotonic()
                with self._slot_lock:
                    self._slot_idle_since[slot] = idle_start
                last_hb = 0.0
                continue

            if (now - last_hb) >= 15.0:
                self._write_slot_heartbeat(slot=slot, state="idle")
                last_hb = now

            # Exit cleanly only if ALL slots have been continuously idle for >= idle_exit_seconds.
            with self._slot_lock:
                all_idle = len(self._slot_idle_since) == self.num_slots and all(
                    (now - ts) >= self.idle_exit_seconds
                    for ts in self._slot_idle_since.values()
                )
            if all_idle:
                log.info(
                    "Pod %s idle across all %d slots for %.0fs; exiting cleanly",
                    self.pod_id,
                    self.num_slots,
                    self.idle_exit_seconds,
                )
                self._write_slot_heartbeat(slot=slot, state="exiting_idle")
                return

            self._stop_event.wait(self.poll_interval)

    def prewarm_shared_caches(self, *, val_prefix: str = PINNED_VAL_PREFIX) -> None:
        """Pre-create node-shared RG cache dir and pre-download ~40MB validation split once."""
        Path(PINNED_NODE_RG_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        if val_prefix.startswith("s3://"):
            log.info("Pre-warming shared validation cache from %s", val_prefix)
            t0 = time.perf_counter()
            val_cfg = ValidationConfig(
                data_prefix=val_prefix,
                eval_seed=PINNED_EVAL_SEED,
                repeat_weight=PINNED_REPEAT_WEIGHT,
                max_windows_per_stratum=1,
            )
            _ = load_decontaminated_validation_dataset(val_cfg)
            log.info("Shared validation cache warmed in %.1fs", time.perf_counter() - t0)

    def run(self, *, prewarm_val: bool = True) -> int:
        """Start all slot threads and block until clean drain, STOP, or idle exit."""
        def _handle_sigterm(signum: int, _frame: Any) -> None:
            log.warning("Pod %s received signal %d; initiating shutdown", self.pod_id, signum)
            self._stop_event.set()

        signal.signal(signal.SIGTERM, _handle_sigterm)
        signal.signal(signal.SIGINT, _handle_sigterm)

        ensure_python_include_path()
        if prewarm_val:
            try:
                self.prewarm_shared_caches()
            except OSError as exc:
                log.warning("Validation cache prewarm warning (non-fatal): %s", exc)

        fm_thread = threading.Thread(
            target=self._refresh_fleet_median_loop, name="fleet-median", daemon=True
        )
        fm_thread.start()

        threads: list[threading.Thread] = []
        for slot in range(self.num_slots):
            t = threading.Thread(
                target=self._slot_loop, args=(slot,), name=f"gpu-slot-{slot}"
            )
            t.start()
            threads.append(t)

        for t in threads:
            t.join()

        self._stop_event.set()
        for slot in range(self.num_slots):
            self._write_slot_heartbeat(slot=slot, state="stopped")
        log.info("Pod %s exited cleanly after %.1fs", self.pod_id, self.uptime_seconds())
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent H100x8 worker-pool pod agent")
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--num-slots", type=int, default=8)
    parser.add_argument("--drain-after-seconds", type=float, default=DEFAULT_DRAIN_AFTER_SECONDS)
    parser.add_argument("--idle-exit-seconds", type=float, default=DEFAULT_IDLE_EXIT_SECONDS)
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL)
    parser.add_argument(
        "--straggler-min-elapsed", type=float, default=STRAGGLER_MIN_ELAPSED_SECONDS
    )
    parser.add_argument("--straggler-min-steps", type=int, default=STRAGGLER_MIN_STEPS)
    parser.add_argument("--no-prewarm-val", action="store_true")
    args = parser.parse_args()

    bus = BusClient(args.bus_root)
    agent = PodAgent(
        pod_id=args.pod_id,
        bus=bus,
        num_slots=args.num_slots,
        drain_after_seconds=args.drain_after_seconds,
        idle_exit_seconds=args.idle_exit_seconds,
        poll_interval=args.poll_interval,
        straggler_min_elapsed=args.straggler_min_elapsed,
        straggler_min_steps=args.straggler_min_steps,
    )
    raise SystemExit(agent.run(prewarm_val=not args.no_prewarm_val))


if __name__ == "__main__":
    main()
