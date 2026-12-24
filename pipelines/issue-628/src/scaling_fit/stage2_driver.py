"""Stage 2 (GBS, LR) 27-run grid driver and result collector for Issue #628."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

from scaling_fit.analysis import (
    STAGE2_GBS_GRID,
    fit_local_log_lr_quadratic,
    fit_stage2_candidate_rules,
)
from scaling_fit.controller import (
    HEARTBEAT_STALE_SECONDS,
    PEER_PREFERENCE,
    POD_FAULT_CORDON_THRESHOLD,
    POD_LAUNCH_GRACE_SECONDS,
    SSO_EXPIRED_EXIT_CODE,
    TrialLedger,
    choose_peer_for_pod,
    query_peer_free_h100s,
)
from scaling_fit.s3_bus import BusClient, CoreWeaveS3Session, SsoExpiredError
from scaling_fit.search_space import (
    PINNED_S3_SCRATCH_ROOT,
    PINNED_SEQ_LEN,
    STAGE2_HORIZONS_TOKENS,
    Stage1Hyperparams,
    TrialSpec,
    build_stage2_trial_spec,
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
log = logging.getLogger("scaling_fit.stage2_driver")


def build_stage2_specs_from_stage1(
    stage1_analysis: dict[str, Any],
    *,
    ckpt_root_prefix: str = f"{PINNED_S3_SCRATCH_ROOT}/stage2-v1/ckpt",
) -> list[TrialSpec]:
    """Build all 27 Stage 2 (3 GBS x 9 LR) TrialSpecs from Stage 1 analysis receipt."""
    opt_params_raw = stage1_analysis["optimum"]["gp_optimum_params"]
    calibrated = Stage1Hyperparams(
        muonh_lr=float(opt_params_raw["muonh_lr"]),
        adam_to_muon_ratio=float(opt_params_raw["adam_to_muon_ratio"]),
        beta1=float(opt_params_raw["beta1"]),
        beta2=float(opt_params_raw["beta2"]),
        epsilon=float(opt_params_raw["epsilon"]),
        muon_momentum=float(opt_params_raw["muon_momentum"]),
        init_scale_mult=float(opt_params_raw["init_scale_mult"]),
    )
    plan = stage1_analysis["stage2_plan"]
    hold_eps = bool(plan["hold_epsilon_constant"])
    const_eps = float(plan.get("epsilon_value", 1e-8))
    lr_grids = plan["lr_grids_by_gbs"]

    specs: list[TrialSpec] = []
    for gbs in STAGE2_GBS_GRID:
        # Keep micro_batch_size <= 16 on 1x H100 for safe HBM headroom (~29 GB peak).
        ga = max(1, gbs // 16)
        lrs = [float(x) for x in lr_grids[str(gbs)]]
        for idx, lr in enumerate(lrs):
            tid = f"s2-g{gbs}-lr{idx:02d}"
            specs.append(
                build_stage2_trial_spec(
                    trial_id=tid,
                    global_batch_size=gbs,
                    muonh_lr=lr,
                    calibrated=calibrated,
                    hold_epsilon_constant=hold_eps,
                    constant_epsilon=const_eps,
                    grad_accum_steps=ga,
                    temporary_ckpt_root=f"{ckpt_root_prefix.rstrip('/')}/{tid}",
                    temporary_every=2000,
                    tags={"gbs": gbs, "lr_idx": idx},
                )
            )
    return specs


def analyze_stage2_ledger(
    *,
    stage1_analysis: dict[str, Any],
    stage2_ledger_db: Path,
    bus: BusClient | None = None,
) -> dict[str, Any]:
    """Fit local log(lr) quadratics per (GBS, horizon) and all 4 candidate LR rules.

    Merges `val_wsm` across resumed attempts AND mirrored `bus/milestones/<trial_id>/*.json`
    so preempted+resumed runs never lose earlier WSM horizons.
    """
    conn = sqlite3.connect(str(stage2_ledger_db))
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM trials ORDER BY assigned_at ASC")]
    finally:
        conn.close()

    # Merge val_wsm horizons across all attempts for the same logical (gbs, lr_idx) cell.
    merged_val_wsm_by_cell: dict[tuple[int, int], dict[str, Any]] = {}
    latest_by_cell: dict[tuple[int, int], dict[str, Any]] = {}
    all_runs_summary: list[dict[str, Any]] = []
    for r in rows:
        res = json.loads(r["result_json"]) if r.get("result_json") else {}
        spec = json.loads(r["spec_json"])
        tags = spec.get("tags") or {}
        gbs = int(tags.get("gbs", spec["global_batch_size"]))
        lr_idx = int(tags.get("lr_idx", -1))
        tid = str(r["trial_id"])

        val_wsm: dict[str, Any] = dict(res.get("val_wsm") or {})
        if bus is not None:
            for m_rel in bus.list_files(f"milestones/{tid}", suffix=".json"):
                m_data = bus.read_json(m_rel)
                if m_data is not None:
                    h_key = str(m_data.get("horizon", Path(m_rel).stem))
                    val_wsm.setdefault(h_key, m_data)

        if lr_idx >= 0:
            cell_ms = merged_val_wsm_by_cell.setdefault((gbs, lr_idx), {})
            cell_ms.update(val_wsm)

        entry = {
            "trial_id": tid,
            "attempt": int(r["attempt"]),
            "status": str(r["status"]),
            "reason": str(r["reason"] or ""),
            "gbs": gbs,
            "tpb": int(spec["global_batch_size"] * spec["seq_len"]),
            "lr_idx": lr_idx,
            "muonh_lr": float(spec["muonh_lr"]),
            "beta2": float(spec["beta2"]),
            "epsilon": float(spec["epsilon"]),
            "val_wsm": val_wsm,
            "tripwire_summary": res.get("tripwire_summary", {}),
            "wall_seconds": res.get("wall_seconds"),
            "wandb_run_id": res.get("wandb_run_id"),
        }
        all_runs_summary.append(entry)
        if entry["status"] == "completed" and lr_idx >= 0:
            merged_entry = dict(entry)
            merged_entry["val_wsm"] = dict(merged_val_wsm_by_cell[(gbs, lr_idx)])
            latest_by_cell[(gbs, lr_idx)] = merged_entry

    bowls_by_gbs_horizon: dict[str, Any] = {}
    stage2_optima: list[dict[str, Any]] = []
    horizon_tokens_map = dict(STAGE2_HORIZONS_TOKENS)

    for gbs in STAGE2_GBS_GRID:
        tpb = gbs * PINNED_SEQ_LEN
        gbs_runs = sorted(
            [v for (g, _), v in latest_by_cell.items() if g == gbs],
            key=lambda x: x["muonh_lr"],
        )
        for h_name, h_tokens in STAGE2_HORIZONS_TOKENS:
            lrs: list[float] = []
            losses: list[float] = []
            losses_unw: list[float] = []
            for run in gbs_runs:
                h_data = run["val_wsm"].get(h_name)
                if isinstance(h_data, dict) and isinstance(h_data.get("loss"), (int, float)):
                    val = float(h_data["loss"])
                    if math.isfinite(val):
                        lrs.append(float(run["muonh_lr"]))
                        losses.append(val)
                        unw = h_data.get("loss_unweighted")
                        losses_unw.append(float(unw) if isinstance(unw, (int, float)) else float("nan"))

            cell_key = f"g{gbs}_{h_name}"
            if len(lrs) < 3:
                bowls_by_gbs_horizon[cell_key] = {
                    "gbs": gbs,
                    "tpb": tpb,
                    "horizon": h_name,
                    "tokens": h_tokens,
                    "error": f"insufficient_points({len(lrs)})",
                }
                continue

            bowl = fit_local_log_lr_quadratic(lrs, losses)
            bowl_unw = (
                fit_local_log_lr_quadratic(lrs, losses_unw)
                if sum(math.isfinite(x) for x in losses_unw) >= 3
                else None
            )
            bowls_by_gbs_horizon[cell_key] = {
                "gbs": gbs,
                "tpb": tpb,
                "horizon": h_name,
                "tokens": horizon_tokens_map[h_name],
                "lrs": lrs,
                "losses": losses,
                "losses_unweighted": losses_unw,
                "lr_opt": bowl.lr_opt,
                "loss_opt": bowl.loss_opt,
                "lr_empirical_best": bowl.lr_empirical_best,
                "loss_empirical_best": bowl.loss_empirical_best,
                "curvature_a": bowl.curvature_a,
                "is_interior": bowl.is_interior,
                "is_convex": bowl.is_convex,
                "coeffs": list(bowl.coeffs),
                "unweighted_lr_opt": bowl_unw.lr_opt if bowl_unw is not None else None,
            }
            stage2_optima.append(
                {
                    "cell": cell_key,
                    "gbs": gbs,
                    "tpb": tpb,
                    "horizon": h_name,
                    "tokens": horizon_tokens_map[h_name],
                    "lr_opt": bowl.lr_opt,
                    "loss_opt": bowl.loss_opt,
                    "is_interior": bowl.is_interior,
                    "is_convex": bowl.is_convex,
                }
            )

    s1_lr_opt = float(stage1_analysis["optimum"]["gp_optimum_params"]["muonh_lr"])
    rule_fits = fit_stage2_candidate_rules(
        stage1_lr_opt=s1_lr_opt,
        stage2_optima=stage2_optima,
    )
    return {
        "stage1_lr_opt": s1_lr_opt,
        "completed_cells": len(latest_by_cell),
        "total_planned_cells": len(STAGE2_GBS_GRID) * 9,
        "bowls_by_gbs_horizon": bowls_by_gbs_horizon,
        "stage2_optima": stage2_optima,
        "rule_fits": rule_fits,
        "runs": all_runs_summary,
    }


def run_stage2_grid(
    *,
    stage1_analysis_path: Path,
    bus_root: str,
    ledger_db: Path,
    ledger_jsonl: Path,
    priority: str = "interactive",
    target_pods: int = 4,
    iris_bin: str = "iris",
    poll_interval: float = 20.0,
) -> int:
    """Dispatch all 27 Stage 2 runs onto persistent H100x8 worker pods and wait to completion."""
    s1_analysis = json.loads(stage1_analysis_path.read_text(encoding="utf-8"))
    specs = build_stage2_specs_from_stage1(s1_analysis)
    pending_specs: list[TrialSpec] = list(specs)

    s3_session = (
        CoreWeaveS3Session(iris_bin=iris_bin) if bus_root.startswith("s3://") else None
    )
    bus = BusClient(bus_root, s3_session=s3_session)
    ledger = TrialLedger(ledger_db, ledger_jsonl)
    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    lock_sha = compute_lock_sha256(repo_root / "pipelines" / "issue-628" / "uv.lock")
    source_sha = compute_staged_source_sha256(repo_root)

    # Filter out any specs already assigned/completed if resuming controller.
    existing = {t["trial_id"]: t for t in ledger.list_trials()}
    pending_specs = [
        sp for sp in pending_specs if sp.trial_id not in existing
    ]

    try:
        while True:
            try:
                # 1. Ingest completed results.
                running = ledger.list_trials(status="running")
                for row in running:
                    tid = str(row["trial_id"])
                    res = bus.read_result(tid)
                    if res is None:
                        continue
                    status = str(res.get("status", "failed"))
                    reason = str(res.get("reason", ""))
                    p_loss = res.get("primary_loss")
                    p_loss_f = (
                        float(p_loss)
                        if isinstance(p_loss, (int, float)) and math.isfinite(p_loss)
                        else None
                    )
                    p_unw = res.get("primary_loss_unweighted")
                    p_unw_f = (
                        float(p_unw)
                        if isinstance(p_unw, (int, float)) and math.isfinite(p_unw)
                        else None
                    )
                    ledger.record_trial_finished(
                        trial_id=tid,
                        status=status,
                        primary_loss=p_loss_f,
                        primary_loss_unweighted=p_unw_f,
                        reason=reason,
                        result_payload=res,
                    )
                    if status in ("requeued", "preempted", "failed"):
                        # Retry with bumped attempt (resumes from disposable DCP if preempted!).
                        orig = TrialSpec.from_dict(json.loads(row["spec_json"]))
                        d_retry = orig.to_dict()
                        d_retry["attempt"] = int(row["attempt"]) + 1
                        d_retry["trial_id"] = f"{orig.trial_id}-r{d_retry['attempt']}"
                        pending_specs.append(TrialSpec.from_dict(d_retry))
                        pod_id = str(row["pod_id"] or "")
                        if status in ("requeued", "failed") and pod_id:
                            faults = ledger.increment_pod_fault(pod_id)
                            if faults >= POD_FAULT_CORDON_THRESHOLD:
                                ledger.update_pod_status(pod_id, "cordoned")
                                bus.write_stop_sentinel(pod_id)

                # 2. Check heartbeats & idle slots.
                now = time.time()
                pods = {p["pod_id"]: p for p in ledger.list_pods()}
                running_slots = {
                    (str(t["pod_id"]), int(t["slot"]))
                    for t in ledger.list_trials(status="running")
                    if t["pod_id"] is not None and t["slot"] is not None
                }
                hbs = bus.list_heartbeats()
                latest_hb: dict[str, float] = {}
                idle_slots: list[tuple[str, int]] = []
                for hb in hbs:
                    pid = str(hb.get("pod_id", ""))
                    slot = int(hb.get("slot", -1))
                    ts = float(hb.get("timestamp", 0.0))
                    if pid and slot >= 0:
                        latest_hb[pid] = max(latest_hb.get(pid, 0.0), ts)
                        pod_rec = pods.get(pid)
                        if (
                            pod_rec is not None
                            and pod_rec["status"] not in ("cordoned", "stopped", "draining")
                            and (now - ts) < HEARTBEAT_STALE_SECONDS
                            and not hb.get("draining", False)
                            and hb.get("state") == "idle"
                            and (pid, slot) not in running_slots
                        ):
                            idle_slots.append((pid, slot))

                for pid, pod in pods.items():
                    if pod["status"] in ("cordoned", "stopped", "draining"):
                        continue
                    last_ts = latest_hb.get(pid, 0.0)
                    if last_ts == 0.0 and (now - float(pod["launched_at"])) > POD_LAUNCH_GRACE_SECONDS:
                        ledger.update_pod_status(pid, "stopped")
                    elif last_ts > 0.0 and (now - last_ts) > HEARTBEAT_STALE_SECONDS:
                        ledger.update_pod_status(pid, "stopped")
                        for t in ledger.list_trials(status="running"):
                            if t["pod_id"] == pid:
                                ledger.record_trial_finished(
                                    trial_id=t["trial_id"],
                                    status="preempted",
                                    primary_loss=None,
                                    primary_loss_unweighted=None,
                                    reason="pod_heartbeat_lost",
                                    result_payload={"trial_id": t["trial_id"], "status": "preempted"},
                                )
                                orig = TrialSpec.from_dict(json.loads(t["spec_json"]))
                                d_retry = orig.to_dict()
                                d_retry["attempt"] = int(t["attempt"]) + 1
                                d_retry["trial_id"] = f"{orig.trial_id}-r{d_retry['attempt']}"
                                pending_specs.append(TrialSpec.from_dict(d_retry))
                    elif last_ts > 0.0 and pod["status"] == "launching":
                        ledger.update_pod_status(pid, "active")

                running_now = ledger.list_trials(status="running")
                if not pending_specs and not running_now:
                    log.info("All Stage 2 runs finished; issuing GLOBAL_STOP")
                    bus.write_stop_sentinel(None)
                    return 0

                # 3. Ensure enough healthy pods for pending runs.
                pods_refreshed = ledger.list_pods()
                healthy = [p for p in pods_refreshed if p["status"] in ("launching", "active")]
                needed = min(target_pods, max(1, math.ceil((len(pending_specs) + len(running_now)) / 8.0)))
                deficit = needed - len(healthy)
                if deficit > 0 and pending_specs:
                    free_map = query_peer_free_h100s(iris_bin)
                    for _ in range(deficit):
                        peer = choose_peer_for_pod(free_map, num_slots=8, peer_preference=PEER_PREFERENCE)
                        seq = ledger.next_seq("pod_seq")
                        pod_id = f"s2-pod{seq:03d}"
                        job_name = f"mdna-exp628-{pod_id}"
                        argv = build_worker_pod_submit_argv(
                            job_name=job_name,
                            pod_id=pod_id,
                            bus_root=bus_root,
                            target_cluster=peer,
                            priority=priority,
                            num_slots=8,
                            timeout_seconds=57600,
                            drain_after_seconds=48600,
                            idle_exit_seconds=600,
                            git_sha=git_sha,
                            lock_sha=lock_sha,
                            source_sha=source_sha,
                            iris_bin=iris_bin,
                            no_wait=True,
                        )
                        proc = subprocess.run(
                            argv, cwd=repo_root, capture_output=True, text=True, timeout=120, check=False
                        )
                        if proc.returncode == 0:
                            ledger.record_pod(
                                pod_id=pod_id, job_name=job_name, peer=peer, num_slots=8, status="launching"
                            )
                            free_map[peer] = max(0, free_map.get(peer, 0) - 8)
                            log.info("Submitted Stage 2 pod %s on %s", pod_id, peer)

                # 4. Assign pending specs to idle slots.
                while idle_slots and pending_specs:
                    pid, slot = idle_slots.pop(0)
                    sp = pending_specs.pop(0)
                    bus.write_assignment(
                        pid,
                        slot,
                        sp.trial_id,
                        {"trial_id": sp.trial_id, "assigned_at": time.time(), "trial_spec": sp.to_dict()},
                    )
                    ledger.record_trial_assigned(spec=sp, source="stage2_grid", pod_id=pid, slot=slot)
                    log.info("Assigned %s (GBS=%d, lr=%.5g) -> %s/gpu%d", sp.trial_id, sp.global_batch_size, sp.muonh_lr, pid, slot)

                n_comp, n_div = ledger.count_bo_observed()
                log.info(
                    "Stage 2 tick: completed=%d diverged=%d running=%d pending=%d",
                    n_comp,
                    n_div,
                    len(ledger.list_trials(status="running")),
                    len(pending_specs),
                )
            except SsoExpiredError as exc:
                log.error("SSO expired (%s); exiting rc=%d", exc, SSO_EXPIRED_EXIT_CODE)
                return SSO_EXPIRED_EXIT_CODE
            except Exception:
                log.exception("Transient Stage 2 tick error")
            time.sleep(poll_interval)
    finally:
        ledger.close()
        if s3_session is not None:
            s3_session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 (GBS, LR) grid driver and analyzer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--stage1-analysis", required=True, type=Path)
    p_run.add_argument("--bus-root", required=True)
    p_run.add_argument("--ledger-db", required=True, type=Path)
    p_run.add_argument("--ledger-jsonl", required=True, type=Path)
    p_run.add_argument("--priority", default="interactive")
    p_run.add_argument("--target-pods", type=int, default=4)
    p_run.add_argument("--iris-bin", default="iris")

    p_ana = sub.add_parser("analyze")
    p_ana.add_argument("--stage1-analysis", required=True, type=Path)
    p_ana.add_argument("--ledger-db", required=True, type=Path)
    p_ana.add_argument("--bus-root", default=None)
    p_ana.add_argument("--iris-bin", default="iris")
    p_ana.add_argument("--out-json", required=True, type=Path)

    args = parser.parse_args()
    if args.cmd == "run":
        raise SystemExit(
            run_stage2_grid(
                stage1_analysis_path=args.stage1_analysis,
                bus_root=args.bus_root,
                ledger_db=args.ledger_db,
                ledger_jsonl=args.ledger_jsonl,
                priority=args.priority,
                target_pods=args.target_pods,
                iris_bin=args.iris_bin,
            )
        )
    s1 = json.loads(args.stage1_analysis.read_text(encoding="utf-8"))
    s3_sess = (
        CoreWeaveS3Session(iris_bin=args.iris_bin)
        if args.bus_root and args.bus_root.startswith("s3://")
        else None
    )
    bus = BusClient(args.bus_root, s3_session=s3_sess) if args.bus_root else None
    try:
        out = analyze_stage2_ledger(stage1_analysis=s1, stage2_ledger_db=args.ledger_db, bus=bus)
    finally:
        if s3_sess is not None:
            s3_sess.close()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["rule_fits"]["stage2_fit_scores"], indent=2))


if __name__ == "__main__":
    main()
