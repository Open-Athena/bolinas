"""Dedicated CPU Iris W&B uploader with idempotent S3 markers and subsampled streaming."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from scaling_fit.s3_bus import BusClient
from scaling_fit.search_space import PINNED_WANDB_ENTITY, PINNED_WANDB_PROJECT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("scaling_fit.wandb_uploader")

MAX_CONCURRENT_UPLOADS = 2


def select_rows_for_wandb(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select first 10 steps + every 50th step + all val_wsm/*/val/* rows + final step."""
    if not rows:
        return []
    ordered = sorted(rows, key=lambda r: int(r.get("step", 0)))
    last_idx = len(ordered) - 1
    selected: list[dict[str, Any]] = []
    for idx, row in enumerate(ordered):
        step = int(row.get("step", idx))
        has_val = any(k.startswith(("val_wsm/", "val/")) for k in row)
        if step < 10 or (step % 50 == 0) or has_val or idx == last_idx:
            selected.append(row)
    return selected


def _resolve_wandb_api_key() -> str:
    from rigging.secrets import require_secret

    return str(require_secret("WANDB_API_KEY")).strip()


def upload_one_trial(
    *,
    bus: BusClient,
    result_rel: str,
    api_key: str,
    entity: str = PINNED_WANDB_ENTITY,
    project: str = PINNED_WANDB_PROJECT,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stream one completed/diverged trial from S3 bus to W&B idempotently."""
    result = bus.read_json(result_rel)
    if result is None:
        return {"skipped": True, "reason": "missing_result", "rel": result_rel}

    status = str(result.get("status", ""))
    # Requeued stragglers/preemptions without final trial outcomes are skipped unless completed/diverged/failed.
    if status not in ("completed", "diverged", "failed"):
        return {"skipped": True, "reason": f"status={status}", "rel": result_rel}

    wandb_run_id = str(result.get("wandb_run_id", "")).strip()
    trial_id = str(result.get("trial_id", Path(result_rel).stem))
    if not wandb_run_id:
        wandb_run_id = f"mdna-exp628-{trial_id}-a{int(result.get('attempt', 1))}"

    if bus.has_wandb_uploaded(wandb_run_id):
        return {
            "skipped": True,
            "reason": "already_uploaded",
            "wandb_run_id": wandb_run_id,
        }

    with tempfile.TemporaryDirectory(prefix=f"wb_{trial_id}_") as tmp:
        tmp_dir = Path(tmp)
        metrics_local = tmp_dir / "metrics.jsonl"
        metadata_local = tmp_dir / "metadata.json"

        bus.download_file(f"runs/{trial_id}/metrics.jsonl", metrics_local)
        bus.download_file(f"runs/{trial_id}/metadata.json", metadata_local)

        metadata: dict[str, Any] = {}
        if metadata_local.is_file():
            metadata = json.loads(metadata_local.read_text(encoding="utf-8"))
        else:
            metadata = {"trial_spec": result.get("trial_spec", {})}
        metadata["exp628_outcome"] = {
            "status": status,
            "reason": result.get("reason"),
            "pod_id": result.get("pod_id"),
            "slot": result.get("slot"),
            "hostname": result.get("hostname"),
            "wall_seconds": result.get("wall_seconds"),
            "primary_horizon": result.get("primary_horizon"),
            "primary_loss": result.get("primary_loss"),
            "primary_loss_unweighted": result.get("primary_loss_unweighted"),
        }

        raw_rows: list[dict[str, Any]] = []
        if metrics_local.is_file():
            for line in metrics_local.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s:
                    try:
                        raw_rows.append(json.loads(s))
                    except json.JSONDecodeError:
                        continue
        selected_rows = select_rows_for_wandb(raw_rows)

        if dry_run:
            marker = {
                "wandb_run_id": wandb_run_id,
                "trial_id": trial_id,
                "status": status,
                "dry_run": True,
                "rows_selected": len(selected_rows),
                "rows_total": len(raw_rows),
                "uploaded_at": time.time(),
            }
            bus.mark_wandb_uploaded(wandb_run_id, marker)
            return marker

        import wandb

        os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
        run = wandb.init(
            entity=entity,
            project=project,
            id=wandb_run_id,
            name=wandb_run_id,
            resume="allow",
            config=metadata,
            settings=wandb.Settings(api_key=api_key),
        )
        try:
            for row in selected_rows:
                step = int(row["step"])
                metrics = {k: v for k, v in row.items() if k != "step"}
                run.log(metrics, step=step)
            run.summary["exp628/status"] = status
            run.summary["exp628/reason"] = str(result.get("reason", ""))
            run.summary["exp628/wall_seconds"] = result.get("wall_seconds")
            if result.get("primary_loss") is not None:
                run.summary["exp628/primary_loss"] = float(result["primary_loss"])
            if result.get("primary_loss_unweighted") is not None:
                run.summary["exp628/primary_loss_unweighted"] = float(
                    result["primary_loss_unweighted"]
                )
            run_url = getattr(run, "url", None)
        finally:
            run.finish(exit_code=0 if status == "completed" else 1)

        marker = {
            "wandb_run_id": wandb_run_id,
            "wandb_run_path": f"{entity}/{project}/{wandb_run_id}",
            "wandb_url": run_url,
            "trial_id": trial_id,
            "status": status,
            "rows_selected": len(selected_rows),
            "rows_total": len(raw_rows),
            "uploaded_at": time.time(),
        }
        bus.mark_wandb_uploaded(wandb_run_id, marker)
        log.info(
            "Uploaded %s (%d/%d rows, status=%s) -> %s",
            wandb_run_id,
            len(selected_rows),
            len(raw_rows),
            status,
            run_url or f"{entity}/{project}/{wandb_run_id}",
        )
        return marker


def run_uploader_loop(
    *,
    bus: BusClient,
    entity: str = PINNED_WANDB_ENTITY,
    project: str = PINNED_WANDB_PROJECT,
    max_workers: int = MAX_CONCURRENT_UPLOADS,
    poll_interval: float = 20.0,
    once: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Poll S3 bus results and upload un-uploaded trials with <= 2 concurrent workers."""
    workers = max(1, min(int(max_workers), MAX_CONCURRENT_UPLOADS))
    api_key = "" if dry_run else _resolve_wandb_api_key()
    uploaded_total = 0
    skipped_total = 0
    failed_total = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            result_paths = bus.list_result_paths()
            pending: list[str] = []
            for rel in result_paths:
                data = bus.read_json(rel)
                if data is None:
                    continue
                status = str(data.get("status", ""))
                if status not in ("completed", "diverged", "failed"):
                    continue
                wb_id = str(data.get("wandb_run_id", "")).strip()
                if not wb_id:
                    wb_id = f"mdna-exp628-{data.get('trial_id', Path(rel).stem)}-a{int(data.get('attempt', 1))}"
                if not bus.has_wandb_uploaded(wb_id):
                    pending.append(rel)

            if pending:
                futs = [
                    pool.submit(
                        upload_one_trial,
                        bus=bus,
                        result_rel=rel,
                        api_key=api_key,
                        entity=entity,
                        project=project,
                        dry_run=dry_run,
                    )
                    for rel in pending
                ]
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        out = fut.result()
                        if out.get("skipped"):
                            skipped_total += 1
                        else:
                            uploaded_total += 1
                    except Exception:
                        failed_total += 1
                        log.exception("W&B upload failed")

            if once:
                break
            if (
                not pending
                and (
                    bus.exists("control/UPLOADER_STOP.json")
                    or bus.exists("control/GLOBAL_STOP.json")
                )
            ):
                log.info("Stop sentinel present and queue drained; uploader exiting cleanly")
                break
            time.sleep(poll_interval)

    return {
        "uploaded": uploaded_total,
        "skipped": skipped_total,
        "failed": failed_total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dedicated CPU Iris W&B uploader")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--entity", default=PINNED_WANDB_ENTITY)
    parser.add_argument("--project", default=PINNED_WANDB_PROJECT)
    parser.add_argument("--max-workers", type=int, default=MAX_CONCURRENT_UPLOADS)
    parser.add_argument("--poll-interval", type=float, default=20.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    bus = BusClient(args.bus_root)
    summary = run_uploader_loop(
        bus=bus,
        entity=args.entity,
        project=args.project,
        max_workers=args.max_workers,
        poll_interval=args.poll_interval,
        once=args.once,
        dry_run=args.dry_run,
    )
    print("WANDB_UPLOADER_SUMMARY:" + json.dumps(summary), flush=True)
    raise SystemExit(0 if summary["failed"] == 0 else 1)


if __name__ == "__main__":
    main()
