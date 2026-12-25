"""Dedicated CPU Iris W&B uploader for Pilot IsoFLOPs (Issue #640)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from isoflops_pilot.s3_bus import BusClient
from isoflops_pilot.spec import PINNED_WANDB_ENTITY, PINNED_WANDB_PREFIX, PINNED_WANDB_PROJECT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("isoflops_pilot.wandb_uploader")


def select_rows_for_wandb(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def upload_one_result(
    *,
    bus: BusClient,
    result_rel: str,
    api_key: str,
    entity: str = PINNED_WANDB_ENTITY,
    project: str = PINNED_WANDB_PROJECT,
) -> dict[str, Any]:
    result = bus.read_json(result_rel)
    if result is None:
        return {"skipped": True, "reason": "missing_result", "rel": result_rel}
    status = str(result.get("status", ""))
    if status not in ("completed", "diverged", "failed"):
        return {"skipped": True, "reason": f"status={status}", "rel": result_rel}

    run_id = str(result.get("run_id", Path(result_rel).stem))
    wandb_run_id = str(result.get("wandb_run_id", "")).strip() or f"{PINNED_WANDB_PREFIX}-{run_id}"
    if bus.has_wandb_uploaded(wandb_run_id):
        return {"skipped": True, "reason": "already_uploaded", "wandb_run_id": wandb_run_id}

    import wandb

    os.environ["WANDB_API_KEY"] = api_key
    os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")

    with tempfile.TemporaryDirectory(prefix=f"wb_{run_id}_") as tmp:
        tmp_dir = Path(tmp)
        metrics_local = tmp_dir / "metrics.jsonl"
        metadata_local = tmp_dir / "metadata.json"
        bus.download_file(f"runs/{run_id}/metrics.jsonl", metrics_local)
        bus.download_file(f"runs/{run_id}/metadata.json", metadata_local)

        metadata = (
            json.loads(metadata_local.read_text(encoding="utf-8"))
            if metadata_local.is_file()
            else {"isoflop_spec": result.get("spec", {})}
        )
        metadata["exp640_outcome"] = {
            "status": status,
            "stage": result.get("stage"),
            "label": result.get("label"),
            "wall_seconds": result.get("wall_seconds"),
            "primary_loss": result.get("primary_loss"),
            "primary_loss_unweighted": result.get("primary_loss_unweighted"),
            "total_tokens": result.get("total_tokens"),
            "total_flops": result.get("total_flops"),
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
        selected = select_rows_for_wandb(raw_rows)

        run = wandb.init(
            entity=entity,
            project=project,
            id=wandb_run_id,
            name=wandb_run_id,
            resume="allow",
            config=metadata,
            tags=["mdna2", "exp640", "isoflops-pilot", str(result.get("stage", "unknown"))],
            settings=wandb.Settings(console="off"),
        )
        try:
            for row in selected:
                step = int(row.get("step", 0))
                payload = {
                    k: v for k, v in row.items() if k != "step" and isinstance(v, (int, float))
                }
                if payload:
                    run.log(payload, step=step)
            run.summary["exp640/status"] = status
            if result.get("primary_loss") is not None:
                run.summary["exp640/primary_loss_10_1"] = result["primary_loss"]
            if result.get("primary_loss_unweighted") is not None:
                run.summary["exp640/primary_loss_1_1"] = result["primary_loss_unweighted"]
            run.summary["exp640/wall_seconds"] = result.get("wall_seconds")
            run.summary["exp640/total_flops"] = result.get("total_flops")
        finally:
            run.finish(exit_code=0 if status == "completed" else 1)

        marker = {
            "wandb_run_id": wandb_run_id,
            "run_id": run_id,
            "status": status,
            "uploaded_rows": len(selected),
            "ts": time.time(),
        }
        bus.mark_wandb_uploaded(wandb_run_id, marker)
        log.info("Uploaded %s (%d rows)", wandb_run_id, len(selected))
        return marker


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Issue #640 results to CoreWeave W&B")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    args = parser.parse_args()

    bus = BusClient(args.bus_root)
    api_key = _resolve_wandb_api_key()

    while True:
        rels = bus.list_prefix("results/")
        uploaded = 0
        for rel in sorted(rels):
            if not rel.endswith(".json"):
                continue
            out = upload_one_result(bus=bus, result_rel=rel, api_key=api_key)
            if not out.get("skipped"):
                uploaded += 1
        log.info("Scan complete: %d files, %d newly uploaded", len(rels), uploaded)
        if args.once:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
