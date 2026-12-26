"""Download and print compact summaries of S3 bus results for Issue #640."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isoflops_pilot.s3_bus import BusClient, CoreWeaveS3Session


def sync_and_print(stage: str, bus_root: str) -> None:
    s3 = CoreWeaveS3Session(iris_bin="iris")
    s3.ensure_credentials()
    bus = BusClient(bus_root, s3_session=s3)
    rels = sorted(bus.list_files("results"))
    print(f"\n=== {stage.upper()} RESULTS ({len(rels)} files) ===")
    out_dir = Path("evidence") / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel in rels:
        d = bus.read_json(rel)
        if d is None:
            continue
        rid = str(d.get("run_id", Path(rel).stem))
        (out_dir / f"{rid}.json").write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
        st = str(d.get("status", ""))
        if st != "completed":
            reason = str(d.get("reason", ""))[:100]
            print(f"  {rid:32s} status={st} reason={reason}")
            continue
        ms = d.get("metrics_summary", {}).get("summary", {})
        mfu = float(ms.get("throughput/mfu", {}).get("steady_median", 0.0))
        hbm = float(ms.get("system/peak_mem_gb", {}).get("max", 0.0))
        tps_gpu = float(ms.get("throughput/tokens_per_second_per_gpu", {}).get("steady_median", 0.0))
        sp = d.get("step_profile_summary", {})
        if sp:
            io = float(sp.get("data_io_h2d_ms", 0.0))
            fw = float(sp.get("forward_ms", 0.0))
            bw = float(sp.get("backward_ms", 0.0))
            op = float(sp.get("grad_clip_optim_ms", 0.0))
            qb = float(sp.get("qb_bias_sync_ms", 0.0))
            tl = float(sp.get("telemetry_sync_ms", 0.0))
            tot = float(sp.get("total_bucketed_ms", 0.0))
            print(
                f"  {rid:32s} mfu={mfu:5.2f}% tps/g={tps_gpu:7.0f} hbm={hbm:4.1f}G "
                f"step={tot:6.1f}ms [io={io:4.1f} fw={fw:5.1f} bw={bw:5.1f} opt={op:5.1f} qb={qb:4.1f} tel={tl:4.1f}]"
            )
        elif d.get("primary_loss") is not None:
            l10 = float(d["primary_loss"])
            l11 = float(d.get("primary_loss_unweighted") or 0.0)
            ws = float(d.get("wall_seconds", 0.0))
            res_rms = float(ms.get("activations/residual_rms", {}).get("last_10pct_mean", 0.0))
            w_load = float(ms.get("moe/max_load_ratio_worst_layer", {}).get("last_10pct_mean", 0.0))
            print(
                f"  {rid:32s} loss10={l10:.5f} loss11={l11:.5f} mfu={mfu:5.2f}% "
                f"hbm={hbm:4.1f}G wall={ws/60:5.1f}m res={res_rms:6.1f} load={w_load:.2f}x"
            )
        else:
            ws = float(d.get("wall_seconds", 0.0))
            print(f"  {rid:32s} wall={ws:6.1f}s hbm={hbm:4.1f}G mfu={mfu:5.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--bus-root", required=True)
    args = parser.parse_args()
    sync_and_print(args.stage, args.bus_root)


if __name__ == "__main__":
    main()
