"""Launch Round 1B low-FLOP pre-pilot (3e17, 1e18) and GBS scaling probe (Issue #640)."""

from __future__ import annotations

import subprocess

from isoflops_pilot.s3_bus import BusClient, CoreWeaveS3Session
from isoflops_pilot.spec import IsoFlopRunSpec, build_isoflop_run_spec
from isoflops_pilot.submit import build_gpu_submit_argv, resolve_git_sha, resolve_repo_root

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp640/r1b"


def build_specs() -> list[tuple[IsoFlopRunSpec, str]]:
    """Return list of (spec, target_cluster) for Round 1B."""
    rows: list[tuple[str, float, int, int, int, int, int | None, str, str]] = [
        # (run_id, C, d, nproc, ep, ga, gbs_override, label, cluster)
        # C = 3e17 (6 widths: 256..640)
        ("r1b-c3e17-d256", 3e17, 256, 4, 4, 2, None, "ref_wsm", "cw-us-west-01a"),
        ("r1b-c3e17-d320", 3e17, 320, 4, 4, 1, None, "ref_wsm", "cw-us-west-01a"),
        ("r1b-c3e17-d384", 3e17, 384, 4, 4, 1, None, "ref_wsm", "cw-us-west-01a"),
        ("r1b-c3e17-d448", 3e17, 448, 4, 4, 1, None, "ref_wsm", "cw-us-west-01a"),
        ("r1b-c3e17-d512", 3e17, 512, 4, 4, 1, None, "ref_wsm", "cw-us-west-01a"),
        ("r1b-c3e17-d640", 3e17, 640, 4, 4, 2, None, "ref_wsm", "cw-us-west-01a"),
        # C = 1e18 (6 widths: 320..768)
        ("r1b-c1e18-d320", 1e18, 320, 8, 8, 2, None, "ref_wsm", "cw-us-west-01a"),
        ("r1b-c1e18-d384", 1e18, 384, 8, 8, 2, None, "ref_wsm", "cw-us-west-01a"),
        ("r1b-c1e18-d448", 1e18, 448, 8, 8, 1, None, "ref_wsm", "cw-us-west-01a"),
        ("r1b-c1e18-d512", 1e18, 512, 4, 4, 1, None, "ref_wsm", "cw-rno2a"),
        ("r1b-c1e18-d640", 1e18, 640, 4, 4, 2, None, "ref_wsm", "cw-rno2a"),
        ("r1b-c1e18-d768", 1e18, 768, 8, 8, 1, None, "ref_wsm", "cw-us-west-01a"),
        # GBS critical-batch-size probe at C = 1e18 (d = 384: 32, 64, [128 above], 256; d = 512: [32 above], 128)
        ("r1b-gbs-c1e18-d384-b32", 1e18, 384, 4, 4, 1, 32, "gbs_probe", "cw-us-east-02a"),
        ("r1b-gbs-c1e18-d384-b64", 1e18, 384, 8, 8, 1, 64, "gbs_probe", "cw-us-west-01a"),
        ("r1b-gbs-c1e18-d384-b256", 1e18, 384, 8, 8, 4, 256, "gbs_probe", "cw-us-west-01a"),
        ("r1b-gbs-c1e18-d512-b128", 1e18, 512, 8, 8, 2, 128, "gbs_probe", "cw-us-east-02a"),
    ]
    out: list[tuple[IsoFlopRunSpec, str]] = []
    for run_id, c_val, d, nproc, ep, ga, gbs_ov, label, cluster in rows:
        spec = build_isoflop_run_spec(
            run_id=run_id,
            stage="r1b_prepilot",
            hidden_size=d,
            budget_flops=c_val,
            nproc_per_node=nproc,
            ep=ep,
            grad_accum_steps=ga,
            batch_size_override=gbs_ov,
            label=label,
        )
        out.append((spec, cluster))
    return out


def main() -> None:
    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    s3_sess = CoreWeaveS3Session(iris_bin="iris")
    s3_sess.ensure_credentials()
    bus = BusClient(BUS_ROOT, s3_session=s3_sess)

    for spec, cluster in build_specs():
        rel = f"specs/{spec.run_id}.json"
        bus.write_json(rel, spec.to_dict())
        argv = build_gpu_submit_argv(
            job_name=f"mdna-exp640-v3-{spec.run_id}",
            bus_root=BUS_ROOT,
            spec_rels=[rel],
            target_cluster=cluster,
            nproc_per_node=spec.nproc_per_node,
            priority="interactive",
            timeout_seconds=14400,
            git_sha=git_sha,
            no_wait=True,
        )
        print(
            f"Submitting {spec.run_id}: C={spec.budget_flops:.1e} d={spec.hidden_size} "
            f"GBS={spec.global_batch_size} steps={spec.total_steps} "
            f"({spec.nproc_per_node}x H100 on {cluster})",
            flush=True,
        )
        subprocess.run(argv, cwd=repo_root, check=True)


if __name__ == "__main__":
    main()
