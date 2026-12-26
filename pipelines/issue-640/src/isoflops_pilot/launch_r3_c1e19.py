"""Launch Round 3A: C = 1e19 clean 128-multiple IsoFLOP curve + GBS=256 check (Issue #640)."""

from __future__ import annotations

import subprocess

from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic

from isoflops_pilot.s3_bus import BusClient, CoreWeaveS3Session
from isoflops_pilot.spec import (
    IsoFlopRunSpec,
    build_isoflop_run_spec,
    choose_execution_policy,
)
from isoflops_pilot.submit import build_gpu_submit_argv, resolve_git_sha, resolve_repo_root

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp640/r3_c1e19"


def build_specs() -> list[tuple[IsoFlopRunSpec, str, int]]:
    """Return list of (spec, target_cluster, timeout_seconds) for C = 1e19."""
    h = ScalingHeuristic()
    rows: list[tuple[str, int, int, int | None, tuple[tuple[str, float], ...], str, str]] = [
        # (run_id, d, replicas, gbs_override, extra_horizons, label, cluster)
        ("r3-c1e19-d512", 512, 2, None, (("mh_c3e18", 3e18),), "opt_wsm", "cw-us-west-01a"),
        ("r3-c1e19-d640", 640, 2, None, (("mh_c3e18", 3e18),), "opt_wsm", "cw-us-west-01a"),
        ("r3-c1e19-d768", 768, 1, None, (("mh_c3e18", 3e18),), "opt_wsm", "cw-rno2a"),
        ("r3-c1e19-d896", 896, 1, None, (("mh_c3e18", 3e18),), "opt_wsm", "cw-us-west-01a"),
        ("r3-c1e19-d1024", 1024, 1, None, (), "opt_wsm", "cw-rno2a"),
        # Paired GBS=256 vs default GBS=512 critical-batch-size check at high compute
        ("r3-c1e19-d512-b256", 512, 2, 256, (), "gbs_probe", "cw-us-west-01a"),
    ]
    out: list[tuple[IsoFlopRunSpec, str, int]] = []
    for run_id, d, replicas, gbs_ov, extra_h, label, cluster in rows:
        rec = h.recommend(hidden_size=d, target_flops=1e19, batch_size=gbs_ov)
        ep, ga, ac = choose_execution_policy(
            hidden_size=d,
            global_batch_size=rec.train_config.batch_size,
            nproc_per_node=8,
            replicas=replicas,
        )
        spec = build_isoflop_run_spec(
            run_id=run_id,
            stage="r3_c1e19",
            hidden_size=d,
            budget_flops=1e19,
            nproc_per_node=8,
            replicas=replicas,
            ep=ep,
            grad_accum_steps=ga,
            batch_size_override=gbs_ov,
            activation_checkpointing=ac,
            extra_horizon_flops=extra_h,
            temporary_ckpt_root=f"{BUS_ROOT}/ckpts/{run_id}",
            temporary_every=3000,
            label=label,
        )
        out.append((spec, cluster, 21600))
    return out


def main() -> None:
    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    s3_sess = CoreWeaveS3Session(iris_bin="iris")
    s3_sess.ensure_credentials()
    bus = BusClient(BUS_ROOT, s3_session=s3_sess)

    for spec, cluster, timeout_s in build_specs():
        rel = f"specs/{spec.run_id}.json"
        bus.write_json(rel, spec.to_dict())
        argv = build_gpu_submit_argv(
            job_name=f"mdna-exp640-{spec.run_id}",
            bus_root=BUS_ROOT,
            spec_rels=[rel],
            target_cluster=cluster,
            nproc_per_node=spec.nproc_per_node,
            replicas=spec.replicas,
            priority="interactive",
            timeout_seconds=timeout_s,
            git_sha=git_sha,
            no_wait=True,
        )
        mb = spec.global_batch_size // (spec.world_size * spec.grad_accum_steps)
        hnames = [h.name for h in spec.horizons]
        print(
            f"Submitting {spec.run_id}: C={spec.budget_flops:.1e} d={spec.hidden_size} "
            f"{spec.replicas}x{spec.nproc_per_node}g ep={spec.ep} gbs={spec.global_batch_size} "
            f"mb={mb} ga={spec.grad_accum_steps} steps={spec.total_steps} b2={spec.beta2:.4f} "
            f"horizons={hnames} ({cluster})",
            flush=True,
        )
        subprocess.run(argv, cwd=repo_root, check=True)


if __name__ == "__main__":
    main()
