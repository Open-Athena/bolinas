"""Launch Round 2: 16x H100 scaling check, C=1e18 equivalence+d256, and C=3e18 clean curve."""

from __future__ import annotations

import subprocess

from isoflops_pilot.s3_bus import BusClient, CoreWeaveS3Session
from isoflops_pilot.spec import (
    IsoFlopRunSpec,
    build_isoflop_run_spec,
    choose_execution_policy,
)
from isoflops_pilot.submit import build_gpu_submit_argv, resolve_git_sha, resolve_repo_root

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp640/r2"


def build_specs() -> list[tuple[IsoFlopRunSpec, str, int]]:
    """Return list of (spec, target_cluster, timeout_seconds) for Round 2."""
    out: list[tuple[IsoFlopRunSpec, str, int]] = []

    # 1) Multi-node 16x H100 (2x8) scaling micro-benchmarks (40 steps, no validation)
    for run_id, d, gbs in [
        ("prof-d768-16g-ep1-b128", 768, 128),
        ("prof-d1024-16g-ep8-b128", 1024, 128),
    ]:
        ep, ga, ac = choose_execution_policy(
            hidden_size=d, global_batch_size=gbs, nproc_per_node=8, replicas=2
        )
        spec = build_isoflop_run_spec(
            run_id=run_id,
            stage="r2_multinode_bench",
            hidden_size=d,
            budget_flops=1e19,
            nproc_per_node=8,
            replicas=2,
            ep=ep,
            grad_accum_steps=ga,
            batch_size_override=gbs,
            activation_checkpointing=ac,
            run_validation=False,
            collect_step_profile=True,
            max_steps_this_invocation=40,
            label="multinode_bench",
        )
        out.append((spec, "cw-us-west-01a", 1800))

    # 2) C = 1e18 clean 128-multiple curve under optimized policy (8x H100, EP=1, max-mb)
    # Serves BOTH as left-bracket completion (d=256) and matched reference-vs-optimized
    # equivalence check against Round 1B (d=384, 512, 640, 768).
    for d, cluster in [
        (256, "cw-us-west-01a"),
        (384, "cw-us-west-01a"),
        (512, "cw-us-west-01a"),
        (640, "cw-us-west-01a"),
        (768, "cw-us-west-01a"),
    ]:
        # First query heuristic batch size via a dry call or compute policy inside helper
        from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic

        rec = ScalingHeuristic().recommend(hidden_size=d, target_flops=1e18)
        ep, ga, ac = choose_execution_policy(
            hidden_size=d,
            global_batch_size=rec.train_config.batch_size,
            nproc_per_node=8,
            replicas=1,
        )
        spec = build_isoflop_run_spec(
            run_id=f"r2-c1e18-d{d}",
            stage="r2_isoflops",
            hidden_size=d,
            budget_flops=1e18,
            nproc_per_node=8,
            replicas=1,
            ep=ep,
            grad_accum_steps=ga,
            activation_checkpointing=ac,
            label="opt_wsm",
        )
        out.append((spec, cluster, 7200))

    # 3) C = 3e18 clean 128-multiple curve (d = 384..896) with free intermediate WSM horizon
    # at C = 1e18 on d <= 768 to test multi-horizon WSM reuse distortion vs dedicated 1e18 runs.
    for d, cluster in [
        (384, "cw-us-west-01a"),
        (512, "cw-us-west-01a"),
        (640, "cw-rno2a"),
        (768, "cw-rno2a"),
        (896, "cw-us-west-01a"),
    ]:
        from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic

        rec = ScalingHeuristic().recommend(hidden_size=d, target_flops=3e18)
        ep, ga, ac = choose_execution_policy(
            hidden_size=d,
            global_batch_size=rec.train_config.batch_size,
            nproc_per_node=8,
            replicas=1,
        )
        extra_h = (("mh_c1e18", 1e18),) if d <= 768 else ()
        spec = build_isoflop_run_spec(
            run_id=f"r2-c3e18-d{d}",
            stage="r2_isoflops",
            hidden_size=d,
            budget_flops=3e18,
            nproc_per_node=8,
            replicas=1,
            ep=ep,
            grad_accum_steps=ga,
            activation_checkpointing=ac,
            extra_horizon_flops=extra_h,
            temporary_ckpt_root=f"{BUS_ROOT}/ckpts/r2-c3e18-d{d}",
            temporary_every=3000,
            label="opt_wsm",
        )
        out.append((spec, cluster, 14400))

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
            job_name=f"mdna-exp640-r2-{spec.run_id}",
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
            f"mb={mb} ga={spec.grad_accum_steps} steps={spec.total_steps} horizons={hnames} ({cluster})",
            flush=True,
        )
        subprocess.run(argv, cwd=repo_root, check=True)


if __name__ == "__main__":
    main()
