"""Launch Round 4: C = 3e19 clean 128-multiple IsoFLOP curve with GBS <= 256 cap (Issue #640)."""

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

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp640/r4_c3e19"
MAX_GBS_CAP = 256


def build_specs(*, include_d1152: bool = False) -> list[tuple[IsoFlopRunSpec, str, int]]:
    """Return list of (spec, target_cluster, timeout_seconds) for C = 3e19 (GBS <= 256)."""
    h = ScalingHeuristic()
    rows: list[tuple[str, int, int, str]] = [
        # (run_id, d, replicas, cluster)
        ("r4-c3e19-d512", 512, 4, "cw-us-west-01a"),
        ("r4-c3e19-d640", 640, 4, "cw-us-west-01a"),
        ("r4-c3e19-d768", 768, 2, "cw-us-west-01a"),
        ("r4-c3e19-d896", 896, 2, "cw-us-west-01a"),
        ("r4-c3e19-d1024", 1024, 2, "cw-us-west-01a"),
    ]
    if include_d1152:
        rows.append(("r4-c3e19-d1152", 1152, 2, "cw-us-west-01a"))

    out: list[tuple[IsoFlopRunSpec, str, int]] = []
    for run_id, d, replicas, cluster in rows:
        rec = h.recommend(hidden_size=d, target_flops=3e19)
        gbs = min(rec.train_config.batch_size, MAX_GBS_CAP)
        gbs_override = gbs if gbs != rec.train_config.batch_size else None
        ep, ga, ac = choose_execution_policy(
            hidden_size=d,
            global_batch_size=gbs,
            nproc_per_node=8,
            replicas=replicas,
        )
        spec = build_isoflop_run_spec(
            run_id=run_id,
            stage="r4_c3e19",
            hidden_size=d,
            budget_flops=3e19,
            nproc_per_node=8,
            replicas=replicas,
            ep=ep,
            grad_accum_steps=ga,
            batch_size_override=gbs_override,
            activation_checkpointing=ac,
            temporary_ckpt_root=f"{BUS_ROOT}/ckpts/{run_id}",
            temporary_every=4000,
            label="opt_wsm_b256",
            tags={"max_gbs_cap": MAX_GBS_CAP},
        )
        out.append((spec, cluster, 32400))
    return out


def main() -> None:
    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    s3_sess = CoreWeaveS3Session(iris_bin="iris")
    s3_sess.ensure_credentials()
    bus = BusClient(BUS_ROOT, s3_session=s3_sess)

    for spec, cluster, timeout_s in build_specs(include_d1152=False):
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
        print(
            f"Submitting {spec.run_id}: C={spec.budget_flops:.1e} d={spec.hidden_size} "
            f"{spec.replicas}x{spec.nproc_per_node}g ep={spec.ep} gbs={spec.global_batch_size} "
            f"mb={mb} ga={spec.grad_accum_steps} steps={spec.total_steps} b2={spec.beta2:.4f} ({cluster})",
            flush=True,
        )
        subprocess.run(argv, cwd=repo_root, check=True)


if __name__ == "__main__":
    main()
