"""Iris CPU job submission helper for phase1-300b-8k-v1 packing and verification."""

import argparse
import shlex
import subprocess
from pathlib import Path

# Per-stratum sizing on cw-us-east-02a (192 CPU / 1.6 TB RAM / 7.3 TB NVMe nodes).
STRATUM_RESOURCES: dict[str, tuple[int, str, str, int]] = {
    # stratum: (cpu, memory, disk, timeout_seconds)
    "eukaryotic_genic_windows": (8, "48GB", "300GB", 7200),
    "metagenomes": (8, "48GB", "256GB", 7200),
    "gtdb_v220_imgpr": (8, "32GB", "200GB", 5400),
    "mrna_splice_promoter": (6, "32GB", "128GB", 3600),
    "mrna": (6, "32GB", "128GB", 3600),
    "imgvr_untagged": (4, "32GB", "64GB", 2400),
    "ncrna": (4, "32GB", "64GB", 2400),
    "organelle": (4, "16GB", "32GB", 1800),
    "promoters": (2, "8GB", "16GB", 1200),
}


def build_iris_cpu_argv(
    *,
    job_name: str,
    target_cluster: str,
    cpu: int,
    memory: str,
    disk: str,
    timeout_seconds: int,
    pipeline_args: list[str],
    iris_bin: str = "iris",
    no_wait: bool = False,
) -> list[str]:
    """Build an Iris batch CPU job argv syncing only pipelines/issue-636/."""
    quoted = " ".join(shlex.quote(a) for a in pipeline_args)
    bash_cmd = (
        "set -euo pipefail\n"
        "cd pipelines/issue-636\n"
        "uv sync --locked --no-dev --python-preference only-managed\n"
        f"uv run --locked --no-dev --no-sync python -m phase1_pack.pipeline {quoted}\n"
    )
    argv = [
        iris_bin,
        "--cluster=marin",
        "job",
        "run",
        "--user",
        "eczech",
        "--priority",
        "batch",
        "--target-cluster",
        target_cluster,
        "--cpu",
        str(cpu),
        "--memory",
        memory,
        "--disk",
        disk,
        "--timeout",
        str(timeout_seconds),
        "--enable-extra-resources",
        "--no-sync",
        "--include",
        "pipelines/issue-636/**/*",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit phase1-300b-8k-v1 CPU jobs to Iris")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--target-cluster", default="cw-us-east-02a")
    parser.add_argument("--stratum-sizing", default=None)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--memory", default="16GB")
    parser.add_argument("--disk", default="64GB")
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--iris-bin", default="iris")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("pipeline_args", nargs=argparse.REMAINDER)

    args = parser.parse_args()
    extra = [a for a in args.pipeline_args if a != "--"]
    if args.stratum_sizing is not None:
        cpu, memory, disk, timeout_s = STRATUM_RESOURCES[args.stratum_sizing]
    else:
        cpu, memory, disk, timeout_s = args.cpu, args.memory, args.disk, args.timeout_seconds

    repo_root = Path(__file__).resolve().parents[4]
    argv = build_iris_cpu_argv(
        job_name=args.job_name,
        target_cluster=args.target_cluster,
        cpu=cpu,
        memory=memory,
        disk=disk,
        timeout_seconds=timeout_s,
        pipeline_args=extra,
        iris_bin=args.iris_bin,
        no_wait=args.no_wait,
    )
    if args.dry_run:
        print(" ".join(argv))
        return
    raise SystemExit(subprocess.call(argv, cwd=repo_root))


if __name__ == "__main__":
    main()
