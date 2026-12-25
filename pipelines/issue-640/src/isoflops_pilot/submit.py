"""Iris job submission helpers for Pilot IsoFLOPs (Issue #640)."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

C_INCLUDE_PYTHON313 = "/uv/cache/python/cpython-3.13-linux-x86_64-gnu/include/python3.13"
DEFAULT_WANDB_SECRET_REF = "secret/tasks/users/me/wandb"

_MULTI_GPU_RESOURCES: dict[int, tuple[int, str, str]] = {
    1: (8, "64GB", "128GB"),
    2: (16, "128GB", "192GB"),
    4: (32, "256GB", "256GB"),
    8: (64, "512GB", "256GB"),
}


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def resolve_git_sha(repo_root: Path) -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def resolve_iris_cmd() -> list[str]:
    return [
        "uvx",
        "--from",
        "marin-iris",
        "--with",
        "marin-finelog==0.2.101.dev50424389447",
        "iris",
    ]


def build_gpu_submit_argv(
    *,
    job_name: str,
    bus_root: str,
    spec_rels: list[str],
    target_cluster: str,
    nproc_per_node: int = 8,
    priority: str = "batch",
    timeout_seconds: int = 28800,
    git_sha: str = "unknown",
    no_wait: bool = True,
) -> list[str]:
    if nproc_per_node not in _MULTI_GPU_RESOURCES:
        raise ValueError(f"Unsupported nproc_per_node={nproc_per_node}")
    cpus, memory, disk = _MULTI_GPU_RESOURCES[nproc_per_node]
    spec_flags = " ".join(f"--spec-rel {shlex.quote(s)}" for s in spec_rels)
    if nproc_per_node == 1:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m isoflops_pilot.runner --bus-root {shlex.quote(bus_root)} {spec_flags}"
        )
    else:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m torch.distributed.run --standalone --nproc_per_node={nproc_per_node} "
            f"-m isoflops_pilot.runner --bus-root {shlex.quote(bus_root)} {spec_flags}"
        )
    bash_cmd = (
        "set -euo pipefail; "
        f"export C_INCLUDE_PATH={shlex.quote(C_INCLUDE_PYTHON313)}; "
        f"export MARIN_GIT_SHA={shlex.quote(git_sha)}; "
        "cd pipelines/issue-640; "
        + exec_cmd
    )
    argv = [
        *resolve_iris_cmd(),
        "--cluster=marin",
        "job",
        "run",
        "--user",
        "eczech",
        "--priority",
        priority,
        "--target-cluster",
        target_cluster,
        "--gpu",
        f"H100x{nproc_per_node}",
        "--replicas",
        "1",
        "--cpu",
        str(cpus),
        "--memory",
        memory,
        "--disk",
        disk,
        "--timeout",
        str(timeout_seconds),
        "--max-retries-failure",
        "0",
        "--max-retries-preemption",
        "3",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def build_uploader_submit_argv(
    *,
    job_name: str,
    bus_root: str,
    target_cluster: str = "cw-rno2a",
    once: bool = True,
    git_sha: str = "unknown",
    no_wait: bool = False,
) -> list[str]:
    once_flag = " --once" if once else ""
    bash_cmd = (
        "set -euo pipefail; "
        f"export MARIN_GIT_SHA={shlex.quote(git_sha)}; "
        "export WANDB_BASE_URL=https://api.forge.coreweave.com; "
        "cd pipelines/issue-640; "
        "uv run --locked --python-preference only-managed "
        f"python -m isoflops_pilot.wandb_uploader --bus-root {shlex.quote(bus_root)}{once_flag}"
    )
    argv = [
        *resolve_iris_cmd(),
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
        "4",
        "--memory",
        "16GB",
        "--disk",
        "32GB",
        "--timeout",
        "7200",
        "--egress-allow",
        "api.forge.coreweave.com",
        "--egress-allow",
        "forge.coreweave.com",
        "--secret-behavior",
        "isolate",
        "--secret-ref",
        DEFAULT_WANDB_SECRET_REF,
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv
