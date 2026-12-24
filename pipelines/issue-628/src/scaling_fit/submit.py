"""Iris submission helpers for H100x8 worker pods, multi-GPU runs, and CPU W&B uploader."""

from __future__ import annotations

import argparse
import hashlib
import os
import shlex
import subprocess
import sys
from pathlib import Path

from scaling_fit.trial_runner import ensure_python_include_path

C_INCLUDE_PYTHON313 = "/uv/cache/python/cpython-3.13-linux-x86_64-gnu/include/python3.13"
DEFAULT_WANDB_SECRET_REF = "secret/tasks/users/me/wandb"

_MULTI_GPU_RESOURCES: dict[int, tuple[int, str, str]] = {
    1: (8, "64GB", "128GB"),
    2: (16, "128GB", "192GB"),
    4: (32, "256GB", "256GB"),
    8: (64, "512GB", "256GB"),
}


def compute_lock_sha256(lock_path: Path) -> str:
    return hashlib.sha256(lock_path.read_bytes()).hexdigest()


def compute_staged_source_sha256(repo_root: Path) -> str:
    h = hashlib.sha256()
    roots = (
        repo_root / "src" / "marin_dna",
        repo_root / "pipelines" / "issue-628" / "src",
    )
    candidates: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*.py"):
            if not p.is_file():
                continue
            rel = p.relative_to(repo_root).as_posix()
            if any(
                seg in rel
                for seg in ("/__pycache__/", "/.venv/", "/.pytest_cache/", "/.mypy_cache/")
            ):
                continue
            candidates.append(p)
    for rel_file in (
        "pipelines/issue-628/pyproject.toml",
        "pipelines/issue-628/uv.lock",
        "pipelines/issue-628/.python-version",
    ):
        fp = repo_root / rel_file
        if fp.is_file():
            candidates.append(fp)
    for p in sorted(candidates, key=lambda x: x.relative_to(repo_root).as_posix()):
        rel = p.relative_to(repo_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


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


def _common_remote_prefix(git_sha: str, lock_sha: str, source_sha: str) -> str:
    return (
        "set -euo pipefail; "
        f"export C_INCLUDE_PATH={shlex.quote(C_INCLUDE_PYTHON313)}; "
        f"export MARIN_GIT_SHA={shlex.quote(git_sha)}; "
        f"export MARIN_EXPECTED_LOCK_SHA256={shlex.quote(lock_sha)}; "
        f"export MARIN_EXPECTED_SOURCE_SHA256={shlex.quote(source_sha)}; "
        "cd pipelines/issue-628; "
    )


def build_worker_pod_submit_argv(
    *,
    job_name: str,
    pod_id: str,
    bus_root: str,
    target_cluster: str,
    priority: str = "batch",
    num_slots: int = 8,
    timeout_seconds: int = 57600,  # 16h
    drain_after_seconds: int = 48600,  # 13.5h
    idle_exit_seconds: int = 600,
    poll_interval: float = 5.0,
    straggler_min_elapsed: float = 600.0,
    straggler_min_steps: int = 200,
    git_sha: str = "unknown",
    lock_sha: str = "",
    source_sha: str = "",
    iris_bin: str = "iris",
    no_wait: bool = True,
) -> list[str]:
    """Build Iris argv for a persistent H100x8 (or H100xN) worker-pool pod."""
    if num_slots not in _MULTI_GPU_RESOURCES:
        raise ValueError(
            f"Unsupported num_slots={num_slots}; expected one of {sorted(_MULTI_GPU_RESOURCES)}"
        )
    cpus, memory, disk = _MULTI_GPU_RESOURCES[num_slots]
    exec_cmd = (
        "uv run --locked --python-preference only-managed "
        "python -m scaling_fit.pod_agent "
        f"--pod-id {shlex.quote(pod_id)} "
        f"--bus-root {shlex.quote(bus_root)} "
        f"--num-slots {num_slots} "
        f"--drain-after-seconds {drain_after_seconds} "
        f"--idle-exit-seconds {idle_exit_seconds} "
        f"--poll-interval {poll_interval} "
        f"--straggler-min-elapsed {straggler_min_elapsed} "
        f"--straggler-min-steps {straggler_min_steps}"
    )
    bash_cmd = _common_remote_prefix(git_sha, lock_sha, source_sha) + exec_cmd
    argv = [
        iris_bin,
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
        f"H100x{num_slots}",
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
        "--termination-grace",
        "300",
        "--enable-extra-resources",
        "--no-sync",
        "--secret-behavior",
        "isolate",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def build_wandb_uploader_submit_argv(
    *,
    job_name: str,
    bus_root: str,
    target_cluster: str = "cw-rno2a",
    timeout_seconds: int = 86400,
    poll_interval: float = 20.0,
    max_workers: int = 1,
    once: bool = False,
    wandb_secret_ref: str = DEFAULT_WANDB_SECRET_REF,
    git_sha: str = "unknown",
    lock_sha: str = "",
    source_sha: str = "",
    iris_bin: str = "iris",
    no_wait: bool = True,
) -> list[str]:
    """Build Iris argv for the dedicated lightweight CPU W&B uploader (--priority batch)."""
    extra = " --once" if once else ""
    exec_cmd = (
        "export WANDB_BASE_URL=https://api.forge.coreweave.com; "
        "uv run --locked --python-preference only-managed "
        "python -m scaling_fit.wandb_uploader "
        f"--bus-root {shlex.quote(bus_root)} "
        f"--max-workers {max_workers} "
        f"--poll-interval {poll_interval}{extra}"
    )
    bash_cmd = _common_remote_prefix(git_sha, lock_sha, source_sha) + exec_cmd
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
        "--replicas",
        "1",
        "--cpu",
        "4",
        "--memory",
        "16GB",
        "--disk",
        "32GB",
        "--timeout",
        str(timeout_seconds),
        "--termination-grace",
        "120",
        "--enable-extra-resources",
        "--no-sync",
        "--secret-behavior",
        "isolate",
        "--secret-ref",
        wandb_secret_ref,
        "--egress-allow",
        "api.forge.coreweave.com",
        "--egress-allow",
        "forge.coreweave.com",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def build_gpu_task_submit_argv(
    *,
    job_name: str,
    target_cluster: str,
    nproc_per_node: int,
    priority: str,
    module_and_args: list[str],
    timeout_seconds: int = 36000,
    use_torchrun: bool = False,
    git_sha: str = "unknown",
    lock_sha: str = "",
    source_sha: str = "",
    iris_bin: str = "iris",
    no_wait: bool = False,
) -> list[str]:
    """Build Iris argv for a direct 1/2/4/8-GPU task (smoke checks or multi-GPU Stage 2/3 runs)."""
    if nproc_per_node not in _MULTI_GPU_RESOURCES:
        raise ValueError(
            f"Unsupported nproc_per_node={nproc_per_node}; expected {sorted(_MULTI_GPU_RESOURCES)}"
        )
    cpus, memory, disk = _MULTI_GPU_RESOURCES[nproc_per_node]
    quoted = " ".join(shlex.quote(a) for a in module_and_args)
    if use_torchrun and nproc_per_node > 1:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m torch.distributed.run --standalone --nproc_per_node={nproc_per_node} "
            f"-m {quoted}"
        )
    else:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m {quoted}"
        )
    bash_cmd = _common_remote_prefix(git_sha, lock_sha, source_sha) + exec_cmd
    argv = [
        iris_bin,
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
        "--termination-grace",
        "300",
        "--enable-extra-resources",
        "--no-sync",
        "--secret-behavior",
        "isolate",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def launch_local_torchrun(module_and_args: list[str], *, nproc_per_node: int = 1) -> int:
    os.environ.setdefault("C_INCLUDE_PATH", C_INCLUDE_PYTHON313)
    ensure_python_include_path()
    if nproc_per_node <= 1:
        cmd = [sys.executable, "-m", *module_and_args]
    else:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={nproc_per_node}",
            "-m",
            *module_and_args,
        ]
    return subprocess.call(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Iris submission helper for Issue #628")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pod = sub.add_parser("submit-pod")
    p_pod.add_argument("--job-name", required=True)
    p_pod.add_argument("--pod-id", required=True)
    p_pod.add_argument("--bus-root", required=True)
    p_pod.add_argument("--target-cluster", default="cw-rno2a")
    p_pod.add_argument("--priority", default="batch")
    p_pod.add_argument("--num-slots", type=int, default=8)
    p_pod.add_argument("--timeout-seconds", type=int, default=57600)
    p_pod.add_argument("--drain-after-seconds", type=int, default=48600)
    p_pod.add_argument("--idle-exit-seconds", type=int, default=600)
    p_pod.add_argument("--iris-bin", default="iris")
    p_pod.add_argument("--wait", action="store_true")
    p_pod.add_argument("--dry-run", action="store_true")

    p_wb = sub.add_parser("submit-uploader")
    p_wb.add_argument("--job-name", required=True)
    p_wb.add_argument("--bus-root", required=True)
    p_wb.add_argument("--target-cluster", default="cw-rno2a")
    p_wb.add_argument("--max-workers", type=int, default=1)
    p_wb.add_argument("--once", action="store_true")
    p_wb.add_argument("--iris-bin", default="iris")
    p_wb.add_argument("--wait", action="store_true")
    p_wb.add_argument("--dry-run", action="store_true")

    p_gpu = sub.add_parser("submit-gpu")
    p_gpu.add_argument("--job-name", required=True)
    p_gpu.add_argument("--target-cluster", default="cw-rno2a")
    p_gpu.add_argument("--nproc-per-node", type=int, default=1)
    p_gpu.add_argument("--priority", default="batch")
    p_gpu.add_argument("--timeout-seconds", type=int, default=36000)
    p_gpu.add_argument("--use-torchrun", action="store_true")
    p_gpu.add_argument("--iris-bin", default="iris")
    p_gpu.add_argument("--no-wait", action="store_true")
    p_gpu.add_argument("--dry-run", action="store_true")
    p_gpu.add_argument("module_and_args", nargs=argparse.REMAINDER)

    args = parser.parse_args()
    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    lock_sha = compute_lock_sha256(repo_root / "pipelines" / "issue-628" / "uv.lock")
    source_sha = compute_staged_source_sha256(repo_root)

    if args.cmd == "submit-pod":
        argv = build_worker_pod_submit_argv(
            job_name=args.job_name,
            pod_id=args.pod_id,
            bus_root=args.bus_root,
            target_cluster=args.target_cluster,
            priority=args.priority,
            num_slots=args.num_slots,
            timeout_seconds=args.timeout_seconds,
            drain_after_seconds=args.drain_after_seconds,
            idle_exit_seconds=args.idle_exit_seconds,
            git_sha=git_sha,
            lock_sha=lock_sha,
            source_sha=source_sha,
            iris_bin=args.iris_bin,
            no_wait=not args.wait,
        )
    elif args.cmd == "submit-uploader":
        argv = build_wandb_uploader_submit_argv(
            job_name=args.job_name,
            bus_root=args.bus_root,
            target_cluster=args.target_cluster,
            max_workers=args.max_workers,
            once=args.once,
            git_sha=git_sha,
            lock_sha=lock_sha,
            source_sha=source_sha,
            iris_bin=args.iris_bin,
            no_wait=not args.wait,
        )
    else:
        extra = [a for a in args.module_and_args if a != "--"]
        argv = build_gpu_task_submit_argv(
            job_name=args.job_name,
            target_cluster=args.target_cluster,
            nproc_per_node=args.nproc_per_node,
            priority=args.priority,
            module_and_args=extra,
            timeout_seconds=args.timeout_seconds,
            use_torchrun=args.use_torchrun,
            git_sha=git_sha,
            lock_sha=lock_sha,
            source_sha=source_sha,
            iris_bin=args.iris_bin,
            no_wait=args.no_wait,
        )

    if args.dry_run:
        print(" ".join(shlex.quote(a) for a in argv))
        return
    raise SystemExit(subprocess.call(argv, cwd=repo_root))


if __name__ == "__main__":
    main()
