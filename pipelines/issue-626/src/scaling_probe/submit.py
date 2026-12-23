"""Iris submission and multi-GPU launcher for Issue #626 scaling probe."""

import argparse
import hashlib
import os
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path

C_INCLUDE_PYTHON313 = "/uv/cache/python/cpython-3.13-linux-x86_64-gnu/include/python3.13"
DEFAULT_WANDB_SECRET_REF = "secret/tasks/users/me/wandb"

_RESOURCES_BY_GPUS: dict[int, tuple[int, str, str]] = {
    1: (8, "64GB", "128GB"),
    2: (16, "128GB", "192GB"),
    4: (24, "192GB", "256GB"),
    8: (32, "256GB", "256GB"),
}


def compute_lock_sha256(lock_path: Path) -> str:
    """Return SHA-256 hex digest of pipelines/issue-626/uv.lock."""
    return hashlib.sha256(lock_path.read_bytes()).hexdigest()


def compute_staged_source_sha256(repo_root: Path) -> str:
    """Compute a deterministic SHA-256 over staged src/marin_dna and pipelines/issue-626."""
    h = hashlib.sha256()
    roots = (
        repo_root / "src" / "marin_dna",
        repo_root / "pipelines" / "issue-626" / "src",
    )
    candidates: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*.py"):
            if not p.is_file():
                continue
            rel = p.relative_to(repo_root).as_posix()
            if (
                "/__pycache__/" in rel
                or "/.venv/" in rel
                or "/.pytest_cache/" in rel
                or "/.mypy_cache/" in rel
            ):
                continue
            candidates.append(p)
    for rel_file in (
        "pipelines/issue-626/pyproject.toml",
        "pipelines/issue-626/uv.lock",
        "pipelines/issue-626/.python-version",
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


def _ensure_python_include_path() -> None:
    """Ensure C_INCLUDE_PATH points to an existing Python.h directory for Triton JIT."""
    cur = os.environ.get("C_INCLUDE_PATH", "")
    if cur and any((Path(p) / "Python.h").is_file() for p in cur.split(":") if p):
        return
    inc = sysconfig.get_path("include")
    if inc and (Path(inc) / "Python.h").is_file():
        os.environ["C_INCLUDE_PATH"] = f"{inc}:{cur}" if cur else inc


def launch_local(runner_args: list[str], *, nproc_per_node: int = 1) -> int:
    """Launch scaling_probe.runner directly (1 GPU) or via torchrun (2/4/8 GPUs)."""
    os.environ.setdefault("C_INCLUDE_PATH", C_INCLUDE_PYTHON313)
    _ensure_python_include_path()
    if nproc_per_node <= 1:
        cmd = [sys.executable, "-m", "scaling_probe.runner", *runner_args]
    else:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={nproc_per_node}",
            "-m",
            "scaling_probe.runner",
            *runner_args,
        ]
    return subprocess.call(cmd)


def build_iris_submit_argv(
    *,
    job_name: str,
    target_cluster: str,
    nproc_per_node: int,
    runner_args: list[str],
    git_sha: str,
    lock_sha256: str,
    source_sha256: str,
    timeout_seconds: int = 18000,
    termination_grace_seconds: int = 300,
    wandb_secret_ref: str = DEFAULT_WANDB_SECRET_REF,
    iris_bin: str = "iris",
    no_wait: bool = False,
) -> list[str]:
    """Build exact locked `iris --cluster=marin job run` command line (OpenBao-only)."""
    if nproc_per_node not in _RESOURCES_BY_GPUS:
        raise ValueError(
            f"Unsupported nproc_per_node={nproc_per_node}; expected one of {sorted(_RESOURCES_BY_GPUS)}"
        )
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")

    cpus, memory, disk = _RESOURCES_BY_GPUS[nproc_per_node]
    uses_wandb = "--enable-wandb" in runner_args
    inner_args = " ".join(shlex.quote(a) for a in runner_args)
    exec_cmd = (
        "uv run --locked --python-preference only-managed "
        f"python -m scaling_probe.submit launch-local --nproc-per-node {nproc_per_node} "
        f"-- {inner_args}"
    )

    bash_cmd = (
        "set -euo pipefail; "
        f"export C_INCLUDE_PATH={shlex.quote(C_INCLUDE_PYTHON313)}; "
        f"export MARIN_GIT_SHA={shlex.quote(git_sha)}; "
        f"export MARIN_EXPECTED_LOCK_SHA256={shlex.quote(lock_sha256)}; "
        f"export MARIN_EXPECTED_SOURCE_SHA256={shlex.quote(source_sha256)}; "
        "export MARIN_REQUIRE_STAGED_DIGEST=1; "
        "export WANDB_BASE_URL=https://api.forge.coreweave.com; "
        "cd pipelines/issue-626; "
        f"{exec_cmd}"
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
        str(termination_grace_seconds),
        "--enable-extra-resources",
        "--no-sync",
        "--secret-behavior",
        "isolate",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    if uses_wandb:
        argv.extend(
            [
                "--secret-ref",
                wandb_secret_ref,
                "--egress-allow",
                "api.forge.coreweave.com",
                "--egress-allow",
                "forge.coreweave.com",
            ]
        )
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def main() -> None:
    parser = argparse.ArgumentParser(description="Iris submission and local launcher")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_loc = sub.add_parser("launch-local")
    p_loc.add_argument("--nproc-per-node", type=int, default=1)
    p_loc.add_argument("runner_args", nargs=argparse.REMAINDER)

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--job-name", required=True)
    p_sub.add_argument("--target-cluster", default="cw-us-east-02a")
    p_sub.add_argument("--nproc-per-node", type=int, default=1)
    p_sub.add_argument("--timeout-seconds", type=int, default=18000)
    p_sub.add_argument("--termination-grace-seconds", type=int, default=300)
    p_sub.add_argument("--wandb-secret-ref", default=DEFAULT_WANDB_SECRET_REF)
    p_sub.add_argument("--iris-bin", default="iris")
    p_sub.add_argument("--no-wait", action="store_true")
    p_sub.add_argument("--dry-run", action="store_true")
    p_sub.add_argument("runner_args", nargs=argparse.REMAINDER)

    args = parser.parse_args()
    extra = [a for a in args.runner_args if a != "--"]
    if args.subcmd == "launch-local":
        raise SystemExit(launch_local(extra, nproc_per_node=args.nproc_per_node))

    repo_root = Path(__file__).resolve().parents[4]
    git_sha = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        .decode("utf-8")
        .strip()
    )
    lock_sha = compute_lock_sha256(repo_root / "pipelines" / "issue-626" / "uv.lock")
    source_sha = compute_staged_source_sha256(repo_root)
    argv = build_iris_submit_argv(
        job_name=args.job_name,
        target_cluster=args.target_cluster,
        nproc_per_node=args.nproc_per_node,
        runner_args=extra,
        git_sha=git_sha,
        lock_sha256=lock_sha,
        source_sha256=source_sha,
        timeout_seconds=args.timeout_seconds,
        termination_grace_seconds=args.termination_grace_seconds,
        wandb_secret_ref=args.wandb_secret_ref,
        iris_bin=args.iris_bin,
        no_wait=args.no_wait,
    )
    if args.dry_run:
        print(" ".join(shlex.quote(a) for a in argv))
        return
    raise SystemExit(subprocess.call(argv, cwd=repo_root))


if __name__ == "__main__":
    main()
