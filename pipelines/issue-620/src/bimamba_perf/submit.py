"""Iris gang launcher (1-node or multi-node) and OpenBao-only submission helper."""

import argparse
import hashlib
import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

C_INCLUDE_PYTHON313 = "/uv/cache/python/cpython-3.13-linux-x86_64-gnu/include/python3.13"
DEFAULT_WANDB_SECRET_REF = "secret/tasks/users/me/wandb"
_LOOPBACK_HOSTS = frozenset({"", "127.0.0.1", "localhost", "::1"})


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("0.0.0.0", 0))
        return int(sock.getsockname()[1])


def compute_staged_source_sha256(repo_root: Path) -> str:
    """Compute a deterministic SHA-256 over staged src, pipeline, and bundled test files."""
    h = hashlib.sha256()
    roots = (
        repo_root / "src" / "marin_dna",
        repo_root / "pipelines" / "issue-620" / "src",
        repo_root / "tests",
    )
    candidates: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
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
            if p.suffix == ".py":
                candidates.append(p)
    for rel_file in (
        "pipelines/issue-620/pyproject.toml",
        "pipelines/issue-620/uv.lock",
        "pipelines/issue-620/.python-version",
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


def resolve_gang_coordination(
    *,
    expect_replicas: int,
    env: dict[str, str] | None = None,
) -> tuple[int, int, str]:
    """Validate Iris gang task count, task_attempt index, and routable task-0 address."""
    e = env if env is not None else dict(os.environ)
    raw_num_tasks = e.get("IRIS_NUM_TASKS")
    if expect_replicas > 1 and not raw_num_tasks:
        raise RuntimeError(
            f"Multi-node gang requires IRIS_NUM_TASKS={expect_replicas}, but env var is unset"
        )
    num_tasks = int(raw_num_tasks) if raw_num_tasks else 1
    if num_tasks != expect_replicas:
        raise RuntimeError(
            f"Expected {expect_replicas} Iris gang tasks, got IRIS_NUM_TASKS={num_tasks}"
        )

    advertise_host = e.get("IRIS_ADVERTISE_HOST", "").strip()
    if num_tasks > 1 and advertise_host in _LOOPBACK_HOSTS:
        raise RuntimeError(
            f"Multi-node Iris gang requires non-loopback IRIS_ADVERTISE_HOST, got {advertise_host!r}"
        )

    task_index = 0
    if num_tasks > 1:
        raw_task_id = e.get("IRIS_TASK_ID", "").strip()
        if not raw_task_id:
            raise RuntimeError("Multi-node gang requires IRIS_TASK_ID")
        from iris.client.client import iris_ctx
        from iris.cluster.types import TaskAttempt

        ctx = iris_ctx()
        if ctx.task_attempt is not None:
            task_index = int(ctx.task_attempt.task_id.task_index or 0)
        else:
            parsed = TaskAttempt.from_wire(raw_task_id)
            task_index = int(parsed.task_id.task_index or 0)
    return num_tasks, task_index, advertise_host


def resolve_master_endpoint_url(
    resolver: Any,
    *,
    endpoint_name: str = "torch-master",
    timeout_seconds: float = 300.0,
    poll_interval: float = 2.0,
) -> tuple[str, str]:
    """Resolve task-0 master host:port via locked Iris ResolvedEndpoint.url."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        resolved = resolver.resolve(endpoint_name)
        if resolved.endpoints:
            url = str(resolved.endpoints[0].url)
            if "://" in url:
                url = url.split("://", 1)[1]
            master_addr, master_port = url.rsplit(":", 1)
            return master_addr, master_port
        time.sleep(poll_interval)
    raise TimeoutError(f"Timed out resolving {endpoint_name!r} endpoint from Iris task 0")


def _ensure_python_include_path() -> None:
    """Ensure C_INCLUDE_PATH points to an existing Python.h directory for Triton JIT."""
    import sysconfig

    cur = os.environ.get("C_INCLUDE_PATH", "")
    if cur and any((Path(p) / "Python.h").is_file() for p in cur.split(":") if p):
        return
    inc = sysconfig.get_path("include")
    if inc and (Path(inc) / "Python.h").is_file():
        os.environ["C_INCLUDE_PATH"] = f"{inc}:{cur}" if cur else inc


def launch_inside_iris(
    runner_args: list[str],
    *,
    nproc_per_node: int = 8,
    expect_replicas: int = 1,
) -> int:
    """Launch torchrun (or resume orchestrator) across 1 or N Iris gang tasks."""
    os.environ.setdefault("C_INCLUDE_PATH", C_INCLUDE_PYTHON313)
    _ensure_python_include_path()
    num_tasks, task_index, advertise_host = resolve_gang_coordination(
        expect_replicas=expect_replicas
    )

    if num_tasks == 1 and "resume_test" in runner_args:
        cmd = [
            sys.executable,
            "-m",
            "bimamba_perf.runner",
            "--nproc-per-node",
            str(nproc_per_node),
            *runner_args,
        ]
        return subprocess.call(cmd)

    if num_tasks == 1:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={nproc_per_node}",
            "-m",
            "bimamba_perf.runner",
            *runner_args,
        ]
        return subprocess.call(cmd)

    from iris.client.client import iris_ctx

    ctx = iris_ctx()
    if task_index == 0:
        port = _free_port()
        with ctx.registry.registered("torch-master", f"{advertise_host}:{port}"):
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nnodes={num_tasks}",
                f"--nproc_per_node={nproc_per_node}",
                "--node_rank=0",
                f"--master_addr={advertise_host}",
                f"--master_port={port}",
                "-m",
                "bimamba_perf.runner",
                *runner_args,
            ]
            return subprocess.call(cmd)

    master_addr, master_port = resolve_master_endpoint_url(ctx.resolver)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nnodes={num_tasks}",
        f"--nproc_per_node={nproc_per_node}",
        f"--node_rank={task_index}",
        f"--master_addr={master_addr}",
        f"--master_port={master_port}",
        "-m",
        "bimamba_perf.runner",
        *runner_args,
    ]
    return subprocess.call(cmd)


def compute_lock_sha256(lock_path: Path) -> str:
    """Return SHA-256 hex digest of pipelines/issue-620/uv.lock."""
    return hashlib.sha256(lock_path.read_bytes()).hexdigest()


def build_iris_submit_argv(
    *,
    job_name: str,
    target_cluster: str,
    replicas: int,
    nproc_per_node: int,
    runner_args: list[str],
    git_sha: str,
    lock_sha256: str,
    source_sha256: str,
    timeout_seconds: int = 1800,
    termination_grace_seconds: int | None = None,
    offline_uv: bool = False,
    wandb_secret_ref: str | None = None,
    iris_bin: str = "iris",
    no_wait: bool = False,
) -> list[str]:
    """Build exact locked `iris --cluster=marin job run` command line (OpenBao-only W&B)."""
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")

    uses_wandb = "--enable-wandb" in runner_args
    resolved_secret_ref = wandb_secret_ref
    if uses_wandb and not resolved_secret_ref:
        resolved_secret_ref = DEFAULT_WANDB_SECRET_REF

    uv_flags = "--locked --offline" if offline_uv else "--locked"
    py_flags = "--python-preference only-managed"
    inner_args = " ".join(shlex.quote(a) for a in runner_args)
    if nproc_per_node == 1 and replicas == 1:
        exec_cmd = f"uv run {uv_flags} {py_flags} python -m bimamba_perf.runner {inner_args}"
    else:
        exec_cmd = (
            f"uv run {uv_flags} {py_flags} python -m bimamba_perf.submit launch-gang "
            f"--nproc-per-node {nproc_per_node} --expect-replicas {replicas} "
            f"-- {inner_args}"
        )

    bash_cmd = (
        "set -euo pipefail; "
        f"export C_INCLUDE_PATH={C_INCLUDE_PYTHON313}; "
        f"export MARIN_GIT_SHA={git_sha}; "
        f"export MARIN_EXPECTED_LOCK_SHA256={lock_sha256}; "
        f"export MARIN_EXPECTED_SOURCE_SHA256={source_sha256}; "
        "export MARIN_REQUIRE_STAGED_DIGEST=1; "
        "export WANDB_BASE_URL=https://api.forge.coreweave.com; "
        "cd pipelines/issue-620; "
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
        str(replicas),
        "--cpu",
        "32" if nproc_per_node == 8 else "8",
        "--memory",
        "256GB" if nproc_per_node == 8 else "64GB",
        "--disk",
        "256GB" if nproc_per_node == 8 else "128GB",
        "--timeout",
        str(timeout_seconds),
        "--enable-extra-resources",
        "--no-sync",
        "--secret-behavior",
        "isolate",
        "--include",
        "tests/**/*.py",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    if uses_wandb:
        assert resolved_secret_ref is not None
        argv.extend(
            [
                "--secret-ref",
                resolved_secret_ref,
                "--egress-allow",
                "api.forge.coreweave.com",
                "--egress-allow",
                "forge.coreweave.com",
            ]
        )
    if termination_grace_seconds is not None:
        argv.extend(["--termination-grace", str(termination_grace_seconds)])
    elif "resume_test" in runner_args:
        argv.extend(["--termination-grace", "300"])
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def main() -> None:
    parser = argparse.ArgumentParser(description="Iris submission and gang launcher")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_gang = sub.add_parser("launch-gang")
    p_gang.add_argument("--nproc-per-node", type=int, default=8)
    p_gang.add_argument("--expect-replicas", type=int, default=1)
    p_gang.add_argument("runner_args", nargs=argparse.REMAINDER)

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--job-name", required=True)
    p_sub.add_argument("--target-cluster", default="cw-us-east-02a")
    p_sub.add_argument("--replicas", type=int, default=1)
    p_sub.add_argument("--nproc-per-node", type=int, default=8)
    p_sub.add_argument("--timeout-seconds", type=int, default=1800)
    p_sub.add_argument("--termination-grace-seconds", type=int, default=None)
    p_sub.add_argument("--offline-uv", action="store_true")
    p_sub.add_argument("--wandb-secret-ref", default=DEFAULT_WANDB_SECRET_REF)
    p_sub.add_argument("--iris-bin", default="iris")
    p_sub.add_argument("--no-wait", action="store_true")
    p_sub.add_argument("--dry-run", action="store_true")
    p_sub.add_argument("runner_args", nargs=argparse.REMAINDER)

    args = parser.parse_args()
    extra = [a for a in args.runner_args if a != "--"]
    if args.subcmd == "launch-gang":
        raise SystemExit(
            launch_inside_iris(
                extra,
                nproc_per_node=args.nproc_per_node,
                expect_replicas=args.expect_replicas,
            )
        )

    repo_root = Path(__file__).resolve().parents[4]
    git_sha = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        .decode("utf-8")
        .strip()
    )
    lock_sha = compute_lock_sha256(repo_root / "pipelines" / "issue-620" / "uv.lock")
    source_sha = compute_staged_source_sha256(repo_root)
    argv = build_iris_submit_argv(
        job_name=args.job_name,
        target_cluster=args.target_cluster,
        replicas=args.replicas,
        nproc_per_node=args.nproc_per_node,
        runner_args=extra,
        git_sha=git_sha,
        lock_sha256=lock_sha,
        source_sha256=source_sha,
        timeout_seconds=args.timeout_seconds,
        termination_grace_seconds=args.termination_grace_seconds,
        offline_uv=args.offline_uv,
        wandb_secret_ref=args.wandb_secret_ref,
        iris_bin=args.iris_bin,
        no_wait=args.no_wait,
    )
    if args.dry_run:
        print(" ".join(argv))
        return
    raise SystemExit(subprocess.call(argv, cwd=repo_root))


if __name__ == "__main__":
    main()
