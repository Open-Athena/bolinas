"""Iris H100 verification submission helper (batch priority, --user eczech)."""

import argparse
import shlex
import subprocess
from pathlib import Path

C_INCLUDE_PYTHON313 = "/uv/cache/python/cpython-3.13-linux-x86_64-gnu/include/python3.13"


def build_iris_gpu_argv(
    *,
    job_name: str,
    target_cluster: str,
    nproc_per_node: int,
    timeout_seconds: int,
    bash_body: str,
    iris_bin: str = "iris",
    no_wait: bool = False,
) -> list[str]:
    """Build an Iris batch GPU job argv for H100 verification on target_cluster."""
    setup = (
        "set -euo pipefail\n"
        f'if [[ -d "{C_INCLUDE_PYTHON313}" ]]; then\n'
        f'  export C_INCLUDE_PATH="{C_INCLUDE_PYTHON313}:${{C_INCLUDE_PATH:-}}"\n'
        "else\n"
        '  export C_INCLUDE_PATH="$(uv run --python 3.13 --python-preference only-managed python -c \'import sysconfig; print(sysconfig.get_path("include"))\'):${C_INCLUDE_PATH:-}"\n'
        "fi\n"
        "cd pipelines/issue-636/gpu_verify\n"
        "uv sync --locked --group dev --python-preference only-managed\n"
        f"{bash_body}\n"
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
        "--include",
        "src/**/*",
        "--include",
        "tests/**/*.py",
        "--include",
        "pyproject.toml",
        "--include",
        "pipelines/issue-636/gpu_verify/**/*",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", setup])
    return argv


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit PR #637 H100 verification jobs")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--target-cluster", default="cw-rno2a")
    parser.add_argument("--nproc-per-node", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--iris-bin", default="iris")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--run-pytest", action="store_true")
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)

    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[5]
    if args.run_pytest:
        body = "cd ../../.. && uv run --project pipelines/issue-636/gpu_verify --locked --no-sync pytest -q tests/models tests/training tests/backends"
    else:
        extra = [a for a in args.runner_args if a != "--"]
        quoted = " ".join(shlex.quote(a) for a in extra)
        body = f"uv run --locked --no-sync python -m h100_verify.runner {quoted}"

    argv = build_iris_gpu_argv(
        job_name=args.job_name,
        target_cluster=args.target_cluster,
        nproc_per_node=args.nproc_per_node,
        timeout_seconds=args.timeout_seconds,
        bash_body=body,
        iris_bin=args.iris_bin,
        no_wait=args.no_wait,
    )
    raise SystemExit(subprocess.call(argv, cwd=repo_root))


if __name__ == "__main__":
    main()
