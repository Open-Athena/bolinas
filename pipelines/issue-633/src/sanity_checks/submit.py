"""Iris H100 batch job submission helper for Issue #633 sanity checks."""

import argparse
import shlex
import subprocess
from pathlib import Path

C_INCLUDE_PYTHON313 = "/uv/cache/python/cpython-3.13-linux-x86_64-gnu/include/python3.13"


def build_iris_argv(
    *,
    job_name: str,
    target_cluster: str,
    timeout_seconds: int,
    bash_body: str,
    use_uvx_iris: bool = True,
    no_wait: bool = False,
) -> list[str]:
    """Build an Iris batch 1x H100 job argv (--user eczech --priority batch)."""
    setup = (
        "set -euo pipefail\n"
        f'if [[ -d "{C_INCLUDE_PYTHON313}" ]]; then\n'
        f'  export C_INCLUDE_PATH="{C_INCLUDE_PYTHON313}:${{C_INCLUDE_PATH:-}}"\n'
        "else\n"
        '  export C_INCLUDE_PATH="$(uv run --python 3.13 --python-preference only-managed python -c \'import sysconfig; print(sysconfig.get_path("include"))\'):${C_INCLUDE_PATH:-}"\n'
        "fi\n"
        "cd pipelines/issue-633\n"
        "uv sync --locked --group dev --python-preference only-managed\n"
        f"{bash_body}\n"
    )
    prefix = (
        [
            "uvx",
            "--from",
            "marin-iris==0.2.532.dev50603826217",
            "--with",
            "marin-finelog==0.2.101.dev50424389447",
            "--with",
            "httpx>=0.28.1,<1",
            "iris",
        ]
        if use_uvx_iris
        else ["iris"]
    )
    argv = [
        *prefix,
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
        "H100x1",
        "--cpu",
        "8",
        "--memory",
        "64GB",
        "--disk",
        "128GB",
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
        "pipelines/issue-633/pyproject.toml",
        "--include",
        "pipelines/issue-633/uv.lock",
        "--include",
        "pipelines/issue-633/.python-version",
        "--include",
        "pipelines/issue-633/src/**/*",
        "--include",
        "pipelines/issue-633/tests/**/*",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", setup])
    return argv


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit Issue #633 1x H100 sanity jobs")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--target-cluster", default="cw-us-east-02a")
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[4]
    extra = [a for a in args.runner_args if a != "--"]
    quoted = " ".join(shlex.quote(a) for a in extra)
    body = f"uv run --locked --no-sync python -m sanity_checks.runner {quoted}"
    argv = build_iris_argv(
        job_name=args.job_name,
        target_cluster=args.target_cluster,
        timeout_seconds=args.timeout_seconds,
        bash_body=body,
        no_wait=args.no_wait,
    )
    raise SystemExit(subprocess.call(argv, cwd=repo_root))


if __name__ == "__main__":
    main()
