"""Test MMseqs2 synthetic sanity checks against the staged static binary."""

from __future__ import annotations

from pathlib import Path

import pytest

from og2_decontam.mmseqs_runner import resolve_mmseqs_binary, run_synthetic_sanity_tests

DEFAULT_LOCAL_MMSEQS = Path("/tmp/og2-mmseqs-pilot/bin/mmseqs")


@pytest.mark.mmseqs
def test_mmseqs_synthetic_sanity_checks_pass(tmp_path: Path) -> None:
    if not DEFAULT_LOCAL_MMSEQS.exists():
        pytest.skip(f"Local MMseqs2 binary not present at {DEFAULT_LOCAL_MMSEQS}")
    mmseqs = resolve_mmseqs_binary(DEFAULT_LOCAL_MMSEQS)
    checks = run_synthetic_sanity_tests(mmseqs, tmp_path, threads=2)
    assert all(checks.values())
