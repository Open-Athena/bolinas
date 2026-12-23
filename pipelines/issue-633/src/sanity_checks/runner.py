"""CLI entry point for running the 14-check Bi-Mamba-2 MoE sanity suite (Issue #633)."""

import argparse
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from sanity_checks.config import (
    PINNED_EVAL_SEED,
    PINNED_TOTAL_STEPS,
    PINNED_TRAIN_PREFIX,
    PINNED_VAL_PREFIX,
)
from sanity_checks.scorecard import (
    build_scorecard_summary,
    compute_check_3_2_receipt,
    load_json,
    render_scorecard_markdown,
    write_json,
    write_receipt,
)


def _upload_dir_to_s3(local_dir: Path, s3_prefix: str) -> None:
    if not s3_prefix.startswith("s3://"):
        return
    from rigging.filesystem.storage_path import StoragePath

    base = s3_prefix.rstrip("/")
    for path in sorted(local_dir.glob("*.json")):
        dst = StoragePath(f"{base}/{path.name}")
        dst.write_text(path.read_text(encoding="utf-8"))
        print(f"Uploaded {path.name} -> {base}/{path.name}", flush=True)


def _safe_run(name: str, fn: Any, output_dir: Path, s3_out: str | None) -> dict[str, Any]:
    """Run a single check non-haltingly, recording exceptions as structured failure receipts."""
    t0 = time.perf_counter()
    print(f"=== Running check {name} ===", flush=True)
    try:
        receipt = fn()
    except Exception as exc:  # noqa: BLE001 - non-halting baseline pass must record every check
        import traceback

        from sanity_checks.config import CheckReceipt

        tb = traceback.format_exc()
        print(f"[ERROR] check {name} raised {type(exc).__name__}: {exc}\n{tb}", flush=True)
        receipt = CheckReceipt(
            check_id=name,
            title=f"Check {name} (runtime error)",
            passed=False,
            summary=f"{type(exc).__name__}: {exc}",
            thresholds={},
            metrics={"exception_type": type(exc).__name__, "traceback": tb},
        )
    elapsed = time.perf_counter() - t0
    out_path = write_receipt(receipt, output_dir)
    print(
        f"=== Check {name}: {'PASS' if receipt.passed else 'FAIL'} ({elapsed:.1f}s) -> {out_path.name} | {receipt.summary} ===",
        flush=True,
    )
    if s3_out:
        from rigging.filesystem.storage_path import StoragePath

        dst = StoragePath(f"{s3_out.rstrip('/')}/{out_path.name}")
        dst.write_text(out_path.read_text(encoding="utf-8"))
    return {"check_id": receipt.check_id, "passed": receipt.passed, "elapsed_s": elapsed}


def _default_cache_dir() -> str:
    return str(Path(tempfile.gettempdir()) / "marin_dna_issue633_rg_cache")


def _run_fast_checks(output_dir: Path, s3_out: str | None, cache_dir: str) -> list[dict[str, Any]]:
    from sanity_checks.dna_checks import run_check_4_3
    from sanity_checks.plumbing import (
        run_check_1_1,
        run_check_1_2,
        run_check_1_3,
        run_check_1_4,
        run_check_1_5,
    )
    from sanity_checks.ssm_probes import run_check_2_1, run_check_2_2

    results: list[dict[str, Any]] = []
    for cid, fn in (
        ("1.1", lambda: run_check_1_1(cache_dir=cache_dir)),
        ("1.2", lambda: run_check_1_2(cache_dir=cache_dir)),
        ("1.3", lambda: run_check_1_3(cache_dir=cache_dir)),
        ("1.4", lambda: run_check_1_4(cache_dir=cache_dir)),
        ("1.5", lambda: run_check_1_5(cache_dir=cache_dir)),
        ("2.1", run_check_2_1),
        ("2.2", run_check_2_2),
        ("4.3", run_check_4_3),
    ):
        results.append(_safe_run(cid, fn, output_dir, s3_out))
    return results


def _run_train_job(
    *,
    run_name: str,
    output_dir: Path,
    s3_out: str | None,
    cache_dir: str,
    total_steps: int,
    grad_accum_steps: int,
    with_muonh_evals: bool,
    kmer_fit_steps: int,
    val_max_windows_per_stratum: int | None,
) -> None:
    from marin_dna.training.validation import load_decontaminated_validation_dataset
    from marin_dna.training.validation_config import ValidationConfig

    from sanity_checks.dna_checks import run_check_4_1, run_check_4_2, run_check_4_4
    from sanity_checks.moe_runs import run_reference_training
    from sanity_checks.ssm_probes import run_check_2_3

    val_ds = load_decontaminated_validation_dataset(
        ValidationConfig(
            data_prefix=PINNED_VAL_PREFIX,
            eval_seed=PINNED_EVAL_SEED,
            max_windows_per_stratum=val_max_windows_per_stratum,
        )
    )
    print(f"Loaded decontam-v1 validation dataset: {len(val_ds.windows)} windows", flush=True)

    model, runtime, summary, val_report = run_reference_training(
        run_name=run_name,
        total_steps=total_steps,
        grad_accum_steps=grad_accum_steps,
        train_prefix=PINNED_TRAIN_PREFIX,
        val_dataset=val_ds,
        cache_dir=cache_dir,
        eval_batch_size=16,
    )
    run_path = write_json(summary, output_dir / f"run_{run_name}.json")
    print(f"Saved {run_path}", flush=True)
    if s3_out:
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(f"{s3_out.rstrip('/')}/{run_path.name}").write_text(
            run_path.read_text(encoding="utf-8")
        )

    if with_muonh_evals and run_name == "muonh":
        assert val_report is not None
        val_mask_split = summary.get("val_mask_split")
        _safe_run(
            "2.3",
            lambda: run_check_2_3(
                model,
                runtime,
                val_ds,
                full_report=val_report,
                full_mask_split=val_mask_split,
            ),
            output_dir,
            s3_out,
        )
        _safe_run(
            "4.1",
            lambda: run_check_4_1(
                runtime,
                val_ds,
                train_prefix=PINNED_TRAIN_PREFIX,
                fit_steps=kmer_fit_steps,
                cache_dir=cache_dir,
                model_eval=val_mask_split,
            ),
            output_dir,
            s3_out,
        )
        _safe_run(
            "4.2",
            lambda: run_check_4_2(runtime, val_ds),
            output_dir,
            s3_out,
        )
        _safe_run(
            "4.4",
            lambda: run_check_4_4(
                runtime,
                val_ds,
                train_prefix=PINNED_TRAIN_PREFIX,
                cache_dir=cache_dir,
            ),
            output_dir,
            s3_out,
        )


def _aggregate_evidence(output_dir: Path, s3_out: str | None) -> None:
    from sanity_checks.moe_runs import compute_check_3_1_receipt

    muonh_path = output_dir / "run_muonh.json"
    adamh_path = output_dir / "run_adamh.json"
    frozen_path = output_dir / "run_muonh_frozen.json"

    if muonh_path.exists() and adamh_path.exists():
        m_data = load_json(muonh_path)
        a_data = load_json(adamh_path)
        r31 = compute_check_3_1_receipt(m_data["qb_tail_health"], a_data["qb_tail_health"])
        write_receipt(r31, output_dir)
        print(f"Wrote check_3_1.json: {'PASS' if r31.passed else 'FAIL'} | {r31.summary}", flush=True)

    if muonh_path.exists() and frozen_path.exists():
        m_data = load_json(muonh_path)
        f_data = load_json(frozen_path)
        r32 = compute_check_3_2_receipt(m_data["val_report"], f_data["val_report"])
        write_receipt(r32, output_dir)
        print(f"Wrote check_3_2.json: {'PASS' if r32.passed else 'FAIL'} | {r32.summary}", flush=True)

    scorecard = build_scorecard_summary(output_dir)
    write_json(scorecard, output_dir / "scorecard.json")
    md = render_scorecard_markdown(scorecard)
    (output_dir / "scorecard.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    if s3_out:
        _upload_dir_to_s3(output_dir, s3_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bi-Mamba-2 MoE sanity check suite (#633)")
    parser.add_argument(
        "--mode",
        choices=("fast", "check_2_1", "train", "fast_and_muonh", "all", "aggregate"),
        required=True,
    )
    parser.add_argument("--run-name", choices=("muonh", "adamh", "muonh_frozen"), default="muonh")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--s3-output-prefix", default=None)
    parser.add_argument("--total-steps", type=int, default=PINNED_TOTAL_STEPS)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--kmer-fit-steps", type=int, default=1000)
    parser.add_argument("--val-max-windows-per-stratum", type=int, default=None)
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    cache_dir = args.cache_dir or _default_cache_dir()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("fast", "check_2_1", "fast_and_muonh", "train", "all"):
        import torch

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        print(
            f"Starting mode={args.mode} device={gpu_name} pid={os.getpid()} "
            f"out={args.output_dir} s3={args.s3_output_prefix}",
            flush=True,
        )

    if args.mode == "fast":
        _run_fast_checks(args.output_dir, args.s3_output_prefix, cache_dir)
    elif args.mode == "check_2_1":
        from sanity_checks.ssm_probes import run_check_2_1

        _safe_run("2.1", run_check_2_1, args.output_dir, args.s3_output_prefix)
    elif args.mode == "train":
        _run_train_job(
            run_name=args.run_name,
            output_dir=args.output_dir,
            s3_out=args.s3_output_prefix,
            cache_dir=cache_dir,
            total_steps=args.total_steps,
            grad_accum_steps=args.grad_accum_steps,
            with_muonh_evals=(args.run_name == "muonh"),
            kmer_fit_steps=args.kmer_fit_steps,
            val_max_windows_per_stratum=args.val_max_windows_per_stratum,
        )
    elif args.mode == "fast_and_muonh":
        _run_fast_checks(args.output_dir, args.s3_output_prefix, cache_dir)
        _run_train_job(
            run_name="muonh",
            output_dir=args.output_dir,
            s3_out=args.s3_output_prefix,
            cache_dir=cache_dir,
            total_steps=args.total_steps,
            grad_accum_steps=args.grad_accum_steps,
            with_muonh_evals=True,
            kmer_fit_steps=args.kmer_fit_steps,
            val_max_windows_per_stratum=args.val_max_windows_per_stratum,
        )
    elif args.mode == "all":
        _run_fast_checks(args.output_dir, args.s3_output_prefix, cache_dir)
        for rn in ("muonh", "adamh", "muonh_frozen"):
            _run_train_job(
                run_name=rn,
                output_dir=args.output_dir,
                s3_out=args.s3_output_prefix,
                cache_dir=cache_dir,
                total_steps=args.total_steps,
                grad_accum_steps=args.grad_accum_steps,
                with_muonh_evals=(rn == "muonh"),
                kmer_fit_steps=args.kmer_fit_steps,
                val_max_windows_per_stratum=args.val_max_windows_per_stratum,
            )
        _aggregate_evidence(args.output_dir, args.s3_output_prefix)
    elif args.mode == "aggregate":
        _aggregate_evidence(args.output_dir, args.s3_output_prefix)


if __name__ == "__main__":
    main()
