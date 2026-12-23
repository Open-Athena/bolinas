"""End-to-end cross-region H100 verification runner for PR #637 / Issue #636."""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from marin_dna.backends.distributed import ParallelConfig
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    SsdBackendKind,
)
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec, medium_bimamba_moe_spec
from marin_dna.models.bimamba_moe.tokenization import EOS_TOKEN_ID, MLM_IGNORE_INDEX
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.data import (
    PHASE1_STRATA_IDS,
    PINNED_PHASE1_DATA_PREFIX,
    SequentialParquetSampler,
    VirtualTimeStratumScheduler,
    load_dataset_manifest,
    resolve_stratum_integer_weights,
    resolve_stratum_weights,
)
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.trainer import TrainRunConfig, run_training
from marin_dna.training.validation_config import (
    PHASE1_STRATA_TOKEN_SHARES,
    ValidationConfig,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_json(uri: str, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    if uri.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(uri).write_text(text)
        return
    p = Path(uri)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _summarize_profile(
    step_profile: list[dict[str, float]], *, skip_warmup: int = 5
) -> dict[str, Any]:
    rows = step_profile[skip_warmup:] if len(step_profile) > skip_warmup else step_profile
    io_ms = np.array([r["data_io_h2d_ms"] for r in rows], dtype=np.float64)
    tot_ms = np.array([r["total_bucketed_ms"] for r in rows], dtype=np.float64)
    peak_gb = max((r["peak_mem_gb"] for r in step_profile), default=0.0)
    return {
        "steps_measured": len(rows),
        "skip_warmup": skip_warmup,
        "data_io_h2d_ms": {
            "median": float(np.median(io_ms)),
            "p95": float(np.percentile(io_ms, 95)),
            "max": float(np.max(io_ms)),
            "mean": float(np.mean(io_ms)),
        },
        "total_bucketed_ms": {
            "median": float(np.median(tot_ms)),
            "p95": float(np.percentile(tot_ms, 95)),
            "max": float(np.max(tot_ms)),
            "mean": float(np.mean(tot_ms)),
        },
        "io_fraction_of_step_median": float(np.median(io_ms) / max(np.median(tot_ms), 1e-9)),
        "peak_mem_gb": float(peak_gb),
    }


def _triton_backend() -> BackendConfig:
    return BackendConfig(
        ssd=SsdBackendKind.TRITON,
        moe=MoeBackendKind.GROUPED_MM,
        conv=ConvBackendKind.TRITON,
        activation_checkpointing=False,
    )


def _model_spec(size: str) -> BiMamba2MoeSpec:
    if size == "medium":
        return medium_bimamba_moe_spec()
    if size == "small":
        return BiMamba2MoeSpec(
            hidden_size=512,
            num_hidden_layers=6,
            num_heads=16,
            head_dim=64,
            expand=2,
            d_state=128,
            ngroups=1,
            d_conv=4,
            chunk_size=128,
            num_experts=64,
            num_experts_per_token=4,
            moe_intermediate_size=256,
            shared_expert_intermediate_size=512,
        )
    raise ValueError(f"Unknown model size: {size!r}")


def _uniform_weights() -> dict[str, float]:
    return {s: 1.0 / float(len(PHASE1_STRATA_IDS)) for s in sorted(PHASE1_STRATA_IDS)}


def cmd_coverage(args: argparse.Namespace) -> None:
    """Verify full-epoch without-replacement coverage, shares, EOS masking, and real ncrna reads."""
    t0 = time.monotonic()
    info = load_dataset_manifest(
        args.data_prefix,
        require_phase1_strata=True,
        require_pinned_export=not args.no_require_pinned,
    )

    # 1. Default exported window shares match PHASE1_STRATA_TOKEN_SHARES (~3.1e-8)
    #    and finish epoch 0 simultaneously for all 9 strata at global_slot = sum(W_s).
    pub_shares = resolve_stratum_weights(
        info.eligible_strata,
        strata_windows=info.strata_windows,
    )
    max_share_diff = max(
        abs(pub_shares[s] - PHASE1_STRATA_TOKEN_SHARES[s]) for s in PHASE1_STRATA_IDS
    )
    assert max_share_diff < 1e-6, f"Published share mismatch: {max_share_diff}"

    # 2. Full single-pass without-replacement + wrap check on promoters (7,286 windows)
    #    and organelle (182,164 windows) under uniform 1/9 weights.
    active, int_w = resolve_stratum_integer_weights(
        info.eligible_strata,
        stratum_weights=_uniform_weights(),
        strata_windows=info.strata_windows,
    )
    sched = VirtualTimeStratumScheduler(active, int_w, info.strata_windows)
    prom_n = info.strata_windows["promoters"]
    # Visit 2 full epochs of promoters under uniform 1/9 (9 * 2 * prom_n slots).
    prom_seen_ep0: list[int] = []
    prom_seen_ep1: list[int] = []
    heap = sched.state_at(0)
    for _ in range(9 * 2 * prom_n):
        sid, wid, ep = sched.pop_next(heap)
        if sid == "promoters":
            if ep == 0:
                prom_seen_ep0.append(wid)
            elif ep == 1:
                prom_seen_ep1.append(wid)
    assert prom_seen_ep0 == list(range(prom_n))
    assert prom_seen_ep1 == list(range(prom_n))

    # Verify direct seek at start of promoters epoch 1 matches heap!
    seek_slot = 9 * prom_n
    assert sched.assignment_at(seek_slot) == sched.assignments_range(seek_slot, 1)[0]

    # Full single-pass without-replacement check on organelle (182,164 windows).
    org_n = info.strata_windows["organelle"]
    org_sched = VirtualTimeStratumScheduler(("organelle",), (1,), {"organelle": org_n})
    org_ep0 = [w for _s, w, e in org_sched.assignments_range(0, org_n) if e == 0]
    org_ep1 = [w for _s, w, e in org_sched.assignments_range(org_n, org_n) if e == 1]
    assert org_ep0 == list(range(org_n))
    assert org_ep1 == list(range(org_n))

    # 3. Verify real cross-region S3 reads across all 9 strata (uniform 1/9) never mask <eos>
    #    and verify fresh masking/RC across epoch wrap on promoters.
    sampler = SequentialParquetSampler(
        info.shards,
        global_batch_size=9,
        seed=42,
        seq_len=8192,
        stratum_weights=_uniform_weights(),
    )
    try:
        batch, _sh, strata_hit, asgns = sampler.sample_batch_with_meta(0, range(9))
        assert set(strata_hit) == PHASE1_STRATA_IDS
        eos_positions = batch.input_ids == EOS_TOKEN_ID
        eos_count = int(eos_positions.sum())
        assert eos_count > 0
        assert bool(np.all(batch.labels[eos_positions] == MLM_IGNORE_INDEX))
        assert [a.window_id for a in asgns] == [0] * 9
        assert [a.epoch for a in asgns] == [0] * 9

        # Fresh masking/RC on promoters epoch wrap (step = prom_n, slot for promoters).
        prom_idx = active.index("promoters")
        b_ep0 = sampler.sample_batch(0, [prom_idx])
        b_ep1, _sh1, _st1, a_ep1 = sampler.sample_batch_with_meta(prom_n, [prom_idx])
        assert a_ep1[0].stratum == "promoters"
        assert a_ep1[0].window_id == 0
        assert a_ep1[0].epoch == 1
        assert not np.array_equal(b_ep0.labels, b_ep1.labels)
    finally:
        sampler.close()

    # 4. Verify all ncrna shards (containing 5 uppercase 'I' inosine bytes) decode cleanly.
    ncrna_shards = [s for s in info.shards if s.stratum == "ncrna"]
    ncrna_sampler = SequentialParquetSampler(
        ncrna_shards,
        global_batch_size=1,
        seed=42,
        seq_len=8192,
        stratum_weights={"ncrna": 1.0},
    )
    try:
        # Read first & last window of every ncrna shard to verify cross-shard S3 reads + decode.
        for sh in ncrna_shards:
            b0 = ncrna_sampler.sample_batch(sh.window_id_start, [0])
            b1 = ncrna_sampler.sample_batch(sh.window_id_end - 1, [0])
            assert b0.input_ids.shape == (1, 8192)
            assert b1.input_ids.shape == (1, 8192)
            eos_m = b0.input_ids == EOS_TOKEN_ID
            assert bool(np.all(b0.labels[eos_m] == MLM_IGNORE_INDEX))
    finally:
        ncrna_sampler.close()

    # 5. Verify full published-mixture batch schedule emits all 9 strata without drift
    #    AND finishes epoch 0 simultaneously at exact W_s for all 9 strata!
    pub_active, pub_int_w = resolve_stratum_integer_weights(
        info.eligible_strata,
        strata_windows=info.strata_windows,
    )
    pub_sched = VirtualTimeStratumScheduler(pub_active, pub_int_w, info.strata_windows)
    full_epoch_counts = pub_sched._counts_before(info.total_windows)
    expected_full_epoch = [info.strata_windows[s] for s in pub_active]
    assert full_epoch_counts == expected_full_epoch, (
        f"Full-epoch count mismatch: {full_epoch_counts} != {expected_full_epoch}"
    )
    sample_n = 100_000
    pub_counts = Counter(s for s, _w, _e in pub_sched.assignments_range(0, sample_n))
    max_discrepancy = max(abs(pub_counts[s] - pub_shares[s] * sample_n) for s in PHASE1_STRATA_IDS)
    assert max_discrepancy < 1.0, f"Published schedule discrepancy >= 1: {max_discrepancy}"

    report = {
        "all_passed": True,
        "data_prefix": args.data_prefix,
        "manifest_canonical_sha256": info.manifest_canonical_sha256,
        "total_windows": info.total_windows,
        "total_shards": len(info.shards),
        "published_share_max_abs_diff_vs_val": float(max_share_diff),
        "full_epoch_simultaneous_exact": True,
        "full_epoch_counts": dict(zip(pub_active, full_epoch_counts, strict=True)),
        "published_100k_max_window_discrepancy": float(max_discrepancy),
        "published_100k_counts": dict(sorted(pub_counts.items())),
        "promoters_full_2epoch_exact": True,
        "promoters_windows": prom_n,
        "organelle_full_2epoch_exact": True,
        "organelle_windows": org_n,
        "eos_tokens_in_9stratum_step0": eos_count,
        "eos_never_masked": True,
        "promoters_epoch_wrap_fresh_mask": True,
        "ncrna_shards_checked": len(ncrna_shards),
        "duration_seconds": round(time.monotonic() - t0, 3),
    }
    _write_json(args.out_uri, report)
    print(json.dumps(report, indent=2), flush=True)


def _run_dist_train(args: argparse.Namespace) -> None:
    """Single torchrun worker entrypoint for distributed replay/mixtures/throughput."""
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))

    stratum_weights = _uniform_weights() if args.mixture == "uniform" else None
    ckpt_cfg = (
        CheckpointConfig(
            temporary_root=args.ckpt_root,
            temporary_every=args.ckpt_every,
            temporary_keep=2,
            save_final=False,
        )
        if args.ckpt_root
        else CheckpointConfig()
    )
    val_cfg = (
        ValidationConfig(
            eval_final=True,
            batch_size=8,
            max_windows_per_stratum=args.val_max_per_stratum,
        )
        if args.enable_val
        else None
    )

    with tempfile.TemporaryDirectory(prefix=f"pr637_{args.tag}_r{rank}_") as tmp_dir:
        metrics_path = Path(tmp_dir) / "metrics.jsonl"
        cfg = TrainRunConfig(
            model_spec=_model_spec(args.model_size),
            data_prefix=args.data_prefix,
            stratum_weights=stratum_weights,
            metrics_path=metrics_path,
            parallel=ParallelConfig(dp=args.dp, cp=args.cp, ep=args.ep),
            backend=_triton_backend(),
            optimizer=HyperballOptimizerConfig(kind=OptimizerKind.ADAMH, learning_rate=3e-4),
            checkpoint=ckpt_cfg,
            validation=val_cfg,
            seq_len=args.seq_len,
            global_batch_size=args.global_batch_size,
            total_steps=args.total_steps,
            max_steps_this_invocation=args.max_steps,
            seed=args.seed,
            prefetch_workers=args.prefetch_workers,
            prefetch_steps=args.prefetch_steps,
            data_cache_dir=args.data_cache_dir,
            bf16=True,
            record_replay_fingerprints=args.record_fingerprints,
            collect_step_profile=args.collect_profile,
            require_pinned_export=not args.no_require_pinned,
            git_sha=args.git_sha,
            gpu_type="H100_NVLINK_80GB",
        )
        res = run_training(cfg)

        gathered_fp: list[Any] = [None] * world_size
        if world_size > 1:
            dist.all_gather_object(gathered_fp, res["replay_fingerprints"])
        else:
            gathered_fp = [res["replay_fingerprints"]]

        if rank == 0:
            all_fps: list[dict[str, Any]] = []
            for part in gathered_fp:
                all_fps.extend(part)
            all_fps.sort(key=lambda r: (int(r["step"]), int(r["sample_idx"])))
            metric_rows = [
                json.loads(line)
                for line in metrics_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            out = {
                "tag": args.tag,
                "dp": args.dp,
                "cp": args.cp,
                "ep": args.ep,
                "mixture": args.mixture,
                "global_batch_size": args.global_batch_size,
                "seq_len": args.seq_len,
                "seed": args.seed,
                "start_step": res["start_step"],
                "final_step": res["final_step"],
                "loaded_checkpoint_step": res["loaded_checkpoint_step"],
                "manifest_canonical_sha256": res["manifest_canonical_sha256"],
                "stratum_weights": res["stratum_weights"],
                "touched_strata": res["touched_strata"],
                "touched_shards_count": len(res["touched_shards"]),
                "last_metrics": res["last_metrics"],
                "live_evals": res["live_evals"],
                "metric_rows": metric_rows,
                "profile_summary": (
                    _summarize_profile(res["step_profile"]) if args.collect_profile else None
                ),
                "step_profile": res["step_profile"] if args.collect_profile else [],
                "replay_fingerprints": all_fps,
            }
            Path(args.local_out).write_text(json.dumps(out), encoding="utf-8")

    if world_size > 1:
        dist.destroy_process_group()


def _launch_torchrun(
    *,
    nproc: int,
    tag: str,
    local_out: Path,
    extra: list[str],
    gpu_ids: str | None = None,
) -> dict[str, Any]:
    port = _free_port()
    env = dict(os.environ)
    if gpu_ids is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_ids
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={nproc}",
        f"--master_port={port}",
        "-m",
        "h100_verify.runner",
        "_dist",
        "--tag",
        tag,
        "--local-out",
        str(local_out),
        *extra,
    ]
    print(f"[launch:{tag}] {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, env=env)
    return json.loads(local_out.read_text(encoding="utf-8"))


def cmd_replay(args: argparse.Namespace) -> None:
    """Verify world-size invariance (1x1x1 vs 8x1x1 vs 2x4x1) and DCP resume replay."""
    with tempfile.TemporaryDirectory(prefix="pr637_replay_") as tmp:
        tmp_p = Path(tmp)
        cache_dir = str(tmp_p / "shared_cache")
        common = [
            "--model-size",
            "small",
            "--data-prefix",
            args.data_prefix,
            "--seq-len",
            "8192",
            "--global-batch-size",
            "8",
            "--seed",
            "42",
            "--data-cache-dir",
            cache_dir,
            "--record-fingerprints",
            "--git-sha",
            args.git_sha,
        ]
        if args.no_require_pinned:
            common.append("--no-require-pinned")

        r_1 = _launch_torchrun(
            nproc=1,
            tag="replay_dp1_cp1",
            local_out=tmp_p / "dp1.json",
            extra=[*common, "--dp", "1", "--cp", "1", "--ep", "1", "--total-steps", "4"],
            gpu_ids="0",
        )
        r_8 = _launch_torchrun(
            nproc=8,
            tag="replay_dp8_cp1_full",
            local_out=tmp_p / "dp8_full.json",
            extra=[
                *common,
                "--dp",
                "8",
                "--cp",
                "1",
                "--ep",
                "1",
                "--total-steps",
                "8",
            ],
        )
        r_cp4 = _launch_torchrun(
            nproc=8,
            tag="replay_dp2_cp4",
            local_out=tmp_p / "cp4.json",
            extra=[*common, "--dp", "2", "--cp", "4", "--ep", "1", "--total-steps", "4"],
        )

        # Save a mid-run DCP checkpoint at step 4, then resume cold from step 4 -> 8.
        _ = _launch_torchrun(
            nproc=8,
            tag="replay_dp8_cp1_part1",
            local_out=tmp_p / "dp8_part1.json",
            extra=[
                *common,
                "--dp",
                "8",
                "--cp",
                "1",
                "--ep",
                "1",
                "--total-steps",
                "8",
                "--max-steps",
                "4",
                "--ckpt-root",
                args.resume_ckpt_root,
                "--ckpt-every",
                "4",
            ],
        )

        # Resume from step 4 -> 8 (separate fresh cache dir to confirm cold S3 resume!).
        resume_part = _launch_torchrun(
            nproc=8,
            tag="replay_dp8_cp1_resumed",
            local_out=tmp_p / "dp8_resumed.json",
            extra=[
                "--model-size",
                "small",
                "--data-prefix",
                args.data_prefix,
                "--seq-len",
                "8192",
                "--global-batch-size",
                "8",
                "--seed",
                "42",
                "--data-cache-dir",
                str(tmp_p / "resume_cache"),
                "--record-fingerprints",
                "--git-sha",
                args.git_sha,
                "--dp",
                "8",
                "--cp",
                "1",
                "--ep",
                "1",
                "--total-steps",
                "8",
                "--ckpt-root",
                args.resume_ckpt_root,
                "--ckpt-every",
                "4",
                *(["--no-require-pinned"] if args.no_require_pinned else []),
            ],
        )

        fp_1 = r_1["replay_fingerprints"]
        fp_8_first4 = [r for r in r_8["replay_fingerprints"] if r["step"] < 4]
        fp_cp4 = r_cp4["replay_fingerprints"]
        assert fp_1 == fp_8_first4, "dp=1 vs dp=8 replay fingerprint mismatch!"
        assert fp_1 == fp_cp4, "dp=1 vs dp=2 cp=4 replay fingerprint mismatch!"

        fp_8_last4 = [r for r in r_8["replay_fingerprints"] if r["step"] >= 4]
        fp_resumed = resume_part["replay_fingerprints"]
        assert resume_part["loaded_checkpoint_step"] == 4
        assert fp_8_last4 == fp_resumed, "Uninterrupted vs resumed fingerprint mismatch!"

        loss_diffs = []
        for s in range(4, 8):
            l_full = float(r_8["metric_rows"][s]["train/loss"])
            l_res = float(resume_part["metric_rows"][s - 4]["train/loss"])
            loss_diffs.append(abs(l_full - l_res))

        report = {
            "all_passed": True,
            "data_prefix": args.data_prefix,
            "manifest_canonical_sha256": r_8["manifest_canonical_sha256"],
            "world_size_dp1_vs_dp8_exact": True,
            "world_size_dp1_vs_dp2cp4_exact": True,
            "fingerprints_compared_world_size": len(fp_1),
            "resume_loaded_step": resume_part["loaded_checkpoint_step"],
            "resume_checkpoint_root": args.resume_ckpt_root,
            "resume_fingerprints_exact": True,
            "fingerprints_compared_resume": len(fp_resumed),
            "resume_step_loss_max_abs_diff": float(max(loss_diffs)),
            "resume_step_loss_diffs": loss_diffs,
        }
        _write_json(args.out_uri, report)
        print(json.dumps(report, indent=2), flush=True)


def cmd_mixtures_and_throughput(args: argparse.Namespace) -> None:
    """Run published vs uniform 1/9 mixtures (8xH100) + standalone throughput + 8-way 1xH100."""
    with tempfile.TemporaryDirectory(prefix="pr637_mix_") as tmp:
        tmp_p = Path(tmp)
        common = [
            "--data-prefix",
            args.data_prefix,
            "--seq-len",
            "8192",
            "--global-batch-size",
            "8",
            "--seed",
            "42",
            "--dp",
            "8",
            "--cp",
            "1",
            "--ep",
            "8",
            "--collect-profile",
            "--record-fingerprints",
            "--git-sha",
            args.git_sha,
        ]
        if args.no_require_pinned:
            common.append("--no-require-pinned")

        pub = _launch_torchrun(
            nproc=8,
            tag="mix_published_8h100",
            local_out=tmp_p / "pub.json",
            extra=[
                *common,
                "--mixture",
                "published",
                "--total-steps",
                str(args.steps),
                "--data-cache-dir",
                str(tmp_p / "cache_pub"),
                "--enable-val",
                "--val-max-per-stratum",
                "16",
            ],
        )
        uni = _launch_torchrun(
            nproc=8,
            tag="mix_uniform_8h100",
            local_out=tmp_p / "uni.json",
            extra=[
                *common,
                "--mixture",
                "uniform",
                "--total-steps",
                str(args.steps),
                "--data-cache-dir",
                str(tmp_p / "cache_uni"),
                "--enable-val",
                "--val-max-per-stratum",
                "16",
            ],
        )

        # 8-way concurrent single-GPU runs (distinct seeds AND independent per-GPU cache dirs
        # so all 8 GPUs genuinely stress concurrent cross-region S3 throughput).
        procs: list[tuple[int, subprocess.Popen[Any], Path]] = []
        t_conc0 = time.monotonic()
        for gpu_idx in range(8):
            out_file = tmp_p / f"conc_g{gpu_idx}.json"
            gpu_cache_dir = tmp_p / f"conc_cache_g{gpu_idx}"
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            env["MASTER_PORT"] = str(_free_port())
            cmd = [
                sys.executable,
                "-m",
                "h100_verify.runner",
                "_dist",
                "--tag",
                f"conc_g{gpu_idx}",
                "--local-out",
                str(out_file),
                "--model-size",
                "small",
                "--data-prefix",
                args.data_prefix,
                "--seq-len",
                "8192",
                "--global-batch-size",
                "1",
                "--seed",
                str(100 + gpu_idx),
                "--dp",
                "1",
                "--cp",
                "1",
                "--ep",
                "1",
                "--mixture",
                "published",
                "--total-steps",
                str(args.conc_steps),
                "--data-cache-dir",
                str(gpu_cache_dir),
                "--collect-profile",
                "--git-sha",
                args.git_sha,
                *(["--no-require-pinned"] if args.no_require_pinned else []),
            ]
            procs.append((gpu_idx, subprocess.Popen(cmd, env=env), out_file))

        conc_results = []
        for gpu_idx, proc, out_file in procs:
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"Concurrent single-GPU worker {gpu_idx} failed with rc={rc}")
            conc_results.append(json.loads(out_file.read_text(encoding="utf-8")))
        conc_wall_s = time.monotonic() - t_conc0

        def _count_strata(run_obj: dict[str, Any]) -> dict[str, int]:
            return dict(
                sorted(Counter(r["stratum"] for r in run_obj["replay_fingerprints"]).items())
            )

        def _compact_run(run_obj: dict[str, Any]) -> dict[str, Any]:
            lm = run_obj["last_metrics"]
            return {
                "tag": run_obj["tag"],
                "mixture": run_obj["mixture"],
                "steps": run_obj["final_step"],
                "touched_strata": run_obj["touched_strata"],
                "stratum_window_counts": _count_strata(run_obj),
                "train_loss_last": lm.get("train/loss"),
                "val_loss": lm.get("val/loss"),
                "val_loss_macro": lm.get("val/loss_macro"),
                "tps_per_gpu_last": lm.get("throughput/tokens_per_second_per_gpu"),
                "mfu_last": lm.get("throughput/mfu"),
                "profile_summary": run_obj["profile_summary"],
            }

        conc_summaries = [
            {
                "gpu": i,
                "steps": r["final_step"],
                "touched_strata": r["touched_strata"],
                "tps_per_gpu_last": r["last_metrics"]["throughput/tokens_per_second_per_gpu"],
                "mfu_last": r["last_metrics"]["throughput/mfu"],
                "profile_summary": r["profile_summary"],
            }
            for i, r in enumerate(conc_results)
        ]

        report = {
            "all_passed": True,
            "data_prefix": args.data_prefix,
            "manifest_canonical_sha256": pub["manifest_canonical_sha256"],
            "published_8h100": _compact_run(pub),
            "uniform_8h100": _compact_run(uni),
            "concurrent_8x1h100": {
                "num_processes": 8,
                "steps_per_process": args.conc_steps,
                "wall_seconds": round(conc_wall_s, 3),
                "median_data_io_h2d_ms_mean": float(
                    np.mean(
                        [s["profile_summary"]["data_io_h2d_ms"]["median"] for s in conc_summaries]
                    )
                ),
                "max_data_io_h2d_ms_worst_gpu": float(
                    max(s["profile_summary"]["data_io_h2d_ms"]["max"] for s in conc_summaries)
                ),
                "median_step_ms_mean": float(
                    np.mean(
                        [
                            s["profile_summary"]["total_bucketed_ms"]["median"]
                            for s in conc_summaries
                        ]
                    )
                ),
                "workers": conc_summaries,
            },
        }
        _write_json(args.out_uri, report)
        print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="PR #637 H100 verification suite")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cov = sub.add_parser("coverage")
    p_cov.add_argument("--data-prefix", default=PINNED_PHASE1_DATA_PREFIX)
    p_cov.add_argument("--out-uri", required=True)
    p_cov.add_argument("--no-require-pinned", action="store_true")

    p_rep = sub.add_parser("replay")
    p_rep.add_argument("--data-prefix", default=PINNED_PHASE1_DATA_PREFIX)
    p_rep.add_argument("--resume-ckpt-root", required=True)
    p_rep.add_argument("--out-uri", required=True)
    p_rep.add_argument("--git-sha", default="unknown")
    p_rep.add_argument("--no-require-pinned", action="store_true")

    p_mix = sub.add_parser("mixtures")
    p_mix.add_argument("--data-prefix", default=PINNED_PHASE1_DATA_PREFIX)
    p_mix.add_argument("--steps", type=int, default=45)
    p_mix.add_argument("--conc-steps", type=int, default=30)
    p_mix.add_argument("--out-uri", required=True)
    p_mix.add_argument("--git-sha", default="unknown")
    p_mix.add_argument("--no-require-pinned", action="store_true")

    p_dist = sub.add_parser("_dist")
    p_dist.add_argument("--tag", required=True)
    p_dist.add_argument("--local-out", required=True)
    p_dist.add_argument("--data-prefix", default=PINNED_PHASE1_DATA_PREFIX)
    p_dist.add_argument("--model-size", choices=["small", "medium"], default="medium")
    p_dist.add_argument("--mixture", choices=["published", "uniform"], default="published")
    p_dist.add_argument("--dp", type=int, default=1)
    p_dist.add_argument("--cp", type=int, default=1)
    p_dist.add_argument("--ep", type=int, default=1)
    p_dist.add_argument("--seq-len", type=int, default=8192)
    p_dist.add_argument("--global-batch-size", type=int, default=8)
    p_dist.add_argument("--total-steps", type=int, default=10)
    p_dist.add_argument("--max-steps", type=int, default=None)
    p_dist.add_argument("--seed", type=int, default=42)
    p_dist.add_argument("--prefetch-workers", type=int, default=4)
    p_dist.add_argument("--prefetch-steps", type=int, default=16)
    p_dist.add_argument("--data-cache-dir", default=None)
    p_dist.add_argument("--ckpt-root", default=None)
    p_dist.add_argument("--ckpt-every", type=int, default=0)
    p_dist.add_argument("--enable-val", action="store_true")
    p_dist.add_argument("--val-max-per-stratum", type=int, default=None)
    p_dist.add_argument("--record-fingerprints", action="store_true")
    p_dist.add_argument("--collect-profile", action="store_true")
    p_dist.add_argument("--git-sha", default="unknown")
    p_dist.add_argument("--no-require-pinned", action="store_true")

    args = parser.parse_args()
    if args.cmd == "coverage":
        cmd_coverage(args)
    elif args.cmd == "replay":
        cmd_replay(args)
    elif args.cmd == "mixtures":
        cmd_mixtures_and_throughput(args)
    elif args.cmd == "_dist":
        _run_dist_train(args)


if __name__ == "__main__":
    main()
