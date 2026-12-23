"""Tests for AdamH/MuonH, Parquet schema/replay, FSDP2+DCP round-trip, and watchdog."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_synthetic_parquet_dataset(root: Path, *, window_size: int = 32) -> Path:
    data_dir = root / "data" / "stratum=synthetic"
    data_dir.mkdir(parents=True, exist_ok=True)
    shard_path = data_dir / "part-00000.parquet"
    patterns = (
        "ACGTacgt@TTGGCCAA\n",
        "GGCCaattagcACGT\n",
        "ATGCAATTGGCCacgt",
        "ccggaattccggACGT",
    )
    texts = [(pat * ((window_size // len(pat)) + 2))[:window_size] for pat in patterns]
    n_win = len(texts)
    rel_path = "data/stratum=synthetic/part-00000.parquet"
    table = pa.table(
        {
            "window_id": pa.array(list(range(n_win)), type=pa.uint64()),
            "text": pa.array(texts, type=pa.string()),
        }
    )
    pq.write_table(table, shard_path, compression="zstd", row_group_size=2)
    sz = shard_path.stat().st_size
    tok = n_win * window_size
    manifest = {
        "dataset": "synthetic-8k",
        "revision": "rev-test",
        "output_prefix": str(root),
        "window_size": window_size,
        "totals": {
            "output_shards": 1,
            "windows": n_win,
            "exported_tokens": tok,
            "parquet_bytes": sz,
        },
        "strata": [
            {
                "stratum": "synthetic",
                "windows": n_win,
                "input_tokens": tok,
                "exported_tokens": tok,
                "output_shards": 1,
                "parquet_bytes": sz,
            }
        ],
        "output_shards": [
            {
                "stratum": "synthetic",
                "path": rel_path,
                "uri": f"{root}/{rel_path}",
                "windows": n_win,
                "tokens": tok,
                "window_id_start": 0,
                "window_id_end": n_win,
                "row_groups": 2,
                "file_size_bytes": sz,
            }
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _fsdp_dcp_worker(
    rank: int,
    dp: int,
    ep: int,
    port: int,
    opt_kind_str: str,
    ckpt_root: str,
    out_file: str,
) -> None:
    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import ParallelConfig, build_parallel_mesh
    from marin_dna.backends.engine import (
        BiMamba2MoeRuntime,
        apply_fsdp2,
        export_canonical_state_dict,
        sync_ep_cp_expert_grads,
    )
    from marin_dna.backends.ops import ReferenceBlockOps
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.checkpointing import (
        TrainingStateful,
        load_dcp_checkpoint,
        read_latest_checkpoint,
        save_dcp_checkpoint,
    )
    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        MarinHyperballOptimizer,
        OptimizerKind,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=dp)
    try:
        spec = BiMamba2MoeSpec(
            vocab_size=64,
            hidden_size=64,
            num_hidden_layers=1,
            num_heads=2,
            head_dim=64,
            expand=2,
            d_state=16,
            ngroups=1,
            d_conv=4,
            chunk_size=8,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        mesh = build_parallel_mesh(
            ParallelConfig(dp=dp, cp=1, ep=ep), device_type="cpu"
        )

        def build_stack(seed: int):
            torch.manual_seed(seed)
            m = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
            apply_fsdp2(m, mesh, param_dtype=torch.float32, reduce_dtype=torch.float32)
            rt = BiMamba2MoeRuntime(
                m, block_ops=ReferenceBlockOps(), parallel_mesh=mesh
            )
            opt = MarinHyperballOptimizer(
                m.named_parameters(),
                HyperballOptimizerConfig(
                    kind=OptimizerKind(opt_kind_str), learning_rate=2e-2, adam_lr=1e-3
                ),
            )
            st = TrainingStateful(
                m, opt, parallel_mesh=mesh, global_num_experts=spec.num_experts
            )
            return m, rt, opt, st

        m_ref, rt_ref, opt_ref, st_ref = build_stack(101)
        torch.manual_seed(555 + mesh.dp_rank)
        ids_1 = torch.randint(5, 10, (1, 16))
        lbl_1 = torch.randint(5, 10, (1, 16))
        ids_2 = torch.randint(5, 10, (1, 16))
        lbl_2 = torch.randint(5, 10, (1, 16))

        # Step 1 on uninterrupted model + save DCP checkpoint.
        opt_ref.zero_grad()
        out1 = rt_ref(ids_1, labels=lbl_1)
        assert out1.loss is not None
        out1.loss.backward()
        sync_ep_cp_expert_grads(m_ref, mesh)
        opt_ref.step()
        st_ref.step = 1
        st_ref.total_tokens = 16 * dp
        save_dcp_checkpoint(st_ref, ckpt_root, git_sha="testsha", rank=rank)

        # Step 2 on uninterrupted model.
        opt_ref.zero_grad()
        out2_ref = rt_ref(ids_2, labels=lbl_2)
        assert out2_ref.loss is not None
        out2_ref.loss.backward()
        sync_ep_cp_expert_grads(m_ref, mesh)
        opt_ref.step()

        # Restore into fresh model + optimizer (different init seed) from DCP checkpoint.
        m_res, rt_res, opt_res, st_res = build_stack(999)
        commit = read_latest_checkpoint(ckpt_root)
        assert commit is not None and commit.step == 1
        load_dcp_checkpoint(st_res, commit)

        opt_res.zero_grad()
        out2_res = rt_res(ids_2, labels=lbl_2)
        assert out2_res.loss is not None
        out2_res.loss.backward()
        sync_ep_cp_expert_grads(m_res, mesh)
        opt_res.step()

        sd_ref = export_canonical_state_dict(m_ref, mesh)
        sd_res = export_canonical_state_dict(m_res, mesh)
        if rank == 0:
            torch.save({"sd_ref": sd_ref, "sd_res": sd_res}, out_file)
    finally:
        dist.destroy_process_group()


def test_sequential_parquet_sampler_is_world_size_and_restart_invariant(
    tmp_path: Path,
) -> None:
    from marin_dna.models.bimamba_moe.tokenization import EOS_TOKEN_ID, MLM_IGNORE_INDEX
    from marin_dna.training.data import SequentialParquetSampler, load_dataset_manifest

    dataset_root = _write_synthetic_parquet_dataset(tmp_path / "ds", window_size=64)
    info = load_dataset_manifest(str(dataset_root), require_phase1_strata=False)
    assert info.eligible_strata == ("synthetic",)

    sampler_a = SequentialParquetSampler(
        info.shards,
        global_batch_size=4,
        seed=42,
        seq_len=64,
    )
    sampler_b = SequentialParquetSampler(
        info.shards,
        global_batch_size=4,
        seed=42,
        seq_len=64,
    )

    # Single-pass without replacement: step 0 visits window_id 0, 1, 2, 3 exactly once.
    batch_ep0, _sh0, _st0, asgns0 = sampler_a.sample_batch_with_meta(0, range(4))
    assert [a.window_id for a in asgns0] == [0, 1, 2, 3]
    assert [a.epoch for a in asgns0] == [0, 0, 0, 0]
    # Delimiter '\n' -> <eos> is never masked or scored.
    assert np.any(batch_ep0.input_ids == EOS_TOKEN_ID)
    assert np.all(
        batch_ep0.labels[batch_ep0.input_ids == EOS_TOKEN_ID] == MLM_IGNORE_INDEX
    )

    # Epoch wrap: step 1 revisits window_id 0, 1, 2, 3 with epoch=1 and fresh masking/RC.
    batch_ep1, _sh1, _st1, asgns1 = sampler_a.sample_batch_with_meta(1, range(4))
    assert [a.window_id for a in asgns1] == [0, 1, 2, 3]
    assert [a.epoch for a in asgns1] == [1, 1, 1, 1]
    assert not np.array_equal(batch_ep0.labels, batch_ep1.labels)

    # World-size and restart invariance at step 3.
    batch_full = sampler_a.sample_batch(3, range(4))
    batch_r0 = sampler_b.sample_batch(3, range(2))
    batch_r1 = sampler_b.sample_batch(3, range(2, 4))

    np.testing.assert_array_equal(
        batch_full.input_ids,
        np.concatenate([batch_r0.input_ids, batch_r1.input_ids], axis=0),
    )
    np.testing.assert_array_equal(
        batch_full.labels, np.concatenate([batch_r0.labels, batch_r1.labels], axis=0)
    )
    np.testing.assert_array_equal(
        batch_full.is_lowercase,
        np.concatenate([batch_r0.is_lowercase, batch_r1.is_lowercase], axis=0),
    )
    np.testing.assert_array_equal(
        batch_full.is_rc, np.concatenate([batch_r0.is_rc, batch_r1.is_rc], axis=0)
    )
    assert len(sampler_a.touched_shards) == 1
    assert sampler_a.touched_strata == {"synthetic"}


def test_phase1_manifest_and_schema_validation_fail_closed(tmp_path: Path) -> None:
    from marin_dna.training.data import (
        load_dataset_manifest,
        validate_phase1_parquet_schema,
    )

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    with pytest.raises(ValueError, match="missing strata"):
        load_dataset_manifest(str(ds), require_phase1_strata=True)

    bad_schema = pa.schema([pa.field("text", pa.string())])
    with pytest.raises(ValueError, match="missing required column"):
        validate_phase1_parquet_schema(bad_schema, "bad.parquet")

    legacy_schema = pa.schema(
        [
            pa.field("source_id", pa.uint64()),
            pa.field("text", pa.string()),
            pa.field("bp", pa.uint64()),
        ]
    )
    with pytest.raises(ValueError, match="missing required column 'window_id'"):
        validate_phase1_parquet_schema(legacy_schema, "legacy.parquet")


def test_adamh_and_muonh_preserve_matrix_norms_and_orthogonalize() -> None:
    torch = pytest.importorskip("torch")
    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        MarinHyperballOptimizer,
        OptimizerKind,
        zeropower_via_newtonschulz5,
    )

    torch.manual_seed(5)
    mat = torch.randn(16, 32)
    ortho = zeropower_via_newtonschulz5(mat, steps=5)
    gram = ortho @ ortho.T
    diag = torch.diagonal(gram)
    off_diag = gram - torch.diag(diag)
    assert float(off_diag.abs().max()) < 0.08
    assert float(diag.std() / diag.mean()) < 0.15

    for kind in (OptimizerKind.ADAMH, OptimizerKind.MUONH):
        model = torch.nn.Module()
        model.embed_tokens = torch.nn.Embedding(16, 32)
        model.proj = torch.nn.Linear(32, 32, bias=False)
        model.experts = torch.nn.Parameter(torch.randn(4, 16, 32))
        model.lm_head = torch.nn.Linear(32, 16, bias=False)

        init_proj_norm = model.proj.weight.norm().item()
        init_lm_norm = model.lm_head.weight.norm().item()
        init_exp_norms = model.experts.square().sum(dim=(1, 2)).sqrt().clone()

        opt = MarinHyperballOptimizer(
            model.named_parameters(),
            HyperballOptimizerConfig(kind=kind, learning_rate=0.05, adam_lr=1e-3),
        )
        for _ in range(3):
            opt.zero_grad()
            x = torch.randint(0, 16, (2, 8))
            h = model.proj(model.embed_tokens(x))
            e_out = torch.einsum("bld,end->bln", h, model.experts[:, :8, :])
            loss = model.lm_head(h).sum() + e_out.sum()
            loss.backward()
            opt.step()

        assert model.proj.weight.norm().item() == pytest.approx(
            init_proj_norm, rel=1e-5
        )
        assert model.lm_head.weight.norm().item() == pytest.approx(
            init_lm_norm, rel=1e-5
        )
        final_exp_norms = model.experts.square().sum(dim=(1, 2)).sqrt()
        torch.testing.assert_close(
            final_exp_norms, init_exp_norms, atol=1e-4, rtol=1e-4
        )


@pytest.mark.parametrize(
    ("dp", "ep", "opt_kind"), [(2, 1, "adamh"), (2, 1, "muonh"), (4, 2, "adamh")]
)
def test_fsdp2_distributed_dcp_roundtrip_next_step_matches_uninterrupted(
    tmp_path: Path, dp: int, ep: int, opt_kind: str
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    ckpt_root = str(tmp_path / f"ckpt_{dp}_{ep}_{opt_kind}")
    out_file = str(tmp_path / f"res_{dp}_{ep}_{opt_kind}.pt")
    mp.spawn(
        _fsdp_dcp_worker,
        args=(dp, ep, _free_tcp_port(), opt_kind, ckpt_root, out_file),
        nprocs=dp,
        join=True,
    )
    res = torch.load(out_file, weights_only=True)
    for k, v_ref in res["sd_ref"].items():
        torch.testing.assert_close(v_ref, res["sd_res"][k], atol=1e-5, rtol=1e-5)


def test_training_dcp_checkpoint_resume_matches_uninterrupted_run(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.checkpointing import CheckpointConfig
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training

    dataset_root = _write_synthetic_parquet_dataset(tmp_path / "ds")
    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )

    uninterrupted_metrics = tmp_path / "uninterrupted" / "metrics.jsonl"
    res_full = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(dataset_root),
            metrics_path=uninterrupted_metrics,
            checkpoint=CheckpointConfig(
                temporary_root=str(tmp_path / "uninterrupted" / "ckpt"),
                temporary_every=2,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            seq_len=32,
            global_batch_size=2,
            total_steps=4,
            bf16=False,
            deterministic_debug=True,
            record_replay_fingerprints=True,
            validate_dataset_schema=False,
        )
    )

    resumed_metrics = tmp_path / "resumed" / "metrics.jsonl"
    ckpt_root = str(tmp_path / "resumed" / "ckpt")
    res_part1 = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(dataset_root),
            metrics_path=resumed_metrics,
            checkpoint=CheckpointConfig(
                temporary_root=ckpt_root,
                temporary_every=2,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            seq_len=32,
            global_batch_size=2,
            total_steps=4,
            max_steps_this_invocation=2,
            bf16=False,
            deterministic_debug=True,
            record_replay_fingerprints=True,
            validate_dataset_schema=False,
        )
    )
    assert res_part1["final_step"] == 2
    assert (Path(ckpt_root) / "latest.json").exists()

    res_part2 = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(dataset_root),
            metrics_path=resumed_metrics,
            checkpoint=CheckpointConfig(
                temporary_root=ckpt_root,
                temporary_every=2,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            seq_len=32,
            global_batch_size=2,
            total_steps=4,
            bf16=False,
            deterministic_debug=True,
            record_replay_fingerprints=True,
            validate_dataset_schema=False,
        )
    )

    assert res_part2["final_step"] == res_full["final_step"] == 4
    assert res_part2["total_tokens"] == res_full["total_tokens"]
    assert res_part2["replay_fingerprints"] == res_full["replay_fingerprints"][4:]
    assert res_part2["last_metrics"]["train/loss"] == pytest.approx(
        res_full["last_metrics"]["train/loss"], abs=1e-5
    )

    rows_full = [
        json.loads(line)
        for line in uninterrupted_metrics.read_text(encoding="utf-8").splitlines()
    ]
    rows_resumed = [
        json.loads(line)
        for line in resumed_metrics.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows_full) == len(rows_resumed) == 4
    for r_f, r_r in zip(rows_full, rows_resumed, strict=True):
        assert r_f["train/loss"] == pytest.approx(r_r["train/loss"], abs=1e-5)


def test_step_hang_watchdog_terminates_stalled_subprocess() -> None:
    pytest.importorskip("torch")
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    script = (
        "import time\n"
        "from marin_dna.training.checkpointing import StepHangWatchdog\n"
        "wd = StepHangWatchdog(timeout_seconds=0.1, poll_seconds=0.02)\n"
        "wd.start()\n"
        "time.sleep(5.0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": repo_src},
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    assert proc.returncode != 0
    assert "[step-hang-watchdog]" in proc.stderr


def test_sigterm_preemption_saves_latest_checkpoint_and_resumes_cleanly(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import signal
    import time

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    ckpt_root = tmp_path / "ckpt"
    metrics_path = tmp_path / "metrics.jsonl"
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    ready_file = tmp_path / "step1_done"

    child_script = f"""
from pathlib import Path
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.checkpointing import CheckpointConfig
from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.trainer import TrainRunConfig, run_training

spec = BiMamba2MoeSpec(
    vocab_size=64, hidden_size=64, num_hidden_layers=1, num_heads=2,
    head_dim=64, expand=2, d_state=16, ngroups=1, d_conv=4, chunk_size=16,
    num_experts=4, num_experts_per_token=2, moe_intermediate_size=64,
    shared_expert_intermediate_size=64,
)
res = run_training(TrainRunConfig(
    model_spec=spec,
    data_prefix={str(ds)!r},
    metrics_path=Path({str(metrics_path)!r}),
    checkpoint=CheckpointConfig(
        temporary_root={str(ckpt_root)!r},
        temporary_every=100,
    ),
    optimizer=HyperballOptimizerConfig(kind=OptimizerKind.ADAMH, learning_rate=1e-2),
    seq_len=32,
    global_batch_size=2,
    total_steps=40,
    bf16=False,
    deterministic_debug=True,
    validate_dataset_schema=False,
))
assert res["preempted"] is True
assert 1 <= res["final_step"] < 40
Path({str(ready_file)!r}).write_text("ok", encoding="utf-8")
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", child_script],
        env={**os.environ, "PYTHONPATH": repo_src},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 20.0
    while not metrics_path.exists() and time.monotonic() < deadline:
        assert proc.poll() is None, proc.communicate()
        time.sleep(0.05)
    assert metrics_path.exists(), "Child process did not start training loop in time"

    proc.send_signal(signal.SIGTERM)
    _stdout, stderr = proc.communicate(timeout=20.0)
    assert proc.returncode == 0, stderr
    assert ready_file.exists()
    latest = json.loads((ckpt_root / "latest.json").read_text(encoding="utf-8"))
    stopped_step = int(latest["step"])
    assert 1 <= stopped_step < 40

    # Resume in a separate process for remaining steps -> final_step == 40.
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.checkpointing import CheckpointConfig
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    res2 = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=metrics_path,
            checkpoint=CheckpointConfig(
                temporary_root=str(ckpt_root),
                temporary_every=100,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            seq_len=32,
            global_batch_size=2,
            total_steps=40,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    assert res2["final_step"] == 40
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [int(r["step"]) for r in rows] == list(range(40))


def test_uneven_ep_sharding_rejected_before_dcp_save(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from marin_dna.backends.distributed import ParallelConfig
    from marin_dna.training.checkpointing import _validate_uniform_ep_sharding

    class _FakeMesh:
        config = ParallelConfig(dp=6, cp=1, ep=2)

    with pytest.raises(ValueError, match="Uneven EP shard mapping unsupported"):
        _validate_uniform_ep_sharding(
            parallel_mesh=_FakeMesh(),  # type: ignore[arg-type]
            global_expert_count=10,
        )


def test_rigging_storage_path_contract_for_s3_discovery_reading_and_dcp_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import types

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.checkpointing import (
        TrainingStateful,
        load_dcp_checkpoint,
        read_latest_checkpoint,
        save_dcp_checkpoint,
    )
    from marin_dna.training.data import (
        PHASE1_STRATA_IDS,
        SequentialParquetSampler,
        load_dataset_manifest,
    )
    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        MarinHyperballOptimizer,
    )

    s3_root_dir = tmp_path / "fake_s3"
    ds_dir = s3_root_dir / "dataset"
    strata_list = []
    output_shards_list = []
    total_bytes = 0
    total_windows = 0
    total_tokens = 0
    window_size = 32
    for sid in sorted(PHASE1_STRATA_IDS):
        s_dir = ds_dir / "data" / f"stratum={sid}"
        s_dir.mkdir(parents=True, exist_ok=True)
        part = s_dir / "part-00000.parquet"
        texts = ["ACGTacgt" * 4 for _ in range(2)]
        tbl = pa.table(
            {
                "window_id": pa.array([0, 1], type=pa.uint64()),
                "text": pa.array(texts, type=pa.string()),
            }
        )
        pq.write_table(tbl, part, compression="zstd")
        sz = part.stat().st_size
        wins = len(texts)
        tok = wins * window_size
        rel_path = f"data/stratum={sid}/part-00000.parquet"
        output_shards_list.append(
            {
                "stratum": sid,
                "path": rel_path,
                "uri": f"s3://bucket/dataset/{rel_path}",
                "windows": wins,
                "tokens": tok,
                "window_id_start": 0,
                "window_id_end": wins,
                "row_groups": 1,
                "file_size_bytes": sz,
            }
        )
        total_bytes += sz
        total_windows += wins
        total_tokens += tok
        strata_list.append(
            {
                "stratum": sid,
                "windows": wins,
                "input_tokens": tok,
                "exported_tokens": tok,
                "output_shards": 1,
                "parquet_bytes": sz,
            }
        )
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": "custom-phase1",
                "revision": "rev1",
                "output_prefix": "s3://bucket/dataset",
                "window_size": window_size,
                "totals": {
                    "output_shards": 9,
                    "windows": total_windows,
                    "exported_tokens": total_tokens,
                    "parquet_bytes": total_bytes,
                },
                "strata": strata_list,
                "output_shards": output_shards_list,
            }
        ),
        encoding="utf-8",
    )

    walk_uris: list[str] = []

    class _FakeStoragePath:
        """Locked Rigging StoragePath surface ONLY (no .rglob, no .fs)."""

        def __init__(self, uri: str) -> None:
            self._uri = str(uri).rstrip("/")

        @property
        def name(self) -> str:
            return self._uri.rsplit("/", 1)[-1]

        def _local(self) -> Path:
            assert self._uri.startswith("s3://bucket/")
            return s3_root_dir / self._uri[len("s3://bucket/") :]

        def __truediv__(self, rel: str) -> "_FakeStoragePath":
            return _FakeStoragePath(f"{self._uri}/{rel.lstrip('/')}")

        def __str__(self) -> str:
            return self._uri

        def exists(self) -> bool:
            return self._local().exists()

        def isdir(self) -> bool:
            return self._local().is_dir()

        def size(self) -> int:
            return int(self._local().stat().st_size)

        def open(self, mode: str = "rb", **kwargs: object):
            import fsspec

            p = self._local()
            if "w" in mode:
                p.parent.mkdir(parents=True, exist_ok=True)
            # Return a genuine lazy fsspec.core.OpenFile matching locked Rigging StoragePath.open.
            return fsspec.open(f"file://{p}", mode, **kwargs)

        def read_text(self) -> str:
            return self._local().read_text(encoding="utf-8")

        def write_text(self, data: str) -> None:
            p = self._local()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(data, encoding="utf-8")

        def ls(self) -> list["_FakeStoragePath"]:
            local_dir = self._local()
            return [
                _FakeStoragePath(f"{self._uri}/{child.name}")
                for child in sorted(local_dir.iterdir(), key=lambda p: p.name)
            ]

        def rmtree(self) -> None:
            import shutil

            shutil.rmtree(self._local())

        def walk(self):
            walk_uris.append(self._uri)
            root = self._local()
            for dp, dns, fns in os.walk(root):
                rel = Path(dp).relative_to(s3_root_dir).as_posix()
                yield _FakeStoragePath(f"s3://bucket/{rel}"), list(dns), list(fns)

    fake_pkg = types.ModuleType("rigging")
    fake_fs = types.ModuleType("rigging.filesystem")
    fake_sp = types.ModuleType("rigging.filesystem.storage_path")
    fake_sp.StoragePath = _FakeStoragePath  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rigging", fake_pkg)
    monkeypatch.setitem(sys.modules, "rigging.filesystem", fake_fs)
    monkeypatch.setitem(sys.modules, "rigging.filesystem.storage_path", fake_sp)

    manifest = load_dataset_manifest("s3://bucket/dataset", require_phase1_strata=True)
    assert len(manifest.shards) == 9
    assert manifest.weighting_method == "sequential_virtual_time_without_replacement"
    assert manifest.total_parquet_bytes == total_bytes
    assert (
        manifest.manifest_sha256
        and manifest.manifest_canonical_sha256
        and manifest.inventory_sha256
    )
    assert walk_uris == []  # No directory walk fallback when output_shards is present.

    sampler = SequentialParquetSampler(
        manifest.shards,
        global_batch_size=2,
        seed=42,
        seq_len=32,
    )
    try:
        batch = sampler.sample_batch(0, [0, 1])
        assert batch.input_ids.shape == (2, 32)
    finally:
        sampler.close()

    # Verify S3 DCP save + rolling pruning + buffered node-once restore through the locked fake.
    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    m = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    opt = MarinHyperballOptimizer(m.named_parameters(), HyperballOptimizerConfig())
    ckpt_uri = "s3://bucket/ckpts"
    for step_num, tok_count in ((3, 192), (5, 320), (7, 448)):
        st = TrainingStateful(m, opt, step=step_num, total_tokens=tok_count)
        save_dcp_checkpoint(st, ckpt_uri, git_sha="fakesha", rank=0, max_to_keep=2)
    commit = read_latest_checkpoint(ckpt_uri)
    assert commit is not None and commit.step == 7
    assert not (s3_root_dir / "ckpts" / "step_00000003").exists()
    assert (s3_root_dir / "ckpts" / "step_00000005").exists()
    assert (s3_root_dir / "ckpts" / "step_00000007").exists()

    m2 = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    opt2 = MarinHyperballOptimizer(m2.named_parameters(), HyperballOptimizerConfig())
    st2 = TrainingStateful(m2, opt2)
    load_dcp_checkpoint(st2, commit)
    assert st2.step == 7 and st2.total_tokens == 448
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, m2.state_dict()[k], atol=0.0, rtol=0.0)


def test_disabled_checkpoint_mode_skips_ckpt_on_sigterm_and_keeps_fp32_masters(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import signal
    import time

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    metrics_path = tmp_path / "metrics.jsonl"
    repo_src = str(Path(__file__).resolve().parents[2] / "src")

    child_script = f"""
from pathlib import Path
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.checkpointing import CheckpointConfig
from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.trainer import TrainRunConfig, run_training

spec = BiMamba2MoeSpec(
    vocab_size=64, hidden_size=64, num_hidden_layers=1, num_heads=2,
    head_dim=64, expand=2, d_state=16, ngroups=1, d_conv=4, chunk_size=16,
    num_experts=4, num_experts_per_token=2, moe_intermediate_size=64,
    shared_expert_intermediate_size=64,
)
res = run_training(TrainRunConfig(
    model_spec=spec,
    data_prefix={str(ds)!r},
    metrics_path=Path({str(metrics_path)!r}),
    checkpoint=CheckpointConfig(),
    optimizer=HyperballOptimizerConfig(kind=OptimizerKind.ADAMH, learning_rate=1e-2),
    seq_len=32,
    global_batch_size=2,
    total_steps=40,
    bf16=True,
    validate_dataset_schema=False,
))
assert res["preempted"] is True
assert res["loaded_checkpoint_step"] is None
assert res["loaded_checkpoint_tier"] is None
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", child_script],
        env={**os.environ, "PYTHONPATH": repo_src},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 20.0
    while not metrics_path.exists() and time.monotonic() < deadline:
        assert proc.poll() is None, proc.communicate()
        time.sleep(0.05)
    assert metrics_path.exists()
    proc.send_signal(signal.SIGTERM)
    _out, err = proc.communicate(timeout=20.0)
    assert proc.returncode == 0, err
    assert [p.name for p in tmp_path.iterdir()] in (
        ["ds", "metrics.jsonl"],
        ["metrics.jsonl", "ds"],
    )


def test_watchdog_terminates_subprocess_even_when_stderr_is_closed() -> None:
    pytest.importorskip("torch")
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    script = (
        "import os, time\n"
        "from marin_dna.training.checkpointing import StepHangWatchdog\n"
        "os.close(2)\n"
        "wd = StepHangWatchdog(timeout_seconds=0.08, poll_seconds=0.02, diagnostic_grace_seconds=0.05)\n"
        "wd.start()\n"
        "time.sleep(5.0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": repo_src},
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    assert proc.returncode != 0


def test_output_shards_manifest_rejects_bad_prefix_totals_or_pinned_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from marin_dna.training.data import (
        PHASE1_STRATA_IDS,
        PINNED_OPENGENOME2_DATASET,
        PINNED_OPENGENOME2_REVISION,
        PINNED_PHASE1_DATA_PREFIX,
        load_dataset_manifest,
    )

    ds_dir = tmp_path / "ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    strata_list = []
    output_shards_list = []
    window_size = 32
    for sid in sorted(PHASE1_STRATA_IDS):
        rel = f"data/stratum={sid}/part-00000.parquet"
        output_shards_list.append(
            {
                "stratum": sid,
                "path": rel,
                "uri": f"s3://example/{rel}",
                "windows": 2,
                "tokens": 64,
                "window_id_start": 0,
                "window_id_end": 2,
                "row_groups": 1,
                "file_size_bytes": 500,
            }
        )
        strata_list.append(
            {
                "stratum": sid,
                "windows": 2,
                "input_tokens": 64,
                "exported_tokens": 64,
                "output_shards": 1,
                "parquet_bytes": 500,
            }
        )
    base_manifest = {
        "dataset": "custom-phase1",
        "revision": "rev1",
        "output_prefix": "s3://example",
        "window_size": window_size,
        "totals": {
            "output_shards": 9,
            "windows": 18,
            "exported_tokens": 576,
            "parquet_bytes": 4500,
        },
        "strata": strata_list,
        "output_shards": output_shards_list,
    }
    (ds_dir / "manifest.json").write_text(json.dumps(base_manifest), encoding="utf-8")
    loaded = load_dataset_manifest(str(ds_dir), require_phase1_strata=True)
    assert loaded.weighting_method == "sequential_virtual_time_without_replacement"
    assert [s.windows for s in loaded.shards] == [2] * 9

    bad_uri = json.loads(json.dumps(base_manifest))
    bad_uri["output_shards"][0]["uri"] = (
        "s3://wrong/data/stratum=eukaryotic_genic_windows/part-00000.parquet"
    )
    (ds_dir / "manifest.json").write_text(json.dumps(bad_uri), encoding="utf-8")
    with pytest.raises(ValueError, match="uri"):
        load_dataset_manifest(str(ds_dir), require_phase1_strata=True)

    bad_wid = json.loads(json.dumps(base_manifest))
    bad_wid["output_shards"][0]["window_id_start"] = 1
    bad_wid["output_shards"][0]["window_id_end"] = 3
    (ds_dir / "manifest.json").write_text(json.dumps(bad_wid), encoding="utf-8")
    with pytest.raises(ValueError, match="non-contiguous window_id_start"):
        load_dataset_manifest(str(ds_dir), require_phase1_strata=True)

    bad_pinned = json.loads(json.dumps(base_manifest))
    bad_pinned["dataset"] = PINNED_OPENGENOME2_DATASET
    bad_pinned["revision"] = PINNED_OPENGENOME2_REVISION
    (ds_dir / "manifest.json").write_text(json.dumps(bad_pinned), encoding="utf-8")
    with pytest.raises(ValueError, match="pinned data prefix"):
        load_dataset_manifest(
            str(ds_dir), require_phase1_strata=True, require_pinned_export=True
        )

    # Also verify canonical SHA-256 check fires when prefix, dataset, revision, and
    # output_prefix match the pinned export.
    bad_pinned_s3 = json.loads(json.dumps(bad_pinned))
    bad_pinned_s3["output_prefix"] = PINNED_PHASE1_DATA_PREFIX
    bad_manifest_json = json.dumps(bad_pinned_s3)

    class _FakeManifestStoragePath:
        def __init__(self, uri: str) -> None:
            self._uri = str(uri)

        def exists(self) -> bool:
            return self._uri == f"{PINNED_PHASE1_DATA_PREFIX}/manifest.json"

        def read_text(self) -> str:
            return bad_manifest_json

    fake_pkg = types.ModuleType("rigging")
    fake_fs = types.ModuleType("rigging.filesystem")
    fake_sp = types.ModuleType("rigging.filesystem.storage_path")
    fake_sp.StoragePath = _FakeManifestStoragePath  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rigging", fake_pkg)
    monkeypatch.setitem(sys.modules, "rigging.filesystem", fake_fs)
    monkeypatch.setitem(sys.modules, "rigging.filesystem.storage_path", fake_sp)

    with pytest.raises(ValueError, match="canonical SHA-256 mismatch"):
        load_dataset_manifest(
            PINNED_PHASE1_DATA_PREFIX,
            require_phase1_strata=True,
            require_pinned_export=True,
        )


def test_wandb_metadata_stays_in_config_only_and_metrics_are_prefixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Static metadata belongs in wandb.config only (never run.summary) to avoid empty charts."""
    import sys
    import types

    from marin_dna.models.bimamba_moe.flops import compute_flops
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.checkpoint_config import CheckpointConfig
    from marin_dna.training.lr_schedule import (
        LrScheduleConfig,
        MergeCurve,
        MergeWindowConfig,
    )
    from marin_dna.training.optimizer_config import (
        HyperballOptimizerConfig,
        OptimizerKind,
    )
    from marin_dna.training.telemetry import (
        MetricsTracker,
        build_run_metadata,
        compute_step_metrics,
    )
    from marin_dna.training.validation_config import ValidationConfig

    spec = BiMamba2MoeSpec()
    flops = compute_flops(spec)
    ckpt_cfg = CheckpointConfig(
        temporary_root="s3://bucket/run/tmp/",
        permanent_root="s3://bucket/run/perm/",
        temporary_every=25,
        temporary_keep=2,
        permanent_every=100,
        save_final=True,
    )
    lr_cfg = LrScheduleConfig(warmup_steps=10)
    merge_cfgs = (
        MergeWindowConfig(
            name="final_1sqrt",
            window_steps=40,
            snapshot_every=10,
            curve=MergeCurve.ONE_MINUS_SQRT,
            reproject_hyperball=True,
        ),
    )
    opt_cfg = HyperballOptimizerConfig(
        kind=OptimizerKind.MUONH,
        learning_rate=2.5e-3,
        adam_lr=6e-4,
        beta1=0.9,
        beta2=0.98,
        epsilon=1e-9,
        momentum=0.93,
        nesterov=False,
        ns_steps=6,
        muon_epsilon=1e-7,
        max_grad_norm=1.5,
    )
    val_cfg = ValidationConfig(
        data_prefix="s3://bucket/val",
        eval_seed=777,
        eval_every=50,
        max_windows_per_stratum=200,
    )
    metadata = build_run_metadata(
        model_spec=spec,
        flop_breakdown=flops,
        dp=2,
        cp=1,
        ep=2,
        optimizer=opt_cfg,
        seq_len=64,
        global_batch_tokens=256,
        total_steps=200,
        lr_schedule=lr_cfg,
        merge_windows=merge_cfgs,
        checkpoint=ckpt_cfg,
        git_sha="deadbeef",
        gpu_type="NVIDIA H100 80GB HBM3",
        world_size=2,
        repeat_weight=0.1,
        validation=val_cfg,
    )
    assert set(metadata.keys()) == {
        "model",
        "parallel",
        "train",
        "validation",
        "checkpoint",
        "run",
    }
    assert metadata["model"]["active_params"] > 0
    assert metadata["model"]["initializer_range"] == pytest.approx(0.5 / 32.0)
    assert metadata["model"]["conv_initializer_range"] == pytest.approx(0.02)
    assert metadata["parallel"] == {"dp": 2, "cp": 1, "ep": 2, "world_size": 2}
    assert metadata["train"]["optimizer"] == {
        "kind": "muonh",
        "learning_rate": 2.5e-3,
        "adam_lr": 6e-4,
        "beta1": 0.9,
        "beta2": 0.98,
        "epsilon": 1e-9,
        "momentum": 0.93,
        "nesterov": False,
        "ns_steps": 6,
        "muon_epsilon": 1e-7,
        "max_grad_norm": 1.5,
    }
    assert metadata["train"]["repeat_weight"] == pytest.approx(0.1)
    assert metadata["train"]["total_steps"] == 200
    assert metadata["train"]["lr_schedule"] == {
        "kind": "wsm",
        "warmup_steps": 10,
        "decay_steps": None,
        "decay_curve": None,
        "min_lr_ratio": None,
    }
    assert metadata["train"]["merge_windows"] == [
        {
            "name": "final_1sqrt",
            "curve": "1-sqrt",
            "window_steps": 40,
            "snapshot_every": 10,
            "target_step": 200,
            "reproject_hyperball": True,
        }
    ]
    assert metadata["validation"]["enabled"] is True
    assert metadata["validation"]["eval_seed"] == 777
    assert metadata["validation"]["max_windows_per_stratum"] == 200
    assert metadata["checkpoint"] == {
        "enabled": True,
        "temporary_root": "s3://bucket/run/tmp",
        "temporary_every": 25,
        "temporary_keep": 2,
        "permanent_root": "s3://bucket/run/perm",
        "permanent_every": 100,
        "save_final": True,
        "init_from": None,
    }

    captured: dict[str, object] = {}

    class _FakeRun:
        def __init__(self) -> None:
            self.summary: dict[str, object] = {}
            self.logged: list[tuple[int, dict[str, float | int]]] = []
            self.url = (
                "https://forge.coreweave.com/wandb/eric-czech/marin-dna-2/runs/fake"
            )
            self.id = "fake"

        def log(self, payload: dict[str, float | int], step: int) -> None:
            self.logged.append((step, payload))

        def finish(self) -> None:
            captured["finished"] = True

    fake_run = _FakeRun()
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.Settings = lambda **kw: kw  # type: ignore[attr-defined]

    def _fake_init(**kwargs: object) -> _FakeRun:
        captured["init_kwargs"] = kwargs
        return fake_run

    fake_wandb.init = _fake_init  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    tracker = MetricsTracker(
        tmp_path / "metrics.jsonl",
        metadata=metadata,
        enable_wandb=True,
        wandb_api_key="test-key",
    )
    # Static metadata must live ONLY in wandb.config, never in run.summary.
    assert fake_run.summary == {}
    init_kwargs = captured["init_kwargs"]
    assert isinstance(init_kwargs, dict)
    assert init_kwargs["config"] == metadata

    metrics = compute_step_metrics(
        loss=1.5,
        masked_acc=0.4,
        masked_fraction=0.15,
        duration=1.0,
        global_batch_tokens=256,
        world_size=2,
        total_tokens=256,
        flops_per_token=flops,
        lr=1e-3,
        grad_norm=0.8,
        weight_norm=10.0,
        update_norm=0.01,
        update_weight_ratio=0.001,
        unconstrained_weight_norm=2.0,
        unconstrained_update_weight_ratio=0.002,
        moe_max_load_ratio_mean=1.1,
        moe_max_load_ratio_worst=1.2,
        moe_dead_experts=0,
        moe_bias_std=0.01,
        peak_mem_gb=12.5,
    )
    assert all("/" in k for k in metrics)
    assert metrics["optim/weight_norm"] == pytest.approx(10.0)
    assert metrics["optim/update_norm"] == pytest.approx(0.01)
    assert metrics["optim/update_weight_ratio"] == pytest.approx(0.001)
    assert metrics["optim/unconstrained_weight_norm"] == pytest.approx(2.0)
    assert metrics["optim/unconstrained_update_weight_ratio"] == pytest.approx(0.002)
    tracker.log(1, metrics)
    tracker.close()
    assert len(fake_run.logged) == 1


@pytest.mark.parametrize("kind", ["adamh", "muonh"])
def test_optimizer_step_computes_exact_global_and_unconstrained_norms(
    kind: str,
) -> None:
    """MarinHyperballOptimizer.step() records exact pre-step weight and realized delta L2 norms."""
    torch = pytest.importorskip("torch")

    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        MarinHyperballOptimizer,
        OptimizerKind,
    )

    torch.manual_seed(0)
    model = torch.nn.Module()
    model.embed_tokens = torch.nn.Parameter(torch.randn(16, 8))
    model.norm = torch.nn.Parameter(torch.ones(8))
    model.proj = torch.nn.Parameter(torch.randn(8, 8))
    model.unused = torch.nn.Parameter(torch.full((4,), 2.0))
    model.register_buffer("router_bias", torch.full((4,), 100.0))

    opt = MarinHyperballOptimizer(
        model.named_parameters(),
        HyperballOptimizerConfig(
            kind=OptimizerKind(kind),
            learning_rate=1e-2,
            adam_lr=5e-3,
        ),
    )

    pre = {name: p.detach().float().clone() for name, p in model.named_parameters()}
    model.embed_tokens.grad = torch.randn_like(model.embed_tokens)
    model.norm.grad = torch.randn_like(model.norm)
    model.proj.grad = torch.randn_like(model.proj)
    model.unused.grad = None

    opt.step()
    stats = opt.last_step_norms

    expected_w = sum(v.square().sum() for v in pre.values()).sqrt().item()
    expected_u = (
        sum(
            (p.detach().float() - pre[name]).square().sum()
            for name, p in model.named_parameters()
        )
        .sqrt()
        .item()
    )
    uncon_names = ("embed_tokens", "norm", "unused")
    expected_uw = sum(pre[n].square().sum() for n in uncon_names).sqrt().item()
    expected_uu = (
        sum(
            (dict(model.named_parameters())[n].detach().float() - pre[n]).square().sum()
            for n in uncon_names
        )
        .sqrt()
        .item()
    )

    assert stats.weight_norm == pytest.approx(expected_w, rel=1e-5)
    assert stats.update_norm == pytest.approx(expected_u, rel=1e-5)
    assert stats.update_weight_ratio == pytest.approx(expected_u / expected_w, rel=1e-5)
    assert stats.unconstrained_weight_norm == pytest.approx(expected_uw, rel=1e-5)
    assert stats.unconstrained_update_norm == pytest.approx(expected_uu, rel=1e-5)
    assert stats.unconstrained_update_weight_ratio == pytest.approx(
        expected_uu / expected_uw, rel=1e-5
    )
    # router_bias buffer (norm=200) must not pollute trainable weight_norm.
    assert stats.weight_norm < 50.0


def test_two_tier_checkpoint_config_rejects_contradictions(tmp_path: Path) -> None:
    from marin_dna.training.checkpoint_config import CheckpointConfig

    with pytest.raises(ValueError, match="temporary_every > 0 requires temporary_root"):
        CheckpointConfig(temporary_every=10)
    with pytest.raises(ValueError, match="permanent_every > 0 requires permanent_root"):
        CheckpointConfig(permanent_every=10)
    with pytest.raises(ValueError, match="save_final=True requires permanent_root"):
        CheckpointConfig(temporary_root=str(tmp_path / "tmp"), save_final=True)
    with pytest.raises(ValueError, match="distinct, non-overlapping"):
        CheckpointConfig(
            temporary_root=str(tmp_path / "ckpt"),
            permanent_root=str(tmp_path / "ckpt" / "perm"),
        )
    with pytest.raises(ValueError, match="distinct, non-overlapping"):
        CheckpointConfig(
            temporary_root="s3://bucket/run/ckpt/",
            permanent_root="s3://bucket/run/ckpt",
        )

    assert CheckpointConfig().save_final is False
    assert CheckpointConfig(temporary_root=str(tmp_path / "tmp")).save_final is False
    assert CheckpointConfig(permanent_root=str(tmp_path / "perm")).save_final is True
    assert (
        CheckpointConfig(
            permanent_root=str(tmp_path / "perm"), save_final=False
        ).save_final
        is False
    )


def test_two_tier_checkpoint_pruning_coincidence_and_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import shutil

    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.checkpointing import (
        CheckpointConfig,
        read_latest_checkpoint,
    )
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    temp_root = tmp_path / "ckpt_tmp"
    perm_root = tmp_path / "ckpt_perm"
    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )

    observed_commit_steps_at_prune: list[int] = []
    real_rmtree = shutil.rmtree

    def _checking_rmtree(path: object, *args: object, **kwargs: object) -> None:
        commit = read_latest_checkpoint(str(temp_root))
        assert commit is not None
        observed_commit_steps_at_prune.append(commit.step)
        assert Path(path) != Path(commit.checkpoint_uri)
        real_rmtree(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(shutil, "rmtree", _checking_rmtree)

    res = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=tmp_path / "metrics.jsonl",
            checkpoint=CheckpointConfig(
                temporary_root=str(temp_root),
                permanent_root=str(perm_root),
                temporary_every=1,
                temporary_keep=2,
                permanent_every=4,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            seq_len=32,
            global_batch_size=2,
            total_steps=7,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    assert res["final_step"] == 7

    # Steps 1, 2, 3, 5, 6 hit temporary (step 4 coincided with permanent_every=4;
    # step 7 hit default save_final=True). Keep=2 retains steps 5 and 6; prunes 1, 2, 3.
    temp_dirs = sorted(p.name for p in temp_root.iterdir() if p.is_dir())
    perm_dirs = sorted(p.name for p in perm_root.iterdir() if p.is_dir())
    assert temp_dirs == ["step_00000005", "step_00000006"]
    assert perm_dirs == ["step_00000004", "step_00000007"]
    assert observed_commit_steps_at_prune == [3, 5, 6]

    temp_latest = read_latest_checkpoint(str(temp_root))
    perm_latest = read_latest_checkpoint(str(perm_root))
    assert temp_latest is not None and temp_latest.step == 6
    assert perm_latest is not None and perm_latest.step == 7


def test_prune_checkpoint_history_never_deletes_active_latest(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from marin_dna.training.checkpointing import (
        CheckpointCommit,
        prune_checkpoint_history,
    )

    ckpt_root = tmp_path / "tmp_ckpt"
    for step in (1, 2, 3, 9):
        (ckpt_root / f"step_{step:08d}").mkdir(parents=True)
    active = CheckpointCommit(
        step=3,
        checkpoint_uri=str(ckpt_root / "step_00000003"),
        total_tokens=96,
        total_flops=1.0,
        git_sha="sha",
        timestamp_unix=1.0,
    )
    (ckpt_root / "latest.json").write_text("{}", encoding="utf-8")

    deleted = prune_checkpoint_history(str(ckpt_root), keep=1, active_commit=active)
    assert sorted(Path(p).name for p in deleted) == ["step_00000001", "step_00000002"]
    remaining = sorted(p.name for p in ckpt_root.iterdir())
    # Active step_00000003, latest.json, and uncommitted higher-step dir stay intact.
    assert remaining == ["latest.json", "step_00000003", "step_00000009"]


def test_unified_resume_prefers_newer_step_and_permanent_on_tie(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.checkpointing import (
        CheckpointConfig,
        TrainingStateful,
        save_dcp_checkpoint,
    )
    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        MarinHyperballOptimizer,
        OptimizerKind,
    )
    from marin_dna.training.trainer import TrainRunConfig, run_training

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )

    def _seed_checkpoint(root: Path, step: int) -> None:
        m = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        opt = MarinHyperballOptimizer(m.named_parameters(), HyperballOptimizerConfig())
        st = TrainingStateful(m, opt, step=step, total_tokens=step * 64)
        save_dcp_checkpoint(st, str(root), git_sha="seed", rank=0)

    # 1. Newer temporary (3) beats older permanent (2).
    temp_a = tmp_path / "case_a_tmp"
    perm_a = tmp_path / "case_a_perm"
    _seed_checkpoint(perm_a, 2)
    _seed_checkpoint(temp_a, 3)
    res_a = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=tmp_path / "metrics_a.jsonl",
            checkpoint=CheckpointConfig(
                temporary_root=str(temp_a),
                permanent_root=str(perm_a),
            ),
            optimizer=HyperballOptimizerConfig(kind=OptimizerKind.ADAMH),
            seq_len=32,
            global_batch_size=2,
            total_steps=4,
            bf16=False,
            validate_dataset_schema=False,
        )
    )
    assert res_a["loaded_checkpoint_step"] == 3
    assert res_a["loaded_checkpoint_tier"] == "temporary"
    assert res_a["final_step"] == 4

    # 2. Newer permanent (4) beats older temporary (2).
    temp_b = tmp_path / "case_b_tmp"
    perm_b = tmp_path / "case_b_perm"
    _seed_checkpoint(temp_b, 2)
    _seed_checkpoint(perm_b, 4)
    res_b = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=tmp_path / "metrics_b.jsonl",
            checkpoint=CheckpointConfig(
                temporary_root=str(temp_b),
                permanent_root=str(perm_b),
            ),
            optimizer=HyperballOptimizerConfig(kind=OptimizerKind.ADAMH),
            seq_len=32,
            global_batch_size=2,
            total_steps=5,
            bf16=False,
            validate_dataset_schema=False,
        )
    )
    assert res_b["loaded_checkpoint_step"] == 4
    assert res_b["loaded_checkpoint_tier"] == "permanent"
    assert res_b["final_step"] == 5

    # 3. Tie at step 3 prefers permanent.
    temp_c = tmp_path / "case_c_tmp"
    perm_c = tmp_path / "case_c_perm"
    _seed_checkpoint(temp_c, 3)
    _seed_checkpoint(perm_c, 3)
    res_c = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=tmp_path / "metrics_c.jsonl",
            checkpoint=CheckpointConfig(
                temporary_root=str(temp_c),
                permanent_root=str(perm_c),
            ),
            optimizer=HyperballOptimizerConfig(kind=OptimizerKind.ADAMH),
            seq_len=32,
            global_batch_size=2,
            total_steps=4,
            bf16=False,
            validate_dataset_schema=False,
        )
    )
    assert res_c["loaded_checkpoint_step"] == 3
    assert res_c["loaded_checkpoint_tier"] == "permanent"
    assert res_c["final_step"] == 4


def test_sigterm_falls_back_to_permanent_when_temporary_unconfigured(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import signal
    import time

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    perm_root = tmp_path / "perm_ckpt"
    metrics_path = tmp_path / "metrics.jsonl"
    repo_src = str(Path(__file__).resolve().parents[2] / "src")

    child_script = f"""
from pathlib import Path
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.checkpointing import CheckpointConfig
from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.trainer import TrainRunConfig, run_training

spec = BiMamba2MoeSpec(
    vocab_size=64, hidden_size=64, num_hidden_layers=1, num_heads=2,
    head_dim=64, expand=2, d_state=16, ngroups=1, d_conv=4, chunk_size=16,
    num_experts=4, num_experts_per_token=2, moe_intermediate_size=64,
    shared_expert_intermediate_size=64,
)
res = run_training(TrainRunConfig(
    model_spec=spec,
    data_prefix={str(ds)!r},
    metrics_path=Path({str(metrics_path)!r}),
    checkpoint=CheckpointConfig(
        permanent_root={str(perm_root)!r},
        permanent_every=100,
    ),
    optimizer=HyperballOptimizerConfig(kind=OptimizerKind.ADAMH, learning_rate=1e-2),
    seq_len=32,
    global_batch_size=2,
    total_steps=20,
    bf16=False,
    deterministic_debug=True,
    validate_dataset_schema=False,
))
assert res["preempted"] is True
assert 1 <= res["final_step"] < 20
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", child_script],
        env={**os.environ, "PYTHONPATH": repo_src},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 20.0
    while not metrics_path.exists() and time.monotonic() < deadline:
        assert proc.poll() is None, proc.communicate()
        time.sleep(0.05)
    assert metrics_path.exists()

    proc.send_signal(signal.SIGTERM)
    _stdout, stderr = proc.communicate(timeout=20.0)
    assert proc.returncode == 0, stderr

    latest = json.loads((perm_root / "latest.json").read_text(encoding="utf-8"))
    stopped_step = int(latest["step"])
    assert 1 <= stopped_step < 20

    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.checkpointing import CheckpointConfig
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    res2 = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=metrics_path,
            checkpoint=CheckpointConfig(
                permanent_root=str(perm_root),
                permanent_every=100,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            seq_len=32,
            global_batch_size=2,
            total_steps=20,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    assert res2["loaded_checkpoint_step"] == stopped_step
    assert res2["loaded_checkpoint_tier"] == "permanent"
    assert res2["final_step"] == 20


def _fsdp_two_tier_worker(
    rank: int,
    dp: int,
    port: int,
    ds_root: str,
    temp_root: str,
    perm_root: str,
    metrics_file: str,
    out_file: str,
) -> None:
    import dataclasses

    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import ParallelConfig
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.checkpointing import CheckpointConfig
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=dp)
    try:
        spec = BiMamba2MoeSpec(
            vocab_size=64,
            hidden_size=64,
            num_hidden_layers=1,
            num_heads=2,
            head_dim=64,
            expand=2,
            d_state=16,
            ngroups=1,
            d_conv=4,
            chunk_size=16,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        cfg = TrainRunConfig(
            model_spec=spec,
            data_prefix=ds_root,
            metrics_path=Path(metrics_file),
            parallel=ParallelConfig(dp=dp, cp=1, ep=1),
            checkpoint=CheckpointConfig(
                temporary_root=temp_root,
                permanent_root=perm_root,
                temporary_every=1,
                temporary_keep=2,
                permanent_every=4,
                save_final=False,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            seq_len=32,
            global_batch_size=dp,
            total_steps=6,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
        p1 = run_training(
            dataclasses.replace(cfg, max_steps_this_invocation=5),
        )
        p2 = run_training(cfg)
        if rank == 0:
            torch.save({"p1": p1, "p2": p2}, out_file)
    finally:
        dist.destroy_process_group()


def test_fsdp2_two_tier_rolling_pruning_and_resume(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    temp_root = tmp_path / "tmp_ckpt"
    perm_root = tmp_path / "perm_ckpt"
    out_file = tmp_path / "dist_res.pt"
    mp.spawn(
        _fsdp_two_tier_worker,
        args=(
            2,
            _free_tcp_port(),
            str(ds),
            str(temp_root),
            str(perm_root),
            str(tmp_path / "metrics.jsonl"),
            str(out_file),
        ),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, weights_only=False)
    assert res["p1"]["final_step"] == 5
    assert res["p2"]["loaded_checkpoint_step"] == 5
    assert res["p2"]["loaded_checkpoint_tier"] == "temporary"
    assert res["p2"]["final_step"] == 6
    assert sorted(p.name for p in temp_root.iterdir() if p.is_dir()) == [
        "step_00000005",
        "step_00000006",
    ]
    assert sorted(p.name for p in perm_root.iterdir() if p.is_dir()) == [
        "step_00000004"
    ]


@pytest.mark.parametrize("use_subprocess", [False, True])
def test_prefetching_parquet_loader_is_bitwise_identical_and_tracks_consumed_only(
    tmp_path: Path, use_subprocess: bool
) -> None:
    from marin_dna.training.data import (
        PrefetchingParquetLoader,
        SequentialParquetSampler,
        load_dataset_manifest,
    )

    dataset_root = _write_synthetic_parquet_dataset(tmp_path / "ds", window_size=64)
    info = load_dataset_manifest(str(dataset_root), require_phase1_strata=False)

    ref = SequentialParquetSampler(
        info.shards,
        global_batch_size=3,
        seed=42,
        seq_len=64,
    )
    try:
        with PrefetchingParquetLoader(
            info.shards,
            start_step=0,
            end_step=8,
            global_batch_size=3,
            sample_indices=range(3),
            seed=42,
            seq_len=64,
            num_workers=2,
            prefetch_steps=4,
            use_subprocess=use_subprocess,
        ) as loader:
            for step in range(4):
                b_ref, _sr, _st, a_ref = ref.sample_batch_with_meta(step, range(3))
                b_pre = loader.next_batch(step)
                np.testing.assert_array_equal(b_ref.input_ids, b_pre.input_ids)
                np.testing.assert_array_equal(b_ref.labels, b_pre.labels)
                np.testing.assert_array_equal(b_ref.is_lowercase, b_pre.is_lowercase)
                np.testing.assert_array_equal(
                    b_ref.attention_mask, b_pre.attention_mask
                )
                np.testing.assert_array_equal(b_ref.is_rc, b_pre.is_rc)
                assert loader.last_assignments == a_ref
            assert loader.touched_shards == ref.touched_shards
            assert loader.touched_strata == ref.touched_strata
    finally:
        ref.close()


def test_grad_accum_matches_single_microbatch_loss_and_weights(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    m_ga1 = tmp_path / "ga1.jsonl"
    m_ga2 = tmp_path / "ga2.jsonl"
    res1 = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=m_ga1,
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            seq_len=32,
            global_batch_size=4,
            grad_accum_steps=1,
            total_steps=3,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
            prefetch_workers=0,
            prefetch_steps=0,
        )
    )
    res2 = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=m_ga2,
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            seq_len=32,
            global_batch_size=4,
            grad_accum_steps=2,
            total_steps=3,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
            prefetch_workers=2,
            prefetch_steps=3,
        )
    )
    assert res1["final_step"] == res2["final_step"] == 3
    rows1 = [json.loads(ln) for ln in m_ga1.read_text(encoding="utf-8").splitlines()]
    rows2 = [json.loads(ln) for ln in m_ga2.read_text(encoding="utf-8").splitlines()]
    for r1, r2 in zip(rows1, rows2, strict=True):
        assert r1["train/loss"] == pytest.approx(r2["train/loss"], abs=1e-5)
        assert r1["optim/grad_norm"] == pytest.approx(r2["optim/grad_norm"], abs=1e-4)
        assert r1["moe/bias_std"] == pytest.approx(r2["moe/bias_std"], abs=1e-5)


@pytest.mark.parametrize("use_subprocess", [False, True])
def test_prefetching_parquet_loader_propagates_worker_exception_and_cancels_on_close(
    tmp_path: Path, use_subprocess: bool
) -> None:
    from marin_dna.training.data import (
        ParquetShardInfo,
        PrefetchingParquetLoader,
        load_dataset_manifest,
    )

    bad_shard = ParquetShardInfo(
        uri=str(tmp_path / "does_not_exist.parquet"),
        stratum="synthetic",
        windows=2,
        tokens=64,
        size_bytes=100,
        window_id_start=0,
        window_id_end=2,
    )
    with (
        PrefetchingParquetLoader(
            [bad_shard],
            start_step=0,
            end_step=4,
            global_batch_size=1,
            sample_indices=[0],
            seed=42,
            seq_len=32,
            num_workers=2,
            prefetch_steps=3,
            use_subprocess=use_subprocess,
        ) as bad_loader,
        pytest.raises(FileNotFoundError),
    ):
        bad_loader.next_batch(0)

    dataset_root = _write_synthetic_parquet_dataset(tmp_path / "ds")
    info = load_dataset_manifest(str(dataset_root), require_phase1_strata=False)
    loader = PrefetchingParquetLoader(
        info.shards,
        start_step=0,
        end_step=10,
        global_batch_size=1,
        sample_indices=[0],
        seed=42,
        seq_len=32,
        num_workers=2,
        prefetch_steps=4,
        use_subprocess=use_subprocess,
    )
    _ = loader.next_batch(0)
    loader.close()
    with pytest.raises(RuntimeError, match="closed"):
        loader.next_batch(1)


def test_subprocess_prefetch_loader_bounds_unexpected_exit_and_buffered_close(
    tmp_path: Path,
) -> None:
    import multiprocessing as mp
    import time

    from marin_dna.training.data import PrefetchingParquetLoader, load_dataset_manifest

    dataset_root = _write_synthetic_parquet_dataset(tmp_path / "ds")
    info = load_dataset_manifest(str(dataset_root), require_phase1_strata=False)

    # 1. step >= end_step raises IndexError cleanly without hanging on IPC queue.
    with PrefetchingParquetLoader(
        info.shards,
        start_step=0,
        end_step=2,
        global_batch_size=1,
        sample_indices=[0],
        seed=42,
        seq_len=32,
        num_workers=2,
        prefetch_steps=2,
        use_subprocess=True,
    ) as loader:
        _ = loader.next_batch(0)
        _ = loader.next_batch(1)
        with pytest.raises(IndexError, match="past end_step"):
            loader.next_batch(2)

    # 2. Subprocess constructor error forwards cleanly and repeated calls do not hang.
    with PrefetchingParquetLoader(
        [],
        start_step=0,
        end_step=4,
        global_batch_size=1,
        sample_indices=[0],
        seed=42,
        seq_len=32,
        num_workers=2,
        prefetch_steps=2,
        use_subprocess=True,
    ) as empty_loader:
        with pytest.raises(ValueError, match="shards must be non-empty"):
            empty_loader.next_batch(0)
        with pytest.raises(ValueError, match="shards must be non-empty"):
            empty_loader.next_batch(1)

    # 3. Unexpected child process crash (SIGKILL) surfaces RuntimeError promptly.
    before_pids = {p.pid for p in mp.active_children()}
    crash_loader = PrefetchingParquetLoader(
        info.shards,
        start_step=0,
        end_step=10,
        global_batch_size=1,
        sample_indices=[0],
        seed=42,
        seq_len=32,
        num_workers=2,
        prefetch_steps=2,
        use_subprocess=True,
    )
    try:
        _ = crash_loader.next_batch(0)
        children = [p for p in mp.active_children() if p.pid not in before_pids]
        assert len(children) == 1
        children[0].kill()
        children[0].join(timeout=2.0)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            for step in range(1, 10):
                crash_loader.next_batch(step)
        assert time.monotonic() - t0 < 5.0
    finally:
        crash_loader.close()

    # 4. Calling close() after partial consumption with full buffer exits promptly.
    buf_loader = PrefetchingParquetLoader(
        info.shards,
        start_step=0,
        end_step=20,
        global_batch_size=1,
        sample_indices=[0],
        seed=42,
        seq_len=32,
        num_workers=2,
        prefetch_steps=4,
        use_subprocess=True,
    )
    _ = buf_loader.next_batch(0)
    t_close = time.monotonic()
    buf_loader.close()
    assert time.monotonic() - t_close < 5.0


@pytest.mark.parametrize("opt_kind", ["adamh", "muonh"])
def test_triton_cuda_optimizer_matches_reference_adamh_and_muonh(
    opt_kind: str,
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton optimizer kernel parity test")

    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        MarinHyperballOptimizer,
        OptimizerKind,
    )

    device = torch.device("cuda")
    torch.manual_seed(91)
    m_tri = torch.nn.Module()
    m_tri.embed_tokens = torch.nn.Parameter(torch.randn(32, 64, device=device))
    m_tri.norm = torch.nn.Parameter(torch.ones(64, device=device))
    m_tri.proj = torch.nn.Parameter(torch.randn(128, 64, device=device))
    m_tri.experts = torch.nn.Parameter(torch.randn(8, 64, 128, device=device))
    m_tri.lm_head = torch.nn.Parameter(torch.randn(64, 64, device=device))
    m_tri.unused = torch.nn.Parameter(torch.full((16,), 1.5, device=device))

    m_ref = torch.nn.Module()
    for name, p_val in m_tri.named_parameters():
        setattr(m_ref, name, torch.nn.Parameter(p_val.detach().clone()))

    cfg_opt = HyperballOptimizerConfig(
        kind=OptimizerKind(opt_kind), learning_rate=1e-2, adam_lr=5e-3
    )
    o_tri = MarinHyperballOptimizer(m_tri.named_parameters(), cfg_opt)
    o_ref = MarinHyperballOptimizer(m_ref.named_parameters(), cfg_opt)
    o_ref._can_use_triton_cuda = lambda: False  # type: ignore[method-assign]

    for _ in range(3):
        for name, p_t in m_tri.named_parameters():
            if name == "unused":
                p_t.grad = None
                getattr(m_ref, name).grad = None
                continue
            g_val = torch.randn_like(p_t)
            p_t.grad = g_val.clone()
            getattr(m_ref, name).grad = g_val.clone()
        o_tri.step()
        o_ref.step()

    tol = 1e-3 if opt_kind == "muonh" else 5e-5
    for name, p_t in m_tri.named_parameters():
        torch.testing.assert_close(p_t, getattr(m_ref, name), atol=tol, rtol=tol)
    assert o_tri.last_step_norms.weight_norm == pytest.approx(
        o_ref.last_step_norms.weight_norm, abs=1e-3
    )
    assert o_tri.last_step_norms.update_norm == pytest.approx(
        o_ref.last_step_norms.update_norm, abs=1e-3
    )

    # Non-uniform per-parameter step counts (even when step tensor is on CUDA) must fall back cleanly.
    o_tri.state[m_tri.proj]["step"] = torch.tensor(99.0, device=device)
    assert o_tri._can_use_triton_cuda() is False


def test_wsm_and_wsd_lr_schedules_and_theorem31_weights_match_exact_math() -> None:
    import math

    from marin_dna.training.lr_schedule import (
        DecayCurve,
        LrScheduleConfig,
        LrScheduleKind,
        MergeCurve,
        MergeWindowConfig,
        compute_wsm_merge_weights,
        lr_schedule_multiplier,
        validate_schedule_and_merges,
    )

    # 1. WSM: linear warmup independent of total_steps, then constant 1.0 indefinitely.
    wsm = LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=4)
    short_curve = [
        lr_schedule_multiplier(s, total_steps=6, config=wsm) for s in range(6)
    ]
    long_curve = [
        lr_schedule_multiplier(s, total_steps=500, config=wsm) for s in range(6)
    ]
    assert short_curve == long_curve
    assert short_curve == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
    # Extending a run still in warmup does not shift earlier steps either.
    assert lr_schedule_multiplier(1, total_steps=2, config=wsm) == 0.5

    # 2. WSD: linear and 1-sqrt tail decay, plus branched cooldown parity.
    wsd_lin = LrScheduleConfig(
        kind=LrScheduleKind.WSD,
        warmup_steps=2,
        decay_steps=4,
        decay_curve=DecayCurve.LINEAR,
    )
    assert wsd_lin.min_lr_ratio == pytest.approx(0.05)
    vals_lin = [
        lr_schedule_multiplier(s, total_steps=10, config=wsd_lin) for s in range(10)
    ]
    assert vals_lin[:6] == [0.5, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert vals_lin[6:] == pytest.approx([0.7625, 0.525, 0.2875, 0.05])

    wsd_sqrt = LrScheduleConfig(
        kind=LrScheduleKind.WSD,
        warmup_steps=2,
        decay_steps=4,
        decay_curve=DecayCurve.ONE_MINUS_SQRT,
        min_lr_ratio=0.1,
    )
    vals_sqrt = [
        lr_schedule_multiplier(s, total_steps=10, config=wsd_sqrt) for s in range(10)
    ]
    expected_tail = [0.1 + 0.9 * (1.0 - math.sqrt(k / 4.0)) for k in (1, 2, 3, 4)]
    assert vals_sqrt[:6] == [0.5, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert vals_sqrt[6:] == pytest.approx(expected_tail)

    # Branched WSD cooldown from step 6 with warmup_steps=0 matches single-run tail identically.
    branch_wsd = LrScheduleConfig(
        kind=LrScheduleKind.WSD,
        warmup_steps=0,
        decay_steps=4,
        decay_curve=DecayCurve.ONE_MINUS_SQRT,
        min_lr_ratio=0.1,
    )
    assert [
        lr_schedule_multiplier(s, total_steps=10, config=branch_wsd)
        for s in range(6, 10)
    ] == pytest.approx(expected_tail)

    # 3. Theorem 3.1 weights: exact N=1, mean, 1-sqrt, and telescoping SGD oracle.
    assert compute_wsm_merge_weights(1, MergeCurve.MEAN) == (1.0,)
    assert compute_wsm_merge_weights(1, MergeCurve.ONE_MINUS_SQRT) == (1.0,)
    assert compute_wsm_merge_weights(5, MergeCurve.MEAN) == pytest.approx([0.2] * 5)

    rng = np.random.default_rng(7)
    for curve in (MergeCurve.MEAN, MergeCurve.ONE_MINUS_SQRT):
        for n in (2, 4, 7):
            coeffs = compute_wsm_merge_weights(n, curve)
            assert sum(coeffs) == pytest.approx(1.0, abs=1e-12)
            assert all(c > 0.0 for c in coeffs)
            # Independent telescoping oracle: sum_j c_j * theta_j == theta_0 + sum_{k=1}^{N-1} w(k/N) * delta_k.
            theta_0 = rng.normal(size=8)
            deltas = rng.normal(size=(n - 1, 8))
            snapshots = [theta_0]
            for d in deltas:
                snapshots.append(snapshots[-1] + d)
            merged = sum(c * s for c, s in zip(coeffs, snapshots, strict=True))
            w_vals = [
                1.0 - (k / n) if curve is MergeCurve.MEAN else 1.0 - math.sqrt(k / n)
                for k in range(1, n)
            ]
            oracle = theta_0 + sum(w * d for w, d in zip(w_vals, deltas, strict=True))
            np.testing.assert_allclose(merged, oracle, atol=1e-12, rtol=1e-12)

    # 4. Snapshot scheduling semantics and contradiction rejection.
    w_end = MergeWindowConfig(name="end", window_steps=6, snapshot_every=2)
    assert w_end.snapshot_steps(10) == (6, 8, 10)
    w_single = MergeWindowConfig(name="one", window_steps=3, snapshot_every=3)
    assert w_single.snapshot_steps(10) == (10,)
    assert w_single.merge_weights(10) == (1.0,)

    # WSM with zero merge windows requires no permanent_root.
    validate_schedule_and_merges(wsm, (), total_steps=10, permanent_root=None)

    with pytest.raises(ValueError, match="WSM schedule does not accept"):
        LrScheduleConfig(kind=LrScheduleKind.WSM, decay_steps=5)
    with pytest.raises(ValueError, match="WSM schedule does not accept"):
        LrScheduleConfig(kind=LrScheduleKind.WSM, min_lr_ratio=0.05)
    with pytest.raises(ValueError, match="MergeWindowConfig.name"):
        MergeWindowConfig(name="eval.10k", window_steps=4, snapshot_every=2)
    with pytest.raises(ValueError, match="exceeds total_steps"):
        wsd_lin.validate_for_total_steps(5)
    with pytest.raises(ValueError, match="permanent_root"):
        validate_schedule_and_merges(wsm, (w_end,), total_steps=10, permanent_root=None)
    with pytest.raises(ValueError, match="only supported with the WSM"):
        validate_schedule_and_merges(
            wsd_lin, (w_end,), total_steps=10, permanent_root="/tmp/perm"
        )
    with pytest.raises(ValueError, match="Duplicate merge window name"):
        validate_schedule_and_merges(
            wsm, (w_end, w_end), total_steps=10, permanent_root="/tmp/perm"
        )
    with pytest.raises(ValueError, match="exceeds total_steps"):
        validate_schedule_and_merges(
            wsm,
            (
                MergeWindowConfig(
                    name="late", window_steps=4, snapshot_every=2, target_step=12
                ),
            ),
            total_steps=10,
            permanent_root="/tmp/perm",
        )


def _tiny_test_spec():
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

    return BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )


def test_wsd_single_run_and_branched_cooldown_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from marin_dna.training.checkpoint_config import CheckpointConfig
    from marin_dna.training.lr_schedule import (
        DecayCurve,
        LrScheduleConfig,
        LrScheduleKind,
        MergeCurve,
        MergeWindowConfig,
        lr_schedule_multiplier,
    )
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    spec = _tiny_test_spec()
    peak_lr = 1e-2

    # Single-run WSD (1-sqrt) checks exact per-step optim/lr in metrics.jsonl.
    wsd_cfg = LrScheduleConfig(
        kind=LrScheduleKind.WSD,
        warmup_steps=2,
        decay_steps=4,
        decay_curve=DecayCurve.ONE_MINUS_SQRT,
        min_lr_ratio=0.05,
    )
    wsd_metrics = tmp_path / "wsd_single.jsonl"
    res_single = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=wsd_metrics,
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=peak_lr
            ),
            lr_schedule=wsd_cfg,
            seq_len=32,
            global_batch_size=2,
            total_steps=8,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    assert res_single["final_step"] == 8
    rows = [
        json.loads(ln) for ln in wsd_metrics.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["optim/lr"] for r in rows] == pytest.approx(
        [
            peak_lr * lr_schedule_multiplier(s, total_steps=8, config=wsd_cfg)
            for s in range(8)
        ]
    )

    # WSM run saving permanent checkpoint at step 4 (while a merge window is active at step 4!)
    wsm_perm = tmp_path / "wsm_perm"
    run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=tmp_path / "wsm.jsonl",
            checkpoint=CheckpointConfig(
                permanent_root=str(wsm_perm),
                permanent_every=4,
                save_final=False,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=peak_lr
            ),
            lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=2),
            merge_windows=(
                MergeWindowConfig(
                    name="tail",
                    window_steps=6,
                    snapshot_every=2,
                    curve=MergeCurve.MEAN,
                    target_step=6,
                ),
            ),
            seq_len=32,
            global_batch_size=2,
            total_steps=6,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )

    # Branch a WSD linear cooldown from step 4 -> 8 via init_from into an independent root.
    branch_perm = tmp_path / "branch_perm"
    branch_metrics = tmp_path / "branch.jsonl"
    branch_sched = LrScheduleConfig(
        kind=LrScheduleKind.WSD,
        warmup_steps=0,
        decay_steps=4,
        decay_curve=DecayCurve.LINEAR,
        min_lr_ratio=0.05,
    )
    res_branch = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=branch_metrics,
            checkpoint=CheckpointConfig(
                permanent_root=str(branch_perm),
                init_from=str(wsm_perm / "step_00000004"),
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=peak_lr
            ),
            lr_schedule=branch_sched,
            seq_len=32,
            global_batch_size=2,
            total_steps=8,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    assert res_branch["loaded_from_init"] is True
    assert res_branch["loaded_checkpoint_step"] == 4
    assert res_branch["final_step"] == 8
    b_rows = [
        json.loads(ln) for ln in branch_metrics.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["step"] for r in b_rows] == [4, 5, 6, 7]
    assert [r["optim/lr"] for r in b_rows] == pytest.approx(
        [
            peak_lr * lr_schedule_multiplier(s, total_steps=8, config=branch_sched)
            for s in range(4, 8)
        ]
    )
    # Parent checkpoint root stays completely unmodified (still at step 4).
    parent_latest = json.loads((wsm_perm / "latest.json").read_text(encoding="utf-8"))
    assert parent_latest["step"] == 4

    # Strict DCP load on init_from ignores parent wsm_merges keys but must fail fast on
    # mismatched optimizer state (AdamH ckpt -> MuonH run) or model architecture.
    import dataclasses

    from torch.distributed.checkpoint.api import CheckpointException

    with pytest.raises(
        CheckpointException, match="Missing key in checkpoint state_dict"
    ):
        run_training(
            TrainRunConfig(
                model_spec=spec,
                data_prefix=str(ds),
                metrics_path=tmp_path / "branch_bad_opt.jsonl",
                checkpoint=CheckpointConfig(
                    init_from=str(wsm_perm / "step_00000004"),
                ),
                optimizer=HyperballOptimizerConfig(
                    kind=OptimizerKind.MUONH, learning_rate=peak_lr
                ),
                lr_schedule=branch_sched,
                seq_len=32,
                global_batch_size=2,
                total_steps=8,
                bf16=False,
                deterministic_debug=True,
                validate_dataset_schema=False,
            )
        )
    with pytest.raises(
        CheckpointException, match="Missing key in checkpoint state_dict"
    ):
        run_training(
            TrainRunConfig(
                model_spec=dataclasses.replace(spec, num_hidden_layers=2),
                data_prefix=str(ds),
                metrics_path=tmp_path / "branch_bad_model.jsonl",
                checkpoint=CheckpointConfig(
                    init_from=str(wsm_perm / "step_00000004"),
                ),
                optimizer=HyperballOptimizerConfig(
                    kind=OptimizerKind.ADAMH, learning_rate=peak_lr
                ),
                lr_schedule=branch_sched,
                seq_len=32,
                global_batch_size=2,
                total_steps=8,
                bf16=False,
                deterministic_debug=True,
                validate_dataset_schema=False,
            )
        )


def test_wsm_multi_accumulator_exact_average_reprojection_and_zero_inactive_state(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.distributed.checkpoint as dcp

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.training.checkpoint_config import CheckpointConfig
    from marin_dna.training.lr_schedule import (
        LrScheduleConfig,
        LrScheduleKind,
        MergeCurve,
        MergeWindowConfig,
        compute_wsm_merge_weights,
    )
    from marin_dna.training.merging import load_merged_checkpoint
    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        OptimizerKind,
        is_hyperball_constrained,
    )
    from marin_dna.training.trainer import TrainRunConfig, run_training

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    spec = _tiny_test_spec()

    # 1. Baseline WSM run with ZERO merge windows saving every step permanently so we
    #    have exact independent ground-truth snapshots at steps 2, 4, 6, 8.
    ref_perm = tmp_path / "ref_perm"
    ref_metrics = tmp_path / "ref_metrics.jsonl"
    res_ref = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=ref_metrics,
            checkpoint=CheckpointConfig(
                permanent_root=str(ref_perm),
                permanent_every=1,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.MUONH, learning_rate=2e-2, adam_lr=5e-3
            ),
            lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=2),
            seq_len=32,
            global_batch_size=2,
            total_steps=8,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    assert res_ref["merged_checkpoints"] == []

    # Load independent ground-truth model snapshots at steps 2, 4, 6, 8.
    ref_snaps: dict[int, dict[str, torch.Tensor]] = {}
    for s in (2, 4, 6, 8):
        m = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        reader = dcp.FileSystemReader(str(ref_perm / f"step_{s:08d}"))
        sd = m.state_dict()
        dcp.load(
            {"app": {"model": sd}},
            storage_reader=reader,
        )
        ref_snaps[s] = {k: v.detach().float().clone() for k, v in sd.items()}

    # 2. Multi-accumulator WSM run:
    #    - mid_mean: steps (2, 4), flushes at step 4 (mid-run milestone)
    #    - end_mean: steps (4, 6, 8), flushes at step 8
    #    - end_1sqrt: steps (4, 6, 8), flushes at step 8
    #    - end_1sqrt_reproj: steps (4, 6, 8), reproject_hyperball=True, flushes at step 8
    perm_root = tmp_path / "wsm_perm"
    temp_root = tmp_path / "wsm_tmp"
    wsm_metrics = tmp_path / "wsm_metrics.jsonl"
    windows = (
        MergeWindowConfig(
            name="mid_mean",
            window_steps=4,
            snapshot_every=2,
            curve=MergeCurve.MEAN,
            target_step=4,
        ),
        MergeWindowConfig(
            name="end_mean",
            window_steps=6,
            snapshot_every=2,
            curve=MergeCurve.MEAN,
        ),
        MergeWindowConfig(
            name="end_1sqrt",
            window_steps=6,
            snapshot_every=2,
            curve=MergeCurve.ONE_MINUS_SQRT,
        ),
        MergeWindowConfig(
            name="end_1sqrt_reproj",
            window_steps=6,
            snapshot_every=2,
            curve=MergeCurve.ONE_MINUS_SQRT,
            reproject_hyperball=True,
        ),
    )
    res_wsm = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=wsm_metrics,
            checkpoint=CheckpointConfig(
                temporary_root=str(temp_root),
                permanent_root=str(perm_root),
                temporary_every=1,
                temporary_keep=10,
                permanent_every=8,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.MUONH, learning_rate=2e-2, adam_lr=5e-3
            ),
            lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=2),
            merge_windows=windows,
            seq_len=32,
            global_batch_size=2,
            total_steps=8,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )

    # Live training trajectory is identical (accumulators never touch live weights/optimizer).
    ref_rows = [
        json.loads(ln) for ln in ref_metrics.read_text(encoding="utf-8").splitlines()
    ]
    wsm_rows = [
        json.loads(ln) for ln in wsm_metrics.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["train/loss"] for r in wsm_rows] == [r["train/loss"] for r in ref_rows]

    # Verify ZERO accumulator state outside active windows in live DCP metadata:
    # - step 1: before any snapshot -> ZERO wsm_merges keys
    # - step 2: only mid_mean active (end_* start at step 4)
    # - step 4: mid_mean JUST flushed (zero state), end_* active
    # - step 8: all windows flushed -> ZERO wsm_merges keys
    def _wsm_windows_in_ckpt(ckpt_dir: Path) -> set[str]:
        meta = dcp.FileSystemReader(str(ckpt_dir)).read_metadata()
        return {
            k[len("app.wsm_merges.") :].split(".", 1)[0]
            for k in meta.state_dict_metadata
            if k.startswith("app.wsm_merges.")
        }

    assert _wsm_windows_in_ckpt(temp_root / "step_00000001") == set()
    assert _wsm_windows_in_ckpt(temp_root / "step_00000002") == {"mid_mean"}
    assert _wsm_windows_in_ckpt(temp_root / "step_00000004") == {
        "end_mean",
        "end_1sqrt",
        "end_1sqrt_reproj",
    }
    assert _wsm_windows_in_ckpt(perm_root / "step_00000008") == set()

    # Verify all 4 weights-only merged artifacts exist under permanent_root/merged/,
    # contain zero optimizer keys, and match independent weighted-average oracles.
    by_name = {c["name"]: c for c in res_wsm["merged_checkpoints"]}
    assert set(by_name.keys()) == {
        "mid_mean",
        "end_mean",
        "end_1sqrt",
        "end_1sqrt_reproj",
    }

    for name, snap_steps, curve, reproj in (
        ("mid_mean", (2, 4), MergeCurve.MEAN, False),
        ("end_mean", (4, 6, 8), MergeCurve.MEAN, False),
        ("end_1sqrt", (4, 6, 8), MergeCurve.ONE_MINUS_SQRT, False),
        ("end_1sqrt_reproj", (4, 6, 8), MergeCurve.ONE_MINUS_SQRT, True),
    ):
        uri = by_name[name]["checkpoint_uri"]
        merged_meta = dcp.FileSystemReader(uri).read_metadata()
        assert all(k.startswith("model.") for k in merged_meta.state_dict_metadata)
        assert not any("optimizer" in k for k in merged_meta.state_dict_metadata)

        loaded_model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        commit = load_merged_checkpoint(loaded_model, uri)
        assert commit is not None
        assert commit.name == name
        assert commit.snapshot_steps == snap_steps
        assert commit.reproject_hyperball is reproj

        coeffs = compute_wsm_merge_weights(len(snap_steps), curve)
        loaded_sd = loaded_model.state_dict()
        param_names = {n for n, _ in loaded_model.named_parameters()}
        final_live_sd = ref_snaps[snap_steps[-1]]

        # Router bias persistent buffer must be weighted-averaged too.
        assert "model.layers.0.moe.router_bias" in loaded_sd
        for k, actual in loaded_sd.items():
            expected = sum(
                c * ref_snaps[s][k] for c, s in zip(coeffs, snap_steps, strict=True)
            )
            if reproj and k in param_names and is_hyperball_constrained(k, actual):
                if actual.ndim == 2:
                    t_norm = final_live_sd[k].norm()
                    expected = expected * (t_norm / expected.norm())
                    assert float(actual.float().norm()) == pytest.approx(
                        float(t_norm), rel=1e-5
                    )
                else:
                    rdims = tuple(range(1, actual.ndim))
                    t_norm = (
                        final_live_sd[k].square().sum(dim=rdims, keepdim=True).sqrt()
                    )
                    e_norm = expected.square().sum(dim=rdims, keepdim=True).sqrt()
                    expected = expected * (t_norm / e_norm)
                    torch.testing.assert_close(
                        actual.float().square().sum(dim=rdims, keepdim=True).sqrt(),
                        t_norm,
                        atol=1e-5,
                        rtol=1e-5,
                    )
            torch.testing.assert_close(actual.float(), expected, atol=1e-5, rtol=1e-5)


def test_wsm_hard_kill_and_sigterm_resume_fidelity_across_active_merge_window(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import signal
    import time

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.training.checkpoint_config import CheckpointConfig
    from marin_dna.training.lr_schedule import (
        LrScheduleConfig,
        LrScheduleKind,
        MergeCurve,
        MergeWindowConfig,
    )
    from marin_dna.training.merging import load_merged_checkpoint
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    spec = _tiny_test_spec()
    windows = (
        MergeWindowConfig(
            name="w_1sqrt",
            window_steps=6,
            snapshot_every=2,
            curve=MergeCurve.ONE_MINUS_SQRT,
        ),
        MergeWindowConfig(
            name="w_mean_reproj",
            window_steps=6,
            snapshot_every=2,
            curve=MergeCurve.MEAN,
            reproject_hyperball=True,
        ),
    )

    # 1. Uninterrupted reference run (steps 0..8, snapshots at 4, 6, 8).
    ref_perm = tmp_path / "ref_perm"
    res_ref = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=tmp_path / "ref.jsonl",
            checkpoint=CheckpointConfig(permanent_root=str(ref_perm)),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
            merge_windows=windows,
            seq_len=32,
            global_batch_size=2,
            total_steps=8,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    ref_uris = {c["name"]: c["checkpoint_uri"] for c in res_ref["merged_checkpoints"]}

    # 2. Real hard-kill (SIGKILL): temporary_every=2 commits step 4 (mid-window after
    #    snapshot j=0); kill immediately with SIGKILL after step 5 starts/logs so step 5
    #    is lost, then resume from temp step 4 and complete step 8.
    hk_tmp = tmp_path / "hk_tmp"
    hk_perm = tmp_path / "hk_perm"
    hk_metrics = tmp_path / "hk.jsonl"
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    hk_child_code = f"""
import time
from pathlib import Path
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.lr_schedule import (
    LrScheduleConfig, LrScheduleKind, MergeCurve, MergeWindowConfig,
)
from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.trainer import TrainRunConfig, run_training

spec = BiMamba2MoeSpec(
    vocab_size=64, hidden_size=64, num_hidden_layers=1, num_heads=2,
    head_dim=64, expand=2, d_state=16, ngroups=1, d_conv=4, chunk_size=16,
    num_experts=4, num_experts_per_token=2, moe_intermediate_size=64,
    shared_expert_intermediate_size=64,
)
run_training(TrainRunConfig(
    model_spec=spec,
    data_prefix={str(ds)!r},
    metrics_path=Path({str(hk_metrics)!r}),
    checkpoint=CheckpointConfig(
        temporary_root={str(hk_tmp)!r},
        permanent_root={str(hk_perm)!r},
        temporary_every=2,
        temporary_keep=2,
        save_final=False,
    ),
    optimizer=HyperballOptimizerConfig(kind=OptimizerKind.ADAMH, learning_rate=1e-2),
    lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
    merge_windows=(
        MergeWindowConfig(name="w_1sqrt", window_steps=6, snapshot_every=2, curve=MergeCurve.ONE_MINUS_SQRT),
        MergeWindowConfig(name="w_mean_reproj", window_steps=6, snapshot_every=2, curve=MergeCurve.MEAN, reproject_hyperball=True),
    ),
    seq_len=32,
    global_batch_size=2,
    total_steps=8,
    bf16=False,
    deterministic_debug=True,
    validate_dataset_schema=False,
    max_steps_this_invocation=5,
))
time.sleep(60.0)
"""
    hk_proc = subprocess.Popen(
        [sys.executable, "-c", hk_child_code],
        env={**os.environ, "PYTHONPATH": repo_src},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    hk_deadline = time.monotonic() + 30.0
    while time.monotonic() < hk_deadline:
        if (hk_tmp / "latest.json").exists() and hk_metrics.exists():
            latest_hk = json.loads((hk_tmp / "latest.json").read_text(encoding="utf-8"))
            hk_lines = [
                ln
                for ln in hk_metrics.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if int(latest_hk["step"]) == 4 and len(hk_lines) >= 5:
                break
        assert hk_proc.poll() is None, hk_proc.communicate()
        time.sleep(0.02)
    hk_proc.send_signal(signal.SIGKILL)
    hk_proc.wait(timeout=10.0)
    assert hk_proc.returncode == -signal.SIGKILL

    p2 = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=hk_metrics,
            checkpoint=CheckpointConfig(
                temporary_root=str(hk_tmp),
                permanent_root=str(hk_perm),
                temporary_every=2,
                temporary_keep=2,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
            merge_windows=windows,
            seq_len=32,
            global_batch_size=2,
            total_steps=8,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    assert p2["loaded_checkpoint_step"] == 4
    assert p2["loaded_checkpoint_tier"] == "temporary"
    assert p2["final_step"] == 8
    hk_uris = {c["name"]: c["checkpoint_uri"] for c in p2["merged_checkpoints"]}

    # 3. SIGTERM preemption inside active merge window: trigger real SIGTERM
    #    deterministically when step 4 (completed_step 5, mid-window [4, 8)) is logged
    #    so the test cannot race against total_steps=8.
    sig_tmp = tmp_path / "sig_tmp"
    sig_perm = tmp_path / "sig_perm"
    sig_metrics = tmp_path / "sig.jsonl"
    child_code = f"""
import os
import signal
from pathlib import Path
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.lr_schedule import (
    LrScheduleConfig, LrScheduleKind, MergeCurve, MergeWindowConfig,
)
from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.telemetry import MetricsTracker
from marin_dna.training.trainer import TrainRunConfig, run_training

_orig_log = MetricsTracker.log
def _sigterm_on_step_4(self, step, metrics):
    _orig_log(self, step, metrics)
    if step == 4:
        os.kill(os.getpid(), signal.SIGTERM)
MetricsTracker.log = _sigterm_on_step_4

spec = BiMamba2MoeSpec(
    vocab_size=64, hidden_size=64, num_hidden_layers=1, num_heads=2,
    head_dim=64, expand=2, d_state=16, ngroups=1, d_conv=4, chunk_size=16,
    num_experts=4, num_experts_per_token=2, moe_intermediate_size=64,
    shared_expert_intermediate_size=64,
)
res = run_training(TrainRunConfig(
    model_spec=spec,
    data_prefix={str(ds)!r},
    metrics_path=Path({str(sig_metrics)!r}),
    checkpoint=CheckpointConfig(
        temporary_root={str(sig_tmp)!r},
        permanent_root={str(sig_perm)!r},
        temporary_every=100,
    ),
    optimizer=HyperballOptimizerConfig(kind=OptimizerKind.ADAMH, learning_rate=1e-2),
    lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
    merge_windows=(
        MergeWindowConfig(name="w_1sqrt", window_steps=6, snapshot_every=2, curve=MergeCurve.ONE_MINUS_SQRT),
        MergeWindowConfig(name="w_mean_reproj", window_steps=6, snapshot_every=2, curve=MergeCurve.MEAN, reproject_hyperball=True),
    ),
    seq_len=32,
    global_batch_size=2,
    total_steps=8,
    bf16=False,
    deterministic_debug=True,
    validate_dataset_schema=False,
))
assert res["preempted"] is True
assert res["final_step"] == 5
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        env={**os.environ, "PYTHONPATH": repo_src},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _stdout, stderr = proc.communicate(timeout=30.0)
    assert proc.returncode == 0, stderr

    res_sig = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=sig_metrics,
            checkpoint=CheckpointConfig(
                temporary_root=str(sig_tmp),
                permanent_root=str(sig_perm),
                temporary_every=100,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
            merge_windows=windows,
            seq_len=32,
            global_batch_size=2,
            total_steps=8,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    assert res_sig["loaded_checkpoint_step"] == 5
    assert res_sig["final_step"] == 8
    sig_uris = {c["name"]: c["checkpoint_uri"] for c in res_sig["merged_checkpoints"]}

    # Bitwise-identical merged weights across uninterrupted, hard-kill resume, and SIGTERM resume.
    for name in ("w_1sqrt", "w_mean_reproj"):
        m_ref = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        m_hk = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        m_sig = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        load_merged_checkpoint(m_ref, ref_uris[name])
        load_merged_checkpoint(m_hk, hk_uris[name])
        load_merged_checkpoint(m_sig, sig_uris[name])
        for k, v_ref in m_ref.state_dict().items():
            assert torch.equal(v_ref, m_hk.state_dict()[k]), (
                f"hard-kill mismatch on {name}.{k}"
            )
            assert torch.equal(v_ref, m_sig.state_dict()[k]), (
                f"sigterm mismatch on {name}.{k}"
            )

    # Missing active merge state on resume must fail fast.
    with pytest.raises(ValueError, match="missing active WSM merge state"):
        run_training(
            TrainRunConfig(
                model_spec=spec,
                data_prefix=str(ds),
                metrics_path=tmp_path / "mismatch.jsonl",
                checkpoint=CheckpointConfig(
                    temporary_root=str(hk_tmp),
                    permanent_root=str(tmp_path / "mismatch_perm"),
                    temporary_every=2,
                ),
                optimizer=HyperballOptimizerConfig(
                    kind=OptimizerKind.ADAMH, learning_rate=1e-2
                ),
                lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
                merge_windows=(
                    MergeWindowConfig(
                        name="brand_new_window",
                        window_steps=6,
                        snapshot_every=2,
                        curve=MergeCurve.MEAN,
                    ),
                ),
                seq_len=32,
                global_batch_size=2,
                total_steps=8,
                bf16=False,
                deterministic_debug=True,
                validate_dataset_schema=False,
            )
        )

    # Changing curve or (window_steps, snapshot_every) mid-window (even when count/last at
    # step 5 match!) must fail fast instead of mixing incompatible Theorem 3.1 weights.
    for mutated_w1 in (
        MergeWindowConfig(
            name="w_1sqrt",
            window_steps=6,
            snapshot_every=2,
            curve=MergeCurve.MEAN,
        ),
        MergeWindowConfig(
            name="w_1sqrt",
            window_steps=5,
            snapshot_every=4,
            curve=MergeCurve.ONE_MINUS_SQRT,
        ),
    ):
        with pytest.raises(ValueError, match="Checkpoint merge config mismatch"):
            run_training(
                TrainRunConfig(
                    model_spec=spec,
                    data_prefix=str(ds),
                    metrics_path=tmp_path / "mutated_merge.jsonl",
                    checkpoint=CheckpointConfig(
                        temporary_root=str(sig_tmp),
                        permanent_root=str(tmp_path / "mutated_perm"),
                        temporary_every=100,
                    ),
                    optimizer=HyperballOptimizerConfig(
                        kind=OptimizerKind.ADAMH, learning_rate=1e-2
                    ),
                    lr_schedule=LrScheduleConfig(
                        kind=LrScheduleKind.WSM, warmup_steps=1
                    ),
                    merge_windows=(mutated_w1, windows[1]),
                    seq_len=32,
                    global_batch_size=2,
                    total_steps=8,
                    bf16=False,
                    deterministic_debug=True,
                    validate_dataset_schema=False,
                )
            )


def _fsdp_ep_wsm_worker(
    rank: int,
    dp: int,
    ep: int,
    port: int,
    ds_root: str,
    ref_perm: str,
    res_tmp: str,
    res_perm: str,
    out_file: str,
) -> None:
    import dataclasses

    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import ParallelConfig, build_parallel_mesh
    from marin_dna.backends.engine import apply_fsdp2, export_canonical_state_dict
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.training.checkpoint_config import CheckpointConfig
    from marin_dna.training.lr_schedule import (
        LrScheduleConfig,
        LrScheduleKind,
        MergeCurve,
        MergeWindowConfig,
    )
    from marin_dna.training.merging import load_merged_checkpoint
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=dp)
    try:
        spec = _tiny_test_spec()
        windows = (
            MergeWindowConfig(
                name="mid_mean",
                window_steps=4,
                snapshot_every=2,
                curve=MergeCurve.MEAN,
                target_step=4,
            ),
            MergeWindowConfig(
                name="end_1sqrt_reproj",
                window_steps=6,
                snapshot_every=2,
                curve=MergeCurve.ONE_MINUS_SQRT,
                reproject_hyperball=True,
            ),
        )
        ref_res = run_training(
            TrainRunConfig(
                model_spec=spec,
                data_prefix=ds_root,
                metrics_path=Path(ref_perm) / "metrics.jsonl",
                parallel=ParallelConfig(dp=dp, cp=1, ep=ep),
                checkpoint=CheckpointConfig(permanent_root=ref_perm),
                optimizer=HyperballOptimizerConfig(
                    kind=OptimizerKind.ADAMH, learning_rate=2e-2
                ),
                lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
                merge_windows=windows,
                seq_len=32,
                global_batch_size=dp,
                total_steps=8,
                bf16=False,
                deterministic_debug=True,
                validate_dataset_schema=False,
            )
        )

        # Interrupted run: stops at step 5 (temp ckpt at step 4), resumes to step 8.
        res_cfg = TrainRunConfig(
            model_spec=spec,
            data_prefix=ds_root,
            metrics_path=Path(res_perm) / "metrics.jsonl",
            parallel=ParallelConfig(dp=dp, cp=1, ep=ep),
            checkpoint=CheckpointConfig(
                temporary_root=res_tmp,
                permanent_root=res_perm,
                temporary_every=2,
                temporary_keep=2,
                save_final=False,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=2e-2
            ),
            lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
            merge_windows=windows,
            seq_len=32,
            global_batch_size=dp,
            total_steps=8,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
            max_steps_this_invocation=5,
        )
        p1 = run_training(res_cfg)
        p2 = run_training(dataclasses.replace(res_cfg, max_steps_this_invocation=None))

        # Load merged checkpoint back into a fresh FSDP2+EP model and gather canonical state_dict.
        mesh = build_parallel_mesh(
            ParallelConfig(dp=dp, cp=1, ep=ep), device_type="cpu"
        )
        ref_uri = next(
            c["checkpoint_uri"]
            for c in ref_res["merged_checkpoints"]
            if c["name"] == "end_1sqrt_reproj"
        )
        res_uri = next(
            c["checkpoint_uri"]
            for c in p2["merged_checkpoints"]
            if c["name"] == "end_1sqrt_reproj"
        )
        m_ref_sharded = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        apply_fsdp2(
            m_ref_sharded, mesh, param_dtype=torch.float32, reduce_dtype=torch.float32
        )
        load_merged_checkpoint(
            m_ref_sharded,
            ref_uri,
            parallel_mesh=mesh,
            global_num_experts=spec.num_experts,
        )
        sd_ref_sharded = export_canonical_state_dict(m_ref_sharded, mesh)

        m_res_sharded = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        apply_fsdp2(
            m_res_sharded, mesh, param_dtype=torch.float32, reduce_dtype=torch.float32
        )
        load_merged_checkpoint(
            m_res_sharded,
            res_uri,
            parallel_mesh=mesh,
            global_num_experts=spec.num_experts,
        )
        sd_res_sharded = export_canonical_state_dict(m_res_sharded, mesh)

        if rank == 0:
            torch.save(
                {
                    "p1_step": p1["final_step"],
                    "p2_loaded": p2["loaded_checkpoint_step"],
                    "ref_uri": ref_uri,
                    "sd_ref_sharded": sd_ref_sharded,
                    "sd_res_sharded": sd_res_sharded,
                },
                out_file,
            )
    finally:
        dist.destroy_process_group()


def test_fsdp2_ep_wsm_multi_accumulator_resume_and_cross_topology_merged_load(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.training.merging import load_merged_checkpoint

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    ref_perm = tmp_path / "ref_perm"
    res_tmp = tmp_path / "res_tmp"
    res_perm = tmp_path / "res_perm"
    out_file = tmp_path / "fsdp_wsm.pt"

    mp.spawn(
        _fsdp_ep_wsm_worker,
        args=(
            2,
            2,
            _free_tcp_port(),
            str(ds),
            str(ref_perm),
            str(res_tmp),
            str(res_perm),
            str(out_file),
        ),
        nprocs=2,
        join=True,
    )

    payload = torch.load(out_file, weights_only=False)
    assert payload["p1_step"] == 5
    assert payload["p2_loaded"] == 4
    sd_ref = payload["sd_ref_sharded"]
    sd_res = payload["sd_res_sharded"]
    for k, v in sd_ref.items():
        assert torch.equal(v, sd_res[k]), f"FSDP2+EP resume mismatch on {k}"

    # Cross-topology load: load FSDP2+EP merged artifact into an unsharded single-rank model.
    spec = _tiny_test_spec()
    unsharded = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    commit = load_merged_checkpoint(unsharded, payload["ref_uri"])
    assert commit is not None
    assert commit.reproject_hyperball is True
    for k, v in sd_ref.items():
        assert torch.equal(v, unsharded.state_dict()[k]), (
            f"cross-topology load mismatch on {k}"
        )


def test_router_weights_excluded_from_hyperball_optimizer_and_wsm_reprojection() -> (
    None
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.training.merging import _reproject_hyperball_buffers_inplace
    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        MarinHyperballOptimizer,
        OptimizerKind,
        classify_parameter_role,
        is_hyperball_constrained,
    )

    spec = _tiny_test_spec()
    for kind in (OptimizerKind.ADAMH, OptimizerKind.MUONH):
        torch.manual_seed(21)
        model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        router_name = "model.layers.0.moe.router.weight"
        router_param = dict(model.named_parameters())[router_name]
        assert not is_hyperball_constrained(router_name, router_param)
        assert classify_parameter_role(router_name, router_param, kind) == "adam"

        init_router_norm = float(router_param.detach().norm())
        init_in_proj_norm = float(
            model.model.layers[0].mamba_fwd.in_proj.weight.detach().norm()
        )
        opt = MarinHyperballOptimizer(
            model.named_parameters(),
            HyperballOptimizerConfig(kind=kind, learning_rate=2e-2, adam_lr=5e-2),
        )
        for _ in range(3):
            opt.zero_grad()
            ids = torch.randint(5, 10, (2, 32))
            lbl = torch.randint(5, 10, (2, 32))
            out = model(ids, labels=lbl)
            assert out.loss is not None
            out.loss.backward()
            opt.step()

        # Router weight norm changes freely under plain Adam while constrained weights stay on sphere.
        assert abs(float(router_param.detach().norm()) - init_router_norm) > 1e-3
        assert float(
            model.model.layers[0].mamba_fwd.in_proj.weight.detach().norm()
        ) == pytest.approx(init_in_proj_norm, rel=1e-5)
        assert float(opt.compute_hyperball_max_drift()) < 1e-4

        # WSM Hyperball reprojection must leave router weights untouched while reprojecting constrained matrices.
        buffers = {
            k: v.detach().float().clone() * 0.5 for k, v in model.state_dict().items()
        }
        router_before = buffers[router_name].clone()
        _reproject_hyperball_buffers_inplace(buffers, model)
        torch.testing.assert_close(
            buffers[router_name], router_before, atol=0.0, rtol=0.0
        )
        assert float(
            buffers["model.layers.0.mamba_fwd.in_proj.weight"].norm()
        ) == pytest.approx(init_in_proj_norm, rel=1e-5)


def test_softmask_repeat_weighting_loss_and_gradients_match_oracle() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.nn.functional as F

    from marin_dna.backends.engine import BiMamba2MoeRuntime
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

    spec = _tiny_test_spec()
    torch.manual_seed(33)
    model_a = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    model_b = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    model_b.load_state_dict(model_a.state_dict())

    ids = torch.randint(5, 10, (2, 32))
    labels = torch.full((2, 32), -100, dtype=torch.long)
    labels[:, ::4] = torch.randint(5, 10, (2, 8))
    is_lower = torch.zeros((2, 32), dtype=torch.bool)
    is_lower[:, :16] = True  # half masked tokens are lowercase repeats

    # 10:1 weighted loss & gradient parity against independent manual FP64 oracle.
    rt = BiMamba2MoeRuntime(model_a)
    out_w = rt(ids, labels=labels, is_lowercase=is_lower, repeat_weight=0.1)
    assert out_w.loss is not None
    out_w.loss.backward()

    out_ref = model_b(ids, labels=None)
    ce = F.cross_entropy(
        out_ref.logits.float().reshape(-1, spec.vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(labels)
    masked = labels != -100
    weights = torch.where(is_lower, 0.1, 1.0) * masked.float()
    oracle_weighted = (ce * weights).sum() / weights.sum()
    oracle_unweighted = ce.sum() / masked.float().sum()
    oracle_weighted.backward()

    assert out_w.loss.item() == pytest.approx(oracle_weighted.item(), abs=1e-6)
    assert rt.last_local_unweighted_loss_sum is not None
    assert rt.last_local_masked is not None
    assert (rt.last_local_unweighted_loss_sum / rt.last_local_masked).item() == (
        pytest.approx(oracle_unweighted.item(), abs=1e-6)
    )
    assert abs(out_w.loss.item() - oracle_unweighted.item()) > 1e-4

    for (na, param_a), (_nb, param_b) in zip(
        model_a.named_parameters(), model_b.named_parameters(), strict=True
    ):
        assert param_a.grad is not None and param_b.grad is not None, na
        torch.testing.assert_close(param_a.grad, param_b.grad, atol=1e-5, rtol=1e-5)

    # repeat_weight=1.0 recovers exact unweighted loss.
    model_a.zero_grad(set_to_none=True)
    out_u = rt(ids, labels=labels, is_lowercase=is_lower, repeat_weight=1.0)
    assert out_u.loss is not None
    assert out_u.loss.item() == pytest.approx(oracle_unweighted.item(), abs=1e-6)


def test_stability_tripwire_metrics_match_independent_oracles(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import math

    import torch.nn.functional as F

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.training.data import (
        SequentialParquetSampler,
        load_dataset_manifest,
    )
    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        MarinHyperballOptimizer,
        OptimizerKind,
        clip_grad_norm_distributed,
        is_hyperball_constrained,
    )
    from marin_dna.training.trainer import TrainRunConfig, run_training

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    spec = _tiny_test_spec()
    opt_cfg = HyperballOptimizerConfig(
        kind=OptimizerKind.MUONH, learning_rate=1e-2, adam_lr=5e-3, max_grad_norm=1.0
    )
    metrics_path = tmp_path / "metrics.jsonl"
    res = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(ds),
            metrics_path=metrics_path,
            optimizer=opt_cfg,
            seq_len=32,
            global_batch_size=2,
            total_steps=1,
            repeat_weight=0.1,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    assert res["final_step"] == 1
    row = json.loads(metrics_path.read_text(encoding="utf-8").splitlines()[0])

    # Build an independent reference run on the exact same initial weights and step-0 batch.
    info = load_dataset_manifest(str(ds), require_phase1_strata=False)
    sampler = SequentialParquetSampler(
        info.shards,
        global_batch_size=2,
        seed=42,
        seq_len=32,
        validate_schema=False,
    )
    try:
        batch = sampler.sample_batch(0, range(2))
    finally:
        sampler.close()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec)).to(
        device=device, dtype=torch.float32
    )
    opt = MarinHyperballOptimizer(model.named_parameters(), opt_cfg)

    # Snapshot W_0 norms independently for all constrained matrices and expert slices.
    ref_norms: list[torch.Tensor] = []
    for name, p in model.named_parameters():
        if not is_hyperball_constrained(name, p):
            continue
        if p.ndim == 2:
            ref_norms.append(p.detach().float().norm().unsqueeze(0))
        else:
            ref_norms.append(p.detach().float().square().sum(dim=(1, 2)).sqrt())
    w0_norms = torch.cat(ref_norms, dim=0)

    # Capture pre-final-norm residual activations directly via a forward pre-hook.
    captured_residual: list[torch.Tensor] = []

    def _capture_pre_norm(_mod: object, inputs: tuple[torch.Tensor, ...]) -> None:
        captured_residual.append(inputs[0].detach().float())

    hook_handle = model.model.norm.register_forward_pre_hook(_capture_pre_norm)
    ids = torch.as_tensor(batch.input_ids, dtype=torch.long, device=device)
    labels = torch.as_tensor(batch.labels, dtype=torch.long, device=device)
    attn = torch.as_tensor(batch.attention_mask, dtype=torch.bool, device=device)
    is_lower = torch.as_tensor(batch.is_lowercase, dtype=torch.bool, device=device)

    out = model(ids, attention_mask=attn, labels=None, return_dict=True)
    hook_handle.remove()
    assert out.moe_stats is not None

    logits_f = out.logits.detach().float()
    oracle_lse_sq = float(
        (torch.logsumexp(logits_f, dim=-1).square() * attn.float()).sum().item()
        / attn.float().sum().item()
    )
    oracle_logits_max_abs = float(
        (logits_f.abs().amax(dim=-1) * attn.float()).max().item()
    )
    h_pre = captured_residual[0]
    oracle_residual_rms = math.sqrt(
        float(
            (h_pre.square().sum(dim=-1) * attn.float()).sum().item()
            / (attn.float().sum().item() * h_pre.shape[-1])
        )
    )

    ce = F.cross_entropy(
        out.logits.float().reshape(-1, spec.vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(labels)
    masked = labels != -100
    tok_w = torch.where(is_lower, 0.1, 1.0) * masked.float()
    loss_weighted = (ce * tok_w).sum() / tok_w.sum()
    oracle_loss_weighted = float(loss_weighted.item())
    oracle_loss_unweighted = float((ce.sum() / masked.float().sum()).item())

    opt.zero_grad(set_to_none=True)
    loss_weighted.backward()

    # Pre-clip unconstrained gradient L2 norm (includes router.weight, embed, conv1d, norms, SSM scalars).
    uncon_sq = sum(
        float(p.grad.detach().float().square().sum().item())
        for name, p in model.named_parameters()
        if p.grad is not None and not is_hyperball_constrained(name, p)
    )
    oracle_grad_norm_uncon = math.sqrt(uncon_sq)

    # Worst-layer ratio of min to mean active expert gradient norm.
    layer_ratios: list[float] = []
    for layer_idx, layer_mod in enumerate(model.model.layers):
        counts_l = out.moe_stats[layer_idx].expert_counts.float()
        exp = layer_mod.moe.experts
        g_norms = (
            exp.gate_proj.grad.detach().float().square().sum(dim=(1, 2))
            + exp.up_proj.grad.detach().float().square().sum(dim=(1, 2))
            + exp.down_proj.grad.detach().float().square().sum(dim=(1, 2))
        ).sqrt()
        active_vals = g_norms[counts_l > 0]
        if active_vals.numel() > 0 and float(active_vals.mean()) > 0.0:
            layer_ratios.append(float(active_vals.min() / active_vals.mean()))
        else:
            layer_ratios.append(0.0)
    oracle_min_expert_grad_ratio = min(layer_ratios)

    # Mean normalized routing entropy H / ln(E).
    entropies: list[float] = []
    for stats in out.moe_stats:
        c = stats.expert_counts.float()
        p = c / c.sum().clamp(min=1.0)
        nz = p[p > 0]
        entropies.append(
            float((-(nz * torch.log(nz)).sum() / math.log(spec.num_experts)).item())
        )
    oracle_routing_entropy_norm = sum(entropies) / len(entropies)

    clip_grad_norm_distributed(model.named_parameters(), opt_cfg.max_grad_norm)
    opt.step()

    # Post-step parameter RMS, Mamba-2 health, and Hyperball max drift.
    oracle_final_norm_rms = math.sqrt(
        float(model.model.norm.weight.detach().float().square().mean().item())
    )
    oracle_embed_rms = math.sqrt(
        float(model.model.embed_tokens.weight.detach().float().square().mean().item())
    )
    router_tensors = [
        layer.moe.router.weight.detach().float().reshape(-1)
        for layer in model.model.layers
    ]
    oracle_router_rms = math.sqrt(
        float(torch.cat(router_tensors).square().mean().item())
    )
    a_logs = [
        t.detach().float()
        for layer in model.model.layers
        for t in (layer.mamba_fwd.A_log, layer.mamba_rev.A_log)
    ]
    oracle_decay_max = max(float(torch.exp(a).max().item()) for a in a_logs)
    dt_biases = [
        t.detach().float().reshape(-1)
        for layer in model.model.layers
        for t in (layer.mamba_fwd.dt_bias, layer.mamba_rev.dt_bias)
    ]
    oracle_dt_bias_rms = math.sqrt(float(torch.cat(dt_biases).square().mean().item()))

    post_norms: list[torch.Tensor] = []
    for name, p in model.named_parameters():
        if not is_hyperball_constrained(name, p):
            continue
        if p.ndim == 2:
            post_norms.append(p.detach().float().norm().unsqueeze(0))
        else:
            post_norms.append(p.detach().float().square().sum(dim=(1, 2)).sqrt())
    wt_norms = torch.cat(post_norms, dim=0)
    oracle_hyperball_drift = float(((wt_norms / w0_norms) - 1.0).abs().max().item())

    assert row["train/loss"] == pytest.approx(oracle_loss_weighted, abs=1e-5, rel=1e-5)
    assert row["train/loss_unweighted"] == pytest.approx(
        oracle_loss_unweighted, abs=1e-5, rel=1e-5
    )
    assert row["logits/logsumexp_sq"] == pytest.approx(
        oracle_lse_sq, abs=1e-5, rel=1e-5
    )
    assert row["logits/max_abs"] == pytest.approx(
        oracle_logits_max_abs, abs=1e-5, rel=1e-5
    )
    assert row["norms/final_norm_rms"] == pytest.approx(
        oracle_final_norm_rms, abs=1e-5, rel=1e-5
    )
    assert row["norms/embed_rms"] == pytest.approx(oracle_embed_rms, abs=1e-5, rel=1e-5)
    assert row["norms/router_rms"] == pytest.approx(
        oracle_router_rms, abs=1e-5, rel=1e-5
    )
    assert row["optim/grad_norm_unconstrained"] == pytest.approx(
        oracle_grad_norm_uncon, abs=1e-5, rel=1e-5
    )
    assert row["optim/hyperball_max_drift"] == pytest.approx(
        oracle_hyperball_drift, abs=1e-5
    )
    assert row["moe/routing_entropy_norm"] == pytest.approx(
        oracle_routing_entropy_norm, abs=1e-5, rel=1e-5
    )
    assert row["moe/min_layer_expert_grad_ratio"] == pytest.approx(
        oracle_min_expert_grad_ratio, abs=1e-5, rel=1e-5
    )
    assert row["activations/residual_rms"] == pytest.approx(
        oracle_residual_rms, abs=1e-5, rel=1e-5
    )
    assert row["mamba/decay_rate_max"] == pytest.approx(
        oracle_decay_max, abs=1e-5, rel=1e-5
    )
    assert row["mamba/dt_bias_rms"] == pytest.approx(
        oracle_dt_bias_rms, abs=1e-5, rel=1e-5
    )

    # Verify Hyperball drift tripwire fires accurately on a +2% constrained norm perturbation.
    with torch.no_grad():
        model.model.layers[0].mamba_fwd.in_proj.weight.mul_(1.02)
    assert float(opt.compute_hyperball_max_drift()) == pytest.approx(0.02, abs=1e-5)


def test_softmask_repeat_weighting_grad_accum_parity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from marin_dna.training.checkpoint_config import CheckpointConfig
    from marin_dna.training.checkpointing import read_latest_checkpoint
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    spec = _tiny_test_spec()
    m_ga1 = tmp_path / "ga1.jsonl"
    m_ga2 = tmp_path / "ga2.jsonl"
    ckpt1 = tmp_path / "ckpt1"
    ckpt2 = tmp_path / "ckpt2"

    for ga, m_path, ckpt_dir in ((1, m_ga1, ckpt1), (2, m_ga2, ckpt2)):
        run_training(
            TrainRunConfig(
                model_spec=spec,
                data_prefix=str(ds),
                metrics_path=m_path,
                checkpoint=CheckpointConfig(permanent_root=str(ckpt_dir)),
                optimizer=HyperballOptimizerConfig(
                    kind=OptimizerKind.ADAMH, learning_rate=1e-2, adam_lr=5e-3
                ),
                seq_len=32,
                global_batch_size=4,
                grad_accum_steps=ga,
                total_steps=3,
                repeat_weight=0.1,
                bf16=False,
                deterministic_debug=True,
                validate_dataset_schema=False,
                prefetch_workers=0,
                prefetch_steps=0,
            )
        )

    rows1 = [json.loads(ln) for ln in m_ga1.read_text(encoding="utf-8").splitlines()]
    rows2 = [json.loads(ln) for ln in m_ga2.read_text(encoding="utf-8").splitlines()]
    # Confirm lowercase repeats are present so weighted and unweighted genuinely differ.
    assert any(abs(r["train/loss"] - r["train/loss_unweighted"]) > 1e-4 for r in rows1)
    for r1, r2 in zip(rows1, rows2, strict=True):
        assert r1["train/loss"] == pytest.approx(r2["train/loss"], abs=1e-5)
        assert r1["train/loss_unweighted"] == pytest.approx(
            r2["train/loss_unweighted"], abs=1e-5
        )
        assert r1["optim/grad_norm"] == pytest.approx(r2["optim/grad_norm"], abs=1e-4)
        assert r1["optim/grad_norm_unconstrained"] == pytest.approx(
            r2["optim/grad_norm_unconstrained"], abs=1e-4
        )

    import torch.distributed.checkpoint as dcp

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

    c1 = read_latest_checkpoint(str(ckpt1))
    c2 = read_latest_checkpoint(str(ckpt2))
    assert c1 is not None and c2 is not None
    m1 = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    m2 = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    sd1, sd2 = m1.state_dict(), m2.state_dict()
    dcp.load(
        {"app": {"model": sd1}}, storage_reader=dcp.FileSystemReader(c1.checkpoint_uri)
    )
    dcp.load(
        {"app": {"model": sd2}}, storage_reader=dcp.FileSystemReader(c2.checkpoint_uri)
    )
    for k in sd1:
        torch.testing.assert_close(sd1[k], sd2[k], atol=1e-5, rtol=1e-5)


def _write_synthetic_decontam_val_dataset(root: Path) -> Path:
    from marin_dna.training.data import PHASE1_STRATA_IDS

    strata_sorted = sorted(PHASE1_STRATA_IDS)
    output_shards = []
    wid = 0
    for s_idx, stratum in enumerate(strata_sorted):
        s_dir = root / "data" / f"stratum={stratum}"
        s_dir.mkdir(parents=True, exist_ok=True)
        part = s_dir / "part-00000.parquet"
        wids, s_col, texts, bps, tiers = [], [], [], [], []
        for j in range(6):
            # Variable lengths (65..220 bp) to exercise chunk-aligned padding buckets.
            bp_len = 65 + ((s_idx * 17 + j * 29) % 155)
            if stratum == "eukaryotic_genic_windows":
                # Mix uppercase and lowercase softmasked repeats (~40% lowercase).
                pattern = "ACGTACacgt"
            else:
                # 0% lowercase strata -> weighted and unweighted losses must be identical.
                pattern = "ACGTGCATGC"
            seq = (pattern * ((bp_len // len(pattern)) + 1))[:bp_len]
            wids.append(wid)
            s_col.append(stratum)
            texts.append(seq)
            bps.append(len(seq))
            tiers.append("novel" if j % 2 == 0 else "homologous")
            wid += 1
        tbl = pa.table(
            {
                "window_id": pa.array(wids, type=pa.uint64()),
                "stratum": pa.array(s_col, type=pa.string()),
                "text": pa.array(texts, type=pa.string()),
                "bp": pa.array(bps, type=pa.uint64()),
                "homology_tier": pa.array(tiers, type=pa.string()),
            }
        )
        pq.write_table(tbl, part, compression="zstd")
        rel = f"data/stratum={stratum}/part-00000.parquet"
        output_shards.append(
            {
                "stratum": stratum,
                "path": rel,
                "uri": f"{root}/{rel}",
                "windows": len(wids),
                "bp": sum(bps),
                "tokens": sum(bps) + len(wids),
                "file_size_bytes": part.stat().st_size,
            }
        )
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": "synthetic-decontam-v1",
                "output_prefix": str(root),
                "output_shards": output_shards,
            }
        ),
        encoding="utf-8",
    )
    return root


def test_decontaminated_validation_determinism_batch_invariance_and_checkpoint_free_wsm(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from marin_dna.backends.engine import BiMamba2MoeRuntime
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.training.checkpoint_config import CheckpointConfig
    from marin_dna.training.lr_schedule import (
        LrScheduleConfig,
        LrScheduleKind,
        MergeCurve,
        MergeWindowConfig,
    )
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training
    from marin_dna.training.validation import (
        evaluate_decontaminated_mlm,
        load_decontaminated_validation_dataset,
    )
    from marin_dna.training.validation_config import (
        PHASE1_STRATA_TOKEN_SHARES,
        ValidationConfig,
    )

    val_root = _write_synthetic_decontam_val_dataset(tmp_path / "val_ds")
    val_cfg = ValidationConfig(
        data_prefix=str(val_root),
        eval_seed=2026,
        mask_prob=0.15,
        repeat_weight=0.1,
        batch_size=3,
    )
    ds_full = load_decontaminated_validation_dataset(val_cfg)
    assert len(ds_full.windows) == 54
    assert len(ds_full.strata) == 9

    # Deterministic stratified subsampling selects identical subset across reloads.
    val_sub_cfg = ValidationConfig(
        data_prefix=str(val_root),
        eval_seed=2026,
        max_windows_per_stratum=3,
        batch_size=2,
    )
    ds_sub_a = load_decontaminated_validation_dataset(val_sub_cfg)
    ds_sub_b = load_decontaminated_validation_dataset(val_sub_cfg)
    assert len(ds_sub_a.windows) == 27
    assert [w.window_id for w in ds_sub_a.windows] == [
        w.window_id for w in ds_sub_b.windows
    ]
    for wa, wb in zip(ds_sub_a.windows, ds_sub_b.windows, strict=True):
        np.testing.assert_array_equal(wa.input_ids, wb.input_ids)
        np.testing.assert_array_equal(wa.labels, wb.labels)

    # Batch-size invariance + weighted/unweighted divergence on lowercase stratum vs equality on 0%-lowercase strata.
    spec = _tiny_test_spec()
    torch.manual_seed(77)
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    rt = BiMamba2MoeRuntime(model)
    rep_b2 = evaluate_decontaminated_mlm(
        rt, ds_full, repeat_weight=0.1, batch_size=2, bf16=False
    )
    rep_b5 = evaluate_decontaminated_mlm(
        rt, ds_full, repeat_weight=0.1, batch_size=5, bf16=False
    )
    assert rep_b2.phase1_loss == pytest.approx(rep_b5.phase1_loss, abs=1e-6)
    assert rep_b2.phase1_loss_unweighted == pytest.approx(
        rep_b5.phase1_loss_unweighted, abs=1e-6
    )
    assert rep_b2.macro_loss == pytest.approx(rep_b5.macro_loss, abs=1e-6)
    assert rep_b2.tier_loss["novel"] == pytest.approx(
        rep_b5.tier_loss["novel"], abs=1e-6
    )
    assert rep_b2.tier_loss["homologous"] == pytest.approx(
        rep_b5.tier_loss["homologous"], abs=1e-6
    )

    # Verify exact Phase-1-weighted and macro formulas from per-stratum losses.
    expected_p1 = sum(
        PHASE1_STRATA_TOKEN_SHARES[s] * rep_b2.per_stratum_loss[s]
        for s in ds_full.strata
    )
    assert rep_b2.phase1_loss == pytest.approx(expected_p1, abs=1e-12)
    assert rep_b2.macro_loss == pytest.approx(
        sum(rep_b2.per_stratum_loss.values()) / 9.0, abs=1e-12
    )
    # Eukaryotic genic windows have lowercase bases -> weighted != unweighted; others 0% lowercase -> exact equality.
    assert (
        abs(
            rep_b2.per_stratum_loss["eukaryotic_genic_windows"]
            - rep_b2.per_stratum_loss_unweighted["eukaryotic_genic_windows"]
        )
        > 1e-4
    )
    for s in ds_full.strata:
        if s != "eukaryotic_genic_windows":
            assert rep_b2.per_stratum_loss[s] == pytest.approx(
                rep_b2.per_stratum_loss_unweighted[s], abs=1e-12
            )

    # Checkpoint-free WSM mid-run + final evaluation leaves live training trajectory bitwise invariant.
    train_ds = _write_synthetic_parquet_dataset(tmp_path / "train_ds")
    m_base = tmp_path / "base_metrics.jsonl"
    m_eval = tmp_path / "eval_metrics.jsonl"

    run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(train_ds),
            metrics_path=m_base,
            checkpoint=CheckpointConfig(),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
            seq_len=32,
            global_batch_size=2,
            total_steps=6,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    res_eval = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(train_ds),
            metrics_path=m_eval,
            checkpoint=CheckpointConfig(),
            validation=ValidationConfig(
                data_prefix=str(val_root),
                eval_seed=2026,
                eval_every=3,
                eval_final=True,
                eval_merged_windows=True,
                max_windows_per_stratum=2,
                batch_size=2,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.ADAMH, learning_rate=1e-2
            ),
            lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
            merge_windows=(
                MergeWindowConfig(
                    name="mid_wsm",
                    window_steps=3,
                    snapshot_every=1,
                    curve=MergeCurve.MEAN,
                    target_step=3,
                ),
                MergeWindowConfig(
                    name="final_wsm",
                    window_steps=3,
                    snapshot_every=1,
                    curve=MergeCurve.ONE_MINUS_SQRT,
                    reproject_hyperball=True,
                ),
            ),
            seq_len=32,
            global_batch_size=2,
            total_steps=6,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    assert res_eval["merged_checkpoints"] == []
    assert [e["window"] for e in res_eval["merged_evals"]] == ["mid_wsm", "final_wsm"]
    assert [e["step"] for e in res_eval["live_evals"]] == [3, 6]

    base_rows = [
        json.loads(ln) for ln in m_base.read_text(encoding="utf-8").splitlines()
    ]
    eval_rows = [
        json.loads(ln) for ln in m_eval.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["train/loss"] for r in base_rows] == [r["train/loss"] for r in eval_rows]
    assert "val/loss" in eval_rows[2]
    assert "val_wsm/mid_wsm/loss" in eval_rows[2]
    assert "val_wsm/mid_wsm/loss_unweighted" in eval_rows[2]
    assert "val_wsm/final_wsm/loss" in eval_rows[5]
    assert "val_wsm/final_wsm/stratum/eukaryotic_genic_windows/loss" in eval_rows[5]
    assert "val_wsm/final_wsm/tier/novel/loss" in eval_rows[5]


def test_mixed_strata_batching_proportions_replay_and_shared_arrow_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from marin_dna.training.data import (
        ParquetShardInfo,
        PrefetchingParquetLoader,
        SequentialParquetSampler,
    )

    # 3 strata with skewed window counts (6 / 3 / 1 -> exact 60% / 30% / 10%)
    # and distinct DNA signatures so all strata finish epoch 0 simultaneously!
    s3_root = tmp_path / "fake_s3"
    specs = [
        ("stratum_a", 6, "AAAA" * 8),
        ("stratum_b", 3, "CCCC" * 8),
        ("stratum_c", 1, "GGGG" * 8),
    ]
    shards: list[ParquetShardInfo] = []
    for name, n_win, seq in specs:
        p = s3_root / "ds" / f"stratum={name}" / "part-00000.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        tbl = pa.table(
            {
                "window_id": pa.array(list(range(n_win)), type=pa.uint64()),
                "text": pa.array([seq] * n_win, type=pa.string()),
            }
        )
        pq.write_table(tbl, p, compression="zstd")
        shards.append(
            ParquetShardInfo(
                uri=f"s3://bucket/ds/stratum={name}/part-00000.parquet",
                stratum=name,
                windows=n_win,
                tokens=n_win * len(seq),
                size_bytes=p.stat().st_size,
                window_id_start=0,
                window_id_end=n_win,
            )
        )

    open_counts: dict[str, int] = {}

    class _CountingStoragePath:
        def __init__(self, uri: str) -> None:
            self._uri = str(uri).rstrip("/")

        def _local(self) -> Path:
            assert self._uri.startswith("s3://bucket/")
            return s3_root / self._uri[len("s3://bucket/") :]

        def open(self, mode: str = "rb", **_kwargs: object):
            open_counts[self._uri] = open_counts.get(self._uri, 0) + 1
            return self._local().open(mode)

    fake_pkg = types.ModuleType("rigging")
    fake_fs = types.ModuleType("rigging.filesystem")
    fake_sp = types.ModuleType("rigging.filesystem.storage_path")
    fake_sp.StoragePath = _CountingStoragePath  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rigging", fake_pkg)
    monkeypatch.setitem(sys.modules, "rigging.filesystem", fake_fs)
    monkeypatch.setitem(sys.modules, "rigging.filesystem.storage_path", fake_sp)

    cache_dir = tmp_path / "shared_rg_cache"
    sampler1 = SequentialParquetSampler(
        shards,
        global_batch_size=16,
        seed=42,
        seq_len=32,
        local_cache_dir=cache_dir,
    )
    try:
        # Single step mixes all 3 strata across samples.
        _batch0, _sh, step0_strata, _asgns0 = sampler1.sample_batch_with_meta(
            0, range(16)
        )
        assert step0_strata == ("stratum_a", "stratum_b", "stratum_c")

        # After exactly sum(W_s) = 10 slots, every stratum finishes epoch 0 simultaneously!
        first_epoch_slots = sampler1.scheduler.assignments_range(0, 10)
        assert [
            sum(1 for s, _w, _e in first_epoch_slots if s == name)
            for name, _n_win, _seq in specs
        ] == [6, 3, 1]
        assert all(ep == 0 for _s, _w, ep in first_epoch_slots)

        # Prefix counts match 60/30/10 with < 1 window discrepancy, and per-stratum
        # window_ids run strictly 0, 1, ..., W_s - 1 before wrapping to epoch 1.
        seq_slots = sampler1.scheduler.assignments_range(0, 2000)
        counts: dict[str, int] = {"stratum_a": 0, "stratum_b": 0, "stratum_c": 0}
        seen_by_stratum: dict[str, list[tuple[int, int]]] = {
            "stratum_a": [],
            "stratum_b": [],
            "stratum_c": [],
        }
        for sid, wid, ep in seq_slots:
            counts[sid] += 1
            seen_by_stratum[sid].append((ep, wid))
        assert abs(counts["stratum_a"] - 1200) <= 1
        assert abs(counts["stratum_b"] - 600) <= 1
        assert abs(counts["stratum_c"] - 200) <= 1

        for name, n_win, _seq in specs:
            for pos, (ep, wid) in enumerate(seen_by_stratum[name]):
                assert ep == pos // n_win
                assert wid == pos % n_win

        # Direct seek (assignment_at) matches sequential heap popping bitwise.
        for probe in (0, 1, 7, 15, 199, 1000, 1999):
            assert sampler1.scheduler.assignment_at(probe) == seq_slots[probe]

        # World-size invariance on mixed-strata batches.
        b_full = sampler1.sample_batch(0, range(16))
        b_p0 = sampler1.sample_batch(0, range(8))
        b_p1 = sampler1.sample_batch(0, range(8, 16))
        np.testing.assert_array_equal(
            b_full.input_ids, np.concatenate([b_p0.input_ids, b_p1.input_ids], axis=0)
        )
        np.testing.assert_array_equal(
            b_full.labels, np.concatenate([b_p0.labels, b_p1.labels], axis=0)
        )
    finally:
        sampler1.close()

    opens_after_first = dict(open_counts)
    assert len(list(cache_dir.glob("*.arrow"))) == len(step0_strata)

    # A second independent loader sharing cache_dir performs ZERO additional S3 opens!
    with PrefetchingParquetLoader(
        shards,
        start_step=0,
        end_step=4,
        global_batch_size=16,
        sample_indices=range(16),
        seed=42,
        seq_len=32,
        num_workers=2,
        prefetch_steps=3,
        local_cache_dir=cache_dir,
        use_subprocess=False,
    ) as loader2:
        b_cached = loader2.next_batch(0)
        np.testing.assert_array_equal(b_cached.input_ids, b_full.input_ids)
        np.testing.assert_array_equal(b_cached.labels, b_full.labels)
    assert open_counts == opens_after_first

    # Explicit uniform stratum weights (1/3 each) cycle cleanly across all 3 strata.
    uniform_sampler = SequentialParquetSampler(
        shards,
        global_batch_size=9,
        seed=42,
        seq_len=32,
        stratum_weights={"stratum_a": 1 / 3, "stratum_b": 1 / 3, "stratum_c": 1 / 3},
        local_cache_dir=cache_dir,
    )
    try:
        uni_slots = uniform_sampler.scheduler.assignments_range(0, 9)
        assert [s for s, _w, _e in uni_slots] == [
            "stratum_a",
            "stratum_b",
            "stratum_c",
        ] * 3
    finally:
        uniform_sampler.close()

    # Unknown stratum, negative weight, or all-zero weights fail closed.
    with pytest.raises(ValueError, match="Unknown strata"):
        SequentialParquetSampler(
            shards,
            global_batch_size=4,
            seq_len=32,
            stratum_weights={"nope": 1.0},
        )
    with pytest.raises(ValueError, match="finite and >= 0.0"):
        SequentialParquetSampler(
            shards,
            global_batch_size=4,
            seq_len=32,
            stratum_weights={"stratum_a": -1.0},
        )
    with pytest.raises(ValueError, match="at least one positive weight"):
        SequentialParquetSampler(
            shards,
            global_batch_size=4,
            seq_len=32,
            stratum_weights={"stratum_a": 0.0, "stratum_b": 0.0, "stratum_c": 0.0},
        )


def test_sequential_sampler_cross_shard_boundary_and_custom_weights(
    tmp_path: Path,
) -> None:
    from marin_dna.training.data import (
        ParquetShardInfo,
        SequentialParquetSampler,
        VirtualTimeStratumScheduler,
        resolve_stratum_integer_weights,
    )

    # Single stratum split across two contiguous shards (part-00000: 0..3, part-00001: 3..6).
    seqs_s0 = ["AAAA" * 8, "CCCC" * 8, "GGGG" * 8]
    seqs_s1 = ["TTTT" * 8, "ACGT" * 8, "TGCA" * 8]
    shards: list[ParquetShardInfo] = []
    stratum_dir = tmp_path / "data" / "stratum=multi"
    stratum_dir.mkdir(parents=True, exist_ok=True)
    for part_idx, (wid_start, seqs) in enumerate(((0, seqs_s0), (3, seqs_s1))):
        p = stratum_dir / f"part-{part_idx:05d}.parquet"
        tbl = pa.table(
            {
                "window_id": pa.array(
                    list(range(wid_start, wid_start + len(seqs))), type=pa.uint64()
                ),
                "text": pa.array(seqs, type=pa.string()),
            }
        )
        pq.write_table(tbl, p, compression="zstd", row_group_size=2)
        shards.append(
            ParquetShardInfo(
                uri=str(p),
                stratum="multi",
                windows=len(seqs),
                tokens=len(seqs) * 32,
                size_bytes=p.stat().st_size,
                window_id_start=wid_start,
                window_id_end=wid_start + len(seqs),
                row_groups=2,
            )
        )

    sampler = SequentialParquetSampler(
        shards,
        global_batch_size=4,
        seed=42,
        seq_len=32,
        rc_prob=0.0,
        mask_prob=0.0,
    )
    try:
        # Step 0 spans the shard boundary: windows 0,1,2 from part-00000 and 3 from part-00001.
        b0, _sh0, _st0, asgns0 = sampler.sample_batch_with_meta(0, range(4))
        assert [a.window_id for a in asgns0] == [0, 1, 2, 3]
        assert [Path(a.shard_uri).name for a in asgns0] == [
            "part-00000.parquet",
            "part-00000.parquet",
            "part-00000.parquet",
            "part-00001.parquet",
        ]
        # Verify sample_assignment matches batch metadata and crosses epoch boundary cleanly.
        assert sampler.sample_assignment(1, 0).window_id == 4
        assert (
            Path(sampler.sample_assignment(1, 0).shard_uri).name == "part-00001.parquet"
        )
        assert sampler.sample_assignment(1, 2).window_id == 0
        assert sampler.sample_assignment(1, 2).epoch == 1
        assert (
            Path(sampler.sample_assignment(1, 2).shard_uri).name == "part-00000.parquet"
        )
        # Window 3 (TTTT...) differs from window 2 (GGGG...) confirming exact row lookup.
        assert not np.array_equal(b0.input_ids[2], b0.input_ids[3])
    finally:
        sampler.close()

    # Non-contiguous shard window_id range fails closed on sampler construction.
    bad_shard = ParquetShardInfo(
        uri=shards[1].uri,
        stratum="multi",
        windows=3,
        tokens=96,
        size_bytes=shards[1].size_bytes,
        window_id_start=4,
        window_id_end=7,
        row_groups=2,
    )
    with pytest.raises(ValueError, match="window_id_start 4 != 3"):
        SequentialParquetSampler(
            [shards[0], bad_shard], global_batch_size=2, seq_len=32
        )

    # Custom non-uniform weights exercise _WEIGHT_INT_SCALE quantization.
    active, int_w = resolve_stratum_integer_weights(
        ("a", "b", "c"),
        stratum_weights={"a": 0.7, "b": 0.2, "c": 0.1},
    )
    assert active == ("a", "b", "c")
    total_w = sum(int_w)
    assert [w / total_w for w in int_w] == pytest.approx([0.7, 0.2, 0.1], abs=1e-9)

    # Zero-weight stratum exclusion drops zero-weighted strata cleanly.
    active_sub, int_w_sub = resolve_stratum_integer_weights(
        ("a", "b"),
        stratum_weights={"a": 1.0, "b": 0.0},
    )
    assert active_sub == ("a",)
    assert int_w_sub == (1,)

    # Very small non-uniform weights must NOT collapse to uniform.
    active_small, int_w_small = resolve_stratum_integer_weights(
        ("a", "b"),
        stratum_weights={"a": 1e-13, "b": 5e-13},
    )
    assert active_small == ("a", "b")
    total_small = sum(int_w_small)
    assert [w / total_small for w in int_w_small] == pytest.approx(
        [1.0 / 6.0, 5.0 / 6.0], abs=1e-9
    )

    # Single-stratum scheduler rejects negative global_slot / start_slot.
    single_sched = VirtualTimeStratumScheduler(("only",), (1,), {"only": 4})
    with pytest.raises(ValueError, match="global_slot must be >= 0"):
        single_sched.assignment_at(-1)
    with pytest.raises(ValueError, match="start_slot must be >= 0"):
        single_sched.assignments_range(-1, 2)


def _fsdp_cp_ep_eval_worker(
    rank: int,
    dp: int,
    cp: int,
    ep: int,
    port: int,
    train_ds: str,
    val_ds: str,
    metrics_file: str,
    out_file: str,
) -> None:
    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import ParallelConfig
    from marin_dna.training.checkpoint_config import CheckpointConfig
    from marin_dna.training.lr_schedule import (
        LrScheduleConfig,
        LrScheduleKind,
        MergeCurve,
        MergeWindowConfig,
    )
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training
    from marin_dna.training.validation_config import ValidationConfig

    world = dp * cp
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        spec = _tiny_test_spec()
        res = run_training(
            TrainRunConfig(
                model_spec=spec,
                data_prefix=train_ds,
                metrics_path=Path(metrics_file),
                parallel=ParallelConfig(dp=dp, cp=cp, ep=ep),
                checkpoint=CheckpointConfig(),
                validation=ValidationConfig(
                    data_prefix=val_ds,
                    eval_seed=2026,
                    eval_every=0,
                    eval_final=True,
                    eval_merged_windows=True,
                    max_windows_per_stratum=2,
                    batch_size=2,
                ),
                optimizer=HyperballOptimizerConfig(
                    kind=OptimizerKind.MUONH, learning_rate=1e-2, adam_lr=5e-3
                ),
                lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
                merge_windows=(
                    MergeWindowConfig(
                        name="mid",
                        window_steps=2,
                        snapshot_every=1,
                        curve=MergeCurve.MEAN,
                        target_step=2,
                        reproject_hyperball=True,
                    ),
                ),
                seq_len=32,
                global_batch_size=2,
                total_steps=3,
                repeat_weight=0.1,
                bf16=False,
                deterministic_debug=True,
                validate_dataset_schema=False,
            )
        )
        if rank == 0:
            torch.save(res, out_file)
    finally:
        dist.destroy_process_group()


def test_fsdp2_cp_ep_softmask_tripwires_and_in_memory_wsm_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    train_ds = _write_synthetic_parquet_dataset(tmp_path / "train_ds")
    val_ds = _write_synthetic_decontam_val_dataset(tmp_path / "val_ds")
    out_dist = tmp_path / "dist_res.pt"
    metrics_dist = tmp_path / "dist_metrics.jsonl"

    mp.spawn(
        _fsdp_cp_ep_eval_worker,
        args=(
            1,
            2,
            2,
            _free_tcp_port(),
            str(train_ds),
            str(val_ds),
            str(metrics_dist),
            str(out_dist),
        ),
        nprocs=2,
        join=True,
    )
    res_dist = torch.load(out_dist, weights_only=False)
    assert res_dist["final_step"] == 3
    assert res_dist["merged_checkpoints"] == []
    assert len(res_dist["merged_evals"]) == 1
    assert len(res_dist["live_evals"]) == 1

    # Compare distributed CPU gloo DP=1, CP=2, EP=2 against single-rank CPU DP=1, CP=1, EP=1
    # so both sides execute the same FP32 MuonH Newton-Schulz path even on GPU hosts.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from marin_dna.training.checkpoint_config import CheckpointConfig
    from marin_dna.training.lr_schedule import (
        LrScheduleConfig,
        LrScheduleKind,
        MergeCurve,
        MergeWindowConfig,
    )
    from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
    from marin_dna.training.trainer import TrainRunConfig, run_training
    from marin_dna.training.validation_config import ValidationConfig

    metrics_single = tmp_path / "single_metrics.jsonl"
    res_single = run_training(
        TrainRunConfig(
            model_spec=_tiny_test_spec(),
            data_prefix=str(train_ds),
            metrics_path=metrics_single,
            checkpoint=CheckpointConfig(),
            validation=ValidationConfig(
                data_prefix=str(val_ds),
                eval_seed=2026,
                eval_every=0,
                eval_final=True,
                eval_merged_windows=True,
                max_windows_per_stratum=2,
                batch_size=2,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind.MUONH, learning_rate=1e-2, adam_lr=5e-3
            ),
            lr_schedule=LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=1),
            merge_windows=(
                MergeWindowConfig(
                    name="mid",
                    window_steps=2,
                    snapshot_every=1,
                    curve=MergeCurve.MEAN,
                    target_step=2,
                    reproject_hyperball=True,
                ),
            ),
            seq_len=32,
            global_batch_size=2,
            total_steps=3,
            repeat_weight=0.1,
            bf16=False,
            deterministic_debug=True,
            validate_dataset_schema=False,
        )
    )
    rows_d = [
        json.loads(ln) for ln in metrics_dist.read_text(encoding="utf-8").splitlines()
    ]
    rows_s = [
        json.loads(ln) for ln in metrics_single.read_text(encoding="utf-8").splitlines()
    ]
    for rd, rs in zip(rows_d, rows_s, strict=True):
        assert rd["train/loss"] == pytest.approx(rs["train/loss"], abs=1e-4)
        assert rd["train/loss_unweighted"] == pytest.approx(
            rs["train/loss_unweighted"], abs=1e-4
        )
        assert rd["optim/grad_norm_unconstrained"] == pytest.approx(
            rs["optim/grad_norm_unconstrained"], abs=1e-4
        )
        assert rd["norms/router_rms"] == pytest.approx(rs["norms/router_rms"], abs=1e-5)
        assert rd["norms/embed_rms"] == pytest.approx(rs["norms/embed_rms"], abs=1e-5)
        assert rd["norms/final_norm_rms"] == pytest.approx(
            rs["norms/final_norm_rms"], abs=1e-5
        )
        assert rd["mamba/decay_rate_max"] == pytest.approx(
            rs["mamba/decay_rate_max"], abs=1e-5
        )
        assert rd["mamba/dt_bias_rms"] == pytest.approx(
            rs["mamba/dt_bias_rms"], abs=1e-5
        )
        assert rd["moe/routing_entropy_norm"] == pytest.approx(
            rs["moe/routing_entropy_norm"], abs=1e-4
        )
        assert rd["moe/min_layer_expert_grad_ratio"] == pytest.approx(
            rs["moe/min_layer_expert_grad_ratio"], abs=1e-4
        )
        assert rd["activations/residual_rms"] == pytest.approx(
            rs["activations/residual_rms"], abs=1e-4
        )
        assert rd["optim/hyperball_max_drift"] < 1e-4

    assert res_dist["merged_evals"][0]["report"]["phase1_loss"] == pytest.approx(
        res_single["merged_evals"][0]["report"]["phase1_loss"], abs=1e-4
    )
    assert res_dist["live_evals"][0]["report"]["phase1_loss"] == pytest.approx(
        res_single["live_evals"][0]["report"]["phase1_loss"], abs=1e-4
    )


def test_shared_row_group_store_concurrent_ram_eviction_no_use_after_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types
    from concurrent.futures import ThreadPoolExecutor

    from marin_dna.training.data import (
        ParquetShardInfo,
        SequentialParquetSampler,
        _SharedRowGroupStore,
    )

    s3_root = tmp_path / "fake_s3"
    shards: list[ParquetShardInfo] = []
    expected_by_idx: dict[int, str] = {}
    bases = ("A", "C", "G", "T")
    for idx in range(6):
        seq = (bases[idx % 4] * 16 + bases[(idx + 1) % 4] * 16) * 8
        expected_by_idx[idx] = seq
        p = s3_root / "ds" / f"stratum=s{idx}" / "part-00000.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        tbl = pa.table(
            {
                "window_id": pa.array([0, 1], type=pa.uint64()),
                "text": pa.array([seq, seq], type=pa.string()),
            }
        )
        pq.write_table(tbl, p, compression="zstd")
        shards.append(
            ParquetShardInfo(
                uri=f"s3://bucket/ds/stratum=s{idx}/part-00000.parquet",
                stratum=f"s{idx}",
                windows=2,
                tokens=len(seq) * 2,
                size_bytes=p.stat().st_size,
                window_id_start=0,
                window_id_end=2,
            )
        )

    class _LocalFakeStoragePath:
        def __init__(self, uri: str) -> None:
            self._uri = str(uri).rstrip("/")

        def open(self, mode: str = "rb", **_kwargs: object):
            local = s3_root / self._uri[len("s3://bucket/") :]
            return local.open(mode)

    fake_pkg = types.ModuleType("rigging")
    fake_fs = types.ModuleType("rigging.filesystem")
    fake_sp = types.ModuleType("rigging.filesystem.storage_path")
    fake_sp.StoragePath = _LocalFakeStoragePath  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rigging", fake_pkg)
    monkeypatch.setitem(sys.modules, "rigging.filesystem", fake_fs)
    monkeypatch.setitem(sys.modules, "rigging.filesystem.storage_path", fake_sp)

    # Force aggressive RAM eviction (max_ram_entries=2 across 6 mmap-backed shards)
    # under 6 concurrent reader threads slicing zero-copy memoryviews.
    cache_dir = tmp_path / "mmap_cache"
    store = _SharedRowGroupStore(
        validate_schema=True,
        max_ram_entries=2,
        local_cache_dir=cache_dir,
    )
    sampler = SequentialParquetSampler(
        shards, global_batch_size=6, seed=7, seq_len=64, _shared_store=store
    )

    def _reader_task(worker_id: int) -> None:
        for step in range(40):
            idx = (worker_id + step) % len(shards)
            entry = store.read_row_group(shards[idx], 0)
            # Trigger concurrent evictions while holding and reading zero-copy views.
            _ = store.read_row_group(shards[(idx + 1) % len(shards)], 0)
            _ = store.read_row_group(shards[(idx + 2) % len(shards)], 0)
            text = sampler._read_row_text(entry, 0)
            assert text == expected_by_idx[idx]

    try:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_reader_task, w) for w in range(6)]
            for f in futs:
                f.result()
    finally:
        store.close()


def _cp_chunk128_val_worker(
    rank: int, cp_size: int, port: int, val_root: str, out_file: str
) -> None:
    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import ParallelConfig, build_parallel_mesh
    from marin_dna.backends.engine import BiMamba2MoeRuntime, apply_fsdp2
    from marin_dna.backends.ops import ReferenceBlockOps
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.validation import (
        evaluate_decontaminated_mlm,
        load_decontaminated_validation_dataset,
    )
    from marin_dna.training.validation_config import ValidationConfig

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=cp_size)
    try:
        spec = BiMamba2MoeSpec(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_heads=2,
            head_dim=32,
            expand=2,
            d_state=8,
            ngroups=1,
            d_conv=4,
            chunk_size=128,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
        )
        mesh = build_parallel_mesh(
            ParallelConfig(dp=1, cp=cp_size, ep=1), device_type="cpu"
        )
        torch.manual_seed(91)
        model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        with torch.no_grad():
            for layer in model.model.layers:
                assert layer.mamba_fwd.conv1d.bias is not None
                assert layer.mamba_rev.conv1d.bias is not None
                layer.mamba_fwd.conv1d.bias.normal_(mean=0.0, std=0.25)
                layer.mamba_rev.conv1d.bias.normal_(mean=0.0, std=0.25)
        apply_fsdp2(model, mesh, param_dtype=torch.float32, reduce_dtype=torch.float32)
        rt = BiMamba2MoeRuntime(
            model, block_ops=ReferenceBlockOps(), parallel_mesh=mesh
        )
        ds = load_decontaminated_validation_dataset(
            ValidationConfig(
                data_prefix=val_root,
                eval_seed=2026,
                require_all_phase1_strata=False,
                batch_size=1,
            )
        )
        ticks = 0

        def _tick() -> None:
            nonlocal ticks
            ticks += 1

        rep = evaluate_decontaminated_mlm(
            rt,
            ds,
            repeat_weight=0.1,
            batch_size=1,
            bf16=False,
            parallel_mesh=mesh,
            device=torch.device("cpu"),
            on_progress=_tick,
        )
        if rank == 0:
            torch.save({"report": rep, "ticks": ticks}, out_file)
    finally:
        dist.destroy_process_group()


def test_decontaminated_validation_cp1_vs_cp2_cp3_exact_parity_at_chunk128(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    from marin_dna.backends.engine import BiMamba2MoeRuntime
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.validation import (
        eval_alignment_for_model,
        evaluate_decontaminated_mlm,
        load_decontaminated_validation_dataset,
        padded_length_for_window,
    )
    from marin_dna.training.validation_config import ValidationConfig

    # With simplified chunk_size * cp_size alignment, a 100 bp window pads to distinct
    # bucket lengths across cp=1 (128), cp=2 (256), and cp=3 (384), yet valid-prefix
    # reversal guarantees exact cross-CP parity.
    assert [
        padded_length_for_window(
            100, align=eval_alignment_for_model(chunk_size=128, cp_size=cp)
        )
        for cp in (1, 2, 3)
    ] == [128, 256, 384]

    val_root = tmp_path / "val_cp"
    euk_dir = val_root / "data" / "stratum=eukaryotic_genic_windows"
    euk_dir.mkdir(parents=True, exist_ok=True)
    short_seq = ("ACGTacgtGGCC" * 9)[:100]  # <= 128 bp
    long_seq = ("ACGTACacgtGGCC" * 600)[:8000]  # full 8,000 bp
    tbl = pa.table(
        {
            "window_id": pa.array([0, 1], type=pa.uint64()),
            "stratum": pa.array(
                ["eukaryotic_genic_windows", "eukaryotic_genic_windows"],
                type=pa.string(),
            ),
            "text": pa.array([short_seq, long_seq], type=pa.string()),
            "bp": pa.array([len(short_seq), len(long_seq)], type=pa.uint64()),
            "homology_tier": pa.array(["novel", "homologous"], type=pa.string()),
        }
    )
    pq.write_table(tbl, euk_dir / "part-00000.parquet", compression="zstd")

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_heads=2,
        head_dim=32,
        expand=2,
        d_state=8,
        ngroups=1,
        d_conv=4,
        chunk_size=128,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    torch.manual_seed(91)
    model_cp1 = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    with torch.no_grad():
        for layer in model_cp1.model.layers:
            assert layer.mamba_fwd.conv1d.bias is not None
            assert layer.mamba_rev.conv1d.bias is not None
            layer.mamba_fwd.conv1d.bias.normal_(mean=0.0, std=0.25)
            layer.mamba_rev.conv1d.bias.normal_(mean=0.0, std=0.25)
    rt_cp1 = BiMamba2MoeRuntime(model_cp1)
    ds = load_decontaminated_validation_dataset(
        ValidationConfig(
            data_prefix=str(val_root),
            eval_seed=2026,
            require_all_phase1_strata=False,
            batch_size=1,
        )
    )
    ticks_cp1 = 0

    def _tick_cp1() -> None:
        nonlocal ticks_cp1
        ticks_cp1 += 1

    rep_cp1 = evaluate_decontaminated_mlm(
        rt_cp1,
        ds,
        repeat_weight=0.1,
        batch_size=1,
        bf16=False,
        device=torch.device("cpu"),
        on_progress=_tick_cp1,
    )
    assert ticks_cp1 == 2

    for cp_size in (2, 3):
        out_cp = tmp_path / f"cp{cp_size}_val.pt"
        mp.spawn(
            _cp_chunk128_val_worker,
            args=(cp_size, _free_tcp_port(), str(val_root), str(out_cp)),
            nprocs=cp_size,
            join=True,
        )
        payload_cp = torch.load(out_cp, weights_only=False)
        rep_cp = payload_cp["report"]
        assert payload_cp["ticks"] == 2
        assert rep_cp.phase1_loss == pytest.approx(rep_cp1.phase1_loss, abs=1e-5)
        assert rep_cp.phase1_loss_unweighted == pytest.approx(
            rep_cp1.phase1_loss_unweighted, abs=1e-5
        )
        assert rep_cp.tier_loss["novel"] == pytest.approx(
            rep_cp1.tier_loss["novel"], abs=1e-5
        )
        assert rep_cp.tier_loss["homologous"] == pytest.approx(
            rep_cp1.tier_loss["homologous"], abs=1e-5
        )


def test_temporary_model_weights_restores_on_mid_copy_error_and_avoids_all_cuda_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from marin_dna.training.merging import temporary_model_weights

    def _forbid_rng_all(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Must not call get_rng_state_all/set_rng_state_all")

    monkeypatch.setattr(torch.cuda, "get_rng_state_all", _forbid_rng_all)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", _forbid_rng_all)

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4, bias=False),
        torch.nn.Linear(4, 4, bias=False),
    )
    orig_w0 = model[0].weight.detach().clone()
    orig_w1 = model[1].weight.detach().clone()

    # Second buffer has mismatched shape to force an exception after first weight is overwritten.
    bad_buffers = {
        "0.weight": torch.zeros_like(orig_w0),
        "1.weight": torch.zeros(2, 2),
    }
    with (
        pytest.raises(RuntimeError),
        temporary_model_weights(model, bad_buffers),
    ):
        pass

    assert torch.equal(model[0].weight, orig_w0)
    assert torch.equal(model[1].weight, orig_w1)


def test_cp_chunk_divisibility_guards_across_validation_trainer_and_engine(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from marin_dna.backends.distributed import ParallelConfig
    from marin_dna.backends.engine import BackendExecutionHooks
    from marin_dna.backends.ops import ReferenceBlockOps
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.trainer import TrainRunConfig
    from marin_dna.training.validation import (
        eval_alignment_for_model,
        padded_length_for_window,
    )

    # 1. Validation alignment simplifies to chunk_size * cp_size while preserving
    # divisibility and power-of-two length bucketing for every cp_size >= 1.
    for chunk_size in (64, 128):
        for cp in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16):
            align = eval_alignment_for_model(chunk_size=chunk_size, cp_size=cp)
            step = chunk_size * cp
            assert align == step, f"align={align} != {step}"
            for bp in (96, 600, 1024, 3000, 8000):
                p_len = padded_length_for_window(bp, align=align)
                assert p_len >= bp
                assert p_len % step == 0, f"p_len={p_len} not divisible by {step}"

    assert padded_length_for_window(96, align=128) == 128
    assert padded_length_for_window(200, align=128) == 256
    assert padded_length_for_window(600, align=128) == 1024
    assert padded_length_for_window(8000, align=128) == 8192

    # 2. TrainRunConfig rejects seq_len not divisible by cp or cp * chunk_size when cp > 1,
    # while still allowing cp=1 with arbitrary positive seq_len.
    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=32,
        expand=2,
        d_state=8,
        ngroups=1,
        d_conv=4,
        chunk_size=128,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    ok_cp1 = TrainRunConfig(
        model_spec=spec,
        data_prefix=str(tmp_path),
        metrics_path=tmp_path / "m.jsonl",
        parallel=ParallelConfig(dp=1, cp=1, ep=1),
        seq_len=96,
    )
    assert ok_cp1.seq_len == 96

    ok_cp3 = TrainRunConfig(
        model_spec=spec,
        data_prefix=str(tmp_path),
        metrics_path=tmp_path / "m.jsonl",
        parallel=ParallelConfig(dp=1, cp=3, ep=1),
        seq_len=768,
    )
    assert ok_cp3.seq_len == 768

    with pytest.raises(ValueError, match="must be divisible by cp"):
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(tmp_path),
            metrics_path=tmp_path / "m.jsonl",
            parallel=ParallelConfig(dp=1, cp=3, ep=1),
            seq_len=1024,
        )

    with pytest.raises(ValueError, match="must be divisible by model_spec.chunk_size"):
        TrainRunConfig(
            model_spec=spec,
            data_prefix=str(tmp_path),
            metrics_path=tmp_path / "m.jsonl",
            parallel=ParallelConfig(dp=1, cp=3, ep=1),
            seq_len=300,
        )

    # 3. Runtime ssd_scan guards against return_final_states=True on partial chunks.
    hooks = BackendExecutionHooks(ReferenceBlockOps(), parallel_mesh=None)
    x = torch.zeros(1, 100, 2, 32)
    dt = torch.zeros(1, 100, 2)
    A = -torch.ones(2)
    B = torch.zeros(1, 100, 1, 8)
    C = torch.zeros(1, 100, 1, 8)
    dt_bias = torch.zeros(2)
    D = torch.ones(2)
    with pytest.raises(ValueError, match="return_final_states=True requires"):
        hooks.ssd_scan(
            x,
            dt,
            A,
            B,
            C,
            chunk_size=128,
            dt_bias=dt_bias,
            D=D,
            initial_states=None,
            return_final_states=True,
        )
