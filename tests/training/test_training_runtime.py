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


def _write_synthetic_parquet_dataset(root: Path) -> Path:
    data_dir = root / "data" / "stratum=synthetic"
    data_dir.mkdir(parents=True, exist_ok=True)
    shard_path = data_dir / "part-00000.parquet"
    texts = [
        "ACGTacgt" * 64 + "@" + "TTGGCCAA" * 64,
        "GGCCaattagc" * 40,
        "ATGCAATTGGCC" * 80,
        "ccggaattccgg" * 30,
    ]
    table = pa.table(
        {
            "source_id": pa.array([0, 1, 2, 3], type=pa.uint64()),
            "text": pa.array(texts, type=pa.string()),
            "bp": pa.array([len(t) for t in texts], type=pa.uint64()),
        }
    )
    pq.write_table(table, shard_path, compression="zstd")
    manifest = {
        "shards": [
            {
                "path": "data/stratum=synthetic/part-00000.parquet",
                "stratum": "synthetic",
                "actual_tokens": sum(len(t) + 1 for t in texts),
                "records": len(texts),
            }
        ]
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


def test_deterministic_parquet_sampler_is_world_size_and_restart_invariant(
    tmp_path: Path,
) -> None:
    from marin_dna.training.data import DeterministicParquetSampler, load_shard_manifest

    dataset_root = _write_synthetic_parquet_dataset(tmp_path / "ds")
    shards, strata = load_shard_manifest(str(dataset_root), require_phase1_strata=False)
    assert strata == ["synthetic"]

    sampler_a = DeterministicParquetSampler(
        shards, seed=42, seq_len=64, steps_per_shard=2
    )
    sampler_b = DeterministicParquetSampler(
        shards, seed=42, seq_len=64, steps_per_shard=2
    )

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
        load_shard_manifest,
        validate_phase1_parquet_schema,
    )

    ds = _write_synthetic_parquet_dataset(tmp_path / "ds")
    with pytest.raises(ValueError, match="missing Phase 1 strata"):
        load_shard_manifest(str(ds), require_phase1_strata=True)

    bad_schema = pa.schema([pa.field("text", pa.string())])
    with pytest.raises(ValueError, match="missing required column"):
        validate_phase1_parquet_schema(bad_schema, "bad.parquet")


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
        DeterministicParquetSampler,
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
    total_bp = 0
    total_records = 0
    total_tokens = 0
    cur_sid = 0
    for idx, sid in enumerate(sorted(PHASE1_STRATA_IDS)):
        s_dir = ds_dir / "data" / f"stratum={sid}"
        s_dir.mkdir(parents=True, exist_ok=True)
        part = s_dir / "part-00000.parquet"
        texts = [f"{'ACGT' * 20}{'acgt' * 10}" for _ in range(2)]
        tbl = pa.table(
            {
                "source_id": pa.array([cur_sid, cur_sid + 1], type=pa.uint64()),
                "text": pa.array(texts, type=pa.string()),
                "bp": pa.array([len(t) for t in texts], type=pa.uint64()),
            }
        )
        pq.write_table(tbl, part, compression="zstd")
        sz = part.stat().st_size
        bp = sum(len(t) for t in texts)
        recs = len(texts)
        tok = bp + recs
        rel_path = f"data/stratum={sid}/part-00000.parquet"
        output_shards_list.append(
            {
                "stratum": sid,
                "path": rel_path,
                "uri": f"s3://bucket/dataset/{rel_path}",
                "records": recs,
                "bp": bp,
                "tokens": tok,
                "source_id_start": cur_sid,
                "source_id_end": cur_sid + recs,
                "file_size_bytes": sz,
            }
        )
        cur_sid += recs
        total_bytes += sz
        total_bp += bp
        total_records += recs
        total_tokens += tok
        strata_list.append(
            {
                "stratum": sid,
                "actual_tokens": tok,
                "records": recs,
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
                "totals": {
                    "output_shards": 9,
                    "records": total_records,
                    "actual_bp": total_bp,
                    "actual_tokens": total_tokens,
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
    assert manifest.weighting_method == "manifest_per_shard_exact_tokens"
    assert manifest.total_parquet_bytes == total_bytes
    assert (
        manifest.manifest_sha256
        and manifest.manifest_canonical_sha256
        and manifest.inventory_sha256
    )
    assert walk_uris == []  # No directory walk fallback when output_shards is present.

    sampler = DeterministicParquetSampler(manifest.shards, seed=42, seq_len=32)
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
    tmp_path: Path,
) -> None:
    from marin_dna.training.data import (
        PHASE1_STRATA_IDS,
        PINNED_OPENGENOME2_DATASET,
        PINNED_OPENGENOME2_REVISION,
        load_dataset_manifest,
    )

    ds_dir = tmp_path / "ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    strata_list = []
    output_shards_list = []
    cur_sid = 0
    for sid in sorted(PHASE1_STRATA_IDS):
        rel = f"data/stratum={sid}/part-00000.parquet"
        output_shards_list.append(
            {
                "stratum": sid,
                "path": rel,
                "uri": f"s3://example/{rel}",
                "records": 2,
                "bp": 100,
                "tokens": 102,
                "source_id_start": cur_sid,
                "source_id_end": cur_sid + 2,
                "file_size_bytes": 500,
            }
        )
        cur_sid += 2
        strata_list.append(
            {
                "stratum": sid,
                "actual_tokens": 102,
                "records": 2,
                "output_shards": 1,
                "parquet_bytes": 500,
            }
        )
    base_manifest = {
        "dataset": "custom-phase1",
        "revision": "rev1",
        "output_prefix": "s3://example",
        "totals": {
            "output_shards": 9,
            "records": 18,
            "actual_bp": 900,
            "actual_tokens": 918,
            "parquet_bytes": 4500,
        },
        "strata": strata_list,
        "output_shards": output_shards_list,
    }
    (ds_dir / "manifest.json").write_text(json.dumps(base_manifest), encoding="utf-8")
    loaded = load_dataset_manifest(str(ds_dir), require_phase1_strata=True)
    assert loaded.weighting_method == "manifest_per_shard_exact_tokens"
    assert [s.actual_tokens for s in loaded.shards] == [102] * 9

    bad_uri = json.loads(json.dumps(base_manifest))
    bad_uri["output_shards"][0]["uri"] = (
        "s3://wrong/data/stratum=eukaryotic_genic_windows/part-00000.parquet"
    )
    (ds_dir / "manifest.json").write_text(json.dumps(bad_uri), encoding="utf-8")
    with pytest.raises(ValueError, match="uri"):
        load_dataset_manifest(str(ds_dir), require_phase1_strata=True)

    bad_pinned = json.loads(json.dumps(base_manifest))
    bad_pinned["dataset"] = PINNED_OPENGENOME2_DATASET
    bad_pinned["revision"] = PINNED_OPENGENOME2_REVISION
    (ds_dir / "manifest.json").write_text(json.dumps(bad_pinned), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical SHA-256 mismatch"):
        load_dataset_manifest(str(ds_dir), require_phase1_strata=True)


def test_wandb_metadata_stays_in_config_only_and_metrics_are_prefixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Static metadata belongs in wandb.config only (never run.summary) to avoid empty charts."""
    import sys
    import types

    from marin_dna.models.bimamba_moe.flops import compute_flops
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.checkpoint_config import CheckpointConfig
    from marin_dna.training.telemetry import (
        MetricsTracker,
        build_run_metadata,
        compute_step_metrics,
    )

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
    metadata = build_run_metadata(
        model_spec=spec,
        flop_breakdown=flops,
        dp=2,
        cp=1,
        ep=2,
        optimizer_name="adamh",
        seq_len=64,
        global_batch_tokens=256,
        checkpoint=ckpt_cfg,
        git_sha="deadbeef",
        gpu_type="NVIDIA H100 80GB HBM3",
        world_size=2,
    )
    assert set(metadata.keys()) == {"model", "parallel", "train", "checkpoint", "run"}
    assert metadata["model"]["active_params"] > 0
    assert metadata["parallel"] == {"dp": 2, "cp": 1, "ep": 2, "world_size": 2}
    assert metadata["train"]["optimizer"] == "adamh"
    assert metadata["checkpoint"] == {
        "enabled": True,
        "temporary_root": "s3://bucket/run/tmp",
        "temporary_every": 25,
        "temporary_keep": 2,
        "permanent_root": "s3://bucket/run/perm",
        "permanent_every": 100,
        "save_final": True,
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
        DeterministicParquetSampler,
        PrefetchingParquetLoader,
        load_shard_manifest,
    )

    dataset_root = _write_synthetic_parquet_dataset(tmp_path / "ds")
    shards, _strata = load_shard_manifest(
        str(dataset_root), require_phase1_strata=False
    )

    ref = DeterministicParquetSampler(shards, seed=42, seq_len=64, steps_per_shard=1)
    try:
        with PrefetchingParquetLoader(
            shards,
            start_step=0,
            end_step=8,
            sample_indices=range(3),
            seed=42,
            seq_len=64,
            steps_per_shard=1,
            num_workers=2,
            prefetch_steps=4,
            use_subprocess=use_subprocess,
        ) as loader:
            for step in range(4):
                b_ref = ref.sample_batch(step, range(3))
                b_pre = loader.next_batch(step)
                np.testing.assert_array_equal(b_ref.input_ids, b_pre.input_ids)
                np.testing.assert_array_equal(b_ref.labels, b_pre.labels)
                np.testing.assert_array_equal(b_ref.is_lowercase, b_pre.is_lowercase)
                np.testing.assert_array_equal(
                    b_ref.attention_mask, b_pre.attention_mask
                )
                np.testing.assert_array_equal(b_ref.is_rc, b_pre.is_rc)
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
        load_shard_manifest,
    )

    bad_shard = ParquetShardInfo(
        uri=str(tmp_path / "does_not_exist.parquet"),
        stratum="synthetic",
        actual_tokens=100,
        size_bytes=100,
        records=1,
    )
    with (
        PrefetchingParquetLoader(
            [bad_shard],
            start_step=0,
            end_step=4,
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
    shards, _ = load_shard_manifest(str(dataset_root), require_phase1_strata=False)
    loader = PrefetchingParquetLoader(
        shards,
        start_step=0,
        end_step=10,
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

    from marin_dna.training.data import PrefetchingParquetLoader, load_shard_manifest

    dataset_root = _write_synthetic_parquet_dataset(tmp_path / "ds")
    shards, _ = load_shard_manifest(str(dataset_root), require_phase1_strata=False)

    # 1. step >= end_step raises IndexError cleanly without hanging on IPC queue.
    with PrefetchingParquetLoader(
        shards,
        start_step=0,
        end_step=2,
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
        shards,
        start_step=0,
        end_step=10,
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
        shards,
        start_step=0,
        end_step=20,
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
