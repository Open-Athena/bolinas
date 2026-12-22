"""Unit tests for fail-closed Iris gang launcher, runner summary, and resume checks."""

import json
import math
import sys
import types
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    SsdBackendKind,
    TritonGroupedBlockOps,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.flops import H100_BF16_PEAK_FLOPS_PER_SEC
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.data import (
    PHASE1_STRATA_IDS,
    DeterministicParquetSampler,
    load_dataset_manifest,
)
from marin_dna.training.trainer import batch_sample_fingerprint

from bimamba_bench.runner import (
    _ReplayRoutingHooks,
    _resolve_wandb_api_key,
    _summarize_steady_state,
    compute_route_agreement,
    verify_resume_window_fingerprints,
)
from bimamba_bench.submit import (
    C_INCLUDE_PYTHON313,
    DEFAULT_WANDB_SECRET_REF,
    build_iris_submit_argv,
    resolve_gang_coordination,
    resolve_master_endpoint_url,
)


def test_build_iris_submit_argv_enforces_openbao_isolate_and_forbids_legacy_secret() -> None:
    argv = build_iris_submit_argv(
        job_name="mdna2-bench-8h100-8k",
        target_cluster="cw-us-east-02a",
        replicas=4,
        nproc_per_node=8,
        runner_args=[
            "--mode",
            "bench",
            "--enable-wandb",
            "--dp",
            "32",
            "--cp",
            "1",
            "--ep",
            "1",
        ],
        git_sha="abc1234",
        lock_sha256="deadbeef" * 8,
        source_sha256="cafebabe" * 8,
        timeout_seconds=2400,
        offline_uv=True,
    )
    assert "--user" in argv and argv[argv.index("--user") + 1] == "eczech"
    assert "--priority" in argv and argv[argv.index("--priority") + 1] == "batch"
    assert "--secret-behavior" in argv and argv[argv.index("--secret-behavior") + 1] == "isolate"
    assert (
        "--secret-ref" in argv and argv[argv.index("--secret-ref") + 1] == DEFAULT_WANDB_SECRET_REF
    )
    assert "--secret" not in argv
    assert "-e" not in argv
    assert "api.forge.coreweave.com" in argv
    bash_cmd = argv[-1]
    assert C_INCLUDE_PYTHON313 in bash_cmd
    assert f"MARIN_EXPECTED_LOCK_SHA256={'deadbeef' * 8}" in bash_cmd
    assert f"MARIN_EXPECTED_SOURCE_SHA256={'cafebabe' * 8}" in bash_cmd
    assert "MARIN_REQUIRE_STAGED_DIGEST=1" in bash_cmd
    assert "WANDB_BASE_URL=https://api.forge.coreweave.com" in bash_cmd
    assert "uv run --locked --offline" in bash_cmd
    assert "--expect-replicas 4" in bash_cmd

    argv_nowb = build_iris_submit_argv(
        job_name="mdna2-gate1",
        target_cluster="cw-us-east-02a",
        replicas=1,
        nproc_per_node=1,
        runner_args=["--mode", "gate_parity", "--parity-scale", "medium"],
        git_sha="abc1234",
        lock_sha256="0" * 64,
        source_sha256="1" * 64,
    )
    assert (
        "--secret-behavior" in argv_nowb
        and argv_nowb[argv_nowb.index("--secret-behavior") + 1] == "isolate"
    )
    assert "--secret-ref" not in argv_nowb


def test_forced_expert_replay_gathers_combine_weights_and_grads_for_forced_ids() -> None:
    import torch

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
    torch.manual_seed(9)
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    with torch.no_grad():
        model.model.layers[0].moe.router.weight.fill_(0.01)
        model.model.layers[0].moe.router_bias.copy_(torch.tensor([10.0, 10.0, -10.0, -10.0]))
    forced_sel = torch.tensor([[2, 3]] * 16, dtype=torch.long)
    ops = TritonGroupedBlockOps(
        BackendConfig(
            ssd=SsdBackendKind.REFERENCE,
            moe=MoeBackendKind.REFERENCE,
            conv=ConvBackendKind.REFERENCE,
        )
    )
    replay_hooks = _ReplayRoutingHooks(ops, [(0, forced_sel)])
    ids = torch.randint(5, 10, (1, 16))
    lbl = torch.randint(5, 10, (1, 16))
    out = model(ids, labels=lbl, return_dict=True, exec_hooks=replay_hooks)
    assert out.loss is not None
    out.loss.backward()

    r_grad = model.model.layers[0].moe.router.weight.grad
    assert r_grad is not None
    assert float(r_grad[:2].abs().max().item()) == 0.0
    assert float(r_grad[2:].abs().max().item()) > 0.0
    e_grad = model.model.layers[0].moe.experts.down_proj.grad
    assert e_grad is not None
    assert float(e_grad[:2].abs().max().item()) == 0.0
    assert float(e_grad[2:].abs().max().item()) > 0.0

    free_sel = torch.tensor([[0, 1]] * 16, dtype=torch.long)
    agree = compute_route_agreement([(0, forced_sel)], [(0, free_sel)])
    assert agree["matched_route_assignments"] == 0
    assert agree["total_route_assignments"] == 32
    assert agree["route_agreement_rate"] == 0.0


def test_resolve_wandb_api_key_reads_mounted_rigging_secret_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rigging = types.ModuleType("rigging")
    fake_secrets = types.ModuleType("rigging.secrets")

    def _fake_require_secret(name: str) -> str:
        assert name == "WANDB_API_KEY"
        return "openbao-mounted-key"

    fake_secrets.require_secret = _fake_require_secret  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rigging", fake_rigging)
    monkeypatch.setitem(sys.modules, "rigging.secrets", fake_secrets)
    assert _resolve_wandb_api_key() == "openbao-mounted-key"


def test_resolve_gang_coordination_uses_locked_task_attempt_for_rank0_and_nonzero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(RuntimeError, match="IRIS_NUM_TASKS"):
        resolve_gang_coordination(expect_replicas=4, env={})

    with pytest.raises(RuntimeError, match="non-loopback IRIS_ADVERTISE_HOST"):
        resolve_gang_coordination(
            expect_replicas=4,
            env={"IRIS_NUM_TASKS": "4", "IRIS_ADVERTISE_HOST": "127.0.0.1"},
        )

    class _FakeTaskId:
        def __init__(self, idx: int) -> None:
            self.task_index = idx

    class _FakeTaskAttempt:
        def __init__(self, idx: int) -> None:
            self.task_id = _FakeTaskId(idx)

        @classmethod
        def from_wire(cls, raw: str) -> "_FakeTaskAttempt":
            idx = int(raw.rsplit("/", 1)[1].split(":", 1)[0])
            return cls(idx)

    class _FakeIrisContext:
        # Match locked IrisContext: has task_attempt, NO task_id attribute.
        def __init__(self, idx: int) -> None:
            self.task_attempt = _FakeTaskAttempt(idx)

    current_idx = {"val": 0}
    fake_iris = types.ModuleType("iris")
    fake_client_pkg = types.ModuleType("iris.client")
    fake_client = types.ModuleType("iris.client.client")
    fake_client.iris_ctx = lambda: _FakeIrisContext(current_idx["val"])  # type: ignore[attr-defined]
    fake_cluster = types.ModuleType("iris.cluster")
    fake_types = types.ModuleType("iris.cluster.types")
    fake_types.TaskAttempt = _FakeTaskAttempt  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "iris", fake_iris)
    monkeypatch.setitem(sys.modules, "iris.client", fake_client_pkg)
    monkeypatch.setitem(sys.modules, "iris.client.client", fake_client)
    monkeypatch.setitem(sys.modules, "iris.cluster", fake_cluster)
    monkeypatch.setitem(sys.modules, "iris.cluster.types", fake_types)

    for expected_idx in (0, 2):
        current_idx["val"] = expected_idx
        n_tasks, t_idx, host = resolve_gang_coordination(
            expect_replicas=4,
            env={
                "IRIS_NUM_TASKS": "4",
                "IRIS_ADVERTISE_HOST": "10.24.8.12",
                "IRIS_TASK_ID": f"/eczech/mdna2-job/{expected_idx}:0",
            },
        )
        assert (n_tasks, t_idx, host) == (4, expected_idx, "10.24.8.12")

    class _LockedEndpoint:
        def __init__(self, url: str) -> None:
            self.url = url
            self.actor_id = "task-0"

    class _LockedResult:
        def __init__(self, url: str) -> None:
            self.endpoints = [_LockedEndpoint(url)]

    class _FakeResolver:
        def resolve(self, name: str) -> _LockedResult:
            assert name == "torch-master"
            return _LockedResult("10.24.8.12:29501")

    host, port = resolve_master_endpoint_url(_FakeResolver(), poll_interval=0.01)
    assert (host, port) == ("10.24.8.12", "29501")


def test_summarize_steady_state_recomputes_mfu_and_enforces_spec_window(
    tmp_path: Path,
) -> None:
    metrics_file = tmp_path / "metrics.jsonl"
    gbt = 4000
    world = 8
    fpt = 1_617_137_664

    def _row(step: int, dur: float = 2.0, bad_mfu: float | None = None) -> dict[str, object]:
        tps_g = gbt / dur
        tps_gpu = tps_g / world
        mfu = (
            bad_mfu
            if bad_mfu is not None
            else (fpt * tps_gpu / H100_BF16_PEAK_FLOPS_PER_SEC) * 100.0
        )
        tot_tok = (step + 1) * gbt
        return {
            "step": step,
            "train/loss": 3.4,
            "train/bpb": 3.4 / math.log(2.0),
            "train/masked_acc": 0.25,
            "train/masked_fraction": 0.15,
            "throughput/duration": dur,
            "throughput/tokens_per_second": tps_g,
            "throughput/tokens_per_second_per_gpu": tps_gpu,
            "throughput/mfu": mfu,
            "throughput/total_tokens": tot_tok,
            "throughput/total_flops": float(tot_tok) * float(fpt),
            "optim/lr": 1e-3,
            "optim/grad_norm": 1.0,
            "moe/max_load_ratio": 1.2,
            "moe/max_load_ratio_worst_layer": 1.5,
            "moe/bias_std": 0.01,
            "system/peak_mem_gb": 15.0,
        }

    # Window < 50 must be rejected when enforce_spec_window=True.
    metrics_file.write_text(
        "\n".join(json.dumps(_row(s)) for s in range(3)) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="50-100 steady-state steps"):
        _summarize_steady_state(
            metrics_file,
            warmup_steps=1,
            expected_measure_steps=2,
            global_batch_tokens=gbt,
            world_size=world,
            flops_per_token=fpt,
            enforce_spec_window=True,
        )

    # Full 50-step post-warmup run passes with recomputed MFU.
    metrics_file.write_text(
        "\n".join(json.dumps(_row(s)) for s in range(60)) + "\n", encoding="utf-8"
    )
    summary = _summarize_steady_state(
        metrics_file,
        warmup_steps=10,
        expected_measure_steps=50,
        global_batch_tokens=gbt,
        world_size=world,
        flops_per_token=fpt,
        enforce_spec_window=True,
    )
    assert summary["measured_steps"] == 50
    assert summary["recomputed_mfu_from_mean_tps"] == pytest.approx(summary["mean_mfu_percent"])

    # Mismatched MFU (e.g. 25.0 at 250 tok/s/GPU) must fail closed.
    rows_bad = [_row(s, bad_mfu=25.0 if s == 10 else None) for s in range(60)]
    metrics_file.write_text("\n".join(json.dumps(r) for r in rows_bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="throughput/mfu mismatch"):
        _summarize_steady_state(
            metrics_file,
            warmup_steps=10,
            expected_measure_steps=50,
            global_batch_tokens=gbt,
            world_size=world,
            flops_per_token=fpt,
            enforce_spec_window=True,
        )


def test_verify_resume_window_fingerprints_and_pinned_export_guard(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "ds"
    strata_list = []
    output_shards_list = []
    total_bytes = 0
    total_bp = 0
    total_records = 0
    total_tokens = 0
    cur_sid = 0
    for sid in sorted(PHASE1_STRATA_IDS):
        s_dir = ds_dir / "data" / f"stratum={sid}"
        s_dir.mkdir(parents=True, exist_ok=True)
        part = s_dir / "part-00000.parquet"
        texts = ["ACGTacgt" * 16] * 2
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
        rel = f"data/stratum={sid}/part-00000.parquet"
        output_shards_list.append(
            {
                "stratum": sid,
                "path": rel,
                "uri": f"s3://example/{rel}",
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
                "output_prefix": "s3://example",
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

    with pytest.raises(ValueError, match="Acceptance mode requires pinned data prefix"):
        load_dataset_manifest(str(ds_dir), require_phase1_strata=True, require_pinned_export=True)

    manifest = load_dataset_manifest(str(ds_dir), require_phase1_strata=True)
    sampler = DeterministicParquetSampler(manifest.shards, seed=42, seq_len=32)
    fp_path = tmp_path / "fps.jsonl"
    rows = []
    for step in range(200, 203):
        batch = sampler.sample_batch(step, [0, 1])
        for s_idx in (0, 1):
            rows.append(
                {
                    "step": step,
                    "sample_idx": s_idx,
                    "sha256": batch_sample_fingerprint(
                        input_ids_row=batch.input_ids[s_idx],
                        labels_row=batch.labels[s_idx],
                        is_lowercase_row=batch.is_lowercase[s_idx],
                        is_rc=bool(batch.is_rc[s_idx]),
                    ),
                }
            )
    sampler.close()
    fp_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ok, count = verify_resume_window_fingerprints(
        fp_path,
        data_prefix=str(ds_dir),
        seq_len=32,
        seed=42,
        steps_per_shard=1,
        expected_steps=range(200, 203),
        global_batch_size=2,
        require_phase1_strata=True,
    )
    assert ok is True and count == 6
