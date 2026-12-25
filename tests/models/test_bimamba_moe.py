"""Tests for Bi-Mamba-2 MoE spec, tokenization, FLOPs, scaling, and reference model."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from marin_dna.models.bimamba_moe.flops import compute_flops, count_parameters
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec, medium_bimamba_moe_spec
from marin_dna.models.bimamba_moe.tokenization import (
    BASE_A_ID,
    BASE_C_ID,
    BASE_G_ID,
    BASE_N_ID,
    BASE_T_ID,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    MLM_IGNORE_INDEX,
    PAD_TOKEN_ID,
    STITCH_TOKEN_ID,
    VOCAB_SIZE,
    VOCAB_TOKENS,
    apply_bert_mlm_mask,
    decode_dna_ids,
    encode_dna,
    reverse_complement_encoded,
)


def test_medium_spec_parameter_census_and_flops_match_pinned_values() -> None:
    spec = medium_bimamba_moe_spec()
    census = count_parameters(spec)
    flops = compute_flops(spec)

    assert census.active_matmul_conv_params == 251_860_992
    assert census.active_non_embed_params == 251_982_400
    assert census.active_params == 252_047_936
    assert census.total_params == 4_612_026_944
    assert round(census.dense_equiv_params) == 1_078_022_775

    assert flops.linear_conv_fwd_flops_per_token == 503_721_984
    assert flops.ssd_fwd_flops_per_token == 35_323_904
    assert flops.fwd_flops_per_token == 539_045_888
    assert flops.train_flops_per_token == 1_617_137_664
    assert round(flops.ssd_fraction * 100.0, 1) == 6.6
    assert round(flops.train_flops_per_token / 1e9, 2) == 1.62
    assert math.isclose(
        flops.mfu_percent(989.5e12 / 1_617_137_664), 100.0, rel_tol=1e-12
    )


def test_tokenization_normalizes_case_iupac_inosine_and_stitch_tokens() -> None:
    seq = "AcgtN@bdkmrsvwxyBDHIKMRSVWXYi\n"
    encoded = encode_dna(seq)

    expected_ids = np.array(
        [
            BASE_A_ID,
            BASE_C_ID,
            BASE_G_ID,
            BASE_T_ID,
            BASE_N_ID,
            STITCH_TOKEN_ID,
            *([BASE_N_ID] * 23),
            EOS_TOKEN_ID,
        ],
        dtype=np.int64,
    )
    expected_lower = np.array(
        [
            False,
            True,
            True,
            True,
            False,
            False,
            *([True] * 10),
            *([False] * 12),
            True,
            False,
        ],
        dtype=bool,
    )
    np.testing.assert_array_equal(encoded.input_ids, expected_ids)
    np.testing.assert_array_equal(encoded.is_lowercase, expected_lower)
    assert VOCAB_SIZE == 64
    assert len(VOCAB_TOKENS) == 64
    assert VOCAB_TOKENS[:10] == (
        "<pad>",
        "<mask>",
        "<bos>",
        "<eos>",
        "<stitch>",
        "A",
        "C",
        "G",
        "T",
        "N",
    )
    assert decode_dna_ids(encoded.input_ids) == "ACGTN@" + ("N" * 23) + "\n"


def test_tokenization_rejects_unexpected_characters() -> None:
    with pytest.raises(ValueError, match="Unsupported DNA character"):
        encode_dna("ACGT#")


def test_reverse_complement_encoded_preserves_stitch_eos_and_lowercase_mask() -> None:
    encoded = encode_dna("Aa@c\nGt")
    rc = reverse_complement_encoded(encoded)
    assert decode_dna_ids(rc.input_ids) == "AC\nG@TT"
    np.testing.assert_array_equal(
        rc.is_lowercase,
        np.array([True, False, False, True, False, True, False], dtype=bool),
    )


def test_bert_mlm_mask_excludes_eos_stitch_and_pad_and_is_deterministic() -> None:
    row = encode_dna("ACGT" * 10 + "\n" + "ACGT" * 10 + "@@" + "acgt" * 10)
    ids = np.stack(
        [row.input_ids, np.concatenate([row.input_ids[:60], np.full(63, PAD_TOKEN_ID)])]
    )
    lower = np.stack(
        [
            row.is_lowercase,
            np.concatenate([row.is_lowercase[:60], np.zeros(63, dtype=bool)]),
        ]
    )

    batch_a = apply_bert_mlm_mask(
        ids, lower, rng=np.random.default_rng(1234), mask_prob=1.0
    )
    batch_b = apply_bert_mlm_mask(
        ids, lower, rng=np.random.default_rng(1234), mask_prob=1.0
    )

    np.testing.assert_array_equal(batch_a.input_ids, batch_b.input_ids)
    np.testing.assert_array_equal(batch_a.labels, batch_b.labels)
    np.testing.assert_array_equal(batch_a.is_lowercase, batch_b.is_lowercase)
    np.testing.assert_array_equal(batch_a.is_rc, batch_b.is_rc)

    # <eos>, <stitch>, and <pad> must never be masked or included in loss labels even at mask_prob=1.0.
    assert np.any(batch_a.input_ids == EOS_TOKEN_ID)
    assert np.all(batch_a.labels[batch_a.input_ids == EOS_TOKEN_ID] == MLM_IGNORE_INDEX)
    assert np.all(
        batch_a.labels[batch_a.input_ids == STITCH_TOKEN_ID] == MLM_IGNORE_INDEX
    )
    assert np.all(batch_a.labels[batch_a.input_ids == PAD_TOKEN_ID] == MLM_IGNORE_INDEX)
    masked_positions = batch_a.labels != MLM_IGNORE_INDEX
    assert np.any(masked_positions)
    assert np.any(batch_a.input_ids[masked_positions] == MASK_TOKEN_ID)


def test_scaling_heuristic_calibrated_muonh_wsm_and_api_contracts() -> None:
    import marin_dna.models.bimamba_moe.scaling as scaling_mod

    # Removed Chinchilla auto-width shims must not exist.
    assert not hasattr(scaling_mod, "DEFAULT_CHINCHILLA_TOKENS_PER_DENSE_PARAM")
    assert not hasattr(ScalingHeuristic, "select_hidden_size")

    heuristic = ScalingHeuristic()
    assert heuristic.min_beta2 == pytest.approx(0.80)
    assert heuristic.muon_momentum == pytest.approx(0.8887)
    assert heuristic.adam_to_muon_ratio == pytest.approx(1.2474)
    assert heuristic.init_scale_mult == pytest.approx(3.2170)
    assert heuristic.wsm_window_fraction == pytest.approx(0.20)
    assert heuristic.wsm_merge_mode == "mean"
    assert heuristic.wsm_reproject_hyperball is False

    # Determinism, architecture parity (except calibrated init_scale_mult), and WSM fields.
    rec_a = heuristic.recommend(hidden_size=1024, target_flops=3.49e19, seq_len=8192)
    rec_b = heuristic.recommend(hidden_size=1024, target_flops=3.49e19, seq_len=8192)
    assert rec_a == rec_b

    medium_spec = medium_bimamba_moe_spec()
    assert medium_spec.initializer_range == pytest.approx(0.5 / math.sqrt(1024))
    assert medium_spec.conv_initializer_range == pytest.approx(0.02)
    assert rec_a.model_spec.num_hidden_layers == medium_spec.num_hidden_layers
    assert rec_a.model_spec.moe_intermediate_size == medium_spec.moe_intermediate_size
    assert rec_a.model_spec.initializer_range == pytest.approx(
        heuristic.init_scale_mult * 0.5 / math.sqrt(1024), rel=1e-12
    )
    assert rec_a.model_spec.conv_initializer_range == pytest.approx(0.02, rel=1e-12)
    assert rec_a.flop_breakdown.train_flops_per_token == 1_617_137_664

    tc = rec_a.train_config
    assert tc.batch_size >= 32
    assert tc.adam_lr == pytest.approx(heuristic.adam_to_muon_ratio * tc.muonh_lr)
    assert tc.beta1 == pytest.approx(0.9426)
    assert tc.muon_momentum == pytest.approx(0.8887)
    assert tc.epsilon == pytest.approx(
        8.6545e-9 * math.sqrt(tc.tokens / tc.tokens_per_batch), rel=1e-12
    )
    assert tc.lr_schedule == "wsm"
    assert tc.warmup_steps > 0
    assert tc.wsm_window_fraction == pytest.approx(0.20)
    assert tc.wsm_merge_mode == "mean"
    assert tc.wsm_reproject_hyperball is False
    assert tc.wsm_window_steps == round(tc.num_steps * 0.20)
    assert tc.decay_steps is None
    assert tc.decay_curve is None
    assert tc.min_lr_ratio is None

    # tokens=... and target_flops=... are mutually exclusive and numerically equivalent.
    rec_tok = heuristic.recommend(
        hidden_size=1024, tokens=tc.tokens, batch_size=tc.batch_size, seq_len=8192
    )
    assert rec_tok.train_config.target_flops == pytest.approx(3.49e19, rel=1e-12)
    assert rec_tok.train_config.muonh_lr == pytest.approx(tc.muonh_lr, rel=1e-12)
    assert rec_tok.train_config.adam_lr == pytest.approx(tc.adam_lr, rel=1e-12)

    with pytest.raises(TypeError):
        heuristic.recommend(target_flops=3.49e19)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="exactly one of target_flops or tokens"):
        heuristic.recommend(hidden_size=1024)
    with pytest.raises(ValueError, match="exactly one of target_flops or tokens"):
        heuristic.recommend(hidden_size=1024, target_flops=3.49e19, tokens=1e9)
    with pytest.raises(ValueError, match="batch_size"):
        heuristic.recommend(hidden_size=1024, tokens=1e9, batch_size=0)

    # Stage 3 held-out spot-checks: theoretical_completed (0.532888 / sqrt(S)).
    s3_512 = heuristic.recommend(
        hidden_size=512, tokens=4.0e9, batch_size=32, seq_len=8192
    )
    s3_768 = heuristic.recommend(
        hidden_size=768, tokens=8.0e9, batch_size=32, seq_len=8192
    )
    s3_1024 = heuristic.recommend(
        hidden_size=1024, tokens=12.0e9, batch_size=64, seq_len=8192
    )
    assert s3_512.train_config.muonh_lr == pytest.approx(0.004314, rel=1e-3)
    assert s3_768.train_config.muonh_lr == pytest.approx(0.003050, rel=1e-3)
    assert s3_1024.train_config.muonh_lr == pytest.approx(0.003522, rel=1e-3)
    assert s3_512.train_config.beta2 == pytest.approx(0.9738, rel=1e-12)
    assert s3_1024.train_config.beta2 == pytest.approx(0.9738**2, rel=1e-12)

    # beta2 scales smoothly below 0.95 and clips at min_beta2=0.80.
    rec_bs128 = heuristic.recommend(hidden_size=768, tokens=8.0e9, batch_size=128)
    assert rec_bs128.train_config.beta2 == pytest.approx(0.9738**4, rel=1e-12)
    assert rec_bs128.train_config.beta2 < 0.95
    rec_bs512 = heuristic.recommend(hidden_size=768, tokens=8.0e9, batch_size=512)
    assert rec_bs512.train_config.beta2 == pytest.approx(0.80, rel=1e-12)

    # WSD schedule clears WSM fields and validates decay fields.
    wsd_rec = ScalingHeuristic(
        lr_schedule="wsd", decay_fraction=0.1, decay_curve="1-sqrt"
    ).recommend(hidden_size=1024, target_flops=3.49e19, seq_len=8192)
    assert wsd_rec.train_config.lr_schedule == "wsd"
    assert wsd_rec.train_config.decay_curve == "1-sqrt"
    assert wsd_rec.train_config.min_lr_ratio == pytest.approx(0.05)
    assert wsd_rec.train_config.decay_steps is not None
    assert wsd_rec.train_config.wsm_window_steps is None
    assert wsd_rec.train_config.wsm_window_fraction is None
    assert wsd_rec.train_config.wsm_merge_mode is None
    assert wsd_rec.train_config.wsm_reproject_hyperball is None
    assert (
        wsd_rec.train_config.warmup_steps + wsd_rec.train_config.decay_steps
        <= wsd_rec.train_config.num_steps
    )
    with pytest.raises(ValueError, match="lr_schedule"):
        ScalingHeuristic(lr_schedule="cosine")
    with pytest.raises(ValueError, match="WSM schedule"):
        ScalingHeuristic(lr_schedule="wsm", min_lr_ratio=0.05)
    with pytest.raises(ValueError, match="WSD schedule"):
        ScalingHeuristic(lr_schedule="wsd", decay_fraction=0.1, wsm_window_fraction=0.2)
    with pytest.raises(ValueError, match="wsm_merge_mode"):
        ScalingHeuristic(lr_schedule="wsm", wsm_merge_mode="cosine")
    with pytest.raises(ValueError, match="warmup_fraction"):
        ScalingHeuristic(warmup_fraction=float("nan"))

    # Tiny-budget 1-step WSD recommendation keeps warmup_steps + decay_steps <= num_steps.
    one_step_wsd = ScalingHeuristic(
        lr_schedule="wsd", warmup_fraction=0.01, decay_fraction=0.1
    ).recommend(hidden_size=256, target_flops=1e12, seq_len=8192)
    assert one_step_wsd.train_config.num_steps == 1
    assert one_step_wsd.train_config.warmup_steps == 0
    assert one_step_wsd.train_config.decay_steps == 1


def _fixed_conv_backward_flop(
    grad_out_shape: list[int],
    x_shape: list[int],
    w_shape: list[int],
    _bias: object,
    _stride: object,
    _padding: object,
    _dilation: object,
    transposed: bool,
    _output_padding: object,
    groups: int,
    output_mask: list[bool],
    out_shape: list[object],
    **_kwargs: object,
) -> int:
    from torch.utils.flop_counter import conv_flop_count, get_shape

    def transpose_nc(shape: list[int]) -> list[int]:
        return [shape[1], shape[0]] + list(shape[2:])

    flop_count = 0
    if output_mask[0]:
        grad_input_shape = get_shape(out_shape[0])
        flop_count += conv_flop_count(
            grad_out_shape, w_shape, grad_input_shape, not transposed
        )
    if output_mask[1]:
        grad_weight_shape = get_shape(out_shape[1])
        if transposed:
            gw_flops = conv_flop_count(
                transpose_nc(grad_out_shape),
                transpose_nc(x_shape),
                transpose_nc(grad_weight_shape),
            )
        else:
            gw_flops = conv_flop_count(
                transpose_nc(x_shape),
                transpose_nc(grad_out_shape),
                transpose_nc(grad_weight_shape),
            )
        flop_count += gw_flops // groups
    return flop_count


def test_reference_model_flop_counter_exact_1x_and_3x_agreement() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from torch.utils.flop_counter import FlopCounterMode

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=128,
        num_hidden_layers=2,
        num_heads=4,
        head_dim=64,
        expand=2,
        d_state=32,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=8,
        num_experts_per_token=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    flops = compute_flops(spec)

    torch.manual_seed(7)
    config = BiMamba2MoeConfig.from_spec(spec)
    model = BiMamba2MoeForMaskedLM(config)
    model.eval()

    # Check exact parameter count correspondence against model state_dict.
    total_actual = sum(p.numel() for p in model.parameters())
    assert total_actual == flops.census.total_params

    batch, seq_len = 2, 32  # exact multiple of chunk_size=16
    tokens = batch * seq_len
    input_ids = torch.randint(5, 10, (batch, seq_len))
    labels = torch.randint(5, 10, (batch, seq_len))

    with FlopCounterMode(display=False) as fc_fwd:
        out = model(input_ids=input_ids, labels=labels)
    measured_fwd = fc_fwd.get_total_flops()
    expected_fwd = tokens * flops.fwd_flops_per_token
    assert measured_fwd == expected_fwd

    model.zero_grad(set_to_none=True)
    custom_map = {torch.ops.aten.convolution_backward: _fixed_conv_backward_flop}
    with FlopCounterMode(display=False, custom_mapping=custom_map) as fc_train:
        out = model(input_ids=input_ids, labels=labels)
        assert out.loss is not None
        out.loss.backward()
    measured_train = fc_train.get_total_flops()
    expected_train = tokens * flops.train_flops_per_token
    assert measured_train == expected_train

    # Explain/verify the single-chunk edge: when seq_len == chunk_size (16 tokens, 1 chunk),
    # state-production feeds an unused final_state so backward omits 2*nheads*d_state*headdim
    # per scan (actual 75,792,384 vs 78,938,112); >=2 chunks (32 tokens) is exact 157,876,224.
    spec_q16 = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=128,
        num_hidden_layers=2,
        num_heads=4,
        head_dim=64,
        expand=2,
        d_state=32,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=8,
        num_experts_per_token=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    flops_q16 = compute_flops(spec_q16)
    assert 16 * flops_q16.train_flops_per_token == 78_938_112
    assert 32 * flops_q16.train_flops_per_token == 157_876_224
    model.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False, custom_mapping=custom_map) as fc_1chunk:
        out_1c = model(input_ids=input_ids[:1, :16], labels=labels[:1, :16])
        assert out_1c.loss is not None
        out_1c.loss.backward()
    assert fc_1chunk.get_total_flops() == 75_792_384


def test_hf_config_is_strictly_architectural_and_model_roundtrips(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=128,
        num_hidden_layers=2,
        num_heads=4,
        head_dim=64,
        expand=2,
        d_state=32,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=8,
        num_experts_per_token=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    config = BiMamba2MoeConfig.from_spec(spec)
    torch.manual_seed(11)
    model = BiMamba2MoeForMaskedLM(config)
    model.eval()

    # Non-zero router bias should survive save_pretrained / from_pretrained.
    with torch.no_grad():
        model.model.layers[0].moe.update_qb_bias(
            torch.linspace(-1.0, 1.0, spec.num_experts)
        )

    save_dir = tmp_path / "hf_bimamba_moe"
    model.save_pretrained(save_dir)

    config_json = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
    forbidden_runtime_keys = {
        "device",
        "backend",
        "kernel",
        "use_triton",
        "dp",
        "cp",
        "ep",
        "fsdp",
        "compile",
    }
    assert forbidden_runtime_keys.isdisjoint(config_json.keys())
    assert config_json["model_type"] == "bimamba2_moe"
    assert config_json["tie_word_embeddings"] is False

    reloaded = transformers.AutoModelForMaskedLM.from_pretrained(save_dir)
    reloaded.eval()
    assert type(reloaded) is BiMamba2MoeForMaskedLM

    input_ids = torch.randint(5, 10, (2, 32))
    labels = torch.randint(5, 10, (2, 32))
    with torch.no_grad():
        out_orig = model(input_ids=input_ids, labels=labels)
        out_reloaded = reloaded(input_ids=input_ids, labels=labels)
    torch.testing.assert_close(out_orig.logits, out_reloaded.logits, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_orig.loss, out_reloaded.loss, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        model.model.layers[0].moe.router_bias,
        reloaded.model.layers[0].moe.router_bias,
        atol=0.0,
        rtol=0.0,
    )


def test_ssd_reference_matches_matrix_interchunk_formulation_fwd_and_bwd() -> None:
    torch = pytest.importorskip("torch")
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
        _segsum,
        ssd_chunk_scan_reference,
    )

    torch.manual_seed(17)
    batch, seq_len, nheads, headdim, ngroups, d_state, chunk_size = (
        2,
        32,
        4,
        16,
        1,
        8,
        16,
    )
    x = torch.randn(batch, seq_len, nheads, headdim, requires_grad=True)
    dt = torch.randn(batch, seq_len, nheads, requires_grad=True)
    A = -torch.exp(torch.rand(nheads)).requires_grad_(True)
    B = torch.randn(batch, seq_len, ngroups, d_state, requires_grad=True)
    C = torch.randn(batch, seq_len, ngroups, d_state, requires_grad=True)
    dt_bias = torch.randn(nheads, requires_grad=True)
    D = torch.randn(nheads, requires_grad=True)
    init_state = torch.randn(batch, nheads, headdim, d_state, requires_grad=True)

    y_ref, final_ref = ssd_chunk_scan_reference(
        x,
        dt,
        A,
        B,
        C,
        chunk_size=chunk_size,
        dt_bias=dt_bias,
        D=D,
        initial_states=init_state,
        return_final_states=True,
    )
    loss_ref = (y_ref**2).sum() + (final_ref**2).sum()
    grads_ref = torch.autograd.grad(loss_ref, (x, dt, A, B, C, dt_bias, D, init_state))

    # Independent matrix-formulation oracle (Dao & Gu 2024 ssd_minimal_discrete).
    dt_eff = torch.nn.functional.softplus(dt + dt_bias)
    n_chunks = seq_len // chunk_size
    r = nheads // ngroups
    X_blk = (x * dt_eff.unsqueeze(-1)).view(
        batch, n_chunks, chunk_size, nheads, headdim
    )
    A_blk = (
        (A.view(1, 1, nheads) * dt_eff)
        .view(batch, n_chunks, chunk_size, nheads)
        .permute(0, 3, 1, 2)
    )
    B_blk = B.repeat_interleave(r, dim=2).view(
        batch, n_chunks, chunk_size, nheads, d_state
    )
    C_blk = C.repeat_interleave(r, dim=2).view(
        batch, n_chunks, chunk_size, nheads, d_state
    )
    A_cs = torch.cumsum(A_blk, dim=-1)
    L_blk = torch.exp(_segsum(A_blk))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C_blk, B_blk, L_blk, X_blk)
    decay_states = torch.exp(A_cs[..., -1:] - A_cs)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B_blk, decay_states, X_blk)
    states_cat = torch.cat([init_state.unsqueeze(1), states], dim=1)
    decay_chunk = torch.exp(_segsum(torch.nn.functional.pad(A_cs[..., -1], (1, 0))))
    new_states = torch.einsum(
        "bhzc,bhcpn->bhzpn", decay_chunk, states_cat.permute(0, 2, 1, 3, 4)
    )
    new_states = new_states.permute(0, 2, 1, 3, 4)
    states_in, final_oracle = new_states[:, :-1], new_states[:, -1]
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C_blk, states_in, torch.exp(A_cs))
    y_oracle = (Y_diag + Y_off).reshape(batch, seq_len, nheads, headdim) + D.view(
        1, 1, nheads, 1
    ) * x
    loss_oracle = (y_oracle**2).sum() + (final_oracle**2).sum()
    grads_oracle = torch.autograd.grad(
        loss_oracle, (x, dt, A, B, C, dt_bias, D, init_state)
    )

    torch.testing.assert_close(y_ref, y_oracle, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(final_ref, final_oracle, atol=1e-5, rtol=1e-5)
    for g_ref, g_ora in zip(grads_ref, grads_oracle, strict=True):
        torch.testing.assert_close(g_ref, g_ora, atol=1e-4, rtol=1e-4)


def test_bf16_cross_entropy_casts_logits_to_fp32_without_sum_quantization() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.nn.functional as F

    from marin_dna.backends.engine import BiMamba2MoeRuntime
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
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
        initializer_range=0.02,
    )
    torch.manual_seed(0)
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec)).to(
        dtype=torch.bfloat16
    )
    ids = torch.randint(5, 10, (4, 256))
    lbl = torch.randint(5, 10, (4, 256))

    out_hf = model(ids, labels=lbl)
    assert out_hf.loss is not None
    assert out_hf.logits.dtype == torch.bfloat16
    assert out_hf.loss.dtype == torch.float32

    runtime = BiMamba2MoeRuntime(model)
    out_rt = runtime(ids, labels=lbl)
    assert out_rt.loss is not None
    assert out_rt.loss.dtype == torch.float32

    expected_fp32 = F.cross_entropy(
        out_rt.logits.float().reshape(-1, spec.vocab_size),
        lbl.reshape(-1),
        ignore_index=-100,
    )
    assert out_rt.loss.item() == pytest.approx(expected_fp32.item(), abs=1e-6)

    bf16_sum = F.cross_entropy(
        out_rt.logits.reshape(-1, spec.vocab_size),
        lbl.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    assert bf16_sum.dtype == torch.bfloat16
    assert (
        abs((bf16_sum.float() / float(lbl.numel())).item() - expected_fp32.item())
        > 1e-3
    )


def test_hf_activation_checkpointing_backward_populates_grads() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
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
    torch.manual_seed(3)
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    model.train()
    model.activation_checkpointing_enable()
    assert model.model.gradient_checkpointing is True

    ids = torch.randint(5, 10, (1, 32))
    lbl = torch.randint(5, 10, (1, 32))
    out = model(ids, labels=lbl)
    assert out.loss is not None
    out.loss.backward()
    assert model.model.embed_tokens.weight.grad is not None
    assert model.model.layers[0].mamba_fwd.in_proj.weight.grad is not None


def test_scaling_recipe_invariants_width_scaled_init_conv_fixed_and_dff64(
    tmp_path: Path,
) -> None:
    from marin_dna.models.bimamba_moe.spec import (
        DEFAULT_CONV_INITIALIZER_RANGE,
        default_initializer_range,
        default_moe_intermediate_size,
    )

    # Routed expert width rounds to multiples of 64: d_ff == d // 2 without sawtooth jump.
    # BiMamba2MoeSpec defaults remain 0.5 / sqrt(d); ScalingHeuristic applies init_scale_mult
    # while holding conv_initializer_range fixed at 0.02.
    heuristic = ScalingHeuristic()
    for d in (256, 384, 512, 640, 768, 896, 1024):
        assert default_moe_intermediate_size(d) == d // 2
        assert default_initializer_range(d) == pytest.approx(
            0.5 / math.sqrt(d), rel=1e-12
        )
        raw_spec = BiMamba2MoeSpec(
            hidden_size=d,
            num_hidden_layers=2,
            num_heads=(2 * d) // 64,
            moe_intermediate_size=default_moe_intermediate_size(d),
            shared_expert_intermediate_size=d,
        )
        assert raw_spec.initializer_range == pytest.approx(
            0.5 / math.sqrt(d), rel=1e-12
        )
        assert raw_spec.conv_initializer_range == pytest.approx(
            DEFAULT_CONV_INITIALIZER_RANGE, rel=1e-12
        )
        spec = heuristic.build_model_spec(d)
        assert spec.moe_intermediate_size == d // 2
        assert spec.initializer_range == pytest.approx(
            heuristic.init_scale_mult * 0.5 / math.sqrt(d), rel=1e-12
        )
        assert spec.conv_initializer_range == pytest.approx(
            DEFAULT_CONV_INITIALIZER_RANGE, rel=1e-12
        )

    # Explicit initializer overrides are honored.
    override_spec = BiMamba2MoeSpec(
        hidden_size=384,
        num_hidden_layers=2,
        num_heads=12,
        moe_intermediate_size=192,
        shared_expert_intermediate_size=384,
        initializer_range=0.031,
        conv_initializer_range=0.015,
    )
    assert override_spec.initializer_range == pytest.approx(0.031)
    assert override_spec.conv_initializer_range == pytest.approx(0.015)

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

    # Verify empirical init std scales as 0.5 / sqrt(d) for linears/embeddings/experts,
    # while conv1d.weight remains fixed at 0.02 across widths.
    for d, nheads in ((256, 8), (1024, 32)):
        spec = BiMamba2MoeSpec(
            vocab_size=64,
            hidden_size=d,
            num_hidden_layers=1,
            num_heads=nheads,
            head_dim=64,
            expand=2,
            d_state=64,
            ngroups=1,
            d_conv=4,
            chunk_size=64,
            num_experts=16,
            num_experts_per_token=2,
            moe_intermediate_size=default_moe_intermediate_size(d),
            shared_expert_intermediate_size=d,
        )
        torch.manual_seed(123)
        cfg = BiMamba2MoeConfig.from_spec(spec)
        model = BiMamba2MoeForMaskedLM(cfg)
        expected_std = default_initializer_range(d)

        assert float(model.model.embed_tokens.weight.detach().std()) == pytest.approx(
            expected_std, rel=0.08
        )
        assert float(
            model.model.layers[0].mamba_fwd.in_proj.weight.detach().std()
        ) == pytest.approx(expected_std, rel=0.05)
        assert float(
            model.model.layers[0].moe.experts.gate_proj.detach().std()
        ) == pytest.approx(expected_std, rel=0.05)
        assert float(model.lm_head.weight.detach().std()) == pytest.approx(
            expected_std, rel=0.08
        )
        assert float(
            model.model.layers[0].mamba_fwd.conv1d.weight.detach().std()
        ) == pytest.approx(0.02, rel=0.10)

    # HF save/reload preserves both initializer_range and conv_initializer_range.
    save_dir = tmp_path / "hf_init_override"
    model_ov = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(override_spec))
    model_ov.save_pretrained(save_dir)
    reloaded = transformers.AutoModelForMaskedLM.from_pretrained(save_dir)
    assert reloaded.config.initializer_range == pytest.approx(0.031)
    assert reloaded.config.conv_initializer_range == pytest.approx(0.015)


def test_valid_prefix_involution_roundtrip_and_mask_validation() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
        BiMamba2MoeForMaskedLM,
        validate_and_build_local_valid_prefix_plan,
    )

    # All-ones masks take the zero-overhead unpadded fast path (None plan).
    assert (
        validate_and_build_local_valid_prefix_plan(
            torch.ones((3, 16), dtype=torch.bool)
        )
        is None
    )
    assert (
        validate_and_build_local_valid_prefix_plan(
            torch.ones((3, 16), dtype=torch.long)
        )
        is None
    )

    # Mixed valid lengths including n_b=0, n_b=1, interior, and full n_b=P.
    seq_len = 16
    valid_lengths = [0, 1, 5, 11, seq_len]
    mask = torch.zeros((len(valid_lengths), seq_len), dtype=torch.bool)
    for b, n_b in enumerate(valid_lengths):
        mask[b, :n_b] = True

    plan = validate_and_build_local_valid_prefix_plan(mask)
    assert plan is not None

    torch.manual_seed(7)
    x = torch.randn(len(valid_lengths), seq_len, 12, requires_grad=True)
    y = plan.apply(x)

    # Exact prefix reversal + fixed trailing pad.
    expected = x.detach().clone()
    for b, n_b in enumerate(valid_lengths):
        if n_b > 0:
            expected[b, :n_b] = torch.flip(x.detach()[b, :n_b], dims=(0,))
    assert torch.equal(y.detach(), expected)

    # Bitwise involution round-trip in both forward and backward.
    rt = plan.apply(y)
    assert torch.equal(rt.detach(), x.detach())
    grad_out = torch.randn_like(x)
    rt.backward(grad_out)
    assert x.grad is not None
    assert torch.equal(x.grad, grad_out)

    # Fail-fast mask validation: left-padded, non-contiguous, non-binary, shape mismatch.
    for bad_mask in (
        torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
        torch.tensor([[1, 0, 1, 0]], dtype=torch.long),
        torch.tensor([[1, 1, 1, 1], [1, 1, 0, 1]], dtype=torch.bool),
    ):
        with pytest.raises(ValueError, match="contiguous right-padding"):
            validate_and_build_local_valid_prefix_plan(bad_mask)

    for bad_val_mask in (
        torch.tensor([[1, 2, 0, 0]], dtype=torch.long),
        torch.tensor([[1, -1, 0, 0]], dtype=torch.long),
    ):
        with pytest.raises(ValueError, match="boolean or 0/1"):
            validate_and_build_local_valid_prefix_plan(bad_val_mask)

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
        chunk_size=8,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    with pytest.raises(ValueError, match="must match input_ids shape"):
        model(
            torch.randint(5, 10, (2, 8)),
            attention_mask=torch.ones((2, 6), dtype=torch.bool),
        )


def test_bimamba_moe_unpadded_fast_path_and_fixed_shape_right_pad_isolation() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.nn.functional as F

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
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
            chunk_size=8,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
        )
        torch.manual_seed(101)
        model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        # Populate non-zero conv1d biases so any padding leak into mamba_rev is amplified.
        with torch.no_grad():
            for layer in model.model.layers:
                assert layer.mamba_fwd.conv1d.bias is not None
                assert layer.mamba_rev.conv1d.bias is not None
                layer.mamba_fwd.conv1d.bias.normal_(mean=0.0, std=0.25)
                layer.mamba_rev.conv1d.bias.normal_(mean=0.0, std=0.25)

        # 1. Unpadded fast path: attention_mask=None vs all-ones (bool/long) are bitwise identical.
        ids_full = torch.randint(5, 10, (2, 16), dtype=torch.long)
        lbl_full = torch.full_like(ids_full, MLM_IGNORE_INDEX)
        lbl_full[:, ::3] = ids_full[:, ::3]

        def _run_and_capture(
            ids: torch.Tensor, mask: torch.Tensor | None, labels: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
            model.zero_grad(set_to_none=True)
            out = model(ids, attention_mask=mask, labels=labels, return_dict=True)
            assert out.loss is not None
            out.loss.backward()
            grads = {
                n: p.grad.detach().clone()
                for n, p in model.named_parameters()
                if p.grad is not None
            }
            return out.logits.detach().clone(), out.loss.detach().clone(), grads

        logits_none, loss_none, grads_none = _run_and_capture(ids_full, None, lbl_full)
        for all_ones in (
            torch.ones_like(ids_full, dtype=torch.bool),
            torch.ones_like(ids_full, dtype=torch.long),
        ):
            logits_m, loss_m, grads_m = _run_and_capture(ids_full, all_ones, lbl_full)
            assert torch.equal(logits_m, logits_none)
            assert torch.equal(loss_m, loss_none)
            for name, g_ref in grads_none.items():
                assert torch.equal(grads_m[name], g_ref), f"grad mismatch on {name}"

        # 2. Fixed-shape right-pad isolation (including under HF gradient checkpointing).
        batch_size, seq_len, n0 = 3, 32, 13
        ids_a = torch.full((batch_size, seq_len), PAD_TOKEN_ID, dtype=torch.long)
        ids_a[0, :n0] = torch.randint(5, 10, (n0,), dtype=torch.long)
        ids_a[1, :21] = torch.randint(5, 10, (21,), dtype=torch.long)
        mask_a = torch.zeros((batch_size, seq_len), dtype=torch.bool)
        mask_a[0, :n0] = True
        mask_a[1, :21] = True  # sample 2 has n_2 = 0 (all pad)

        # Mutate trailing pad IDs on sample 0 AND mutate other samples' valid lengths/IDs.
        ids_b = ids_a.clone()
        ids_b[0, n0:] = torch.randint(5, 10, (seq_len - n0,), dtype=torch.long)
        ids_b[1, :] = torch.randint(5, 10, (seq_len,), dtype=torch.long)
        ids_b[2, :] = torch.randint(5, 10, (seq_len,), dtype=torch.long)
        mask_b = torch.zeros((batch_size, seq_len), dtype=torch.bool)
        mask_b[0, :n0] = True
        mask_b[1, :7] = True
        mask_b[2, :] = True

        lbl_sample0 = torch.full(
            (batch_size, seq_len), MLM_IGNORE_INDEX, dtype=torch.long
        )
        lbl_sample0[0, :n0] = ids_a[0, :n0]

        for use_ckpt in (False, True):
            if use_ckpt:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            else:
                model.gradient_checkpointing_disable()
            model.train(use_ckpt)
            logits_a, loss_a, grads_a = _run_and_capture(ids_a, mask_a, lbl_sample0)
            logits_b, loss_b, grads_b = _run_and_capture(ids_b, mask_b, lbl_sample0)

            assert torch.equal(logits_a[0, :n0], logits_b[0, :n0])
            ce_a = F.cross_entropy(
                logits_a[0, :n0].float(), lbl_sample0[0, :n0], reduction="none"
            )
            ce_b = F.cross_entropy(
                logits_b[0, :n0].float(), lbl_sample0[0, :n0], reduction="none"
            )
            assert torch.equal(ce_a, ce_b)
            assert torch.equal(loss_a, loss_b)
            for name, g_a in grads_a.items():
                assert torch.equal(grads_b[name], g_a), (
                    f"grad diff on {name} (ckpt={use_ckpt})"
                )
    finally:
        torch.use_deterministic_algorithms(prev_det)


def test_bimamba_moe_varying_padded_length_invariance_fp32() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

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
        chunk_size=16,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    torch.manual_seed(202)
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    with torch.no_grad():
        for layer in model.model.layers:
            assert layer.mamba_fwd.conv1d.bias is not None
            assert layer.mamba_rev.conv1d.bias is not None
            layer.mamba_fwd.conv1d.bias.normal_(mean=0.0, std=0.25)
            layer.mamba_rev.conv1d.bias.normal_(mean=0.0, std=0.25)

    n_valid = 19
    base_ids = torch.randint(5, 10, (1, n_valid), dtype=torch.long)
    base_lbl = base_ids.clone()

    model.zero_grad(set_to_none=True)
    ref_out = model(base_ids, attention_mask=None, labels=base_lbl, return_dict=True)
    assert ref_out.loss is not None
    ref_out.loss.backward()
    ref_logits = ref_out.logits.detach().clone()
    ref_loss = ref_out.loss.detach().clone()
    ref_grads = {
        n: p.grad.detach().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }

    for padded_len in (24, 32, 64):
        pad_ids = torch.full((1, padded_len), PAD_TOKEN_ID, dtype=torch.long)
        pad_ids[:, :n_valid] = base_ids
        pad_lbl = torch.full((1, padded_len), MLM_IGNORE_INDEX, dtype=torch.long)
        pad_lbl[:, :n_valid] = base_lbl
        pad_mask = torch.zeros((1, padded_len), dtype=torch.bool)
        pad_mask[:, :n_valid] = True

        model.zero_grad(set_to_none=True)
        out = model(pad_ids, attention_mask=pad_mask, labels=pad_lbl, return_dict=True)
        assert out.loss is not None
        out.loss.backward()

        torch.testing.assert_close(
            out.logits[:, :n_valid].detach(), ref_logits, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(out.loss.detach(), ref_loss, atol=1e-5, rtol=1e-5)
        for name, g_ref in ref_grads.items():
            param = dict(model.named_parameters())[name]
            assert param.grad is not None
            torch.testing.assert_close(param.grad, g_ref, atol=1e-5, rtol=1e-5)

    # Also verify promoter-scale 600 bp window at chunk_size=128 across P in {600, 640, 1024}.
    spec_128 = BiMamba2MoeSpec(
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
    torch.manual_seed(303)
    model_128 = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec_128))
    model_128.eval()
    with torch.no_grad():
        for layer in model_128.model.layers:
            assert layer.mamba_fwd.conv1d.bias is not None
            assert layer.mamba_rev.conv1d.bias is not None
            layer.mamba_fwd.conv1d.bias.normal_(mean=0.0, std=0.25)
            layer.mamba_rev.conv1d.bias.normal_(mean=0.0, std=0.25)

        ids_600 = torch.randint(5, 10, (1, 600), dtype=torch.long)
        lbl_600 = ids_600.clone()
        out_600 = model_128(
            ids_600, attention_mask=None, labels=lbl_600, return_dict=True
        )
        assert out_600.loss is not None
        for padded_len in (640, 1024):
            p_ids = torch.full((1, padded_len), PAD_TOKEN_ID, dtype=torch.long)
            p_ids[:, :600] = ids_600
            p_lbl = torch.full((1, padded_len), MLM_IGNORE_INDEX, dtype=torch.long)
            p_lbl[:, :600] = lbl_600
            p_mask = torch.zeros((1, padded_len), dtype=torch.bool)
            p_mask[:, :600] = True
            p_out = model_128(
                p_ids, attention_mask=p_mask, labels=p_lbl, return_dict=True
            )
            assert p_out.loss is not None
            torch.testing.assert_close(
                p_out.logits[:, :600], out_600.logits, atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(p_out.loss, out_600.loss, atol=1e-5, rtol=1e-5)
