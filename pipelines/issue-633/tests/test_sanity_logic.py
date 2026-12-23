"""Pure-logic unit tests for the Issue #633 sanity-check harness (no GPU required)."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from marin_dna.models.bimamba_moe.tokenization import (
    BASE_A_ID,
    BASE_C_ID,
    BASE_G_ID,
    BASE_N_ID,
    BASE_T_ID,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    MLM_IGNORE_INDEX,
    STITCH_TOKEN_ID,
)

from sanity_checks.config import (
    REF_HIDDEN_SIZE,
    STRATUM_EXPECTS_LOWERCASE,
    CheckReceipt,
    build_model_spec,
)
from sanity_checks.dna_checks import (
    EmpiricalKmerMarkov,
    StreamingPearson,
    _dilate_mask_1d,
    evaluate_check_4_4_pass,
    mirror_masked_window_rc,
)
from sanity_checks.moe_runs import summarize_qb_tail
from sanity_checks.plumbing import (
    audit_batch_statistics,
    check_stratum_lowercase_split,
    compute_unigram_entropy_nats,
)
from sanity_checks.scorecard import (
    build_scorecard_summary,
    compute_check_3_2_receipt,
    compute_check_4_1_receipt,
    write_receipt,
)
from sanity_checks.ssm_probes import generate_directional_cue_batch


def test_mirror_masked_window_rc_preserves_mask_and_complements_labels() -> None:
    ids = np.array([BASE_A_ID, MASK_TOKEN_ID, BASE_C_ID, STITCH_TOKEN_ID, BASE_N_ID, EOS_TOKEN_ID, BASE_G_ID, BASE_T_ID], dtype=np.int64)
    lbl = np.array([MLM_IGNORE_INDEX, BASE_T_ID, MLM_IGNORE_INDEX, MLM_IGNORE_INDEX, BASE_N_ID, MLM_IGNORE_INDEX, BASE_G_ID, MLM_IGNORE_INDEX], dtype=np.int64)
    low = np.array([True, False, True, False, False, False, True, False], dtype=bool)

    r_ids, r_lbl, r_low = mirror_masked_window_rc(ids, lbl, low)

    assert r_ids.tolist() == [
        BASE_A_ID,
        BASE_C_ID,
        EOS_TOKEN_ID,
        BASE_N_ID,
        STITCH_TOKEN_ID,
        BASE_G_ID,
        MASK_TOKEN_ID,
        BASE_T_ID,
    ]
    assert r_lbl.tolist() == [
        MLM_IGNORE_INDEX,
        BASE_C_ID,
        MLM_IGNORE_INDEX,
        BASE_N_ID,
        MLM_IGNORE_INDEX,
        MLM_IGNORE_INDEX,
        BASE_A_ID,
        MLM_IGNORE_INDEX,
    ]
    assert r_low.tolist() == low[::-1].tolist()

    # Involution check: applying twice recovers exact originals.
    ids2, lbl2, low2 = mirror_masked_window_rc(r_ids, r_lbl, r_low)
    assert np.array_equal(ids2, ids)
    assert np.array_equal(lbl2, lbl)
    assert np.array_equal(low2, low)


def test_empirical_kmer_markov_periodic_and_backoff() -> None:
    # Repeated 2-mer "AC" followed by distinct bases (A, G, T) so:
    #   1-mer < 3-mer (distinguishes non-AC contexts) < 6-mer (uniquely predicts base after AC).
    motif = np.array(
        [
            BASE_A_ID, BASE_C_ID, BASE_A_ID,
            BASE_G_ID, BASE_A_ID, BASE_C_ID,
            BASE_G_ID, BASE_T_ID, BASE_A_ID,
            BASE_C_ID, BASE_T_ID, BASE_T_ID,
        ],
        dtype=np.int64,
    )
    seq = np.tile(motif, 200)
    m1 = EmpiricalKmerMarkov(order=0, alpha=0.5)
    m3 = EmpiricalKmerMarkov(order=2, alpha=0.5)
    m6 = EmpiricalKmerMarkov(order=5, alpha=0.5)
    for m in (m1, m3, m6):
        m.update(seq)
        m.finalize()

    # Insert an N to trigger backoff; score pos=0 (start backoff), pos=22 (N backoff),
    # and ambiguous AC->{A,G,T} positions (14, 18, 26, 30, 34, 42).
    test_seq = seq[:60].copy()
    test_seq[20] = BASE_N_ID
    inp = test_seq.copy()
    lbl = np.full_like(test_seq, MLM_IGNORE_INDEX)
    for pos in (0, 14, 18, 22, 26, 30, 34, 42):
        lbl[pos] = test_seq[pos]
        inp[pos] = MASK_TOKEN_ID
    low = np.zeros_like(test_seq, dtype=bool)

    ce1 = m1.score_window(test_seq, inp, lbl, low, repeat_weight=0.1, unigram_fallback=m1)
    ce3 = m3.score_window(test_seq, inp, lbl, low, repeat_weight=0.1, unigram_fallback=m1)
    ce6 = m6.score_window(test_seq, inp, lbl, low, repeat_weight=0.1, unigram_fallback=m1)
    assert ce1[0] / ce1[1] > ce3[0] / ce3[1] > ce6[0] / ce6[1]
    assert ce1[4] / ce1[5] == pytest.approx(ce1[0] / ce1[1])
    assert math.isfinite(ce6[0] / ce6[1])


def test_audit_batch_statistics_debiases_collisions_and_flags_dupes() -> None:
    rng = np.random.default_rng(7)
    bsz, seq_len = 200, 1024
    raw = rng.integers(BASE_A_ID, BASE_T_ID + 1, size=(bsz, seq_len), dtype=np.int64)
    lbl = np.full_like(raw, MLM_IGNORE_INDEX)
    inp = raw.copy()
    mask_draw = rng.random((bsz, seq_len)) < 0.15
    lbl[mask_draw] = raw[mask_draw]
    act = rng.random((bsz, seq_len))
    inp[mask_draw & (act < 0.80)] = MASK_TOKEN_ID
    rand_pos = mask_draw & (act >= 0.80) & (act < 0.90)
    inp[rand_pos] = rng.integers(BASE_A_ID, BASE_T_ID + 1, size=int(rand_pos.sum()), dtype=np.int64)
    low = np.zeros((bsz, seq_len), dtype=bool)
    low[:, :100] = True
    rc = np.zeros(bsz, dtype=bool)
    rc[:100] = True

    strata = ["s_a" if i < 100 else "s_b" for i in range(bsz)]
    wids = list(range(bsz))
    wids[5] = wids[4]  # inject one duplicate (s_a, 4)

    res = audit_batch_statistics(
        input_ids_list=[inp],
        labels_list=[lbl],
        is_lowercase_list=[low],
        is_rc_list=[rc],
        stratum_list=strata,
        window_id_list=wids,
        expected_stratum_shares={"s_a": 0.5, "s_b": 0.5},
    )
    assert res["duplicate_stratum_window_keys"] == 1
    assert res["bad_special_in_labels"] == 0
    assert res["reserved_in_inputs"] == 0
    assert abs(res["mask_rate"] - 0.15) < 0.005
    assert abs(res["action_mask_rate"] - 0.80) < 0.01
    assert abs(res["action_random_rate_debiased"] - 0.10) < 0.01
    assert abs(res["action_unchanged_rate_debiased"] - 0.10) < 0.01
    assert res["rc_rate"] == pytest.approx(0.5)
    assert res["per_stratum_lowercase_rate"]["s_a"] == pytest.approx(100 / seq_len)


def test_compute_unigram_entropy_nats_uniform_acgt() -> None:
    lbl = np.array([BASE_A_ID, BASE_C_ID, BASE_G_ID, BASE_T_ID, MLM_IGNORE_INDEX] * 10, dtype=np.int64)
    h, dist = compute_unigram_entropy_nats(lbl)
    assert h == pytest.approx(math.log(4.0))
    assert dist[BASE_A_ID] == pytest.approx(0.25)


def test_generate_directional_cue_batch_exact_offset_and_chunk_cross() -> None:
    rng = np.random.default_rng(123)
    for direction, sign in (("left", -1), ("right", +1)):
        ids, lbl = generate_directional_cue_batch(
            rng=rng,
            batch_size=32,
            seq_len=512,
            separation=192,
            direction=direction,
        )
        for b in range(32):
            pos = np.nonzero(lbl[b] != MLM_IGNORE_INDEX)[0]
            assert pos.size == 1
            t = int(pos[0])
            cue = t + sign * 192
            beacon = cue + sign
            assert 0 <= cue < 512
            assert 0 <= beacon < 512
            assert t // 128 != cue // 128  # strictly crosses SSD chunk boundary
            assert ids[b, t] == MASK_TOKEN_ID
            assert ids[b, beacon] == BASE_N_ID
            assert int((ids[b] == BASE_N_ID).sum()) == 1  # unique deterministic beacon
            assert lbl[b, t] == ids[b, cue]


def test_summarize_qb_tail_detects_single_layer_violation() -> None:
    def _make_step(step: int, dead_l2: int = 0, load_l1: float = 1.5, drift: float = 1e-6) -> dict:
        layers = [
            {
                "layer": float(i),
                "dead_experts": float(dead_l2 if (i == 2 and step == 95) else 0),
                "max_load_ratio": load_l1 if (i == 1 and step == 99) else 1.4,
                "entropy_norm": 0.98,
                "bias_std": 0.6,
                "router_grad_norm": 0.1,
                "router_grad_finite": 1.0,
            }
            for i in range(4)
        ]
        return {"step": step, "hyperball_max_drift": drift, "layers": layers}

    clean = summarize_qb_tail([_make_step(s) for s in range(100)], tail_steps=100, num_layers=4)
    assert clean["passed"] is True

    bad_dead = summarize_qb_tail([_make_step(s, dead_l2=1) for s in range(100)], tail_steps=100, num_layers=4)
    assert bad_dead["passed"] is False
    assert bad_dead["checks"]["zero_dead_experts"] is False

    bad_load = summarize_qb_tail([_make_step(s, load_l1=2.05) for s in range(100)], tail_steps=100, num_layers=4)
    assert bad_load["passed"] is False
    assert bad_load["checks"]["max_load_ratio_ok"] is False


def test_check_3_2_and_4_1_boundaries_and_scorecard(tmp_path: Path) -> None:
    v_learned = {"phase1_loss": 1.198, "phase1_loss_unweighted": 1.185, "per_stratum_loss": {"a": 1.198}}
    v_frozen = {"phase1_loss": 1.200, "phase1_loss_unweighted": 1.188, "per_stratum_loss": {"a": 1.200}}
    assert compute_check_3_2_receipt(v_learned, v_frozen).passed is True
    v_frozen_close = {"phase1_loss": 1.1999, "phase1_loss_unweighted": 1.188, "per_stratum_loss": {"a": 1.1999}}
    assert compute_check_3_2_receipt(v_learned, v_frozen_close).passed is False

    kmers = {
        "1mer": {"all_10_1": 1.38, "mask_only_10_1": 1.38},
        "6mer": {"all_10_1": 1.25, "mask_only_10_1": 1.28},
    }
    assert compute_check_4_1_receipt({"all_10_1": 1.22, "mask_only_10_1": 1.25}, kmers).passed is True
    assert compute_check_4_1_receipt({"all_10_1": 1.24, "mask_only_10_1": 1.25}, kmers).passed is False

    write_receipt(CheckReceipt("1.1", "Init", True, "ok", {}, {}), tmp_path)
    sc = build_scorecard_summary(tmp_path)
    assert sc["total_present"] == 1
    assert sc["passed_count"] == 1
    assert len(sc["missing_ids"]) == 13


def test_dilate_mask_1d_exact_inclusive_radius() -> None:
    mask = np.zeros((1, 10), dtype=bool)
    mask[0, 5] = True
    dil = _dilate_mask_1d(mask, 2)
    assert np.nonzero(dil[0])[0].tolist() == [3, 4, 5, 6, 7]


def test_streaming_pearson_matches_numpy_per_slice_and_handles_constant() -> None:
    rng = np.random.default_rng(99)
    x_short = rng.uniform(0.0, 1.0, size=128)
    y_short = 0.85 * x_short + 0.15 * rng.uniform(0.0, 1.0, size=128)
    x_nf = rng.uniform(0.0, 1.0, size=256)
    y_nf = -0.5 * x_nf + 0.5 * rng.uniform(0.0, 1.0, size=256)

    acc_all = StreamingPearson()
    acc_short = StreamingPearson()
    acc_nf = StreamingPearson()

    # Feed in multiple chunks to verify streaming invariance.
    for s0, s1 in ((0, 40), (40, 128)):
        tx, ty = torch.tensor(x_short[s0:s1]), torch.tensor(y_short[s0:s1])
        acc_short.update(tx, ty)
        acc_all.update(tx, ty)
    for s0, s1 in ((0, 100), (100, 256)):
        tx, ty = torch.tensor(x_nf[s0:s1]), torch.tensor(y_nf[s0:s1])
        acc_nf.update(tx, ty)
        acc_all.update(tx, ty)

    assert acc_short.value() == pytest.approx(float(np.corrcoef(x_short, y_short)[0, 1]), abs=1e-12)
    assert acc_nf.value() == pytest.approx(float(np.corrcoef(x_nf, y_nf)[0, 1]), abs=1e-12)
    x_all = np.concatenate([x_short, x_nf])
    y_all = np.concatenate([y_short, y_nf])
    assert acc_all.value() == pytest.approx(float(np.corrcoef(x_all, y_all)[0, 1]), abs=1e-12)

    const = StreamingPearson()
    const.update(torch.full((16,), 0.25), torch.linspace(0.0, 1.0, 16))
    assert const.value() == 0.0


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, True),
        ({"near_stitch_count": 0}, False),
        ({"near_eos_count": 0}, False),
        ({"nan_inf_count": 1}, False),
        ({"stitch_ratio": 1.51}, False),
        ({"eos_ratio": 1.51}, False),
        ({"mean_special_prob": 1.01e-3}, False),
    ],
)
def test_evaluate_check_4_4_pass_rejects_vacuous_delimiters_and_violations(
    overrides: dict[str, int | float],
    expected: bool,
) -> None:
    kwargs: dict[str, int | float] = {
        "nan_inf_count": 0,
        "near_stitch_count": 100,
        "near_eos_count": 100,
        "stitch_ratio": 1.0,
        "eos_ratio": 1.0,
        "mean_special_prob": 3e-4,
    }
    kwargs.update(overrides)
    assert (
        evaluate_check_4_4_pass(
            nan_inf_count=int(kwargs["nan_inf_count"]),
            near_stitch_count=int(kwargs["near_stitch_count"]),
            near_eos_count=int(kwargs["near_eos_count"]),
            stitch_ratio=float(kwargs["stitch_ratio"]),
            eos_ratio=float(kwargs["eos_ratio"]),
            mean_special_prob=float(kwargs["mean_special_prob"]),
        )
        is expected
    )


def test_directional_cue_beacon_left_right_mirror_symmetry_and_l1_spec() -> None:
    spec_l1 = replace(build_model_spec(REF_HIDDEN_SIZE), num_hidden_layers=1)
    assert spec_l1.num_hidden_layers == 1
    assert spec_l1.hidden_size == REF_HIDDEN_SIZE

    ids_l, lbl_l = generate_directional_cue_batch(
        rng=np.random.default_rng(77),
        batch_size=16,
        seq_len=512,
        separation=32,
        direction="left",
    )
    ids_r, lbl_r = generate_directional_cue_batch(
        rng=np.random.default_rng(77),
        batch_size=16,
        seq_len=512,
        separation=32,
        direction="right",
    )
    for b in range(16):
        tl = int(np.nonzero(lbl_l[b] != MLM_IGNORE_INDEX)[0][0])
        tr = int(np.nonzero(lbl_r[b] != MLM_IGNORE_INDEX)[0][0])
        assert tl == tr
        # Both place N beacon strictly 1 bp further away than the cue base.
        assert ids_l[b, tl - 32 - 1] == BASE_N_ID
        assert ids_l[b, tl - 32] == lbl_l[b, tl]
        assert ids_r[b, tr + 32 + 1] == BASE_N_ID
        assert ids_r[b, tr + 32] == lbl_r[b, tr]
        assert int((ids_l[b] == BASE_N_ID).sum()) == 1
        assert int((ids_r[b] == BASE_N_ID).sum()) == 1


def test_check_stratum_lowercase_split_enforces_exact_repeat_strata() -> None:
    valid_rates = {
        s: (0.23 if expects else 0.0) for s, expects in STRATUM_EXPECTS_LOWERCASE.items()
    }
    assert check_stratum_lowercase_split(valid_rates, STRATUM_EXPECTS_LOWERCASE) is True

    unexpected_lower = dict(valid_rates)
    unexpected_lower["promoters"] = 0.001
    assert check_stratum_lowercase_split(unexpected_lower, STRATUM_EXPECTS_LOWERCASE) is False

    missing_lower = dict(valid_rates)
    missing_lower["eukaryotic_genic_windows"] = 0.0
    assert check_stratum_lowercase_split(missing_lower, STRATUM_EXPECTS_LOWERCASE) is False
