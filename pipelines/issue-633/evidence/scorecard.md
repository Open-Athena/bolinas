| # | Check | Status | Summary |
| --- | --- | --- | --- |
| 1.1 | Loss at initialization | PASS | d384=4.2401, d1024=4.3074, abs_diff=0.0674 (theory=4.2839), finite=True |
| 1.2 | Input-independent & i.i.d. noise floor | PASS | const=1.4221 (H=1.3862); iid_mask=1.3913, iid_nonmask=1.0824, iid_all=1.3295 |
| 1.3 | Single-batch overfit (MuonH / AdamH) | PASS | full_mask_muonh:step=29/ce=0.0189/acc=100.00%; full_mask_adamh:step=35/ce=0.0154/acc=100.00%; bert801010_muonh:step=30/ce=0.0405/acc=100.00%; bert801010_adamh:step=40/ce=0.0312/acc=99.66% |
| 1.4 | Backprop isolation & param liveness | PASS | iso_unpad=0.0e+00, iso_pad=0.0e+00, muonh_live=103/103 (exp_grad=3072/3072, exp_chg=3072/3072), adamh_live=103/103 (exp_grad=3072/3072, exp_chg=3072/3072) |
| 1.5 | Pre-model batch audit | PASS | mask=15.00%, 80/10/10=79.98/9.98/10.04%, rc=48.53%, max_stratum_diff=0.02pp, dupes=0 |
| 2.1 | Left vs. right directional probe + ablation | FAIL | L=99.61% (no_fwd=26.17%, no_rev=73.44%); R=100.00% (no_rev=25.39%, no_fwd=100.00%); grad_ratio=1.196 |
| 2.2 | Inter-chunk state passing (d = 192) | PASS | L=100.00% (ce=0.0004, step=100); R=100.00% (ce=0.0003, step=100) |
| 2.3 | Real-DNA directional ablation | PASS | full=1.2335, no_fwd=1.2959 (+0.0624), no_rev=1.2992 (+0.0657), abs_diff=0.0033 |
| 3.1 | QB routing health (MuonH / AdamH) | FAIL | MuonH(pass=False): dead=0, load=3.685, H=0.9819, bstd=1.923, drift=2.50e-06; AdamH(pass=False): dead=0, load=12.586, H=0.9724, bstd=2.710, drift=3.04e-06 |
| 3.2 | Frozen-router control | FAIL | CE_learned=1.233471, CE_frozen=1.234130, delta=-0.000659 |
| 4.1 | Dumb Markov baselines vs. short run | PASS | all_10_1: model=1.2335 vs best 6mer=1.3696 (gain=+0.1361); mask_10_1: model=1.2904 vs best 6mer=1.3696 (gain=+0.0792) |
| 4.2 | RC symmetry (decontam-v1) | PASS | all: 1.23347/1.23346 (/Δ/=0.00001, r=0.96775); short: /Δ/=0.00011 (r=0.97009); near8k: /Δ/=0.00002 (r=0.96727) |
| 4.3 | Softmask 10:1 mixed-case effect | PASS | t*=22 (crossed=True): rw=0.1 gap=+1.2512 (U=0.1739, L=1.4250); rw=1.0 gap=+0.0117; max_log_err=1.32e-07 |
| 4.4 | <stitch>, <eos>, and N boundary sanity | PASS | stitch_ratio=0.984x, eos_ratio=0.989x, n_ratio=0.989x, special_prob=3.55e-04, nan_inf=0 |
