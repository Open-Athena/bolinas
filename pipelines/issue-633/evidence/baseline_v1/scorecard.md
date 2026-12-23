| # | Check | Status | Summary |
| --- | --- | --- | --- |
| 1.1 | Loss at initialization | PASS | d384=4.2401, d1024=4.3074, abs_diff=0.0674 (theory=4.2839), finite=True |
| 1.2 | Input-independent & i.i.d. noise floor | PASS | const=1.4221 (H=1.3862); iid_mask=1.3913, iid_nonmask=1.0824, iid_all=1.3295 |
| 1.3 | Single-batch overfit (MuonH / AdamH) | PASS | full_mask_muonh:step=29/ce=0.0189/acc=100.00%; full_mask_adamh:step=35/ce=0.0154/acc=100.00%; bert801010_muonh:step=30/ce=0.0405/acc=100.00%; bert801010_adamh:step=40/ce=0.0312/acc=99.66% |
| 1.4 | Backprop isolation & param liveness | PASS | iso_unpad=0.0e+00, iso_pad=0.0e+00, muonh_live=103/103 (exp=3072/3072), adamh_live=103/103 (exp=3072/3072) |
| 1.5 | Pre-model batch audit | PASS | mask=15.00%, 80/10/10=79.98/9.98/10.04%, rc=48.53%, max_stratum_diff=0.02pp, dupes=0 |
| 2.1 | Left vs. right directional probe + ablation | FAIL | L=26.76% (no_fwd=26.76%, no_rev=26.76%); R=23.63% (no_rev=23.63%, no_fwd=23.63%); grad_ratio=0.994 |
| 2.2 | Inter-chunk state passing (d = 192) | FAIL | L=25.59% (ce=1.3889, step=None); R=26.95% (ce=1.4204, step=None) |
| 2.3 | Real-DNA directional ablation | PASS | full=1.2335, no_fwd=1.2940 (+0.0605), no_rev=1.2955 (+0.0619), abs_diff=0.0015 |
| 3.1 | QB routing health (MuonH / AdamH) | FAIL | MuonH(pass=False): dead=0, load=3.732, H=0.9832, bstd=1.991, drift=1.91e-06; AdamH(pass=False): dead=0, load=12.211, H=0.9713, bstd=2.571, drift=3.46e-06 |
| 3.2 | Frozen-router control | FAIL | CE_learned=1.233533, CE_frozen=1.234044, delta=-0.000511 |
| 4.1 | Dumb Markov baselines vs. short run | PASS | all_10_1: model=1.2335 vs best 6mer=1.3696 (gain=+0.1361); mask_10_1: model=1.2905 vs best 6mer=1.3696 (gain=+0.0791) |
| 4.2 | RC symmetry (decontam-v1) | PASS | all: 1.23353/1.23352 (/Δ/=0.00002); short: /Δ/=0.00004; near8k: /Δ/=0.00006; r=0.96755 |
| 4.3 | Softmask 10:1 mixed-case effect | PASS | t*=22 (crossed=True): rw=0.1 gap=+1.2512 (U=0.1739, L=1.4250); rw=1.0 gap=+0.0117; max_log_err=1.32e-07 |
| 4.4 | <stitch>, <eos>, and N boundary sanity | PASS | stitch_ratio=0.978x, eos_ratio=0.994x, n_ratio=0.983x, special_prob=3.48e-04, nan_inf=0 |
