# Issue #628 Execution Plan

Execution design for calibrating and validating the `MuonH` WSM hyperparameter scaling heuristic for `Bi-Mamba-2 MoE` on OpenGenome2 Phase 1 (`phase1-300b-8k-v1` and `opengenome2-phase1-decontam-v1`).

## 1. Multi-peer elastic H100 pool, caching, and single-writer S3 dispatch

- Run a durable controller managing up to 16 persistent `H100x8` worker-pool pods (`--gpu H100x8 --cpu 64 --memory 512GB --disk 256GB --timeout 16h`) across `cw-rno2a` (preferred first), `cw-us-east-02a`, and `cw-us-west-01a`. Place CPU-only services (controller and W&B uploader) strictly on CPU-capable peers or the control host.
- Dispatch trials over a single-writer-per-key S3 bus under `s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp628/bus/`:
  - Controller writes `bus/assign/<pod_id>/gpu<0..7>/<trial_id>.json`, `bus/fleet/median_step_sec.json`, and `bus/control/<pod_id>/STOP`.
  - GPU slots write `bus/heartbeats/<pod_id>/gpu<0..7>.json`, `bus/milestones/<trial_id>/<horizon>.json`, `bus/runs/<trial_id>/{metrics.jsonl,metadata.json}`, and `bus/results/<trial_id>.json`.
  - No distributed S3 locks or multi-writer conditional-PUT races are used.
- Drain pods cleanly by halting new trial assignments once pod uptime exceeds `13.5h` so in-flight ~2h trials finish before the `16h` timeout; exit cleanly on a `STOP` sentinel or `10 min` idle.
- Share node-local caches across all 8 GPU slots per pod: `data_cache_dir = /tmp/mdna_exp628_rg_cache` (`data_cache_max_bytes = 24 GiB` in Stage 1, `48 GiB` in Stage 2/3) plus the shared decontaminated validation cache (`~40 MB`).
- Persist a durable local ledger (SQLite and JSONL) under `pipelines/issue-628/evidence/`; keep all S3 bus files and disposable checkpoints strictly under `s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp628/...`. Handle mid-sweep auth token refreshes cleanly without orphaning GPU pods.

## 2. BoTorch controller, sidecar watchdog, and numerical-failure abort

- Transform the 7D search box to `[0, 1]^7` using `log` (`muonh_lr`, `adam_to_muon_ratio`, `epsilon`, `init_scale_mult`) and `log(1 - x)` (`beta1`, `beta2`, `muon_momentum`) with fixed `seed = 42`.
- Run elastic scrambled Sobol warmup of `min(128, max(64, active_slots))` trials followed by continuous refill in `60-180 s` coalescing windows (`k = min(16, free_slots)`).
- Fit a decoupled valid-only Outcome `SingleTaskGP` (`float64`, `cap = best_valid + 0.08`, negated, manually standardized `(y - mean) / std` outside `SingleTaskGP`) paired with a binary Feasibility `SingleTaskGP` (`1.0` valid, `0.0` diverged). Generate batches with flat `gp.condition_on_observations` Kriging Believer and analytic `FeasibleLogEI`. Extract the final optimum via constrained posterior mean (`P(valid | x) >= 0.90`) cross-checked against the best valid observed trial ranked by denoised GP posterior mean.
- Supervise each GPU trial with a per-GPU sidecar tailing local `metrics.jsonl` every `5 s` without modifying `src/marin_dna/training/trainer.py`:
  - **Divergence abort** (`status = "diverged"`, Feasibility GP target `0.0`): `NaN`/`Inf` in `train/loss`, `train/loss_unweighted`, or `optim/grad_norm`; OR `train/loss > 8.0` for `20` consecutive steps after `step >= max(50, warmup_steps)`; OR `logits/max_abs > 1e4` / `NonFinite` crash. Never abort on slow finite learning.
  - **Straggler requeue** (`status = "requeued"`, excluded from GP): after `10` warmup steps and `>= 10 min` (or `>= 200` steps), if rolling median `throughput/duration > 2.5x` fleet median. Cordon pods with `>= 2` hardware or straggler faults.

## 3. W&B telemetry uploader

- Execute GPU trials with `run_training(..., enable_wandb=False)` and full 1-step local `metrics.jsonl`.
- Run one dedicated lightweight CPU Iris uploader job (`--secret-behavior isolate --secret-ref secret/tasks/users/me/wandb`, `WANDB_BASE_URL=https://api.forge.coreweave.com`, `--egress-allow api.forge.coreweave.com --egress-allow forge.coreweave.com`, `<= 2` concurrent uploads) with idempotent uploaded-ID markers streaming finished runs from S3 to `eric-czech/marin-dna-2` (`mdna-exp628-<stage>-<id>-a<N>`, full `build_run_metadata` `wandb.config`, first 10 steps + every 50 steps + all `val_wsm/*` rows + final step).

## 4. Stage 2 execution and preemption safety

- Sweep 9-point `1.30x`-spaced `GBS`-centered `muonh_lr` grids (`3 GBS in {16, 32, 64} x 9 LRs = 27` runs) at `d_ref = 384` to `14B` tokens with 5 non-overlapping log-spaced WSM milestones (`2.7B`, `4.2B`, `6.5B`, `9.8B`, `14.0B`), 20% uniform `mean` window (`reproject_hyperball = False`, `~20` snapshots/window).
- Verify `ValidationConfig.batch_size = 32` numerical parity (`<= 1e-5` vs `batch_size = 8`) in the pre-sweep smoke test.
- Fit local `log(lr)` quadratics per `(GBS, horizon)`, score fixed-exponent rules anchored at Stage 1's `(LR_0*, 3.5B, 262k)` plus a diagnostic intercept refit, and check flat `epsilon` sensitivity (`< 0.0005` nats -> hold `epsilon = 1e-8` constant).
- Enable disposable `tmp/ttl=1d/` periodic DCP checkpoints (`temporary_every = 2000`, `temporary_keep = 2`) plus immediate sidecar S3 mirroring of every `val_wsm/*` row from `metrics.jsonl`.

## 5. Stage 3 adaptive validation and rule selection

- Run 5-point held-out `muonh_lr` bowls (with outward edge extension if the empirical minimum lands on an edge) at:
  - `d = 512` (`L = 6`, `4.0B` tokens, `GBS = 32`),
  - `d = 768` (`L = 8`, `8.0B` tokens, `GBS = 32`), saving disposable `0.8T` checkpoints under `tmp/ttl=1d/` for immediate paired `0.8T -> T` WSD `1-sqrt` cooldown branches on the empirical best plus 2 flanking LRs within the 24h TTL,
  - `d = 1024` (`L = 11`, `12.0B` tokens, `GBS = 64`),
  plus `0.33x` and `3.0x` flanking `adam_to_muon_ratio` checks at `d = 768` (or `1024`).
- Judge all four candidate LR transfer rules jointly on held-out log-LR accuracy and 10:1 validation loss regret; prefer simpler rules when evidence does not clearly justify additional exponents. Test residual width drift `d^q` against Stage 2's fitted `(p, r)` so width and duration remain de-confounded, adopting nonzero `q` only on monotonic drift with `|q| > 2 * SE(q)` improving held-out LR accuracy. Audit all stability tripwires across all stages.

## 6. `ScalingHeuristic` primary API update

- Keep `BiMamba2MoeSpec` defaults untouched (`default_initializer_range(d) = 0.5 / sqrt(d)`, `conv_initializer_range = 0.02`); apply `init_scale_mult` inside `ScalingHeuristic.build_model_spec(hidden_size)`.
- Remove `select_hidden_size` and `DEFAULT_CHINCHILLA_TOKENS_PER_DENSE_PARAM` completely; require explicit `hidden_size` in `ScalingHeuristic.recommend(*, hidden_size, target_flops=None, tokens=None, batch_size=None, seq_len=8192)`.
- Set `min_beta2 = 0.80`, land the winning calibrated `MuonH` WSM constants with zero legacy shims, and update `tests/models/test_bimamba_moe.py`.
