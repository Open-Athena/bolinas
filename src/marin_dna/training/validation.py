"""Deterministic fixed-mask MLM validation on decontaminated Phase 1 windows."""

import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F

from marin_dna.backends.distributed import ParallelMesh
from marin_dna.backends.engine import BiMamba2MoeRuntime
from marin_dna.models.bimamba_moe.tokenization import (
    MLM_IGNORE_INDEX,
    PAD_TOKEN_ID,
    apply_bert_mlm_mask,
    encode_dna,
)
from marin_dna.training.data import PHASE1_STRATA_IDS, splitmix64
from marin_dna.training.validation_config import (
    HOMOLOGY_TIERS,
    PHASE1_STRATA_TOKEN_SHARES,
    ValidationConfig,
)

_REQUIRED_COLUMNS = ("window_id", "stratum", "text", "bp", "homology_tier")
_EVAL_LENGTH_BUCKETS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
_WINDOW_MASK_SALT = 0x9E3779B97F4A7C15
_TIER_TO_IDX = {tier: idx for idx, tier in enumerate(HOMOLOGY_TIERS)}


@dataclass(frozen=True)
class MaskedValidationWindow:
    """One deterministically masked validation window before chunk-aligned padding."""

    window_id: int
    stratum: str
    homology_tier: str
    bp: int
    input_ids: np.ndarray
    labels: np.ndarray
    is_lowercase: np.ndarray


@dataclass(frozen=True)
class DecontamValidationDataset:
    """Loaded, deterministically subsampled and pre-masked decontaminated validation set."""

    windows: tuple[MaskedValidationWindow, ...]
    strata: tuple[str, ...]
    eval_seed: int
    mask_prob: float


@dataclass(frozen=True)
class ValidationReport:
    """Structured paired (softmask-weighted and unweighted) MLM validation results."""

    phase1_loss: float
    phase1_loss_unweighted: float
    macro_loss: float
    macro_loss_unweighted: float
    per_stratum_loss: dict[str, float]
    per_stratum_loss_unweighted: dict[str, float]
    tier_loss: dict[str, float]
    tier_loss_unweighted: dict[str, float]
    num_windows: int
    num_masked_tokens: int
    duration: float
    repeat_weight: float

    def to_metrics(self, *, prefix: str = "val") -> dict[str, float | int]:
        """Flatten into prefixed JSONL / W&B scalar metrics."""
        out: dict[str, float | int] = {
            f"{prefix}/loss": float(self.phase1_loss),
            f"{prefix}/bpb": float(self.phase1_loss) / math.log(2.0),
            f"{prefix}/loss_unweighted": float(self.phase1_loss_unweighted),
            f"{prefix}/bpb_unweighted": float(self.phase1_loss_unweighted)
            / math.log(2.0),
            f"{prefix}/loss_macro": float(self.macro_loss),
            f"{prefix}/loss_macro_unweighted": float(self.macro_loss_unweighted),
            f"{prefix}/num_windows": int(self.num_windows),
            f"{prefix}/num_masked_tokens": int(self.num_masked_tokens),
            f"{prefix}/duration": float(self.duration),
        }
        for tier in HOMOLOGY_TIERS:
            if tier in self.tier_loss:
                out[f"{prefix}/tier/{tier}/loss"] = float(self.tier_loss[tier])
            if tier in self.tier_loss_unweighted:
                out[f"{prefix}/tier/{tier}/loss_unweighted"] = float(
                    self.tier_loss_unweighted[tier]
                )
        for stratum in sorted(self.per_stratum_loss):
            out[f"{prefix}/stratum/{stratum}/loss"] = float(
                self.per_stratum_loss[stratum]
            )
            out[f"{prefix}/stratum/{stratum}/loss_unweighted"] = float(
                self.per_stratum_loss_unweighted[stratum]
            )
        return out


def validation_window_seed(eval_seed: int, window_id: int) -> int:
    """Derive a deterministic 64-bit mask RNG seed from ``(eval_seed, window_id)``."""
    return splitmix64(splitmix64(int(eval_seed)) ^ (int(window_id) + _WINDOW_MASK_SALT))


def eval_alignment_for_model(*, chunk_size: int, cp_size: int) -> int:
    """Return a validation sequence alignment divisible by ``chunk_size * cp_size``.

    Note on cross-CP parity: ``BiMamba2MoeBlock`` currently runs ``mamba_rev`` across
    right-padded positions without zeroing padding state, so padded bucket length can
    slightly affect logits near the 3' end of short windows. Using ``baseline =
    min(8192, chunk_size * 8)`` keeps padded lengths identical across all ``cp_size``
    dividing ``baseline // chunk_size`` (e.g. ``cp in {1, 2, 4, 8}`` at
    ``chunk_size=128``). Other ``cp_size`` values (such as non-power-of-two ``3, 6``
    or ``cp > 8``) round up to a multiple of ``chunk_size * cp_size`` so every base is
    covered and per-rank SSD slices stay chunk-aligned, though their bucket lengths
    differ from the ``cp <= 8`` power-of-two baseline.
    """
    if chunk_size <= 0 or cp_size <= 0:
        raise ValueError(
            f"chunk_size and cp_size must be positive, got chunk_size={chunk_size}, cp_size={cp_size}"
        )
    step = chunk_size * cp_size
    baseline = min(8192, chunk_size * 8)
    if baseline % step == 0:
        return baseline
    return ((baseline + step - 1) // step) * step


def padded_length_for_window(bp: int, *, align: int) -> int:
    """Map a window length to a deterministic chunk-aligned padded length."""
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}")
    target = max(1, int(bp))
    chosen = target
    for bucket in _EVAL_LENGTH_BUCKETS:
        if bucket >= target:
            chosen = bucket
            break
    return ((chosen + align - 1) // align) * align


def mask_validation_window(
    *,
    window_id: int,
    stratum: str,
    homology_tier: str,
    text: str,
    eval_seed: int,
    mask_prob: float = 0.15,
) -> MaskedValidationWindow:
    """Encode and apply deterministic fixed-mask BERT MLM masking to one window."""
    encoded = encode_dna(text)
    rng = np.random.default_rng(validation_window_seed(eval_seed, window_id))
    masked = apply_bert_mlm_mask(
        encoded.input_ids[None, :],
        encoded.is_lowercase[None, :],
        rng=rng,
        mask_prob=mask_prob,
        rc_prob=0.0,
    )
    return MaskedValidationWindow(
        window_id=int(window_id),
        stratum=stratum,
        homology_tier=homology_tier,
        bp=len(text),
        input_ids=masked.input_ids[0].astype(np.int8, copy=True),
        labels=masked.labels[0].astype(np.int8, copy=True),
        is_lowercase=masked.is_lowercase[0].copy(),
    )


def _download_s3_file_cached(uri: str, cache_dir: Path) -> Path:
    """Fetch a small validation file from S3 into a node-shared local cache."""
    from rigging.filesystem.storage_path import StoragePath

    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(uri.encode("utf-8")).hexdigest()[:24]
    suffix = Path(uri).suffix or ".bin"
    dst = cache_dir / f"{digest}{suffix}"
    if dst.exists():
        return dst
    lock_path = cache_dir / f"{digest}.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if dst.exists():
                return dst
            tmp = cache_dir / f"{digest}.tmp.{os.getpid()}"
            try:
                with StoragePath(uri).open("rb") as src_fh, tmp.open("wb") as out_fh:
                    while True:
                        chunk = src_fh.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                os.replace(tmp, dst)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    return dst


def _discover_validation_shards(
    data_prefix: str, *, local_cache_dir: Path | None
) -> list[tuple[str, str]]:
    """Return sorted ``(stratum, uri)`` pairs for the decontaminated validation split."""
    normalized = data_prefix.rstrip("/")
    manifest_text: str | None = None
    if normalized.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        if local_cache_dir is not None:
            manifest_uri = f"{normalized}/manifest.json"
            if StoragePath(manifest_uri).exists():
                cached_manifest = _download_s3_file_cached(
                    manifest_uri, local_cache_dir
                )
                manifest_text = cached_manifest.read_text(encoding="utf-8")
        else:
            sp_manifest = StoragePath(f"{normalized}/manifest.json")
            if sp_manifest.exists():
                manifest_text = str(sp_manifest.read_text())
    else:
        mf = Path(normalized) / "manifest.json"
        if mf.exists():
            manifest_text = mf.read_text(encoding="utf-8")

    shards: list[tuple[str, str]] = []
    if manifest_text is not None:
        payload = json.loads(manifest_text)
        output_prefix = str(payload.get("output_prefix", "")).rstrip("/")
        entries = payload.get("output_shards", [])
        if not isinstance(entries, list) or not entries:
            raise ValueError(
                f"Validation manifest at {normalized}/manifest.json has no 'output_shards'"
            )
        for entry in entries:
            stratum = str(entry["stratum"])
            rel_path = str(entry["path"]).lstrip("/")
            row_uri = str(entry.get("uri", f"{normalized}/{rel_path}"))
            uri = (
                row_uri
                if output_prefix and normalized == output_prefix
                else f"{normalized}/{rel_path}"
            )
            shards.append((stratum, uri))
        shards.sort(key=lambda item: (item[0], item[1]))
        return shards

    if normalized.startswith("s3://"):
        raise FileNotFoundError(
            f"Validation prefix {normalized!r} is missing manifest.json"
        )

    data_root = Path(normalized) / "data"
    if not data_root.exists():
        raise FileNotFoundError(f"Validation data directory not found: {data_root}")
    for stratum_dir in sorted(data_root.iterdir()):
        if not stratum_dir.is_dir() or not stratum_dir.name.startswith("stratum="):
            continue
        stratum = stratum_dir.name[len("stratum=") :]
        for part in sorted(stratum_dir.glob("*.parquet")):
            shards.append((stratum, str(part)))
    if not shards:
        raise FileNotFoundError(f"No validation Parquet shards found under {data_root}")
    return shards


def _read_validation_table(uri: str, *, local_cache_dir: Path | None) -> Any:
    if uri.startswith("s3://"):
        if local_cache_dir is not None:
            local_path = _download_s3_file_cached(uri, local_cache_dir)
            return pq.ParquetFile(local_path).read(columns=list(_REQUIRED_COLUMNS))
        from rigging.filesystem.storage_path import StoragePath

        with StoragePath(uri).open("rb") as fh:
            return pq.ParquetFile(fh).read(columns=list(_REQUIRED_COLUMNS))
    return pq.ParquetFile(uri).read(columns=list(_REQUIRED_COLUMNS))


def load_decontaminated_validation_dataset(
    cfg: ValidationConfig,
    *,
    local_cache_dir: Path | str | None = None,
) -> DecontamValidationDataset:
    """Load, optionally stratify-subsample, and deterministically mask validation windows."""
    cache_path: Path | None = None
    if cfg.data_prefix.startswith("s3://"):
        cache_path = (
            Path(local_cache_dir)
            if local_cache_dir is not None
            else Path(tempfile.gettempdir()) / "marin_dna_val_cache"
        )

    shards = _discover_validation_shards(cfg.data_prefix, local_cache_dir=cache_path)
    raw_by_stratum: dict[str, list[tuple[int, str, str, str, int]]] = defaultdict(list)

    for expected_stratum, uri in shards:
        table = _read_validation_table(uri, local_cache_dir=cache_path)
        for col in _REQUIRED_COLUMNS:
            if col not in table.column_names:
                raise ValueError(
                    f"Validation shard {uri} missing required column {col!r}"
                )
        wids = table.column("window_id").to_pylist()
        strata_col = table.column("stratum").to_pylist()
        texts = table.column("text").to_pylist()
        bps = table.column("bp").to_pylist()
        tiers = table.column("homology_tier").to_pylist()

        for wid, st, text, bp, tier in zip(
            wids, strata_col, texts, bps, tiers, strict=True
        ):
            st_s = str(st)
            text_s = str(text)
            bp_i = int(bp)
            tier_s = str(tier)
            if st_s != expected_stratum:
                raise ValueError(
                    f"Validation shard {uri} stratum mismatch: row {st_s!r} != {expected_stratum!r}"
                )
            if len(text_s) != bp_i:
                raise ValueError(
                    f"Validation window {wid} bp mismatch: len(text)={len(text_s)} != bp={bp_i}"
                )
            if tier_s not in _TIER_TO_IDX:
                raise ValueError(
                    f"Validation window {wid} has invalid homology_tier {tier_s!r}"
                )
            raw_by_stratum[st_s].append((int(wid), st_s, text_s, tier_s, bp_i))

    found_strata = tuple(sorted(raw_by_stratum.keys()))
    if cfg.require_all_phase1_strata:
        missing = PHASE1_STRATA_IDS - set(found_strata)
        if missing:
            raise ValueError(
                f"Validation dataset missing Phase 1 strata: {sorted(missing)}"
            )

    masked_windows: list[MaskedValidationWindow] = []
    for stratum in found_strata:
        entries = raw_by_stratum[stratum]
        if (
            cfg.max_windows_per_stratum is not None
            and len(entries) > cfg.max_windows_per_stratum
        ):
            entries = sorted(
                entries,
                key=lambda row: (splitmix64(cfg.eval_seed ^ row[0]), row[0]),
            )[: cfg.max_windows_per_stratum]
        else:
            entries = sorted(entries, key=lambda row: row[0])

        for wid, st_s, text_s, tier_s, _bp_i in entries:
            masked_windows.append(
                mask_validation_window(
                    window_id=wid,
                    stratum=st_s,
                    homology_tier=tier_s,
                    text=text_s,
                    eval_seed=cfg.eval_seed,
                    mask_prob=cfg.mask_prob,
                )
            )

    return DecontamValidationDataset(
        windows=tuple(masked_windows),
        strata=found_strata,
        eval_seed=cfg.eval_seed,
        mask_prob=cfg.mask_prob,
    )


def _collate_padded_eval_batch(
    batch_items: list[tuple[MaskedValidationWindow, bool]],
    *,
    padded_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    batch_size = len(batch_items)
    ids = np.full((batch_size, padded_len), PAD_TOKEN_ID, dtype=np.int64)
    labels = np.full((batch_size, padded_len), MLM_IGNORE_INDEX, dtype=np.int64)
    is_lower = np.zeros((batch_size, padded_len), dtype=bool)
    attn = np.zeros((batch_size, padded_len), dtype=bool)
    is_real = np.zeros(batch_size, dtype=bool)

    for b, (win, real_flag) in enumerate(batch_items):
        length = win.bp
        ids[b, :length] = win.input_ids
        labels[b, :length] = win.labels
        is_lower[b, :length] = win.is_lowercase
        attn[b, :length] = True
        is_real[b] = real_flag
    return ids, labels, is_lower, attn, is_real


@torch.no_grad()
def evaluate_decontaminated_mlm(
    runtime: BiMamba2MoeRuntime,
    dataset: DecontamValidationDataset,
    *,
    repeat_weight: float = 0.1,
    batch_size: int = 8,
    bf16: bool = True,
    parallel_mesh: ParallelMesh | None = None,
    device: torch.device | None = None,
    stratum_token_shares: dict[str, float] | None = None,
    on_progress: Callable[[], None] | None = None,
) -> ValidationReport:
    """Evaluate fixed-mask MLM losses (10:1 softmask-weighted and 1:1 unweighted).

    Preserves model training mode and PyTorch RNG state. Safe under FSDP2, CP, and EP
    by padding per-bucket batch counts evenly across DP ranks with zero-weighted dummies.
    """
    t0 = time.perf_counter()
    model = runtime.model
    if device is None:
        first_p = next(model.parameters())
        device = (
            first_p.to_local().device
            if hasattr(first_p, "to_local")
            else first_p.device
        )
    use_cuda = device.type == "cuda"

    was_training = model.training
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if use_cuda else None

    dp_size = parallel_mesh.config.dp if parallel_mesh is not None else 1
    dp_rank = parallel_mesh.dp_rank if parallel_mesh is not None else 0
    cp_size = parallel_mesh.config.cp if parallel_mesh is not None else 1
    cp_rank = parallel_mesh.cp_rank if parallel_mesh is not None else 0
    chunk_size = int(model.config.chunk_size)
    align = eval_alignment_for_model(chunk_size=chunk_size, cp_size=cp_size)
    vocab_size = int(model.config.vocab_size)

    strata = dataset.strata
    stratum_to_idx = {s: idx for idx, s in enumerate(strata)}
    num_strata = len(strata)
    # Columns: [weighted_loss_sum, weight_sum, unweighted_loss_sum, masked_count]
    stratum_acc = torch.zeros((num_strata, 4), dtype=torch.float64, device=device)
    tier_acc = torch.zeros((len(HOMOLOGY_TIERS), 4), dtype=torch.float64, device=device)

    buckets: dict[int, list[MaskedValidationWindow]] = defaultdict(list)
    for win in dataset.windows:
        p_len = padded_length_for_window(win.bp, align=align)
        buckets[p_len].append(win)

    model.eval()
    try:
        for padded_len in sorted(buckets.keys()):
            bucket_windows = sorted(
                buckets[padded_len], key=lambda w: (w.stratum, w.window_id)
            )
            per_step_global = dp_size * batch_size
            num_steps = math.ceil(len(bucket_windows) / per_step_global)
            total_slots = num_steps * per_step_global

            padded_items: list[tuple[MaskedValidationWindow, bool]] = [
                (w, True) for w in bucket_windows
            ]
            while len(padded_items) < total_slots:
                padded_items.append((bucket_windows[-1], False))

            if padded_len % (chunk_size * cp_size) != 0:
                raise ValueError(
                    f"Validation padded_len ({padded_len}) must be divisible by "
                    f"chunk_size * cp_size ({chunk_size} * {cp_size} = {chunk_size * cp_size})"
                )
            local_seq = padded_len // cp_size
            s0 = cp_rank * local_seq
            s1 = s0 + local_seq

            for step_idx in range(num_steps):
                base = step_idx * per_step_global + dp_rank * batch_size
                rank_items = padded_items[base : base + batch_size]
                ids_np, lbl_np, lower_np, attn_np, real_np = _collate_padded_eval_batch(
                    rank_items, padded_len=padded_len
                )
                local_ids = torch.as_tensor(
                    ids_np[:, s0:s1], dtype=torch.long, device=device
                )
                local_lbl = torch.as_tensor(
                    lbl_np[:, s0:s1], dtype=torch.long, device=device
                )
                local_lower = torch.as_tensor(
                    lower_np[:, s0:s1], dtype=torch.bool, device=device
                )
                local_attn = torch.as_tensor(
                    attn_np[:, s0:s1], dtype=torch.bool, device=device
                )
                real_t = torch.as_tensor(real_np, dtype=torch.float64, device=device)

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=(bf16 and use_cuda),
                ):
                    out = runtime(local_ids, attention_mask=local_attn, labels=None)

                ce = F.cross_entropy(
                    out.logits.float().reshape(-1, vocab_size),
                    local_lbl.reshape(-1),
                    ignore_index=MLM_IGNORE_INDEX,
                    reduction="none",
                ).reshape(batch_size, local_seq)

                masked = (local_lbl != MLM_IGNORE_INDEX).to(torch.float64)
                weights = (
                    torch.where(
                        local_lower,
                        masked.new_full((), float(repeat_weight)),
                        masked.new_ones(()),
                    )
                    * masked
                )
                ce_f64 = ce.to(torch.float64)

                ex_w_loss = (ce_f64 * weights).sum(dim=1) * real_t
                ex_w_sum = weights.sum(dim=1) * real_t
                ex_u_loss = (ce_f64 * masked).sum(dim=1) * real_t
                ex_m_sum = masked.sum(dim=1) * real_t
                ex_stats = torch.stack(
                    [ex_w_loss, ex_w_sum, ex_u_loss, ex_m_sum], dim=1
                )

                s_indices = torch.tensor(
                    [stratum_to_idx[w.stratum] for w, _ in rank_items],
                    dtype=torch.long,
                    device=device,
                )
                t_indices = torch.tensor(
                    [_TIER_TO_IDX[w.homology_tier] for w, _ in rank_items],
                    dtype=torch.long,
                    device=device,
                )
                stratum_acc.index_add_(0, s_indices, ex_stats)
                tier_acc.index_add_(0, t_indices, ex_stats)
                if on_progress is not None:
                    on_progress()

        packed = torch.cat([stratum_acc, tier_acc], dim=0)
        if parallel_mesh is not None and parallel_mesh.config.world_size > 1:
            dist.all_reduce(
                packed, op=dist.ReduceOp.SUM, group=parallel_mesh.dp_cp_group
            )
        packed_cpu = packed.cpu().tolist()
    finally:
        for mod in model.modules():
            reshard_fn = getattr(mod, "reshard", None)
            if callable(reshard_fn):
                reshard_fn()
        model.train(was_training)
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device)

    stratum_rows = packed_cpu[:num_strata]
    tier_rows = packed_cpu[num_strata:]

    per_stratum_loss: dict[str, float] = {}
    per_stratum_loss_unweighted: dict[str, float] = {}
    total_masked_tokens = 0
    for idx, stratum in enumerate(strata):
        w_loss, w_sum, u_loss, m_sum = stratum_rows[idx]
        total_masked_tokens += round(m_sum)
        per_stratum_loss[stratum] = w_loss / w_sum if w_sum > 0.0 else float("nan")
        per_stratum_loss_unweighted[stratum] = (
            u_loss / m_sum if m_sum > 0.0 else float("nan")
        )

    shares_source = (
        stratum_token_shares
        if stratum_token_shares is not None
        else PHASE1_STRATA_TOKEN_SHARES
    )
    raw_weights: dict[str, float] = {}
    for stratum in strata:
        if stratum in shares_source and shares_source[stratum] > 0.0:
            raw_weights[stratum] = float(shares_source[stratum])
    if len(raw_weights) != len(strata):
        # Synthetic non-Phase-1 test strata fall back to uniform stratum shares.
        raw_weights = {stratum: 1.0 / float(len(strata)) for stratum in strata}
    weight_norm = sum(raw_weights.values())
    norm_shares = {s: w / weight_norm for s, w in raw_weights.items()}

    phase1_loss = sum(norm_shares[s] * per_stratum_loss[s] for s in strata)
    phase1_loss_unweighted = sum(
        norm_shares[s] * per_stratum_loss_unweighted[s] for s in strata
    )
    macro_loss = sum(per_stratum_loss[s] for s in strata) / float(len(strata))
    macro_loss_unweighted = sum(per_stratum_loss_unweighted[s] for s in strata) / float(
        len(strata)
    )

    tier_loss: dict[str, float] = {}
    tier_loss_unweighted: dict[str, float] = {}
    for idx, tier in enumerate(HOMOLOGY_TIERS):
        w_loss, w_sum, u_loss, m_sum = tier_rows[idx]
        if w_sum > 0.0:
            tier_loss[tier] = w_loss / w_sum
        if m_sum > 0.0:
            tier_loss_unweighted[tier] = u_loss / m_sum

    return ValidationReport(
        phase1_loss=phase1_loss,
        phase1_loss_unweighted=phase1_loss_unweighted,
        macro_loss=macro_loss,
        macro_loss_unweighted=macro_loss_unweighted,
        per_stratum_loss=per_stratum_loss,
        per_stratum_loss_unweighted=per_stratum_loss_unweighted,
        tier_loss=tier_loss,
        tier_loss_unweighted=tier_loss_unweighted,
        num_windows=len(dataset.windows),
        num_masked_tokens=total_masked_tokens,
        duration=time.perf_counter() - t0,
        repeat_weight=float(repeat_weight),
    )
