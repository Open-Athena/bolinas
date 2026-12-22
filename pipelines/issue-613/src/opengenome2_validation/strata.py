"""Phase 1 strata definitions, weight normalization, and pinned input manifests."""

import json
import re
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib import resources
from typing import Any

OPENGENOME2_DATASET = "arcinstitute/opengenome2"
OPENGENOME2_REVISION = "84d2a7e690c8bb395d1f4868822dfa031ea561c6"
PHASE1_SUBTREE = "json/pretraining_or_both_phases"

OFFICIAL_OUTPUT_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-official-v1"
)
SAMPLED_OUTPUT_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-sampled-5b-v1"
)
EXCLUSION_SOURCES_URI = (
    "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1/sources.parquet"
)

SAMPLED_TARGET_TOKENS = 5_000_000_000
SAMPLED_SEED = 1001
PUBLISHED_WEIGHT_SUM_BPS = 10052  # 100.52% published sum in integer basis points


class SplitName(StrEnum):
    TRAIN = "train"
    VALID = "valid"


@dataclass(frozen=True)
class StratumSpec:
    """Published OpenGenome2 Phase 1 stratum metadata and loader weight."""

    stratum_id: str
    display_name: str
    published_weight_bps: int
    published_tokens_billions: float

    @property
    def target_share(self) -> float:
        return self.published_weight_bps / PUBLISHED_WEIGHT_SUM_BPS


PHASE1_STRATA: tuple[StratumSpec, ...] = (
    StratumSpec("gtdb_v220_imgpr", "GTDBv220 + IMG/PR", 1800, 351.0),
    StratumSpec("metagenomes", "MGD metagenomics", 2400, 854.0),
    StratumSpec("imgvr_untagged", "IMG/VR", 300, 34.0),
    StratumSpec("mrna_splice_promoter", "Eukaryotic mRNA, stitched", 900, 99.0),
    StratumSpec("mrna", "Eukaryotic mRNA", 900, 89.0),
    StratumSpec("eukaryotic_genic_windows", "Eukaryotic 5 kb windows, stitched", 3500, 405.0),
    StratumSpec("organelle", "Organelles", 50, 3.0),
    StratumSpec("ncrna", "ncRNA", 200, 19.0),
    StratumSpec("promoters", "EPDnew promoters", 2, 0.11),
)

STRATUM_BY_ID: dict[str, StratumSpec] = {s.stratum_id: s for s in PHASE1_STRATA}
STRATUM_INDEX_BY_ID: dict[str, int] = {s.stratum_id: i for i, s in enumerate(PHASE1_STRATA)}

assert sum(s.published_weight_bps for s in PHASE1_STRATA) == PUBLISHED_WEIGHT_SUM_BPS


@dataclass(frozen=True)
class InputShard:
    """Single pinned Hugging Face source shard."""

    global_shard_index: int
    stratum_id: str
    stratum_shard_index: int
    path: str
    url: str
    size_bytes: int
    oid: str
    lfs_sha256: str | None


def apportion_target_tokens(
    total_tokens: int,
    strata: Sequence[StratumSpec] = PHASE1_STRATA,
) -> dict[str, int]:
    """Apportion ``total_tokens`` across strata using largest-remainder rounding."""
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, got {total_tokens}")
    if not strata:
        raise ValueError("strata must be non-empty")

    weight_sum = sum(s.published_weight_bps for s in strata)
    quotas: dict[str, int] = {}
    remainders: list[tuple[int, int, str]] = []
    assigned = 0
    for idx, stratum in enumerate(strata):
        numerator = total_tokens * stratum.published_weight_bps
        base, rem = divmod(numerator, weight_sum)
        quotas[stratum.stratum_id] = base
        assigned += base
        # Tie-break on earlier stratum index for determinism.
        remainders.append((rem, -idx, stratum.stratum_id))

    remainder_tokens = total_tokens - assigned
    remainders.sort(reverse=True)
    for _, _, stratum_id in remainders[:remainder_tokens]:
        quotas[stratum_id] += 1

    return quotas


def _natural_chunk_key(path: str) -> tuple[int, str]:
    match = re.search(r"chunk(\d+)", path)
    return (int(match.group(1)) if match else 0, path)


def shard_resolve_url(
    path: str, *, dataset: str = OPENGENOME2_DATASET, revision: str = OPENGENOME2_REVISION
) -> str:
    """Return the pinned Hugging Face resolve URL for ``path``."""
    return f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{path}"


def _load_manifest_resource(resource_name: str) -> list[InputShard]:
    manifest_text = (
        resources.files("opengenome2_validation")
        .joinpath(resource_name)
        .read_text(encoding="utf-8")
    )
    payload = json.loads(manifest_text)
    if (
        payload.get("dataset") != OPENGENOME2_DATASET
        or payload.get("revision") != OPENGENOME2_REVISION
    ):
        raise ValueError(
            f"Packaged {resource_name} does not match pinned OpenGenome2 dataset/revision"
        )
    return [
        InputShard(
            global_shard_index=int(entry["global_shard_index"]),
            stratum_id=str(entry["stratum_id"]),
            stratum_shard_index=int(entry["stratum_shard_index"]),
            path=str(entry["path"]),
            url=str(entry["url"]),
            size_bytes=int(entry["size_bytes"]),
            oid=str(entry["oid"]),
            lfs_sha256=entry.get("lfs_sha256"),
        )
        for entry in payload["shards"]
    ]


def load_train_manifest() -> list[InputShard]:
    """Load the pinned 194-shard Phase 1 training manifest."""
    return _load_manifest_resource("train_manifest.json")


def load_valid_manifest() -> list[InputShard]:
    """Load the pinned 9-shard Phase 1 official validation manifest."""
    return _load_manifest_resource("valid_manifest.json")


def fetch_hf_shards(
    split: SplitName,
    *,
    dataset: str = OPENGENOME2_DATASET,
    revision: str = OPENGENOME2_REVISION,
    subtree: str = PHASE1_SUBTREE,
) -> list[InputShard]:
    """Query Hugging Face tree API at a pinned revision for Phase 1 shards."""
    api_url = (
        f"https://huggingface.co/api/datasets/{dataset}/tree/{revision}/{subtree}?recursive=true"
    )
    with urllib.request.urlopen(api_url, timeout=60) as resp:
        items: list[dict[str, Any]] = json.load(resp)

    marker = f"_{split.value}_"
    by_stratum: dict[str, list[dict[str, Any]]] = {s.stratum_id: [] for s in PHASE1_STRATA}
    for item in items:
        if item.get("type") != "file":
            continue
        path = str(item["path"])
        if marker not in path:
            continue
        parts = path.split("/")
        if len(parts) < 4:
            raise ValueError(f"Unexpected shard path structure: {path}")
        stratum_id = parts[2]
        if stratum_id not in by_stratum:
            raise ValueError(f"Unexpected stratum directory {stratum_id!r} in {path}")
        by_stratum[stratum_id].append(item)

    shards: list[InputShard] = []
    global_idx = 0
    for stratum in PHASE1_STRATA:
        stratum_items = sorted(
            by_stratum[stratum.stratum_id], key=lambda it: _natural_chunk_key(str(it["path"]))
        )
        if not stratum_items:
            raise ValueError(f"No {split.value} shards found for stratum {stratum.stratum_id}")
        for stratum_shard_idx, item in enumerate(stratum_items):
            path = str(item["path"])
            lfs_info = item.get("lfs")
            lfs_sha = (
                str(lfs_info["oid"]) if isinstance(lfs_info, dict) and "oid" in lfs_info else None
            )
            shards.append(
                InputShard(
                    global_shard_index=global_idx,
                    stratum_id=stratum.stratum_id,
                    stratum_shard_index=stratum_shard_idx,
                    path=path,
                    url=shard_resolve_url(path, dataset=dataset, revision=revision),
                    size_bytes=int(item["size"]),
                    oid=str(item["oid"]),
                    lfs_sha256=lfs_sha,
                )
            )
            global_idx += 1
    return shards
