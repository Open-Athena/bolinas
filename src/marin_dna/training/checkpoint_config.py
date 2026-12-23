"""Pure-Python two-tier checkpoint policy configuration and step planning."""

import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class CheckpointTier(StrEnum):
    """Checkpoint retention tier."""

    TEMPORARY = "temporary"
    PERMANENT = "permanent"


def normalize_checkpoint_root(raw: str, *, field_name: str) -> str:
    """Normalize a local path or ``s3://`` checkpoint root URI."""
    if not isinstance(raw, str) or not raw.strip() or raw != raw.strip():
        raise ValueError(
            f"{field_name} must be a non-empty path or s3:// URI without surrounding whitespace"
        )
    if "://" in raw:
        scheme, rest = raw.split("://", 1)
        if scheme != "s3":
            raise ValueError(
                f"{field_name} only supports local paths or s3:// URIs, got {raw!r}"
            )
        parts = [seg for seg in rest.split("/") if seg]
        if not parts:
            raise ValueError(
                f"{field_name} must include a non-empty S3 bucket: {raw!r}"
            )
        return f"s3://{'/'.join(parts)}"
    return os.path.normpath(raw)


def _roots_overlap(root_a: str, root_b: str) -> bool:
    a_s3 = root_a.startswith("s3://")
    b_s3 = root_b.startswith("s3://")
    if a_s3 != b_s3:
        return False
    if a_s3:
        parts_a = tuple(root_a[len("s3://") :].split("/"))
        parts_b = tuple(root_b[len("s3://") :].split("/"))
        return parts_a[: len(parts_b)] == parts_b or parts_b[: len(parts_a)] == parts_a
    path_a = Path(root_a).resolve()
    path_b = Path(root_b).resolve()
    return path_a.is_relative_to(path_b) or path_b.is_relative_to(path_a)


@dataclass(frozen=True)
class CheckpointConfig:
    """Two-tier checkpointing policy (rolling temporary + permanent milestones)."""

    temporary_root: str | None = None
    permanent_root: str | None = None
    init_from: str | None = None
    temporary_every: int = 0
    temporary_keep: int = 3
    permanent_every: int = 0
    save_final: bool | None = None

    def __post_init__(self) -> None:
        if self.temporary_root is not None:
            object.__setattr__(
                self,
                "temporary_root",
                normalize_checkpoint_root(
                    self.temporary_root, field_name="temporary_root"
                ),
            )
        if self.permanent_root is not None:
            object.__setattr__(
                self,
                "permanent_root",
                normalize_checkpoint_root(
                    self.permanent_root, field_name="permanent_root"
                ),
            )
        if self.init_from is not None:
            object.__setattr__(
                self,
                "init_from",
                normalize_checkpoint_root(self.init_from, field_name="init_from"),
            )
        if self.temporary_every < 0:
            raise ValueError(
                f"temporary_every must be >= 0, got {self.temporary_every}"
            )
        if self.permanent_every < 0:
            raise ValueError(
                f"permanent_every must be >= 0, got {self.permanent_every}"
            )
        if self.temporary_keep < 1:
            raise ValueError(f"temporary_keep must be >= 1, got {self.temporary_keep}")
        if self.temporary_every > 0 and self.temporary_root is None:
            raise ValueError("temporary_every > 0 requires temporary_root")
        if self.permanent_every > 0 and self.permanent_root is None:
            raise ValueError("permanent_every > 0 requires permanent_root")
        if self.save_final is None:
            object.__setattr__(self, "save_final", self.permanent_root is not None)
        elif self.save_final and self.permanent_root is None:
            raise ValueError("save_final=True requires permanent_root")
        if (
            self.temporary_root is not None
            and self.permanent_root is not None
            and _roots_overlap(self.temporary_root, self.permanent_root)
        ):
            raise ValueError(
                "temporary_root and permanent_root must be distinct, non-overlapping locations"
            )

    @property
    def is_enabled(self) -> bool:
        return self.temporary_root is not None or self.permanent_root is not None


def plan_step_checkpoint_tier(
    cfg: CheckpointConfig,
    *,
    completed_step: int,
    end_step: int,
    preempted: bool,
) -> CheckpointTier | None:
    """Decide which tier (if any) should write at ``completed_step``.

    When a periodic step coincides with both tiers, only ``PERMANENT`` is returned.
    ``SIGTERM`` preemption writes to ``TEMPORARY`` when configured, falling back to
    ``PERMANENT`` only when no temporary tier is configured.
    """
    if not cfg.is_enabled:
        return None
    perm_periodic = (
        cfg.permanent_root is not None
        and cfg.permanent_every > 0
        and completed_step % cfg.permanent_every == 0
    )
    perm_final = (
        cfg.permanent_root is not None
        and bool(cfg.save_final)
        and completed_step == end_step
    )
    perm_preempt_fallback = preempted and cfg.temporary_root is None
    if cfg.permanent_root is not None and (
        perm_periodic or perm_final or perm_preempt_fallback
    ):
        return CheckpointTier.PERMANENT

    temp_periodic = (
        cfg.temporary_root is not None
        and cfg.temporary_every > 0
        and completed_step % cfg.temporary_every == 0
    )
    if cfg.temporary_root is not None and (temp_periodic or preempted):
        return CheckpointTier.TEMPORARY

    return None
