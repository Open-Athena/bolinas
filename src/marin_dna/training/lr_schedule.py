"""Pure-Python WSM/WSD learning rate schedules and WSM merge window planning."""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

DEFAULT_MIN_LR_RATIO = 0.05
_WINDOW_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class LrScheduleKind(StrEnum):
    """Supported learning rate schedule families."""

    WSM = "wsm"
    WSD = "wsd"


class DecayCurve(StrEnum):
    """Supported WSD tail decay curves."""

    LINEAR = "linear"
    ONE_MINUS_SQRT = "1-sqrt"


class MergeCurve(StrEnum):
    """Supported WSM checkpoint merge weighting curves (Theorem 3.1, arXiv:2507.17634)."""

    MEAN = "mean"
    ONE_MINUS_SQRT = "1-sqrt"


def _is_non_bool_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class LrScheduleConfig:
    """Configuration for WSM (default) or WSD learning rate schedules.

    WSM applies linear warmup for ``warmup_steps`` followed by constant peak LR
    indefinitely, independent of total run length.

    WSD applies linear warmup for ``warmup_steps``, a flat peak plateau, and
    tail decay over ``decay_steps`` down to ``min_lr_ratio`` (default ``0.05``)
    using ``linear`` (``1 - p``) or ``1-sqrt`` (``1 - sqrt(p)``).
    """

    kind: LrScheduleKind = LrScheduleKind.WSM
    warmup_steps: int = 0
    decay_steps: int | None = None
    decay_curve: DecayCurve | None = None
    min_lr_ratio: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, LrScheduleKind):
            raise TypeError(
                f"kind must be an LrScheduleKind (wsm or wsd), got {self.kind!r}"
            )
        if not _is_non_bool_int(self.warmup_steps) or self.warmup_steps < 0:
            raise ValueError(
                f"warmup_steps must be a non-negative integer, got {self.warmup_steps!r}"
            )

        if self.kind is LrScheduleKind.WSM:
            if (
                self.decay_steps is not None
                or self.decay_curve is not None
                or self.min_lr_ratio is not None
            ):
                raise ValueError(
                    "WSM schedule does not accept decay_steps, decay_curve, or min_lr_ratio"
                )
            return

        if (
            self.decay_steps is None
            or not _is_non_bool_int(self.decay_steps)
            or self.decay_steps <= 0
        ):
            raise ValueError(
                f"WSD schedule requires decay_steps > 0, got {self.decay_steps!r}"
            )
        if self.decay_curve is None:
            object.__setattr__(self, "decay_curve", DecayCurve.LINEAR)
        elif not isinstance(self.decay_curve, DecayCurve):
            raise TypeError(
                f"decay_curve must be a DecayCurve (linear or 1-sqrt), got {self.decay_curve!r}"
            )

        if self.min_lr_ratio is None:
            object.__setattr__(self, "min_lr_ratio", DEFAULT_MIN_LR_RATIO)
        else:
            if isinstance(self.min_lr_ratio, bool) or not isinstance(
                self.min_lr_ratio, (int, float)
            ):
                raise ValueError(
                    f"min_lr_ratio must be a float in [0.0, 1.0], got {self.min_lr_ratio!r}"
                )
            ratio = float(self.min_lr_ratio)
            if not math.isfinite(ratio) or not (0.0 <= ratio <= 1.0):
                raise ValueError(
                    f"min_lr_ratio must be finite and in [0.0, 1.0], got {self.min_lr_ratio!r}"
                )
            object.__setattr__(self, "min_lr_ratio", ratio)

    def validate_for_total_steps(self, total_steps: int) -> None:
        """Validate phase lengths against a concrete ``total_steps`` run horizon."""
        if not _is_non_bool_int(total_steps) or total_steps <= 0:
            raise ValueError(
                f"total_steps must be a positive integer, got {total_steps!r}"
            )
        if self.kind is LrScheduleKind.WSD:
            assert self.decay_steps is not None
            if self.warmup_steps + self.decay_steps > total_steps:
                raise ValueError(
                    f"WSD warmup_steps ({self.warmup_steps}) + decay_steps "
                    f"({self.decay_steps}) exceeds total_steps ({total_steps})"
                )


def lr_schedule_multiplier(
    step: int,
    *,
    total_steps: int,
    config: LrScheduleConfig,
) -> float:
    """Compute the WSM or WSD learning rate multiplier for 0-indexed ``step``."""
    if not _is_non_bool_int(step) or step < 0:
        raise ValueError(f"step must be a non-negative integer, got {step!r}")
    config.validate_for_total_steps(total_steps)

    if config.warmup_steps > 0 and step < config.warmup_steps:
        return float(step + 1) / float(config.warmup_steps)

    if config.kind is LrScheduleKind.WSM:
        return 1.0

    assert config.decay_steps is not None
    assert config.decay_curve is not None
    assert config.min_lr_ratio is not None

    decay_start = total_steps - config.decay_steps
    if step < decay_start:
        return 1.0

    progress = min(
        1.0, max(0.0, float(step - decay_start + 1) / float(config.decay_steps))
    )
    if config.decay_curve is DecayCurve.LINEAR:
        factor = 1.0 - progress
    elif config.decay_curve is DecayCurve.ONE_MINUS_SQRT:
        factor = 1.0 - math.sqrt(progress)
    else:
        raise ValueError(f"Unsupported decay_curve {config.decay_curve!r}")
    return config.min_lr_ratio + (1.0 - config.min_lr_ratio) * factor


def compute_wsm_merge_weights(
    num_snapshots: int,
    curve: MergeCurve,
) -> tuple[float, ...]:
    """Derive chronological WSM merge weights per Theorem 3.1 of arXiv:2507.17634.

    For ``N`` chronological snapshots ``j = 0, ..., N-1`` and decay curve ``w(u)``
    (``mean``: ``1 - u``; ``1-sqrt``: ``1 - sqrt(u)``):
    - ``w_j = w(j / N)``
    - ``c_{N-1} = w_{N-1}``
    - ``c_j = w_j - w_{j+1}`` for ``1 <= j <= N-2``
    - ``c_0 = 1 - sum_{j=1}^{N-1} c_j`` (and ``c_0 = 1.0`` for ``N = 1``).
    """
    if not _is_non_bool_int(num_snapshots) or num_snapshots < 1:
        raise ValueError(
            f"num_snapshots must be a positive integer, got {num_snapshots!r}"
        )
    if not isinstance(curve, MergeCurve):
        raise TypeError(f"curve must be a MergeCurve, got {curve!r}")

    if num_snapshots == 1:
        return (1.0,)

    n = float(num_snapshots)
    if curve is MergeCurve.MEAN:
        w = [1.0 - (float(j) / n) for j in range(num_snapshots)]
    elif curve is MergeCurve.ONE_MINUS_SQRT:
        w = [1.0 - math.sqrt(float(j) / n) for j in range(num_snapshots)]
    else:
        raise ValueError(f"Unsupported merge curve {curve!r}")

    coeffs = [0.0] * num_snapshots
    coeffs[-1] = w[-1]
    for j in range(1, num_snapshots - 1):
        coeffs[j] = w[j] - w[j + 1]
    coeffs[0] = 1.0 - sum(coeffs[1:])
    return tuple(coeffs)


@dataclass(frozen=True)
class MergeWindowConfig:
    """Configuration for one CPU-memory WSM checkpoint merge accumulator."""

    name: str
    window_steps: int
    snapshot_every: int
    curve: MergeCurve = MergeCurve.MEAN
    target_step: int | None = None
    reproject_hyperball: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _WINDOW_NAME_RE.fullmatch(self.name):
            raise ValueError(
                "MergeWindowConfig.name must match ^[A-Za-z0-9][A-Za-z0-9_-]*$, "
                f"got {self.name!r}"
            )
        if not isinstance(self.curve, MergeCurve):
            raise TypeError(
                f"curve must be a MergeCurve (mean or 1-sqrt), got {self.curve!r}"
            )
        if not _is_non_bool_int(self.window_steps) or self.window_steps < 1:
            raise ValueError(f"window_steps must be >= 1, got {self.window_steps!r}")
        if not _is_non_bool_int(self.snapshot_every) or self.snapshot_every < 1:
            raise ValueError(
                f"snapshot_every must be >= 1, got {self.snapshot_every!r}"
            )
        if self.snapshot_every > self.window_steps:
            raise ValueError(
                f"snapshot_every ({self.snapshot_every}) cannot exceed "
                f"window_steps ({self.window_steps})"
            )
        if self.target_step is not None:
            if not _is_non_bool_int(self.target_step) or self.target_step < 1:
                raise ValueError(
                    f"target_step must be >= 1 when set, got {self.target_step!r}"
                )
            if self.window_steps > self.target_step:
                raise ValueError(
                    f"window_steps ({self.window_steps}) cannot exceed "
                    f"target_step ({self.target_step})"
                )
        if not isinstance(self.reproject_hyperball, bool):
            raise TypeError(
                f"reproject_hyperball must be a bool, got {self.reproject_hyperball!r}"
            )

    def resolve_target_step(self, total_steps: int) -> int:
        """Resolve completion step (defaulting to end-of-run ``total_steps``)."""
        if not _is_non_bool_int(total_steps) or total_steps <= 0:
            raise ValueError(
                f"total_steps must be a positive integer, got {total_steps!r}"
            )
        target = total_steps if self.target_step is None else self.target_step
        if target > total_steps:
            raise ValueError(
                f"merge window {self.name!r} target_step ({target}) exceeds "
                f"total_steps ({total_steps})"
            )
        if self.window_steps > target:
            raise ValueError(
                f"merge window {self.name!r} window_steps ({self.window_steps}) "
                f"exceeds target_step ({target})"
            )
        return target

    def snapshot_steps(self, total_steps: int) -> tuple[int, ...]:
        """Return chronological 1-indexed completed steps at which snapshots are taken."""
        target = self.resolve_target_step(total_steps)
        window_start = target - self.window_steps + 1
        return tuple(range(target, window_start - 1, -self.snapshot_every))[::-1]

    def merge_weights(self, total_steps: int) -> tuple[float, ...]:
        """Return Theorem 3.1 weights aligned with ``snapshot_steps(total_steps)``."""
        return compute_wsm_merge_weights(
            len(self.snapshot_steps(total_steps)), self.curve
        )


def validate_schedule_and_merges(
    lr_schedule: LrScheduleConfig,
    merge_windows: Sequence[MergeWindowConfig],
    *,
    total_steps: int,
    permanent_root: str | None,
    allow_in_memory_eval: bool = False,
) -> None:
    """Reject contradictory schedule, merge window, and checkpoint root combinations."""
    lr_schedule.validate_for_total_steps(total_steps)
    if not merge_windows:
        return
    if lr_schedule.kind is not LrScheduleKind.WSM:
        raise ValueError("merge_windows are only supported with the WSM schedule")
    if permanent_root is None and not allow_in_memory_eval:
        raise ValueError(
            "merge_windows require checkpoint.permanent_root or in-memory evaluation "
            "to be configured"
        )
    seen_names: set[str] = set()
    for window in merge_windows:
        if window.name in seen_names:
            raise ValueError(f"Duplicate merge window name {window.name!r}")
        seen_names.add(window.name)
        window.resolve_target_step(total_steps)
