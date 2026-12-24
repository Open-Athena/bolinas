"""Per-GPU sidecar divergence/straggler watchdog and milestone mirror (zero trainer.py edits)."""

from __future__ import annotations

import json
import math
import os
import signal
import statistics
import subprocess
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scaling_fit.s3_bus import BusClient

DIVERGENCE_LOSS_THRESHOLD = 8.0
DIVERGENCE_CONSECUTIVE_STEPS = 20
DIVERGENCE_LOGITS_MAX_ABS = 1e4
STRAGGLER_WARMUP_STEPS = 10
STRAGGLER_MIN_ELAPSED_SECONDS = 600.0
STRAGGLER_MIN_STEPS = 200
STRAGGLER_RATIO_THRESHOLD = 2.5
STRAGGLER_ROLLING_WINDOW = 50


@dataclass(frozen=True)
class WatchdogDecision:
    """Action produced by evaluating a step row from metrics.jsonl."""

    action: str  # "ok", "diverged", "requeued"
    reason: str = ""
    step: int = -1


@dataclass
class SidecarWatchdogState:
    """Pure-Python stateful evaluator for divergence, straggler, and WSM milestones."""

    warmup_steps: int
    start_time: float
    loss_threshold: float = DIVERGENCE_LOSS_THRESHOLD
    consecutive_loss_limit: int = DIVERGENCE_CONSECUTIVE_STEPS
    logits_max_abs_limit: float = DIVERGENCE_LOGITS_MAX_ABS
    straggler_warmup_steps: int = STRAGGLER_WARMUP_STEPS
    straggler_min_elapsed: float = STRAGGLER_MIN_ELAPSED_SECONDS
    straggler_min_steps: int = STRAGGLER_MIN_STEPS
    straggler_ratio: float = STRAGGLER_RATIO_THRESHOLD

    high_loss_streak: int = 0
    steps_observed: int = 0
    last_step: int = -1
    recent_durations: deque[float] = field(
        default_factory=lambda: deque(maxlen=STRAGGLER_ROLLING_WINDOW)
    )
    seen_horizons: set[str] = field(default_factory=set)

    @property
    def rolling_median_duration(self) -> float | None:
        if not self.recent_durations:
            return None
        return float(statistics.median(self.recent_durations))

    def observe_row(
        self,
        row: dict[str, Any],
        *,
        now: float,
        fleet_median_step_sec: float | None = None,
    ) -> tuple[WatchdogDecision, dict[str, dict[str, Any]]]:
        """Process one metrics.jsonl row and return (decision, newly_seen_wsm_horizons)."""
        step = int(row.get("step", self.last_step + 1))
        self.last_step = step
        self.steps_observed += 1

        new_milestones = extract_wsm_milestones_from_row(row, skip=self.seen_horizons)
        self.seen_horizons.update(new_milestones.keys())

        # 1. Non-finite check on train/loss, train/loss_unweighted, optim/grad_norm.
        for key in ("train/loss", "train/loss_unweighted", "optim/grad_norm"):
            if key in row and row[key] is not None:
                val = float(row[key])
                if not math.isfinite(val):
                    return (
                        WatchdogDecision(
                            action="diverged",
                            reason=f"non_finite_{key}={val}",
                            step=step,
                        ),
                        new_milestones,
                    )

        # 2. Logit explosion check.
        if "logits/max_abs" in row and row["logits/max_abs"] is not None:
            lmax = float(row["logits/max_abs"])
            if (not math.isfinite(lmax)) or lmax > self.logits_max_abs_limit:
                return (
                    WatchdogDecision(
                        action="diverged",
                        reason=f"logits_max_abs={lmax:.2f}>{self.logits_max_abs_limit}",
                        step=step,
                    ),
                    new_milestones,
                )

        # 3. Sustained loss explosion (> 8.0 for 20 consecutive steps after max(50, warmup_steps)).
        loss_grace_step = max(50, int(self.warmup_steps))
        if "train/loss" in row and row["train/loss"] is not None:
            loss_val = float(row["train/loss"])
            if step >= loss_grace_step and loss_val > self.loss_threshold:
                self.high_loss_streak += 1
                if self.high_loss_streak >= self.consecutive_loss_limit:
                    return (
                        WatchdogDecision(
                            action="diverged",
                            reason=(
                                f"train_loss_gt_{self.loss_threshold}_for_"
                                f"{self.high_loss_streak}_steps(last={loss_val:.4f})"
                            ),
                            step=step,
                        ),
                        new_milestones,
                    )
            else:
                self.high_loss_streak = 0

        # 4. Straggler check (strictly after warmup steps and >=10 min OR >=200 steps).
        dur_raw = row.get("throughput/duration")
        if step >= self.straggler_warmup_steps and dur_raw is not None:
            dur = float(dur_raw)
            if math.isfinite(dur) and dur > 0.0:
                self.recent_durations.append(dur)

        elapsed = max(0.0, float(now) - self.start_time)
        if (
            fleet_median_step_sec is not None
            and math.isfinite(fleet_median_step_sec)
            and fleet_median_step_sec > 0.0
            and len(self.recent_durations) >= 5
            and (
                elapsed >= self.straggler_min_elapsed
                or self.steps_observed >= self.straggler_min_steps
            )
        ):
            med = float(statistics.median(self.recent_durations))
            if med > self.straggler_ratio * fleet_median_step_sec:
                return (
                    WatchdogDecision(
                        action="requeued",
                        reason=(
                            f"straggler_step_sec={med:.4f}>"
                            f"{self.straggler_ratio}x_fleet_median({fleet_median_step_sec:.4f})"
                        ),
                        step=step,
                    ),
                    new_milestones,
                )

        return WatchdogDecision(action="ok", step=step), new_milestones


def extract_wsm_milestones_from_row(
    row: dict[str, Any],
    *,
    skip: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract per-horizon val_wsm/<horizon>/* metrics present in one metrics.jsonl row."""
    grouped: dict[str, dict[str, Any]] = {}
    for k, v in row.items():
        if not k.startswith("val_wsm/"):
            continue
        rest = k[len("val_wsm/") :]
        if "/" not in rest:
            continue
        horizon, metric_name = rest.split("/", 1)
        if skip is not None and horizon in skip:
            continue
        grouped.setdefault(horizon, {"step": int(row.get("step", -1)), "horizon": horizon})[
            metric_name
        ] = v
    return grouped


def classify_child_crash_as_divergence(stderr_tail: str) -> bool:
    """Return True if a non-zero child process crash indicates numerical divergence."""
    lower = stderr_tail.lower()
    markers = (
        "nonfinite",
        "non-finite",
        "nan detected",
        "inf detected",
        "nan or inf",
        "floating point exception",
    )
    return any(m in lower for m in markers)


@dataclass(frozen=True)
class SupervisedRunOutcome:
    """Outcome returned by supervise_trial_process."""

    status: str  # "completed", "diverged", "requeued", "failed", "preempted"
    reason: str
    return_code: int
    last_step: int
    rolling_median_duration: float | None
    milestones: dict[str, dict[str, Any]]
    wall_seconds: float


def _terminate_process_group(proc: subprocess.Popen[Any], grace_seconds: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        proc.terminate()
    deadline = time.monotonic() + grace_seconds
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.2)
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


def supervise_trial_process(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    metrics_path: Path,
    stderr_log_path: Path,
    warmup_steps: int,
    trial_id: str,
    bus: BusClient | None = None,
    poll_interval: float = 5.0,
    heartbeat_cb: Callable[[int, float | None], None] | None = None,
    fleet_median_provider: Callable[[], float | None] | None = None,
    should_abort_cb: Callable[[], bool] | None = None,
    straggler_min_elapsed: float = STRAGGLER_MIN_ELAPSED_SECONDS,
    straggler_min_steps: int = STRAGGLER_MIN_STEPS,
) -> SupervisedRunOutcome:
    """Spawn training subprocess and tail local metrics.jsonl every 5s for divergence/straggler."""
    t_start = time.monotonic()
    state = SidecarWatchdogState(
        warmup_steps=warmup_steps,
        start_time=t_start,
        straggler_min_elapsed=straggler_min_elapsed,
        straggler_min_steps=straggler_min_steps,
    )
    all_milestones: dict[str, dict[str, Any]] = {}
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_log_path.parent.mkdir(parents=True, exist_ok=True)

    file_offset = 0
    partial_line = ""
    last_hb = 0.0
    forced_status: str | None = None
    forced_reason = ""

    with stderr_log_path.open("wb") as err_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=err_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        def _drain_new_rows() -> WatchdogDecision:
            nonlocal file_offset, partial_line
            if not metrics_path.is_file():
                return WatchdogDecision(action="ok", step=state.last_step)
            try:
                with metrics_path.open("r", encoding="utf-8") as fh:
                    fh.seek(file_offset)
                    chunk = fh.read()
                    file_offset = fh.tell()
            except OSError:
                return WatchdogDecision(action="ok", step=state.last_step)

            if not chunk:
                return WatchdogDecision(action="ok", step=state.last_step)

            combined = partial_line + chunk
            lines = combined.splitlines(keepends=True)
            partial_line = ""
            if lines and not lines[-1].endswith("\n"):
                partial_line = lines.pop()

            fleet_med = fleet_median_provider() if fleet_median_provider is not None else None
            now_m = time.monotonic()
            for raw_line in lines:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                dec, new_ms = state.observe_row(
                    row, now=now_m, fleet_median_step_sec=fleet_med
                )
                for h_name, h_payload in new_ms.items():
                    all_milestones[h_name] = h_payload
                    if bus is not None:
                        try:
                            bus.write_milestone(trial_id, h_name, h_payload)
                        except OSError:
                            pass
                if dec.action != "ok":
                    return dec
            return WatchdogDecision(action="ok", step=state.last_step)

        while True:
            dec = _drain_new_rows()
            if dec.action != "ok":
                forced_status = dec.action
                forced_reason = dec.reason
                _terminate_process_group(proc)
                break

            if should_abort_cb is not None and should_abort_cb():
                forced_status = "preempted"
                forced_reason = "pod_shutdown_signal"
                _terminate_process_group(proc, grace_seconds=60.0)
                break

            now_m = time.monotonic()
            if heartbeat_cb is not None and (now_m - last_hb) >= 15.0:
                heartbeat_cb(state.last_step, state.rolling_median_duration)
                last_hb = now_m

            rc = proc.poll()
            if rc is not None:
                # Drain any trailing rows written just before exit.
                dec_final = _drain_new_rows()
                if dec_final.action != "ok":
                    forced_status = dec_final.action
                    forced_reason = dec_final.reason
                break

            time.sleep(poll_interval)

    rc = int(proc.returncode if proc.returncode is not None else -1)
    wall = time.monotonic() - t_start

    if forced_status is not None:
        return SupervisedRunOutcome(
            status=forced_status,
            reason=forced_reason,
            return_code=rc,
            last_step=state.last_step,
            rolling_median_duration=state.rolling_median_duration,
            milestones=all_milestones,
            wall_seconds=wall,
        )

    if rc == 0:
        return SupervisedRunOutcome(
            status="completed",
            reason="ok",
            return_code=0,
            last_step=state.last_step,
            rolling_median_duration=state.rolling_median_duration,
            milestones=all_milestones,
            wall_seconds=wall,
        )

    if rc == 75:
        return SupervisedRunOutcome(
            status="preempted",
            reason="sigterm_checkpoint_saved",
            return_code=rc,
            last_step=state.last_step,
            rolling_median_duration=state.rolling_median_duration,
            milestones=all_milestones,
            wall_seconds=wall,
        )

    stderr_tail = ""
    try:
        raw = stderr_log_path.read_bytes()
        stderr_tail = raw[-8192:].decode("utf-8", errors="replace")
    except OSError:
        pass
    if classify_child_crash_as_divergence(stderr_tail):
        return SupervisedRunOutcome(
            status="diverged",
            reason=f"child_nonfinite_crash_rc={rc}",
            return_code=rc,
            last_step=state.last_step,
            rolling_median_duration=state.rolling_median_duration,
            milestones=all_milestones,
            wall_seconds=wall,
        )
    return SupervisedRunOutcome(
        status="failed",
        reason=f"child_exit_rc={rc}",
        return_code=rc,
        last_step=state.last_step,
        rolling_median_duration=state.rolling_median_duration,
        milestones=all_milestones,
        wall_seconds=wall,
    )
