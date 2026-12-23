"""Pure-Python optimizer configuration types (importable without torch)."""

from dataclasses import dataclass
from enum import StrEnum


class OptimizerKind(StrEnum):
    """Supported optimizer families."""

    ADAMH = "adamh"
    MUONH = "muonh"


@dataclass(frozen=True)
class HyperballOptimizerConfig:
    """Configuration matching Levanter's AdamHConfig and MuonHConfig."""

    kind: OptimizerKind = OptimizerKind.ADAMH
    learning_rate: float = 1e-3
    adam_lr: float = 6e-4
    beta1: float = 0.9062
    beta2: float = 0.95
    epsilon: float = 1e-8
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    muon_epsilon: float = 1e-8
    max_grad_norm: float | None = 1.0
