"""
The SNR-gated optimizers and their optional stages.

All of them run one shared step (:class:`GatedOptimizer`) and differ only in the
geometry of their matrix parameters; see :mod:`snr_grad.optim.optimizers`.
"""

from snr_grad.adaptive import AdaptiveThresholdConfig
from snr_grad.optim.base import GatedOptimizer
from snr_grad.optim.features import (
    FreezeConfig,
    GateStats,
    GrokfastConfig,
    MARSConfig,
    ScheduleFreeConfig,
)
from snr_grad.optim.moments import Moments, moments
from snr_grad.optim.optimizers import (
    MARSSNRAdamW,
    RotatedSNRAdamW,
    SNRAdamW,
    SNRMuon,
    SpectralSNRMuon,
)
from snr_grad.optim.wrapper import OptimizerWrapper, unwrap

__all__ = [
    "GatedOptimizer",
    "SNRAdamW",
    "MARSSNRAdamW",
    "SNRMuon",
    "RotatedSNRAdamW",
    "SpectralSNRMuon",
    "AdaptiveThresholdConfig",
    "FreezeConfig",
    "GrokfastConfig",
    "MARSConfig",
    "ScheduleFreeConfig",
    "GateStats",
    "Moments",
    "moments",
    "OptimizerWrapper",
    "unwrap",
]
