"""Golden-trajectory cases: one per optimizer configuration worth pinning.

The trajectories were recorded with the nine optimizer classes that preceded the
shared step; each case is written here in the current API. The old class a case
pinned is noted where the translation is not obvious.
"""

from __future__ import annotations

from snr_grad import (
    FreezeConfig,
    GrokfastConfig,
    MARSConfig,
    MARSSNRAdamW,
    RotatedSNRAdamW,
    ScheduleFreeConfig,
    SNRAdamW,
    SNRMuon,
    SpectralSNRMuon,
)

from tests.golden.harness import Case

FREEZE = dict(freeze=FreezeConfig(threshold=0.45, patience=3, recheck_interval=12, beta=0.5))
GROK = dict(grokfast=GrokfastConfig(alpha=0.9, lamb=2.0))
# The references predate weight_decay_at, so they pin the earlier decay at y.
SF = ScheduleFreeConfig(weight_decay_at="y")


def _groups(params, first, rest):
    return [dict(params=params[:2], **first), dict(params=params[2:], **rest)]


CASES = [
    # SNRAdamW
    Case("snradamw_default", lambda p: SNRAdamW(p, lr=0.01)),
    Case("snradamw_soft_wd", lambda p: SNRAdamW(p, lr=0.01, gate="soft", weight_decay=0.1, lambda_pop=0.5)),
    Case("snradamw_hard", lambda p: SNRAdamW(p, lr=0.01, gate="hard")),
    Case("snradamw_none", lambda p: SNRAdamW(p, lr=0.01, gate="none")),
    Case("snradamw_finite_step", lambda p: SNRAdamW(p, lr=0.01, alpha="finite", dataset_size=1000),
         step_batch_size=True),
    Case("snradamw_finite_init", lambda p: SNRAdamW(p, lr=0.01, alpha="finite", batch_size=32, dataset_size=500)),
    Case("snradamw_maximize", lambda p: SNRAdamW(p, lr=0.01, maximize=True)),
    Case("snradamw_grokfast", lambda p: SNRAdamW(p, lr=0.01, **GROK)),
    Case("snradamw_freeze", lambda p: SNRAdamW(p, lr=0.01, track_stats=True, **FREEZE)),
    Case("snradamw_grad_variances", lambda p: SNRAdamW(p, lr=0.01), grad_variances=True),
    Case("snradamw_centered", lambda p: SNRAdamW(p, lr=0.01, betas=(0.95, 0.95), denominator="centered",
                                                centered_warmup=5)),
    Case("snradamw_centered_overrides", lambda p: SNRAdamW(p, lr=0.01, denominator="centered", centered_warmup=5),
         grad_variances=True, denominator_variances=True),
    Case("snradamw_adaptive_mean", lambda p: SNRAdamW(p, lr=0.01, track_stats=True, adaptive_threshold=dict(
        mode="target_mean_gate", target_mean_gate=0.3, update_interval=5, warmup_steps=5))),
    Case("snradamw_adaptive_active", lambda p: SNRAdamW(p, lr=0.01, gate="soft", adaptive_threshold=dict(
        mode="target_active_fraction", target_active_fraction=0.3, min_snr_threshold=0.5, adapt="both",
        update_interval=4, warmup_steps=4))),
    Case("snradamw_adaptive_shock", lambda p: SNRAdamW(p, lr=0.01, adaptive_threshold=dict(
        mode="shock_then_sparsify", update_interval=3, warmup_steps=3, staleness_detection=True,
        stale_gate_delta_threshold=0.01, stale_boost_steps=4, stale_update_interval=2)),
         grad_variances=True),
    Case("snradamw_groups", lambda p: SNRAdamW(_groups(p, dict(gate="soft"), dict(lr=0.05, weight_decay=0.1)),
                                              lr=0.01, track_stats=True)),
    # MARSSNRAdamW
    Case("mars_default", lambda p: MARSSNRAdamW(p, lr=0.01, track_stats=True)),
    Case("mars_caution_1d", lambda p: MARSSNRAdamW(p, lr=0.01, mars=MARSConfig(caution=True, apply_to_1d=True, clip=None))),
    Case("mars_centered", lambda p: MARSSNRAdamW(p, lr=0.01, denominator="centered", centered_warmup=5)),
    Case("mars_adaptive_freeze", lambda p: MARSSNRAdamW(p, lr=0.01, track_stats=True, adaptive_threshold=dict(
        mode="target_mean_gate", update_interval=5, warmup_steps=5), **FREEZE)),
    Case("mars_gradvars_finite", lambda p: MARSSNRAdamW(p, lr=0.01, alpha="finite", dataset_size=800,
                                                            mars=MARSConfig(caution=True)),
         grad_variances=True, step_batch_size=True),
    # SNRMuon
    Case("muon_post", lambda p: SNRMuon(p, lr=0.01)),
    Case("muon_pre", lambda p: SNRMuon(p, lr=0.01, gate_placement="before_ns", ns_steps=3)),
    Case("muon_finite_freeze_grok", lambda p: SNRMuon(p, lr=0.01, alpha="finite", batch_size=32, dataset_size=400,
                                                       maximize=True, weight_decay=0.1, **FREEZE, **GROK)),
    # RotatedSNRAdamW and SpectralSNRMuon. These cases were recorded when both classes defaulted
    # to gate="soft"; they pin it, so the default could change to "snr" without new recordings.
    Case("rotated_default", lambda p: RotatedSNRAdamW(p, lr=0.01, gate="soft", basis_update_interval=10)),
    Case("rotated_covariance_centered", lambda p: RotatedSNRAdamW(
        p, lr=0.01, gate="soft", basis_update_interval=7, basis_statistic="covariance", denominator="centered",
        centered_warmup=5)),
    Case("rotated_snr_grok_freeze_max", lambda p: RotatedSNRAdamW(
        p, lr=0.01, gate="snr", basis_update_interval=10, maximize=True, weight_decay=0.1, **FREEZE, **GROK)),
    # SpectralSNRMuon
    Case("spectral_adam_diag", lambda p: SpectralSNRMuon(p, lr=0.01, gate="soft")),
    Case("spectral_muon_diag", lambda p: SpectralSNRMuon(p, lr=0.01, gate="soft", singular_values="gate")),
    Case("spectral_adam_full", lambda p: SpectralSNRMuon(p, lr=0.01, gate="soft", coefficients="full")),
    Case("spectral_muon_full_grok_freeze", lambda p: SpectralSNRMuon(
        p, lr=0.01, gate="soft", singular_values="gate", coefficients="full", weight_decay=0.1, **FREEZE, **GROK)),
    # Schedule-free (formerly SNRScheduleFreeAdamW, SNRScheduleFreeMuon, which gated before
    # Newton-Schulz, RotatedSNRScheduleFreeAdamW and SpectralSNRScheduleFreeMuon)
    Case("sf_adamw_default", lambda p: SNRAdamW(p, lr=0.01, schedule_free=SF), schedule_free=True),
    Case("sf_adamw_options", lambda p: SNRAdamW(
        p, lr=0.01, gate="soft", schedule_free=ScheduleFreeConfig(warmup_steps=5, r=1.0, lr_power=1.0, weight_decay_at="y"),
        weight_decay=0.1, alpha="finite", dataset_size=900, maximize=True, **GROK),
         schedule_free=True, grad_variances=True, step_batch_size=True),
    Case("sf_muon", lambda p: SNRMuon(p, lr=0.01, gate_placement="before_ns", schedule_free=SF, weight_decay=0.1,
                                      alpha="finite", batch_size=32, dataset_size=400, **GROK), schedule_free=True),
    Case("sf_rotated", lambda p: RotatedSNRAdamW(
        p, lr=0.01, gate="soft", basis_update_interval=10, weight_decay=0.1, maximize=True,
        schedule_free=ScheduleFreeConfig(warmup_steps=3, weight_decay_at="y"), **GROK),
         schedule_free=True),
    Case("sf_spectral_adam_diag", lambda p: SpectralSNRMuon(p, lr=0.01, gate="soft", schedule_free=SF), schedule_free=True),
    Case("sf_spectral_muon_full", lambda p: SpectralSNRMuon(
        p, lr=0.01, gate="soft", singular_values="gate", coefficients="full", weight_decay=0.1, schedule_free=SF,
        **GROK),
         schedule_free=True),
]
