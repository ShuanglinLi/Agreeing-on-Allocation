"""Frozen two-axis sender gate. No clean target appears in this interface."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GatePolicy:
    mel_scale: float
    threshold: float | None
    fallback: bool = False

    def __post_init__(self):
        if not math.isfinite(self.mel_scale) or self.mel_scale <= 0:
            raise ValueError("Mel scale must be finite and positive")
        if self.fallback:
            if self.threshold is not None:
                raise ValueError("fallback policy must have no threshold")
        elif self.threshold is None or not math.isfinite(self.threshold):
            raise ValueError("threshold must be finite")


@dataclass(frozen=True)
class GateDecision:
    accepted: bool
    normalized_mel_gain: float
    utmos_gain: float


def decide(policy, reference_mel, proposal_mel, reference_utmos, proposal_utmos):
    values = [float(v) for v in (reference_mel, proposal_mel, reference_utmos, proposal_utmos)]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("verifier scores must be finite")
    ref_mel, prop_mel, ref_utmos, prop_utmos = values
    mel_gain = (ref_mel - prop_mel) / policy.mel_scale
    utmos_gain = prop_utmos - ref_utmos
    accepted = not policy.fallback and mel_gain > policy.threshold and utmos_gain > 0.0
    return GateDecision(accepted, mel_gain, utmos_gain)
