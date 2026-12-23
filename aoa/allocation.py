"""Shared-prefix scheduling. Both endpoints run this on canonical CPU q1."""
from dataclasses import dataclass
import torch
from torch import nn
from .models import structured_score_table
from .dp import exact_depth_dp


class NormalizedModel(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        mean, std = mean.detach().float().cpu(), std.detach().float().cpu()
        if mean.shape != (1, model.input_channels, 1) or std.shape != mean.shape:
            raise ValueError("normalization must have shape [1,C,1]")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("invalid normalization")
        self.model = model.cpu().float().eval()
        self.model.requires_grad_(False)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)


class FrozenReference(NormalizedModel):
    def forward(self, q1, depth):
        rate = torch.tensor([depth], dtype=torch.float32)
        costs = self.model((q1 - self.mean) / self.std, rate)[0]
        # Original release centers costs across depths independently per frame.
        return -(costs - costs.mean(dim=0, keepdim=True)).T.contiguous()


class UtilityMember(NormalizedModel):
    def forward(self, q1, depth, base):
        scores, _ = structured_score_table(
            self.model, (q1 - self.mean) / self.std,
            torch.tensor([depth], dtype=torch.float32), base.unsqueeze(0),
        )
        return scores[0]


@dataclass
class Allocation:
    reference: torch.Tensor
    proposal: torch.Tensor
    reference_scores: torch.Tensor
    proposal_scores: torch.Tensor


class Allocator:
    def __init__(self, reference, members, max_stages, target_depths, switch_penalty=0.1):
        if len(members) != 3:
            raise ValueError("the proposed ensemble has three members")
        self.reference = reference
        self.members = tuple(members)
        self.max_stages = int(max_stages)
        self.target_depths = tuple(target_depths)
        self.switch_penalty = switch_penalty

    @torch.inference_mode()
    def score(self, q1, depth):
        if depth not in self.target_depths:
            raise ValueError("unsupported operating point")
        if q1.ndim != 3 or q1.shape[0] != 1 or q1.shape[-1] < 1:
            raise ValueError("one utterance q1 must be [1,C,T]")
        q1 = q1.detach().float().cpu()
        if not torch.isfinite(q1).all():
            raise ValueError("non-finite shared prefix")
        base = self.reference(q1, depth)
        if base.shape != (q1.shape[-1], self.max_stages):
            raise ValueError("reference utility shape mismatch")
        # Average utilities, not allocations, waveforms or member decisions.
        proposal = torch.stack([m(q1, depth, base) for m in self.members]).mean(0)
        return base, proposal

    @torch.inference_mode()
    def allocate(self, q1, depth):
        base, proposal = self.score(q1, depth)
        budget = q1.shape[-1] * depth
        return Allocation(exact_depth_dp(base, budget, self.switch_penalty),
                          exact_depth_dp(proposal, budget, self.switch_penalty), base, proposal)
