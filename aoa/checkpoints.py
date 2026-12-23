"""Explicit tensor-only checkpoint loading. No automatic download."""
import torch
from .models import StructuredMarginalUtility, RateResidualDepthCostController
from .allocation import UtilityMember, FrozenReference


def load_member(path):
    p = torch.load(path, map_location="cpu", weights_only=True)
    if p.get("format") != "aoa-member-v1":
        raise ValueError("expected aoa-member-v1 checkpoint")
    model = StructuredMarginalUtility(p["input_channels"], p["hidden"], p["max_stages"], tuple(p["target_depths"]))
    model.load_state_dict(p["model"], strict=True)
    return UtilityMember(model, p["input_mean"], p["input_std"])


def load_reference(path):
    p = torch.load(path, map_location="cpu", weights_only=True)
    if p.get("format") != "aoa-reference-v1":
        raise ValueError("expected aoa-reference-v1 checkpoint")
    model = RateResidualDepthCostController(p["input_channels"], p["num_depths"],
        p["hidden_channels"], p["residual_channels"], p["center_depth"])
    model.load_state_dict(p["model"], strict=True)
    return FrozenReference(model, p["input_mean"], p["input_std"])
