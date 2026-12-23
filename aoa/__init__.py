"""Shared-prefix selective adaptation for frozen speech codecs."""
from .allocation import Allocator, UtilityMember, FrozenReference
from .dp import exact_depth_dp
from .gate import GatePolicy, decide

__all__ = ["Allocator", "UtilityMember", "FrozenReference", "exact_depth_dp", "GatePolicy", "decide"]
