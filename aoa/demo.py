"""Synthetic CPU demonstration; these signals and scores are NOT speech results."""
import json
import torch
from .models import StructuredMarginalUtility, RateResidualDepthCostController
from .allocation import Allocator, UtilityMember, FrozenReference
from .bitstream import pack, unpack
from .gate import GatePolicy, decide


class ToyCodec:
    """Index lookup fixture only; name selects DAC's PRF1 identifier."""
    name, bits, max_stages = "dac", 4, 4

    def __init__(self):
        generator = torch.Generator().manual_seed(73)
        self.codebooks = torch.randn(self.max_stages, 16, 8, generator=generator)

    def prefix_lookup(self, first):
        return self.codebooks[0, first].permute(0, 2, 1).contiguous()

    def decode_indices(self, indices, depths):
        result = torch.zeros(1, 8, indices.shape[-1])
        for stage in range(self.max_stages):
            values = self.codebooks[stage, indices[stage]].T.unsqueeze(0)
            result += values * (depths > stage)[None, None]
        return result

    def encode_indices(self, source):
        # A fixture, not a speech encoder. This source is an index matrix.
        return source


def make_allocator():
    torch.manual_seed(19)
    mean, std = torch.zeros(1, 8, 1), torch.ones(1, 8, 1)
    reference = FrozenReference(RateResidualDepthCostController(8, 4, 16, 8, 2), mean, std)
    members = []
    for seed in (31, 32, 33):
        torch.manual_seed(seed)
        model = StructuredMarginalUtility(8, 16, 4, (2,))
        # Nonzero synthetic heads exercise correction; research training starts at zero.
        torch.nn.init.normal_(model.rate_heads["2"].weight, std=0.5)
        members.append(UtilityMember(model, mean, std))
    return Allocator(reference, members, 4, (2,))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    codec, sender, receiver = ToyCodec(), make_allocator(), make_allocator()
    indices = torch.randint(0, 16, (4, 12), generator=torch.Generator().manual_seed(99))
    allocation = sender.allocate(codec.prefix_lookup(indices[0:1]), 2)
    rows = []
    for mode in ("reference", "proposal"):
        depths = getattr(allocation, mode)
        payload = pack(indices, depths, 2, codec.bits, codec.name, mode)
        restored, received, received_mode = unpack(payload, codec.name, codec.bits,
                                                   codec.max_stages, codec.prefix_lookup, receiver)
        assert received_mode == mode and torch.equal(depths, received)
        assert torch.equal(codec.decode_indices(indices, depths), codec.decode_indices(restored, received))
        rows.append({"mode": mode, "depths": depths.tolist(), "budget": int(depths.sum()),
                     "bytes": len(payload), "receiver_agrees": True})
    policy = GatePolicy(1.0, 0.2)
    print(json.dumps({"synthetic_only": True, "streams": rows,
        "accepted_example": decide(policy, 1.0, 0.5, 3.0, 3.1).accepted,
        "fallback_example": decide(policy, 1.0, 0.5, 3.0, 2.9).accepted}, indent=2))


if __name__ == "__main__":
    main()
