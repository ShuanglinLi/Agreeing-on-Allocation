"""Codec-independent sender/receiver integration through explicit callbacks."""
from dataclasses import dataclass
import torch
from .bitstream import pack, unpack
from .gate import decide


@dataclass
class Sent:
    payload: bytes
    depths: torch.Tensor
    mode: str
    decision: object


@torch.inference_mode()
def send(source, depth, codec, allocator, policy, mel_loss, utmos):
    # codec.encode_indices returns frozen RVQ indices [K,T]. The allocator
    # never consumes the full encoder latent or the clean target.
    indices = codec.encode_indices(source).cpu().long()
    q1 = codec.prefix_lookup(indices[0:1])
    allocation = allocator.allocate(q1, depth)
    ref = codec.decode_indices(indices, allocation.reference)
    prop = codec.decode_indices(indices, allocation.proposal)
    n = min(source.shape[-1], ref.shape[-1], prop.shape[-1])
    decision = decide(policy, float(mel_loss(ref[..., :n], source[..., :n])),
                      float(mel_loss(prop[..., :n], source[..., :n])),
                      float(utmos(ref[..., :n])), float(utmos(prop[..., :n])))
    mode = "proposal" if decision.accepted else "reference"
    depths = getattr(allocation, mode)
    payload = pack(indices, depths, depth, codec.bits, codec.name, mode)
    return Sent(payload, depths, mode, decision)


@torch.inference_mode()
def receive(payload, codec, allocator):
    indices, depths, mode = unpack(payload, codec.name, codec.bits, codec.max_stages,
                                   codec.prefix_lookup, allocator)
    return codec.decode_indices(indices, depths), depths, mode
