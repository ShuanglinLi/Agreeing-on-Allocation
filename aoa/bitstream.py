"""PRF1 research framing for Ref (7) and Proposal (94), without a depth map.

The 16-bit body_bits field limits utterance length; this is not a streaming
transport. Endpoints must agree out of band on codec and allocator weights.
"""
import struct
import torch

HEADER = struct.Struct(">4sBBBBBBHH")
MODES = {"reference": 7, "proposal": 94}
CODECS = {"phoenix": 1, "dac": 3, "speechtokenizer": 5}


def _schedule(depths, frames, maximum, depth):
    if depths.shape != (frames,) or depths.dtype != torch.long:
        raise ValueError("depths must be int64 [T]")
    if (depths < 1).any() or (depths > maximum).any() or int(depths.sum()) != frames * depth:
        raise ValueError("invalid exact-budget schedule")


def pack(indices, depths, depth, bits, codec, mode):
    if indices.ndim != 2 or indices.dtype != torch.long:
        raise ValueError("indices must be int64 [K,T]")
    maximum, frames = indices.shape
    _schedule(depths, frames, maximum, depth)
    body_bits = frames * depth * bits
    if not (1 <= bits <= 16 and 2 <= maximum <= 255 and 1 <= depth <= maximum
            and 1 <= frames <= 65535 and 1 <= body_bits <= 65535):
        raise ValueError("outside PRF1 header limits")
    if (indices < 0).any() or (indices >= 2 ** bits).any():
        raise ValueError("code index outside bit width")
    values = indices[0].tolist()
    for stage in range(1, maximum):
        values.extend(indices[stage, depths > stage].tolist())
    body = bytearray((body_bits + 7) // 8)
    position = 0
    for value in values:
        for shift in range(bits - 1, -1, -1):
            body[position // 8] |= ((value >> shift) & 1) << (7 - position % 8)
            position += 1
    return HEADER.pack(b"PRF1", 1, CODECS[codec], MODES[mode], bits, maximum,
                       depth, frames, body_bits) + bytes(body)


def unpack(payload, codec, bits, maximum, prefix_lookup, allocator):
    if len(payload) < HEADER.size:
        raise ValueError("truncated header")
    magic, version, cid, mid, b, k, depth, frames, body_bits = HEADER.unpack_from(payload)
    if (magic, version, cid, b, k) != (b"PRF1", 1, CODECS[codec], bits, maximum):
        raise ValueError("incompatible PRF1 header")
    if mid not in MODES.values() or depth not in allocator.target_depths or frames < 1:
        raise ValueError("unsupported mode or operating point")
    if body_bits != frames * depth * bits or len(payload) != HEADER.size + (body_bits + 7) // 8:
        raise ValueError("invalid payload length")
    body = payload[HEADER.size:]
    if body_bits % 8 and body[-1] & ((1 << (8 - body_bits % 8)) - 1):
        raise ValueError("nonzero padding")
    position = 0

    def read():
        nonlocal position
        if position + bits > body_bits:
            raise ValueError("truncated codes")
        value = 0
        for _ in range(bits):
            value = (value << 1) | ((body[position // 8] >> (7 - position % 8)) & 1)
            position += 1
        return value

    indices = torch.zeros(maximum, frames, dtype=torch.long)
    indices[0] = torch.tensor([read() for _ in range(frames)])
    # Only mandatory first-stage indices have been read at this point.
    q1 = prefix_lookup(indices[0:1])
    result = allocator.allocate(q1, depth)
    mode = next(name for name, value in MODES.items() if value == mid)
    depths = getattr(result, mode)
    _schedule(depths, frames, maximum, depth)
    for stage in range(1, maximum):
        for frame in range(frames):
            if depths[frame] > stage:
                indices[stage, frame] = read()
    if position != body_bits:
        raise ValueError("unused code bits")
    return indices, depths, mode
