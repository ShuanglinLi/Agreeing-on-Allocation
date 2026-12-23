"""CPU round trip for the 24 kHz DAC backend. No automatic model downloads."""
import argparse
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path

import dac
import librosa
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from speechmos_ut.utmos22.strong.model import UTMOS22Strong

from aoa import Allocator, GatePolicy
from aoa.bitstream import HEADER, unpack
from aoa.checkpoints import load_member, load_reference
from aoa.pipeline import receive, send

SR = 24000


class DACAdapter:
    name, bits, max_stages = "dac", 10, 8

    def __init__(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = dac.DAC(**state["metadata"]["kwargs"])
        model.load_state_dict(state["state_dict"], strict=True)
        if (model.sample_rate, model.codebook_size, model.n_codebooks) != (SR, 1024, 32):
            raise ValueError("Expected the 24 kHz, 8 kbps DAC checkpoint (0.0.4)")
        self.model = model.eval().requires_grad_(False)

    def encode_indices(self, source):
        wave = self.model.preprocess(source.unsqueeze(1), SR)
        _, indices, *_ = self.model.encode(wave, n_quantizers=self.max_stages)
        return indices[0].long()

    def lookup(self, stage, indices):
        layer = self.model.quantizer.quantizers[stage]
        return layer.out_proj(F.embedding(indices, layer.codebook.weight).transpose(1, 2))

    def prefix_lookup(self, first):
        return self.lookup(0, first)

    def decode_indices(self, indices, depths):
        latent = self.prefix_lookup(indices[:1])
        for stage in range(1, self.max_stages):
            latent += self.lookup(stage, indices[stage:stage + 1]) * (depths > stage)[None, None]
        return self.model.decode(latent).squeeze(1)


def allocator(weights, config):
    members = [load_member(weights / f"allocator_{i}.pt") for i in (1, 2, 3)]
    return Allocator(load_reference(weights / "reference.pt"), members,
                     config["max_stages"], tuple(map(int, config["rates"])))


class Verifiers:
    def __init__(self, checkpoint):
        self.mos = UTMOS22Strong()
        self.mos.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.mos.eval().requires_grad_(False)
        self.transforms = [
            torchaudio.transforms.MelSpectrogram(
                sample_rate=SR, n_fft=n, hop_length=n // 4, n_mels=bins,
                power=1.0, norm="slaney", mel_scale="slaney")
            for n, bins in zip((32, 64, 128, 256, 512, 1024, 2048), (5, 10, 20, 40, 80, 160, 320))
        ]

    def mel(self, decoded, source):
        return sum(F.l1_loss(m(decoded).clamp_min(1e-5).log10(),
                             m(source).clamp_min(1e-5).log10()) for m in self.transforms)

    def utmos(self, decoded):
        # The archived scorer reads a PCM16 reconstruction, then resamples to 16 kHz.
        buf = BytesIO()
        sf.write(buf, decoded[0].numpy(), SR, format="WAV", subtype="PCM_16")
        buf.seek(0)
        pcm, _ = sf.read(buf, dtype="float32")
        audio = librosa.resample(pcm, orig_sr=SR, target_sr=16000, res_type="soxr_hq")
        return self.mos(torch.from_numpy(audio)[None], 16000).item()


def read_audio(path):
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(samples).mean(1)
    if sr != SR:
        x = torchaudio.functional.resample(x, sr, SR)
    if x.numel() <= 1024 or not torch.isfinite(x).all() or not x.abs().max():
        raise ValueError(f"Expected non-silent finite speech longer than 1024 samples: {path}")
    return x.contiguous()[None]


@torch.inference_mode()
def roundtrip(source, rate, row, sender, receiver, verifiers, output):
    encoder, tx = sender
    decoder, rx = receiver
    frames = (source.size(-1) + encoder.model.hop_length - 1) // encoder.model.hop_length
    bits = int(frames) * rate * encoder.bits
    if bits > 65535:
        raise ValueError("Clip exceeds the PRF1 length field. Use a shorter utterance.")
    policy = GatePolicy(row["input_reference_mel_scale"], row["normalized_threshold"],
                        row["endpoint_fallback"])
    packet = send(source, rate, encoder, tx, policy, verifiers.mel, verifiers.utmos)
    output.mkdir(parents=True, exist_ok=False)
    stream = output / "speech.prf1"
    stream.write_bytes(packet.payload)
    payload = stream.read_bytes()
    # The receiver gets neither the source nor the sender's depth sequence.
    result, depths, mode = receive(payload, decoder, rx)
    if (mode != packet.mode or not torch.equal(depths, packet.depths)
            or len(payload) != HEADER.size + (bits + 7) // 8 or int(depths.sum()) != frames * rate):
        raise RuntimeError("Mode, schedule or budget mismatch")

    # Audit independently of receive(): compare active indices and decoded samples.
    codes = encoder.encode_indices(source)
    recovered, _, _ = unpack(payload, decoder.name, decoder.bits, decoder.max_stages,
                             decoder.prefix_lookup, rx)
    active = torch.arange(encoder.max_stages)[:, None] < packet.depths[None, :]
    if not torch.equal(codes[active], recovered[active]):
        raise RuntimeError("Active code mismatch")
    if not torch.equal(result, encoder.decode_indices(codes, packet.depths)):
        raise RuntimeError("Sender/receiver waveform mismatch")
    # PRF1 stores the frame count, not the original sample count.
    wave = result[0, :source.size(-1)]
    if wave.numel() != source.size(-1) or not torch.isfinite(wave).all() or not wave.abs().max():
        raise RuntimeError("Invalid decoded waveform")
    sf.write(output / "decoded.wav", wave.numpy(), SR, subtype="PCM_16")
    return dict(depth=rate, mode=mode, frames=int(frames), samples=wave.numel(),
                active_indices=int(depths.sum()), bytes=len(payload), receiver_agrees=True,
                threshold=policy.threshold, **asdict(packet.decision))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dac", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path, help="Exported AoA DAC directory")
    parser.add_argument("--utmos", required=True, type=Path)
    parser.add_argument("--policies", type=Path, default=Path("configs/frozen_policies.json"))
    parser.add_argument("--depths", type=int, nargs="+", choices=(2, 4, 6), default=[4])
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("audio", nargs="+", type=Path)
    args = parser.parse_args()
    torch.manual_seed(20261120)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads(args.policies.read_text())["dac"]
    sender = DACAdapter(args.dac), allocator(args.weights, config)
    receiver = DACAdapter(args.dac), allocator(args.weights, config)
    verifiers = Verifiers(args.utmos)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "results.jsonl").open("x", encoding="utf-8") as log:
        for i, path in enumerate(args.audio):
            audio = read_audio(path)
            for rate in dict.fromkeys(args.depths):
                name = f"{i:02d}_d{rate}"
                data = roundtrip(audio, rate, config["rates"][str(rate)], sender,
                                 receiver, verifiers, args.output / name)
                line = json.dumps(dict(input=path.name, folder=name, **data), allow_nan=False)
                print(line, flush=True)
                print(line, file=log, flush=True)


if __name__ == "__main__":
    main()
