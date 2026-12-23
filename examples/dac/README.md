# Real speech round trip with DAC

This optional example adds a 24 kHz DAC adapter to [Agreeing on Allocation](https://openreview.net/forum?id=Ox5olvrFJe).
This example requires the [four AoA checkpoints](../../checkpoints/README.md),
the original DAC model and UTMOS. Installing DAC alone is not sufficient.
To try the protocol without weights, run `python -m aoa.demo` instead.

## Setup

Run all commands from the repository root. The example was tested with
Python 3.10 on Linux, using PyTorch and torchaudio 2.6.0 on CPU.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchaudio==2.6.0
python -m pip install -r examples/dac/requirements.txt .
python -m pip check
```

Supply the following separately. Consult the respective project terms before
using or distributing third-party material. The example does not download models.

- [DAC](https://github.com/descriptinc/descript-audio-codec): version 0.0.4 of the
  24 kHz, 8 kbps checkpoint. Check the hash, not just the filename.
- [SpeechMOS source](https://github.com/ftshijt/SpeechMOS): set `PYTHONPATH` to
  the checkout containing `speechmos_ut/`. Use the UTMOS22 strong implementation
  and the [strong model checkpoint](https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt).
- AoA: one `aoa-reference-v1` and three `aoa-member-v1` exports for DAC.
  Keep the matching normalization statistics. The source experiment checkpoint
  format is different from these portable files.

Example layout (paths are configurable):

```text
models/
  weights_24khz_8kbps_0.0.4.pth
  utmos22_strong_step7459_v1.pt
  aoa-dac/
    reference.pt
    allocator_1.pt
    allocator_2.pt
    allocator_3.pt
```

Verify the [six model hashes](models.sha256) on Linux before inference:

```bash
(cd models && sha256sum -c ../examples/dac/models.sha256)
```

## Run

Use a short utterance (for example, 4 seconds of speech). Specify a new
output directory for each run. The `--` terminates the list of depths.

```bash
export PYTHONPATH="/path/to/SpeechMOS"
python examples/dac/dac_roundtrip.py \
  --weights models/aoa-dac \
  --dac models/weights_24khz_8kbps_0.0.4.pth \
  --utmos models/utmos22_strong_step7459_v1.pt \
  --policies configs/frozen_policies.json \
  --output run-001 --depths 2 4 6 -- speech.wav
```

You can pass several WAV or FLAC files after `--`. Audio is downmixed to mono
and resampled to 24 kHz. Each result folder contains `speech.prf1` and
`decoded.wav`; `results.jsonl` records the selected mode, gate values,
index count, byte count and agreement. No denoising, gain normalization
or automatic splitting is applied.

The paper uses the first eight stages of the 32-stage DAC model. The sender
compares two reconstructions, scoring Mel error on float waveforms and UTMOS on
a PCM16 round trip resampled to 16 kHz. The receiver uses an independently
loaded DAC and allocator; it does not need either verifier or a depth map.
The original sample count is used outside the packet to trim decoder padding.

The audit re-encodes the input to check active indices, then compares the
selected waveform with the receiver result. This extra work is for testing,
not a latency benchmark. The PRF1 body is limited to 65,535 bits:
`ceil(samples_24k / 320) * depth * 10` must fit. The method is offline.
Agreement is checked on the same CPU software stack, not across platforms.
The paper artifacts may differ at the index and waveform level. Check the
mode, budget, active indices and receiver reconstruction for your own run;
do not expect byte identity with historical outputs. A successful round trip
is not a claim about subjective quality.

## Verification scope

On six selected LibriSpeech test-clean clips at three depths, all 18 CPU
round trips recovered the sender's mode, depths, active indices and selected
waveform. The mode and packet length matched the archived runs in all 18
cases, but none of the packets matched the archived packet bytes. The
cause of the difference has not been established. This is a protocol check,
not a reproduction of Table 1 or an estimate of acceptance on the test set.
