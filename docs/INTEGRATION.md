# Integrating a real frozen codec

For the working 24 kHz DAC adapter, start with the [audio example](../examples/dac/README.md).
The core depends only on PyTorch. Real-audio evaluation additionally needs
the corresponding frozen codec, pretrained Ref and three allocator checkpoints,
the exact input preprocessing, the Mel loss, and UTMOS. No such resources are
downloaded or bundled here. `ToyCodec` is only a synthetic fixture.

## Codec contract

Provide an object with:

```python
name: str                 # "dac", "speechtokenizer", or "phoenix"
bits: int                 # fixed index bit width
max_stages: int           # K
encode_indices(source)    # int64 [K,T], frozen encoder and RVQ
prefix_lookup(first)      # first int64 [1,T] -> canonical CPU float32 [1,C,T]
decode_indices(codes, depths)  # selected RVQ stages -> decoded waveform
```

`prefix_lookup` must reconstruct the same first-stage contribution used by the
codec's decoder, including any codebook projection. It must use only first-stage
indices, not a cached encoder latent. `decode_indices` must ignore inactive
stage/frame entries; their numeric placeholder is not a valid allocation signal.
Supply the same frozen lookup on sender and receiver. Preserve codec-specific
padding, rate conversion, and final waveform trimming outside the allocator.

The paper uses K=8 and d in {2,4,6} for DAC and SpeechTokenizer, and K=6 and d in
{2,3,4,5} for Phoenix. Use actual codec codebook sizes when choosing `bits`.
The research verifier evaluates 24 kHz waveforms with
`MultiResolutionMelSpectrogramLoss(sample_rate=24000)` and the UTMOS setup from
the evaluation pipeline. Supplying a different Mel implementation, resampling
procedure, or UTMOS model invalidates direct use of the saved gate calibration.
The DAC example supplies the Mel calculation and UTMOS wrapper. The SpeechMOS
source and external model weights must be supplied separately.

## Frozen models

With compatible exported checkpoints, construct a DAC allocator as follows.
Both endpoints must use identical files.

```python
from pathlib import Path
from aoa import Allocator
from aoa.checkpoints import load_member, load_reference

root = Path("models/aoa-dac")
reference = load_reference(root / "reference.pt")
members = [load_member(root / f"allocator_{i}.pt") for i in (1, 2, 3)]
allocator = Allocator(reference, members, max_stages=8, target_depths=(2, 4, 6))
```

All normalizers have shape `[1,C,1]` and strictly positive std. Each member uses
its own stored normalizer. Models are set to evaluation mode and frozen; the
allocator accepts one utterance at a time and canonicalizes q1 to CPU float32.

`load_member` accepts `aoa-member-v1` checkpoints produced by the training command.
`load_reference` accepts a tensor-only dictionary with:

```text
format = "aoa-reference-v1"
model = RateResidualDepthCostController.state_dict()
input_mean, input_std = CPU float32 tensors [1,C,1]
input_channels, num_depths, hidden_channels, residual_channels, center_depth = integers
```

Original experiment checkpoints may contain extra metadata or a different outer
schema. Export their state dictionaries and the explicitly listed fields in a
trusted environment rather than treating arbitrary pickle files as packages.
State-dictionary parameter names of the extracted model classes are preserved.
Checkpoint loading is strict and uses `weights_only=True`.

## Selector and transport

From the repository root, read a codec/rate entry from
[`configs/frozen_policies.json`](../configs/frozen_policies.json).
`pipeline.send` accepts a scalar Mel-loss callable
and scalar UTMOS callable. Mel takes `(decoded, actual_input)`; UTMOS takes only
the decoded waveform. There is intentionally no clean-target argument.

```python
import json
from aoa import GatePolicy
from aoa.pipeline import send, receive

# Supply source, codec, mel_loss and utmos as described above.
depth = 4
presets = json.loads(Path("configs/frozen_policies.json").read_text())
row = presets[codec.name]["rates"][str(depth)]
policy = GatePolicy(row["input_reference_mel_scale"], row["normalized_threshold"],
                    row["endpoint_fallback"])
sent = send(source, depth, codec, allocator, policy, mel_loss, utmos)
decoded, depths, mode = receive(sent.payload, codec, allocator)
```

Before using new backends, verify identical receiver schedules, selected indices,
reconstructed latents and decoded waveforms against sender output. Matched model
files are necessary but may not be sufficient for cross-platform float32
agreement near DP ties. Use a fixed CPU/PyTorch configuration for the canonical
scheduler. Production deployments need model-version negotiation and an integrity
mechanism that PRF1 does not provide.
