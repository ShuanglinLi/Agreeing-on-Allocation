# Agreeing on Allocation: Shared-Prefix Selective Adaptation for Frozen Speech Codecs

Official PyTorch implementation of our [ICLR 2027 paper](https://openreview.net/forum?id=Ox5olvrFJe).

Shuanglin Li, Ruxiao Qian, Yibo Duan, Xuyang Xing, Sheng Zhao

[Quick start](#quick-start) · [DAC example](examples/dac/README.md) · [Checkpoints](checkpoints/README.md) · [Method](docs/METHOD.md) · [Results](#main-results)

Some speech frames benefit more than others from an extra quantization stage.
Agreeing on Allocation (AoA) redistributes a fixed number of residual vector
quantization (RVQ) indices across an utterance without transmitting a per-frame
depth map or retraining the codec.

![AoA: both endpoints recover the allocation from the first RVQ stage. Only the sender compares the two reconstructions.](assets/framework.png)

## Highlights

- **Shared prefix.** The first RVQ index of every frame lets both endpoints compute the same allocation.
- **Exact budget.** A dynamic program chooses the depth of each frame while keeping the total index count fixed.
- **Selective deployment.** The sender chooses the corrected allocation (Proposal) only when it passes both the fidelity and perceptual checks. Otherwise it uses the adaptive reference (Ref). The receiver reads one mode per utterance.

AoA works **offline**. Both endpoints need the allocator and a compatible
packet parser. The codec weights and codebooks stay fixed.

## Quick start

The core requires Python 3.10+ and PyTorch 2.6+. We tested the CPU demo with
Python 3.10 and PyTorch 2.6.0 on Linux. No audio files, GPU or model checkpoints
are required. From the repository root, in a fresh environment:

```bash
python -m pip install .
python -m aoa.demo
```

The demo sends synthetic indices through two independent copies of the
allocator. Look for `"receiver_agrees": true` in both modes. Each packet
contains 24 indices for 12 frames and occupies 26 bytes including the header.
The last two fields illustrate acceptance and fallback with synthetic scores.

## Speech inference with DAC

The [DAC walkthrough](examples/dac/README.md) covers the optional dependencies,
SpeechMOS source and [checkpoints](checkpoints/README.md). The trained AoA
weights, DAC and UTMOS are separate from the source code. After setup, run:

```bash
python examples/dac/dac_roundtrip.py \
  --weights models/aoa-dac \
  --dac models/weights_24khz_8kbps_0.0.4.pth \
  --utmos models/utmos22_strong_step7459_v1.pt \
  --output run-001 --depths 4 -- speech.wav
```

For a short input, inspect `run-001/00_d4/decoded.wav`, the encoded packet
`speech.prf1` and the run summary in `run-001/results.jsonl`. The script
checks that the receiver reconstructs the sender's selected waveform.

## Use the budget solver

Each row holds the **total utility** of retaining one, two or three stages
in one frame. The solver trades off utility against changes in depth.

```python
import torch
from aoa import exact_depth_dp

scores = torch.tensor([[0., 0.1, 0.2],
                       [0., 2.0, 3.5],
                       [0., 1.5, 1.6]])
depths = exact_depth_dp(scores, target_total=6, switch_penalty=0.1)
print(depths.tolist())  # [1, 3, 2]
```

See [codec integration](docs/INTEGRATION.md) for the three adapter methods,
checkpoint formats and sender-side verifiers.

## Training

With a [prepared candidate bank](docs/TRAINING.md), fit one correction
network while keeping the codec and reference predictor frozen:

```bash
python -m aoa.training BANK.pt OUTPUT.pt --seed 20260921
```

The ensemble uses three independently trained members. Raw audio processing,
reference fitting and candidate-bank generation are not included.

## Main results

**Table 1, mean depth 4.** Each cell is the mean paired difference in score
(Proposal minus the indicated baseline). Positive values favor Proposal.

| Frozen codec | PESQ vs CBR | ViSQOL vs CBR | PESQ vs Ref | ViSQOL vs Ref |
| --- | ---: | ---: | ---: | ---: |
| DAC | +0.1304 | +0.0703 | +0.0340 | +0.0217 |
| SpeechTokenizer | +0.0860 | +0.1592 | +0.0234 | +0.0452 |
| PhoenixCodec | +0.1223 | +0.1423 | +0.0207 | -0.0074 |

[All ten settings](results/table1.csv) compare **ungated Proposal** with
uniform CBR and adaptive Ref on 1,000 LibriSpeech test-clean utterances at
matched index counts. They do not establish an audible benefit for Selective.

To recompute all 40 differences from archived scores, download the
**Supplementary Material** ZIP from the [paper page](https://openreview.net/forum?id=Ox5olvrFJe)
and pass it directly to the script. Only the Python standard library is needed.

```bash
python scripts/table1.py /path/to/supplement.zip
```

The script pairs utterances and checks the index budget before comparing
the means with the CSV. It does not run inference or reproduce the revised
confirmation study. For those results, see the revised paper.

## Tests

```bash
python -m unittest discover -s tests -v
# Include the two-step synthetic training and checkpoint test:
AOA_TEST_TRAINING=1 python -m unittest discover -s tests -v
```

The tests cover exhaustive small-budget comparisons, tie handling, the
sender gate, packet layout and both receiver paths.

## Citation

```bibtex
@inproceedings{li2027agreeing,
  title     = {Agreeing on Allocation: Shared-Prefix Selective Adaptation for Frozen Speech Codecs},
  author    = {Li, Shuanglin and Qian, Ruxiao and Duan, Yibo and Xing, Xuyang and Zhao, Sheng},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=Ox5olvrFJe}
}
```

## License

No license is granted for the code or AoA weights in this snapshot.
Third-party models, software and datasets are subject to their own terms.
