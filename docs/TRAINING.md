# Candidate-bank training

`python -m aoa.training BANK.pt OUTPUT.pt --seed 20260921` trains one correction
member. Repeat independently for three seeds, then load all three with
`aoa.checkpoints.load_member`. The frozen reference and codec are not optimized.

Defaults match the structured allocator recipe: hidden width 128, AdamW learning
rate 3e-4, weight decay 1e-4, batch size 32, 10,000 updates, gradient clipping at
1.0, and checkpoint selection every 250 updates by lowest mean candidate-bank
PESQ regret. There is no learning-rate schedule. The selection metric chooses
among stored candidates; it does not decode the newly learned DP schedule.
The two-update synthetic test is opt-in (`AOA_TEST_TRAINING=1`); it only
checks that the training path works.

## Tensor-only bank schema

Save a dictionary with `torch.save`; it must load with `weights_only=True`.
All tensors should be on CPU. No Python objects, paths, identity fields or audio
files belong in a bank consumed by this command.

| Key | Shape and dtype | Meaning |
| --- | --- | --- |
| q1 | `[N,C,T]`, floating | cached first-stage reconstructions |
| sample_rows | `[M]`, int64 | index into q1 for each candidate-bank row |
| speech_indices | `[M]`, int64 | stable source-speech cluster index; shared across conditions/rates |
| rates | `[M]`, int64 | target mean depth d |
| base_scores | `[M,T,K]`, floating | frozen Ref depth utility |
| candidate_schedules | `[M,J,T]`, int64 | 1-based depths; every path sums to T*d |
| pesq | `[M,J]`, floating | candidate decoded PESQ relative to the clean target |

Fit/selection partition is `speech_indices < 640` / `>= 640` by default. The
original allocator bank has 768 source clusters (640 fit, 128 selection), three
conditions, and three rates for DAC/SpeechTokenizer or four for Phoenix. Each
row has 25 candidate paths. Command-line `--fit-items` supports other explicit
partitions for development; doing so is a different experiment.

Normalization uses only unique cached q1 rows in the fitting partition, with
float64 accumulation over input/frame axes, variance floor 1e-10, and float32
stored mean/std. Each training batch samples bank rows with replacement. Different
conditions or rates of the same speech cluster must stay in the same partition.
The command checks shared cached-row leakage but cannot detect mislabeled or
duplicated source speech; data construction must enforce that invariant.

The original 25-path bank combines q1-energy and reference schedules,
three utility mixtures, sixteen single-feature utility perturbations and four
joint energy/stage perturbations. Bank construction, clean-target PESQ scoring,
and speech preprocessing are external to this package. A random candidate bank
is not equivalent to the paper's supervision.

## Loss

Candidate path scores sum utility along each stored path. Scores are centered
and divided by their within-row population standard deviation (floor 1e-4).
PESQ labels are likewise standardized (floor 0.005). The listwise target is
`softmax(PESQ / 0.02)`. The objective is

```text
listwise_cross_entropy + 0.25 * SmoothL1(path_z, PESQ_z)
 + 0.02 * mean(relu(marginal[k+1] - marginal[k])) / marginal_scale
 + 0.01 * mean(relu(-marginal)) / marginal_scale
```

`marginal_scale = max(detached_mean(abs(marginal)), 1e-4)`. These are soft
regularizers, not hard monotonicity or positivity constraints. Training targets
may use clean speech; the deployed allocator and selector do not receive it.

## Reference model

The included Ref architecture has a 96-channel rate-conditioned base and a
48-channel residual calibrator. Each uses three width-5 residual convolution
blocks with dilations 1,2,4. The base rate is `2*(d-1)/(K-1)-1`. Residual output
is multiplied by `(d-center_depth)/max(center_depth,1)` and starts at zero, so
the center operating point is anchored to the base predictor.

The original Ref training is a separate two-stage procedure (5,000 updates per
stage) with distortion supervision and a frozen base during residual calibration.
It uses its own held-out partition, not the structured allocator's 640/128 split.
This release provides the exact Ref architecture and inference interface;
retraining Ref from audio requires the original distortion-cache pipeline and is
not implemented by the candidate-bank command.

For CUDA training set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python
when required by PyTorch deterministic algorithms. Both endpoint schedulers
are intended to run on CPU.
