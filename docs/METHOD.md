# Method details

## Shared-prefix decision

For an utterance with T codec frames and K RVQ stages, stage 1 is mandatory at
every frame. Its received indices reconstruct q1 of shape `[1,C,T]`. All
scheduling inputs are q1, the fixed operating point d, and shared frozen model
parameters. Neither encoder-only residual features nor a clean waveform is an
allocator input.

The frozen reference network predicts depth costs `[1,K,T]`; costs are centered
across depths independently at each frame and negated to form utilities
`u_ref[T,K]`. Ref is itself an adaptive schedule, not constant-depth CBR.

## Correction and ensemble

The structured network uses a 1x1 input projection (128 channels), a two-layer
SiLU rate FiLM network with rate `(d-1)/(K-1)`, and four gated residual temporal
blocks with dilations 1, 2, 4, 8. Each block has GroupNorm(8), a depthwise width-5
convolution, a value/gate projection and an output projection. Rate-specific
heads output K-1 additional-stage corrections and start at zero.

For each input, let `m_ref[t,k] = u_ref[t,k+1] - u_ref[t,k]` and
`s = max(std(m_ref, unbiased=False), 1e-4)` over all frames and additional stages.
The corrected marginal is

```text
m[t,k] = m_ref[t,k] + 0.35 * s * tanh(a[t,k]).
u[t,1] = u_ref[t,1]; u[t,k] = u_ref[t,1] + sum_{j<k} m[t,j].
```

Three independently trained members produce depth utilities. Their utilities
are averaged before a single DP solve. There is no member-disagreement fallback
in this implementation. Zero raw outputs give zero correction; subtracting and
cumulatively summing float32 utilities may still introduce rounding relative to
directly using Ref utilities. Bitwise equality of the two arithmetic routes is
not asserted.

## Exact-budget DP

The solver maximizes

```text
sum_t u[t, depth[t]] - 0.1 * sum_{t>1} abs(depth[t] - depth[t-1])
subject to 1 <= depth[t] <= K and sum_t depth[t] = T*d.
```

State is `(frame, used budget, last depth)`. The original CPU float32 recurrence
and first-maximum tie handling are preserved: a transition chooses the smallest
previous depth at a tie; the final state chooses the smallest final depth. This
does not imply a lexicographically smallest entire path. Space for backpointers
is O(T*B*K), runtime O(T*B*K^2), with B=T*d. It is an utterance-level research
solver, not a low-memory streaming implementation.

## Selective acceptance

The sender decodes Ref and Proposal. Both Mel distortions use the **actual
encoder input waveform** as their reference, cropped to the common valid length.
The sender selects Proposal only if both inequalities are strict:

```text
(Mel(input, Ref) - Mel(input, Proposal)) / frozen_scale > frozen_threshold
UTMOS(Proposal) - UTMOS(Ref) > 0.
```

Otherwise it selects Ref. The receiver reads the selected mode from the existing
header and recomputes the corresponding allocation. The receiver does not run
the gate and does not need the input waveform or either verifier. Gate constants
were frozen before evaluation; this package does not tune thresholds or perform
risk confirmation. Any finite-sample risk interpretation requires the paper's
sampling, independence, freezing and confirmation assumptions.

## PRF1 wire conventions

The 14-byte header is big-endian `>4sBBBBBBHH`: magic `PRF1`, version 1, codec ID,
mode, bits per code, K, d, T, and body bit count. Codec IDs are Phoenix=1, DAC=3,
SpeechTokenizer=5. Ref uses mode 7; Proposal uses 94. The mode conveys one binary
selection decision within an existing byte field; it is not an additional byte.

Codes are written most-significant bit first: all stage-1 codes in frame order,
then stages 2 through K, each in ascending frame order only where depth permits.
There are exactly T*d codes and T*d*bits body bits; final unused byte bits are
zero. No per-frame depth map is transmitted. Total byte count is
`14 + ceil(T*d*bits / 8)`.

T and the body bit count each have a 16-bit field. Oversized utterances raise an
error; automatic chunking would change the allocation problem and is not done.
The byte format has no authentication, checksum, model manifest or sample-length
field. Applications must agree on model versions and original trimming length
out of band. This implementation rejects malformed lengths and nonzero padding;
it is a research serializer, not a production transport.
