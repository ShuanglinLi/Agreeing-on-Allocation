# DAC checkpoints

The [speech example](../examples/dac/README.md) uses four AoA files shared
by the sender and receiver. They are not required for the synthetic demo.
The source tree contains no trained models and does not fetch them on import.

| File in `aoa-dac-v1.zip` | Format | Role |
| --- | --- | --- |
| `aoa-dac/reference.pt` | `aoa-reference-v1` | Predicts the reference costs |
| `aoa-dac/allocator_1.pt`, `allocator_2.pt`, `allocator_3.pt` | `aoa-member-v1` | Three corrections averaged before allocation |

If you have the separate AoA archive, run these commands from the repository
root. The archive SHA-256 is
`6d267778925f0ddbefdc16670634f3c037d45b0d5640117c1015b11e85a9b725`.

```bash
python -m zipfile -e /path/to/aoa-dac-v1.zip models
```

The archive does **not** contain DAC or UTMOS. See the [setup instructions](../examples/dac/README.md)
for the two external models, SpeechMOS source and the [per-file checksums](../examples/dac/models.sha256).
The exported normalizers and the [DAC policy](../configs/frozen_policies.json)
are specific to the first eight RVQ stages of the 24 kHz model at mean depths
2, 4 and 6. Do not use these weights for the other codecs in the results table.
