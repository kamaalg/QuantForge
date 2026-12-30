# QuantForge

Groupwise affine quantization and fused Metal matrix-vector kernels for batch-one inference. The optional calibration tool allocates a fixed INT8 row budget using observed model activations.

## Run on Apple Silicon

Python 3.13 and Metal access are required to reproduce the recorded runs. The synthetic benchmark and tests need no language model. For just those, install with `uv pip install '.[test]'` instead of the lock file and package steps below.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements-calibration-lock.txt
uv pip install --no-deps .
python -m pytest -q
python -m quantforge --rows 4096 --cols 4096 --repeats 100
MODEL=.models/SmolLM2-360M-Instruct
hf download mlx-community/SmolLM2-360M-Instruct --revision 5d5e6fee5beb5d4d4d85e2203ef23e1230a9aac7 --local-dir "$MODEL"
python -m quantforge.calibration --model "$MODEL" --layer 0 --fraction 0.25
python -m quantforge.calibration --model "$MODEL" --all-layers --fraction 0.25
```

## Mixed precision

For each row, [calibration](quantforge/mixed.py) computes how much squared output error is saved by replacing its INT4 version with INT8. With equal-width rows, sorting by this improvement minimizes total calibration error for an exact row count. This only guarantees optimal selection on the calibration samples for the two fixed quantizers. The weight-only baseline scores residual weights without activations.

The two row groups run through separate Metal kernels. A 32-bit index per output restores the original order. Reported storage includes this index, scales, offsets and packed weights. The [experiment](quantforge/calibration.py) uses six calibration prompts and five held-out prompts, with identical FP16 inputs across variants.

### SmolLM2 360M results

The [full evaluation](results/all-layers-m3-pro.json) measures all 32 MLP down projections independently with 94 calibration tokens and 85 held-out tokens. Each input comes from the dense model, cast to FP16. Relative L2 error is computed separately for each projection over all held-out tokens, then averaged across layers.

| Scheme | Bytes per projection | Mean relative L2 error |
| --- | ---: | ---: |
| FP16 reference | 4,915,200 | 0% |
| INT4 | 1,382,400 | 8.08% |
| 25% INT8 by weight error | 1,693,440 | 6.75% |
| 25% INT8 by activation error | 1,693,440 | 6.51% |
| INT8 | 2,611,200 | 0.48% |

At the same storage budget, activation ranking reduced the mean error by 3.6% relative to weight ranking and won on 21 of 32 projections. Each mixed matrix used 65.5% less storage than FP16. The [first projection](results/calibration-m3-pro.json) is also available separately. These measurements do not capture accumulated error across layers, full-model memory use, generation speed or perplexity.

## Format and kernel

[The packer](quantforge/packing.py) stores 4-bit or 8-bit unsigned codes in 32-bit words, lowest column in the least significant bits. Groups of 32, 64 or 128 consecutive values share a float16 scale and offset. Reconstruction uses `weight = code * scale + offset`. Constant groups use zero codes.

[The Metal kernel](quantforge/matvec.metal) assigns one 32-lane SIMD group per output row. Each lane unpacks adjacent values, multiplies by a float16 activation vector and accumulates in float32. The SIMD reduction writes one float32 output per row. No full dequantized matrix is created on this path.

## M3 Pro smoke test

4096 × 4096 synthetic normal weights, group size 64, seed 42. Both quantized implementations read identical packed data. Times are median microseconds per synchronized operation after five warm-ups, with 100 timed samples in alternating order. They include dispatch and synchronization overhead. Packing and transfers are excluded.

| Bits | Storage vs FP16 | Custom Metal | MLX quantized | MLX FP16 | Relative output error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 3.56× smaller | 313.2 | 253.9 | 430.6 | 8.92% |
| 8 | 1.88× smaller | 267.0 | 275.6 | 395.6 | 0.54% |

[Full samples](results/m3-pro.json) distinguish two errors. The last column measures relative L2 error against the original dense weights with float32 arithmetic. The custom kernel itself differed from an unpacked quantized reference by less than 0.00003% relative L2 in both cases. These are single-vector measurements. They do not measure language model quality or end-to-end speed.

The INT4 kernel trails native quantized MLX. The small INT8 lead needs more runs and shapes before drawing conclusions. Next experiments should vary SIMD groups per threadgroup, input reuse and vectorized loading. CUDA and automatic precision selection across layers remain future work.
