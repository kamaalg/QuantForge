# QuantForge

Groupwise affine quantization and fused Metal matrix-vector kernels for batch-one inference. The optional calibration tool allocates a fixed INT8 row budget using observed model activations. [FluxInfer](https://github.com/kamaalg/FluxInfer) includes an integration check for the single-vector Metal kernel.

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

## Fused mixed-precision matvec

The [mixed Metal kernel](quantforge/mixed.metal) assigns one SIMD group to a packed row. All lanes in that group read the same bit width. The constructor inverts the row permutation once. Each group writes its reduced scalar directly to the original output position. This replaces two independent matvec launches, concatenation and a gather. The batched perplexity evaluator still uses MLX's native quantized matrix multiplication.

```sh
python -m quantforge.compare --repeats 120 --seed 42 > kernels.json
```

[Raw latencies](results/kernels-m3-pro.json) use synthetic FP16 inputs, a group size of 64 and 25% INT8 rows selected by weight error. Each pair uses identical packed weights. The benchmark checks output agreement before timing, warms up six times, rotates the starting implementation and synchronizes each invocation. It excludes setup, including packing and permutation inversion. Times are median microseconds per vector on an M3 Pro.

| Matrix | Separate paths | Fused | Median reduction | Fused p95 |
| --- | ---: | ---: | ---: | ---: |
| 960 × 2560 | 182.2 µs | 156.9 µs | 13.9% | 391.4 µs |
| 2560 × 960 | 154.1 µs | 129.3 µs | 16.1% | 164.2 µs |
| 4096 × 4096 | 335.9 µs | 313.4 µs | 6.7% | 533.4 µs |

The optional [row-tiling kernel](quantforge/tiled.metal) reuses each activation vector across rows for homogeneous INT4 or INT8 weights. Try `matrix(x, tile=2)` with a `MetalMatrix`. The comparison includes tiles of 1, 2, 4 and 8 rows, the original implementation (tile 0) and native MLX. Tiling did not consistently improve performance, so tile 0 remains the default. At 4096 × 4096, the default INT4 path took 289.6 µs versus 232.7 µs for native MLX. The table above compares two mixed-precision implementations only. It does not establish an end-to-end language model speedup.

## Next-token quality across 224 quantized projections

[Measured results](results/quality-m3-pro.json) on SmolLM2 360M Instruct, Apple M3 Pro. The evaluation scores the first 4,096 next-token predictions from an excerpt of the [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext). Lower perplexity is better.

| Weights | Parameter MB | Perplexity | Top-1 accuracy |
| --- | ---: | ---: | ---: |
| Dense | 723.64 | 21.50 | 41.75% |
| INT4 | 271.44 | 25.09 | 39.04% |
| 25% INT8 by weight error | 311.87 | 24.13 | 39.65% |
| 25% INT8 by activation error | 311.87 | 23.32 | 40.04% |
| INT8 | 428.73 | 21.48 | 41.55% |

At the same size, activation ranking reduced perplexity by 3.34% relative to weight ranking. It used 56.9% fewer parameter bytes than dense and lost 1.71 percentage points of top-1 accuracy. The INT8 and dense scores are very close. This small excerpt cannot establish a general advantage for INT8.

[The evaluator](quantforge/quality.py) replaces the four attention and three feed-forward projections in every transformer block together. It retains the original embedding, tied output head and normalization parameters. It uses MLX batched quantized multiplication on QuantForge-packed matrices and restores row order on device. The separate single-vector Metal benchmark below measures a different execution path. MB counts parameter arrays in decimal units, including row indices, excluding temporary buffers and the evaluation harness's retained dense copy.

Six separate calibration prompts determine row assignments. Each evaluation block receives at most 256 input tokens with one additional target token. The next block starts with that last token and a fresh context. No special tokens are added. Perplexity is the exponential of summed cross-entropy divided by the number of scored transitions.

### Reproduce the quality measurement

After setup, fetch the first 100 test rows into the ignored model directory. The extraction script checks the exact UTF-8 content against the recorded SHA-256. The raw text is excluded from this repository.

```sh
curl -fsSL 'https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext&config=wikitext-2-raw-v1&split=test&offset=0&length=100' -o .models/wikirows.json
python examples/prepare_wikitext.py .models/wikirows.json .models/wiki.txt
python -m quantforge.quality --model "$MODEL" --text .models/wiki.txt --tokens 4096 --block 256
```

## Mixed precision

For each row, [calibration](quantforge/mixed.py) computes how much squared output error is saved by replacing its INT4 version with INT8. With equal-width rows, sorting by this improvement minimizes total calibration error for an exact row count. This only guarantees optimal selection on the calibration samples for the two fixed quantizers. The weight-only baseline scores residual weights without activations.

The fused Metal path processes both row groups in one kernel. A 32-bit index per output restores the original order. Reported storage includes this index, scales, offsets and packed weights. The [experiment](quantforge/calibration.py) uses six calibration prompts and five held-out prompts, with identical FP16 inputs across variants.

### SmolLM2 360M results

The [full evaluation](results/all-layers-m3-pro.json) measures all 32 MLP down projections independently with 94 calibration tokens and 85 held-out tokens. Each input comes from the dense model, cast to FP16. Relative L2 error is computed separately for each projection over all held-out tokens, then averaged across layers.

| Scheme | Bytes per projection | Mean relative L2 error |
| --- | ---: | ---: |
| FP16 reference | 4,915,200 | 0% |
| INT4 | 1,382,400 | 8.08% |
| 25% INT8 by weight error | 1,693,440 | 6.75% |
| 25% INT8 by activation error | 1,693,440 | 6.51% |
| INT8 | 2,611,200 | 0.48% |

At the same storage budget, activation ranking reduced the mean error by 3.6% relative to weight ranking and won on 21 of 32 projections. Each mixed matrix used 65.5% less storage than FP16. The [first projection](results/calibration-m3-pro.json) is also available separately. These isolated measurements do not capture accumulated error across layers, full-model memory use, generation speed or perplexity.

## Format and kernel

[The packer](quantforge/packing.py) stores 4-bit or 8-bit unsigned codes in 32-bit words, lowest column in the least significant bits. Groups of 32, 64 or 128 consecutive values share a float16 scale and offset. Reconstruction uses `weight = code * scale + offset`. Constant groups use zero codes.

[The Metal kernel](quantforge/matvec.metal) assigns one 32-lane SIMD group per output row. Each lane unpacks adjacent values, multiplies by a float16 activation vector and accumulates in float32. The SIMD reduction writes one float32 output per row. No full dequantized matrix is created on this path.

## Earlier M3 Pro smoke test

4096 × 4096 synthetic normal weights, group size 64, seed 42. Both quantized implementations read identical packed data. Times are median microseconds per synchronized operation after five warm-ups, with 100 timed samples in alternating order. They include dispatch and synchronization overhead. Packing and transfers are excluded.

| Bits | Storage vs FP16 | Custom Metal | MLX quantized | MLX FP16 | Relative output error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 3.56× smaller | 313.2 | 253.9 | 430.6 | 8.92% |
| 8 | 1.88× smaller | 267.0 | 275.6 | 395.6 | 0.54% |

[Full samples](results/m3-pro.json) distinguish two errors. The last column measures relative L2 error against the original dense weights with float32 arithmetic. The custom kernel itself differed from an unpacked quantized reference by less than 0.00003% relative L2 in both cases. These are single-vector measurements. They do not measure language model quality or end-to-end speed.

The INT4 kernel trails native quantized MLX. The small INT8 lead needs more runs and shapes before drawing conclusions. CUDA and automatic precision selection across layers remain future work.
