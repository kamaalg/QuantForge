# QuantForge

A groupwise affine weight quantizer and fused Metal matrix-vector kernel for batch-one inference. Run `make quant` from the workspace root. The CLI also supports `quantforge --rows 2048 --cols 4096 --bits 4 --group 128`.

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

The INT4 kernel trails native quantized MLX. The small INT8 lead needs more runs and shapes before drawing conclusions. Next experiments should vary SIMD groups per threadgroup, input reuse and vectorized loading. CUDA, calibration on activations and mixed-precision layer selection are outside this first implementation.
