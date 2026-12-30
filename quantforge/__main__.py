"""Measure warm single-vector latency on the same inputs in alternating order."""
import argparse
import json
from importlib.metadata import version
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from .metal import MetalMatrix
from .packing import pack


def relative_error(result, reference):
    difference = np.asarray(result, dtype=np.float32) - reference
    return float(np.linalg.norm(difference) / max(np.linalg.norm(reference), 1e-12))


def benchmark(rows, cols, bits, group, repeats, seed):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((rows, cols), dtype=np.float32).astype(np.float16)
    x = rng.standard_normal(cols).astype(np.float16)
    p = pack(w, bits, group)
    q = MetalMatrix(p)
    a, v = mx.array(w), mx.array(x)
    paths = {"metal": lambda: q(v), "mlx_quantized": lambda: q.native(v),
             "mlx_fp16": lambda: a @ v}
    reference = w.astype(np.float32) @ x.astype(np.float32)
    reconstructed = p.unpack() @ x.astype(np.float32)
    np.testing.assert_allclose(np.array(q(v)), reconstructed, atol=2e-3, rtol=1e-4)
    times = {name: [] for name in paths}
    for step in range(-5, repeats):
        for name in list(paths)[::(-1 if step % 2 else 1)]:
            start = perf_counter_ns()
            mx.eval(paths[name]())
            elapsed = (perf_counter_ns() - start) / 1000
            if step >= 0:
                times[name].append(elapsed)
    return {
        "bits": bits, "group": group, "shape": [rows, cols], "seed": seed,
        "fp16_bytes": w.nbytes, "packed_bytes": p.nbytes, "compression": w.nbytes / p.nbytes,
        "relative_l2_vs_fp32_reference": {k: relative_error(f(), reference) for k, f in paths.items()},
        "metal_relative_l2_vs_unpacked": relative_error(q(v), reconstructed),
        "median_us": {k: float(np.median(t)) for k, t in times.items()},
        "samples_us": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--cols", type=int, default=2048)
    parser.add_argument("--bits", type=int, choices=[4, 8], nargs="+", default=[4, 8])
    parser.add_argument("--group", type=int, choices=[32, 64, 128], default=64)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.repeats, args.cols, args.rows) <= 0 or args.cols % args.group:
        parser.error("Positive dimensions and repetitions required, columns must divide into groups")
    print(json.dumps({
        "device": mx.device_info()["device_name"], "mlx": version("mlx"),
        "runs": [benchmark(args.rows, args.cols, b, args.group, args.repeats, args.seed)
                 for b in args.bits],
    }, indent=2))


if __name__ == "__main__":
    main()
