"""Benchmark peak calibration memory and mixed-precision batch throughput."""
import argparse
import hashlib
from importlib.metadata import version
import json
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from .mixed import calibrate


def inputs(size, seed):
    # Generate the same FP16 matrix in small chunks for both memory trials.
    rng = np.random.default_rng(seed)
    w = np.empty((size, size), dtype=np.float16)
    for i in range(0, size, 128):
        w[i:i+128] = rng.standard_normal(w[i:i+128].shape, dtype=np.float32)
    x = rng.standard_normal((32, size), dtype=np.float32).astype(np.float16)
    return w, x


def memory_trial(size, seed, rows):
    w, x = inputs(size, seed)
    start = perf_counter()
    mixed = calibrate(w, size//4, x, block_rows=rows)
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    digest = hashlib.sha256()
    for matrix in (mixed.low, mixed.high):
        for array in (matrix.words, matrix.scales, matrix.offsets):
            digest.update(array)
    digest.update(mixed.restore)
    return {"seconds": elapsed, "peak_rss_bytes": peak if sys.platform == "darwin" else peak*1024,
            "packed_bytes": mixed.nbytes, "sha256": digest.hexdigest()}


def memory_comparison(size, seed):
    trials = {}
    for method in ("whole", "blocked"):
        # An independent process for each high-water mark. Import no GPU libraries here.
        cmd = [sys.executable, "-m", "quantforge.scale", "--worker", method,
               "--size", str(size), "--seed", str(seed)]
        trials[method] = json.loads(subprocess.check_output(cmd))
    if trials["whole"]["sha256"] != trials["blocked"]["sha256"]:
        raise RuntimeError("Block processing changed the packed output")
    return trials


def batch_comparison(size, seed, repeats):
    import mlx.core as mx
    from .compare import measure
    from .metal import MixedMetalMatrix
    from .quality import MixedLinear

    w, calibration = inputs(size, seed)
    mixed = calibrate(w, size//4, calibration)
    del w
    op = MixedMetalMatrix(mixed)
    native = MixedLinear(mixed)
    rng = np.random.default_rng(seed+1)
    results = {}
    for count in (2, 4, 8, 16):
        x = mx.array(rng.standard_normal((count, size)).astype(np.float16))

        def loop():
            return mx.stack([op(x[i]) for i in range(count)])

        # The previous kernel accumulates in FP32. MLX's split GEMMs return FP16.
        ref = np.array(loop())
        batch = np.array(op(x))
        np.testing.assert_allclose(batch, ref, atol=2e-4, rtol=1e-5)
        ml = np.array(native(x)).astype(np.float32)
        timing = measure({"loop": loop, "batch": lambda: op(x), "mlx": lambda: native(x)},
                         repeats)
        timing.update(max_abs_vs_loop=float(np.abs(batch-ref).max()),
                      mlx_relative_l2_vs_loop=float(np.linalg.norm(ml-ref)/np.linalg.norm(ref)))
        results[count] = timing
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, nargs="+", default=[4096, 8192])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=60)
    parser.add_argument("--worker", choices=["whole", "blocked"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1 or any(s < 64 or s % 64 for s in args.size):
        parser.error("Use positive repetitions and sizes divisible by 64")
    if args.worker:
        print(json.dumps(memory_trial(args.size[0], args.seed,
                                      None if args.worker == "whole" else 128)))
        return
    runs = [{"size": s, "calibration": memory_comparison(s, args.seed)} for s in args.size]
    import mlx.core as mx
    for row in runs:
        row["batches"] = batch_comparison(row["size"], args.seed, args.repeats)
    print(json.dumps({"device": mx.device_info()["device_name"], "mlx": version("mlx"),
                      "numpy": np.__version__, "seed": args.seed, "repeats": args.repeats,
                      "runs": runs}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
