"""Compare matvec implementations on the same inputs in rotating order."""
import argparse
import json
from importlib.metadata import version
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from .metal import MetalMatrix, MixedMetalMatrix
from .mixed import calibrate
from .packing import pack


def measure(paths, repeats):
    names = list(paths)
    samples = {name: [] for name in names}
    for i in range(-6, repeats):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            start = perf_counter_ns()
            mx.eval(paths[name]())
            elapsed = (perf_counter_ns() - start) / 1e3
            if i >= 0:
                samples[name].append(elapsed)
    return {"median_us": {name: float(np.median(t)) for name, t in samples.items()},
            "p95_us": {name: float(np.percentile(t, 95)) for name, t in samples.items()},
            "samples_us": samples}


def compare(rows, cols, repeats, seed):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((rows, cols), dtype=np.float32).astype(np.float16)
    x = rng.standard_normal(cols).astype(np.float16)
    vector = mx.array(x)
    results = {"shape": [rows, cols]}
    for bits in (4, 8):
        packed = pack(w, bits)
        matrix = MetalMatrix(packed)
        paths = {f"tile_{tile}": lambda t=tile: matrix(vector, tile=t)
                 for tile in (0, 1, 2, 4, 8)}
        paths["mlx"] = lambda: matrix.native(vector)
        ref = packed.unpack() @ x.astype(np.float32)
        for name, path in paths.items():
            if name != "mlx":
                np.testing.assert_allclose(np.array(path()), ref, atol=0.002, rtol=1e-4)
        results[f"int{bits}"] = measure(paths, repeats)

    mixed = calibrate(w, rows // 4)
    matrix = MixedMetalMatrix(mixed)
    restore = mx.array(mixed.restore)

    def split():
        return mx.concatenate([matrix.low(vector), matrix.high(vector)])[restore]

    np.testing.assert_allclose(np.array(matrix(vector)), np.array(split()), atol=1e-5, rtol=1e-5)
    results["mixed"] = measure({"split": split, "fused": lambda: matrix(vector)}, repeats)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use a positive repeat count")
    report = {
        "device": mx.device_info()["device_name"], "mlx": version("mlx"),
        "seed": args.seed, "repeats": args.repeats, "group": 64,
        "runs": [compare(rows, cols, args.repeats, args.seed)
                 for rows, cols in [(960, 2560), (2560, 960), (4096, 4096)]],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
