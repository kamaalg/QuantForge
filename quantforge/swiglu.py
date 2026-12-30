"""Mixed-precision gate and up projections with fused row restoration and SwiGLU."""
import argparse
from functools import cache
from importlib.metadata import version
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .calibration import CALIBRATION, HELD_OUT, Capture
from .compare import measure
from .mixed import MixedMatrix, calibrate
from .packing import PackedMatrix
from .quality import MixedLinear, PackedLinear, replace
from .scale import inputs


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="quantforge_swiglu", input_names=["lo", "hi", "order"],
        output_names=["out"], source=Path(__file__).with_suffix(".metal").read_text(),
    )


def _stack(a, b, bits):
    if (a.bits != bits or b.bits != bits or a.group != b.group
            or a.shape[1] != b.shape[1]):
        raise ValueError("Incompatible projection partitions")
    return PackedMatrix(np.concatenate([a.words, b.words]),
                        np.concatenate([a.scales, b.scales]),
                        np.concatenate([a.offsets, b.offsets]), bits, a.group)


@mx.compile
def _activate(gate, up):
    return nn.silu(gate) * up


class MixedSwiGLU(nn.Module):
    """Two MLX quantized matmuls and one fused FP16 activation kernel."""

    def __init__(self, gate: MixedMatrix, up: MixedMatrix):
        super().__init__()
        self.width = len(gate.restore)
        self.cols = gate.low.shape[1]
        self.nlow = gate.low.shape[0] + up.low.shape[0]
        order = []
        low_base, high_base = 0, self.nlow
        for m in (gate, up):
            split = m.low.shape[0]
            if (not split or not m.high.shape[0] or m.high.shape[1] != self.cols
                    or split + m.high.shape[0] != self.width
                    or not np.issubdtype(m.restore.dtype, np.integer)
                    or not np.array_equal(np.sort(m.restore), np.arange(self.width))):
                raise ValueError("Expected matching shapes and valid row permutations")
            indices = m.restore.astype(np.int64)
            order.append(np.where(indices < split, low_base + indices,
                                  high_base + indices - split))
            low_base += split
            high_base += m.high.shape[0]
        self.order = mx.array(np.concatenate(order).astype(np.int32))
        self.low = PackedLinear(_stack(gate.low, up.low, 4))
        self.high = PackedLinear(_stack(gate.high, up.high, 8))

    def __call__(self, x, *, fused=True):
        if x.ndim < 1 or x.shape[-1] != self.cols or x.dtype != mx.float16 or not x.size:
            raise ValueError(f"Expected nonempty float16 inputs of width {self.cols}")
        lo, hi = self.low(x), self.high(x)
        if not fused:
            pair = mx.take(mx.concatenate([lo, hi], axis=-1), self.order, axis=-1)
            return _activate(*mx.split(pair, 2, axis=-1))
        return _kernel()(
            inputs=[lo, hi, self.order],
            template=[("WIDTH", self.width), ("LOW", self.nlow),
                      ("HIGH", 2*self.width-self.nlow)],
            grid=(x.size // self.cols * self.width, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*x.shape[:-1], self.width)],
            output_dtypes=[mx.float16],
        )[0]


def compare(gate, up, batches, repeats):
    a, b = MixedLinear(gate), MixedLinear(up)
    op = MixedSwiGLU(gate, up)
    # Compile whole MLX graphs as additional baselines, capturing immutable weights.
    compiled = mx.compile(lambda x: _activate(a(x), b(x)))
    stacked = mx.compile(lambda x: op(x, fused=False))
    fused = mx.compile(lambda x: op(x))
    results = {}
    for name, x in batches.items():
        paths = {"mlx": lambda: _activate(a(x), b(x)),
                 "compiled_mlx": lambda: compiled(x),
                 "stacked_mlx": lambda: stacked(x),
                 "fused": lambda: fused(x)}
        outputs = {key: np.array(fn()).astype(np.float32) for key, fn in paths.items()}
        ref = outputs["mlx"]
        if not all(np.isfinite(y).all() for y in outputs.values()):
            raise ValueError("Nonfinite activation")
        errors = {k: float(np.linalg.norm(y-ref) / max(np.linalg.norm(ref), 1e-12))
                  for k, y in outputs.items() if k != "mlx"}
        if max(errors.values()) > 0.002:
            raise ValueError(f"Large relative error {errors}")
        record = measure(paths, repeats)
        record.update(relative_l2_vs_mlx=errors, shape=list(x.shape),
                      max_abs_vs_mlx={k: float(np.abs(y-ref).max()) for k, y in outputs.items()})
        results[name] = record
    return results


def synthetic(size, seed, repeats):
    def matrix(s):
        w, calibration = inputs(size, s)
        w *= np.float16(1 / np.sqrt(size))
        return calibrate(w, size//4, calibration)

    gate, up = matrix(seed), matrix(seed+1)
    rng = np.random.default_rng(seed+2)
    batches = {n: mx.array(rng.standard_normal((n, size), dtype=np.float32).astype(np.float16))
               for n in [1, 4, 8, 16, 32, 64, 128]}
    return dict(size=size, packed_bytes=gate.nbytes + up.nbytes,
                batches=compare(gate, up, batches, repeats))


def checkpoint(path, repeats):
    from mlx_lm import load

    model, tokenizer = load(path)
    slots = [(layer.mlp, "gate_proj") for layer in model.model.layers]
    captures = [Capture(mlp.gate_proj) for mlp, _ in slots]
    with replace(slots, captures):
        for text in CALIBRATION + HELD_OUT:
            model(mx.array([tokenizer.encode(text)]))
    results = []
    for i, ((mlp, _), capture) in enumerate(zip(slots, captures, strict=True)):
        split = len(CALIBRATION)
        train = np.concatenate(capture.samples[:split])
        test = mx.array(np.concatenate(capture.samples[split:]))

        def pack_projection(projection):
            if "bias" in projection or projection.weight.dtype == mx.uint32:
                raise ValueError("Expected a bias-free dense checkpoint")
            w = np.array(projection.weight.astype(mx.float16))
            return calibrate(w, len(w)//4, train)

        gate = pack_projection(mlp.gate_proj)
        up = pack_projection(mlp.up_proj)
        record = compare(gate, up, {"held_out": test}, repeats)["held_out"]
        record.update(layer=i, width=len(gate.restore), train_tokens=len(train))
        results.append(record)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", nargs="+", type=int, default=[4096, 8192])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=60)
    parser.add_argument("--model", help="Also test every SmolLM2 gate/up projection")
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 64 or n % 64 for n in args.size):
        parser.error("Use positive repetitions and sizes divisible by 64")
    results = [synthetic(s, args.seed, args.repeats) for s in args.size]
    layers = checkpoint(args.model, args.repeats) if args.model else []
    print(json.dumps(dict(device=mx.device_info()["device_name"], mlx=version("mlx"),
                          mlx_lm=version("mlx-lm") if layers else None, numpy=np.__version__,
                          settings=vars(args), group=64, fraction=0.25, runs=results, layers=layers), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
