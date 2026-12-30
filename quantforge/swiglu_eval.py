"""Measure the effect of replacing all gate/up pairs on held-out next-token scoring."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
import numpy as np

from .mixed import calibrate
from .quality import MixedLinear, activations, replace, score
from .swiglu import MixedSwiGLU, _activate


class MixedMLP(nn.Module):
    """Drop-in for a bias-free Llama SwiGLU block, reusing the original down projection."""

    def __init__(self, gate, up, down, *, mode, eager=False):
        super().__init__()
        self.down_proj = down
        # Graphs capture immutable calibration weights, so construct these
        # evaluation modules after setting the checkpoint's dtype.
        compile_fn = (lambda f: f) if eager else mx.compile
        if mode in ("fused", "stacked_mlx"):
            pair = MixedSwiGLU(gate, up)
            self.pair = pair
            self.project = compile_fn(lambda x: pair(x, fused=mode == "fused"))
        elif mode in ("compiled_mlx", "mlx"):
            a, b = MixedLinear(gate), MixedLinear(up)
            self.gate, self.up = a, b
            self.project = compile_fn(lambda x: _activate(a(x), b(x)))
        else:
            raise ValueError("Unknown projection mode")

    def __call__(self, x):
        return self.down_proj(self.project(x))


def build(model, tokenizer, *, eager=False):
    layers = model.model.layers
    slots = [(layer.mlp, "gate_proj") for layer in layers]
    samples = activations(model, tokenizer, slots)
    modes = ["mlx", "fused"] if eager else ["compiled_mlx", "stacked_mlx", "fused"]
    variants = {name: [] for name in ["dense", *modes]}
    for layer, train in zip(layers, samples, strict=True):
        mlp = layer.mlp
        pair = []
        for projection in [mlp.gate_proj, mlp.up_proj]:
            if "bias" in projection or projection.weight.dtype != mx.float16:
                raise ValueError("Use a dense FP16 bias-free model")
            weights = np.array(projection.weight)
            pair.append(calibrate(weights, len(weights)//4, train))
        variants["dense"].append(mlp)
        for key in modes:
            variants[key].append(MixedMLP(*pair, mlp.down_proj, mode=key, eager=eager))
    return variants


def evaluate(model, variants, ids, block, repeats):
    slots = [(layer, "mlp") for layer in model.model.layers]
    records = {k: {"seconds": []} for k in variants}
    names = list(variants)
    for i in range(-1, repeats):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            with replace(slots, variants[name]):
                mx.synchronize()
                start = perf_counter()
                metrics = score(model, ids, block)
                mx.synchronize()
                elapsed = perf_counter()-start
            if i < 0:
                records[name].update(metrics)
            else:
                if any(metrics[k] != records[name][k] for k in metrics):
                    raise RuntimeError(f"Inconsistent scores for {name}")
                records[name]["seconds"].append(elapsed)
    for row in records.values():
        row["median_seconds"] = median(row["seconds"])
    if len({r["model_bytes"] for k, r in records.items() if k != "dense"}) != 1:
        raise ValueError("Parameter budgets differ")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Dense SmolLM2 checkpoint")
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--eager", action="store_true",
                        help="Compare the original eager MLX pair with eager fusion")
    args = parser.parse_args()
    if min(args.tokens, args.block, args.repeats) < 1:
        parser.error("Use positive lengths and repetitions")
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    data = args.text.read_bytes()
    ids = tokenizer.encode(data.decode("utf-8"), add_special_tokens=False)[:args.tokens+1]
    if len(ids) != args.tokens+1:
        parser.error("Not enough text for requested transitions")
    variants = build(model, tokenizer, eager=args.eager)
    results = evaluate(model, variants, ids, args.block, args.repeats)
    print(json.dumps(dict(model=args.model, device=mx.device_info()["device_name"],
                          mlx=version("mlx"), mlx_lm=version("mlx-lm"), precision="fp16",
                          text_sha256=sha256(data).hexdigest(), scored_tokens=args.tokens,
                          block=args.block, repeats=args.repeats, layers=len(variants["fused"]),
                          group=64, fraction=0.25, results=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
