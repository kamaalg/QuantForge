"""Measure projection error on held-out SmolLM2 activations."""
import argparse
import json
from importlib.metadata import version

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .metal import MetalMatrix, MixedMetalMatrix
from .mixed import calibrate
from .packing import pack


CALIBRATION = (
    "A lighthouse stood on a narrow strip of land between the bay and the sea.",
    "def triangular(n):\n    return n * (n + 1) // 2",
    "The sum of the interior angles of a triangle equals 180 degrees.",
    "Write a SQL query to retrieve the five largest cities by population.",
    "When rain falls on a forest, some of it evaporates from the leaves.",
    "Given a list of integers, sort it in ascending order without modifying the input.",
)
HELD_OUT = (
    "In a small town by the sea, a young scientist discovered",
    "def square(x):\n    return x * x\n\ndef cube(x):\n    return",
    "How many minutes are there in three and a half hours?",
    "Explain why the sky appears blue in the afternoon and red at sunset.",
    '{"sensor": "temperature", "unit": "C", "readings": [17, 18, 21]}',
)


class Capture(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.projection = projection
        self.samples = []

    def __call__(self, x):
        sample = x.reshape(-1, x.shape[-1]).astype(mx.float16)
        self.samples.append(np.array(sample))
        return self.projection(x)


def collect(model, tokenizer, layers):
    """Record dense-model inputs for each layer in one pass over the corpus."""
    captures = {}
    try:
        for layer in layers:
            mlp = model.model.layers[layer].mlp
            if mlp.down_proj.weight.dtype == mx.uint32:
                raise ValueError("Use a dense checkpoint to avoid re-quantizing packed weights")
            captures[layer] = Capture(mlp.down_proj)
            mlp.down_proj = captures[layer]
        for text in CALIBRATION + HELD_OUT:
            model(mx.array([tokenizer.encode(text)]))
    finally:
        for layer, capture in captures.items():
            model.model.layers[layer].mlp.down_proj = capture.projection
    split = len(CALIBRATION)
    for layer, capture in captures.items():
        yield (layer, np.array(capture.projection.weight.astype(mx.float16)),
               np.concatenate(capture.samples[:split]), np.concatenate(capture.samples[split:]))


def evaluate(weights, train, test, high_rows, group):
    w = weights.astype(np.float32)
    target = test.astype(np.float32) @ w.T
    results = {}
    variants = {
        "int4": pack(w, 4, group),
        "weight_ranked": calibrate(w, high_rows, group=group),
        "activation_ranked": calibrate(w, high_rows, train, group),
        "int8": pack(w, 8, group),
    }
    for name, packed in variants.items():
        kernel = (MetalMatrix(packed) if name in ("int4", "int8")
                  else MixedMetalMatrix(packed))
        output = np.array(mx.stack([kernel(mx.array(x)) for x in test]))
        reference = test.astype(np.float32) @ packed.unpack().T
        np.testing.assert_allclose(output, reference, atol=0.002, rtol=0.0001)
        results[name] = {
            "bytes": packed.nbytes,
            "compression_vs_fp16": weights.nbytes / packed.nbytes,
            "relative_l2": float(np.linalg.norm(output-target) / np.linalg.norm(target)),
            "max_abs_vs_unpack": float(np.max(np.abs(output-reference))),
        }
    return results


def main():
    from mlx_lm import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Dense SmolLM2 MLX checkpoint")
    layers = parser.add_mutually_exclusive_group()
    layers.add_argument("--layer", type=int, default=0)
    layers.add_argument("--all-layers", action="store_true")
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--group", type=int, choices=[32, 64, 128], default=64)
    args = parser.parse_args()
    if not 0 < args.fraction < 1:
        parser.error("The fraction of INT8 rows must be between zero and one")
    model, tokenizer = load(args.model)
    count = len(model.model.layers)
    if not 0 <= args.layer < count:
        parser.error(f"Layer must be between 0 and {count-1}")
    layers = range(count) if args.all_layers else [args.layer]
    report = {
        "model": args.model, "device": mx.device_info()["device_name"],
        "mlx": version("mlx"), "mlx_lm": version("mlx-lm"),
        "group": args.group,
    }
    records = []
    for layer, w, train, test in collect(model, tokenizer, layers):
        high_rows = round(w.shape[0] * args.fraction)
        if not 0 < high_rows < w.shape[0]:
            parser.error("The fraction must leave at least one row at each precision")
        records.append({
            "layer": layer, "shape": w.shape, "int8_rows": high_rows,
            "fp16_bytes": w.nbytes, "calibration_tokens": len(train), "held_out_tokens": len(test),
            "results": evaluate(w, train, test, high_rows, args.group),
        })
    if args.all_layers:
        report["layers"] = records
        report["mean_layer_relative_l2"] = {
            variant: float(np.mean([row["results"][variant]["relative_l2"] for row in records]))
            for variant in records[0]["results"]
        }
        report["activation_wins_vs_weight"] = sum(
            row["results"]["activation_ranked"]["relative_l2"]
            < row["results"]["weight_ranked"]["relative_l2"] for row in records
        )
    else:
        report.update(records[0])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
