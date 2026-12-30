"""Evaluate quantized transformer projections together on held-out text."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from .calibration import CALIBRATION, Capture
from .mixed import MixedMatrix, calibrate
from .packing import pack


class PackedLinear(nn.Module):
    """Batched inference on the packed representation using MLX's native GEMM."""

    def __init__(self, matrix):
        super().__init__()
        self.bits = matrix.bits
        self.group = matrix.group
        self.words = mx.array(matrix.words)
        self.scales = mx.array(matrix.scales)
        self.offsets = mx.array(matrix.offsets)

    def __call__(self, x):
        y = mx.quantized_matmul(x.astype(mx.float16), self.words, self.scales,
                                self.offsets, transpose=True, bits=self.bits,
                                group_size=self.group)
        return y.astype(x.dtype)


class MixedLinear(nn.Module):
    def __init__(self, matrix: MixedMatrix):
        super().__init__()
        self.low = PackedLinear(matrix.low)
        self.high = PackedLinear(matrix.high)
        self.order = mx.array(matrix.restore)

    def __call__(self, x):
        return mx.take(mx.concatenate([self.low(x), self.high(x)], axis=-1),
                       self.order, axis=-1)


def projections(model):
    for layer in model.model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            yield layer.self_attn, name
        for name in ("gate_proj", "up_proj", "down_proj"):
            yield layer.mlp, name


@contextmanager
def replace(slots, modules):
    saved = []
    try:
        for (owner, name), module in zip(slots, modules, strict=True):
            saved.append((owner, name, getattr(owner, name)))
            setattr(owner, name, module)
        yield
    finally:
        for owner, name, original in saved:
            setattr(owner, name, original)


def activations(model, tokenizer, slots):
    captures = [Capture(getattr(owner, name)) for owner, name in slots]
    with replace(slots, captures):
        for line in CALIBRATION:
            model(mx.array([tokenizer.encode(line)]))
    return [np.concatenate(c.samples) for c in captures]


def quantize(slots, scheme, samples, fraction, group):
    for idx, (owner, name) in enumerate(slots):
        linear = getattr(owner, name)
        if "bias" in linear or linear.weight.dtype == mx.uint32:
            raise ValueError("Expected bias-free dense projections")
        w = np.array(linear.weight.astype(mx.float16))
        if scheme in ("int4", "int8"):
            yield PackedLinear(pack(w, int(scheme[-1]), group))
        else:
            x = samples[idx] if scheme == "activation_ranked" else None
            yield MixedLinear(calibrate(w, round(len(w)*fraction), x, group))


def score(model, ids, block_size):
    """Score each transition exactly once, resetting attention at block edges."""
    total, hits = 0.0, 0
    if len(ids) < 2 or block_size < 1:
        raise ValueError("Need at least one transition and a positive block size")
    for i in range(0, len(ids)-1, block_size):
        window = mx.array([ids[i:i+block_size+1]])
        logits = model(window[:, :-1]).astype(mx.float32)
        labels = window[:, 1:]
        loss = nn.losses.cross_entropy(logits, labels, reduction="sum")
        correct = mx.sum(mx.argmax(logits, axis=-1) == labels)
        mx.eval(loss, correct)
        total += loss.item()
        hits += correct.item()
    nll = total / (len(ids)-1)
    return {"nll": nll, "perplexity": math.exp(nll), "top1_accuracy": hits/(len(ids)-1),
            "model_bytes": sum(a.nbytes for _, a in tree_flatten(model.parameters()))}


def main():
    from mlx_lm import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", type=Path, required=True, help="Local UTF-8 evaluation corpus")
    parser.add_argument("--tokens", type=int, default=4096, help="Number of next tokens to score")
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--group", type=int, choices=(32, 64, 128), default=64)
    args = parser.parse_args()
    if min(args.tokens, args.block) < 1 or not 0 < args.fraction < 1:
        parser.error("Use positive lengths and an INT8 fraction between zero and one")
    model, tokenizer = load(args.model)
    data = args.text.read_bytes()
    ids = tokenizer.encode(data.decode("utf-8"), add_special_tokens=False)[:args.tokens+1]
    if len(ids) != args.tokens + 1:
        parser.error(f"Text provides only {len(ids)-1} transitions, reduce --tokens")
    slots = list(projections(model))
    report = {
        "model": args.model, "device": mx.device_info()["device_name"],
        "mlx": version("mlx"), "mlx_lm": version("mlx-lm"),
        "text_sha256": sha256(data).hexdigest(), "scored_tokens": args.tokens,
        "block": args.block, "group": args.group, "fraction": args.fraction,
        "projection_count": len(slots),
        "results": {"dense": score(model, ids, args.block)},
    }
    samples = activations(model, tokenizer, slots)
    for scheme in ("int4", "weight_ranked", "activation_ranked", "int8"):
        modules = quantize(slots, scheme, samples, args.fraction, args.group)
        with replace(slots, modules):
            report["results"][scheme] = score(model, ids, args.block)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
