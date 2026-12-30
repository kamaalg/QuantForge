"""Single-vector decode kernel with weight storage shared by both GPU paths."""
from functools import cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from .packing import PackedMatrix


@cache
def _kernel(name):
    return mx.fast.metal_kernel(
        name="quantforge_" + name,
        input_names=(["low_words", "low_scales", "low_offsets", "high_words",
                      "high_scales", "high_offsets", "destinations", "x"]
                     if name in ("mixed", "batch") else ["words", "scales", "offsets", "x"]),
        output_names=["out"],
        source=Path(__file__).with_name(name + ".metal").read_text(),
    )


class MetalMatrix:
    def __init__(self, packed: PackedMatrix):
        self.rows, self.cols = packed.shape
        self.group, self.bits = packed.group, packed.bits
        self.words = mx.array(packed.words)
        self.scales = mx.array(packed.scales)
        self.offsets = mx.array(packed.offsets)

    def __call__(self, x, *, tile=0):
        """Use tile=0 for the original kernel or 1/2/4/8 rows per SIMD group."""
        if tile not in (0, 1, 2, 4, 8):
            raise ValueError("Invalid row tile")
        if x.shape != (self.cols,) or x.dtype != mx.float16:
            raise ValueError(f"Expected a float16 vector of length {self.cols}")
        template = [("BITS", self.bits), ("GROUP", self.group), ("COLS", self.cols)]
        threads = self.rows * 32
        if tile:
            template.extend([("ROW_TILE", tile), ("ROWS", self.rows)])
            threads = ((self.rows + tile - 1) // tile) * 32
        return _kernel("tiled" if tile else "matvec")(
            inputs=[self.words, self.scales, self.offsets, x],
            template=template,
            grid=(threads, 1, 1),
            threadgroup=(min(128, threads), 1, 1),
            output_shapes=[(self.rows,)],
            output_dtypes=[mx.float32],
        )[0]

    def native(self, x):
        return mx.quantized_matmul(
            x[None, :], self.words, scales=self.scales, biases=self.offsets,
            transpose=True, group_size=self.group, bits=self.bits,
        )[0]


class MixedMetalMatrix:
    """Fuse both precision groups and row restoration into one dispatch."""

    def __init__(self, mixed):
        self.low = MetalMatrix(mixed.low)
        self.high = MetalMatrix(mixed.high)
        self.rows = self.low.rows + self.high.rows
        if (self.low.bits != 4 or self.high.bits != 8 or self.low.cols != self.high.cols
                or self.low.group != self.high.group):
            raise ValueError("Expected compatible INT4 and INT8 partitions")
        if not np.array_equal(np.sort(mixed.restore), np.arange(self.rows)):
            raise ValueError("Row restoration must be a permutation")
        self.destinations = mx.array(np.argsort(mixed.restore).astype(np.int32))

    def __call__(self, x):
        """Project one FP16 vector or a [batch, input_features] array."""
        lo, hi = self.low, self.high
        if (x.ndim not in (1, 2) or x.shape[-1] != lo.cols or x.size == 0
                or x.dtype != mx.float16):
            raise ValueError(f"Expected one or more float16 vectors of length {lo.cols}")
        template = [("COLS", lo.cols), ("GROUP", lo.group), ("LOW_ROWS", lo.rows)]
        kernel = "mixed"
        threads = self.rows * 32
        if x.ndim == 2 and x.shape[0] > 1:
            batch = x.shape[0]
            tile = 8 if batch >= 8 else min(batch, 4)
            threads *= (batch + tile - 1) // tile
            template.extend([("ROWS", self.rows), ("BATCH", batch), ("VECTORS", tile)])
            kernel = "batch"
        return _kernel(kernel)(
            inputs=[lo.words, lo.scales, lo.offsets, hi.words, hi.scales, hi.offsets,
                    self.destinations, x],
            template=template,
            grid=(threads, 1, 1),
            threadgroup=(min(128, threads), 1, 1),
            output_shapes=[(*x.shape[:-1], self.rows)],
            output_dtypes=[mx.float32],
        )[0]
