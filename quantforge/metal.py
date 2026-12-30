"""Single-vector decode kernel with weight storage shared by both GPU paths."""
from functools import cache
from pathlib import Path

import mlx.core as mx

from .packing import PackedMatrix


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="quantforge_matvec",
        input_names=["words", "scales", "offsets", "x"],
        output_names=["out"],
        source=Path(__file__).with_name("matvec.metal").read_text(),
    )


class MetalMatrix:
    def __init__(self, packed: PackedMatrix):
        self.rows, self.cols = packed.shape
        self.group, self.bits = packed.group, packed.bits
        self.words = mx.array(packed.words)
        self.scales = mx.array(packed.scales)
        self.offsets = mx.array(packed.offsets)

    def __call__(self, x):
        if x.shape != (self.cols,) or x.dtype != mx.float16:
            raise ValueError(f"Expected a float16 vector of length {self.cols}")
        return _kernel()(
            inputs=[self.words, self.scales, self.offsets, x],
            template=[("BITS", self.bits), ("GROUP", self.group), ("COLS", self.cols)],
            grid=(self.rows * 32, 1, 1),
            threadgroup=(min(128, self.rows * 32), 1, 1),
            output_shapes=[(self.rows,)],
            output_dtypes=[mx.float32],
        )[0]

    def native(self, x):
        return mx.quantized_matmul(
            x[None, :], self.words, scales=self.scales, biases=self.offsets,
            transpose=True, group_size=self.group, bits=self.bits,
        )[0]


class MixedMetalMatrix:
    """Run two homogeneous kernels, then restore the original output order."""

    def __init__(self, mixed):
        self.low = MetalMatrix(mixed.low)
        self.high = MetalMatrix(mixed.high)
        self.restore = mx.array(mixed.restore)

    def __call__(self, x):
        return mx.concatenate([self.low(x), self.high(x)])[self.restore]
