"""Groupwise affine quantization. Each row starts at a word boundary."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PackedMatrix:
    words: np.ndarray
    scales: np.ndarray
    offsets: np.ndarray
    bits: int
    group: int

    @property
    def shape(self):
        rows, groups = self.scales.shape
        return rows, groups * self.group

    @property
    def nbytes(self):
        return self.words.nbytes + self.scales.nbytes + self.offsets.nbytes

    def unpack(self):
        shifts = np.arange(0, 32, self.bits, dtype=np.uint32)
        codes = (self.words[..., None] >> shifts) & ((1 << self.bits) - 1)
        codes = codes.reshape(*self.scales.shape, self.group).astype(np.float32)
        weights = codes * self.scales[..., None] + self.offsets[..., None]
        return weights.reshape(self.shape)


def pack(weights, bits=4, group=64):
    """Store low columns in low bits, with float16 scales and offsets."""
    w = np.asarray(weights, dtype=np.float32)
    if bits not in (4, 8) or group not in (32, 64, 128):
        raise ValueError("Use 4 or 8 bits and groups of 32, 64 or 128")
    if w.ndim != 2 or not w.size or w.shape[1] % group:
        raise ValueError("Expected a nonempty matrix with complete groups")
    if not np.isfinite(w).all() or np.abs(w).max() > np.finfo(np.float16).max:
        raise ValueError("Weights must be finite and within float16 range")
    blocks = w.reshape(w.shape[0], -1, group)
    levels = (1 << bits) - 1
    low = blocks.min(axis=-1)
    offsets = low.astype(np.float16)
    scales = ((blocks.max(axis=-1) - low) / levels).astype(np.float16)
    # Constant or sub-resolution blocks use code zero and just the offset.
    codes = np.zeros_like(blocks)
    np.divide(blocks - offsets[..., None], scales[..., None],
              out=codes, where=scales[..., None] != 0)
    codes = np.rint(codes).clip(0, levels).astype(np.uint32)
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    words = np.bitwise_or.reduce(codes.reshape(w.shape[0], -1, len(shifts)) << shifts, axis=-1)
    return PackedMatrix(words, scales, offsets, bits, group)
