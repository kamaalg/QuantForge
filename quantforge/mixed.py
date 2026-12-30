"""Allocate extra precision to the rows that reduce projection error most."""
from dataclasses import dataclass

import numpy as np

from .packing import PackedMatrix, pack


@dataclass(frozen=True)
class MixedMatrix:
    low: PackedMatrix
    high: PackedMatrix
    restore: np.ndarray

    @property
    def nbytes(self):
        return self.low.nbytes + self.high.nbytes + self.restore.nbytes

    def unpack(self):
        return np.concatenate([self.low.unpack(), self.high.unpack()])[self.restore]


def _slice(packed, rows):
    return PackedMatrix(packed.words[rows], packed.scales[rows], packed.offsets[rows],
                        packed.bits, packed.group)


def calibrate(weights, high_rows, activations=None, group=64):
    """Minimize squared error at a fixed number of INT8 rows.

    Without activations, minimize weight error. With activations, minimize
    projection error on those tokens. Each row has the same upgrade cost.
    """
    w = np.asarray(weights, dtype=np.float32)
    if (w.ndim != 2 or not isinstance(high_rows, (int, np.integer))
            or not 0 < high_rows < w.shape[0]):
        raise ValueError("Use a 2D weight matrix and at least one row of each precision")
    if activations is not None:
        x = np.asarray(activations, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != w.shape[1] or not x.size or not np.isfinite(x).all():
            raise ValueError("Expected finite calibration vectors matching the input width")

    def error(packed):
        residual = w - packed.unpack()
        if activations is not None:
            residual = residual @ x.T
        return np.sum(residual.astype(np.float64)**2, axis=1)

    low = pack(w, 4, group)
    high = pack(w, 8, group)
    savings = error(low) - error(high)
    ranked = np.argsort(-savings, kind="stable")
    hi, lo = np.sort(ranked[:high_rows]), np.sort(ranked[high_rows:])
    restore = np.argsort(np.concatenate([lo, hi])).astype(np.int32)
    return MixedMatrix(_slice(low, lo), _slice(high, hi), restore)
