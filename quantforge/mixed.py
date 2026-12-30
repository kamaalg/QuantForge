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


def _storage(rows, cols, bits, group):
    return PackedMatrix(np.empty((rows, cols // (32 // bits)), dtype=np.uint32),
                        np.empty((rows, cols // group), dtype=np.float16),
                        np.empty((rows, cols // group), dtype=np.float16),
                        bits, group)


def _error(w, packed, x):
    residual = w - packed.unpack()
    if x is not None:
        residual = residual @ x.T
    return np.sum(residual.astype(np.float64)**2, axis=1)


def calibrate(weights, high_rows, activations=None, group=64, *, block_rows=128):
    """Minimize global squared error for a fixed number of INT8 rows.

    Only packed candidates and scalar savings persist across blocks.
    Set block_rows=None to reproduce the original whole-matrix calculation.
    """
    w = np.asarray(weights)
    if (w.ndim != 2 or not isinstance(high_rows, (int, np.integer))
            or not 0 < high_rows < w.shape[0]):
        raise ValueError("Use a 2D weight matrix and at least one row of each precision")
    if group not in (32, 64, 128) or not w.size or w.shape[1] % group:
        raise ValueError("Expected a nonempty matrix with complete groups of 32, 64 or 128")
    if block_rows is not None and (not isinstance(block_rows, int) or block_rows < 1):
        raise ValueError("block_rows must be positive or None")
    x = None
    if activations is not None:
        x = np.asarray(activations, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != w.shape[1] or not x.size or not np.isfinite(x).all():
            raise ValueError("Expected finite calibration vectors matching the input width")

    rows, cols = w.shape
    if block_rows is None or rows <= block_rows:
        w = w.astype(np.float32, copy=False)
        low, high = pack(w, 4, group), pack(w, 8, group)
        savings = _error(w, low, x) - _error(w, high, x)
    else:
        low = _storage(rows, cols, 4, group)
        high = _storage(rows, cols, 8, group)
        savings = np.zeros(rows, dtype=np.float64)
        for start in range(0, rows, block_rows):
            region = slice(start, min(start + block_rows, rows))
            part = w[region].astype(np.float32, copy=False)
            for dst, sign in ((low, 1), (high, -1)):
                candidate = pack(part, dst.bits, group)
                dst.words[region] = candidate.words
                dst.scales[region] = candidate.scales
                dst.offsets[region] = candidate.offsets
                savings[region] += sign * _error(part, candidate, x)

    # Rank once across all rows. A separate quota per block would change the
    # optimum and make the output depend on the chosen working-set size.
    ranked = np.argsort(-savings, kind="stable")
    hi, lo = np.sort(ranked[:high_rows]), np.sort(ranked[high_rows:])
    restore = np.argsort(np.concatenate([lo, hi])).astype(np.int32)
    return MixedMatrix(_slice(low, lo), _slice(high, hi), restore)
