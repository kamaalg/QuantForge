from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from quantforge.mixed import calibrate
from quantforge.packing import pack
from quantforge.quality import MixedLinear, PackedLinear, replace, score


@pytest.mark.parametrize("bits", [4, 8, None])
def test_batched_projection(bits):
    rng = np.random.default_rng(11)
    w = rng.normal(size=(64, 128)).astype(np.float16)
    x = rng.normal(size=(2, 7, 128)).astype(np.float16)
    if bits:
        packed = pack(w, bits)
        op = PackedLinear(packed)
    else:
        packed = calibrate(w, 16, x[0])
        op = MixedLinear(packed)
    out = np.array(op(mx.array(x)))
    assert out.shape == (2, 7, 64)
    np.testing.assert_allclose(out, x.astype(np.float32) @ packed.unpack().T, atol=0.05)
    from mlx.utils import tree_flatten
    assert sum(v.nbytes for _, v in tree_flatten(op.parameters())) == packed.nbytes


def test_block_boundary_and_last_partial_window():
    class Toy(nn.Module):
        def __call__(self, tokens):
            return mx.eye(5)[(tokens + 1) % 5]

    for block in [1, 3, 9]:
        metrics = score(Toy(), [0, 1, 2, 3, 4, 0], block)
        assert metrics["top1_accuracy"] == 1
        assert metrics["perplexity"] == pytest.approx(1 + 4/np.e)
    # Last partial block contributes exactly one of five predictions.
    assert score(Toy(), [0, 1, 2, 3, 4, 1], 4)["top1_accuracy"] == 0.8


def test_failed_installation_does_not_mutate_model():
    obj = SimpleNamespace(a=0, b=1)
    with pytest.raises(ValueError):
        with replace([(obj, "a"), (obj, "b")], [2]):
            pytest.fail("incomplete replacement")
    assert (obj.a, obj.b) == (0, 1)
