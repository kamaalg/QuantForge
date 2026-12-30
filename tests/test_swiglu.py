from dataclasses import replace

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

from quantforge.mixed import calibrate
from quantforge.swiglu import MixedSwiGLU, compare


def pair(group=64):
    rng = np.random.default_rng(19)
    return [calibrate(rng.standard_normal((71, 128)) / 12, count, group=group)
            for count in [7, 41]]


@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("shape", [(128,), (1, 128), (3, 7, 128), (64, 128)])
def test_independent_partitions_and_tail_threads(group, shape):
    gate, up = pair(group)
    op = MixedSwiGLU(gate, up)
    assert sum(v.nbytes for _, v in tree_flatten(op.parameters())) == gate.nbytes + up.nbytes
    x = np.random.default_rng(31).standard_normal(shape).astype(np.float16)
    g = x.astype(np.float32) @ gate.unpack().T
    u = x.astype(np.float32) @ up.unpack().T
    reference = g * u / (1 + np.exp(-g))
    for fused in [False, True]:
        y = op(mx.array(x), fused=fused)
        assert y.dtype == mx.float16
        np.testing.assert_allclose(np.array(y), reference, atol=0.007, rtol=0.005)


def test_invalid_shapes_orders_and_dtypes():
    gate, up = pair()
    for bad in [replace(up, restore=up.restore*0), replace(up, restore=up.restore[:-1]),
                replace(up, restore=up.restore.astype(float)), pair(32)[1]]:
        with pytest.raises(ValueError):
            MixedSwiGLU(gate, bad)
    op = MixedSwiGLU(gate, up)
    for bad in [mx.zeros((128,)), mx.zeros((0, 128), mx.float16), mx.zeros((129,), mx.float16)]:
        with pytest.raises(ValueError):
            op(bad)


def test_benchmark_checks_compiled_graphs():
    row = compare(*pair(), {"test": mx.ones((9, 128), mx.float16)}, 2)["test"]
    assert max(row["relative_l2_vs_mlx"].values()) < 0.002
    assert all(len(v) == 2 for v in row["samples_us"].values())


def test_mlp_integration_and_storage():
    import mlx.nn as nn
    from quantforge.swiglu_eval import MixedMLP

    gate, up = pair()
    down = nn.Linear(71, 128, bias=False)
    down.set_dtype(mx.float16)
    x = mx.array(np.random.default_rng(3).standard_normal((2, 15, 128)).astype(np.float16))
    base = MixedMLP(gate, up, down, mode="compiled_mlx")
    stacked = MixedMLP(gate, up, down, mode="stacked_mlx")
    op = MixedMLP(gate, up, down, mode="fused")
    assert op.down_proj is down
    assert sum(v.nbytes for _, v in tree_flatten(op.parameters())) == (
        gate.nbytes + up.nbytes + down.weight.nbytes)
    np.testing.assert_allclose(np.array(op(x)), np.array(base(x)), atol=0.003, rtol=0.005)
    np.testing.assert_allclose(np.array(op(x)), np.array(stacked(x)), atol=0.003, rtol=0.005)
