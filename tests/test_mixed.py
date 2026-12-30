from itertools import combinations

import numpy as np
import pytest

from quantforge.mixed import calibrate
from quantforge.packing import pack


@pytest.mark.parametrize("high_rows", [1, 3, 5])
def test_exact_selection_against_exhaustive_search(high_rows):
    rng = np.random.default_rng(17)
    w = rng.normal(size=(6, 64)).astype(np.float32)
    x = rng.normal(size=(12, 64)).astype(np.float32)
    result = calibrate(w, high_rows, x)
    low, high = pack(w, 4).unpack(), pack(w, 8).unpack()

    def loss(reconstructed):
        return np.sum(((w - reconstructed) @ x.T)**2)

    candidates = []
    for rows in combinations(range(len(w)), high_rows):
        candidate = low.copy()
        candidate[list(rows)] = high[list(rows)]
        candidates.append(loss(candidate))
    assert loss(result.unpack()) == pytest.approx(min(candidates))
    assert result.nbytes == 6 * (32 + 4 + 4) + high_rows * 32


def test_activation_ranking_differs_from_weight_ranking():
    w = np.zeros((2, 64))
    w[0, :3] = [0, 20, 2]
    w[1, 3:6] = [0, 1, 0.1]
    x = np.eye(64)[5:6]
    assert calibrate(w, 1).restore.tolist() == [1, 0]
    assert calibrate(w, 1, x).restore.tolist() == [0, 1]


@pytest.mark.parametrize("count,inputs", [(0, None), (2, None), (1.5, None), (1, [[]]),
                                         (1, np.full((1, 64), np.nan))])
def test_bad_calibration(count, inputs):
    with pytest.raises(ValueError):
        calibrate(np.ones((2, 64)), count, inputs)


def test_metal_restores_row_order():
    import mlx.core as mx
    from quantforge.metal import MixedMetalMatrix

    rng = np.random.default_rng(14)
    x = rng.normal(size=(8, 128)).astype(np.float16)
    mixed = calibrate(rng.normal(size=(17, 128)), 3, x[:-1])
    kernel = MixedMetalMatrix(mixed)
    np.testing.assert_allclose(np.array(kernel(mx.array(x[-1]))),
                               mixed.unpack() @ x[-1].astype(np.float32), atol=1e-4)


def test_calibration_restores_layers_on_failure():
    from types import SimpleNamespace
    import mlx.core as mx
    from quantforge.calibration import collect

    dense = SimpleNamespace(weight=mx.ones((4, 64)))
    packed = SimpleNamespace(weight=mx.array([0], dtype=mx.uint32))
    layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=proj)) for proj in (dense, packed)]
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    with pytest.raises(ValueError, match="dense checkpoint"):
        list(collect(model, None, [0, 1]))
    assert layers[0].mlp.down_proj is dense
    assert layers[1].mlp.down_proj is packed


@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("high_rows", [1, 7, 16])
def test_fused_mixed_matches_two_dispatches(group, high_rows):
    import mlx.core as mx
    from quantforge.metal import MixedMetalMatrix

    rng = np.random.default_rng(23)
    weights = rng.normal(size=(17, 5*group))
    mixed = calibrate(weights, high_rows, group=group)
    op = MixedMetalMatrix(mixed)
    vector = mx.array(rng.normal(size=5*group).astype(np.float16))
    split = mx.concatenate([op.low(vector), op.high(vector)])[mx.array(mixed.restore)]
    np.testing.assert_allclose(np.array(op(vector)), np.array(split), atol=1e-5, rtol=1e-5)


def test_invalid_output_order_is_rejected():
    from dataclasses import replace
    from quantforge.metal import MixedMetalMatrix

    packed = calibrate(np.ones((4, 64)), 1)
    with pytest.raises(ValueError, match="permutation"):
        MixedMetalMatrix(replace(packed, restore=np.array([0, 1, 1, 3])))
