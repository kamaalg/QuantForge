import numpy as np
import pytest

from quantforge.packing import pack


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group", [32, 64, 128])
def test_round_trip(bits, group):
    w = np.random.default_rng(100).normal(size=(5, group*3)).astype(np.float16)
    w[0, :group] = -3.5
    q = pack(w, bits, group)
    assert q.nbytes == w.size * bits // 8 + w.size // group * 4
    diff = abs(w-q.unpack()).reshape(5, 3, group)
    assert (diff <= q.scales[..., None]*0.51 + 0.002).all()
    assert np.all(q.unpack()[0, :group] == -3.5)


def test_word_order():
    w = np.tile(np.arange(16), (1, 4))
    assert pack(w).words[0, 0] == 0x76543210


@pytest.mark.parametrize("w", [np.zeros((1, 7)), np.full((1, 64), np.inf), np.array([])])
def test_invalid(w):
    with pytest.raises(ValueError):
        pack(w)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group", [32, 64, 128])
def test_fused_matvec(bits, group):
    import mlx.core as mx
    from quantforge.metal import MetalMatrix

    rng = np.random.default_rng(123)
    q = pack(rng.normal(size=(7, group*5)), bits, group)
    x = rng.normal(size=group*5).astype(np.float16)
    matrix = MetalMatrix(q)
    expected = q.unpack() @ x.astype(np.float32)
    np.testing.assert_allclose(np.array(matrix(mx.array(x))), expected, atol=1e-4)
    np.testing.assert_allclose(np.array(matrix.native(mx.array(x))), expected, atol=0.05)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("tile", [1, 2, 4, 8])
@pytest.mark.parametrize("rows,cols,group", [(1, 32, 32), (19, 320, 64), (33, 1152, 128)])
def test_tiled_kernel_handles_tail_rows_and_columns(bits, tile, rows, cols, group):
    import mlx.core as mx
    from quantforge.metal import MetalMatrix

    rng = np.random.default_rng(10)
    w = rng.normal(size=(rows, cols))
    w[0, :group] = -1.25
    q = pack(w, bits, group)
    x = rng.normal(size=cols).astype(np.float16)
    got = MetalMatrix(q)(mx.array(x), tile=tile)
    np.testing.assert_allclose(np.array(got), q.unpack() @ x.astype(np.float32),
                               atol=1e-4, rtol=1e-5)


def test_tiled_offset_activation():
    import mlx.core as mx
    from quantforge.metal import MetalMatrix

    rng = np.random.default_rng(31)
    packed = pack(rng.normal(size=(11, 64)), 4, 64)
    x = rng.normal(size=65).astype(np.float16)
    y = MetalMatrix(packed)(mx.array(x)[1:], tile=2)
    np.testing.assert_allclose(np.array(y), packed.unpack() @ x[1:].astype(np.float32), atol=1e-4)
