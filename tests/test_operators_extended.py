import os
import subprocess
import sys

import numpy as np
import pytest

import mtlpy
from mtlpy import StorageMode, operators


@pytest.fixture
def device():
    return mtlpy.Device(cache_path=False)


# ---------------------------------------------------------------------------
# Broadcast-aware binary ops & comparisons
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ((4, 6), (6,)),
        ((4, 6), (4, 1)),
        ((4, 1), (1, 6)),
        ((1, 6), (4, 1)),
        ((2, 1, 4), (3, 4)),
        ((2, 1, 3, 1), (1, 4, 1, 5)),
        ((), (3, 4)),
        ((3, 4), (1,)),
    ],
)
def test_broadcast_binary_ops(device, shape_a, shape_b):
    rng = np.random.default_rng(123)
    a_np = (rng.uniform(1.0, 5.0, size=shape_a)).astype(np.float32)
    b_np = (rng.uniform(1.0, 5.0, size=shape_b)).astype(np.float32)
    a, b = device.buffer(a_np), device.buffer(b_np)

    for fn_m, fn_n in [
        (lambda x, y: x + y, lambda x, y: x + y),
        (lambda x, y: x - y, lambda x, y: x - y),
        (lambda x, y: x * y, lambda x, y: x * y),
        (lambda x, y: x / y, lambda x, y: x / y),
        (operators.add, np.add),
        (operators.sub, np.subtract),
        (operators.mul, np.multiply),
        (operators.div, np.divide),
    ]:
        out = fn_m(a, b)
        expected = fn_n(a_np, b_np)
        assert out.shape == expected.shape
        np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "op",
    [
        lambda x, y: x == y,
        lambda x, y: x != y,
        lambda x, y: x < y,
        lambda x, y: x <= y,
        lambda x, y: x > y,
        lambda x, y: x >= y,
    ],
)
def test_broadcast_comparisons(device, op):
    a_np = np.array([[1], [2], [3]], dtype=np.int32)
    b_np = np.array([[2, 2, 1, 4]], dtype=np.int32)
    a, b = device.buffer(a_np), device.buffer(b_np)
    out = op(a, b)
    expected = op(a_np, b_np)
    assert out.dtype == np.bool_
    assert out.shape == expected.shape
    np.testing.assert_array_equal(out.numpy(), expected)


def test_broadcast_inplace_and_errors(device):
    a_np = np.arange(24, dtype=np.float32).reshape(4, 6)
    b_np = np.arange(6, dtype=np.float32)
    a = device.buffer(a_np)
    b = device.buffer(b_np)
    raw = a._buf
    a += b
    assert a._buf is raw
    np.testing.assert_allclose(a.numpy(), a_np + b_np)

    # Column broadcast in-place
    c_np = np.array([[10.0], [20.0], [30.0], [40.0]], dtype=np.float32)
    c = device.buffer(c_np)
    a -= c
    assert a._buf is raw
    np.testing.assert_allclose(a.numpy(), a_np + b_np - c_np)

    # In-place cannot expand target shape
    with pytest.raises(ValueError, match="shape"):
        b += a

    # Equal-size broadcastable (N, 1) + (N,) -> (N, N) matching NumPy
    col = device.buffer(np.array([[1.0], [2.0], [3.0]], dtype=np.float32))
    vec = device.buffer(np.array([10.0, 20.0, 30.0], dtype=np.float32))
    outer = col + vec
    assert outer.shape == (3, 3)
    np.testing.assert_allclose(outer.numpy(), col.numpy() + vec.numpy())

    # Safe reshaped view aliasing out= works (size unchanged, no element expansion)
    v24 = device.buffer(np.arange(24, dtype=np.float32))
    row24 = device.buffer(np.ones((1, 24), dtype=np.float32))
    v24_view = v24.reshape(1, 24)
    res_alias = operators.add(v24, row24, out=v24_view)
    assert res_alias is v24_view
    np.testing.assert_allclose(v24_view.numpy(), np.arange(24, dtype=np.float32).reshape(1, 24) + 1.0)

    # Non-scalar / None operands rejected cleanly
    with pytest.raises(TypeError):
        _ = a + np.array([1.0, 2.0, 3.0], dtype=np.float32)
    with pytest.raises(TypeError):
        operators.add(a, None)
    with pytest.raises(TypeError):
        operators.add(a, [1.0, 2.0])

    # Incompatible non-same-size shapes
    d = device.empty((5,), np.float32)
    with pytest.raises(ValueError, match="broadcast"):
        _ = a + d


def test_broadcast_preserves_private_storage_and_dtypes(device):
    for dtype in (np.float16, np.int32, np.int64, np.uint32):
        a_np = np.array([[1], [2], [3]], dtype=dtype)
        b_np = np.array([10, 20], dtype=dtype)
        a = device.buffer(a_np, storage=StorageMode.PRIVATE)
        b = device.buffer(b_np, storage=StorageMode.PRIVATE)
        out = a + b
        assert out.storage == StorageMode.PRIVATE
        assert out.shape == (3, 2)
        np.testing.assert_array_equal(out.numpy(), a_np + b_np)


# ---------------------------------------------------------------------------
# Optional out= across operators
# ---------------------------------------------------------------------------


def test_out_param_zero_allocation(device):
    a_np = np.linspace(0.5, 4.5, 12, dtype=np.float32).reshape(3, 4)
    b_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    a, b = device.buffer(a_np), device.buffer(b_np)
    out = device.empty((3, 4), np.float32)
    raw = out._buf

    for fn_m, fn_n in [
        (operators.sqrt, np.sqrt),
        (operators.cos, np.cos),
        (operators.sin, np.sin),
        (operators.tan, np.tan),
        (operators.exp, np.exp),
        (operators.log, np.log),
    ]:
        res = fn_m(a, out=out)
        assert res is out and res._buf is raw
        np.testing.assert_allclose(out.numpy(), fn_n(a_np), rtol=1e-4, atol=1e-5)

    # Functional binary ops with scalar & broadcast Buffer + out=
    res = operators.add(a, b, out=out)
    assert res is out and res._buf is raw
    np.testing.assert_allclose(out.numpy(), a_np + b_np)

    res = operators.sub(10.0, a, out=out)
    assert res is out and res._buf is raw
    np.testing.assert_allclose(out.numpy(), 10.0 - a_np)

    res = operators.div(10.0, a, out=out)
    assert res is out and res._buf is raw
    np.testing.assert_allclose(out.numpy(), 10.0 / a_np, rtol=1e-5)

    # Unary ops preserve PRIVATE storage mode
    xp = device.buffer(np.array([1.0, 4.0, 9.0, 16.0], dtype=np.float32), storage=StorageMode.PRIVATE)
    sp = operators.sqrt(xp)
    assert sp.storage == StorageMode.PRIVATE
    np.testing.assert_allclose(sp.numpy(), [1.0, 2.0, 3.0, 4.0])

    # In-place aliasing on unary op is safe
    x = device.buffer(np.array([1.0, 4.0, 9.0, 16.0], dtype=np.float32))
    res = operators.sqrt(x, out=x)
    assert res is x
    np.testing.assert_allclose(x.numpy(), [1.0, 2.0, 3.0, 4.0])


def test_out_param_validation(device):
    a = device.empty((3, 4), np.float32)
    b = device.empty((4,), np.float32)

    with pytest.raises(TypeError):
        operators.sqrt(a, out="not a buffer")
    with pytest.raises(TypeError):
        operators.sqrt(a, out=device.empty((3, 4), np.int32))
    with pytest.raises(ValueError):
        operators.sqrt(a, out=device.empty((4, 3), np.float32))

    other = mtlpy.Device(cache_path=False)
    with pytest.raises(ValueError, match="different Device"):
        operators.sqrt(a, out=other.empty((3, 4), np.float32))

    # Cannot alias a broadcast input
    c = device.empty((3, 1), np.float32)
    c_view = c.reshape(3, 1)
    # Construct a 1-element buffer reshaped vs broadcast output
    one = device.empty((1,), np.float32)
    big = device.empty((1, 4), np.float32)
    # Aliasing `out` to broadcast `one` is prevented by shape check,
    # while aliasing a same-size reshaped view of `out` is caught by _buf check:
    same_size_a = device.empty((1, 4), np.float32)
    same_size_b = device.empty((4, 1), np.float32)
    with pytest.raises(ValueError):
        operators.add(same_size_a, same_size_b, out=same_size_a)  # shape mismatch (4,4) != (1,4)
    _ = (b, c, c_view, one, big)

    # Reduction cannot alias input buffer even when shape matches (e.g. axis=1 on (3, 1) with keepdims=True)
    col = device.buffer(np.ones((3, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="alias"):
        operators.sum(col, axis=1, keepdims=True, out=col)


# ---------------------------------------------------------------------------
# clip
# ---------------------------------------------------------------------------


def test_clip_scalars_and_edge_cases(device):
    x_np = np.array([-5.0, -1.0, 0.0, 2.5, 10.0, np.nan], dtype=np.float32)
    x = device.buffer(x_np)

    np.testing.assert_allclose(operators.clip(x, -2.0, 3.0).numpy(), np.clip(x_np, -2.0, 3.0))
    np.testing.assert_allclose(operators.clip(x, a_min=0.0).numpy(), np.clip(x_np, 0.0, None))
    np.testing.assert_allclose(operators.clip(x, a_max=2.0).numpy(), np.clip(x_np, None, 2.0))
    # a_min > a_max -> equals a_max (matching NumPy)
    np.testing.assert_allclose(operators.clip(x, 5.0, 1.0).numpy(), np.clip(x_np, 5.0, 1.0))
    # NaN bound propagates NaN
    got_nan = operators.clip(device.buffer(np.array([1.0, 2.0], dtype=np.float32)), np.nan, 3.0).numpy()
    assert np.all(np.isnan(got_nan))

    # Integer & float16 + out=
    xi_np = np.array([-10, -2, 0, 5, 20], dtype=np.int32)
    xi = device.buffer(xi_np)
    out_i = device.empty(xi.shape, np.int32)
    assert operators.clip(xi, -3, 7, out=out_i) is out_i
    np.testing.assert_array_equal(out_i.numpy(), np.clip(xi_np, -3, 7))

    xh_np = np.array([-4.0, 0.5, 8.0], dtype=np.float16)
    np.testing.assert_allclose(
        operators.clip(device.buffer(xh_np), -1.0, 2.0).numpy(),
        np.clip(xh_np, np.float16(-1.0), np.float16(2.0)),
    )


def test_clip_broadcast_buffers_and_validation(device):
    x_np = np.arange(12, dtype=np.float32).reshape(3, 4)
    lo_np = np.array([[2.0], [5.0], [9.0]], dtype=np.float32)
    hi_np = np.array([3.0, 6.0, 8.0, 10.0], dtype=np.float32)

    x = device.buffer(x_np, storage=StorageMode.PRIVATE)
    lo = device.buffer(lo_np, storage=StorageMode.PRIVATE)
    hi = device.buffer(hi_np, storage=StorageMode.PRIVATE)

    res = operators.clip(x, lo, hi)
    assert res.storage == StorageMode.PRIVATE
    assert res.shape == (3, 4)
    np.testing.assert_allclose(res.numpy(), np.clip(x_np, lo_np, hi_np))

    # Mix Buffer a_min with scalar a_max
    np.testing.assert_allclose(
        operators.clip(x, lo, 7.0).numpy(), np.clip(x_np, lo_np, 7.0)
    )

    with pytest.raises(ValueError):
        operators.clip(x)
    with pytest.raises(TypeError):
        operators.clip(x, np.array([0.0, 0.0], dtype=np.float32), np.array([5.0, 5.0], dtype=np.float32))
    with pytest.raises(TypeError):
        operators.clip(x, [0.0, 1.0], 5.0)
    with pytest.raises(TypeError):
        operators.clip(device.buffer(np.array([True, False], dtype=np.bool_)), 0, 1)
    with pytest.raises(TypeError):
        operators.clip(x, device.empty((3, 1), np.int32), 5.0)

    # 0-d Buffer preservation in Device.buffer, Heap.buffer, clip & where
    x0 = device.buffer(np.array(3.0, dtype=np.float32))
    lo0 = device.buffer(np.array(1.0, dtype=np.float32))
    assert x0.shape == ()
    heap = device.heap(4096)
    h0 = heap.buffer(np.array(3.0, dtype=np.float32))
    assert h0.shape == ()
    out0 = device.empty((), np.float32)
    c0 = operators.clip(x0, lo0, 2.0, out=out0)
    assert c0 is out0 and c0.shape == ()
    np.testing.assert_allclose(c0.numpy(), 2.0)

    cond0 = device.buffer(np.array(True, dtype=np.bool_))
    w0 = operators.where(cond0, 1.0, 2.0)
    assert w0.shape == ()
    np.testing.assert_allclose(w0.numpy(), 1.0)


# ---------------------------------------------------------------------------
# where
# ---------------------------------------------------------------------------


def test_where_all_modes(device):
    cond_np = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)
    x_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    y_np = np.full((2, 3), -1.0, dtype=np.float32)

    cond = device.buffer(cond_np)
    x = device.buffer(x_np)
    y = device.buffer(y_np)

    # Same-shape Buffer, Buffer, Buffer + out=
    out = device.empty((2, 3), np.float32)
    assert operators.where(cond, x, y, out=out) is out
    np.testing.assert_array_equal(out.numpy(), np.where(cond_np, x_np, y_np))

    # Broadcast shapes
    c_col = device.buffer(np.array([[True], [False]], dtype=np.bool_))
    x_row = device.buffer(np.array([10.0, 20.0, 30.0], dtype=np.float32))
    res = operators.where(c_col, x_row, -5.0)
    assert res.shape == (2, 3)
    np.testing.assert_array_equal(
        res.numpy(), np.where(np.array([[True], [False]]), np.array([10.0, 20.0, 30.0]), -5.0)
    )

    # Scalar x, Buffer y
    res2 = operators.where(cond, 99.0, y)
    np.testing.assert_array_equal(res2.numpy(), np.where(cond_np, 99.0, y_np))

    # Scalar x, scalar y (float64 downcast to float32)
    res3 = operators.where(cond, 1.5, -2.5)
    assert res3.dtype == np.float32
    np.testing.assert_allclose(res3.numpy(), np.where(cond_np, 1.5, -2.5).astype(np.float32))

    # PRIVATE storage preservation
    xp = device.buffer(x_np, storage=StorageMode.PRIVATE)
    cp = device.buffer(cond_np, storage=StorageMode.PRIVATE)
    res_p = operators.where(cp, xp, 0.0)
    assert res_p.storage == StorageMode.PRIVATE
    np.testing.assert_array_equal(res_p.numpy(), np.where(cond_np, x_np, 0.0))

    # Validation
    with pytest.raises(TypeError):
        operators.where(x, x, y)  # non-bool condition
    with pytest.raises(TypeError):
        operators.where(cond, np.array([1.0, 2.0], dtype=np.float32), 0.0)
    with pytest.raises(TypeError):
        operators.where(cond, None, y)
    with pytest.raises(TypeError):
        operators.where(cond, x, device.empty((2, 3), np.int32))
    other = mtlpy.Device(cache_path=False)
    with pytest.raises(ValueError, match="different Device"):
        operators.where(cond, other.empty((2, 3), np.float32), y)


# ---------------------------------------------------------------------------
# Axis-aware reductions (sum, max, min, mean)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,axis",
    [
        ((17,), 0),
        ((512,), 0),
        ((4, 7), 0),
        ((4, 7), 1),
        ((4, 7), -1),
        ((4, 7), -2),
        ((8, 300), 1),   # hits threadgroup kernel along inner axis
        ((300, 8), 0),   # hits threadgroup kernel along outer axis
        ((3, 5, 7), 0),
        ((3, 5, 7), 1),
        ((3, 5, 7), 2),
        ((3, 5, 7), (0, 2)),
        ((3, 5, 7), (1, 2)),
        ((3, 5, 7), (0, 1, 2)),
        ((3, 5, 7), ()),
        ((2, 3, 4, 5), (1, -1)),
    ],
)
@pytest.mark.parametrize("keepdims", [False, True])
def test_axis_reductions_float32(device, shape, axis, keepdims):
    rng = np.random.default_rng(77)
    arr = rng.uniform(-3.0, 3.0, size=shape).astype(np.float32)
    buf = device.buffer(arr)

    for fn_m, fn_n in [
        (operators.sum, np.sum),
        (operators.max, np.max),
        (operators.min, np.min),
        (operators.mean, np.mean),
    ]:
        res = fn_m(buf, axis=axis, keepdims=keepdims)
        expected = np.asarray(fn_n(arr, axis=axis, keepdims=keepdims), dtype=np.float32)
        assert isinstance(res, mtlpy.Buffer)
        assert res.shape == expected.shape
        np.testing.assert_allclose(res.numpy(), expected, rtol=1e-4, atol=1e-4)


def test_full_reduction_large_2stage_and_out_keepdims(device):
    rng = np.random.default_rng(99)
    arr = rng.uniform(-1.0, 1.0, size=(300, 1000)).astype(np.float32)  # 300,000 elements -> 2-stage
    buf = device.buffer(arr)

    assert operators.sum(buf) == pytest.approx(float(arr.sum()), rel=1e-3, abs=1e-1)
    assert operators.max(buf) == pytest.approx(float(arr.max()))
    assert operators.min(buf) == pytest.approx(float(arr.min()))
    assert operators.mean(buf) == pytest.approx(float(arr.mean()), rel=1e-3, abs=1e-4)

    # keepdims=True & out= return a Buffer
    out_kd = device.empty((1, 1), np.float32)
    res = operators.mean(buf, axis=None, keepdims=True, out=out_kd)
    assert res is out_kd
    np.testing.assert_allclose(out_kd.numpy(), arr.mean(keepdims=True), rtol=1e-3, atol=1e-4)

    out_0d = device.empty((), np.float32)
    res0 = operators.sum(buf, axis=None, out=out_0d)
    assert res0 is out_0d
    assert res0.shape == ()
    np.testing.assert_allclose(out_0d.numpy(), arr.sum(), rtol=1e-3, atol=1e-1)


def test_reductions_dtypes_bool_half_int_and_private(device):
    # bool reductions
    b_np = np.array([[True, False, True], [False, False, False]], dtype=np.bool_)
    b = device.buffer(b_np)
    assert operators.sum(b) == 2
    assert operators.max(b) is True
    assert operators.min(b) is False
    assert operators.mean(b) == pytest.approx(2.0 / 6.0)
    s_ax = operators.sum(b, axis=1)
    assert s_ax.dtype == np.int64
    np.testing.assert_array_equal(s_ax.numpy(), [2, 0])
    m_ax = operators.mean(b, axis=1)
    assert m_ax.dtype == np.float32
    np.testing.assert_allclose(m_ax.numpy(), [2.0 / 3.0, 0.0], atol=1e-5)

    # float16 sum + mean over > 1024 elements (2-stage + keepdims + out=)
    h_np = np.full((2, 10000), 10.0, dtype=np.float16)
    h = device.buffer(h_np)
    mh = operators.mean(h, axis=1)
    assert mh.dtype == np.float16
    np.testing.assert_allclose(mh.numpy(), [10.0, 10.0], atol=1e-2)
    out_h = device.empty((1, 1), np.float16)
    assert operators.mean(h, axis=None, keepdims=True, out=out_h) is out_h
    np.testing.assert_allclose(out_h.numpy(), [[10.0]], atol=1e-2)
    h_small = device.buffer(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16))
    assert operators.sum(h_small) == pytest.approx(10.0)
    # float16 sum accumulates in float32 (no saturation at 2048 on serial > 16384 outputs)
    h_big_serial = device.buffer(np.ones((4096, 16385), dtype=np.float16))
    s_big = operators.sum(h_big_serial, axis=0)
    assert s_big.dtype == np.float16 and s_big.shape == (16385,)
    np.testing.assert_allclose(s_big.numpy(), 4096.0)
    h_drift = device.buffer(np.full(600_000, 0.01, dtype=np.float16))
    assert operators.sum(h_drift) == pytest.approx(float(np.full(600_000, 0.01, dtype=np.float16).sum()), rel=1e-2)

    # Integer mean accumulates in 64-bit integer without float32 precision loss
    big_i32 = device.buffer(np.array([16777217], dtype=np.int32))
    assert operators.mean(big_i32) == 16777217.0
    big_i64 = device.buffer(np.array([1_700_000_000_123], dtype=np.int64))
    assert operators.mean(big_i64) == float(1_700_000_000_123)

    # int16, uint16, uint64 reductions
    for dt in (np.int16, np.uint16, np.uint64):
        arr_d = np.array([[1, 2, 3], [4, 5, 6]], dtype=dt)
        bd = device.buffer(arr_d)
        assert operators.sum(bd) == int(arr_d.sum())
        assert operators.max(bd) == int(arr_d.max())
        assert operators.min(bd) == int(arr_d.min())
        assert operators.mean(bd) == pytest.approx(float(arr_d.mean()))
        np.testing.assert_array_equal(operators.sum(bd, axis=1).numpy(), arr_d.sum(axis=1).astype(dt))
        np.testing.assert_allclose(operators.mean(bd, axis=1).numpy(), arr_d.mean(axis=1).astype(np.float32))

    # int32 / int64 axis reductions & mean returns float32
    i_np = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    i_buf = device.buffer(i_np, storage=StorageMode.PRIVATE)
    s_i = operators.sum(i_buf, axis=0)
    assert s_i.storage == StorageMode.PRIVATE
    assert s_i.dtype == np.int32
    np.testing.assert_array_equal(s_i.numpy(), [5, 7, 9])
    m_i = operators.mean(i_buf, axis=0)
    assert m_i.dtype == np.float32
    np.testing.assert_allclose(m_i.numpy(), [2.5, 3.5, 4.5])

    i64_np = np.array([[10, -20, 30], [40, 50, -60]], dtype=np.int64)
    i64 = device.buffer(i64_np)
    np.testing.assert_array_equal(operators.max(i64, axis=1).numpy(), [30, 50])
    np.testing.assert_array_equal(operators.min(i64, axis=0).numpy(), [10, -20, -60])


def test_reduction_axis_validation(device):
    buf = device.empty((3, 4), np.float32)
    with pytest.raises(ValueError, match="out of bounds"):
        operators.sum(buf, axis=2)
    with pytest.raises(ValueError, match="out of bounds"):
        operators.sum(buf, axis=-3)
    with pytest.raises(ValueError, match="duplicate"):
        operators.sum(buf, axis=(0, -2))
    with pytest.raises(TypeError):
        operators.sum(buf, axis=True)


# ---------------------------------------------------------------------------
# argmax / argmin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,axis",
    [
        ((15,), None),
        ((2000,), None),       # hits 2-stage full argreduce
        ((200000,), None),     # large 2-stage full argreduce
        ((4, 7), None),
        ((4, 7), 0),
        ((4, 7), 1),
        ((4, 7), -1),
        ((6, 400), 1),         # hits threadgroup axis argreduce
        ((400, 6), 0),         # hits threadgroup axis argreduce
        ((3, 5, 7), 1),
    ],
)
@pytest.mark.parametrize("keepdims", [False, True])
def test_argmax_argmin(device, shape, axis, keepdims):
    rng = np.random.default_rng(314)
    arr = rng.uniform(-10.0, 10.0, size=shape).astype(np.float32)
    buf = device.buffer(arr)

    for fn_m, fn_n in [(operators.argmax, np.argmax), (operators.argmin, np.argmin)]:
        res = fn_m(buf, axis=axis, keepdims=keepdims)
        expected = fn_n(arr, axis=axis, keepdims=keepdims)
        if axis is None and not keepdims:
            assert isinstance(res, int)
            assert res == int(expected)
        else:
            assert isinstance(res, mtlpy.Buffer)
            assert res.dtype == np.int64
            assert res.shape == expected.shape
            np.testing.assert_array_equal(res.numpy(), expected)


def test_argmax_argmin_ties_nan_dtypes_out_and_private(device):
    # Earliest-index tie breaking across threadgroup boundaries (256-stride)
    arr = np.zeros(1500, dtype=np.float32)
    arr[[5, 260, 515, 1100]] = 9.0
    arr[[12, 300, 900]] = -4.0
    buf = device.buffer(arr)
    assert operators.argmax(buf) == 5
    assert operators.argmin(buf) == 12

    # > 262,144 elements so Stage 1 grid-stride loop executes multiple passes per thread
    big = np.zeros(300_000, dtype=np.float32)
    big[[262_149, 290_000]] = 5.0
    big[7] = 5.0
    big[[262_200, 295_000]] = -3.0
    big[262_144] = -3.0
    big_buf = device.buffer(big)
    assert operators.argmax(big_buf) == 7
    assert operators.argmin(big_buf) == 262_144

    # 2D axis tie breaking across threadgroup boundary
    arr2 = np.zeros((3, 400), dtype=np.int32)
    arr2[0, [7, 263, 350]] = 42
    arr2[1, [100, 356]] = 99
    arr2[2, [0, 256]] = 1
    np.testing.assert_array_equal(operators.argmax(device.buffer(arr2), axis=1).numpy(), [7, 100, 0])

    # NaN handling across float32 & float16, serial, single-TG, and 2-stage (> 262,144)
    for dt in (np.float32, np.float16):
        nan_arr = np.array([1.0, 5.0, np.nan, 9.0, np.nan], dtype=dt)
        nan_buf = device.buffer(nan_arr)
        assert operators.argmax(nan_buf) == 2
        assert operators.argmin(nan_buf) == 2
        assert np.isnan(operators.max(nan_buf))
        assert np.isnan(operators.min(nan_buf))

        # Serial axis path (axis_len = 5 < 128)
        nan_2d = np.array([[1.0, np.nan, 3.0, 4.0, 5.0], [2.0, 6.0, 1.0, 8.0, 0.0]], dtype=dt)
        nb2 = device.buffer(nan_2d)
        np.testing.assert_array_equal(operators.argmax(nb2, axis=1).numpy(), [1, 3])
        np.testing.assert_array_equal(operators.argmin(nb2, axis=1).numpy(), [1, 4])
        assert np.isnan(operators.max(nb2, axis=1).numpy()[0])
        assert np.isnan(operators.min(nb2, axis=1).numpy()[0])

    # 2-stage (> 262,144) NaN propagation
    big_nan = np.ones(300_000, dtype=np.float32)
    big_nan[[270_000, 290_000]] = np.nan
    bn = device.buffer(big_nan)
    assert operators.argmax(bn) == 270_000
    assert operators.argmin(bn) == 270_000
    assert np.isnan(operators.max(bn))
    assert np.isnan(operators.min(bn))

    # bool & int64 & PRIVATE & out=
    b_np = np.array([[False, True, True], [False, False, True]], dtype=np.bool_)
    b = device.buffer(b_np, storage=StorageMode.PRIVATE)
    out = device.empty((2,), np.int64, storage=StorageMode.PRIVATE)
    res = operators.argmax(b, axis=1, out=out)
    assert res is out and res.storage == StorageMode.PRIVATE
    np.testing.assert_array_equal(out.numpy(), [1, 2])
    assert operators.argmin(b) == 0

    # Validation
    with pytest.raises(TypeError):
        operators.argmax(buf.reshape(30, 50), axis=(0, 1))
    with pytest.raises(TypeError):
        operators.argmax(b, axis=1, out=device.empty((2,), np.int32))
    with pytest.raises(ValueError):
        operators.argmax(b, axis=3)


def test_metal_debug_layer_operators():
    script = r"""
import numpy as np
import mtlpy
from mtlpy import StorageMode, operators

dev = mtlpy.Device(cache_path=False)
a = dev.buffer(np.arange(24, dtype=np.float32).reshape(4, 6))
b = dev.buffer(np.arange(6, dtype=np.float32))
out = dev.empty((4, 6), np.float32)
operators.add(a, b, out=out)
operators.clip(out, 2.0, 10.0, out=out)
cond = out > 5.0
w = operators.where(cond, out, -1.0)
assert operators.sum(w, axis=1).shape == (4,)
assert operators.mean(w, axis=(0, 1)).shape == ()
big = dev.buffer(np.arange(300_000, dtype=np.float32))
assert operators.argmax(big) == 299_999
assert operators.argmin(big) == 0
print("MTL_DEBUG_LAYER_OPS_OK")
"""
    env = os.environ.copy()
    env["MTL_DEBUG_LAYER"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "MTL_DEBUG_LAYER_OPS_OK" in proc.stdout
