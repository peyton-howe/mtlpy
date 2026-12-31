"""Tests for complex64 Buffer arithmetic against NumPy."""
import operator

import numpy as np
import pytest

from mtlpy import StorageMode, fft, operators

ARITHMETIC = [operator.add, operator.sub, operator.mul, operator.truediv]


def random_complex(shape, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)


def random_real(shape, seed=1):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def assert_close(buf, expected):
    got = buf.numpy()
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("op", ARITHMETIC)
@pytest.mark.parametrize("make_a,make_b", [
    (random_complex, random_complex),
    (random_complex, random_real),
    (random_real, random_complex),
])
@pytest.mark.parametrize("shape_b", [(6, 50), (50,), (6, 1)])
def test_binary(device, op, make_a, make_b, shape_b):
    a, b = make_a((6, 50)), make_b(shape_b, seed=2)
    assert_close(op(device.buffer(a), device.buffer(b)), op(a, b))
    assert_close(op(device.buffer(b), device.buffer(a)), op(b, a))


@pytest.mark.parametrize("op", ARITHMETIC)
@pytest.mark.parametrize("scalar", [3, 0.5, 2 - 1j, np.complex64(1j)])
def test_scalar_with_complex_buffer(device, op, scalar):
    a = random_complex((4, 9))
    assert_close(op(device.buffer(a), scalar), op(a, np.complex64(scalar)))
    if not isinstance(scalar, np.generic):   # NumPy scalars take over the left side
        assert_close(op(scalar, device.buffer(a)), op(np.complex64(scalar), a))


@pytest.mark.parametrize("op", ARITHMETIC)
def test_complex_scalar_promotes_float32_buffer(device, op):
    a = random_real((4, 9))
    assert_close(op(device.buffer(a), 2 - 1j), op(a, np.complex64(2 - 1j)))
    assert_close(op(2 - 1j, device.buffer(a)), op(np.complex64(2 - 1j), a))


@pytest.mark.parametrize("op", [operator.iadd, operator.isub, operator.imul, operator.itruediv])
def test_in_place(device, op):
    a = random_complex((4, 9))
    for other in (random_complex((4, 9), seed=3), random_real((4, 9)), random_real((9,)), 1 + 2j):
        buf = device.buffer(a)
        rhs = device.buffer(other) if isinstance(other, np.ndarray) else other
        assert op(buf, rhs) is buf
        assert_close(buf, op(a.copy(), other))


def test_functional_ops_and_out(device):
    a, b = random_complex((4, 9)), random_real((4, 9))
    out = device.empty((4, 9), np.complex64)
    assert operators.mul(device.buffer(a), device.buffer(b), out=out) is out
    assert_close(out, a * b)


def test_extreme_magnitudes_do_not_overflow(device):
    a = np.array([1e30 + 1e30j, 1e-30 + 1e-30j, 3e30 - 4e30j], np.complex64)
    b = np.array([2e30 + 0j, 1e-30 - 1e-30j, 1e30j], np.complex64)
    quotient = (device.buffer(a) / device.buffer(b)).numpy()
    np.testing.assert_allclose(quotient, a / b, rtol=2e-6, atol=1e-6)
    np.testing.assert_allclose(abs(device.buffer(a)).numpy(), np.abs(a), rtol=2e-6)


def test_abs_of_non_finite_values(device):
    inf, nan = np.inf, np.nan
    a = np.array([inf, complex(1, inf), complex(-inf, 2), complex(nan, inf),
                  complex(nan, 1), complex(1, nan)], np.complex64)
    np.testing.assert_array_equal(abs(device.buffer(a)).numpy(), np.abs(a))


def test_negate_and_parts(device):
    a = random_complex((4, 9))
    buf = device.buffer(a)
    assert_close(-buf, -a)
    assert_close(abs(buf), np.abs(a))
    assert_close(operators.conj(buf), a.conj())
    assert_close(operators.real(buf), a.real)
    assert_close(operators.imag(buf), a.imag)
    assert operators.conj(buf, out=buf) is buf
    assert_close(buf, a.conj())
    assert abs(device.buffer(np.zeros(3, np.complex64))).numpy().tolist() == [0, 0, 0]


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int16, np.int32, np.int64,
                                   np.uint16, np.uint32])
def test_abs_of_real_buffers(device, dtype):
    a = np.array([-3, 0, 2, 100]).astype(dtype)
    got = abs(device.buffer(a)).numpy()
    assert got.dtype == dtype
    np.testing.assert_array_equal(got, np.abs(a))


def test_equality(device):
    a = np.array([1 + 2j, 1 - 2j, 3, 0], np.complex64)
    b = np.array([1 + 2j, 1 + 2j, 3, 1], np.complex64)
    r = b.real.copy()
    for op in (operator.eq, operator.ne):
        np.testing.assert_array_equal(op(device.buffer(a), device.buffer(b)).numpy(), op(a, b))
        np.testing.assert_array_equal(op(device.buffer(a), device.buffer(r)).numpy(), op(a, r))
        np.testing.assert_array_equal(op(device.buffer(a), 1 + 2j).numpy(), op(a, 1 + 2j))
        np.testing.assert_array_equal(op(device.buffer(r), 3 + 0j).numpy(), op(r, 3 + 0j))


def test_astype(device):
    for dtype in (np.float32, np.float16, np.int32, np.int64, np.bool_, np.complex64):
        a = np.array([0, 1, 1, 0]).astype(dtype)
        assert_close(device.buffer(a).astype(np.complex64), a.astype(np.complex64))
    with pytest.raises(TypeError, match="real"):
        device.buffer(random_complex(4)).astype(np.float32)


def test_storage_is_preserved(device):
    a = random_complex((4, 9))
    buf = device.buffer(a, storage=StorageMode.PRIVATE)
    for result, expected in ((buf * buf, a * a), (abs(buf), np.abs(a))):
        assert result.storage == StorageMode.PRIVATE
        assert_close(result, expected)


def test_unsupported_operations_raise(device):
    c = device.buffer(random_complex(4))
    f = device.buffer(random_real(4))
    i = device.buffer(np.arange(4, dtype=np.int32))
    with pytest.raises(TypeError, match="mismatch"):
        c * i
    with pytest.raises(TypeError, match="complex scalar"):
        i * 1j
    with pytest.raises(TypeError, match="ordering"):
        c < c
    with pytest.raises(TypeError, match="ordering"):
        f < 1j
    with pytest.raises(TypeError, match="dtype"):
        f *= c                      # the result doesn't fit in a float32 Buffer
    with pytest.raises(TypeError, match="complex64"):
        operators.conj(f)
    with pytest.raises(TypeError, match="bool"):
        operators.abs(device.buffer(np.array([True])))
    for unsupported in (operators.sqrt, operators.sum, operators.max):
        with pytest.raises(TypeError, match="No Metal equivalent"):
            unsupported(c)


def test_fft_convolution(device):
    image, kernel = random_real((60, 77)), random_real((60, 77), seed=5)
    spectrum = fft.rfft2(device.buffer(image)) * fft.rfft2(device.buffer(kernel))
    got = fft.irfft2(spectrum, s=image.shape).numpy()
    expected = np.fft.irfft2(np.fft.rfft2(image) * np.fft.rfft2(kernel), s=image.shape)
    np.testing.assert_allclose(got, expected, atol=1e-3)
