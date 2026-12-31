"""Tests for mtlpy.fft against numpy.fft."""
import gc
import threading
import weakref

import numpy as np
import pytest

from mtlpy import Device, StorageMode, fft

REAL_NAMES = ("rfft", "rfft2", "rfftn")
TOL = 2e-6


def random_array(shape, dtype=np.complex64, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.normal(size=shape)
    return a.astype(dtype)


def assert_close(buf, expected):
    got = buf.numpy()
    assert got.shape == expected.shape
    assert got.dtype == (np.complex64 if np.iscomplexobj(expected) else np.float32)
    error = np.linalg.norm(got - expected) / max(np.linalg.norm(expected), 1e-30)
    assert error < TOL


# 1-13: every radix. 60-4096: mixed radices in one dispatch. 4098-65536:
# four-step. 17, 1009, 4099: Bluestein, the last with a four-step convolution.
SIZES = [1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 17, 60, 143, 256, 1009, 1080, 1920, 2197,
         4096, 4099, 5000, 10080, 65536]


@pytest.mark.parametrize("n", SIZES)
def test_complex_1d_matches_numpy(device, n):
    a = random_array((3, n))
    buf = device.buffer(a)
    assert_close(fft.fft(buf), np.fft.fft(a))
    assert_close(fft.ifft(buf), np.fft.ifft(a))
    np.testing.assert_array_equal(buf.numpy(), a)


@pytest.mark.parametrize("n", SIZES)
def test_real_1d_matches_numpy(device, n):
    a = random_array((3, n), np.float32)       # odd count: one unpaired line
    buf = device.buffer(a)
    assert_close(fft.rfft(buf), np.fft.rfft(a))
    assert_close(fft.fft(buf), np.fft.fft(a))
    assert_close(fft.ifft(buf), np.fft.ifft(a))


@pytest.mark.parametrize("n", SIZES)
def test_irfft_matches_numpy(device, n):
    # Not a valid half spectrum: the DC and Nyquist bins have imaginary parts,
    # which must be ignored rather than leak into the line packed alongside.
    a = random_array((3, n // 2 + 1))
    assert_close(fft.irfft(device.buffer(a), n), np.fft.irfft(a, n))


@pytest.mark.parametrize("n", [12, 17, 5000])
@pytest.mark.parametrize("axis", [0, 1, 2, -2])
def test_axis(device, n, axis):
    shape = [3, 5, 2]
    shape[axis] = n
    a = random_array(shape)
    r = a.real.copy()
    assert_close(fft.fft(device.buffer(a), axis=axis), np.fft.fft(a, axis=axis))
    assert_close(fft.rfft(device.buffer(r), axis=axis), np.fft.rfft(r, axis=axis))
    assert_close(fft.irfft(device.buffer(a), axis=axis), np.fft.irfft(a, axis=axis))


@pytest.mark.parametrize("length,n", [(20, 12), (12, 20), (30, 17), (10, 17),
                                      (6000, 5000), (3000, 5000)])
def test_crop_and_pad(device, length, n):
    a = random_array((2, length, 3))
    r = a.real.copy()
    assert_close(fft.fft(device.buffer(a), n, axis=1), np.fft.fft(a, n, axis=1))
    assert_close(fft.rfft(device.buffer(r), n, axis=1), np.fft.rfft(r, n, axis=1))
    assert_close(fft.irfft(device.buffer(a), n, axis=1), np.fft.irfft(a, n, axis=1))


@pytest.mark.parametrize("name", ["fft2", "ifft2", "fftn", "ifftn",
                                  "rfft2", "irfft2", "rfftn", "irfftn"])
@pytest.mark.parametrize("shape,kwargs", [
    ((16, 24), {}),
    ((4, 15, 34), {}),
    ((4, 6, 9), {"axes": (2, 0)}),
    ((4, 6, 9), {"s": (8, 5), "axes": (0, 1)}),
    ((4, 6, 9), {"s": (7, 19), "axes": (-1, 0)}),
])
def test_nd_matches_numpy(device, name, shape, kwargs):
    a = random_array(shape, np.float32 if name in REAL_NAMES else np.complex64)
    assert_close(getattr(fft, name)(device.buffer(a), **kwargs),
                 getattr(np.fft, name)(a, **kwargs))


@pytest.mark.parametrize("norm", [None, "backward", "ortho", "forward"])
def test_norm(device, norm):
    a = random_array((6, 17))
    buf = device.buffer(a)
    assert_close(fft.fft2(buf, norm=norm), np.fft.fft2(a, norm=norm))
    assert_close(fft.ifft2(buf, norm=norm), np.fft.ifft2(a, norm=norm))
    assert_close(fft.irfft2(buf, norm=norm), np.fft.irfft2(a, norm=norm))


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int32, np.int64,
                                   np.float16, np.bool_])
def test_real_input_dtypes(device, dtype):
    a = np.random.default_rng(0).integers(0, 2, (5, 30)).astype(dtype)
    wide = a.astype(np.float64)
    assert_close(fft.rfft2(device.buffer(a)), np.fft.rfft2(wide))
    assert_close(fft.fft(device.buffer(a)), np.fft.fft(wide))


def test_double_precision_input_is_downcast(device):
    a = random_array((4, 8), np.complex128)
    buf = device.buffer(a)
    assert buf.dtype == np.complex64
    assert_close(fft.fft(buf), np.fft.fft(a))


@pytest.mark.parametrize("shape", [(12, 20), (3, 17), (3, 5000)])
def test_out_may_be_the_input(device, shape):
    a = random_array(shape)
    buf = device.buffer(a)
    assert fft.fft2(buf, out=buf) is buf
    assert_close(buf, np.fft.fft2(a))


def test_private_storage(device):
    a = random_array((8, 5000))
    out = fft.fft2(device.buffer(a, storage=StorageMode.PRIVATE))
    assert out.storage == StorageMode.PRIVATE
    assert_close(out, np.fft.fft2(a))


def test_command_buffer_and_async_chain(device):
    a = random_array((40, 5000))
    buf = device.buffer(a)
    with device.command_buffer() as cb:
        batched = fft.ifft2(fft.fft2(buf, cb=cb), cb=cb)
    assert_close(batched, a)
    assert_close(fft.ifft2(fft.fft2(buf, wait=False)), a)


def test_threads_share_plans(device):
    arrays = [random_array((16, 5000), seed=i) for i in range(4)]
    results = [None] * 4

    def work(i):
        for _ in range(10):
            results[i] = fft.fft(device.buffer(arrays[i])).numpy().copy()

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for a, r in zip(arrays, results):
        expected = np.fft.fft(a)
        assert np.linalg.norm(r - expected) / np.linalg.norm(expected) < TOL


def test_cached_plans_do_not_keep_device_alive():
    device = Device()
    fft.fft(device.buffer(random_array((2, 5000))))
    fft.fft(device.buffer(random_array((2, 17))))
    ref = weakref.ref(device)
    gc.disable()
    try:
        del device
        assert ref() is None
    finally:
        gc.enable()


def test_plan_cache_is_bounded(device):
    for n in range(1, 50):
        fft.fft(device.buffer(random_array((1, 16))), n)
    assert len(device._fft_plans._items) == 32


def test_invalid_arguments(device):
    c = device.buffer(random_array((4, 8)))
    r = device.buffer(random_array((4, 8), np.float32))
    with pytest.raises(TypeError, match="must be a Buffer"):
        fft.fft(np.zeros(4))
    with pytest.raises(TypeError, match="real input"):
        fft.rfft(c)
    with pytest.raises(ValueError, match="out of bounds"):
        fft.fft(c, axis=2)
    with pytest.raises(ValueError, match="repeated"):
        fft.fftn(c, axes=(0, -2))
    with pytest.raises(ValueError, match="different lengths"):
        fft.fft2(c, s=(4,))
    with pytest.raises(ValueError, match=">= 1"):
        fft.fft(c, 0)
    with pytest.raises(ValueError, match=">= 1"):
        fft.irfft(device.buffer(random_array((4, 1))))
    with pytest.raises(ValueError, match="norm"):
        fft.fft(c, norm="bogus")
    with pytest.raises(ValueError, match="shape"):
        fft.rfft(r, out=device.empty((4, 8), np.complex64))
    with pytest.raises(TypeError, match="dtype"):
        fft.irfft(c, out=device.empty((4, 14), np.complex64))
    for wait in (True, False):
        with pytest.raises(ValueError, match="wait has no effect"):
            fft.fft(c, cb=device.command_buffer(), wait=wait)
    with pytest.raises(ValueError, match="different Device"):
        fft.fft(c, cb=Device().command_buffer())


def test_size_limits(device):
    with pytest.raises(ValueError, match="too large"):
        fft.fft(device.buffer(random_array((1, 4))), 2 ** 23 + 1)
    # Bluestein scratch space passes 2**32 elements though the input doesn't.
    # Only planned, not run: the input alone would take 16 GB.
    with pytest.raises(ValueError, match="limit is 2"):
        fft._build_plan(device, "c2c", (497103, 4099), (4099,), (1,), "float2", 1.0, False)
    with pytest.raises(ValueError, match="limit is 2"):
        fft._build_plan(device, "c2c", (2 ** 32,), (1,), (0,), "float2", 1.0, False)


def test_complex_dlpack_export(device):
    mx = pytest.importorskip("mlx.core")
    a = random_array((3, 8))
    np.testing.assert_array_equal(np.array(mx.asarray(device.buffer(a), copy=False)), a)
