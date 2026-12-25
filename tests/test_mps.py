"""Tests for MetalPerformanceShaders image kernels (Device.mps)."""
import gc
import weakref

import numpy as np
import pytest

import mtlpy
from mtlpy import Device, GPUError, MPS, MPSHistogram, MPSImageOp


# ---------------------------------------------------------------------------
# Exports & lifetime
# ---------------------------------------------------------------------------

def test_mps_exports_and_device_lifecycle():
    for name in ("MPS", "MPSImageOp", "MPSHistogram"):
        assert name in mtlpy.__all__

    # Accessing device.mps must not introduce a Device <-> MPS reference cycle.
    d = Device(cache_path=False)
    ref = weakref.ref(d)
    assert isinstance(d.mps, MPS)
    del d
    assert ref() is None


def test_mps_op_outlives_local_device_reference():
    d = Device(cache_path=False)
    blur = d.mps.gaussian_blur(1.0)
    src = d.texture(np.ones((24, 24), dtype=np.float32) * 3.0, "r32Float")
    dst = d.empty_texture((24, 24), "r32Float")
    del d
    gc.collect()

    blur.run(src, dst)
    # MPS default edgeMode is zero-padded; interior pixels preserve constant input.
    np.testing.assert_allclose(dst.download()[5:-5, 5:-5], 3.0, atol=1e-4)


# ---------------------------------------------------------------------------
# Blur kernels
# ---------------------------------------------------------------------------

def test_gaussian_blur(device):
    rng = np.random.default_rng(42)
    img = rng.random((64, 64), dtype=np.float32)
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((64, 64), "r32Float")

    blur = device.mps.gaussian_blur(2.0)
    assert isinstance(blur, MPSImageOp)
    start, end = blur.run(src, dst, wait=True)
    assert end >= start

    out = dst.download()
    assert out.shape == img.shape
    # Smoothing reduces standard deviation while preserving the mean.
    assert out.std() < img.std() * 0.5
    np.testing.assert_allclose(out.mean(), img.mean(), atol=0.05)

    # Constant image stays constant in the interior (default MPS edgeMode is zero-padded).
    const_src = device.texture(np.full((32, 32), 0.75, dtype=np.float32), "r32Float")
    const_dst = device.empty_texture((32, 32), "r32Float")
    assert blur.run(const_src, const_dst, wait=False) == (0.0, 0.0)
    assert device.synchronize() is True
    np.testing.assert_allclose(const_dst.download()[8:-8, 8:-8], 0.75, atol=1e-4)


def test_box_blur_matches_numpy_interior(device):
    rng = np.random.default_rng(7)
    img = rng.random((32, 40), dtype=np.float32)
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((32, 40), "r32Float")

    device.mps.box_blur(5, 3).run(src, dst)
    out = dst.download()

    # Exact 3x5 mean on interior pixels (y in [1, H-1), x in [2, W-2)).
    ref = np.zeros_like(img)
    for dy in range(-1, 2):
        for dx in range(-2, 3):
            ref[1:-1, 2:-2] += img[1 + dy:32 - 1 + dy, 2 + dx:40 - 2 + dx]
    ref /= 15.0
    np.testing.assert_allclose(out[1:-1, 2:-2], ref[1:-1, 2:-2], atol=1e-4)


def test_tent_blur(device):
    img = np.zeros((32, 32), dtype=np.float32)
    img[16, 16] = 1.0
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((32, 32), "r32Float")

    device.mps.tent_blur(3, 3).run(src, dst)
    out = dst.download()
    # Peak stays at center, neighbors are positive, total weight ~1.
    assert out[16, 16] > out[16, 15] > 0.0
    np.testing.assert_allclose(out.sum(), 1.0, atol=1e-4)


# ---------------------------------------------------------------------------
# Edge, morphology, threshold, convolution
# ---------------------------------------------------------------------------

def test_sobel_and_laplacian(device):
    # Step edge in the middle of the image.
    img = np.zeros((32, 32), dtype=np.float32)
    img[:, 16:] = 1.0
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((32, 32), "r32Float")

    device.mps.sobel().run(src, dst)
    sobel_out = dst.download()
    assert sobel_out[16, 16] > 0.5
    np.testing.assert_allclose(sobel_out[16, 4], 0.0, atol=1e-5)
    np.testing.assert_allclose(sobel_out[16, 28], 0.0, atol=1e-5)

    device.mps.laplacian().run(src, dst)
    lap_out = dst.download()
    # Flat regions are ~0; edge has opposite-sign responses on either side.
    np.testing.assert_allclose(lap_out[16, 4], 0.0, atol=1e-5)
    np.testing.assert_allclose(lap_out[16, 28], 0.0, atol=1e-5)
    assert abs(lap_out[16, 15]) > 0.25 and abs(lap_out[16, 16]) > 0.25


def test_median_removes_impulse_noise(device):
    img = np.full((32, 32), 100, dtype=np.uint8)
    img[10, 10] = 255
    img[20, 20] = 0
    src = device.texture(img, "r8Unorm")
    dst = device.empty_texture((32, 32), "r8Unorm")

    device.mps.median(3).run(src, dst)
    out = dst.download()
    assert out[10, 10] == 100
    assert out[20, 20] == 100


def test_area_max_and_area_min(device):
    img = np.zeros((16, 16), dtype=np.float32)
    img[8, 8] = 5.0
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((16, 16), "r32Float")

    device.mps.area_max(3, 3).run(src, dst)
    dilated = dst.download()
    np.testing.assert_allclose(dilated[7:10, 7:10], 5.0)
    np.testing.assert_allclose(dilated[0, 0], 0.0)

    inv = np.full((16, 16), 5.0, dtype=np.float32)
    inv[8, 8] = 1.0
    src_inv = device.texture(inv, "r32Float")
    device.mps.area_min(3, 3).run(src_inv, dst)
    eroded = dst.download()
    np.testing.assert_allclose(eroded[7:10, 7:10], 1.0)
    np.testing.assert_allclose(eroded[0, 0], 5.0)


def test_threshold_binary(device):
    img = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((8, 8), "r32Float")

    device.mps.threshold_binary(0.5, 2.0).run(src, dst)
    out = dst.download()
    expected = np.where(img > 0.5, 2.0, 0.0).astype(np.float32)
    np.testing.assert_allclose(out, expected, atol=1e-5)


def test_convolution_identity_and_custom_weights(device):
    rng = np.random.default_rng(123)
    img = rng.random((24, 24), dtype=np.float32)
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((24, 24), "r32Float")

    identity = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)
    device.mps.convolution(identity).run(src, dst)
    np.testing.assert_allclose(dst.download(), img, atol=1e-5)

    weights = np.array([
        [0.05, 0.1, 0.05],
        [0.1,  0.4, 0.1],
        [0.05, 0.1, 0.05],
    ], dtype=np.float32)
    device.mps.convolution(weights).run(src, dst)
    out = dst.download()

    ref = np.zeros_like(img)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            ref[1:-1, 1:-1] += weights[dy + 1, dx + 1] * img[1 + dy:23 + dy, 1 + dx:23 + dx]
    np.testing.assert_allclose(out[1:-1, 1:-1], ref[1:-1, 1:-1], atol=1e-4)


# ---------------------------------------------------------------------------
# Scaling kernels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["bilinear_scale", "lanczos_scale"])
def test_scale_kernels_upscale_and_downscale(device, method):
    const = np.full((32, 48), 0.6, dtype=np.float32)
    src = device.texture(const, "r32Float")
    up = device.empty_texture((64, 96), "r32Float")
    down = device.empty_texture((16, 24), "r32Float")

    op = getattr(device.mps, method)()
    op.run(src, up)
    op.run(src, down)
    # Interior pixels stay constant (default MPS edgeMode is zero-padded;
    # Lanczos has wider filter support near edges).
    np.testing.assert_allclose(up.download()[10:-10, 10:-10], 0.6, atol=1e-3)
    np.testing.assert_allclose(down.download()[4:-4, 4:-4], 0.6, atol=1e-3)

    # Horizontal ramp remains monotonically increasing after resizing.
    ramp = np.broadcast_to(np.linspace(0.0, 1.0, 64, dtype=np.float32), (32, 64)).copy()
    ramp_src = device.texture(ramp, "r32Float")
    ramp_dst = device.empty_texture((16, 32), "r32Float")
    op.run(ramp_src, ramp_dst)
    row = ramp_dst.download()[8]
    assert row[0] < row[15] < row[-1]


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------

def test_histogram_grayscale_bit_exact(device):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(128, 160), dtype=np.uint8)
    src = device.texture(img, "r8Unorm")

    hist = device.mps.histogram(num_bins=256)
    assert isinstance(hist, MPSHistogram)
    counts = hist.compute(src)
    assert counts.shape == (1, 256)
    assert counts.dtype == np.uint32

    ref, _ = np.histogram(img, bins=256, range=(0, 256))
    np.testing.assert_array_equal(counts[0], ref.astype(np.uint32))


@pytest.mark.parametrize("include_alpha", [False, True])
def test_histogram_rgba_alpha_option(device, include_alpha):
    rng = np.random.default_rng(99)
    img = rng.integers(0, 256, size=(64, 64, 4), dtype=np.uint8)
    src = device.texture(img, "rgba8Unorm")

    hist = device.mps.histogram(num_bins=256, include_alpha=include_alpha)
    counts = hist.compute(src)
    expected_channels = 4 if include_alpha else 3
    assert counts.shape == (expected_channels, 256)
    for c in range(expected_channels):
        ref, _ = np.histogram(img[..., c], bins=256, range=(0, 256))
        np.testing.assert_array_equal(counts[c], ref.astype(np.uint32))


def test_histogram_custom_bins_bounds_and_offset(device):
    vals = np.linspace(0.0, 10.0, 64, dtype=np.float32).reshape(8, 8)
    src = device.texture(vals, "r32Float")

    # Scalar bounds broadcast cleanly to all 4 channels.
    hist = device.mps.histogram(num_bins=16, min_value=0.0, max_value=10.0)
    needed = hist.required_size(src)
    assert needed >= 16 * 4

    # Write into a buffer at a 32-byte-aligned non-zero offset.
    offset = 32
    buf = device.empty((offset + needed + 3) // 4, np.uint32)
    buf.contents[:] = 0
    start, end = hist.run(src, buf, offset=offset, wait=True)
    assert end >= start

    counts = buf.contents[offset // 4:offset // 4 + 16]
    assert int(counts.sum()) == 64
    assert int(counts[0]) > 0 and int(counts[-1]) > 0


# ---------------------------------------------------------------------------
# Validation & cross-device checks
# ---------------------------------------------------------------------------

def test_mps_validation_errors(device):
    with pytest.raises(ValueError, match="sigma"):
        device.mps.gaussian_blur(0.0)
    with pytest.raises(ValueError, match="sigma"):
        device.mps.gaussian_blur(-1.0)
    with pytest.raises(ValueError, match="sigma"):
        device.mps.gaussian_blur(float("nan"))

    for fn in (device.mps.box_blur, device.mps.tent_blur, device.mps.area_max, device.mps.area_min):
        with pytest.raises(ValueError, match="odd"):
            fn(4, 3)
        with pytest.raises(ValueError, match="odd"):
            fn(3, 0)

    with pytest.raises(ValueError, match="odd"):
        device.mps.median(4)
    with pytest.raises(ValueError):
        device.mps.median(1)
    with pytest.raises(ValueError):
        device.mps.median(1001)

    with pytest.raises(ValueError, match="2D"):
        device.mps.convolution(np.ones(9, dtype=np.float32))
    with pytest.raises(ValueError, match="odd"):
        device.mps.convolution(np.ones((2, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="power of 2"):
        device.mps.histogram(num_bins=0)
    with pytest.raises(ValueError, match="power of 2"):
        device.mps.histogram(num_bins=1)
    with pytest.raises(ValueError, match="power of 2"):
        device.mps.histogram(num_bins=12)
    with pytest.raises(ValueError, match="4 components"):
        device.mps.histogram(min_value=(0.0, 0.0))

    # Texture dim & usage checks
    tex1d = device.empty_texture((16,), "r32Float")
    tex2d_ro = device.empty_texture((16, 16), "r32Float", readable=True, writable=False)
    tex2d_wo = device.empty_texture((16, 16), "r32Float", readable=False, writable=True)
    tex2d_rw = device.empty_texture((16, 16), "r32Float")

    blur = device.mps.gaussian_blur(1.0)
    with pytest.raises(ValueError, match="2D"):
        blur.run(tex1d, tex2d_rw)
    with pytest.raises(ValueError, match="readable"):
        blur.run(tex2d_wo, tex2d_rw)
    with pytest.raises(ValueError, match="writable"):
        blur.run(tex2d_rw, tex2d_ro)

    hist = device.mps.histogram(num_bins=16)
    buf = device.empty(64, np.uint32)
    with pytest.raises(ValueError, match="32 bytes"):
        hist.run(tex2d_rw, buf, offset=4)
    with pytest.raises(ValueError, match="32 bytes"):
        hist.run(tex2d_rw, buf, offset=-32)
    small_buf = device.empty(4, np.uint32)
    with pytest.raises(ValueError, match="bytes available"):
        hist.run(tex2d_rw, small_buf)


def test_mps_cross_device_mismatch_raises(device):
    other = Device(cache_path=False)
    tex_a = device.empty_texture((16, 16), "r32Float")
    tex_b = other.empty_texture((16, 16), "r32Float")
    buf_b = other.empty(256, np.uint32)

    blur = device.mps.gaussian_blur(1.0)
    with pytest.raises(ValueError, match="same Device"):
        blur.run(tex_b, tex_a)
    with pytest.raises(ValueError, match="same Device"):
        blur.run(tex_a, tex_b)

    hist = device.mps.histogram(num_bins=16)
    with pytest.raises(ValueError, match="same Device"):
        hist.required_size(tex_b)
    with pytest.raises(ValueError, match="same Device"):
        hist.run(tex_a, buf_b)


# ---------------------------------------------------------------------------
# Async GPUError & QueueState integration
# ---------------------------------------------------------------------------

def test_mps_async_gpu_errors_integrate_with_device_queue(device):
    src = device.texture(np.ones((16, 16), dtype=np.float32), "r32Float")
    dst = device.empty_texture((16, 16), "r32Float")
    blur = device.mps.gaussian_blur(1.0)

    # Failing wait=False MPSImageOp surfaces on synchronize() naming the op.
    device._dev._fail_next_async_for_testing("simulated mps fault")
    assert blur.run(src, dst, wait=False) == (0.0, 0.0)
    with pytest.raises(GPUError, match="MPS gaussian_blur failed: simulated mps fault"):
        device.synchronize()

    # Stored error raises BEFORE submitting a new MPS op.
    dst.upload(np.zeros((16, 16), dtype=np.float32))
    device._dev._inject_error_for_testing("prior queue error")
    with pytest.raises(GPUError, match="prior queue error"):
        blur.run(src, dst, wait=False)
    assert device.synchronize() is True
    np.testing.assert_allclose(dst.download(), 0.0)

    # Failing wait=False MPSHistogram surfaces on synchronize() naming "MPS histogram".
    hist = device.mps.histogram(num_bins=16)
    buf = device.empty(hist.required_size(src) // 4, np.uint32)
    device._dev._fail_next_async_for_testing("simulated hist fault")
    assert hist.run(src, buf, wait=False) == (0.0, 0.0)
    with pytest.raises(GPUError, match="MPS histogram failed: simulated hist fault"):
        device.synchronize()

    # Queue remains usable afterwards.
    blur.run(src, dst, wait=True)
    np.testing.assert_allclose(dst.download()[5:-5, 5:-5], 1.0, atol=1e-4)
