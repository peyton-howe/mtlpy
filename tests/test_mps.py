"""Tests for MetalPerformanceShaders image kernels (Device.mps)."""
import gc
import weakref

import numpy as np
import pytest

import mtlpy
from mtlpy import (
    Device,
    GPUError,
    MPS,
    MPSGuidedFilter,
    MPSHistogram,
    MPSHistogramEqualization,
    MPSImageOp,
    MPSMatrixCholeskySolve,
    MPSMatrixLUSolve,
    MPSMatrixMul,
    MPSMatrixRandom,
    MPSMatrixTopK,
    MPSMatrixTriangularSolve,
    MPSMatrixVecMul,
)


# ---------------------------------------------------------------------------
# Exports & lifetime
# ---------------------------------------------------------------------------

def test_mps_exports_and_device_lifecycle():
    expected_exports = (
        "MPS",
        "MPSImageOp",
        "MPSHistogram",
        "MPSHistogramEqualization",
        "MPSGuidedFilter",
        "MPSMatrixMul",
        "MPSMatrixVecMul",
        "MPSMatrixTopK",
        "MPSMatrixRandom",
        "MPSMatrixLUSolve",
        "MPSMatrixCholeskySolve",
        "MPSMatrixTriangularSolve",
    )
    for name in expected_exports:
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



# ---------------------------------------------------------------------------
# Edge mode, color_transform, and bias upgrades
# ---------------------------------------------------------------------------

def test_edge_mode_clamp_preserves_borders(device):
    const = np.full((32, 32), 0.75, dtype=np.float32)
    src = device.texture(const, "r32Float")
    dst = device.empty_texture((32, 32), "r32Float")

    blur = device.mps.gaussian_blur(2.0, edge_mode="clamp")
    assert blur.edge_mode == "clamp"
    blur.run(src, dst)
    # Clamp repeats border pixels, so even the corners remain 0.75.
    np.testing.assert_allclose(dst.download(), 0.75, atol=1e-4)

    # Switching edge_mode dynamically back to 'zero' darkens corners.
    blur.edge_mode = "zero"
    assert blur.edge_mode == "zero"
    blur.run(src, dst)
    assert dst.download()[0, 0] < 0.5

    # Lanczos scale with clamp keeps a constant image exact everywhere.
    up = device.empty_texture((64, 64), "r32Float")
    device.mps.lanczos_scale(edge_mode="clamp").run(src, up)
    np.testing.assert_allclose(up.download(), 0.75, atol=1e-3)


def test_sobel_color_transform(device):
    # Step edge ONLY in the red channel (blue channel is flat).
    img = np.zeros((32, 32, 4), dtype=np.uint8)
    img[:, 16:, 0] = 255
    img[:, :, 2] = 128
    img[:, :, 3] = 255
    src = device.texture(img, "rgba8Unorm")
    dst = device.empty_texture((32, 32), "r32Float")

    # Selecting only Red detects the edge.
    device.mps.sobel(color_transform=(1.0, 0.0, 0.0)).run(src, dst)
    assert dst.download()[16, 16] > 0.5

    # Selecting only Blue sees a flat image -> ~0 everywhere.
    device.mps.sobel(color_transform=(0.0, 0.0, 1.0)).run(src, dst)
    np.testing.assert_allclose(dst.download()[4:-4, 4:-4], 0.0, atol=1e-4)


def test_laplacian_and_convolution_bias(device):
    img = np.full((24, 24), 1.0, dtype=np.float32)
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((24, 24), "r32Float")

    device.mps.laplacian(bias=0.5, edge_mode="clamp").run(src, dst)
    np.testing.assert_allclose(dst.download(), 0.5, atol=1e-4)

    identity = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)
    device.mps.convolution(identity, bias=0.25).run(src, dst)
    np.testing.assert_allclose(dst.download(), 1.25, atol=1e-4)


# ---------------------------------------------------------------------------
# Additional thresholds & arbitrary-probe morphology
# ---------------------------------------------------------------------------

def test_additional_threshold_kernels(device):
    img = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((8, 8), "r32Float")

    device.mps.threshold_binary_inverse(0.5, 2.0).run(src, dst)
    np.testing.assert_allclose(
        dst.download(), np.where(img > 0.5, 0.0, 2.0).astype(np.float32), atol=1e-5
    )

    device.mps.threshold_truncate(0.5).run(src, dst)
    np.testing.assert_allclose(
        dst.download(), np.minimum(img, 0.5).astype(np.float32), atol=1e-5
    )

    device.mps.threshold_to_zero(0.5).run(src, dst)
    np.testing.assert_allclose(
        dst.download(), np.where(img > 0.5, img, 0.0).astype(np.float32), atol=1e-5
    )

    device.mps.threshold_to_zero_inverse(0.5).run(src, dst)
    np.testing.assert_allclose(
        dst.download(), np.where(img > 0.5, 0.0, img).astype(np.float32), atol=1e-5
    )

    # color_transform on threshold_binary for RGBA input
    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    rgba[:, :4, 0] = 255  # left half bright in Red only
    rgba[:, :, 3] = 255
    rgba_src = device.texture(rgba, "rgba8Unorm")
    device.mps.threshold_binary(0.5, 1.0, color_transform=(1.0, 0.0, 0.0)).run(rgba_src, dst)
    out = dst.download()
    np.testing.assert_allclose(out[:, :4], 1.0, atol=1e-4)
    np.testing.assert_allclose(out[:, 4:], 0.0, atol=1e-4)


def test_dilate_and_erode_cross_probe(device):
    # Cross-shaped structuring element: 0 at 4-connected neighbors, large penalty at corners.
    cross = np.array([
        [10.0, 0.0, 10.0],
        [0.0,  0.0, 0.0],
        [10.0, 0.0, 10.0],
    ], dtype=np.float32)

    img = np.zeros((16, 16), dtype=np.float32)
    img[8, 8] = 5.0
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((16, 16), "r32Float")

    device.mps.dilate(cross).run(src, dst)
    dilated = dst.download()
    for y, x in ((8, 8), (7, 8), (9, 8), (8, 7), (8, 9)):
        np.testing.assert_allclose(dilated[y, x], 5.0, atol=1e-4)
    for y, x in ((7, 7), (7, 9), (9, 7), (9, 9)):
        np.testing.assert_allclose(dilated[y, x], 0.0, atol=1e-4)

    inv = np.full((16, 16), 5.0, dtype=np.float32)
    inv[8, 8] = 1.0
    src_inv = device.texture(inv, "r32Float")
    device.mps.erode(cross).run(src_inv, dst)
    eroded = dst.download()
    for y, x in ((8, 8), (7, 8), (9, 8), (8, 7), (8, 9)):
        np.testing.assert_allclose(eroded[y, x], 1.0, atol=1e-4)
    for y, x in ((7, 7), (7, 9), (9, 7), (9, 9)):
        np.testing.assert_allclose(eroded[y, x], 5.0, atol=1e-4)


# ---------------------------------------------------------------------------
# Integral, EDT, transpose, statistics, reductions
# ---------------------------------------------------------------------------

def test_integral_and_integral_of_squares(device):
    rng = np.random.default_rng(11)
    img = rng.uniform(0.0, 2.0, size=(16, 20)).astype(np.float32)
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((16, 20), "r32Float")

    device.mps.integral().run(src, dst)
    ref_sum = np.cumsum(np.cumsum(img, axis=0), axis=1)
    np.testing.assert_allclose(dst.download(), ref_sum, rtol=1e-4, atol=1e-3)

    device.mps.integral_of_squares().run(src, dst)
    ref_sq = np.cumsum(np.cumsum(img * img, axis=0), axis=1)
    np.testing.assert_allclose(dst.download(), ref_sq, rtol=1e-4, atol=1e-3)


def test_euclidean_distance_transform(device):
    # Single non-zero seed at (10, 12).
    img = np.zeros((24, 24), dtype=np.float32)
    img[10, 12] = 1.0
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((24, 24), "r32Float")

    device.mps.euclidean_distance_transform().run(src, dst)
    out = dst.download()
    yy, xx = np.mgrid[0:24, 0:24]
    expected = np.sqrt((yy - 10) ** 2 + (xx - 12) ** 2).astype(np.float32)
    np.testing.assert_allclose(out, expected, atol=1e-3)

    # With search_limit_radius, nearby pixels remain exact.
    dst_lim = device.empty_texture((24, 24), "r32Float")
    device.mps.euclidean_distance_transform(search_limit_radius=5.0).run(src, dst_lim)
    out_lim = dst_lim.download()
    np.testing.assert_allclose(out_lim[8:13, 10:15], expected[8:13, 10:15], atol=1e-3)


def test_transpose(device):
    rng = np.random.default_rng(3)
    img = rng.random((16, 24), dtype=np.float32)
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((24, 16), "r32Float")

    device.mps.transpose().run(src, dst)
    np.testing.assert_allclose(dst.download(), img.T, atol=1e-6)


def test_statistics_mean_variance_min_max(device):
    rng = np.random.default_rng(17)
    img = rng.normal(2.5, 1.25, size=(32, 48)).astype(np.float32)
    src = device.texture(img, "r32Float")
    dst = device.empty_texture((1, 2), "r32Float")

    device.mps.statistics_mean_and_variance().run(src, dst)
    mv = dst.download()
    np.testing.assert_allclose(mv[0, 0], img.mean(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(mv[0, 1], img.var(), rtol=1e-3, atol=1e-3)

    device.mps.statistics_min_and_max().run(src, dst)
    mm = dst.download()
    np.testing.assert_allclose(mm[0, 0], img.min(), atol=1e-5)
    np.testing.assert_allclose(mm[0, 1], img.max(), atol=1e-5)


@pytest.mark.parametrize("op,fn", [
    ("sum",  np.sum),
    ("mean", np.mean),
    ("min",  np.min),
    ("max",  np.max),
])
def test_reduce_row_and_column(device, op, fn):
    rng = np.random.default_rng(29)
    img = rng.uniform(-3.0, 5.0, size=(16, 24)).astype(np.float32)
    src = device.texture(img, "r32Float")

    dst_row = device.empty_texture((16, 1), "r32Float")
    device.mps.reduce_row(op).run(src, dst_row)
    np.testing.assert_allclose(dst_row.download(), fn(img, axis=1, keepdims=True), rtol=1e-4, atol=1e-4)

    dst_col = device.empty_texture((1, 24), "r32Float")
    device.mps.reduce_column(op).run(src, dst_col)
    np.testing.assert_allclose(dst_col.download(), fn(img, axis=0, keepdims=True), rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Histogram equalization & guided filter
# ---------------------------------------------------------------------------

def test_histogram_equalization_auto_and_precomputed(device):
    # Low-contrast grayscale gradient compressed into [80, 140].
    ramp = np.linspace(80, 140, 64 * 64, dtype=np.float32).round().astype(np.uint8).reshape(64, 64)
    src = device.texture(ramp, "r8Unorm")
    dst_auto = device.empty_texture((64, 64), "r8Unorm")
    dst_pre = device.empty_texture((64, 64), "r8Unorm")

    eq = device.mps.histogram_equalization(num_bins=256)
    assert isinstance(eq, MPSHistogramEqualization)
    start, end = eq.run(src, dst_auto, wait=True)
    assert end >= start

    out_auto = dst_auto.download()
    assert int(out_auto.min()) < 20
    assert int(out_auto.max()) > 235

    # Precomputed histogram at a 32-byte aligned offset produces identical output.
    hist = device.mps.histogram(num_bins=256)
    offset = 32
    buf = device.empty((offset + hist.required_size(src) + 3) // 4, np.uint32)
    hist.run(src, buf, offset=offset)
    eq.run(src, dst_pre, histogram=buf, offset=offset)
    np.testing.assert_array_equal(dst_pre.download(), out_auto)


def test_guided_filter_single_and_multichannel(device):
    rng = np.random.default_rng(5)
    # Clean step edge in guide; noisy step edge in src.
    base = np.zeros((32, 32), dtype=np.float32)
    base[:, 16:] = 1.0
    noisy = (base + rng.normal(0.0, 0.15, size=(32, 32))).astype(np.float32)

    guide_arr = np.zeros((32, 32, 4), dtype=np.float32)
    guide_arr[..., 0] = base
    guide_arr[..., 1] = base
    guide_arr[..., 2] = base
    guide_arr[..., 3] = 1.0

    src_1c = device.texture(noisy, "r32Float")
    guide = device.texture(guide_arr, "rgba32Float")
    dst_1c = device.empty_texture((32, 32), "r32Float")

    gf = device.mps.guided_filter(kernel_diameter=5, epsilon=1e-2)
    assert isinstance(gf, MPSGuidedFilter)
    start, end = gf.run(src_1c, guide, dst_1c, wait=True)
    assert end >= start

    out_1c = dst_1c.download()
    # Flat left/right interiors are denoised while preserving the sharp edge jump.
    assert out_1c[4:-4, 4:12].std() < noisy[4:-4, 4:12].std() * 0.5
    assert out_1c[16, 20] - out_1c[16, 12] > 0.8

    # Optional uniform 1-channel weights texture matches unweighted interior
    # identically (weighted regression zero-pads weights at the border).
    weights = device.texture(np.ones((32, 32), dtype=np.float32), "r32Float")
    dst_w = device.empty_texture((32, 32), "r32Float")
    gf.run(src_1c, guide, dst_w, weights=weights)
    np.testing.assert_allclose(dst_w.download()[5:-5, 5:-5], out_1c[5:-5, 5:-5], atol=1e-4)

    # Zero-weight masks out a corrupted pixel from influencing the regression.
    corrupt = noisy.copy()
    corrupt[16, 8] = 100.0
    w_mask = np.ones((32, 32), dtype=np.float32)
    w_mask[16, 8] = 0.0
    dst_masked = device.empty_texture((32, 32), "r32Float")
    gf.run(
        device.texture(corrupt, "r32Float"),
        guide,
        dst_masked,
        weights=device.texture(w_mask, "r32Float"),
    )
    assert abs(float(dst_masked.download()[16, 8])) < 0.3

    # Multi-channel src (RGBA) -> RGBA dst.
    src_rgba_arr = np.stack([noisy, noisy * 0.5, base, np.ones_like(base)], axis=-1).astype(np.float32)
    src_rgba = device.texture(src_rgba_arr, "rgba32Float")
    dst_rgba = device.empty_texture((32, 32), "rgba32Float")
    gf.run(src_rgba, guide, dst_rgba)
    out_rgba = dst_rgba.download()
    assert out_rgba[4:-4, 4:12, 0].std() < noisy[4:-4, 4:12].std() * 0.5
    assert out_rgba[16, 20, 0] - out_rgba[16, 12, 0] > 0.8


# ---------------------------------------------------------------------------
# MPSMatrix: matmul, matvec, top_k, random, linear solvers
# ---------------------------------------------------------------------------

def test_matrix_matmul_2d_fp16_batched_and_transposed(device):
    rng = np.random.default_rng(42)

    # 2D float32
    a_np = rng.normal(size=(32, 24)).astype(np.float32)
    b_np = rng.normal(size=(24, 16)).astype(np.float32)
    a = device.buffer(a_np)
    b = device.buffer(b_np)
    out = device.empty((32, 16), np.float32)
    mm = device.mps.matmul(32, 16, 24)
    assert isinstance(mm, MPSMatrixMul)
    start, end = mm.run(a, b, out, wait=True)
    assert end >= start
    np.testing.assert_allclose(out.numpy(), a_np @ b_np, rtol=1e-4, atol=1e-4)

    # 2D float16
    a16 = rng.normal(size=(16, 16)).astype(np.float16)
    b16 = rng.normal(size=(16, 16)).astype(np.float16)
    out16 = device.empty((16, 16), np.float16)
    device.mps.matmul(16, 16, 16).run(device.buffer(a16), device.buffer(b16), out16)
    np.testing.assert_allclose(
        out16.numpy().astype(np.float32),
        a16.astype(np.float32) @ b16.astype(np.float32),
        rtol=2e-2, atol=5e-2,
    )

    # 3D batched float32
    ba_np = rng.normal(size=(4, 16, 12)).astype(np.float32)
    bb_np = rng.normal(size=(4, 12, 8)).astype(np.float32)
    bout = device.empty((4, 16, 8), np.float32)
    device.mps.matmul(16, 8, 12).run(device.buffer(ba_np), device.buffer(bb_np), bout)
    np.testing.assert_allclose(bout.numpy(), ba_np @ bb_np, rtol=1e-4, atol=1e-4)

    # transpose_left + transpose_right + alpha/beta accumulation
    at_np = rng.normal(size=(12, 10)).astype(np.float32)  # A^T is (10, 12)
    bt_np = rng.normal(size=(14, 12)).astype(np.float32)  # B^T is (12, 14)
    c0_np = rng.normal(size=(10, 14)).astype(np.float32)
    c_buf = device.buffer(c0_np.copy())
    device.mps.matmul(10, 14, 12, transpose_left=True, transpose_right=True, alpha=2.0, beta=0.5).run(
        device.buffer(at_np), device.buffer(bt_np), c_buf
    )
    expected = 2.0 * (at_np.T @ bt_np.T) + 0.5 * c0_np
    np.testing.assert_allclose(c_buf.numpy(), expected, rtol=1e-4, atol=1e-4)


def test_matrix_matvec(device):
    rng = np.random.default_rng(7)
    a_np = rng.normal(size=(24, 16)).astype(np.float32)
    x_np = rng.normal(size=(16,)).astype(np.float32)
    out = device.empty(24, np.float32)

    mv = device.mps.matvec(24, 16)
    assert isinstance(mv, MPSMatrixVecMul)
    mv.run(device.buffer(a_np), device.buffer(x_np), out)
    np.testing.assert_allclose(out.numpy(), a_np @ x_np, rtol=1e-4, atol=1e-4)

    # Transposed + alpha/beta
    y0 = rng.normal(size=(16,)).astype(np.float32)
    y_buf = device.buffer(y0.copy())
    x2 = rng.normal(size=(24,)).astype(np.float32)
    device.mps.matvec(16, 24, transpose=True, alpha=1.5, beta=-0.5).run(
        device.buffer(a_np), device.buffer(x2), y_buf
    )
    np.testing.assert_allclose(y_buf.numpy(), 1.5 * (a_np.T @ x2) - 0.5 * y0, rtol=1e-4, atol=1e-4)

    # Odd dimensions + float16 (verifies 1-column rowBytes alignment)
    a16 = rng.normal(size=(17, 13)).astype(np.float16)
    x16 = rng.normal(size=(13,)).astype(np.float16)
    y16 = device.empty(17, np.float16)
    device.mps.matvec(17, 13).run(device.buffer(a16), device.buffer(x16), y16)
    np.testing.assert_allclose(
        y16.numpy().astype(np.float32),
        a16.astype(np.float32) @ x16.astype(np.float32),
        rtol=2e-2, atol=5e-2,
    )


def test_matrix_top_k_1d_2d_and_batched(device):
    rng = np.random.default_rng(19)

    # 2D float32 with unique values per row
    mat = rng.permutation(8 * 32).astype(np.float32).reshape(8, 32)
    vals = device.empty((8, 5), np.float32)
    idxs = device.empty((8, 5), np.uint32)
    tk = device.mps.top_k(5)
    assert isinstance(tk, MPSMatrixTopK)
    tk.run(device.buffer(mat), vals, idxs)

    v_out = vals.numpy()
    i_out = idxs.numpy()
    for r in range(8):
        order = np.argsort(-mat[r])[:5]
        np.testing.assert_allclose(v_out[r], mat[r, order], atol=1e-6)
        np.testing.assert_array_equal(i_out[r], order.astype(np.uint32))

    # 1D float32
    vec = rng.permutation(40).astype(np.float32)
    v1 = device.empty((4,), np.float32)
    i1 = device.empty((4,), np.uint32)
    device.mps.top_k(4).run(device.buffer(vec), v1, i1)
    order1 = np.argsort(-vec)[:4]
    np.testing.assert_allclose(v1.numpy(), vec[order1], atol=1e-6)
    np.testing.assert_array_equal(i1.numpy(), order1.astype(np.uint32))

    # 3D batched float16
    bmat = rng.normal(size=(3, 4, 20)).astype(np.float16)
    bv = device.empty((3, 4, 3), np.float16)
    bi = device.empty((3, 4, 3), np.uint32)
    device.mps.top_k(3).run(device.buffer(bmat), bv, bi)
    bv_np, bi_np = bv.numpy(), bi.numpy()
    for b in range(3):
        for r in range(4):
            expected_vals = np.sort(bmat[b, r])[-3:][::-1]
            np.testing.assert_allclose(bv_np[b, r], expected_vals, atol=1e-3)
            np.testing.assert_allclose(bmat[b, r, bi_np[b, r]], bv_np[b, r], atol=1e-3)


def test_matrix_random_distributions_and_determinism(device):
    n = 50_000
    u1 = device.empty(n, np.float32)
    u2 = device.empty(n, np.float32)
    rng_u1 = device.mps.random("uniform", seed=42, low=-2.0, high=3.0)
    assert isinstance(rng_u1, MPSMatrixRandom)
    rng_u1.run(u1)
    device.mps.random("uniform", seed=42, low=-2.0, high=3.0).run(u2)
    u1_np = u1.numpy()
    assert u1_np.min() >= -2.0 and u1_np.max() <= 3.0
    np.testing.assert_allclose(u1_np.mean(), 0.5, atol=0.05)
    np.testing.assert_array_equal(u1_np, u2.numpy())

    # Different seed produces different values.
    u3 = device.empty(1024, np.float32)
    device.mps.random("uniform", seed=99, low=-2.0, high=3.0).run(u3)
    assert not np.array_equal(u1_np[:1024], u3.numpy())

    # Normal distribution
    g = device.empty(n, np.float32)
    device.mps.random("normal", seed=7, mean=5.0, std=2.0).run(g)
    g_np = g.numpy()
    np.testing.assert_allclose(g_np.mean(), 5.0, atol=0.05)
    np.testing.assert_allclose(g_np.std(), 2.0, atol=0.05)

    # Default uint32 bits
    raw1 = device.empty(4096, np.uint32)
    raw2 = device.empty(4096, np.uint32)
    device.mps.random("default", seed=123).run(raw1)
    device.mps.random("default", seed=123).run(raw2)
    assert np.unique(raw1.numpy()).size > 4000
    np.testing.assert_array_equal(raw1.numpy(), raw2.numpy())


def test_matrix_lu_solve(device):
    rng = np.random.default_rng(101)
    n = 16
    a_np = (rng.normal(size=(n, n)) + 5.0 * np.eye(n)).astype(np.float32)
    b_np = rng.normal(size=(n, 3)).astype(np.float32)
    a_buf = device.buffer(a_np.copy())
    b_buf = device.buffer(b_np)
    x_buf = device.empty((n, 3), np.float32)

    solver = device.mps.lu_solve(n, nrhs=3)
    assert isinstance(solver, MPSMatrixLUSolve)
    solver.run(a_buf, b_buf, x_buf)
    np.testing.assert_allclose(a_np @ x_buf.numpy(), b_np, rtol=1e-4, atol=1e-4)
    # Source matrix A must not be mutated.
    np.testing.assert_array_equal(a_buf.numpy(), a_np)

    # Transposed solve: A^T X = B
    xt_buf = device.empty((n, 3), np.float32)
    device.mps.lu_solve(n, nrhs=3, transpose=True).run(a_buf, b_buf, xt_buf)
    np.testing.assert_allclose(a_np.T @ xt_buf.numpy(), b_np, rtol=1e-4, atol=1e-4)

    # Singular matrix raises RuntimeError.
    singular = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(RuntimeError, match="singular"):
        device.mps.lu_solve(4, 1).run(
            device.buffer(singular),
            device.buffer(np.ones((4, 1), dtype=np.float32)),
            device.empty((4, 1), np.float32),
        )


def test_matrix_cholesky_solve(device):
    rng = np.random.default_rng(202)
    n = 16
    m = rng.normal(size=(n, n)).astype(np.float32)
    spd = (m @ m.T + 5.0 * np.eye(n, dtype=np.float32)).astype(np.float32)
    b_np = rng.normal(size=(n, 2)).astype(np.float32)
    a_buf = device.buffer(spd.copy())
    b_buf = device.buffer(b_np)
    x_buf = device.empty((n, 2), np.float32)

    for lower in (True, False):
        solver = device.mps.cholesky_solve(n, nrhs=2, lower=lower)
        assert isinstance(solver, MPSMatrixCholeskySolve)
        solver.run(a_buf, b_buf, x_buf)
        np.testing.assert_allclose(spd @ x_buf.numpy(), b_np, rtol=1e-3, atol=1e-3)
        np.testing.assert_array_equal(a_buf.numpy(), spd)

    # Non-SPD matrix raises RuntimeError.
    neg_def = (-np.eye(4, dtype=np.float32))
    with pytest.raises(RuntimeError, match="positive definite"):
        device.mps.cholesky_solve(4, 1).run(
            device.buffer(neg_def),
            device.buffer(np.ones((4, 1), dtype=np.float32)),
            device.empty((4, 1), np.float32),
        )


def test_matrix_triangular_solve(device):
    rng = np.random.default_rng(303)
    n = 12
    raw = rng.normal(size=(n, n)).astype(np.float32)
    lower_mat = np.tril(raw) + 4.0 * np.eye(n, dtype=np.float32)
    upper_mat = np.triu(raw) + 4.0 * np.eye(n, dtype=np.float32)
    b_np = rng.normal(size=(n, 3)).astype(np.float32)
    x_buf = device.empty((n, 3), np.float32)

    # Lower, non-transposed, alpha=2.5: L * X = 2.5 * B
    ts = device.mps.triangular_solve(n, nrhs=3, upper=False, alpha=2.5)
    assert isinstance(ts, MPSMatrixTriangularSolve)
    ts.run(device.buffer(lower_mat), device.buffer(b_np), x_buf)
    np.testing.assert_allclose(lower_mat @ x_buf.numpy(), 2.5 * b_np, rtol=1e-4, atol=1e-4)

    # Upper, transposed: U^T * X = B
    device.mps.triangular_solve(n, nrhs=3, upper=True, transpose=True).run(
        device.buffer(upper_mat), device.buffer(b_np), x_buf
    )
    np.testing.assert_allclose(upper_mat.T @ x_buf.numpy(), b_np, rtol=1e-4, atol=1e-4)

    # Unit diagonal lower: L_unit * X = B
    unit_lower = np.tril(raw, k=-1) + np.eye(n, dtype=np.float32)
    device.mps.triangular_solve(n, nrhs=3, upper=False, unit=True).run(
        device.buffer(unit_lower), device.buffer(b_np), x_buf
    )
    np.testing.assert_allclose(unit_lower @ x_buf.numpy(), b_np, rtol=1e-4, atol=1e-4)

    # Right-side solve: X * U = B, where B and X are (nrhs, n)
    br_np = rng.normal(size=(3, n)).astype(np.float32)
    xr_buf = device.empty((3, n), np.float32)
    device.mps.triangular_solve(n, nrhs=3, upper=True, right=True).run(
        device.buffer(upper_mat), device.buffer(br_np), xr_buf
    )
    np.testing.assert_allclose(xr_buf.numpy() @ upper_mat, br_np, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Expanded validation, cross-device, and async GPUError checks
# ---------------------------------------------------------------------------

def test_mps_expanded_validation_and_cross_device(device):
    with pytest.raises(ValueError, match="edge_mode"):
        device.mps.gaussian_blur(1.0, edge_mode="reflect")
    blur = device.mps.gaussian_blur(1.0)
    with pytest.raises(ValueError, match="edge_mode"):
        blur.edge_mode = "wrap"

    with pytest.raises(ValueError, match="3 components"):
        device.mps.sobel(color_transform=(0.5, 0.5))
    with pytest.raises(ValueError, match="op must be"):
        device.mps.reduce_row("median")
    with pytest.raises(ValueError, match="op must be"):
        device.mps.reduce_column("prod")
    with pytest.raises(ValueError, match="search_limit_radius"):
        device.mps.euclidean_distance_transform(search_limit_radius=0.0)
    with pytest.raises(ValueError, match="2D"):
        device.mps.dilate(np.zeros(9, dtype=np.float32))
    with pytest.raises(ValueError, match="odd"):
        device.mps.erode(np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="epsilon"):
        device.mps.guided_filter(3, epsilon=-1.0)
    with pytest.raises(ValueError, match="power of 2"):
        device.mps.histogram_equalization(num_bins=10)

    # Guided filter channel checks
    tex_r = device.empty_texture((16, 16), "r32Float")
    tex_rgba = device.empty_texture((16, 16), "rgba32Float")
    gf = device.mps.guided_filter(3)
    with pytest.raises(ValueError, match="4-channel"):
        gf.run(tex_r, tex_r, tex_r)
    with pytest.raises(ValueError, match="1-channel"):
        gf.run(tex_r, tex_rgba, tex_r, weights=tex_rgba)

    # Matrix validation checks
    with pytest.raises(ValueError, match=">= 1"):
        device.mps.matmul(0, 4, 4)
    with pytest.raises(ValueError, match=">= 1"):
        device.mps.matvec(4, 0)
    with pytest.raises(ValueError, match="1 and 16"):
        device.mps.top_k(0)
    with pytest.raises(ValueError, match="1 and 16"):
        device.mps.top_k(17)
    with pytest.raises(ValueError, match="distribution"):
        device.mps.random("cauchy")
    with pytest.raises(ValueError, match="low < high"):
        device.mps.random("uniform", low=2.0, high=1.0)
    with pytest.raises(ValueError, match="std > 0"):
        device.mps.random("normal", std=0.0)
    with pytest.raises(TypeError, match="float32"):
        device.mps.random("uniform", dtype=np.uint32)
    with pytest.raises(TypeError, match="uint32"):
        device.mps.random("default", dtype=np.float32)

    a_f32 = device.empty((4, 4), np.float32)
    b_i32 = device.empty((4, 4), np.int32)
    with pytest.raises(TypeError, match="float32 or float16"):
        device.mps.matmul(4, 4, 4).run(b_i32, a_f32, a_f32)
    with pytest.raises(ValueError, match="Expected shapes"):
        device.mps.matmul(4, 4, 4).run(a_f32, device.empty((5, 4), np.float32), a_f32)

    # Cross-device matrix check
    other = Device(cache_path=False)
    other_mat = other.empty((4, 4), np.float32)
    with pytest.raises(ValueError, match="same Device"):
        device.mps.matmul(4, 4, 4).run(other_mat, a_f32, a_f32)


def test_mps_new_ops_async_gpu_errors(device):
    # Histogram equalization async error
    src8 = device.texture(np.full((16, 16), 128, dtype=np.uint8), "r8Unorm")
    dst8 = device.empty_texture((16, 16), "r8Unorm")
    eq = device.mps.histogram_equalization(num_bins=256)
    device._dev._fail_next_async_for_testing("eq fault")
    assert eq.run(src8, dst8, wait=False) == (0.0, 0.0)
    with pytest.raises(GPUError, match="MPS histogram_equalization failed: eq fault"):
        device.synchronize()

    # Guided filter async error
    src_r = device.texture(np.ones((16, 16), dtype=np.float32), "r32Float")
    guide = device.texture(np.ones((16, 16, 4), dtype=np.float32), "rgba32Float")
    dst_r = device.empty_texture((16, 16), "r32Float")
    gf = device.mps.guided_filter(3)
    device._dev._fail_next_async_for_testing("gf fault")
    assert gf.run(src_r, guide, dst_r, wait=False) == (0.0, 0.0)
    with pytest.raises(GPUError, match="MPS guided_filter failed: gf fault"):
        device.synchronize()

    # MPSMatrixMul async error
    a = device.empty((8, 8), np.float32)
    b = device.empty((8, 8), np.float32)
    c = device.empty((8, 8), np.float32)
    mm = device.mps.matmul(8, 8, 8)
    device._dev._fail_next_async_for_testing("matmul fault")
    assert mm.run(a, b, c, wait=False) == (0.0, 0.0)
    with pytest.raises(GPUError, match="MPS matmul failed: matmul fault"):
        device.synchronize()



def test_mps_misuse_raises_instead_of_aborting(device):
    """Inputs that trigger MetalPerformanceShaders C++ assertions (SIGABRT)
    must be caught upfront as Python ValueError / TypeError."""
    tex_r = device.empty_texture((16, 16), "r32Float")
    tex_rgba = device.empty_texture((16, 16), "rgba32Float")
    tex_r8 = device.empty_texture((16, 16), "r8Unorm")
    tex_rgba8 = device.empty_texture((16, 16), "rgba8Unorm")

    # 1a. Channel mismatch on same-channel image ops (blur, morphology, integral,
    #     EDT, transpose, scale, statistics, reductions, histogram_equalization).
    same_channel_ops = [
        device.mps.gaussian_blur(1.0),
        device.mps.box_blur(3, 3),
        device.mps.tent_blur(3, 3),
        device.mps.laplacian(),
        device.mps.convolution(np.ones((3, 3), dtype=np.float32)),
        device.mps.median(3),
        device.mps.area_max(3, 3),
        device.mps.area_min(3, 3),
        device.mps.dilate(np.zeros((3, 3), dtype=np.float32)),
        device.mps.erode(np.zeros((3, 3), dtype=np.float32)),
        device.mps.lanczos_scale(),
        device.mps.bilinear_scale(),
        device.mps.integral(),
        device.mps.integral_of_squares(),
        device.mps.euclidean_distance_transform(),
        device.mps.transpose(),
        device.mps.reduce_row("sum"),
        device.mps.reduce_column("mean"),
    ]
    for op in same_channel_ops:
        with pytest.raises(ValueError, match="same number of channels"):
            op.run(tex_rgba, tex_r)
        with pytest.raises(ValueError, match="same number of channels"):
            op.run(tex_r, tex_rgba)

    # Sobel allows RGBA -> R (luma) and distinct matching channels,
    # rejects R -> RGBA and in-place aliasing (src is dst).
    tex_rgba2 = device.empty_texture((16, 16), "rgba32Float")
    sobel = device.mps.sobel()
    sobel.run(tex_rgba, tex_r)
    sobel.run(tex_rgba, tex_rgba2)
    with pytest.raises(ValueError, match="1-channel or match"):
        sobel.run(tex_r, tex_rgba)
    with pytest.raises(ValueError, match="distinct textures"):
        sobel.run(tex_rgba, tex_rgba)
    with pytest.raises(ValueError, match="distinct textures"):
        device.mps.gaussian_blur(1.0).run(tex_r, tex_r)

    # 1b. Statistics dst too narrow (< 2 pixels wide) or mismatched channels.
    tex_1x1 = device.empty_texture((1, 1), "r32Float")
    tex_1x2_r = device.empty_texture((1, 2), "r32Float")
    for stat_op in (
        device.mps.statistics_mean_and_variance(),
        device.mps.statistics_min_and_max(),
    ):
        with pytest.raises(ValueError, match="width must be >= 2"):
            stat_op.run(tex_r, tex_1x1)
        with pytest.raises(ValueError, match="same number of channels"):
            stat_op.run(tex_rgba, tex_1x2_r)

    # 1c. Guided filter dst spatial dimensions must match guide (upsampling from
    #     smaller src is allowed).
    gf = device.mps.guided_filter(3)
    tex_r_32 = device.empty_texture((32, 32), "r32Float")
    tex_rgba_32 = device.empty_texture((32, 32), "rgba32Float")
    with pytest.raises(ValueError, match="dst spatial dimensions"):
        gf.run(tex_r_32, tex_rgba_32, tex_r)
    with pytest.raises(ValueError, match="dst spatial dimensions"):
        gf.run(tex_r_32, tex_rgba, tex_r_32)
    # Guided upsampling (16x16 src + 32x32 guide -> 32x32 dst) succeeds.
    gf.run(tex_r, tex_rgba_32, tex_r_32)

    # 1d. float16 rejected by linear solvers (Apple MPS supports float32 only).
    a16 = device.empty((4, 4), np.float16)
    b16 = device.empty((4, 1), np.float16)
    x16 = device.empty((4, 1), np.float16)
    for solver in (
        device.mps.lu_solve(4, 1),
        device.mps.cholesky_solve(4, 1),
        device.mps.triangular_solve(4, 1),
    ):
        with pytest.raises(TypeError, match="float32"):
            solver.run(a16, b16, x16)

    # 2. Precomputed histogram buffer validation + channel mismatch in histogram_equalization.
    tex_r8_dst = device.empty_texture((16, 16), "r8Unorm")
    eq = device.mps.histogram_equalization(num_bins=256)
    assert eq.required_size(tex_r8) >= 256 * 4
    with pytest.raises(ValueError, match="same number of channels"):
        eq.run(tex_rgba8, tex_r8_dst)
    with pytest.raises(ValueError, match="distinct textures"):
        eq.run(tex_r8, tex_r8)
    small_hist = device.empty(4, np.uint32)
    with pytest.raises(ValueError, match="bytes available"):
        eq.run(tex_r8, tex_r8_dst, histogram=small_hist)
    ok_hist = device.empty(eq.required_size(tex_r8) // 4, np.uint32)
    with pytest.raises(ValueError, match="bytes available"):
        eq.run(tex_r8, tex_r8_dst, histogram=ok_hist, offset=4096)
    with pytest.raises(ValueError, match="32 bytes"):
        eq.run(tex_r8, tex_r8_dst, histogram=ok_hist, offset=4)

    # 5. Exact output shape required for top_k (not just matching total element count).
    src_2d = device.empty((4, 32), np.float32)
    vals_wrong = device.empty((2, 10), np.float32)
    idxs_ok = device.empty((4, 5), np.uint32)
    vals_ok = device.empty((4, 5), np.float32)
    idxs_wrong = device.empty((2, 10), np.uint32)
    tk = device.mps.top_k(5)
    with pytest.raises(ValueError, match="values shape"):
        tk.run(src_2d, vals_wrong, idxs_ok)
    with pytest.raises(ValueError, match="indices shape"):
        tk.run(src_2d, vals_ok, idxs_wrong)
