from __future__ import annotations
import math
import numpy as np

from ..buffer import Buffer
from ..texture import Texture


def _check_odd(name: str, value: int) -> None:
    # Metal's own requirement for Box/Tent/AreaMax/AreaMin/Median/
    # Convolution kernel dimensions -- checked here with a clear message
    # instead of letting it reach MPS's own (opaque) validation failure.
    if value <= 0 or value % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer, got {value}")


def _check_2d_texture(tex: Texture, role: str, *, need_readable: bool = False, need_writable: bool = False) -> None:
    if tex.dims != 2:
        raise ValueError(f"{role} must be a 2D Texture, got {tex.dims}D")
    if need_readable and not tex.readable:
        raise ValueError(f"{role} must be created with readable=True")
    if need_writable and not tex.writable:
        raise ValueError(f"{role} must be created with writable=True")


def _normalize_bounds(name: str, value) -> tuple[float, float, float, float]:
    if isinstance(value, (int, float, np.number)):
        v = float(value)
        return (v, v, v, v)
    out = tuple(float(x) for x in value)
    if len(out) != 4:
        raise ValueError(f"{name} must be a scalar or have 4 components (R, G, B, A), got {len(out)}")
    return out


class MPSImageOp:
    """Wraps one MPS unary image kernel (Gaussian/box/tent blur, sobel,
    laplacian, median, area max/min, threshold, convolution, lanczos/
    bilinear scale, ...) -- built via MPS's factory methods on
    Device.mps, never constructed directly. Reusable across many .run()
    calls, same "build once, dispatch many" shape as Pipeline."""

    def __init__(self, _op, device):
        self._op     = _op  # _mtlpy.MPSImageOp
        self._device = device

    def run(self, src: Texture, dst: Texture, wait: bool = True) -> tuple[float, float]:
        """src/dst must be 2D textures belonging to this op's Device (src
        readable, dst writable). Most kernels in this family (blur, edge
        detection, morphology, threshold, convolution) require src/dst to be
        the same spatial shape; the two resize kernels
        (MPS.lanczos_scale()/bilinear_scale()) are the exception -- dst's
        shape *is* the target size, and it need not match src's.

        Returns (gpu_start, gpu_end) in seconds when wait=True, (0.0, 0.0)
        otherwise -- same MTLCommandBuffer GPUStartTime/GPUEndTime
        convention as Pipeline.run(). Releases the GIL for the whole call.

        Error reporting: participates in the Device's default queue error
        tracking -- raises GPUError before submitting if a prior wait=False
        operation failed, and records any failure from wait=False runs for
        the next operation or Device.synchronize()."""
        if src._device is not self._device or dst._device is not self._device:
            raise ValueError(
                "src/dst must belong to the same Device this MPSImageOp was "
                "created from -- Metal does not allow referencing resources from "
                "different MTLDevice objects in the same command buffer"
            )
        _check_2d_texture(src, "src", need_readable=True)
        _check_2d_texture(dst, "dst", need_writable=True)
        return self._op.run(src._tex, dst._tex, wait)


class MPSHistogram:
    """Wraps MPSImageHistogram -- unlike every MPSImageOp kernel above
    (texture in, texture out), this is texture in, a flat Buffer of
    per-channel uint32 bin counts out. Built via MPS.histogram(), never
    constructed directly."""

    def __init__(self, _hist, num_bins: int, include_alpha: bool, device):
        self._hist         = _hist  # _mtlpy.MPSHistogram
        self.num_bins      = num_bins
        self.include_alpha = include_alpha
        self._device       = device

    def _check_device(self, obj, kind: str) -> None:
        if obj._device is not self._device:
            raise ValueError(
                f"{kind} must belong to the same Device this MPSHistogram was "
                f"created from -- Metal does not allow referencing resources from "
                f"different MTLDevice objects in the same command buffer"
            )

    def _channels(self, src: Texture) -> int:
        # "If histogramInfo.histogramForAlpha is false and the source image
        # is RGBA then only histogram results for RGB channels are stored"
        # (MPSImageHistogram.h) -- only a 4-channel source is affected.
        return src.channels if (src.channels != 4 or self.include_alpha) else 3

    def required_size(self, src: Texture) -> int:
        """Bytes required in a destination Buffer to hold src's histogram --
        depends on src's channel count and this histogram's num_bins/
        include_alpha. Call before run() if managing your own Buffer (e.g.
        reusing one across frames); compute() below does this for you."""
        self._check_device(src, "src")
        _check_2d_texture(src, "src", need_readable=True)
        return self._hist.required_size(src._tex)

    def run(self, src: Texture, dst: Buffer, offset: int = 0, wait: bool = True) -> tuple[float, float]:
        """dst must already have >= required_size(src) bytes available
        starting at offset (see that method); offset must be a non-negative
        multiple of 32 bytes (Metal's own alignment rule for this call).
        Results land in dst as consecutive uint32 bin counts --
        numberOfHistogramEntries values for the R channel, then G, then B,
        then A if this histogram includes alpha (see _channels() above).
        compute() below is a convenience that also allocates dst and reshapes
        the result for you.

        Returns (gpu_start, gpu_end) in seconds when wait=True, (0.0, 0.0)
        otherwise -- same MTLCommandBuffer GPUStartTime/GPUEndTime
        convention as Pipeline.run(). Releases the GIL for the whole call.

        Error reporting: participates in the Device's default queue error
        tracking -- raises GPUError before submitting if a prior wait=False
        operation failed, and records any failure from wait=False runs for
        the next operation or Device.synchronize()."""
        self._check_device(src, "src")
        self._check_device(dst, "dst")
        _check_2d_texture(src, "src", need_readable=True)
        if offset < 0 or offset % 32 != 0:
            raise ValueError(f"offset must be a non-negative multiple of 32 bytes, got {offset}")
        needed = self.required_size(src)
        have = dst.size * dst.dtype.itemsize - offset
        if have < needed:
            raise ValueError(
                f"dst has {have} bytes available at offset={offset}, but this "
                f"histogram needs {needed} bytes for a {src.shape} source"
            )
        return self._hist.run(src._tex, dst._buf, offset, wait)

    def compute(self, src: Texture, wait: bool = True) -> np.ndarray:
        """Convenience: allocates a correctly sized Buffer, runs the
        histogram, and reshapes the result to (channels, num_bins) uint32,
        where channels is _channels(src) (see above). Allocates a new
        Buffer on every call; for a hot loop, call required_size()/run()
        directly against a Buffer you keep across calls instead (same
        allocate-once tradeoff as Texture.upload_from_buffer())."""
        self._check_device(src, "src")
        nbytes = self.required_size(src)
        dst = self._device.empty((nbytes + 3) // 4, np.uint32)
        self.run(src, dst, wait=wait)
        channels = self._channels(src)
        return dst.numpy()[:channels * self.num_bins].reshape(channels, self.num_bins)


class MPS:
    """Entry point for MetalPerformanceShaders image kernels -- see
    Device.mps. Each method below is a thin factory returning a reusable
    MPSImageOp (or, for histogram(), an MPSHistogram); none of them do any
    GPU work themselves.

    This mostly covers MPS's MPSUnaryImageKernel family (one texture in,
    one texture out, no custom MSL, no grid/threadgroup sizing of your own
    -- MPS picks its own internal dispatch strategy); histogram() is the
    one exception (texture in, a Buffer of bin counts out -- see
    MPSHistogram above). MPS's linear-algebra (MPSMatrix*) and neural-
    network kernels operate on Buffers throughout and aren't part of this
    module."""

    def __init__(self, device):
        self._device = device
        self._mps    = device._dev.mps()  # _mtlpy.MPSImageFactory

    def gaussian_blur(self, sigma: float) -> MPSImageOp:
        """Gaussian blur with standard deviation sigma (> 0). See
        benchmarks/gaussian_blur_mps_bench.py for a comparison against a
        hand-written MSL Gaussian blur kernel."""
        sigma = float(sigma)
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError(f"sigma must be a positive finite number, got {sigma}")
        return MPSImageOp(self._mps.gaussian_blur(sigma), self._device)

    def box_blur(self, kernel_width: int, kernel_height: int) -> MPSImageOp:
        """Unweighted-average blur over a kernel_width x kernel_height
        window -- cheaper than a true Gaussian for large blur radii (MPS
        implements it as a separable filter internally). Both dims must be
        odd."""
        _check_odd("kernel_width", kernel_width)
        _check_odd("kernel_height", kernel_height)
        return MPSImageOp(self._mps.box_blur(kernel_width, kernel_height), self._device)

    def tent_blur(self, kernel_width: int, kernel_height: int) -> MPSImageOp:
        """Triangle-weighted blur (linearly decreasing weight from center)
        over a kernel_width x kernel_height window -- a softer falloff than
        box_blur's flat average. Both dims must be odd."""
        _check_odd("kernel_width", kernel_width)
        _check_odd("kernel_height", kernel_height)
        return MPSImageOp(self._mps.tent_blur(kernel_width, kernel_height), self._device)

    def sobel(self) -> MPSImageOp:
        """Sobel edge-detection gradient magnitude. Multi-channel sources
        are first converted to gray using MPS's default NTSC-ish weights
        (there's no way to override that from here yet)."""
        return MPSImageOp(self._mps.sobel(), self._device)

    def laplacian(self) -> MPSImageOp:
        """Laplacian edge/detail filter. Output can go negative for a
        signed-representable dst dtype (e.g. a float texture); for an
        unsigned/normalized dst you'd want to bias+rescale the result
        yourself, since this binding doesn't expose MPSImageLaplacian's
        `bias` property."""
        return MPSImageOp(self._mps.laplacian(), self._device)

    def median(self, kernel_diameter: int) -> MPSImageOp:
        """Median filter over a kernel_diameter x kernel_diameter window --
        edge-preserving noise reduction. kernel_diameter must be odd.
        NOTE (Apple's own restriction, not this binding's): only supports
        source textures with <= 8 bits/channel (e.g. r8Unorm/rgba8Unorm),
        not a float format like r32Float."""
        _check_odd("kernel_diameter", kernel_diameter)
        return MPSImageOp(self._mps.median(kernel_diameter), self._device)

    def area_max(self, kernel_width: int, kernel_height: int) -> MPSImageOp:
        """Grayscale dilation: each output pixel is the max over a
        kernel_width x kernel_height window (per channel, independently).
        Both dims must be odd."""
        _check_odd("kernel_width", kernel_width)
        _check_odd("kernel_height", kernel_height)
        return MPSImageOp(self._mps.area_max(kernel_width, kernel_height), self._device)

    def area_min(self, kernel_width: int, kernel_height: int) -> MPSImageOp:
        """Grayscale erosion: each output pixel is the min over a
        kernel_width x kernel_height window (per channel, independently).
        Both dims must be odd."""
        _check_odd("kernel_width", kernel_width)
        _check_odd("kernel_height", kernel_height)
        return MPSImageOp(self._mps.area_min(kernel_width, kernel_height), self._device)

    def threshold_binary(self, threshold_value: float, maximum_value: float) -> MPSImageOp:
        """output = maximum_value where input > threshold_value, else 0
        (per channel). Multi-channel sources are converted to gray first
        using MPS's default color transform, same caveat as sobel()."""
        return MPSImageOp(
            self._mps.threshold_binary(threshold_value, maximum_value), self._device)

    def convolution(self, weights: np.ndarray) -> MPSImageOp:
        """Arbitrary kernel_height x kernel_width convolution -- weights is
        a 2D array (row-major, matching how you'd write out the kernel by
        hand), both dims must be odd. This subsumes gaussian_blur()/
        box_blur()/tent_blur()/sobel()/laplacian() (they're all just
        MPSImageConvolution with a specific fixed weight matrix internally)
        -- use this one directly for a custom stencil MPS doesn't have a
        named kernel for, e.g. the 5x5 weights in
        benchmarks/gaussian_blur_kernel.txt itself."""
        weights = np.asarray(weights, dtype=np.float32)
        if weights.ndim != 2:
            raise ValueError(f"weights must be 2D (kernel_height, kernel_width), got shape {weights.shape}")
        kernel_height, kernel_width = weights.shape
        _check_odd("kernel_width", kernel_width)
        _check_odd("kernel_height", kernel_height)
        flat = np.ascontiguousarray(weights).ravel().tolist()
        return MPSImageOp(
            self._mps.convolution(kernel_width, kernel_height, flat), self._device)

    def lanczos_scale(self) -> MPSImageOp:
        """High-quality resize (Lanczos resampling). Unlike every other
        kernel in this module, src/dst passed to the returned MPSImageOp's
        .run() need NOT be the same shape -- dst's shape *is* the target
        size; the whole source image is scaled to fit it exactly."""
        return MPSImageOp(self._mps.lanczos_scale(), self._device)

    def bilinear_scale(self) -> MPSImageOp:
        """Cheaper resize (bilinear resampling) -- see lanczos_scale()'s
        note on src/dst not needing to match shape."""
        return MPSImageOp(self._mps.bilinear_scale(), self._device)

    def histogram(self, num_bins: int = 256, min_value=(0.0, 0.0, 0.0, 0.0),
                  max_value=(1.0, 1.0, 1.0, 1.0), include_alpha: bool = False) -> MPSHistogram:
        """Per-channel pixel-value histogram -- num_bins must be a power of
        2 >= 2 (Metal's own requirement). min_value/max_value are either a
        scalar (broadcast to all 4 channels) or a 4-component (R, G, B, A)
        sequence of clamp bounds: values outside [min, max] are clipped into
        the first/last bin rather than dropped (extra components beyond src's
        own channel count are simply unused). include_alpha only matters for
        a 4-channel source -- see MPSHistogram's docstring. Returns an
        MPSHistogram, not an MPSImageOp (see that class -- this kernel's
        output is a Buffer, not a Texture)."""
        if num_bins < 2 or (num_bins & (num_bins - 1)) != 0:
            raise ValueError(f"num_bins must be a power of 2 >= 2, got {num_bins}")
        min_v = _normalize_bounds("min_value", min_value)
        max_v = _normalize_bounds("max_value", max_value)
        raw = self._mps.histogram(num_bins, include_alpha, min_v, max_v)
        return MPSHistogram(raw, num_bins, include_alpha, self._device)
