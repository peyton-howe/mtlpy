from __future__ import annotations
import math
import numpy as np

from ..buffer import Buffer
from ..texture import Texture

# Must match enum values in csrc/mps/kernels.h and csrc/mps/matrix.h.
_EDGE_MODES = {"zero": 0, "clamp": 1}
_EDGE_MODE_NAMES = {0: "zero", 1: "clamp"}
_REDUCE_OPS = {"sum": 0, "mean": 1, "min": 2, "max": 3}
_MATRIX_DTYPES = {
    np.dtype(np.float32): 0,
    np.dtype(np.float16): 1,
    np.dtype(np.uint32):  2,
}
_RANDOM_DISTRIBUTIONS = {"uniform": 0, "normal": 1, "default": 2}


def _check_odd(name: str, value: int) -> None:
    if value <= 0 or value % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer, got {value}")


def _resolve_edge_mode(edge_mode: str) -> int:
    if edge_mode not in _EDGE_MODES:
        raise ValueError(f"edge_mode must be one of {sorted(_EDGE_MODES)}, got {edge_mode!r}")
    return _EDGE_MODES[edge_mode]


def _normalize_color_transform(color_transform) -> tuple[float, float, float] | None:
    if color_transform is None:
        return None
    out = tuple(float(x) for x in color_transform)
    if len(out) != 3:
        raise ValueError(f"color_transform must have 3 components (R, G, B), got {len(out)}")
    return out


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


def _check_same_device(device, obj, kind: str, owner: str) -> None:
    if obj._device is not device:
        raise ValueError(
            f"{kind} must belong to the same Device this {owner} was "
            "created from -- Metal does not allow referencing resources from "
            "different MTLDevice objects in the same command buffer"
        )


def _float_matrix_dtype(buf: Buffer, role: str) -> int:
    dt = np.dtype(buf.dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float16)):
        raise TypeError(f"{role} must have dtype float32 or float16, got {dt}")
    return _MATRIX_DTYPES[dt]


# ---------------------------------------------------------------------------
# Image ops
# ---------------------------------------------------------------------------

class MPSImageOp:
    """Wraps one MPS unary image kernel (blur, edge, morphology, threshold,
    convolution, resize, integral, distance transform, transpose, statistics,
    row/column reductions) -- built via Device.mps, never constructed directly.
    Reusable across many .run() calls, same "build once, dispatch many" shape
    as Pipeline."""

    def __init__(self, _op, device, *, _channel_rule: str = "same", _min_dst_width: int = 1):
        self._op            = _op  # _mtlpy.MPSImageOp
        self._device        = device
        self._channel_rule  = _channel_rule
        self._min_dst_width = _min_dst_width

    @property
    def edge_mode(self) -> str:
        """How out-of-bounds pixels are sampled: 'zero' (MPS default) or
        'clamp' (repeat border texels, avoiding darkened edges on blurs and
        ringing on lanczos_scale)."""
        return _EDGE_MODE_NAMES[self._op.edge_mode]

    @edge_mode.setter
    def edge_mode(self, mode: str) -> None:
        self._op.edge_mode = _resolve_edge_mode(mode)

    def run(self, src: Texture, dst: Texture, wait: bool = True) -> tuple[float, float]:
        """src/dst must be 2D textures belonging to this op's Device (src
        readable, dst writable). Returns (gpu_start, gpu_end) in seconds when
        wait=True, (0.0, 0.0) otherwise. Releases the GIL for the whole call
        and participates in Device.synchronize() / async GPUError reporting."""
        _check_same_device(self._device, src, "src", "MPSImageOp")
        _check_same_device(self._device, dst, "dst", "MPSImageOp")
        _check_2d_texture(src, "src", need_readable=True)
        _check_2d_texture(dst, "dst", need_writable=True)
        if src.mtl_ptr == dst.mtl_ptr:
            raise ValueError("src and dst must be distinct textures (in-place execution is not supported)")
        if self._channel_rule == "same" and src.channels != dst.channels:
            raise ValueError(
                f"src and dst must have the same number of channels, got "
                f"{src.pixel_format!r} ({src.channels}) and {dst.pixel_format!r} ({dst.channels})"
            )
        elif self._channel_rule == "luma_or_same" and dst.channels not in (1, src.channels):
            raise ValueError(
                f"dst must be 1-channel or match src's channel count ({src.channels}), got "
                f"{dst.pixel_format!r} ({dst.channels})"
            )
        if dst.width < self._min_dst_width:
            raise ValueError(
                f"dst width must be >= {self._min_dst_width}, got {dst.width} (shape {dst.shape})"
            )
        return self._op.run(src._tex, dst._tex, wait)


class MPSHistogram:
    """Wraps MPSImageHistogram: texture in, flat Buffer of per-channel uint32
    bin counts out. Built via Device.mps.histogram()."""

    def __init__(self, _hist, num_bins: int, include_alpha: bool, device):
        self._hist         = _hist  # _mtlpy.MPSHistogram
        self.num_bins      = num_bins
        self.include_alpha = include_alpha
        self._device       = device

    def _channels(self, src: Texture) -> int:
        return src.channels if (src.channels != 4 or self.include_alpha) else 3

    def required_size(self, src: Texture) -> int:
        """Bytes required in a destination Buffer to hold src's histogram."""
        _check_same_device(self._device, src, "src", "MPSHistogram")
        _check_2d_texture(src, "src", need_readable=True)
        return self._hist.required_size(src._tex)

    def run(self, src: Texture, dst: Buffer, offset: int = 0, wait: bool = True) -> tuple[float, float]:
        """Computes src's histogram into dst starting at offset (must be a
        non-negative multiple of 32 bytes with >= required_size(src) bytes
        available). Releases the GIL and participates in async GPUError tracking."""
        _check_same_device(self._device, src, "src", "MPSHistogram")
        _check_same_device(self._device, dst, "dst", "MPSHistogram")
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
        """Convenience: allocates a Buffer, runs the histogram, and returns a
        (channels, num_bins) uint32 ndarray."""
        _check_same_device(self._device, src, "src", "MPSHistogram")
        nbytes = self.required_size(src)
        dst = self._device.empty((nbytes + 3) // 4, np.uint32)
        self.run(src, dst, wait=wait)
        channels = self._channels(src)
        return dst.numpy()[:channels * self.num_bins].reshape(channels, self.num_bins)


class MPSHistogramEqualization:
    """Wraps MPSImageHistogramEqualization: equalizes a texture's intensity
    distribution, either using a precomputed histogram Buffer or computing the
    histogram automatically in the same command buffer."""

    def __init__(self, _eq, device):
        self._eq     = _eq  # _mtlpy.MPSHistogramEqualization
        self._device = device

    def required_size(self, src: Texture) -> int:
        """Bytes required in a precomputed histogram Buffer for src."""
        _check_same_device(self._device, src, "src", "MPSHistogramEqualization")
        _check_2d_texture(src, "src", need_readable=True)
        return self._eq.required_size(src._tex)

    def run(self, src: Texture, dst: Texture, *, histogram: Buffer | None = None,
            offset: int = 0, wait: bool = True) -> tuple[float, float]:
        """Equalizes src into dst. If histogram is None, computes src's
        histogram into a temporary GPU buffer in the same command buffer; if
        given, uses the precomputed histogram at offset (32-byte aligned, with
        >= required_size(src) bytes available)."""
        _check_same_device(self._device, src, "src", "MPSHistogramEqualization")
        _check_same_device(self._device, dst, "dst", "MPSHistogramEqualization")
        _check_2d_texture(src, "src", need_readable=True)
        _check_2d_texture(dst, "dst", need_writable=True)
        if src.mtl_ptr == dst.mtl_ptr:
            raise ValueError("src and dst must be distinct textures (in-place execution is not supported)")
        if src.channels != dst.channels:
            raise ValueError(
                f"src and dst must have the same number of channels, got "
                f"{src.pixel_format!r} ({src.channels}) and {dst.pixel_format!r} ({dst.channels})"
            )
        if histogram is not None:
            _check_same_device(self._device, histogram, "histogram", "MPSHistogramEqualization")
            if offset < 0 or offset % 32 != 0:
                raise ValueError(f"offset must be a non-negative multiple of 32 bytes, got {offset}")
            needed = self.required_size(src)
            have = histogram.size * histogram.dtype.itemsize - offset
            if have < needed:
                raise ValueError(
                    f"histogram has {have} bytes available at offset={offset}, but "
                    f"histogram_equalization needs {needed} bytes for a {src.shape} source"
                )
        return self._eq.run(
            src._tex, dst._tex,
            histogram._buf if histogram is not None else None,
            offset, wait,
        )


class MPSGuidedFilter:
    """Wraps MPSImageGuidedFilter: edge-preserving smoothing and guided
    upsampling (regression + reconstruction in one command buffer).

    guide must be a 4-channel (RGBA) texture; src may be 1-channel (color-
    correlated regression) or multi-channel (per-channel A/B regression)."""

    def __init__(self, _gf, device):
        self._gf     = _gf  # _mtlpy.MPSGuidedFilter
        self._device = device

    def run(self, src: Texture, guide: Texture, dst: Texture, *,
            weights: Texture | None = None, wait: bool = True) -> tuple[float, float]:
        _check_same_device(self._device, src, "src", "MPSGuidedFilter")
        _check_same_device(self._device, guide, "guide", "MPSGuidedFilter")
        _check_same_device(self._device, dst, "dst", "MPSGuidedFilter")
        _check_2d_texture(src, "src", need_readable=True)
        _check_2d_texture(guide, "guide", need_readable=True)
        _check_2d_texture(dst, "dst", need_writable=True)
        if guide.channels != 4:
            raise ValueError(
                f"guide must be a 4-channel (RGBA) texture for MPSImageGuidedFilter, "
                f"got {guide.pixel_format!r} ({guide.channels} channel(s))"
            )
        if (dst.height, dst.width) != (guide.height, guide.width):
            raise ValueError(
                f"dst spatial dimensions {(dst.height, dst.width)} must match "
                f"guide spatial dimensions {(guide.height, guide.width)}"
            )
        if weights is not None:
            _check_same_device(self._device, weights, "weights", "MPSGuidedFilter")
            _check_2d_texture(weights, "weights", need_readable=True)
            if weights.channels != 1:
                raise ValueError(f"weights must be a 1-channel texture, got {weights.channels} channels")
        return self._gf.run(
            src._tex, guide._tex, dst._tex,
            weights._tex if weights is not None else None,
            src.channels == 1, wait,
        )


# ---------------------------------------------------------------------------
# Matrix ops (Buffer -> Buffer)
# ---------------------------------------------------------------------------

class MPSMatrixMul:
    """Wraps MPSMatrixMultiplication: out = alpha * op(a) @ op(b) + beta * out.
    Supports contiguous 2D (M, K) @ (K, N) -> (M, N) and 3D batched
    (B, M, K) @ (B, K, N) -> (B, M, N) float32 or float16 Buffers zero-copy."""

    def __init__(self, _op, M: int, N: int, K: int,
                 transpose_left: bool, transpose_right: bool, device):
        self._op              = _op
        self.M, self.N, self.K = M, N, K
        self.transpose_left   = transpose_left
        self.transpose_right  = transpose_right
        self._device          = device

    def run(self, a: Buffer, b: Buffer, out: Buffer, wait: bool = True) -> tuple[float, float]:
        _check_same_device(self._device, a, "a", "MPSMatrixMul")
        _check_same_device(self._device, b, "b", "MPSMatrixMul")
        _check_same_device(self._device, out, "out", "MPSMatrixMul")
        dt = _float_matrix_dtype(a, "a")
        if np.dtype(b.dtype) != np.dtype(a.dtype) or np.dtype(out.dtype) != np.dtype(a.dtype):
            raise TypeError(
                f"a, b, and out must share the same dtype, got {a.dtype}, {b.dtype}, {out.dtype}"
            )
        a_mat = (self.K, self.M) if self.transpose_left else (self.M, self.K)
        b_mat = (self.N, self.K) if self.transpose_right else (self.K, self.N)
        c_mat = (self.M, self.N)

        batch_size = 1
        if len(a.shape) == 3:
            batch_size = a.shape[0]
            if a.shape[1:] != a_mat or b.shape != (batch_size, *b_mat) or out.shape != (batch_size, *c_mat):
                raise ValueError(
                    f"Expected batched shapes {(batch_size, *a_mat)} @ {(batch_size, *b_mat)} -> "
                    f"{(batch_size, *c_mat)}, got {a.shape} @ {b.shape} -> {out.shape}"
                )
        elif len(a.shape) == 2:
            if a.shape != a_mat or b.shape != b_mat or out.shape != c_mat:
                raise ValueError(
                    f"Expected shapes {a_mat} @ {b_mat} -> {c_mat}, got {a.shape} @ {b.shape} -> {out.shape}"
                )
        else:
            # Flat buffers allowed as long as total element counts match single-matrix sizes.
            if a.size < a_mat[0] * a_mat[1] or b.size < b_mat[0] * b_mat[1] or out.size < c_mat[0] * c_mat[1]:
                raise ValueError("Flat buffer too small for matmul dimensions")
        return self._op.run(a._buf, b._buf, out._buf, dt, batch_size, wait)


class MPSMatrixVecMul:
    """Wraps MPSMatrixVectorMultiplication: out = alpha * op(a) @ x + beta * out."""

    def __init__(self, _op, rows: int, cols: int, transpose: bool, device):
        self._op       = _op
        self.rows      = rows
        self.cols      = cols
        self.transpose = transpose
        self._device   = device

    def run(self, a: Buffer, x: Buffer, out: Buffer, wait: bool = True) -> tuple[float, float]:
        _check_same_device(self._device, a, "a", "MPSMatrixVecMul")
        _check_same_device(self._device, x, "x", "MPSMatrixVecMul")
        _check_same_device(self._device, out, "out", "MPSMatrixVecMul")
        dt = _float_matrix_dtype(a, "a")
        if np.dtype(x.dtype) != np.dtype(a.dtype) or np.dtype(out.dtype) != np.dtype(a.dtype):
            raise TypeError(
                f"a, x, and out must share the same dtype, got {a.dtype}, {x.dtype}, {out.dtype}"
            )
        expected_a = (self.cols, self.rows) if self.transpose else (self.rows, self.cols)
        if len(a.shape) == 2 and a.shape != expected_a:
            raise ValueError(f"Expected matrix shape {expected_a}, got {a.shape}")
        if x.size < self.cols or out.size < self.rows:
            raise ValueError(f"Expected vector sizes x>={self.cols}, out>={self.rows}, got {x.size}, {out.size}")
        return self._op.run(a._buf, x._buf, out._buf, dt, wait)


class MPSMatrixTopK:
    """Wraps MPSMatrixFindTopK: finds the k largest values and their uint32
    column indices along the last axis of a 2D (rows, cols) or 3D
    (batch, rows, cols) float32/float16 Buffer (1 <= k <= 16)."""

    def __init__(self, _op, k: int, device):
        self._op     = _op
        self.k       = k
        self._device = device

    def run(self, src: Buffer, values: Buffer, indices: Buffer, wait: bool = True) -> tuple[float, float]:
        _check_same_device(self._device, src, "src", "MPSMatrixTopK")
        _check_same_device(self._device, values, "values", "MPSMatrixTopK")
        _check_same_device(self._device, indices, "indices", "MPSMatrixTopK")
        dt = _float_matrix_dtype(src, "src")
        if np.dtype(values.dtype) != np.dtype(src.dtype):
            raise TypeError(f"values dtype {values.dtype} must match src dtype {src.dtype}")
        if np.dtype(indices.dtype) != np.dtype(np.uint32):
            raise TypeError(f"indices must have dtype uint32, got {indices.dtype}")

        if len(src.shape) == 1:
            batch_size, rows, cols = 1, 1, src.shape[0]
            expected_out = (self.k,)
        elif len(src.shape) == 2:
            batch_size, (rows, cols) = 1, src.shape
            expected_out = (rows, self.k)
        elif len(src.shape) == 3:
            batch_size, rows, cols = src.shape
            expected_out = (batch_size, rows, self.k)
        else:
            raise ValueError(f"src must be 1D, 2D, or 3D, got shape {src.shape}")

        if cols < self.k:
            raise ValueError(f"src last dimension ({cols}) must be >= k ({self.k})")
        if values.shape != expected_out:
            raise ValueError(f"values shape {values.shape} does not match expected {expected_out}")
        if indices.shape != expected_out:
            raise ValueError(f"indices shape {indices.shape} does not match expected {expected_out}")

        return self._op.run(src._buf, values._buf, indices._buf, rows, cols, batch_size, dt, wait)


class MPSMatrixRandom:
    """Wraps MPSMatrixRandomPhilox: fills any Buffer on the GPU with uniform
    float32, normal float32, or raw uint32 random numbers."""

    def __init__(self, _op, expected_dtype: np.dtype, device):
        self._op            = _op
        self.dtype          = expected_dtype
        self._device        = device

    def run(self, dst: Buffer, wait: bool = True) -> tuple[float, float]:
        _check_same_device(self._device, dst, "dst", "MPSMatrixRandom")
        if np.dtype(dst.dtype) != self.dtype:
            raise TypeError(f"dst must have dtype {self.dtype}, got {dst.dtype}")
        return self._op.run(dst._buf, dst.size, wait)


class _MPSMatrixSolver:
    def __init__(self, _op, order: int, nrhs: int, device, name: str, right: bool = False):
        self._op     = _op
        self.order   = order
        self.nrhs    = nrhs
        self.right   = right
        self._device = device
        self._name   = name

    def run(self, a: Buffer, b: Buffer, x: Buffer, wait: bool = True) -> tuple[float, float]:
        _check_same_device(self._device, a, "a", self._name)
        _check_same_device(self._device, b, "b", self._name)
        _check_same_device(self._device, x, "x", self._name)
        if np.dtype(a.dtype) != np.dtype(np.float32):
            raise TypeError(f"{self._name} requires float32 dtype, got {a.dtype}")
        dt = _MATRIX_DTYPES[np.dtype(np.float32)]
        if np.dtype(b.dtype) != np.dtype(a.dtype) or np.dtype(x.dtype) != np.dtype(a.dtype):
            raise TypeError(
                f"a, b, and x must share the same dtype, got {a.dtype}, {b.dtype}, {x.dtype}"
            )
        if len(a.shape) == 2 and a.shape != (self.order, self.order):
            raise ValueError(f"Expected square matrix ({self.order}, {self.order}), got {a.shape}")
        rhs_shape = (self.nrhs, self.order) if self.right else (self.order, self.nrhs)
        if len(b.shape) == 2 and b.shape != rhs_shape:
            raise ValueError(f"Expected b shape {rhs_shape}, got {b.shape}")
        if len(x.shape) == 2 and x.shape != rhs_shape:
            raise ValueError(f"Expected x shape {rhs_shape}, got {x.shape}")
        if b.size < self.order * self.nrhs or x.size < self.order * self.nrhs:
            raise ValueError(f"b and x must have at least {self.order * self.nrhs} elements")
        return self._op.run(a._buf, b._buf, x._buf, dt, wait)


class MPSMatrixLUSolve(_MPSMatrixSolver):
    """Solves op(A) * X = B for float32 matrices via LU decomposition with
    partial pivoting in one command buffer without mutating A. Raises
    RuntimeError if A is singular when wait=True (with wait=False, the GPU
    status buffer is not read back and singular matrices may yield NaN/inf
    without raising)."""


class MPSMatrixCholeskySolve(_MPSMatrixSolver):
    """Solves A * X = B for float32 symmetric positive-definite A via Cholesky
    factorization in one command buffer without mutating A. Raises RuntimeError
    if A is not positive definite when wait=True (with wait=False, the GPU
    status buffer is not read back and non-SPD matrices may yield NaN/inf
    without raising)."""


class MPSMatrixTriangularSolve(_MPSMatrixSolver):
    """Solves op(A) * X = alpha * B (or X * op(A) = alpha * B when right=True)
    for a float32 upper or lower triangular matrix A."""


# ---------------------------------------------------------------------------
# Entry point: Device.mps
# ---------------------------------------------------------------------------

class MPS:
    """Entry point for MetalPerformanceShaders kernels -- see Device.mps.

    Each method is a thin factory returning a reusable GPU op (no GPU work is
    performed until .run() / .compute() is called). Covers MPS image filters,
    statistics, histograms, guided filtering, and MPSMatrix linear algebra /
    random number generation."""

    def __init__(self, device):
        self._device = device
        self._mps    = device._dev.mps()  # _mtlpy.MPSImageFactory

    # -- Blur & smoothing --

    def gaussian_blur(self, sigma: float, *, edge_mode: str = "zero") -> MPSImageOp:
        """Separable Gaussian blur with standard deviation sigma (> 0).
        Pass edge_mode='clamp' to repeat border pixels instead of zero-padding."""
        sigma = float(sigma)
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError(f"sigma must be a positive finite number, got {sigma}")
        return MPSImageOp(self._mps.gaussian_blur(sigma, _resolve_edge_mode(edge_mode)), self._device)

    def box_blur(self, kernel_width: int, kernel_height: int, *, edge_mode: str = "zero") -> MPSImageOp:
        """Unweighted box blur over an odd kernel_width x kernel_height window."""
        _check_odd("kernel_width", kernel_width)
        _check_odd("kernel_height", kernel_height)
        return MPSImageOp(
            self._mps.box_blur(kernel_width, kernel_height, _resolve_edge_mode(edge_mode)),
            self._device,
        )

    def tent_blur(self, kernel_width: int, kernel_height: int, *, edge_mode: str = "zero") -> MPSImageOp:
        """Triangle-weighted blur over an odd kernel_width x kernel_height window."""
        _check_odd("kernel_width", kernel_width)
        _check_odd("kernel_height", kernel_height)
        return MPSImageOp(
            self._mps.tent_blur(kernel_width, kernel_height, _resolve_edge_mode(edge_mode)),
            self._device,
        )

    # -- Edge, detail & convolution --

    def sobel(self, *, color_transform=None, edge_mode: str = "zero") -> MPSImageOp:
        """Sobel edge-detection gradient magnitude. color_transform optionally
        specifies 3 RGB->gray weights (defaults to BT.601 {0.299, 0.587, 0.114})."""
        return MPSImageOp(
            self._mps.sobel(_normalize_color_transform(color_transform), _resolve_edge_mode(edge_mode)),
            self._device,
            _channel_rule="luma_or_same",
        )

    def laplacian(self, *, bias: float = 0.0, edge_mode: str = "zero") -> MPSImageOp:
        """Laplacian edge/detail filter. bias is added to each output pixel
        before storage (useful for unorm textures, e.g. bias=0.5)."""
        return MPSImageOp(
            self._mps.laplacian(float(bias), _resolve_edge_mode(edge_mode)),
            self._device,
        )

    def convolution(self, weights: np.ndarray, *, bias: float = 0.0, edge_mode: str = "zero") -> MPSImageOp:
        """Arbitrary odd x odd 2D convolution (row-major float32 weights) with
        optional output bias and edge_mode ('zero' or 'clamp')."""
        weights = np.asarray(weights, dtype=np.float32)
        if weights.ndim != 2:
            raise ValueError(f"weights must be 2D (kernel_height, kernel_width), got shape {weights.shape}")
        kernel_height, kernel_width = weights.shape
        _check_odd("kernel_width", kernel_width)
        _check_odd("kernel_height", kernel_height)
        flat = np.ascontiguousarray(weights).ravel().tolist()
        return MPSImageOp(
            self._mps.convolution(kernel_width, kernel_height, flat, float(bias), _resolve_edge_mode(edge_mode)),
            self._device,
        )

    # -- Morphology & nonlinear --

    def median(self, kernel_diameter: int, *, edge_mode: str = "zero") -> MPSImageOp:
        """Edge-preserving median filter (odd diameter, <= 8 bits/channel)."""
        _check_odd("kernel_diameter", kernel_diameter)
        return MPSImageOp(
            self._mps.median(kernel_diameter, _resolve_edge_mode(edge_mode)),
            self._device,
        )

    def area_max(self, kernel_width: int, kernel_height: int, *, edge_mode: str = "zero") -> MPSImageOp:
        """Grayscale rectangular dilation (max over odd window)."""
        _check_odd("kernel_width", kernel_width)
        _check_odd("kernel_height", kernel_height)
        return MPSImageOp(
            self._mps.area_max(kernel_width, kernel_height, _resolve_edge_mode(edge_mode)),
            self._device,
        )

    def area_min(self, kernel_width: int, kernel_height: int, *, edge_mode: str = "zero") -> MPSImageOp:
        """Grayscale rectangular erosion (min over odd window)."""
        _check_odd("kernel_width", kernel_width)
        _check_odd("kernel_height", kernel_height)
        return MPSImageOp(
            self._mps.area_min(kernel_width, kernel_height, _resolve_edge_mode(edge_mode)),
            self._device,
        )

    def dilate(self, values: np.ndarray, *, edge_mode: str = "zero") -> MPSImageOp:
        """Grayscale dilation with an arbitrary 2D odd x odd probe matrix
        (MPSImageDilate: max over window of pixel - probe[y, x])."""
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2:
            raise ValueError(f"values must be 2D (kernel_height, kernel_width), got shape {values.shape}")
        kh, kw = values.shape
        _check_odd("kernel_width", kw)
        _check_odd("kernel_height", kh)
        flat = np.ascontiguousarray(values).ravel().tolist()
        return MPSImageOp(self._mps.dilate(kw, kh, flat, _resolve_edge_mode(edge_mode)), self._device)

    def erode(self, values: np.ndarray, *, edge_mode: str = "zero") -> MPSImageOp:
        """Grayscale erosion with an arbitrary 2D odd x odd probe matrix
        (MPSImageErode: min over window of pixel + probe[y, x])."""
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2:
            raise ValueError(f"values must be 2D (kernel_height, kernel_width), got shape {values.shape}")
        kh, kw = values.shape
        _check_odd("kernel_width", kw)
        _check_odd("kernel_height", kh)
        flat = np.ascontiguousarray(values).ravel().tolist()
        return MPSImageOp(self._mps.erode(kw, kh, flat, _resolve_edge_mode(edge_mode)), self._device)

    # -- Thresholds --

    def threshold_binary(self, threshold_value: float, maximum_value: float, *,
                         color_transform=None, edge_mode: str = "zero") -> MPSImageOp:
        """output = maximum_value if input > threshold_value else 0."""
        return MPSImageOp(
            self._mps.threshold_binary(
                float(threshold_value), float(maximum_value),
                _normalize_color_transform(color_transform),
                _resolve_edge_mode(edge_mode),
            ),
            self._device,
            _channel_rule="any",
        )

    def threshold_binary_inverse(self, threshold_value: float, maximum_value: float, *,
                                 color_transform=None, edge_mode: str = "zero") -> MPSImageOp:
        """output = 0 if input > threshold_value else maximum_value."""
        return MPSImageOp(
            self._mps.threshold_binary_inverse(
                float(threshold_value), float(maximum_value),
                _normalize_color_transform(color_transform),
                _resolve_edge_mode(edge_mode),
            ),
            self._device,
            _channel_rule="any",
        )

    def threshold_truncate(self, threshold_value: float, *,
                           color_transform=None, edge_mode: str = "zero") -> MPSImageOp:
        """output = min(input, threshold_value)."""
        return MPSImageOp(
            self._mps.threshold_truncate(
                float(threshold_value),
                _normalize_color_transform(color_transform),
                _resolve_edge_mode(edge_mode),
            ),
            self._device,
            _channel_rule="any",
        )

    def threshold_to_zero(self, threshold_value: float, *,
                          color_transform=None, edge_mode: str = "zero") -> MPSImageOp:
        """output = input if input > threshold_value else 0."""
        return MPSImageOp(
            self._mps.threshold_to_zero(
                float(threshold_value),
                _normalize_color_transform(color_transform),
                _resolve_edge_mode(edge_mode),
            ),
            self._device,
            _channel_rule="any",
        )

    def threshold_to_zero_inverse(self, threshold_value: float, *,
                                  color_transform=None, edge_mode: str = "zero") -> MPSImageOp:
        """output = 0 if input > threshold_value else input."""
        return MPSImageOp(
            self._mps.threshold_to_zero_inverse(
                float(threshold_value),
                _normalize_color_transform(color_transform),
                _resolve_edge_mode(edge_mode),
            ),
            self._device,
            _channel_rule="any",
        )

    # -- Resizing & geometry --

    def lanczos_scale(self, *, edge_mode: str = "zero") -> MPSImageOp:
        """High-quality Lanczos resize (dst's shape is the target size).
        Pass edge_mode='clamp' to avoid border ringing."""
        return MPSImageOp(self._mps.lanczos_scale(_resolve_edge_mode(edge_mode)), self._device)

    def bilinear_scale(self, *, edge_mode: str = "zero") -> MPSImageOp:
        """Bilinear resize (dst's shape is the target size)."""
        return MPSImageOp(self._mps.bilinear_scale(_resolve_edge_mode(edge_mode)), self._device)

    def transpose(self, *, edge_mode: str = "zero") -> MPSImageOp:
        """Transposes a 2D texture: src (H, W) -> dst (W, H)."""
        return MPSImageOp(self._mps.transpose(_resolve_edge_mode(edge_mode)), self._device)

    # -- Integral, distance transform, statistics & reductions --

    def integral(self, *, edge_mode: str = "zero") -> MPSImageOp:
        """2D summed-area table (MPSImageIntegral): dst[y, x] = sum(src[:y+1, :x+1])."""
        return MPSImageOp(self._mps.integral(_resolve_edge_mode(edge_mode)), self._device)

    def integral_of_squares(self, *, edge_mode: str = "zero") -> MPSImageOp:
        """2D summed-area table of squared pixels (MPSImageIntegralOfSquares)."""
        return MPSImageOp(self._mps.integral_of_squares(_resolve_edge_mode(edge_mode)), self._device)

    def euclidean_distance_transform(self, *, search_limit_radius: float | None = None,
                                     edge_mode: str = "zero") -> MPSImageOp:
        """2D Euclidean Distance Transform (distance from each pixel to the
        nearest non-zero pixel). search_limit_radius optionally caps the
        search window for speed."""
        if search_limit_radius is not None:
            search_limit_radius = float(search_limit_radius)
            if not math.isfinite(search_limit_radius) or search_limit_radius <= 0.0:
                raise ValueError(f"search_limit_radius must be > 0, got {search_limit_radius}")
        return MPSImageOp(
            self._mps.euclidean_distance_transform(search_limit_radius, _resolve_edge_mode(edge_mode)),
            self._device,
        )

    def statistics_mean_and_variance(self) -> MPSImageOp:
        """Computes per-channel mean and variance into a (1, 2) dst texture:
        dst[0, 0] = mean, dst[0, 1] = variance."""
        return MPSImageOp(self._mps.statistics_mean_and_variance(), self._device, _min_dst_width=2)

    def statistics_min_and_max(self) -> MPSImageOp:
        """Computes per-channel min and max into a (1, 2) dst texture:
        dst[0, 0] = min, dst[0, 1] = max."""
        return MPSImageOp(self._mps.statistics_min_and_max(), self._device, _min_dst_width=2)

    def reduce_row(self, op: str = "sum") -> MPSImageOp:
        """Reduces each row of a (H, W) texture into a (H, 1) texture.
        op must be one of 'sum', 'mean', 'min', 'max'."""
        if op not in _REDUCE_OPS:
            raise ValueError(f"op must be one of {sorted(_REDUCE_OPS)}, got {op!r}")
        return MPSImageOp(self._mps.reduce_row(_REDUCE_OPS[op]), self._device)

    def reduce_column(self, op: str = "sum") -> MPSImageOp:
        """Reduces each column of a (H, W) texture into a (1, W) texture.
        op must be one of 'sum', 'mean', 'min', 'max'."""
        if op not in _REDUCE_OPS:
            raise ValueError(f"op must be one of {sorted(_REDUCE_OPS)}, got {op!r}")
        return MPSImageOp(self._mps.reduce_column(_REDUCE_OPS[op]), self._device)

    # -- Histograms & guided filter --

    def histogram(self, num_bins: int = 256, min_value=(0.0, 0.0, 0.0, 0.0),
                  max_value=(1.0, 1.0, 1.0, 1.0), include_alpha: bool = False) -> MPSHistogram:
        """Per-channel pixel-value histogram (num_bins must be a power of 2 >= 2)."""
        if num_bins < 2 or (num_bins & (num_bins - 1)) != 0:
            raise ValueError(f"num_bins must be a power of 2 >= 2, got {num_bins}")
        min_v = _normalize_bounds("min_value", min_value)
        max_v = _normalize_bounds("max_value", max_value)
        raw = self._mps.histogram(num_bins, include_alpha, min_v, max_v)
        return MPSHistogram(raw, num_bins, include_alpha, self._device)

    def histogram_equalization(self, num_bins: int = 256, min_value=(0.0, 0.0, 0.0, 0.0),
                               max_value=(1.0, 1.0, 1.0, 1.0),
                               include_alpha: bool = False) -> MPSHistogramEqualization:
        """Histogram equalization filter (num_bins must be a power of 2 >= 2).
        Call .run(src, dst) to compute the histogram and equalize in one pass,
        or pass histogram=buf to reuse a precomputed MPSHistogram buffer."""
        if num_bins < 2 or (num_bins & (num_bins - 1)) != 0:
            raise ValueError(f"num_bins must be a power of 2 >= 2, got {num_bins}")
        min_v = _normalize_bounds("min_value", min_value)
        max_v = _normalize_bounds("max_value", max_value)
        raw = self._mps.histogram_equalization(num_bins, include_alpha, min_v, max_v)
        return MPSHistogramEqualization(raw, self._device)

    def guided_filter(self, kernel_diameter: int, epsilon: float = 1e-3, *,
                      reconstruct_scale: float = 1.0,
                      reconstruct_offset: float = 0.0) -> MPSGuidedFilter:
        """Edge-preserving guided filter (MPSImageGuidedFilter).
        kernel_diameter must be a positive odd integer; epsilon >= 0 is the
        regularization parameter."""
        _check_odd("kernel_diameter", kernel_diameter)
        epsilon = float(epsilon)
        if not math.isfinite(epsilon) or epsilon < 0.0:
            raise ValueError(f"epsilon must be a finite non-negative number, got {epsilon}")
        raw = self._mps.guided_filter(
            kernel_diameter, epsilon, float(reconstruct_scale), float(reconstruct_offset))
        return MPSGuidedFilter(raw, self._device)

    # -- MPSMatrix linear algebra & GPU RNG (Buffer -> Buffer) --

    def matmul(self, M: int, N: int, K: int, *,
               transpose_left: bool = False, transpose_right: bool = False,
               alpha: float = 1.0, beta: float = 0.0) -> MPSMatrixMul:
        """GPU matrix multiplication (MPSMatrixMultiplication):
        out = alpha * op(a) @ op(b) + beta * out for float32/float16 Buffers
        (supports 2D and 3D batched buffers zero-copy)."""
        if M <= 0 or N <= 0 or K <= 0:
            raise ValueError(f"M, N, K must all be >= 1, got ({M}, {N}, {K})")
        raw = self._mps.matmul(M, N, K, transpose_left, transpose_right, float(alpha), float(beta))
        return MPSMatrixMul(raw, M, N, K, transpose_left, transpose_right, self._device)

    def matvec(self, rows: int, cols: int, *, transpose: bool = False,
               alpha: float = 1.0, beta: float = 0.0) -> MPSMatrixVecMul:
        """GPU matrix-vector multiplication (MPSMatrixVectorMultiplication):
        out = alpha * op(a) @ x + beta * out, where op(a) is (rows, cols)."""
        if rows <= 0 or cols <= 0:
            raise ValueError(f"rows and cols must be >= 1, got ({rows}, {cols})")
        raw = self._mps.matvec(rows, cols, transpose, float(alpha), float(beta))
        return MPSMatrixVecMul(raw, rows, cols, transpose, self._device)

    def top_k(self, k: int) -> MPSMatrixTopK:
        """Finds the k largest values and uint32 indices per row
        (MPSMatrixFindTopK, 1 <= k <= 16)."""
        if k <= 0 or k > 16:
            raise ValueError(f"k must be between 1 and 16, got {k}")
        return MPSMatrixTopK(self._mps.top_k(k), k, self._device)

    def random(self, distribution: str = "uniform", *, dtype=None, seed: int = 0,
               low: float = 0.0, high: float = 1.0,
               mean: float = 0.0, std: float = 1.0) -> MPSMatrixRandom:
        """GPU Philox PRNG (MPSMatrixRandomPhilox) filling a Buffer directly.
        distribution: 'uniform' ([low, high), float32), 'normal' (mean, std,
        float32), or 'default' (raw uint32 bits)."""
        if distribution not in _RANDOM_DISTRIBUTIONS:
            raise ValueError(
                f"distribution must be one of {sorted(_RANDOM_DISTRIBUTIONS)}, got {distribution!r}"
            )
        if dtype is None:
            dt = np.dtype(np.uint32) if distribution == "default" else np.dtype(np.float32)
        else:
            dt = np.dtype(dtype)
        if distribution == "default":
            if dt != np.dtype(np.uint32):
                raise TypeError(f"'default' random distribution requires uint32 dtype, got {dt}")
        else:
            if dt != np.dtype(np.float32):
                raise TypeError(f"{distribution!r} random distribution requires float32 dtype, got {dt}")
        if distribution == "uniform" and not (low < high):
            raise ValueError(f"uniform random requires low < high, got low={low}, high={high}")
        if distribution == "normal" and not (std > 0):
            raise ValueError(f"normal random requires std > 0, got std={std}")
        raw = self._mps.random(
            _RANDOM_DISTRIBUTIONS[distribution], _MATRIX_DTYPES[dt], int(seed),
            float(low), float(high), float(mean), float(std),
        )
        return MPSMatrixRandom(raw, dt, self._device)

    def lu_solve(self, order: int, nrhs: int = 1, *, transpose: bool = False) -> MPSMatrixLUSolve:
        """LU factorization + linear solve op(A) * X = B for float32 matrices
        in one command buffer. Raises RuntimeError on singular A when wait=True
        (not checked when wait=False)."""
        if order <= 0 or nrhs <= 0:
            raise ValueError(f"order and nrhs must be >= 1, got ({order}, {nrhs})")
        raw = self._mps.lu_solve(order, nrhs, transpose)
        return MPSMatrixLUSolve(raw, order, nrhs, self._device, "MPSMatrixLUSolve")

    def cholesky_solve(self, order: int, nrhs: int = 1, *, lower: bool = True) -> MPSMatrixCholeskySolve:
        """Cholesky factorization + linear solve A * X = B for float32
        symmetric positive-definite A in one command buffer. Raises RuntimeError
        on non-SPD A when wait=True (not checked when wait=False)."""
        if order <= 0 or nrhs <= 0:
            raise ValueError(f"order and nrhs must be >= 1, got ({order}, {nrhs})")
        raw = self._mps.cholesky_solve(order, nrhs, lower)
        return MPSMatrixCholeskySolve(raw, order, nrhs, self._device, "MPSMatrixCholeskySolve")

    def triangular_solve(self, order: int, nrhs: int = 1, *, upper: bool = False,
                         transpose: bool = False, unit: bool = False,
                         right: bool = False, alpha: float = 1.0) -> MPSMatrixTriangularSolve:
        """Triangular linear solve op(A) * X = alpha * B (or X * op(A) = alpha * B
        when right=True) for float32 matrices."""
        if order <= 0 or nrhs <= 0:
            raise ValueError(f"order and nrhs must be >= 1, got ({order}, {nrhs})")
        raw = self._mps.triangular_solve(order, nrhs, upper, transpose, unit, right, float(alpha))
        return MPSMatrixTriangularSolve(
            raw, order, nrhs, self._device, "MPSMatrixTriangularSolve", right=right)
