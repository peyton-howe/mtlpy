from collections import OrderedDict
import enum
import math
import operator
import threading
from typing import NamedTuple
import numpy as np


def as_int(val, name: str) -> int:
    """Coerces an int-like value via operator.index, rejecting booleans."""
    if isinstance(val, bool):
        raise TypeError(f"{name} must be an int, not bool")
    try:
        return operator.index(val)
    except TypeError:
        raise TypeError(f"{name} must be an int, got {type(val).__name__}") from None


class LRUCache:
    """Thread-safe mapping that evicts its least recently used entry."""

    def __init__(self, maxsize: int):
        self._maxsize = maxsize
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, build):
        """The value for key, calling build() to create it if missing. Two
        threads missing at once may both build; the last one is kept."""
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        value = build()
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self._maxsize:
                self._items.popitem(last=False)
        return value


# MTL::TextureUsage* raw values (Metal/MTLTexture.hpp) --
# shared by Device.empty_texture() and Heap.empty_texture().
TEXTURE_USAGE_SHADER_READ       = 1
TEXTURE_USAGE_SHADER_WRITE      = 1 << 1
TEXTURE_USAGE_PIXEL_FORMAT_VIEW = 1 << 4


class StorageMode(enum.IntEnum):
    """Metal buffer storage mode -- raw MTL::StorageMode values (metal-cpp's
    Metal/MTLResource.hpp), passed straight through to Device.create_buffer()
    with no translation needed.

    SHARED (the default): CPU and GPU see the same memory directly --
    Buffer.contents/.numpy()/.__dlpack__() all work with no extra copy.

    MANAGED: CPU and GPU each keep their own copy, synchronized via
    Device.synchronize_resource() / Buffer.synchronize() (GPU -> CPU) and
    Buffer.write() / Buffer.did_modify_range() (CPU -> GPU). On Apple
    silicon's unified memory, Metal's runtime treats MANAGED equivalently to
    SHARED. Reading a MANAGED Buffer via .contents/.numpy() synchronizes the
    GPU copy in place via synchronizeResource and returns an independent
    read-only snapshot without allocating a second Metal buffer.

    PRIVATE: GPU-only memory, invisible to the CPU -- lets Metal use its
    most aggressive internal layout. Buffer.contents/.numpy()/.__dlpack__()
    need a Shared copy first; see Buffer.to_storage().

    MTLStorageModeMemoryless isn't offered here: Metal restricts it to
    render-target textures, not buffers.
    """
    SHARED  = 0
    MANAGED = 1
    PRIVATE = 2


def shape_size(shape: tuple[int, ...]) -> int:
    """Flat element count for a shape tuple (empty tuple, i.e. a 0-d shape,
    is 1 element, matching NumPy's convention for scalars)."""
    return math.prod(int(d) for d in shape)  # not np.prod, which wraps at 2**63

# (metal_type_string, numpy_dtype)
_TABLE = [
    ("float",  np.float32),
    ("half",   np.float16),
    ("int",    np.int32),
    ("uint",   np.uint32),
    ("short",  np.int16),
    ("ushort", np.uint16),
    ("long",   np.int64),
    ("ulong",  np.uint64),
    ("bool",   np.bool_),
]

_NUMPY_TO_METAL = {np.dtype(np_t): metal for metal, np_t in _TABLE}
_METAL_TO_NUMPY = {metal: np.dtype(np_t) for metal, np_t in _TABLE}


def to_metal(dtype) -> str:
    dt = np.dtype(dtype)
    try:
        return _NUMPY_TO_METAL[dt]
    except KeyError:
        raise TypeError(f"No Metal equivalent for dtype: {dt}")


def to_metal_arith(dtype) -> str:
    """to_metal() plus complex64, for the kernels that support it. Separate so
    every other kernel keeps rejecting complex Buffers with a TypeError."""
    return "cfloat" if np.dtype(dtype) == np.complex64 else to_metal(dtype)


def to_numpy(hint) -> np.dtype:
    if isinstance(hint, str):
        try:
            return _METAL_TO_NUMPY[hint]
        except KeyError:
            raise TypeError(f"Unknown Metal type string: '{hint}'")
    dt = np.dtype(hint)
    if dt == np.float64:
        # Metal Shading Language has no double-precision type on any Apple
        # GPU, so there's no kernel we could ever compile for float64 --
        # downcast at the boundary instead of failing at shader-compile time.
        return np.dtype(np.float32)
    if dt == np.complex128:
        return np.dtype(np.complex64)
    return dt


# (name, MTL::PixelFormat raw value, channels, numpy dtype per channel,
#  normalized (Unorm/Snorm formats decode to float in [0,1] or [-1,1]),
#  MSL scalar type used to read/write a texel in a kernel).
# Values are from metal-cpp's Metal/MTLPixelFormat.hpp.
_PIXEL_FORMAT_TABLE = [
    # 8-bit R / RG / RGBA / BGRA
    ("r8Unorm",          10,  1, np.uint8,   True,  "float"),
    ("r8Unorm_srgb",     11,  1, np.uint8,   True,  "float"),
    ("r8Snorm",          12,  1, np.int8,    True,  "float"),
    ("r8Uint",           13,  1, np.uint8,   False, "uint"),
    ("r8Sint",           14,  1, np.int8,    False, "int"),
    ("rg8Unorm",         30,  2, np.uint8,   True,  "float"),
    ("rg8Unorm_srgb",    31,  2, np.uint8,   True,  "float"),
    ("rg8Snorm",         32,  2, np.int8,    True,  "float"),
    ("rg8Uint",          33,  2, np.uint8,   False, "uint"),
    ("rg8Sint",          34,  2, np.int8,    False, "int"),
    ("rgba8Unorm",       70,  4, np.uint8,   True,  "float"),
    ("rgba8Unorm_srgb",  71,  4, np.uint8,   True,  "float"),
    ("rgba8Snorm",       72,  4, np.int8,    True,  "float"),
    ("rgba8Uint",        73,  4, np.uint8,   False, "uint"),
    ("rgba8Sint",        74,  4, np.int8,    False, "int"),
    ("bgra8Unorm",       80,  4, np.uint8,   True,  "float"),
    ("bgra8Unorm_srgb",  81,  4, np.uint8,   True,  "float"),
    # 16-bit R / RG / RGBA
    ("r16Unorm",         20,  1, np.uint16,  True,  "float"),
    ("r16Snorm",         22,  1, np.int16,   True,  "float"),
    ("r16Uint",          23,  1, np.uint16,  False, "uint"),
    ("r16Sint",          24,  1, np.int16,   False, "int"),
    ("r16Float",         25,  1, np.float16, False, "half"),
    ("rg16Unorm",        60,  2, np.uint16,  True,  "float"),
    ("rg16Snorm",        62,  2, np.int16,   True,  "float"),
    ("rg16Uint",         63,  2, np.uint16,  False, "uint"),
    ("rg16Sint",         64,  2, np.int16,   False, "int"),
    ("rg16Float",        65,  2, np.float16, False, "half"),
    ("rgba16Unorm",     110,  4, np.uint16,  True,  "float"),
    ("rgba16Snorm",     112,  4, np.int16,   True,  "float"),
    ("rgba16Uint",      113,  4, np.uint16,  False, "uint"),
    ("rgba16Sint",      114,  4, np.int16,   False, "int"),
    ("rgba16Float",     115,  4, np.float16, False, "half"),
    # 32-bit R / RG / RGBA
    ("r32Uint",          53,  1, np.uint32,  False, "uint"),
    ("r32Sint",          54,  1, np.int32,   False, "int"),
    ("r32Float",         55,  1, np.float32, False, "float"),
    ("rg32Uint",        103,  2, np.uint32,  False, "uint"),
    ("rg32Sint",        104,  2, np.int32,   False, "int"),
    ("rg32Float",       105,  2, np.float32, False, "float"),
    ("rgba32Uint",      123,  4, np.uint32,  False, "uint"),
    ("rgba32Sint",      124,  4, np.int32,   False, "int"),
    ("rgba32Float",     125,  4, np.float32, False, "float"),
]


class PixelFormatInfo(NamedTuple):
    mtl_value: int
    channels: int
    dtype: np.dtype
    normalized: bool
    msl_scalar_type: str


_SRGB_LINEAR_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("r8Unorm", "r8Unorm_srgb"),
    ("r8Unorm_srgb", "r8Unorm"),
    ("rg8Unorm", "rg8Unorm_srgb"),
    ("rg8Unorm_srgb", "rg8Unorm"),
    ("rgba8Unorm", "rgba8Unorm_srgb"),
    ("rgba8Unorm_srgb", "rgba8Unorm"),
    ("bgra8Unorm", "bgra8Unorm_srgb"),
    ("bgra8Unorm_srgb", "bgra8Unorm"),
})


def is_srgb_linear_pair(fmt_a: str, fmt_b: str) -> bool:
    """True if fmt_a and fmt_b differ only by sRGB vs linear encoding.
    Apple's Metal docs specify that MTLTextureUsagePixelFormatView should NOT
    be set when a texture view only converts between linear and sRGB."""
    return (fmt_a, fmt_b) in _SRGB_LINEAR_PAIRS


def max_mipmap_levels(width: int, height: int = 1, depth: int = 1) -> int:
    """Maximum mipmap level count for a texture of dimensions (width, height, depth)."""
    w, h, d = as_int(width, "width"), as_int(height, "height"), as_int(depth, "depth")
    if w <= 0 or h <= 0 or d <= 0:
        raise ValueError(f"Texture dimensions must all be >= 1, got ({w}, {h}, {d})")
    return max(w, h, d).bit_length()


def resolve_mipmap_levels(dims: int, width: int, height: int, depth: int,
                          mipmapped: bool = False,
                          mipmap_levels: int | None = None) -> int:
    """Resolves mipmapped/mipmap_levels into a validated Metal mipmapLevelCount."""
    max_levels = 1 if dims == 1 else max_mipmap_levels(width, height, depth)
    if mipmap_levels is not None:
        levels = as_int(mipmap_levels, "mipmap_levels")
        if levels < 1 or levels > max_levels:
            raise ValueError(
                f"mipmap_levels must be in [1, {max_levels}] for a {dims}D texture of "
                f"size ({width}, {height}, {depth}), got {levels}"
            )
        return levels
    if mipmapped:
        if dims == 1:
            raise ValueError("1D textures cannot be mipmapped in Metal")
        return max_levels
    return 1


def mip_extent(extent: int, level: int) -> int:
    return max(1, extent >> level)


def spatial_to_mtl_origin(origin, dims: int, name: str = "origin") -> tuple[int, int, int]:
    """Converts a NumPy-order spatial origin ((x,), (y, x), or (z, y, x)) to
    Metal's (x, y, z) tuple, validating non-negative integer coordinates."""
    if not isinstance(origin, (tuple, list)) or len(origin) != dims:
        raise ValueError(f"{name} must be a {dims}-tuple/list matching texture dims, got {origin!r}")
    coords = tuple(as_int(c, name) for c in origin)
    if any(c < 0 for c in coords):
        raise ValueError(f"{name} coordinates must be >= 0, got {coords}")
    if dims == 1:
        return (coords[0], 0, 0)
    if dims == 2:
        return (coords[1], coords[0], 0)
    return (coords[2], coords[1], coords[0])


def spatial_to_mtl_size(size, dims: int, name: str = "size") -> tuple[int, int, int]:
    """Converts a NumPy-order spatial size ((w,), (h, w), or (d, h, w)) to
    Metal's (width, height, depth) tuple, validating positive integer extents."""
    if not isinstance(size, (tuple, list)) or len(size) != dims:
        raise ValueError(f"{name} must be a {dims}-tuple/list matching texture dims, got {size!r}")
    extents = tuple(as_int(e, name) for e in size)
    if any(e <= 0 for e in extents):
        raise ValueError(f"{name} extents must be >= 1, got {extents}")
    if dims == 1:
        return (extents[0], 1, 1)
    if dims == 2:
        return (extents[1], extents[0], 1)
    return (extents[2], extents[1], extents[0])


_PIXEL_FORMATS = {
    name: PixelFormatInfo(value, channels, np.dtype(dt), normalized, msl_t)
    for name, value, channels, dt, normalized, msl_t in _PIXEL_FORMAT_TABLE
}


def pixel_format_info(name: str) -> PixelFormatInfo:
    try:
        return _PIXEL_FORMATS[name]
    except KeyError:
        raise ValueError(
            f"Unknown pixel format: '{name}'. Supported: {sorted(_PIXEL_FORMATS)}"
        )


# MSL type name matching a dtype's storage width exactly -- unlike to_metal()
# above (which maps to a *register*-width type for elementwise Buffer ops,
# and has no uint8 entry at all, since there's no 8-bit MSL arithmetic type),
# this is for packing a buffer at a pixel format's actual per-texel storage
# width, which is narrower than the type MSL widens texture reads to (e.g.
# an 8-bit Uint texture reads as "uint" in a kernel, but stores as "uchar").
_STORAGE_TYPE = {
    np.dtype(np.uint8):   "uchar",
    np.dtype(np.int8):    "char",
    np.dtype(np.uint16):  "ushort",
    np.dtype(np.int16):   "short",
    np.dtype(np.uint32):  "uint",
    np.dtype(np.int32):   "int",
    np.dtype(np.float16): "half",
    np.dtype(np.float32): "float",
}


def msl_storage_type(dtype) -> str:
    dt = np.dtype(dtype)
    try:
        return _STORAGE_TYPE[dt]
    except KeyError:
        raise TypeError(f"No MSL storage type for dtype: {dt}")


# (numpy dtype, DLPack DLDataTypeCode, bits) -- codes from dlpack.h (see
# csrc/dlpack.h): 0=kDLInt, 1=kDLUInt, 2=kDLFloat, 5=kDLComplex, 6=kDLBool.
# Covers every dtype _TABLE above supports, plus complex64 (see mtlpy.fft) -- NOT necessarily every dtype a Buffer can
# hold, since Device.buffer()/empty() pass any numpy dtype through to_numpy()
# unvalidated (only float64 is special-cased). to_dlpack_dtype below raises a
# clear TypeError for anything outside this table rather than assuming it's
# unreachable.
_DLPACK_CODE = {
    np.dtype(np.float32): (2, 32),
    np.dtype(np.float16): (2, 16),
    np.dtype(np.int32):   (0, 32),
    np.dtype(np.uint32):  (1, 32),
    np.dtype(np.int16):   (0, 16),
    np.dtype(np.uint16):  (1, 16),
    np.dtype(np.int64):   (0, 64),
    np.dtype(np.uint64):  (1, 64),
    np.dtype(np.bool_):   (6, 8),
    np.dtype(np.complex64): (5, 64),
}


def to_dlpack_dtype(dtype) -> tuple[int, int]:
    dt = np.dtype(dtype)
    try:
        return _DLPACK_CODE[dt]
    except KeyError:
        raise TypeError(f"No DLPack equivalent for dtype: {dt}")
