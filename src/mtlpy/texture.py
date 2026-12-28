from __future__ import annotations
import numpy as np
from . import utils


class Texture:
    """A Metal texture (1D/2D/3D). Unlike Buffer, a Texture's CPU-visible
    memory layout isn't guaranteed to be a tightly packed array (Metal may
    pad/tile rows internally), so there's no Buffer.contents equivalent --
    .upload()/.download() are both hardware blits through an internal
    staging Buffer (see their own docstrings), not a live view over GPU
    memory, and not the CPU-side replaceRegion/getBytes this project used
    before measuring that a Heap-staged blit beats both. Works regardless
    of storage mode, including private=True."""

    def __init__(self, _tex, dims: int, pixel_format: str,
                 width: int, height: int, depth: int, device,
                 readable: bool = True, writable: bool = True,
                 mipmap_level_count: int = 1, pixel_format_view: bool = False,
                 *, _root_mtl_ptr: int | None = None, _base_mip_level: int = 0):
        self._tex         = _tex          # _mtlpy.Texture
        self.dims         = dims
        self.pixel_format = pixel_format
        self.width        = width
        self.height       = height
        self.depth        = depth
        info = utils.pixel_format_info(pixel_format)
        self.channels         = info.channels
        self.dtype            = info.dtype
        self.normalized       = info.normalized
        self.msl_scalar_type  = info.msl_scalar_type
        self.is_private       = _tex.is_private
        # What Device.empty_texture()'s readable/writable declared this
        # texture's MTLTextureUsage as -- checked by buffer_from_texture()
        # before generating a kernel that does texture.read(), since a
        # texture created with readable=False lacks MTLTextureUsageShaderRead
        # and Metal rejects the dispatch (previously an opaque GPU-side
        # validation failure instead of a clear Python exception).
        self.readable           = readable
        self.writable           = writable
        self.mipmap_level_count = mipmap_level_count
        self.pixel_format_view  = pixel_format_view
        self._device            = device
        # Root texture identity and base mip offset so overlap checks in
        # Device.copy_texture() catch aliasing through Texture.view() chains.
        self._root_mtl_ptr      = _tex.mtl_ptr if _root_mtl_ptr is None else _root_mtl_ptr
        self._base_mip_level    = _base_mip_level

    @property
    def mtl_ptr(self) -> int:
        """The id<MTLTexture> handle itself, as a raw integer -- for handing
        this Texture to code outside mtlpy (e.g. a hand-written PyObjC/Metal
        bridge embedding a CAMetalLayer in a Qt/GTK/etc. window) that wants
        to do its own native interop, without mtlpy needing to know anything
        about that consumer.

        Unlike Buffer.__dlpack__, there's no automatic lifetime management
        attached to this pointer -- it's valid only as long as this Texture
        object is kept alive Python-side (nothing retains the underlying
        id<MTLTexture> on your behalf). If the consumer needs to outlive
        this Texture, it must take its own retain (e.g. PyObjC's
        objc.objc_object(c_void_p=...) bridging does this automatically when
        it wraps the pointer; raw ctypes access does not).

        The texture also belongs to a specific MTLDevice -- see
        Device.mtl_ptr -- Metal forbids referencing it from any other
        device's command encoder."""
        return self._tex.mtl_ptr

    @property
    def shape(self) -> tuple[int, ...]:
        """Spatial dims (numpy image convention: (H, W) row-major, depth
        first for 3D) plus a trailing channel dim if channels > 1."""
        return self.mip_shape(0)

    def _mip_spatial_shape(self, level: int = 0) -> tuple[int, ...]:
        lvl = utils.as_int(level, "level")
        if lvl < 0 or lvl >= self.mipmap_level_count:
            raise ValueError(
                f"Mipmap level {lvl} out of range for texture with "
                f"{self.mipmap_level_count} level(s)"
            )
        w = utils.mip_extent(self.width, lvl)
        if self.dims == 1:
            return (w,)
        h = utils.mip_extent(self.height, lvl)
        if self.dims == 2:
            return (h, w)
        d = utils.mip_extent(self.depth, lvl)
        return (d, h, w)

    def mip_shape(self, level: int) -> tuple[int, ...]:
        """Shape of mipmap level `level` (spatial dims plus trailing channel
        dim if channels > 1)."""
        spatial = self._mip_spatial_shape(level)
        return spatial + (self.channels,) if self.channels > 1 else spatial

    def _bytes_per_row_and_image(self, mtl_size: tuple[int, int, int] | None = None) -> tuple[int, int]:
        # Metal's replaceRegion/getBytes/blit require both to be 0 for a 1D
        # texture (there's no row/slice stride concept for it); bytes_per_image
        # is otherwise only meaningful for a 3D texture.
        if self.dims == 1:
            return 0, 0
        w = self.width if mtl_size is None else mtl_size[0]
        h = self.height if mtl_size is None else mtl_size[1]
        bytes_per_row   = w * self.channels * self.dtype.itemsize
        bytes_per_image = h * bytes_per_row if self.dims == 3 else 0
        return bytes_per_row, bytes_per_image

    def _check_data_shape(self, data: np.ndarray, level: int = 0) -> None:
        expected = self.mip_shape(level)
        if data.shape != expected:
            raise ValueError(
                f"Data shape {data.shape} does not match texture mip level {level} shape {expected}"
            )

    def _check_same_device(self, other: "Buffer | Texture", kind: str) -> None:
        # Metal forbids referencing resources from different MTLDevices in
        # one command buffer -- same invariant Device._binary_op/_compare_op
        # enforce for Buffer-Buffer ops (device.py), extended here to the
        # new Texture<->Buffer/Texture<->Texture GPU-side paths. Without
        # this, a mismatched device crashes inside Metal's validation layer
        # instead of raising a catchable Python exception.
        if other._device is not self._device:
            raise ValueError(
                f"{kind} belongs to a different Device instance -- Metal does not "
                f"allow referencing resources from different MTLDevice objects in "
                f"the same command buffer"
            )

    def view(self, pixel_format: str | None = None, *,
             levels: int | tuple[int, int] | range | None = None) -> "Texture":
        """Returns a zero-copy Texture view aliasing this texture's underlying
        storage, optionally reinterpreting its pixel_format and/or slicing a
        sub-range of mipmap levels (MTLTexture::newTextureView).

        Changing pixel_format requires a target format with the same
        bytes-per-texel (e.g. 'r32Float' <-> 'r32Uint'). Conversions other than
        linear <-> sRGB pairs (e.g. 'rgba8Unorm' <-> 'rgba8Unorm_srgb') also
        require this texture to have been created with pixel_format_view=True
        (MTLTextureUsagePixelFormatView); per Apple's Metal docs, linear <->
        sRGB views work without setting that flag so texture compression stays
        enabled.

        levels selects which mipmap levels the view exposes:
        - None (default): all levels of self
        - int k: single mip level k (view has mipmap_level_count == 1)
        - (start, count): `count` levels starting at `start`
        - range(start, stop): contiguous range with step == 1"""
        target_fmt = self.pixel_format if pixel_format is None else pixel_format
        new_info = utils.pixel_format_info(target_fmt)
        if target_fmt != self.pixel_format:
            if not self.pixel_format_view and not utils.is_srgb_linear_pair(self.pixel_format, target_fmt):
                raise ValueError(
                    f"Cannot reinterpret pixel format from {self.pixel_format!r} to "
                    f"{target_fmt!r} without pixel_format_view=True (pass "
                    f"pixel_format_view=True to empty_texture()/texture())"
                )
            old_bpp = self.channels * self.dtype.itemsize
            new_bpp = new_info.channels * new_info.dtype.itemsize
            if new_bpp != old_bpp:
                raise ValueError(
                    f"Incompatible pixel format view: {self.pixel_format!r} ({old_bpp} B/texel) "
                    f"cannot be viewed as {target_fmt!r} ({new_bpp} B/texel)"
                )

        if levels is None:
            start, count = 0, self.mipmap_level_count
        elif isinstance(levels, range):
            if levels.step != 1:
                raise ValueError(f"levels range must have step == 1, got step={levels.step}")
            start, count = levels.start, len(levels)
        elif isinstance(levels, (tuple, list)):
            if len(levels) != 2:
                raise ValueError(f"levels tuple must be (start, count), got {levels!r}")
            start = utils.as_int(levels[0], "levels[0]")
            count = utils.as_int(levels[1], "levels[1]")
        else:
            start = utils.as_int(levels, "levels")
            count = 1

        if start < 0 or count < 1 or start >= self.mipmap_level_count or start + count > self.mipmap_level_count:
            raise ValueError(
                f"Invalid mipmap level range (start={start}, count={count}) for texture with "
                f"{self.mipmap_level_count} level(s)"
            )

        raw = self._tex.new_view(new_info.mtl_value, start, count)
        mip_w = utils.mip_extent(self.width, start)
        mip_h = utils.mip_extent(self.height, start) if self.dims >= 2 else 1
        mip_d = utils.mip_extent(self.depth, start) if self.dims >= 3 else 1
        return Texture(
            raw, self.dims, target_fmt, mip_w, mip_h, mip_d, self._device,
            readable=self.readable, writable=self.writable,
            mipmap_level_count=count, pixel_format_view=self.pixel_format_view,
            _root_mtl_ptr=self._root_mtl_ptr,
            _base_mip_level=self._base_mip_level + start,
        )

    def generate_mipmaps(self, *, wait: bool = True) -> None:
        """Generates all mipmap levels > 0 from level 0 on the GPU via
        MTLBlitCommandEncoder::generateMipmaps. Requires mipmap_level_count > 1
        and a filterable pixel format (float/half/Unorm/Snorm/sRGB, not Uint/Sint)."""
        self._device.generate_mipmaps(self, wait=wait)

    def upload(self, data: np.ndarray, *, level: int = 0) -> None:
        """Writes data into an internal Shared staging Buffer (sub-allocated
        from Device._staging_buffer()'s lazily-grown Heap -- see its docstring
        for why Heap-staged blits beat CPU replaceRegion ~1.9-3.4x at 1080p/4K),
        then blits it into mipmap `level` (default 0) of this texture via
        upload_from_buffer(). The staging Buffer is unreferenced before this
        returns (wait=True internally), keeping the staging Heap bounded to a
        single upload. Works regardless of storage mode, including private=True."""
        self._check_data_shape(data, level=level)
        arr = np.ascontiguousarray(data, dtype=self.dtype)
        buf = self._device._staging_buffer(arr.size, self.dtype)
        buf.contents[:] = arr.reshape(-1)
        self.upload_from_buffer(buf, level=level)

    def upload_from_buffer(self, buf: "Buffer", offset: int = 0, wait: bool = True, *,
                           level: int = 0,
                           origin: tuple[int, ...] | None = None,
                           size: tuple[int, ...] | None = None) -> None:
        """Hardware-blit upload: copies tightly packed texel data from buf
        (starting at byte `offset`) into this texture (or a sub-region
        specified by NumPy-order `origin`/`size` at mipmap `level`) via
        MTLBlitCommandEncoder. Thin wrapper around Device.blit_upload_texture()."""
        self._device.blit_upload_texture(
            buf, self, offset=offset, wait=wait,
            level=level, origin=origin, size=size,
        )

    def optimize_for_gpu_access(self, wait: bool = True) -> None:
        """Encodes MTLBlitCommandEncoder.optimizeContentsForGPUAccess --
        lets Metal repack this texture's contents into its preferred
        GPU-side layout after the fact. Only meaningful for a Shared-storage
        texture (self.is_private == False): a Private-storage texture
        already gets this automatically at creation per Apple's docs, so
        calling this on one is a redundant no-op. Contents must already be
        populated (upload()/upload_from_buffer()) before calling this.

        Error reporting: raises GPUError before submitting if a prior
        wait=False operation on the Device's default queue failed. With
        wait=False, any GPU error from this blit is recorded and raised on the
        next operation or Device.synchronize()."""
        self._device._dev.optimize_texture_for_gpu_access(self._tex, wait)

    def copy_to(self, dst: "Texture", wait: bool = True, *,
                src_origin: tuple[int, ...] | None = None,
                dst_origin: tuple[int, ...] | None = None,
                size: tuple[int, ...] | None = None,
                src_level: int | None = None,
                dst_level: int | None = None) -> None:
        """Hardware-blit texture-to-texture copy (MTLBlitCommandEncoder::
        copyFromTexture) -- moves raw bytes on the GPU with no shader/format
        conversion. Works for any pixel format and any Shared/Private combination.

        With no region/level arguments, copies the entire texture and requires
        dst.shape == self.shape: if both textures share the same
        mipmap_level_count, all mipmap levels are copied; if mipmap_level_count
        differs, only base level 0 is copied. With any of src_origin/dst_origin/
        size/src_level/dst_level, copies the specified NumPy-order spatial
        region from src_level to dst_level (src and dst may have different
        overall shapes as long as the region fits in both)."""
        self._device.copy_texture(
            self, dst,
            src_origin=src_origin, dst_origin=dst_origin, size=size,
            src_level=src_level, dst_level=dst_level,
            wait=wait,
        )

    def download_to_buffer(self, buf: "Buffer", offset: int = 0, wait: bool = True, *,
                           level: int = 0,
                           origin: tuple[int, ...] | None = None,
                           size: tuple[int, ...] | None = None) -> None:
        """Hardware-blit download: copies pixel data from this texture (or a
        sub-region specified by NumPy-order `origin`/`size` at mipmap `level`)
        into buf starting at byte `offset` via MTLBlitCommandEncoder. Thin
        wrapper around Device.blit_download_texture()."""
        self._device.blit_download_texture(
            self, buf, offset=offset, wait=wait,
            level=level, origin=origin, size=size,
        )

    def download(self, *, level: int = 0) -> np.ndarray:
        """Hardware blit of mipmap `level` (default 0) into an internal Shared
        staging Buffer (sub-allocated from Device._staging_buffer()'s Heap --
        measured ~1.2-1.5x faster than CPU getBytes() net of the copy-out),
        then copies out into an independent NumPy array so the staging Buffer
        is freed immediately and the staging Heap stays bounded. Works
        regardless of storage mode, including private=True."""
        shape = self.mip_shape(level)
        n = utils.shape_size(shape)
        buf = self._device._staging_buffer(n, self.dtype)
        self.download_to_buffer(buf, level=level)
        return buf.numpy().reshape(shape).copy()

    def numpy(self) -> np.ndarray:
        """Alias for .download() -- see the class docstring for why this
        (unlike Buffer.numpy()) is always a real copy, not a view."""
        return self.download()

    def to_buffer(self) -> "Buffer":
        """GPU-side readback into a tightly packed Buffer (see
        Device.buffer_from_texture()), instead of the CPU-side getBytes()
        copy .download()/.numpy() use -- the result's .contents/.numpy()
        are genuinely zero-copy, same as any other Buffer. Requires
        self.readable (raises otherwise -- a texture created with
        readable=False lacks the MTLTextureUsageShaderRead the copy kernel
        needs)."""
        return self._device.buffer_from_texture(self)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        # Unlike Buffer, .numpy() always makes a real copy (see class
        # docstring) -- there's no way to satisfy a no-copy request at all.
        if copy is False:
            raise ValueError(
                "Texture data isn't directly addressable from the CPU (see "
                "the class docstring), so copy=False can never be satisfied"
            )
        arr = self.numpy()
        return arr if dtype is None or np.dtype(dtype) == arr.dtype else arr.astype(dtype)

    def __repr__(self) -> str:
        private = ", private" if self.is_private else ""
        levels = f", levels={self.mipmap_level_count}" if self.mipmap_level_count > 1 else ""
        return (f"Texture(shape={self.shape}, pixel_format={self.pixel_format!r}, "
                f"dtype={self.dtype}{levels}{private})")


class Sampler:
    """A Metal sampler state for texture sampling kernels (access::sample
    in MSL) -- see Device.sampler() and shader.texture_type()."""

    def __init__(self, _sampler, linear: bool, repeat: bool, device):
        self._sampler = _sampler   # _mtlpy.Sampler
        self.linear   = linear
        self.repeat   = repeat
        self._device  = device

    def __repr__(self) -> str:
        return f"Sampler(linear={self.linear}, repeat={self.repeat})"
