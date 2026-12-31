from __future__ import annotations
import ctypes
import numpy as np
from . import shader, utils
from .utils import StorageMode


class _BackedArray(np.ndarray):
    """ndarray subclass with a __dict__, so it can hold a _mtlpy_buf backref."""


_DLPACK_DEVICE = (8, 0)  # (DLDeviceType.kDLMetal, device 0) -- see csrc/dlpack.h


class Buffer:
    def __init__(self, _buf, dtype: np.dtype, shape: tuple[int, ...], device):
        self._buf    = _buf             # _mtlpy.Buffer
        self.dtype   = np.dtype(dtype)
        self.shape   = tuple(shape)
        self._device = device           # Python Device (needed for ops)
        self.storage = StorageMode(_buf.storage_mode)
        # Computed once here, not as a property recomputed on every access:
        # .shape is never mutated after construction (reshape() below always
        # returns a new Buffer instead), so there's no desync risk from
        # caching it
        self.size    = utils.shape_size(self.shape)  # element count

    def to_storage(self, storage: StorageMode) -> Buffer:
        """A new Buffer holding a copy of this Buffer's data in a different
        storage mode, via a GPU-side blit copy (Device.copy_buffer()) --
        unlike a CPU memcpy, this works no matter which storage mode(s) are
        involved (including Private, which has no CPU-visible memory at
        all). Returns self unchanged (no copy) if already in storage."""
        storage = StorageMode(storage)
        if storage == self.storage:
            return self
        nbytes = self.size * self.dtype.itemsize
        raw    = self._device._dev.create_buffer(nbytes, int(storage))
        dst    = Buffer(raw, self.dtype, self.shape, self._device)
        self._device.copy_buffer(self, dst, size_bytes=nbytes)
        return dst

    def fill(self, value: int = 0, *, offset: int = 0, size_bytes: int | None = None,
             wait: bool = True) -> None:
        """Fills a byte range of this Buffer on the GPU via
        MTLBlitCommandEncoder::fillBuffer (works for any storage mode including
        PRIVATE). value is a single byte in [0, 255] (default 0 for zeroing).
        Note: Apple Silicon supports 1-byte granularity; non-Apple macOS GPUs
        require offset and size_bytes to be multiples of 4 bytes."""
        self._device.fill_buffer(self, value, offset=offset, size_bytes=size_bytes, wait=wait)

    def write(self, data: np.ndarray, *, offset: int = 0) -> None:
        """Writes `data` into this Buffer starting at byte `offset`, handling
        all storage modes cleanly:
        - SHARED: copies directly into unified memory (CPU-side write, like
          `buf.contents[:] = ...`; prior async GPU errors are reported on the
          next GPU submission or `Device.synchronize()`).
        - MANAGED: copies into the CPU mirror and calls did_modify_range() so
          the GPU sees the updated bytes (CPU-side write).
        - PRIVATE: stages into a temporary Shared buffer and GPU-blits at
          `offset` (surfaces any prior async GPUError)."""
        off = utils.as_int(offset, "offset")
        if off < 0:
            raise ValueError(f"offset must be >= 0, got {off}")
        arr = np.ascontiguousarray(data, dtype=self.dtype)
        nbytes = arr.nbytes
        total = self.size * self.dtype.itemsize
        if off + nbytes > total:
            raise ValueError(
                f"write of {nbytes} bytes at offset {off} exceeds {total}-byte buffer"
            )
        if nbytes == 0:
            return
        if self.storage == StorageMode.SHARED:
            ctypes.memmove(self._buf.data_ptr + off, arr.ctypes.data, nbytes)
        elif self.storage == StorageMode.MANAGED:
            ctypes.memmove(self._buf.managed_data_ptr + off, arr.ctypes.data, nbytes)
            self._buf.did_modify_range(off, nbytes)
        else:
            staging = self._device.empty(nbytes, np.uint8)
            ctypes.memmove(staging._buf.data_ptr, arr.ctypes.data, nbytes)
            self._device.copy_buffer(staging, self, src_offset=0, dst_offset=off, size_bytes=nbytes)

    def synchronize(self, *, wait: bool = True) -> None:
        """Synchronizes GPU writes to CPU-visible memory for a MANAGED Buffer
        via MTLBlitCommandEncoder::synchronizeResource (no-op for SHARED/PRIVATE)."""
        self._device.synchronize_resource(self, wait=wait)

    def did_modify_range(self, offset: int = 0, size_bytes: int | None = None) -> None:
        """Notifies Metal that CPU wrote [offset, offset + size_bytes) in a
        MANAGED Buffer so discrete GPUs flush CPU writes before the next GPU use.
        Most Python callers should use Buffer.write() (which calls this
        automatically); this method is exposed for native-interop callers that
        write through mtl_ptr directly. No-op for SHARED; raises ValueError for
        PRIVATE or out-of-range bounds."""
        offset = utils.as_int(offset, "offset")
        total = self.size * self.dtype.itemsize
        if size_bytes is None:
            if offset < 0 or offset > total:
                raise ValueError(f"offset {offset} out of range for {total}-byte buffer")
            size_bytes = total - offset
        else:
            size_bytes = utils.as_int(size_bytes, "size_bytes")
        if offset < 0 or size_bytes < 0:
            raise ValueError(f"offset ({offset}) and size_bytes ({size_bytes}) must be >= 0")
        self._buf.did_modify_range(offset, size_bytes)

    @property
    def contents(self) -> np.ndarray:
        """CPU-visible flat view/snapshot of this Buffer's data.

        - SHARED: live, writable, zero-copy view over the actual GPU memory --
          writes here are immediately visible to the GPU.
        - MANAGED: synchronizes GPU writes in place via synchronizeResource()
          and copies out an independent read-only snapshot (no second Metal
          buffer allocation or GPU blit copy). Subsequent GPU writes will not
          mutate an earlier snapshot; use Buffer.write() to write CPU data.
        - PRIVATE: transparently materializes a read-only Shared snapshot via
          to_storage() (repeating an allocation, GPU blit, and wait on each
          access -- call to_storage(StorageMode.SHARED) once if you need to
          read it repeatedly).

        Assigning into a non-Shared array raises ValueError."""
        nbytes = self.size * self.dtype.itemsize
        if self.storage == StorageMode.SHARED:
            buf = self
            ptr = buf._buf.data_ptr
            ctypes_arr = (ctypes.c_byte * nbytes).from_address(ptr)
            # Keeps the Buffer alive. On ctypes_arr, not just arr: NumPy
            # collapses a view's .base past arr when the view is a plain
            # ndarray (np.asarray(arr), arr.view(np.ndarray)), so arr may be
            # freed while its memory is still in use. ctypes_arr can't be.
            ctypes_arr._mtlpy_buf = buf
            arr = np.ctypeslib.as_array(ctypes_arr).view(buf.dtype).view(_BackedArray)
            arr._mtlpy_buf = buf
            return arr
        if self.storage == StorageMode.MANAGED:
            self._device.synchronize_resource(self, wait=True)
            ptr = self._buf.managed_data_ptr
            ctypes_arr = (ctypes.c_byte * nbytes).from_address(ptr)
            # Copy out into an independent read-only snapshot so subsequent GPU
            # writes/syncs never mutate an earlier snapshot.
            arr = np.ctypeslib.as_array(ctypes_arr).view(self.dtype).copy()
            arr.flags.writeable = False
            return arr
        buf = self.to_storage(StorageMode.SHARED)
        ptr = buf._buf.data_ptr
        ctypes_arr = (ctypes.c_byte * nbytes).from_address(ptr)
        ctypes_arr._mtlpy_buf = buf
        arr = np.ctypeslib.as_array(ctypes_arr).view(buf.dtype).view(_BackedArray)
        arr._mtlpy_buf = buf
        arr.flags.writeable = False
        return arr

    def numpy(self) -> np.ndarray:
        """Contents reshaped to this Buffer's .shape -- unlike .contents
        (always flat, see the property above), this looks like the array
        you created the Buffer from. Zero-copy and writable for a Shared
        Buffer (reshaping a flat contiguous array is always a view, never a
        copy, so this is just as live as .contents); for Private/Managed
        this carries .contents' read-only-snapshot caveat instead."""
        return self.contents.reshape(self.shape)

    @property
    def mtl_ptr(self) -> int:
        """The id<MTLBuffer> handle itself, as a raw integer -- for handing
        this Buffer to code outside mtlpy that wants to do its own native
        Metal interop (see Texture.mtl_ptr's docstring for the general
        pattern and lifetime caveat this shares). For any DLPack-aware
        consumer (MLX, PyTorch, ...), just hand it this Buffer directly --
        e.g. mx.asarray(buf, copy=False) calls __dlpack__ automatically, and
        that path comes with automatic cross-library lifetime management
        (see _dlpack_capsule in bindings.cpp); this raw pointer does not."""
        return self._buf.mtl_ptr

    def __dlpack_device__(self) -> tuple[int, int]:
        return _DLPACK_DEVICE

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """Zero-copy DLPack export, backed directly by this Buffer's
        underlying id<MTLBuffer> (tagged kDLMetal) -- verified against MLX:
        mx.asarray(buf, copy=False) shares this Buffer's live memory rather
        than copying it. Only works for a Shared-storage Buffer (raises
        otherwise -- see StorageMode's docstring): Private storage has no
        CPU-visible memory to hand a DLPack consumer zero-copy, and Managed
        needs an explicit synchronize a generic DLPack consumer won't do.
        Call .to_storage(StorageMode.SHARED) first to get an exportable copy.

        stream is accepted but unused: every op that writes into a Buffer
        (Pipeline.run, elementwise ops, ...) defaults to wait=True and is
        already synchronized by the time it returns. A caller who used
        wait=False or CommandBuffer batching to leave GPU work in flight is
        responsible for waiting before handing the Buffer to another
        framework via DLPack, same as for any other read of .contents.
        """
        if self.storage != StorageMode.SHARED:
            raise BufferError(
                f"Buffer.__dlpack__ requires Shared storage for zero-copy export "
                f"(this Buffer is {self.storage.name}) -- call "
                f".to_storage(mtlpy.StorageMode.SHARED) first to get an exportable copy."
            )
        if copy:
            raise BufferError("Buffer.__dlpack__ does not support copy=True (already zero-copy)")
        if dl_device is not None and dl_device != _DLPACK_DEVICE:
            raise BufferError(f"Cannot export mtlpy Buffer to DLPack device {dl_device}")
        code, bits = utils.to_dlpack_dtype(self.dtype)
        return self._buf._dlpack_capsule(code, bits, list(self.shape))

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        """Lets np.array(buf) / np.asarray(buf) work directly on a Buffer."""
        arr = self.numpy()
        needs_cast = dtype is not None and np.dtype(dtype) != arr.dtype
        if needs_cast and copy is False:
            raise ValueError(
                f"Cannot convert Buffer's dtype ({arr.dtype}) to {np.dtype(dtype)} "
                "without copying, but copy=False was requested"
            )
        if needs_cast:
            return arr.astype(dtype)  # astype() always copies -- satisfies copy=True too
        return arr.copy() if copy else arr

    def reshape(self, *shape) -> Buffer:
        """A new Buffer over the same underlying Metal allocation (no copy,
        no reallocation) with a different logical .shape. Note that
        .contents on the result is still flat -- only .shape/.numpy() see
        the new shape, same as on the original Buffer."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        shape = tuple(int(s) for s in shape)
        new_size = utils.shape_size(shape)
        if new_size != self.size:
            raise ValueError(f"cannot reshape Buffer of size {self.size} into shape {shape}")
        return Buffer(self._buf, self.dtype, shape, self._device)

    def astype(self, dtype) -> Buffer:
        dst_dtype  = utils.to_numpy(dtype)
        if self.dtype.kind == "c" and dst_dtype.kind != "c":
            raise TypeError(
                f"cannot cast {self.dtype} to {dst_dtype}; use operators.real(), "
                "imag() or abs()")
        src_metal  = utils.to_metal_arith(self.dtype)
        dst_metal  = utils.to_metal_arith(dst_dtype)
        source     = shader.cast_kernel(src_metal, dst_metal)
        pipeline   = self._device.compile(source, "cast")
        out        = self._device.empty(self.shape, dst_dtype, storage=self.storage)
        pipeline.run([self, out], self.size)
        return out

    def __add__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._binary_op("add", shader.add_kernel, self, other)
        return self._device._scalar_op("add_scalar", shader.add_scalar_kernel, self, other)

    def __radd__(self, other) -> Buffer:
        return self.__add__(other)  # addition is commutative

    def __sub__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._binary_op("sub", shader.sub_kernel, self, other)
        return self._device._scalar_op("sub_scalar", shader.sub_scalar_kernel, self, other)

    def __rsub__(self, other) -> Buffer:
        # other - self; not commutative, so this needs its own kernel
        return self._device._scalar_op("rsub_scalar", shader.rsub_scalar_kernel, self, other)

    def __mul__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._binary_op("mul", shader.mul_kernel, self, other)
        return self._device._scalar_op("mul_scalar", shader.mul_scalar_kernel, self, other)

    def __rmul__(self, other) -> Buffer:
        return self.__mul__(other)  # multiplication is commutative

    def __truediv__(self, other) -> Buffer:
        """Elementwise `/`, using Metal's native `/` for self.dtype -- true
        (float) division for float dtypes, but C-style truncating division
        for integer dtypes (unlike NumPy's `/`, which always promotes
        integers to float64). Matches this library's existing philosophy of
        staying a thin, predictable wrapper around Metal rather than
        replicating NumPy's type-promotion rules."""
        if isinstance(other, Buffer):
            return self._device._binary_op("div", shader.div_kernel, self, other)
        return self._device._scalar_op("div_scalar", shader.div_scalar_kernel, self, other)

    def __rtruediv__(self, other) -> Buffer:
        # other / self; not commutative, so this needs its own kernel
        return self._device._scalar_op("rdiv_scalar", shader.rdiv_scalar_kernel, self, other)

    def __neg__(self) -> Buffer:
        return self._device._negate_op(self)

    def __abs__(self) -> Buffer:
        from . import operators
        return operators.abs(self)

    def __iadd__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._binary_op("add", shader.add_kernel, self, other, out=self)
        return self._device._scalar_op("add_scalar", shader.add_scalar_kernel, self, other, out=self)

    def __isub__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._binary_op("sub", shader.sub_kernel, self, other, out=self)
        return self._device._scalar_op("sub_scalar", shader.sub_scalar_kernel, self, other, out=self)

    def __imul__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._binary_op("mul", shader.mul_kernel, self, other, out=self)
        return self._device._scalar_op("mul_scalar", shader.mul_scalar_kernel, self, other, out=self)

    def __itruediv__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._binary_op("div", shader.div_kernel, self, other, out=self)
        return self._device._scalar_op("div_scalar", shader.div_scalar_kernel, self, other, out=self)

    # Comparisons return a bool Buffer, matching NumPy's ndarray convention
    # rather than Python's identity-comparison convention -- like ndarray,
    # this makes Buffer unhashable (Python clears __hash__ when __eq__ is
    # defined), which is the right tradeoff for an array-like type.
    def __eq__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._compare_op("eq", shader.eq_kernel, self, other)
        return self._device._compare_scalar_op("eq_scalar", shader.eq_scalar_kernel, self, other)

    def __ne__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._compare_op("ne", shader.ne_kernel, self, other)
        return self._device._compare_scalar_op("ne_scalar", shader.ne_scalar_kernel, self, other)

    def __lt__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._compare_op("lt", shader.lt_kernel, self, other)
        return self._device._compare_scalar_op("lt_scalar", shader.lt_scalar_kernel, self, other)

    def __le__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._compare_op("le", shader.le_kernel, self, other)
        return self._device._compare_scalar_op("le_scalar", shader.le_scalar_kernel, self, other)

    def __gt__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._compare_op("gt", shader.gt_kernel, self, other)
        return self._device._compare_scalar_op("gt_scalar", shader.gt_scalar_kernel, self, other)

    def __ge__(self, other) -> Buffer:
        if isinstance(other, Buffer):
            return self._device._compare_op("ge", shader.ge_kernel, self, other)
        return self._device._compare_scalar_op("ge_scalar", shader.ge_scalar_kernel, self, other)

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        storage = "" if self.storage == StorageMode.SHARED else f", storage={self.storage.name.lower()}"
        return f"Buffer(shape={self.shape}, dtype={self.dtype}{storage})"
