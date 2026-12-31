# mtlpy

Python bindings for GPU compute on Apple Metal, built on [nanobind](https://github.com/wjakob/nanobind)
and Apple's [metal-cpp](https://developer.apple.com/metal/cpp/). Write a Metal
compute kernel as a string, dispatch it over NumPy arrays, get the result back
as a NumPy array — no separate build step, no manual buffer plumbing.

```python
import numpy as np
import mtlpy

device = mtlpy.Device()
a = device.buffer(np.array([1.0, 2.0, 3.0], dtype=np.float32))
b = device.buffer(np.array([10.0, 20.0, 30.0], dtype=np.float32))

print((a + b).contents)  # [11. 22. 33.]
```

## Why this exists

mtlpy is a from-scratch rewrite of the`metalgpu`
project. Rather than build on top of that codebase's ctypes-based bindings
and global singleton state, mtlpy starts over with a few deliberate
improvements:

- **nanobind instead of ctypes** — real type safety across the Python/C++
  boundary, and Metal errors propagate as Python exceptions instead of
  silent failures.
- **No global singleton state** — each `Device` owns its own command queue
  and pipeline cache; nothing is saved/restored behind your back.
- **Pipeline compile caching** — a compute pipeline is compiled once per
  (shader source, function name) and reused, both within a process and
  (via an on-disk Metal binary archive) across process launches.
- **Async dispatch** — `Pipeline.run(..., wait=False)` lets you batch work
  without stalling on every call.

## Status

Alpha, but built, tested, and benchmarked on real Apple Silicon hardware —
see [Building from source](#building-from-source) and the test suite for
current coverage.

## Architecture

```
metal-cpp/          Apple's C++ Metal headers (git submodule)
csrc/                C++ extension (nanobind + metal-cpp)
  device.{h,cpp}       MTL::Device + MTL::CommandQueue owner
  buffer.{h,cpp}       MTL::Buffer wrapper (shared-storage, CPU/GPU unified memory)
  texture.{h,cpp}      MTL::Texture wrapper (1D/2D/3D)
  sampler.{h,cpp}      MTL::SamplerState wrapper
  pipeline.{h,cpp}     Dispatches a compiled MTL::ComputePipelineState
  command_buffer.{h,cpp}  Batches multiple Pipeline::run() dispatches into
                          one MTL::CommandBuffer submission
  pipeline_cache.{h,cpp}  Compiles-once cache, keyed on (source, function name),
                          backed by an on-disk MTL::BinaryArchive
  queue.{h,cpp}        A secondary MTL::CommandQueue (Device.queue())
  event.{h,cpp}        MTL::Event/MTL::SharedEvent wrappers (Device.event()/.shared_event())
  fence.{h,cpp}        MTL::Fence wrapper (Device.fence())
  binary_archive.{h,cpp}  User-managed MTL::BinaryArchive (Device.binary_archive())
  capture.{h,cpp}      MTL::CaptureScope wrapper (Device.capture_scope())
  metal_impl.mm        Single Obj-C++ translation unit providing the
                        NS::/CA::/MTL:: private implementations
  bindings.cpp         nanobind module definition (`_mtlpy`)
src/mtlpy/          Python package (src layout, for PyPI)
  device.py            Device: buffer/empty/texture/sampler/compile, list_devices(), wraps _mtlpy.Device
  buffer.py             Buffer: NumPy-backed contents, arithmetic/comparison/in-place operators
  texture.py             Texture, Sampler: wrap _mtlpy.Texture/_mtlpy.Sampler
  pipeline.py           Pipeline, CommandBuffer: thin wrappers over _mtlpy.Pipeline/CommandBuffer
  sync.py               Queue, Event, SharedEvent, SharedEventHandle, Fence: advanced synchronization
  binary_archive.py     BinaryArchive: explicit user-managed pipeline archive
  capture.py             Capture, CaptureScope: GPU frame capture
  operators.py          add/sub/mul/div, sqrt/cos/sin/tan/exp/log, clip, where, axis-aware reductions & argmax/argmin
  fft.py                fft/rfft/irfft and their 2-D/N-D variants
  shader.py             Generates Metal Shading Language source per dtype/texture type
  utils.py              NumPy dtype <-> Metal type/pixel format mapping
tests/               pytest suite
benchmarks/          Standalone performance baseline scripts
examples/            Runnable usage examples
```

Each `Device` in Python owns exactly one `MTL::Device`, one default
`MTL::CommandQueue`, and one `PipelineCache` -- `Device.queue()` creates
additional `MTL::CommandQueue`s on demand for concurrent, independently
scheduled work (see [Advanced synchronization](#advanced-synchronization)).
Buffers default to `MTL::ResourceStorageModeShared`
(`Device.buffer()`/`.empty()`'s `storage=` parameter, `mtlpy.StorageMode`,
picks `MANAGED`/`PRIVATE` instead), so on Apple Silicon's unified memory
there's no copy between CPU and GPU views of the same allocation —
`Buffer.contents` is a NumPy array backed directly by GPU-visible memory
(accessing `.contents` is a true zero-copy, writable view; writing new data
into it via `buf.contents[:] = arr` is still a real memcpy from `arr`'s own
memory, same as it would be for any destination). This zero-copy, writable
view only holds for the default `SHARED` storage — for `MANAGED` buffers,
`.contents` synchronizes GPU writes in place via `synchronizeResource` and
returns an independent **read-only snapshot** (no second Metal buffer allocation
or GPU blit copy), and for `PRIVATE` buffers (which have no CPU-visible memory),
`.contents` transparently materializes a **read-only snapshot** copy via
`to_storage()` (writing into either raises `ValueError` rather than silently
doing nothing). Use `Buffer.write()` to write CPU data into any storage mode
(automatically calling `didModifyRange` on `MANAGED`), `Buffer.synchronize()` /
`Device.synchronize_resource()` / `Buffer.did_modify_range()` for explicit
`MANAGED` synchronization, and `Buffer.to_storage()` to convert between storage
modes.

## Features

- **Elementwise operators**: `+`, `-`, `*`, `/`, unary `-`, and in-place
  `+=`/`-=`/`*=`/`/=` (which dispatch in-place, into the same `Buffer`, with
  no extra output allocation) on `Buffer` — supporting NumPy-style broadcasting
  across `Buffer` shapes as well as scalars on either side (`buf + 5.0`,
  `5.0 - buf`). Plus functional `operators.add`/`sub`/`mul`/`div`,
  `sqrt`/`cos`/`sin`/`tan`/`exp`/`log`, `clip`, and `where` (all accepting an
  optional `out=` `Buffer` to avoid allocating the output buffer in hot loops),
  and `Buffer.astype` for dtype conversion.
- **Complex numbers**: `complex64` `Buffer`s support `+`, `-`, `*`, `/`, unary
  `-`, `==` and `!=`, with each other, with `float32` `Buffer`s and with
  scalars, plus `abs()` and `operators.conj`/`real`/`imag`. Other operators
  and reductions raise `TypeError` on them.
- **Comparisons**: `==`, `!=`, `<`, `<=`, `>`, `>=` (broadcast-aware across
  `Buffer`s or against a scalar) return a `bool` `Buffer`, matching NumPy's
  `ndarray` convention — which also makes `Buffer` unhashable, same tradeoff
  NumPy makes.
- **Reductions**: `operators.sum`/`max`/`min`/`mean`/`argmax`/`argmin` —
  threadgroup-parallel GPU reductions supporting `axis=`, `keepdims=`, and
  optional `out=` buffers (returning a Python scalar when
  `axis=None, keepdims=False, out=None`, or a `Buffer` otherwise).
- **Custom kernels**: compile and dispatch arbitrary Metal Shading Language
  source directly (see [Custom kernels](#custom-kernels) below).
  `Pipeline.run` validates the buffer/texture/sampler counts against the
  kernel's own argument reflection, so passing too few of any of them raises
  a clear Python exception instead of leaving a Metal argument unbound
  (undefined behavior).
- **Textures**: 1D/2D/3D `Texture`s (`device.texture(array, pixel_format)` /
  `device.empty_texture(shape, pixel_format)`) and `Sampler`s for kernels
  written against `texture2d<...>`/etc. rather than raw buffers -- see
  [Textures](#textures) below.
- **Shapes**: `Buffer.shape` tracks the logical shape a buffer was created
  or `reshape()`d with (elementwise ops preserve it); `Buffer.numpy()` /
  `np.asarray(buf)` return contents in that shape. `Buffer.contents` itself
  stays flat regardless — see [Shapes and NumPy interop](#shapes-and-numpy-interop).
- **Zero-copy interop with other GPU libraries**: every `Buffer` implements
  the DLPack protocol, tagged Metal-backed rather than CPU — `mx.asarray(buf,
  copy=False)` (MLX, or any other DLPack-aware library) shares the same
  `id<MTLBuffer>` with no copy. Raw `mtl_ptr` handles are also available for
  non-DLPack native interop — see [Zero-copy interop with other GPU
  libraries](#zero-copy-interop-with-other-gpu-libraries).
- **Dtype support**: `float32`, `float16`, `int32`, `uint32`,
  `int16`, `uint16`, `int64`, `uint64`, `bool` — mapped to their Metal
  equivalents (`float`, `half`, `int`, `uint`, `short`, `ushort`,
  `long`, `ulong`, `bool`) in `src/mtlpy/utils.py`. `float64` has no Metal
  equivalent (no Apple GPU supports double precision), so it's silently
  downcast to `float32` at buffer creation. Note that `Buffer / Buffer` uses
  Metal's native `/` for the shared dtype (truncating for integers), not
  NumPy's always-promote-to-float64 semantics.
- **Pipeline caching**: identical (source, function name) pairs are compiled
  once per process and reused; a binary archive on disk
  (`~/Library/Caches/mtlpy/pipelines.metallib` by default -- `Device(cache_path=...)`
  overrides or disables this) carries compiled pipelines across process
  launches too. `Device.flush_cache()` (or using `Device` as a context
  manager: `with mtlpy.Device() as d:`) serializes it on demand, rather than
  only when the `Device` is garbage collected. `Device.binary_archive()` +
  `Device.compile(..., archive=...)` additionally give you an explicit,
  user-managed `MTL::BinaryArchive` on top of that implicit cache -- see
  [Binary archives](#binary-archives) below.
- **Async dispatch**: `wait=False` commits work without blocking; Metal
  retires command buffers on a queue in commit order, so a later `wait=True`
  dispatch (or `device.synchronize()`) is enough to synchronize (see
  `examples/async_dispatch.py`). GPU execution errors from `wait=False`
  submissions are captured per queue and raised as `mtlpy.GPUError` (a
  `RuntimeError` subclass) on the next submission, `wait=True` call, or
  `synchronize()` on that queue. `Pipeline.run` and `synchronize()` release
  the GIL for the whole call, so other Python threads keep running during the
  GPU wait instead of being blocked for its full duration.
- **Batched dispatches**: `Device.command_buffer()` batches multiple
  `Pipeline.run()` calls into one `MTLCommandBuffer` submission instead of
  one per dispatch -- see [Batching dispatches](#batching-dispatches) below.
- **Advanced synchronization**: `Device.queue()` for a second (or third, ...)
  independently-scheduled `MTL::CommandQueue`; `Device.event()`/`.shared_event()`
  to order `CommandBuffer`s against each other -- including across queues,
  and (via `SharedEvent.export_handle()`) across processes; `Device.fence()`
  for same-queue producer/consumer ordering between `Pipeline.run()`
  dispatches -- see [Advanced synchronization](#advanced-synchronization)
  below.
- **MetalPerformanceShaders (`Device.mps`)**: Apple's tuned GPU image filters
  (blurs, edge detection, morphology, thresholds, convolutions, scaling,
  integral images, distance transforms, statistics, row/column reductions,
  histograms & equalization, guided filtering) and `MPSMatrix` linear algebra /
  RNG (`matmul`, `matvec`, `lu_solve`, `cholesky_solve`, `triangular_solve`,
  `top_k`, `random`) -- see
  [MetalPerformanceShaders (`Device.mps`)](#metalperformanceshaders-devicemps)
  below.
- **FFTs (`mtlpy.fft`)**: `numpy.fft`-style complex and real transforms on
  `Buffer`s, over any axes and not just power-of-two lengths -- see [FFT (`mtlpy.fft`)](#fft-mtlpyfft)
  below.
- **Multi-GPU support**: `mtlpy.list_devices()` lists every Metal-capable GPU
  on the machine; `mtlpy.Device(index=...)` selects one (the default targets
  the system default GPU).
- **GPU frame capture**: `Device.start_capture()`/`.stop_capture()` and
  `Device.capture_scope()` drive Metal's programmatic GPU capture
  (`MTLCaptureManager`/`MTLCaptureScope`) from Python -- capture straight to
  a `.gputrace` file openable in Xcode, no attached debugger required -- see
  [GPU frame capture](#gpu-frame-capture) below.
- **Errors as exceptions**: shader compile failures, missing kernel
  functions, mismatched buffer counts, and mismatched-`Device` operands raise
  Python exceptions with a clear message; GPU execution failures (including
  ones from `wait=False` work) raise `mtlpy.GPUError` (subclassing
  `RuntimeError`) instead of failing silently or invoking undefined behavior.

## Building from source

Requires macOS with Metal support, Xcode (for the Metal/Objective-C++
toolchain), CMake, and Python 3.9+.

```bash
git clone --recursive git@github.com:peyton-howe/mtlpy.git
cd mtlpy
pip install -e ".[dev]"
```

If you already cloned without `--recursive`:

```bash
git submodule update --init
```

## Quick start

```python
import numpy as np
import mtlpy

device = mtlpy.Device()

a = device.buffer(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
b = device.buffer(np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32))

c = a + b
print(c.contents)          # numpy.ndarray([11. 22. 33. 44.])

d = mtlpy.operators.sqrt(a)
print(d.contents)

e = a.astype(np.int32)
print(e.dtype, e.contents)
```

## Custom kernels

`Device.compile(source, function_name)` compiles arbitrary Metal Shading
Language and returns a `Pipeline` you can dispatch directly:

```python
source = """
#include <metal_stdlib>
using namespace metal;
kernel void square(
    device const float *a [[buffer(0)]],
    device       float *b [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    b[id] = a[id] * a[id];
}
"""
pipeline = device.compile(source, "square")

a = device.buffer(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
b = device.empty(4, np.float32)
pipeline.run([a, b], grid=4)

print(b.contents)  # [1. 4. 9. 16.]
```

`grid` may be an int (1D dispatch) or a 3-tuple/list for 2D/3D dispatch.
Threadgroup sizing is computed automatically from the pipeline's
`thread_execution_width` and `max_threads_per_threadgroup`, or overridden via
`threadgroup=`.

### Function constants and threadgroup memory

Specialize shaders at compile time with `MTLFunctionConstantValues` via
`constants=` (by name or `[[function_constant(index)]]`), and bind dynamic
`[[threadgroup(n)]]` shared-memory scratch tiles via `threadgroup_memory=`:

```python
source = """
#include <metal_stdlib>
using namespace metal;
constant bool  SCALE_OUT [[function_constant(0)]];
constant float FACTOR    [[function_constant(1)]];

kernel void reverse_tile(
    device const float* src       [[buffer(0)]],
    device       float* dst       [[buffer(1)]],
    threadgroup  float* tile      [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    tile[lid] = src[gid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = tile[tg_size - 1 - lid];
    dst[gid] = SCALE_OUT ? v * FACTOR : v;
}
"""
pipe = device.compile(source, "reverse_tile", constants={"SCALE_OUT": True, "FACTOR": 2.0})
a = device.buffer(np.arange(128, dtype=np.float32))
b = device.empty(128, np.float32)
pipe.run([a, b], grid=128, threadgroup=32, threadgroup_memory=32 * 4)
```

- Plain Python `bool`/`int`/`float` (or 2–4 element tuples/lists) are matched
  and range-checked against the shader's declared Metal type; NumPy scalars and
  1D arrays (`bool`, `int8`–`uint64`, `float16`, `float32`, length 1–4) bind
  with their exact `MTL::DataType`. Distinct constant bindings are cached
  separately in `PipelineCache` and work with `BinaryArchive`.
- `threadgroup_memory` accepts an `int` (slot `0`), a `list`/`tuple` (slots
  `0..k-1`), or a `{index: bytes}` `dict` (sparse slots). Lengths must be
  positive multiples of 16 bytes; inspect limits via
  `device.max_threadgroup_memory_length` and
  `pipeline.static_threadgroup_memory_length`.

## Shapes and NumPy interop

`Buffer.contents` is deliberately always flat (see
[Custom kernels](#custom-kernels) and the note above on unified memory) — but
every `Buffer` also tracks a logical `.shape`, set when you create it from an
ndarray or via `device.empty(shape, dtype)`, and preserved by the elementwise
operators:

```python
img = np.arange(24, dtype=np.float32).reshape(4, 6)
buf = device.buffer(img)

buf.shape          # (4, 6)
buf.contents.shape # (24,)  -- always flat
buf.numpy().shape   # (4, 6) -- contents reshaped to buf.shape, still zero-copy

np.asarray(buf)     # same as buf.numpy() -- Buffer implements __array__
np.array(buf, dtype=np.float64)  # dtype conversion via the same protocol

grid = buf.reshape(2, 12)  # new Buffer, same underlying Metal allocation
```

`.numpy()` and `__array__` are both zero-copy views, same as `.contents` —
reshaping a flat contiguous array is always a view in NumPy, never a copy, so
none of this allocates or duplicates GPU memory. `.reshape()` similarly
shares the same `MTL::Buffer` rather than reallocating.

Elementwise operators (`+`, `-`, `*`, `/`, comparisons, `operators.add`–`div`,
`clip`, `where`) support NumPy-style broadcasting across `Buffer.shape` (for
example, `(4, 6) + (6,)`, `(4, 1) * (1, 6)`, or `(N, 1) + (N,)` -> `(N, N)`).
When two buffers have equal `.size` with non-broadcastable shapes (such as
`(4, 6)` and `(24,)`), binary ops fall back to flat elementwise execution
taking the first operand's shape. Pass `out=` to `operators.*` functions to
reuse an existing output `Buffer` in hot loops without reallocating the output.

## Zero-copy interop with other GPU libraries

Every `Buffer` implements the [DLPack](https://github.com/dmlc/dlpack)
protocol (`__dlpack__`/`__dlpack_device__`), tagged as Metal-backed
(`kDLMetal`) rather than plain CPU memory. Any DLPack-aware library gets a
genuine zero-copy view over the same `id<MTLBuffer>` — no allocation, no
`memcpy` — just by taking the `Buffer` directly. This requires the default
`SHARED` storage mode (see `mtlpy.StorageMode`): a `PRIVATE`/`MANAGED`
`Buffer` raises `BufferError` from `__dlpack__`, since there's no
CPU-visible memory to hand a consumer zero-copy — call
`buf.to_storage(mtlpy.StorageMode.SHARED)` first to get an exportable copy.

```python
import mlx.core as mx

buf = device.buffer(np.arange(8, dtype=np.float32))
arr = mx.asarray(buf, copy=False)  # shares this Buffer's live memory

buf.contents[0] = 111.0
arr[0].item()  # 111.0 -- same underlying allocation, not a copy
```

Measured at 4K/8K image sizes: ~15-25µs regardless of resolution (just
wrapping the existing handle), versus hundreds of µs to a few ms for the
`.contents()`-view-then-copy alternative most non-DLPack-aware code falls
back to — that path scales linearly with buffer size since it's a real
`memcpy`, while the DLPack path doesn't move any bytes at all.

mtlpy itself never imports MLX (or any other consumer) anywhere — the
dunder protocol methods are the complete surface; this is standard DLPack,
not an MLX-specific integration, so any other DLPack-aware library works the
same way.

For interop with something that *isn't* DLPack-aware (e.g. hand-written
PyObjC/Metal bridging code), `Device.mtl_ptr` / `Buffer.mtl_ptr` /
`Texture.mtl_ptr` expose the raw `id<MTLDevice>`/`id<MTLBuffer>`/
`id<MTLTexture>` handle as a plain integer. Unlike the DLPack path (which
retains the underlying Metal object for as long as the consumer holds it),
these are bare pointers with no lifetime management — valid only as long as
you keep the owning mtlpy object referenced yourself.

## Textures

`Texture` wraps `MTL::Texture` (1D/2D/3D) for kernels that want
`texture2d<...>`-style access instead of raw `device float*` buffers --
useful for image-processing-style kernels, and for sampling (bilinear
filtering, addressing modes) rather than plain indexing.

```python
img = np.random.rand(64, 64).astype(np.float32)          # (height, width)
tex = device.texture(img, "r32Float")                      # uploads in one call

invert_source = """
#include <metal_stdlib>
using namespace metal;
kernel void invert(
    texture2d<float, access::read_write> tex [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    float4 c = tex.read(gid);
    tex.write(1.0 - c, gid);
}
"""
pipeline = device.compile(invert_source, "invert")
pipeline.run([], grid=(64, 64, 1), textures=[tex])   # no buffers, one texture

result = tex.download()  # or np.asarray(tex) / tex.numpy()
```

`Pipeline.run` takes `buffers`, `textures`, and `samplers` as separate lists
because Metal Shading Language gives each its own independent binding
namespace (`[[buffer(n)]]` / `[[texture(n)]]` / `[[sampler(n)]]`) -- list
position `i` binds to index `i` in that namespace, same convention buffers
already use. A sampling kernel needs a `Sampler` too:

```python
sample_source = """
#include <metal_stdlib>
using namespace metal;
kernel void downscale(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write>  dst [[texture(1)]],
    sampler                          smp [[sampler(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    float2 uv = (float2(gid) + 0.5) / float2(dst.get_width(), dst.get_height());
    dst.write(src.sample(smp, uv), gid);
}
"""
small = device.empty_texture((32, 32), "r32Float")
smp   = device.sampler(linear=True)   # linear=False for nearest-neighbor
downscale = device.compile(sample_source, "downscale")
downscale.run([], grid=(32, 32, 1), textures=[tex, small], samplers=[smp])
```

A few things that differ from `Buffer`:

- **No zero-copy `.contents`.** Metal doesn't guarantee a texture's
  CPU-visible memory is a tightly packed array the way a Shared-storage
  `Buffer`'s is (rows can be padded/tiled internally), so there's no
  `Buffer.contents` equivalent. `.upload()`/`.download()` (and `.numpy()`/
  `__array__`, which call `.download()`) stage through an internal `Heap`-backed
  `Buffer` and run a GPU blit (see [Moving data in and out of a
  Texture](#moving-data-in-and-out-of-a-texture) below).
- **`shape` excludes the channel count on input, includes it on output.**
  `device.empty_texture(shape, pixel_format)` takes a *spatial* shape only
  -- `(width,)`, `(height, width)`, or `(depth, height, width)` -- with
  channel count implied by `pixel_format` (`"rgba8Unorm"` is 4-channel,
  `"r32Float"` is 1-channel). `Texture.shape` (and what `.download()`
  returns) appends a trailing channel dim when `channels > 1`, matching
  common image-array conventions. If you already have an `(H, W, C)` array,
  use `device.texture(data, pixel_format)` (which strips the channel axis
  automatically) or pass `data.shape[:-1]` to `empty_texture`.
- **Pixel formats, not dtypes.** 41 color pixel formats covering 8-, 16-, and
  32-bit `R`, `RG`, and `RGBA` layouts (plus 8-bit `bgra8Unorm` and
  `bgra8Unorm_srgb`) across `Unorm`, `Unorm_srgb`, `Snorm`, `Uint`, `Sint`,
  and `Float` (`src/mtlpy/utils.py`). `Unorm`/`Snorm` formats store integers
  but kernels read/write them as normalized `float` (`[0, 1]` or `[-1, 1]`);
  `shader.texture_type(dims, msl_scalar_type, access)` generates the right MSL
  type string (`texture2d<float, access::sample>`, etc.) if you don't want to
  hand-write it.
- **Mipmaps and zero-copy views.** Pass `mipmapped=True` (full mip chain) or
  `mipmap_levels=N` to `empty_texture()` / `texture()` / `Heap.empty_texture()`
  for 2D/3D textures, then call `tex.generate_mipmaps()` (or
  `device.generate_mipmaps(tex)`) to populate mip levels on the GPU, and
  `tex.upload(data, level=k)` / `tex.download(level=k)` / `tex.mip_shape(k)`
  to access individual levels. `tex.view(pixel_format=..., levels=...)` creates
  zero-copy mip slices or pixel-format views: linear ↔ sRGB views
  (`rgba8Unorm` ↔ `rgba8Unorm_srgb`) work without any extra usage flag, while
  other same-size reinterpretations (e.g. `r32Float` ↔ `r32Uint`) require
  creating the source texture with `pixel_format_view=True`.

### Moving data in and out of a Texture

`device.texture(data, pixel_format)`, `.upload()`, and `.download()` are the
simple default path -- always available, and both GPU-side: each stages
through an internal `Buffer` sub-allocated from a `Heap` this `Device` owns
and grows automatically (`Device._staging_buffer()`), then blits, instead of
`MTL::Texture`'s CPU-side `replaceRegion`/`getBytes()` this project used
before measuring the difference (see `benchmarks/blit_bench.py`):

- A *fresh* standalone `Buffer` allocation (`Device.buffer()`/`.empty()`)
  pays a real first-write cost that scales with size -- a brand-new
  `Buffer`'s memory isn't physically committed until the CPU writes it, and
  that first write faults in pages the OS hasn't backed yet. A `Heap`'s
  backing store is committed once, up front, so a *fresh* sub-allocation
  from it skips almost all of that cost.
- Net effect: `.upload()`/`.download()` measured ~2-4x faster than the old
  CPU-side methods at 1080p/4K. They lose only at small sizes (~480p and
  below, where a blit's fixed per-call overhead -- command buffer encode/
  submit/wait -- isn't worth paying yet); `replaceRegion`/`getBytes()`
  aren't exposed as separate methods, since at that point the difference is
  a fraction of a millisecond either way.
- Also means both now work on a `private=True` texture -- `replaceRegion`/
  `getBytes()` can't touch Private storage at all, but a blit doesn't care.
- The internal staging `Buffer` never sticks around: `.upload()`'s is freed
  the instant the (synchronous) blit completes, and `.download()`'s
  contents are copied out into an ordinary, independent array before
  returning (not a zero-copy view -- see its docstring for why: it's what
  lets the internal `Heap` stay small and fixed regardless of how many
  `.download()` results you hold onto, rather than needing capacity for
  all of them). That `Heap` grows to fit the largest single texture you've
  ever processed and never shrinks back down on its own --
  `Device.clear_staging_heap()` reclaims it explicitly if you've done one
  unusually large texture and want that memory back.

There's also a lower-level GPU-side path for explicit control, for when you
need more than what the auto-managed internal `Heap` gives you -- namely,
reusing your *own* `Buffer` across many calls (skips the internal
staging-buffer indirection entirely), or holding several independent
results alive at once (which the internal `Heap` structurally can't do,
since it only ever holds one buffer's worth of space -- see "Maximum
throughput" below):

| Direction | Method | Mechanism | Notes |
|---|---|---|---|
| `Buffer` fill | `buf.fill(value, offset=, size_bytes=)` / `device.fill_buffer(buf, ...)` | GPU blit | Hardware byte-fill (`MTLBlitCommandEncoder::fillBuffer`) for any storage mode including `PRIVATE` |
| `Buffer` -> `Buffer` | `device.copy_buffer(src, dst, src_offset=, dst_offset=, size_bytes=)` | GPU blit | Hardware copy between any storage modes and byte ranges |
| `Buffer` -> Texture | `tex.upload_from_buffer(buf, offset=, level=, origin=, size=)` / `device.blit_upload_texture(buf, tex, ...)` | GPU blit | Supports full mip levels or partial NumPy-order `(y, x)` / `(z, y, x)` sub-regions |
| Texture -> `Buffer` | `tex.download_to_buffer(buf, offset=, level=, origin=, size=)` / `device.blit_download_texture(tex, buf, ...)` | GPU blit | Works on any pixel format (`Unorm`/`Snorm`/sRGB included), storage mode, or `readable=False`, including partial sub-regions and mip levels |
| Texture -> `Buffer` | `tex.to_buffer()` | GPU compute / blit | Requires `readable=True`; uses a compute kernel for standard formats and a byte-exact blit for sRGB/BGRA/Snorm formats. Use `download_to_buffer()` above to write into a buffer you already own |
| Texture -> Texture | `src.copy_to(dst, src_origin=, dst_origin=, size=, src_level=, dst_level=)` / `device.copy_texture(...)` | GPU blit | Full-texture or partial region/mip-level copy across any pixel format and `Shared`/`Private` combination |
| Mipmap generation | `tex.generate_mipmaps()` / `device.generate_mipmaps(tex)` | GPU blit | Generates mip levels `1..N-1` from level `0` on the GPU for filterable formats |
| Managed sync & write | `buf.write(data, offset=)` / `buf.synchronize()` / `device.synchronize_resource(buf)` / `buf.did_modify_range(...)` | GPU blit / CPU mirror | CPU writes across all storage modes (auto-flushing `MANAGED` via `didModifyRange`) and explicit GPU→CPU synchronization |

`empty_texture(..., readable=, writable=, private=, mipmapped=, mipmap_levels=, pixel_format_view=)` controls usage flags, storage mode, and mipmap allocation at creation. `private=True` (`MTLStorageModePrivate`, GPU-only memory) doesn't restrict `.upload()`/`.download()` or any `Buffer`-mediated method -- all are blit-based, and a blit doesn't care about storage mode.

## Reusing buffers in a hot loop

`Buffer.contents` is a live NumPy view over the same underlying Metal
allocation, not a copy — writing `buf.contents[:] = ...` updates GPU-visible
memory in place, and reading it back after a `wait=True` dispatch needs no
reallocation either. For a kernel dispatched repeatedly (e.g. in a `while`
loop), compile the pipeline and allocate buffers once, then just write/read
`.contents` each iteration:

```python
pipeline = device.compile(source, "square")

a   = device.buffer(np.zeros(4, dtype=np.float32))  # allocated once
out = device.empty(4, np.float32)                    # allocated once

while running:
    a.contents[:] = get_next_input()   # in-place write, no realloc
    pipeline.run([a, out], grid=4)     # wait=True by default
    consume(out.contents)              # in-place read, no realloc
```

The out-of-place convenience operators (`a + b`, `Buffer.astype`, etc.) allocate
a fresh output `Buffer` on each call — fine for one-off use, but wasteful in a
tight loop. To avoid reallocating the output buffer in hot loops, pass `out=`
to `operators.*` functions (`operators.sqrt(a, out=out)`,
`operators.add(a, b, out=out)`, `operators.clip(...)`, etc.), or use the
in-place operators (`a += b`, `a *= 2.0`, ...) when updating `a` in place. See
`examples/reuse_buffers.py`.

## Maximum throughput with several buffers alive at once: `Device.heap()`

`.upload()`/`.download()` already sub-allocate from an internal `Heap`
automatically (see above) — but that internal `Heap` only ever holds *one*
buffer's worth of space at a time, because both methods guarantee their
staging `Buffer` is unreferenced by the time they return. That's exactly
what makes growing it safe without bound-checking against anything still
in use, but it also means it can't help with holding *several* independent
results alive concurrently (e.g. accumulating a batch of
`Texture.download_to_buffer()` results before processing them together,
rather than consuming and discarding each one before the next call) — for
that, build and manage your own `Heap`, sized for your own concurrency:

```python
# Accumulate several downloads before processing them together, without
# paying fresh-standalone-allocation cost for each one.
heap = device.heap(4 * 1024 * 1024, storage=mtlpy.StorageMode.SHARED)

results = []
for tex in textures_to_read_back:
    buf = heap.empty(tex.width * tex.height, np.float32)  # fresh, cheap
    tex.download_to_buffer(buf)
    results.append(buf.numpy())  # each is independent -- safe to hold all of them

process_batch(results)
```

Size the `Heap` for the number of buffers you actually need alive at once —
a `Heap`'s capacity is fixed at creation, and only you know your own
concurrency bound. Guess too small and holding "too many" results alive
raises `RuntimeError: insufficient free space` (confirmed: a `Heap` sized
for 20 buffers fails cleanly, not a crash, on the 21st one held alive
simultaneously) — this is exactly why the internal staging `Heap` behind
`.upload()`/`.download()` doesn't try to solve this case for you; it would
have to guess a limit, and guess wrong for someone. See `Heap`'s class
docstring (`src/mtlpy/heap.py`) for the full measurement and reasoning.

## Batching dispatches

Each `Pipeline.run()` call submits its own `MTLCommandBuffer` by default —
one command-buffer-create + commit + (if `wait=True`) `waitUntilCompleted()`
round trip per dispatch. For a fixed sequence of dispatches that always run
together (a multi-pass kernel, or any "run these N things then read the
result" pattern), `Device.command_buffer()` batches them into one submission
instead, as a context manager:

```python
with device.command_buffer() as cb:
    horizontal_pass.run([], grid, textures=[src, mid], cb=cb)
    vertical_pass.run([], grid, textures=[mid, dst], cb=cb)
# one submit, one wait, covering both dispatches
```

`Pipeline.run(..., cb=cb)` encodes into `cb`'s shared encoder instead of
committing its own command buffer — `wait` is ignored in that case (you
can't partially wait on part of a not-yet-committed command buffer), and it
always returns `(0.0, 0.0)`: per-dispatch GPU timing isn't meaningful once
dispatches share a command buffer, only `cb.commit()`'s combined timing is.
The `with` block commits (and waits, by default) on normal exit; if the
block raises, it does *not* commit — a partially-encoded batch is discarded
rather than submitted, the same way a database transaction rolls back on
exception instead of committing a partial write. Measured ~2x faster than
two separate `wait=True` dispatches for a two-pass texture kernel.

Without a context manager: `cb = device.command_buffer()`, encode dispatches
into it the same way, then `cb.commit(wait=True)` (the default) or
`cb.commit(wait=False)` to defer waiting the same way `Pipeline.run(...,
wait=False)` does — a later `wait=True` dispatch or `device.synchronize()`
(or `queue.synchronize()` for a secondary queue) still guarantees this batch
finished first (Metal retires command buffers on a queue in commit order) and
surfaces any GPU execution error as `mtlpy.GPUError`. Calling `.commit()`
more than once, or encoding into a `CommandBuffer` after it's committed,
raises `RuntimeError`.

**`CommandBuffer` vs. a plain `wait=False` chain** (see [Async
dispatch](#features) above): both avoid stalling between dependent
dispatches, but they're not interchangeable —

- Back-to-back dispatches with no CPU-side work between them: roughly tied
  either way.
- CPU-side work between dispatches (e.g. computing the next dispatch's
  arguments): a `wait=False` chain wins, measured ~1.2x faster for a 4K
  two-pass kernel with 2ms of CPU work in between. `wait=False` *submits*
  immediately, so the GPU starts executing that dispatch while the CPU is
  still busy; `CommandBuffer` batching defers *all* submission until
  `commit()`, so the GPU sits idle until the whole batch has been encoded.
- Sequence not known upfront (the next dispatch depends on inspecting
  something first): only a `wait=False` chain fits -- nothing in a
  `CommandBuffer` batch executes until it's fully encoded and committed, so
  you can't make encoding decisions based on an earlier batched dispatch's
  result without breaking the batch anyway.

`CommandBuffer` is the better fit for a fixed, known-upfront sequence with
little CPU work in between (its original motivating case: a multi-pass
kernel). A `wait=False` chain remains the right tool when there's real work
to overlap with GPU execution, or the sequence is decided dynamically.

## Advanced synchronization

Everything above assumes one `Device`, one queue: `wait=False`/`CommandBuffer`
batching both rely on Metal's guarantee that command buffers on the *same*
`MTL::CommandQueue` retire in commit order. That guarantee doesn't extend
across *different* queues, and sometimes you want more than one -- e.g. two
independent kernels that don't depend on each other, scheduled concurrently
instead of forced through one serial stream. `Device.queue()`, `Device.event()`/
`.shared_event()`, and `Device.fence()` are the tools for that: a second
`MTL::CommandQueue`, and the two Metal primitives for ordering GPU work that
isn't already implied by "same queue, commit order."

### A second queue: `Device.queue()`

```python
q = device.queue()
with device.command_buffer(queue=q) as cb:
    pipeline.run(bufs, grid, cb=cb)
```

Only reachable via the *batched* dispatch path (`Device.command_buffer(queue=q)`
+ `Pipeline.run(..., cb=cb)`) -- a `Pipeline`'s self-contained dispatch
(`pipeline.run(bufs, grid)`, no `cb=`) always targets the `Device`'s own
default queue, regardless of what `Queue`s exist. On its own, a second queue
just gives you a second independently-scheduled submission stream; the
primitives below are what let you order specific pieces of work across it
when you actually need to. Each queue tracks its own `wait=False` work and
async GPU errors independently: call `device.synchronize(timeout_ms=None)` to
drain and check the default queue, or `q.synchronize(timeout_ms=None)` for a
secondary `Queue` (both release the GIL while waiting and raise
`mtlpy.GPUError` if any prior `wait=False` command buffer failed). If a
`Device` or `Queue` is garbage collected with an unreported async GPU error,
it emits a `RuntimeWarning`.

### `Event` / `SharedEvent`: ordering across queues (and processes)

`Device.event()` returns an `MTL::Event` wrapper: a GPU-side-only signal/wait
that `CommandBuffer.signal_event()`/`.wait_for_event()` splice into a batch's
command stream. A `CommandBuffer` on one queue signals an event once its
encoded work completes; a `CommandBuffer` on another queue waits for it
before starting its own -- the one ordering guarantee two independent queues
don't give you for free:

```python
q1, q2 = device.queue(), device.queue()
event = device.event()

with device.command_buffer(queue=q1) as cb1:
    producer.run(bufs, grid, cb=cb1)
    cb1.signal_event(event, 1)

with device.command_buffer(queue=q2) as cb2:
    cb2.wait_for_event(event, 1)   # blocks q2's dispatch until q1's completes
    consumer.run(bufs, grid, cb=cb2)
```

`Device.shared_event()` returns an `MTL::SharedEvent` wrapper -- same
GPU-side `signal_event()`/`wait_for_event()`, plus a CPU-visible `uint64`
"signaled value" you can read/set/block on directly from Python:
`SharedEvent.signal(value)`, `.signaled_value`, and `.wait(value, timeout_ms=5000)`
(blocks the calling thread, releasing the GIL, until `signaled_value` reaches
at least `value`, or the timeout elapses -- returns `False` on timeout, or
raises `mtlpy.GPUError` if any queue on the owning `Device` recorded an async
GPU error while waiting). That
makes it the tool for CPU<->GPU handoff in either direction: the GPU signals
something the CPU is waiting on, or the CPU signals something a
`wait_for_event()`-blocked dispatch is waiting on. `SharedEvent` is strictly
more capable than `Event` (superset of what it can do) but costs more to
create/signal -- use `Event` when nothing needs CPU visibility.

`SharedEvent.export_handle()` returns a `SharedEventHandle` another *process*
can import via `Device.import_shared_event(handle)` to synchronize with the
same underlying event -- e.g. coordinating with another framework or a
separate process also using Metal. mtlpy only provides the create/export/
import primitives; actually transporting the handle to the other process
(over an XPC connection, which knows how to encode `MTLSharedEventHandle`
natively since it conforms to `NSSecureCoding`) is up to the caller.

### `Fence`: same-queue producer/consumer ordering

`Device.fence()` returns an `MTL::Fence` wrapper, passed to `Pipeline.run()`
as `wait_fences`/`signal_fences`:

```python
fence = device.fence()
producer.run(bufs, grid, wait=False, signal_fences=[fence])
consumer.run(bufs2, grid, wait=True,  wait_fences=[fence])
```

This orders two dispatches on the *same* `MTL::CommandQueue` (whether
batched into one `CommandBuffer` or each self-contained) without an explicit
`wait=True`/commit-order dependency between them. In practice this is rarely
load-bearing in mtlpy specifically: every `Buffer`/`Texture` here uses
Metal's automatic resource-hazard tracking (none are created with
`hazardTrackingModeUntracked`), which already orders a dispatch that reads a
buffer after an earlier one on the same queue that wrote it, with no fence
needed. `Fence` is exposed as a lower-level, explicit tool for orderings
that aren't implied by resource usage alone. For ordering across
*different* queues, use `Event`/`SharedEvent` instead -- `Fence`'s guarantee
is scoped to a single queue.

## Displaying textures in a window (PySide6)

`mtlpy.Surface` attaches a `CAMetalLayer` to any `NSView`. Kernels can render
**straight into the window's drawable**: no intermediate texture, no copy
pass, and no CPU round-trip. mtlpy itself has no Qt dependency.
[`examples/qt/metal_widget.py`](examples/qt/metal_widget.py) is a small PySide6
`QWidget` around `Surface`; copy it into your project and adapt it as needed:

```python
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
import mtlpy
from metal_widget import MetalWidget   # examples/qt/metal_widget.py

app = QApplication([])
device = mtlpy.Device()
kernel = device.compile(source, "render")   # writes texture2d<float, access::write>

view = MetalWidget(device)
view.show()

def tick():
    frame = view.next_frame()         # the next drawable, sized to the widget in pixels
    if frame is None:                 # hidden/minimized: skip this frame
        return
    with frame:                       # presents at the end of the block
        kernel.run([], grid=(frame.width, frame.height, 1),
                   textures=[frame.texture], wait=False)

timer = QTimer(); timer.timeout.connect(tick); timer.start(0)
app.exec()
```

### Zero-copy: `next_frame()` + `present(frame)`

- `frame.texture` *is* the drawable that gets composited. It's `bgra8Unorm`
  by default; kernels still write `float4` RGBA, and Metal swizzles to BGRA
  on store. It's GPU-private and its initial contents are undefined, so write
  every pixel.
- **Valid only until presented.** After that, Core Animation recycles it
  for a later frame. If you need an image that persists across frames, render
  into your own `Texture` and use `present(texture)`.
- A `Frame` holds one of the layer's `max_drawables` (default 3) drawables
  until it's presented or garbage collected, so don't keep frames around.
  With vsync on, `next_frame()` blocks until a drawable frees up, which paces
  the loop to the display.
- `next_frame((w, h))` picks a different resolution, which Core Animation
  scales to the widget.
- Zero-copy needs a drawable format mtlpy can wrap as a `Texture`:
  `bgra8Unorm`, `bgra8Unorm_srgb` or `rgba16Float`.

### Copy: `present(texture)`

Draws an existing `Texture` into the next drawable with one GPU pass. Use it
when the image must persist across frames, has its own size, or is in a
format a drawable can't be (`rgba8Unorm`, `r32Float` shown as grayscale,
private storage, ...). The drawable takes the texture's size and is scaled to
the widget: `scaling="aspect"` (letterboxed, default), `"fill"`, `"stretch"`
or `"center"`, with `filter="linear"` or `"nearest"`. Integer formats have to
be converted first.

What the copy costs, in GPU time (`benchmarks/surface_bench.py`, Apple M4
Pro). A trivial fill kernel stands in for your work:

| Resolution | Fill kernel | `present(texture)` pass | `present(frame)` |
|---|---|---|---|
| 1280×720  | 0.05 ms | 0.07 ms | ~0 |
| 1920×1080 | 0.11 ms | 0.23 ms | ~0 |
| 3840×2160 | 0.44 ms | 0.92 ms | ~0 |

`Surface.last_present_gpu_time` reports this per present for your own workload.

### Both modes

- **Ordering.** Presenting goes on the Device's default queue, so it's
  ordered after any `Pipeline.run(...)` already committed, `wait=False` or
  not. For work on a secondary `Queue`, use `present(..., wait_for=(event, value))`.
- **Threading.** Create the widget on the GUI thread. `next_frame()` and
  `present()` release the GIL and can be called from a render thread. While
  the widget is hidden, `next_frame()` returns `None` and `present(texture)`
  returns `False`, so neither stalls waiting for a drawable.
- **Options** (keyword arguments to `MetalWidget`/`Surface`): `pixel_format`
  (`bgra8Unorm`, `bgra8Unorm_srgb`, `rgba16Float`, `rgb10a2Unorm`,
  `bgr10a2Unorm`), `colorspace` (`"srgb"`, `"display_p3"`, `"linear_srgb"`,
  `"extended_linear_srgb"`, `None`), `edr`, `display_sync` (vsync),
  `max_drawables` (2 or 3).

Without the example widget: `device.surface(int(widget.winId()))` takes any
`NSView*`, so other toolkits work the same way. Examples:

- `examples/qt/render_loop.py`: an animated zero-copy render loop.
- `examples/qt/orientation.py`: a test card (text, an arrow, a color per
  corner) shown through both paths, for checking orientation and channel
  order by eye.

## MetalPerformanceShaders (`Device.mps`)

`device.mps` wraps Apple's tuned `MetalPerformanceShaders` image and matrix
kernels so common image-processing and linear-algebra operations don't need
hand-written MSL or manual threadgroup sizing:

```python
import numpy as np
import mtlpy

device = mtlpy.Device()
src = device.texture(img, "r32Float")
dst = device.empty_texture(img.shape, "r32Float")

# Image filtering (edge_mode="clamp" avoids zero-padded border darkening)
blur = device.mps.gaussian_blur(sigma=2.0, edge_mode="clamp")
blur.run(src, dst)                    # wait=True by default; returns (gpu_start, gpu_end)

small = device.empty_texture((240, 320), "r32Float")
device.mps.lanczos_scale(edge_mode="clamp").run(src, small)

hist = device.mps.histogram(num_bins=256)
counts = hist.compute(device.texture(u8_img, "r8Unorm"))  # (channels, 256) uint32

# Zero-copy MPSMatrix GEMM on Buffers (float32 / float16, 2D or 3D batched)
a = device.buffer(np.random.randn(256, 128).astype(np.float32))
b = device.buffer(np.random.randn(128, 64).astype(np.float32))
c = device.empty((256, 64), np.float32)
device.mps.matmul(256, 64, 128).run(a, b, c)
```

Available factories on `device.mps`:

- **Blur & smoothing**: `gaussian_blur(sigma)`, `box_blur(w, h)`,
  `tent_blur(w, h)` (all accept `edge_mode="zero" | "clamp"`, also writable on `op.edge_mode`)
- **Edge, detail & stencils**: `sobel(color_transform=None)`,
  `laplacian(bias=0.0)`, `convolution(weights, bias=0.0)`
- **Morphology & nonlinear**: `median(diameter)` (`<= 8` bits/channel),
  `area_max(w, h)`, `area_min(w, h)`, `dilate(values)`, `erode(values)`,
  `guided_filter(diameter, epsilon=1e-3)`
- **Thresholds**: `threshold_binary`, `threshold_binary_inverse`,
  `threshold_truncate`, `threshold_to_zero`, `threshold_to_zero_inverse`
  (all accept optional 3-float `color_transform`)
- **Resizing & geometry**: `lanczos_scale()`, `bilinear_scale()`, `transpose()`
- **Integral, distance & statistics**: `integral()`, `integral_of_squares()`,
  `euclidean_distance_transform(search_limit_radius=None)`,
  `statistics_mean_and_variance()`, `statistics_min_and_max()`,
  `reduce_row(op="sum")`, `reduce_column(op="sum")` (`op` in `sum`/`mean`/`min`/`max`)
- **Histograms**: `histogram(...)` (`MPSHistogram` with `.required_size()`,
  `.run()`, `.compute()`) and `histogram_equalization(...)`
- **Linear algebra & RNG (`Buffer` → `Buffer`)**: `matmul(M, N, K, ...)`,
  `matvec(rows, cols, ...)`, `lu_solve(order, nrhs=1, ...)`,
  `cholesky_solve(order, nrhs=1, ...)`, `triangular_solve(order, nrhs=1, ...)`,
  `top_k(k)` (`1 <= k <= 16`), and `random(distribution="uniform"|"normal"|"default", ...)`

Each factory returns a reusable GPU op that runs on the `Device`'s default
queue, releases the GIL during `run()`, and participates in
`Device.synchronize()` and async `mtlpy.GPUError` reporting when called with
`wait=False`.

## FFT (`mtlpy.fft`)

`mtlpy.fft` follows `numpy.fft`: `fft`, `ifft`, `rfft`, `irfft` and their
`2`/`n` variants take the same `n`/`s`, `axis`/`axes` and `norm` arguments and
return the same shapes, in single precision (`complex64`/`float32`).

```python
import numpy as np
from mtlpy import Device, fft

device = Device()
image = device.buffer(np.random.rand(1080, 1920).astype(np.float32))

spectrum = fft.rfft2(image)                        # complex64, (1080, 961)
restored = fft.irfft2(spectrum, s=image.shape)     # float32, (1080, 1920)

# Hot loop: reuse the output, and batch both transforms into one submission.
with device.command_buffer() as cb:
    fft.rfft2(image, out=spectrum, cb=cb)
    fft.irfft2(spectrum, s=image.shape, out=restored, cb=cb)
```

- Lengths whose prime factors are all <= 13 are fastest. Others go through
  Bluestein's algorithm, which costs a few times more, and can be at most
  2^23 (about 8.4 million) long.
- Real input can be any real dtype, including `uint8` images. Prefer `rfft*`
  for it: half the output and less work.
- `out=` avoids allocating the result, which matters for large arrays. A
  complex transform that keeps its shape can write over its own input.
- The first call for a given shape compiles kernels and builds twiddle tables;
  each `Device` keeps its 32 most recently used plans.
- Filter by multiplying the spectrum, by another spectrum or a `float32` mask:
  `spectrum *= mask`. See [`examples/fft_blur.py`](examples/fft_blur.py). In a
  custom kernel, `complex64` elements are `float2`.

## Binary archives

Every `Device` already compiles-once-and-reuses identical (source, function
name) pairs, backed by an implicit on-disk `MTL::BinaryArchive`
(`~/Library/Caches/mtlpy/pipelines.metallib`) that carries compiled
pipelines across process launches too (see [Pipeline caching](#features)
above) -- this needs no setup and is what every example elsewhere in this
README already benefits from. Two things it doesn't cover: choosing *where*
that cache lives (or turning it off), and building a read-only archive
meant to ship as an asset with an app rather than accumulate in a per-user
cache directory. `Device(cache_path=...)` covers the first; `Device.binary_archive()`
covers the second.

### Controlling the implicit cache's location

```python
device = mtlpy.Device(cache_path="/custom/path/pipelines.metallib")
device.pipeline_cache_path   # "/custom/path/pipelines.metallib"
device.pipeline_cache_size   # number of pipelines currently cached in memory

device = mtlpy.Device(cache_path=False)   # disable on-disk caching entirely
device.pipeline_cache_path   # ""  -- still deduped in memory for this process
```

`Device.flush_cache(path=...)` accepts the same kind of override for a
single call, without changing where future `flush_cache()` calls (or
garbage collection) write to.

### A second, explicit archive: `Device.binary_archive()`

```python
archive = device.binary_archive("build/kernels.metallib")
pipeline = device.compile(source, "my_kernel", archive=archive)
archive.save()   # writes build/kernels.metallib now, not at some later flush
```

`archive=` registers the compiled pipeline into `archive` *in addition to*
the Device's own implicit cache, which always happens regardless -- and it
does so even when `compile()` hits that implicit cache's in-memory dedup
(an identical (source, function name) pair compiled earlier on this same
`Device`, with no `archive=` that first time): the already-compiled
`MTL::Function` is reused to register into `archive`, no shader
recompilation needed. A `Device.binary_archive(path)` call for a `path`
that already exists opens and parses it; a `path` that doesn't exist yet
(or no `path` at all) starts a fresh, empty archive instead.

The build-once-ship-as-an-asset workflow this unlocks: compile every kernel
your app uses against one `BinaryArchive` during a build/CI step, `.save()`
it, then bundle the resulting file with your app. At runtime,
`Device.binary_archive(path=bundled_path)` + `Device.compile(..., archive=that_archive)`
for each kernel gets Metal's pipeline-state creation a precompiled binary to
match against instead of JIT-compiling from source on a user's machine for
the first time -- the same win the implicit per-user cache gives you across
*your own* repeated runs, extended to a fresh install that's never run
before.

## GPU frame capture

`Device.start_capture()`/`.stop_capture()` and `Device.capture_scope()` wrap
Metal's `MTLCaptureManager`/`MTLCaptureScope` -- the same GPU frame capture
Xcode's own "Capture GPU Frame" button drives, but triggered directly from
Python:

```python
with device.start_capture("trace.gputrace"):
    with device.capture_scope("Blur pass"):
        blur_pipeline.run(bufs, grid)
    with device.capture_scope("Sharpen pass"):
        sharpen_pipeline.run(bufs2, grid2)
```

Open the resulting `trace.gputrace` in Xcode (`File > Open`, or just
double-click it in Finder) to inspect every encoded command, resource
binding, and GPU timing from that capture -- `capture_scope()`'s labels show
up as named regions in Xcode's capture timeline, letting you jump straight
to a specific pass instead of scrolling through the whole trace. Omit the
`path` (`device.start_capture()`) to instead capture live to an attached
Xcode debugger's own GPU debugger, if one is attached -- raises otherwise.
`device.stop_capture()` works the same as letting the `with` block exit;
the return value from `start_capture()` is purely optional context-manager
sugar for that call.

Either destination requires the `MTL_CAPTURE_ENABLED=1` environment
variable to be set for the process *before Metal's framework first
initializes* (i.e. before creating any `Device`) -- Metal conditionally
loads its capture-layer instrumentation at that point and won't retroactively
insert it later in the same process, even into a `Device` created afterward.
Run your script as `MTL_CAPTURE_ENABLED=1 python your_script.py` (or set it
in your shell/launch config) to enable capturing.

`capture_scope()`'s `begin()`/`end()` (or its context manager) are harmless
no-ops when nothing is actually capturing -- Metal only records scope
boundaries while a capture is in progress, so sprinkling scopes through your
code doesn't require gating them behind whether a capture happens to be
active.

## Testing

```bash
pytest tests/
```

- `test_basic.py` / `test_operators.py` / `test_operators_extended.py` —
  correctness for every operator (arithmetic, N-D broadcasting, comparisons,
  in-place, `out=`, `clip`, `where`, axis-aware reductions, `argmax`/`argmin`),
  dtype, and `astype` conversion, plus error handling for mismatched buffer
  sizes/dtypes/devices and wrong kernel argument counts.
- `test_constants_and_tgmem.py` — compile-time `MTLFunctionConstantValues`
  specialization, dynamic `threadgroup_memory` allocation/reflection, and
  `MTL_DEBUG_LAYER=1` validation.
- `test_blits_and_formats.py` — all 41 pixel formats, `fill_buffer`, partial
  region & mip-level texture blits, `generate_mipmaps`, `Texture.view()`,
  `MANAGED` synchronization & `Buffer.write()`, and `MTL_DEBUG_LAYER=1` checks.
- `test_async.py` / `test_async_errors.py` — `wait=False` dispatch ordering,
  async `GPUError` reporting across all submission paths, `Device.synchronize()`
  / `Queue.synchronize()`, `SharedEvent.wait()` error surfacing, and cleanup
  warnings.
- `test_buffer_reuse.py` — in-place `.contents` writes and repeated dispatch
  against the same buffers, without reallocation.
- `test_shapes.py` — `.shape`, `.reshape()`, `.numpy()`, and `__array__`,
  including that `.contents` stays flat and elementwise ops preserve shape.
- `test_texture.py` — texture creation/shape across pixel formats and
  dimensionalities, upload/download roundtrips, a read-write compute kernel,
  and a sampling kernel (multi-texture + sampler binding).
- `test_mps.py` — `Device.mps` image kernels (blur, edge, morphology,
  threshold, custom convolution, bilinear/Lanczos scaling, histograms),
  validation, cross-device checks, lifecycle, and async `GPUError` integration.
- `test_complex.py` — `complex64` arithmetic, comparisons, casts and
  `abs`/`conj`/`real`/`imag` against NumPy, including mixed operands and
  extreme magnitudes.
- `test_fft.py` — every `mtlpy.fft` function against `numpy.fft`: lengths
  covering each algorithm, axes, cropping/padding, normalization, dtypes,
  in-place and batched use, and plan-cache lifetime.
- `test_stability.py` — repeated-dispatch and object-lifetime stress tests
  (regression coverage for the Metal object-ownership rules in `csrc/`),
  plus multi-threaded dispatch/compilation tests (`Pipeline.run` releases
  the GIL, so this exercises genuinely concurrent Metal calls).
- `test_surface.py` — `Surface` zero-copy (`next_frame`) and
  copy (`present(texture)`) presentation across texture and drawable formats,
  resize, queue/event ordering, drawable-pool recycling, and lifetime
  through `examples/qt/metal_widget.py` (skipped without PySide6).
- `test_pipeline_persistence.py` — spawns separate processes to verify the
  on-disk pipeline binary archive is actually written and read back, and
  that `Device.flush_cache()` writes it on demand.

## Benchmarking

```bash
python benchmarks/bench.py
```

Measures first-dispatch (compile-included) and steady-state warm-dispatch
latency/throughput for every operator across a range of buffer sizes, with
NumPy CPU timings alongside for context. Each run is saved as JSON
(timestamped, tagged with the git commit) under `benchmarks/results/` so you
can baseline future changes:

```bash
python benchmarks/bench.py --baseline benchmarks/results/<earlier-run>.json
```

## License

MIT
