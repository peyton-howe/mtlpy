#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <string>
#include <vector>
#include "device.h"
#include "binary_archive.h"
#include "buffer.h"
#include "capture.h"
#include "command_buffer.h"
#include "dlpack.h"
#include "event.h"
#include "fence.h"
#include "heap.h"
#include "metal_error.h"
#include "mps/factory.h"
#include "mps/guided_filter.h"
#include "mps/histogram.h"
#include "mps/image_op.h"
#include "mps/matrix.h"
#include "pipeline.h"
#include "pipeline_cache.h"
#include "queue.h"
#include "sampler.h"
#include "texture.h"
#include "surface.h"

namespace nb = nanobind;
using namespace mtlpy;

NB_MODULE(_mtlpy, m) {
    m.doc() = "Apple Metal GPU compute bindings";

    nb::exception<GPUError>(m, "GPUError", PyExc_RuntimeError);

    m.def("list_devices", &Device::available_device_names);

    nb::class_<Device>(m, "Device")
        .def(nb::init<int, std::optional<std::string>>(),
             nb::arg("index") = -1, nb::arg("cache_path") = std::nullopt)
        .def("create_buffer", &Device::create_buffer,
             nb::arg("size_bytes"), nb::arg("storage_mode"),
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while Buffer is alive
        .def("compile",
             [](Device& d, const std::string& source, const std::string& function_name,
                BinaryArchive* archive, const std::vector<nb::tuple>& raw_constants) {
                 std::vector<FunctionConstantSpec> constants;
                 constants.reserve(raw_constants.size());
                 for (const auto& t : raw_constants) {
                     FunctionConstantSpec spec;
                     spec.has_index     = nb::cast<bool>(t[0]);
                     spec.index         = nb::cast<uint32_t>(t[1]);
                     spec.name          = nb::cast<std::string>(t[2]);
                     spec.explicit_type = nb::cast<uint32_t>(t[3]);
                     auto b             = nb::cast<nb::bytes>(t[4]);
                     spec.bytes.assign(
                         reinterpret_cast<const uint8_t*>(b.c_str()),
                         reinterpret_cast<const uint8_t*>(b.c_str()) + b.size());
                     spec.untyped_kind  = nb::cast<uint8_t>(t[5]);
                     spec.int_vals      = nb::cast<std::vector<int64_t>>(t[6]);
                     spec.float_vals    = nb::cast<std::vector<double>>(t[7]);
                     constants.push_back(std::move(spec));
                 }
                 return d.compile(source, function_name, archive, constants);
             },
             nb::arg("source"), nb::arg("function_name"),
             nb::arg("archive").none() = nullptr,
             nb::arg("constants") = std::vector<nb::tuple>{},
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while Pipeline is alive
        .def("max_threads_per_threadgroup",   &Device::max_threads_per_threadgroup)
        .def("max_threadgroup_memory_length", &Device::max_threadgroup_memory_length)
        .def("flush_cache", &Device::flush_cache, nb::arg("path") = std::nullopt)
        .def("create_binary_archive", &Device::create_binary_archive,
             nb::arg("path"),
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while BinaryArchive is alive
        .def_prop_ro("pipeline_cache_size", &Device::pipeline_cache_size)
        .def_prop_ro("pipeline_cache_path", &Device::pipeline_cache_path)
        .def("start_capture", &Device::start_capture, nb::arg("path") = std::nullopt)
        .def("stop_capture", &Device::stop_capture)
        // is_capturing() is a static method (MTLCaptureManager is a
        // process-wide singleton, not per-Device) -- def_static keeps it
        // callable both as Device.is_capturing() and off an instance
        // (self._dev.is_capturing()), the same as a Python staticmethod.
        .def_static("is_capturing", &Device::is_capturing)
        .def("create_capture_scope", &Device::create_capture_scope,
             nb::arg("label"), nb::arg("queue") = nullptr,
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>(),   // keep Device alive while CaptureScope is alive
             nb::keep_alive<0, 3>())   // ...and queue too, if given (a CaptureScope isn't
                                       // documented as retaining the queue it's scoped to)
        .def_prop_ro("mtl_ptr", [](const Device& d) {
            // The id<MTLDevice> handle itself -- raw, non-owning (this
            // Device's destructor still owns the real release()). For
            // handing to external native code (e.g. setting a CAMetalLayer's
            // .device to match, so a Texture from this Device can be blitted
            // into its drawable) -- see Buffer.mtl_ptr's docstring in
            // buffer.py for the same lifetime caveat: valid only as long as
            // this Device object is kept alive Python-side.
            return reinterpret_cast<uintptr_t>(d.mtl());
        })
        .def("create_texture", &Device::create_texture,
             nb::arg("dims"), nb::arg("pixel_format"),
             nb::arg("width"), nb::arg("height"), nb::arg("depth"),
             nb::arg("usage"), nb::arg("private_storage"),
             nb::arg("mipmap_levels") = 1,
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while Texture is alive
        .def("blit_upload_texture", &Device::blit_upload_texture,
             nb::arg("buf"), nb::arg("offset"), nb::arg("tex"),
             nb::arg("bytes_per_row"), nb::arg("bytes_per_image"), nb::arg("wait"),
             // Same rationale as Pipeline::run's GIL release above -- this
             // blocks on waitUntilCompleted() when wait=True.
             nb::call_guard<nb::gil_scoped_release>())
        .def("blit_upload_texture_region", &Device::blit_upload_texture_region,
             nb::arg("buf"), nb::arg("offset"), nb::arg("tex"),
             nb::arg("level"), nb::arg("origin"), nb::arg("size"),
             nb::arg("bytes_per_row"), nb::arg("bytes_per_image"), nb::arg("wait"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("blit_download_texture", &Device::blit_download_texture,
             nb::arg("tex"), nb::arg("buf"), nb::arg("offset"),
             nb::arg("bytes_per_row"), nb::arg("bytes_per_image"), nb::arg("wait"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("blit_download_texture_region", &Device::blit_download_texture_region,
             nb::arg("tex"), nb::arg("level"), nb::arg("origin"), nb::arg("size"),
             nb::arg("buf"), nb::arg("offset"),
             nb::arg("bytes_per_row"), nb::arg("bytes_per_image"), nb::arg("wait"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("optimize_texture_for_gpu_access", &Device::optimize_texture_for_gpu_access,
             nb::arg("tex"), nb::arg("wait"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("copy_texture", &Device::copy_texture,
             nb::arg("src"), nb::arg("dst"), nb::arg("wait"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("copy_texture_region", &Device::copy_texture_region,
             nb::arg("src"), nb::arg("src_level"), nb::arg("src_origin"), nb::arg("size"),
             nb::arg("dst"), nb::arg("dst_level"), nb::arg("dst_origin"), nb::arg("wait"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("copy_buffer", &Device::copy_buffer,
             nb::arg("src"), nb::arg("src_offset"), nb::arg("dst"), nb::arg("dst_offset"),
             nb::arg("size_bytes"), nb::arg("wait"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("fill_buffer", &Device::fill_buffer,
             nb::arg("buf"), nb::arg("value"), nb::arg("offset"),
             nb::arg("size_bytes"), nb::arg("wait"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("generate_mipmaps", &Device::generate_mipmaps,
             nb::arg("tex"), nb::arg("wait"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("synchronize_buffer", &Device::synchronize_buffer,
             nb::arg("buf"), nb::arg("wait"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("create_sampler", &Device::create_sampler,
             nb::arg("linear"), nb::arg("repeat"),
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while Sampler is alive
        .def("create_command_buffer", &Device::create_command_buffer,
             nb::arg("queue") = nullptr,
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>(),   // keep Device alive while CommandBuffer is alive
             nb::keep_alive<0, 2>(),   // ...and queue too, if given -- the returned
                                       // CommandBuffer's cmd_ is tied to queue's
                                       // MTL::CommandQueue for its whole lifetime,
                                       // same rationale as create_capture_scope's below
             // Blocks while the queue is at its limit of uncompleted command
             // buffers, which may need another Python thread to make progress
             // (e.g. one calling SharedEvent.signal()).
             nb::call_guard<nb::gil_scoped_release>())
        .def("create_heap", &Device::create_heap,
             nb::arg("size_bytes"), nb::arg("storage_mode"),
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while Heap is alive
        .def("create_queue", &Device::create_queue,
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while Queue is alive
        .def("create_event", &Device::create_event,
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while Event is alive
        .def("create_shared_event", &Device::create_shared_event,
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while SharedEvent is alive
        .def("create_shared_event_from_handle", &Device::create_shared_event_from_handle,
             nb::arg("handle"),
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while SharedEvent is alive
        .def("create_fence", &Device::create_fence,
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while Fence is alive
        .def("synchronize", &Device::synchronize,
             nb::arg("timeout_ms") = std::nullopt,
             nb::call_guard<nb::gil_scoped_release>())
        .def("_take_unreported_error", &Device::take_unreported_error)
        .def("_inject_error_for_testing", &Device::inject_error_for_testing,
             nb::arg("message"))
        .def("_fail_next_async_for_testing", &Device::fail_next_async_for_testing,
             nb::arg("reason"))
        .def("create_surface",
             [](Device& d, uintptr_t view_ptr, uint32_t pixel_format, uint32_t gravity,
                bool linear_filter, uint32_t colorspace, bool edr, bool display_sync,
                uint32_t max_drawables) {
                 return new Surface(&d, view_ptr, pixel_format, gravity, linear_filter,
                                    colorspace, edr, display_sync, max_drawables);
             },
             nb::arg("view_ptr"), nb::arg("pixel_format"), nb::arg("gravity"),
             nb::arg("linear_filter"), nb::arg("colorspace"), nb::arg("edr"),
             nb::arg("display_sync"), nb::arg("max_drawables"),
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Device alive while Surface is alive
        .def("mps", &Device::mps,
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>());  // keep Device alive while MPSImageFactory is alive

    nb::class_<Buffer>(m, "Buffer")
        .def_prop_ro("data_ptr", [](const Buffer& b) {
            return reinterpret_cast<uintptr_t>(b.contents_ptr());
        })
        .def_prop_ro("managed_data_ptr", [](const Buffer& b) {
            return reinterpret_cast<uintptr_t>(b.managed_contents_ptr());
        })
        .def("did_modify_range", &Buffer::did_modify_range,
             nb::arg("offset"), nb::arg("size_bytes"))
        .def_prop_ro("mtl_ptr", [](const Buffer& b) {
            // The id<MTLBuffer> handle itself (metal-cpp's MTL::Buffer* IS
            // the id, see csrc/mps/kernels.mm's bridge_device comment), not
            // contents_ptr() -- this is what DLPack's kDLMetal device type
            // expects in DLTensor.data (see _dlpack_capsule below).
            return reinterpret_cast<uintptr_t>(b.mtl());
        })
        .def_prop_ro("size_bytes", &Buffer::size_bytes)
        .def_prop_ro("storage_mode", &Buffer::storage_mode)
        .def("_dlpack_capsule", [](const Buffer& b, uint8_t dtype_code, uint8_t dtype_bits,
                                    std::vector<int64_t> shape) {
            // Backs Buffer.__dlpack__ (src/mtlpy/buffer.py) -- builds a
            // DLManagedTensor tagged kDLMetal, with DLTensor.data set to the
            // id<MTLBuffer> handle itself (verified zero-copy against MLX:
            // mx.asarray(buf, copy=False) reads/writes the same underlying
            // Metal allocation, no copy). Buffer.__dlpack__ already rejects a
            // non-Shared Buffer before ever reaching here (Private has no
            // CPU-visible memory to hand a consumer zero-copy, and Managed
            // needs an explicit synchronize DLPack consumers won't do), so
            // this can assume Shared storage unconditionally.
            //
            // Lifetime: retain()/release() the underlying MTL::Buffer
            // directly (independent of this C++ Buffer wrapper or the
            // Python object owning it) -- that's the only thing that
            // actually needs to outlive the exporting Buffer, and it's
            // exactly what keeps the shared allocation alive for as long as
            // the DLPack consumer holds it.
            // Only the shape array needs its own heap lifetime -- the
            // MTL::Buffer* is recoverable from dl_tensor.data itself (set
            // right below), so the deleter derives it from there instead of
            // duplicating it in a separate field.
            struct Ctx {
                std::vector<int64_t> shape;
            };
            auto* ctx = new Ctx{std::move(shape)};

            auto* tensor = new DLManagedTensor();
            tensor->dl_tensor.data       = reinterpret_cast<void*>(b.mtl()->retain());
            tensor->dl_tensor.device     = DLDevice{kDLMetal, 0};
            tensor->dl_tensor.ndim       = static_cast<int32_t>(ctx->shape.size());
            tensor->dl_tensor.dtype      = DLDataType{dtype_code, dtype_bits, 1};
            tensor->dl_tensor.shape      = ctx->shape.data();
            tensor->dl_tensor.strides    = nullptr;  // always C-contiguous (see buffer.py)
            tensor->dl_tensor.byte_offset = 0;
            tensor->manager_ctx = ctx;
            tensor->deleter = [](DLManagedTensor* self) {
                reinterpret_cast<MTL::Buffer*>(self->dl_tensor.data)->release();
                delete static_cast<Ctx*>(self->manager_ctx);
                delete self;
            };

            // Standard DLPack Python-capsule handoff: a consumer that takes
            // ownership renames the capsule "dltensor" -> "used_dltensor"
            // and calls tensor->deleter itself later (when its own imported
            // array is destroyed). If the capsule is instead dropped without
            // ever being consumed (still named "dltensor"), this destructor
            // must call the deleter itself so the retained MTL::Buffer isn't
            // leaked.
            //
            // nanobind's own nb::capsule only supports a void*-only cleanup
            // callback (no access to the PyObject* capsule itself), which
            // can't express the "was this renamed to used_dltensor?" check
            // below -- so this builds the raw CPython capsule directly
            // (exactly what nb::capsule would do internally anyway) and
            // hands the PyObject* to nb::steal, same as py::capsule did.
            PyObject* capsule = PyCapsule_New(tensor, "dltensor", [](PyObject* capsule) {
                if (PyCapsule_IsValid(capsule, "used_dltensor"))
                    return;
                auto* self = static_cast<DLManagedTensor*>(
                    PyCapsule_GetPointer(capsule, "dltensor"));
                if (self && self->deleter)
                    self->deleter(self);
            });
            if (!capsule) {
                // PyCapsule_New itself failed (allocation failure, or an
                // error already set) -- without this, the retain() just
                // taken above and both heap allocations would leak, since
                // nothing else owns them yet. Reuse the same deleter that
                // would otherwise run when the capsule is GC'd unconsumed.
                tensor->deleter(tensor);
                throw nb::python_error();
            }
            return nb::steal<nb::object>(capsule);
        }, nb::arg("dtype_code"), nb::arg("dtype_bits"), nb::arg("shape"));

    nb::class_<BinaryArchive>(m, "BinaryArchive")
        .def("save", &BinaryArchive::save, nb::arg("path") = "");

    nb::class_<CaptureScope>(m, "CaptureScope")
        .def("begin_scope", &CaptureScope::begin_scope)
        .def("end_scope", &CaptureScope::end_scope);

    nb::class_<Heap>(m, "Heap")
        .def("new_buffer", &Heap::new_buffer,
             nb::arg("size_bytes"),
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Heap alive while Buffer is alive
        .def("new_texture", &Heap::new_texture,
             nb::arg("dims"), nb::arg("pixel_format"),
             nb::arg("width"), nb::arg("height"), nb::arg("depth"),
             nb::arg("usage"), nb::arg("mipmap_levels") = 1,
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())   // keep Heap alive while Texture is alive
        .def_prop_ro("size", &Heap::size)
        .def_prop_ro("used_size", &Heap::used_size)
        .def_prop_ro("storage_mode", &Heap::storage_mode);

    nb::class_<Texture>(m, "Texture")
        .def("upload", [](Texture& t, nb::object data, size_t bytes_per_row, size_t bytes_per_image) {
            // No py::buffer/buffer_info equivalent in nanobind (its answer
            // to buffer-protocol interop is nb::ndarray<>, which negotiates
            // shape/dtype we don't need here -- Texture::upload just wants a
            // raw pointer, treated as bytes_per_row/bytes_per_image-packed
            // data the Python side already computed). Going straight to the
            // CPython buffer protocol C API is simpler than either: this
            // codebase's own upload() (src/mtlpy/texture.py) always passes
            // np.ascontiguousarray(...) first, so PyBUF_SIMPLE (contiguous,
            // no strides/format needed) always succeeds in practice.
            Py_buffer view;
            if (PyObject_GetBuffer(data.ptr(), &view, PyBUF_SIMPLE) != 0)
                throw nb::python_error();
            struct BufGuard {
                Py_buffer* v;
                ~BufGuard() { PyBuffer_Release(v); }
            } guard{&view};
            t.upload(view.buf, bytes_per_row, bytes_per_image);
        }, nb::arg("data"), nb::arg("bytes_per_row"), nb::arg("bytes_per_image"))
        .def("download", [](const Texture& t, size_t nbytes, size_t bytes_per_row, size_t bytes_per_image) {
            // PyBytes_FromStringAndSize(nullptr, n) allocates an n-byte
            // bytes object *without* zero-filling or copying into it --
            // unlike building a std::string (zero-init) and then handing it
            // to nb::bytes (a second full copy), this touches the payload
            // exactly once, via getBytes() writing straight into the
            // PyBytesObject's own storage. Wrap it in nb::bytes immediately
            // so it's exception-safe if t.download() throws.
            PyObject* obj = PyBytes_FromStringAndSize(nullptr, (Py_ssize_t)nbytes);
            if (!obj)
                throw nb::python_error();
            nb::bytes result = nb::steal<nb::bytes>(obj);
            char* buf = PyBytes_AsString(obj);
            if (!buf)
                throw nb::python_error();
            t.download(buf, bytes_per_row, bytes_per_image);
            return result;
        }, nb::arg("nbytes"), nb::arg("bytes_per_row"), nb::arg("bytes_per_image"))
        .def_prop_ro("width",              &Texture::width)
        .def_prop_ro("height",             &Texture::height)
        .def_prop_ro("depth",              &Texture::depth)
        .def_prop_ro("dims",               &Texture::dims)
        .def_prop_ro("mipmap_level_count", &Texture::mipmap_level_count)
        .def_prop_ro("is_private",         &Texture::is_private)
        .def("new_view", &Texture::new_view,
             nb::arg("pixel_format"), nb::arg("level_start"), nb::arg("level_count"),
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>())
        .def_prop_ro("mtl_ptr", [](const Texture& t) {
            // The id<MTLTexture> handle itself -- raw, non-owning (this
            // Texture's destructor still owns the real release()). Unlike
            // Buffer's DLPack export, there's no automatic cross-library
            // lifetime management here (no retain tied to a capsule
            // deleter) -- see Texture.mtl_ptr's docstring in texture.py for
            // what that means for callers.
            return reinterpret_cast<uintptr_t>(t.mtl());
        });

    nb::class_<Sampler>(m, "Sampler");

    nb::class_<Queue>(m, "Queue")
        .def_prop_ro("mtl_ptr", [](const Queue& q) {
            // Same raw-pointer, non-owning convention as Device.mtl_ptr/
            // Buffer.mtl_ptr -- valid only as long as this Queue is alive.
            return reinterpret_cast<uintptr_t>(q.mtl());
        })
        .def("synchronize", &Queue::synchronize,
             nb::arg("timeout_ms") = std::nullopt,
             nb::call_guard<nb::gil_scoped_release>())
        .def("_take_unreported_error", &Queue::take_unreported_error)
        .def("_inject_error_for_testing", &Queue::inject_error_for_testing,
             nb::arg("message"))
        .def("_fail_next_async_for_testing", &Queue::fail_next_async_for_testing,
             nb::arg("reason"));

    nb::class_<Fence>(m, "Fence")
        .def_prop_ro("mtl_ptr", [](const Fence& f) {
            return reinterpret_cast<uintptr_t>(f.mtl());
        });

    nb::class_<Event>(m, "Event")
        .def_prop_ro("mtl_ptr", [](const Event& e) {
            return reinterpret_cast<uintptr_t>(e.mtl());
        });

    nb::class_<SharedEventHandle>(m, "SharedEventHandle");

    nb::class_<SharedEvent, Event>(m, "SharedEvent")
        .def("signal", &SharedEvent::signal, nb::arg("value"))
        .def_prop_ro("signaled_value", &SharedEvent::signaled_value)
        .def("wait", &SharedEvent::wait,
             nb::arg("value"), nb::arg("timeout_ms"),
             // Blocks the calling thread on Metal's own condition variable
             // (waitUntilSignaledValue) -- same rationale as CommandBuffer::
             // commit(wait=True) for releasing the GIL around a blocking call.
             nb::call_guard<nb::gil_scoped_release>())
        .def("new_shared_event_handle", &SharedEvent::new_shared_event_handle,
             nb::rv_policy::take_ownership);

    nb::class_<CommandBuffer>(m, "CommandBuffer")
        .def("commit", &CommandBuffer::commit,
             nb::arg("wait") = true,
             // Same rationale as Pipeline::run's GIL release below -- this
             // blocks on waitUntilCompleted() when wait=True.
             nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("committed", &CommandBuffer::committed)
        .def("_mark_failed", &CommandBuffer::mark_failed)
        .def("encode_wait_for_event", &CommandBuffer::encode_wait_for_event,
             // No keep_alive on event here or below: CommandBuffer retains the
             // MTL::Event natively until the GPU has finished with it, which
             // also covers this wrapper being dropped right after
             // commit(wait=False) -- a Python-side keep_alive wouldn't.
             nb::arg("event"), nb::arg("value"),
             // Takes the same lock commit(wait=True) holds in another thread
             // for the whole GPU round trip: waiting for it with the GIL held
             // would stop every other thread too, including one the GPU work
             // itself depends on (e.g. to call SharedEvent.signal()).
             nb::call_guard<nb::gil_scoped_release>())
        .def("encode_signal_event", &CommandBuffer::encode_signal_event,
             nb::arg("event"), nb::arg("value"),
             nb::call_guard<nb::gil_scoped_release>());  // same as above

    nb::class_<Pipeline>(m, "Pipeline")
        .def("run", &Pipeline::run,
             nb::arg("buffers"), nb::arg("textures"), nb::arg("samplers"),
             nb::arg("grid"), nb::arg("wait") = true,
             nb::arg("command_buffer") = nullptr,
             nb::arg("threadgroup") = std::nullopt,
             nb::arg("wait_fences") = std::vector<Fence*>{},
             nb::arg("signal_fences") = std::vector<Fence*>{},
             nb::arg("threadgroup_memory") = std::vector<std::pair<uint32_t, size_t>>{},
             // Pipeline::run touches only raw C++/Metal state after argument
             // conversion (no PyObject* access), so it's safe to release the
             // GIL for the whole call -- otherwise a wait=True dispatch fully
             // blocks every other Python thread for the entire GPU round
             // trip (confirmed: a background thread made ~zero progress
             // during the call, not just some).
             //
             // No keep_alive on the fence lists: Pipeline::run retains each
             // MTL::Fence natively until the GPU has finished with it. (A
             // keep_alive<Pipeline, list> would pin the lists, which are new
             // on every call, for the Pipeline's lifetime -- and nanobind
             // scans all of a nurse's previous patients on each call.)
             nb::call_guard<nb::gil_scoped_release>())
        .def("thread_execution_width",           &Pipeline::thread_execution_width)
        .def("max_threads_per_threadgroup",      &Pipeline::max_threads_per_threadgroup)
        .def("static_threadgroup_memory_length", &Pipeline::static_threadgroup_memory_length);

    nb::class_<Surface>(m, "Surface")
        // present() never touches AppKit, so it can drop the GIL --
        // nextDrawable can block for up to a frame (or 1s when occluded).
        .def("present", &Surface::present,
             nb::arg("src"), nb::arg("wait") = false,
             nb::arg("wait_event").none() = nullptr, nb::arg("wait_value") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        // Can block in nextDrawable like present(). The Frame keeps the
        // Surface alive (it's only valid to present on its own Surface).
        .def("next_frame", &Surface::next_frame,
             nb::arg("width") = 0, nb::arg("height") = 0,
             nb::rv_policy::take_ownership,
             nb::keep_alive<0, 1>(),
             nb::call_guard<nb::gil_scoped_release>())
        .def("present_frame", &Surface::present_frame,
             nb::arg("frame"), nb::arg("wait") = false,
             nb::arg("wait_event").none() = nullptr, nb::arg("wait_value") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("update_layout", &Surface::update_layout)
        .def("close",         &Surface::close)
        .def_prop_ro("closed",          &Surface::closed)
        .def_prop_ro("pixel_format",    &Surface::pixel_format)
        .def_prop_ro("last_present_gpu_time", &Surface::last_present_gpu_time)
        .def_prop_ro("view_width",      &Surface::view_width)
        .def_prop_ro("view_height",     &Surface::view_height)
        .def_prop_ro("drawable_width",  &Surface::drawable_width)
        .def_prop_ro("drawable_height", &Surface::drawable_height);

    nb::class_<Frame>(m, "Frame")
        // No keep_alive back to the Frame: a lingering Texture wrapper must
        // not pin the drawable (that would starve the layer's pool).
        .def("texture", &Frame::texture, nb::rv_policy::take_ownership)
        .def_prop_ro("width",        &Frame::width)
        .def_prop_ro("height",       &Frame::height)
        .def_prop_ro("pixel_format", &Frame::pixel_format)
        .def_prop_ro("presented",    &Frame::presented);

    nb::class_<MPSImageFactory>(m, "MPSImageFactory")
        .def("gaussian_blur", &MPSImageFactory::gaussian_blur,
             nb::arg("sigma"), nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("box_blur", &MPSImageFactory::box_blur,
             nb::arg("kernel_width"), nb::arg("kernel_height"), nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("tent_blur", &MPSImageFactory::tent_blur,
             nb::arg("kernel_width"), nb::arg("kernel_height"), nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("sobel", &MPSImageFactory::sobel,
             nb::arg("color_transform") = std::nullopt, nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("laplacian", &MPSImageFactory::laplacian,
             nb::arg("bias") = 0.0f, nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("median", &MPSImageFactory::median,
             nb::arg("kernel_diameter"), nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("area_max", &MPSImageFactory::area_max,
             nb::arg("kernel_width"), nb::arg("kernel_height"), nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("area_min", &MPSImageFactory::area_min,
             nb::arg("kernel_width"), nb::arg("kernel_height"), nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("dilate", &MPSImageFactory::dilate,
             nb::arg("kernel_width"), nb::arg("kernel_height"), nb::arg("values"),
             nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("erode", &MPSImageFactory::erode,
             nb::arg("kernel_width"), nb::arg("kernel_height"), nb::arg("values"),
             nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("threshold_binary", &MPSImageFactory::threshold_binary,
             nb::arg("threshold_value"), nb::arg("maximum_value"),
             nb::arg("color_transform") = std::nullopt, nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("threshold_binary_inverse", &MPSImageFactory::threshold_binary_inverse,
             nb::arg("threshold_value"), nb::arg("maximum_value"),
             nb::arg("color_transform") = std::nullopt, nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("threshold_truncate", &MPSImageFactory::threshold_truncate,
             nb::arg("threshold_value"),
             nb::arg("color_transform") = std::nullopt, nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("threshold_to_zero", &MPSImageFactory::threshold_to_zero,
             nb::arg("threshold_value"),
             nb::arg("color_transform") = std::nullopt, nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("threshold_to_zero_inverse", &MPSImageFactory::threshold_to_zero_inverse,
             nb::arg("threshold_value"),
             nb::arg("color_transform") = std::nullopt, nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("convolution", &MPSImageFactory::convolution,
             nb::arg("kernel_width"), nb::arg("kernel_height"), nb::arg("weights"),
             nb::arg("bias") = 0.0f, nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("lanczos_scale", &MPSImageFactory::lanczos_scale,
             nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("bilinear_scale", &MPSImageFactory::bilinear_scale,
             nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("integral", &MPSImageFactory::integral,
             nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("integral_of_squares", &MPSImageFactory::integral_of_squares,
             nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("euclidean_distance_transform", &MPSImageFactory::euclidean_distance_transform,
             nb::arg("search_limit_radius") = std::nullopt, nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("transpose", &MPSImageFactory::transpose,
             nb::arg("edge_mode") = 0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("statistics_mean_and_variance", &MPSImageFactory::statistics_mean_and_variance,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("statistics_min_and_max", &MPSImageFactory::statistics_min_and_max,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("reduce_row", &MPSImageFactory::reduce_row,
             nb::arg("reduce_op"),
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("reduce_column", &MPSImageFactory::reduce_column,
             nb::arg("reduce_op"),
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("histogram", &MPSImageFactory::histogram,
             nb::arg("num_bins"), nb::arg("include_alpha"),
             nb::arg("min_value"), nb::arg("max_value"),
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("histogram_equalization", &MPSImageFactory::histogram_equalization,
             nb::arg("num_bins"), nb::arg("include_alpha"),
             nb::arg("min_value"), nb::arg("max_value"),
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("guided_filter", &MPSImageFactory::guided_filter,
             nb::arg("kernel_diameter"), nb::arg("epsilon"),
             nb::arg("reconstruct_scale"), nb::arg("reconstruct_offset"),
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("matmul", &MPSImageFactory::matmul,
             nb::arg("M"), nb::arg("N"), nb::arg("K"),
             nb::arg("transpose_left") = false, nb::arg("transpose_right") = false,
             nb::arg("alpha") = 1.0, nb::arg("beta") = 0.0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("matvec", &MPSImageFactory::matvec,
             nb::arg("rows"), nb::arg("cols"), nb::arg("transpose") = false,
             nb::arg("alpha") = 1.0, nb::arg("beta") = 0.0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("top_k", &MPSImageFactory::top_k,
             nb::arg("k"),
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("random", &MPSImageFactory::random,
             nb::arg("distribution"), nb::arg("dtype"), nb::arg("seed"),
             nb::arg("low"), nb::arg("high"), nb::arg("mean"), nb::arg("stddev"),
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("lu_solve", &MPSImageFactory::lu_solve,
             nb::arg("order"), nb::arg("nrhs"), nb::arg("transpose") = false,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("cholesky_solve", &MPSImageFactory::cholesky_solve,
             nb::arg("order"), nb::arg("nrhs"), nb::arg("lower") = true,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("triangular_solve", &MPSImageFactory::triangular_solve,
             nb::arg("order"), nb::arg("nrhs"),
             nb::arg("upper") = false, nb::arg("transpose") = false,
             nb::arg("unit") = false, nb::arg("right") = false, nb::arg("alpha") = 1.0,
             nb::rv_policy::take_ownership, nb::keep_alive<0, 1>());

    nb::class_<MPSImageOp>(m, "MPSImageOp")
        .def("run", &MPSImageOp::run,
             nb::arg("src"), nb::arg("dst"), nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>())
        .def_prop_rw("edge_mode", &MPSImageOp::edge_mode, &MPSImageOp::set_edge_mode);

    nb::class_<MPSHistogram>(m, "MPSHistogram")
        .def("required_size", &MPSHistogram::required_size, nb::arg("src"))
        .def("run", &MPSHistogram::run,
             nb::arg("src"), nb::arg("dst"), nb::arg("offset") = 0, nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<MPSHistogramEqualization>(m, "MPSHistogramEqualization")
        .def("required_size", &MPSHistogramEqualization::required_size, nb::arg("src"))
        .def("run", &MPSHistogramEqualization::run,
             nb::arg("src"), nb::arg("dst"),
             nb::arg("histogram_buf").none() = nullptr,
             nb::arg("offset") = 0, nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<MPSGuidedFilter>(m, "MPSGuidedFilter")
        .def("run", &MPSGuidedFilter::run,
             nb::arg("src"), nb::arg("guide"), nb::arg("dst"),
             nb::arg("weights").none() = nullptr,
             nb::arg("single_channel_src") = true, nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<MPSMatrixMul>(m, "MPSMatrixMul")
        .def("run", &MPSMatrixMul::run,
             nb::arg("a"), nb::arg("b"), nb::arg("out"),
             nb::arg("dtype"), nb::arg("batch_size") = 1, nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<MPSMatrixVecMul>(m, "MPSMatrixVecMul")
        .def("run", &MPSMatrixVecMul::run,
             nb::arg("a"), nb::arg("x"), nb::arg("out"),
             nb::arg("dtype"), nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<MPSMatrixTopK>(m, "MPSMatrixTopK")
        .def("run", &MPSMatrixTopK::run,
             nb::arg("src"), nb::arg("values"), nb::arg("indices"),
             nb::arg("rows"), nb::arg("cols"), nb::arg("batch_size") = 1,
             nb::arg("dtype") = 0, nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<MPSMatrixRandom>(m, "MPSMatrixRandom")
        .def("run", &MPSMatrixRandom::run,
             nb::arg("dst"), nb::arg("count"), nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<MPSMatrixLUSolve>(m, "MPSMatrixLUSolve")
        .def("run", &MPSMatrixLUSolve::run,
             nb::arg("a"), nb::arg("b"), nb::arg("x"),
             nb::arg("dtype"), nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<MPSMatrixCholeskySolve>(m, "MPSMatrixCholeskySolve")
        .def("run", &MPSMatrixCholeskySolve::run,
             nb::arg("a"), nb::arg("b"), nb::arg("x"),
             nb::arg("dtype"), nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<MPSMatrixTriangularSolve>(m, "MPSMatrixTriangularSolve")
        .def("run", &MPSMatrixTriangularSolve::run,
             nb::arg("a"), nb::arg("b"), nb::arg("x"),
             nb::arg("dtype"), nb::arg("wait") = true,
             nb::call_guard<nb::gil_scoped_release>());
}
