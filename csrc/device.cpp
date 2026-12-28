#include "device.h"
#include "binary_archive.h"
#include "buffer.h"
#include "capture.h"
#include "command_buffer.h"
#include "event.h"
#include "fence.h"
#include "heap.h"
#include "metal_error.h"
#include "mps/factory.h"
#include "pipeline.h"
#include "pipeline_cache.h"
#include "pool_guard.h"
#include "queue.h"
#include "queue_state.h"
#include "sampler.h"
#include "texture.h"
#include <filesystem>
#include <functional>
#include <stdexcept>

namespace mtlpy {

namespace {

// Shared by every blit-only Device method below (blit_upload_texture,
// optimize_texture_for_gpu_access, copy_texture, copy_buffer): encode takes
// the one call as a lambda, error_context labels which operation failed if it does.
void run_blit(MTL::CommandQueue* queue,
              const std::shared_ptr<QueueState>& queue_state,
              bool wait,
              const std::function<void(MTL::BlitCommandEncoder*)>& encode,
              const char* error_context) {
    PoolGuard guard;

    // Surface any stored async GPU error on this queue BEFORE submitting new work.
    queue_state->throw_if_error();

    auto* cmd = queue->commandBuffer();
    if (!cmd)
        throw std::runtime_error("Failed to create Metal command buffer");

    auto* blit = cmd->blitCommandEncoder();
    if (!blit)
        throw std::runtime_error("Failed to create Metal blit command encoder");

    struct BlitEndGuard {
        MTL::BlitCommandEncoder* enc;
        bool ended = false;
        void end() { enc->endEncoding(); ended = true; }
        ~BlitEndGuard() { if (!ended) enc->endEncoding(); }
    } blit_guard{blit};

    encode(blit);
    blit_guard.end();

    if (!wait) {
        queue_state->commit_async(cmd, error_context);
        return;
    }

    const uint64_t prior = queue_state->latest_active_seq();
    cmd->commit();
    cmd->waitUntilCompleted();
    if (prior > 0)
        queue_state->wait_until_seq(prior);
    queue_state->throw_if_error();
    throw_if_command_buffer_error(cmd, error_context);
}

void validate_texture_region(const Texture* tex, uint32_t level,
                             const std::array<uint32_t, 3>& origin,
                             const std::array<uint32_t, 3>& size,
                             const char* role) {
    const uint32_t levels = tex->mipmap_level_count();
    if (level >= levels) {
        throw std::invalid_argument(
            std::string(role) + " level " + std::to_string(level) +
            " out of range for texture with " + std::to_string(levels) + " level(s)");
    }
    const uint32_t mip_w = std::max(1u, tex->width()  >> level);
    const uint32_t mip_h = tex->dims() >= 2 ? std::max(1u, tex->height() >> level) : 1u;
    const uint32_t mip_d = tex->dims() >= 3 ? std::max(1u, tex->depth()  >> level) : 1u;
    if (size[0] == 0 || size[1] == 0 || size[2] == 0) {
        throw std::invalid_argument(
            std::string(role) + " region size dimensions must all be >= 1");
    }
    if (origin[0] > mip_w || size[0] > mip_w - origin[0] ||
        origin[1] > mip_h || size[1] > mip_h - origin[1] ||
        origin[2] > mip_d || size[2] > mip_d - origin[2]) {
        throw std::invalid_argument(
            std::string(role) + " region origin+size exceeds mip level " +
            std::to_string(level) + " dimensions (" +
            std::to_string(mip_w) + "x" + std::to_string(mip_h) + "x" + std::to_string(mip_d) + ")");
    }
}

} // namespace

Device::Device(int index, const std::optional<std::string>& cache_path) {
    PoolGuard guard;
    if (index < 0) {
        device_ = MTL::CreateSystemDefaultDevice();
    } else {
        // CopyAllDevices() returns +1-owned array whose elements it retains
        // only for its own lifetime -- explicitly retain the one we're
        // keeping before releasing the array, standard manual-refcounting
        // pattern for Cocoa "copy" APIs.
        auto* all = MTL::CopyAllDevices();
        if (!all || (NS::UInteger)index >= all->count()) {
            if (all)
                all->release();
            throw std::runtime_error(
                "GPU index " + std::to_string(index) + " out of range "
                "(see mtlpy.list_devices() for available GPUs)");
        }
        device_ = all->object<MTL::Device>((NS::UInteger)index);
        device_->retain();
        all->release();
    }
    if (!device_)
        throw std::runtime_error("No Metal-capable device found");

    queue_ = device_->newCommandQueue();
    if (!queue_) {
        device_->release();
        throw std::runtime_error("Failed to create Metal command queue");
    }

    try {
        cache_ = new PipelineCache(device_, cache_path);
        queues_ = std::make_shared<DeviceQueues>(std::make_shared<QueueState>());
    } catch (...) {  // e.g. no permission to look at cache_path
        delete cache_;
        queue_->release();
        device_->release();
        throw;
    }
}

Device::~Device() {
    PoolGuard guard;
    delete cache_;
    queue_->release();
    device_->release();
}

Buffer* Device::create_buffer(size_t size_bytes, uint32_t storage_mode) {
    return new Buffer(device_, size_bytes, storage_mode);
}

Heap* Device::create_heap(size_t size_bytes, uint32_t storage_mode) {
    return new Heap(device_, size_bytes, storage_mode);
}

Pipeline* Device::compile(const std::string& source, const std::string& function_name,
                           BinaryArchive* archive,
                           const std::vector<FunctionConstantSpec>& constants) {
    auto cached = cache_->get_or_create(device_, source, function_name,
                                         archive ? archive->mtl() : nullptr,
                                         constants);
    return new Pipeline(cached.state, queue_, queues_->default_queue(), function_name,
                         cached.required_buffer_count,
                         cached.required_texture_count, cached.required_sampler_count,
                         cached.required_threadgroup_memory_mask,
                         cached.required_threadgroup_memory_min_bytes,
                         (size_t)device_->maxThreadgroupMemoryLength());
}

Texture* Device::create_texture(uint32_t dims, uint32_t pixel_format,
                                 uint32_t width, uint32_t height, uint32_t depth,
                                 uint32_t usage, bool private_storage,
                                 uint32_t mipmap_levels) {
    return new Texture(device_, dims, pixel_format, width, height, depth,
                       usage, private_storage, mipmap_levels);
}

void Device::blit_upload_texture(Buffer* buf, size_t offset, Texture* tex,
                                  size_t bytes_per_row, size_t bytes_per_image, bool wait) {
    std::array<uint32_t, 3> size{
        tex->width(),
        tex->dims() >= 2 ? tex->height() : 1u,
        tex->dims() >= 3 ? tex->depth()  : 1u,
    };
    blit_upload_texture_region(buf, offset, tex, 0, {0, 0, 0}, size,
                               bytes_per_row, bytes_per_image, wait);
}

void Device::blit_upload_texture_region(Buffer* buf, size_t offset, Texture* tex,
                                        uint32_t level, std::array<uint32_t, 3> origin,
                                        std::array<uint32_t, 3> size,
                                        size_t bytes_per_row, size_t bytes_per_image, bool wait) {
    validate_texture_region(tex, level, origin, size, "blit_upload_texture");
    if (offset > buf->size_bytes())
        throw std::invalid_argument("blit_upload_texture: offset exceeds source buffer size");
    if (tex->dims() >= 2 && bytes_per_row > 0 && size[0] > 0) {
        const size_t bpp = bytes_per_row / size[0];
        if (bpp > 0 && (offset % bpp) != 0)
            throw std::invalid_argument(
                "blit_upload_texture: offset must be a multiple of texture bytes-per-texel (" +
                std::to_string(bpp) + " bytes)");
    }
    MTL::Origin mtl_origin = MTL::Origin::Make(origin[0], origin[1], origin[2]);
    MTL::Size   mtl_size   = MTL::Size::Make(size[0], size[1], size[2]);
    run_blit(queue_, queues_->default_queue(), wait, [&](MTL::BlitCommandEncoder* blit) {
        blit->copyFromBuffer(buf->mtl(), offset, bytes_per_row, bytes_per_image, mtl_size,
                              tex->mtl(), /*destinationSlice=*/0, /*destinationLevel=*/level,
                              mtl_origin);
    }, "GPU blit upload");
}

void Device::blit_download_texture(Texture* tex, Buffer* buf, size_t offset,
                                    size_t bytes_per_row, size_t bytes_per_image, bool wait) {
    std::array<uint32_t, 3> size{
        tex->width(),
        tex->dims() >= 2 ? tex->height() : 1u,
        tex->dims() >= 3 ? tex->depth()  : 1u,
    };
    blit_download_texture_region(tex, 0, {0, 0, 0}, size, buf, offset,
                                 bytes_per_row, bytes_per_image, wait);
}

void Device::blit_download_texture_region(Texture* tex, uint32_t level,
                                          std::array<uint32_t, 3> origin,
                                          std::array<uint32_t, 3> size,
                                          Buffer* buf, size_t offset,
                                          size_t bytes_per_row, size_t bytes_per_image, bool wait) {
    validate_texture_region(tex, level, origin, size, "blit_download_texture");
    if (offset > buf->size_bytes())
        throw std::invalid_argument("blit_download_texture: offset exceeds destination buffer size");
    if (tex->dims() >= 2 && bytes_per_row > 0 && size[0] > 0) {
        const size_t bpp = bytes_per_row / size[0];
        if (bpp > 0 && (offset % bpp) != 0)
            throw std::invalid_argument(
                "blit_download_texture: offset must be a multiple of texture bytes-per-texel (" +
                std::to_string(bpp) + " bytes)");
    }
    MTL::Origin mtl_origin = MTL::Origin::Make(origin[0], origin[1], origin[2]);
    MTL::Size   mtl_size   = MTL::Size::Make(size[0], size[1], size[2]);
    run_blit(queue_, queues_->default_queue(), wait, [&](MTL::BlitCommandEncoder* blit) {
        blit->copyFromTexture(tex->mtl(), /*sourceSlice=*/0, /*sourceLevel=*/level,
                               mtl_origin, mtl_size,
                               buf->mtl(), offset, bytes_per_row, bytes_per_image);
    }, "GPU blit download");
}

void Device::optimize_texture_for_gpu_access(Texture* tex, bool wait) {
    run_blit(queue_, queues_->default_queue(), wait, [&](MTL::BlitCommandEncoder* blit) {
        blit->optimizeContentsForGPUAccess(tex->mtl());
    }, "GPU texture optimization");
}

void Device::copy_texture(Texture* src, Texture* dst, bool wait) {
    run_blit(queue_, queues_->default_queue(), wait, [&](MTL::BlitCommandEncoder* blit) {
        blit->copyFromTexture(src->mtl(), dst->mtl());
    }, "GPU texture-to-texture copy");
}

void Device::copy_texture_region(Texture* src, uint32_t src_level,
                                 std::array<uint32_t, 3> src_origin,
                                 std::array<uint32_t, 3> size,
                                 Texture* dst, uint32_t dst_level,
                                 std::array<uint32_t, 3> dst_origin,
                                 bool wait) {
    validate_texture_region(src, src_level, src_origin, size, "copy_texture source");
    validate_texture_region(dst, dst_level, dst_origin, size, "copy_texture destination");
    MTL::Origin s_orig = MTL::Origin::Make(src_origin[0], src_origin[1], src_origin[2]);
    MTL::Origin d_orig = MTL::Origin::Make(dst_origin[0], dst_origin[1], dst_origin[2]);
    MTL::Size   mtl_sz = MTL::Size::Make(size[0], size[1], size[2]);
    run_blit(queue_, queues_->default_queue(), wait, [&](MTL::BlitCommandEncoder* blit) {
        blit->copyFromTexture(src->mtl(), /*sourceSlice=*/0, /*sourceLevel=*/src_level,
                              s_orig, mtl_sz,
                              dst->mtl(), /*destinationSlice=*/0, /*destinationLevel=*/dst_level,
                              d_orig);
    }, "GPU texture region copy");
}

void Device::copy_buffer(Buffer* src, size_t src_offset, Buffer* dst, size_t dst_offset,
                          size_t size_bytes, bool wait) {
    // Overflow-safe bounds check so bad offsets/sizes raise a catchable error
    // rather than aborting inside Metal's validation layer.
    if (src_offset > src->size_bytes() || size_bytes > src->size_bytes() - src_offset)
        throw std::runtime_error(
            "copy_buffer: src_offset + size_bytes exceeds source buffer's size_bytes");
    if (dst_offset > dst->size_bytes() || size_bytes > dst->size_bytes() - dst_offset)
        throw std::runtime_error(
            "copy_buffer: dst_offset + size_bytes exceeds destination buffer's size_bytes");
    if (size_bytes == 0) {
        queues_->default_queue()->throw_if_error();
        return;
    }
    if (!device_->supportsFamily(MTL::GPUFamilyApple1) &&
        ((src_offset % 4) != 0 || (dst_offset % 4) != 0 || (size_bytes % 4) != 0)) {
        throw std::invalid_argument(
            "copy_buffer: src_offset, dst_offset, and size_bytes must be multiples of 4 bytes "
            "on non-Apple GPUs");
    }
    run_blit(queue_, queues_->default_queue(), wait, [&](MTL::BlitCommandEncoder* blit) {
        blit->copyFromBuffer(src->mtl(), src_offset, dst->mtl(), dst_offset, size_bytes);
    }, "GPU buffer-to-buffer copy");
}

void Device::fill_buffer(Buffer* buf, uint8_t value, size_t offset, size_t size_bytes, bool wait) {
    if (offset > buf->size_bytes() || size_bytes > buf->size_bytes() - offset)
        throw std::invalid_argument(
            "fill_buffer: offset + size_bytes exceeds buffer's size_bytes");
    if (size_bytes == 0) {
        queues_->default_queue()->throw_if_error();
        return;
    }
    if (!device_->supportsFamily(MTL::GPUFamilyApple1) &&
        ((offset % 4) != 0 || (size_bytes % 4) != 0)) {
        throw std::invalid_argument(
            "fill_buffer: offset and size_bytes must be multiples of 4 bytes on non-Apple GPUs");
    }
    run_blit(queue_, queues_->default_queue(), wait, [&](MTL::BlitCommandEncoder* blit) {
        blit->fillBuffer(buf->mtl(), NS::Range::Make(offset, size_bytes), value);
    }, "GPU buffer fill");
}

void Device::generate_mipmaps(Texture* tex, bool wait) {
    if (tex->mipmap_level_count() <= 1)
        throw std::invalid_argument(
            "generate_mipmaps requires a texture with mipmap_level_count > 1 "
            "(create with mipmapped=True or mipmap_levels > 1)");
    run_blit(queue_, queues_->default_queue(), wait, [&](MTL::BlitCommandEncoder* blit) {
        blit->generateMipmaps(tex->mtl());
    }, "GPU generate mipmaps");
}

void Device::synchronize_buffer(Buffer* buf, bool wait) {
    if (buf->storage_mode() != MTL::StorageModeManaged) {
        queues_->default_queue()->throw_if_error();
        return;
    }
    run_blit(queue_, queues_->default_queue(), wait, [&](MTL::BlitCommandEncoder* blit) {
        blit->synchronizeResource(buf->mtl());
    }, "GPU synchronize managed resource");
}

Sampler* Device::create_sampler(bool linear, bool repeat) {
    return new Sampler(device_, linear, repeat);
}

CommandBuffer* Device::create_command_buffer(Queue* queue) {
    return new CommandBuffer(queue ? queue->mtl() : queue_,
                             queue ? queue->state() : queues_->default_queue());
}

Queue* Device::create_queue() {
    PoolGuard guard;
    auto* q = device_->newCommandQueue();
    if (!q)
        throw std::runtime_error("Failed to create Metal command queue");
    auto state = std::make_shared<QueueState>();
    queues_->register_secondary(state);
    return new Queue(q, std::move(state));
}

Event* Device::create_event() {
    return new Event(device_);
}

SharedEvent* Device::create_shared_event() {
    return new SharedEvent(device_, queues_);
}

SharedEvent* Device::create_shared_event_from_handle(SharedEventHandle* handle) {
    return new SharedEvent(device_, handle, queues_);
}

Fence* Device::create_fence() {
    return new Fence(device_);
}

BinaryArchive* Device::create_binary_archive(const std::optional<std::string>& path) {
    return new BinaryArchive(device_, path.has_value() ? *path : "");
}

size_t Device::pipeline_cache_size() const {
    return cache_->size();
}

const std::string& Device::pipeline_cache_path() const {
    return cache_->path();
}

uint32_t Device::max_threads_per_threadgroup() const {
    return (uint32_t)device_->maxThreadsPerThreadgroup().width;
}

size_t Device::max_threadgroup_memory_length() const {
    return (size_t)device_->maxThreadgroupMemoryLength();
}

void Device::flush_cache(const std::optional<std::string>& path) {
    cache_->flush(path);
}

void Device::start_capture(const std::optional<std::string>& path) {
    PoolGuard guard;
    auto* manager = MTL::CaptureManager::sharedCaptureManager();

    if (path) {
        // Same convention as BinaryArchive::save() / PipelineCache's default
        // archive path -- an output path in a not-yet-existing directory
        // should work transparently, not fail with a raw Metal NSError.
        std::error_code ec;
        std::filesystem::create_directories(
            std::filesystem::path(*path).parent_path(), ec);

        auto* descriptor = MTL::CaptureDescriptor::alloc()->init();
        descriptor->setCaptureObject(device_);
        descriptor->setDestination(MTL::CaptureDestinationGPUTraceDocument);
        descriptor->setOutputURL(NS::URL::fileURLWithPath(
            NS::String::string(path->c_str(), NS::UTF8StringEncoding)));

        NS::Error* error = nullptr;
        bool ok = manager->startCapture(descriptor, &error);
        descriptor->release();
        if (!ok)
            throw std::runtime_error(
                std::string("Failed to start GPU capture: ") +
                (error ? error->localizedDescription()->utf8String() : "unknown error") +
                " -- capturing requires the MTL_CAPTURE_ENABLED=1 environment variable "
                "to be set for this process.");
        return;
    }

    if (!manager->supportsDestination(MTL::CaptureDestinationDeveloperTools))
        throw std::runtime_error(
            "No Xcode GPU debugger is attached to capture to, and no path= was given "
            "to capture to a .gputrace file instead -- either attach Xcode's debugger "
            "first, or pass path=... . Either way also requires the MTL_CAPTURE_ENABLED=1 "
            "environment variable to be set for this process.");
    manager->startCapture(device_);
}

void Device::stop_capture() {
    MTL::CaptureManager::sharedCaptureManager()->stopCapture();
}

bool Device::is_capturing() {
    return MTL::CaptureManager::sharedCaptureManager()->isCapturing();
}

CaptureScope* Device::create_capture_scope(const std::optional<std::string>& label, Queue* queue) {
    PoolGuard guard;
    auto* manager = MTL::CaptureManager::sharedCaptureManager();
    MTL::CaptureScope* scope = queue ? manager->newCaptureScope(queue->mtl())
                                      : manager->newCaptureScope(device_);
    if (!scope)
        throw std::runtime_error("Failed to create Metal capture scope");
    if (label)
        scope->setLabel(NS::String::string(label->c_str(), NS::UTF8StringEncoding));
    return new CaptureScope(scope);
}

bool Device::synchronize(std::optional<uint64_t> timeout_ms) {
    return queues_->default_queue()->synchronize(timeout_ms);
}

std::optional<std::string> Device::take_unreported_error() {
    return queues_->default_queue()->take_unreported_error();
}

void Device::inject_error_for_testing(const std::string& message) {
    queues_->default_queue()->record_error_for_testing(message);
}

void Device::fail_next_async_for_testing(const std::string& reason) {
    queues_->default_queue()->fail_next_async_for_testing(reason);
}

std::shared_ptr<QueueState> Device::queue_state() const {
    return queues_->default_queue();
}

MPSImageFactory* Device::mps() {
    return new MPSImageFactory(device_, queue_, queues_->default_queue());
}

std::vector<std::string> Device::available_device_names() {
    PoolGuard guard;
    std::vector<std::string> names;
    auto* all = MTL::CopyAllDevices();
    if (all) {
        for (NS::UInteger i = 0; i < all->count(); ++i)
            names.push_back(all->object<MTL::Device>(i)->name()->utf8String());
        all->release();
    }
    return names;
}

} // namespace mtlpy
