#pragma once
#include <Metal/Metal.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mtlpy {

class Buffer;
class Pipeline;
class PipelineCache;
class Texture;
class Sampler;
class CommandBuffer;
class Heap;
class Queue;
class QueueState;
class DeviceQueues;
class Event;
class SharedEvent;
class SharedEventHandle;
class Fence;
class BinaryArchive;
class CaptureScope;
class MPSImageFactory;
struct FunctionConstantSpec;

class Device {
public:
    // index < 0 (the default) uses CreateSystemDefaultDevice(); index >= 0
    // selects that position in available_device_names()/CopyAllDevices(),
    // for multi-GPU machines.
    //
    // cache_path -- see PipelineCache's constructor: std::nullopt (the
    // default) uses this Device's usual on-disk pipeline cache location;
    // an empty string disables on-disk pipeline caching for this Device
    // entirely; any other string uses that path instead.
    explicit Device(int index = -1, const std::optional<std::string>& cache_path = std::nullopt);
    ~Device();

    // storage_mode -- see Buffer's constructor in buffer.h.
    Buffer*   create_buffer(size_t size_bytes, uint32_t storage_mode);

    // storage_mode -- see Heap's constructor in heap.h.
    Heap*     create_heap(size_t size_bytes, uint32_t storage_mode);

    // archive (default nullptr) -- see BinaryArchive's class doc comment
    // and PipelineCache::get_or_create's extra_archive param.
    // constants (default empty) -- Metal function constant specializations.
    Pipeline* compile(const std::string& source, const std::string& function_name,
                       BinaryArchive* archive = nullptr,
                       const std::vector<FunctionConstantSpec>& constants = {});

    // dims is 1/2/3 (see Texture); pixel_format is a raw MTL::PixelFormat
    // value (see src/mtlpy/utils.py's pixel format table). usage/
    // private_storage -- see Texture's constructor in texture.h.
    Texture* create_texture(uint32_t dims, uint32_t pixel_format,
                             uint32_t width, uint32_t height, uint32_t depth,
                             uint32_t usage, bool private_storage,
                             uint32_t mipmap_levels = 1);

    // Hardware-blit Buffer -> Texture upload (MTLBlitCommandEncoder::copyFromBuffer).
    // Whole-texture (level 0) and explicit mip/sub-region variants; offset must be a
    // multiple of the texture's bytes-per-texel.
    void blit_upload_texture(Buffer* buf, size_t offset, Texture* tex,
                              size_t bytes_per_row, size_t bytes_per_image, bool wait);
    void blit_upload_texture_region(Buffer* buf, size_t offset, Texture* tex,
                                    uint32_t level, std::array<uint32_t, 3> origin,
                                    std::array<uint32_t, 3> size,
                                    size_t bytes_per_row, size_t bytes_per_image, bool wait);

    // Hardware-blit Texture -> Buffer download (MTLBlitCommandEncoder::copyFromTexture).
    void blit_download_texture(Texture* tex, Buffer* buf, size_t offset,
                                size_t bytes_per_row, size_t bytes_per_image, bool wait);
    void blit_download_texture_region(Texture* tex, uint32_t level,
                                      std::array<uint32_t, 3> origin,
                                      std::array<uint32_t, 3> size,
                                      Buffer* buf, size_t offset,
                                      size_t bytes_per_row, size_t bytes_per_image, bool wait);

    // Hints Metal to repack a Shared texture's contents into its preferred GPU layout.
    void optimize_texture_for_gpu_access(Texture* tex, bool wait);

    // Hardware-blit Texture -> Texture copy (whole-texture or explicit mip/sub-region).
    void copy_texture(Texture* src, Texture* dst, bool wait);
    void copy_texture_region(Texture* src, uint32_t src_level,
                             std::array<uint32_t, 3> src_origin,
                             std::array<uint32_t, 3> size,
                             Texture* dst, uint32_t dst_level,
                             std::array<uint32_t, 3> dst_origin,
                             bool wait);

    // Hardware-blit Buffer -> Buffer copy (works across any storage modes).
    void copy_buffer(Buffer* src, size_t src_offset, Buffer* dst, size_t dst_offset,
                      size_t size_bytes, bool wait);

    // Hardware-blit byte fill (MTLBlitCommandEncoder::fillBuffer) for any storage mode.
    void fill_buffer(Buffer* buf, uint8_t value, size_t offset, size_t size_bytes, bool wait);

    // Generates mipmap levels 1..N-1 from level 0 (MTLBlitCommandEncoder::generateMipmaps).
    void generate_mipmaps(Texture* tex, bool wait);

    // Synchronizes GPU writes to CPU mirror for a Managed buffer (no-op for Shared/Private).
    void synchronize_buffer(Buffer* buf, bool wait);

    Sampler* create_sampler(bool linear, bool repeat);

    // Lets multiple Pipeline::run() dispatches batch into one command-
    // buffer submission -- see CommandBuffer's own doc comment. queue
    // (default nullptr) targets a secondary Queue (see create_queue())
    // instead of this Device's own default queue -- the mechanism for
    // running work on more than one MTL::CommandQueue.
    CommandBuffer* create_command_buffer(Queue* queue = nullptr);

    // A second MTL::CommandQueue beyond this Device's own default one --
    // see Queue's class doc comment.
    Queue* create_queue();

    // GPU-side-only cross-command-buffer/cross-queue signal -- see Event.
    Event* create_event();

    // Like create_event(), but adds CPU-visible signal/wait and a
    // cross-process-exportable handle -- see SharedEvent.
    SharedEvent* create_shared_event();
    SharedEvent* create_shared_event_from_handle(SharedEventHandle* handle);

    // Same-queue producer/consumer ordering primitive -- see Fence.
    Fence* create_fence();

    // A user-managed MTL::BinaryArchive independent of this Device's own
    // internal pipeline cache -- see BinaryArchive's class doc comment.
    // path std::nullopt/empty creates a fresh in-memory archive; a path to
    // an existing file opens it.
    BinaryArchive* create_binary_archive(const std::optional<std::string>& path);

    // Number of distinct (source, function_name) pipelines currently cached
    // in memory for this Device -- see PipelineCache::size().
    size_t pipeline_cache_size() const;

    // Where this Device's on-disk pipeline cache lives -- empty if disabled
    // (see the cache_path constructor param) or undeterminable.
    const std::string& pipeline_cache_path() const;

    uint32_t max_threads_per_threadgroup() const;
    size_t   max_threadgroup_memory_length() const;

    // path (default std::nullopt) overrides the destination for this call
    // only -- see PipelineCache::flush().
    void flush_cache(const std::optional<std::string>& path = std::nullopt);

    // Starts a GPU frame capture (MTLCaptureManager) covering every
    // dispatch/blit on this Device from now until stop_capture(). path
    // given: captures to a .gputrace file at that location, openable later
    // in Xcode. path omitted (std::nullopt): captures live to an attached
    // Xcode debugger's GPU debugger instead (throws if none is attached).
    // Either way requires the MTL_CAPTURE_ENABLED=1 environment variable to
    // be set for this process -- Metal disables programmatic capture
    // entirely otherwise, regardless of destination.
    void start_capture(const std::optional<std::string>& path);

    // Ends a capture started by start_capture() (on any Device -- this is
    // Metal's own process-wide MTLCaptureManager, not per-Device state).
    void stop_capture();

    // Whether a capture is currently active anywhere in this process (not
    // scoped to this Device specifically -- MTLCaptureManager is a
    // process-wide singleton).
    static bool is_capturing();

    // A labeled begin/end marker for Xcode's GPU debugger timeline -- see
    // CaptureScope's class doc comment. queue (default nullptr) scopes it
    // to a secondary Queue instead of this Device's own default queue.
    CaptureScope* create_capture_scope(const std::optional<std::string>& label, Queue* queue = nullptr);

    // Entry point for MetalPerformanceShaders image kernels (Device.mps).
    MPSImageFactory* mps();

    static std::vector<std::string> available_device_names();

    // The id<MTLDevice> handle itself (see Buffer::mtl()/Texture::mtl() for
    // the same convention) -- exposed so external code (another native
    // library, a hand-written PyObjC/Metal bridge, ...) can confirm a
    // Buffer/Texture it was handed belongs to *this* device before doing
    // anything with it. Metal forbids referencing a resource from a
    // different MTLDevice in the same command encoder -- there's no
    // cross-device fallback, so this is a hard precondition, not an
    // optimization.
    MTL::Device* mtl() const { return device_; }

    // Blocks until all wait=False work already submitted on this Device's
    // default queue has completed (or timeout_ms elapses), then raises
    // GPUError if any failed. Returns true if drained, false on timeout.
    bool synchronize(std::optional<uint64_t> timeout_ms = std::nullopt);

    std::optional<std::string> take_unreported_error();
    void inject_error_for_testing(const std::string& message);
    void fail_next_async_for_testing(const std::string& reason);

    // This Device's own default queue -- the one Pipeline::run()'s
    // self-contained dispatch commits to. Surface::present() encodes on it
    // too, so a present is ordered after every dispatch already committed
    // here (same-queue commit order) without any explicit synchronization.
    MTL::CommandQueue*          queue() const { return queue_; }
    std::shared_ptr<QueueState> queue_state() const;

private:
    MTL::Device*                  device_ = nullptr;
    MTL::CommandQueue*            queue_  = nullptr;
    PipelineCache*                cache_  = nullptr;
    std::shared_ptr<DeviceQueues> queues_;
};

} // namespace mtlpy
