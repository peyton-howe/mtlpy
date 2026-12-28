#pragma once
#include <Metal/Metal.hpp>
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mtlpy {

class Buffer;
class Texture;
class Sampler;
class CommandBuffer;
class Fence;
class QueueState;

class Pipeline {
public:
    Pipeline(MTL::ComputePipelineState* state, MTL::CommandQueue* queue,
             std::shared_ptr<QueueState> queue_state,
             std::string function_name,
             uint32_t required_buffer_count = 0,
             uint32_t required_texture_count = 0,
             uint32_t required_sampler_count = 0,
             uint32_t required_threadgroup_memory_mask = 0,
             const std::array<size_t, 31>& required_threadgroup_memory_min_bytes = {},
             size_t   max_threadgroup_memory_length = 0);

    // Buffers, textures, and samplers occupy independent binding namespaces
    // in Metal Shading Language ([[buffer(n)]] / [[texture(n)]] /
    // [[sampler(n)]]) -- each list here is bound by its own position, same
    // convention as buffers already used (list index i -> binding i).
    //
    // external_cb (default nullptr) -- when given, encodes this dispatch
    // into that CommandBuffer's shared encoder instead of creating and
    // committing its own command buffer, so multiple run() calls can batch
    // into one submission (see CommandBuffer). wait is ignored in that case
    // (the caller controls waiting via CommandBuffer::commit(wait) once,
    // after encoding every dispatch it wants batched together), and this
    // always returns (0, 0) -- per-dispatch GPU timing isn't meaningful
    // once dispatches share a command buffer, only CommandBuffer::commit()'s
    // combined timing is. If this call throws (e.g. the buffer/texture/
    // sampler count validation below fails), external_cb is marked failed
    // and any later commit() on it throws too -- a batch a dispatch failed
    // partway into is never silently partially submitted.
    //
    // Otherwise (external_cb == nullptr, the default), returns (gpu_start,
    // gpu_end) in seconds, from MTLCommandBuffer's GPUStartTime/GPUEndTime
    // -- pure device-side execution time, excluding CPU-side encoding/
    // dispatch overhead and (when wait=true) the waitUntilCompleted()
    // latency itself. Only valid when wait=true (the command buffer hasn't
    // necessarily even started on the GPU, let alone finished, until it
    // completes); (0, 0) when wait=false.
    //
    // threadgroup, if given, overrides compute_threadgroup_size()'s
    // heuristic with an exact threads-per-threadgroup size -- e.g. to match
    // a tile size a kernel's threadgroup-memory usage depends on. Must
    // satisfy the same two constraints Metal itself enforces: total threads
    // (w*h*d) <= max_threads_per_threadgroup, and a multiple of
    // thread_execution_width (this pipeline is compiled with
    // threadGroupSizeIsMultipleOfThreadExecutionWidth=true -- see
    // PipelineCache::get_or_create -- so violating that is undefined
    // behavior in Metal, not a safe-but-slow fallback). Both are validated
    // here with a clear error rather than left to fail inside the Metal
    // validation layer. Applies to both the batched (external_cb) and
    // self-contained dispatch paths. std::nullopt (the default) keeps the
    // existing auto-computed behavior.
    //
    // wait_fences/signal_fences (both default empty) encode
    // MTL::ComputeCommandEncoder::waitForFence/updateFence calls immediately
    // before/after this dispatch's setBuffer/setTexture/dispatchThreads
    // calls, inside the same encoder -- see Fence's class doc comment for
    // what this does and doesn't guarantee (in particular: same-queue only,
    // unlike Event). Works the same whether or not external_cb is given.
    std::pair<double, double> run(
        const std::vector<Buffer*>&      buffers,
        const std::vector<Texture*>&     textures,
        const std::vector<Sampler*>&     samplers,
        const std::array<uint32_t, 3>&   grid,
        bool                             wait,
        CommandBuffer*                   external_cb = nullptr,
        const std::optional<std::array<uint32_t, 3>>& threadgroup = std::nullopt,
        const std::vector<Fence*>&       wait_fences = {},
        const std::vector<Fence*>&       signal_fences = {},
        const std::vector<std::pair<uint32_t, size_t>>& threadgroup_memory = {}
    );

    uint32_t thread_execution_width()          const;
    uint32_t max_threads_per_threadgroup()     const;
    size_t   static_threadgroup_memory_length() const;

private:
    MTL::ComputePipelineState*         state_;  // non-owning; owned by PipelineCache
    MTL::CommandQueue*                 queue_;  // non-owning; owned by Device
    std::shared_ptr<QueueState>        queue_state_;
    std::string                        function_name_;
    std::shared_ptr<const std::string> error_context_;  // precomputed "Kernel '<name>'"
    uint32_t                           required_buffer_count_;
    uint32_t                           required_texture_count_;
    uint32_t                           required_sampler_count_;
    uint32_t                           required_threadgroup_memory_mask_;
    std::array<size_t, 31>             required_threadgroup_memory_min_bytes_;
    size_t                             max_threadgroup_memory_length_;

    MTL::Size compute_threadgroup_size(const std::array<uint32_t, 3>& grid) const;
    MTL::Size validate_threadgroup_size(const std::array<uint32_t, 3>& threadgroup) const;
};

} // namespace mtlpy
