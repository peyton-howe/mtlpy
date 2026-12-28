#include "pipeline.h"
#include "buffer.h"
#include "command_buffer.h"
#include "fence.h"
#include "metal_error.h"
#include "pool_guard.h"
#include "queue_state.h"
#include "retained_objects.h"
#include "sampler.h"
#include "texture.h"
#include <cmath>
#include <stdexcept>

namespace mtlpy {

namespace {
// RAII guard for the self-contained dispatch path's encoder in
// Pipeline::run(): without this, any *future* exception thrown between
// computeCommandEncoder() and endEncoding() would release an unterminated
// MTLComputeCommandEncoder -- fatal (Metal's API validation layer calls
// abort(), not a catchable exception), the same failure mode the
// threadgroup-validation reordering above guards against, but structurally
// rather than by convention. Mirrors CommandBuffer's destructor, which
// gives the batched dispatch path this same guarantee.
struct EncoderEndGuard {
    MTL::ComputeCommandEncoder* encoder;
    bool ended = false;
    void end() { encoder->endEncoding(); ended = true; }
    ~EncoderEndGuard() { if (!ended) encoder->endEncoding(); }
};
} // namespace

Pipeline::Pipeline(MTL::ComputePipelineState* state, MTL::CommandQueue* queue,
                    std::shared_ptr<QueueState> queue_state,
                    std::string function_name,
                    uint32_t required_buffer_count, uint32_t required_texture_count,
                    uint32_t required_sampler_count,
                    uint32_t required_threadgroup_memory_mask,
                    const std::array<size_t, 31>& required_threadgroup_memory_min_bytes,
                    size_t   max_threadgroup_memory_length)
    : state_(state), queue_(queue),
      queue_state_(std::move(queue_state)),
      function_name_(std::move(function_name)),
      error_context_(std::make_shared<const std::string>("Kernel '" + function_name_ + "'")),
      required_buffer_count_(required_buffer_count),
      required_texture_count_(required_texture_count),
      required_sampler_count_(required_sampler_count),
      required_threadgroup_memory_mask_(required_threadgroup_memory_mask),
      required_threadgroup_memory_min_bytes_(required_threadgroup_memory_min_bytes),
      max_threadgroup_memory_length_(max_threadgroup_memory_length)
{}

uint32_t Pipeline::thread_execution_width() const {
    return (uint32_t)state_->threadExecutionWidth();
}

uint32_t Pipeline::max_threads_per_threadgroup() const {
    return (uint32_t)state_->maxTotalThreadsPerThreadgroup();
}

size_t Pipeline::static_threadgroup_memory_length() const {
    return (size_t)state_->staticThreadgroupMemoryLength();
}

MTL::Size Pipeline::compute_threadgroup_size(const std::array<uint32_t, 3>& grid) const {
    const uint32_t tew      = (uint32_t)state_->threadExecutionWidth();
    const uint32_t max_tot  = (uint32_t)state_->maxTotalThreadsPerThreadgroup();

    if (grid[1] == 1 && grid[2] == 1) {
        // Round down to a multiple of tew: the other two branches get this
        // for free (their width is tew itself), but max_tot isn't
        // guaranteed to be one. Pipelines are compiled with
        // threadGroupSizeIsMultipleOfThreadExecutionWidth=true, so every
        // branch here must actually uphold that invariant.
        uint32_t w = (max_tot / tew) * tew;
        return MTL::Size::Make(w > 0 ? w : tew, 1, 1);
    }
    if (grid[2] == 1) {
        uint32_t h = max_tot / tew;
        return MTL::Size::Make(tew, h > 0 ? h : 1, 1);
    }
    uint32_t w = tew;
    uint32_t h = std::max(1u, (uint32_t)std::sqrt((double)(max_tot / w)));
    uint32_t d = std::max(1u, max_tot / (w * h));
    return MTL::Size::Make(w, h, d);
}

MTL::Size Pipeline::validate_threadgroup_size(const std::array<uint32_t, 3>& threadgroup) const {
    const uint32_t w = threadgroup[0], h = threadgroup[1], d = threadgroup[2];
    if (w == 0 || h == 0 || d == 0) {
        throw std::runtime_error(
            "threadgroup size dimensions must all be >= 1, got (" +
            std::to_string(w) + ", " + std::to_string(h) + ", " + std::to_string(d) + ")"
        );
    }

    const uint64_t total   = (uint64_t)w * h * d;
    const uint32_t max_tot = (uint32_t)state_->maxTotalThreadsPerThreadgroup();
    if (total > max_tot) {
        throw std::runtime_error(
            "threadgroup size (" + std::to_string(w) + ", " + std::to_string(h) + ", " +
            std::to_string(d) + ") = " + std::to_string(total) + " threads exceeds this "
            "pipeline's max_threads_per_threadgroup (" + std::to_string(max_tot) + ")"
        );
    }

    // Pipelines are compiled with
    // threadGroupSizeIsMultipleOfThreadExecutionWidth=true (see
    // PipelineCache::get_or_create), which is a promise to Metal, not a
    // request -- dispatching with a threadgroup size that breaks it is
    // undefined behavior, so this is checked up front with a clear message
    // instead of surfacing however the Metal validation layer happens to
    // fail (or silently corrupting results with validation disabled).
    const uint32_t tew = (uint32_t)state_->threadExecutionWidth();
    if (total % tew != 0) {
        throw std::runtime_error(
            "threadgroup size (" + std::to_string(w) + ", " + std::to_string(h) + ", " +
            std::to_string(d) + ") = " + std::to_string(total) + " threads must be a "
            "multiple of this pipeline's thread_execution_width (" + std::to_string(tew) + ")"
        );
    }

    return MTL::Size::Make(w, h, d);
}

std::pair<double, double> Pipeline::run(
    const std::vector<Buffer*>&    buffers,
    const std::vector<Texture*>&   textures,
    const std::vector<Sampler*>&   samplers,
    const std::array<uint32_t, 3>& grid,
    bool                           wait,
    CommandBuffer*                 external_cb,
    const std::optional<std::array<uint32_t, 3>>& threadgroup,
    const std::vector<Fence*>&     wait_fences,
    const std::vector<Fence*>&     signal_fences,
    const std::vector<std::pair<uint32_t, size_t>>& threadgroup_memory
) {
    // PoolGuard covers both branches below (not just the self-contained
    // one) -- it's stack-scoped to this single function call either way,
    // so nesting is always safe regardless of which branch runs (unlike
    // CommandBuffer's own pool problem, which came from a pool spanning
    // *multiple* separate calls, not from being used within one).
    PoolGuard guard;

    try {
        if (buffers.size() < required_buffer_count_) {
            throw std::runtime_error(
                "Kernel reads buffer argument(s) up to index " +
                std::to_string(required_buffer_count_ - 1) + ", but only " +
                std::to_string(buffers.size()) +
                " buffer(s) were passed to run() -- an unbound buffer argument "
                "is undefined behavior in Metal, not a safe no-op."
            );
        }
        if (textures.size() < required_texture_count_) {
            throw std::runtime_error(
                "Kernel reads texture argument(s) up to index " +
                std::to_string(required_texture_count_ - 1) + ", but only " +
                std::to_string(textures.size()) +
                " texture(s) were passed to run() -- an unbound texture argument "
                "is undefined behavior in Metal, not a safe no-op."
            );
        }
        if (samplers.size() < required_sampler_count_) {
            throw std::runtime_error(
                "Kernel reads sampler argument(s) up to index " +
                std::to_string(required_sampler_count_ - 1) + ", but only " +
                std::to_string(samplers.size()) +
                " sampler(s) were passed to run() -- an unbound sampler argument "
                "is undefined behavior in Metal, not a safe no-op."
            );
        }

        // Validate dynamic threadgroup memory bindings before touching any Metal
        // encoder: Metal aborts if length is not a multiple of 16 bytes or if
        // static + dynamic threadgroup memory exceeds maxThreadgroupMemoryLength.
        // Track remaining budget by subtraction rather than summing len into
        // size_t so huge values (e.g. {0: 2^63, 1: 2^63}) can never wrap mod 2^64.
        uint32_t provided_tg_mask = 0;
        const size_t static_tg = (size_t)state_->staticThreadgroupMemoryLength();
        size_t remaining_tg_bytes = (max_threadgroup_memory_length_ > static_tg)
            ? (max_threadgroup_memory_length_ - static_tg)
            : 0;
        for (const auto& [idx, len] : threadgroup_memory) {
            if (idx >= 31) {
                throw std::invalid_argument(
                    "threadgroup_memory index must be in [0, 30], got " + std::to_string(idx));
            }
            if (len == 0 || (len % 16) != 0) {
                throw std::invalid_argument(
                    "threadgroup_memory length at index " + std::to_string(idx) +
                    " must be a positive multiple of 16 bytes, got " + std::to_string(len) +
                    " (Metal requires 16-byte alignment; round up with ((n + 15) // 16) * 16)");
            }
            if (provided_tg_mask & (1u << idx)) {
                throw std::invalid_argument(
                    "Duplicate threadgroup_memory binding for index " + std::to_string(idx));
            }
            const size_t min_bytes = required_threadgroup_memory_min_bytes_[idx];
            if (min_bytes > 0 && len < min_bytes) {
                throw std::invalid_argument(
                    "threadgroup_memory length at index " + std::to_string(idx) +
                    " (" + std::to_string(len) + " bytes) is smaller than the kernel's "
                    "minimum argument size (" + std::to_string(min_bytes) + " bytes)");
            }
            if (max_threadgroup_memory_length_ > 0 && len > remaining_tg_bytes) {
                throw std::invalid_argument(
                    "Total threadgroup memory exceeds device max_threadgroup_memory_length (" +
                    std::to_string(max_threadgroup_memory_length_) + " bytes; " +
                    std::to_string(static_tg) + " static bytes + dynamic allocation including " +
                    std::to_string(len) + " bytes at index " + std::to_string(idx) + ")");
            }
            provided_tg_mask |= (1u << idx);
            if (max_threadgroup_memory_length_ > 0)
                remaining_tg_bytes -= len;
        }
        const uint32_t missing_tg_mask = required_threadgroup_memory_mask_ & ~provided_tg_mask;
        if (missing_tg_mask != 0) {
            uint32_t first_missing = 0;
            while (((missing_tg_mask >> first_missing) & 1u) == 0)
                ++first_missing;
            throw std::runtime_error(
                "Kernel declares threadgroup memory argument [[threadgroup(" +
                std::to_string(first_missing) + ")]], but no threadgroup_memory length "
                "was passed for index " + std::to_string(first_missing) +
                " to run() -- pass threadgroup_memory=<bytes> (or a list/dict of lengths)."
            );
        }

        // Resolved before either branch below ever touches a Metal encoder:
        // validate_threadgroup_size() throws on a bad size, and an encoder
        // that's bound but never reaches endEncoding() is fatal in Metal
        // (API validation calls abort(), not a catchable exception) once
        // it's released -- see the PoolGuard drain above/below. Neither
        // path here touches Metal state, so there's nothing to unwind.
        MTL::Size grid_size         = MTL::Size::Make(grid[0], grid[1], grid[2]);
        MTL::Size threads_per_group = threadgroup
            ? validate_threadgroup_size(*threadgroup)
            : compute_threadgroup_size(grid);

        // Binds buffers/textures/samplers and dispatches -- does NOT set
        // the pipeline state, unlike the old single combined lambda: the
        // batched path (CommandBuffer::encode) decides whether that call is
        // even needed (skipped when consecutive dispatches into the same
        // CommandBuffer reuse the same Pipeline), so it's pulled out to be
        // handled explicitly by each branch below instead.
        auto bind_resources_and_dispatch = [&](MTL::ComputeCommandEncoder* encoder) {
            for (auto* f : wait_fences)
                encoder->waitForFence(f->mtl());
            for (size_t i = 0; i < buffers.size(); ++i)
                encoder->setBuffer(buffers[i]->mtl(), 0, i);
            for (size_t i = 0; i < textures.size(); ++i)
                encoder->setTexture(textures[i]->mtl(), i);
            for (size_t i = 0; i < samplers.size(); ++i)
                encoder->setSamplerState(samplers[i]->mtl(), i);
            for (const auto& [idx, len] : threadgroup_memory)
                encoder->setThreadgroupMemoryLength(len, idx);
            encoder->dispatchThreads(grid_size, threads_per_group);
            if (external_cb) {
                // Reset dynamic threadgroup memory lengths so a subsequent
                // dispatch sharing this CommandBuffer's compute encoder does not
                // inherit stale threadgroup memory counts against its limit.
                for (const auto& [idx, len] : threadgroup_memory)
                    encoder->setThreadgroupMemoryLength(0, idx);
            }
            for (auto* f : signal_fences)
                encoder->updateFence(f->mtl());
        };

        if (external_cb) {
            // Shared command buffer: bind + dispatch into its encoder, but
            // don't end encoding or commit -- the caller does that once via
            // CommandBuffer::commit() after encoding every dispatch it
            // wants batched together. Metal's own encoder-side setBuffer/
            // setTexture retain the resources for us, same guarantee the
            // self-contained path below relies on for wait=false. Fences
            // have no such documented guarantee, so encode() retains them.
            external_cb->encode(state_, function_name_, wait_fences, signal_fences, bind_resources_and_dispatch);
            return {0.0, 0.0};
        }

        // Surface any stored async GPU error on this queue BEFORE submitting
        // new work (whether wait is true or false).
        queue_state_->throw_if_error();

        // Must retain references: with wait=False the caller can drop its
        // last Python reference to an input/output Buffer (e.g. reassigning
        // `acc` in an accumulate loop) before the GPU has actually finished
        // the dispatch. commandBuffer() makes Metal hold the MTL::Buffers
        // alive until this command buffer completes, regardless of what
        // Python does in the meantime.
        auto* cmd = queue_->commandBuffer();
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        auto* encoder = cmd->computeCommandEncoder();
        if (!encoder)
            throw std::runtime_error("Failed to create compute encoder");
        EncoderEndGuard encoder_guard{encoder};

        encoder->setComputePipelineState(state_);
        bind_resources_and_dispatch(encoder);
        encoder_guard.end();

        if (!wait) {
            // The caller may drop its Fences as soon as this returns. With
            // wait=true its own references outlive the dispatch instead.
            // Combined with the async error handler in one completion callback;
            // skip constructing RetainedObjects altogether when no fences are passed.
            if (wait_fences.empty() && signal_fences.empty()) {
                queue_state_->commit_async(cmd, error_context_);
            } else {
                RetainedObjects fences;
                for (auto* f : wait_fences)
                    fences.add(f->mtl());
                for (auto* f : signal_fences)
                    fences.add(f->mtl());
                queue_state_->commit_async(cmd, error_context_, &fences);
            }
            return {0.0, 0.0};
        }

        const uint64_t prior = queue_state_->latest_active_seq();
        cmd->commit();
        cmd->waitUntilCompleted();
        if (prior > 0)
            queue_state_->wait_until_seq(prior);
        queue_state_->throw_if_error();
        throw_if_command_buffer_error(cmd, *error_context_);
        return {cmd->GPUStartTime(), cmd->GPUEndTime()};
    } catch (...) {
        // Only meaningful for the batched path (encode() already marks
        // external_cb failed itself if the exception came from inside it --
        // this additionally covers exceptions thrown *before* encode() was
        // ever reached, e.g. the buffer/texture/sampler count validation
        // above, so any failed dispatch poisons the whole batch, not just
        // ones that made it as far as touching the encoder).
        if (external_cb)
            external_cb->mark_failed();
        throw;
    }
}

} // namespace mtlpy
