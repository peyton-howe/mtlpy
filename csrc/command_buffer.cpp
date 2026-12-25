#include "command_buffer.h"
#include "event.h"
#include "fence.h"
#include "metal_error.h"
#include "pool_guard.h"
#include "queue_state.h"
#include <algorithm>
#include <stdexcept>

namespace mtlpy {

CommandBuffer::CommandBuffer(MTL::CommandQueue* queue, std::shared_ptr<QueueState> queue_state)
    : queue_state_(std::move(queue_state))
{
    // Without a pool here, commandBuffer()'s own autoreleased reference
    // (see below) would never be drained on a thread that has none, e.g.
    // Python's main thread: every command buffer would leak, along with
    // everything it retains if it's never committed.
    PoolGuard guard;
    cmd_ = queue->commandBuffer();
    if (!cmd_)
        throw std::runtime_error("Failed to create Metal command buffer");
    // commandBuffer() (unlike a "new"/"alloc"/"copy"-prefixed factory)
    // returns an autoreleased (+0) reference -- explicitly retaining it
    // converts that to a +1 reference we own directly, independent of
    // whatever autorelease pool happens to be active when this was called.
    // That matters here specifically because a CommandBuffer's lifetime
    // spans multiple separate Python calls (construction, one or more
    // Pipeline::run(cb=...) calls, then commit()) rather than a single C++
    // function body -- unlike Pipeline::run's stack-scoped PoolGuard (always
    // safely nested/LIFO by C++ scoping), a pool covering this object's
    // whole lifetime would have to be drained in the same order it and
    // every other live CommandBuffer's pool were created, which Python's
    // garbage collector gives no guarantee of (confirmed by testing:
    // multiple CommandBuffers destroyed out of creation order crashed with
    // "Command encoder released without endEncoding" / pool-nesting
    // violations). Manual retain/release sidesteps the ordering requirement
    // entirely, matching how Buffer/Texture/etc. already own their Metal
    // objects long-term.
    cmd_->retain();
}

CommandBuffer::~CommandBuffer() {
    PoolGuard guard;
    // If commit() was never called (e.g. the Python context manager's
    // __exit__ deliberately skips it after an exception, to discard a
    // partially-encoded batch), an encoder() that was already created is
    // still an open MTLCommandEncoder -- Metal asserts/crashes if one is
    // released without endEncoding(), regardless of whether the owning
    // command buffer itself ever gets committed. Ending it here does not
    // submit any work (cmd_->commit() is never called on this path), it
    // only satisfies that requirement before the encoder is released.
    if (encoder_) {
        if (!committed_)
            encoder_->endEncoding();
        encoder_->release();
    }
    cmd_->release();
}

void CommandBuffer::check_encodable() const {
    if (committed_)
        throw std::runtime_error(
            "CommandBuffer already committed -- cannot encode more work into it");
    if (failed_)
        throw std::runtime_error(
            "A previous dispatch encoded into this CommandBuffer failed -- the batch "
            "is incomplete and cannot be committed; create a new CommandBuffer instead");
}

void CommandBuffer::encode(MTL::ComputePipelineState* state,
                            const std::string& kernel_name,
                            const std::vector<Fence*>& wait_fences,
                            const std::vector<Fence*>& signal_fences,
                            const std::function<void(MTL::ComputeCommandEncoder*)>& fn) {
    PoolGuard guard;
    std::lock_guard<std::mutex> lock(mutex_);
    check_encodable();
    try {
        for (auto* f : wait_fences) {
            if (updated_fences_.count(f->mtl())) {
                close_encoder();
                break;
            }
        }
        if (!encoder_) {
            encoder_ = cmd_->computeCommandEncoder();
            if (!encoder_)
                throw std::runtime_error("Failed to create compute encoder");
            encoder_->retain();  // same +0 -> +1 reasoning as cmd_ above
        }
        if (state != last_state_) {
            encoder_->setComputePipelineState(state);
            last_state_ = state;
        }
        for (auto* f : wait_fences)
            retained_.add(f->mtl());
        for (auto* f : signal_fences) {
            retained_.add(f->mtl());
            updated_fences_.insert(f->mtl());
        }
        fn(encoder_);
        if (!kernel_name.empty() && !kernel_names_truncated_) {
            if (std::find(kernel_names_.begin(), kernel_names_.end(), kernel_name) ==
                kernel_names_.end()) {
                constexpr size_t kMaxRecordedKernelNames = 8;
                if (kernel_names_.size() < kMaxRecordedKernelNames) {
                    kernel_names_.push_back(kernel_name);
                } else {
                    kernel_names_truncated_ = true;
                }
            }
        }
    } catch (...) {
        failed_ = true;
        throw;
    }
}

void CommandBuffer::close_encoder() {
    if (encoder_) {
        encoder_->endEncoding();
        encoder_->release();
        encoder_ = nullptr;
        last_state_ = nullptr;
        updated_fences_.clear();
    }
}

void CommandBuffer::encode_wait_for_event(Event* event, uint64_t value) {
    PoolGuard guard;
    std::lock_guard<std::mutex> lock(mutex_);
    check_encodable();
    close_encoder();
    retained_.add(event->mtl());
    cmd_->encodeWait(event->mtl(), value);
}

void CommandBuffer::encode_signal_event(Event* event, uint64_t value) {
    PoolGuard guard;
    std::lock_guard<std::mutex> lock(mutex_);
    check_encodable();
    close_encoder();
    retained_.add(event->mtl());
    cmd_->encodeSignalEvent(event->mtl(), value);
}

void CommandBuffer::mark_failed() {
    std::lock_guard<std::mutex> lock(mutex_);
    failed_ = true;
}

bool CommandBuffer::committed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return committed_;
}

std::string CommandBuffer::error_context() const {
    if (kernel_names_.empty())
        return "GPU execution";
    if (kernel_names_.size() == 1 && !kernel_names_truncated_)
        return "Kernel '" + kernel_names_[0] + "'";
    std::string ctx = "GPU execution (";
    for (size_t i = 0; i < kernel_names_.size(); ++i) {
        if (i > 0)
            ctx += ", ";
        ctx += kernel_names_[i];
    }
    if (kernel_names_truncated_)
        ctx += ", ...";
    ctx += ")";
    return ctx;
}

std::pair<double, double> CommandBuffer::commit(bool wait) {
    PoolGuard guard;
    std::lock_guard<std::mutex> lock(mutex_);
    if (committed_)
        throw std::runtime_error("CommandBuffer already committed");
    if (failed_)
        throw std::runtime_error(
            "Cannot commit: a dispatch encoded into this CommandBuffer failed, so the "
            "batch is incomplete -- create a new CommandBuffer instead");

    // Surface any stored async GPU error on this queue BEFORE committing new work.
    queue_state_->throw_if_error();

    committed_ = true;

    close_encoder();

    if (!wait) {
        if (kernel_names_.empty()) {
            queue_state_->commit_async(cmd_, "GPU execution", &retained_);
        } else {
            queue_state_->commit_async(cmd_, error_context(), &retained_);
        }
        return {0.0, 0.0};
    }

    const uint64_t prior = queue_state_->latest_active_seq();
    cmd_->commit();
    cmd_->waitUntilCompleted();
    retained_.clear();
    if (prior > 0)
        queue_state_->wait_until_seq(prior);
    queue_state_->throw_if_error();
    throw_if_command_buffer_error(cmd_, error_context());
    return {cmd_->GPUStartTime(), cmd_->GPUEndTime()};
}

} // namespace mtlpy
