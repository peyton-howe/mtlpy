#include "queue.h"
#include "pool_guard.h"
#include "queue_state.h"

namespace mtlpy {

Queue::Queue(MTL::CommandQueue* queue, std::shared_ptr<QueueState> state)
    : queue_(queue), state_(std::move(state)) {}

Queue::~Queue() {
    PoolGuard guard;
    queue_->release();
}

bool Queue::synchronize(std::optional<uint64_t> timeout_ms) {
    return state_->synchronize(timeout_ms);
}

std::optional<std::string> Queue::take_unreported_error() {
    return state_->take_unreported_error();
}

void Queue::inject_error_for_testing(const std::string& message) {
    state_->record_error_for_testing(message);
}

void Queue::fail_next_async_for_testing(const std::string& reason) {
    state_->fail_next_async_for_testing(reason);
}

} // namespace mtlpy
