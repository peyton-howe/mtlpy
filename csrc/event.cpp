#include "event.h"
#include "pool_guard.h"
#include "queue_state.h"
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace mtlpy {

Event::Event(MTL::Device* device) {
    PoolGuard guard;
    event_ = device->newEvent();
    if (!event_)
        throw std::runtime_error("Failed to create Metal event");
}

Event::~Event() {
    PoolGuard guard;
    // event_ can be null here: SharedEvent's constructors delegate to
    // Event(static_cast<MTL::Event*>(nullptr)) before device->newSharedEvent()
    // runs, so if that call fails and SharedEvent's constructor throws, this
    // already-constructed Event base subobject is unwound with event_ still
    // null -- guard explicitly rather than relying on release() being a
    // harmless nil-message-send.
    if (event_)
        event_->release();
}

SharedEventHandle::SharedEventHandle(MTL::SharedEventHandle* handle)
    : handle_(handle)
{
    if (!handle_)
        throw std::runtime_error("Failed to create Metal shared event handle");
}

SharedEventHandle::~SharedEventHandle() {
    PoolGuard guard;
    handle_->release();
}

SharedEvent::SharedEvent(MTL::Device* device, std::shared_ptr<DeviceQueues> queues)
    : Event(static_cast<MTL::Event*>(nullptr)), queues_(std::move(queues))
{
    PoolGuard guard;
    event_ = device->newSharedEvent();
    if (!event_)
        throw std::runtime_error("Failed to create Metal shared event");
}

SharedEvent::SharedEvent(MTL::Device* device, SharedEventHandle* handle,
                         std::shared_ptr<DeviceQueues> queues)
    : Event(static_cast<MTL::Event*>(nullptr)), queues_(std::move(queues))
{
    PoolGuard guard;
    event_ = device->newSharedEvent(handle->mtl());
    if (!event_)
        throw std::runtime_error(
            "Failed to import Metal shared event from handle");
}

void SharedEvent::signal(uint64_t value) {
    mtl_shared()->setSignaledValue(value);
}

uint64_t SharedEvent::signaled_value() const {
    return mtl_shared()->signaledValue();
}

bool SharedEvent::wait(uint64_t value, uint64_t timeout_ms) {
    if (queues_)
        queues_->throw_if_any_error();

    auto* ev = mtl_shared();
    if (timeout_ms == 0) {
        if (ev->waitUntilSignaledValue(value, 0))
            return true;
        if (queues_)
            queues_->throw_if_any_error();
        return false;
    }

    // Slice longer waits so an async GPU failure on any of this Device's
    // queues surfaces promptly instead of stalling for the entire timeout.
    // When the event signals normally, the first wait returns early with
    // zero extra iterations.
    constexpr uint64_t kPollSliceMs = 50;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms);
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        uint64_t remaining_ms = 0;
        if (now < deadline) {
            remaining_ms = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - now).count());
            if (remaining_ms == 0)
                remaining_ms = 1;
        }
        const uint64_t slice = std::min(remaining_ms, kPollSliceMs);
        if (ev->waitUntilSignaledValue(value, slice))
            return true;
        if (queues_)
            queues_->throw_if_any_error();
        if (std::chrono::steady_clock::now() >= deadline)
            return false;
    }
}

SharedEventHandle* SharedEvent::new_shared_event_handle() const {
    PoolGuard guard;
    auto* handle = mtl_shared()->newSharedEventHandle();
    if (!handle)
        throw std::runtime_error("Failed to export Metal shared event handle");
    return new SharedEventHandle(handle);
}

} // namespace mtlpy
