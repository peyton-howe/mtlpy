#pragma once
#include <Metal/Metal.hpp>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace mtlpy {

class QueueState;

// A second (or third, ...) MTL::CommandQueue beyond the one every Device
// already owns for its self-contained dispatch/blit paths (see device.h) --
// lets independent streams of work run concurrently on the GPU, synchronized
// only where an Event/Fence explicitly says so, instead of everything
// funneling through one serial queue. Only usable via the batched dispatch
// path (Device::create_command_buffer(queue), Pipeline::run(..., cb=...)):
// a Pipeline's *self-contained* dispatch (no CommandBuffer given) always
// targets the Device's own default queue, the one it was compiled against.
class Queue {
public:
    // Takes ownership of an already-created MTL::CommandQueue* (Device::
    // create_queue() makes it via device_->newCommandQueue()) and shares a
    // QueueState for tracking async GPU errors and in-flight work.
    Queue(MTL::CommandQueue* queue, std::shared_ptr<QueueState> state);
    ~Queue();

    MTL::CommandQueue*                 mtl() const { return queue_; }
    const std::shared_ptr<QueueState>& state() const { return state_; }

    // Blocks until all wait=False work already submitted on this Queue has
    // finished (or timeout_ms elapses), then raises GPUError if any failed.
    bool synchronize(std::optional<uint64_t> timeout_ms = std::nullopt);

    std::optional<std::string> take_unreported_error();
    void inject_error_for_testing(const std::string& message);
    void fail_next_async_for_testing(const std::string& reason);

private:
    MTL::CommandQueue*          queue_;  // +1 owned
    std::shared_ptr<QueueState> state_;
};

} // namespace mtlpy
