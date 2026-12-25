#pragma once
// Shared Objective-C++ helper for committing MPS command buffers on a
// QueueState, with full v0.7.0 async GPUError tracking and waitUntilCompleted
// handler synchronization. Include ONLY from -fobjc-arc .mm translation units.
#import <Metal/Metal.h>
#include "../metal_error.h"
#include "../queue_state.h"
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#if !__has_feature(objc_arc)
#error "csrc/mps/commit_helper.h must be included only from -fobjc-arc .mm files"
#endif

namespace mtlpy::mps {

inline std::string ns_error_message(NSError* err) {
    return err ? std::string(err.localizedDescription.UTF8String) : std::string("Unknown GPU error");
}

inline std::pair<double, double> commit_command_buffer(
    id<MTLCommandBuffer> cmd,
    bool wait,
    const std::shared_ptr<QueueState>& queue_state,
    const char* op_name
) {
    if (!wait) {
        auto ticket = queue_state->begin_async();
        struct FlightGuard {
            QueueState* state;
            uint64_t    seq;
            bool        active = true;
            ~FlightGuard() {
                if (active)
                    state->cancel_async(seq);
            }
        } flight_guard{queue_state.get(), ticket.seq};

        auto state = queue_state;
        const uint64_t seq = ticket.seq;
        const char* name = op_name;
        std::string injected = std::move(ticket.injected_failure);
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            @autoreleasepool {
                const bool failed = (cb.status == MTLCommandBufferStatusError);
                const bool has_injected = !injected.empty();
                if (!failed && !has_injected) {
                    state->finish_async_ok(seq);
                    return;
                }
                std::string err_msg;
                try {
                    if (failed) {
                        err_msg = std::string(name) + " failed: " + ns_error_message(cb.error);
                    } else {
                        err_msg = std::string(name) + " failed: " + injected;
                    }
                } catch (...) {
                    err_msg = std::string(name) + " failed: Unknown GPU error";
                }
                state->finish_async(seq, err_msg);
            }
        }];
        flight_guard.active = false;
        [cmd commit];
        return {0.0, 0.0};
    }

    const uint64_t prior = queue_state->latest_active_seq();
    [cmd commit];
    [cmd waitUntilCompleted];
    if (prior > 0)
        queue_state->wait_until_seq(prior);
    queue_state->throw_if_error();
    if (cmd.status == MTLCommandBufferStatusError)
        throw GPUError(std::string(op_name) + " failed: " + ns_error_message(cmd.error));
    return {cmd.GPUStartTime, cmd.GPUEndTime};
}

} // namespace mtlpy::mps
