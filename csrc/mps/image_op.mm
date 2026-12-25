#include "image_op.h"
#include "../metal_error.h"
#include "../queue_state.h"
#include "../texture.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdexcept>
#include <string>

#if !__has_feature(objc_arc)
#error "csrc/mps/image_op.mm must be compiled with -fobjc-arc"
#endif

namespace mtlpy {

namespace {

std::string ns_error_message(NSError* err) {
    return err ? std::string(err.localizedDescription.UTF8String) : std::string("Unknown GPU error");
}

} // namespace

MPSImageOp::MPSImageOp(void* kernel, MTL::CommandQueue* queue,
                       std::shared_ptr<QueueState> queue_state, const char* op_name)
    : kernel_(kernel), queue_(queue), queue_state_(std::move(queue_state)), op_name_(op_name)
{
}

MPSImageOp::~MPSImageOp() {
    @autoreleasepool {
        // Balances the CFBridgingRetain done by whichever kernels.mm factory
        // function built kernel_ -- hands the +1 back to ARC, which releases it.
        CFBridgingRelease(kernel_);
    }
}

std::pair<double, double> MPSImageOp::run(Texture* src, Texture* dst, bool wait) {
    @autoreleasepool {
        // Surface any stored async GPU error on this queue BEFORE submitting new work.
        queue_state_->throw_if_error();

        // Every MPSUnaryImageKernel subclass answers to this same base-class
        // message, regardless of which concrete kernel kernel_ actually is.
        MPSUnaryImageKernel* op = (__bridge MPSUnaryImageKernel*)kernel_;
        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;

        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        id<MTLTexture> srcTex = (__bridge id<MTLTexture>)(void*)src->mtl();
        id<MTLTexture> dstTex = (__bridge id<MTLTexture>)(void*)dst->mtl();

        // encodeToCommandBuffer:sourceTexture:destinationTexture: does its own
        // internal dispatch(es) -- no threadgroup sizing or [[texture(n)]]
        // binding on our side at all.
        [op encodeToCommandBuffer:cmd sourceTexture:srcTex destinationTexture:dstTex];

        if (!wait) {
            auto ticket = queue_state_->begin_async();
            struct FlightGuard {
                QueueState* state;
                uint64_t    seq;
                bool        active = true;
                ~FlightGuard() {
                    if (active)
                        state->cancel_async(seq);
                }
            } flight_guard{queue_state_.get(), ticket.seq};

            auto state = queue_state_;
            const uint64_t seq = ticket.seq;
            const char* name = op_name_;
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

        const uint64_t prior = queue_state_->latest_active_seq();
        [cmd commit];
        [cmd waitUntilCompleted];
        if (prior > 0)
            queue_state_->wait_until_seq(prior);
        queue_state_->throw_if_error();
        if (cmd.status == MTLCommandBufferStatusError)
            throw GPUError(std::string(op_name_) + " failed: " + ns_error_message(cmd.error));
        return {cmd.GPUStartTime, cmd.GPUEndTime};
    }
}

} // namespace mtlpy
