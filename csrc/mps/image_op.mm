#include "image_op.h"
#include "commit_helper.h"
#include "kernels.h"
#include "../texture.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdexcept>
#include <string>

#if !__has_feature(objc_arc)
#error "csrc/mps/image_op.mm must be compiled with -fobjc-arc"
#endif

namespace mtlpy {

MPSImageOp::MPSImageOp(void* kernel, MTL::CommandQueue* queue,
                       std::shared_ptr<QueueState> queue_state, const char* op_name)
    : kernel_(kernel), queue_(queue), queue_state_(std::move(queue_state)), op_name_(op_name)
{
}

MPSImageOp::~MPSImageOp() {
    @autoreleasepool {
        CFBridgingRelease(kernel_);
    }
}

uint32_t MPSImageOp::edge_mode() const {
    MPSUnaryImageKernel* op = (__bridge MPSUnaryImageKernel*)kernel_;
    return op.edgeMode == MPSImageEdgeModeClamp ? mps::EdgeModeClamp : mps::EdgeModeZero;
}

void MPSImageOp::set_edge_mode(uint32_t mode) {
    MPSUnaryImageKernel* op = (__bridge MPSUnaryImageKernel*)kernel_;
    switch (mode) {
        case mps::EdgeModeZero:  op.edgeMode = MPSImageEdgeModeZero; break;
        case mps::EdgeModeClamp: op.edgeMode = MPSImageEdgeModeClamp; break;
        default:
            throw std::invalid_argument("Invalid MPS edge_mode: " + std::to_string(mode));
    }
}

std::pair<double, double> MPSImageOp::run(Texture* src, Texture* dst, bool wait) {
    @autoreleasepool {
        queue_state_->throw_if_error();

        MPSUnaryImageKernel* op = (__bridge MPSUnaryImageKernel*)kernel_;
        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;

        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        id<MTLTexture> srcTex = (__bridge id<MTLTexture>)(void*)src->mtl();
        id<MTLTexture> dstTex = (__bridge id<MTLTexture>)(void*)dst->mtl();

        [op encodeToCommandBuffer:cmd sourceTexture:srcTex destinationTexture:dstTex];
        return mps::commit_command_buffer(cmd, wait, queue_state_, op_name_);
    }
}

} // namespace mtlpy
