#include "histogram.h"
#include "commit_helper.h"
#include "../buffer.h"
#include "../texture.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdexcept>

#if !__has_feature(objc_arc)
#error "csrc/mps/histogram.mm must be compiled with -fobjc-arc"
#endif

namespace mtlpy {

MPSHistogram::MPSHistogram(void* kernel, MTL::CommandQueue* queue,
                           std::shared_ptr<QueueState> queue_state)
    : kernel_(kernel), queue_(queue), queue_state_(std::move(queue_state))
{
}

MPSHistogram::~MPSHistogram() {
    @autoreleasepool {
        CFBridgingRelease(kernel_);
    }
}

size_t MPSHistogram::required_size(Texture* src) const {
    @autoreleasepool {
        MPSImageHistogram* hist = (__bridge MPSImageHistogram*)kernel_;
        id<MTLTexture> srcTex = (__bridge id<MTLTexture>)(void*)src->mtl();
        return [hist histogramSizeForSourceFormat:srcTex.pixelFormat];
    }
}

std::pair<double, double> MPSHistogram::run(Texture* src, Buffer* dst, size_t offset, bool wait) {
    if (offset % 32 != 0)
        throw std::invalid_argument("MPS histogram offset must be a multiple of 32 bytes");

    @autoreleasepool {
        queue_state_->throw_if_error();

        MPSImageHistogram* hist = (__bridge MPSImageHistogram*)kernel_;
        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;

        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        id<MTLTexture> srcTex = (__bridge id<MTLTexture>)(void*)src->mtl();
        id<MTLBuffer> dstBuf = (__bridge id<MTLBuffer>)(void*)dst->mtl();

        [hist encodeToCommandBuffer:cmd sourceTexture:srcTex histogram:dstBuf histogramOffset:offset];
        return mps::commit_command_buffer(cmd, wait, queue_state_, "MPS histogram");
    }
}

MPSHistogramEqualization::MPSHistogramEqualization(
    void* eq_kernel, void* hist_kernel,
    MTL::Device* device, MTL::CommandQueue* queue,
    std::shared_ptr<QueueState> queue_state)
    : eq_kernel_(eq_kernel), hist_kernel_(hist_kernel),
      device_(device), queue_(queue), queue_state_(std::move(queue_state))
{
}

MPSHistogramEqualization::~MPSHistogramEqualization() {
    @autoreleasepool {
        CFBridgingRelease(eq_kernel_);
        CFBridgingRelease(hist_kernel_);
    }
}

size_t MPSHistogramEqualization::required_size(Texture* src) const {
    @autoreleasepool {
        MPSImageHistogram* hist = (__bridge MPSImageHistogram*)hist_kernel_;
        id<MTLTexture> srcTex = (__bridge id<MTLTexture>)(void*)src->mtl();
        return [hist histogramSizeForSourceFormat:srcTex.pixelFormat];
    }
}

std::pair<double, double> MPSHistogramEqualization::run(
    Texture* src, Texture* dst, Buffer* histogram_buf, size_t offset, bool wait)
{
    if (histogram_buf && offset % 32 != 0)
        throw std::invalid_argument("MPS histogram_equalization offset must be a multiple of 32 bytes");

    @autoreleasepool {
        queue_state_->throw_if_error();

        MPSImageHistogramEqualization* eq = (__bridge MPSImageHistogramEqualization*)eq_kernel_;
        MPSImageHistogram* hist = (__bridge MPSImageHistogram*)hist_kernel_;
        id<MTLDevice> mtlDevice = (__bridge id<MTLDevice>)(void*)device_;
        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;

        id<MTLTexture> srcTex = (__bridge id<MTLTexture>)(void*)src->mtl();
        id<MTLTexture> dstTex = (__bridge id<MTLTexture>)(void*)dst->mtl();
        const size_t needed = [hist histogramSizeForSourceFormat:srcTex.pixelFormat];

        if (histogram_buf) {
            const size_t total = histogram_buf->size_bytes();
            if (offset > total || total - offset < needed) {
                throw std::invalid_argument(
                    "MPS histogram_equalization buffer too small: need " + std::to_string(needed) +
                    " bytes at offset " + std::to_string(offset) +
                    ", buffer has " + std::to_string(total) + " bytes");
            }
        }

        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        id<MTLBuffer> histBuf = nil;
        size_t histOffset = 0;
        if (histogram_buf) {
            histBuf = (__bridge id<MTLBuffer>)(void*)histogram_buf->mtl();
            histOffset = offset;
        } else {
            histBuf = [mtlDevice newBufferWithLength:needed options:MTLResourceStorageModePrivate];
            if (!histBuf)
                throw std::runtime_error("Failed to allocate temporary histogram buffer");
            [hist encodeToCommandBuffer:cmd sourceTexture:srcTex histogram:histBuf histogramOffset:0];
        }

        [eq encodeTransformToCommandBuffer:cmd
                             sourceTexture:srcTex
                                 histogram:histBuf
                           histogramOffset:histOffset];
        [eq encodeToCommandBuffer:cmd sourceTexture:srcTex destinationTexture:dstTex];
        return mps::commit_command_buffer(cmd, wait, queue_state_, "MPS histogram_equalization");
    }
}

} // namespace mtlpy
