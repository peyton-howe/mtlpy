#include "guided_filter.h"
#include "commit_helper.h"
#include "../texture.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdexcept>

#if !__has_feature(objc_arc)
#error "csrc/mps/guided_filter.mm must be compiled with -fobjc-arc"
#endif

namespace mtlpy {

MPSGuidedFilter::MPSGuidedFilter(void* kernel, MTL::Device* device, MTL::CommandQueue* queue,
                                 std::shared_ptr<QueueState> queue_state)
    : kernel_(kernel), device_(device), queue_(queue), queue_state_(std::move(queue_state))
{
}

MPSGuidedFilter::~MPSGuidedFilter() {
    @autoreleasepool {
        CFBridgingRelease(kernel_);
    }
}

std::pair<double, double> MPSGuidedFilter::run(
    Texture* src, Texture* guide, Texture* dst,
    Texture* weights, bool single_channel_src, bool wait)
{
    @autoreleasepool {
        queue_state_->throw_if_error();

        MPSImageGuidedFilter* gf = (__bridge MPSImageGuidedFilter*)kernel_;
        id<MTLDevice> mtlDevice = (__bridge id<MTLDevice>)(void*)device_;
        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;

        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        id<MTLTexture> srcTex = (__bridge id<MTLTexture>)(void*)src->mtl();
        id<MTLTexture> guideTex = (__bridge id<MTLTexture>)(void*)guide->mtl();
        id<MTLTexture> dstTex = (__bridge id<MTLTexture>)(void*)dst->mtl();
        id<MTLTexture> weightsTex = weights ? (__bridge id<MTLTexture>)(void*)weights->mtl() : nil;

        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                               width:srcTex.width
                                                              height:srcTex.height
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        desc.storageMode = MTLStorageModePrivate;

        if (single_channel_src) {
            id<MTLTexture> coeff = [mtlDevice newTextureWithDescriptor:desc];
            if (!coeff)
                throw std::runtime_error("Failed to allocate guided filter coefficient texture");
            [gf encodeRegressionToCommandBuffer:cmd
                                  sourceTexture:srcTex
                                guidanceTexture:guideTex
                                 weightsTexture:weightsTex
                 destinationCoefficientsTexture:coeff];
            [gf encodeReconstructionToCommandBuffer:cmd
                                    guidanceTexture:guideTex
                                coefficientsTexture:coeff
                                 destinationTexture:dstTex];
        } else {
            id<MTLTexture> coeffA = [mtlDevice newTextureWithDescriptor:desc];
            id<MTLTexture> coeffB = [mtlDevice newTextureWithDescriptor:desc];
            if (!coeffA || !coeffB)
                throw std::runtime_error("Failed to allocate guided filter coefficient textures");
            [gf encodeRegressionToCommandBuffer:cmd
                                  sourceTexture:srcTex
                                guidanceTexture:guideTex
                                 weightsTexture:weightsTex
                destinationCoefficientsTextureA:coeffA
                destinationCoefficientsTextureB:coeffB];
            [gf encodeReconstructionToCommandBuffer:cmd
                                    guidanceTexture:guideTex
                               coefficientsTextureA:coeffA
                               coefficientsTextureB:coeffB
                                 destinationTexture:dstTex];
        }

        return mps::commit_command_buffer(cmd, wait, queue_state_, "MPS guided_filter");
    }
}

} // namespace mtlpy
