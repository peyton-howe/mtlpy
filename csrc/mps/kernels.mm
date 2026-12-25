#include "kernels.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cmath>
#include <stdexcept>
#include <string>

#if !__has_feature(objc_arc)
#error "csrc/mps/kernels.mm must be compiled with -fobjc-arc"
#endif

namespace mtlpy::mps {

namespace {

// metal-cpp's NS::Object (which MTL::Device derives from) inherits directly
// from objc_object with no added data members -- its pointer value *is*
// the underlying id, the same object real ObjC code would get back from
// MTLCreateSystemDefaultDevice(). This is a reinterpret, not a copy or a
// new allocation. Shared by every factory function below.
id<MTLDevice> bridge_device(MTL::Device* device) {
    return (__bridge id<MTLDevice>)(void*)device;
}

// CFBridgingRetain converts ARC's implicit ownership of an ObjC kernel
// object into a manual +1 reference this codebase can hold in a void* --
// balanced by MPSImageOp/MPSHistogram's destructor calling CFBridgingRelease.
// Every factory function below ends by passing its freshly-alloc'd kernel
// through this, so none of them need to repeat the CF-bridging boilerplate.
void* retain(id kernel) {
    if (!kernel)
        throw std::runtime_error("Failed to create MPS kernel (device may not support MPS)");
    return (void*)CFBridgingRetain(kernel);
}

} // namespace

void* gaussian_blur(MTL::Device* device, float sigma) {
    if (!std::isfinite(sigma) || sigma <= 0.0f)
        throw std::invalid_argument("sigma must be a positive finite number");
    @autoreleasepool {
        return retain([[MPSImageGaussianBlur alloc] initWithDevice:bridge_device(device) sigma:sigma]);
    }
}

void* box_blur(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height) {
    @autoreleasepool {
        return retain([[MPSImageBox alloc] initWithDevice:bridge_device(device)
                                               kernelWidth:kernel_width
                                              kernelHeight:kernel_height]);
    }
}

void* tent_blur(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height) {
    @autoreleasepool {
        return retain([[MPSImageTent alloc] initWithDevice:bridge_device(device)
                                                kernelWidth:kernel_width
                                               kernelHeight:kernel_height]);
    }
}

void* sobel(MTL::Device* device) {
    @autoreleasepool {
        return retain([[MPSImageSobel alloc] initWithDevice:bridge_device(device)]);
    }
}

void* laplacian(MTL::Device* device) {
    @autoreleasepool {
        return retain([[MPSImageLaplacian alloc] initWithDevice:bridge_device(device)]);
    }
}

void* median(MTL::Device* device, uint32_t kernel_diameter) {
    @autoreleasepool {
        const NSUInteger max_d = [MPSImageMedian maxKernelDiameter];
        const NSUInteger min_d = [MPSImageMedian minKernelDiameter];
        if (kernel_diameter < min_d || kernel_diameter > max_d || kernel_diameter % 2 == 0) {
            throw std::invalid_argument(
                "kernel_diameter must be an odd integer between " +
                std::to_string(min_d) + " and " + std::to_string(max_d) +
                ", got " + std::to_string(kernel_diameter));
        }
        return retain([[MPSImageMedian alloc] initWithDevice:bridge_device(device)
                                              kernelDiameter:kernel_diameter]);
    }
}

void* area_max(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height) {
    @autoreleasepool {
        return retain([[MPSImageAreaMax alloc] initWithDevice:bridge_device(device)
                                                   kernelWidth:kernel_width
                                                  kernelHeight:kernel_height]);
    }
}

void* area_min(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height) {
    @autoreleasepool {
        return retain([[MPSImageAreaMin alloc] initWithDevice:bridge_device(device)
                                                   kernelWidth:kernel_width
                                                  kernelHeight:kernel_height]);
    }
}

void* threshold_binary(MTL::Device* device, float threshold_value, float maximum_value) {
    @autoreleasepool {
        return retain([[MPSImageThresholdBinary alloc] initWithDevice:bridge_device(device)
                                                         thresholdValue:threshold_value
                                                           maximumValue:maximum_value
                                               linearGrayColorTransform:NULL]);
    }
}

void* convolution(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
                   const std::vector<float>& weights) {
    if (weights.size() != static_cast<size_t>(kernel_width) * kernel_height)
        throw std::invalid_argument("weights length must equal kernel_width * kernel_height");
    @autoreleasepool {
        return retain([[MPSImageConvolution alloc] initWithDevice:bridge_device(device)
                                                        kernelWidth:kernel_width
                                                       kernelHeight:kernel_height
                                                            weights:weights.data()]);
    }
}

void* lanczos_scale(MTL::Device* device) {
    @autoreleasepool {
        return retain([[MPSImageLanczosScale alloc] initWithDevice:bridge_device(device)]);
    }
}

void* bilinear_scale(MTL::Device* device) {
    @autoreleasepool {
        return retain([[MPSImageBilinearScale alloc] initWithDevice:bridge_device(device)]);
    }
}

void* histogram(MTL::Device* device, uint32_t num_bins, bool include_alpha,
                 const std::array<float, 4>& min_value, const std::array<float, 4>& max_value) {
    @autoreleasepool {
        MPSImageHistogramInfo info;
        info.numberOfHistogramEntries = num_bins;
        info.histogramForAlpha = include_alpha ? YES : NO;
        info.minPixelValue = (vector_float4){min_value[0], min_value[1], min_value[2], min_value[3]};
        info.maxPixelValue = (vector_float4){max_value[0], max_value[1], max_value[2], max_value[3]};
        return retain([[MPSImageHistogram alloc] initWithDevice:bridge_device(device) histogramInfo:&info]);
    }
}

} // namespace mtlpy::mps
