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

id<MTLDevice> bridge_device(MTL::Device* device) {
    return (__bridge id<MTLDevice>)(void*)device;
}

MPSImageEdgeMode to_edge_mode(uint32_t mode) {
    switch (mode) {
        case EdgeModeZero:  return MPSImageEdgeModeZero;
        case EdgeModeClamp: return MPSImageEdgeModeClamp;
        default:
            throw std::invalid_argument("Invalid MPS edge_mode: " + std::to_string(mode));
    }
}

void* retain(id kernel) {
    if (!kernel)
        throw std::runtime_error("Failed to create MPS kernel (device may not support MPS)");
    return (void*)CFBridgingRetain(kernel);
}

void* retain_unary(MPSUnaryImageKernel* kernel, uint32_t edge_mode) {
    if (!kernel)
        throw std::runtime_error("Failed to create MPS kernel (device may not support MPS)");
    kernel.edgeMode = to_edge_mode(edge_mode);
    return (void*)CFBridgingRetain(kernel);
}

MPSImageHistogramInfo make_histogram_info(uint32_t num_bins, bool include_alpha,
                                          const std::array<float, 4>& min_value,
                                          const std::array<float, 4>& max_value) {
    MPSImageHistogramInfo info;
    info.numberOfHistogramEntries = num_bins;
    info.histogramForAlpha = include_alpha ? YES : NO;
    info.minPixelValue = (vector_float4){min_value[0], min_value[1], min_value[2], min_value[3]};
    info.maxPixelValue = (vector_float4){max_value[0], max_value[1], max_value[2], max_value[3]};
    return info;
}

} // namespace

void* gaussian_blur(MTL::Device* device, float sigma, uint32_t edge_mode) {
    if (!std::isfinite(sigma) || sigma <= 0.0f)
        throw std::invalid_argument("sigma must be a positive finite number");
    @autoreleasepool {
        return retain_unary(
            [[MPSImageGaussianBlur alloc] initWithDevice:bridge_device(device) sigma:sigma],
            edge_mode);
    }
}

void* box_blur(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageBox alloc] initWithDevice:bridge_device(device)
                                    kernelWidth:kernel_width
                                   kernelHeight:kernel_height],
            edge_mode);
    }
}

void* tent_blur(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageTent alloc] initWithDevice:bridge_device(device)
                                     kernelWidth:kernel_width
                                    kernelHeight:kernel_height],
            edge_mode);
    }
}

void* sobel(MTL::Device* device, const std::optional<std::array<float, 3>>& color_transform,
            uint32_t edge_mode) {
    @autoreleasepool {
        MPSImageSobel* k = color_transform.has_value()
            ? [[MPSImageSobel alloc] initWithDevice:bridge_device(device)
                           linearGrayColorTransform:color_transform->data()]
            : [[MPSImageSobel alloc] initWithDevice:bridge_device(device)];
        return retain_unary(k, edge_mode);
    }
}

void* laplacian(MTL::Device* device, float bias, uint32_t edge_mode) {
    @autoreleasepool {
        MPSImageLaplacian* k = [[MPSImageLaplacian alloc] initWithDevice:bridge_device(device)];
        if (k)
            k.bias = bias;
        return retain_unary(k, edge_mode);
    }
}

void* median(MTL::Device* device, uint32_t kernel_diameter, uint32_t edge_mode) {
    @autoreleasepool {
        const NSUInteger max_d = [MPSImageMedian maxKernelDiameter];
        const NSUInteger min_d = [MPSImageMedian minKernelDiameter];
        if (kernel_diameter < min_d || kernel_diameter > max_d || kernel_diameter % 2 == 0) {
            throw std::invalid_argument(
                "kernel_diameter must be an odd integer between " +
                std::to_string(min_d) + " and " + std::to_string(max_d) +
                ", got " + std::to_string(kernel_diameter));
        }
        return retain_unary(
            [[MPSImageMedian alloc] initWithDevice:bridge_device(device)
                                    kernelDiameter:kernel_diameter],
            edge_mode);
    }
}

void* area_max(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageAreaMax alloc] initWithDevice:bridge_device(device)
                                        kernelWidth:kernel_width
                                       kernelHeight:kernel_height],
            edge_mode);
    }
}

void* area_min(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageAreaMin alloc] initWithDevice:bridge_device(device)
                                        kernelWidth:kernel_width
                                       kernelHeight:kernel_height],
            edge_mode);
    }
}

void* dilate(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
             const std::vector<float>& values, uint32_t edge_mode) {
    if (values.size() != static_cast<size_t>(kernel_width) * kernel_height)
        throw std::invalid_argument("values length must equal kernel_width * kernel_height");
    @autoreleasepool {
        return retain_unary(
            [[MPSImageDilate alloc] initWithDevice:bridge_device(device)
                                       kernelWidth:kernel_width
                                      kernelHeight:kernel_height
                                            values:values.data()],
            edge_mode);
    }
}

void* erode(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
            const std::vector<float>& values, uint32_t edge_mode) {
    if (values.size() != static_cast<size_t>(kernel_width) * kernel_height)
        throw std::invalid_argument("values length must equal kernel_width * kernel_height");
    @autoreleasepool {
        return retain_unary(
            [[MPSImageErode alloc] initWithDevice:bridge_device(device)
                                      kernelWidth:kernel_width
                                     kernelHeight:kernel_height
                                           values:values.data()],
            edge_mode);
    }
}

void* threshold_binary(MTL::Device* device, float threshold_value, float maximum_value,
                       const std::optional<std::array<float, 3>>& color_transform,
                       uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageThresholdBinary alloc] initWithDevice:bridge_device(device)
                                             thresholdValue:threshold_value
                                               maximumValue:maximum_value
                                   linearGrayColorTransform:color_transform ? color_transform->data() : NULL],
            edge_mode);
    }
}

void* threshold_binary_inverse(MTL::Device* device, float threshold_value, float maximum_value,
                               const std::optional<std::array<float, 3>>& color_transform,
                               uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageThresholdBinaryInverse alloc] initWithDevice:bridge_device(device)
                                                    thresholdValue:threshold_value
                                                      maximumValue:maximum_value
                                          linearGrayColorTransform:color_transform ? color_transform->data() : NULL],
            edge_mode);
    }
}

void* threshold_truncate(MTL::Device* device, float threshold_value,
                         const std::optional<std::array<float, 3>>& color_transform,
                         uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageThresholdTruncate alloc] initWithDevice:bridge_device(device)
                                               thresholdValue:threshold_value
                                     linearGrayColorTransform:color_transform ? color_transform->data() : NULL],
            edge_mode);
    }
}

void* threshold_to_zero(MTL::Device* device, float threshold_value,
                        const std::optional<std::array<float, 3>>& color_transform,
                        uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageThresholdToZero alloc] initWithDevice:bridge_device(device)
                                             thresholdValue:threshold_value
                                   linearGrayColorTransform:color_transform ? color_transform->data() : NULL],
            edge_mode);
    }
}

void* threshold_to_zero_inverse(MTL::Device* device, float threshold_value,
                                const std::optional<std::array<float, 3>>& color_transform,
                                uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageThresholdToZeroInverse alloc] initWithDevice:bridge_device(device)
                                                    thresholdValue:threshold_value
                                          linearGrayColorTransform:color_transform ? color_transform->data() : NULL],
            edge_mode);
    }
}

void* convolution(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
                  const std::vector<float>& weights, float bias, uint32_t edge_mode) {
    if (weights.size() != static_cast<size_t>(kernel_width) * kernel_height)
        throw std::invalid_argument("weights length must equal kernel_width * kernel_height");
    @autoreleasepool {
        MPSImageConvolution* k = [[MPSImageConvolution alloc] initWithDevice:bridge_device(device)
                                                                 kernelWidth:kernel_width
                                                                kernelHeight:kernel_height
                                                                     weights:weights.data()];
        if (k)
            k.bias = bias;
        return retain_unary(k, edge_mode);
    }
}

void* lanczos_scale(MTL::Device* device, uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageLanczosScale alloc] initWithDevice:bridge_device(device)],
            edge_mode);
    }
}

void* bilinear_scale(MTL::Device* device, uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageBilinearScale alloc] initWithDevice:bridge_device(device)],
            edge_mode);
    }
}

void* integral(MTL::Device* device, uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageIntegral alloc] initWithDevice:bridge_device(device)],
            edge_mode);
    }
}

void* integral_of_squares(MTL::Device* device, uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageIntegralOfSquares alloc] initWithDevice:bridge_device(device)],
            edge_mode);
    }
}

void* euclidean_distance_transform(MTL::Device* device,
                                   const std::optional<float>& search_limit_radius,
                                   uint32_t edge_mode) {
    if (search_limit_radius.has_value() && (!std::isfinite(*search_limit_radius) || *search_limit_radius <= 0.0f))
        throw std::invalid_argument("search_limit_radius must be a positive finite number");
    @autoreleasepool {
        MPSImageEuclideanDistanceTransform* k =
            [[MPSImageEuclideanDistanceTransform alloc] initWithDevice:bridge_device(device)];
        if (k && search_limit_radius.has_value())
            k.searchLimitRadius = *search_limit_radius;
        return retain_unary(k, edge_mode);
    }
}

void* transpose(MTL::Device* device, uint32_t edge_mode) {
    @autoreleasepool {
        return retain_unary(
            [[MPSImageTranspose alloc] initWithDevice:bridge_device(device)],
            edge_mode);
    }
}

void* statistics_mean_and_variance(MTL::Device* device) {
    @autoreleasepool {
        return retain([[MPSImageStatisticsMeanAndVariance alloc] initWithDevice:bridge_device(device)]);
    }
}

void* statistics_min_and_max(MTL::Device* device) {
    @autoreleasepool {
        return retain([[MPSImageStatisticsMinAndMax alloc] initWithDevice:bridge_device(device)]);
    }
}

void* reduce_row(MTL::Device* device, uint32_t reduce_op) {
    @autoreleasepool {
        id<MTLDevice> dev = bridge_device(device);
        switch (reduce_op) {
            case ReduceSum:  return retain([[MPSImageReduceRowSum alloc] initWithDevice:dev]);
            case ReduceMean: return retain([[MPSImageReduceRowMean alloc] initWithDevice:dev]);
            case ReduceMin:  return retain([[MPSImageReduceRowMin alloc] initWithDevice:dev]);
            case ReduceMax:  return retain([[MPSImageReduceRowMax alloc] initWithDevice:dev]);
            default:
                throw std::invalid_argument("Invalid reduce op: " + std::to_string(reduce_op));
        }
    }
}

void* reduce_column(MTL::Device* device, uint32_t reduce_op) {
    @autoreleasepool {
        id<MTLDevice> dev = bridge_device(device);
        switch (reduce_op) {
            case ReduceSum:  return retain([[MPSImageReduceColumnSum alloc] initWithDevice:dev]);
            case ReduceMean: return retain([[MPSImageReduceColumnMean alloc] initWithDevice:dev]);
            case ReduceMin:  return retain([[MPSImageReduceColumnMin alloc] initWithDevice:dev]);
            case ReduceMax:  return retain([[MPSImageReduceColumnMax alloc] initWithDevice:dev]);
            default:
                throw std::invalid_argument("Invalid reduce op: " + std::to_string(reduce_op));
        }
    }
}

void* histogram(MTL::Device* device, uint32_t num_bins, bool include_alpha,
                const std::array<float, 4>& min_value, const std::array<float, 4>& max_value) {
    @autoreleasepool {
        MPSImageHistogramInfo info = make_histogram_info(num_bins, include_alpha, min_value, max_value);
        return retain([[MPSImageHistogram alloc] initWithDevice:bridge_device(device) histogramInfo:&info]);
    }
}

void* histogram_equalization(MTL::Device* device, uint32_t num_bins, bool include_alpha,
                             const std::array<float, 4>& min_value, const std::array<float, 4>& max_value) {
    @autoreleasepool {
        MPSImageHistogramInfo info = make_histogram_info(num_bins, include_alpha, min_value, max_value);
        return retain([[MPSImageHistogramEqualization alloc] initWithDevice:bridge_device(device)
                                                              histogramInfo:&info]);
    }
}

void* guided_filter(MTL::Device* device, uint32_t kernel_diameter, float epsilon,
                    float reconstruct_scale, float reconstruct_offset) {
    if (kernel_diameter == 0 || kernel_diameter % 2 == 0)
        throw std::invalid_argument("kernel_diameter must be a positive odd integer");
    if (!std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("epsilon must be a finite non-negative number");
    @autoreleasepool {
        MPSImageGuidedFilter* k =
            [[MPSImageGuidedFilter alloc] initWithDevice:bridge_device(device)
                                          kernelDiameter:kernel_diameter];
        if (k) {
            k.epsilon = epsilon;
            k.reconstructScale = reconstruct_scale;
            k.reconstructOffset = reconstruct_offset;
        }
        return retain(k);
    }
}

} // namespace mtlpy::mps
