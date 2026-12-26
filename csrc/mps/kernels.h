#pragma once
#include <Metal/Metal.hpp>
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace mtlpy::mps {

// Edge mode values matching MPSImageEdgeModeZero (0) / MPSImageEdgeModeClamp (1).
enum : uint32_t {
    EdgeModeZero  = 0,
    EdgeModeClamp = 1,
};

// Reduction op selector for MPSImageReduce{Row,Column}{Sum,Mean,Min,Max}.
enum : uint32_t {
    ReduceSum  = 0,
    ReduceMean = 1,
    ReduceMin  = 2,
    ReduceMax  = 3,
};

// Each function below builds one concrete MPSUnaryImageKernel subclass and
// returns it as an opaque, +1-owned (CFBridgingRetain'd) void* -- see
// kernels.mm for why void* (this header is included from plain .cpp units).
void* gaussian_blur(MTL::Device* device, float sigma, uint32_t edge_mode = EdgeModeZero);
void* box_blur(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
               uint32_t edge_mode = EdgeModeZero);
void* tent_blur(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
                uint32_t edge_mode = EdgeModeZero);
void* sobel(MTL::Device* device, const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
            uint32_t edge_mode = EdgeModeZero);
void* laplacian(MTL::Device* device, float bias = 0.0f, uint32_t edge_mode = EdgeModeZero);
void* median(MTL::Device* device, uint32_t kernel_diameter, uint32_t edge_mode = EdgeModeZero);
void* area_max(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
               uint32_t edge_mode = EdgeModeZero);
void* area_min(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
               uint32_t edge_mode = EdgeModeZero);
void* dilate(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
             const std::vector<float>& values, uint32_t edge_mode = EdgeModeZero);
void* erode(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
            const std::vector<float>& values, uint32_t edge_mode = EdgeModeZero);
void* threshold_binary(MTL::Device* device, float threshold_value, float maximum_value,
                       const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                       uint32_t edge_mode = EdgeModeZero);
void* threshold_binary_inverse(MTL::Device* device, float threshold_value, float maximum_value,
                               const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                               uint32_t edge_mode = EdgeModeZero);
void* threshold_truncate(MTL::Device* device, float threshold_value,
                         const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                         uint32_t edge_mode = EdgeModeZero);
void* threshold_to_zero(MTL::Device* device, float threshold_value,
                        const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                        uint32_t edge_mode = EdgeModeZero);
void* threshold_to_zero_inverse(MTL::Device* device, float threshold_value,
                                const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                                uint32_t edge_mode = EdgeModeZero);
void* convolution(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
                  const std::vector<float>& weights, float bias = 0.0f,
                  uint32_t edge_mode = EdgeModeZero);
void* lanczos_scale(MTL::Device* device, uint32_t edge_mode = EdgeModeZero);
void* bilinear_scale(MTL::Device* device, uint32_t edge_mode = EdgeModeZero);
void* integral(MTL::Device* device, uint32_t edge_mode = EdgeModeZero);
void* integral_of_squares(MTL::Device* device, uint32_t edge_mode = EdgeModeZero);
void* euclidean_distance_transform(MTL::Device* device,
                                   const std::optional<float>& search_limit_radius = std::nullopt,
                                   uint32_t edge_mode = EdgeModeZero);
void* transpose(MTL::Device* device, uint32_t edge_mode = EdgeModeZero);
void* statistics_mean_and_variance(MTL::Device* device);
void* statistics_min_and_max(MTL::Device* device);
void* reduce_row(MTL::Device* device, uint32_t reduce_op);
void* reduce_column(MTL::Device* device, uint32_t reduce_op);

// Non-MPSImageOp kernels:
void* histogram(MTL::Device* device, uint32_t num_bins, bool include_alpha,
                const std::array<float, 4>& min_value, const std::array<float, 4>& max_value);
void* histogram_equalization(MTL::Device* device, uint32_t num_bins, bool include_alpha,
                             const std::array<float, 4>& min_value, const std::array<float, 4>& max_value);
void* guided_filter(MTL::Device* device, uint32_t kernel_diameter, float epsilon,
                    float reconstruct_scale, float reconstruct_offset);

} // namespace mtlpy::mps
