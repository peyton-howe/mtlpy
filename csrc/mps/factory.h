#pragma once
#include <Metal/Metal.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace mtlpy {

class MPSImageOp;
class MPSHistogram;
class MPSHistogramEqualization;
class MPSGuidedFilter;
class MPSMatrixMul;
class MPSMatrixVecMul;
class MPSMatrixTopK;
class MPSMatrixRandom;
class MPSMatrixLUSolve;
class MPSMatrixCholeskySolve;
class MPSMatrixTriangularSolve;
class QueueState;

// Entry point for MetalPerformanceShaders kernels (image filters, statistics,
// histograms, guided filter, and MPSMatrix linear algebra / RNG).
class MPSImageFactory {
public:
    MPSImageFactory(MTL::Device* device, MTL::CommandQueue* queue,
                    std::shared_ptr<QueueState> queue_state);

    // Image unary ops (Texture -> Texture)
    MPSImageOp* gaussian_blur(float sigma, uint32_t edge_mode = 0);
    MPSImageOp* box_blur(uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode = 0);
    MPSImageOp* tent_blur(uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode = 0);
    MPSImageOp* sobel(const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                      uint32_t edge_mode = 0);
    MPSImageOp* laplacian(float bias = 0.0f, uint32_t edge_mode = 0);
    MPSImageOp* median(uint32_t kernel_diameter, uint32_t edge_mode = 0);
    MPSImageOp* area_max(uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode = 0);
    MPSImageOp* area_min(uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode = 0);
    MPSImageOp* dilate(uint32_t kernel_width, uint32_t kernel_height,
                       const std::vector<float>& values, uint32_t edge_mode = 0);
    MPSImageOp* erode(uint32_t kernel_width, uint32_t kernel_height,
                      const std::vector<float>& values, uint32_t edge_mode = 0);
    MPSImageOp* threshold_binary(float threshold_value, float maximum_value,
                                 const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                                 uint32_t edge_mode = 0);
    MPSImageOp* threshold_binary_inverse(float threshold_value, float maximum_value,
                                         const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                                         uint32_t edge_mode = 0);
    MPSImageOp* threshold_truncate(float threshold_value,
                                   const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                                   uint32_t edge_mode = 0);
    MPSImageOp* threshold_to_zero(float threshold_value,
                                  const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                                  uint32_t edge_mode = 0);
    MPSImageOp* threshold_to_zero_inverse(float threshold_value,
                                          const std::optional<std::array<float, 3>>& color_transform = std::nullopt,
                                          uint32_t edge_mode = 0);
    MPSImageOp* convolution(uint32_t kernel_width, uint32_t kernel_height,
                            const std::vector<float>& weights, float bias = 0.0f,
                            uint32_t edge_mode = 0);
    MPSImageOp* lanczos_scale(uint32_t edge_mode = 0);
    MPSImageOp* bilinear_scale(uint32_t edge_mode = 0);
    MPSImageOp* integral(uint32_t edge_mode = 0);
    MPSImageOp* integral_of_squares(uint32_t edge_mode = 0);
    MPSImageOp* euclidean_distance_transform(const std::optional<float>& search_limit_radius = std::nullopt,
                                             uint32_t edge_mode = 0);
    MPSImageOp* transpose(uint32_t edge_mode = 0);
    MPSImageOp* statistics_mean_and_variance();
    MPSImageOp* statistics_min_and_max();
    MPSImageOp* reduce_row(uint32_t reduce_op);
    MPSImageOp* reduce_column(uint32_t reduce_op);

    // Multi-input / specialized image ops
    MPSHistogram* histogram(uint32_t num_bins, bool include_alpha,
                            const std::array<float, 4>& min_value,
                            const std::array<float, 4>& max_value);
    MPSHistogramEqualization* histogram_equalization(uint32_t num_bins, bool include_alpha,
                                                     const std::array<float, 4>& min_value,
                                                     const std::array<float, 4>& max_value);
    MPSGuidedFilter* guided_filter(uint32_t kernel_diameter, float epsilon,
                                   float reconstruct_scale, float reconstruct_offset);

    // Matrix linear algebra & RNG (Buffer -> Buffer)
    MPSMatrixMul* matmul(size_t M, size_t N, size_t K,
                         bool transpose_left, bool transpose_right,
                         double alpha, double beta);
    MPSMatrixVecMul* matvec(size_t rows, size_t cols, bool transpose,
                            double alpha, double beta);
    MPSMatrixTopK* top_k(size_t k);
    MPSMatrixRandom* random(uint32_t distribution, uint32_t dtype, uint64_t seed,
                            float low, float high, float mean, float stddev);
    MPSMatrixLUSolve* lu_solve(size_t order, size_t nrhs, bool transpose);
    MPSMatrixCholeskySolve* cholesky_solve(size_t order, size_t nrhs, bool lower);
    MPSMatrixTriangularSolve* triangular_solve(size_t order, size_t nrhs,
                                               bool upper, bool transpose, bool unit,
                                               bool right, double alpha);

private:
    MTL::Device*                device_;       // non-owning; owned by Device
    MTL::CommandQueue*          queue_;        // non-owning; owned by Device
    std::shared_ptr<QueueState> queue_state_;  // Device's default queue state
};

} // namespace mtlpy
