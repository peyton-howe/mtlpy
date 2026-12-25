#include "factory.h"
#include "guided_filter.h"
#include "histogram.h"
#include "image_op.h"
#include "kernels.h"
#include "matrix.h"
#include "../queue_state.h"

namespace mtlpy {

MPSImageFactory::MPSImageFactory(MTL::Device* device, MTL::CommandQueue* queue,
                                 std::shared_ptr<QueueState> queue_state)
    : device_(device), queue_(queue), queue_state_(std::move(queue_state))
{
}

MPSImageOp* MPSImageFactory::gaussian_blur(float sigma, uint32_t edge_mode) {
    return new MPSImageOp(mps::gaussian_blur(device_, sigma, edge_mode), queue_, queue_state_, "MPS gaussian_blur");
}

MPSImageOp* MPSImageFactory::box_blur(uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode) {
    return new MPSImageOp(mps::box_blur(device_, kernel_width, kernel_height, edge_mode), queue_, queue_state_, "MPS box_blur");
}

MPSImageOp* MPSImageFactory::tent_blur(uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode) {
    return new MPSImageOp(mps::tent_blur(device_, kernel_width, kernel_height, edge_mode), queue_, queue_state_, "MPS tent_blur");
}

MPSImageOp* MPSImageFactory::sobel(const std::optional<std::array<float, 3>>& color_transform, uint32_t edge_mode) {
    return new MPSImageOp(mps::sobel(device_, color_transform, edge_mode), queue_, queue_state_, "MPS sobel");
}

MPSImageOp* MPSImageFactory::laplacian(float bias, uint32_t edge_mode) {
    return new MPSImageOp(mps::laplacian(device_, bias, edge_mode), queue_, queue_state_, "MPS laplacian");
}

MPSImageOp* MPSImageFactory::median(uint32_t kernel_diameter, uint32_t edge_mode) {
    return new MPSImageOp(mps::median(device_, kernel_diameter, edge_mode), queue_, queue_state_, "MPS median");
}

MPSImageOp* MPSImageFactory::area_max(uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode) {
    return new MPSImageOp(mps::area_max(device_, kernel_width, kernel_height, edge_mode), queue_, queue_state_, "MPS area_max");
}

MPSImageOp* MPSImageFactory::area_min(uint32_t kernel_width, uint32_t kernel_height, uint32_t edge_mode) {
    return new MPSImageOp(mps::area_min(device_, kernel_width, kernel_height, edge_mode), queue_, queue_state_, "MPS area_min");
}

MPSImageOp* MPSImageFactory::dilate(uint32_t kernel_width, uint32_t kernel_height,
                                    const std::vector<float>& values, uint32_t edge_mode) {
    return new MPSImageOp(mps::dilate(device_, kernel_width, kernel_height, values, edge_mode),
                          queue_, queue_state_, "MPS dilate");
}

MPSImageOp* MPSImageFactory::erode(uint32_t kernel_width, uint32_t kernel_height,
                                   const std::vector<float>& values, uint32_t edge_mode) {
    return new MPSImageOp(mps::erode(device_, kernel_width, kernel_height, values, edge_mode),
                          queue_, queue_state_, "MPS erode");
}

MPSImageOp* MPSImageFactory::threshold_binary(float threshold_value, float maximum_value,
                                              const std::optional<std::array<float, 3>>& color_transform,
                                              uint32_t edge_mode) {
    return new MPSImageOp(mps::threshold_binary(device_, threshold_value, maximum_value, color_transform, edge_mode),
                          queue_, queue_state_, "MPS threshold_binary");
}

MPSImageOp* MPSImageFactory::threshold_binary_inverse(float threshold_value, float maximum_value,
                                                      const std::optional<std::array<float, 3>>& color_transform,
                                                      uint32_t edge_mode) {
    return new MPSImageOp(mps::threshold_binary_inverse(device_, threshold_value, maximum_value, color_transform, edge_mode),
                          queue_, queue_state_, "MPS threshold_binary_inverse");
}

MPSImageOp* MPSImageFactory::threshold_truncate(float threshold_value,
                                                const std::optional<std::array<float, 3>>& color_transform,
                                                uint32_t edge_mode) {
    return new MPSImageOp(mps::threshold_truncate(device_, threshold_value, color_transform, edge_mode),
                          queue_, queue_state_, "MPS threshold_truncate");
}

MPSImageOp* MPSImageFactory::threshold_to_zero(float threshold_value,
                                               const std::optional<std::array<float, 3>>& color_transform,
                                               uint32_t edge_mode) {
    return new MPSImageOp(mps::threshold_to_zero(device_, threshold_value, color_transform, edge_mode),
                          queue_, queue_state_, "MPS threshold_to_zero");
}

MPSImageOp* MPSImageFactory::threshold_to_zero_inverse(float threshold_value,
                                                       const std::optional<std::array<float, 3>>& color_transform,
                                                       uint32_t edge_mode) {
    return new MPSImageOp(mps::threshold_to_zero_inverse(device_, threshold_value, color_transform, edge_mode),
                          queue_, queue_state_, "MPS threshold_to_zero_inverse");
}

MPSImageOp* MPSImageFactory::convolution(uint32_t kernel_width, uint32_t kernel_height,
                                         const std::vector<float>& weights, float bias, uint32_t edge_mode) {
    return new MPSImageOp(mps::convolution(device_, kernel_width, kernel_height, weights, bias, edge_mode),
                          queue_, queue_state_, "MPS convolution");
}

MPSImageOp* MPSImageFactory::lanczos_scale(uint32_t edge_mode) {
    return new MPSImageOp(mps::lanczos_scale(device_, edge_mode), queue_, queue_state_, "MPS lanczos_scale");
}

MPSImageOp* MPSImageFactory::bilinear_scale(uint32_t edge_mode) {
    return new MPSImageOp(mps::bilinear_scale(device_, edge_mode), queue_, queue_state_, "MPS bilinear_scale");
}

MPSImageOp* MPSImageFactory::integral(uint32_t edge_mode) {
    return new MPSImageOp(mps::integral(device_, edge_mode), queue_, queue_state_, "MPS integral");
}

MPSImageOp* MPSImageFactory::integral_of_squares(uint32_t edge_mode) {
    return new MPSImageOp(mps::integral_of_squares(device_, edge_mode), queue_, queue_state_, "MPS integral_of_squares");
}

MPSImageOp* MPSImageFactory::euclidean_distance_transform(const std::optional<float>& search_limit_radius,
                                                          uint32_t edge_mode) {
    return new MPSImageOp(mps::euclidean_distance_transform(device_, search_limit_radius, edge_mode),
                          queue_, queue_state_, "MPS euclidean_distance_transform");
}

MPSImageOp* MPSImageFactory::transpose(uint32_t edge_mode) {
    return new MPSImageOp(mps::transpose(device_, edge_mode), queue_, queue_state_, "MPS transpose");
}

MPSImageOp* MPSImageFactory::statistics_mean_and_variance() {
    return new MPSImageOp(mps::statistics_mean_and_variance(device_), queue_, queue_state_,
                          "MPS statistics_mean_and_variance");
}

MPSImageOp* MPSImageFactory::statistics_min_and_max() {
    return new MPSImageOp(mps::statistics_min_and_max(device_), queue_, queue_state_,
                          "MPS statistics_min_and_max");
}

MPSImageOp* MPSImageFactory::reduce_row(uint32_t reduce_op) {
    return new MPSImageOp(mps::reduce_row(device_, reduce_op), queue_, queue_state_, "MPS reduce_row");
}

MPSImageOp* MPSImageFactory::reduce_column(uint32_t reduce_op) {
    return new MPSImageOp(mps::reduce_column(device_, reduce_op), queue_, queue_state_, "MPS reduce_column");
}

MPSHistogram* MPSImageFactory::histogram(uint32_t num_bins, bool include_alpha,
                                         const std::array<float, 4>& min_value,
                                         const std::array<float, 4>& max_value) {
    return new MPSHistogram(mps::histogram(device_, num_bins, include_alpha, min_value, max_value),
                            queue_, queue_state_);
}

MPSHistogramEqualization* MPSImageFactory::histogram_equalization(
    uint32_t num_bins, bool include_alpha,
    const std::array<float, 4>& min_value,
    const std::array<float, 4>& max_value) {
    void* eq = mps::histogram_equalization(device_, num_bins, include_alpha, min_value, max_value);
    void* hist = nullptr;
    try {
        hist = mps::histogram(device_, num_bins, include_alpha, min_value, max_value);
    } catch (...) {
        // MPSHistogramEqualization ctor takes ownership of both; clean up eq via temp wrapper if hist fails
        MPSImageOp tmp(eq, queue_, queue_state_, "");
        throw;
    }
    return new MPSHistogramEqualization(eq, hist, device_, queue_, queue_state_);
}

MPSGuidedFilter* MPSImageFactory::guided_filter(uint32_t kernel_diameter, float epsilon,
                                                float reconstruct_scale, float reconstruct_offset) {
    return new MPSGuidedFilter(
        mps::guided_filter(device_, kernel_diameter, epsilon, reconstruct_scale, reconstruct_offset),
        device_, queue_, queue_state_);
}

MPSMatrixMul* MPSImageFactory::matmul(size_t M, size_t N, size_t K,
                                      bool transpose_left, bool transpose_right,
                                      double alpha, double beta) {
    return new MPSMatrixMul(device_, queue_, queue_state_, M, N, K,
                            transpose_left, transpose_right, alpha, beta);
}

MPSMatrixVecMul* MPSImageFactory::matvec(size_t rows, size_t cols, bool transpose,
                                         double alpha, double beta) {
    return new MPSMatrixVecMul(device_, queue_, queue_state_, rows, cols, transpose, alpha, beta);
}

MPSMatrixTopK* MPSImageFactory::top_k(size_t k) {
    return new MPSMatrixTopK(device_, queue_, queue_state_, k);
}

MPSMatrixRandom* MPSImageFactory::random(uint32_t distribution, uint32_t dtype, uint64_t seed,
                                         float low, float high, float mean, float stddev) {
    return new MPSMatrixRandom(device_, queue_, queue_state_, distribution, dtype, seed,
                               low, high, mean, stddev);
}

MPSMatrixLUSolve* MPSImageFactory::lu_solve(size_t order, size_t nrhs, bool transpose) {
    return new MPSMatrixLUSolve(device_, queue_, queue_state_, order, nrhs, transpose);
}

MPSMatrixCholeskySolve* MPSImageFactory::cholesky_solve(size_t order, size_t nrhs, bool lower) {
    return new MPSMatrixCholeskySolve(device_, queue_, queue_state_, order, nrhs, lower);
}

MPSMatrixTriangularSolve* MPSImageFactory::triangular_solve(size_t order, size_t nrhs,
                                                            bool upper, bool transpose, bool unit,
                                                            bool right, double alpha) {
    return new MPSMatrixTriangularSolve(device_, queue_, queue_state_, order, nrhs,
                                        upper, transpose, unit, right, alpha);
}

} // namespace mtlpy
