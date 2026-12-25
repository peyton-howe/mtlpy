#include "factory.h"
#include "histogram.h"
#include "image_op.h"
#include "kernels.h"
#include "../queue_state.h"

namespace mtlpy {

MPSImageFactory::MPSImageFactory(MTL::Device* device, MTL::CommandQueue* queue,
                                 std::shared_ptr<QueueState> queue_state)
    : device_(device), queue_(queue), queue_state_(std::move(queue_state))
{
}

MPSImageOp* MPSImageFactory::gaussian_blur(float sigma) {
    return new MPSImageOp(mps::gaussian_blur(device_, sigma), queue_, queue_state_, "MPS gaussian_blur");
}

MPSImageOp* MPSImageFactory::box_blur(uint32_t kernel_width, uint32_t kernel_height) {
    return new MPSImageOp(mps::box_blur(device_, kernel_width, kernel_height), queue_, queue_state_, "MPS box_blur");
}

MPSImageOp* MPSImageFactory::tent_blur(uint32_t kernel_width, uint32_t kernel_height) {
    return new MPSImageOp(mps::tent_blur(device_, kernel_width, kernel_height), queue_, queue_state_, "MPS tent_blur");
}

MPSImageOp* MPSImageFactory::sobel() {
    return new MPSImageOp(mps::sobel(device_), queue_, queue_state_, "MPS sobel");
}

MPSImageOp* MPSImageFactory::laplacian() {
    return new MPSImageOp(mps::laplacian(device_), queue_, queue_state_, "MPS laplacian");
}

MPSImageOp* MPSImageFactory::median(uint32_t kernel_diameter) {
    return new MPSImageOp(mps::median(device_, kernel_diameter), queue_, queue_state_, "MPS median");
}

MPSImageOp* MPSImageFactory::area_max(uint32_t kernel_width, uint32_t kernel_height) {
    return new MPSImageOp(mps::area_max(device_, kernel_width, kernel_height), queue_, queue_state_, "MPS area_max");
}

MPSImageOp* MPSImageFactory::area_min(uint32_t kernel_width, uint32_t kernel_height) {
    return new MPSImageOp(mps::area_min(device_, kernel_width, kernel_height), queue_, queue_state_, "MPS area_min");
}

MPSImageOp* MPSImageFactory::threshold_binary(float threshold_value, float maximum_value) {
    return new MPSImageOp(mps::threshold_binary(device_, threshold_value, maximum_value), queue_, queue_state_, "MPS threshold_binary");
}

MPSImageOp* MPSImageFactory::convolution(uint32_t kernel_width, uint32_t kernel_height,
                                          const std::vector<float>& weights) {
    return new MPSImageOp(mps::convolution(device_, kernel_width, kernel_height, weights), queue_, queue_state_, "MPS convolution");
}

MPSImageOp* MPSImageFactory::lanczos_scale() {
    return new MPSImageOp(mps::lanczos_scale(device_), queue_, queue_state_, "MPS lanczos_scale");
}

MPSImageOp* MPSImageFactory::bilinear_scale() {
    return new MPSImageOp(mps::bilinear_scale(device_), queue_, queue_state_, "MPS bilinear_scale");
}

MPSHistogram* MPSImageFactory::histogram(uint32_t num_bins, bool include_alpha,
                                          const std::array<float, 4>& min_value,
                                          const std::array<float, 4>& max_value) {
    return new MPSHistogram(mps::histogram(device_, num_bins, include_alpha, min_value, max_value),
                            queue_, queue_state_);
}

} // namespace mtlpy
