#pragma once
#include <Metal/Metal.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace mtlpy {

class MPSImageOp;
class MPSHistogram;
class QueueState;

// Entry point for MetalPerformanceShaders image kernels -- Device::mps()
// returns one of these, and every MPS-backed op is built through it (Python
// side: device.mps.gaussian_blur(...), device.mps.box_blur(...), etc.,
// mirroring this class's methods one-to-one). Kept as its own small class,
// separate from Device itself, so Device's own interface doesn't have to
// grow one method per MPS kernel type -- see kernels.h for the full list
// this forwards to.
//
// Plain C++ (no ObjC here -- kernels.h's factory functions already return
// opaque, pre-retained void* handles), unlike everything under csrc/mps/*.mm.
class MPSImageFactory {
public:
    // device/queue are the same MTL::Device*/MTL::CommandQueue* every other
    // class here gets from Device -- both non-owning, owned by Device,
    // which must outlive this object (enforced Python-side via nb::keep_alive).
    MPSImageFactory(MTL::Device* device, MTL::CommandQueue* queue,
                    std::shared_ptr<QueueState> queue_state);

    MPSImageOp* gaussian_blur(float sigma);
    MPSImageOp* box_blur(uint32_t kernel_width, uint32_t kernel_height);
    MPSImageOp* tent_blur(uint32_t kernel_width, uint32_t kernel_height);
    MPSImageOp* sobel();
    MPSImageOp* laplacian();
    MPSImageOp* median(uint32_t kernel_diameter);
    MPSImageOp* area_max(uint32_t kernel_width, uint32_t kernel_height);
    MPSImageOp* area_min(uint32_t kernel_width, uint32_t kernel_height);
    MPSImageOp* threshold_binary(float threshold_value, float maximum_value);
    MPSImageOp* convolution(uint32_t kernel_width, uint32_t kernel_height,
                             const std::vector<float>& weights);
    MPSImageOp* lanczos_scale();
    MPSImageOp* bilinear_scale();

    // See histogram.h -- MPSHistogram, not MPSImageOp, since
    // MPSImageHistogram's texture-in/buffer-out shape doesn't fit the
    // texture-in/texture-out MPSImageOp interface every other method here
    // returns.
    MPSHistogram* histogram(uint32_t num_bins, bool include_alpha,
                             const std::array<float, 4>& min_value,
                             const std::array<float, 4>& max_value);

private:
    MTL::Device*                device_;       // non-owning; owned by Device
    MTL::CommandQueue*          queue_;        // non-owning; owned by Device
    std::shared_ptr<QueueState> queue_state_;  // Device's default queue state
};

} // namespace mtlpy
