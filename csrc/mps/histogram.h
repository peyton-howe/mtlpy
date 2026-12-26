#pragma once
#include <Metal/Metal.hpp>
#include <cstddef>
#include <memory>
#include <utility>

namespace mtlpy {

class Buffer;
class QueueState;
class Texture;

// Wraps MPSImageHistogram: texture in, flat Buffer of per-channel uint32 bin
// counts out.
class MPSHistogram {
public:
    MPSHistogram(void* kernel, MTL::CommandQueue* queue,
                 std::shared_ptr<QueueState> queue_state);
    ~MPSHistogram();

    size_t required_size(Texture* src) const;
    std::pair<double, double> run(Texture* src, Buffer* dst, size_t offset, bool wait);

private:
    void*                       kernel_;       // MPSImageHistogram*, +1 owned via CFBridgingRetain
    MTL::CommandQueue*          queue_;        // non-owning; owned by Device
    std::shared_ptr<QueueState> queue_state_;  // Device's default queue state
};

// Wraps MPSImageHistogramEqualization + an internal MPSImageHistogram so
// callers can either supply a precomputed histogram Buffer OR equalize a
// texture in a single call (computing the histogram, LUT transform, and
// equalized output in one command buffer).
class MPSHistogramEqualization {
public:
    MPSHistogramEqualization(void* eq_kernel, void* hist_kernel,
                             MTL::Device* device, MTL::CommandQueue* queue,
                             std::shared_ptr<QueueState> queue_state);
    ~MPSHistogramEqualization();

    size_t required_size(Texture* src) const;

    // If histogram_buf is non-null, uses the precomputed histogram starting at
    // offset (32-byte aligned); otherwise computes the histogram of src into a
    // temporary MTLBuffer inside the same command buffer.
    std::pair<double, double> run(Texture* src, Texture* dst, Buffer* histogram_buf,
                                  size_t offset, bool wait);

private:
    void*                       eq_kernel_;    // MPSImageHistogramEqualization*, +1 owned
    void*                       hist_kernel_;  // MPSImageHistogram*, +1 owned
    MTL::Device*                device_;       // non-owning; owned by Device
    MTL::CommandQueue*          queue_;        // non-owning; owned by Device
    std::shared_ptr<QueueState> queue_state_;  // Device's default queue state
};

} // namespace mtlpy
