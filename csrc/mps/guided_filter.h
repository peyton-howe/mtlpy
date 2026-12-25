#pragma once
#include <Metal/Metal.hpp>
#include <memory>
#include <utility>

namespace mtlpy {

class QueueState;
class Texture;

// Wraps MPSImageGuidedFilter: performs edge-preserving guided filtering
// (regression + reconstruction) in a single command buffer. Supports both
// 1-channel src (color-correlated 4-coeff regression) and multi-channel src
// (per-channel A/B regression), with an optional 1-channel confidence weights
// texture.
class MPSGuidedFilter {
public:
    MPSGuidedFilter(void* kernel, MTL::Device* device, MTL::CommandQueue* queue,
                    std::shared_ptr<QueueState> queue_state);
    ~MPSGuidedFilter();

    std::pair<double, double> run(Texture* src, Texture* guide, Texture* dst,
                                  Texture* weights, bool single_channel_src, bool wait);

private:
    void*                       kernel_;       // MPSImageGuidedFilter*, +1 owned
    MTL::Device*                device_;       // non-owning; owned by Device
    MTL::CommandQueue*          queue_;        // non-owning; owned by Device
    std::shared_ptr<QueueState> queue_state_;  // Device's default queue state
};

} // namespace mtlpy
