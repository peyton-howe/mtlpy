#pragma once
#include <Metal/Metal.hpp>
#include <memory>
#include <utility>

namespace mtlpy {

class QueueState;
class Texture;

// Generic wrapper around any Objective-C MPSUnaryImageKernel subclass --
// MPSImageGaussianBlur, MPSImageBox, MPSImageTent, MPSImageSobel,
// MPSImageLaplacian, MPSImageMedian, MPSImageAreaMax/AreaMin,
// MPSImageThresholdBinary, MPSImageConvolution, MPSImageLanczosScale,
// MPSImageBilinearScale, ... -- every one of them implements the same
// -encodeToCommandBuffer:sourceTexture:destinationTexture: entry point on
// their shared base class, so one C++ class covers the whole family;
// only *construction* differs per kernel type (see kernels.h's factory
// functions, one per type, each building the right ObjC object and handing
// its retained pointer to this class's constructor).
//
// Kept in its own translation unit (image_op.mm) because it talks directly
// to ObjC MPS classes under ARC.
class MPSImageOp {
public:
    // kernel is an already-constructed, +1-owned (via CFBridgingRetain, see
    // kernels.mm) MPSUnaryImageKernel* of any subclass. queue/queue_state are
    // the Device's default queue and its async error tracker; op_name is a
    // static literal (e.g. "MPS gaussian_blur") used in GPUError messages.
    MPSImageOp(void* kernel, MTL::CommandQueue* queue,
               std::shared_ptr<QueueState> queue_state, const char* op_name);
    ~MPSImageOp();

    // src/dst are typically same-size textures (most of this family reads
    // and writes matching dimensions) -- the exception is
    // MPSImageLanczosScale/MPSImageBilinearScale (see kernels.h), which
    // resize src into whatever size dst already is; this class doesn't
    // itself assume same-size since that varies by kernel type.
    //
    // Returns (gpu_start, gpu_end) in seconds when wait=true (same
    // MTLCommandBuffer GPUStartTime/GPUEndTime convention as Pipeline::run),
    // (0, 0) otherwise.
    std::pair<double, double> run(Texture* src, Texture* dst, bool wait);

    uint32_t edge_mode() const;
    void     set_edge_mode(uint32_t mode);

private:
    void*                       kernel_;       // MPSUnaryImageKernel* (any subclass), +1 owned via CFBridgingRetain
    MTL::CommandQueue*          queue_;        // non-owning; owned by Device (same convention as Pipeline::queue_)
    std::shared_ptr<QueueState> queue_state_;  // Device's default queue state
    const char*                 op_name_;      // static literal for GPUError context
};

} // namespace mtlpy
