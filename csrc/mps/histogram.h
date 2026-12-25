#pragma once
#include <Metal/Metal.hpp>
#include <cstddef>
#include <memory>
#include <utility>

namespace mtlpy {

class Buffer;
class QueueState;
class Texture;

// Wraps MPSImageHistogram. Unlike every other kernel in this module
// (MPSUnaryImageKernel subclasses -- texture in, texture out, see
// image_op.h), MPSImageHistogram is a plain MPSKernel: texture in, a flat
// MTLBuffer of per-channel uint32 bin counts out. Different enough shape
// (different encode selector, needs a destination *buffer* sized correctly
// beforehand rather than a same-shape destination texture) to get its own
// wrapper instead of reusing MPSImageOp.
class MPSHistogram {
public:
    // kernel is an already-constructed, +1-owned (via CFBridgingRetain, see
    // kernels.mm) MPSImageHistogram*. queue/queue_state are the Device's
    // default queue and its async error tracker.
    MPSHistogram(void* kernel, MTL::CommandQueue* queue,
                 std::shared_ptr<QueueState> queue_state);
    ~MPSHistogram();

    // Bytes required in a destination Buffer to hold src's histogram
    // (MPSImageHistogram::histogramSizeForSourceFormat: -- accounts for
    // src's channel count and this kernel's histogramForAlpha/bin-count
    // settings). Call this to size dst before run(), same "ask Metal how
    // big first" pattern Device::blit_upload_texture's callers already
    // follow for Buffer<->Texture sizing.
    size_t required_size(Texture* src) const;

    // dst must have >= required_size(src) bytes available at offset
    // (checked Python-side, see src/mtlpy/mps/__init__.py); offset must be
    // a multiple of 32 bytes (Metal's own alignment rule for this call, not
    // this binding's). Results land in dst as consecutive uint32 bin
    // counts: numberOfHistogramEntries values for the R channel, then G,
    // then B, then A if this histogram was built with include_alpha=True
    // on a 4-channel source -- see MPSImageHistogram.h's own doc comment.
    //
    // Returns (gpu_start, gpu_end) in seconds when wait=true (same
    // MTLCommandBuffer GPUStartTime/GPUEndTime convention as Pipeline::run),
    // (0, 0) otherwise.
    std::pair<double, double> run(Texture* src, Buffer* dst, size_t offset, bool wait);

private:
    void*                       kernel_;       // MPSImageHistogram*, +1 owned via CFBridgingRetain
    MTL::CommandQueue*          queue_;        // non-owning; owned by Device
    std::shared_ptr<QueueState> queue_state_;  // Device's default queue state
};

} // namespace mtlpy
