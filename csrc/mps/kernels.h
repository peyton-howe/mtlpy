#pragma once
#include <Metal/Metal.hpp>
#include <array>
#include <cstdint>
#include <vector>

namespace mtlpy::mps {

// Each function below builds one concrete MPSUnaryImageKernel subclass and
// returns it as an opaque, +1-owned (CFBridgingRetain'd) void* -- see
// kernels.mm for why void* (this header, unlike kernels.mm, is included
// from plain .cpp translation units that aren't compiled as
// Objective-C++). Device::mps() wraps each of these in an MPSImageOp
// (image_op.h), which is the only thing that ever has to know how to talk
// to the result again.
//
// kernel_width/kernel_height/kernel_diameter must be odd for every kernel
// type that takes them (Metal's own requirement, not this codebase's) --
// enforced Python-side (src/mtlpy/mps/__init__.py) with a clear message
// before it ever reaches here, since MPS's own failure mode for an even
// size is an opaque validation error.

void* gaussian_blur(MTL::Device* device, float sigma);
void* box_blur(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height);
void* tent_blur(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height);
void* sobel(MTL::Device* device);
void* laplacian(MTL::Device* device);

// MPSImageMedian only supports <=8 bits/channel source images (e.g.
// r8Unorm/rgba8Unorm textures) -- an Apple-documented restriction of the
// kernel itself, not something this binding checks.
void* median(MTL::Device* device, uint32_t kernel_diameter);

void* area_max(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height);
void* area_min(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height);

// transform=NULL (MPS's default) applies MPS's standard NTSC-ish RGB->gray
// weights when thresholding a multi-channel source; there's no way to
// override that from here yet (linearGrayColorTransform is left at
// default).
void* threshold_binary(MTL::Device* device, float threshold_value, float maximum_value);

// weights.size() must equal kernel_width * kernel_height, row-major --
// checked Python-side before this is called.
void* convolution(MTL::Device* device, uint32_t kernel_width, uint32_t kernel_height,
                   const std::vector<float>& weights);

// Both resize src into whatever size the destination texture passed to
// MPSImageOp::run already is (via the default identity scaleTransform --
// see MPSImageOp::run) -- there's no separate "target size" argument here.
void* lanczos_scale(MTL::Device* device);
void* bilinear_scale(MTL::Device* device);

// Unlike everything above, the returned object is an MPSImageHistogram --
// an MPSKernel, not an MPSUnaryImageKernel -- so it's wrapped by
// MPSHistogram (histogram.h), not MPSImageOp. num_bins must be a power of
// 2 (Metal's own requirement, checked Python-side first). min_value/
// max_value are 4-component (R, G, B, A) clamp bounds for the histogram
// range; include_alpha only matters for a 4-channel source (see
// histogram.h's run() doc comment for the exact output layout).
void* histogram(MTL::Device* device, uint32_t num_bins, bool include_alpha,
                 const std::array<float, 4>& min_value, const std::array<float, 4>& max_value);

} // namespace mtlpy::mps
