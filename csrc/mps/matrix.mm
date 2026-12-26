#include "matrix.h"
#include "commit_helper.h"
#include "../buffer.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#if !__has_feature(objc_arc)
#error "csrc/mps/matrix.mm must be compiled with -fobjc-arc"
#endif

namespace mtlpy {

namespace {

id<MTLDevice> bridge_device(MTL::Device* device) {
    return (__bridge id<MTLDevice>)(void*)device;
}

void* retain_kernel(id kernel, const char* name) {
    if (!kernel)
        throw std::runtime_error(std::string("Failed to create ") + name + " kernel");
    return (void*)CFBridgingRetain(kernel);
}

MPSDataType to_mps_dtype(uint32_t dtype, bool allow_uint32 = false) {
    switch (dtype) {
        case mps::DTypeFloat32: return MPSDataTypeFloat32;
        case mps::DTypeFloat16: return MPSDataTypeFloat16;
        case mps::DTypeUInt32:
            if (allow_uint32)
                return MPSDataTypeUInt32;
            break;
        default:
            break;
    }
    throw std::invalid_argument("Unsupported MPS matrix dtype: " + std::to_string(dtype));
}

size_t dtype_itemsize(uint32_t dtype) {
    switch (dtype) {
        case mps::DTypeFloat32: return 4;
        case mps::DTypeFloat16: return 2;
        case mps::DTypeUInt32:  return 4;
        default:
            throw std::invalid_argument("Unsupported MPS matrix dtype: " + std::to_string(dtype));
    }
}

MPSMatrix* wrap_matrix(Buffer* buf, size_t rows, size_t cols, size_t matrices,
                       uint32_t dtype, const char* role, bool allow_uint32 = false) {
    const MPSDataType dt = to_mps_dtype(dtype, allow_uint32);
    const size_t itemsize = dtype_itemsize(dtype);
    const size_t row_bytes = cols * itemsize;
    const size_t mat_bytes = rows * row_bytes;
    const size_t total_bytes = matrices * mat_bytes;
    if (buf->size_bytes() < total_bytes) {
        throw std::invalid_argument(
            std::string(role) + " buffer too small: need " + std::to_string(total_bytes) +
            " bytes, got " + std::to_string(buf->size_bytes()));
    }
    MPSMatrixDescriptor* desc = (matrices == 1)
        ? [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
                                               rowBytes:row_bytes dataType:dt]
        : [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
                                               matrices:matrices rowBytes:row_bytes
                                            matrixBytes:mat_bytes dataType:dt];
    id<MTLBuffer> mtlBuf = (__bridge id<MTLBuffer>)(void*)buf->mtl();
    return [[MPSMatrix alloc] initWithBuffer:mtlBuf descriptor:desc];
}

MPSVector* wrap_vector(Buffer* buf, size_t length, uint32_t dtype,
                       const char* role, bool allow_uint32 = false) {
    const MPSDataType dt = to_mps_dtype(dtype, allow_uint32);
    const size_t total_bytes = length * dtype_itemsize(dtype);
    if (buf->size_bytes() < total_bytes) {
        throw std::invalid_argument(
            std::string(role) + " buffer too small: need " + std::to_string(total_bytes) +
            " bytes, got " + std::to_string(buf->size_bytes()));
    }
    MPSVectorDescriptor* desc =
        [MPSVectorDescriptor vectorDescriptorWithLength:length dataType:dt];
    id<MTLBuffer> mtlBuf = (__bridge id<MTLBuffer>)(void*)buf->mtl();
    return [[MPSVector alloc] initWithBuffer:mtlBuf descriptor:desc];
}

} // namespace

// ---------------------------------------------------------------------------
// MPSMatrixMul
// ---------------------------------------------------------------------------

MPSMatrixMul::MPSMatrixMul(MTL::Device* device, MTL::CommandQueue* queue,
                           std::shared_ptr<QueueState> queue_state,
                           size_t M, size_t N, size_t K,
                           bool transpose_left, bool transpose_right,
                           double alpha, double beta)
    : queue_(queue), queue_state_(std::move(queue_state)),
      m_(M), n_(N), k_(K),
      transpose_left_(transpose_left), transpose_right_(transpose_right)
{
    if (M == 0 || N == 0 || K == 0)
        throw std::invalid_argument("matmul dimensions M, N, K must all be >= 1");
    @autoreleasepool {
        MPSMatrixMultiplication* mm =
            [[MPSMatrixMultiplication alloc] initWithDevice:bridge_device(device)
                                              transposeLeft:transpose_left ? YES : NO
                                             transposeRight:transpose_right ? YES : NO
                                                 resultRows:M
                                              resultColumns:N
                                            interiorColumns:K
                                                      alpha:alpha
                                                       beta:beta];
        kernel_ = retain_kernel(mm, "MPSMatrixMultiplication");
    }
}

MPSMatrixMul::~MPSMatrixMul() {
    @autoreleasepool { CFBridgingRelease(kernel_); }
}

std::pair<double, double> MPSMatrixMul::run(Buffer* a, Buffer* b, Buffer* out,
                                            uint32_t dtype, size_t batch_size, bool wait) {
    if (batch_size == 0)
        throw std::invalid_argument("batch_size must be >= 1");
    @autoreleasepool {
        queue_state_->throw_if_error();

        const size_t a_rows = transpose_left_ ? k_ : m_;
        const size_t a_cols = transpose_left_ ? m_ : k_;
        const size_t b_rows = transpose_right_ ? n_ : k_;
        const size_t b_cols = transpose_right_ ? k_ : n_;

        MPSMatrix* matA = wrap_matrix(a, a_rows, a_cols, batch_size, dtype, "left matrix");
        MPSMatrix* matB = wrap_matrix(b, b_rows, b_cols, batch_size, dtype, "right matrix");
        MPSMatrix* matC = wrap_matrix(out, m_, n_, batch_size, dtype, "result matrix");

        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;
        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        MPSMatrixMultiplication* mm = (__bridge MPSMatrixMultiplication*)kernel_;
        [mm encodeToCommandBuffer:cmd leftMatrix:matA rightMatrix:matB resultMatrix:matC];
        return mps::commit_command_buffer(cmd, wait, queue_state_, "MPS matmul");
    }
}

// ---------------------------------------------------------------------------
// MPSMatrixVecMul
// ---------------------------------------------------------------------------

MPSMatrixVecMul::MPSMatrixVecMul(MTL::Device* device, MTL::CommandQueue* queue,
                                 std::shared_ptr<QueueState> queue_state,
                                 size_t rows, size_t cols, bool transpose,
                                 double alpha, double beta)
    : queue_(queue), queue_state_(std::move(queue_state)),
      rows_(rows), cols_(cols), transpose_(transpose)
{
    if (rows == 0 || cols == 0)
        throw std::invalid_argument("matvec rows and cols must be >= 1");
    @autoreleasepool {
        // Back matvec with MPSMatrixMultiplication(resultColumns=1) rather than
        // the legacy MPSMatrixVectorMultiplication kernel: Apple's GEMM path
        // reaches ~2x higher memory bandwidth on Apple Silicon with identical
        // semantics (out = alpha * op(A) @ x + beta * out).
        MPSMatrixMultiplication* mv =
            [[MPSMatrixMultiplication alloc] initWithDevice:bridge_device(device)
                                              transposeLeft:transpose ? YES : NO
                                             transposeRight:NO
                                                 resultRows:rows
                                              resultColumns:1
                                            interiorColumns:cols
                                                      alpha:alpha
                                                       beta:beta];
        kernel_ = retain_kernel(mv, "MPSMatrixMultiplication");
    }
}

MPSMatrixVecMul::~MPSMatrixVecMul() {
    @autoreleasepool { CFBridgingRelease(kernel_); }
}

std::pair<double, double> MPSMatrixVecMul::run(Buffer* a, Buffer* x, Buffer* out,
                                               uint32_t dtype, bool wait) {
    @autoreleasepool {
        queue_state_->throw_if_error();

        const size_t a_rows = transpose_ ? cols_ : rows_;
        const size_t a_cols = transpose_ ? rows_ : cols_;
        MPSMatrix* matA = wrap_matrix(a, a_rows, a_cols, 1, dtype, "input matrix");
        MPSMatrix* matX = wrap_matrix(x, cols_, 1, 1, dtype, "input vector");
        MPSMatrix* matY = wrap_matrix(out, rows_, 1, 1, dtype, "result vector");

        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;
        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        MPSMatrixMultiplication* mv = (__bridge MPSMatrixMultiplication*)kernel_;
        [mv encodeToCommandBuffer:cmd leftMatrix:matA rightMatrix:matX resultMatrix:matY];
        return mps::commit_command_buffer(cmd, wait, queue_state_, "MPS matvec");
    }
}

// ---------------------------------------------------------------------------
// MPSMatrixTopK
// ---------------------------------------------------------------------------

MPSMatrixTopK::MPSMatrixTopK(MTL::Device* device, MTL::CommandQueue* queue,
                             std::shared_ptr<QueueState> queue_state,
                             size_t k)
    : queue_(queue), queue_state_(std::move(queue_state)), k_(k)
{
    if (k == 0 || k > 16)
        throw std::invalid_argument("top_k k must be between 1 and 16, got " + std::to_string(k));
    @autoreleasepool {
        MPSMatrixFindTopK* topk =
            [[MPSMatrixFindTopK alloc] initWithDevice:bridge_device(device)
                                   numberOfTopKValues:k];
        kernel_ = retain_kernel(topk, "MPSMatrixFindTopK");
    }
}

MPSMatrixTopK::~MPSMatrixTopK() {
    @autoreleasepool { CFBridgingRelease(kernel_); }
}

std::pair<double, double> MPSMatrixTopK::run(Buffer* src, Buffer* values, Buffer* indices,
                                             size_t rows, size_t cols, size_t batch_size,
                                             uint32_t dtype, bool wait) {
    if (rows == 0 || cols < k_ || batch_size == 0)
        throw std::invalid_argument("top_k requires rows >= 1, cols >= k, batch_size >= 1");
    @autoreleasepool {
        queue_state_->throw_if_error();

        MPSMatrix* matSrc = wrap_matrix(src, rows, cols, batch_size, dtype, "source matrix");
        MPSMatrix* matVal = wrap_matrix(values, rows, k_, batch_size, dtype, "values matrix");
        MPSMatrix* matIdx = wrap_matrix(indices, rows, k_, batch_size, mps::DTypeUInt32,
                                        "indices matrix", /*allow_uint32=*/true);

        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;
        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        MPSMatrixFindTopK* topk = (__bridge MPSMatrixFindTopK*)kernel_;
        [topk encodeToCommandBuffer:cmd
                        inputMatrix:matSrc
                  resultIndexMatrix:matIdx
                  resultValueMatrix:matVal];
        return mps::commit_command_buffer(cmd, wait, queue_state_, "MPS top_k");
    }
}

// ---------------------------------------------------------------------------
// MPSMatrixRandom
// ---------------------------------------------------------------------------

MPSMatrixRandom::MPSMatrixRandom(MTL::Device* device, MTL::CommandQueue* queue,
                                 std::shared_ptr<QueueState> queue_state,
                                 uint32_t distribution, uint32_t dtype, uint64_t seed,
                                 float low, float high, float mean, float stddev)
    : queue_(queue), queue_state_(std::move(queue_state)), dtype_(dtype)
{
    @autoreleasepool {
        MPSDataType mps_dt;
        MPSMatrixRandomDistributionDescriptor* desc = nil;
        switch (distribution) {
            case mps::RandomUniform:
                if (dtype != mps::DTypeFloat32)
                    throw std::invalid_argument("uniform random requires float32 dtype");
                if (!(low < high))
                    throw std::invalid_argument("uniform random requires low < high");
                mps_dt = MPSDataTypeFloat32;
                desc = [MPSMatrixRandomDistributionDescriptor
                    uniformDistributionDescriptorWithMinimum:low maximum:high];
                break;
            case mps::RandomNormal:
                if (dtype != mps::DTypeFloat32)
                    throw std::invalid_argument("normal random requires float32 dtype");
                if (!(stddev > 0.0f))
                    throw std::invalid_argument("normal random requires std > 0");
                mps_dt = MPSDataTypeFloat32;
                desc = [MPSMatrixRandomDistributionDescriptor
                    normalDistributionDescriptorWithMean:mean standardDeviation:stddev];
                break;
            case mps::RandomDefault:
                if (dtype != mps::DTypeUInt32)
                    throw std::invalid_argument("default random requires uint32 dtype");
                mps_dt = MPSDataTypeUInt32;
                desc = [MPSMatrixRandomDistributionDescriptor defaultDistributionDescriptor];
                break;
            default:
                throw std::invalid_argument("Unknown random distribution: " + std::to_string(distribution));
        }

        MPSMatrixRandomPhilox* rng =
            [[MPSMatrixRandomPhilox alloc] initWithDevice:bridge_device(device)
                                      destinationDataType:mps_dt
                                                     seed:static_cast<NSUInteger>(seed)
                                   distributionDescriptor:desc];
        kernel_ = retain_kernel(rng, "MPSMatrixRandomPhilox");
    }
}

MPSMatrixRandom::~MPSMatrixRandom() {
    @autoreleasepool { CFBridgingRelease(kernel_); }
}

std::pair<double, double> MPSMatrixRandom::run(Buffer* dst, size_t count, bool wait) {
    if (count == 0)
        return {0.0, 0.0};
    @autoreleasepool {
        queue_state_->throw_if_error();

        MPSVector* vec = wrap_vector(dst, count, dtype_, "random destination", /*allow_uint32=*/true);

        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;
        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        MPSMatrixRandomPhilox* rng = (__bridge MPSMatrixRandomPhilox*)kernel_;
        [rng encodeToCommandBuffer:cmd destinationVector:vec];
        return mps::commit_command_buffer(cmd, wait, queue_state_, "MPS random");
    }
}

// ---------------------------------------------------------------------------
// MPSMatrixLUSolve
// ---------------------------------------------------------------------------

MPSMatrixLUSolve::MPSMatrixLUSolve(MTL::Device* device, MTL::CommandQueue* queue,
                                   std::shared_ptr<QueueState> queue_state,
                                   size_t order, size_t nrhs, bool transpose)
    : decomp_(nullptr), solve_(nullptr), transpose_copy_(nullptr),
      device_(device), queue_(queue), queue_state_(std::move(queue_state)),
      order_(order), nrhs_(nrhs)
{
    if (order == 0 || nrhs == 0)
        throw std::invalid_argument("lu_solve order and nrhs must be >= 1");
    @autoreleasepool {
        id<MTLDevice> dev = bridge_device(device);
        MPSMatrixDecompositionLU* decomp =
            [[MPSMatrixDecompositionLU alloc] initWithDevice:dev rows:order columns:order];
        // Note: Apple's MPSMatrixSolveLU(transpose:YES) applies L^T before U^T
        // instead of (LU)^T = U^T L^T, yielding wrong answers. When transpose
        // is requested, transpose A into factorBuf via MPSMatrixCopy first,
        // factorize in-place, and run MPSMatrixSolveLU(transpose:NO) in the
        // same command buffer with zero extra memory.
        MPSMatrixSolveLU* solve =
            [[MPSMatrixSolveLU alloc] initWithDevice:dev
                                           transpose:NO
                                               order:order
                              numberOfRightHandSides:nrhs];
        decomp_ = retain_kernel(decomp, "MPSMatrixDecompositionLU");
        try {
            solve_ = retain_kernel(solve, "MPSMatrixSolveLU");
            if (transpose) {
                MPSMatrixCopy* copy =
                    [[MPSMatrixCopy alloc] initWithDevice:dev
                                                 copyRows:order
                                              copyColumns:order
                                     sourcesAreTransposed:YES
                                destinationsAreTransposed:NO];
                transpose_copy_ = retain_kernel(copy, "MPSMatrixCopy");
            }
        } catch (...) {
            if (solve_) CFBridgingRelease(solve_);
            CFBridgingRelease(decomp_);
            throw;
        }
    }
}

MPSMatrixLUSolve::~MPSMatrixLUSolve() {
    @autoreleasepool {
        if (transpose_copy_) CFBridgingRelease(transpose_copy_);
        CFBridgingRelease(decomp_);
        CFBridgingRelease(solve_);
    }
}

std::pair<double, double> MPSMatrixLUSolve::run(Buffer* a, Buffer* b, Buffer* x,
                                                uint32_t dtype, bool wait) {
    if (dtype != mps::DTypeFloat32)
        throw std::invalid_argument("MPS lu_solve only supports float32 matrices");
    @autoreleasepool {
        queue_state_->throw_if_error();

        const MPSDataType dt = to_mps_dtype(dtype);
        const size_t itemsize = dtype_itemsize(dtype);
        const size_t row_bytes = order_ * itemsize;

        MPSMatrix* matA = wrap_matrix(a, order_, order_, 1, dtype, "matrix A");
        MPSMatrix* matB = wrap_matrix(b, order_, nrhs_, 1, dtype, "matrix B");
        MPSMatrix* matX = wrap_matrix(x, order_, nrhs_, 1, dtype, "solution X");

        id<MTLDevice> dev = bridge_device(device_);
        id<MTLBuffer> factorBuf = [dev newBufferWithLength:order_ * row_bytes
                                                   options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pivotBuf = [dev newBufferWithLength:order_ * sizeof(uint32_t)
                                                  options:MTLResourceStorageModePrivate];
        id<MTLBuffer> statusBuf = wait
            ? [dev newBufferWithLength:sizeof(int32_t) options:MTLResourceStorageModeShared]
            : nil;
        if (!factorBuf || !pivotBuf || (wait && !statusBuf))
            throw std::runtime_error("Failed to allocate temporary LU workspace buffers");

        MPSMatrixDescriptor* factorDesc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:order_ columns:order_
                                                 rowBytes:row_bytes dataType:dt];
        MPSMatrixDescriptor* pivotDesc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:1 columns:order_
                                                 rowBytes:order_ * sizeof(uint32_t)
                                                 dataType:MPSDataTypeUInt32];
        MPSMatrix* matFactor = [[MPSMatrix alloc] initWithBuffer:factorBuf descriptor:factorDesc];
        MPSMatrix* matPivots = [[MPSMatrix alloc] initWithBuffer:pivotBuf descriptor:pivotDesc];

        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;
        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        MPSMatrixDecompositionLU* decomp = (__bridge MPSMatrixDecompositionLU*)decomp_;
        MPSMatrixSolveLU* solve = (__bridge MPSMatrixSolveLU*)solve_;

        MPSMatrix* decompSrc = matA;
        if (transpose_copy_) {
            MPSMatrixCopy* copy = (__bridge MPSMatrixCopy*)transpose_copy_;
            MPSMatrixCopyOffsets offsets = {0, 0, 0, 0};
            MPSMatrixCopyDescriptor* copyDesc =
                [MPSMatrixCopyDescriptor descriptorWithSourceMatrix:matA
                                                  destinationMatrix:matFactor
                                                            offsets:offsets];
            [copy encodeToCommandBuffer:cmd copyDescriptor:copyDesc];
            decompSrc = matFactor;  // in-place LU on transposed copy
        }

        [decomp encodeToCommandBuffer:cmd
                         sourceMatrix:decompSrc
                         resultMatrix:matFactor
                         pivotIndices:matPivots
                               status:statusBuf];
        [solve encodeToCommandBuffer:cmd
                        sourceMatrix:matFactor
                 rightHandSideMatrix:matB
                        pivotIndices:matPivots
                      solutionMatrix:matX];

        auto timing = mps::commit_command_buffer(cmd, wait, queue_state_, "MPS lu_solve");
        if (wait) {
            int32_t status = *static_cast<const int32_t*>(statusBuf.contents);
            if (status == MPSMatrixDecompositionStatusSingular)
                throw std::runtime_error("MPS lu_solve: matrix is singular");
            if (status != MPSMatrixDecompositionStatusSuccess)
                throw std::runtime_error("MPS lu_solve: LU decomposition failed (status=" +
                                         std::to_string(status) + ")");
        }
        return timing;
    }
}

// ---------------------------------------------------------------------------
// MPSMatrixCholeskySolve
// ---------------------------------------------------------------------------

MPSMatrixCholeskySolve::MPSMatrixCholeskySolve(MTL::Device* device, MTL::CommandQueue* queue,
                                               std::shared_ptr<QueueState> queue_state,
                                               size_t order, size_t nrhs, bool lower)
    : device_(device), queue_(queue), queue_state_(std::move(queue_state)),
      order_(order), nrhs_(nrhs)
{
    if (order == 0 || nrhs == 0)
        throw std::invalid_argument("cholesky_solve order and nrhs must be >= 1");
    @autoreleasepool {
        id<MTLDevice> dev = bridge_device(device);
        MPSMatrixDecompositionCholesky* decomp =
            [[MPSMatrixDecompositionCholesky alloc] initWithDevice:dev
                                                             lower:lower ? YES : NO
                                                             order:order];
        MPSMatrixSolveCholesky* solve =
            [[MPSMatrixSolveCholesky alloc] initWithDevice:dev
                                                     upper:lower ? NO : YES
                                                     order:order
                                    numberOfRightHandSides:nrhs];
        decomp_ = retain_kernel(decomp, "MPSMatrixDecompositionCholesky");
        try {
            solve_ = retain_kernel(solve, "MPSMatrixSolveCholesky");
        } catch (...) {
            CFBridgingRelease(decomp_);
            throw;
        }
    }
}

MPSMatrixCholeskySolve::~MPSMatrixCholeskySolve() {
    @autoreleasepool {
        CFBridgingRelease(decomp_);
        CFBridgingRelease(solve_);
    }
}

std::pair<double, double> MPSMatrixCholeskySolve::run(Buffer* a, Buffer* b, Buffer* x,
                                                      uint32_t dtype, bool wait) {
    if (dtype != mps::DTypeFloat32)
        throw std::invalid_argument("MPS cholesky_solve only supports float32 matrices");
    @autoreleasepool {
        queue_state_->throw_if_error();

        const MPSDataType dt = to_mps_dtype(dtype);
        const size_t itemsize = dtype_itemsize(dtype);
        const size_t row_bytes = order_ * itemsize;

        MPSMatrix* matA = wrap_matrix(a, order_, order_, 1, dtype, "matrix A");
        MPSMatrix* matB = wrap_matrix(b, order_, nrhs_, 1, dtype, "matrix B");
        MPSMatrix* matX = wrap_matrix(x, order_, nrhs_, 1, dtype, "solution X");

        id<MTLDevice> dev = bridge_device(device_);
        id<MTLBuffer> factorBuf = [dev newBufferWithLength:order_ * row_bytes
                                                   options:MTLResourceStorageModePrivate];
        id<MTLBuffer> statusBuf = wait
            ? [dev newBufferWithLength:sizeof(int32_t) options:MTLResourceStorageModeShared]
            : nil;
        if (!factorBuf || (wait && !statusBuf))
            throw std::runtime_error("Failed to allocate temporary Cholesky workspace buffers");

        MPSMatrixDescriptor* factorDesc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:order_ columns:order_
                                                 rowBytes:row_bytes dataType:dt];
        MPSMatrix* matFactor = [[MPSMatrix alloc] initWithBuffer:factorBuf descriptor:factorDesc];

        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;
        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        MPSMatrixDecompositionCholesky* decomp = (__bridge MPSMatrixDecompositionCholesky*)decomp_;
        MPSMatrixSolveCholesky* solve = (__bridge MPSMatrixSolveCholesky*)solve_;

        [decomp encodeToCommandBuffer:cmd
                         sourceMatrix:matA
                         resultMatrix:matFactor
                               status:statusBuf];
        [solve encodeToCommandBuffer:cmd
                        sourceMatrix:matFactor
                 rightHandSideMatrix:matB
                      solutionMatrix:matX];

        auto timing = mps::commit_command_buffer(cmd, wait, queue_state_, "MPS cholesky_solve");
        if (wait) {
            int32_t status = *static_cast<const int32_t*>(statusBuf.contents);
            if (status == MPSMatrixDecompositionStatusNonPositiveDefinite)
                throw std::runtime_error("MPS cholesky_solve: matrix is not positive definite");
            if (status != MPSMatrixDecompositionStatusSuccess)
                throw std::runtime_error("MPS cholesky_solve: Cholesky decomposition failed (status=" +
                                         std::to_string(status) + ")");
        }
        return timing;
    }
}

// ---------------------------------------------------------------------------
// MPSMatrixTriangularSolve
// ---------------------------------------------------------------------------

MPSMatrixTriangularSolve::MPSMatrixTriangularSolve(
    MTL::Device* device, MTL::CommandQueue* queue,
    std::shared_ptr<QueueState> queue_state,
    size_t order, size_t nrhs,
    bool upper, bool transpose, bool unit, bool right, double alpha)
    : queue_(queue), queue_state_(std::move(queue_state)),
      order_(order), nrhs_(nrhs), right_(right)
{
    if (order == 0 || nrhs == 0)
        throw std::invalid_argument("triangular_solve order and nrhs must be >= 1");
    @autoreleasepool {
        MPSMatrixSolveTriangular* solve =
            [[MPSMatrixSolveTriangular alloc] initWithDevice:bridge_device(device)
                                                       right:right ? YES : NO
                                                       upper:upper ? YES : NO
                                                   transpose:transpose ? YES : NO
                                                        unit:unit ? YES : NO
                                                       order:order
                                      numberOfRightHandSides:nrhs
                                                       alpha:alpha];
        solve_ = retain_kernel(solve, "MPSMatrixSolveTriangular");
    }
}

MPSMatrixTriangularSolve::~MPSMatrixTriangularSolve() {
    @autoreleasepool { CFBridgingRelease(solve_); }
}

std::pair<double, double> MPSMatrixTriangularSolve::run(Buffer* a, Buffer* b, Buffer* x,
                                                        uint32_t dtype, bool wait) {
    if (dtype != mps::DTypeFloat32)
        throw std::invalid_argument("MPS triangular_solve only supports float32 matrices");
    @autoreleasepool {
        queue_state_->throw_if_error();

        const size_t rhs_rows = right_ ? nrhs_ : order_;
        const size_t rhs_cols = right_ ? order_ : nrhs_;
        MPSMatrix* matA = wrap_matrix(a, order_, order_, 1, dtype, "matrix A");
        MPSMatrix* matB = wrap_matrix(b, rhs_rows, rhs_cols, 1, dtype, "matrix B");
        MPSMatrix* matX = wrap_matrix(x, rhs_rows, rhs_cols, 1, dtype, "solution X");

        id<MTLCommandQueue> mtlQueue = (__bridge id<MTLCommandQueue>)(void*)queue_;
        id<MTLCommandBuffer> cmd = [mtlQueue commandBuffer];
        if (!cmd)
            throw std::runtime_error("Failed to create Metal command buffer");

        MPSMatrixSolveTriangular* solve = (__bridge MPSMatrixSolveTriangular*)solve_;
        [solve encodeToCommandBuffer:cmd
                        sourceMatrix:matA
                 rightHandSideMatrix:matB
                      solutionMatrix:matX];
        return mps::commit_command_buffer(cmd, wait, queue_state_, "MPS triangular_solve");
    }
}

} // namespace mtlpy
