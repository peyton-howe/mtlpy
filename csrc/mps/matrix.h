#pragma once
#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace mtlpy {

class Buffer;
class QueueState;

namespace mps {

enum : uint32_t {
    DTypeFloat32 = 0,
    DTypeFloat16 = 1,
    DTypeUInt32  = 2,
};

enum : uint32_t {
    RandomUniform = 0,
    RandomNormal  = 1,
    RandomDefault = 2,
};

} // namespace mps

// Wraps MPSMatrixMultiplication: out = alpha * op(a) @ op(b) + beta * out.
// Supports 2D (M, K) @ (K, N) -> (M, N) and 3D batched (B, M, K) @ (B, K, N) -> (B, M, N)
// contiguous float32 or float16 Buffers zero-copy.
class MPSMatrixMul {
public:
    MPSMatrixMul(MTL::Device* device, MTL::CommandQueue* queue,
                 std::shared_ptr<QueueState> queue_state,
                 size_t M, size_t N, size_t K,
                 bool transpose_left, bool transpose_right,
                 double alpha, double beta);
    ~MPSMatrixMul();

    std::pair<double, double> run(Buffer* a, Buffer* b, Buffer* out,
                                  uint32_t dtype, size_t batch_size, bool wait);

private:
    void*                       kernel_;
    MTL::CommandQueue*          queue_;
    std::shared_ptr<QueueState> queue_state_;
    size_t                      m_, n_, k_;
    bool                        transpose_left_, transpose_right_;
};

// GPU matrix-vector multiplication: out = alpha * op(a) @ x + beta * out.
// Backed by MPSMatrixMultiplication(resultColumns=1) for ~2x higher Apple
// Silicon bandwidth than the legacy MPSMatrixVectorMultiplication kernel.
class MPSMatrixVecMul {
public:
    MPSMatrixVecMul(MTL::Device* device, MTL::CommandQueue* queue,
                    std::shared_ptr<QueueState> queue_state,
                    size_t rows, size_t cols, bool transpose,
                    double alpha, double beta);
    ~MPSMatrixVecMul();

    std::pair<double, double> run(Buffer* a, Buffer* x, Buffer* out,
                                  uint32_t dtype, bool wait);

private:
    void*                       kernel_;
    MTL::CommandQueue*          queue_;
    std::shared_ptr<QueueState> queue_state_;
    size_t                      rows_, cols_;
    bool                        transpose_;
};

// Wraps MPSMatrixFindTopK: finds the k largest values and their uint32 column
// indices per row (1 <= k <= 16).
class MPSMatrixTopK {
public:
    MPSMatrixTopK(MTL::Device* device, MTL::CommandQueue* queue,
                  std::shared_ptr<QueueState> queue_state,
                  size_t k);
    ~MPSMatrixTopK();

    std::pair<double, double> run(Buffer* src, Buffer* values, Buffer* indices,
                                  size_t rows, size_t cols, size_t batch_size,
                                  uint32_t dtype, bool wait);

private:
    void*                       kernel_;
    MTL::CommandQueue*          queue_;
    std::shared_ptr<QueueState> queue_state_;
    size_t                      k_;
};

// Wraps MPSMatrixRandomPhilox: generates uniform float32, normal float32, or
// default uint32 random numbers directly into a Buffer on the GPU.
class MPSMatrixRandom {
public:
    MPSMatrixRandom(MTL::Device* device, MTL::CommandQueue* queue,
                    std::shared_ptr<QueueState> queue_state,
                    uint32_t distribution, uint32_t dtype, uint64_t seed,
                    float low, float high, float mean, float stddev);
    ~MPSMatrixRandom();

    std::pair<double, double> run(Buffer* dst, size_t count, bool wait);

private:
    void*                       kernel_;
    MTL::CommandQueue*          queue_;
    std::shared_ptr<QueueState> queue_state_;
    uint32_t                    dtype_;
};

// Wraps MPSMatrixDecompositionLU + MPSMatrixSolveLU in a single command buffer,
// solving op(A) * X = B without mutating A.
class MPSMatrixLUSolve {
public:
    MPSMatrixLUSolve(MTL::Device* device, MTL::CommandQueue* queue,
                     std::shared_ptr<QueueState> queue_state,
                     size_t order, size_t nrhs, bool transpose);
    ~MPSMatrixLUSolve();

    std::pair<double, double> run(Buffer* a, Buffer* b, Buffer* x,
                                  uint32_t dtype, bool wait);

private:
    void*                       decomp_;
    void*                       solve_;
    void*                       transpose_copy_;  // non-null when transpose=true
    MTL::Device*                device_;
    MTL::CommandQueue*          queue_;
    std::shared_ptr<QueueState> queue_state_;
    size_t                      order_, nrhs_;
};

// Wraps MPSMatrixDecompositionCholesky + MPSMatrixSolveCholesky in a single
// command buffer, solving A * X = B for symmetric positive-definite A without
// mutating A.
class MPSMatrixCholeskySolve {
public:
    MPSMatrixCholeskySolve(MTL::Device* device, MTL::CommandQueue* queue,
                           std::shared_ptr<QueueState> queue_state,
                           size_t order, size_t nrhs, bool lower);
    ~MPSMatrixCholeskySolve();

    std::pair<double, double> run(Buffer* a, Buffer* b, Buffer* x,
                                  uint32_t dtype, bool wait);

private:
    void*                       decomp_;
    void*                       solve_;
    MTL::Device*                device_;
    MTL::CommandQueue*          queue_;
    std::shared_ptr<QueueState> queue_state_;
    size_t                      order_, nrhs_;
};

// Wraps MPSMatrixSolveTriangular: solves op(A) * X = alpha * B (or X * op(A) = alpha * B).
class MPSMatrixTriangularSolve {
public:
    MPSMatrixTriangularSolve(MTL::Device* device, MTL::CommandQueue* queue,
                             std::shared_ptr<QueueState> queue_state,
                             size_t order, size_t nrhs,
                             bool upper, bool transpose, bool unit, bool right,
                             double alpha);
    ~MPSMatrixTriangularSolve();

    std::pair<double, double> run(Buffer* a, Buffer* b, Buffer* x,
                                  uint32_t dtype, bool wait);

private:
    void*                       solve_;
    MTL::CommandQueue*          queue_;
    std::shared_ptr<QueueState> queue_state_;
    size_t                      order_, nrhs_;
    bool                        right_;
};

} // namespace mtlpy
