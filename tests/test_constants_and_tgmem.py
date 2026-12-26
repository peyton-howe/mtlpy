"""Tests for Phase 1.1 (MTLFunctionConstantValues) and Phase 1.2 (explicit
threadgroup memory length & introspection)."""
import os
import subprocess
import sys

import numpy as np
import pytest

from mtlpy import Device


# ---------------------------------------------------------------------------
# Phase 1.1: Function constants
# ---------------------------------------------------------------------------

def test_function_constants_by_name_and_index(device):
    src = """
    #include <metal_stdlib>
    using namespace metal;
    constant bool  DO_ADD [[function_constant(0)]];
    constant uint  SHIFT  [[function_constant(1)]];
    constant float SCALE  [[function_constant(2)]];

    kernel void apply(
        device const float* inp [[buffer(0)]],
        device       float* out [[buffer(1)]],
        uint id [[thread_position_in_grid]])
    {
        float v = inp[id] * SCALE;
        if (DO_ADD) {
            v += float(SHIFT);
        }
        out[id] = v;
    }
    """
    x = np.arange(16, dtype=np.float32)
    a = device.buffer(x)
    out = device.empty(16, np.float32)

    # By name with plain Python bool / int (coerced to uint) / float
    p1 = device.compile(src, "apply", constants={"DO_ADD": True, "SHIFT": 5, "SCALE": 2.5})
    p1.run([a, out], grid=16)
    np.testing.assert_allclose(out.numpy(), x * 2.5 + 5.0, atol=1e-5)

    # By numeric index; Python int coerced to float for SCALE
    p2 = device.compile(src, "apply", constants={0: False, 1: 99, 2: 3})
    p2.run([a, out], grid=16)
    np.testing.assert_allclose(out.numpy(), x * 3.0, atol=1e-5)


def test_function_constants_all_scalar_types(device):
    src = """
    #include <metal_stdlib>
    using namespace metal;
    constant bool   C_BOOL   [[function_constant(0)]];
    constant char   C_CHAR   [[function_constant(1)]];
    constant uchar  C_UCHAR  [[function_constant(2)]];
    constant short  C_SHORT  [[function_constant(3)]];
    constant ushort C_USHORT [[function_constant(4)]];
    constant int    C_INT    [[function_constant(5)]];
    constant uint   C_UINT   [[function_constant(6)]];
    constant long   C_LONG   [[function_constant(7)]];
    constant ulong  C_ULONG  [[function_constant(8)]];
    constant half   C_HALF   [[function_constant(9)]];
    constant float  C_FLOAT  [[function_constant(10)]];

    kernel void dump_scalars(
        device float*   out_f [[buffer(0)]],
        device int64_t* out_i [[buffer(1)]],
        device uint64_t* out_u [[buffer(2)]],
        uint id [[thread_position_in_grid]])
    {
        if (id == 0) {
            out_f[0] = C_BOOL ? 1.0f : 0.0f;
            out_f[1] = float(C_CHAR);
            out_f[2] = float(C_UCHAR);
            out_f[3] = float(C_SHORT);
            out_f[4] = float(C_USHORT);
            out_f[5] = float(C_INT);
            out_f[6] = float(C_UINT);
            out_f[7] = float(C_HALF);
            out_f[8] = C_FLOAT;
            out_i[0] = C_LONG;
            out_u[0] = C_ULONG;
        }
    }
    """
    big_u64 = (1 << 63) + 12345
    big_i64 = -(1 << 50) - 7

    # Plain Python values
    p_py = device.compile(
        src,
        "dump_scalars",
        constants={
            "C_BOOL": True,
            "C_CHAR": -42,
            "C_UCHAR": 200,
            "C_SHORT": -1234,
            "C_USHORT": 50000,
            "C_INT": -100000,
            "C_UINT": 3000000,
            "C_LONG": big_i64,
            "C_ULONG": big_u64,
            "C_HALF": 1.5,
            "C_FLOAT": -3.25,
        },
    )
    out_f = device.empty(9, np.float32)
    out_i = device.empty(1, np.int64)
    out_u = device.empty(1, np.uint64)
    p_py.run([out_f, out_i, out_u], grid=1)
    np.testing.assert_allclose(
        out_f.numpy(),
        [1.0, -42.0, 200.0, -1234.0, 50000.0, -100000.0, 3000000.0, 1.5, -3.25],
        atol=1e-3,
    )
    assert int(out_i.numpy()[0]) == big_i64
    assert int(out_u.numpy()[0]) == big_u64

    # Explicit NumPy scalars
    p_np = device.compile(
        src,
        "dump_scalars",
        constants={
            "C_BOOL": np.bool_(False),
            "C_CHAR": np.int8(-7),
            "C_UCHAR": np.uint8(255),
            "C_SHORT": np.int16(321),
            "C_USHORT": np.uint16(65535),
            "C_INT": np.int32(-99),
            "C_UINT": np.uint32(42),
            "C_LONG": np.int64(-9876543210),
            "C_ULONG": np.uint64(big_u64 + 1),
            "C_HALF": np.float16(0.5),
            "C_FLOAT": np.float32(7.75),
        },
    )
    p_np.run([out_f, out_i, out_u], grid=1)
    np.testing.assert_allclose(
        out_f.numpy(),
        [0.0, -7.0, 255.0, 321.0, 65535.0, -99.0, 42.0, 0.5, 7.75],
        atol=1e-3,
    )
    assert int(out_i.numpy()[0]) == -9876543210
    assert int(out_u.numpy()[0]) == big_u64 + 1


def test_function_constants_vectors(device):
    src = """
    #include <metal_stdlib>
    using namespace metal;
    constant float3 V_F3 [[function_constant(0)]];
    constant int2   V_I2 [[function_constant(1)]];
    constant bool2  V_B2 [[function_constant(2)]];
    constant uint4  V_U4 [[function_constant(3)]];

    kernel void dump_vecs(device float* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
        if (id == 0) {
            out[0] = V_F3.x; out[1] = V_F3.y; out[2] = V_F3.z;
            out[3] = float(V_I2.x); out[4] = float(V_I2.y);
            out[5] = V_B2.x ? 1.0f : 0.0f; out[6] = V_B2.y ? 1.0f : 0.0f;
            out[7] = float(V_U4.x); out[8] = float(V_U4.y);
            out[9] = float(V_U4.z); out[10] = float(V_U4.w);
        }
    }
    """
    out = device.empty(11, np.float32)

    # Plain Python tuples/lists
    p1 = device.compile(
        src,
        "dump_vecs",
        constants={
            "V_F3": (1.5, -2.5, 3.25),
            "V_I2": [-10, 20],
            "V_B2": (True, False),
            "V_U4": (1, 2, 3, 4),
        },
    )
    p1.run([out], grid=1)
    np.testing.assert_allclose(
        out.numpy(), [1.5, -2.5, 3.25, -10.0, 20.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0], atol=1e-5
    )

    # Explicit NumPy 1D arrays
    p2 = device.compile(
        src,
        "dump_vecs",
        constants={
            0: np.array([9.0, 8.0, 7.0], dtype=np.float32),
            1: np.array([5, -6], dtype=np.int32),
            2: np.array([False, True], dtype=np.bool_),
            3: np.array([10, 20, 30, 40], dtype=np.uint32),
        },
    )
    p2.run([out], grid=1)
    np.testing.assert_allclose(
        out.numpy(), [9.0, 8.0, 7.0, 5.0, -6.0, 0.0, 1.0, 10.0, 20.0, 30.0, 40.0], atol=1e-5
    )


def test_function_constants_optional_is_defined(device):
    src = """
    #include <metal_stdlib>
    using namespace metal;
    constant float BIAS [[function_constant(0)]];
    constant bool HAS_BIAS = is_function_constant_defined(BIAS);

    kernel void maybe_bias(
        device const float* inp [[buffer(0)]],
        device       float* out [[buffer(1)]],
        uint id [[thread_position_in_grid]])
    {
        out[id] = HAS_BIAS ? (inp[id] + BIAS) : inp[id];
    }
    """
    a = device.buffer(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    out = device.empty(4, np.float32)

    p_no_bias = device.compile(src, "maybe_bias")
    p_no_bias.run([a, out], grid=4)
    np.testing.assert_allclose(out.numpy(), [1.0, 2.0, 3.0, 4.0])

    p_with_bias = device.compile(src, "maybe_bias", constants={"BIAS": 10.0})
    p_with_bias.run([a, out], grid=4)
    np.testing.assert_allclose(out.numpy(), [11.0, 12.0, 13.0, 14.0])


def test_function_constants_pipeline_cache_and_binary_archive(tmp_path):
    src = """
    #include <metal_stdlib>
    using namespace metal;
    constant int A [[function_constant(0)]];
    constant int B [[function_constant(1)]];
    kernel void linear_k(device int* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
        out[id] = A * int(id) + B;
    }
    """
    d = Device(cache_path=False)
    assert d.pipeline_cache_size == 0

    archive_path = tmp_path / "specialized.metallib"
    archive = d.binary_archive(str(archive_path))

    p1 = d.compile(src, "linear_k", archive=archive, constants={"A": 2, "B": 10})
    assert d.pipeline_cache_size == 1

    # Different dict insertion order must hit the exact same cache entry.
    d.compile(src, "linear_k", constants={"B": 10, "A": 2})
    assert d.pipeline_cache_size == 1

    # Different constant value creates a distinct cache entry.
    p2 = d.compile(src, "linear_k", archive=archive, constants={"A": 5, "B": -1})
    assert d.pipeline_cache_size == 2

    out = d.empty(4, np.int32)
    p1.run([out], grid=4)
    np.testing.assert_array_equal(out.numpy(), [10, 12, 14, 16])
    p2.run([out], grid=4)
    np.testing.assert_array_equal(out.numpy(), [-1, 4, 9, 14])

    # Empty dict vs None share the same cache entry for an unspecialized kernel.
    plain_src = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void noop(device int* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
        out[id] = int(id);
    }
    """
    d.compile(plain_src, "noop")
    n_after = d.pipeline_cache_size
    d.compile(plain_src, "noop", constants={})
    assert d.pipeline_cache_size == n_after

    # Persisting and reopening a BinaryArchive with specialized pipelines works.
    archive.save()
    assert archive_path.exists()
    d2 = Device(cache_path=str(archive_path))
    p_reloaded = d2.compile(src, "linear_k", constants={"A": 2, "B": 10})
    out2 = d2.empty(4, np.int32)
    p_reloaded.run([out2], grid=4)
    np.testing.assert_array_equal(out2.numpy(), [10, 12, 14, 16])


def test_function_constants_validation_errors(device):
    src = """
    #include <metal_stdlib>
    using namespace metal;
    constant uint  U [[function_constant(0)]];
    constant bool  F [[function_constant(1)]];
    constant uchar B [[function_constant(2)]];
    kernel void k(device uint* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
        out[id] = F ? U + uint(B) : U;
    }
    """
    # Missing required constants
    with pytest.raises(ValueError, match="Missing required function constant"):
        device.compile(src, "k")
    with pytest.raises(ValueError, match="Missing required function constant"):
        device.compile(src, "k", constants={"U": 1})

    # Unknown name / index
    with pytest.raises(ValueError, match="no active function constant"):
        device.compile(src, "k", constants={"U": 1, "F": True, "B": 0, "TYPO": 5})
    with pytest.raises(ValueError, match="no active function constant"):
        device.compile(src, "k", constants={99: 1})

    # Large Python int (>= 2^63) gives consistent out-of-range error for uint
    with pytest.raises(ValueError, match="out of range for uint"):
        device.compile(src, "k", constants={"U": 1 << 63, "F": True, "B": 0})

    # NumPy integer key is accepted via operator.index(); NumPy scalar in tuple is rejected
    p_np_key = device.compile(src, "k", constants={np.int64(0): 7, np.int32(1): False, np.uint8(2): 0})
    out_u = device.empty(1, np.uint32)
    p_np_key.run([out_u], grid=1)
    assert int(out_u.numpy()[0]) == 7

    with pytest.raises(TypeError, match="NumPy scalar"):
        device.compile(src, "k", constants={"U": (np.float64(1.0), 2.0)})

    # Float & half overflow checks (explicit inf/nan remain allowed)
    src_fh = """
    #include <metal_stdlib>
    using namespace metal;
    constant half  H [[function_constant(0)]];
    constant float F [[function_constant(1)]];
    kernel void fh(device float* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
        if (id == 0) { out[0] = float(H); out[1] = F; }
    }
    """
    with pytest.raises(ValueError, match="overflows half"):
        device.compile(src_fh, "fh", constants={"H": 70000, "F": 1.0})
    with pytest.raises(ValueError, match="overflows float"):
        device.compile(src_fh, "fh", constants={"H": 1.0, "F": 1e39})
    # Large int >= 2^63 converts cleanly to float; explicit inf/nan are allowed.
    p_inf = device.compile(src_fh, "fh", constants={"H": float("inf"), "F": 1 << 63})
    out_fh = device.empty(2, np.float32)
    p_inf.run([out_fh], grid=1)
    assert np.isinf(out_fh.numpy()[0])
    np.testing.assert_allclose(out_fh.numpy()[1], float(1 << 63), rtol=1e-5)

    # Duplicate binding via name + index
    with pytest.raises(ValueError, match="Duplicate function constant"):
        device.compile(src, "k", constants={"U": 1, 0: 2, "F": True, "B": 0})

    # Explicit NumPy dtype mismatch (int32 given for uint)
    with pytest.raises(ValueError, match="expects uint"):
        device.compile(src, "k", constants={"U": np.int32(1), "F": True, "B": 0})

    # Range & type errors for untyped Python values
    with pytest.raises(ValueError, match="out of range"):
        device.compile(src, "k", constants={"U": -1, "F": True, "B": 0})
    with pytest.raises(ValueError, match="out of range"):
        device.compile(src, "k", constants={"U": 1, "F": True, "B": 300})
    with pytest.raises(ValueError, match="expects uint"):
        device.compile(src, "k", constants={"U": True, "F": True, "B": 0})
    with pytest.raises(ValueError, match="expects bool"):
        device.compile(src, "k", constants={"U": 1, "F": 1, "B": 0})
    with pytest.raises(ValueError, match="integer type"):
        device.compile(src, "k", constants={"U": 1.5, "F": True, "B": 0})

    # Unsupported Python/NumPy types & bad keys
    with pytest.raises(TypeError, match="float64"):
        device.compile(src, "k", constants={"U": np.float64(1.0)})
    with pytest.raises(TypeError, match="mapping"):
        device.compile(src, "k", constants=[("U", 1)])
    with pytest.raises(TypeError, match="not bool"):
        device.compile(src, "k", constants={True: 1})
    with pytest.raises(ValueError, match="cannot be empty"):
        device.compile(src, "k", constants={"": 1})
    with pytest.raises(ValueError, match="non-negative"):
        device.compile(src, "k", constants={-1: 1})


# ---------------------------------------------------------------------------
# Phase 1.2: Explicit threadgroup memory length & introspection
# ---------------------------------------------------------------------------

def test_threadgroup_memory_introspection(device):
    assert device.max_threadgroup_memory_length >= 16384
    assert device.max_threadgroup_memory_length % 16 == 0

    no_tg_src = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void plain(device float* a [[buffer(0)]], uint id [[thread_position_in_grid]]) {
        a[id] += 1.0f;
    }
    """
    static_tg_src = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void static_tile(device float* a [[buffer(0)]],
                            uint gid [[thread_position_in_grid]],
                            uint lid [[thread_position_in_threadgroup]]) {
        threadgroup float tile[256];
        tile[lid] = a[gid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a[gid] = tile[lid];
    }
    """
    p_plain = device.compile(no_tg_src, "plain")
    p_static = device.compile(static_tg_src, "static_tile")
    assert p_plain.static_threadgroup_memory_length == 0
    assert p_static.static_threadgroup_memory_length >= 256 * 4


def test_threadgroup_memory_single_multi_and_sparse_slots(device):
    # Single dynamic slot [[threadgroup(0)]] via int shorthand: reverse within each threadgroup.
    src_single = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void tg_reverse(
        device const float* src  [[buffer(0)]],
        device       float* dst  [[buffer(1)]],
        threadgroup  float* tile [[threadgroup(0)]],
        uint gid [[thread_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]],
        uint tgs [[threads_per_threadgroup]])
    {
        tile[lid] = src[gid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dst[gid] = tile[tgs - 1 - lid];
    }
    """
    tg = 64
    x = np.arange(128, dtype=np.float32)
    a = device.buffer(x)
    out = device.empty(128, np.float32)
    p = device.compile(src_single, "tg_reverse")
    start, end = p.run([a, out], grid=128, threadgroup=tg, threadgroup_memory=tg * 4)
    assert end >= start
    expected = np.concatenate([x[:tg][::-1], x[tg:][::-1]])
    np.testing.assert_allclose(out.numpy(), expected)

    # Async wait=False + synchronize()
    out.contents[:] = 0
    assert p.run([a, out], grid=128, wait=False, threadgroup=tg, threadgroup_memory=tg * 4) == (0.0, 0.0)
    assert device.synchronize() is True
    np.testing.assert_allclose(out.numpy(), expected)

    # Multiple dynamic slots [[threadgroup(0)]] and [[threadgroup(1)]] via list,
    # plus sparse slots [[threadgroup(0)]] and [[threadgroup(2)]] via dict.
    src_multi = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void tg_two_slots(
        device const float* src [[buffer(0)]],
        device       float* dst [[buffer(1)]],
        threadgroup  float* s0  [[threadgroup(0)]],
        threadgroup  float* s2  [[threadgroup(2)]],
        uint gid [[thread_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]],
        uint tgs [[threads_per_threadgroup]])
    {
        s0[lid] = src[gid];
        s2[lid] = src[gid] * 2.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dst[gid] = s0[tgs - 1 - lid] + s2[lid];
    }
    """
    p_sparse = device.compile(src_multi, "tg_two_slots")
    p_sparse.run([a, out], grid=128, threadgroup=tg, threadgroup_memory={0: tg * 4, 2: tg * 4})
    np.testing.assert_allclose(out.numpy(), expected + x * 2.0)

    # Positional list binding for slots 0, 1
    src_pos = src_multi.replace("[[threadgroup(2)]]", "[[threadgroup(1)]]")
    p_pos = device.compile(src_pos, "tg_two_slots")
    out.contents[:] = 0
    p_pos.run([a, out], grid=128, threadgroup=tg, threadgroup_memory=[tg * 4, tg * 4])
    np.testing.assert_allclose(out.numpy(), expected + x * 2.0)


def test_threadgroup_memory_batched_command_buffer_resets_slots(device):
    """Dispatch 1 uses 20 KB dynamic [[threadgroup(0)]]; dispatch 2 in the SAME
    CommandBuffer uses 20 KB static threadgroup memory. Because 20 KB + 20 KB >
    32 KB (Apple Silicon maxThreadgroupMemoryLength), dispatch 2 only succeeds
    if dispatch 1 resets its dynamic slot to 0 after encoding."""
    max_tg = device.max_threadgroup_memory_length
    half_plus = ((max_tg // 2 + 2048) // 16) * 16  # > max_tg / 2, aligned to 16
    static_floats = half_plus // 4

    src_dyn = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void dyn_big(
        device float* buf [[buffer(0)]],
        threadgroup float* scratch [[threadgroup(0)]],
        uint gid [[thread_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]])
    {
        scratch[lid] = buf[gid] + 1.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[gid] = scratch[lid];
    }
    """
    src_static = f"""
    #include <metal_stdlib>
    using namespace metal;
    kernel void static_big(
        device float* buf [[buffer(0)]],
        uint gid [[thread_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]])
    {{
        threadgroup float scratch[{static_floats}];
        scratch[lid] = buf[gid] * 2.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[gid] = scratch[lid];
    }}
    """
    p_dyn = device.compile(src_dyn, "dyn_big")
    p_static = device.compile(src_static, "static_big")
    assert p_static.static_threadgroup_memory_length >= half_plus

    buf = device.buffer(np.arange(64, dtype=np.float32))
    with device.command_buffer() as cb:
        p_dyn.run([buf], grid=64, threadgroup=32, cb=cb, threadgroup_memory=half_plus)
        p_static.run([buf], grid=64, threadgroup=32, cb=cb)
    np.testing.assert_allclose(buf.numpy(), (np.arange(64, dtype=np.float32) + 1.0) * 2.0)


def test_threadgroup_memory_validation_errors(device):
    src = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void needs_tg(
        device float* buf [[buffer(0)]],
        threadgroup float* s0 [[threadgroup(0)]],
        threadgroup float* s1 [[threadgroup(1)]],
        uint gid [[thread_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]])
    {
        s0[lid] = buf[gid];
        s1[lid] = s0[lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[gid] = s1[lid];
    }
    """
    p = device.compile(src, "needs_tg")
    buf = device.empty(32, np.float32)

    # Missing required threadgroup_memory slots
    with pytest.raises(RuntimeError, match="threadgroup\\(0\\)"):
        p.run([buf], grid=32, threadgroup=32)
    with pytest.raises(RuntimeError, match="threadgroup\\(1\\)"):
        p.run([buf], grid=32, threadgroup=32, threadgroup_memory=128)

    # Alignment & positive-length checks
    with pytest.raises(ValueError, match="multiple of 16"):
        p.run([buf], grid=32, threadgroup=32, threadgroup_memory=[12, 16])
    with pytest.raises(ValueError, match="positive multiple of 16"):
        p.run([buf], grid=32, threadgroup=32, threadgroup_memory=[0, 16])
    with pytest.raises(ValueError, match="positive multiple of 16"):
        p.run([buf], grid=32, threadgroup=32, threadgroup_memory=[-16, 16])

    # Index bounds & type errors
    with pytest.raises(ValueError, match="index must be in"):
        p.run([buf], grid=32, threadgroup=32, threadgroup_memory={31: 16})
    with pytest.raises(TypeError, match="not bool"):
        p.run([buf], grid=32, threadgroup=32, threadgroup_memory=True)
    with pytest.raises(TypeError, match="must be an int"):
        p.run([buf], grid=32, threadgroup=32, threadgroup_memory=[16.0, 16])

    # Exceeds device.max_threadgroup_memory_length (including 64-bit wraparound)
    over = ((device.max_threadgroup_memory_length + 16) // 16) * 16
    with pytest.raises(ValueError, match="exceeds device max_threadgroup_memory_length"):
        p.run([buf], grid=32, threadgroup=32, threadgroup_memory=[over, 16])
    with pytest.raises(ValueError, match="exceeds device max_threadgroup_memory_length"):
        p.run([buf], grid=32, threadgroup=32, threadgroup_memory={0: 1 << 63, 1: 1 << 63})

    # NumPy integer accepted via operator.index()
    p.run([buf], grid=32, threadgroup=32, threadgroup_memory=[np.int64(128), np.int32(128)])

    # Undersized fixed-size threadgroup struct/array reference rejected via reflection
    src_fixed_tg = """
    #include <metal_stdlib>
    using namespace metal;
    struct Tile64 { float data[64]; };
    kernel void fixed_tg(
        device float* buf [[buffer(0)]],
        threadgroup Tile64& tile [[threadgroup(0)]],
        uint gid [[thread_position_in_grid]],
        uint lid [[thread_position_in_threadgroup]])
    {
        tile.data[lid] = buf[gid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[gid] = tile.data[lid];
    }
    """
    p_fixed = device.compile(src_fixed_tg, "fixed_tg")
    with pytest.raises(ValueError, match="smaller than the kernel's minimum argument size"):
        p_fixed.run([buf], grid=32, threadgroup=32, threadgroup_memory=16)
    p_fixed.run([buf], grid=32, threadgroup=32, threadgroup_memory=64 * 4)

    # Failed threadgroup_memory checks (both C++ and Python-side) poison cb.
    cb = device.command_buffer()
    with pytest.raises(RuntimeError, match="threadgroup"):
        p.run([buf], grid=32, threadgroup=32, cb=cb)
    with pytest.raises(RuntimeError):
        cb.commit()

    cb_py = device.command_buffer()
    with pytest.raises(ValueError, match="multiple of 16"):
        p.run([buf], grid=32, threadgroup=32, cb=cb_py, threadgroup_memory=[12, 16])
    with pytest.raises(RuntimeError):
        cb_py.commit()


def test_threadgroup_memory_batched_reset_under_metal_debug_layer():
    """Verify under MTL_DEBUG_LAYER=1 that resetting dynamic threadgroup memory
    with setThreadgroupMemoryLength(0, idx) after each batched dispatch is
    accepted by Metal's API validation layer and prevents overflow into a
    subsequent static-threadgroup-memory dispatch in the same CommandBuffer."""
    script = """
import numpy as np
import mtlpy

device = mtlpy.Device(cache_path=False)
max_tg = device.max_threadgroup_memory_length
half_plus = ((max_tg // 2 + 2048) // 16) * 16
static_floats = half_plus // 4

src_dyn = '''
#include <metal_stdlib>
using namespace metal;
kernel void dyn_big(
    device float* buf [[buffer(0)]],
    threadgroup float* scratch [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]])
{
    scratch[lid] = buf[gid] + 1.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[gid] = scratch[lid];
}
'''
src_static = f'''
#include <metal_stdlib>
using namespace metal;
kernel void static_big(
    device float* buf [[buffer(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]])
{{{{
    threadgroup float scratch[{static_floats}];
    scratch[lid] = buf[gid] * 2.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[gid] = scratch[lid];
}}}}
'''
p_dyn = device.compile(src_dyn, "dyn_big")
p_static = device.compile(src_static, "static_big")
buf = device.buffer(np.arange(64, dtype=np.float32))
with device.command_buffer() as cb:
    p_dyn.run([buf], grid=64, threadgroup=32, cb=cb, threadgroup_memory=half_plus)
    p_static.run([buf], grid=64, threadgroup=32, cb=cb)
np.testing.assert_allclose(buf.numpy(), (np.arange(64, dtype=np.float32) + 1.0) * 2.0)
"""
    env = os.environ.copy()
    env["MTL_DEBUG_LAYER"] = "1"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"MTL_DEBUG_LAYER=1 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
