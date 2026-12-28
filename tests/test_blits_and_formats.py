import gc
import os
import subprocess
import sys

import numpy as np
import pytest

import mtlpy
from mtlpy import GPUError, StorageMode
from mtlpy.utils import _PIXEL_FORMATS


@pytest.fixture
def device():
    return mtlpy.Device(cache_path=False)


# ---------------------------------------------------------------------------
# Expanded pixel formats (Phase 1.5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", sorted(_PIXEL_FORMATS.keys()))
def test_all_pixel_formats_roundtrip(device, fmt):
    info = mtlpy.utils.pixel_format_info(fmt)
    h, w = 8, 12
    expected_shape = (h, w, info.channels) if info.channels > 1 else (h, w)
    rng = np.random.default_rng(42)

    if np.issubdtype(info.dtype, np.floating):
        arr = rng.uniform(-2.0, 2.0, size=expected_shape).astype(info.dtype)
    elif np.issubdtype(info.dtype, np.signedinteger):
        lo = max(int(np.iinfo(info.dtype).min), -1000)
        hi = min(int(np.iinfo(info.dtype).max), 1000)
        arr = rng.integers(lo, hi + 1, size=expected_shape, dtype=info.dtype)
    else:
        hi = min(int(np.iinfo(info.dtype).max), 1000)
        arr = rng.integers(0, hi + 1, size=expected_shape, dtype=info.dtype)

    tex = device.texture(arr, fmt)
    assert tex.shape == expected_shape
    assert tex.channels == info.channels
    assert tex.dtype == info.dtype
    assert tex.mipmap_level_count == 1

    out = tex.download()
    assert out.shape == expected_shape
    assert out.dtype == info.dtype
    np.testing.assert_array_equal(out, arr)


@pytest.mark.parametrize("fmt", sorted(_PIXEL_FORMATS.keys()))
def test_to_buffer_all_pixel_formats(device, fmt):
    info = mtlpy.utils.pixel_format_info(fmt)
    shape = (6, 8, info.channels) if info.channels > 1 else (6, 8)
    rng = np.random.default_rng(7)
    if np.issubdtype(info.dtype, np.floating):
        arr = rng.uniform(-5.0, 5.0, size=shape).astype(info.dtype)
    elif np.issubdtype(info.dtype, np.signedinteger):
        lo = int(np.iinfo(info.dtype).min)
        hi = int(np.iinfo(info.dtype).max)
        arr = rng.integers(lo, hi + 1, size=shape, dtype=info.dtype)
        # Explicitly include Snorm min value (-128 / -32768) to verify exact roundtrip
        arr.reshape(-1)[0] = lo
    else:
        hi = int(np.iinfo(info.dtype).max)
        arr = rng.integers(0, hi + 1, size=shape, dtype=info.dtype)
        # Include 188 to catch sRGB linearization regressions
        arr.reshape(-1)[0] = 188

    tex = device.texture(arr, fmt)
    buf = tex.to_buffer()
    assert buf.shape == shape
    assert buf.dtype == info.dtype
    np.testing.assert_array_equal(buf.numpy(), arr)


def test_srgb_shader_read_linearizes(device):
    # sRGB byte 188 (~0.737) decodes to ~0.502 in linear space when read by a shader.
    src_val = np.full((4, 4, 4), 188, dtype=np.uint8)
    tex_srgb = device.texture(src_val, "rgba8Unorm_srgb", writable=False)
    tex_lin = device.texture(src_val, "rgba8Unorm", writable=False)

    shader_src = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void read_r(
        texture2d<float, access::read> tex [[texture(0)]],
        device float* out [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        out[gid.y * 4 + gid.x] = tex.read(gid).r;
    }
    """
    pipe = device.compile(shader_src, "read_r")
    out_srgb = device.empty(16, np.float32)
    out_lin = device.empty(16, np.float32)
    pipe.run([out_srgb], grid=(4, 4, 1), textures=[tex_srgb])
    pipe.run([out_lin], grid=(4, 4, 1), textures=[tex_lin])

    np.testing.assert_allclose(out_lin.contents, 188.0 / 255.0, atol=1e-3)
    expected_srgb = ((188.0 / 255.0 + 0.055) / 1.055) ** 2.4
    np.testing.assert_allclose(out_srgb.contents, expected_srgb, atol=2e-3)


# ---------------------------------------------------------------------------
# Buffer fill (Phase 1.3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage", [StorageMode.SHARED, StorageMode.PRIVATE, StorageMode.MANAGED])
def test_fill_buffer_storage_modes(device, storage):
    buf = device.empty(64, np.uint8, storage=storage)
    buf.fill(0xAB)
    np.testing.assert_array_equal(buf.contents, np.full(64, 0xAB, dtype=np.uint8))

    # Partial range fill
    buf.fill(0x34, offset=16, size_bytes=20)
    expected = np.full(64, 0xAB, dtype=np.uint8)
    expected[16:36] = 0x34
    np.testing.assert_array_equal(buf.contents, expected)

    # Default zero fill on tail
    device.fill_buffer(buf, 0, offset=48)
    expected[48:] = 0
    np.testing.assert_array_equal(buf.contents, expected)


def test_fill_buffer_zero_length_and_async(device):
    buf = device.buffer(np.arange(16, dtype=np.uint8))
    buf.fill(0xFF, offset=0, size_bytes=0)
    buf.fill(0xFF, offset=16, size_bytes=0)
    np.testing.assert_array_equal(buf.contents, np.arange(16, dtype=np.uint8))

    buf.fill(0x55, wait=False)
    device.synchronize()
    np.testing.assert_array_equal(buf.contents, np.full(16, 0x55, dtype=np.uint8))

    # Prior async GPUError is surfaced even on a 0-byte fill
    device._dev._inject_error_for_testing("injected fill error")
    with pytest.raises(GPUError, match="injected fill error"):
        buf.fill(0, size_bytes=0)


def test_fill_buffer_unaligned_and_odd_sizes(device):
    # Odd-sized uint8 and bool buffers + 1-byte granularity on Apple Silicon
    odd = device.empty(7, np.uint8)
    odd.fill(0x7F)
    np.testing.assert_array_equal(odd.contents, np.full(7, 0x7F, dtype=np.uint8))

    odd.fill(0x12, offset=1, size_bytes=3)
    expected = np.array([0x7F, 0x12, 0x12, 0x12, 0x7F, 0x7F, 0x7F], dtype=np.uint8)
    np.testing.assert_array_equal(odd.contents, expected)

    b_bool = device.empty(3, np.bool_)
    b_bool.fill(1)
    np.testing.assert_array_equal(b_bool.contents, [True, True, True])


def test_fill_buffer_validation(device):
    buf = device.empty(16, np.uint8)
    with pytest.raises(ValueError):
        buf.fill(-1)
    with pytest.raises(ValueError):
        buf.fill(256)
    with pytest.raises(TypeError):
        buf.fill(True)
    with pytest.raises(ValueError):
        buf.fill(0, offset=-1)
    with pytest.raises(ValueError):
        buf.fill(0, size_bytes=-1)
    with pytest.raises(ValueError):
        buf.fill(0, offset=10, size_bytes=7)
    with pytest.raises(ValueError):
        buf.fill(0, offset=2**63, size_bytes=1)
    with pytest.raises(TypeError):
        device.fill_buffer("not a buffer", 0)

    other = mtlpy.Device(cache_path=False)
    other_buf = other.empty(16, np.uint8)
    with pytest.raises(ValueError, match="different Device"):
        device.fill_buffer(other_buf, 0)


# ---------------------------------------------------------------------------
# Partial region texture blits (Phase 1.3)
# ---------------------------------------------------------------------------


def test_partial_region_upload_download_2d(device):
    base = np.zeros((20, 32, 4), dtype=np.uint8)
    tex = device.texture(base, "rgba8Unorm")

    patch = np.arange(8 * 12 * 4, dtype=np.uint8).reshape(8, 12, 4)
    # Put patch at byte offset 64 inside a larger staging buffer
    staging = device.empty(64 + patch.size, np.uint8)
    staging.contents[64:] = patch.reshape(-1)

    tex.upload_from_buffer(staging, offset=64, origin=(5, 7), size=(8, 12))
    full = tex.download()
    expected = base.copy()
    expected[5:13, 7:19] = patch
    np.testing.assert_array_equal(full, expected)

    # Download just a sub-rect back into a buffer at offset 32
    dl_buf = device.empty(32 + 4 * 6 * 4, np.uint8)
    tex.download_to_buffer(dl_buf, offset=32, origin=(7, 9), size=(4, 6))
    got_sub = dl_buf.contents[32:].reshape(4, 6, 4)
    np.testing.assert_array_equal(got_sub, expected[7:11, 9:15])


def test_partial_region_copy_to_2d_and_private(device):
    canvas_arr = np.zeros((32, 40), dtype=np.float32)
    tile_arr = np.arange(10 * 14, dtype=np.float32).reshape(10, 14) + 1.0

    canvas = device.texture(canvas_arr, "r32Float", private=True)
    tile = device.texture(tile_arr, "r32Float", private=True)

    # Paste entire smaller tile into larger canvas with size=None
    tile.copy_to(canvas, dst_origin=(6, 10))
    expected = canvas_arr.copy()
    expected[6:16, 10:24] = tile_arr
    np.testing.assert_array_equal(canvas.download(), expected)

    # Copy a sub-region of tile into a different corner of canvas
    tile.copy_to(canvas, src_origin=(2, 3), dst_origin=(20, 4), size=(5, 6))
    expected[20:25, 4:10] = tile_arr[2:7, 3:9]
    np.testing.assert_array_equal(canvas.download(), expected)


def test_partial_region_1d_and_3d(device):
    # 1D
    tex1 = device.texture(np.zeros(32, dtype=np.float32), "r32Float")
    patch1 = device.buffer(np.arange(1, 9, dtype=np.float32))
    tex1.upload_from_buffer(patch1, origin=(10,), size=(8,))
    exp1 = np.zeros(32, dtype=np.float32)
    exp1[10:18] = np.arange(1, 9, dtype=np.float32)
    np.testing.assert_array_equal(tex1.download(), exp1)

    dst1 = device.empty_texture((20,), "r32Float")
    dst1.upload(np.zeros(20, dtype=np.float32))
    tex1.copy_to(dst1, src_origin=(10,), dst_origin=(4,), size=(8,))
    exp1_dst = np.zeros(20, dtype=np.float32)
    exp1_dst[4:12] = np.arange(1, 9, dtype=np.float32)
    np.testing.assert_array_equal(dst1.download(), exp1_dst)

    # 3D
    vol = np.zeros((4, 10, 12), dtype=np.float32)
    tex3 = device.texture(vol, "r32Float")
    sub3 = np.arange(2 * 4 * 5, dtype=np.float32).reshape(2, 4, 5) + 1.0
    sub3_buf = device.buffer(sub3)
    tex3.upload_from_buffer(sub3_buf, origin=(1, 2, 3), size=(2, 4, 5))
    exp3 = vol.copy()
    exp3[1:3, 2:6, 3:8] = sub3
    np.testing.assert_array_equal(tex3.download(), exp3)

    dl3 = device.empty((2, 4, 5), np.float32)
    tex3.download_to_buffer(dl3, origin=(1, 2, 3), size=(2, 4, 5))
    np.testing.assert_array_equal(dl3.numpy(), sub3)


def test_partial_region_validation(device):
    tex = device.empty_texture((16, 16), "r32Float")
    buf = device.empty(16 * 16, np.float32)

    with pytest.raises(ValueError):
        tex.upload_from_buffer(buf, origin=(10, 10), size=(8, 8))
    with pytest.raises(ValueError):
        tex.upload_from_buffer(buf, origin=(-1, 0), size=(4, 4))
    with pytest.raises(ValueError):
        tex.upload_from_buffer(buf, origin=(0, 0), size=(0, 4))
    with pytest.raises(ValueError):
        tex.upload_from_buffer(buf, origin=(0,), size=(4, 4))
    with pytest.raises(TypeError):
        tex.upload_from_buffer(buf, origin=(True, 0), size=(4, 4))
    with pytest.raises(ValueError):
        tex.upload_from_buffer(buf, offset=-4, origin=(0, 0), size=(4, 4))
    small_buf = device.empty(4, np.float32)
    with pytest.raises(ValueError):
        tex.upload_from_buffer(small_buf, origin=(0, 0), size=(4, 4))

    tex3 = device.empty_texture((4, 4, 4), "r32Float")
    with pytest.raises(ValueError, match="dims"):
        tex.copy_to(tex3, size=(4, 4))
    with pytest.raises(TypeError):
        device.copy_texture(tex, "not a texture")


def test_texture_blit_offset_alignment(device):
    # rgba8Unorm (4 B/texel) rejects offset=1
    tex_rgba = device.empty_texture((4, 4), "rgba8Unorm")
    buf_u8 = device.empty(4 * 4 * 4 + 16, np.uint8)
    with pytest.raises(ValueError, match="multiple of texture pixel size"):
        tex_rgba.upload_from_buffer(buf_u8, offset=1)
    with pytest.raises(ValueError, match="multiple of texture pixel size"):
        tex_rgba.download_to_buffer(buf_u8, offset=2)

    # rgba32Float (16 B/texel) rejects offset=4, accepts offset=16
    tex_f4 = device.empty_texture((4, 4), "rgba32Float")
    buf_f32 = device.empty(4 * 4 * 4 + 8, np.float32)
    with pytest.raises(ValueError, match="multiple of texture pixel size"):
        tex_f4.upload_from_buffer(buf_f32, offset=4)
    with pytest.raises(ValueError, match="multiple of texture pixel size"):
        tex_f4.download_to_buffer(buf_f32, offset=12)
    tex_f4.upload_from_buffer(buf_f32, offset=16)
    tex_f4.download_to_buffer(buf_f32, offset=16)

    # r8Unorm (1 B/texel) accepts offset=1; r16Float (2 B/texel) accepts offset=2
    tex_r8 = device.empty_texture((4, 4), "r8Unorm")
    tex_r8.upload_from_buffer(buf_u8, offset=1)
    tex_r16 = device.empty_texture((4, 4), "r16Float")
    buf_f16 = device.empty(4 * 4 + 4, np.float16)
    with pytest.raises(ValueError, match="multiple of texture pixel size"):
        tex_r16.upload_from_buffer(buf_f16, offset=1)
    tex_r16.upload_from_buffer(buf_f16, offset=2)


def test_copy_texture_overlap_and_mip_counts(device):
    arr = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
    tex = device.texture(arr, "r32Float")

    # Overlapping self-copy is rejected (including through Texture.view() chains)
    with pytest.raises(ValueError, match="Overlapping"):
        tex.copy_to(tex)
    with pytest.raises(ValueError, match="Overlapping"):
        tex.copy_to(tex, src_origin=(0, 0), dst_origin=(2, 2), size=(4, 4))
    tex_v = tex.view()
    tex_vv = tex_v.view()
    with pytest.raises(ValueError, match="Overlapping"):
        tex.copy_to(tex_v)
    with pytest.raises(ValueError, match="Overlapping"):
        tex.copy_to(tex_vv, src_origin=(0, 0), dst_origin=(1, 1), size=(4, 4))

    # Non-overlapping self-copy succeeds (copy left half onto right half)
    tex.copy_to(tex, src_origin=(0, 0), dst_origin=(0, 4), size=(8, 4))
    got = tex.download()
    np.testing.assert_array_equal(got[:, 4:], arr[:, :4])

    # Non-overlapping mip-level view copy succeeds (level 0 region -> level 1 view)
    mip_t = device.texture(np.full((8, 8), 3.0, dtype=np.float32), "r32Float", mipmapped=True)
    mip_v1 = mip_t.view(levels=1)
    mip_t.copy_to(mip_v1, src_origin=(0, 0), dst_origin=(0, 0), size=(4, 4))
    np.testing.assert_allclose(mip_t.download(level=1), 3.0)
    # Overlapping via mip view back into same underlying mip level is rejected
    with pytest.raises(ValueError, match="Overlapping"):
        mip_v1.copy_to(mip_t, src_level=0, dst_level=1, src_origin=(0, 0), dst_origin=(1, 1), size=(2, 2))

    # Whole-texture copy with matching mipmap counts copies ALL levels
    src_mip = device.texture(np.full((8, 8), 5.0, dtype=np.float32), "r32Float", mipmapped=True)
    src_mip.generate_mipmaps()
    dst_mip = device.empty_texture((8, 8), "r32Float", mipmapped=True)
    src_mip.copy_to(dst_mip)
    for lvl in range(src_mip.mipmap_level_count):
        np.testing.assert_allclose(dst_mip.download(level=lvl), src_mip.download(level=lvl))

    # Whole-texture copy with differing mipmap counts copies base level 0 cleanly
    dst_single = device.empty_texture((8, 8), "r32Float")
    src_mip.copy_to(dst_single)
    np.testing.assert_allclose(dst_single.download(), 5.0)


# ---------------------------------------------------------------------------
# Mipmaps & generate_mipmaps (Phase 1.3 + 1.5)
# ---------------------------------------------------------------------------


def test_mipmapped_texture_shapes_and_generate_mipmaps(device):
    # 2x2 uniform blocks in a 4x4 image so box downsampling is exact
    lvl0 = np.array(
        [
            [1.0, 1.0, 3.0, 3.0],
            [1.0, 1.0, 3.0, 3.0],
            [5.0, 5.0, 7.0, 7.0],
            [5.0, 5.0, 7.0, 7.0],
        ],
        dtype=np.float32,
    )
    tex = device.texture(lvl0, "r32Float", mipmapped=True)
    assert tex.mipmap_level_count == 3
    assert tex.mip_shape(0) == (4, 4)
    assert tex.mip_shape(1) == (2, 2)
    assert tex.mip_shape(2) == (1, 1)

    tex.generate_mipmaps()
    np.testing.assert_allclose(tex.download(level=0), lvl0)
    np.testing.assert_allclose(tex.download(level=1), [[1.0, 3.0], [5.0, 7.0]], atol=1e-5)
    np.testing.assert_allclose(tex.download(level=2), [[4.0]], atol=1e-5)

    # Copy mip level 1 directly into a standalone 2x2 texture
    small = device.empty_texture((2, 2), "r32Float")
    tex.copy_to(small, src_level=1, dst_level=0)
    np.testing.assert_allclose(small.download(), [[1.0, 3.0], [5.0, 7.0]], atol=1e-5)


def test_mipmap_manual_level_upload_and_heap(device):
    heap = device.heap(1024 * 1024, storage=StorageMode.SHARED)
    tex = heap.empty_texture((16, 32), "rgba8Unorm", mipmap_levels=3)
    assert tex.mipmap_level_count == 3
    assert tex.mip_shape(0) == (16, 32, 4)
    assert tex.mip_shape(1) == (8, 16, 4)
    assert tex.mip_shape(2) == (4, 8, 4)

    lvl0 = np.full((16, 32, 4), 10, dtype=np.uint8)
    lvl1 = np.full((8, 16, 4), 20, dtype=np.uint8)
    lvl2 = np.full((4, 8, 4), 30, dtype=np.uint8)
    tex.upload(lvl0, level=0)
    tex.upload(lvl1, level=1)
    tex.upload(lvl2, level=2)

    np.testing.assert_array_equal(tex.download(level=0), lvl0)
    np.testing.assert_array_equal(tex.download(level=1), lvl1)
    np.testing.assert_array_equal(tex.download(level=2), lvl2)

    # 3D mipmapped texture
    vol = device.empty_texture((4, 8, 16), "r32Float", mipmapped=True)
    assert vol.mipmap_level_count == 5
    assert vol.mip_shape(2) == (1, 2, 4)
    assert vol.mip_shape(4) == (1, 1, 1)


def test_mipmap_validation(device):
    with pytest.raises(ValueError, match="1D"):
        device.empty_texture((32,), "r32Float", mipmapped=True)
    with pytest.raises(ValueError):
        device.empty_texture((16, 16), "r32Float", mipmap_levels=0)
    with pytest.raises(ValueError):
        device.empty_texture((16, 16), "r32Float", mipmap_levels=6)  # max is 5
    with pytest.raises(TypeError):
        device.empty_texture((16, 16), "r32Float", mipmap_levels=True)

    non_mip = device.empty_texture((8, 8), "r32Float")
    with pytest.raises(ValueError, match="mipmap_level_count > 1"):
        non_mip.generate_mipmaps()

    int_mip = device.empty_texture((8, 8), "r32Uint", mipmapped=True)
    with pytest.raises(ValueError, match="integer pixel format"):
        int_mip.generate_mipmaps()

    with pytest.raises(ValueError):
        non_mip.mip_shape(1)
    with pytest.raises(ValueError):
        non_mip.download(level=-1)
    with pytest.raises(ValueError):
        mtlpy.utils.max_mipmap_levels(0, 8)
    with pytest.raises(ValueError):
        mtlpy.utils.max_mipmap_levels(8, 0, 4)


@pytest.mark.parametrize("fmt", ["rgba8Unorm_srgb", "r8Snorm", "rgba16Float", "rgba32Float"])
def test_generate_mipmaps_additional_formats(device, fmt):
    info = mtlpy.utils.pixel_format_info(fmt)
    shape = (8, 8, info.channels) if info.channels > 1 else (8, 8)
    val = 64 if np.issubdtype(info.dtype, np.integer) else 2.0
    arr = np.full(shape, val, dtype=info.dtype)
    tex = device.texture(arr, fmt, mipmapped=True)
    tex.generate_mipmaps()
    lvl1 = tex.download(level=1)
    assert lvl1.shape == tex.mip_shape(1)
    np.testing.assert_allclose(lvl1.astype(np.float32), float(val), atol=1.5)


def test_generate_mipmaps_3d(device):
    vol = np.full((4, 4, 4), 3.5, dtype=np.float32)
    tex = device.texture(vol, "r32Float", mipmapped=True)
    tex.generate_mipmaps()
    np.testing.assert_allclose(tex.download(level=1), np.full((2, 2, 2), 3.5, dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(tex.download(level=2), np.full((1, 1, 1), 3.5, dtype=np.float32), atol=1e-5)


# ---------------------------------------------------------------------------
# Texture.view() (Phase 1.5)
# ---------------------------------------------------------------------------


def test_texture_view_pixel_format_aliasing(device):
    floats = np.array([[1.0, -2.5, 3.25, 0.0], [42.0, 0.5, -0.125, 100.0]], dtype=np.float32)
    tex = device.texture(floats, "r32Float", pixel_format_view=True)

    u32_view = tex.view("r32Uint")
    assert u32_view.pixel_format == "r32Uint"
    assert u32_view.shape == (2, 4)
    np.testing.assert_array_equal(u32_view.download(), floats.view(np.uint32))

    # Write through the uint32 view and verify parent float texture sees the bits live
    new_floats = np.array([[7.5, -1.0, 2.0, 4.0], [8.0, 16.0, 32.0, 64.0]], dtype=np.float32)
    u32_view.upload(new_floats.view(np.uint32))
    np.testing.assert_array_equal(tex.download(), new_floats)

    # Also reinterpret 4 B/texel as 4-channel rgba8Uint
    rgba_view = tex.view("rgba8Uint")
    assert rgba_view.shape == (2, 4, 4)
    np.testing.assert_array_equal(
        rgba_view.download().reshape(-1),
        new_floats.view(np.uint8).reshape(-1),
    )


def test_texture_view_mip_slice_and_lifetime(device):
    lvl0 = np.full((8, 8), 2.0, dtype=np.float32)
    tex = device.texture(lvl0, "r32Float", mipmapped=True, pixel_format_view=True)
    tex.generate_mipmaps()

    v1 = tex.view(levels=1)
    assert v1.shape == (4, 4)
    assert v1.mipmap_level_count == 1
    np.testing.assert_allclose(v1.download(), np.full((4, 4), 2.0, dtype=np.float32))

    # Mutate mip 1 through the view, verify parent sees it
    patch = np.arange(16, dtype=np.float32).reshape(4, 4)
    v1.upload(patch)
    np.testing.assert_array_equal(tex.download(level=1), patch)

    # Multi-level slice via range and tuple + format reinterpretation
    v_range = tex.view("r32Uint", levels=range(1, 3))
    assert v_range.mipmap_level_count == 2
    assert v_range.mip_shape(0) == (4, 4)
    assert v_range.mip_shape(1) == (2, 2)
    np.testing.assert_array_equal(v_range.download(level=0), patch.view(np.uint32))

    v_tuple = tex.view(levels=(1, 2))
    np.testing.assert_array_equal(v_tuple.download(level=0), patch)

    # Dropping parent texture must not invalidate the view
    del tex
    gc.collect()
    np.testing.assert_array_equal(v1.download(), patch)


def test_texture_view_validation(device):
    tex = device.empty_texture((8, 8), "r32Float", mipmapped=True)
    # Same-format mip slice does NOT require pixel_format_view=True
    assert tex.view(levels=1).shape == (4, 4)

    # Different format without pixel_format_view=True raises
    with pytest.raises(ValueError, match="pixel_format_view=True"):
        tex.view("r32Uint")

    tex_v = device.empty_texture((8, 8), "r32Float", mipmapped=True, pixel_format_view=True)
    # Incompatible bytes per texel (4 B -> 1 B)
    with pytest.raises(ValueError, match="Incompatible pixel format view"):
        tex_v.view("r8Unorm")
    with pytest.raises(ValueError):
        tex_v.view(levels=-1)
    with pytest.raises(ValueError):
        tex_v.view(levels=4)  # only levels 0..3 exist for 8x8
    with pytest.raises(ValueError):
        tex_v.view(levels=(2, 3))
    with pytest.raises(ValueError):
        tex_v.view(levels=(0, 0))
    with pytest.raises(ValueError):
        tex_v.view(levels=range(0, 4, 2))
    with pytest.raises(TypeError):
        tex_v.view(levels=True)


def test_texture_view_srgb_without_flag_and_1d_3d_heap(device):
    # Linear <-> sRGB view works WITHOUT pixel_format_view=True (Apple Metal recommendation)
    src = np.full((4, 4, 4), 188, dtype=np.uint8)
    tex = device.texture(src, "rgba8Unorm")
    assert not tex.pixel_format_view
    srgb_view = tex.view("rgba8Unorm_srgb")
    assert srgb_view.pixel_format == "rgba8Unorm_srgb"
    np.testing.assert_array_equal(srgb_view.download(), src)
    lin_back = srgb_view.view("rgba8Unorm")
    np.testing.assert_array_equal(lin_back.download(), src)

    # 1D texture view
    arr1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    t1 = device.texture(arr1, "r32Float", pixel_format_view=True)
    np.testing.assert_array_equal(t1.view("r32Uint").download(), arr1.view(np.uint32))

    # 3D texture view (mip slice + format reinterpretation)
    vol = np.full((4, 4, 4), 2.5, dtype=np.float32)
    t3 = device.texture(vol, "r32Float", mipmapped=True, pixel_format_view=True)
    t3.generate_mipmaps()
    v3 = t3.view("r32Uint", levels=1)
    assert v3.shape == (2, 2, 2)
    np.testing.assert_array_equal(v3.download(), np.full((2, 2, 2), 2.5, dtype=np.float32).view(np.uint32))

    # View of a Heap-allocated texture survives dropping both parent texture and Heap
    heap = device.heap(1024 * 1024, storage=StorageMode.SHARED)
    htex = heap.empty_texture((4, 4), "r32Float", pixel_format_view=True)
    patch = np.arange(16, dtype=np.float32).reshape(4, 4)
    htex.upload(patch)
    hview = htex.view("r32Uint")
    del htex, heap
    gc.collect()
    np.testing.assert_array_equal(hview.download(), patch.view(np.uint32))


# ---------------------------------------------------------------------------
# MANAGED synchronization (Phase 1.3)
# ---------------------------------------------------------------------------


def test_managed_synchronize_and_did_modify_range(device):
    src = device.buffer(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), storage=StorageMode.MANAGED)
    out = (src * 3.0)
    assert out.storage == StorageMode.MANAGED

    # Explicit synchronize + read-only independent snapshot via .contents/.numpy()
    out.synchronize()
    before = out.numpy()
    assert not before.flags.writeable
    np.testing.assert_allclose(before, [3.0, 6.0, 9.0, 12.0])
    with pytest.raises(ValueError):
        before[0] = 99.0

    # Mutating the buffer on the GPU must NOT mutate an earlier snapshot
    out.fill(0)
    np.testing.assert_allclose(before, [3.0, 6.0, 9.0, 12.0])
    np.testing.assert_allclose(out.numpy(), [0.0, 0.0, 0.0, 0.0])

    # Buffer.write() across SHARED, MANAGED (auto didModifyRange), and PRIVATE
    for mode in (StorageMode.SHARED, StorageMode.MANAGED, StorageMode.PRIVATE):
        b = device.empty(6, np.float32, storage=mode)
        b.fill(0)
        b.write(np.array([10.0, 20.0, 30.0], dtype=np.float32), offset=8)
        # Run a GPU op on b to verify GPU sees the written MANAGED/PRIVATE bytes
        doubled = b * 2.0
        np.testing.assert_allclose(
            doubled.numpy(), [0.0, 0.0, 20.0, 40.0, 60.0, 0.0]
        )
    with pytest.raises(ValueError):
        out.write(np.zeros(5, dtype=np.float32))
    with pytest.raises(ValueError):
        out.write(np.zeros(1, dtype=np.float32), offset=-4)
    with pytest.raises(TypeError):
        out.write(np.zeros(1, dtype=np.float32), offset=True)

    # did_modify_range full & partial on MANAGED
    out.did_modify_range()
    out.did_modify_range(4, 8)
    out.did_modify_range(16, 0)

    # No-op on SHARED
    shared = device.buffer(np.ones(4, dtype=np.float32))
    shared.synchronize()
    device.synchronize_resource(shared)
    shared.did_modify_range()

    # PRIVATE: synchronize_resource is a no-op, did_modify_range raises ValueError
    priv = device.empty(4, np.float32, storage=StorageMode.PRIVATE)
    priv.synchronize()
    with pytest.raises(ValueError, match="Private"):
        priv.did_modify_range()

    # Bounds & type checks
    with pytest.raises(ValueError):
        out.did_modify_range(offset=12, size_bytes=8)
    with pytest.raises(ValueError):
        out.did_modify_range(offset=-1, size_bytes=4)
    with pytest.raises(TypeError):
        out.did_modify_range(offset=True)
    with pytest.raises(TypeError):
        device.synchronize_resource(device.empty_texture((4, 4), "r32Float"))

    other = mtlpy.Device(cache_path=False)
    with pytest.raises(ValueError, match="different Device"):
        device.synchronize_resource(other.empty(4, np.float32, storage=StorageMode.MANAGED))


def test_async_wait_false_and_gpu_error_propagation(device):
    tex = device.texture(np.ones((8, 8), dtype=np.float32), "r32Float", mipmapped=True)
    dst = device.empty_texture((8, 8), "r32Float")
    buf = device.buffer(np.full((4, 4), 7.0, dtype=np.float32))
    dl = device.empty((4, 4), np.float32)
    managed = device.empty(16, np.uint8, storage=StorageMode.MANAGED)

    tex.upload_from_buffer(buf, origin=(2, 2), size=(4, 4), wait=False)
    tex.generate_mipmaps(wait=False)
    tex.copy_to(dst, src_origin=(2, 2), dst_origin=(1, 1), size=(4, 4), wait=False)
    dst.download_to_buffer(dl, origin=(1, 1), size=(4, 4), wait=False)
    managed.synchronize(wait=False)
    device.synchronize()
    np.testing.assert_allclose(dl.numpy(), 7.0)

    # Prior async GPUError propagates through each new blit entry point
    for label, fn in [
        ("region upload", lambda: tex.upload_from_buffer(buf, origin=(0, 0), size=(4, 4))),
        ("region download", lambda: tex.download_to_buffer(dl, origin=(0, 0), size=(4, 4))),
        ("region copy", lambda: tex.copy_to(dst, src_origin=(0, 0), dst_origin=(0, 0), size=(4, 4))),
        ("generate_mipmaps", lambda: tex.generate_mipmaps()),
        ("synchronize_resource", lambda: managed.synchronize()),
    ]:
        device._dev._inject_error_for_testing(f"err:{label}")
        with pytest.raises(GPUError, match=f"err:{label}"):
            fn()


# ---------------------------------------------------------------------------
# Metal API Validation Layer (MTL_DEBUG_LAYER=1)
# ---------------------------------------------------------------------------


def test_metal_debug_layer_blits_and_formats():
    script = r"""
import numpy as np
import mtlpy
from mtlpy import StorageMode
from mtlpy.utils import _PIXEL_FORMATS

dev = mtlpy.Device(cache_path=False)

# 1. fill_buffer + copy_buffer + Buffer.write across storage modes (incl. 0-byte & unaligned)
for mode in (StorageMode.SHARED, StorageMode.PRIVATE, StorageMode.MANAGED):
    b = dev.empty(64, np.uint8, storage=mode)
    b.fill(0x5A)
    b.fill(0x00, offset=16, size_bytes=16)
    b.fill(0x33, offset=1, size_bytes=3)
    b.fill(0xFF, offset=64, size_bytes=0)
    b.write(np.array([1, 2, 3, 4], dtype=np.uint8), offset=4)
    b.synchronize()
    if mode != StorageMode.PRIVATE:
        b.did_modify_range(0, 64)
    dst = dev.empty(64, np.uint8, storage=mode)
    dev.copy_buffer(b, dst, src_offset=0, dst_offset=0, size_bytes=0)
    dev.copy_buffer(b, dst, src_offset=8, dst_offset=8, size_bytes=32)

# 2. All 41 pixel formats created + uploaded + downloaded
for fmt in sorted(_PIXEL_FORMATS.keys()):
    info = mtlpy.utils.pixel_format_info(fmt)
    shape = (4, 4, info.channels) if info.channels > 1 else (4, 4)
    arr = np.ones(shape, dtype=info.dtype)
    t = dev.texture(arr, fmt)
    out = t.download()
    assert np.array_equal(out, arr), f"mismatch on {fmt}"

# 3. 1D/2D/3D + Heap mipmaps + generate_mipmaps + partial blits + Texture.view
tex = dev.texture(np.ones((8, 8), dtype=np.float32), "r32Float", mipmapped=True, pixel_format_view=True)
tex.generate_mipmaps()
v_fmt = tex.view("r32Uint")
v_mip = tex.view(levels=1)
assert v_fmt.download().shape == (8, 8)
assert v_mip.download().shape == (4, 4)

# Linear <-> sRGB view without pixel_format_view=True
t_lin = dev.texture(np.full((4, 4, 4), 188, dtype=np.uint8), "rgba8Unorm")
assert t_lin.view("rgba8Unorm_srgb").download().shape == (4, 4, 4)

# 1D & 3D & Heap
t1 = dev.texture(np.arange(16, dtype=np.float32), "r32Float", pixel_format_view=True)
assert t1.view("r32Uint").download().shape == (16,)
t3 = dev.texture(np.ones((4, 4, 4), dtype=np.float32), "r32Float", mipmapped=True, pixel_format_view=True)
t3.generate_mipmaps()
assert t3.view("r32Uint", levels=1).download().shape == (2, 2, 2)
heap = dev.heap(512 * 1024, storage=StorageMode.SHARED)
ht = heap.empty_texture((8, 8), "rgba8Unorm", mipmapped=True)
ht.upload(np.full((8, 8, 4), 42, dtype=np.uint8))
ht.generate_mipmaps()
assert ht.view(levels=1).download().shape == (4, 4, 4)

buf = dev.buffer(np.full((4, 4), 2.0, dtype=np.float32))
tex.upload_from_buffer(buf, origin=(2, 2), size=(4, 4))
dl = dev.empty((4, 4), np.float32)
tex.download_to_buffer(dl, origin=(2, 2), size=(4, 4))
assert np.allclose(dl.numpy(), 2.0)

dst = dev.empty_texture((8, 8), "r32Float", private=True)
tex.copy_to(dst, src_origin=(2, 2), dst_origin=(1, 1), size=(4, 4))
assert np.allclose(dst.download()[1:5, 1:5], 2.0)
print("MTL_DEBUG_LAYER_OK")
"""
    env = os.environ.copy()
    env["MTL_DEBUG_LAYER"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "MTL_DEBUG_LAYER_OK" in proc.stdout
