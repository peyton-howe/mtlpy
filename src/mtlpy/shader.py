def _binary(name: str, op: str, t: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void {name}(
    device const {t} *a [[buffer(0)]],
    device const {t} *b [[buffer(1)]],
    device       {t} *c [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    c[id] = a[id] {op} b[id];
}}
"""


def _unary(name: str, fn: str, t: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void {name}(
    device const {t} *a [[buffer(0)]],
    device       {t} *b [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{{
    b[id] = {fn}(a[id]);
}}
"""


def _scalar(name: str, op: str, t: str, reflected: bool = False) -> str:
    lhs, rhs = ("scalar", "a[id]") if reflected else ("a[id]", "scalar")
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void {name}(
    device const {t} *a [[buffer(0)]],
    constant     {t} &scalar [[buffer(1)]],
    device       {t} *c [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    c[id] = {lhs} {op} {rhs};
}}
"""


def _compare(name: str, op: str, t: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void {name}(
    device const {t}  *a [[buffer(0)]],
    device const {t}  *b [[buffer(1)]],
    device       bool *c [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    c[id] = a[id] {op} b[id];
}}
"""


def _compare_scalar(name: str, op: str, t: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void {name}(
    device const {t}  *a [[buffer(0)]],
    constant     {t}  &scalar [[buffer(1)]],
    device       bool *c [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    c[id] = a[id] {op} scalar;
}}
"""


def _reduce_pair(name: str, combine: str, t: str) -> str:
    """One pass of a multi-pass tree reduction: thread `id` combines input
    elements 2*id and 2*id+1 into output[id]. For an odd leftover element
    (no pair available), it passes the lone element through unchanged --
    this works for any associative op (sum/max/min) without needing a
    per-dtype identity value (0 for sum, -inf for max, etc.)."""
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void {name}(
    device const {t}  *in  [[buffer(0)]],
    device       {t}  *out [[buffer(1)]],
    constant     uint &n   [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    uint i = id * 2;
    if (i + 1 < n) {{
        out[id] = {combine};
    }} else {{
        out[id] = in[i];
    }}
}}
"""


def _negate(t: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void negate(
    device const {t} *a [[buffer(0)]],
    device       {t} *b [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{{
    b[id] = -a[id];
}}
"""


def _cast(src_t: str, dst_t: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void cast(
    device const {src_t} *a [[buffer(0)]],
    device       {dst_t} *b [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{{
    b[id] = {dst_t}(a[id]);
}}
"""


def add_kernel(t: str) -> str:  return _binary("add",  "+",    t)
def sub_kernel(t: str) -> str:  return _binary("sub",  "-",    t)
def mul_kernel(t: str) -> str:  return _binary("mul",  "*",    t)
def div_kernel(t: str) -> str:  return _binary("div",  "/",    t)
def sqrt_kernel(t: str) -> str: return _unary("sqrt_op", "sqrt", t)
def cos_kernel(t: str) -> str:  return _unary("cos_op",  "cos",  t)
def sin_kernel(t: str) -> str:  return _unary("sin_op",  "sin",  t)
def tan_kernel(t: str) -> str:  return _unary("tan_op",  "tan",  t)
def exp_kernel(t: str) -> str:  return _unary("exp_op",  "exp",  t)
def log_kernel(t: str) -> str:  return _unary("log_op",  "log",  t)
def cast_kernel(src: str, dst: str) -> str: return _cast(src, dst)

def add_scalar_kernel(t: str) -> str:  return _scalar("add_scalar",  "+", t)
def sub_scalar_kernel(t: str) -> str:  return _scalar("sub_scalar",  "-", t)
def rsub_scalar_kernel(t: str) -> str: return _scalar("rsub_scalar", "-", t, reflected=True)
def mul_scalar_kernel(t: str) -> str:  return _scalar("mul_scalar",  "*", t)
def div_scalar_kernel(t: str) -> str:  return _scalar("div_scalar",  "/", t)
def rdiv_scalar_kernel(t: str) -> str: return _scalar("rdiv_scalar", "/", t, reflected=True)
def negate_kernel(t: str) -> str:      return _negate(t)

def eq_kernel(t: str) -> str: return _compare("eq", "==", t)
def ne_kernel(t: str) -> str: return _compare("ne", "!=", t)
def lt_kernel(t: str) -> str: return _compare("lt", "<",  t)
def le_kernel(t: str) -> str: return _compare("le", "<=", t)
def gt_kernel(t: str) -> str: return _compare("gt", ">",  t)
def ge_kernel(t: str) -> str: return _compare("ge", ">=", t)

def eq_scalar_kernel(t: str) -> str: return _compare_scalar("eq_scalar", "==", t)
def ne_scalar_kernel(t: str) -> str: return _compare_scalar("ne_scalar", "!=", t)
def lt_scalar_kernel(t: str) -> str: return _compare_scalar("lt_scalar", "<",  t)
def le_scalar_kernel(t: str) -> str: return _compare_scalar("le_scalar", "<=", t)
def gt_scalar_kernel(t: str) -> str: return _compare_scalar("gt_scalar", ">",  t)
def ge_scalar_kernel(t: str) -> str: return _compare_scalar("ge_scalar", ">=", t)

def reduce_sum_kernel(t: str) -> str: return _reduce_pair("reduce_sum", "in[i] + in[i + 1]",         t)
def reduce_max_kernel(t: str) -> str: return _reduce_pair("reduce_max", "max(in[i], in[i + 1])", t)
def reduce_min_kernel(t: str) -> str: return _reduce_pair("reduce_min", "min(in[i], in[i + 1])", t)


def texture_to_buffer_kernel(dims: int, read_t: str, store_t: str, channels: int,
                              normalized: bool = False) -> str:
    """GPU-side texture readback: copies a texture's pixels into a tightly
    packed linear buffer via a compute dispatch (see
    Device.buffer_from_texture()), instead of the CPU-side getBytes() copy
    Texture.download()/.numpy() use. Keeps the texture's own internal layout
    exactly as Metal chose it (may be tiled/swizzled for texture-cache
    locality) -- unlike forcing a texture into a buffer-backed linear
    layout, this doesn't cost the GPU-side access pattern anything.

    read_t is the pixel format's MSL texture-read scalar type (msl_scalar_type
    in utils.pixel_format_info, e.g. "uint" for an 8-bit Uint format -- MSL
    always widens integer/half texture reads to a full register-width type
    in the shader). store_t is the narrower type matching the format's
    actual per-texel storage width (utils.msl_storage_type, e.g. "uchar"),
    so the output buffer is packed at the storage width, not the read width.

    normalized=True is for Unorm/Snorm pixel formats (utils.pixel_format_info's
    `normalized` flag): MSL decodes those as float in [0, 1] or [-1, 1], so
    reconstructing the stored integer scales by the store type's max value
    (255.0 for uchar, 65535.0 for ushort, 127.0 for char, 32767.0 for short)."""
    tex_t   = texture_type(dims, read_t, "read")
    read_v  = read_t  if channels == 1 else f"{read_t}{channels}"
    store_v = store_t if channels == 1 else f"{store_t}{channels}"
    coord = {1: "id.x", 2: "id.xy", 3: "id.xyz"}[dims]
    index = {
        1: "id.x",
        2: "id.y * tex.get_width() + id.x",
        3: "(id.z * tex.get_height() + id.y) * tex.get_width() + id.x",
    }[dims]
    read_expr = {
        1: "tex.read(coord).r",
        2: "tex.read(coord).rg",
        4: "tex.read(coord)",
    }[channels]
    if normalized:
        scale_map = {
            "uchar":  ("255.0",   "0.0",      "255.0"),
            "ushort": ("65535.0", "0.0",      "65535.0"),
            "char":   ("127.0",   "-128.0",   "127.0"),
            "short":  ("32767.0", "-32768.0", "32767.0"),
        }
        scale, lo, hi = scale_map[store_t]
        convert = f"{store_v}(clamp(round(v * {scale}), {lo}, {hi}))"
    else:
        convert = f"{store_v}(v)"
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void texture_to_buffer(
    {tex_t} tex [[texture(0)]],
    device {store_v} *out [[buffer(0)]],
    uint3 id [[thread_position_in_grid]])
{{
    auto coord = {coord};
    {read_v} v = {read_expr};
    out[{index}] = {convert};
}}
"""


def texture_type(dims: int, scalar_t: str, access: str = "read_write") -> str:
    """MSL texture type string for a custom kernel argument, e.g.
    texture_type(2, "float", "sample") -> 'texture2d<float, access::sample>'.
    scalar_t should be the pixel format's msl_scalar_type (see
    utils.pixel_format_info); access is one of "read", "write",
    "read_write", or "sample" (sampling requires a matching [[sampler(n)]]
    argument bound via a Sampler passed to Pipeline.run(samplers=[...]))."""
    try:
        name = {1: "texture1d", 2: "texture2d", 3: "texture3d"}[dims]
    except KeyError:
        raise ValueError(f"dims must be 1, 2, or 3, got {dims}")
    return f"{name}<{scalar_t}, access::{access}>"
