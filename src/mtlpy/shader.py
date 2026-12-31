# complex64 in kernels. A struct rather than float2, whose own * and / are
# componentwise; the implicit constructor lets real operands mix in.
_COMPLEX = """
struct cfloat {
    float2 v;
    cfloat() = default;
    cfloat(float2 v) : v(v) {}
    cfloat(float re) : v(re, 0.0f) {}
};
inline cfloat operator-(cfloat a) { return cfloat(-a.v); }
inline cfloat operator+(cfloat a, cfloat b) { return cfloat(a.v + b.v); }
inline cfloat operator-(cfloat a, cfloat b) { return cfloat(a.v - b.v); }
inline cfloat operator*(cfloat a, cfloat b) {
    return cfloat(float2(a.v.x * b.v.x - a.v.y * b.v.y, a.v.x * b.v.y + a.v.y * b.v.x));
}
// Smith's method: |b|^2 would overflow or underflow float for moderate b.
inline cfloat operator/(cfloat a, cfloat b) {
    if (abs(b.v.x) >= abs(b.v.y)) {
        const float r = b.v.y / b.v.x, d = b.v.x + b.v.y * r;
        return cfloat(float2(a.v.x + a.v.y * r, a.v.y - a.v.x * r) / d);
    }
    const float r = b.v.x / b.v.y, d = b.v.x * r + b.v.y;
    return cfloat(float2(a.v.x * r + a.v.y, a.v.y * r - a.v.x) / d);
}
inline bool operator==(cfloat a, cfloat b) { return all(a.v == b.v); }
inline bool operator!=(cfloat a, cfloat b) { return any(a.v != b.v); }
"""


def _complex_helper(*types: str) -> str:
    return _COMPLEX if "cfloat" in types else ""


def _binary(name: str, op: str, t: str, tb: str | None = None,
            tc: str | None = None) -> str:
    tb, tc = tb or t, tc or t
    return f"""
#include <metal_stdlib>
using namespace metal;
{_complex_helper(t, tb)}kernel void {name}(
    device const {t} *a [[buffer(0)]],
    device const {tb} *b [[buffer(1)]],
    device       {tc} *c [[buffer(2)]],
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


def _scalar(name: str, op: str, t: str, tb: str | None = None,
            tc: str | None = None, *, reflected: bool = False) -> str:
    tb, tc = tb or t, tc or t
    lhs, rhs = ("scalar", "a[id]") if reflected else ("a[id]", "scalar")
    return f"""
#include <metal_stdlib>
using namespace metal;
{_complex_helper(t, tb)}kernel void {name}(
    device const {t} *a [[buffer(0)]],
    constant     {tb} &scalar [[buffer(1)]],
    device       {tc} *c [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    c[id] = {lhs} {op} {rhs};
}}
"""


def _compare(name: str, op: str, t: str, tb: str | None = None) -> str:
    tb = tb or t
    return f"""
#include <metal_stdlib>
using namespace metal;
{_complex_helper(t, tb)}kernel void {name}(
    device const {t}  *a [[buffer(0)]],
    device const {tb}  *b [[buffer(1)]],
    device       bool *c [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    c[id] = a[id] {op} b[id];
}}
"""


def _compare_scalar(name: str, op: str, t: str, tb: str | None = None) -> str:
    tb = tb or t
    return f"""
#include <metal_stdlib>
using namespace metal;
{_complex_helper(t, tb)}kernel void {name}(
    device const {t}  *a [[buffer(0)]],
    constant     {tb}  &scalar [[buffer(1)]],
    device       bool *c [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    c[id] = a[id] {op} scalar;
}}
"""


def _map(name: str, body: str, t: str, out_t: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;
{_complex_helper(t)}kernel void {name}(
    device const {t} *a [[buffer(0)]],
    device       {out_t} *b [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{{
    {body}
}}
"""


def _negate(t: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;
{_complex_helper(t)}kernel void negate(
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
{_complex_helper(src_t, dst_t)}kernel void cast(
    device const {src_t} *a [[buffer(0)]],
    device       {dst_t} *b [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{{
    b[id] = {dst_t}(a[id]);
}}
"""


def _binary_broadcast(name: str, op: str, t: str, tb: str | None = None,
                      tc: str | None = None) -> str:
    tb, tc = tb or t, tc or t
    return f"""
#include <metal_stdlib>
using namespace metal;
{_complex_helper(t, tb)}kernel void {name}(
    device const {t}    *a    [[buffer(0)]],
    device const {tb}    *b    [[buffer(1)]],
    device       {tc}    *c    [[buffer(2)]],
    device const ulong  *meta [[buffer(3)]],
    uint id [[thread_position_in_grid]])
{{
    ulong ndim = meta[0];
    ulong rem  = ulong(id);
    ulong ia   = 0;
    ulong ib   = 0;
    for (ulong k = ndim; k > 0; --k) {{
        ulong d     = k - 1;
        ulong dim   = meta[1 + d];
        ulong coord = rem % dim;
        rem /= dim;
        ia += coord * meta[1 + ndim + d];
        ib += coord * meta[1 + 2 * ndim + d];
    }}
    c[id] = a[ia] {op} b[ib];
}}
"""


def _compare_broadcast(name: str, op: str, t: str, tb: str | None = None) -> str:
    tb = tb or t
    return f"""
#include <metal_stdlib>
using namespace metal;
{_complex_helper(t, tb)}kernel void {name}(
    device const {t}    *a    [[buffer(0)]],
    device const {tb}    *b    [[buffer(1)]],
    device       bool   *c    [[buffer(2)]],
    device const ulong  *meta [[buffer(3)]],
    uint id [[thread_position_in_grid]])
{{
    ulong ndim = meta[0];
    ulong rem  = ulong(id);
    ulong ia   = 0;
    ulong ib   = 0;
    for (ulong k = ndim; k > 0; --k) {{
        ulong d     = k - 1;
        ulong dim   = meta[1 + d];
        ulong coord = rem % dim;
        rem /= dim;
        ia += coord * meta[1 + ndim + d];
        ib += coord * meta[1 + 2 * ndim + d];
    }}
    c[id] = a[ia] {op} b[ib];
}}
"""


def _nan_helper(t: str) -> str:
    """Bit-pattern NaN test immune to Metal's default fast-math optimizations."""
    if t == "float":
        return "inline bool _is_nan(float v) { return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u; }\n"
    if t == "half":
        return "inline bool _is_nan(half v) { return (as_type<ushort>(v) & 0x7FFFu) > 0x7C00u; }\n"
    return ""


def _clip_scalar_expr(t: str, has_min: bool, has_max: bool) -> str:
    is_fp = t in ("float", "half")
    lines = []
    if has_min:
        if is_fp:
            lines.append("if (_is_nan(lo) || (!_is_nan(v) && v < lo)) v = lo;")
        else:
            lines.append("if (v < lo) v = lo;")
    if has_max:
        if is_fp:
            lines.append("if (_is_nan(hi) || (!_is_nan(v) && v > hi)) v = hi;")
        else:
            lines.append("if (v > hi) v = hi;")
    return "\n    ".join(lines)


def clip_scalar_kernel(t: str, has_min: bool, has_max: bool) -> str:
    body = _clip_scalar_expr(t, has_min, has_max)
    helper = _nan_helper(t)
    return f"""
#include <metal_stdlib>
using namespace metal;
{helper}kernel void clip_scalar(
    device const {t} *x      [[buffer(0)]],
    constant     {t} *bounds [[buffer(1)]],
    device       {t} *out    [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    {t} v  = x[id];
    {t} lo = bounds[0];
    {t} hi = bounds[1];
    {body}
    out[id] = v;
}}
"""


def clip_broadcast_kernel(t: str, has_min: bool, has_max: bool) -> str:
    body = _clip_scalar_expr(t, has_min, has_max)
    helper = _nan_helper(t)
    return f"""
#include <metal_stdlib>
using namespace metal;
{helper}kernel void clip_broadcast(
    device const {t}    *x    [[buffer(0)]],
    device const {t}    *lo_b [[buffer(1)]],
    device const {t}    *hi_b [[buffer(2)]],
    device       {t}    *out  [[buffer(3)]],
    device const ulong  *meta [[buffer(4)]],
    uint id [[thread_position_in_grid]])
{{
    ulong ndim = meta[0];
    ulong rem  = ulong(id);
    ulong ix   = 0;
    ulong ilo  = 0;
    ulong ihi  = 0;
    for (ulong k = ndim; k > 0; --k) {{
        ulong d     = k - 1;
        ulong dim   = meta[1 + d];
        ulong coord = rem % dim;
        rem /= dim;
        ix  += coord * meta[1 + ndim + d];
        ilo += coord * meta[1 + 2 * ndim + d];
        ihi += coord * meta[1 + 3 * ndim + d];
    }}
    {t} v  = x[ix];
    {t} lo = lo_b[ilo];
    {t} hi = hi_b[ihi];
    {body}
    out[id] = v;
}}
"""


def where_flat_kernel(t: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void where_flat(
    device const bool *cond [[buffer(0)]],
    device const {t}  *x    [[buffer(1)]],
    device const {t}  *y    [[buffer(2)]],
    device       {t}  *out  [[buffer(3)]],
    uint id [[thread_position_in_grid]])
{{
    out[id] = cond[id] ? x[id] : y[id];
}}
"""


def where_broadcast_kernel(t: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void where_broadcast(
    device const bool   *cond [[buffer(0)]],
    device const {t}    *x    [[buffer(1)]],
    device const {t}    *y    [[buffer(2)]],
    device       {t}    *out  [[buffer(3)]],
    device const ulong  *meta [[buffer(4)]],
    uint id [[thread_position_in_grid]])
{{
    ulong ndim = meta[0];
    ulong rem  = ulong(id);
    ulong ic   = 0;
    ulong ix   = 0;
    ulong iy   = 0;
    for (ulong k = ndim; k > 0; --k) {{
        ulong d     = k - 1;
        ulong dim   = meta[1 + d];
        ulong coord = rem % dim;
        rem /= dim;
        ic += coord * meta[1 + ndim + d];
        ix += coord * meta[1 + 2 * ndim + d];
        iy += coord * meta[1 + 3 * ndim + d];
    }}
    out[id] = cond[ic] ? x[ix] : y[iy];
}}
"""


def _reduce_combine_exprs(op: str, acc_t: str) -> tuple[str, str, str]:
    """Returns (helper_code, loop_combine, smem_combine) for a reduction op.
    Propagates NaN for float/half max/min via bit-pattern checks (matching NumPy
    and argmax/argmin, immune to Metal fast-math)."""
    is_fp = acc_t in ("float", "half")
    helper = _nan_helper(acc_t) if (is_fp and op in ("max", "min")) else ""
    if op == "sum":
        return "", "acc = acc + val;", "smem[lid] = smem[lid] + smem[lid + s];"
    if op == "max":
        if acc_t == "bool":
            return "", "acc = acc || val;", "smem[lid] = smem[lid] || smem[lid + s];"
        if is_fp:
            return (
                helper,
                "acc = _is_nan(acc) ? acc : (_is_nan(val) ? val : max(acc, val));",
                "smem[lid] = _is_nan(smem[lid]) ? smem[lid] : (_is_nan(smem[lid + s]) ? smem[lid + s] : max(smem[lid], smem[lid + s]));",
            )
        return "", "acc = max(acc, val);", "smem[lid] = max(smem[lid], smem[lid + s]);"
    if op == "min":
        if acc_t == "bool":
            return "", "acc = acc && val;", "smem[lid] = smem[lid] && smem[lid + s];"
        if is_fp:
            return (
                helper,
                "acc = _is_nan(acc) ? acc : (_is_nan(val) ? val : min(acc, val));",
                "smem[lid] = _is_nan(smem[lid]) ? smem[lid] : (_is_nan(smem[lid + s]) ? smem[lid + s] : min(smem[lid], smem[lid + s]));",
            )
        return "", "acc = min(acc, val);", "smem[lid] = min(smem[lid], smem[lid + s]);"
    raise ValueError(f"Unknown reduce op: {op}")


def reduce_axis_tg_kernel(op: str, in_t: str, acc_t: str, out_t: str,
                          tg_size: int = 256, divide_by_len: bool = False) -> str:
    """Threadgroup-parallel reduction along one axis: one threadgroup of
    `tg_size` threads per output element (dispatched with 2D grid
    (tg_size, n_out, 1), threadgroup (tg_size, 1, 1)). Avoids per-dtype
    identity constants by tracking active lane count."""
    helper, combine, smem_combine = _reduce_combine_exprs(op, acc_t)
    load_expr = f"{acc_t}(in[base + k * inner])" if acc_t != in_t else "in[base + k * inner]"
    if divide_by_len:
        final_expr = f"{out_t}(float(smem[0]) / float(divisor))"
    elif out_t != acc_t:
        final_expr = f"{out_t}(smem[0])"
    else:
        final_expr = "smem[0]"

    return f"""
#include <metal_stdlib>
using namespace metal;
{helper}kernel void reduce_axis_tg(
    device const {in_t}  *in     [[buffer(0)]],
    device       {out_t} *out    [[buffer(1)]],
    device const ulong   *params [[buffer(2)]],
    uint2 gid   [[thread_position_in_grid]],
    uint2 lid_v [[thread_position_in_threadgroup]])
{{
    uint  lid      = lid_v.x;
    ulong axis_len = params[0];
    ulong inner    = params[1];
    ulong divisor  = params[2];
    (void)divisor;
    ulong out_idx  = ulong(gid.y);
    ulong o        = out_idx / inner;
    ulong i        = out_idx % inner;
    ulong base     = o * axis_len * inner + i;

    threadgroup {acc_t} smem[{tg_size}];
    ulong active = axis_len < {tg_size}ul ? axis_len : {tg_size}ul;

    if (ulong(lid) < active) {{
        ulong k = ulong(lid);
        {acc_t} acc = {load_expr};
        for (k += {tg_size}ul; k < axis_len; k += {tg_size}ul) {{
            {acc_t} val = {load_expr};
            {combine}
        }}
        smem[lid] = acc;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = {tg_size // 2}u; s > 0u; s >>= 1u) {{
        if (lid < s && ulong(lid + s) < active) {{
            {smem_combine}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lid == 0u) {{
        out[out_idx] = {final_expr};
    }}
}}
"""


def reduce_axis_serial_kernel(op: str, in_t: str, acc_t: str, out_t: str,
                              divide_by_len: bool = False) -> str:
    """One thread per output element for short-axis reductions (coalesced
    across `inner` when inner > 1)."""
    helper, combine, _ = _reduce_combine_exprs(op, acc_t)
    load_expr = f"{acc_t}(in[base + k * inner])" if acc_t != in_t else "in[base + k * inner]"
    if divide_by_len:
        final_expr = f"{out_t}(float(acc) / float(divisor))"
    elif out_t != acc_t:
        final_expr = f"{out_t}(acc)"
    else:
        final_expr = "acc"

    return f"""
#include <metal_stdlib>
using namespace metal;
{helper}kernel void reduce_axis_serial(
    device const {in_t}  *in     [[buffer(0)]],
    device       {out_t} *out    [[buffer(1)]],
    device const ulong   *params [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    ulong axis_len = params[0];
    ulong inner    = params[1];
    ulong divisor  = params[2];
    (void)divisor;
    ulong out_idx  = ulong(id);
    ulong o        = out_idx / inner;
    ulong i        = out_idx % inner;
    ulong base     = o * axis_len * inner + i;

    ulong k = 0ul;
    {acc_t} acc = {load_expr};
    for (k = 1ul; k < axis_len; ++k) {{
        {acc_t} val = {load_expr};
        {combine}
    }}
    out[out_idx] = {final_expr};
}}
"""


def _arg_better_cond(op: str, cmp_t: str, v: str, idx: str, bv: str, bidx: str) -> str:
    rel = ">" if op == "argmax" else "<"
    if cmp_t in ("float", "half"):
        # Match NumPy: NaN wins over non-NaN; earliest index breaks ties.
        # Uses bit-pattern _is_nan so Metal fast-math cannot fold it away.
        return (
            f"(_is_nan({v}) ? (!_is_nan({bv}) || {idx} < {bidx}) : "
            f"(!_is_nan({bv}) && (({v} {rel} {bv}) || ({v} == {bv} && {idx} < {bidx}))))"
        )
    return f"(({v} {rel} {bv}) || ({v} == {bv} && {idx} < {bidx}))"


def argreduce_axis_tg_kernel(op: str, in_t: str, tg_size: int = 256) -> str:
    """Threadgroup-parallel argmax/argmin along one axis with deterministic
    earliest-index tie breaking. Output is int64 (long)."""
    cmp_t = "uint" if in_t == "bool" else in_t
    helper = _nan_helper(cmp_t)
    load_v = f"{cmp_t}(in[base + k * inner])" if cmp_t != in_t else "in[base + k * inner]"
    better_loop = _arg_better_cond(op, cmp_t, "val", "k", "best_v", "best_i")
    better_smem = _arg_better_cond(
        op, cmp_t, "s_val[lid + s]", "s_idx[lid + s]", "s_val[lid]", "s_idx[lid]"
    )
    return f"""
#include <metal_stdlib>
using namespace metal;
{helper}kernel void argreduce_axis_tg(
    device const {in_t} *in     [[buffer(0)]],
    device       long   *out    [[buffer(1)]],
    device const ulong  *params [[buffer(2)]],
    uint2 gid   [[thread_position_in_grid]],
    uint2 lid_v [[thread_position_in_threadgroup]])
{{
    uint  lid      = lid_v.x;
    ulong axis_len = params[0];
    ulong inner    = params[1];
    ulong out_idx  = ulong(gid.y);
    ulong o        = out_idx / inner;
    ulong i        = out_idx % inner;
    ulong base     = o * axis_len * inner + i;

    threadgroup {cmp_t} s_val[{tg_size}];
    threadgroup ulong   s_idx[{tg_size}];
    ulong active = axis_len < {tg_size}ul ? axis_len : {tg_size}ul;

    if (ulong(lid) < active) {{
        ulong k = ulong(lid);
        {cmp_t} best_v = {load_v};
        ulong   best_i = k;
        for (k += {tg_size}ul; k < axis_len; k += {tg_size}ul) {{
            {cmp_t} val = {load_v};
            if ({better_loop}) {{
                best_v = val;
                best_i = k;
            }}
        }}
        s_val[lid] = best_v;
        s_idx[lid] = best_i;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = {tg_size // 2}u; s > 0u; s >>= 1u) {{
        if (lid < s && ulong(lid + s) < active) {{
            if ({better_smem}) {{
                s_val[lid] = s_val[lid + s];
                s_idx[lid] = s_idx[lid + s];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lid == 0u) {{
        out[out_idx] = long(s_idx[0]);
    }}
}}
"""


def argreduce_axis_serial_kernel(op: str, in_t: str) -> str:
    """One thread per output element for short-axis argmax/argmin."""
    cmp_t = "uint" if in_t == "bool" else in_t
    helper = _nan_helper(cmp_t)
    load_v = f"{cmp_t}(in[base + k * inner])" if cmp_t != in_t else "in[base + k * inner]"
    better = _arg_better_cond(op, cmp_t, "val", "k", "best_v", "best_i")
    return f"""
#include <metal_stdlib>
using namespace metal;
{helper}kernel void argreduce_axis_serial(
    device const {in_t} *in     [[buffer(0)]],
    device       long   *out    [[buffer(1)]],
    device const ulong  *params [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{{
    ulong axis_len = params[0];
    ulong inner    = params[1];
    ulong out_idx  = ulong(id);
    ulong o        = out_idx / inner;
    ulong i        = out_idx % inner;
    ulong base     = o * axis_len * inner + i;

    ulong k = 0ul;
    {cmp_t} best_v = {load_v};
    ulong   best_i = 0ul;
    for (k = 1ul; k < axis_len; ++k) {{
        {cmp_t} val = {load_v};
        if ({better}) {{
            best_v = val;
            best_i = k;
        }}
    }}
    out[out_idx] = long(best_i);
}}
"""


def reduce_full_stage1_kernel(op: str, in_t: str, acc_t: str, tg_size: int = 256) -> str:
    """Stage 1 of a 2-stage full-buffer threadgroup reduction: each threadgroup
    reduces a grid-strided slice into partial[tg_id]."""
    helper, combine, smem_combine = _reduce_combine_exprs(op, acc_t)
    load_expr = f"{acc_t}(in[idx])" if acc_t != in_t else "in[idx]"
    return f"""
#include <metal_stdlib>
using namespace metal;
{helper}kernel void reduce_full_stage1(
    device const {in_t}  *in     [[buffer(0)]],
    device       {acc_t} *out    [[buffer(1)]],
    device const ulong   *params [[buffer(2)]],
    uint gid   [[thread_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{{
    ulong n      = params[0];
    ulong stride = params[1];
    threadgroup {acc_t} smem[{tg_size}];

    ulong idx = ulong(gid);
    bool has_val = idx < n;
    if (has_val) {{
        {acc_t} acc = {load_expr};
        for (idx += stride; idx < n; idx += stride) {{
            {acc_t} val = {load_expr};
            {combine}
        }}
        smem[lid] = acc;
    }}
    ulong block_base = ulong(tg_id) * {tg_size}ul;
    ulong active = (block_base < n) ? min(n - block_base, {tg_size}ul) : 0ul;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = {tg_size // 2}u; s > 0u; s >>= 1u) {{
        if (lid < s && ulong(lid + s) < active) {{
            {smem_combine}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lid == 0u && active > 0ul) {{
        out[tg_id] = smem[0];
    }}
}}
"""


def argreduce_full_stage1_kernel(op: str, in_t: str, tg_size: int = 256) -> str:
    """Stage 1 of 2-stage full-buffer argmax/argmin: writes partial best values
    and indices per threadgroup."""
    cmp_t = "uint" if in_t == "bool" else in_t
    helper = _nan_helper(cmp_t)
    load_v = f"{cmp_t}(in[idx])" if cmp_t != in_t else "in[idx]"
    better_loop = _arg_better_cond(op, cmp_t, "val", "idx", "best_v", "best_i")
    better_smem = _arg_better_cond(
        op, cmp_t, "s_val[lid + s]", "s_idx[lid + s]", "s_val[lid]", "s_idx[lid]"
    )
    return f"""
#include <metal_stdlib>
using namespace metal;
{helper}kernel void argreduce_full_stage1(
    device const {in_t}  *in      [[buffer(0)]],
    device       {cmp_t} *out_val [[buffer(1)]],
    device       long    *out_idx [[buffer(2)]],
    device const ulong   *params  [[buffer(3)]],
    uint gid   [[thread_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{{
    ulong n      = params[0];
    ulong stride = params[1];
    threadgroup {cmp_t} s_val[{tg_size}];
    threadgroup ulong   s_idx[{tg_size}];

    ulong idx = ulong(gid);
    if (idx < n) {{
        {cmp_t} best_v = {load_v};
        ulong   best_i = idx;
        for (idx += stride; idx < n; idx += stride) {{
            {cmp_t} val = {load_v};
            if ({better_loop}) {{
                best_v = val;
                best_i = idx;
            }}
        }}
        s_val[lid] = best_v;
        s_idx[lid] = best_i;
    }}
    ulong block_base = ulong(tg_id) * {tg_size}ul;
    ulong active = (block_base < n) ? min(n - block_base, {tg_size}ul) : 0ul;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = {tg_size // 2}u; s > 0u; s >>= 1u) {{
        if (lid < s && ulong(lid + s) < active) {{
            if ({better_smem}) {{
                s_val[lid] = s_val[lid + s];
                s_idx[lid] = s_idx[lid + s];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lid == 0u && active > 0ul) {{
        out_val[tg_id] = s_val[0];
        out_idx[tg_id] = long(s_idx[0]);
    }}
}}
"""


def argreduce_full_stage2_kernel(op: str, cmp_t: str, tg_size: int = 256) -> str:
    """Stage 2 of 2-stage full-buffer argmax/argmin: reduces partial
    (val, idx) arrays into a single int64 index."""
    helper = _nan_helper(cmp_t)
    better_loop = _arg_better_cond(op, cmp_t, "val", "idx", "best_v", "best_i")
    better_smem = _arg_better_cond(
        op, cmp_t, "s_val[lid + s]", "s_idx[lid + s]", "s_val[lid]", "s_idx[lid]"
    )
    return f"""
#include <metal_stdlib>
using namespace metal;
{helper}kernel void argreduce_full_stage2(
    device const {cmp_t} *in_val [[buffer(0)]],
    device const long    *in_idx [[buffer(1)]],
    device       long    *out    [[buffer(2)]],
    device const ulong   *params [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]])
{{
    ulong n = params[0];
    threadgroup {cmp_t} s_val[{tg_size}];
    threadgroup ulong   s_idx[{tg_size}];
    ulong active = n < {tg_size}ul ? n : {tg_size}ul;

    if (ulong(lid) < active) {{
        ulong k = ulong(lid);
        {cmp_t} best_v = in_val[k];
        ulong   best_i = ulong(in_idx[k]);
        for (k += {tg_size}ul; k < n; k += {tg_size}ul) {{
            {cmp_t} val = in_val[k];
            ulong   idx = ulong(in_idx[k]);
            if ({better_loop}) {{
                best_v = val;
                best_i = idx;
            }}
        }}
        s_val[lid] = best_v;
        s_idx[lid] = best_i;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = {tg_size // 2}u; s > 0u; s >>= 1u) {{
        if (lid < s && ulong(lid + s) < active) {{
            if ({better_smem}) {{
                s_val[lid] = s_val[lid + s];
                s_idx[lid] = s_idx[lid + s];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lid == 0u) {{
        out[0] = long(s_idx[0]);
    }}
}}
"""


def add_kernel(*t: str) -> str:  return _binary("add",  "+", *t)
def sub_kernel(*t: str) -> str:  return _binary("sub",  "-", *t)
def mul_kernel(*t: str) -> str:  return _binary("mul",  "*", *t)
def div_kernel(*t: str) -> str:  return _binary("div",  "/", *t)
def add_broadcast_kernel(*t: str) -> str: return _binary_broadcast("add_broadcast", "+", *t)
def sub_broadcast_kernel(*t: str) -> str: return _binary_broadcast("sub_broadcast", "-", *t)
def mul_broadcast_kernel(*t: str) -> str: return _binary_broadcast("mul_broadcast", "*", *t)
def div_broadcast_kernel(*t: str) -> str: return _binary_broadcast("div_broadcast", "/", *t)
def sqrt_kernel(t: str) -> str: return _unary("sqrt_op", "sqrt", t)
def cos_kernel(t: str) -> str:  return _unary("cos_op",  "cos",  t)
def sin_kernel(t: str) -> str:  return _unary("sin_op",  "sin",  t)
def tan_kernel(t: str) -> str:  return _unary("tan_op",  "tan",  t)
def exp_kernel(t: str) -> str:  return _unary("exp_op",  "exp",  t)
def log_kernel(t: str) -> str:  return _unary("log_op",  "log",  t)
def cast_kernel(src: str, dst: str) -> str: return _cast(src, dst)

def add_scalar_kernel(*t: str) -> str:  return _scalar("add_scalar",  "+", *t)
def sub_scalar_kernel(*t: str) -> str:  return _scalar("sub_scalar",  "-", *t)
def rsub_scalar_kernel(*t: str) -> str: return _scalar("rsub_scalar", "-", *t, reflected=True)
def mul_scalar_kernel(*t: str) -> str:  return _scalar("mul_scalar",  "*", *t)
def div_scalar_kernel(*t: str) -> str:  return _scalar("div_scalar",  "/", *t)
def rdiv_scalar_kernel(*t: str) -> str: return _scalar("rdiv_scalar", "/", *t, reflected=True)
def abs_kernel(t: str, out_t: str) -> str:
    if t == "cfloat":   # scaled so that squaring can't overflow or underflow
        # infinity is tested by bit pattern, which fast-math can't optimize away
        body = "const float2 v = abs(a[id].v); const float m = max(v.x, v.y);\n" \
               "    if (any(as_type<uint2>(v) == 0x7F800000u)) b[id] = INFINITY;\n" \
               "    else b[id] = m > 0.0f ? m * length(v / m) : m;"
    elif t in ("float", "half"):
        body = "b[id] = fabs(a[id]);"
    else:
        body = f"b[id] = {t}(a[id] < 0 ? -a[id] : a[id]);"
    return _map("abs_op", body, t, out_t)


def conj_kernel() -> str:
    return _map("conj_op", "b[id] = cfloat(float2(a[id].v.x, -a[id].v.y));", "cfloat", "cfloat")


def real_kernel() -> str: return _map("real_op", "b[id] = a[id].v.x;", "cfloat", "float")
def imag_kernel() -> str: return _map("imag_op", "b[id] = a[id].v.y;", "cfloat", "float")


def negate_kernel(t: str) -> str:      return _negate(t)

def eq_kernel(*t: str) -> str: return _compare("eq", "==", *t)
def ne_kernel(*t: str) -> str: return _compare("ne", "!=", *t)
def lt_kernel(*t: str) -> str: return _compare("lt", "<", *t)
def le_kernel(*t: str) -> str: return _compare("le", "<=", *t)
def gt_kernel(*t: str) -> str: return _compare("gt", ">", *t)
def ge_kernel(*t: str) -> str: return _compare("ge", ">=", *t)
def eq_broadcast_kernel(*t: str) -> str: return _compare_broadcast("eq_broadcast", "==", *t)
def ne_broadcast_kernel(*t: str) -> str: return _compare_broadcast("ne_broadcast", "!=", *t)
def lt_broadcast_kernel(*t: str) -> str: return _compare_broadcast("lt_broadcast", "<", *t)
def le_broadcast_kernel(*t: str) -> str: return _compare_broadcast("le_broadcast", "<=", *t)
def gt_broadcast_kernel(*t: str) -> str: return _compare_broadcast("gt_broadcast", ">", *t)
def ge_broadcast_kernel(*t: str) -> str: return _compare_broadcast("ge_broadcast", ">=", *t)

def eq_scalar_kernel(*t: str) -> str: return _compare_scalar("eq_scalar", "==", *t)
def ne_scalar_kernel(*t: str) -> str: return _compare_scalar("ne_scalar", "!=", *t)
def lt_scalar_kernel(*t: str) -> str: return _compare_scalar("lt_scalar", "<", *t)
def le_scalar_kernel(*t: str) -> str: return _compare_scalar("le_scalar", "<=", *t)
def gt_scalar_kernel(*t: str) -> str: return _compare_scalar("gt_scalar", ">", *t)
def ge_scalar_kernel(*t: str) -> str: return _compare_scalar("ge_scalar", ">=", *t)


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
