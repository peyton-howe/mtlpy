from __future__ import annotations
import builtins
import numpy as np
from . import shader, utils
from .buffer import Buffer
from .device import _check_scalar_operand, _pack_broadcast_meta, _validate_out_buffer


_MAX_REDUCE_TG_SIZE = 256
_MAX_STAGE1_BLOCKS = 1024


def _reduce_tg_size(device) -> int:
    """Largest power-of-2 threadgroup size <= min(256, device.max_threads_per_threadgroup)."""
    cap = builtins.min(_MAX_REDUCE_TG_SIZE, device.max_threads_per_threadgroup)
    return 1 << (cap.bit_length() - 1)


def _check_buffer(buf: Buffer, name: str = "buf") -> None:
    if not isinstance(buf, Buffer):
        raise TypeError(f"{name} must be a Buffer, got {type(buf).__name__}")


def _unary(buf: Buffer, shader_fn, func_name: str, out: Buffer | None = None) -> Buffer:
    _check_buffer(buf)
    device = buf._device
    if out is not None:
        _validate_out_buffer(out, buf.shape, buf.dtype, device)
    else:
        out = device.empty(buf.shape, buf.dtype, storage=buf.storage)
    metal_type = utils.to_metal(buf.dtype)
    pipeline   = device.compile(shader_fn(metal_type), func_name)
    pipeline.run([buf, out], buf.size)
    return out


def sqrt(buf: Buffer, *, out: Buffer | None = None) -> Buffer:
    """Elementwise square root. Pass `out=` to reuse an existing Buffer."""
    return _unary(buf, shader.sqrt_kernel, "sqrt_op", out=out)


def cos(buf: Buffer, *, out: Buffer | None = None) -> Buffer:
    """Elementwise cosine. Pass `out=` to reuse an existing Buffer."""
    return _unary(buf, shader.cos_kernel, "cos_op", out=out)


def sin(buf: Buffer, *, out: Buffer | None = None) -> Buffer:
    """Elementwise sine. Pass `out=` to reuse an existing Buffer."""
    return _unary(buf, shader.sin_kernel, "sin_op", out=out)


def tan(buf: Buffer, *, out: Buffer | None = None) -> Buffer:
    """Elementwise tangent. Pass `out=` to reuse an existing Buffer."""
    return _unary(buf, shader.tan_kernel, "tan_op", out=out)


def exp(buf: Buffer, *, out: Buffer | None = None) -> Buffer:
    """Elementwise exponential. Pass `out=` to reuse an existing Buffer."""
    return _unary(buf, shader.exp_kernel, "exp_op", out=out)


def log(buf: Buffer, *, out: Buffer | None = None) -> Buffer:
    """Elementwise natural logarithm. Pass `out=` to reuse an existing Buffer."""
    return _unary(buf, shader.log_kernel, "log_op", out=out)


def _map(buf: Buffer, source: str, func_name: str, out_dtype, out: Buffer | None) -> Buffer:
    device = buf._device
    if out is not None:
        _validate_out_buffer(out, buf.shape, out_dtype, device)
    else:
        out = device.empty(buf.shape, out_dtype, storage=buf.storage)
    device.compile(source, func_name).run([buf, out], buf.size)
    return out


def _check_complex(buf: Buffer, name: str) -> None:
    _check_buffer(buf)
    if buf.dtype != np.complex64:
        raise TypeError(f"{name}() needs a complex64 Buffer, got {buf.dtype}")


def abs(buf: Buffer, *, out: Buffer | None = None) -> Buffer:
    """Elementwise absolute value, also available as `abs(buf)`. For complex64
    this is the magnitude, as float32. Pass `out=` to reuse an existing Buffer."""
    _check_buffer(buf)
    if buf.dtype == np.bool_:
        raise TypeError("abs() does not support bool buffers")
    out_dtype = np.dtype(np.float32) if buf.dtype.kind == "c" else buf.dtype
    source = shader.abs_kernel(utils.to_metal_arith(buf.dtype), utils.to_metal(out_dtype))
    return _map(buf, source, "abs_op", out_dtype, out)


def conj(buf: Buffer, *, out: Buffer | None = None) -> Buffer:
    """Elementwise complex conjugate. Pass `out=` to reuse an existing Buffer
    (which may be `buf`)."""
    _check_complex(buf, "conj")
    return _map(buf, shader.conj_kernel(), "conj_op", np.complex64, out)


def real(buf: Buffer, *, out: Buffer | None = None) -> Buffer:
    """Real part of a complex64 Buffer, as a new float32 Buffer (a copy, not a
    view). Pass `out=` to reuse an existing Buffer."""
    _check_complex(buf, "real")
    return _map(buf, shader.real_kernel(), "real_op", np.float32, out)


def imag(buf: Buffer, *, out: Buffer | None = None) -> Buffer:
    """Imaginary part of a complex64 Buffer, as a new float32 Buffer (a copy,
    not a view). Pass `out=` to reuse an existing Buffer."""
    _check_complex(buf, "imag")
    return _map(buf, shader.imag_kernel(), "imag_op", np.float32, out)


# ---------------------------------------------------------------------------
# Functional broadcast-aware binary ops (with optional out=)
# ---------------------------------------------------------------------------


def _binary_func(op_name: str, bin_shader, scalar_shader, rscalar_shader,
                 a, b, out: Buffer | None = None) -> Buffer:
    a_is_buf = isinstance(a, Buffer)
    b_is_buf = isinstance(b, Buffer)
    if a_is_buf and b_is_buf:
        return a._device._binary_op(op_name, bin_shader, a, b, out=out)
    if a_is_buf:
        return a._device._scalar_op(f"{op_name}_scalar", scalar_shader, a, b, out=out)
    if b_is_buf:
        if rscalar_shader is None:
            return b._device._scalar_op(f"{op_name}_scalar", scalar_shader, b, a, out=out)
        return b._device._scalar_op(f"r{op_name}_scalar", rscalar_shader, b, a, out=out)
    raise TypeError(f"{op_name}() requires at least one Buffer operand")


def add(a, b, *, out: Buffer | None = None) -> Buffer:
    """Elementwise broadcast-aware addition with optional `out=` Buffer."""
    return _binary_func("add", shader.add_kernel, shader.add_scalar_kernel, None, a, b, out=out)


def sub(a, b, *, out: Buffer | None = None) -> Buffer:
    """Elementwise broadcast-aware subtraction with optional `out=` Buffer."""
    return _binary_func("sub", shader.sub_kernel, shader.sub_scalar_kernel,
                        shader.rsub_scalar_kernel, a, b, out=out)


def mul(a, b, *, out: Buffer | None = None) -> Buffer:
    """Elementwise broadcast-aware multiplication with optional `out=` Buffer."""
    return _binary_func("mul", shader.mul_kernel, shader.mul_scalar_kernel, None, a, b, out=out)


def div(a, b, *, out: Buffer | None = None) -> Buffer:
    """Elementwise broadcast-aware division (Metal native `/`) with optional `out=` Buffer."""
    return _binary_func("div", shader.div_kernel, shader.div_scalar_kernel,
                        shader.rdiv_scalar_kernel, a, b, out=out)


# ---------------------------------------------------------------------------
# clip & where
# ---------------------------------------------------------------------------


def clip(buf: Buffer, a_min=None, a_max=None, *, out: Buffer | None = None) -> Buffer:
    """Clamps elements of `buf` to `[a_min, a_max]` (at least one of
    `a_min`/`a_max` must be given; if `a_min > a_max`, results equal `a_max`,
    and NaNs propagate like NumPy). `a_min` and `a_max` may be scalars (cast to
    `buf.dtype`, matching `Buffer + scalar`) or broadcastable Buffers of the
    same dtype as `buf`. Pass `out=` to reuse an existing Buffer."""
    _check_buffer(buf)
    if a_min is None and a_max is None:
        raise ValueError("clip() requires at least one of a_min or a_max")
    if buf.dtype == np.bool_:
        raise TypeError("clip() does not support bool buffers")

    device = buf._device
    metal_type = utils.to_metal(buf.dtype)
    has_min = a_min is not None
    has_max = a_max is not None
    min_is_buf = isinstance(a_min, Buffer)
    max_is_buf = isinstance(a_max, Buffer)

    if has_min and not min_is_buf:
        _check_scalar_operand(a_min, "a_min")
    if has_max and not max_is_buf:
        _check_scalar_operand(a_max, "a_max")

    # Fast path: both bounds are scalars (or None) -> no broadcast stride overhead
    if not min_is_buf and not max_is_buf:
        if out is not None:
            _validate_out_buffer(out, buf.shape, buf.dtype, device)
        else:
            out = device.empty(buf.shape, buf.dtype, storage=buf.storage)
        lo_val = a_min if has_min else 0
        hi_val = a_max if has_max else 0
        bounds_buf = device.buffer(np.array([lo_val, hi_val], dtype=buf.dtype))
        pipeline = device.compile(
            shader.clip_scalar_kernel(metal_type, has_min, has_max), "clip_scalar"
        )
        pipeline.run([buf, bounds_buf, out], buf.size)
        return out

    # Broadcast path: at least one bound is a Buffer
    if min_is_buf:
        if a_min._device is not device:
            raise ValueError("a_min belongs to a different Device instance")
        if a_min.dtype != buf.dtype:
            raise TypeError(f"a_min dtype {a_min.dtype} does not match buf dtype {buf.dtype}")
        lo_buf = a_min
    else:
        lo_buf = device.buffer(np.array(a_min if has_min else 0, dtype=buf.dtype))

    if max_is_buf:
        if a_max._device is not device:
            raise ValueError("a_max belongs to a different Device instance")
        if a_max.dtype != buf.dtype:
            raise TypeError(f"a_max dtype {a_max.dtype} does not match buf dtype {buf.dtype}")
        hi_buf = a_max
    else:
        hi_buf = device.buffer(np.array(a_max if has_max else 0, dtype=buf.dtype))

    out_shape = np.broadcast_shapes(buf.shape, lo_buf.shape, hi_buf.shape)
    if out is not None:
        _validate_out_buffer(out, out_shape, buf.dtype, device)
    else:
        out = device.empty(out_shape, buf.dtype, storage=buf.storage)

    meta_buf = device.buffer(_pack_broadcast_meta(out_shape, buf.shape, lo_buf.shape, hi_buf.shape))
    pipeline = device.compile(
        shader.clip_broadcast_kernel(metal_type, has_min, has_max), "clip_broadcast"
    )
    pipeline.run([buf, lo_buf, hi_buf, out, meta_buf], out.size)
    return out


def where(condition: Buffer, x, y, *, out: Buffer | None = None) -> Buffer:
    """Selects elements from `x` where `condition` is True, else from `y`.
    `condition` must be a `bool` Buffer; `x` and `y` may be Buffers or scalars
    (cast to the Buffer operand's dtype when mixed with a Buffer) and are
    broadcast together with `condition` using NumPy broadcasting rules. Pass
    `out=` to reuse an existing Buffer."""
    _check_buffer(condition, "condition")
    if condition.dtype != np.bool_:
        raise TypeError(f"where() condition must have dtype bool, got {condition.dtype}")

    device = condition._device
    x_is_buf = isinstance(x, Buffer)
    y_is_buf = isinstance(y, Buffer)
    if not x_is_buf:
        _check_scalar_operand(x, "x")
    if not y_is_buf:
        _check_scalar_operand(y, "y")

    if x_is_buf and y_is_buf:
        if x._device is not device or y._device is not device:
            raise ValueError("where() inputs belong to different Device instances")
        if x.dtype != y.dtype:
            raise TypeError(f"where() x dtype {x.dtype} does not match y dtype {y.dtype}")
        dtype = x.dtype
        storage = x.storage
        x_buf, y_buf = x, y
    elif x_is_buf:
        if x._device is not device:
            raise ValueError("where() inputs belong to different Device instances")
        dtype = x.dtype
        storage = x.storage
        x_buf = x
        y_buf = device.buffer(np.array(y, dtype=dtype))
    elif y_is_buf:
        if y._device is not device:
            raise ValueError("where() inputs belong to different Device instances")
        dtype = y.dtype
        storage = y.storage
        x_buf = device.buffer(np.array(x, dtype=dtype))
        y_buf = y
    else:
        dtype = utils.to_numpy(np.asarray([x, y]).dtype)
        storage = condition.storage
        x_buf = device.buffer(np.array(x, dtype=dtype))
        y_buf = device.buffer(np.array(y, dtype=dtype))

    out_shape = np.broadcast_shapes(condition.shape, x_buf.shape, y_buf.shape)
    same_shape = (
        condition.shape == out_shape and x_buf.shape == out_shape and y_buf.shape == out_shape
    )
    if out is not None:
        _validate_out_buffer(out, out_shape, dtype, device)
    else:
        out = device.empty(out_shape, dtype, storage=storage)

    metal_type = utils.to_metal(dtype)
    if same_shape:
        pipeline = device.compile(shader.where_flat_kernel(metal_type), "where_flat")
        pipeline.run([condition, x_buf, y_buf, out], out.size)
    else:
        meta_buf = device.buffer(
            _pack_broadcast_meta(out_shape, condition.shape, x_buf.shape, y_buf.shape)
        )
        pipeline = device.compile(shader.where_broadcast_kernel(metal_type), "where_broadcast")
        pipeline.run([condition, x_buf, y_buf, out, meta_buf], out.size)
    return out


# ---------------------------------------------------------------------------
# Axis-aware reductions & argmax / argmin
# ---------------------------------------------------------------------------


def _normalize_axes(axis, ndim: int, *, allow_tuple: bool = True) -> tuple[int, ...]:
    if isinstance(axis, (tuple, list)):
        if not allow_tuple:
            raise TypeError("axis must be an int or None for this operation, not a tuple/list")
        raw = [utils.as_int(a, "axis") for a in axis]
    else:
        raw = [utils.as_int(axis, "axis")]

    norm: list[int] = []
    seen: set[int] = set()
    for a in raw:
        ax = a + ndim if a < 0 else a
        if ax < 0 or ax >= ndim:
            raise ValueError(f"axis {a} is out of bounds for Buffer with {ndim} dimension(s)")
        if ax in seen:
            raise ValueError(f"duplicate axis {a}")
        seen.add(ax)
        norm.append(ax)
    return tuple(norm)


def _reduced_shape(shape: tuple[int, ...], axes: tuple[int, ...], keepdims: bool) -> tuple[int, ...]:
    ax_set = set(axes)
    if keepdims:
        return tuple(1 if i in ax_set else d for i, d in enumerate(shape))
    return tuple(d for i, d in enumerate(shape) if i not in ax_set)


def _reduce_dtypes(op: str, in_dtype: np.dtype) -> tuple[np.dtype, np.dtype]:
    """Returns (acc_dtype, out_dtype) for a reduction op.
    - sum: accumulates in buf.dtype (int64 for bool).
    - mean: accumulates signed ints/bool in int64, unsigned ints in uint64,
      and float16/float32 in float32; outputs float32 for ints/bool or
      matching float dtype for float16/float32.
    - max/min: preserves buf.dtype (propagating NaN for float/half)."""
    if op == "sum":
        if in_dtype == np.bool_:
            return np.dtype(np.int64), np.dtype(np.int64)
        if in_dtype == np.float16:
            return np.dtype(np.float32), np.dtype(np.float16)
        return in_dtype, in_dtype
    if op == "mean":
        if in_dtype == np.float16:
            return np.dtype(np.float32), np.dtype(np.float16)
        if in_dtype == np.float32:
            return np.dtype(np.float32), np.dtype(np.float32)
        if np.issubdtype(in_dtype, np.unsignedinteger):
            return np.dtype(np.uint64), np.dtype(np.float32)
        return np.dtype(np.int64), np.dtype(np.float32)
    # max / min
    return in_dtype, in_dtype


def _dispatch_reduce_single_axis(
    buf: Buffer,
    ax: int,
    op: str,
    acc_dtype: np.dtype,
    out_dtype: np.dtype,
    out_shape: tuple[int, ...],
    divide_by_len: bool = False,
    divisor: int | None = None,
    out: Buffer | None = None,
) -> Buffer:
    device = buf._device
    shape = buf.shape
    outer = utils.shape_size(shape[:ax]) if ax > 0 else 1
    axis_len = shape[ax]
    inner = utils.shape_size(shape[ax + 1:]) if ax + 1 < len(shape) else 1
    n_out = outer * inner
    div = axis_len if divisor is None else divisor

    if out is None:
        out = device.empty(out_shape, out_dtype, storage=buf.storage)

    in_t = utils.to_metal(buf.dtype)
    acc_t = utils.to_metal(acc_dtype)
    out_t = utils.to_metal(out_dtype)
    params_buf = device.buffer(np.array([axis_len, inner, div], dtype=np.uint64))

    tg = _reduce_tg_size(device)
    # Use threadgroup reduction when axis is long enough to keep lanes busy.
    use_tg = (axis_len >= 128 and inner == 1) or (axis_len >= 128 and n_out <= 16384)
    if use_tg:
        pipeline = device.compile(
            shader.reduce_axis_tg_kernel(op, in_t, acc_t, out_t, tg_size=tg,
                                         divide_by_len=divide_by_len),
            "reduce_axis_tg",
        )
        pipeline.run([buf, out, params_buf], grid=(tg, n_out, 1), threadgroup=(tg, 1, 1))
    else:
        pipeline = device.compile(
            shader.reduce_axis_serial_kernel(op, in_t, acc_t, out_t,
                                             divide_by_len=divide_by_len),
            "reduce_axis_serial",
        )
        pipeline.run([buf, out, params_buf], grid=n_out)
    return out


def _reduce_full_to_buffer(
    buf: Buffer,
    op: str,
    acc_dtype: np.dtype,
    out_dtype: np.dtype,
    out_shape: tuple[int, ...],
    divide_by_len: bool = False,
    out: Buffer | None = None,
) -> Buffer:
    """Fast 1- or 2-stage threadgroup reduction across all elements of `buf`."""
    device = buf._device
    n = buf.size
    if out is None:
        out = device.empty(out_shape, out_dtype, storage=buf.storage)

    in_t = utils.to_metal(buf.dtype)
    acc_t = utils.to_metal(acc_dtype)
    out_t = utils.to_metal(out_dtype)
    tg = _reduce_tg_size(device)

    if n <= tg * 4:
        params_buf = device.buffer(np.array([n, 1, n], dtype=np.uint64))
        pipeline = device.compile(
            shader.reduce_axis_tg_kernel(op, in_t, acc_t, out_t, tg_size=tg,
                                         divide_by_len=divide_by_len),
            "reduce_axis_tg",
        )
        pipeline.run([buf, out, params_buf], grid=(tg, 1, 1), threadgroup=(tg, 1, 1))
        return out

    # Stage 1: reduce into `num_blocks` partial results in `acc_dtype`.
    num_blocks = builtins.min(_MAX_STAGE1_BLOCKS, (n + tg - 1) // tg)
    stride = num_blocks * tg
    partial = device.empty((num_blocks,), acc_dtype, storage=buf.storage)
    p1 = device.buffer(np.array([n, stride], dtype=np.uint64))
    pipe1 = device.compile(
        shader.reduce_full_stage1_kernel(op, in_t, acc_t, tg_size=tg),
        "reduce_full_stage1",
    )
    pipe1.run([buf, partial, p1], grid=stride, threadgroup=tg)

    # Stage 2: reduce `num_blocks` partials into 1 element (dividing by `n` for mean).
    p2 = device.buffer(np.array([num_blocks, 1, n], dtype=np.uint64))
    pipe2 = device.compile(
        shader.reduce_axis_tg_kernel(op, acc_t, acc_t, out_t, tg_size=tg,
                                     divide_by_len=divide_by_len),
        "reduce_axis_tg",
    )
    pipe2.run([partial, out, p2], grid=(tg, 1, 1), threadgroup=(tg, 1, 1))
    return out


def _reduce_op(buf: Buffer, op: str, axis=None, keepdims: bool = False,
               out: Buffer | None = None):
    _check_buffer(buf)
    device = buf._device
    acc_dtype, out_dtype = _reduce_dtypes(op, buf.dtype)
    is_mean = op == "mean"
    base_op = "sum" if is_mean else op

    if axis is None:
        out_shape = (1,) * len(buf.shape) if keepdims else ()
        if out is not None:
            _validate_out_buffer(out, out_shape, out_dtype, device, disallow_alias=(buf,))
        if out is None and not keepdims:
            if is_mean:
                s = _reduce_full_to_buffer(buf, "sum", acc_dtype, acc_dtype, ())
                return float(s.contents[0].item()) / buf.size
            res_buf = _reduce_full_to_buffer(buf, base_op, acc_dtype, out_dtype, ())
            return res_buf.contents[0].item()
        return _reduce_full_to_buffer(
            buf, base_op, acc_dtype, out_dtype, out_shape,
            divide_by_len=is_mean, out=out,
        )

    axes = _normalize_axes(axis, len(buf.shape), allow_tuple=True)
    final_shape = _reduced_shape(buf.shape, axes, keepdims)
    if out is not None:
        _validate_out_buffer(out, final_shape, out_dtype, device, disallow_alias=(buf,))

    if len(axes) == 0:
        res = out if out is not None else device.empty(final_shape, out_dtype, storage=buf.storage)
        if buf.dtype == out_dtype:
            device.copy_buffer(buf, res)
        else:
            pipe = device.compile(
                shader.cast_kernel(utils.to_metal(buf.dtype), utils.to_metal(out_dtype)), "cast"
            )
            pipe.run([buf, res], buf.size)
        return res

    if len(axes) == len(buf.shape):
        return _reduce_full_to_buffer(
            buf, base_op, acc_dtype, out_dtype, final_shape,
            divide_by_len=is_mean, out=out,
        )

    if len(axes) == 1:
        return _dispatch_reduce_single_axis(
            buf, axes[0], base_op, acc_dtype, out_dtype, final_shape,
            divide_by_len=is_mean, out=out,
        )

    # Multiple axes: reduce in descending axis order so remaining indices stay valid.
    sorted_axes = sorted(axes, reverse=True)
    total_reduced = 1
    for ax in sorted_axes:
        total_reduced *= buf.shape[ax]

    cur = buf
    for idx, ax in enumerate(sorted_axes):
        is_last = idx == len(sorted_axes) - 1
        step_shape = _reduced_shape(cur.shape, (ax,), keepdims=False)
        if is_last:
            return _dispatch_reduce_single_axis(
                cur, ax, base_op, acc_dtype, out_dtype, final_shape,
                divide_by_len=is_mean, divisor=total_reduced, out=out,
            )
        cur = _dispatch_reduce_single_axis(
            cur, ax, base_op, acc_dtype, acc_dtype, step_shape, divide_by_len=False
        )
    raise AssertionError("unreachable")


def sum(buf: Buffer, axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False, *, out: Buffer | None = None):
    """Sum of elements, over the full Buffer (returning a Python scalar when
    `axis=None, keepdims=False, out=None`) or along `axis` (returning a Buffer).
    Accumulates in `buf.dtype` for integers (so narrow integer types such as
    int16 can overflow, matching Metal native arithmetic), `int64` for `bool`,
    and `float32` for `float16` (preventing half-precision saturation at 2048
    before casting back to `float16`)."""
    return _reduce_op(buf, "sum", axis=axis, keepdims=keepdims, out=out)


def max(buf: Buffer, axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False, *, out: Buffer | None = None):
    """Maximum of elements (propagating NaN for float/half, matching NumPy).
    Returns a Python scalar when `axis=None, keepdims=False, out=None`, or a
    Buffer otherwise."""
    return _reduce_op(buf, "max", axis=axis, keepdims=keepdims, out=out)


def min(buf: Buffer, axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False, *, out: Buffer | None = None):
    """Minimum of elements (propagating NaN for float/half, matching NumPy).
    Returns a Python scalar when `axis=None, keepdims=False, out=None`, or a
    Buffer otherwise."""
    return _reduce_op(buf, "min", axis=axis, keepdims=keepdims, out=out)


def mean(buf: Buffer, axis: int | tuple[int, ...] | None = None,
         keepdims: bool = False, *, out: Buffer | None = None):
    """Arithmetic mean of elements, over the full Buffer (returning a Python
    float when `axis=None, keepdims=False, out=None`) or along `axis`
    (returning a Buffer; float32 for integer/bool inputs, matching float dtype
    for float32/float16 inputs). Accumulates integer/bool sums in 64-bit integer
    and float16 sums in float32 before dividing."""
    return _reduce_op(buf, "mean", axis=axis, keepdims=keepdims, out=out)


def _argreduce_op(buf: Buffer, op: str, axis: int | None = None,
                  keepdims: bool = False, out: Buffer | None = None):
    _check_buffer(buf)
    device = buf._device
    in_t = utils.to_metal(buf.dtype)
    cmp_dtype = np.dtype(np.uint32) if buf.dtype == np.bool_ else buf.dtype
    cmp_t = utils.to_metal(cmp_dtype)
    out_dtype = np.dtype(np.int64)
    tg = _reduce_tg_size(device)

    if axis is None:
        out_shape = (1,) * len(buf.shape) if keepdims else ()
        if out is not None:
            _validate_out_buffer(out, out_shape, out_dtype, device, disallow_alias=(buf,))
        res = out if out is not None else device.empty(out_shape, out_dtype, storage=buf.storage)
        n = buf.size
        if n <= tg * 4:
            params = device.buffer(np.array([n, 1], dtype=np.uint64))
            pipe = device.compile(
                shader.argreduce_axis_tg_kernel(op, in_t, tg_size=tg), "argreduce_axis_tg"
            )
            pipe.run([buf, res, params], grid=(tg, 1, 1), threadgroup=(tg, 1, 1))
        else:
            num_blocks = builtins.min(_MAX_STAGE1_BLOCKS, (n + tg - 1) // tg)
            stride = num_blocks * tg
            part_val = device.empty((num_blocks,), cmp_dtype, storage=buf.storage)
            part_idx = device.empty((num_blocks,), out_dtype, storage=buf.storage)
            p1 = device.buffer(np.array([n, stride], dtype=np.uint64))
            pipe1 = device.compile(
                shader.argreduce_full_stage1_kernel(op, in_t, tg_size=tg),
                "argreduce_full_stage1",
            )
            pipe1.run([buf, part_val, part_idx, p1], grid=stride, threadgroup=tg)
            p2 = device.buffer(np.array([num_blocks], dtype=np.uint64))
            pipe2 = device.compile(
                shader.argreduce_full_stage2_kernel(op, cmp_t, tg_size=tg),
                "argreduce_full_stage2",
            )
            pipe2.run([part_val, part_idx, res, p2], grid=tg, threadgroup=tg)
        if out is None and not keepdims:
            return int(res.contents[0].item())
        return res

    (ax,) = _normalize_axes(axis, len(buf.shape), allow_tuple=False)
    out_shape = _reduced_shape(buf.shape, (ax,), keepdims)
    if out is not None:
        _validate_out_buffer(out, out_shape, out_dtype, device, disallow_alias=(buf,))
    res = out if out is not None else device.empty(out_shape, out_dtype, storage=buf.storage)

    outer = utils.shape_size(buf.shape[:ax]) if ax > 0 else 1
    axis_len = buf.shape[ax]
    inner = utils.shape_size(buf.shape[ax + 1:]) if ax + 1 < len(buf.shape) else 1
    n_out = outer * inner
    params = device.buffer(np.array([axis_len, inner], dtype=np.uint64))

    use_tg = (axis_len >= 128 and inner == 1) or (axis_len >= 128 and n_out <= 16384)
    if use_tg:
        pipe = device.compile(
            shader.argreduce_axis_tg_kernel(op, in_t, tg_size=tg), "argreduce_axis_tg"
        )
        pipe.run([buf, res, params], grid=(tg, n_out, 1), threadgroup=(tg, 1, 1))
    else:
        pipe = device.compile(
            shader.argreduce_axis_serial_kernel(op, in_t), "argreduce_axis_serial"
        )
        pipe.run([buf, res, params], grid=n_out)
    return res


def argmax(buf: Buffer, axis: int | None = None, keepdims: bool = False,
           *, out: Buffer | None = None):
    """Indices of maximum values (int64; earliest index breaks ties and NaN
    wins, matching NumPy). Returns a Python int when
    `axis=None, keepdims=False, out=None`, or an `int64` Buffer otherwise."""
    return _argreduce_op(buf, "argmax", axis=axis, keepdims=keepdims, out=out)


def argmin(buf: Buffer, axis: int | None = None, keepdims: bool = False,
           *, out: Buffer | None = None):
    """Indices of minimum values (int64; earliest index breaks ties and NaN
    wins, matching NumPy). Returns a Python int when
    `axis=None, keepdims=False, out=None`, or an `int64` Buffer otherwise."""
    return _argreduce_op(buf, "argmin", axis=axis, keepdims=keepdims, out=out)
