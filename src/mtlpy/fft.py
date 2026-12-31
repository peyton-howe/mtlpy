"""GPU FFTs on Buffers, following numpy.fft's names, argument order, shapes and
normalization. Results are single precision (complex64 / float32).

How a transform along one axis of length n is computed:

- n <= 4096 with no prime factor above 13: one dispatch. Each threadgroup runs
  whole lines through a mixed-radix Stockham FFT in threadgroup memory. Lines
  are read and written with a stride, so any axis works without a transpose.
- larger n that splits into two such factors: the four-step algorithm, two
  dispatches with a twiddle multiplication in between.
- anything else (e.g. large primes): Bluestein's algorithm, which turns the
  transform into a convolution of a friendlier length. That length is limited
  to 4096 * 4096, so these n can be at most 2**23.

Real input or output packs two real lines into one complex FFT when n <= 4096
(about half the work); longer lengths go through the full complex transform.

Twiddle factors come from tables computed in float64: MSL has no double, and
its fast-math sin/cos would dominate the error.
"""
from __future__ import annotations

from typing import NamedTuple
import math

import numpy as np

from . import utils
from .buffer import Buffer
from .device import _validate_out_buffer
from .pipeline import _WAIT_UNSET
from .utils import StorageMode

__all__ = [
    "fft", "ifft", "fft2", "ifft2", "fftn", "ifftn",
    "rfft", "irfft", "rfft2", "irfft2", "rfftn", "irfftn",
]

_C64 = np.dtype(np.complex64)
_F32 = np.dtype(np.float32)

_MAX_DIRECT = 4096       # complex64 elements in 32 KB of threadgroup memory
_TW_SPLIT = 4096         # four-step twiddles: W^m = lo[m % 4096] * hi[m // 4096]
_MAX_ELEMENTS = 2 ** 32 - 1  # the kernels count and index with uint
_PRIMES = (2, 3, 5, 7, 11, 13)

# ---------------------------------------------------------------------------
# MSL generation
# ---------------------------------------------------------------------------

_COMMON = """
#include <metal_stdlib>
using namespace metal;

// Geometry of the lines being transformed. The array is viewed as
// (outer, axis, post0); see _line_params() for how each algorithm fills this.
struct Params {
    uint lines, post, post0, sub, group, in_len, out_len, total;
    float scale;
};

struct Line { uint in_base, out_base, in_add, out_add; };

inline Line make_line(constant Params& p, uint l) {
    const uint a = l / p.post, q = l % p.post;
    const uint b = q / p.post0, q0 = q % p.post0;
    Line r;
    r.in_base  = a * p.in_len * p.post0 + q0;
    r.out_base = (a / p.group) * p.out_len * p.post0 + q0;
    r.in_add   = b;
    r.out_add  = b + a % p.group;
    return r;
}

inline float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
inline float2 conj_if(float2 v) { return INVERSE ? float2(v.x, -v.y) : v; }

inline float2 to_c(float2 v) { return v; }
template <typename T> inline float2 to_c(T v) { return float2(float(v), 0.0f); }

// Element j of a line, zero past the end of the input.
inline float2 fetch(device const SRC* x, constant Params& p, Line l, uint j) {
    uint o = j * p.sub + l.in_add;
#if HERMITIAN
    // Input holds only bins 0..n/2 of a conjugate-symmetric spectrum. Like
    // NumPy, ignore the imaginary part of the bins that must be real.
    const bool mirrored = o > p.total / 2;
    if (mirrored) o = p.total - o;
    if (o >= p.in_len) return float2(0.0f);
    float2 v = to_c(x[l.in_base + o * p.post0]);
    if (o == 0 || 2 * o == p.total) v.y = 0.0f;
    return mirrored ? float2(v.x, -v.y) : v;
#else
    return o < p.in_len ? to_c(x[l.in_base + o * p.post0]) : float2(0.0f);
#endif
}

inline void put(device float2* y, uint i, float2 v) { y[i] = v; }
inline void put(device float* y, uint i, float2 v)  { y[i] = v.x; }

// Bin k of a line, dropped past the end of the output.
inline void emit(device DST* y, constant Params& p, Line l, uint k, float2 v) {
    const uint o = k * p.sub * p.group + l.out_add;
    if (o < p.out_len) put(y, l.out_base + o * p.post0, v * p.scale);
}
"""


def _flit(v: float) -> str:
    return f"{v:.9e}f"


def _butterfly(r: int) -> str:
    """MSL for an in-place forward DFT of r values."""
    head = f"inline void dft{r}(thread float2* v) {{\n"
    if r == 1:
        return head + "}\n"
    if r == 2:
        return head + "    float2 a = v[0]; v[0] = a + v[1]; v[1] = a - v[1];\n}\n"
    if r == 4:
        return head + """
    const float2 a = v[0] + v[2], b = v[0] - v[2], c = v[1] + v[3], d = v[1] - v[3];
    const float2 e = float2(d.y, -d.x);
    v[0] = a + c; v[1] = b + e; v[2] = a - c; v[3] = b - e;
}
"""
    if r == 8:
        return head + f"""
    const float h = {_flit(math.sqrt(0.5))};
    float2 e[4] = {{v[0], v[2], v[4], v[6]}};
    float2 o[4] = {{v[1], v[3], v[5], v[7]}};
    dft4(e); dft4(o);
    o[1] = h * float2(o[1].x + o[1].y, o[1].y - o[1].x);
    o[2] = float2(o[2].y, -o[2].x);
    o[3] = h * float2(o[3].y - o[3].x, -o[3].x - o[3].y);
    for (uint i = 0; i < 4; ++i) {{ v[i] = e[i] + o[i]; v[i + 4] = e[i] - o[i]; }}
}}
"""
    # Odd prime: pair up x[k] and x[r-k] so each output needs real multiplies only.
    half = (r - 1) // 2
    lines = ["    const float2 x0 = v[0];"]
    for k in range(1, half + 1):
        lines.append(f"    const float2 a{k} = v[{k}] + v[{r - k}], b{k} = v[{k}] - v[{r - k}];")
    lines.append("    v[0] = x0 + " + " + ".join(f"a{k}" for k in range(1, half + 1)) + ";")
    for q in range(1, half + 1):
        cos = " + ".join(f"a{k} * {_flit(math.cos(2 * math.pi * (k * q % r) / r))}"
                         for k in range(1, half + 1))
        sin = " + ".join(f"b{k} * {_flit(math.sin(2 * math.pi * (k * q % r) / r))}"
                         for k in range(1, half + 1))
        lines.append(f"    {{ const float2 c = x0 + {cos}; const float2 s = {sin};")
        lines.append(f"      v[{q}] = c + float2(s.y, -s.x); v[{r - q}] = c - float2(s.y, -s.x); }}")
    return head + "\n".join(lines) + "\n}\n"


def _defines(src_t: str, dst_t: str, inverse: bool, hermitian: bool) -> str:
    return (f"#define SRC {src_t}\n#define DST {dst_t}\n"
            f"#define INVERSE {int(inverse)}\n#define HERMITIAN {int(hermitian)}\n")


def _line_source(n: int, radices: list[int], slot_threads: int, slots: int, *,
                 src_t: str, dst_t: str, inverse: bool, hermitian: bool,
                 pair: bool, twiddle: bool, bins: int) -> str:
    """Kernel running `slots` length-n FFTs per threadgroup, each spread over
    `slot_threads` threads. pair=True puts two real lines in each slot: as the
    real and imaginary parts of the input (r2c) or of the output (c2r). bins is
    how many outputs an r2c kernel produces: all n, or just the first half."""
    r2c = pair and dst_t == "float2"
    c2r = pair and dst_t == "float"
    lines_per_slot = 2 if pair else 1

    src = [_defines(src_t, dst_t, inverse, hermitian), _COMMON]
    needed = set(radices) | ({4} if 8 in radices else set())
    src += [_butterfly(r) for r in sorted(needed)]
    tw_args = (",\n    constant float2* tw_lo [[buffer(4)]],"
               "\n    constant float2* tw_hi [[buffer(5)]]") if twiddle else ""
    src.append(f"""
kernel void fft_lines(
    device const SRC*  x  [[buffer(0)]],
    device DST*        y  [[buffer(1)]],
    constant Params&   p  [[buffer(2)]],
    constant float2*   tw [[buffer(3)]]{tw_args},
    uint group_id [[threadgroup_position_in_grid]],
    uint tid      [[thread_position_in_threadgroup]])
{{
    threadgroup float2 mem[{n * slots}];
    const uint slot = tid / {slot_threads}u, t = tid % {slot_threads}u;
    const uint first = (group_id * {slots}u + slot) * {lines_per_slot}u;
    const bool active = slot < {slots}u && first < p.lines;
    const uint base = slot * {n}u;
    const Line la = make_line(p, active ? first : 0);
""")
    if pair:
        src.append("    const bool has_b = active && first + 1 < p.lines;\n"
                   "    const Line lb = make_line(p, has_b ? first + 1 : 0);\n")

    done = 1
    for i, r in enumerate(radices):
        count = n // r                                   # butterflies in this pass
        per_thread = -(-count // slot_threads)
        is_first, is_last = i == 0, i == len(radices) - 1
        if is_first and pair:
            if c2r:   # Z = A + iB
                load = ("float2 a = fetch(x, p, la, i); "
                        "if (has_b) { const float2 b = fetch(x, p, lb, i); a += float2(-b.y, b.x); } "
                        "v[m][q] = conj_if(a);")
            else:
                load = ("v[m][q] = float2(fetch(x, p, la, i).x, "
                        "has_b ? fetch(x, p, lb, i).x : 0.0f);")
        elif is_first:
            load = "v[m][q] = conj_if(fetch(x, p, la, i));"
        else:
            load = "v[m][q] = mem[base + i];"

        if is_last and not r2c:
            if c2r:
                store = ("emit(y, p, la, k, float2(v[m][q].x, 0.0f)); "
                         "if (has_b) emit(y, p, lb, k, float2(conj_if(v[m][q]).y, 0.0f));")
            elif twiddle:
                store = (f"const uint e = la.in_add * k; "
                         f"const float2 w = cmul(tw_lo[e % {_TW_SPLIT}u], tw_hi[e / {_TW_SPLIT}u]); "
                         "emit(y, p, la, k, conj_if(cmul(v[m][q], w)));")
            else:
                store = "emit(y, p, la, k, conj_if(v[m][q]));"
        else:
            store = "mem[base + k] = v[m][q];"

        twiddles = ""
        if done > 1:
            twiddles = (f"            for (uint q = 1; q < {r}u; ++q) "
                        f"v[m][q] = cmul(v[m][q], tw[(j % {done}u) * q * {n // (done * r)}u]);\n")
        # Every thread holds its inputs in registers across the barrier, so one
        # threadgroup array serves as both source and destination.
        barrier = "" if is_last and is_first and not r2c else (
            "    threadgroup_barrier(mem_flags::mem_threadgroup"
            + (" | mem_flags::mem_device" if is_first else "") + ");\n")
        src.append(f"""
    {{  // radix {r}, {done} already combined
        float2 v[{per_thread}][{r}];
        for (uint m = 0; m < {per_thread}u; ++m) {{
            const uint j = t + m * {slot_threads}u;
            if (!active || j >= {count}u) continue;
            for (uint q = 0; q < {r}u; ++q) {{ const uint i = j + q * {count}u; {load} }}
{twiddles}            dft{r}(v[m]);
        }}
    {barrier}
        for (uint m = 0; m < {per_thread}u; ++m) {{
            const uint j = t + m * {slot_threads}u;
            if (!active || j >= {count}u) continue;
            const uint k0 = (j / {done}u) * {done * r}u + j % {done}u;
            for (uint q = 0; q < {r}u; ++q) {{ const uint k = k0 + q * {done}u; {store} }}
        }}
    }}
""")
        if not is_last or r2c:
            src.append("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
        done *= r

    if r2c:   # split Z = FFT(a + ib) into the spectra of a and b
        src.append(f"""
    if (active) {{
        for (uint k = t; k < {bins}u; k += {slot_threads}u) {{
            const float2 z = mem[base + k], c = mem[base + (k == 0 ? 0 : {n}u - k)];
            const float2 s = 0.5f * float2(z.x + c.x, z.y - c.y);
            const float2 d = 0.5f * float2(z.x - c.x, z.y + c.y);
            emit(y, p, la, k, conj_if(s));
            if (has_b) emit(y, p, lb, k, conj_if(float2(d.y, -d.x)));
        }}
    }}
""")
    src.append("}\n")
    return "".join(src)


def _chirp_in_source(n: int, m: int, **kw) -> str:
    return _defines(**kw) + _COMMON + f"""
kernel void chirp_in(device const SRC* x [[buffer(0)]], device float2* y [[buffer(1)]],
                     constant Params& p [[buffer(2)]], constant float2* chirp [[buffer(3)]],
                     uint2 g [[thread_position_in_grid]]) {{
    y[g.y * {m}u + g.x] = g.x < {n}u
        ? cmul(conj_if(fetch(x, p, make_line(p, g.y), g.x)), chirp[g.x]) : float2(0.0f);
}}
"""


def _chirp_out_source(m: int, **kw) -> str:
    return _defines(**kw) + _COMMON + f"""
kernel void chirp_out(device const SRC* x [[buffer(0)]], device DST* y [[buffer(1)]],
                      constant Params& p [[buffer(2)]], constant float2* chirp [[buffer(3)]],
                      uint2 g [[thread_position_in_grid]]) {{
    emit(y, p, make_line(p, g.y), g.x, conj_if(cmul(x[g.y * {m}u + g.x], chirp[g.x])));
}}
"""


_SPECTRUM_MUL = """
#include <metal_stdlib>
using namespace metal;
kernel void spectrum_mul(device const float2* x [[buffer(0)]], device float2* y [[buffer(1)]],
                         constant float2* s [[buffer(2)]], uint2 g [[thread_position_in_grid]],
                         uint2 size [[threads_per_grid]]) {
    const uint i = g.y * size.x + g.x;
    const float2 a = x[i], b = s[g.x];
    y[i] = float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
"""

# ---------------------------------------------------------------------------
# Size decomposition
# ---------------------------------------------------------------------------


def _radices(n: int) -> list[int] | None:
    """Radices whose product is n, or None if n has a prime factor above 13."""
    counts = {}
    for f in _PRIMES:
        while n % f == 0:
            counts[f] = counts.get(f, 0) + 1
            n //= f
    if n != 1:
        return None
    twos = counts.pop(2, 0)
    eights, rest = divmod(twos, 3)
    if rest == 1 and eights:          # 4*4 beats 8*2
        out = [8] * (eights - 1) + [4, 4]
    else:
        out = [8] * eights + ([2 ** rest] if rest else [])
    for f in sorted(counts, reverse=True):
        out += [f] * counts[f]
    return out or [1]


def _split(n: int, limit: int) -> tuple[int, int] | None:
    """The most balanced n1 * n2 == n with n1 <= n2 <= limit."""
    if n > limit * limit or _radices(n) is None:
        return None
    for n1 in range(math.isqrt(n), 0, -1):
        if n % n1 == 0:
            return (n1, n // n1) if n // n1 <= limit else None
    return None


def _convolution_length(n: int, limit: int) -> int:
    """Smallest length >= 2n - 1 that needs no further Bluestein step."""
    need = 2 * n - 1
    best = None
    p5 = 1
    while p5 < 2 * need:
        p3 = p5
        while p3 < 2 * need:
            m = p3 * 2 ** max(0, (-(-need // p3) - 1).bit_length())
            if (best is None or m < best) and (m <= limit or _split(m, limit)):
                best = m
            p3 *= 3
        p5 *= 5
    if best is None:
        raise ValueError(f"FFT length {n} is too large for this implementation")
    return best


def _roots(count: int, n: int, step: int = 1) -> np.ndarray:
    """exp(-2 pi i k step / n) for k < count, rounded from float64."""
    return np.exp(-2j * np.pi * (np.arange(count) * step) / n).astype(np.complex64)


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


def _check_indexable(count: int) -> None:
    if count > _MAX_ELEMENTS:
        raise ValueError(f"this FFT needs an array of {count} elements; the limit is 2**32 - 1")


class _Step(NamedTuple):
    pipeline: object
    src: str              # "in", "out", or a key of _Plan.temps
    dst: str
    constants: tuple      # raw _mtlpy.Buffers bound after src and dst
    grid: tuple
    threadgroup: tuple | None


class _Plan:
    """The dispatches for one transform. Cached on the Device, so it must only
    hold raw _mtlpy.Buffers and Pipelines: a Buffer has a strong reference to
    its Device and would keep it alive forever."""

    def __init__(self, device):
        self.steps: list[_Step] = []
        self.temps: dict[str, int] = {}      # name -> complex64 element count
        self._limit = min(_MAX_DIRECT, device.max_threadgroup_memory_length // 8)

    def temp(self, count: int) -> str:
        _check_indexable(count)
        name = f"t{len(self.temps)}"
        self.temps[name] = count
        return name

    def add_axis(self, device, n: int, src: str, dst: str, outer: int, post: int, *,
                 in_len: int, out_len: int, src_t: str = "float2", dst_t: str = "float2",
                 inverse: bool = False, hermitian: bool = False, scale: float = 1.0) -> None:
        """Transforms the middle axis of an (outer, in_len, post) array into
        (outer, out_len, post). src may equal dst if in_len == out_len == n."""
        kw = dict(src_t=src_t, dst_t=dst_t, inverse=inverse, hermitian=hermitian)
        if n <= self._limit and _radices(n) is not None:
            self._add_lines(
                device, n, src, dst, pair=src_t != "float2" or dst_t == "float",
                bins=out_len,
                params=(outer * post, post, post, 1, 1, in_len, out_len, n, scale), **kw)
            return
        split = _split(n, self._limit)
        if split is None:
            self._add_bluestein(device, n, src, dst, outer, post, in_len, out_len, scale, kw)
            return
        # Four-step: view the axis as an (n1, n2) matrix. Transform its
        # columns in place, then its rows into transposed order.
        n1, n2 = split
        mid = self.temp(outer * n * post)
        self._add_lines(
            device, n1, src, mid, twiddle_total=n,
            params=(outer * n2 * post, n2 * post, post, n2, 1, in_len, n, n, 1.0),
            **{**kw, "dst_t": "float2"})
        self._add_lines(
            device, n2, mid, dst,
            params=(outer * n1 * post, post, post, 1, n1, n2, out_len, n, scale),
            **{**kw, "src_t": "float2", "hermitian": False})

    def _add_lines(self, device, n, src, dst, *, params, pair=False, twiddle_total=None,
                   bins=0, **kw):
        radices = _radices(n)
        limit = device.max_threadgroup_memory_length // 8
        slot_threads = -(-n // max(8, max(radices)))
        while True:
            slots = max(1, min(limit // n, 256 // slot_threads))
            threads = -(-slot_threads * slots // 32) * 32
            pipeline = device.compile(
                _line_source(n, radices, slot_threads, slots, pair=pair,
                             twiddle=twiddle_total is not None, bins=bins, **kw), "fft_lines")
            if threads <= pipeline.max_threads_per_threadgroup:
                break
            if slot_threads == 1:
                raise RuntimeError(f"no usable threadgroup size for an FFT of length {n}")
            slot_threads = -(-slot_threads // 2)     # more registers per thread
        tables = [_table(device, _roots(n, n))]
        if twiddle_total is not None:
            tables.append(_table(device, _roots(_TW_SPLIT, twiddle_total)))
            tables.append(_table(device, _roots(-(-twiddle_total // _TW_SPLIT),
                                                twiddle_total, _TW_SPLIT)))
        groups = -(-params[0] // (slots * (2 if pair else 1)))
        self.steps.append(_Step(pipeline, src, dst, (_params(device, params), *tables),
                                (groups * threads,), (threads,)))

    def _add_bluestein(self, device, n, src, dst, outer, post, in_len, out_len, scale, kw):
        m = _convolution_length(n, self._limit)
        lines = outer * post
        # Reduced mod 2n in integers: k*k/n would lose the phase in floats.
        k = np.arange(n, dtype=np.int64)
        chirp = np.exp(-1j * np.pi * (k * k % (2 * n)) / n)
        kernel = np.zeros(m, dtype=np.complex128)
        kernel[:n] = chirp.conj()
        kernel[m - n + 1:] = chirp[1:][::-1].conj()
        spectrum = _table(device, (np.fft.fft(kernel) / m).astype(np.complex64))
        chirp = _table(device, chirp.astype(np.complex64))
        params = _params(device, (lines, post, post, 1, 1, in_len, out_len, n, scale))

        work = self.temp(lines * m)
        self.steps.append(_Step(
            device.compile(_chirp_in_source(n, m, **{**kw, "dst_t": "float2"}), "chirp_in"),
            src, work, (params, chirp), (m, lines), None))
        self.add_axis(device, m, work, work, lines, 1, in_len=m, out_len=m)
        self.steps.append(_Step(device.compile(_SPECTRUM_MUL, "spectrum_mul"),
                                work, work, (spectrum,), (m, lines), None))
        self.add_axis(device, m, work, work, lines, 1, in_len=m, out_len=m, inverse=True)
        self.steps.append(_Step(
            device.compile(_chirp_out_source(m, **{**kw, "src_t": "float2", "hermitian": False}),
                           "chirp_out"),
            work, dst, (params, chirp), (min(n, out_len), lines), None))

    def run(self, x: Buffer, out: Buffer, wait: bool, cb) -> None:
        device = x._device
        buffers = {"in": x, "out": out}
        for name, count in self.temps.items():
            buffers[name] = device.empty(count, _C64, storage=StorageMode.PRIVATE)
        # An uncommitted CommandBuffer is discarded if encoding raises.
        batch = cb if cb is not None else device.command_buffer()
        for s in self.steps:
            constants = [Buffer(raw, np.uint8, (1,), device) for raw in s.constants]
            s.pipeline.run([buffers[s.src], buffers[s.dst], *constants], s.grid,
                           cb=batch, threadgroup=s.threadgroup)
        if cb is None:
            batch.commit(wait)


def _table(device, data: np.ndarray):
    return device.buffer(data)._buf


def _params(device, values: tuple):
    packed = np.array(values[:-1], dtype=np.uint32).tobytes() + np.float32(values[-1]).tobytes()
    return device.buffer(np.frombuffer(packed, dtype=np.uint32))._buf


def _build_plan(device, kind: str, in_shape, lengths, axes, src_t: str, scale: float,
                inverse: bool) -> _Plan:
    plan = _Plan(device)
    last = axes[-1]
    # c2r must finish on the real axis; r2c must start on it.
    order = list(range(len(axes))) if kind == "c2r" else list(range(len(axes)))[::-1]
    final = _out_shape(kind, in_shape, lengths, axes)
    shape, cur = tuple(in_shape), "in"
    _check_indexable(utils.shape_size(shape))
    _check_indexable(utils.shape_size(final))
    for step, i in enumerate(order):
        axis, n = axes[i], lengths[i]
        is_final = step == len(order) - 1
        real_axis = axis == last and i == len(axes) - 1
        out_len = n // 2 + 1 if kind == "r2c" and real_axis else n
        new_shape = shape[:axis] + (out_len,) + shape[axis + 1:]
        if is_final or (new_shape == final and kind != "c2r"):
            dst = "out"           # later axes then run in place
        elif cur.startswith("t") and new_shape == shape:
            dst = cur
        else:
            dst = plan.temp(utils.shape_size(new_shape))
        c2r = kind == "c2r" and real_axis
        plan.add_axis(
            device, n, cur, dst,
            utils.shape_size(shape[:axis]), utils.shape_size(shape[axis + 1:]),
            in_len=shape[axis], out_len=out_len,
            src_t=src_t if cur == "in" else "float2", dst_t="float" if c2r else "float2",
            inverse=inverse, hermitian=c2r, scale=scale if is_final else 1.0)
        shape, cur = new_shape, dst
    return plan


# ---------------------------------------------------------------------------
# Front end
# ---------------------------------------------------------------------------


def _msl_input_type(dtype: np.dtype) -> str:
    if dtype == _C64:
        return "float2"
    try:
        return utils.msl_storage_type(dtype)      # includes 8-bit types
    except TypeError:
        return utils.to_metal(dtype)


def _out_shape(kind, in_shape, lengths, axes) -> tuple[int, ...]:
    shape = list(in_shape)
    for axis, n in zip(axes, lengths):
        shape[axis] = n
    if kind == "r2c":
        shape[axes[-1]] = lengths[-1] // 2 + 1
    return tuple(shape)


def _resolve_axes(x: Buffer, s, axes, kind: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    ndim = len(x.shape)
    if s is not None:
        s = tuple(utils.as_int(n, "FFT length") for n in s)
    if axes is None:
        count = ndim if s is None else len(s)
        axes = tuple(range(-count, 0))
    else:
        axes = tuple(utils.as_int(a, "axis") for a in axes)
    if not axes:
        raise ValueError("an FFT needs at least one axis")
    if s is not None and len(s) != len(axes):
        raise ValueError(f"s {s} and axes {axes} have different lengths")
    resolved = []
    for a in axes:
        if not -ndim <= a < ndim:
            raise ValueError(f"axis {a} is out of bounds for a {ndim}-D Buffer")
        resolved.append(a % ndim)
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"axes {axes} contain a repeated axis")
    if s is None:
        s = [x.shape[a] for a in resolved]
        if kind == "c2r":
            s[-1] = 2 * (s[-1] - 1)
    if any(n < 1 for n in s):
        raise ValueError(f"FFT lengths must be >= 1, got {tuple(s)}")
    return tuple(s), tuple(resolved)


def _transform(kind: str, inverse: bool, x: Buffer, s, axes, norm, out, wait, cb) -> Buffer:
    if not isinstance(x, Buffer):
        raise TypeError(f"x must be a Buffer, got {type(x).__name__}")
    if cb is not None and wait is not _WAIT_UNSET:
        raise ValueError("wait has no effect when cb is given -- use CommandBuffer.commit(wait)")
    wait = True if wait is _WAIT_UNSET else wait
    if kind == "r2c" and x.dtype.kind == "c":
        raise TypeError("rfft needs real input; use fft for complex Buffers")
    src_t = _msl_input_type(x.dtype)
    lengths, axes = _resolve_axes(x, s, axes, kind)
    if norm not in (None, "backward", "ortho", "forward"):
        raise ValueError(f"norm must be 'backward', 'ortho' or 'forward', got {norm!r}")
    total = math.prod(lengths)
    if norm == "ortho":
        scale = 1 / math.sqrt(total)
    else:
        scale = 1 / total if inverse == (norm != "forward") else 1.0

    device = x._device
    if cb is not None and cb._device is not device:
        raise ValueError("cb belongs to a different Device instance than x")
    shape = _out_shape(kind, x.shape, lengths, axes)
    dtype = _F32 if kind == "c2r" else _C64
    key = (kind, inverse, x.shape, lengths, axes, src_t, scale)
    plan = device._fft_plans.get(
        key, lambda: _build_plan(device, kind, x.shape, lengths, axes, src_t, scale, inverse))
    if out is not None:
        _validate_out_buffer(out, shape, dtype, device,
                             disallow_alias=() if kind == "c2c" else (x,))
    else:
        out = device.empty(shape, dtype, storage=x.storage)
    plan.run(x, out, wait, cb)
    return out


def _one(n):
    return None if n is None else (n,)


def fft(x: Buffer, n: int | None = None, axis: int = -1, norm: str | None = None, *,
        out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """Discrete Fourier transform along one axis, as numpy.fft.fft.

    x may be complex64 or any real dtype. n crops or zero-pads the axis. norm
    is "backward" (default), "ortho" or "forward". The result is complex64.

    out= writes into an existing Buffer; it may be x itself if x is complex64
    and its shape doesn't change. wait=False returns before the GPU finishes
    (default True). cb= encodes into a CommandBuffer instead of submitting, and
    can't be combined with wait. These three work the same way in every
    function here."""
    return _transform("c2c", False, x, _one(n), (axis,), norm, out, wait, cb)


def ifft(x: Buffer, n: int | None = None, axis: int = -1, norm: str | None = None, *,
         out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """Inverse of fft(), as numpy.fft.ifft."""
    return _transform("c2c", True, x, _one(n), (axis,), norm, out, wait, cb)


def fft2(x: Buffer, s=None, axes=(-2, -1), norm: str | None = None, *,
         out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """2-D transform over the last two axes, as numpy.fft.fft2."""
    return _transform("c2c", False, x, s, axes, norm, out, wait, cb)


def ifft2(x: Buffer, s=None, axes=(-2, -1), norm: str | None = None, *,
          out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """Inverse of fft2(), as numpy.fft.ifft2."""
    return _transform("c2c", True, x, s, axes, norm, out, wait, cb)


def fftn(x: Buffer, s=None, axes=None, norm: str | None = None, *,
         out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """N-D transform over axes (default: all), as numpy.fft.fftn."""
    return _transform("c2c", False, x, s, axes, norm, out, wait, cb)


def ifftn(x: Buffer, s=None, axes=None, norm: str | None = None, *,
          out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """Inverse of fftn(), as numpy.fft.ifftn."""
    return _transform("c2c", True, x, s, axes, norm, out, wait, cb)


def rfft(x: Buffer, n: int | None = None, axis: int = -1, norm: str | None = None, *,
         out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """Transform of real input, as numpy.fft.rfft: only the n // 2 + 1
    non-redundant bins. Faster than fft(), most of all for n <= 4096."""
    return _transform("r2c", False, x, _one(n), (axis,), norm, out, wait, cb)


def irfft(x: Buffer, n: int | None = None, axis: int = -1, norm: str | None = None, *,
          out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """Inverse of rfft(), as numpy.fft.irfft; the result is float32. n is the
    output length and defaults to 2 * (bins - 1): pass it for odd lengths."""
    return _transform("c2r", True, x, _one(n), (axis,), norm, out, wait, cb)


def rfft2(x: Buffer, s=None, axes=(-2, -1), norm: str | None = None, *,
          out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """2-D transform of real input, as numpy.fft.rfft2."""
    return _transform("r2c", False, x, s, axes, norm, out, wait, cb)


def irfft2(x: Buffer, s=None, axes=(-2, -1), norm: str | None = None, *,
           out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """Inverse of rfft2(), as numpy.fft.irfft2."""
    return _transform("c2r", True, x, s, axes, norm, out, wait, cb)


def rfftn(x: Buffer, s=None, axes=None, norm: str | None = None, *,
          out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """N-D transform of real input, as numpy.fft.rfftn; the last axis in axes
    is the halved one."""
    return _transform("r2c", False, x, s, axes, norm, out, wait, cb)


def irfftn(x: Buffer, s=None, axes=None, norm: str | None = None, *,
           out: Buffer | None = None, wait: bool = _WAIT_UNSET, cb=None) -> Buffer:
    """Inverse of rfftn(), as numpy.fft.irfftn."""
    return _transform("c2r", True, x, s, axes, norm, out, wait, cb)
