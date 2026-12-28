from __future__ import annotations

from collections.abc import Mapping
import operator
import weakref

from .sync import Event, Fence

# Sentinel distinguishing "wait not passed" from "wait=True passed explicitly"
# -- needed because True is also wait's own default, so a plain `wait: bool =
# True` parameter can't tell the two apart. See Pipeline.run's cb/wait check.
_WAIT_UNSET = object()


def _pad_dims(spec) -> list[int]:
    """Expands an int or a 1-to-3-element size sequence to a 3-element list,
    padding missing trailing dims with 1 -- shared convention for both grid
    and threadgroup in Pipeline.run."""
    if isinstance(spec, int):
        spec = [spec]
    return list(spec) + [1] * (3 - len(spec))


def _as_int_nonbool(value, role: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{role} must be an int, not bool")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{role} must be an int, got {type(value).__name__}") from None


def _normalize_threadgroup_memory(spec) -> list[tuple[int, int]]:
    """Normalizes Pipeline.run(..., threadgroup_memory=...) into a list of
    (index, length_bytes) pairs. Accepts:
      - None: no dynamic threadgroup memory
      - int (or integer-like via __index__): single binding at [[threadgroup(0)]]
      - list/tuple of ints: positional bindings at indices 0, 1, ...
      - dict/Mapping of {index: length_bytes}: explicit binding slots."""
    if spec is None:
        return []
    if isinstance(spec, bool):
        raise TypeError("threadgroup_memory must be an int, sequence of ints, or {index: bytes} mapping, not bool")
    if isinstance(spec, Mapping):
        pairs = []
        for idx, length in spec.items():
            pairs.append((
                _as_int_nonbool(idx, "threadgroup_memory index"),
                _as_int_nonbool(length, "threadgroup_memory length"),
            ))
        pairs.sort(key=lambda p: p[0])
    elif isinstance(spec, (list, tuple)):
        pairs = [
            (idx, _as_int_nonbool(length, f"threadgroup_memory length at index {idx}"))
            for idx, length in enumerate(spec)
        ]
    else:
        try:
            pairs = [(0, operator.index(spec))]
        except TypeError:
            raise TypeError(
                "threadgroup_memory must be None, an int, a sequence of ints, or a "
                f"{{index: bytes}} mapping, got {type(spec).__name__}"
            ) from None

    for idx, length in pairs:
        if idx < 0 or idx >= 31:
            raise ValueError(f"threadgroup_memory index must be in [0, 30], got {idx}")
        if length <= 0 or length % 16 != 0:
            raise ValueError(
                f"threadgroup_memory length at index {idx} must be a positive multiple of "
                f"16 bytes, got {length} (Metal requires 16-byte alignment; round up with "
                "((n + 15) // 16) * 16)"
            )
        if length > 0xFFFFFFFFFFFFFFFF:
            raise ValueError(
                f"threadgroup_memory length at index {idx} ({length} bytes) exceeds "
                "device max_threadgroup_memory_length"
            )
    return pairs


class Pipeline:
    def __init__(self, _pipeline, device):
        self._pipeline = _pipeline  # _mtlpy.Pipeline
        # A weakref, not a plain strong reference: Device.buffer_from_texture()
        # caches compiled Pipelines internally (Device._texture_to_buffer_pipelines),
        # and a strong Pipeline -> Device reference here would close a cycle
        # -- Device -> that cache dict -> Pipeline -> Device -- which pure
        # refcounting can never break on its own. Confirmed by testing: with
        # a strong reference, a Device used for even one buffer_from_texture()
        # call was NOT freed by a plain `del device`; it took an explicit
        # gc.collect() (or however long CPython's own cyclic collector took
        # to eventually run, unlike this library's usual instant-on-last-ref
        # teardown -- see e.g. Heap.used_size's docstring) to actually
        # release the underlying MTL::Device/MTL::CommandQueue/compiled
        # pipelines. A dead weakref (Device already collected) is only
        # reachable if the caller drops every reference to their own Device
        # while still directly holding this Pipeline -- an unusual pattern,
        # handled conservatively below by treating it as "different device"
        # (a clear ValueError) rather than silently skipping validation.
        self._device_ref = weakref.ref(device)

    @property
    def _device(self):
        return self._device_ref()

    def run(self, buffers: list, grid, wait=_WAIT_UNSET,
            textures: list | None = None, samplers: list | None = None,
            cb: "CommandBuffer | None" = None, threadgroup=None,
            wait_fences: list[Fence] | None = None,
            signal_fences: list[Fence] | None = None,
            threadgroup_memory: int | list[int] | tuple[int, ...] | Mapping[int, int] | None = None
            ) -> tuple[float, float]:
        """Returns (gpu_start, gpu_end) in seconds -- pure device-side
        execution time for this dispatch (MTLCommandBuffer's GPUStartTime/
        GPUEndTime), excluding CPU-side encoding/dispatch overhead. Only
        meaningful when wait=True and cb is None; (0.0, 0.0) when wait=False,
        or whenever cb is given (see CommandBuffer -- once dispatches share a
        command buffer, only CommandBuffer.commit()'s combined timing is
        meaningful, not any individual dispatch's).

        cb batches this dispatch into an existing CommandBuffer (see
        Device.command_buffer()) instead of submitting its own command
        buffer; the CommandBuffer's own .commit(wait) controls waiting,
        once, after every dispatch you want batched together has been
        encoded into it. wait has no meaning in that case, so passing it
        explicitly alongside cb raises ValueError instead of silently
        ignoring it -- a caller who adds cb=cb to an existing wait=True (or
        wait=False) call site should have to notice wait no longer does
        anything, not have it silently stop applying.

        threadgroup optionally overrides the threads-per-threadgroup size
        Metal would otherwise pick automatically (an int, or a 1-to-3-element
        sequence -- missing trailing dims are padded with 1, same convention
        as grid). Useful when a kernel's correctness or performance depends
        on a specific threadgroup shape, e.g. one matching a
        threadgroup-memory tile size. Must satisfy both of Metal's own
        constraints or this raises: total threads (w*h*d) <=
        max_threads_per_threadgroup, and a multiple of
        thread_execution_width. Leave as None (the default) to keep the
        existing auto-computed size. Applies whether or not cb is given.

        wait_fences/signal_fences (both default None, treated as empty)
        wait-for/update the given Fences immediately before/after this
        dispatch's work inside its compute encoder -- see Fence's class
        docstring for what this does and doesn't guarantee (in particular:
        it only orders dispatches on the same MTL::CommandQueue -- see
        Device.event()/.shared_event() for ordering across Queues). Applies
        whether or not cb is given.

        threadgroup_memory (default None) sets dynamic threadgroup (shared)
        memory lengths for [[threadgroup(n)]] kernel arguments: pass an int
        for slot 0, a list/tuple of ints for slots 0..k-1, or a {index: bytes}
        dict for sparse slots. Each length must be a positive multiple of 16
        bytes, and static_threadgroup_memory_length + sum(lengths) must not
        exceed device.max_threadgroup_memory_length. Reflection enforces
        minimum sizes for fixed-size threadgroup references/structs, while
        sizing raw pointer arguments (e.g. `threadgroup float*`) is the
        caller's responsibility. Applies whether or not cb is given (resetting
        slots after each batched dispatch so later dispatches in the same
        CommandBuffer don't inherit stale lengths).

        Error reporting: if an earlier wait=False dispatch, blit, or present on
        this Device's default queue failed on the GPU, a self-contained run()
        (cb=None) raises GPUError before submitting new work (and clears the
        stored error so it is raised once). With wait=True, it also waits for
        prior async completion handlers before returning, so a chain of
        wait=False dispatches ending in one wait=True surfaces any earlier
        failure on that call."""
        if cb is not None and wait is not _WAIT_UNSET:
            raise ValueError(
                "wait has no effect when cb is given -- control waiting via "
                "CommandBuffer.commit(wait) once, after every dispatch you want "
                "batched together has been encoded, not per-dispatch"
            )
        try:
            for fence in (*(wait_fences or ()), *(signal_fences or ())):
                if fence._device is not self._device:
                    raise ValueError(
                        "Fence belongs to a different Device instance -- Metal does not "
                        "allow sharing resources across MTLDevice objects"
                    )
            wait = True if wait is _WAIT_UNSET else wait
            grid = _pad_dims(grid)
            tg = _pad_dims(threadgroup) if threadgroup is not None else None
            tg_mem = _normalize_threadgroup_memory(threadgroup_memory)
        except Exception:
            if cb is not None:
                cb._cb._mark_failed()
            raise
        return self._pipeline.run(
            [b._buf for b in buffers],
            [t._tex for t in (textures or [])],
            [s._sampler for s in (samplers or [])],
            grid,
            wait,
            cb._cb if cb is not None else None,
            tg,
            [f._fence for f in (wait_fences or [])],
            [f._fence for f in (signal_fences or [])],
            tg_mem,
        )

    @property
    def thread_execution_width(self) -> int:
        return self._pipeline.thread_execution_width()

    @property
    def max_threads_per_threadgroup(self) -> int:
        return self._pipeline.max_threads_per_threadgroup()

    @property
    def static_threadgroup_memory_length(self) -> int:
        """Static threadgroup (shared) memory in bytes declared inside this
        kernel's body. Combined with any dynamic threadgroup_memory passed to
        run(), total usage must not exceed device.max_threadgroup_memory_length."""
        return self._pipeline.static_threadgroup_memory_length()


class CommandBuffer:
    """Batches multiple Pipeline.run() dispatches into one MTLCommandBuffer
    submission, instead of each dispatch paying its own command-buffer-
    create + commit + waitUntilCompleted round trip -- see
    Device.command_buffer(). Used as a context manager: dispatches encoded
    into it (via Pipeline.run(..., cb=cb)) inside the `with` block are all
    submitted together when the block exits.

        with device.command_buffer() as cb:
            pipeline1.run(bufs1, grid1, cb=cb)
            pipeline2.run(bufs2, grid2, cb=cb)
        # one submit, one wait, covering both dispatches

    If the `with` block raises, __exit__ does *not* commit -- partially
    encoded work is discarded rather than submitted, matching what you'd
    want from a failed batch (the same reasoning a database transaction
    context manager rolls back on exception instead of committing a partial
    write). That guarantee also holds without the context manager: if any
    Pipeline.run(cb=cb) call raises (e.g. an unbound-argument error), this
    CommandBuffer is marked failed at the C++ layer, and commit() -- however
    you reach it -- then raises too instead of silently submitting whatever
    was successfully encoded before the failure.

    wait_for_event()/signal_event() splice a GPU-side wait/signal into this
    batch's command stream, ordering it against other CommandBuffers --
    including ones on a different Device.queue() -- see Event's class
    docstring."""

    def __init__(self, _cb, device):
        self._cb        = _cb    # _mtlpy.CommandBuffer
        # weakref, not a plain strong reference -- same cycle-avoidance
        # reasoning as Pipeline._device_ref (see its comment): Device
        # doesn't currently cache CommandBuffers back the way it does
        # Pipelines, but there's no reason for this class to rely on that
        # staying true.
        self._device_ref = weakref.ref(device)
        self._committed = False

    @property
    def _device(self):
        return self._device_ref()

    def __enter__(self) -> "CommandBuffer":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is None and not self._cb.committed:
            self.commit()

    def wait_for_event(self, event: Event, value: int) -> None:
        """Splices a command-buffer-level wait into this batch: nothing
        encoded into this CommandBuffer *after* this call (via
        Pipeline.run(..., cb=cb), or a later wait_for_event()/signal_event())
        starts on the GPU until event reaches value -- work encoded *before*
        this call is unaffected. See Event's class docstring for the
        producer/consumer pattern this is half of."""
        if event._device is not self._device:
            raise ValueError(
                "Event belongs to a different Device instance -- Metal does not "
                "allow sharing resources across MTLDevice objects"
            )
        self._cb.encode_wait_for_event(event._event, value)

    def signal_event(self, event: Event, value: int) -> None:
        """The producer side of wait_for_event(): signals event to value
        once every dispatch encoded into this CommandBuffer *before* this
        call has completed on the GPU."""
        if event._device is not self._device:
            raise ValueError(
                "Event belongs to a different Device instance -- Metal does not "
                "allow sharing resources across MTLDevice objects"
            )
        self._cb.encode_signal_event(event._event, value)

    def commit(self, wait: bool = True) -> tuple[float, float]:
        """Ends encoding and submits every dispatch encoded into this
        CommandBuffer so far. Returns (gpu_start, gpu_end) in seconds --
        combined device-side execution time across every batched dispatch,
        not per-dispatch -- when wait=True; (0.0, 0.0) otherwise. Raises
        RuntimeError if called more than once (including implicitly, via the
        context manager's __exit__), or if a dispatch encoded into this
        CommandBuffer previously failed (see the class docstring).

        Error reporting: if an earlier wait=False submission on this queue
        failed on the GPU, commit() raises GPUError before submitting this
        CommandBuffer (and clears the stored error so it is raised once). With
        wait=True, it also drains prior async completion handlers on this
        queue and raises GPUError if any earlier work or this batch failed."""
        if self._cb.committed:
            raise RuntimeError("CommandBuffer already committed")
        result = self._cb.commit(wait)
        self._committed = True
        return result
