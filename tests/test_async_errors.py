"""Async GPU error reporting, Device/Queue.synchronize(), and GPUError tests.

Uses the test-only QueueState hooks (_inject_error_for_testing and
_fail_next_async_for_testing) to exercise real Metal completion handlers,
in-flight tracking, GIL release, queue isolation, and cleanup warnings without
triggering a real GPU watchdog hang that could freeze the display.
"""
import gc
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import mtlpy
from mtlpy import Device, GPUError, shader


def _add_pipeline(device):
    return device.compile(shader.add_kernel("float"), "add")


def _mul_pipeline(device):
    return device.compile(shader.mul_kernel("float"), "mul")


def _run_isolated(source):
    return subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        timeout=30,
    )


# ---------------------------------------------------------------------------
# GPUError hierarchy
# ---------------------------------------------------------------------------

def test_gpu_error_is_runtime_error_subclass():
    assert issubclass(GPUError, RuntimeError)
    assert "GPUError" in mtlpy.__all__


# ---------------------------------------------------------------------------
# Pipeline.run(wait=False) error propagation
# ---------------------------------------------------------------------------

def test_async_pipeline_failure_raised_on_wait_true(device):
    add = _add_pipeline(device)
    a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))

    device._dev._fail_next_async_for_testing("simulated timeout")
    add.run([a, b, out], 4, wait=False)

    with pytest.raises(GPUError, match=r"Kernel 'add' failed: simulated timeout"):
        add.run([a, b, out], 4, wait=True)

    # Raised once, and the queue stays usable afterwards.
    add.run([a, b, out], 4, wait=True)
    np.testing.assert_allclose(out.contents, [2.0, 2.0, 2.0, 2.0])


def test_async_pipeline_failure_raises_before_submitting_next_wait_false(device):
    add = _add_pipeline(device)
    a = device.buffer(np.ones(4, dtype=np.float32))
    b = device.buffer(np.ones(4, dtype=np.float32))
    out1 = device.buffer(np.zeros(4, dtype=np.float32))
    out2 = device.buffer(np.zeros(4, dtype=np.float32))

    device._dev._fail_next_async_for_testing("simulated page fault")
    add.run([a, b, out1], 4, wait=False)
    # Wait for the failing command buffer's handler to record the error.
    with pytest.raises(GPUError, match=r"Kernel 'add' failed: simulated page fault"):
        device.synchronize()

    # Re-inject so we know the error is already stored before the next wait=False call.
    device._dev._inject_error_for_testing("Kernel 'add' failed: simulated page fault")
    with pytest.raises(GPUError, match=r"Kernel 'add' failed: simulated page fault"):
        add.run([a, b, out2], 4, wait=False)

    # The second dispatch must NOT have been submitted.
    assert device.synchronize() is True
    np.testing.assert_allclose(out2.contents, [0.0, 0.0, 0.0, 0.0])

    # Next call succeeds cleanly.
    add.run([a, b, out2], 4, wait=True)
    np.testing.assert_allclose(out2.contents, [2.0, 2.0, 2.0, 2.0])


def test_async_pipeline_failure_raised_on_synchronize(device):
    add = _add_pipeline(device)
    a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))

    device._dev._fail_next_async_for_testing("simulated OOM")
    add.run([a, b, out], 4, wait=False)

    with pytest.raises(GPUError, match=r"Kernel 'add' failed: simulated OOM"):
        device.synchronize()

    # Error was cleared; subsequent synchronize returns True cleanly.
    assert device.synchronize() is True


def test_multiple_async_failures_report_first_kernel_name(device):
    add = _add_pipeline(device)
    mul = _mul_pipeline(device)
    a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))
    gate = device.shared_event()

    # Hold the queue open until both failing dispatches are submitted.
    blocker = device.command_buffer()
    blocker.wait_for_event(gate, 1)
    blocker.commit(wait=False)

    device._dev._fail_next_async_for_testing("first fault")
    device._dev._fail_next_async_for_testing("second fault")
    add.run([a, b, out], 4, wait=False)
    mul.run([a, b, out], 4, wait=False)

    gate.signal(1)
    with pytest.raises(GPUError, match=r"Kernel 'add' failed: first fault"):
        device.synchronize()

    # Only the first error was stored; queue is clear now.
    assert device.synchronize() is True


def test_wait_true_does_not_race_prior_async_completion_handler(device):
    """Repeatedly gates a failing wait=False dispatch right before a wait=True
    dispatch so waitUntilCompleted() returns while the prior handler is still
    scheduling -- wait_until_seq() must prevent the error from being missed."""
    add = _add_pipeline(device)
    a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))

    for i in range(20):
        gate = device.shared_event()
        blocker = device.command_buffer()
        blocker.wait_for_event(gate, 1)
        blocker.commit(wait=False)

        device._dev._fail_next_async_for_testing(f"race-{i}")
        add.run([a, b, out], 4, wait=False)

        def release(ev=gate):
            time.sleep(0.002)
            ev.signal(1)

        t = threading.Thread(target=release)
        t.start()
        try:
            with pytest.raises(GPUError, match=f"Kernel 'add' failed: race-{i}"):
                add.run([a, b, out], 4, wait=True)
        finally:
            t.join()


# ---------------------------------------------------------------------------
# CommandBuffer.commit(wait=False)
# ---------------------------------------------------------------------------

def test_command_buffer_async_failure_names_kernels(device):
    add = _add_pipeline(device)
    mul = _mul_pipeline(device)
    a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))

    # Single kernel batch
    device._dev._fail_next_async_for_testing("cb single fault")
    cb = device.command_buffer()
    add.run([a, b, out], 4, cb=cb)
    cb.commit(wait=False)
    with pytest.raises(GPUError, match=r"Kernel 'add' failed: cb single fault"):
        device.synchronize()

    # Multi-kernel batch
    device._dev._fail_next_async_for_testing("cb multi fault")
    cb = device.command_buffer()
    add.run([a, b, out], 4, cb=cb)
    mul.run([a, b, out], 4, cb=cb)
    cb.commit(wait=False)
    with pytest.raises(GPUError, match=r"GPU execution \(add, mul\) failed: cb multi fault"):
        device.synchronize()


def test_command_buffer_commit_raises_before_submitting_on_prior_error(device):
    add = _add_pipeline(device)
    a = device.buffer(np.ones(4, dtype=np.float32))
    b = device.buffer(np.ones(4, dtype=np.float32))
    out = device.buffer(np.zeros(4, dtype=np.float32))

    cb = device.command_buffer()
    add.run([a, b, out], 4, cb=cb)

    device._dev._inject_error_for_testing("prior failure")
    with pytest.raises(GPUError, match="prior failure"):
        cb.commit(wait=False)

    # Not submitted!
    assert device.synchronize() is True
    np.testing.assert_allclose(out.contents, [0.0, 0.0, 0.0, 0.0])

    # Because cb was not committed, it can still be committed cleanly now.
    cb.commit(wait=True)
    np.testing.assert_allclose(out.contents, [2.0, 2.0, 2.0, 2.0])


def test_discarded_command_buffer_is_not_counted_in_flight(device):
    add = _add_pipeline(device)
    a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))

    cb = device.command_buffer()
    add.run([a, b, out], 4, cb=cb)
    del cb
    gc.collect()

    t0 = time.perf_counter()
    assert device.synchronize(timeout_ms=500) is True
    assert time.perf_counter() - t0 < 0.2


# ---------------------------------------------------------------------------
# Blits (all 5 run_blit callers)
# ---------------------------------------------------------------------------

def test_blit_async_failures_report_operation_names(device):
    src_buf = device.buffer(np.ones(16, dtype=np.float32))
    dst_buf = device.buffer(np.zeros(16, dtype=np.float32))
    tex1 = device.empty_texture((4, 4), "r32Float")
    tex2 = device.empty_texture((4, 4), "r32Float")

    cases = [
        ("GPU buffer-to-buffer copy", lambda: device.copy_buffer(src_buf, dst_buf, wait=False)),
        ("GPU blit upload",           lambda: device.blit_upload_texture(src_buf, tex1, wait=False)),
        ("GPU blit download",         lambda: device.blit_download_texture(tex1, dst_buf, wait=False)),
        ("GPU texture-to-texture copy", lambda: tex1.copy_to(tex2, wait=False)),
        ("GPU texture optimization",  lambda: tex1.optimize_for_gpu_access(wait=False)),
    ]

    for expected_op, submit in cases:
        device._dev._fail_next_async_for_testing("blit fault")
        submit()
        with pytest.raises(GPUError, match=f"{expected_op} failed: blit fault"):
            device.synchronize()

    # Stored error also raises BEFORE submitting a subsequent blit.
    dst_buf.contents[:] = 0.0
    device._dev._inject_error_for_testing("prior blit fault")
    with pytest.raises(GPUError, match="prior blit fault"):
        device.copy_buffer(src_buf, dst_buf, wait=False)
    assert device.synchronize() is True
    np.testing.assert_allclose(dst_buf.contents, np.zeros(16, dtype=np.float32))


# ---------------------------------------------------------------------------
# Queue isolation & Queue.synchronize()
# ---------------------------------------------------------------------------

def test_queue_error_isolation(device):
    add = _add_pipeline(device)
    a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))
    q1 = device.queue()
    q2 = device.queue()

    # Fail on q1; neither default queue nor q2 should see it.
    q1._queue._fail_next_async_for_testing("q1 fault")
    cb1 = device.command_buffer(queue=q1)
    add.run([a, b, out], 4, cb=cb1)
    cb1.commit(wait=False)

    # Wait briefly or sync via default/q2 — neither should raise.
    assert device.synchronize() is True
    assert q2.synchronize() is True
    add.run([a, b, out], 4, wait=True)

    # q1.synchronize() raises q1's error and clears it.
    with pytest.raises(GPUError, match=r"Kernel 'add' failed: q1 fault"):
        q1.synchronize()
    assert q1.synchronize() is True

    # Conversely, an error on the default queue does not affect q1.
    device._dev._inject_error_for_testing("default fault")
    cb1 = device.command_buffer(queue=q1)
    add.run([a, b, out], 4, cb=cb1)
    cb1.commit(wait=True)
    assert q1.synchronize() is True
    with pytest.raises(GPUError, match="default fault"):
        device.synchronize()


# ---------------------------------------------------------------------------
# SharedEvent.wait() error reporting
# ---------------------------------------------------------------------------

def test_shared_event_wait_raises_on_already_stored_error(device):
    ev = device.shared_event()
    device._dev._inject_error_for_testing("already failed")

    t0 = time.perf_counter()
    with pytest.raises(GPUError, match="already failed"):
        ev.wait(1, timeout_ms=5000)
    assert time.perf_counter() - t0 < 1.0


@pytest.mark.parametrize("use_secondary_queue", [False, True])
def test_shared_event_wait_raises_when_async_work_fails_mid_wait(device, use_secondary_queue):
    add = _add_pipeline(device)
    a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))
    gate = device.shared_event()
    done = device.shared_event()

    q = device.queue() if use_secondary_queue else None
    cb = device.command_buffer(queue=q)
    cb.wait_for_event(gate, 1)
    add.run([a, b, out], 4, cb=cb)
    # Intentionally do NOT signal `done`: simulate a failed command buffer that
    # never reaches its signal_event.
    if q is not None:
        q._queue._fail_next_async_for_testing("mid-wait failure")
    else:
        device._dev._fail_next_async_for_testing("mid-wait failure")
    cb.commit(wait=False)

    def unblock():
        time.sleep(0.03)
        gate.signal(1)

    t = threading.Thread(target=unblock)
    t.start()
    t0 = time.perf_counter()
    try:
        with pytest.raises(GPUError, match=r"Kernel 'add' failed: mid-wait failure"):
            done.wait(1, timeout_ms=5000)
        # Should wake up promptly via sliced polling, not stall for 5s.
        assert time.perf_counter() - t0 < 1.0
    finally:
        t.join()


def test_shared_event_wait_timeout_without_error_returns_false(device):
    ev = device.shared_event()
    assert ev.wait(1, timeout_ms=30) is False


# ---------------------------------------------------------------------------
# synchronize() behavior: empty, GIL release, timeout, concurrent wait=True
# ---------------------------------------------------------------------------

def test_synchronize_empty_returns_immediately(device):
    t0 = time.perf_counter()
    assert device.synchronize() is True
    assert device.queue().synchronize() is True
    assert time.perf_counter() - t0 < 0.1


def test_synchronize_releases_gil_while_blocking(device):
    add = _add_pipeline(device)
    a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))
    gate = device.shared_event()

    cb = device.command_buffer()
    cb.wait_for_event(gate, 1)
    add.run([a, b, out], 4, cb=cb)
    cb.commit(wait=False)

    ticks = 0
    stop = threading.Event()

    def worker():
        nonlocal ticks
        t_end = time.perf_counter() + 0.05
        while time.perf_counter() < t_end and not stop.is_set():
            ticks += 1
        gate.signal(1)

    t = threading.Thread(target=worker)
    t.start()
    try:
        assert device.synchronize() is True
    finally:
        stop.set()
        t.join()

    assert ticks > 100
    np.testing.assert_allclose(out.contents, [2.0, 2.0, 2.0, 2.0])


def test_synchronize_timeout_returns_false_when_blocked(device):
    gate = device.shared_event()
    cb = device.command_buffer()
    cb.wait_for_event(gate, 1)
    cb.commit(wait=False)
    try:
        assert device.synchronize(timeout_ms=30) is False
    finally:
        gate.signal(1)
    assert device.synchronize(timeout_ms=2000) is True


def test_synchronize_rejects_negative_timeout(device):
    with pytest.raises(ValueError, match="timeout_ms"):
        device.synchronize(timeout_ms=-1)
    with pytest.raises(ValueError, match="timeout_ms"):
        device.queue().synchronize(timeout_ms=-1)


def test_wait_true_does_not_deadlock_on_later_gated_async_work(device):
    """A wait=True dispatch must only wait for completion handlers of earlier
    wait=False work, NOT for gated wait=False work submitted after it."""
    add = _add_pipeline(device)
    a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))
    gate1 = device.shared_event()
    gate2 = device.shared_event()

    # Earlier async work (will finish once gate1 is signaled).
    cb1 = device.command_buffer()
    cb1.wait_for_event(gate1, 1)
    cb1.commit(wait=False)

    done = threading.Event()
    errors = []

    def run_waited():
        try:
            add.run([a, b, out], 4, wait=True)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
        finally:
            done.set()

    t = threading.Thread(target=run_waited)
    t.start()
    time.sleep(0.02)

    # Submit a LATER gated async CB while run_waited is waiting on Metal.
    cb2 = device.command_buffer()
    cb2.wait_for_event(gate2, 1)
    cb2.commit(wait=False)

    try:
        gate1.signal(1)
        assert done.wait(timeout=2.0), "wait=True deadlocked on later gated async work"
        assert not errors, errors
    finally:
        gate2.signal(1)
        t.join()
        device.synchronize()


# ---------------------------------------------------------------------------
# Lifetime & unreported error cleanup warnings
# ---------------------------------------------------------------------------

def test_unreported_error_warns_on_device_and_queue_cleanup():
    d = Device(cache_path=False)
    d._dev._inject_error_for_testing("forgotten device error")
    with pytest.warns(RuntimeWarning, match="Unreported async GPU error: forgotten device error"):
        del d
        gc.collect()

    d2 = Device(cache_path=False)
    q = d2.queue()
    q._queue._inject_error_for_testing("forgotten queue error")
    with pytest.warns(RuntimeWarning, match="Unreported async GPU error: forgotten queue error"):
        del q
        gc.collect()


def test_dropping_device_with_work_in_flight_does_not_crash():
    proc = _run_isolated("""
import gc, time, weakref, mtlpy, numpy as np
from mtlpy import shader

device = mtlpy.Device(cache_path=False)
signaler_device = mtlpy.Device(cache_path=False)
add = device.compile(shader.add_kernel("float"), "add")
a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))
gate = device.shared_event()
remote_gate = signaler_device.import_shared_event(gate.export_handle())

cb = device.command_buffer()
cb.wait_for_event(gate, 1)
add.run([a, b, out], 4, cb=cb)
cb.commit(wait=False)

for _ in range(10):
    add.run([a, b, out], 4, wait=False)

# Drop Device and every object referencing it while work is genuinely in flight.
ref = weakref.ref(device)
del cb, add, a, b, out, gate, device
gc.collect()
assert ref() is None, "Device was still alive before unblocking GPU"

remote_gate.signal(1)
time.sleep(0.1)
""")
    assert proc.returncode == 0, proc.stderr


def test_dropping_device_with_failing_work_in_flight_warns_to_stderr():
    proc = _run_isolated("""
import gc, time, weakref, mtlpy, numpy as np
from mtlpy import shader

device = mtlpy.Device(cache_path=False)
signaler_device = mtlpy.Device(cache_path=False)
add = device.compile(shader.add_kernel("float"), "add")
a, b, out = (device.buffer(np.ones(4, dtype=np.float32)) for _ in range(3))
gate = device.shared_event()
remote_gate = signaler_device.import_shared_event(gate.export_handle())

cb = device.command_buffer()
cb.wait_for_event(gate, 1)
add.run([a, b, out], 4, cb=cb)
device._dev._fail_next_async_for_testing("late failure after drop")
cb.commit(wait=False)

ref = weakref.ref(device)
del cb, add, a, b, out, gate, device
gc.collect()
assert ref() is None, "Device was still alive before unblocking GPU"

remote_gate.signal(1)
time.sleep(0.15)
""")
    assert proc.returncode == 0, proc.stderr
    assert "unreported async GPU error: Kernel 'add' failed: late failure after drop" in proc.stderr


# ---------------------------------------------------------------------------
# Multi-threaded stress test
# ---------------------------------------------------------------------------

def test_multithreaded_async_submissions_no_lost_errors_or_deadlock(device):
    add = _add_pipeline(device)
    a, b = (device.buffer(np.ones(64, dtype=np.float32)) for _ in range(2))
    outs = [device.buffer(np.zeros(64, dtype=np.float32)) for _ in range(4)]

    caught_gpu_errors = []
    unexpected_errors = []
    lock = threading.Lock()

    # Inject a handful of async failures while 4 threads submit concurrently.
    for i in range(4):
        device._dev._fail_next_async_for_testing(f"mt-fault-{i}")

    def worker(idx):
        try:
            for _ in range(30):
                try:
                    add.run([a, b, outs[idx]], 64, wait=False)
                except GPUError as e:
                    with lock:
                        caught_gpu_errors.append(str(e))
        except Exception as e:  # noqa: BLE001
            with lock:
                unexpected_errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    try:
        device.synchronize()
    except GPUError as e:
        caught_gpu_errors.append(str(e))

    assert not unexpected_errors, unexpected_errors
    assert len(caught_gpu_errors) >= 1
    assert all("Kernel 'add' failed: mt-fault-" in m for m in caught_gpu_errors)
    # Queue is clean and usable afterwards.
    assert device.synchronize() is True
    add.run([a, b, outs[0]], 64, wait=True)
    np.testing.assert_allclose(outs[0].contents, np.full(64, 2.0))
