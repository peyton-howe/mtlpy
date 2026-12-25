#pragma once
#include <Metal/Metal.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include "metal_error.h"
#include "pool_guard.h"
#include "retained_objects.h"

namespace mtlpy {

// Per-MTL::CommandQueue asynchronous error & in-flight work tracker.
//
// Owned via std::shared_ptr by the Device (for its default queue) or by a
// secondary Queue, AND captured by value (std::shared_ptr) in every wait=False
// command buffer's completion handler so the handler stays memory-safe even if
// the Device/Queue/Pipeline/CommandBuffer is destroyed before the GPU finishes.
//
// Thread-safety: all methods may be called concurrently from Python threads
// (with the GIL released) and from Metal's completion-handler threads (never
// holding the GIL, never touching Python objects).
class QueueState : public std::enable_shared_from_this<QueueState> {
public:
    struct AsyncTicket {
        uint64_t    seq;
        std::string injected_failure;  // test-only hook; empty in normal operation
    };

    QueueState() = default;
    QueueState(const QueueState&) = delete;
    QueueState& operator=(const QueueState&) = delete;

    ~QueueState() {
        // Fallback warning if the last reference drops with an unreported error
        // (e.g. Device/Queue was destroyed while wait=False work was still in
        // flight and it failed later on a Metal thread, or during late
        // interpreter teardown). Must not touch Python/GIL or throw.
        if (!error_.empty()) {
            std::fprintf(stderr, "mtlpy: unreported async GPU error: %s\n", error_.c_str());
        }
    }

    // Fast lock-free check on entry to every queue operation. When an async
    // error is stored, clears it (so it is reported once) and throws GPUError.
    void throw_if_error() {
        if (!has_error_.load(std::memory_order_acquire))
            return;
        std::string msg;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (error_.empty())
                return;
            msg = std::move(error_);
            error_.clear();
            has_error_.store(false, std::memory_order_release);
        }
        throw GPUError(msg);
    }

    // Atomically steals any unreported error without throwing (used by
    // Device.__del__ / Queue.__del__ to emit a Python RuntimeWarning).
    std::optional<std::string> take_unreported_error() {
        if (!has_error_.load(std::memory_order_acquire))
            return std::nullopt;
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_.empty())
            return std::nullopt;
        std::string msg = std::move(error_);
        error_.clear();
        has_error_.store(false, std::memory_order_release);
        return msg;
    }

    // Registers an about-to-be-committed wait=False command buffer as in flight.
    // Must be paired with either finish_async(ticket.seq, ...) from its
    // completion handler, or cancel_async(ticket.seq) if commit() is never
    // reached (e.g. an exception is thrown before commit()).
    AsyncTicket begin_async() {
        std::lock_guard<std::mutex> lock(mutex_);
        const uint64_t seq = ++next_seq_;
        active_seqs_.push_back(seq);
        active_count_.fetch_add(1, std::memory_order_release);
        std::string injected;
        if (!pending_test_failures_.empty()) {
            injected = std::move(pending_test_failures_.front());
            pending_test_failures_.pop_front();
        }
        return {seq, std::move(injected)};
    }

    // Undoes begin_async() when an exception prevents cmd->commit().
    void cancel_async(uint64_t seq) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            erase_seq_locked(seq);
            cv_.notify_all();
        } catch (...) {
        }
    }

    // Called from a wait=False command buffer's completion handler (Metal thread,
    // no GIL). Records the first error if error_msg is non-empty, marks `seq`
    // finished, and wakes any waiters in synchronize() or wait_until_seq().
    // Never throws.
    void finish_async(uint64_t seq, const std::string& error_msg) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_msg.empty() && error_.empty()) {
                error_ = error_msg;
                has_error_.store(true, std::memory_order_release);
            }
            erase_seq_locked(seq);
            cv_.notify_all();
        } catch (...) {
            // Fallback without allocating so synchronize() can never hang.
            try {
                std::lock_guard<std::mutex> lock(mutex_);
                erase_seq_locked(seq);
                cv_.notify_all();
            } catch (...) {
            }
        }
    }

    // Attaches a single combined completion handler (async error capture +
    // optional RetainedObjects release + in-flight tracking) and commits cmd.
    // Must be called BEFORE cmd->commit(); if attaching the handler throws,
    // the in-flight count is undone cleanly.
    void commit_async(MTL::CommandBuffer* cmd, std::string context,
                      RetainedObjects* retained = nullptr) {
        std::shared_ptr<RetainedObjects> held;
        if (retained && !retained->empty()) {
            held = std::make_shared<RetainedObjects>();
            held->swap(*retained);
        }

        auto state = shared_from_this();
        AsyncTicket ticket = begin_async();

        struct FlightGuard {
            QueueState* state;
            uint64_t    seq;
            bool        active = true;
            ~FlightGuard() {
                if (active)
                    state->cancel_async(seq);
            }
        } flight_guard{this, ticket.seq};

        const uint64_t seq = ticket.seq;
        cmd->addCompletedHandler(MTL::HandlerFunction(
            [state = std::move(state), seq, context = std::move(context),
             injected = std::move(ticket.injected_failure),
             held = std::move(held)](MTL::CommandBuffer* cb) {
                PoolGuard pool;
                std::string err_msg;
                try {
                    if (cb->status() == MTL::CommandBufferStatusError) {
                        err_msg = command_buffer_error_message(cb, context);
                    } else if (!injected.empty()) {
                        err_msg = context + " failed: " + injected;
                    }
                } catch (...) {
                    err_msg = context + " failed: Unknown GPU error";
                }
                if (held)
                    held->clear();
                state->finish_async(seq, err_msg);
            }));

        flight_guard.active = false;
        cmd->commit();
    }

    // Returns the highest sequence number currently in flight, or 0 if none.
    // Called right before a wait=True command buffer commits so that after its
    // waitUntilCompleted() returns, we wait ONLY for completion handlers of
    // earlier wait=False work (never for work submitted concurrently after us).
    uint64_t latest_active_seq() const {
        if (active_count_.load(std::memory_order_acquire) == 0)
            return 0;
        std::lock_guard<std::mutex> lock(mutex_);
        return active_seqs_.empty() ? 0 : active_seqs_.back();
    }

    // Blocks until every wait=False completion handler with seq <= target_seq
    // has finished running. Called after waitUntilCompleted() on a wait=True
    // command buffer so we never race with prior handlers writing error_.
    void wait_until_seq(uint64_t target_seq) {
        if (target_seq == 0)
            return;
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] {
            return active_seqs_.empty() || active_seqs_.front() > target_seq;
        });
    }

    // Blocks until all wait=False work already submitted on this queue has
    // completed (and its completion handlers have run), or timeout_ms elapses.
    // Raises GPUError if any error is stored (even on timeout if an earlier
    // command buffer already failed). Returns true if drained, false on timeout.
    bool synchronize(std::optional<uint64_t> timeout_ms = std::nullopt) {
        bool drained = true;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (!active_seqs_.empty()) {
                const uint64_t target = active_seqs_.back();
                auto pred = [&] {
                    return active_seqs_.empty() || active_seqs_.front() > target;
                };
                if (timeout_ms.has_value()) {
                    drained = cv_.wait_for(
                        lock, std::chrono::milliseconds(*timeout_ms), pred);
                } else {
                    cv_.wait(lock, pred);
                }
            }
        }
        throw_if_error();
        return drained;
    }

    // Test-only hooks:
    // 1. Directly stores a synthetic error as if an async GPU command failed.
    void record_error_for_testing(const std::string& message) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_.empty()) {
            error_ = message;
            has_error_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    // 2. Arms the next wait=False submission on this queue to report a synthetic
    //    failure inside its real Metal completion handler.
    void fail_next_async_for_testing(const std::string& reason) {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_test_failures_.push_back(reason);
    }

private:
    void erase_seq_locked(uint64_t seq) noexcept {
        // Common case: handlers fire in FIFO commit order, so seq is at front().
        if (!active_seqs_.empty() && active_seqs_.front() == seq) {
            active_seqs_.pop_front();
            active_count_.fetch_sub(1, std::memory_order_release);
            return;
        }
        auto it = std::find(active_seqs_.begin(), active_seqs_.end(), seq);
        if (it != active_seqs_.end()) {
            active_seqs_.erase(it);
            active_count_.fetch_sub(1, std::memory_order_release);
        }
    }

    mutable std::mutex      mutex_;
    std::condition_variable cv_;
    uint64_t                next_seq_ = 0;
    std::deque<uint64_t>    active_seqs_;
    std::atomic<uint64_t>   active_count_{0};
    std::string             error_;
    std::atomic<bool>       has_error_{false};
    std::deque<std::string> pending_test_failures_;
};

// Tracks a Device's default QueueState and weak references to all secondary
// QueueStates created from that Device, so SharedEvent::wait() can surface an
// async GPU error from any queue on the Device (including multi-queue chains).
class DeviceQueues {
public:
    explicit DeviceQueues(std::shared_ptr<QueueState> default_queue)
        : default_queue_(std::move(default_queue)) {}

    const std::shared_ptr<QueueState>& default_queue() const noexcept {
        return default_queue_;
    }

    void register_secondary(const std::shared_ptr<QueueState>& q) {
        std::lock_guard<std::mutex> lock(mutex_);
        secondary_.erase(
            std::remove_if(secondary_.begin(), secondary_.end(),
                           [](const std::weak_ptr<QueueState>& w) { return w.expired(); }),
            secondary_.end());
        secondary_.push_back(q);
        has_secondary_.store(true, std::memory_order_release);
    }

    void throw_if_any_error() {
        default_queue_->throw_if_error();
        if (!has_secondary_.load(std::memory_order_acquire))
            return;
        std::vector<std::shared_ptr<QueueState>> live;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto it = secondary_.begin(); it != secondary_.end(); ) {
                if (auto sp = it->lock()) {
                    live.push_back(std::move(sp));
                    ++it;
                } else {
                    it = secondary_.erase(it);
                }
            }
            if (secondary_.empty())
                has_secondary_.store(false, std::memory_order_release);
        }
        for (auto& q : live)
            q->throw_if_error();
    }

private:
    std::shared_ptr<QueueState>            default_queue_;
    std::mutex                             mutex_;
    std::vector<std::weak_ptr<QueueState>> secondary_;
    std::atomic<bool>                      has_secondary_{false};
};

} // namespace mtlpy
