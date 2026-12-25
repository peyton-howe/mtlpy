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

    QueueState() {
        // Metal queues allow up to 64 uncompleted command buffers; reserving
        // upfront keeps the active sequence buffer allocation-free on the hot path.
        active_seqs_.reserve(64);
    }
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
    // Must be paired with either finish_async_ok/finish_async from its
    // completion handler, or cancel_async(ticket.seq) if commit() is never
    // reached (e.g. an exception is thrown before commit()).
    AsyncTicket begin_async() {
        std::lock_guard<std::mutex> lock(mutex_);
        const uint64_t seq = ++next_seq_;
        active_seqs_.push_back(seq);
        active_count_.fetch_add(1, std::memory_order_release);
        std::string injected;
        if (has_test_failures_.load(std::memory_order_relaxed) &&
            !pending_test_failures_.empty()) {
            injected = std::move(pending_test_failures_.front());
            pending_test_failures_.pop_front();
            if (pending_test_failures_.empty())
                has_test_failures_.store(false, std::memory_order_relaxed);
        }
        return {seq, std::move(injected)};
    }

    // Undoes begin_async() when an exception prevents cmd->commit().
    void cancel_async(uint64_t seq) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            erase_seq_locked(seq);
            if (waiters_ > 0)
                cv_.notify_all();
        } catch (...) {
        }
    }

    // Fast happy-path completion (no error): avoids std::string construction
    // and only signals cv_ if a thread is actively waiting. Never throws.
    void finish_async_ok(uint64_t seq) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            erase_seq_locked(seq);
            if (waiters_ > 0)
                cv_.notify_all();
        } catch (...) {
        }
    }

    // Called from a wait=False command buffer's completion handler (Metal thread,
    // no GIL) when an error occurred (or when error_msg may be non-empty).
    // Records the first error if error_msg is non-empty, marks `seq` finished,
    // and wakes any waiters in synchronize() or wait_until_seq(). Never throws.
    void finish_async(uint64_t seq, const std::string& error_msg) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_msg.empty() && error_.empty()) {
                error_ = error_msg;
                has_error_.store(true, std::memory_order_release);
            }
            erase_seq_locked(seq);
            if (waiters_ > 0)
                cv_.notify_all();
        } catch (...) {
            // Fallback without allocating so synchronize() can never hang.
            try {
                std::lock_guard<std::mutex> lock(mutex_);
                erase_seq_locked(seq);
                if (waiters_ > 0)
                    cv_.notify_all();
            } catch (...) {
            }
        }
    }

    // Attaches a single combined completion handler (async error capture +
    // optional RetainedObjects release + in-flight tracking) and commits cmd.
    // Overloads avoid per-dispatch std::string construction/copying:
    //   - const char* for static operation literals (run_blit, empty CommandBuffer)
    //   - shared_ptr<const std::string> for precomputed Pipeline kernel names
    //   - std::string for dynamically built multi-kernel CommandBuffer names
    void commit_async(MTL::CommandBuffer* cmd, const char* static_context,
                      RetainedObjects* retained = nullptr) {
        commit_async_impl(cmd, static_context, nullptr, retained);
    }

    void commit_async(MTL::CommandBuffer* cmd, std::shared_ptr<const std::string> dyn_context,
                      RetainedObjects* retained = nullptr) {
        commit_async_impl(cmd, nullptr, std::move(dyn_context), retained);
    }

    void commit_async(MTL::CommandBuffer* cmd, std::string context,
                      RetainedObjects* retained = nullptr) {
        commit_async_impl(cmd, nullptr,
                          std::make_shared<const std::string>(std::move(context)),
                          retained);
    }

    // Returns the highest sequence number currently in flight, or 0 if none.
    // Called right before a wait=True command buffer commits so that after its
    // waitUntilCompleted() returns, we wait ONLY for completion handlers of
    // earlier wait=False work (never for work submitted concurrently after us).
    uint64_t latest_active_seq() const {
        if (active_count_.load(std::memory_order_acquire) == 0)
            return 0;
        std::lock_guard<std::mutex> lock(mutex_);
        return active_empty_locked() ? 0 : active_seqs_.back();
    }

    // Blocks until every wait=False completion handler with seq <= target_seq
    // has finished running. Called after waitUntilCompleted() on a wait=True
    // command buffer so we never race with prior handlers writing error_.
    void wait_until_seq(uint64_t target_seq) {
        if (target_seq == 0)
            return;
        std::unique_lock<std::mutex> lock(mutex_);
        if (active_empty_locked() || active_front_locked() > target_seq)
            return;
        WaiterGuard wg(waiters_);
        cv_.wait(lock, [&] {
            return active_empty_locked() || active_front_locked() > target_seq;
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
            if (!active_empty_locked()) {
                const uint64_t target = active_seqs_.back();
                auto pred = [&] {
                    return active_empty_locked() || active_front_locked() > target;
                };
                WaiterGuard wg(waiters_);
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
        if (waiters_ > 0)
            cv_.notify_all();
    }

    // 2. Arms the next wait=False submission on this queue to report a synthetic
    //    failure inside its real Metal completion handler.
    void fail_next_async_for_testing(const std::string& reason) {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_test_failures_.push_back(reason);
        has_test_failures_.store(true, std::memory_order_relaxed);
    }

private:
    // Single heap payload captured by the completion lambda via shared_ptr
    // (16 bytes -> fits inside libc++ std::function's 24-byte SBO, avoiding
    // both std::function's own heap allocation and a second heap copy when
    // metal-cpp copies the handler into an ObjC block).
    struct AsyncCompletion {
        std::shared_ptr<QueueState>        state;
        uint64_t                           seq = 0;
        const char*                        static_ctx = nullptr;
        std::shared_ptr<const std::string> dyn_ctx;
        std::string                        injected;
        RetainedObjects                    retained;

        std::string context() const {
            if (dyn_ctx)
                return *dyn_ctx;
            return static_ctx ? std::string(static_ctx) : std::string("GPU execution");
        }
    };

    struct WaiterGuard {
        size_t& waiters;
        explicit WaiterGuard(size_t& w) : waiters(w) { ++waiters; }
        ~WaiterGuard() { --waiters; }
    };

    void commit_async_impl(MTL::CommandBuffer* cmd,
                           const char* static_context,
                           std::shared_ptr<const std::string> dyn_context,
                           RetainedObjects* retained) {
        auto completion = std::make_shared<AsyncCompletion>();
        completion->state = shared_from_this();
        completion->static_ctx = static_context;
        completion->dyn_ctx = std::move(dyn_context);
        if (retained && !retained->empty())
            completion->retained.swap(*retained);

        AsyncTicket ticket = begin_async();
        completion->seq = ticket.seq;
        if (!ticket.injected_failure.empty())
            completion->injected = std::move(ticket.injected_failure);

        struct FlightGuard {
            QueueState* state;
            uint64_t    seq;
            bool        active = true;
            ~FlightGuard() {
                if (active)
                    state->cancel_async(seq);
            }
        } flight_guard{this, ticket.seq};

        cmd->addCompletedHandler(MTL::HandlerFunction(
            [c = std::move(completion)](MTL::CommandBuffer* cb) {
                const bool failed = (cb->status() == MTL::CommandBufferStatusError);
                const bool has_injected = !c->injected.empty();
                // Happy path: cb->status() does not autorelease and there are
                // no retained Metal objects to release, so skip PoolGuard and
                // string formatting altogether.
                if (!failed && !has_injected && c->retained.empty()) {
                    c->state->finish_async_ok(c->seq);
                    return;
                }
                PoolGuard pool;
                std::string err_msg;
                try {
                    if (failed) {
                        err_msg = command_buffer_error_message(cb, c->context());
                    } else if (has_injected) {
                        err_msg = c->context() + " failed: " + c->injected;
                    }
                } catch (...) {
                    err_msg = c->context() + " failed: Unknown GPU error";
                }
                c->retained.clear();
                c->state->finish_async(c->seq, err_msg);
            }));

        flight_guard.active = false;
        cmd->commit();
    }

    bool active_empty_locked() const noexcept {
        return active_head_ == active_seqs_.size();
    }

    uint64_t active_front_locked() const noexcept {
        return active_seqs_[active_head_];
    }

    void erase_seq_locked(uint64_t seq) noexcept {
        if (active_empty_locked())
            return;
        // Common case: handlers fire in FIFO commit order, so seq is at front.
        if (active_seqs_[active_head_] == seq) {
            ++active_head_;
            active_count_.fetch_sub(1, std::memory_order_release);
            if (active_head_ == active_seqs_.size()) {
                active_seqs_.clear();
                active_head_ = 0;
            } else if (active_head_ >= 64) {
                active_seqs_.erase(active_seqs_.begin(),
                                   active_seqs_.begin() + static_cast<std::ptrdiff_t>(active_head_));
                active_head_ = 0;
            }
            return;
        }
        auto begin = active_seqs_.begin() + static_cast<std::ptrdiff_t>(active_head_);
        auto it = std::find(begin, active_seqs_.end(), seq);
        if (it != active_seqs_.end()) {
            active_seqs_.erase(it);
            active_count_.fetch_sub(1, std::memory_order_release);
            if (active_head_ == active_seqs_.size()) {
                active_seqs_.clear();
                active_head_ = 0;
            }
        }
    }

    mutable std::mutex      mutex_;
    std::condition_variable cv_;
    size_t                  waiters_ = 0;
    uint64_t                next_seq_ = 0;
    std::vector<uint64_t>   active_seqs_;
    size_t                  active_head_ = 0;
    std::atomic<uint64_t>   active_count_{0};
    std::string             error_;
    std::atomic<bool>       has_error_{false};
    std::atomic<bool>       has_test_failures_{false};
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
