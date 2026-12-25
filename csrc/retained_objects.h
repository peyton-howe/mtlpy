#pragma once
#include <Metal/Metal.hpp>
#include <memory>
#include <unordered_set>
#include "pool_guard.h"

namespace mtlpy {

// Holds one +1 reference to each distinct Metal object added, for objects a
// command buffer uses but that Metal doesn't *document* it as retaining:
// MTLFence and MTLEvent. (A retained-references command buffer is only
// documented to hold "objects needed for it to execute". In practice current
// drivers do retain both, so this is a guarantee, not a workaround.)
//
// Deliberately native references rather than Python ones (nb::keep_alive):
// they can be dropped from a command buffer's completion handler, which runs
// on a Metal-owned thread that doesn't hold the GIL. Not thread-safe by
// itself -- callers serialize access.
class RetainedObjects {
public:
    RetainedObjects() = default;
    RetainedObjects(const RetainedObjects&) = delete;
    RetainedObjects& operator=(const RetainedObjects&) = delete;
    RetainedObjects(RetainedObjects&& other) noexcept
        : objects_(std::move(other.objects_)) {
        other.objects_.clear();
    }
    RetainedObjects& operator=(RetainedObjects&& other) noexcept {
        if (this != &other) {
            clear();
            objects_ = std::move(other.objects_);
            other.objects_.clear();
        }
        return *this;
    }
    ~RetainedObjects() { clear(); }

    bool empty() const noexcept { return objects_.empty(); }

    void swap(RetainedObjects& other) noexcept {
        objects_.swap(other.objects_);
    }

    void add(NS::Object* object) {
        if (objects_.insert(object).second)
            object->retain();
    }

    void clear() {
        if (objects_.empty())
            return;
        PoolGuard guard;
        for (auto* object : objects_)
            object->release();
        objects_.clear();
    }

    // Hands every reference held so far to cmd, which drops them once the
    // GPU has finished with it (successfully or not). Must be called before
    // cmd->commit() -- Metal rejects handlers added after that.
    void release_when_completed(MTL::CommandBuffer* cmd) {
        if (objects_.empty())
            return;
        auto held = std::make_shared<RetainedObjects>();
        held->objects_.swap(objects_);
        cmd->addCompletedHandler(MTL::HandlerFunction(
            [held](MTL::CommandBuffer*) { held->clear(); }));
    }

private:
    std::unordered_set<NS::Object*> objects_;
};

} // namespace mtlpy
