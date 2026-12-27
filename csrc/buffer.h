#pragma once
#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>

namespace mtlpy {

class Buffer {
public:
    // storage_mode is a raw MTL::StorageMode value (Shared=0, Managed=1,
    // Private=2 -- see src/mtlpy/utils.py's StorageMode enum, which mirrors
    // these exactly so no translation is needed at the binding boundary).
    // Memoryless (3) isn't accepted: Metal restricts it to render-target
    // textures, not buffers.
    Buffer(MTL::Device* device, size_t size_bytes, uint32_t storage_mode);

    // Wraps an already-allocated MTL::Buffer* (e.g. from MTL::Heap::newBuffer,
    // see Heap::new_buffer() in heap.cpp) -- takes ownership (the destructor
    // below releases it same as the device-allocating constructor above).
    // Callers are responsible for buf being non-null and storage_mode
    // matching its actual storage (Heap::new_buffer() derives both
    // correctly from the heap itself).
    Buffer(MTL::Buffer* buf, size_t size_bytes, uint32_t storage_mode);

    ~Buffer();

    // Only valid when storage_mode() == MTL::StorageModeShared -- throws
    // otherwise, since MTL::Buffer::contents() is nullptr for Private
    // storage, and a Managed buffer's CPU-side copy isn't guaranteed to be
    // in sync with the GPU's without an explicit blit-encoder
    // synchronizeResource() first. Private buffers read via
    // Device::copy_buffer() (Buffer.to_storage()), while Managed buffers
    // synchronize in place via Device::synchronize_buffer() and read through
    // managed_contents_ptr() below. This guard is a C++-level backstop for
    // callers touching _buf directly (throwing std::runtime_error -> Python
    // RuntimeError, while Buffer.__dlpack__ raises BufferError on the public
    // API).
    void*        contents_ptr() const;
    // CPU pointer for a Managed-storage buffer (caller must synchronize GPU->CPU
    // via Device::synchronize_buffer before reading). Throws if not Managed.
    void*        managed_contents_ptr() const;
    // Notifies Metal that CPU wrote [offset, offset + size_bytes) in a Managed
    // buffer (no-op for Shared, throws for Private or out-of-range).
    void         did_modify_range(size_t offset, size_t size_bytes);
    size_t       size_bytes()   const { return size_bytes_; }
    uint32_t     storage_mode() const { return storage_mode_; }
    MTL::Buffer* mtl()          const { return buf_; }

private:
    MTL::Buffer* buf_;
    size_t       size_bytes_;
    uint32_t     storage_mode_;
};

} // namespace mtlpy
