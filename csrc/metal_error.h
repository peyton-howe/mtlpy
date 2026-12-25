#pragma once
#include <Metal/Metal.hpp>
#include <stdexcept>
#include <string>

namespace mtlpy {

// Raised when Metal reports a GPU execution failure (command buffer status
// MTL::CommandBufferStatusError -- e.g. timeout, page fault, out of memory),
// whether detected synchronously on wait=True or asynchronously from a
// wait=False command buffer's completion handler. Subclasses std::runtime_error
// (and Python RuntimeError via bindings.cpp) so existing `except RuntimeError:`
// handlers remain compatible while callers can distinguish GPU faults from
// CPU/API validation errors.
class GPUError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

inline std::string command_buffer_error_message(MTL::CommandBuffer* cmd, const std::string& context) {
    std::string err = cmd->error()
        ? cmd->error()->localizedDescription()->utf8String()
        : "Unknown GPU error";
    return context + " failed: " + err;
}

// Shared by every call site that waits on a command buffer and needs to
// turn a failed GPU execution into a Python-catchable exception: csrc/
// device.cpp's run_blit, Pipeline::run's self-contained path, and
// CommandBuffer::commit.
inline void throw_if_command_buffer_error(MTL::CommandBuffer* cmd, const std::string& context) {
    if (cmd->status() == MTL::CommandBufferStatusError) {
        throw GPUError(command_buffer_error_message(cmd, context));
    }
}

} // namespace mtlpy
