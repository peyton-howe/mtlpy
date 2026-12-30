cmake_minimum_required(VERSION 3.15)

set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS version")

project(mtlpy LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

find_package(Python COMPONENTS Interpreter Development.Module
    OPTIONAL_COMPONENTS Development.SABIModule REQUIRED)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR)
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

set(METAL_CPP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/metal-cpp)

# STABLE_ABI emits a single Python 3.12+ abi3 extension (_mtlpy.abi3.so) when
# built on CPython >= 3.12, and automatically falls back to a version-specific
# module on Python 3.10/3.11 (or free-threaded builds).
nanobind_add_module(_mtlpy STABLE_ABI
    csrc/metal_impl.mm
    csrc/device.cpp
    csrc/pipeline_cache.cpp
    csrc/buffer.cpp
    csrc/texture.cpp
    csrc/heap.cpp
    csrc/sampler.cpp
    csrc/pipeline.cpp
    csrc/command_buffer.cpp
    csrc/queue.cpp
    csrc/event.cpp
    csrc/fence.cpp
    csrc/binary_archive.cpp
    csrc/capture.cpp
    csrc/surface.mm
    csrc/mps/factory.cpp
    csrc/mps/kernels.mm
    csrc/mps/image_op.mm
    csrc/mps/histogram.mm
    csrc/mps/guided_filter.mm
    csrc/mps/matrix.mm
    csrc/bindings.cpp
)

target_include_directories(_mtlpy PRIVATE
    ${METAL_CPP_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(_mtlpy PRIVATE
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework Foundation"
    "-framework QuartzCore"
    "-framework CoreGraphics"
    "-framework AppKit"
)

# Objective-C++ translation units that talk directly to ObjC frameworks
# (CAMetalLayer/NSView in surface.mm, MetalPerformanceShaders in csrc/mps/*.mm)
# use ARC instead of metal-cpp's manual retain/release.
# -Werror=unguarded-availability-new catches any accidental macOS 15/26-only
# framework calls when building on newer Xcode SDKs with deployment target 14.0.
set_source_files_properties(
    csrc/surface.mm
    csrc/mps/kernels.mm
    csrc/mps/image_op.mm
    csrc/mps/histogram.mm
    csrc/mps/guided_filter.mm
    csrc/mps/matrix.mm
    PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-Werror=unguarded-availability-new"
)

install(TARGETS _mtlpy LIBRARY DESTINATION mtlpy)
