#include "pipeline_cache.h"
#include "pool_guard.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

namespace mtlpy {

namespace {

namespace fs = std::filesystem;

// Where compiled pipelines are persisted so a fresh Python process doesn't
// pay full shader-compile latency again. Best-effort: if $HOME isn't set or
// the directory can't be created, callers just don't get cross-process
// caching (see PipelineCache::PipelineCache).
std::string default_archive_path() {
    const char* home = std::getenv("HOME");
    fs::path dir = home ? fs::path(home) / "Library" / "Caches" / "mtlpy"
                         : fs::temp_directory_path() / "mtlpy";

    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec)
        return "";

    return (dir / "pipelines.metallib").string();
}

NS::URL* url_for(const std::string& path) {
    return NS::URL::fileURLWithPath(
        NS::String::string(path.c_str(), NS::UTF8StringEncoding));
}

template <typename T>
struct ReleaseGuard {
    T* ptr = nullptr;
    ReleaseGuard() = default;
    explicit ReleaseGuard(T* p) : ptr(p) {}
    ReleaseGuard(const ReleaseGuard&) = delete;
    ReleaseGuard& operator=(const ReleaseGuard&) = delete;
    ~ReleaseGuard() {
        if (ptr)
            ptr->release();
    }
    T* release_ownership() {
        T* p = ptr;
        ptr = nullptr;
        return p;
    }
};

struct ConstantTypeInfo {
    const char* name;
    enum class Base { Bool, Signed, Unsigned, Float, Half } base;
    uint32_t    lanes;
    size_t      elem_bytes;
    int64_t     min_i;
    uint64_t    max_u;
};

const ConstantTypeInfo* describe_constant_type(MTL::DataType dt) {
    using B = ConstantTypeInfo::Base;
    switch (dt) {
        case MTL::DataTypeBool:   { static constexpr ConstantTypeInfo t{"bool",   B::Bool, 1, 1, 0, 1}; return &t; }
        case MTL::DataTypeBool2:  { static constexpr ConstantTypeInfo t{"bool2",  B::Bool, 2, 1, 0, 1}; return &t; }
        case MTL::DataTypeBool3:  { static constexpr ConstantTypeInfo t{"bool3",  B::Bool, 3, 1, 0, 1}; return &t; }
        case MTL::DataTypeBool4:  { static constexpr ConstantTypeInfo t{"bool4",  B::Bool, 4, 1, 0, 1}; return &t; }

        case MTL::DataTypeChar:   { static constexpr ConstantTypeInfo t{"char",   B::Signed, 1, 1, -128, 127}; return &t; }
        case MTL::DataTypeChar2:  { static constexpr ConstantTypeInfo t{"char2",  B::Signed, 2, 1, -128, 127}; return &t; }
        case MTL::DataTypeChar3:  { static constexpr ConstantTypeInfo t{"char3",  B::Signed, 3, 1, -128, 127}; return &t; }
        case MTL::DataTypeChar4:  { static constexpr ConstantTypeInfo t{"char4",  B::Signed, 4, 1, -128, 127}; return &t; }

        case MTL::DataTypeUChar:  { static constexpr ConstantTypeInfo t{"uchar",  B::Unsigned, 1, 1, 0, 255}; return &t; }
        case MTL::DataTypeUChar2: { static constexpr ConstantTypeInfo t{"uchar2", B::Unsigned, 2, 1, 0, 255}; return &t; }
        case MTL::DataTypeUChar3: { static constexpr ConstantTypeInfo t{"uchar3", B::Unsigned, 3, 1, 0, 255}; return &t; }
        case MTL::DataTypeUChar4: { static constexpr ConstantTypeInfo t{"uchar4", B::Unsigned, 4, 1, 0, 255}; return &t; }

        case MTL::DataTypeShort:  { static constexpr ConstantTypeInfo t{"short",  B::Signed, 1, 2, -32768, 32767}; return &t; }
        case MTL::DataTypeShort2: { static constexpr ConstantTypeInfo t{"short2", B::Signed, 2, 2, -32768, 32767}; return &t; }
        case MTL::DataTypeShort3: { static constexpr ConstantTypeInfo t{"short3", B::Signed, 3, 2, -32768, 32767}; return &t; }
        case MTL::DataTypeShort4: { static constexpr ConstantTypeInfo t{"short4", B::Signed, 4, 2, -32768, 32767}; return &t; }

        case MTL::DataTypeUShort:  { static constexpr ConstantTypeInfo t{"ushort",  B::Unsigned, 1, 2, 0, 65535}; return &t; }
        case MTL::DataTypeUShort2: { static constexpr ConstantTypeInfo t{"ushort2", B::Unsigned, 2, 2, 0, 65535}; return &t; }
        case MTL::DataTypeUShort3: { static constexpr ConstantTypeInfo t{"ushort3", B::Unsigned, 3, 2, 0, 65535}; return &t; }
        case MTL::DataTypeUShort4: { static constexpr ConstantTypeInfo t{"ushort4", B::Unsigned, 4, 2, 0, 65535}; return &t; }

        case MTL::DataTypeInt:  { static constexpr ConstantTypeInfo t{"int",  B::Signed, 1, 4, INT32_MIN, INT32_MAX}; return &t; }
        case MTL::DataTypeInt2: { static constexpr ConstantTypeInfo t{"int2", B::Signed, 2, 4, INT32_MIN, INT32_MAX}; return &t; }
        case MTL::DataTypeInt3: { static constexpr ConstantTypeInfo t{"int3", B::Signed, 3, 4, INT32_MIN, INT32_MAX}; return &t; }
        case MTL::DataTypeInt4: { static constexpr ConstantTypeInfo t{"int4", B::Signed, 4, 4, INT32_MIN, INT32_MAX}; return &t; }

        case MTL::DataTypeUInt:  { static constexpr ConstantTypeInfo t{"uint",  B::Unsigned, 1, 4, 0, UINT32_MAX}; return &t; }
        case MTL::DataTypeUInt2: { static constexpr ConstantTypeInfo t{"uint2", B::Unsigned, 2, 4, 0, UINT32_MAX}; return &t; }
        case MTL::DataTypeUInt3: { static constexpr ConstantTypeInfo t{"uint3", B::Unsigned, 3, 4, 0, UINT32_MAX}; return &t; }
        case MTL::DataTypeUInt4: { static constexpr ConstantTypeInfo t{"uint4", B::Unsigned, 4, 4, 0, UINT32_MAX}; return &t; }

        case MTL::DataTypeLong:  { static constexpr ConstantTypeInfo t{"long",  B::Signed, 1, 8, INT64_MIN, (uint64_t)INT64_MAX}; return &t; }
        case MTL::DataTypeLong2: { static constexpr ConstantTypeInfo t{"long2", B::Signed, 2, 8, INT64_MIN, (uint64_t)INT64_MAX}; return &t; }
        case MTL::DataTypeLong3: { static constexpr ConstantTypeInfo t{"long3", B::Signed, 3, 8, INT64_MIN, (uint64_t)INT64_MAX}; return &t; }
        case MTL::DataTypeLong4: { static constexpr ConstantTypeInfo t{"long4", B::Signed, 4, 8, INT64_MIN, (uint64_t)INT64_MAX}; return &t; }

        case MTL::DataTypeULong:  { static constexpr ConstantTypeInfo t{"ulong",  B::Unsigned, 1, 8, 0, UINT64_MAX}; return &t; }
        case MTL::DataTypeULong2: { static constexpr ConstantTypeInfo t{"ulong2", B::Unsigned, 2, 8, 0, UINT64_MAX}; return &t; }
        case MTL::DataTypeULong3: { static constexpr ConstantTypeInfo t{"ulong3", B::Unsigned, 3, 8, 0, UINT64_MAX}; return &t; }
        case MTL::DataTypeULong4: { static constexpr ConstantTypeInfo t{"ulong4", B::Unsigned, 4, 8, 0, UINT64_MAX}; return &t; }

        case MTL::DataTypeHalf:  { static constexpr ConstantTypeInfo t{"half",  B::Half, 1, 2, 0, 0}; return &t; }
        case MTL::DataTypeHalf2: { static constexpr ConstantTypeInfo t{"half2", B::Half, 2, 2, 0, 0}; return &t; }
        case MTL::DataTypeHalf3: { static constexpr ConstantTypeInfo t{"half3", B::Half, 3, 2, 0, 0}; return &t; }
        case MTL::DataTypeHalf4: { static constexpr ConstantTypeInfo t{"half4", B::Half, 4, 2, 0, 0}; return &t; }

        case MTL::DataTypeFloat:  { static constexpr ConstantTypeInfo t{"float",  B::Float, 1, 4, 0, 0}; return &t; }
        case MTL::DataTypeFloat2: { static constexpr ConstantTypeInfo t{"float2", B::Float, 2, 4, 0, 0}; return &t; }
        case MTL::DataTypeFloat3: { static constexpr ConstantTypeInfo t{"float3", B::Float, 3, 4, 0, 0}; return &t; }
        case MTL::DataTypeFloat4: { static constexpr ConstantTypeInfo t{"float4", B::Float, 4, 4, 0, 0}; return &t; }

        default:
            return nullptr;
    }
}

std::string constant_label(const FunctionConstantSpec& spec) {
    return spec.has_index
        ? ("index " + std::to_string(spec.index))
        : ("'" + spec.name + "'");
}

template <typename T>
void append_raw(std::string& out, const T& v) {
    out.append(reinterpret_cast<const char*>(&v), sizeof(T));
}

std::string make_cache_key(const std::string& source,
                           const std::string& function_name,
                           const std::vector<FunctionConstantSpec>& constants) {
    std::string key = source + '\0' + function_name;
    if (constants.empty())
        return key;

    // Sort a view of indices so dict insertion order never causes cache misses.
    std::vector<size_t> order(constants.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const auto& ca = constants[a];
        const auto& cb = constants[b];
        if (ca.has_index != cb.has_index)
            return ca.has_index < cb.has_index;
        if (ca.has_index)
            return ca.index < cb.index;
        return ca.name < cb.name;
    });

    key.push_back('\0');
    const uint32_t count = (uint32_t)order.size();
    append_raw(key, count);
    for (size_t idx : order) {
        const auto& c = constants[idx];
        const uint8_t has_idx = c.has_index ? 1 : 0;
        append_raw(key, has_idx);
        if (c.has_index) {
            append_raw(key, c.index);
        } else {
            const uint32_t nlen = (uint32_t)c.name.size();
            append_raw(key, nlen);
            key.append(c.name);
        }
        append_raw(key, c.explicit_type);
        if (c.explicit_type != 0) {
            const uint32_t blen = (uint32_t)c.bytes.size();
            append_raw(key, blen);
            key.append(reinterpret_cast<const char*>(c.bytes.data()), c.bytes.size());
        } else {
            append_raw(key, c.untyped_kind);
            if (c.untyped_kind == 2) {
                const uint32_t n = (uint32_t)c.float_vals.size();
                append_raw(key, n);
                for (double d : c.float_vals)
                    append_raw(key, d);
            } else {
                const uint32_t n = (uint32_t)c.int_vals.size();
                append_raw(key, n);
                for (int64_t v : c.int_vals)
                    append_raw(key, v);
            }
        }
    }
    return key;
}

std::vector<uint8_t> pack_untyped_constant(const FunctionConstantSpec& spec,
                                           MTL::DataType target_type,
                                           const std::string& label) {
    const ConstantTypeInfo* info = describe_constant_type(target_type);
    if (!info) {
        throw std::invalid_argument(
            "Function constant " + label + " has unsupported Metal DataType (" +
            std::to_string((uint32_t)target_type) + ")");
    }
    const size_t n = (spec.untyped_kind == 2) ? spec.float_vals.size() : spec.int_vals.size();
    if (n != info->lanes) {
        throw std::invalid_argument(
            "Function constant " + label + " expects " + info->name + " (" +
            std::to_string(info->lanes) + " component(s)), got " + std::to_string(n));
    }

    using B = ConstantTypeInfo::Base;
    // Pad 3-lane vectors to 4 lanes (zero-initialized): in MSL, float3/int3/
    // bool3/long3 have the same stride/size as 4-lane vectors, so padding
    // guarantees setConstantValue can never read past the buffer allocation.
    const size_t alloc_lanes = (info->lanes == 3) ? 4 : info->lanes;
    std::vector<uint8_t> out(alloc_lanes * info->elem_bytes, 0);

    if (info->base == B::Bool) {
        if (spec.untyped_kind != 0) {
            throw std::invalid_argument(
                "Function constant " + label + " expects " + info->name +
                ", got non-bool value");
        }
        for (size_t i = 0; i < info->lanes; ++i)
            out[i] = spec.int_vals[i] ? 1 : 0;
        return out;
    }

    if (spec.untyped_kind == 0) {
        throw std::invalid_argument(
            "Function constant " + label + " expects " + info->name +
            ", got bool value");
    }

    if (info->base == B::Signed || info->base == B::Unsigned) {
        if (spec.untyped_kind == 2) {
            throw std::invalid_argument(
                "Function constant " + label + " expects integer type " + info->name +
                ", got float value");
        }
        const bool is_u64 = (spec.untyped_kind == 3);
        for (size_t i = 0; i < info->lanes; ++i) {
            uint64_t raw_bits = 0;
            if (is_u64) {
                const uint64_t u = static_cast<uint64_t>(spec.int_vals[i]);
                if (info->base == B::Signed) {
                    if (u > info->max_u) {
                        throw std::invalid_argument(
                            "Function constant " + label + " value " + std::to_string(u) +
                            " out of range for " + info->name);
                    }
                } else {
                    if (u > info->max_u) {
                        throw std::invalid_argument(
                            "Function constant " + label + " value " + std::to_string(u) +
                            " out of range for " + info->name);
                    }
                }
                raw_bits = u;
            } else {
                const int64_t v = spec.int_vals[i];
                if (info->base == B::Signed) {
                    if (v < info->min_i || (v > 0 && (uint64_t)v > info->max_u)) {
                        throw std::invalid_argument(
                            "Function constant " + label + " value " + std::to_string(v) +
                            " out of range for " + info->name);
                    }
                } else {
                    if (v < 0 || (uint64_t)v > info->max_u) {
                        throw std::invalid_argument(
                            "Function constant " + label + " value " + std::to_string(v) +
                            " out of range for " + info->name);
                    }
                }
                raw_bits = static_cast<uint64_t>(v);
            }
            uint8_t* dst = out.data() + i * info->elem_bytes;
            if (info->elem_bytes == 1) {
                uint8_t b = (uint8_t)raw_bits;
                std::memcpy(dst, &b, 1);
            } else if (info->elem_bytes == 2) {
                uint16_t s = (uint16_t)raw_bits;
                std::memcpy(dst, &s, 2);
            } else if (info->elem_bytes == 4) {
                uint32_t w = (uint32_t)raw_bits;
                std::memcpy(dst, &w, 4);
            } else {
                std::memcpy(dst, &raw_bits, 8);
            }
        }
        return out;
    }

    // Float or Half: accept Python float or int (e.g. SCALE=2), rejecting
    // finite inputs that overflow to infinity while still allowing explicit
    // inf / -inf / nan.
    for (size_t i = 0; i < info->lanes; ++i) {
        double d = 0.0;
        if (spec.untyped_kind == 2) {
            d = spec.float_vals[i];
        } else if (spec.untyped_kind == 3) {
            d = static_cast<double>(static_cast<uint64_t>(spec.int_vals[i]));
        } else {
            d = static_cast<double>(spec.int_vals[i]);
        }
        uint8_t* dst = out.data() + i * info->elem_bytes;
        if (info->base == B::Float) {
            float f = static_cast<float>(d);
            if (std::isfinite(d) && !std::isfinite(f)) {
                throw std::invalid_argument(
                    "Function constant " + label + " value " + std::to_string(d) +
                    " overflows " + info->name);
            }
            std::memcpy(dst, &f, sizeof(float));
        } else {
            __fp16 h = static_cast<__fp16>(d);
            if (std::isfinite(d) && !std::isfinite(static_cast<float>(h))) {
                throw std::invalid_argument(
                    "Function constant " + label + " value " + std::to_string(d) +
                    " overflows " + info->name);
            }
            std::memcpy(dst, &h, sizeof(__fp16));
        }
    }
    return out;
}

MTL::FunctionConstant* lookup_declared_constant(NS::Dictionary* dict,
                                                const FunctionConstantSpec& spec) {
    if (!dict)
        return nullptr;
    if (!spec.has_index) {
        auto* ns_name = NS::String::string(spec.name.c_str(), NS::UTF8StringEncoding);
        return dict->object<MTL::FunctionConstant>(ns_name);
    }
    auto* enumerator = dict->keyEnumerator<NS::String>();
    if (!enumerator)
        return nullptr;
    while (auto* key = enumerator->nextObject()) {
        auto* fc = dict->object<MTL::FunctionConstant>(key);
        if (fc && fc->index() == spec.index)
            return fc;
    }
    return nullptr;
}

} // namespace

PipelineCache::PipelineCache(MTL::Device* device, const std::optional<std::string>& cache_path)
    : archive_path_(cache_path.has_value() ? *cache_path : default_archive_path())
{
    // Empty either because cache_path == "" was passed explicitly (on-disk
    // caching disabled) or default_archive_path() couldn't determine a
    // location (e.g. $HOME unset) -- either way, archive_ just stays null
    // and get_or_create() compiles from source every time.
    if (archive_path_.empty())
        return;

    PoolGuard guard;

    const bool exists = fs::exists(archive_path_);  // may throw, so before allocating
    auto* descriptor = MTL::BinaryArchiveDescriptor::alloc()->init();
    if (exists)
        descriptor->setUrl(url_for(archive_path_));

    NS::Error* error = nullptr;
    archive_ = device->newBinaryArchive(descriptor, &error);
    descriptor->release();
    // A missing or corrupt archive file is not fatal to Device construction
    // -- archive_ just stays null and get_or_create() compiles from source
    // every time, same as before this change.
}

PipelineCache::~PipelineCache() {
    PoolGuard guard;

    for (auto& [key, cached] : cache_) {
        cached.state->release();
        cached.function->release();
    }

    if (archive_) {
        NS::Error* error = nullptr;
        archive_->serializeToURL(url_for(archive_path_), &error);
        archive_->release();
    }
}

void PipelineCache::flush(const std::optional<std::string>& path) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!archive_)
        return;
    PoolGuard guard;
    NS::Error* error = nullptr;
    archive_->serializeToURL(url_for(path.has_value() ? *path : archive_path_), &error);
    // Best-effort, same as the destructor's serialize call -- a failed
    // flush (e.g. disk full) just means the next process recompiles from
    // source, not a reason to raise from what's meant to be a cheap,
    // periodic checkpoint.
}

size_t PipelineCache::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cache_.size();
}

void PipelineCache::register_in_archive(MTL::BinaryArchive* archive, MTL::Function* function) {
    if (!archive)
        return;
    PoolGuard guard;
    auto* descriptor = MTL::ComputePipelineDescriptor::alloc()->init();
    descriptor->setComputeFunction(function);
    descriptor->setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true);
    NS::Error* error = nullptr;
    archive->addComputePipelineFunctions(descriptor, &error);
    descriptor->release();
}

CachedPipeline PipelineCache::get_or_create(
    MTL::Device*                             device,
    const std::string&                       source,
    const std::string&                       function_name,
    MTL::BinaryArchive*                      extra_archive,
    const std::vector<FunctionConstantSpec>& constants
) {
    std::string key = make_cache_key(source, function_name, constants);

    // unique_lock (not lock_guard): the cache-hit branch below explicitly
    // unlocks before register_in_archive()'s Metal call -- mutex_ only ever
    // needs to protect cache_ itself, not an addComputePipelineFunctions
    // call against a caller-supplied archive, so there's no reason for that
    // call to serialize against unrelated compiles/lookups on this cache.
    std::unique_lock<std::mutex> lock(mutex_);

    auto it = cache_.find(key);
    if (it != cache_.end()) {
        CachedPipeline cached = it->second;
        lock.unlock();
        register_in_archive(extra_archive, cached.function);
        return cached;
    }

    PoolGuard guard;

    NS::Error* error = nullptr;
    auto* src = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
    ReleaseGuard<MTL::Library> library{device->newLibrary(src, nullptr, &error)};
    if (!library.ptr) {
        throw std::runtime_error(
            std::string("Shader compilation failed: ") +
            error->localizedDescription()->utf8String()
        );
    }

    auto* fname = NS::String::string(function_name.c_str(), NS::UTF8StringEncoding);
    ReleaseGuard<MTL::Function> unspecialized{library.ptr->newFunction(fname)};
    if (!unspecialized.ptr)
        throw std::runtime_error("Function not found in shader: " + function_name);

    NS::Dictionary* fc_dict = unspecialized.ptr->functionConstantsDictionary();
    const bool has_declared_constants = fc_dict && fc_dict->count() > 0;

    ReleaseGuard<MTL::Function> function;
    if (constants.empty() && !has_declared_constants) {
        function.ptr = unspecialized.release_ownership();
    } else {
        // Always specialize via MTLFunctionConstantValues whenever the shader
        // declares any [[function_constant]] (even optional ones with
        // is_function_constant_defined) or the caller passed constants: passing
        // an unspecialized function to newComputePipelineState aborts in Metal,
        // whereas newFunction(name, fc_values, &error) either specializes
        // optional constants cleanly or returns a catchable NSError for missing
        // required constants.
        ReleaseGuard<MTL::FunctionConstantValues> fc_values{
            MTL::FunctionConstantValues::alloc()->init()
        };
        std::vector<NS::UInteger> seen_indices;
        seen_indices.reserve(constants.size());
        for (const auto& spec : constants) {
            const std::string label = constant_label(spec);
            MTL::FunctionConstant* declared = lookup_declared_constant(fc_dict, spec);
            if (!declared) {
                throw std::invalid_argument(
                    "Function '" + function_name + "' has no active function constant " + label +
                    " (it may be misspelled or unused by this function)");
            }
            const NS::UInteger resolved_index = declared->index();
            if (std::find(seen_indices.begin(), seen_indices.end(), resolved_index) != seen_indices.end()) {
                throw std::invalid_argument(
                    "Duplicate function constant binding for index " +
                    std::to_string(resolved_index) + " (" + label + ")");
            }
            seen_indices.push_back(resolved_index);
            const MTL::DataType target_type = declared->type();
            if (spec.explicit_type != 0) {
                const MTL::DataType given_type = static_cast<MTL::DataType>(spec.explicit_type);
                if (given_type != target_type) {
                    const auto* expected_info = describe_constant_type(target_type);
                    const auto* given_info    = describe_constant_type(given_type);
                    throw std::invalid_argument(
                        "Function constant " + label + " expects " +
                        (expected_info ? expected_info->name : ("DataType(" + std::to_string((uint32_t)target_type) + ")")) +
                        ", got " +
                        (given_info ? given_info->name : ("DataType(" + std::to_string((uint32_t)given_type) + ")")));
                }
                if (spec.has_index) {
                    fc_values.ptr->setConstantValue(spec.bytes.data(), given_type, spec.index);
                } else {
                    auto* ns_cname = NS::String::string(spec.name.c_str(), NS::UTF8StringEncoding);
                    fc_values.ptr->setConstantValue(spec.bytes.data(), given_type, ns_cname);
                }
            } else {
                auto packed = pack_untyped_constant(spec, target_type, label);
                if (spec.has_index) {
                    fc_values.ptr->setConstantValue(packed.data(), target_type, spec.index);
                } else {
                    auto* ns_cname = NS::String::string(spec.name.c_str(), NS::UTF8StringEncoding);
                    fc_values.ptr->setConstantValue(packed.data(), target_type, ns_cname);
                }
            }
        }

        // Verify every required [[function_constant]] was supplied (Metal's
        // newFunction(name, constantValues) can silently default missing
        // constants to 0 rather than returning an error). Optional constants
        // guarded by is_function_constant_defined(...) report required()==false.
        if (fc_dict) {
            auto* enumerator = fc_dict->keyEnumerator<NS::String>();
            if (enumerator) {
                while (auto* k = enumerator->nextObject()) {
                    auto* fc = fc_dict->object<MTL::FunctionConstant>(k);
                    if (fc && fc->required()) {
                        const NS::UInteger idx = fc->index();
                        if (std::find(seen_indices.begin(), seen_indices.end(), idx) == seen_indices.end()) {
                            throw std::invalid_argument(
                                "Missing required function constant '" +
                                std::string(fc->name()->utf8String()) + "' (index " +
                                std::to_string(idx) + ") for function '" + function_name + "'");
                        }
                    }
                }
            }
        }

        error = nullptr;
        function.ptr = library.ptr->newFunction(fname, fc_values.ptr, &error);
        if (!function.ptr) {
            throw std::runtime_error(
                std::string("Failed to specialize function '") + function_name + "': " +
                (error ? error->localizedDescription()->utf8String() : "unknown error")
            );
        }
    }

    ReleaseGuard<MTL::ComputePipelineDescriptor> descriptor{
        MTL::ComputePipelineDescriptor::alloc()->init()
    };
    descriptor.ptr->setComputeFunction(function.ptr);
    // function is kept as CachedPipeline::function once state creation succeeds
    // (see CachedPipeline's doc comment); on failure ReleaseGuard releases it.

    // compute_threadgroup_size() in Pipeline always dispatches this pipeline
    // with threadgroup sizes that are multiples of threadExecutionWidth,
    // so we can tell the compiler that up front and let it skip generating
    // boundary-check code it would otherwise need for arbitrary threadgroup
    // sizes.
    descriptor.ptr->setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true);

    if (archive_) {
        auto* archives = NS::Array::array(archive_);
        descriptor.ptr->setBinaryArchives(archives);
    }

    MTL::ComputePipelineReflection* reflection = nullptr;
    auto* state = device->newComputePipelineState(
        descriptor.ptr, MTL::PipelineOptionArgumentInfo, &reflection, &error);

    if (!state && archive_) {
        // The archive may hold a binary for a different GPU family/driver
        // than the one we're running on now; retry once without it rather
        // than failing outright.
        descriptor.ptr->setBinaryArchives(nullptr);
        error = nullptr;
        state = device->newComputePipelineState(
            descriptor.ptr, MTL::PipelineOptionArgumentInfo, &reflection, &error);
    }

    if (!state) {
        throw std::runtime_error(
            std::string("Failed to create pipeline state: ") +
            (error ? error->localizedDescription()->utf8String() : "unknown error")
        );
    }

    if (archive_) {
        NS::Error* archive_error = nullptr;
        archive_->addComputePipelineFunctions(descriptor.ptr, &archive_error);
    }
    register_in_archive(extra_archive, function.ptr);

    // One past the highest active argument index the shader reads, per
    // binding namespace -- both `device` and `constant` buffer parameters
    // report as ArgumentTypeBuffer, so that covers both without needing to
    // distinguish them.
    uint32_t required_buffer_count            = 0;
    uint32_t required_texture_count           = 0;
    uint32_t required_sampler_count           = 0;
    uint32_t required_threadgroup_memory_mask = 0;
    std::array<size_t, 31> required_threadgroup_memory_min_bytes{};
    if (reflection) {
        auto* args = reflection->arguments();
        for (NS::UInteger i = 0; i < args->count(); ++i) {
            auto* arg = args->object<MTL::Argument>(i);
            if (!arg->isActive())
                continue;
            uint32_t raw_index = (uint32_t)arg->index();
            uint32_t index = raw_index + 1;
            switch (arg->type()) {
                case MTL::ArgumentTypeBuffer:
                    required_buffer_count = std::max(required_buffer_count, index);
                    break;
                case MTL::ArgumentTypeTexture:
                    required_texture_count = std::max(required_texture_count, index);
                    break;
                case MTL::ArgumentTypeSampler:
                    required_sampler_count = std::max(required_sampler_count, index);
                    break;
                case MTL::ArgumentTypeThreadgroupMemory:
                    if (raw_index < 31) {
                        required_threadgroup_memory_mask |= (1u << raw_index);
                        required_threadgroup_memory_min_bytes[raw_index] = std::max(
                            required_threadgroup_memory_min_bytes[raw_index],
                            (size_t)arg->threadgroupMemoryDataSize());
                    }
                    break;
                default:
                    break;
            }
        }
    }

    CachedPipeline cached{
        state,
        function.release_ownership(),
        required_buffer_count,
        required_texture_count,
        required_sampler_count,
        required_threadgroup_memory_mask,
        required_threadgroup_memory_min_bytes
    };
    cache_[key] = cached;
    return cached;
}

} // namespace mtlpy
