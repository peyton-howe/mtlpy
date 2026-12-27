#include "texture.h"
#include "pool_guard.h"
#include <stdexcept>

namespace mtlpy {

MTL::TextureType texture_type_for(uint32_t dims) {
    switch (dims) {
        case 1: return MTL::TextureType1D;
        case 2: return MTL::TextureType2D;
        case 3: return MTL::TextureType3D;
        default:
            throw std::runtime_error("Texture dims must be 1, 2, or 3 (got " + std::to_string(dims) + ")");
    }
}

namespace {

MTL::Region region_for(uint32_t dims, uint32_t width, uint32_t height, uint32_t depth) {
    switch (dims) {
        case 1:  return MTL::Region::Make1D(0, width);
        case 2:  return MTL::Region::Make2D(0, 0, width, height);
        default: return MTL::Region::Make3D(0, 0, 0, width, height, depth);
    }
}

} // namespace

Texture::Texture(MTL::Device* device, uint32_t dims, uint32_t pixel_format,
                  uint32_t width, uint32_t height, uint32_t depth,
                  uint32_t usage, bool private_storage, uint32_t mipmap_levels)
    : dims_(dims), is_private_(private_storage)
{
    PoolGuard guard;

    // Validate before allocating anything: texture_type_for() throws on an
    // invalid dims, and doing that after MTL::TextureDescriptor::alloc()
    // would leak the descriptor on the way out.
    MTL::TextureType type = texture_type_for(dims);
    if (mipmap_levels == 0)
        throw std::invalid_argument("mipmap_levels must be >= 1");
    if (dims == 1 && mipmap_levels > 1)
        throw std::invalid_argument("1D textures cannot have mipmap_levels > 1");

    auto* desc = MTL::TextureDescriptor::alloc()->init();
    desc->setTextureType(type);
    desc->setPixelFormat(static_cast<MTL::PixelFormat>(pixel_format));
    desc->setWidth(width);
    desc->setHeight(dims >= 2 ? height : 1);
    desc->setDepth(dims >= 3 ? depth : 1);
    desc->setMipmapLevelCount(mipmap_levels);
    desc->setStorageMode(private_storage ? MTL::StorageModePrivate : MTL::StorageModeShared);
    desc->setUsage(usage);

    tex_ = device->newTexture(desc);
    desc->release();

    if (!tex_)
        throw std::runtime_error("Failed to allocate Metal texture");
}

Texture::Texture(MTL::Texture* tex, uint32_t dims, bool is_private)
    : tex_(tex), dims_(dims), is_private_(is_private)
{
}

Texture::~Texture() {
    PoolGuard guard;
    tex_->release();
}

void Texture::upload(const void* bytes, size_t bytes_per_row, size_t bytes_per_image) {
    PoolGuard guard;
    if (is_private_)
        throw std::runtime_error(
            "upload() requires CPU-visible storage (replaceRegion is not valid on a "
            "Private-storage texture) -- use Device.blit_upload_texture() instead"
        );
    MTL::Region region = region_for(dims_, width(), height(), depth());
    tex_->replaceRegion(region, /*level=*/0, /*slice=*/0, bytes, bytes_per_row, bytes_per_image);
}

void Texture::download(void* bytes, size_t bytes_per_row, size_t bytes_per_image) const {
    PoolGuard guard;
    if (is_private_)
        throw std::runtime_error(
            "download() requires CPU-visible storage (getBytes is not valid on a "
            "Private-storage texture) -- use Device.buffer_from_texture()/.to_buffer() instead"
        );
    MTL::Region region = region_for(dims_, width(), height(), depth());
    tex_->getBytes(bytes, bytes_per_row, bytes_per_image, region, /*level=*/0, /*slice=*/0);
}

uint32_t Texture::width()              const { return (uint32_t)tex_->width(); }
uint32_t Texture::height()             const { return (uint32_t)tex_->height(); }
uint32_t Texture::depth()              const { return (uint32_t)tex_->depth(); }
uint32_t Texture::mipmap_level_count() const { return (uint32_t)tex_->mipmapLevelCount(); }

Texture* Texture::new_view(uint32_t pixel_format, uint32_t level_start, uint32_t level_count) const {
    const uint32_t total_levels = mipmap_level_count();
    if (level_count == 0 || level_start >= total_levels || level_count > total_levels - level_start) {
        throw std::invalid_argument(
            "Invalid mipmap level range (" + std::to_string(level_start) + ", count=" +
            std::to_string(level_count) + ") for texture with " +
            std::to_string(total_levels) + " level(s)");
    }
    PoolGuard guard;
    auto* view = tex_->newTextureView(
        static_cast<MTL::PixelFormat>(pixel_format),
        tex_->textureType(),
        NS::Range::Make(level_start, level_count),
        NS::Range::Make(0, 1)
    );
    if (!view)
        throw std::runtime_error("Failed to create Metal texture view (incompatible pixel format or usage)");
    return new Texture(view, dims_, is_private_);
}

} // namespace mtlpy
