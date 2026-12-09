const uint SAMPLE_COUNT = 8;
const uint DIFFUSE_TILE_LIMIT = 256;

layout(std430, binding = RT09_WORK_BINDING) buffer DiffuseWork {
    uint count, covered_pixels;
    uint diffuse_rays, shadow_rays, connection_rays;
    uint reused, rejected, filtered_pixels, blocked;
    uint candidates[];
} work;

struct DonorPoint {
    vec3 position;
    uint primitive;
    vec3 normal;
    uint front_face;
};
