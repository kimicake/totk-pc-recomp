#ifndef RT10_WET_GUIDE_GLSL
#define RT10_WET_GUIDE_GLSL

#ifndef RT10_OPAQUE_BINDING
#define RT10_OPAQUE_BINDING 15
#endif
layout(std430, binding = RT10_OPAQUE_BINDING) readonly buffer OpaqueGuide { uint opaque_guide[]; };

const ivec2 OPAQUE_SIZE = SIZE / 2;
const int OPAQUE_PIXELS = OPAQUE_SIZE.x * OPAQUE_SIZE.y;

float opaque_z(ivec2 pixel) {
    int index = pixel.y * OPAQUE_SIZE.x + pixel.x;
    return fma(uintBitsToFloat(opaque_guide[3 * OPAQUE_PIXELS + index]),
               pc.projection.w - pc.projection.z, pc.projection.z);
}

vec2 projected_texel(vec3 p) {
    return (p.xy * pc.projection.xy / -p.z * vec2(.5, -.5) + .5) * vec2(OPAQUE_SIZE);
}

vec3 opaque_vertex(ivec2 pixel, float depth) {
    vec2 uv = (vec2(pixel) + .5) / vec2(OPAQUE_SIZE);
    return vec3((uv * vec2(2, -2) + vec2(-1, 1)) * depth / pc.projection.xy, -depth);
}

float opaque_triangle(vec3 p, vec3 d, vec3 a, vec3 b, vec3 c) {
    vec3 e = b - a, f = c - a;
    vec3 h = cross(d, f);
    float det = dot(e, h);
    if (abs(det) < 1e-8) return WET_LIMIT;
    vec3 s = p - a, q = cross(s, e);
    float u = dot(s, h) / det, v = dot(d, q) / det;
    float t = dot(f, q) / det;
    return u >= 0 && v >= 0 && u + v <= 1 && t > RT10_RAY_MIN && t < WET_LIMIT ? t : WET_LIMIT;
}

// The native half-size guide picks one depth per 2-by-2 block. Check every
// crossed full-size depth sample for nearer opaque geometry.
bool wet_opaque_visible(vec3 start, vec3 hit) {
    RayGrid walk;
    if (!ray_grid(2 * projected_texel(start), 2 * projected_texel(hit), SIZE, walk)) return false;
    float a = -1 / start.z, b = -1 / hit.z;
    for (int cell = 0; cell < 96; ++cell) {
        int index = 4 * OPAQUE_PIXELS + walk.cell.y * SIZE.x + walk.cell.x;
        float depth = uintBitsToFloat(opaque_guide[index]);
        if (!(depth > 0 && depth < 1)) return false;
        float ndc = fma(depth, 2, -1);
        float z = (ndc * pc.clip_depth.w - pc.clip_depth.y) / (ndc * pc.clip_depth.z - pc.clip_depth.x);
        if (!(z > pc.projection.z && z < pc.projection.w)) return false;
        float ray_z = 1 / mix(a, b, ray_grid_exit(walk));
        if (!(z + .006 >= ray_z)) return false;
        if (all(equal(walk.cell, walk.last))) return z - ray_z < .025;
        ray_grid_step(walk);
    }
    return false;
}

float unpack_channel(uint bits, uint mantissa_bits) {
    uint m = (1u << mantissa_bits) - 1u;
    uint e = bits >> mantissa_bits;
    if (e == 31u) return uintBitsToFloat(0x7fc00000u);
    float value = float(bits & m) / float(m + 1u);
    return exp2(float(max(e, 1u)) - 15) * (e == 0u ? value : 1 + value);
}

vec3 unpack_radiance(uint bits) {
    return vec3(unpack_channel(bits & 2047u, 6u), unpack_channel((bits >> 11u) & 2047u, 6u),
                unpack_channel(bits >> 22u, 5u));
}

bool shore_range(ivec2 receiver, float height, float z, out vec2 range) {
    float gap = opaque_z(receiver / 2) - z;
    float shallow = -height * gap / z;
    range = vec2(gap, shallow);
    return gap > .035 && gap < WET_LIMIT && shallow > .014 && shallow < .16;
}

bool native_transmission(ivec2 receiver, vec3 p, WaterPaths paths, vec2 range, out vec4 result, out float distance, out uint donor) {
    mat3 view_from_world = mat3(pc.world_from_view[0].xyz,
                                pc.world_from_view[1].xyz, pc.world_from_view[2].xyz);
    vec3 start = view_from_world * p;
    vec3 direction = view_from_world * paths.transmitted;
    if (!(direction.z < -.05)) return false;
    vec2 guess = projected_texel(start + direction * (range.x / -direction.z));
    if (!(all(greaterThanEqual(guess, vec2(.5))) && all(lessThan(guess, vec2(OPAQUE_SIZE) - .5))))
        return false;
    ivec2 a = ivec2(floor(guess - .5));
    ivec2 b = a + ivec2(1, 0), c = a + ivec2(0, 1), e = a + ivec2(1);
    vec4 z4 = vec4(opaque_z(a), opaque_z(b), opaque_z(c), opaque_z(e));
    float lo = min(min(z4.x, z4.y), min(z4.z, z4.w));
    float hi = max(max(z4.x, z4.y), max(z4.z, z4.w));
    if (!(hi - lo < .12 && lo > -start.z + .015)) return false;
    vec3 v0 = opaque_vertex(a, z4.x), v1 = opaque_vertex(b, z4.y);
    vec3 v2 = opaque_vertex(c, z4.z), v3 = opaque_vertex(e, z4.w);
    distance = min(opaque_triangle(start, direction, v0, v1, v2), opaque_triangle(start, direction, v1, v3, v2));
    if (!(distance < WET_LIMIT)) return false;
    vec3 hit = start + direction * distance;
    vec3 world_hit = p + paths.transmitted * distance;
    if (!(world_hit.y < p.y) || !wet_opaque_visible(start, hit) || !covered_water(receiver, p, world_hit))
        return false;

    ivec2 source = ivec2(projected_texel(hit));
    int index = source.y * OPAQUE_SIZE.x + source.x;
    vec3 radiance = unpack_radiance(opaque_guide[index]);
    float alpha = unpackUnorm4x8(opaque_guide[OPAQUE_PIXELS + index]).a;
    vec3 addend = unpack_radiance(opaque_guide[2 * OPAQUE_PIXELS + index]);
    radiance = fma(radiance, vec3(alpha), addend) * water_transmittance(vec3(.28, .09, .025), distance);
    float weight = (1 - paths.fresnel) * smoothstep(.014, .04, range.y) * (1 - smoothstep(.10, .16, range.y));
    if (!(weight > 0 && all(greaterThanEqual(radiance, vec3(0))) &&
          all(lessThanEqual(radiance, vec3(64)))))
        return false;
    donor = uint(index) + 1u;
    result = vec4(radiance * weight, weight);
    return true;
}

#endif

