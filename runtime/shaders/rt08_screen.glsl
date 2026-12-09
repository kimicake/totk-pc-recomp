layout(std430, binding = 6) writeonly buffer Pixels { vec4 pixels[]; };
layout(binding = 8) uniform sampler2D device_depth;
layout(binding = 9) uniform sampler2D linear_depth;
layout(binding = 10) uniform sampler2D classes;
layout(binding = 11) uniform sampler2D packed_normal;
layout(std430, binding = 12) buffer Diagnostics {
    vec4 lower, upper;
    uvec4 status[];
} output_data;

const ivec2 SIZE = ivec2(1600, 896);
const float MAX_DISTANCE = 20.0;
const uint BUILD_BOUNDS = 0x80000000u;
const uint NO_DIAGNOSTICS = 0x40000000u;

layout(std430, binding = 13) buffer Work {
    uint count;
    uint covered_pixels;
    uint candidates[];
} work;

shared vec3 minimum[32], maximum[32];

void bounds() {
    uint lane = gl_LocalInvocationIndex;
    vec3 lo = vec3(1e8), hi = -lo;
    for (uint i = lane; i < 3 * pc.mesh.y; i += gl_WorkGroupSize.x) {
        vec3 p = pos[3 * pc.mesh.x + i].xyz;
        if (any(notEqual(p, vec3(0)))) {
            lo = min(lo, p);
            hi = max(hi, p);
        }
    }
    minimum[lane] = lo;
    maximum[lane] = hi;
    barrier();
    for (uint stride = 16; stride > 0; stride >>= 1) {
        if (lane < stride) {
            minimum[lane] = min(minimum[lane], minimum[lane + stride]);
            maximum[lane] = max(maximum[lane], maximum[lane + stride]);
        }
        barrier();
    }
    if (lane == 0) {
        output_data.lower = vec4(minimum[0] - vec3(.002), 0);
        output_data.upper = vec4(maximum[0] + vec3(.002), length(maximum[0] - minimum[0]) * .5 + .004);
    }
}

bool reaches_material(vec3 origin, vec3 direction) {
    vec3 lo = output_data.lower.xyz, hi = output_data.upper.xyz;
    if (any(greaterThan(lo, hi))) return false;
    // Very small components contribute less than the bounds padding over the supported segment.
    vec3 d = mix(vec3(-1), vec3(1), greaterThanEqual(direction, vec3(0))) * max(abs(direction), vec3(1e-7));
    vec3 a = (lo - origin) / d, b = (hi - origin) / d;
    vec3 first = min(a, b), last = max(a, b);
    float entry = max(.005, max(first.x, max(first.y, first.z)));
    float exit = min(MAX_DISTANCE, min(last.x, min(last.y, last.z)));
    return entry <= exit;
}

bool receiver(ivec2 pixel, out vec3 p, out vec3 n, out float roughness) {
    if (texelFetch(classes, pixel, 0).r != 0) return false;
    float linear = texelFetch(linear_depth, pixel, 0).r;
    float raster = texelFetch(device_depth, pixel, 0).r;
    float z = fma(linear, pc.projection.w - pc.projection.z, pc.projection.z);
    float expected = .5 + .5 * (fma(-z, pc.clip_depth.x, pc.clip_depth.y) /
                               fma(-z, pc.clip_depth.z, pc.clip_depth.w));
    if (!(linear > 0 && raster > 0 && raster < 1 && z <= 64 && abs(raster - expected) <= 2e-7))
        return false;

    vec4 pack = texelFetch(packed_normal, pixel, 0);
    uint signs = uint(round(pack.b * 255));
    vec2 xy = vec2((signs & 2u) != 0u ? pack.r : -pack.r, (signs & 1u) != 0u ? pack.g : -pack.g);
    float radius2 = dot(xy, xy);
    if (!(radius2 <= 1.0)) return false;
    vec3 view_normal = vec3(2 * xy * sqrt(1 - radius2), 1 - 2 * radius2);
    n = normalize(to_world(view_normal));
    vec2 uv = (vec2(pixel) + .5) / vec2(SIZE);
    p = to_world(vec3((uv * vec2(2, -2) + vec2(-1, 1)) * z / pc.projection.xy, -z));
    roughness = float(uint(round(pack.a * 255)) & 252u) / 252.0;
    return true;
}

