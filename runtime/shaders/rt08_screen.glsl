layout(std430, binding = 6) writeonly buffer Pixels { vec4 pixels[]; };
layout(binding = 8) uniform sampler2D device_depth;
layout(binding = 9) uniform sampler2D linear_depth;
layout(binding = 10) uniform sampler2D classes;
layout(binding = 11) uniform sampler2D packed_normal;
layout(std430, binding = 12) buffer Diagnostics {
    vec4 lower, upper;
    uvec4 status[];
} output_data;

const float MAX_DISTANCE = 20.0;
const uint BUILD_BOUNDS = 0x80000000u;
const uint NO_DIAGNOSTICS = 0x40000000u;

#if !defined(RT09_WORK_BINDING) && !defined(RT10_WORK_BINDING)
layout(std430, binding = 13) buffer Work {
    uint count;
    uint covered_pixels;
    uint candidates[];
} work;
#endif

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

bool reaches_material(vec3 origin, vec3 direction, float limit) {
    vec3 lo = output_data.lower.xyz, hi = output_data.upper.xyz;
    if (any(greaterThan(lo, hi))) return false;
    // Very small components contribute less than the bounds padding over the supported segment.
    vec3 d = mix(vec3(-1), vec3(1), greaterThanEqual(direction, vec3(0))) * max(abs(direction), vec3(1e-7));
    vec3 a = (lo - origin) / d, b = (hi - origin) / d;
    vec3 first = min(a, b), last = max(a, b);
    float entry = max(.005, max(first.x, max(first.y, first.z)));
    float exit = min(limit, min(last.x, min(last.y, last.z)));
    return entry <= exit;
}

#include "rt08_receiver.glsl"

bool receiver(ivec2 pixel, out vec3 p, out vec3 n, out float roughness) {
    if (!screen_receiver(pixel, pc.projection, pc.clip_depth, p, n, roughness)) return false;
    p = to_world(p);
    n = normalize(to_world(n));
    return true;
}
