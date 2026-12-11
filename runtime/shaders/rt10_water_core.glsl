layout(local_size_x = 32) in;

#include "rt08_sampling.glsl"
#define RT10_CAMERA_DONOR 0x10000000u
#define RT10_NATIVE_OPAQUE 0x08000000u
#define RT10_WORK_BINDING
#include "rt08_surface.glsl"
#define RT08_RECEIVER_CLASS 51
#include "rt08_screen.glsl"
#include "rt10_interface.glsl"
#include "rt10_grid.glsl"

#define RT10_CANDIDATES 4096
layout(std430, binding = 13) buffer Work {
    uint count;
    uint covered_pixels;
    uint transmitted_pixels;
    uint pad;
    uint candidates[RT10_CANDIDATES];
    vec4 endpoints[];
} work;

const float WET_LIMIT = 6.0;
const vec3 UP = vec3(0, 1, 0);

bool interface_at(ivec2 s, out vec3 p, out WaterPaths paths, out float view_depth) {
    if (any(lessThan(s, ivec2(1))) || any(greaterThanEqual(s, SIZE - 1))) return false;
    vec3 view_p, wave;
    float roughness;
    if (!screen_receiver(s, pc.projection, pc.clip_depth, view_p, wave, roughness))
        return false;

    view_depth = -view_p.z;
    p = to_world(view_p);
    wave = to_world(wave);
    return dot(wave, UP) >= .95 && water_paths(normalize(p), UP, normalize(wave), paths);
}

// Check the local plane after culling rays that cannot reach a verified donor.
bool interface_footprint(ivec2 s, float height) {
    const ivec2 neighbours[] = {ivec2(-1, 0), ivec2(1, 0), ivec2(0, -1), ivec2(0, 1)};
    for (int i = 0; i < 4; ++i) {
        ivec2 neighbour = s + neighbours[i];
        if (int(round(texelFetch(classes, neighbour, 0).r * 255)) != RT08_RECEIVER_CLASS) return false;
        float d = texelFetch(linear_depth, neighbour, 0).r;
        float z = fma(d, pc.projection.w - pc.projection.z, pc.projection.z);
        vec2 ndc = (vec2(neighbour) + .5) / vec2(SIZE) * vec2(2, -2) + vec2(-1, 1);
        float neighbour_height = dot(pc.world_from_view[1].xyz, vec3(ndc * z / pc.projection.xy, -z));
        if (!(d > 0 && abs(height - neighbour_height) < .025)) return false;
    }
    return true;
}

// Certify every crossed pixel of the visible water footprint, including
// the strip between the receiver and the projected wet hit.
bool covered_water(ivec2 receiver, vec3 p, vec3 point) {
    vec3 surface = vec3(point.x, p.y, point.z);
    mat3 view_from_world = mat3(pc.world_from_view[0].xyz,
                                pc.world_from_view[1].xyz, pc.world_from_view[2].xyz);
    vec3 v = view_from_world * surface;
    if (!(-v.z > pc.projection.z)) return false;
    vec2 uv = v.xy * pc.projection.xy / -v.z * vec2(.5, -.5) + .5;
    RayGrid walk;
    if (!ray_grid(vec2(receiver) + .5, uv * vec2(SIZE), SIZE, walk)) return false;
    for (int cell = 0; cell < 128; ++cell) {
        vec3 view_p, n;
        float roughness;
        if (!screen_receiver(walk.cell, pc.projection, pc.clip_depth, view_p, n, roughness) ||
            !(abs(to_world(view_p).y - p.y) < .025))
            return false;
        if (all(equal(walk.cell, walk.last))) return true;
        ray_grid_step(walk);
    }
    return false;
}

#include "rt10_wet_guide.glsl"

bool visible_opaque_hit(vec3 point, out ivec2 s, out int material) {
    mat3 view_from_world = mat3(pc.world_from_view[0].xyz,
                                pc.world_from_view[1].xyz, pc.world_from_view[2].xyz);
    vec3 v = view_from_world * point;
    float z = -v.z;
    if (!(z > pc.projection.z && z <= 64)) return false;
    vec2 uv = v.xy * pc.projection.xy / z * vec2(.5, -.5) + .5;
    if (!(all(greaterThanEqual(uv, vec2(0))) && all(lessThan(uv, vec2(1))))) return false;
    s = ivec2(uv * vec2(SIZE));
    material = int(round(texelFetch(classes, s, 0).r * 255));
    if (material != 0 && (material < 8 || material > 13)) return false;
    float linear = texelFetch(linear_depth, s, 0).r;
    float raster_z = fma(linear, pc.projection.w - pc.projection.z, pc.projection.z);
    float raster = texelFetch(device_depth, s, 0).r;
    float expected = .5 + .5 * (fma(-raster_z, pc.clip_depth.x, pc.clip_depth.y) /
                               fma(-raster_z, pc.clip_depth.z, pc.clip_depth.w));
    return linear > 0 && raster > 0 && raster < 1 && abs(expected - raster) <= 2e-7 &&
           abs(raster_z - z) < min(.03, z * .001);
}

uint reach(vec3 p, WaterPaths paths) {
    if ((pc.mesh.w & RT10_CAMERA_DONOR) != 0u && !paths.entering) return 0u;
    uint mask = reaches_material(p, paths.reflected, paths.entering ? MAX_DISTANCE : WET_LIMIT) ? 1u : 0u;
    if ((pc.mesh.w & RT10_CAMERA_DONOR) == 0u && !paths.total_internal_reflection &&
        reaches_material(p, paths.transmitted, paths.entering ? WET_LIMIT : MAX_DISTANCE))
        mask |= 2u;
    return mask;
}

void main() {
    uint i = gl_GlobalInvocationID.x, mask = 0u;
#ifdef RT10_SCAN_PASS
    if ((pc.mesh.w & BUILD_BOUNDS) != 0u) {
        bounds();
        return;
    }
#else
    if (work.count > work.candidates.length()) {
        // The scan can publish near-shore transmission before discovering
        // that the sparse ray queue exceeded its verified capacity.
        if (i == 0) {
            work.covered_pixels = 0;
            work.transmitted_pixels = 0;
        }
        uint stride = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
        for (uint pixel = i; pixel < pixels.length(); pixel += stride) {
            pixels[pixel] = vec4(0);
            if ((pc.mesh.w & NO_DIAGNOSTICS) == 0u && pixel < output_data.status.length())
                output_data.status[pixel] = uvec4(0);
        }
        return;
    }
    if (i >= work.count) return;
    if ((pc.mesh.w & RT10_CAMERA_DONOR) != 0u) work.endpoints[i] = vec4(0);
    uint item = work.candidates[i];
    mask = item >> 24;
    i = item & 0xffffffu;
#endif
    if (i >= uint(SIZE.x * SIZE.y) || i >= pixels.length()) return;
    bool diagnostic = (pc.mesh.w & NO_DIAGNOSTICS) == 0u && i < output_data.status.length();
    ivec2 s = ivec2(i % uint(SIZE.x), i / uint(SIZE.x));
    vec3 p;
    WaterPaths paths;
    float view_depth;
    if (mode[2].w != 1.0 || !interface_at(s, p, paths, view_depth)) return;
#ifdef RT10_SCAN_PASS
    mask = reach(p, paths);
    vec2 range;
    bool shore = (pc.mesh.w & (RT10_CAMERA_DONOR | RT10_NATIVE_OPAQUE)) ==
                 (RT10_CAMERA_DONOR | RT10_NATIVE_OPAQUE) && paths.entering &&
                 !paths.total_internal_reflection && shore_range(s, p.y, view_depth, range);
    if ((mask == 0 && !shore) || !interface_footprint(s, p.y)) return;
    vec4 refraction;
    float wet_distance;
    uint wet_donor;
    bool transmitted = shore && native_transmission(s, p, paths, range, refraction, wet_distance, wet_donor);
    if (transmitted) {
        pixels[i] = refraction;
        atomicAdd(work.covered_pixels, 1);
        atomicAdd(work.transmitted_pixels, 1);
        if (diagnostic) output_data.status[i] = uvec4((wet_donor << 9) | 2u, 0, floatBitsToUint(wet_distance), 0);
    }
    if (mask == 0) return;
    if (diagnostic && !transmitted) output_data.status[i].x = 0x100u | mask;
    uint slot = atomicAdd(work.count, 1);
    if (slot < work.candidates.length()) work.candidates[slot] = i | (mask << 24);
#else
    float pixel_angle = 2.0 / min(pc.projection.x * float(SIZE.x), pc.projection.y * float(SIZE.y));
    bool camera_donor = (pc.mesh.w & RT10_CAMERA_DONOR) != 0u;
    vec4 result = vec4(0);
    uint covered = 0;
    uvec2 reason = uvec2(0);
    vec2 distance = vec2(0);
    for (uint path = 0; path < 2; ++path) {
        uint bit = 1u << path;
        if ((mask & bit) == 0) continue;
        bool reflected = path == 0;
        bool wet = reflected != paths.entering;
        vec3 direction = reflected ? paths.reflected : paths.transmitted;
        Hit hit = trace_hit(p + direction * RT10_RAY_MIN, direction,
                            (wet ? WET_LIMIT : MAX_DISTANCE) - RT10_RAY_MIN, pixel_angle, false);
        if (hit.status.x != 0) {
            reason[path] = hit.status.x;
            continue;
        }
        vec3 point = p + direction * (hit.radiance_distance.w + RT10_RAY_MIN);
        if (camera_donor) {
            ivec2 source;
            int material;
            if (!visible_opaque_hit(point, source, material)) {
                reason[path] = 9u;
                continue;
            }
            // The native opaque composite will shade this validated hit before
            // class-35 water can read it. Store its coordinates until then.
            work.endpoints[gl_GlobalInvocationID.x] = vec4(vec2(source), float(material), paths.fresnel);
            distance[path] = hit.radiance_distance.w + RT10_RAY_MIN;
            covered = bit;
            break;
        }
        if (wet ? (point.y >= p.y || !covered_water(s, p, point)) :
                  point.y <= p.y) {
            reason[path] = 10u;
            continue;
        }
        float weight = reflected ? paths.fresnel : 1 - paths.fresnel;
        vec3 incoming = hit.radiance_distance.rgb;
        distance[path] = hit.radiance_distance.w + RT10_RAY_MIN;
        if (wet) incoming *= water_transmittance(vec3(.28, .09, .025), distance[path]);
        if (!(weight > 0 && all(greaterThanEqual(incoming, vec3(0))) &&
              all(lessThanEqual(incoming, vec3(64))))) continue;
        result += vec4(incoming * weight, weight);
        covered |= bit;
    }
    uint wet_donor = 0u;
    if (camera_donor && diagnostic && (output_data.status[i].x & 2u) != 0u &&
        (output_data.status[i].x & 0x100u) == 0u) {
        covered |= 2u;
        wet_donor = output_data.status[i].x & ~0x1ffu;
        distance.y = uintBitsToFloat(output_data.status[i].z);
    }
    if (covered == 0) {
        if (diagnostic) output_data.status[i] = uvec4(0x100u | mask, reason, 0);
        return;
    }
    if (!camera_donor) {
        pixels[i] = result;
        atomicAdd(work.covered_pixels, 1);
        if ((covered & 2u) != 0u) atomicAdd(work.transmitted_pixels, 1);
    }
    // A camera donor has no reflected radiance until the late color pass succeeds.
    if (diagnostic) output_data.status[i] = uvec4(wet_donor | (camera_donor ? covered & 2u : covered),
                                                floatBitsToUint(distance), uint(paths.total_internal_reflection));
#endif
}
