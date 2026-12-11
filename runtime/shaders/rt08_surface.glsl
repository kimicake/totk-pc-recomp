layout(binding = 0) uniform accelerationStructureEXT scene;
layout(std430, binding = 1) readonly buffer Positions { vec4 pos[]; };
layout(std430, binding = 2) readonly buffer Feedback { vec4 attr[]; };
layout(binding = 3) uniform sampler2D base_color;
layout(binding = 4) uniform sampler2D normal_map;
layout(binding = 5) uniform samplerCube environment;
layout(std140, binding = 7) uniform NativeLighting { vec4 mode[4]; };
layout(binding = 14) uniform sampler2D material_parameters;

#ifdef RT09_WORK_BINDING
#include "rt09_shadow.glsl"
#endif

struct Hit {
    vec4 radiance_distance;
    vec4 normal_roughness;
    vec4 uv_metallic;
    uvec4 status;
};

layout(push_constant) uniform Capture {
    vec4 world_from_view[3];
    vec4 sun_direction;
    vec4 sun_color;
    uvec4 mesh; // first triangle, triangle count, feedback vec4 offset, dispatch flags
    vec4 projection;
    vec4 clip_depth;
} pc;

vec3 to_world(vec3 v) {
    return vec3(dot(pc.world_from_view[0].xyz, v),
                dot(pc.world_from_view[1].xyz, v),
                dot(pc.world_from_view[2].xyz, v));
}

float material_mip(uint primitive, uint first, float footprint) {
    int levels = textureQueryLevels(base_color);
    if (levels <= 1) return 0;
    uint p = 3 * primitive;
    vec2 size = vec2(textureSize(base_color, 0));
    vec2 uv0 = attr[first + 1].xy, uv1 = attr[first + 5].xy, uv2 = attr[first + 9].xy;
    float density = material_texels_per_meter(pos[p+1].xyz - pos[p].xyz, pos[p+2].xyz - pos[p].xyz,
                                              (uv1 - uv0) * size, (uv2 - uv0) * size);
    return clamp(log2(max(1.0, footprint * density)), 0.0, float(levels - 1));
}

Hit trace_hit(vec3 origin, vec3 direction, float limit, float pixel_angle, bool environment_fallback) {
    Hit hit = Hit(vec4(environment_fallback ? textureLod(environment, direction * vec3(1, 1, -1), 3).rgb : vec3(0), -1),
                  vec4(0), vec4(0), uvec4(1, 0, ~0u, ~0u));
    if (mode[2].w != 1.0) {
        hit.status.x = 4;
        return hit;
    }
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, scene, gl_RayFlagsNoneEXT, 0xff, origin, .005, direction, limit);
    while (rayQueryProceedEXT(ray)) {
        // Keep unclassified triangles in the nearest-hit decision.
        if (rayQueryGetIntersectionTypeEXT(ray, false) == gl_RayQueryCandidateIntersectionTriangleEXT)
            rayQueryConfirmIntersectionEXT(ray);
    }
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT)
        return hit;
    uint instance = rayQueryGetIntersectionInstanceCustomIndexEXT(ray, true);
    uint primitive = rayQueryGetIntersectionPrimitiveIndexEXT(ray, true);
    hit.status = uvec4(2, 0, instance, primitive);
    float distance = rayQueryGetIntersectionTEXT(ray, true);
    hit.radiance_distance.w = distance;
    if (instance != 0 || rayQueryGetIntersectionGeometryIndexEXT(ray, true) != 0 ||
        primitive < pc.mesh.x || primitive - pc.mesh.x >= pc.mesh.y)
        return hit;

#ifdef RT10_CAMERA_DONOR
    if ((pc.mesh.w & RT10_CAMERA_DONOR) != 0u) {
        hit.status.xy = uvec2(0, 1);
        return hit;
    }
#endif
    hit.status.xy = uvec2(3, 1);
    uint i = pc.mesh.z + 12 * (primitive - pc.mesh.x);
    if (i >= attr.length() || attr.length() - i < 12) return hit;
    vec2 b = rayQueryGetIntersectionBarycentricsEXT(ray, true);
    vec3 w = vec3(1.0 - b.x - b.y, b);
    vec2 uv = w.x * attr[i+1].xy + w.y * attr[i+5].xy + w.z * attr[i+9].xy;
    vec3 n = w.x * attr[i+2].xyz + w.y * attr[i+6].xyz + w.z * attr[i+10].xyz;
    vec4 t = w.x * attr[i+3] + w.y * attr[i+7] + w.z * attr[i+11];
    if (!(all(lessThan(abs(uv), vec2(1e5))) && abs(dot(n, n) - 1.0) < .5 &&
          abs(dot(t.xyz, t.xyz) - 1.0) < .5 && abs(abs(t.w) - 1.0) < .01))
        return hit;
    n = normalize(n);
    float footprint = pixel_angle * (length(origin) + distance);
    float lod = material_mip(primitive, i, footprint);
    vec2 mapped = textureLod(normal_map, uv, lod).xy * (255.0 / 127.0) - 128.0 / 127.0;
    float z = sqrt(max(0, 1.0 - dot(mapped, mapped)));
    n = normalize(to_world(n * z + mapped.x * t.xyz + mapped.y * t.w * cross(n, t.xyz)));
    if (!(dot(n, direction) < 0)) return hit;

    vec3 ambient = textureLod(environment, n * vec3(1, 1, -1), 3).rgb;
    float lambert = max(0, dot(n, pc.sun_direction.xyz));
    vec3 direct = vec3(0);
    if (lambert > 0) {
        vec3 surface = origin + direction * distance;
#ifdef RT09_WORK_BINDING
        atomicAdd(work.shadow_rays, 1);
        if (!diffuse_shadow_known(surface, pc.sun_direction.xyz, primitive)) return hit;
#else
        rayQueryEXT shadow;
        rayQueryInitializeEXT(shadow, scene, gl_RayFlagsNoneEXT, 0xff,
                              surface + n * .025, .005, pc.sun_direction.xyz, 64.0);
        while (rayQueryProceedEXT(shadow)) {
            if (rayQueryGetIntersectionTypeEXT(shadow, false) == gl_RayQueryCandidateIntersectionTriangleEXT)
                rayQueryConfirmIntersectionEXT(shadow);
        }
        if (rayQueryGetIntersectionTypeEXT(shadow, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
            direct = lambert * pc.sun_color.rgb;
        } else if (rayQueryGetIntersectionGeometryIndexEXT(shadow, true) != 0)
            return hit;
#endif
    }
    vec3 base = textureLod(base_color, uv, lod).rgb;
    uint packed = uint(clamp(textureLod(material_parameters, uv, lod).r, 0, 1) * 255.0);
    hit.radiance_distance.rgb = base * (ambient + direct) * 0.318309886;
    hit.normal_roughness = vec4(n, float(packed & 252u) / 252.0);
    hit.uv_metallic = vec4(uv, 0, 0);
#ifdef RT09_WORK_BINDING
    hit.uv_metallic.w = float(rayQueryGetIntersectionFrontFaceEXT(ray, true));
#endif
    hit.status.x = 0;
    return hit;
}

