#include "rt08_sampling.glsl"

layout(local_size_x = 32) in;
layout(binding = 0) uniform accelerationStructureEXT scene;

struct Hit {
    vec4 radiance_distance;
    vec4 normal_roughness;
    vec4 uv_metallic;
    uvec4 status; // reason, material class, instance, primitive
};
struct Request {
    vec4 origin_min;
    vec4 direction_max;
    vec4 fallback; // w is the reflection sample index in the original fixture
    vec4 light_direction;
    vec4 light_irradiance;
    vec4 environment_irradiance; // w: complete lighting inputs
    vec4 reflection; // optional receiver normal and perceptual roughness
};
struct Vertex {
    vec4 normal;
    vec2 uv;
};
struct Material {
    uvec4 mesh; // first vertex, triangle count, geometry index, material class
    vec4 surface; // roughness, metallic, view-relative base-color LOD
    vec4 emission;
};
layout(std430, binding = 1) writeonly buffer Results { Hit hits[]; };
layout(std430, binding = 2) readonly buffer Rays { Request rays[]; };
layout(std430, binding = 3) readonly buffer Vertices { Vertex vertices[]; };
layout(std430, binding = 4) readonly buffer Materials { Material materials[]; };
layout(binding = 5) uniform sampler2D base_color;

const uint NO_TRIANGLE = 1;
const uint UNKNOWN_MATERIAL = 2;
const uint INVALID_ATTRIBUTES = 3;
const uint INCOMPLETE_LIGHTING = 4;
const uint INVALID_RAY = 5;
const uint OPAQUE_MATERIAL = 1;

Hit evaluate(Request request) {
    Hit hit = Hit(vec4(request.fallback.rgb, -1), vec4(0), vec4(0), uvec4(NO_TRIANGLE, 0, ~0u, ~0u));
    float magnitude = dot(request.direction_max.xyz, request.direction_max.xyz);
    if (!(abs(magnitude - 1.0) < 1e-4 && request.origin_min.w >= 0.0 &&
          request.origin_min.w < request.direction_max.w && !isinf(request.direction_max.w) &&
          all(lessThan(abs(request.origin_min.xyz), vec3(1e7))))) {
        hit.status.x = INVALID_RAY;
        return hit;
    }

    vec3 direction = request.direction_max.xyz;
    if (any(notEqual(request.reflection.xyz, vec3(0)))) {
        if (!(abs(dot(request.reflection.xyz, request.reflection.xyz) - 1.0) < 1e-4 &&
              request.reflection.w >= 0 && request.reflection.w <= 1 &&
              request.fallback.w >= 0 && request.fallback.w < 4)) {
            hit.status.x = INVALID_RAY;
            return hit;
        }
        direction = reflection_sample(reflect(direction, request.reflection.xyz),
                                      request.reflection.w, uint(request.fallback.w));
    }
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, scene, gl_RayFlagsNoneEXT, 0xff,
        request.origin_min.xyz, request.origin_min.w, direction, request.direction_max.w);
    while (rayQueryProceedEXT(ray)) {
        // Keep an unclassified triangle in the nearest-hit decision so it can select native reflection.
        if (rayQueryGetIntersectionTypeEXT(ray, false) == gl_RayQueryCandidateIntersectionTriangleEXT)
            rayQueryConfirmIntersectionEXT(ray);
    }
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT)
        return hit;

    uint instance = rayQueryGetIntersectionInstanceCustomIndexEXT(ray, true);
    uint primitive = rayQueryGetIntersectionPrimitiveIndexEXT(ray, true);
    hit.radiance_distance.w = rayQueryGetIntersectionTEXT(ray, true);
    hit.status = uvec4(UNKNOWN_MATERIAL, 0, instance, primitive);
    if (instance >= materials.length()) return hit;
    Material material = materials[instance];
    if (material.mesh.w != OPAQUE_MATERIAL || material.mesh.z != rayQueryGetIntersectionGeometryIndexEXT(ray, true))
        return hit;

    hit.status.xy = uvec2(INVALID_ATTRIBUTES, material.mesh.w);
    if (!(all(greaterThanEqual(material.surface.xyz, vec3(0))) &&
          all(lessThanEqual(material.surface.xy, vec2(1))) &&
          material.surface.z < float(textureQueryLevels(base_color)))) return hit;
    uint count = uint(vertices.length());
    uint first = material.mesh.x;
    if (first > count || primitive >= material.mesh.y || primitive >= (count - first) / 3)
        return hit;
    first += 3 * primitive;
    vec2 b = rayQueryGetIntersectionBarycentricsEXT(ray, true);
    vec3 weight = vec3(1.0 - b.x - b.y, b);
    Vertex a = vertices[first], c = vertices[first + 1], d = vertices[first + 2];
    vec2 uv = weight.x * a.uv + weight.y * c.uv + weight.z * d.uv;
    vec3 n = weight.x * a.normal.xyz + weight.y * c.normal.xyz + weight.z * d.normal.xyz;
    n = transpose(mat3(rayQueryGetIntersectionWorldToObjectEXT(ray, true))) * n;
    float length_squared = dot(n, n);
    if (!(length_squared > 1e-12 && length_squared < 1e12 && all(lessThan(abs(uv), vec2(1e5)))))
        return hit;
    n *= inversesqrt(length_squared);
    if (!(dot(n, direction) < 0)) return hit;

    hit.normal_roughness = vec4(n, material.surface.x);
    hit.uv_metallic = vec4(uv, material.surface.y, 0);
    if (request.environment_irradiance.w == 0) {
        hit.status.x = INCOMPLETE_LIGHTING;
        return hit;
    }

    vec3 base = textureLod(base_color, uv, material.surface.z).rgb;
    vec3 light = request.environment_irradiance.rgb +
        request.light_irradiance.rgb * max(0.0, dot(n, request.light_direction.xyz));
    hit.radiance_distance.rgb = material.emission.rgb +
        (1.0 - material.surface.y) * base * light * 0.318309886;
    hit.status.x = 0;
    return hit;
}
