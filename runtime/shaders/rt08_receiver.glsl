#ifndef RT08_RECEIVER_CLASS
#define RT08_RECEIVER_CLASS 0
#endif

const ivec2 SIZE = ivec2(1600, 896);

bool screen_receiver(ivec2 pixel, vec4 projection, vec4 clip_depth,
                     out vec3 p, out vec3 n, out float roughness) {
#if RT08_RECEIVER_CLASS != 0
    if (int(round(texelFetch(classes, pixel, 0).r * 255)) != RT08_RECEIVER_CLASS) return false;
#else
    if (texelFetch(classes, pixel, 0).r != 0) return false;
#endif
    float linear = texelFetch(linear_depth, pixel, 0).r;
    float raster = texelFetch(device_depth, pixel, 0).r;
    float z = fma(linear, projection.w - projection.z, projection.z);
    float expected = .5 + .5 * (fma(-z, clip_depth.x, clip_depth.y) /
                               fma(-z, clip_depth.z, clip_depth.w));
    if (!(linear > 0 && raster > 0 && raster < 1 && z <= 64 && abs(raster - expected) <= 2e-7))
        return false;

    vec4 pack = texelFetch(packed_normal, pixel, 0);
    uint signs = uint(round(pack.b * 255));
    vec2 xy = vec2((signs & 2u) != 0u ? pack.r : -pack.r, (signs & 1u) != 0u ? pack.g : -pack.g);
    float radius2 = dot(xy, xy);
    if (!(radius2 <= 1.0)) return false;
    n = vec3(2 * xy * sqrt(1 - radius2), 1 - 2 * radius2);
    vec2 uv = (vec2(pixel) + .5) / vec2(SIZE);
    p = vec3((uv * vec2(2, -2) + vec2(-1, 1)) * z / projection.xy, -z);
    roughness = float(uint(round(pack.a * 255)) & 252u) / 252.0;
    return true;
}

