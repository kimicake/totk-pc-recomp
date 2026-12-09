// Fixed samples keep the roughness footprint tied to the reflection direction rather than the frame number.
vec3 reflection_sample(vec3 reflection, float roughness, uint sample_index) {
    const vec2 disk[4] = vec2[](vec2(0), vec2(1, 0), vec2(-.5, .8660254), vec2(-.5, -.8660254));
    // This frame is singular straight down. Narrow the fan smoothly before its orientation becomes unstable.
    vec3 half_vector = reflection + vec3(0, 1, 0);
    float length2 = dot(half_vector, half_vector);
    vec3 side = vec3(-1, 0, 0);
    if (length2 > 0) side += (2 * half_vector.x / length2) * half_vector;
    vec3 up = cross(reflection, side);
    float spread = .35 * roughness * roughness * smoothstep(0, .002, length2);
    vec2 offset = disk[sample_index];
    return normalize(reflection + spread * (offset.x * side + offset.y * up));
}

float material_texels_per_meter(vec3 ab, vec3 ac, vec2 uv_ab, vec2 uv_ac) {
    float width = max(length(ab), 1e-6);
    vec3 tangent = ab / width;
    float offset = dot(ac, tangent);
    float height = max(length(ac - offset * tangent), 1e-6);
    vec2 dx = uv_ab / width;
    vec2 dy = (uv_ac - offset * dx) / height;
    // The largest singular value bounds the gradient in every direction on the triangle.
    float x2 = dot(dx, dx), y2 = dot(dy, dy), xy = dot(dx, dy);
    return sqrt(.5 * (x2 + y2 + length(vec2(x2 - y2, 2 * xy))));
}
