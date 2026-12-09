const uint DIFFUSE_HIT = 0;
const uint DIFFUSE_SKY = 6;
const uint DIFFUSE_CLEAR_SEGMENT = 7;
const uint DIFFUSE_UNCOVERED = 8;

vec3 diffuse_sample(vec3 normal, uint i, uint count, float phase) {
    float u = (float(i) + .5) / float(count);
    float angle = 6.283185307 * fract(float(bitfieldReverse(i)) * 2.3283064365e-10 + phase);
    // The sign keeps this frame well-conditioned at both poles.
    float sign_z = normal.z >= 0 ? 1 : -1;
    float a = -1 / (sign_z + normal.z);
    float b = normal.x * normal.y * a;
    vec3 tangent = vec3(1 + sign_z * normal.x * normal.x * a, sign_z * b, -sign_z * normal.x);
    vec3 bitangent = vec3(b, sign_z + normal.y * normal.y * a, -normal.y);
    return normal * sqrt(1 - u) + (tangent * cos(angle) + bitangent * sin(angle)) * sqrt(u);
}

uint diffuse_miss(float range, float covered_distance, float sky_distance) {
    if (sky_distance > 0 && sky_distance <= min(range, covered_distance)) return DIFFUSE_SKY;
    return covered_distance >= range ? DIFFUSE_CLEAR_SEGMENT : DIFFUSE_UNCOVERED;
}

struct DiffuseEstimate {
    vec3 sum;
    float luminance_squared;
    uint hits, sky, clear_segment, unknown;
};

void diffuse_accumulate(inout DiffuseEstimate result, vec3 radiance, uint status) {
    if ((status == DIFFUSE_HIT || status == DIFFUSE_SKY) &&
        all(greaterThanEqual(radiance, vec3(0))) && all(lessThanEqual(radiance, vec3(64)))) {
        result.sum += radiance;
        float luminance = dot(radiance, vec3(.2126, .7152, .0722));
        result.luminance_squared += luminance * luminance;
        result.hits += uint(status == DIFFUSE_HIT);
        result.sky += uint(status == DIFFUSE_SKY);
    } else if (status == DIFFUSE_CLEAR_SEGMENT) {
        ++result.clear_segment;
    } else {
        ++result.unknown;
    }
}

vec4 diffuse_pixel(DiffuseEstimate result, uint count) {
    float covered = float(result.hits + result.sky);
    // Cosine sampling cancels the receiver's Lambert factor and PDF.
    return vec4(result.sum / max(1, covered), covered / float(count));
}
