#ifndef RT10_INTERFACE_GLSL
#define RT10_INTERFACE_GLSL

const float RT10_WATER_IOR = 1.333;
const float RT10_RAY_MIN = .01;

struct WaterPaths {
    vec3 reflected;
    vec3 transmitted;
    float fresnel;
    bool entering;
    bool total_internal_reflection;
};

// The unit normals point out of the medium. Incident is a unit direction. The geometric normal selects the side
// and rejects shading normals whose rays would immediately cross the interface.
bool water_paths(vec3 incident, vec3 surface, vec3 wave, out WaterPaths paths) {
    if (!(dot(surface, wave) > 0)) return false;
    bool entering = dot(incident, surface) < 0;
    vec3 side = entering ? surface : -surface;
    vec3 normal = entering ? wave : -wave;
    float cos_i = -dot(normal, incident);
    if (!(cos_i > 0)) return false;
    cos_i = min(cos_i, 1.0);

    vec3 reflected = reflect(incident, normal);
    if (!(dot(reflected, side) > 0)) return false;
    float eta = entering ? 1.0 / RT10_WATER_IOR : RT10_WATER_IOR;
    float sin_t2 = eta * eta * (1.0 - cos_i * cos_i);
    if (sin_t2 >= 1) {
        paths = WaterPaths(reflected, vec3(0), 1, entering, true);
        return true;
    }

    float cos_t = sqrt(1.0 - sin_t2);
    vec3 transmitted = eta * incident + (eta * cos_i - cos_t) * normal;
    if (!(dot(transmitted, side) < 0)) return false;
    float rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    float rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    paths = WaterPaths(reflected, transmitted, .5 * (rs * rs + rp * rp), entering, false);
    return true;
}

vec3 water_transmittance(vec3 absorption, float metres) {
    return exp(-absorption * metres);
}

#endif
