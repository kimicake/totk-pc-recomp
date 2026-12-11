#ifndef RT10_THIN_GLSL
#define RT10_THIN_GLSL

const uint RT10_THIN = 1u;
const uint RT10_CUTOUT = 2u;
const uint RT10_BLEND = 3u;

struct ThinPaths {
    vec3 reflected;
    vec3 exit_offset;
    vec3 transmitted;
    float fresnel;
    vec3 transmittance;
};

// A parallel sheet in air has the same outgoing direction as the incident ray.
// Its interior segment changes the origin and attenuates the transmitted light.
bool thin_paths(uint material, vec3 incident, vec3 normal, float thickness, float ior,
                vec3 absorption, out ThinPaths paths) {
    if (material != RT10_THIN || !(thickness > 0 && thickness <= .25 && ior > 1 && ior <= 2))
        return false;
    if (dot(incident, normal) > 0) normal = -normal;
    float ci = -dot(incident, normal);
    if (!(ci > 0)) return false;
    float eta = 1 / ior;
    float ct = sqrt(1 - eta * eta * (1 - ci * ci));
    float inside_length = thickness / ct;
    if (!(inside_length <= 1)) return false;
    vec3 inside = eta * incident + (eta * ci - ct) * normal;
    float rs = (eta * ci - ct) / (eta * ci + ct);
    float rp = (ci - eta * ct) / (ci + eta * ct);
    float fresnel = .5 * (rs * rs + rp * rp);
    float transmitted = (1 - fresnel) * (1 - fresnel);
    paths = ThinPaths(reflect(incident, normal), inside * inside_length, incident, fresnel,
                      transmitted * exp(-absorption * inside_length));
    return true;
}

#endif
