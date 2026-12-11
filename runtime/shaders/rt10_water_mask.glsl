#ifndef RT10_WATER_MASK_GLSL
#define RT10_WATER_MASK_GLSL

uvec4 resolved_reflection(uvec4 status, uint rejected) {
    if (rejected == 0u) return uvec4(status.x | 1u, status.yzw);
    if ((status.x & 2u) != 0u) return uvec4(status.x & ~1u, 0u, status.zw);
    return uvec4(0x101u, rejected, 0u, 0u);
}

#endif
