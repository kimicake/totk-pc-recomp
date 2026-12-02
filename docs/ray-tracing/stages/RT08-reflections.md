# RT08. Shade opaque hits and trace reflections

**Outcome.** Supported opaque materials reflect off-camera objects with roughness-dependent sharpness and consistent lighting.

**Read first.** RT04–RT05, RT07, `runtime/vk_exec_draw.c` for bound material state, and `runtime/vk_texture.c` for sampled views, swizzles, and lifetimes.

## Tasks

### RT08-A. Recover hit attributes and material inputs

Use instance and primitive IDs plus barycentrics to locate the verified mesh and interpolate UVs and normals. Identify material bindings for base color, roughness, metallic response, and emission where applicable. Verify color space, normal space, mip selection, and texture view lifetimes. Shade off-camera hits using verified lights, emissive inputs, and environment data. Assign a known raster or environment fallback where the material or lighting is incomplete.

### RT08-B. Replace the covered specular contribution

Start with one reflective opaque material. Trace using verified surface normals and view vectors, then add roughness-aware sampling, hit-distance reconstruction, and a bounded ray distance. Blend the covered result with existing reflection or environment contributions using the material's specular response. Preserve legacy reflection on uncovered pixels. Output hit mask, material class, distance, and miss reason for diagnostics.

## Acceptance and handoff

- A synthetic reflective surface shows an off-camera colored object. Roughness spreads the reflection consistently, and unlit or unsupported hits take their declared fallback.
- In matched game captures, the reflection follows motion and remains stable across screen edges, reveals, and changes in roughness. Existing lighting and reflections elsewhere retain their contributions.
- Record material and geometry coverage, reflection misses, and GPU cost. Hand off hit evaluation and specular blending to RT09, RT10, and RT12.
