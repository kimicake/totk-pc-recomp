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

## Material diagnostics

Run `totk.exe --probe-rt08-hit` with `TOTK_VK_RAY_QUERY=1` to exercise hit evaluation on an original synthetic
scene. Use `TOTK_VK_VALIDATION=1` to check the Vulkan commands. The probe prints distance, material and miss reason
and checks the interpolated UV and normal, the sRGB base-color view, mip selection, metallic response and emission.

On the v1.4.3 RT04 replay setup, `TOTK_DUMP_RT08=<world milliseconds>` requests one material-attribute capture.
It uses the same fresh output directory rules as RT02 and takes effect when RT03 through RT07 captures are idle.
The capture records eligible opaque skinned draws and, in reflection mode, verified rigid draws of the same material family.
With `material_varyings=1` in the CSV, each vertex in
`rt08-NNN.clip` has four float32 vectors in order,
the clip position and the shader's three material varyings at locations 0, 1 and 2. The bindings appear in
`rt08.csv` and `passes.txt`. The capture leaves the game's material shader and lighting outputs in place.

Set `TOTK_RT08_TRACE=1` to build the same-frame caster scene and evaluate the supported diffuse material.
Other captured triangle layouts follow RT04. The trace requires a matching camera and layer-zero cascade packet,
the original one-mip material views, and bound daylight and environment inputs. The build verifies the posed positions before admitting the material's triangles.
The diagnostic writes `rt08-material-hits.raw` after the GPU has finished. Each 64-byte record contains float32
radiance and distance, world normal and roughness, UV and metallic response, and four uint32 status fields.
Status contains the reason, material class, instance index and primitive index.
The trace retains the environment color on a miss or unsupported hit and leaves the replay's native lighting in place.

## Reflection diagnostic

Set `TOTK_RT08_REFLECTIONS=1` with `TOTK_DUMP_RT08` and the same fixed replay setup to request one reflection frame.
RT08 uses the current depth pair and packed normals and traces up to four samples per eligible class-zero pixel.
Roughness widens their footprint. The supported reflection interval ends at 20 m. The original composite keeps
its material weighting. Each unsupported or missed sample retains its share of native environment lighting.
For a verified rigid donor, the reflection pass uses its original ten-mip material views and estimates mip level
from the receiver pixel footprint and the hit triangle's largest world-to-texture gradient. It selects one donor interval
per frame. A 4096-pixel work limit bounds traversal. An overflow keeps native reflection for the frame.

With `TOTK_RT03_TIMING=1`, the same replay requests 16 consecutive reflection frames from the selected world time.
It uses completed pipeline variants, waits for the previous reader before reusing its caster arena, and records
geometry, scan and traversal times. A small counter records how many pixels had valid reflected samples.
Timing mode omits the image readback.

`rt08-reflection.raw` has four float32 values per pixel in row-major order at 1600×896. RGB contains the covered
radiance and the fourth value holds its blend weight. `rt08-reflection-status.raw` starts with two float32 vec4
bounds records, then four uint32 values per pixel. These values hold the reason, material class, mean hit distance
encoded as float32 bits, and covered sample count. Positive weights require a verified donor hit. A zero weight
keeps the native reflection. Outputs stay in the local capture directory.
