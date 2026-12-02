# RT04. Add moving and alpha-cutout geometry

**Outcome.** Validated actors, moving objects, and cutout foliage take part in ray traversal as they move and stream.

**Read first.** RT02–RT03, `runtime/vk_usnap.c`, the per-object section of `runtime/vk_exec_draw.c`, `runtime/vk_mvprev.c`, `runtime/vk_texture.c`, and the [Vulkan acceleration-structure rules](https://docs.vulkan.org/spec/latest/chapters/accelstructures.html).

## Tasks

### RT04-A. Track moving and deformed meshes

Reuse the rigid BLAS with the current transform for rigid motion. For supported skinned or vertex-deformed draws, verify the posed positions against raster output before admitting the mesh. Reuse a proven shader position path where practical. Refit only when the build flags, topology, and counts allow it. Rebuild when incompatible input changes or when measured refit quality degrades. Associate instance IDs and generations with pose, culling, LOD, and despawn events.

### RT04-B. Match cutout visibility

Start with an identified foliage or masked material family. Preserve UV selection, texture view, sampler, alpha threshold, and face rules. Reject transparent candidate intersections and continue traversal. Treat unsupported alpha or deformation conservatively with the existing lighting path. Verify opaque, two-sided cutout, and blended draws as distinct cases.

## Acceptance and handoff

- A moving rigid object and an animated actor cast shadows that track the rendered geometry, including after a fast camera turn. A foliage fixture casts patterned shadows through its holes.
- Spawn, despawn, LOD, texture rebinding, and streaming leave no ghost casters. Repeated runs keep build time, update count, and memory within recorded limits.
- Hand off tested instance IDs and generations, usable vertex attributes, and coverage by material and geometry family to RT05 and RT08.
