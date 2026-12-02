# RT02. Recover static geometry and off-camera casters

**Outcome.** A bounded set of validated game terrain and rigid meshes can be intersected in the same coordinate space as the visible frame.

**Read first.** RT00–RT01, `runtime/nvn_api_cmd.c` (recorded draw and vertex bindings), `runtime/vk_exec_draw.c` (draw replay), `runtime/vk_usnap.c` (uniform snapshots), `runtime/vk_memory.c` (pool resolution and writes), and `runtime/vk_exec.c` (ordered replay and chunk scan).

## Tasks

### RT02-A. Verify a narrow mesh and transform path

Start with observed opaque static terrain and one rigid mesh family. Recover position format and stride, index type and range, base vertex, instance transform, and submission identity. Use the same buffer version and uniform bytes the draw sees. Resolve the conventions for world or camera-relative coordinates, origin shifts, handedness, and jitter. Compare triangle silhouettes and selected hit positions to rasterized geometry across camera translations. Count skipped layouts, indirect arguments, unsupported topology, and invalid ranges by reason.

### RT02-B. Prove geometry coverage beyond the camera

Inspect existing shadow-pass draws for compatible off-camera casters. If they are insufficient, test bounded reuse of previously observed, still-live geometry with verified streaming invalidation. Keep separate eligibility for geometry that may cast a shadow and geometry that can be shaded at a ray hit. Deduplicate draws across passes and key reused BLASes on decoded layout, source range and content generation, with explicit invalidation for rewrites, pool reuse, and streamed-out objects. Bound geometry staging, build cadence, cache retention, and TLAS size.

### RT02-C. Verify replay and lifetime

Build before the consuming rays and retire resources after the last GPU reader. Verify sequential replay first. For any enabled chunked or asynchronous path, plan at the same ordered op and preserve producer and consumer dependencies. Count geometry admitted, rejected, rebuilt, and evicted. Track build times and memory high-water marks. Keep blocking readbacks, resource allocation, and geometry decoding out of the per-draw hot path.

## Acceptance and handoff

- A debug hit view aligns with rasterized static geometry across camera movement. A caster outside the camera's visible draw set is identified by a ray cast from a visible receiver. Correlate the hit with its geometry source.
- Rewrites, pool finalization, scene reloads, and streaming do not leave stale intersections or unbounded cache growth. RT01 synthetic checks and Vulkan validation pass.
- If source identity, buffer version, or off-camera coverage is unproven, report the missing case before continuing to RT03. Hand off the supported geometry allowlist, coordinate contract, and measured build cost.
