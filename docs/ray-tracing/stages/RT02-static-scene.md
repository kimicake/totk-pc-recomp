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

## One-frame diagnostic

The supported test configuration is game 1.4.3 with a 1600x896 scene at 1920x1080 output, sequential
synchronous replay, fixed render scale, and scene upscaling and frame generation off. Set
TOTK_VK_RAY_QUERY=1 and TOTK_DUMP_RT02 to the requested **world milliseconds** after the save loads.
Run the executable from a build under build/. RT02 creates a directory named for the process under
build/rt02 by default. Set TOTK_DUMP_DIR to a new subdirectory of the same build root to choose a name.
The output path must use real directories within build/. The runtime captures the next present after
the selected world time. The diagnostic requires Vulkan transform feedback and takes precedence over
an ordinary TOTK_DUMP frame request when enabled. The captured raster targets, triangles and uniforms are local game data.

The allowlist covers the observed RG32F terrain grid with its height textures, one rigid camera depth
shader, and two rigid shadow shaders in the D16 cascade. The vertex and fragment shader pair must match
the allowlist. Shadow draws that discard fragments remain outside the caster set. Vertex positions come from the actual draw
before clipping, including texture displacement and vertex and instance indexing. The capture records
the bound position stream layout and range, index address and count, base vertex, base instance,
pass, and submission fence. The position stream must have the full format footprint at the lowest
possible indexed address and the index byte range must be backed. The GPU draw supplies effective
indices in replay order. The diagnostic does not scan each index on the host.
It accepts camera and rigid object constants only from the uniform snapshot actually bound to the draw.
The capture counts rejected layouts, non-indexed and indirect draws, unsupported topology, invalid
ranges, unavailable snapshots, and over-budget draws.

Run the comparison with the Python environment containing NumPy and Pillow.

    .venv\Scripts\python tools\rt02_scene.py build\<dump> build\<dir>\totk.exe build\<new-output>

The hit views sample the original depth target on a four-pixel grid. Each ray spans the recorded camera
clip planes for its pixel. The viewer compares reconstructed device depth with captured D32. Green marks agreement, blue marks a closer raster surface, and orange marks a differing
ray depth. Terrain may clip away grid fragments at tile boundaries. The viewer shows each camera
family present and reports zero matches when its rays agree with no sampled raster depth. Coverage
counts only depths strictly between zero and one that match the ray depth. Add --receiver X Y to also aim a diagnostic ray from a visible pixel toward a recorded caster
outside the camera frustum. The tool checks the hit against a CPU intersection and reports the shadow pass,
source draw and primitive. Camera and shadow eligibility are separate.

The captured c4 view and projection use row-major matrices. The tool checks their product against c4's
view-projection, transforms homogeneous clip positions into world space, and rebases the scene around
the sampled camera for Vulkan intersection. It uses the recorded viewport and clip-depth convention for
the depth comparison. Geometry and transforms are scoped to one capture. A new capture reconstructs its
own scene, including after a camera origin change or scene load.

Each capture reserves at most 32 MiB of positions and 1,024 four-byte counters. The replay writes
disjoint ranges in submission order and reads them after the frame's GPU work finishes. Matching
shadow draws share their source layout, ranges and object bytes within a capture and are deduplicated
only when each coordinate of their reconstructed vertices agrees within 1 mm. The probe builds one BLAS and one TLAS per input,
then retires their storage, scratch and descriptor resources after the query fence. The probe budgets
64 MiB of requested buffers, 262,144 triangles and 131,072 rays per batch.

Use TOTK_VK_RAY_QUERY=1 with --probe-ray-scene for the game-independent off-camera, rewrite and
rebuild fixture. File mode requires TOTK_RT02_OUTPUT to name a new file in an existing real directory
under the executable's build root. Run tests/rt02_scene_test.py for the shader-instrumentation and coordinate fixtures.
Both ray probes accept TOTK_VK_NO_RAY_QUERY=1 for the zero-dispatch capability fallback.
