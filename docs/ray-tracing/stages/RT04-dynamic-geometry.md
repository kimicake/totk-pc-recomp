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

## Developer capture

RT04 uses the supported RT03 v1.4.3 selected-frame configuration. Set `TOTK_VK_RAY_QUERY=1` and
`TOTK_DUMP_RT04=<world milliseconds>`. Keep the capture in a new, real subdirectory of the executable's build
root. Set `TOTK_RT04_SHADOWS=1` to apply its ray visibility in the direct-light composite. Keep this setting off
for the matched raster control. For quiet runs set `TOTK_RT03_TIMING=1` to prewarm capture variants and skip
capture exports and the CPU readback wait.

RT04 captures single-sample draws with full-frame scissors in the verified passes. The raster draw's transform
feedback supplies its posed positions. The verified skinned cascade family must have a matching opaque camera draw from the same submission, with the same index, position and joint streams, shape,
origin and skeleton bindings. The compute shader compares both draws' eye-relative positions before adding a posed triangle
to the current BLAS. It decodes the camera capture from the verified perspective and rotation.

In export-free timing mode, pass two to eight increasing world times in milliseconds separated by commas to track
one rigid mesh across selected frames. The cache supports up to 1,024 triangles from the verified rigid list
geometry. The runtime rebuilds the TLAS with the current transform at each selected frame. It reuses the rigid
BLAS when the current cascade positions agree with the cached local positions within 1 mm per component. If a
source disappears or changes, the next admitted source has a new generation. A failed comparison uses the
current cascade geometry. The timing log records when the tracked instance builds or reuses its BLAS, retires or
falls back. Run `tests/rt04_geometry_test.py` with the candidate executable for the synthetic motion, lifetime
and policy fixtures.

`tools/rt04_motion.py` takes three ordered captures from one scripted turn. Repeat
`--frame CAPTURE RIGID_DRAW SKINNED_DRAW` for each capture after supplying the executable and a new output directory.
Use draw ordinals from each capture's `rt04.csv`. The verifier compares the same frame's camera and cascade
positions, checks raster depth where the source is visible, and traces sunlight toward both sources from visible
receivers. Supply `--posed-frame CAPTURE DRAW` for each pose when the skinned actor needs a separate replay.
The verifier removes the best rigid transform between successive captured poses and checks that their shape changes.
It rebuilds the TLAS from each current transform. The fixture supports up to 16 steps per native probe. In a single-frame export capture, set
`TOTK_RT04_PROBE_INDICES` to the index count of a unique supported camera draw.
`rt03-ray-status.raw` then records unfiltered ray visibility, including over receivers that raster sunlight
already shadows. `rt04-probe-triangles.raw` records the exact GPU BLAS input for that draw.
The probe leaves the live sunlight composite on the raster path.

The cutout path admits the verified two-sided depth-writing fragment family and one current texture view, sampler and
alpha cutoff per capture. It stores raster UVs alongside vertex positions and reconstructs the fragment quad's finite
differences in the shadow cascade. The bound sampler evaluates the alpha cutoff with these gradients. If the quad
derivatives disagree on the alpha decision, the ray pass leaves the intersection uncommitted. Transparent intersections and hits outside the raster cascade
also stay uncommitted so a ray can continue. Unsupported masks, blended draws and stale texture bindings keep their
raster shadows. Cutout geometry takes up to 4,096 triangle slots inside the total 262,144 slots.

The diagnostic's `rt04-cutout-status.raw` is an 800×448 RGBA array of byte counters for confirmed cutouts, rejected
cutouts, rays that passed through a hole and stayed clear, and rays that hit farther geometry after a hole. The high bit
of the first byte marks a receiver where cutout alone reduces the composite visibility by more than one
RGBA8 step. `rt04.csv` records the
geometry source, shape and skeleton bindings and the selected cutout draws. These outputs contain local game-derived data.
