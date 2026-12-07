# RT05. Reconstruct low-sample effects

**Outcome.** A low-sample directional shadow converges during camera and object motion, with reusable inputs for subsequent effects.

**Read first.** RT03–RT04, `runtime/vk_dlaa.c`, `runtime/vk_mvprev.c`, `runtime/vk_mvcheck.c`, and `runtime/vk_fsr3.cpp`. Verify the motion-vector, resolution, and jitter conventions before reusing temporal inputs.

## Tasks

### RT05-A. Reproject and reject history

Start with the directional visibility and hit-distance signals. Reproject each new frame using verified motion, depth, normal, and jitter. Reject disocclusions and invalid object history. Reset on cuts, level or camera mode changes, missing inputs, effect toggles, and resolution changes. Keep history separate per effect and advance it once per real scene frame. Use a current-frame spatial filter when motion is unavailable.

### RT05-B. Reconstruct at the scene resolution

Add edge-aware spatial filtering and upsampling using depth and normals. Keep a debug view of raw samples, history weight, rejected pixels, and final output. Compare low-sample output to RT03's high-sample reference. Verify where reconstructed signals enter the scene relative to DLAA, DLSS, FSR, and frame generation.

## Acceptance and handoff

- Stationary, camera-pan, animation, cut, and occluder-reveal sequences meet the recorded reference error and temporal stability limits. A newly revealed surface promptly loses stale history.
- Resizing, load, feature disable and re-enable, and supported upscaler changes reset history correctly. Generated frames never advance history.
- Report raw versus reconstructed error, filter GPU time, and history memory. Hand off the input, reset, and debug contracts to the effect stages.

## Developer replay

On v1.4.3, use RT04's fixed 1600×896 scene, synchronous sequential replay, scene upscaling and frame generation off.
Enable ray queries with `TOTK_VK_RAY_QUERY=1`. Set `TOTK_DUMP_RT05=<world milliseconds>` to start a 16-frame burst.
`TOTK_RT05_SHADOWS=1` selects one direction per eligible half-resolution receiver from RT03's 64-point sun disk.
Mode `2` traces the full disk. Enabling the scheduled capture reserves its private GPU resources during boot, before guest code runs. The game warms the coverage variants during loaded gameplay and the caster variants in the final two seconds before the requested world time, then starts ray tracing at that time. If a camera change exposes a new caster pipeline during the burst, the game queues that variant and keeps drawing with its raster pipeline until the variant is ready. A burst rebuilds RT04's current posed and cutout casters. The single capture arena waits
for the preceding submission before reuse. Use a fresh `TOTK_DUMP_DIR` under the executable's build root.

RT05 reads the current sunlight, the two verified depth images and the matching camera at RT03's direct-light pass.
The camera maps a receiver into the preceding scene's render pixels. On this path both camera samples have zero jitter.
G-buffer target 0 supplies the motion class in physical green after the current pass records a draw that replaces green.
A draw that can change receiver depth without replacing green marks its nearest fragment depth in the private coverage buffer.
A receiver with a nearer or coplanar mark uses current-frame spatial filtering. A tracked class-only write can also invalidate its pixels.
The known binary modulation pass retires pixels where it clears green. Cold tracking pipelines share a 6 ms wait budget per real frame.
A pipeline that is still unavailable retires the class guide for the scene while later variants can still queue.
The intervening depth downsample must bind that image and sample its material channel from physical red. The guide must
have one mip and layer and exclude storage-image writes. Clearing or copying over its image retires it for the frame.
History requires a receiver inside the previous viewport before texel rounding.
Only class-zero footprints with a matching previous depth and world normal can accumulate. A changed nearby hit,
a hit/miss change at any blocker distance, a disocclusion or a value outside the current neighborhood discards that history.
A single ray cannot distinguish an independently moving shadow edge from a different disk sample. Other receiver classes and missing
class data get the current spatial result. A missing light, scene or composite retains raster lighting. A write outside the verified producers retires the affected reconstruction input before the composite.
Storage writes use the image selected for the recorded descriptor. Resumed G-buffer passes can write the paired depth views or use the observed depth-tested linear-depth shaders. The ray shader checks that both depth inputs agree at each receiver.

Directional visibility owns two 800×448 history buffers. Each 16-byte record holds depth in metres, a world normal,
filtered visibility and sample count, raw visibility and contact-range blocker distance. History advances once per
admitted real scene when a GPU occlusion query confirms that the verified direct-light draw covered samples.
The first verified draw in each scene may use private light. Subsequent draws keep native lighting.
The producer and final filter use an 800×448 base-mip, first-layer sunlight target. The composite
requires the corresponding native 800×448 RGBA descriptor with an identity channel mapping. Admission checks the views
and samplers already bound for the draw.
Depth and normal inputs must have one mip and preserve the channels read by reconstruction and contact shading.
The history query result is read after the existing wait before reusing the capture arena. The admitted direct-light
fragment shader records each pixel that passed its depth test in a full-resolution mask. The native class-zero composite
also records the pixels it may replace. The other verified material draws use disjoint depth classes. The contact pass
keeps its native march on uncovered or replaced pixels and when a later write invalidates its inputs. Additive RGB draws
preserve the prior contribution. An active guest occlusion query, missing coverage pipeline or device without fragment
storage atomics keeps the draw on native lighting.
RT05 checks the observed triangle and quad packets in guest index buffers. A pending GPU write leaves the draw on native lighting. The direct-light composite requires the verified 350-tile packet and full-resolution material depth draw. A later clear, copy or depth write retires that input until the verified draw runs again.
Unverified packets use the native lighting path.
The G-buffer, direct-light composite and contact pass must use the base mip and first layer of the same 1600×896 packed-float scene color. Other views, discarded draws and color-masked composites keep raster lighting. A skipped scene, new target, changed projection or settings, discontinuous world clock,
camera cut, changed game camera context or interrupted composite starts a new history. Scene scaling, jittered upscaling, and frame generation
fall outside RT04's capture contract. The sunlight composite applies its original depth- and normal-guided upsampling
at scene resolution, before post-processing and presentation.

With `TOTK_RT05_DEBUG=1`, each admitted frame writes `rt05-NN-debug.raw` (800×448 RGBA8). The channels hold raw
visibility, history weight, zero-weight mask and filtered visibility. The one-ray mode also writes a 64-ray reference
from the same geometry and light. The other raw files contain the raster and corrected light, filtered ray status,
linear depth and the class buffer when available. These files stay in local build directories.

    .venv/Scripts/python.exe -B tools/rt05_debug.py build/<capture>/rt05-15-debug.raw build/<new-view>.png

Build and run the original GPU fixture with UCRT64 Clang and Vulkan headers. It dispatches the same reconstruction
shader with controlled motion, depth, class and blocker changes.

    C:/msys64/ucrt64/bin/clang++.exe -std=c++17 -O2 tests/rt05_reconstruct_test.cpp -lvulkan-1 -o build/rt05-reconstruct-test.exe
    build/rt05-reconstruct-test.exe
