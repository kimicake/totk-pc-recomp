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
