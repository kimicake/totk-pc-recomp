# RT00. Establish the baseline

**Outcome.** A repeatable raster baseline and a map of the render inputs each ray-tracing effect needs.

**Read first.** [Graphics](../../architecture.md#4-graphics), [Running and observing](../../agents/running.md), [Maxwell behavior](../../maxwell.md), `runtime/vk_contact.c` (`vk_contact_plan`), `runtime/vk_exec.c` (`scan_contact`), and `runtime/vk_dlaa.c` for temporal input handling.

## Tasks

### RT00-A. Establish scene and timing fixtures

Use 1.4.3 as the first measured build with prepared shaders. Record a sunlit outdoor view with an off-camera caster candidate, a moving foliage or character view, a cave or Depths view, a local-light view, and a water view. Add scripted camera cuts and streaming transitions. Define synthetic equivalents for known ray hits, moving instances, and material and lighting tests.

### RT00-B. Map replay inputs and ownership

Use `TOTK_DUMP` and `passes.txt` to locate depth, G-buffer channels, scene color, lighting targets, water and transparency, upscaling, and HDR. Record producer, consumer, lifetime, coordinate space, jitter, and how the pass is recognized. Identify game-visible consumers, including copies, queries, and readbacks. Track availability of transforms, light parameters, material bindings, and off-camera geometry as open questions until each is verified.

### RT00-C. Define comparison criteria

Collect screenshots, validation messages, and at least two whole timing runs per side when comparing configurations. Time outside screenshot runs. Record the hardware and scene-specific limits used for later stage decisions, including acceptable image error for numeric fixtures, frame time, spikes, and VRAM. Establish the ray-tracing-off baseline with matching settings, including the existing contact shadow setting.

## Acceptance and handoff

- Runs reach the world and match scene, resolution, camera, and game-time window. Save copies and recordings stay local.
- The pass map distinguishes observed inputs from unknowns and identifies a candidate visual-only insertion point before post-processing.
- Baseline results include validation message kinds, frame timing, hitches, VRAM, and repeatability limits. Hand the pass map to RT01 and RT02.
