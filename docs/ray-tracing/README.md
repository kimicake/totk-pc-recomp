# Ray-tracing implementation stages

This is the proposed sequence for adding ray-traced effects to TotK Recomp's NVN-to-Vulkan replay renderer. Rasterization supplies the primary image for the gameplay effects. The experimental reference path tracer comes after the scene and material contracts are proven. Every stage starts unverified.

| Stage | Deliverable | Depends on |
| --- | --- | --- |
| [RT00](stages/RT00-baseline.md) | Reproducible baseline and render-pass contract | — |
| [RT01](stages/RT01-vulkan-ray-queries.md) | Optional Vulkan ray queries with a synthetic hit test | RT00 |
| [RT02](stages/RT02-static-scene.md) | Static geometry, transforms, and off-camera caster coverage | RT01 |
| [RT03](stages/RT03-directional-shadows.md) | Ray-traced sun shadows with stable penumbrae | RT02 |
| [RT04](stages/RT04-dynamic-geometry.md) | Moving, skinned, and alpha-cutout geometry | RT03 |
| [RT05](stages/RT05-reconstruction.md) | Temporal denoising and spatial reconstruction | RT04 |
| [RT06](stages/RT06-ambient-occlusion.md) | Ray-traced ambient occlusion | RT05 |
| [RT07](stages/RT07-local-lighting.md) | Ray-traced shadows for local lights | RT05 |
| [RT08](stages/RT08-reflections.md) | Hit materials and opaque specular reflections | RT05, RT07 |
| [RT09](stages/RT09-global-illumination.md) | Diffuse bounce lighting and sky visibility | RT06, RT07, RT08 |
| [RT10](stages/RT10-water-and-transmission.md) | Water reflections, refraction, and supported transmission | RT08 |
| [RT11](stages/RT11-volumetrics-and-caustics.md) | Fog shadowing and water caustics | RT07, RT09, RT10 |
| [RT12](stages/RT12-reference-path-tracing.md) | Experimental camera-ray path tracing | RT09, RT10 |
| [RT13](stages/RT13-integration.md) | Effect presets, compatibility coverage, and release evidence | RT11, RT12 |

Proceed once the listed dependencies have evidence for the behavior the next stage consumes. RT03 first proves hard sun shadows on static opaque casters. Its penumbra acceptance uses a high-sample local comparison, while RT05 owns the low-sample reconstruction needed for gameplay. RT12 has its own experimental quality and performance targets.

## Shared checks

- Read [AGENTS.md](../../AGENTS.md), [Graphics](../architecture.md#4-graphics), and the named code before editing. Use [Maxwell behavior](../maxwell.md) when checking replay semantics.
- Use [the run guide](../agents/running.md) and [contribution checks](../../CONTRIBUTING.md#checks-by-what-you-changed). For a runtime change, build and run `--selftest`, the relevant runtime probes, and the stage's focused fixture before the applicable gameplay checks. Use `TOTK_VK_VALIDATION=1` for Vulkan correctness and separate quiet runs for timings.
- Compare the same scene, save, input, version, settings, and world-time window. Record GPU, driver, resolution, render scale, replay mode, build revision, commands, and expected and observed results. Use the [performance protocol](../../CONTRIBUTING.md#performance-measurements) for frame-path changes. Track CPU replay cost, GPU pass time, p99 frame time, hitches, and peak and steady VRAM.
- Keep rays opt-in. With the feature off or unavailable, use the existing raster path and settings. With the feature on, fall back locally when a frame, surface, or light lacks proven inputs. Report fallback coverage alongside visual and performance results.
- Keep game-derived captures, shaders, geometry, logs containing game data, and local results under ignored `build/` or `generated/` as applicable. Use original synthetic fixtures for public tests and summarize observations in text. Follow the repository's staged content check before proposing a commit.
- A skipped check stays unverified. Gate feature support to the versions, scenes, and configurations covered by evidence.

## Stage prompts

Use the [ray-tracing prompts](PROMPTS.md) to implement one task, run one stage in goal mode, verify an existing candidate on named setups, request a read-only review, or resume interrupted work.
