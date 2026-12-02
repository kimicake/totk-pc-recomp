# RT13. Integrate, tune, and verify the suite

**Outcome.** Players can opt into verified ray-traced effects, see when the raster fallback is active, and return to the raster image with the same game settings.

**Read first.** RT11–RT12, [settings](../../settings.md), [contribution checks](../../../CONTRIBUTING.md#checks-by-what-you-changed), `runtime/cfg.c`, `runtime/ui_text.h`, `runtime/ui_text.c`, and `totk.ini.example`.

## Tasks

### RT13-A. Expose measured settings

Use the existing settings system for an off-by-default master setting and quality presets derived from measured ray distance, samples, geometry budget, reconstruction resolution, and memory use. Provide per-effect switches for comparison and a separate experimental reference mode. Document restart requirements when device features must be enabled at startup. Describe supported drivers, versions, and fallbacks in the project settings docs. Add text to the existing catalogs for any new menu entries.

### RT13-B. Verify the compatibility matrix

Compare raster fallback, individual effects, supported combinations, and full hybrid presets. Cover RT-capable NVIDIA and AMD devices and an actual device without RT support. Include Intel and other platforms where support is claimed. Exercise 1.4.3 and test 1.2.1 and 1.1.0 before enabling there. Exercise sequential, chunked, and asynchronous replay as supported, with relevant readback paths, HDR and SDR, native and supported upscaled rendering, frame generation, and resolution or window changes. Cover title, menus, loading, outdoor terrain, water, local lights, moving actors, the Depths, and streaming. Check that feature-off replay avoids RT capture, allocations, and dispatches.

### RT13-C. Prove resource limits and recovery

Run the baseline timing protocol for heavy scenes and enforce the recorded CPU, GPU, frame-time, hitch, and VRAM limits for each advertised preset. Include a longer streaming run and RT allocation failure under memory pressure. Verify safe fallback for optional RT initialization or allocation failure and use the existing error path for device loss. Check that a disable or restart, as documented for the setting, releases resources after the final submission and restores the raster path.

## Acceptance and handoff

- The settings probe and docs check pass. Unsupported and disabled paths use normal raster settings and are free of RT work. Feature-on configurations have no new Vulkan validation messages or gameplay readback regressions.
- Matched runs meet the recorded limits. Report timings, memory, effect coverage, and fallback frequency per tested configuration, including long runs.
- Mark unrun hardware, versions, and combinations as unverified and gate feature support accordingly. Hand off a per-effect acceptance matrix backed by stage results. Publish only compatible settings and evidence summaries that contain no game data.
