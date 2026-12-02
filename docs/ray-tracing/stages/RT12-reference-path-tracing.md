# RT12. Add an experimental reference path tracer

**Outcome.** A bounded reference mode traces camera rays and multiple light bounces through verified geometry and materials.

**Read first.** RT08–RT10 and the [Khronos ray-tracing guide](https://docs.vulkan.org/guide/latest/extensions/ray_tracing.html). If a dedicated pipeline is needed, use the [Vulkan ray-tracing pipeline and shader binding table specification](https://docs.vulkan.org/spec/latest/chapters/raytracing.html).

## Tasks

### RT12-A. Trace camera rays and light transport

Use the same scene and hit data as the gameplay effects. Trace primary rays from the verified camera, then bounded diffuse, specular, and supported transmission bounces. Evaluate verified lights and emission and accumulate linear radiance. Start with compute ray queries. Consider a dedicated `VK_KHR_ray_tracing_pipeline` only if profiling or shader requirements justify it. Gate that path independently and verify shader binding table layout, alignment, and lifetime if introduced.

### RT12-B. Add progressive accumulation

Start with a stationary camera and test scenes with known material and lighting values. Reset accumulation when camera, geometry, materials, lights, resolution, or settings change. Keep a bounded sample and bounce budget. Show unsupported-hit coverage in a debug view, and keep this mode behind its own experimental switch. Preserve the normal game's queries, readbacks, and presentation when previewing the reference image.

## Acceptance and handoff

- A synthetic enclosed scene converges toward a recorded numerical reference with diffuse bounce, a specular reflection, and a transmission case. Test camera rays separately from the raster G-buffer.
- A stable supported game view accumulates and resets after a camera, lighting, or scene change. The report identifies which scene content could be shaded and what fell back.
- Record sample and bounce counts, convergence, dispatch time, and memory. Reference mode has a separate budget from hybrid gameplay and is documented as experimental in RT13.
