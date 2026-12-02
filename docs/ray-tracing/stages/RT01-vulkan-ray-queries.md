# RT01. Prove the optional Vulkan ray-query path

**Outcome.** A known ray hits a known triangle on supported Vulkan devices. Other devices use the existing renderer.

**Read first.** RT00, `runtime/vk_device.c` (`create_device`, `probe_vkdevice`), `runtime/vk_caps.c` (`vk_caps_init`), `runtime/vk_sync.c`, `runtime/vk_rec.c`, and `tools/build_shaders.py`. Use the [Khronos ray-tracing guide](https://docs.vulkan.org/guide/latest/extensions/ray_tracing.html) for feature and synchronization requirements.

## Tasks

### RT01-A. Gate feature and resource creation

Check `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, their effective dependencies, buffer device address, the required descriptor features, and relevant build, alignment, and format limits on the selected physical device. Extend the existing device feature chain and allocator. Start with the existing graphics queue and a compute shader. Enable the extensions and feature structs only as needed. Report the reason for fallback once and use the current raster path on an unsupported or disabled configuration.

### RT01-B. Build and query a synthetic scene

Use one mesh in a bottom-level acceleration structure (BLAS) and two transformed instances in a top-level acceleration structure (TLAS). Check hits, misses, expected distances, and instance identity against analytic results. Record the barriers for uploads, BLAS builds, TLAS builds, and compute reads. Retire descriptors, storage, and scratch by the last submission that uses them. Exercise rebuild, teardown, and failure to allocate through the synthetic probe.

## Acceptance and handoff

- The synthetic probe passes without game files and reports hit and miss results within the RT00 fixture tolerance, including after an instance transform changes.
- Validation reports no new messages during repeated build, trace, reuse, and teardown. Deliberately disable capabilities and confirm that device initialization and standard rendering still work. Record actual unsupported-hardware coverage separately.
- With ray tracing disabled, the probe or instrumentation shows zero ray dispatches and zero acceleration-structure or RT scratch allocations. Hand the feature contract and submission lifetime rules to RT02.

## Probe and feature contract

Use `TOTK_VK_RAY_QUERY=1` with `totk.exe --probe-ray-query`. The probe works without game files. Add
`TOTK_VK_VALIDATION=1` for the validation layer or `TOTK_VK_NO_RAY_QUERY=1` to force the unsupported path.
The disabled or unavailable probe prints its zero work counts and reports a skip. Gameplay uses the raster renderer.

Ray-query support belongs to the selected Vulkan device. The probe uses two fixed descriptors and records on the
graphics queue. Build uploads must be visible to AS build reads, BLAS writes to TLAS build reads, and TLAS writes
to compute ray-query reads. GPU result writes must be made visible to host reads. Keep the acceleration structures,
their backing buffers, scratch, command storage and descriptor sets alive until the last submission using them
completes. The synchronous probe waits on that submission's fence before rebuilding, reusing or destroying resources.
