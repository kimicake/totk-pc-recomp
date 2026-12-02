# RT10. Trace water and supported transmission

**Outcome.** Water reflects nearby geometry and refracts submerged geometry. Verified transmissive materials can add the same effects where their pass inputs are available.

**Read first.** RT04–RT05, RT08, the RT00 water pass map, and `runtime/vk_exec.c` and `runtime/vk_exec_draw.c` for ordering, attachment feedback, copies, and blend state.

## Tasks

### RT10-A. Identify the water interface

Locate a known water surface draw and its camera, normal, material, and depth inputs. Verify how the pass samples the opaque scene and when it blends water into it. Derive wave normals from matching draw inputs. Trace reflection and refraction from the water surface against the validated scene. Apply Fresnel weighting, absorption, and a bounded underwater path. Retain the game's water shading when the surface, boundary, or background cannot be validated.

### RT10-B. Admit supported transmission

Classify a thin transmissive material separately from cutout foliage and ordinary alpha blending. Check layer order and use a verified thickness or interface model. Handle total internal reflection where applicable. Preserve raster order and blending for particles, fog cards, and unclassified surfaces. Provide a mask for visualizing which pixels used each path.

## Acceptance and handoff

- A synthetic water interface reflects an off-camera marker and displaces a submerged marker by the expected amount. Vary angle and water depth. Exercise the total-internal-reflection case when the camera can view the interface from below.
- Check moving water, the shore, above- and below-water views, and a verified thin transmissive surface. The seam, reflection and refraction mix, and draw ordering remain stable. Unknown surfaces take the declared fallback.
- Confirm that scene copies and gameplay readbacks still see their intended contents. Hand off the water boundary, interface, and transmittance inputs to RT11 and RT12.
