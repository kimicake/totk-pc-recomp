# RT06. Add ray-traced ambient occlusion

**Outcome.** Nearby scene geometry reduces ambient light at opaque surfaces, including contributions from occluders outside the camera view.

**Read first.** RT02, RT04–RT05, the RT00 lighting target map, and `runtime/vk_contact.c` for the current post-composite timing.

## Tasks

### RT06-A. Trace bounded ambient visibility

Use verified receiver normals and finite-radius hemisphere rays. Calibrate the radius in scene units with a plane, a corner, and an isolated object. Record raw visibility and hit distances. Reconstruct with RT05, respecting edges and disocclusions.

### RT06-B. Integrate with ambient lighting

Identify the existing ambient occlusion signal or a separable ambient contribution. Blend or replace only the covered part. Preserve direct and emissive light. Provide a handoff for RT09 so traced diffuse transport and ambient occlusion do not darken the same visibility term twice.

## Acceptance and handoff

- The corner and off-camera fixtures show occlusion within the chosen radius. An open plane approaches full ambient visibility and emissive surfaces retain their radiance.
- Camera panning and reveal tests show stable contacts without screen-edge loss or lingering dark trails. Missing or unclassified input retains the existing ambient result.
- Report sample count, radius, coverage, and GPU cost. Supply the ambient blend contract to RT09.
