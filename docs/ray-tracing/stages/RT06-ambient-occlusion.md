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

## Developer capture

Set TOTK_VK_RAY_QUERY=1 and TOTK_DUMP_RT06=<world milliseconds> to select 16 real frames on the
RT05 sequential replay setup. Use a new real directory under the executable's build root. Set
TOTK_RT06_DEBUG=1 to export raw and reconstructed visibility and the original and substituted
lighting textures. An explicit RT05 burst takes priority if both capture times are set.

The pass folds eight fixed world-space axes into the hemisphere of the depth-derived normal.
Each ray is cosine weighted, so crossing the tangent plane changes direction at zero weight.
The ray starts 2 cm above the surface and traverses at most 1.25 m from that
origin. Blocker weight goes to zero at the radius. The raw image stores receiver validity, visibility,
native ambient visibility and nearest hit distance divided by the radius in RGBA order. Full
visibility and a saturated distance represent an open hemisphere. The 64-ray debug reference uses
the same frame and acceleration structure. The original plane, corner and off-camera geometry
calibration runs with tests/rt06_ambient_test.py. Use --reconstruct-probe with the compiled
rt05_reconstruct_test fixture to check the production ray directions on the GPU.

The admitted composite uses the private red channel for environment lighting. The red channel is
the lower of native ambient visibility and filtered ray visibility for eligible static receivers.
Preserve the native ambient input for unverified receiver footprints, draws and replay modes.
The other lighting channels keep their native values. The composite's separate emissive input and
the stock contact pass retain their original descriptors and calculations. Temporal history uses
RT05's camera reprojection, depth and normal agreement, and current static class provenance.
An encoded change in either raw or current spatial visibility rejects history. A historical
value outside the current neighborhood also rejects it. In the RT06 debug image, green shows
history weight and blue shows current spatial visibility before temporal blending. The nearest
hit distance stays in the raw image for inspection, including nearly tangent rays.
RT06 leaves Depths and unclassified surfaces on their existing lighting path.

For RT09, native environment lighting uses the single composed visibility above. A traced diffuse
transport term that already samples near-field occlusion consumes its own visibility. Blend it
with the native environment term by coverage and avoid applying the RT06 factor to traced
directions a second time. The ambient visibility texture carries no radiance or albedo.
