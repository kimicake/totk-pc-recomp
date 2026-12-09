# RT07. Trace shadows for local lights

**Outcome.** Verified point and spot lights cast bounded hard or soft shadows while keeping their original color, attenuation, and cones.

**Read first.** RT03–RT05, the RT00 map of the game's lighting passes, and the lighting-pass draw and dispatch state in `runtime/vk_exec_draw.c`.

## Tasks

### RT07-A. Recover the light inputs

Identify one existing local-light family before expanding coverage. Correlate observed light buffers with dumps and captures. Validate positions, range, intensity, color, spot angle, and the coordinate space of each input. Use source extent only for known emitters. Define how lights are selected within a bounded per-frame ray budget and preserve existing lighting for the remaining lights.

### RT07-B. Apply per-light visibility

Trace from receiver to the selected light or sampled emitter location, with a ray that ends at the light. Apply the result only to that light's direct contribution. Track light motion and identity for reconstruction. Use the original shadow and attenuation behavior where the light or occluders cannot be classified.

## Acceptance and handoff

- In a two-light fixture, blocking one light preserves the other. An occluder beyond the emitter has no effect. Moving a supported point or spot light updates the shadow and spot boundary.
- Matched local-light captures show no double darkening, visible light-selection churn, or stale shadows when lights appear, move, or vanish.
- Record eligible light families, selected and skipped counts, the budget, and cost. Provide the verified lighting inputs to RT08, RT09, and RT11.

## Developer capture

Set `TOTK_DUMP_RT07=<world milliseconds>` to request a 16-frame local-light experiment on the
v1.4.3 sequential replay setup used by RT05. Enable `TOTK_VK_RAY_QUERY=1` and choose a new real
directory under the executable's build directory with `TOTK_DUMP_DIR`. Omit `TOTK_DUMP_RT07`
for raster lighting. RT05 and RT06 requests take precedence over RT07. RT07 reserves its
resources once the world clock reaches the two seconds before the requested capture.

The verified native point-volume shader uses fragment c4 row 4 xyz for world position, row 5 xyz
for view position, row 0 x for proxy radius, row 0 y for radial attenuation, and row 3 xyz for the
combined color and intensity. Camera c3 rows 7–9 transform the view positions into world space.
The native cube, depth offset and fade remain in the visibility calculation. The same fragment
shader still computes color and both direct-light targets before their original additive blend.

RT07 matches the warm point-light family and prioritizes up to two observed lights. After it
observes a supported native program, it plans from the first recorded point packet for that program
and the verified lighting targets. The plan excludes explicitly disabled draws and reuses the
draw-time depth, blend, raster, index, viewport, warm-profile and point-camera checks. It
excludes draws that replay clips to an empty scissor. Before a draw can compete, the plan verifies
the unmodified linear-depth binding, the source proxy and the ray bound. A matching draw with an unresolved binding or render condition leaves the
lighting pass on raster. The plan uses the current packet's already evaluated render condition.
The chosen draw must match the replayed command occurrence.
A definite attachment or full texture clear of either verified depth image ends the plan for that receiver.
Other possible depth writes put candidates before and after the write into separate groups. A light
with candidates in both groups stays on raster. A different light can still trace if the proof survives to its draw.
Zero-count draws and rasterizer discard do not retire the proof. A point can trace
at a retained position or at an uncontested prediction within 0.5 m. When several candidates
share one position, the previous native radius, radial attenuation and intensity can corroborate
one draw. A match at the previous position and a match at its prediction leave both draws raster.
When a light replaces one in a full selection, it stays on raster for one additional observation.
The same hold applies to a nearby point whose profile changed and whose position matches neither the previous position nor its prediction.
The plan declines unverified changes to light or camera data. Writes to disjoint buffers leave it valid.
Dispatches without a bound program or with a verified bind snapshot that has no compute stage write nothing.
RT07 always uses the current light and camera constants for its rays. The native D32 resolve
must write the same attachment that the point draw tests.
RT07 copies that attachment on the GPU and compares each candidate pixel to the native
linear-depth sample mapped into device depth. The point camera must agree with the resolve
depth range and captured camera projection. Screen-space reconstruction must also agree with the
actual pixel. Cleared or mismatched pixels keep raster visibility. RT07 bounds the projected
rectangles of the verified proxy triangles at 1,433,600 hard rays per light and 2,867,200 per
frame. It charges only recorded augmented draws. RT07 keeps native visibility if any required
input, proxy, pipeline, or ray budget is unavailable. The supported interval starts 0.025 m from the receiver
and ends before the final 0.45 m around the emitter. The measured porch fixture's housing fits
inside that margin. Shadows from unclassified geometry inside the margin remain native.

The diagnostic needs the verified outdoor camera and opaque caster capture. Spotlights, cutout
occluders and light families with other native inputs stay on the raster path. RT07 logs the
number of admitted, traced and skipped point lights, the query bound, and separate geometry and
augmented draw timings.
