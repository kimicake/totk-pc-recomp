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
