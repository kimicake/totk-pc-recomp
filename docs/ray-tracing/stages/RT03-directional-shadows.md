# RT03. Trace directional shadows

**Outcome.** Visible opaque surfaces receive sun shadows from validated off-camera casters, with contact detail and distance-dependent penumbrae.

**Read first.** RT02, `runtime/vk_contact.c` (`vk_contact_plan`, `vk_contact_exec`), `runtime/shaders/contact_shadow.comp`, and `runtime/vk_exec.c` (`scan_contact`). The current contact effect provides pass discovery and uses a sun visibility signal. Verify its camera uniform timing and revalidate those inputs for this stage.

## Tasks

### RT03-A. Produce an inspectable visibility mask

Reconstruct receiver position and normal from proven G-buffer inputs. Use the matching frame's directional light and cast a bounded opaque ray with a surface offset. Output receiver validity, hit distance, and final visibility for debugging. Compare the real scene against the synthetic off-camera fixture and confirm that the shadow follows the light or occluder.

### RT03-B. Integrate direct sunlight and soft shadows

Trace a finite apparent sun disk to grow the penumbra with caster distance. Use a high-sample debug result to establish the reference for RT05. Feed the visibility into the proven direct-light contribution or use a measured correction bounded by that contribution. Preserve ambient, emissive, and fog terms. Reconcile raster sun and contact shadows per pixel so covered blockers are not darkened twice. Use raster visibility and the configured contact effect where geometry or light inputs are missing. Add another directional source only if its inputs and contribution are verified.

## Acceptance and handoff

- Matched captures show an off-camera shadow, a tight contact region, and a broader distant penumbra. The mask follows light direction, and grazing or self-intersecting surfaces pass the synthetic cases.
- Caves, missing-light frames, and scene transitions preserve valid raster lighting. Gameplay readbacks remain equivalent, including the Depths gloom check from the baseline.
- Record mask coverage and separate geometry-build and trace costs. Provide the raw mask, hit distance, and sampled reference to RT04 and RT05.
