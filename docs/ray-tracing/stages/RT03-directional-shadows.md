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

## Developer capture

Run v1.4.3 with sequential synchronous replay, a fixed 1600x896 scene at 1920x1080 output, and scene upscaling and frame generation off. Set `TOTK_VK_RAY_QUERY=1` and `TOTK_DUMP_RT03=<world milliseconds>` to capture one frame after the save loads. The capture follows the RT02 build-directory and Vulkan transform-feedback requirements. Set `TOTK_DUMP_DIR` to a new real directory under the executable's build root.

Use the local viewer to trace opaque casters from depth-validated receivers.

    .venv/Scripts/python.exe -Bu tools/rt03_shadows.py build/<capture> build/<exe-dir>/totk.exe build/<new-output>

The hard mask samples every fourth pixel. Its NumPy channels are receiver validity, hit distance in metres, and ray visibility. Invalid receivers have validity zero and NaN for distance and visibility. Clear rays record visibility one and NaN for distance. Add `--reference X Y W H` for a full-resolution crop using 64 rays across a 0.2666-degree angular-radius sun disk. A crop can cover up to 2,048 pixels. Its hit distance records the nearest blocked sample.

Set `TOTK_RT03_SHADOWS=1` to also apply ray visibility in the selected replay frame. The pass requires the verified outdoor lighting parameters, agreement between the cascade and direct-light directions, and a positive sunlight contribution. It traces eight rays per eligible half-resolution pixel. It supplies the verified fullscreen direct-light composite with a private texture. RGB matches the game's lighting texture. Alpha takes the lower of the game's sunlight visibility and the ray visibility. The composite filters alpha with four depth- and normal-guided taps. The ray mask only changes taps whose full-resolution footprint stays on a verified surface. The contact march keeps its first hit and reduces its strength by the combined filter weight of taps whose alpha dropped and whose nearest ray blocker matches that hit. The capture records the original and corrected lighting textures, receiver visibility, original raster alpha, nearest blocker distance, and the material-depth mask. The caster set stays within the transform-feedback and acceleration-structure budgets. Rays without a verified hit keep raster visibility.

Set `TOTK_RT03_TIMING=1` with the correction enabled to record GPU geometry and trace timings without exporting images or waiting for a capture readback. Earlier frames queue capture pipelines on the workers. If a capture pipeline is pending, that draw uses the original raster pipeline. Confirm caster coverage and composite sampling in the timing log. Use separate validation, screenshot, and quiet timing runs.
