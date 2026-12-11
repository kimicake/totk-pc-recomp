# RT11. Trace fog shadowing and water caustics

**Outcome.** Supported fog receives geometry-aware shadows, and sunlit water focuses light on supported submerged receivers.

**Read first.** RT07, RT09–RT10, the RT00 map of fog and atmosphere passes, and `runtime/vk_exec.c` for pass ordering.

## Tasks

### RT11-A. Trace visibility through participating media

Recover the supported fog volume or sample positions, density, and light inputs. Check whether the existing fog pass exposes a separable scattering contribution. Trace bounded visibility between selected fog samples and known directional or local lights. Reconstruct with depth and motion checks that respect volume boundaries. Preserve the game's extinction, depth, and weather response.

### RT11-B. Prove and integrate water caustics

Use the verified water interface and direct-light input to trace refracted paths onto supported submerged geometry. Start with a shallow synthetic pool and a controlled rippled surface. Limit energy, range, and sample count, and keep the result on eligible receivers. Compare with the game's existing underwater light pattern before combining contributions.

## Native capture scope

The fog capture supports the Depths local-light grid paired with its 400×224 fog draw. The matching emitter,
camera, opaque geometry and density come from the current submission. A blocked segment removes one
sample's owned scattering. The original draw computes extinction and depth and the native half-size pass
reconstructs the fog. An unverified input keeps native fog.

The shore capture supports the class-51 water interface and eligible shallow opaque receivers. The native
sunlight attachment and the corresponding current-frame fragment write certify the incident source.
The camera and sunlight rays must reach the same receiver
through the verified water and depth guides. A local wave footprint gives a signed correction limited to two
percent of the eligible light. The class-35 composite applies it alongside available RT10 transport.
A missing guide, a mismatched receiver or zero direct light leaves the native contribution in place.

Run `totk.exe --probe-rt11-fog` and `totk.exe --probe-rt11-caustic` with `TOTK_VK_RAY_QUERY=1` for the
original volume and pool fixtures. The stage's runtime capture switches are in [settings](../../settings.md).

## Acceptance and handoff

- A synthetic opaque blocker casts a shadow into a lit volume. The unblocked region retains its original scattering and moving the blocker clears prior shadow history.
- A flat synthetic water surface yields the expected uniform footprint. A rippled one concentrates light, with energy inside the fixture's recorded tolerance. Verify a supported game scene at the shore and a scene without direct sun.
- Record supported volume and water classes, fallback, pass order, and incremental cost. Where required inputs cannot be established, report the stage as blocked for that capability and retain the current game effect.
