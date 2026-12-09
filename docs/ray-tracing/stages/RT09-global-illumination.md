# RT09. Add diffuse global illumination

**Outcome.** Opaque surfaces receive bounded first-bounce diffuse light and sky visibility in supported scenes.

**Read first.** RT05–RT08 and the RT00 light and fog map. Use RT08 hit shading for the secondary surface and RT07 for verified local-light inputs.

## Tasks

### RT09-A. Trace diffuse bounce and misses

Sample the receiver hemisphere and evaluate validated direct, emissive, and environment radiance at the secondary hit or miss. Start with one diffuse bounce. Track real sky visibility and distinguish a miss in covered geometry from a ray leaving the valid scene region. Use existing ambient or probe lighting where coverage or lighting inputs are unknown.

### RT09-B. Reconstruct and combine diffuse terms

Reuse RT05's reprojection and add diffuse-specific variance handling. Apply albedo and diffuse weights consistently. Combine with the game's ambient light, baked or probe contribution, and RT06 visibility using the observed lighting contract. Keep stylized lighting, dark interiors, and fog coherent through daylight and weather changes.

## Acceptance and handoff

- A synthetic colored wall produces predictable bounce on a neutral surface, and closing a room removes its sky contribution. Compare against a high-sample one-bounce result.
- Matched sunlit, cave or Depths, and interior captures show controlled brightness, no light bleeding through covered walls, and no persistent lighting history after a cut or streaming transition.
- Record coverage, fallback, sample budget, reference error, and GPU time. Pass the diffuse radiance contract to RT11 and RT12.

## Developer capture

Use the v1.4.3 fixed-scale 1600×896 sequential replay setup described in RT08. Enable
`TOTK_VK_RAY_QUERY=1` and set `TOTK_DUMP_RT09` to the requested world time in milliseconds.
Select a fresh directory under the executable's build root with `TOTK_DUMP_DIR`. The existing
RT02–RT08 capture settings retain their diagnostic uses. Omit the RT09 request for native lighting.
Use `TOTK_RT03_TIMING=1` to trace 16 consecutive scene frames and log the GPU times.
Timing captures compile diffuse compute pipelines before guest startup. They allocate capture
buffers and start warming replay variants within two world seconds of the scheduled burst.
Draws keep native lighting while any required replay variant is pending.

RT09 uses the same verified RT08 opaque donor interval, its material views and its directional and
environment lighting. Each 4×4 scene tile supplies one receiver. The pass samples up to eight
cosine-weighted directions over a 3 m interval and can queue 4096 receiver anchors per frame.
A covered secondary sample contributes linear radiance. Its share of the receiver's native
diffuse environment term is replaced after applying the receiver albedo in the verified
class-zero native composite. Pixels outside that draw, including the stationary porch
grass, keep their native values. A cap tied to the native term limits brightening in the
game's lighting units. The remaining weight uses native
ambient visibility and baked or probe lighting. Direct light, the specular environment and
emission keep their original expressions. The native fog and presentation passes receive the
composited scene in their original order.

The original Vulkan probe, `totk.exe --probe-rt09-gi`, exercises a verified sky opening, a covered
finite miss, an incomplete interval and unknown lighting. It checks eight directions against
256 and an analytical result. The captured game caster geometry cannot certify open sky.
Native misses, unsupported materials and unknown lighting therefore keep their share of the
native environment. The supported game donor has no verified independent emission or local
light input. Native local lights still shade the primary surfaces.

The reconstruction compares depth, normal, material roughness, motion class and coverage.
The anchor and each reconstructed pixel must see every donor point from the unbiased receiver
position. An earlier triangle, a mismatch in donor identity or facing, or a donor below the
receiver hemisphere keeps that pixel on native lighting. The frame can validate
at most 256 covered tiles. Positively lit donor normals require a verified shadow blocker or
fall back when the partial caster capture cannot certify direct visibility. GPU counters
report primary rays, shadow rays and attempted receiver connections. Some connection
attempts can fail the range check before querying geometry. Each category is bounded at
32,768.

RT09 uses RT05's camera transform for real frames whose previous composite covered samples.
Current visibility, depth, normal and radiance bound any retained color. The current sample
variance limits the weight, and cuts and missing coverage start a fresh history.

Use TOTK_RT09_DEBUG=1 with the validated 16-frame timing burst to export per-anchor history.
Each rt09-NN-history.raw record holds filtered RGB and history weight, raw RGB and coverage,
then four uint32 guide words. The first guide word is the depth in metres encoded as float32
bits. Debug readbacks also record surface guides for uncovered anchors so a replay can locate
lost coverage across a pan. The log binds each raw slot to its frame, world time, scene and camera. For a streaming
check, supply two comma-separated times to TOTK_DUMP_RT09 with timing and history enabled.
The pass holds the existing history across the gap and reports native fallback when a
resumed slot lacks the required inputs.
Validation captures with fragment storage atomics also count native composite invocations
that pass the early depth test and apply positive diffuse weight. Quiet timing omits that
instrumentation and reports reconstructed pixels separately from whole-draw liveness.

The 400×224 `rt09-diffuse.raw` stores float32 RGB and coverage. The matching
`rt09-diffuse-status.raw` starts with two float32 vec4 donor bounds followed by four uint32
values per anchor. They record hit and sky counts, a packed unknown count in the low byte
and donor slot above it, and the squared luminance sum as float32 bits. The 1600×896 `rt09-diffuse-filtered.raw` stores reconstructed linear
RGB and coverage in the same order. These files stay in the ignored capture directory.

## Diffuse radiance handoff

RT11 and RT12 can use the linear radiance estimate, verified sample fraction and separate
sky status. A secondary hit and a certified sky exit already account for their own visible
paths. Only the native fallback share consumes the existing ambient visibility. RT06 and
RT09 developer captures each own the replay arena, so their diagnostic modes run separately.
