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
