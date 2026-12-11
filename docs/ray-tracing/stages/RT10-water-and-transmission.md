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

## Developer replay

On the fixed v1.4.3 1600×896 synchronous sequential replay, enable ray queries with
`TOTK_VK_RAY_QUERY=1` and set `TOTK_DUMP_RT10=<world milliseconds>`. Set
`TOTK_DUMP_DIR` to a fresh directory under the executable's build root. The selected
frame uses the observed class-51 water producer, its packed wave normals and the
matching camera and depth images. The native class-35 draw retains its depth test,
alpha and blend state. Unsupported inputs, misses and an overflowing work queue
retain native shading.

The ray scene normally comes from the bounded RT08 material and caster replay.
A view with a verified camera donor and no admitted cascade geometry can use a
reflection hit whose projected position agrees with the native opaque depth.
That path reads the completed opaque material color before the water draw. The
reflection mask records only contributions that resolve against that color.
A wet ray walks the visible water footprint before accepting its submerged hit.
The underwater segment is limited to 6 m and uses a per-channel absorption model.
At the shallow shore, a camera-matched depth and color guide from before the
water draw can certify a submerged hit. This path traces continuous triangles
from the native half-resolution opaque depth and checks every crossed pixel
against the preserved full-resolution depth. It preserves native shading when
the guide cannot certify the path or the water boundary.

`rt10-water.raw` holds 1600×896 rows of four float32 values per pixel. The first three
are weighted linear radiance. The last is the share of native transport replaced.
`rt10-water-status.raw` starts with two vec4 bounds records. Each following uvec4
holds reflected and transmitted path bits, distances encoded as float bits, and
the total-internal-reflection flag. A set bit at 0x100 denotes a rejected candidate.
The next two words then contain the reflected and transmitted miss reasons.
With `TOTK_RT03_TIMING=1`, the scheduled replay uses the 16-frame capture window
and omits image exports.

`--probe-rt10-water` checks the original Vulkan markers around a water interface,
including a view from below. `--probe-rt10-thin` checks an original parallel sheet
in air. Its two interfaces shift the origin of the outgoing ray. The fixture
checks both directions, path attenuation, a blocker before the far face, and
fallback for cutout, blended and unclassified materials.

For a scripted comparison using the existing free camera, start it with
`TOTK_FREECAM_PATCH=1` and the configured pad toggle. When `--seconds` is active,
`TOTK_RT10_FIXTURE_VIEW=x,y,z,yaw,pitch` sets its starting pose for the fixture.
The last two values are degrees. Lock that pose before the capture. Use the same
fixture on the raster and enabled sides.

For native thin transmission, use the fixed camera view of the Hudson
Construction Site dispenser. The producer is the exact v1.4.3 glass draw. RT10
certifies its camera and opaque guide, then compares native depth immediately
before and after that draw. Only nearer class-16 pixels with the dispenser's
material bytes enter the trace. The trace fits a continuous opaque surface
from native 800×448 depth and checks the displaced path against full-resolution
opaque depth. RT10 verifies the depth and class writers and the six matching
radiance and weight draws. A discontinuity, a nearer blocker or an unavailable
input retains the native result.

The dispenser uses a local parallel sheet calibrated to its .05 optical offset
scale. The effective interface uses IOR 1.5 and absorption .02 m⁻¹. The ray
travels at most 5 m past the far interface and intersects two triangles from a
continuous quad in the native depth guide. The resolved transmission contributes
to native G-buffer radiance with the material's .55 share, Fresnel and attenuation.
The native depth, reflection and subsequent draw order supply the rest.
`rt10-glass-mask.raw` stores one uint32 per full-resolution pixel, with 2 for
transmitted transport. The validated dump records exact projection parameters, pre-glass device
depth, and the projected ray endpoints used by both depth walks. Each path
also records the projected seed used to select its opaque donor quad and the
device depth window used at the donor. The audit reconstructs the seed and
window independently and checks the native donor sample against the GPU
bounds. The dump records packed native and resolved radiance immediately
around the compute pass. These inputs allow
the audit to check both depth walks and the displaced native guide color.

Quiet timing records GPU-counted transmission for water and glass. Missing coverage retains the native path.
