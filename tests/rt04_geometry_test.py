"""Probe RT04 rigid motion, deformed rebuilds and instance lifetime on Vulkan."""

import argparse
import csv
import os
import re
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
IDENTITY = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)
MOVED = (0, 0, 1, 3, 0, 1, 0, 0, -1, 0, 0, 0)
MISS = (0xffffffff, -1.0)
RAYS = [(x, 0, 0, 0.001, 0, 1, 0, 10) for x in (0, 3, -3)]


def triangle(x, y):
    return (x - 1, y, -1, x, y, 1, x + 1, y, -1)


def sequence(frames):
    chunks = [struct.pack('<4sIII', b'RT04', 2, len(RAYS), len(frames))]
    for generation, transform, geometry in frames:
        chunks.append(struct.pack('<II12f', generation, len(geometry), *transform))
        chunks.extend(struct.pack('<9f', *vertices) for vertices in geometry)
        chunks.extend(struct.pack('<8f', *ray) for ray in RAYS)
    return b''.join(chunks)


def run(exe, folder, name, data, *, fails=False, masked=False):
    raw, result = (folder / f'{name}.{ext}' for ext in ('scene', 'hits'))
    raw.write_bytes(data)
    env = dict(os.environ, TOTK_VK_RAY_QUERY='1', TOTK_VK_NO_RAY_QUERY=str(int(masked)),
               TOTK_RT02_INPUT=str(raw), TOTK_RT02_OUTPUT=str(result))
    probe = subprocess.run([str(exe), '--probe-ray-scene'], env=env, cwd=exe.parent,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace',
                           timeout=45)
    if fails:
        assert probe.returncode == 1 and not result.exists(), probe.stdout
        assert 'FAILED (0 validation errors)' in probe.stdout, probe.stdout
        return
    assert probe.returncode == 0, probe.stdout
    if masked:
        assert 'skipped, zero dispatches' in probe.stdout and not result.exists(), probe.stdout
        return
    assert 'passed (0 validation errors)' in probe.stdout, probe.stdout
    assert '4 BLAS builds, 1 BLAS reuses, 1 empty TLAS builds, 6 TLAS builds in all' in probe.stdout, probe.stdout
    assert 'retired 2 acceleration structures, 0 scene buffers retained' in probe.stdout, probe.stdout
    return list(struct.iter_unpack('<If', result.read_bytes()))


def verify_raster_policy(folder):
    compiler = shutil.which('clang')
    if not compiler:
        raise RuntimeError('Run with UCRT64 Clang on PATH')
    source = (ROOT / 'runtime' / 'vk_scene_capture.c').read_text()
    begin = source.index('static int shadow_pass(')
    end = source.index('int vk_scene_capture_supported(', begin)
    header = '''
#include <stdint.h>
enum {VK_FORMAT_D16_UNORM = 1, VK_FORMAT_D32_SFLOAT = 2, NVN_FACE_NONE = 0, NVN_FACE_FRONT_AND_BACK = 3,
      NVN_POLYGON_MODE_FILL = 0, NVN_DEPTH_FUNC_NEVER = 1, NVN_DEPTH_FUNC_LEQUAL = 4,
      VK_SAMPLE_COUNT_1_BIT = 1, VK_FORMAT_R8G8B8A8_SRGB = 43, VK_FORMAT_R8G8B8A8_UNORM = 37};
typedef struct {
    int raster_discard;
    struct {int cull, mode;} poly;
    struct {int dw, dt, df, st;} ds;
    struct {int a2c;} ms;
    struct {int blend_en;} color;
} VkPipeState;
typedef struct {
    struct {int32_t x, y;} offset;
    struct {uint32_t width, height;} extent;
} VkRect2D;
typedef struct {
    int pass_depth, pass_ncolor;
    uint32_t pass_w, pass_h, pass_samples;
    struct {int base_layer;} depth;
    struct {int format;} color[4];
    VkPipeState pipe;
    VkRect2D scissor;
} VkExec;
VkRect2D vk_exec_scissor(const VkExec *ex) {return ex->scissor;}
static int vk_rt04_capture = 1, vk_rt08_capture, vk_rt08_trace, vk_rt08_reflections;
static struct {int uv_supported;} capture = {1};
'''
    cases = '''
int main(void) {
    VkExec ex = {.pass_depth = VK_FORMAT_D16_UNORM, .pass_w = 800, .pass_h = 800, .pass_samples = 1,
                 .pipe.ds = {1, 1, NVN_DEPTH_FUNC_LEQUAL, 0}, .scissor = {{0, 0}, {800, 800}}};
    if (!admitted_shader(&ex, 0x71b358342e443a53ull, SHADOW_FS) ||
        !admitted_shader(&ex, CUTOUT_CASCADE_VS, CUTOUT_CASCADE_FS) ||
        !admitted_shader(&ex, SKINNED_CASCADE_VS, SHADOW_FS)) return 1;
    ex.pipe.color.blend_en = 1;
    if (admitted_shader(&ex, CUTOUT_CASCADE_VS, CUTOUT_CASCADE_FS)) return 2;
    ex.pipe.color.blend_en = 0;
    ex.pipe.raster_discard = 1;
    if (admitted_shader(&ex, CUTOUT_CASCADE_VS, CUTOUT_CASCADE_FS) ||
        admitted_shader(&ex, SKINNED_CASCADE_VS, SHADOW_FS)) return 3;
    ex.pipe.raster_discard = 0;
    ex.pipe.poly.cull = 1;
    if (admitted_shader(&ex, CUTOUT_CASCADE_VS, CUTOUT_CASCADE_FS)) return 4;
    ex.pipe.poly.cull = 0;
    ex.pipe.ds.dw = 0;
    if (admitted_shader(&ex, CUTOUT_CASCADE_VS, CUTOUT_CASCADE_FS) ||
        admitted_shader(&ex, SKINNED_CASCADE_VS, SHADOW_FS)) return 5;
    ex.pipe.ds.dw = 1;
    ex.pipe.ds.df = NVN_DEPTH_FUNC_NEVER;
    if (admitted_shader(&ex, CUTOUT_CASCADE_VS, CUTOUT_CASCADE_FS) ||
        admitted_shader(&ex, 0x71b358342e443a53ull, SHADOW_FS) ||
        admitted_shader(&ex, SKINNED_CASCADE_VS, SHADOW_FS)) return 6;
    ex.pipe.ds.df = NVN_DEPTH_FUNC_LEQUAL;
    ex.pipe.poly.cull = NVN_FACE_FRONT_AND_BACK;
    if (admitted_shader(&ex, SKINNED_CASCADE_VS, SHADOW_FS) ||
        admitted_shader(&ex, 0x71b358342e443a53ull, SHADOW_FS)) return 7;
    ex.pass_depth = VK_FORMAT_D32_SFLOAT;
    ex.pass_w = 1600;
    ex.pass_h = 896;
    if (admitted_shader(&ex, RIGID_VS, 0xd943a4f396b5e2f2ull)) return 8;
    vk_rt04_capture = 0;
    if (!admitted_shader(&ex, RIGID_VS, 0xd943a4f396b5e2f2ull)) return 9;
    vk_rt04_capture = 1;
    ex.pass_depth = VK_FORMAT_D16_UNORM;
    ex.pass_w = ex.pass_h = 800;
    ex.pipe.poly.cull = NVN_FACE_NONE;
    ex.scissor.extent.width = 400;
    if (admitted_shader(&ex, CUTOUT_CASCADE_VS, CUTOUT_CASCADE_FS)) return 10;
    ex.scissor.extent.width = 800;
    ex.pass_samples = 4;
    if (admitted_shader(&ex, CUTOUT_CASCADE_VS, CUTOUT_CASCADE_FS)) return 11;

    vk_rt04_capture = 0;
    vk_rt08_capture = 1;
    ex.pass_depth = VK_FORMAT_D32_SFLOAT;
    ex.pass_w = 1600;
    ex.pass_h = 896;
    ex.scissor.extent.width = 1600;
    ex.scissor.extent.height = 896;
    ex.pass_samples = VK_SAMPLE_COUNT_1_BIT;
    ex.pass_ncolor = 4;
    ex.color[1].format = VK_FORMAT_R8G8B8A8_SRGB;
    ex.color[3].format = VK_FORMAT_R8G8B8A8_UNORM;
    if (!admitted_shader(&ex, SKINNED_CAMERA_VS, 0xd943a4f396b5e2f2ull)) return 12;
    if (admitted_shader(&ex, RIGID_VS, 0xd943a4f396b5e2f2ull)) return 13;
    ex.color[1].format = VK_FORMAT_R8G8B8A8_UNORM;
    if (admitted_shader(&ex, SKINNED_CAMERA_VS, 0xd943a4f396b5e2f2ull)) return 14;
    return 0;
}
'''
    fixture, exe = folder / 'raster_policy.c', folder / 'raster_policy.exe'
    fixture.write_text(header + source[begin:end] + cases)
    subprocess.run([compiler, '-std=c11', '-Wall', '-Wextra', '-Werror', str(fixture), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def verify_current_bindings(folder):
    source = (ROOT / 'runtime' / 'vk_scene_capture.c').read_text()
    begin = source.index('static int opacity_current(')
    end = source.index('VkImageView vk_scene_capture_sun(', begin)
    joints_begin = source.index('static int same_joint_input(')
    joints_end = source.index('// Camera and cascade', joints_begin)
    binding = (ROOT / 'runtime' / 'vk_exec_draw.c').read_text()
    view_begin = binding.index('static int view_belongs_to_image(')
    view_end = binding.index('int vk_exec_full_sampled_view_locked(', view_begin)
    fixture = '''
#include <stdint.h>
typedef uint64_t VkImageView;
typedef struct ViewNode {struct ViewNode *next; VkImageView view; struct {uint32_t swz;} k;} ViewNode;
typedef struct {int gone, gpu_owned;} VkTexImage;
typedef struct {
    uint64_t buffer, offset, size;
    uint32_t attribute, stride;
} VkSceneVertexInput;
typedef struct {
    const VkTexImage *opacity_image;
    uint64_t opacity_handle, opacity_token;
    uint32_t opacity_uploads;
    struct {int sampler;} opacity;
} SceneDraw;
#define NVN_HANDLE_TEX(h) ((int)(h))
#define NVN_HANDLE_SAMP(h) ((int)(h))
static uint64_t token = 10;
static uint32_t uploads = 2;
static int sampler = 3, written;
static uint64_t vk_texture_slot_token(int id) {return id == 7 ? token : 0;}
static void vk_texture_lock(void) {}
static void vk_texture_unlock(void) {}
static int vk_sampler_by_id_locked(int id) {return id == 7 ? sampler : 0;}
static void vk_texture_debug(const VkTexImage *t, uint32_t *n, int *changed, int *w) {
    *n = uploads;
    *changed = t->gpu_owned;
    *w = written;
}
''' + source[begin:end] + source[joints_begin:joints_end] + binding[view_begin:view_end] + '''
int main(void) {
    ViewNode original = {.view=10, .k={0x01020202}}, other = {.view=20, .k={0x01010101}};
    uint32_t mapping = 0;
    if (!view_belongs_to_image(&original, 10, &mapping) || mapping != 0x01020202 ||
        view_belongs_to_image(&other, 10, &mapping)) return 9;
    VkSceneVertexInput camera = {1, 256, 128, 6, 4}, cascade = camera;
    if (!same_joint_input(&camera, &cascade)) return 7;
    cascade.offset += 32;
    if (same_joint_input(&camera, &cascade)) return 8;
    VkTexImage image = {0};
    SceneDraw draw = {.opacity_image = &image, .opacity_handle = 7, .opacity_token = 10,
                     .opacity_uploads = 2, .opacity.sampler = 3};
    if (!opacity_current(&draw)) return 1;
    token++;
    if (opacity_current(&draw)) return 2;
    token--;
    uploads++;
    if (opacity_current(&draw)) return 3;
    uploads--;
    written = 1;
    if (opacity_current(&draw)) return 4;
    written = 0;
    sampler++;
    if (opacity_current(&draw)) return 5;
    sampler--;
    image.gone = 1;
    if (opacity_current(&draw)) return 6;
    return 0;
}
'''
    source_path, exe = folder / 'opacity.c', folder / 'opacity.exe'
    source_path.write_text(fixture)
    subprocess.run([shutil.which('clang'), '-std=c11', '-Wall', '-Wextra', '-Werror',
                    str(source_path), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def verify_raster_footprint(folder):
    source = (ROOT / 'runtime' / 'shaders' / 'sun_visibility.comp').read_text()
    begin = source.index('vec2 projected_uv(')
    end = source.index('// Return 1 for opaque', begin)
    fixture = '''
#include <math.h>
#include <stdbool.h>
typedef float vec2 __attribute__((ext_vector_type(2)));
typedef struct {vec2 dx, dy, reciprocal_w_gradient;} Cutout;
static float dot(vec2 a, vec2 b) {return a.x * b.x + a.y * b.y;}
''' + source[begin:end] + '''
int main(void) {
    // This projected triangle has u = 0.075 * x / (1 + x). In a 64-texel texture
    // the raster quad selects level 0 and the point derivative would select level 1.
    Cutout d = {{.075f, 0}, {0, 0}, {1.f, 0}};
    vec2 left = projected_uv(d, (vec2){0, 0}, 1.f, (vec2){.5f, .5f});
    vec2 right = projected_uv(d, (vec2){0, 0}, 1.f, (vec2){1.5f, .5f});
    float footprint = 64.f * (right.x - left.x);
    if (!(fabsf(footprint - 1.28f) < .00001f && footprint < sqrtf(2.f))) return 1;
    if (!cascade_covers((vec2){-400, 0}, -1, 1) || cascade_covers((vec2){0, 413}, 0, 1) ||
        cascade_covers((vec2){400, 0}, 0, 1) || cascade_covers((vec2){0, 0}, 2, 1)) return 2;
    if (cutout_darkens_output(.125f, 32.f / 255.f) ||
        !cutout_darkens_output(.125f, 64.f / 255.f)) return 3;
    return 0;
}
'''
    source_path, exe = folder / 'footprint.c', folder / 'footprint.exe'
    source_path.write_text(fixture)
    subprocess.run([shutil.which('clang'), '-std=c11', '-Wall', '-Wextra', '-Werror',
                    str(source_path), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def verify_cutout(capture, *, require_shadow=False, require_farther=True):
    import numpy as np

    with (capture / 'rt04.csv').open(newline='') as file:
        draws = list(csv.DictReader(file))
    masked = [draw for draw in draws if draw['masked'] == '1']
    chosen = [draw for draw in masked if draw['ray_cutout'] == '1']
    assert chosen and len({draw['texture'] for draw in masked}) > 1, 'replay must bind different cutout textures'
    assert len({(draw['texture'], draw['alpha_cutoff']) for draw in chosen}) == 1, 'mixed cutout bindings'
    assert all(draw['shader'] in ('28f43bd9d7adbf1d', '7fb150b76c4f5b28') for draw in masked)
    assert all(0 < float(draw['alpha_cutoff']) <= 1 for draw in chosen)
    budget = 4096
    budget_omissions = 0
    for draw in masked:
        if draw['texture'] != chosen[0]['texture'] or draw['alpha_cutoff'] != chosen[0]['alpha_cutoff']:
            assert draw['ray_cutout'] == '0'
            continue
        if draw['ray_cutout'] == '1':
            budget -= int(draw['clip_bytes']) // 96
            assert budget >= 0, 'cutout exceeded the triangle budget'
        else:
            # The budget fixture uses triangle lists with one captured triangle per three indices.
            assert draw['prim'] == '4' and int(draw['count']) // 3 > budget, 'unexpected same-view omission'
            budget_omissions += 1
    print(f'{len(chosen)} ray cutout draws, {budget_omissions} same-view draws over budget, '
          f'{len(masked) - len(chosen) - budget_omissions} other bindings kept on raster')

    def read(name):
        return np.fromfile(capture / f'{name}.raw', np.uint8).reshape(448, 800, 4)

    before, after = read('rt03-raster-light'), read('rt03-corrected-light')
    status, cutout = read('rt03-ray-status'), read('rt04-cutout-status')
    assert np.array_equal(before[..., :3], after[..., :3]), 'cutout changed non-sun lighting'
    assert np.array_equal(before[..., 3], status[..., 2]), 'capture has a different raster alpha'
    assert np.array_equal(after[..., 3], np.minimum(before[..., 3], status[..., 1])), 'unexpected sun visibility'
    packed, rejected, clear, farther = cutout.transpose(2, 0, 1).astype('u2')
    accepted, contributed = packed & 127, packed >> 7
    assert np.all((contributed == 0) | ((accepted > 0) & (after[..., 3] < before[..., 3])))
    if require_shadow:
        assert np.any(contributed), 'no corrected receiver gained a shadow from cutout geometry'
    assert np.all(clear + farther <= 8) and np.all(clear + farther <= rejected)
    assert np.all((cutout == 0).all(axis=2) | ((status[..., 0] == 255) & (before[..., 3] > 0)))
    assert all(np.any(channel) for channel in (accepted, rejected, clear))
    if require_farther:
        assert np.any(farther), 'no ray continued through a hole to farther geometry'
    assert np.any((accepted > 0) & (rejected > 0)), 'no pixel samples both solid cutout and holes'
    print(f'Cutout candidate decisions: {accepted.sum()} accepted, {rejected.sum()} rejected, '
          f'{clear.sum()} clear through a hole, {farther.sum()} farther hits, '
          f'{contributed.sum()} receivers darkened by cutout alone')
    return chosen[0]['texture'], chosen[0]['alpha_cutoff']


def cutout_material(capture, binding):
    handle, cutoff = binding
    texture = int(handle, 16) & 0xfffff
    sampler = (int(handle, 16) >> 20) & 0xfff
    # Guest slot numbers vary between loads. Compare the actual view, sampler parameters and swizzle.
    log = (capture / 'passes.txt').read_text()
    views = set(re.findall(
        rf'fs tex slot 16 decl 2D: tex {texture} ([^|]+) \| samp {sampler}: ([^|]+) \| [^|]+ \| swz ([^\n]+)',
        log))
    assert len(views) == 1, 'capture lacks an unambiguous cutout material view'
    return cutoff, views.pop()


def verify_cutout_pair(traversal, shadow):
    traversal_binding = verify_cutout(traversal)
    shadow_binding = verify_cutout(shadow, require_shadow=True, require_farther=False)
    assert cutout_material(traversal, traversal_binding) == cutout_material(shadow, shadow_binding), (
        'the foliage capture pair uses different cutout view or sampler parameters')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--cutout-capture', type=Path)
    parser.add_argument('--require-cutout-shadow', action='store_true')
    parser.add_argument('--cutout-shadow-capture', type=Path,
                        help='separate live shadow sample using the same cutout binding')
    parser.add_argument('--raster-policy-only', action='store_true')
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    build = ROOT / 'build' / 'test'
    build.mkdir(parents=True, exist_ok=True)
    deform = (-1, 4, -1, 0, 6, 1, 1, 4, -1)
    frames = [
        (1, IDENTITY, [triangle(0, 2)]),
        (1, MOVED, []),
        (1, IDENTITY, [deform]),
        (2, IDENTITY, [deform, triangle(-3, 4)]),
        (0, IDENTITY, []),
        (3, IDENTITY, [triangle(3, 6)]),
    ]
    with tempfile.TemporaryDirectory(dir=build) as work:
        folder = Path(work)
        verify_raster_policy(folder)
        verify_current_bindings(folder)
        verify_raster_footprint(folder)
        if args.raster_policy_only:
            print('RT04 raster policy, texture lifetime and finite-difference footprint passed')
            return
        actual = run(exe, folder, 'motion', sequence(frames))
        assert actual == [
            (0, 2), MISS, MISS,
            MISS, (0, 2), MISS,
            (0, 5), MISS, MISS,
            (0, 5), MISS, (1, 4),
            MISS, MISS, MISS,
            MISS, (0, 6), MISS,
        ], actual
        run(exe, folder, 'resurrect', sequence(frames[:5] + [(2, IDENTITY, [deform])]), fails=True)
        run(exe, folder, 'reuse-missing', sequence([frames[1]]), fails=True)
        run(exe, folder, 'masked', sequence(frames), masked=True)
    print('RT04 motion, lifecycle, fallback, raster policy, texture lifetime and sampling checks passed')
    if args.cutout_shadow_capture:
        if not args.cutout_capture:
            parser.error('supply the traversal capture too')
        verify_cutout_pair(args.cutout_capture, args.cutout_shadow_capture)
    elif args.cutout_capture:
        verify_cutout(args.cutout_capture, require_shadow=args.require_cutout_shadow)


if __name__ == '__main__':
    main()
