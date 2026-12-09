"""RT02 checks on original data. No game files or Vulkan device required."""
import contextlib
import ctypes
import io
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import rt02_scene
from rt02_scene import Draw, combine, divide, offscreen, pixel_world, ray_distances


class SceneTest(unittest.TestCase):
    def draw(self, points):
        data = dict(shader='synthetic', ib='1230', vb='1000', vbsize='36', va='22', stride='12', count='3',
                    itype='1', base='0', instance='0', instances='1', restart='0', minus_w='1')
        return Draw(data, np.eye(4), np.eye(4), np.array([0, 2, 2, -2, 0, 1]), points, bytes(64))

    def test_raster_and_off_camera(self):
        # In a unit orthographic view the center of pixel (0, 0) is (-.5, .5).
        draw = self.draw(np.array([[[-1, 2, -1], [0, 2, 1], [1, 2, -1]]]))
        np.testing.assert_allclose(pixel_world(draw, 0, 0, .5), (-.5, .5, 0), atol=1e-5)
        self.assertTrue(offscreen(draw, draw))
        positions, _ = combine([draw, draw], np.zeros(3))
        self.assertEqual(len(positions), 1)
        np.testing.assert_allclose(ray_distances(np.array([0, .01, 0]), np.array([0, 1, 0]), positions),
                                   [1.99], atol=1e-5)
        # Reusing the source range with different positions must admit the new geometry.
        moved = self.draw(draw.points + np.array([0, 3, 0]))
        positions, _ = combine([draw, moved], np.zeros(3))
        self.assertEqual(len(positions), 2)
        np.testing.assert_allclose(ray_distances(np.array([0, .01, 0]), np.array([0, 1, 0]), positions),
                                   [1.99, 4.99], atol=1e-5)

    def test_invalid_homogeneous_point(self):
        with self.assertRaises(ValueError):
            divide(np.array([1., 1., 1., 0.]))

    def test_unbacked_position_stream(self):
        clang = shutil.which('clang')
        self.assertTrue(clang, 'Run with UCRT64 Clang on PATH')
        replay = (ROOT / 'runtime' / 'vk_exec_draw.c').read_text()
        start = replay.index('static VkDeviceSize capture_vertex_range(')
        end = replay.index('static VkSceneVertexInput capture_joint_input(', start)
        declarations = """
#include <assert.h>
#include <stdint.h>
#include <string.h>
typedef uint64_t VkDeviceSize;
typedef struct { uint32_t fmt : 8, offset : 19, stream : 5; } va_st;
typedef struct {
    struct {
        struct { uint32_t vattr[16]; } st;
        uint32_t vmask;
        uintptr_t vb[17];
        VkDeviceSize vsz[17];
    } B;
} VkExecDraw;
static const struct { uintptr_t zbuf; } Z = {1};
"""
        checks = """
int main(void) {
    VkExecDraw draw = {0};
    va_st position = {.stream = 2};
    memcpy(draw.B.st.vattr, &position, sizeof position);
    draw.B.vmask = 4;
    draw.B.vsz[2] = 80;
    assert(capture_vertex_range(&draw) == 0);
    draw.B.vb[2] = Z.zbuf;
    assert(capture_vertex_range(&draw) == 0);
    draw.B.vb[2] = 2;
    assert(capture_vertex_range(&draw) == 80);
    draw.B.vmask = 0;
    assert(capture_vertex_range(&draw) == 0);
    return 0;
}
"""
        under = ROOT / 'build' / 'test'
        under.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=under) as directory:
            source = Path(directory) / 'binding.c'
            binary = Path(directory) / 'binding.exe'
            source.write_text(declarations + replay[start:end] + checks)
            subprocess.run([clang, '-std=c11', '-Wall', '-Wextra', '-Werror', str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_bound_position_footprint(self):
        clang = shutil.which('clang')
        self.assertTrue(clang, 'Run with UCRT64 Clang on PATH')
        capture = (ROOT / 'runtime' / 'vk_scene_capture.c').read_text()
        start = capture.index('static int capture_position_valid(')
        end = capture.index('\n}\n', start) + 3
        declarations = """
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
typedef uint64_t VkDeviceSize;
typedef struct { uint32_t fmt : 8, offset : 19, stream : 5; } va_st;
typedef struct { struct { unsigned stride, divisor; } vstream[16]; } VkPipeState;
enum { VK_FORMAT_R32G32_SFLOAT = 0x16, VK_FORMAT_R32G32B32_SFLOAT = 0x22,
       VK_FORMAT_R16G16B16A16_SFLOAT = 0x29 };
static int vk_vertex_format(int format, int *type) { (void)type; return format; }
"""
        checks = """
int main(void) {
    VkPipeState state = {0};
    state.vstream[1].stride = 8;
    va_st position = {.fmt = 0x16, .stream = 1};
    assert(!capture_position_valid(position, &state, 0, 1));
    assert(capture_position_valid(position, &state, 0, 8));
    position.offset = 4;
    assert(!capture_position_valid(position, &state, 0, 11));
    assert(capture_position_valid(position, &state, 0, 12));
    assert(!capture_position_valid(position, &state, 3, 35));
    assert(capture_position_valid(position, &state, 3, 36));
    state.vstream[1].divisor = 1;
    assert(!capture_position_valid(position, &state, 0, 64));
    state.vstream[1].divisor = 0;
    state.vstream[1].stride = 6;
    position.fmt = 0x29;
    position.offset = 0;
    assert(!capture_position_valid(position, &state, 0, 6));
    assert(capture_position_valid(position, &state, 0, 8));
    position.fmt = 0x22;
    assert(!capture_position_valid(position, &state, 0, 11));
    assert(capture_position_valid(position, &state, 0, 12));
    position.fmt = 0;
    assert(!capture_position_valid(position, &state, 0, 64));
    return 0;
}
"""
        under = ROOT / 'build' / 'test'
        under.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=under) as directory:
            source = Path(directory) / 'position.c'
            binary = Path(directory) / 'position.exe'
            source.write_text(declarations + capture[start:end] + checks)
            subprocess.run([clang, '-std=c11', '-Wall', '-Wextra', '-Werror', str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_rigid_only_view_with_no_coverage(self):
        rigid = self.draw(np.array([[[-1, 2, -1], [0, 2, 1], [1, 2, -1]]]))
        rigid.record.update(shader=rt02_scene.RIGID, **{'pass': '1'})
        miss = np.array([(0xffffffff, -1.)], dtype=[('index', '<u4'), ('t', '<f4')])
        under = ROOT / 'build' / 'test'
        under.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=under) as directory:
            work = Path(directory)
            out = work / 'view'
            argv = ['rt02_scene.py', str(work), str(work / 'totk.exe'), str(out)]
            message = io.StringIO()
            with (patch.object(sys, 'argv', argv), patch.object(rt02_scene, 'read_capture', return_value=[rigid]),
                  patch.object(rt02_scene, 'raster_depth', return_value=np.full((4, 4), .5, dtype='f4')),
                  patch.object(rt02_scene, 'trace', return_value=miss), contextlib.redirect_stdout(message)):
                rt02_scene.main()
            self.assertIn('0 raster-aligned', message.getvalue())
            self.assertTrue((out / f'{rt02_scene.RIGID}.png').is_file())
            self.assertFalse((out / f'{rt02_scene.TERRAIN}.png').exists())

    def test_scene_writer_requires_real_build_root(self):
        under = ROOT / 'build' / 'test'
        under.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=under) as scratch:
            mirror = Path(scratch).resolve()
            root = mirror / 'build'
            root.mkdir()
            exe = mirror / 'totk.exe'
            triangles = np.zeros((1, 3, 3))
            rays = np.zeros((1, 8))
            with patch.object(rt02_scene, '__file__', str(mirror / 'tools' / 'rt02_scene.py')):
                self.assertEqual(rt02_scene.path_in_build(root), root)
                with self.assertRaisesRegex(ValueError, 'tag must be a file name'):
                    rt02_scene.trace(exe, root, '../outside', triangles, rays)
                with self.assertRaisesRegex(ValueError, 'stay in the repository build directory'):
                    rt02_scene.trace(exe, mirror, 'outside', triangles, rays)
                with patch.object(Path, 'is_junction', lambda path: path == root):
                    with self.assertRaisesRegex(ValueError, 'build root must be a real directory'):
                        rt02_scene.trace(exe, root, 'redirected', triangles, rays)
            self.assertFalse((mirror / 'outside.rt02').exists())
            self.assertFalse((root / 'redirected.rt02').exists())

    def test_clear_depth_is_not_surface_coverage(self):
        points = np.array([[[1400., -1600., -24000.], [1600., -1600., -24000.], [1500., -1400., -24000.]]])
        draw = self.draw(points)
        draw.record.update({'draw': '0', 'pass': '1'})
        near, far = 1., 25000.
        draw.projection = np.array([[4., 0., 0., 0.], [0., 4., 0., 0.],
                                    [0., 0., -(far + near) / (far - near), -2 * far * near / (far - near)],
                                    [0., 0., -1., 0.]])
        draw.viewport = np.array([0., 4., 4., -4., 0., 1.])

        def intersect(exe, out, tag, triangles, rays):
            self.assertEqual(len(rays), 1)
            distance = (-24000 - rays[0, 2]) / rays[0, 6]
            self.assertGreater(distance, 0)
            self.assertLess(distance, rays[0, 7])
            return np.array([(0, distance)], dtype=[('index', '<u4'), ('t', '<f4')])

        under = ROOT / 'build' / 'test'
        under.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=under) as directory:
            work = Path(directory)
            for depth, expected in ((1., 0), (0.99999833, 1)):
                with self.subTest(depth=depth):
                    message = io.StringIO()
                    raster = np.full((4, 4), depth, dtype='f4')
                    with (patch.object(rt02_scene, 'raster_depth', return_value=raster),
                          patch.object(rt02_scene, 'trace', side_effect=intersect),
                          contextlib.redirect_stdout(message)):
                        rt02_scene.camera_view(work / 'totk.exe', work, work, [draw], draw, np.zeros(3), rt02_scene.TERRAIN)
                    self.assertIn(f'{expected} raster-aligned', message.getvalue())

    def test_camera_ray_stays_within_raster_clip_planes(self):
        near, far = 1., 10.
        projection = np.array([[4., 0., 0., 0.], [0., 4., 0., 0.],
                               [0., 0., -(far + near) / (far - near), -2 * far * near / (far - near)],
                               [0., 0., -1., 0.]])

        def draw_at(*depths):
            triangles = np.array([[[-2., -1., -z], [2., -1., -z], [0., 2., -z]] for z in depths])
            draw = self.draw(triangles)
            draw.record.update({'draw': '0', 'pass': '1'})
            draw.projection = projection
            draw.viewport = np.array([.5, 4.5, 4., -4., 0., 1.])
            return draw

        def intersect(exe, out, tag, triangles, rays):
            ray = rays[0]
            distance = ray_distances(ray[:3], ray[4:7], triangles)
            distance[(distance < ray[3]) | (distance > ray[7])] = np.inf
            i = int(np.argmin(distance))
            hit = (i, distance[i]) if np.isfinite(distance[i]) else (0xffffffff, -1.)
            return np.array([hit], dtype=[('index', '<u4'), ('t', '<f4')])

        under = ROOT / 'build' / 'test'
        under.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=under) as directory:
            work = Path(directory)
            for depths, expected in (((.5, 2.), '1 raster-aligned'), ((12.,), '0 hits')):
                with self.subTest(depths=depths):
                    draw = draw_at(*depths)
                    message = io.StringIO()
                    raster = np.full((4, 4), far / (far - near) * (1 - near / 2.), dtype='f4')
                    with (patch.object(rt02_scene, 'raster_depth', return_value=raster),
                          patch.object(rt02_scene, 'trace', side_effect=intersect),
                          contextlib.redirect_stdout(message)):
                        rt02_scene.camera_view(work / 'totk.exe', work, work, [draw], draw, np.zeros(3), rt02_scene.TERRAIN)
                    self.assertIn(expected, message.getvalue())

    def test_live_settings_change_before_capture(self):
        clang = shutil.which('clang')
        self.assertTrue(clang, 'Run with UCRT64 Clang on PATH')
        dump = (ROOT / 'runtime' / 'vk_dump.c').read_text()
        start = dump.index('static int active(void)')
        end = dump.index('typedef struct { char *s;', start)
        times = dump.index('static unsigned capture_times(')
        init = dump.index('void vk_dump_init(', times)
        guard_end = dump.index('    const char *d = cfg_get("TOTK_DUMP_DIR");', init)
        guard = dump[init:guard_end].replace('void vk_dump_init(', 'static void route(') + '    routed++;\n}\n'
        boot = (ROOT / 'runtime' / 'boot.c').read_text().split('void rt_boot(void)', 1)[1]
        self.assertLess(boot.index('plat_thread_join(warm)'), boot.index('held = plat_now_ms() - held'))
        self.assertLess(boot.index('held = plat_now_ms() - held'), boot.index('vk_dump_init(1)'))
        self.assertLess(boot.index('vk_dump_init(1)'), boot.index('kern_run_on_guest_main('))
        replay = (ROOT / 'runtime' / 'vk_exec.c').read_text()
        self.assertIn('vk_dump_init(0)', replay)
        present = dump.index('static void rt03_timing_complete(')
        timing_start = dump.index('    if (requested || (rt03_capture && timing)) {', init)
        timing_end = dump.index('    const char *lf =', timing_start)
        arm_timing = ('static void arm_timing(int diffuse_startup, int timing) {\n'
                      '    int requested = rt05_burst || vk_rt07_local;\n' + dump[timing_start:timing_end] + '}\n')
        declarations = """
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#define typeof __typeof__
static uint64_t dump_frame = 12, log_from;
static int64_t geometry_world_us = 6000000, rt04_times[8];
static unsigned rt04_step, rt04_steps;
static uint64_t rt04_previous_fence, issued, done;
static int vk_rt04_tracking, resets, rt05_burst, vk_rt05_shadows, vk_rt06_ambient, vk_rt07_local, mode;
static int vk_rt08_screen, vk_rt08_trace, vk_rt09_diffuse;
static unsigned rt09_window, rt09_windows;
enum { RT08_TIMING_FRAMES = 16 };
static int rt05_mode(void) { return vk_rt06_ambient ? 1 : mode; }
#include <string.h>
static const char *request, *ambient_request, *local_request, *diffuse_request, *timing_request;
static struct { const char *gpu; } config;
#define rt_config() (&config)
static int routed, device_starts, boot_setup, fail_arena, fail_sun, releases;
static int rt07_resources_ready, rt09_resources_ready, diffuse_pipeline_prepares;
static int vk_rt09_prepare_pipelines(void) { diffuse_pipeline_prepares++; return !fail_sun; }
static uint64_t plat_now_ms(void) { return 0; }
static int vk_init(void) { device_starts++; return 1; }
static const char *cfg_get(const char *name) {
    if (!strcmp(name, "TOTK_DUMP_RT05")) return request;
    if (!strcmp(name, "TOTK_DUMP_RT06")) return ambient_request;
    if (!strcmp(name, "TOTK_DUMP_RT07")) return local_request;
    if (!strcmp(name, "TOTK_DUMP_RT09")) return diffuse_request;
    if (!strcmp(name, "TOTK_RT03_TIMING")) return timing_request;
    return NULL;
}
static int cfg_bool(const char *name) {
    const char *value = cfg_get(name);
    assert(value);
    return strcmp(value, "0") != 0;
}
static int vk_sync_fence_wait(uint64_t value, uint64_t timeout) {
    assert(value == issued && timeout == UINT64_MAX); done = value; return 1;
}
static struct {int valid;} rt03_frame, rt03_light, rt08_light;
static int geometry_started, finished, seq, vk_dump_armed, supported, allocations, drains;
static int rec_lock, img_lock;
static int rt03_capture, rt03_shadows, vk_rt03_ready, vk_rt03_timing, vk_rt03_warm;
static int64_t png_bytes;
static const char dir[] = "build/rt02";
static FILE *images_f, *bufs_f, *passes_f;
static struct { uint64_t frames; } gfx_counters = {11};
static int vk_scene_capture_supported(void) { return supported; }
static int vk_scene_capture_allocate(int storage) { (void)storage; assert(!rt05_burst || boot_setup); allocations++; return !fail_arena; }
static int vk_sun_shadow_mode_prepare(void) { return 1; }
static int sun_prepares;
static int vk_sun_shadow_prepare(void) { assert(!rt05_burst || boot_setup); sun_prepares++; return !fail_sun; }
static void vk_sun_shadow_release(void) { releases++; }
static void vk_sun_shadow_save_mode(const char *out) { (void)out; }
static uint64_t vk_sync_issued(void) { return issued; }
static uint64_t vk_sync_fence_done(void) { return done; }
static void vk_scene_capture_reset(void) { resets++; }
static void rt07_present_points(void) {}
static void vk_completion_add(uint64_t fence, void (*complete)(void *), void *arg) {
    (void)fence; complete(arg);
}
static void rt_log(const char *message, ...) { (void)message; }
static int64_t mock_world = -1;
static int64_t frame_step_world_us(void) { return mock_world == -1 ? geometry_world_us : mock_world; }
static void plat_mutex_lock(int *lock) { (void)lock; }
static void plat_mutex_unlock(int *lock) { (void)lock; }
static void vk_sync_finish(void) { drains++; }
static void vk_scene_capture_finish(const char *out) { (void)out; }
static void vk_rt08_save_hits(const char *out) { (void)out; }
static int vk_rt09_history_debug;
static void vk_rt09_save_history(const char *out, unsigned step, uint64_t frame) {
    (void)out; (void)step; (void)frame;
}
static int close_file(FILE *file) { (void)file; return 0; }
#define fclose close_file
"""
        checks = """
int main(void) {
    vk_dump_armed = 1;
    vk_dump_geometry_prepare();
    assert(allocations == 0 && !active() && !vk_dump_geometry_active());
    vk_dump_present(12);
    assert(drains == 0 && finished && !vk_dump_armed && !vk_rt03_ready && !vk_rt03_warm);

    finished = 0;
    geometry_started = 0;
    log_from = 8;
    vk_dump_armed = 1;
    vk_dump_geometry_prepare();
    assert(allocations == 0 && !active() && !vk_dump_geometry_active());
    vk_dump_present(12);
    assert(drains == 1 && finished && !vk_dump_armed);

    finished = 0;
    geometry_started = 0;
    supported = 1;
    vk_dump_geometry_prepare();
    vk_dump_geometry_prepare();
    assert(allocations == 1 && active() && vk_dump_geometry_active());

    assert(capture_times("1000,1000", rt04_times, 8) == 0);
    assert(capture_times("1000,2000", rt04_times, 1) == 0);
    assert(capture_times("1000,", rt04_times, 8) == 0);
    rt04_steps = capture_times("6000,7000", rt04_times, 8);
    assert(rt04_steps == 2);
    vk_rt03_timing = vk_rt04_tracking = 1;
    issued = 42;
    done = 41;
    vk_dump_present(12);
    assert(!finished && !geometry_started && !vk_dump_armed && dump_frame == UINT64_MAX && drains == 1);
    assert(rt04_previous_fence == 42 && geometry_world_us == 7000000);
    vk_dump_present(13);
    assert(!vk_dump_armed && resets == 0);
    done = 42;
    vk_dump_present(13);
    assert(vk_dump_armed && dump_frame == 14 && resets == 1 && drains == 1);

    route(1); // No RT05 request on a normal boot.
    assert(!device_starts && !routed);
    route(0);
    assert(routed == 1);
    request = "26000";
    route(0); route(1); // Disabled shadows allocate nothing.
    assert(routed == 1 && !device_starts);
    mode = 1;
    config.gpu = "null";
    route(1);
    assert(routed == 1 && !device_starts);
    config.gpu = NULL;
    route(1);
    assert(routed == 2 && device_starts == 1);
    rt05_burst = rt03_shadows = 1;
    request = NULL; // The submit path cannot reinitialize a boot capture.
    route(0);
    assert(routed == 2);

    vk_rt03_timing = 0;
    boot_setup = 1;
    fail_sun = 1;
    arm_timing(0, 1);
    assert(!dump_frame && !geometry_world_us);
    dump_frame = UINT64_MAX;
    geometry_world_us = 26000000;
    fail_sun = 0; fail_arena = 1;
    arm_timing(0, 1);
    assert(!dump_frame && !geometry_world_us && !vk_rt03_timing && releases == 2);
    dump_frame = UINT64_MAX;
    geometry_world_us = 26000000;
    fail_arena = 0;
    int before = allocations, previous_sun = sun_prepares;
    arm_timing(0, 1);
    assert(vk_rt03_timing && sun_prepares == previous_sun + 1 && allocations == before + 1);
    boot_setup = 0;
    dump_frame = UINT64_MAX;
    geometry_world_us = 26000000;
    mock_world = 1000000;
    vk_dump_present(32);
    assert(!vk_rt03_warm); // A scheduled RT05 capture must leave unrelated loading draws alone.
    mock_world = 24000000;
    vk_dump_present(64);
    assert(vk_rt03_warm);
    vk_dump_present(65);
    assert(!vk_rt03_warm);
    mock_world = 25950000;
    vk_dump_present(96);
    assert(!vk_rt03_warm);
    mock_world = -1;
    vk_dump_geometry_prepare();
    assert(allocations == before + 1 && sun_prepares == previous_sun + 1);
    dump_frame = 14;
    vk_rt04_tracking = 0;
    rt04_steps = 16;
    rt04_step = geometry_started = 0;
    gfx_counters.frames = 13;
    mode = 0; // Switch off inside a previously scheduled burst.
    vk_dump_geometry_prepare();
    assert(!vk_rt05_shadows && geometry_started == -1 && !vk_dump_geometry_active());
    vk_dump_present(14);
    assert(vk_dump_armed && dump_frame == 15 && rt04_step == 1 && resets == 2);
    gfx_counters.frames++;
    supported = 0; // Scene upscaling or frame generation switched on.
    mode = 1;
    vk_dump_geometry_prepare();
    assert(geometry_started == -1 && !vk_dump_geometry_active());
    vk_dump_present(15);
    gfx_counters.frames++;
    supported = 1;
    vk_dump_geometry_prepare();
    assert(vk_rt05_shadows == 1 && vk_dump_geometry_active() && rt04_step == 2);
    assert(sun_prepares == previous_sun + 1 && allocations == before + 1);
    vk_dump_present(16);
    assert(dump_frame == 17 && geometry_started == 0 && rt04_step == 3);

    rt05_burst = mode = 0;
    ambient_request = "6700";
    route(0); // The replay path cannot initialize an RT06 burst.
    assert(!vk_rt06_ambient && routed == 2);
    route(1);
    assert(vk_rt06_ambient && routed == 3 && device_starts == 2);
    request = "26000"; // An explicit sunlight burst takes priority.
    mode = 1;
    route(1);
    assert(!vk_rt06_ambient && routed == 4 && device_starts == 3);

    request = NULL;
    local_request = "12000";
    route(1); // An existing RT06 request keeps its precedence.
    assert(vk_rt06_ambient && !vk_rt07_local && routed == 5);
    ambient_request = NULL;
    mode = 0;
    route(1);
    assert(!vk_rt07_local && routed == 5 && device_starts == 4);
    route(0);
    assert(vk_rt07_local && !vk_rt06_ambient && routed == 6 && device_starts == 4);

    dump_frame = UINT64_MAX;
    geometry_world_us = 12000000;
    vk_rt03_timing = 0;
    before = allocations;
    previous_sun = sun_prepares;
    arm_timing(0, 1);
    assert(vk_rt03_timing && sun_prepares == previous_sun && allocations == before);
    mock_world = -2;
    vk_dump_present(32);
    assert(!vk_rt03_warm && !rt07_resources_ready && sun_prepares == previous_sun);
    mock_world = 9999999;
    vk_dump_present(64);
    assert(!vk_rt03_warm && !rt07_resources_ready && sun_prepares == previous_sun);
    mock_world = 10000000;
    vk_dump_present(96);
    assert(vk_rt03_warm && rt07_resources_ready && sun_prepares == previous_sun + 1 && allocations == before + 1);
    vk_dump_present(97);
    assert(sun_prepares == previous_sun + 1 && allocations == before + 1);

    rt07_resources_ready = 0;
    fail_arena = 1;
    vk_dump_present(98);
    assert(!vk_rt07_local && !vk_rt03_timing && !dump_frame && !geometry_world_us);
    assert(releases == 3 && !rt07_resources_ready);

    fail_arena = finished = geometry_started = 0;
    rt03_capture = rt03_shadows = vk_rt08_screen = vk_rt08_trace = 1;
    mock_world = geometry_world_us = 17000000;
    dump_frame = UINT64_MAX;
    rt04_step = 0;
    rt04_steps = 2;
    issued = 41;
    done = issued - 1;
    before = resets;
    arm_timing(0, 1);
    assert(vk_rt03_timing);
    vk_dump_present(100);
    assert(dump_frame == 101 && vk_dump_armed);
    rt08_light.valid = 1;
    vk_dump_present(101);
    assert(done == issued && resets == before + 1 && !rt08_light.valid);
    assert(rt04_step == 1 && dump_frame == 102 && vk_dump_armed);
    vk_dump_present(102);
    assert(rt04_step == 2 && !vk_rt03_timing && !vk_dump_armed);

    local_request = NULL;
    diffuse_request = "17000";
    int previous_routes = routed, previous_devices = device_starts;
    route(1);
    route(0); // Timing absent: one-shot capture is armed by the first submission.
    assert(routed == previous_routes + 1 && device_starts == previous_devices);
    timing_request = "1";
    route(0);
    assert(routed == previous_routes + 1 && device_starts == previous_devices);
    route(1);
    assert(routed == previous_routes + 2 && device_starts == previous_devices + 1);

    vk_rt09_diffuse = 1;
    dump_frame = UINT64_MAX;
    geometry_world_us = 17000000;
    before = allocations;
    previous_sun = sun_prepares;
    arm_timing(1, 1);
    assert(vk_rt03_timing && diffuse_pipeline_prepares == 1);
    assert(sun_prepares == previous_sun && allocations == before);
    mock_world = -2;
    vk_dump_present(64);
    assert(!vk_rt03_warm && !rt09_resources_ready && allocations == before);
    mock_world = 14999999;
    vk_dump_present(96);
    assert(!vk_rt03_warm && !rt09_resources_ready && allocations == before);
    mock_world = 15000000;
    vk_dump_present(103); // Warm the first eligible frame regardless of the recurring cadence.
    assert(vk_rt03_warm && rt09_resources_ready && allocations == before + 1);
    assert(sun_prepares == previous_sun + 1);
    vk_dump_present(104);
    assert(!vk_rt03_warm && allocations == before + 1);

    rt09_resources_ready = 0;
    fail_arena = 1;
    int previous_releases = releases;
    vk_dump_present(105);
    assert(!vk_rt03_timing && !dump_frame && !geometry_world_us);
    assert(releases == previous_releases + 1 && !rt09_resources_ready);

    return 0;
}
"""
        under = ROOT / 'build' / 'test'
        under.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=under) as directory:
            source = Path(directory) / 'settings.c'
            binary = Path(directory) / 'settings.exe'
            source.write_text(declarations + dump[start:end] + dump[times:init] + guard + arm_timing + dump[present:] + checks)
            subprocess.run([clang, '-std=c11', '-Wall', '-Wextra', '-Werror', str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_rt02_outputs_stay_in_build(self):
        clang = shutil.which('clang')
        self.assertTrue(clang, 'Run with UCRT64 Clang on PATH')
        capture = (ROOT / 'runtime' / 'vk_scene_capture.c').read_text()
        start = capture.index('int vk_scene_output_path(')
        end = capture.index('#define POSITION_BYTES', start)
        declarations = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
enum { PLAT_FS_OK, PLAT_FS_EXISTS };
enum { PLAT_FS_MISSING = -1, PLAT_FS_DIR, PLAT_FS_LINK };
#define PLAT_PATH_MAX 1024
static char dir[400];
static const char *exe = "C:/work/build/v143/totk.exe";
static const char *link;
static int creates;
static uint32_t plat_process_id(void) { return 42; }
static int plat_fs_kind(const char *path) {
    if (link && !strcmp(path, link)) return PLAT_FS_LINK;
    if (!strcmp(path, "C:/work/build") || !strcmp(path, "C:/work/build/existing")) return PLAT_FS_DIR;
    return PLAT_FS_MISSING;
}
static int plat_fs_mkdir(const char *path) {
    if (!strcmp(path, "C:/work/build/existing")) return PLAT_FS_EXISTS;
    creates++;
    return PLAT_FS_OK;
}
static int plat_exe_path(char *path, size_t cap) { return snprintf(path, cap, "%s", exe) < (int)cap; }
static int plat_full_path(const char *path, char *out, size_t cap) { return snprintf(out, cap, "%s", path) < (int)cap; }
static char *plat_last_sep(const char *path) {
    char *last = NULL;
    for (const char *p = path; *p; ++p) if (*p == '/' || *p == '\\') last = (char *)p;
    return last;
}
"""
        checks = r"""
static int capture_dir(const char *name) {
    return vk_scene_output_path(name, dir, sizeof dir, 1);
}
static int result_file(const char *name) {
    return vk_scene_output_path(name, dir, sizeof dir, 0);
}
int main(void) {
    assert(capture_dir(NULL) && !strcmp(dir, "C:/work/build/rt02/42") && creates == 2);
    assert(capture_dir("C:\\work\\build\\ray-tracing\\porch"));
    assert(!capture_dir("C:/work/dump"));
    assert(!capture_dir("C:/work/build-shadow/data"));
    assert(!capture_dir("C:/work/build/../dump"));
    assert(!capture_dir("C:/work/build/porch/.."));
    assert(!capture_dir("C:/work/build/existing"));
    creates = 0;
    assert(!result_file(NULL));
    assert(!result_file("C:/work/outside.hits"));
    assert(!result_file("C:/work/build/nonexistent/result.hits"));
    assert(!result_file("C:/work/build/existing"));
#ifdef _WIN32
    assert(!result_file("C:/work/build/existing/alias.txt:result") && !creates);
#endif
    assert(result_file("C:/work/build/existing/result.hits") && !creates);
    link = "C:/work/build/junction";
    assert(!capture_dir("C:/work/build/junction/capture") && !creates);
    assert(!result_file("C:/work/build/junction/result.hits") && !creates);
    link = "C:/work/build";
    assert(!capture_dir(NULL) && !creates);
    exe = "C:/work/install/totk.exe";
    assert(!capture_dir(NULL));
    return 0;
}
"""
        under = ROOT / 'build' / 'test'
        under.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=under) as directory:
            source = Path(directory) / 'path.c'
            binary = Path(directory) / 'path.exe'
            source.write_text(declarations + capture[start:end] + checks)
            subprocess.run([clang, '-std=c11', '-Wall', '-Wextra', '-Werror', str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_original_vertex_shader_patch(self):
        clang, glslc, validator = (shutil.which(p) for p in ('clang', 'glslc', 'spirv-val'))
        self.assertTrue(clang and glslc and validator, 'Run with UCRT64 Clang and SPIR-V tools on PATH')
        under = ROOT / 'build' / 'test'
        under.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=under) as d:
            work = Path(d)
            source = work / 'fixture.vert'
            source.write_text('#version 450\nlayout(location=0) in vec3 p;\n'
                              'layout(location=0) out vec4 uv;\n'
                              'layout(location=1) out vec4 normal;\n'
                              'layout(location=2) out vec4 tangent;\n'
                              'void main(){gl_Position=vec4(p,1.0); uv=vec4(p.xy,0,1);'
                              'normal=vec4(0,0,1,0); tangent=vec4(1,0,0,1);}\n')
            original = work / 'fixture.spv'
            subprocess.run([glslc, '--target-env=vulkan1.1', str(source), '-o', str(original)], check=True)
            dll = work / 'patcher.dll'
            subprocess.run([clang, '-std=c11', '-Wall', '-Wextra', '-Werror', '-shared',
                            str(ROOT / 'runtime' / 'vk_scene_xfb.c'), '-o', str(dll)], check=True)
            # Use a short-lived process so the native module closes before Windows removes the directory.
            wrapper = """\
import ctypes as c
import pathlib as p
import sys
lib, spirv, output = map(p.Path, sys.argv[1:4])
mode = sys.argv[4]
module = c.CDLL(str(lib))
suffix, extra_words = {'position': ('', 18), 'uv': ('_uv', 30), 'material': ('_material', 54)}[mode]
func = getattr(module, 'vk_scene_xfb_spirv' + suffix)
func.argtypes = [c.POINTER(c.c_uint32), c.c_size_t, c.POINTER(c.c_size_t)]
func.restype = c.POINTER(c.c_uint32)
def patch(raw):
    words = (c.c_uint32 * (len(raw) // 4)).from_buffer_copy(raw)
    length = c.c_size_t()
    return func(words, len(words), c.byref(length)), length.value
raw = spirv.read_bytes()
words, length = patch(raw)
assert words and length == len(raw) // 4 + extra_words
out = c.string_at(words, 4 * length)
output.write_bytes(out)
for invalid in (raw[:24], out, bytes(len(raw))):
    words, length = patch(invalid)
    assert not words and not length
"""
            for mode in ('position', 'uv', 'material'):
                patched = work / f'capture-{mode}.spv'
                subprocess.run([sys.executable, '-c', wrapper, str(dll), str(original), str(patched), mode], check=True)
                subprocess.run([validator, '--target-env', 'vulkan1.3', str(patched)], check=True)


if __name__ == '__main__':
    unittest.main()
