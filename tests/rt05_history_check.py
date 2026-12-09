"""Run RT05's CPU reprojection and reset decisions on original scene transitions."""
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def definition(source, name):
    end = source.index('} ' + name + ';') + len('} ' + name + ';')
    return source[source.rindex('typedef struct {', 0, end):end]


def class_clear_case():
    """Exercise publication, writes, registration and lookup in command order."""
    dump = (ROOT / 'runtime/vk_dump.c').read_text(encoding='utf-8')
    replay = (ROOT / 'runtime/vk_exec.c').read_text(encoding='utf-8')
    draw = (ROOT / 'runtime/vk_exec_draw.c').read_text(encoding='utf-8')
    transfer = (ROOT / 'runtime/vk_exec_xfer.c').read_text(encoding='utf-8')

    def section(source, first, stop):
        start = source.index(first)
        return source[start:source.index(stop, start)]

    harness = r'''
#include "vk_exec.h"
#include "vk_rt07_depth.h"
static int rt03_shadows = 1, rt03_capture = 1, pass_draws;
#define active() 1
#define plat_mutex_lock(...) ((void)0)
#define plat_mutex_unlock(...) ((void)0)
int vk_dump_armed = 1, vk_rt05_shadows = 1, vk_rt03_ready, vk_rt06_ambient, vk_rt07_local;
static struct {
    VkImage depth, resolved_depth, tile_depth;
    VkDescriptorBufferInfo tiles;
    uint64_t tile_fence, linear_address, linear_serial, resolved_address;
    int copy_pending, depth_copied, no_color_depth_draws;
} rt07_points;
#define vk_rt07_point_timestamp(...) ((void)0)
#define vk_rt07_point_recorded() ((void)0)
static int vk_rt04_probe_indices_test;
#define vk_rt04_probe_indices vk_rt04_probe_indices_test
static VkTexImage ids, unrelated;
static tex_t tex, other_tex;
static const VkTexImage *bound = &ids;
static unsigned token = 17, writes, depth_copies;
static void fake_depth_copy(VkBufferImageCopy copy) {
    assert(copy.bufferOffset == VK_RT07_DEPTH_OFFSET && copy.imageSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT);
    assert(copy.imageExtent.width == VK_RT07_DEPTH_W && copy.imageExtent.height == VK_RT07_DEPTH_H);
    depth_copies++;
}

static float test_c4[148 * 4], test_c11[26 * 4], resolve_vs[148 * 4], resolve_fs[7 * 4];
static VkDescriptorBufferInfo resolve_tiles;
static VkDescriptorBufferInfo fixture_storage(uint64_t bytes) {
    return resolve_tiles.range >= bytes ? resolve_tiles : (VkDescriptorBufferInfo){0};
}
static const uint8_t *fixture_uniform(const VkExec *ex, int stage, int slot) {
    if (slot != 3) return (const uint8_t *)(slot == 11 ? test_c11 : test_c4);
    int nvn = stage == GFX_STAGE_VS ? NVN_SHADER_STAGE_VERTEX : NVN_SHADER_STAGE_FRAGMENT;
    if (!ex->ubo[nvn][0].addr) return NULL;
    return (const uint8_t *)(stage == GFX_STAGE_VS ? resolve_vs : resolve_fs);
}
#define vk_exec_bound_uniform(ex,stage,slot,n,temp) fixture_uniform(ex,stage,slot)
#define vk_exec_storage_descriptor(ex,stage,slot,bytes) fixture_storage(bytes)
#define vk_dump_geometry_active() 1
#define shader_hash(fs) ((fs) ? (uint64_t)(uintptr_t)(fs) : 0xab5dc86e95207e85ull)
static VkRect2D test_scissor = {{0,0},{1600,896}};
#define vk_exec_scissor(ex) test_scissor
#define vk_pipeline_volume_bias(state) 0
uint32_t vk_pipeline_target_wmask(const VkPipeState *state, int i) {
    uintptr_t fs = (uintptr_t)state->fs;
    if (fs == 0xab5dc86e95207e85ull || fs == 0x9e3096252731437bull) return 0;
    return (state->chmask.mask >> (4 * i)) & 15;
}
#define vk_texture_by_id(id, view, override) ((id) == 1 ? &ids : &unrelated)
#define vk_texture_lock() ((void)0)
#define vk_texture_unlock() ((void)0)
static uint32_t fs_mapping=0x01020202, vs_mapping=0x01020202;
static unsigned color_components=4;
static const VkTexImage *class_sampled(VkExec *ex, int stage, int slot, VkDescriptorImageInfo *desc, uint32_t *mapping) {
    (void)ex;
    (void)slot;
    *desc = (VkDescriptorImageInfo){.imageLayout=VK_IMAGE_LAYOUT_GENERAL};
    *mapping = stage == GFX_STAGE_FS ? fs_mapping : vs_mapping;
    return bound;
}
static const VkTexImage *(*sampled_for_fixture)(VkExec *, int, int, VkDescriptorImageInfo *, uint32_t *)=class_sampled;
#define vk_exec_bound_sampled_locked(...) sampled_for_fixture(__VA_ARGS__)
static int fixture_sampler(samp_par *s) {
    *s=(samp_par){.ws=NVN_WRAP_MODE_CLAMP_TO_EDGE,.wt=NVN_WRAP_MODE_CLAMP_TO_EDGE,
        .magf=NVN_MAG_FILTER_LINEAR,.minf=1,.cmp_mode=NVN_COMPARE_MODE_NONE,.reduction=NVN_SAMPLER_REDUCTION_AVERAGE};
    return 1;
}
#define vk_sampler_bound_params_locked(id, sampler, s) ((sampler)==(VkSampler)(uintptr_t)1 && fixture_sampler(s))
#define vk_sampler_params(id, s) fixture_sampler(s)
#define gfx_shader_outputs(fs, o) ((o)[0]=(GfxShaderIo){.comps=color_components},1u)
#define vk_texture_slot_token(slot) (token)
#define vk_texture_cached_slot_locked(slot, has_view) (bound)
#define vk_exec_target_view(...) ((VkImageView)(uintptr_t)1)
// The recording stubs intentionally leave some production parameters and locals unused.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-variable"
'''
    harness += section(dump, 'static int nvn_stage(', 'static const char *decl_type(')
    harness += section(dump, 'static struct {\n    const VkTexImage *device, *linear;', 'static const VkTexImage *rt03_texture_input')
    harness += section(dump, 'static int rt03_scene_view(', 'int vk_rt05_coverage_warm(')
    harness += section(dump, 'static int rt08_class_zero(', 'int vk_rt08_reflection_bound(')
    harness += section(dump, 'int vk_rt05_scene_mask_pending(', 'static int rt03_gbuffer(')
    harness += section(dump, '#define RT05_COMPOSITE_FS', 'static size_t rt05_coverage_spirv(')
    harness += section(dump, 'int vk_rt03_sun_pending(', 'VkImageView vk_rt03_sun_view(')
    harness += section(dump, 'static int rt05_fullscreen_producer(', 'enum {\n    RT07_LIGHT_LIMIT')
    harness += section(dump, 'static int rt07_receiver_subresource(', 'static int rt07_pass_preserves_inputs(')
    harness += section(dump, 'static int rt07_depth_quad(', 'static int rt05_sunlight_producer(')
    harness += section(dump, 'static int rt05_sunlight_producer(', 'static void rt03_lighting_draw(')
    harness += section(dump, 'static int rt03_gbuffer(', 'int vk_dump_rt05_class_mask_ready(')
    harness += '''
static struct { const VkTexImage *classes, *normals; VkImage guides[5]; int invalid; } rt08_light;
#define rt08_image_view(...) 0
#define vk_rt08_pixel_binding() ((VkDescriptorBufferInfo){0})
'''
    harness += section(dump, 'static void rt08_image_write(VkImage image) {', 'static int rt08_image_view(')
    harness += section(dump, 'int vk_rt05_class_write(', 'static struct {\n    VkRt08Lighting data;')
    harness += section(dump, 'static void rt03_lighting_end(', '    if (rt03_light.valid && !rt03_light.invalid)') + '}\n'
    harness += '#define rt03_lighting_draw(...) ((void)0)\n#define rt08_lighting_draw(...) ((void)0)\n'
    harness += r'''
#define vk_rt07_scene_binding() ((VkDescriptorBufferInfo){(VkBuffer)(uintptr_t)7,0,VK_RT07_STORAGE_BYTES})
#define vk_exec_barrier(...) ((void)0)
#undef vkCmdPipelineBarrier2
#undef vkCmdCopyImageToBuffer
#define vkCmdPipelineBarrier2(...) ((void)0)
#define vkCmdCopyImageToBuffer(cb, src, layout, buf, n, copy) fake_depth_copy(*(copy))
'''
    harness += section(dump, 'static void rt07_copy_resolved_depth(', 'void vk_dump_pass_end(')
    harness += '#undef vkCmdCopyImageToBuffer\n#undef vk_exec_barrier\n'
    harness += section(dump, 'void vk_dump_draw(', '    if (vk_rt03_timing) goto out;') + 'out: (void)pass_draws; return;}\n'
    harness += '#undef rt03_lighting_draw\n'
    harness += '''
#define vk_texture_storage_bound_locked(...) ((void)0)
static void bind_storage(VkExec *ex, const VkTexImage *img, const GfxShaderRes *r, VkImageView view) {
    const int storage = 1;
'''
    harness += section(draw, '        if (img && storage) {', '        if (img && !storage') + '}\n'
    harness += definition(transfer, 'Sub')
    harness += r'''
static void end_pass(VkExec *ex) {
    if (!ex->in_pass) return;
    ex->in_pass = 0;
    rt03_lighting_end(ex, 0);
}
static int resolve_sub(const tex_t *t, Sub *s) {
    *s = (Sub){.img=t == &tex ? &ids : &unrelated, .w=1600, .h=896, .nz=1, .aspect=VK_IMAGE_ASPECT_COLOR_BIT};
    return t != NULL;
}
#define vk_exec_pass_begin(ex) ((ex)->in_pass = 1)
#define vk_exec_pass_end(ex) end_pass(ex)
#define vk_exec_barrier(ex) end_pass(ex)
#define resolve_rt(ex) ((void)0)
#define warn_once(...) ((void)0)
#define whole_target(ex,t) (!(ex)->in_pass)
#define max1(x) ((x) ? (x) : 1)
#define int_format(x) 0
#define sub_resolve(t,v,h,r,d,s) resolve_sub(t,s)
#define vk_texture_gpu_written(...) ((void)0)
#define buffer_side(ex,s,addr,size,c,m) ((*(size)=1),1)
#define sub_offset(s) ((VkOffset3D){0})
#define sub_extent(s) ((VkExtent3D){1,1,1})
#define sub_layers(s) ((VkImageSubresourceLayers){0})
#undef VK_AHEAD_READ
#define VK_AHEAD_READ(...) ((void)0)
#define vk_mem_count(...) ((void)0)
#define vk_mem_gpu_wrote(...) ((void)0)
#define note_gpu_write(...) ((void)0)
#undef vkCmdCopyImage
#undef vkCmdResolveImage
#undef vkCmdBlitImage
#undef vkCmdCopyBufferToImage
#undef vkCmdCopyImageToBuffer
#undef vkCmdClearColorImage
#undef vkCmdClearDepthStencilImage
#undef vkCmdClearAttachments
#define vkCmdCopyImage(...) (++writes)
#define vkCmdResolveImage(...) (++writes)
#define vkCmdBlitImage(...) (++writes)
#define vkCmdCopyBufferToImage(...) (++writes)
#define vkCmdCopyImageToBuffer(...) (++writes)
#define vkCmdClearColorImage(...) (++writes)
#define vkCmdClearDepthStencilImage(...) (++writes)
#define vkCmdClearAttachments(...) (++writes)
'''
    harness += section(replay, 'static void clear_attachment(', '// ---- the op loop')
    harness += section(transfer, 'static void copy_buffer_image(', '// Lookahead can prove a rejection')
    harness += section(transfer, 'static void copy_t2t(', '// ---- buffer to buffer')
    harness += section(transfer, 'static int clear_tex_admitted(', 'int vk_exec_texture_clear_may_record(')
    harness += section(transfer, 'static void clear_tex(', 'void vk_exec_op_xfer(')
    return harness + r'''
#pragma clang diagnostic pop
static VkExecTarget scene_color(VkImage image) {
    return (VkExecTarget){.image=image,.format=VK_FORMAT_B10G11R11_UFLOAT_PACK32,.width=1600,.height=896,
                          .samples=1,.layers=1,.aspect=VK_IMAGE_ASPECT_COLOR_BIT,.view_type=VK_IMAGE_VIEW_TYPE_2D};
}

static void local_receiver_depth(void) {
    static VkExec ex;
    VkTexImage device = {.image=(VkImage)(uintptr_t)4,.addr=4096,.usage=VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    ids = (VkTexImage){.image=(VkImage)(uintptr_t)2,.addr=8192,.levels=1};
    unrelated.image = (VkImage)(uintptr_t)3;
    ex = (VkExec){.fence=41,.pass_ncolor=8,.pass_w=800,.pass_h=448,.pass_layers=1};
    ex.color[7] = (VkExecTarget){.image=ids.image,.format=VK_FORMAT_R32_SFLOAT,.width=800,.height=448,
                                 .layers=1,.samples=1,.view_type=VK_IMAGE_VIEW_TYPE_2D};
    ex.depth = ex.color[7];
    ex.depth.image = device.image;
    ex.depth.img = &device;
    ex.depth.format = ex.pass_depth = VK_FORMAT_D16_UNORM;
    rt03_frame.fence = ex.fence;
    vk_rt07_local = 1;
    rt07_points.depth = VK_NULL_HANDLE;
    VkPipeState resolve = {.vs=(const GfxShader*)(uintptr_t)0x520408517a4cccc6ull,
                           .fs=(const GfxShader*)(uintptr_t)0x9e3096252731437bull,
                           .prim=NVN_DRAW_PRIMITIVE_TRIANGLES,.samples=1,
                           .poly={.mode=NVN_POLYGON_MODE_FILL,.cull=NVN_FACE_BACK,.front=NVN_FRONT_FACE_CCW},
                           .color={.alpha_func=NVN_ALPHA_FUNC_ALWAYS},
                           .ds={.dt=1,.dw=1,.df=NVN_DEPTH_FUNC_ALWAYS}};
    VkViewport viewport = {0,448,800,-448,0,1};
    test_scissor = (VkRect2D){{0,0},{800,448}};
    p_draw_idx quad = {.count=6,.itype=NVN_INDEX_TYPE_UNSIGNED_BYTE,.instances=350};
    VkPipeState half = resolve;
    half.vs = (const GfxShader*)(uintptr_t)0xe5b7b53fff4c5a9bull;
    half.fs = (const GfxShader*)(uintptr_t)0xab5dc86e95207e85ull;
    VkBuffer tile_buffer = (VkBuffer)(uintptr_t)5;
    resolve_tiles = (VkDescriptorBufferInfo){tile_buffer, 896, 350 * 16};
    ex.ssbo[NVN_SHADER_STAGE_VERTEX][0].addr = 896;
    rt07_depth_draw(&ex, &half, viewport, &quad);
    assert(rt07_points.tiles.buffer == tile_buffer && rt07_points.tile_depth == ids.image);
    VkPipeState empty_half = half;
    empty_half.poly.cull = NVN_FACE_FRONT_AND_BACK;
    rt07_depth_draw(&ex, &empty_half, viewport, &quad);
    assert(rt07_points.tile_depth == ids.image);
    empty_half.poly.cull = NVN_FACE_BACK;
    empty_half.ds.df = NVN_DEPTH_FUNC_NEVER;
    rt07_depth_draw(&ex, &empty_half, viewport, &quad);
    assert(rt07_points.tile_depth == ids.image);
    empty_half = half;
    empty_half.chmask.mask = UINT32_MAX;
    empty_half.ds.dw = 0;
    rt07_depth_draw(&ex, &empty_half, viewport, &quad);
    assert(rt07_points.tile_depth == ids.image);
    rt07_points.no_color_depth_draws = 0;
    resolve_tiles = (VkDescriptorBufferInfo){tile_buffer, 448, 448 + 350 * 16};
    ex.ssbo[NVN_SHADER_STAGE_VERTEX][0].addr = 448;
    ex.ubo[NVN_SHADER_STAGE_VERTEX][0].addr = 1024;
    ex.ubo[NVN_SHADER_STAGE_FRAGMENT][0].addr = 2048;
    const uint32_t grid[] = {25,14};
    memcpy(resolve_vs + 146 * 4 + 2, grid, sizeof grid);
    resolve_vs[147 * 4] = resolve_vs[147 * 4 + 1] = 1;
    rt03_frame.c4[14 * 4] = resolve_fs[6 * 4] = 1;
    rt03_frame.c4[14 * 4 + 1] = resolve_fs[6 * 4 + 1] = 25000;
    resolve_fs[6 * 4 + 2] = 24999;
    ex.depth.format = ex.pass_depth = VK_FORMAT_D32_SFLOAT;
    ex.pass_ncolor = 1;
    ex.color[0] = ex.color[7];
    rt07_points.depth = ids.image;
    bound = &ids;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image && !rt07_points.depth_copied);
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    pass_draws = 2;
    rt07_copy_resolved_depth(&ex);
    assert(!depth_copies && !rt07_points.depth_copied);
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    VkPipeState culled_resolve = resolve;
    culled_resolve.poly.cull = NVN_FACE_FRONT_AND_BACK;
    rt07_depth_draw(&ex, &culled_resolve, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image && rt07_points.copy_pending);
    VkPipeState no_write_resolve = resolve;
    no_write_resolve.chmask.mask = UINT32_MAX;
    no_write_resolve.ds.dw = 0;
    rt07_depth_draw(&ex, &no_write_resolve, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image && rt07_points.copy_pending);
    VkPipeState green_only = {.fs=(const GfxShader*)(uintptr_t)0x7da836ffc48198f6ull,
                              .prim=NVN_DRAW_PRIMITIVE_TRIANGLES,
                              .chmask={.mask=VK_COLOR_COMPONENT_G_BIT}};
    rt07_depth_draw(&ex, &green_only, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image && rt07_points.copy_pending);
    pass_draws += 2;
    rt07_copy_resolved_depth(&ex);
    assert(depth_copies == 1 && rt07_points.depth_copied && ex.recorded == 3 && pass_draws == 4);
    rt07_points.no_color_depth_draws = 0;
    assert(rt07_points.resolved_address == device.addr && rt07_points.linear_address == ids.addr);
    rt07_copy_resolved_depth(&ex);
    assert(depth_copies == 1);
    rt07_depth_draw(&ex, &culled_resolve, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image && rt07_points.depth_copied);
    VkPipeState failed_depth_resolve = resolve;
    failed_depth_resolve.ds.df = NVN_DEPTH_FUNC_NEVER;
    rt07_depth_draw(&ex, &failed_depth_resolve, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image && rt07_points.depth_copied);
    rt07_depth_draw(&ex, &no_write_resolve, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image && rt07_points.depth_copied);
    no_write_resolve.ds.dt = 0;
    no_write_resolve.ds.dw = 1;
    rt07_depth_draw(&ex, &no_write_resolve, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image && rt07_points.depth_copied);
#define REJECT_RESOLVE(change) do { \
    VkPipeState invalid = resolve; change; \
    rt07_depth_draw(&ex, &invalid, viewport, &quad); \
    assert(!rt07_points.resolved_depth); \
    rt07_depth_draw(&ex, &resolve, viewport, &quad); \
    assert(rt07_points.resolved_depth == device.image); \
} while (0)
    VkPipeState discarded_resolve = resolve;
    discarded_resolve.raster_discard = 1;
    rt07_depth_draw(&ex, &discarded_resolve, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image && rt07_points.depth_copied);
    rt07_points.resolved_depth = VK_NULL_HANDLE;
    rt07_depth_draw(&ex, &discarded_resolve, viewport, &quad);
    assert(!rt07_points.resolved_depth && !rt07_points.copy_pending);
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    REJECT_RESOLVE(invalid.ds.df=NVN_DEPTH_FUNC_EQUAL);
    REJECT_RESOLVE(invalid.ds.st=1);
    REJECT_RESOLVE(invalid.poly.cull=NVN_FACE_FRONT);
#undef REJECT_RESOLVE
    resolve_tiles.buffer = VK_NULL_HANDLE;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(!rt07_points.resolved_depth);
    resolve_tiles.buffer = tile_buffer;
    resolve_tiles.offset++;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(!rt07_points.resolved_depth);
    resolve_tiles.offset--;
    resolve_tiles.range--;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(!rt07_points.resolved_depth);
    resolve_tiles.range++;
    ex.ubo[NVN_SHADER_STAGE_VERTEX][0].addr = 0;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(!rt07_points.resolved_depth);
    ex.ubo[NVN_SHADER_STAGE_VERTEX][0].addr = 1024;
    resolve_vs[147 * 4] = .5f;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(!rt07_points.resolved_depth);
    resolve_vs[147 * 4] = 1;
    rt07_points.tile_fence--;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(!rt07_points.resolved_depth);
    rt07_points.tile_fence++;
    ex.ubo[NVN_SHADER_STAGE_FRAGMENT][0].addr = 0;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(!rt07_points.resolved_depth);
    ex.ubo[NVN_SHADER_STAGE_FRAGMENT][0].addr = 2048;
    resolve_fs[6 * 4 + 2] = 20000;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(!rt07_points.resolved_depth);
    resolve_fs[6 * 4 + 2] = 24999;
    rt07_depth_draw(&ex, &resolve, viewport, NULL);
    assert(!rt07_points.resolved_depth);
    bound = &unrelated;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(!rt07_points.resolved_depth);
    bound = &ids;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    vk_dump_lighting_image_write(&ex, &unrelated, 0, 0);
    assert(rt07_points.resolved_depth == device.image);
    vk_dump_lighting_image_write(&ex, &device, 0, 0);
    assert(rt07_points.depth && !rt07_points.resolved_depth);
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    VkPipeState unknown = {.ds={.dt=1,.dw=1},.raster_discard=1};
    rt07_depth_draw(&ex, &unknown, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image);
    unknown.raster_discard = 0;
    unknown.prim = NVN_DRAW_PRIMITIVE_TRIANGLES;
    unknown.ds.df = NVN_DEPTH_FUNC_ALWAYS;
    unknown.poly.cull = NVN_FACE_FRONT_AND_BACK;
    rt07_depth_draw(&ex, &unknown, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image);
    unknown.poly.cull = NVN_FACE_NONE;
    unknown.ds.df = NVN_DEPTH_FUNC_NEVER;
    rt07_depth_draw(&ex, &unknown, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image);
    unknown.ds.df = NVN_DEPTH_FUNC_ALWAYS;
    unknown.prim = NVN_DRAW_PRIMITIVE_LINES;
    unknown.poly.cull = NVN_FACE_FRONT_AND_BACK;
    rt07_depth_draw(&ex, &unknown, viewport, &quad);
    assert(rt07_points.depth && !rt07_points.resolved_depth);
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    vk_dump_lighting_image_write(&ex, &ids, 0, 0);
    assert(!rt07_points.depth && !rt07_points.resolved_depth);
    rt07_points.depth = ids.image;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image);
    rt07_depth_draw(&ex, &green_only, viewport, &quad);
    assert(rt07_points.depth == ids.image && rt07_points.resolved_depth == device.image);
    // The same mutable image viewed as RG16F can store green, but has no blue channel.
    ex.color[0].format = VK_FORMAT_R16G16_SFLOAT;
    VkPipeState blue_only = green_only;
    blue_only.chmask.mask = VK_COLOR_COMPONENT_B_BIT;
    rt07_depth_draw(&ex, &blue_only, viewport, &quad);
    assert(rt07_points.depth == ids.image && rt07_points.resolved_depth == device.image);
    rt07_depth_draw(&ex, &green_only, viewport, &quad);
    assert(!rt07_points.depth && !rt07_points.resolved_depth);
    ex.color[0].format = VK_FORMAT_R32_SFLOAT;
    rt07_points.depth = ids.image;
    rt07_depth_draw(&ex, &resolve, viewport, &quad);
    assert(rt07_points.resolved_depth == device.image);
    VkPipeState other = green_only;
    other.chmask.mask = VK_COLOR_COMPONENT_R_BIT;
    other.poly.cull = NVN_FACE_FRONT_AND_BACK;
    rt07_depth_draw(&ex, &other, viewport, &quad);
    assert(rt07_points.depth && rt07_points.resolved_depth == device.image);
    other.poly.cull = NVN_FACE_NONE;
    other.ds = (ds_st){.dt=1,.df=NVN_DEPTH_FUNC_NEVER};
    rt07_depth_draw(&ex, &other, viewport, &quad);
    assert(rt07_points.depth && rt07_points.resolved_depth == device.image);
    ex.pass_depth = VK_FORMAT_UNDEFINED;
    rt07_depth_draw(&ex, &other, viewport, &quad);
    assert(!rt07_points.depth && !rt07_points.resolved_depth);
    test_scissor = (VkRect2D){{0,0},{1600,896}};
    vk_rt07_local = 0;
}

static void pre_filter_depth_writes(void) {
    enum { UNRELATED, DEVICE_DEPTH, LINEAR_DEPTH, ORDINARY_DEPTH, ORDINARY_LINEAR, STORAGE_LINEAR,
           GBUFFER_DEPTH, GBUFFER_LINEAR, GBUFFER_NO_FRAGMENT, GBUFFER_BLEND, GBUFFER_PAIRED,
           GBUFFER_READ_ONLY };
    static const uint64_t producers[][2] = {
        {0x8c171ee866c4152bull, 0x7b7d07cd75b9c324ull},
        {0x5212dec89c4a4a7full, 0x1d8b7d0b59fbc0aaull},
        {0x55ecd01c172a94b6ull, 0x53bfe59f4a322ebfull},
        {0x78b40585a24076e4ull, 0x1d8b7d0b59fbc0aaull},
        {0xd7413ed55996b234ull, 0xce84eeb81f18e617ull},
    };
    static VkExec ex;
    const int cases = GBUFFER_READ_ONLY + sizeof producers / sizeof producers[0];
    for (int op = UNRELATED; op < cases; op++) {
        ids = (VkTexImage){.image=(VkImage)(uintptr_t)2};
        unrelated.image=(VkImage)(uintptr_t)4;
        VkTexImage depth = {.image=(VkImage)(uintptr_t)3};
        ex=(VkExec){.fence=41,.pass_w=1600,.pass_h=896};
        ex.depth=(VkExecTarget){.img=&depth,.image=depth.image,.aspect=VK_IMAGE_ASPECT_DEPTH_BIT};
        rt03_frame=(typeof(rt03_frame)){.device=depth.image,.linear=ids.image};
        if (op==DEVICE_DEPTH) clear_ds(&ex,&(p_clear_ds){.depth=0,.depth_mask=1});
        else if (op<=LINEAR_DEPTH) copy_buffer_image(&ex,&(p_copy_b2t){.tex=op==LINEAR_DEPTH ? &tex : &other_tex},1);
        else if (op==STORAGE_LINEAR) {
            const GfxShaderRes res = {.flags=4};
            bind_storage(&ex, &ids, &res, (VkImageView)(uintptr_t)1);
        } else if (op>=GBUFFER_DEPTH) {
            ex.pass_ncolor=8;
            ex.color[5]=scene_color((VkImage)(uintptr_t)5);
            ex.color[7]=(VkExecTarget){.image=ids.image,.format=VK_FORMAT_R32_SFLOAT,.samples=1,.layers=1};
            ex.depth.format=VK_FORMAT_D32_SFLOAT;
            ex.depth.samples=ex.depth.layers=1;
            rt03_lighting_end(&ex,0);
            assert(rt03_gbuffer(&ex) && rt03_frame.scene==ex.color[5].image);
            VkPipeState state = {
                .fs=op==GBUFFER_NO_FRAGMENT ? NULL : (GfxShader*)(uintptr_t)1,
                .chmask={.mask=op!=GBUFFER_DEPTH ? UINT32_C(15)<<28 : 0},
                .ds={.dt=1,.dw=op!=GBUFFER_LINEAR,.df=NVN_DEPTH_FUNC_LEQUAL},
                .color={.logic_op=NVN_LOGIC_OP_COPY},
            };
            if (op==GBUFFER_BLEND) {
                state.color.blend_en = 1u << 7;
                state.blend[7] = (blend_st){.src_rgb=NVN_BLEND_FUNC_ZERO,.dst_rgb=NVN_BLEND_FUNC_ONE,
                                            .eq_rgb=NVN_BLEND_EQUATION_ADD};
            }
            if (op>=GBUFFER_READ_ONLY) {
                const uint64_t *pair = producers[op-GBUFFER_READ_ONLY];
                state.vs = (GfxShader*)(uintptr_t)pair[0];
                state.fs = (GfxShader*)(uintptr_t)pair[1];
                state.ds.dw = 0;
            }
            vk_dump_draw(&ex,&state,VK_NULL_HANDLE,&(VkPipeInfo){0},(VkViewport){0},NULL,0);
        } else {
            ex.pass_ncolor=1;
            ex.color[0].image=ids.image;
            const VkPipeState state = {.chmask={.mask=op==ORDINARY_LINEAR ? 15 : 0},
                                       .ds={.dt=1,.dw=op==ORDINARY_DEPTH}};
            vk_dump_draw(&ex,&state,VK_NULL_HANDLE,&(VkPipeInfo){0},(VkViewport){0},NULL,0);
        }
        assert(rt03_frame.depth_invalid==(op!=UNRELATED && op<GBUFFER_PAIRED));
    }
}

static void post_filter_writes(void) {
    enum { NONE, UNRELATED, READ_IMAGE, MASKED_DRAW, READ_ONLY_DEPTH, STORAGE_READ,
           SUN_CLEAR, DEPTH_CLEAR, ATTACHMENT_DEPTH_CLEAR, COLOR_DRAW, DEPTH_DRAW, STORAGE_WRITE,
           CLASS_UPLOAD, SUN_COPY };
    static VkExec ex;
    ids = (VkTexImage){.image=(VkImage)(uintptr_t)1, .aspect=VK_IMAGE_ASPECT_COLOR_BIT};
    unrelated = (VkTexImage){.image=(VkImage)(uintptr_t)2};
    for (int op = NONE; op <= SUN_COPY; ++op) {
        ex = (VkExec){.fence=41, .pass_w=800, .pass_h=448, .pass_ncolor=1};
        rt03_frame = (typeof(rt03_frame)){.fence=ex.fence, .scene=(VkImage)(uintptr_t)3,
            .raster=(VkImage)(uintptr_t)4, .linear=(VkImage)(uintptr_t)5, .device=(VkImage)(uintptr_t)6,
            .class_input=(VkImage)(uintptr_t)7, .shadow=(VkImageView)(uintptr_t)8, .material={.img=&ids}};
        vk_rt03_ready = 1;
        if (op == SUN_CLEAR || op == SUN_COPY) rt03_frame.raster = ids.image;
        if (op == COLOR_DRAW || op == MASKED_DRAW) rt03_frame.linear = ids.image;
        if (op == CLASS_UPLOAD) rt03_frame.class_input = ids.image;
        if (op == DEPTH_CLEAR || op == ATTACHMENT_DEPTH_CLEAR || op == DEPTH_DRAW ||
            op == READ_ONLY_DEPTH || op == STORAGE_WRITE || op == STORAGE_READ) rt03_frame.device = ids.image;
        ex.color[0] = (VkExecTarget){.img=&ids,.image=ids.image,.width=800,.height=448,.layers=1};
        ex.depth = (VkExecTarget){.img=&ids,.image=ids.image,.width=800,.height=448,.layers=1,
                                  .aspect=VK_IMAGE_ASPECT_DEPTH_BIT};
        VkPipeState pipe = {0};
        switch (op) {
        case UNRELATED: case SUN_CLEAR: clear_color(&ex,&(p_clear_color){.mask=15}); break;
        case READ_IMAGE: copy_buffer_image(&ex,&(p_copy_b2t){.tex=&tex},0); break;
        case DEPTH_CLEAR: case ATTACHMENT_DEPTH_CLEAR:
            ex.in_pass = op == ATTACHMENT_DEPTH_CLEAR;
            clear_ds(&ex,&(p_clear_ds){.depth_mask=1});
            break;
        case MASKED_DRAW: case COLOR_DRAW: case DEPTH_DRAW: case READ_ONLY_DEPTH:
            pipe.chmask.mask = op == COLOR_DRAW ? 15 : 0;
            pipe.ds.dt = 1;
            pipe.ds.dw = op == DEPTH_DRAW;
            rt05_draw_writes(&ex,&pipe,0,(VkViewport){0},0);
            break;
        case STORAGE_READ: case STORAGE_WRITE: {
            const GfxShaderRes res = {.flags=op == STORAGE_WRITE ? 4 : 0};
            bind_storage(&ex, &ids, &res, (VkImageView)(uintptr_t)1);
            break;
        }
        case CLASS_UPLOAD: copy_buffer_image(&ex,&(p_copy_b2t){.tex=&tex},1); break;
        case SUN_COPY: copy_t2t(&ex,&(p_copy_t2t){.src=&other_tex,.dst=&tex}); break;
        }
        ex.pass_w=1600; ex.pass_h=896; ex.color[0]=scene_color(rt03_frame.scene); ex.depth.format=VK_FORMAT_D16_UNORM;
        pipe.fs=(GfxShader *)(uintptr_t)0xf56c3234f86cdd83ull;
        assert(vk_rt03_sun_pending(&ex,&pipe) == (op < SUN_CLEAR));
        assert((rt03_frame.material.img != NULL) == (op < SUN_CLEAR));
    }
}

static void pending_filter_writes(void) {
    enum { UNRELATED, READ_DEPTH, RGB_BEFORE_FILTER, RASTER_BEFORE_FILTER, COPY_DEPTH, CLEAR_DEPTH,
           WRITE_LINEAR, RASTER_AFTER_FILTER, RGB_AFTER_FILTER, ALPHA_BEFORE_FILTER };
    for (int op = UNRELATED; op <= ALPHA_BEFORE_FILTER; ++op) {
        static VkExec ex;
        ex = (VkExec){.fence=41,.pass_ncolor=1};
        ids = (VkTexImage){.image=(VkImage)(uintptr_t)1,.aspect=VK_IMAGE_ASPECT_COLOR_BIT,
                           .width=1600,.height=896};
        if (op == CLEAR_DEPTH) ids.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        unrelated = (VkTexImage){.image=(VkImage)(uintptr_t)2};
        rt03_frame = (typeof(rt03_frame)){.fence=ex.fence,.raster=(VkImage)(uintptr_t)3,
            .device=ids.image,.linear=(VkImage)(uintptr_t)4};
        vk_rt03_ready = 0;
        if (op == RGB_BEFORE_FILTER || op == RASTER_BEFORE_FILTER || op >= RASTER_AFTER_FILTER) {
            ids.image = rt03_frame.raster;
            rt03_frame.last_filter = op == RASTER_AFTER_FILTER || op == RGB_AFTER_FILTER;
            ex.in_pass = 1;
        }
        ex.color[0] = (VkExecTarget){.img=&ids,.image=ids.image,.width=1600,.height=896,.layers=1};
        switch (op) {
        case UNRELATED: vk_dump_lighting_image_write(&ex,&unrelated, 0, 0); break;
        case READ_DEPTH: copy_buffer_image(&ex,&(p_copy_b2t){.tex=&tex},0); break;
        case RGB_BEFORE_FILTER: case RGB_AFTER_FILTER: case ALPHA_BEFORE_FILTER:
            rt05_draw_writes(&ex,&(VkPipeState){.chmask={.mask=op == ALPHA_BEFORE_FILTER ? 8 : 4}},0,(VkViewport){0},0);
            break;
        case RASTER_BEFORE_FILTER: case RASTER_AFTER_FILTER:
            writes=0;
            clear_color(&ex,&(p_clear_color){.mask=15});
            assert(writes==1);
            break;
        case COPY_DEPTH: copy_t2t(&ex,&(p_copy_t2t){.src=&other_tex,.dst=&tex}); break;
        case CLEAR_DEPTH: clear_tex(&ex,&(p_clear_tex){.tex=&tex,.mask=15}); break;
        case WRITE_LINEAR:
            ex.color[0].image = rt03_frame.linear;
            rt05_draw_writes(&ex,&(VkPipeState){.chmask={.mask=15}},0,(VkViewport){0},0);
            break;
        }
        assert(!!rt03_frame.raster == (op <= RGB_BEFORE_FILTER));
        assert(!rt03_frame.last_filter);
    }
}

static void initial_sunlight(void) {
    static VkExec ex;
    ex = (VkExec){.in_pass=1,.pass_w=800,.pass_h=448,.pass_ncolor=8};
    ids = (VkTexImage){.image=(VkImage)(uintptr_t)1};
    unrelated = (VkTexImage){.image=(VkImage)(uintptr_t)2};
    ex.color[0] = (VkExecTarget){.img=&ids,.image=ids.image,.width=800,.height=448,.samples=1,.layers=1,
                                  .view_type=VK_IMAGE_VIEW_TYPE_2D};
    ex.depth.format = VK_FORMAT_D16_UNORM;
    VkViewport view={.y=448,.width=800,.height=-448,.maxDepth=1};
    VkPipeState draw={.vs=(GfxShader*)(uintptr_t)0x658299dc62ca1bb1ull,.prim=NVN_DRAW_PRIMITIVE_TRIANGLES,
        .samples=1,.poly={.mode=NVN_POLYGON_MODE_FILL,.cull=NVN_FACE_BACK,.front=NVN_FRONT_FACE_CCW},
        .chmask={.mask=15},.color={.logic_op=NVN_LOGIC_OP_COPY,.alpha_func=NVN_ALPHA_FUNC_ALWAYS},
        .ds={.dt=1,.df=NVN_DEPTH_FUNC_EQUAL}};
    test_scissor.extent=(VkExtent2D){800,448};
    p_draw_idx packet={.count=6,.itype=NVN_INDEX_TYPE_UNSIGNED_SHORT,.instances=1};
    assert(rt05_sunlight_producer(&ex,&draw,view,&packet,0x7ea5ea0fe00fa2a2ull));
    ex.color[0].base_layer=1;
    assert(!rt05_sunlight_producer(&ex,&draw,view,&packet,0x7ea5ea0fe00fa2a2ull));
    ex.color[0].base_layer=0;
    ex.color[0].level=1;
    assert(!rt05_sunlight_producer(&ex,&draw,view,&packet,0x7ea5ea0fe00fa2a2ull));
    ex.color[0].level=0;
    ex.color[0].width=1024;
    assert(!rt05_sunlight_producer(&ex,&draw,view,&packet,0x7ea5ea0fe00fa2a2ull));
    ex.color[0].width=800;
    assert(!rt05_sunlight_producer(&ex,&draw,view,NULL,0x7ea5ea0fe00fa2a2ull));
    draw.poly.offset_en=NVN_POLYGON_OFFSET_ENABLE_FILL;
    assert(!rt05_sunlight_producer(&ex,&draw,view,&packet,0x7ea5ea0fe00fa2a2ull));
    draw.poly.offset_en=0;
    draw.chmask.mask=7;
    assert(!rt05_sunlight_producer(&ex,&draw,view,&packet,0x7ea5ea0fe00fa2a2ull));
    rt03_light=(typeof(rt03_light)){.valid=1,.device=&unrelated,.linear=&unrelated};
    writes=0;
    clear_color(&ex,&(p_clear_color){.mask=15});
    assert(writes==1 && rt03_light.invalid);
    rt03_light=(typeof(rt03_light)){0};
    test_scissor.extent=(VkExtent2D){1600,896};
}

static void class_clear(void) {
    enum { NO_WRITE, OTHER_TARGET, MASK_ZERO, DIRECT_CLEAR, ATTACHMENT_CLEAR, TEXTURE_CLEAR,
           BUFFER_UPLOAD, IMAGE_COPY, IMAGE_READ, STORAGE_GUIDE, MIP_GUIDE, LAYER_GUIDE, SCENE_LAYER, SCENE_MIP,
           READ_ONLY_DOWNSAMPLE, DISCARDED_DOWNSAMPLE, CULLED_DOWNSAMPLE, CLIPPED_DOWNSAMPLE, SHORT_DOWNSAMPLE,
           GREEN_MASKED, SCALAR_COLOR, GREEN_PRESERVED, GREEN_THEN_MASKED_DEPTH,
           BAD_CLASS_VIEW, BAD_VERTEX_VIEW, GREEN_WRITE };
    for (int op = NO_WRITE; op <= GREEN_WRITE; ++op) {
        static VkExec ex;
        ex = (VkExec){.in_pass=1,.pass_w=1600,.pass_h=896,.pass_ncolor=8,.fence=10};
        rt03_frame = (typeof(rt03_frame)){0};
        ids = (VkTexImage){.image=(VkImage)(uintptr_t)1,.format=VK_FORMAT_R8G8B8A8_UNORM,.type=VK_IMAGE_TYPE_2D,
            .width=1600,.height=896,.levels=1,.layers=1,.samples=1,.usage=VK_IMAGE_USAGE_SAMPLED_BIT,.aspect=VK_IMAGE_ASPECT_COLOR_BIT};
        if (op == MIP_GUIDE) ids.levels = 2;
        if (op == LAYER_GUIDE) ids.layers = 2;
        if (op == STORAGE_GUIDE) ids.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        unrelated = ids;
        unrelated.image = (VkImage)(uintptr_t)2;
        ex.depth.format = VK_FORMAT_D32_SFLOAT;
        ex.color[0] = (VkExecTarget){.img=&ids,.image=ids.image,.format=ids.format,.width=1600,.height=896,
                                    .samples=1,.layers=1,.view_type=VK_IMAGE_VIEW_TYPE_2D};
        ex.color[1] = (VkExecTarget){.img=&unrelated,.image=unrelated.image};
        ex.color[5] = scene_color((VkImage)(uintptr_t)5);
        ex.color[5].base_layer = op == SCENE_LAYER;
        ex.color[5].level = op == SCENE_MIP;
        ex.color[7] = (VkExecTarget){.image=(VkImage)(uintptr_t)7,.format=VK_FORMAT_R32_SFLOAT};
        if (op != NO_WRITE) {
            VkPipeState write={.fs=(const GfxShader*)(uintptr_t)1,
                .chmask={.mask=(op==GREEN_MASKED ? 13u : 15u) | (1u << 28)},
                .color={.logic_op=NVN_LOGIC_OP_COPY},.ds={.dt=1,.dw=1}};
            if (op==GREEN_PRESERVED) {
                write.color.blend_en=1;
                write.blend[0]=(blend_st){.src_rgb=NVN_BLEND_FUNC_ZERO,.dst_rgb=NVN_BLEND_FUNC_ONE,
                                         .eq_rgb=NVN_BLEND_EQUATION_REVERSE_SUB};
            }
            color_components=op==SCALAR_COLOR ? 1 : 4;
            vk_dump_rt05_class_drawn(&ex,&write,0);
            if (op==GREEN_THEN_MASKED_DEPTH) {
                write.chmask.mask &= ~2u;
                vk_dump_rt05_class_drawn(&ex,&write,0);
                // Record the need for later variants even after this frame's guide retires.
                assert(vk_rt05_class_write(&ex,&write) == VK_RT05_UNVERIFIED_DEPTH);
            }
        }
        writes = 0;
        switch (op) {
        case OTHER_TARGET: clear_color(&ex, &(p_clear_color){.index=1,.mask=15}); break;
        case MASK_ZERO: clear_color(&ex, &(p_clear_color){.mask=0}); break;
        case DIRECT_CLEAR: end_pass(&ex); clear_color(&ex, &(p_clear_color){.mask=15}); break;
        case ATTACHMENT_CLEAR: clear_color(&ex, &(p_clear_color){.mask=15}); break;
        case TEXTURE_CLEAR: clear_tex(&ex, &(p_clear_tex){.tex=&tex,.mask=15}); break;
        case BUFFER_UPLOAD: copy_buffer_image(&ex, &(p_copy_b2t){.tex=&tex}, 1); break;
        case IMAGE_COPY: copy_t2t(&ex, &(p_copy_t2t){.src=&other_tex,.dst=&tex}); break;
        case IMAGE_READ: copy_buffer_image(&ex, &(p_copy_b2t){.tex=&tex}, 0); break;
        }
        end_pass(&ex);
        assert((rt03_frame.scene == ex.color[5].image) == (op != SCENE_LAYER && op != SCENE_MIP));
        assert(writes == (unsigned)(op != NO_WRITE && op != MASK_ZERO && op < STORAGE_GUIDE));
        ex.pass_w=800; ex.pass_h=448;
        ex.depth.format = VK_FORMAT_D16_UNORM;
        VkPipeState downsample = {.vs=(GfxShader*)(uintptr_t)0xe5b7b53fff4c5a9bull,
            .prim=NVN_DRAW_PRIMITIVE_TRIANGLES,.samples=1,.color={.alpha_func=NVN_ALPHA_FUNC_ALWAYS},
            .ds={.dt=1,.dw=op != READ_ONLY_DOWNSAMPLE,.df=NVN_DEPTH_FUNC_ALWAYS},
            .poly={.mode=NVN_POLYGON_MODE_FILL,.cull=NVN_FACE_BACK,.front=NVN_FRONT_FACE_CCW},
            .raster_discard=op == DISCARDED_DOWNSAMPLE};
        if (op == CULLED_DOWNSAMPLE) downsample.poly.cull=NVN_FACE_FRONT_AND_BACK;
        VkViewport view={.y=448,.width=800,.height=-448,.maxDepth=1};
        test_scissor.extent=(VkExtent2D){800,448};
        if (op == CLIPPED_DOWNSAMPLE) { view.x=400; view.width=400; test_scissor.extent.width=400; }
        p_draw_idx packet={.count=6,.itype=NVN_INDEX_TYPE_UNSIGNED_BYTE,.instances=350};
        fs_mapping=op==BAD_CLASS_VIEW ? 0x01010101 : 0x01020202;
        vs_mapping=op==BAD_VERTEX_VIEW ? 0x01010101 : 0x01020202;
        rt05_class_binding(&ex, &downsample, view, op == SHORT_DOWNSAMPLE ? NULL : &packet);
        test_scissor.extent=(VkExtent2D){1600,896};
        int valid = op==OTHER_TARGET || op==MASK_ZERO || op==IMAGE_READ || op==GREEN_WRITE;
        assert((rt05_class_view(&ex) != VK_NULL_HANDLE) == valid);
        if (valid) {
            bound = &unrelated;
            assert(!rt05_class_view(&ex));
            bound = &ids;
            ++token;
            assert(!rt05_class_view(&ex));
        }
    }
    assert(!rt03_frame.class_green_written);
}
'''


def composite_case():
    """Record the real indexed command ordering with controlled descriptors and index backing."""
    dump = (ROOT / 'runtime/vk_dump.c').read_text(encoding='utf-8')
    draw = (ROOT / 'runtime/vk_exec_draw.c').read_text(encoding='utf-8')
    select = dump[dump.index('static int rt03_clamped_sampler('):dump.index('static void rt07_dump_proxy(')]
    select = select[:select.index('int vk_rt03_sun_pending(')] + select[select.index('VkImageView vk_rt03_sun_view('):]
    start = dump.index('static const VkTexImage *rt03_texture_input(')
    inputs = dump[start:dump.index('static int rt03_sun_contract(', start)]
    start = draw.index('int vk_exec_resolve_draw_indices(')
    emit = draw[start:draw.index('int vk_exec_resolve_indirect(')]
    status = draw[draw.index('enum { DRAW_READY'):draw.index('static int prepare_draw(')]
    ray = (ROOT / 'runtime/vk_ray_probe.c').read_text(encoding='utf-8')
    coverage = ray[ray.index('int vk_sun_composite_ready('):ray.index('VkImage vk_sun_debug_image(')]
    return r"""
#undef vk_exec_bound_uniform
#include <stdlib.h>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-parameter"
static VkTexImage raster, linear, material, filter_guides[3];
static int raster_alias, mismatched_slot, mismatched_sampler;
static float cam[148*4], light_class[26*4];
static int emitted, backed, offset, selected, preparations, backing_is_live, select_mirror, begun, ended;
static uint64_t pending_index_addr, query_samples;
static uintptr_t filter_buffer;
int vk_rt04_capture, vk_rt08_capture, vk_rt08_trace, vk_rt08_screen, vk_rt09_diffuse;
static const VkTexImage *composite_texture_by_id(int id, view_t *view, int *has_view) {
    if (id>=101 && id<=104) {
        if (has_view) *has_view = 0;
        return id==101 ? &linear : &filter_guides[id-102];
    }
    if (has_view) *has_view = view && raster_alias;
    if (view) *view = (view_t){.set_swizzle=raster_alias,
                               .swz={NVN_TEXTURE_SWIZZLE_R,NVN_TEXTURE_SWIZZLE_G,
                                     NVN_TEXTURE_SWIZZLE_B,NVN_TEXTURE_SWIZZLE_ONE}};
    return &raster;
}
static const VkTexImage *composite_sampled(VkExec *ex, int stage, int slot, VkDescriptorImageInfo *desc,
                                           uint32_t *mapping) {
    (void)stage;
    if (!slot) return class_sampled(ex, stage, slot, desc, mapping);
    // A re-registered slot can name the expected image while the existing descriptor belongs to another.
    if (slot == mismatched_slot) return NULL;
    const VkTexImage *image=composite_texture_by_id(NVN_HANDLE_TEX(ex->tex[NVN_SHADER_STAGE_FRAGMENT][slot]),NULL,NULL);
    *desc=(VkDescriptorImageInfo){.imageLayout=VK_IMAGE_LAYOUT_GENERAL,
        .sampler=(VkSampler)(uintptr_t)(slot==mismatched_sampler ? 2 : 1)};
    memcpy(mapping,image->swz,sizeof *mapping);
    if (slot==16 && raster_alias) *mapping=(*mapping & 0xffffffu) | NVN_TEXTURE_SWIZZLE_ONE << 24;
    return image;
}
#undef vk_texture_by_id
#define vk_texture_by_id(...) composite_texture_by_id(__VA_ARGS__)
#define vk_exec_bound_uniform(ex,stage,slot,n,temp) ((const uint8_t*)((slot)==11 ? light_class : cam))
#define vk_exec_uniform_descriptor(...) ((VkDescriptorBufferInfo){.buffer=(VkBuffer)filter_buffer})
#define rt_log(...) ((void)0)
#define vk_sun_shadow_status() ((VkImageView)(uintptr_t)9)
static struct {
    VkQueryPool coverage;
    struct { VkBuffer handle; } contact_coverage;
    int coverage_pending;
    struct { uint64_t frame; } previous;
    int sampled;
} sunlight;
#undef vkCmdBeginQuery
#undef vkCmdEndQuery
#define vkCmdBeginQuery(...) (++begun)
#define vkCmdEndQuery(...) (++ended)
#define vkGetQueryPoolResults(device,pool,first,count,size,dst,stride,flags) (*(uint64_t*)(dst)=query_samples,VK_SUCCESS)
""" + coverage + inputs + select + status + r"""
typedef struct VkExecDraw {
    uint32_t c0_binst;
    struct { VkPipeState st; } B;
} VkExecDraw;
static VkPipeState current;
static int bind_for_composite(VkExec *ex, const p_draw_idx *d) {
    selected = vk_rt03_sun_view(ex,0,&current,(VkViewport){.y=896,.width=1600,.height=-896,.maxDepth=1},d) != VK_NULL_HANDLE;
    ++preparations;
    return selected ? DRAW_RT05_COMPOSITE : DRAW_READY;
}
#define prepare_draw(ex,prim,count,restart,idx,verified) bind_for_composite(ex,(verified) ? (idx) : NULL)
#define restart_for(...) 0
#define vk_mem_resolve(addr,bytes,span) ((*(span)=(VkMemSpan){.offset=offset}),backed)
#define vk_mem_span_inplace(span) (backing_is_live)
#define vk_mem_gpu_write_pending(addr,bytes) ((addr) == pending_index_addr)
#define vk_scene_capture_skip(...) ((void)0)
#define vk_scene_capture_family(...) 0
#define vk_scene_capture_draw(...) 0
#define capture_joint_input(...) ((VkSceneVertexInput){0})
#define mvobj_draw(...) ((void)0)
#define bind_index(...) ((void)0)
#define rt_fatal(...) abort()
#undef VK_MEM_USE
#undef VK_MEM_BOUND
#define VK_MEM_USE(...) ((void)(select_mirror && (backing_is_live=2)))
#define VK_MEM_BOUND(...) ((void)0)
#undef vkCmdBindIndexBuffer
#undef vkCmdDrawIndexed
#define vkCmdBindIndexBuffer(...) ((void)0)
#define vkCmdDrawIndexed(...) (++emitted)
""" + emit + r"""
static void producer_packet(void) {
    uint8_t triangle[]={0,2,1};
    p_draw_idx draw={.prim=NVN_DRAW_PRIMITIVE_TRIANGLES,.count=3,.itype=NVN_INDEX_TYPE_UNSIGNED_BYTE,
                     .instances=1,.ibuf=(uintptr_t)triangle};
    backing_is_live=1;
    assert(rt05_index_packet(&draw,&(VkMemSpan){0},sizeof triangle,0));
    pending_index_addr=draw.ibuf;
    assert(!rt05_index_packet(&draw,&(VkMemSpan){0},sizeof triangle,0));
    pending_index_addr=0;
    memset(triangle,0,sizeof triangle);
    assert(!rt05_index_packet(&draw,&(VkMemSpan){0},sizeof triangle,0));
}

static void composite(void) {
    enum { NORMAL, UNBACKED, MISALIGNED_INDEX, DISCARD, BOTH_FACES, ALPHA_ONLY, NO_SOURCE_RGB, OTHER_GEOMETRY,
           DEGENERATE, SYNCED_MIRROR, PENDING_GPU_WRITE, SCENE_LAYER, SCENE_MIP, SCENE_ARRAY, OTHER_FORMAT,
           MATERIAL_CLEARED, OTHER_MATERIAL_CLEARED, MATERIAL_REBUILT, ONE_TILE, EMPTY_TILES,
           GUIDE_DEPTH_CHANGED, GUIDE_HALF_NORMAL_CHANGED, GUIDE_FULL_NORMAL_CHANGED,
           RASTER_EXTENT, RASTER_SWIZZLE_RGB, RASTER_SWIZZLE_ALPHA, RASTER_ALIAS_VIEW,
           LINEAR_DEPTH_SWIZZLE, GUIDE_DEPTH_SWIZZLE, GUIDE_HALF_NORMAL_SWIZZLE, GUIDE_FULL_NORMAL_SWIZZLE,
           GUIDE_UNUSED_CHANNEL_SWIZZLE, GUIDE_FULL_NORMAL_MIP, SCENE_COLOR_CHANGED, SCENE_COLOR_DRAW,
           SCENE_COLOR_ADDITIVE, SCENE_COLOR_STORAGE, SCENE_COLOR_STORAGE_REBOUND, GUEST_QUERY, BOUND_RASTER_MISMATCH, BOUND_GUIDE_MISMATCH,
           BOUND_SAMPLER_MISMATCH, INDIRECT };
    for (int op = NORMAL; op <= INDIRECT; ++op) {
        static VkExec ex;
        VkExecDraw draw={0};
        ex=(VkExec){.draw=&draw,.fence=41,.pass_w=1600,.pass_h=896,.pass_ncolor=1,
                    .oq_open=-1,.oq_counting=op==GUEST_QUERY};
        ex.color[0]=scene_color((VkImage)(uintptr_t)1);
        if (op==SCENE_LAYER) ex.color[0].base_layer=1;
        if (op==SCENE_MIP) ex.color[0].level=1;
        if (op==SCENE_ARRAY) ex.color[0].layers=2, ex.color[0].view_type=VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        if (op==OTHER_FORMAT) ex.color[0].format=VK_FORMAT_R32_SFLOAT;
        raster=(VkTexImage){.image=(VkImage)(uintptr_t)2,.format=VK_FORMAT_R8G8B8A8_UNORM,
                            .type=VK_IMAGE_TYPE_2D,.width=800,.height=448,.levels=1,.layers=1,.samples=1,
                            .swz={NVN_TEXTURE_SWIZZLE_R,NVN_TEXTURE_SWIZZLE_G,NVN_TEXTURE_SWIZZLE_B,NVN_TEXTURE_SWIZZLE_A}};
        if (op==RASTER_EXTENT) raster.width=1024;
        if (op==RASTER_SWIZZLE_RGB) {
            raster.swz[0]=NVN_TEXTURE_SWIZZLE_B;
            raster.swz[2]=NVN_TEXTURE_SWIZZLE_R;
        }
        if (op==RASTER_SWIZZLE_ALPHA) raster.swz[3]=NVN_TEXTURE_SWIZZLE_ONE;
        raster_alias=op==RASTER_ALIAS_VIEW;
        mismatched_slot=op==BOUND_RASTER_MISMATCH ? 16 : op==BOUND_GUIDE_MISMATCH ? 18 : -1;
        mismatched_sampler=op==BOUND_SAMPLER_MISMATCH ? 16 : -1;
        raster.usage=VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        linear=raster;
        linear.image=(VkImage)(uintptr_t)3;
        linear.format=VK_FORMAT_R32_SFLOAT;
        linear.width=1600;
        linear.height=896;
        linear.usage=VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        linear.swz[0]=NVN_TEXTURE_SWIZZLE_R;
        linear.swz[1]=NVN_TEXTURE_SWIZZLE_G;
        linear.swz[2]=NVN_TEXTURE_SWIZZLE_B;
        linear.swz[3]=NVN_TEXTURE_SWIZZLE_A;
        for (unsigned i = 0; i < 3; i++) {
            filter_guides[i]=linear;
            filter_guides[i].image=(VkImage)(uintptr_t)(4+i);
            filter_guides[i].width=i==2 ? 1600 : 800;
            filter_guides[i].height=i==2 ? 896 : 448;
            filter_guides[i].format=i ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R32_SFLOAT;
        }
        ex.tex[nvn_stage(GFX_STAGE_FS)][4]=101;
        ex.tex[nvn_stage(GFX_STAGE_FS)][5]=102;
        ex.tex[nvn_stage(GFX_STAGE_FS)][18]=103;
        ex.tex[nvn_stage(GFX_STAGE_FS)][1]=104;
        if (op==LINEAR_DEPTH_SWIZZLE) linear.swz[0]=NVN_TEXTURE_SWIZZLE_ONE;
        if (op==GUIDE_DEPTH_SWIZZLE) filter_guides[0].swz[0]=NVN_TEXTURE_SWIZZLE_ONE;
        if (op==GUIDE_HALF_NORMAL_SWIZZLE) filter_guides[1].swz[0]=NVN_TEXTURE_SWIZZLE_G;
        if (op==GUIDE_FULL_NORMAL_SWIZZLE) filter_guides[2].swz[1]=NVN_TEXTURE_SWIZZLE_B;
        if (op==GUIDE_UNUSED_CHANNEL_SWIZZLE) filter_guides[2].swz[2]=NVN_TEXTURE_SWIZZLE_ONE;
        if (op==GUIDE_FULL_NORMAL_MIP) filter_guides[2].levels=2;
        material=(VkTexImage){.image=(VkImage)(uintptr_t)10,.format=VK_FORMAT_D16_UNORM,
                              .width=1600,.height=896,.usage=VK_IMAGE_USAGE_SAMPLED_BIT};
        ex.depth=(VkExecTarget){.img=&material,.image=material.image,.format=VK_FORMAT_D16_UNORM,.samples=1,
                               .layers=1,.aspect=VK_IMAGE_ASPECT_DEPTH_BIT};
        rt03_frame=(typeof(rt03_frame)){.fence=ex.fence,.scene=ex.color[0].image,.linear=linear.image,
                                          .raster=raster.image,.shadow=(VkImageView)(uintptr_t)9};
        current=(VkPipeState){.fs=(GfxShader*)(uintptr_t)0xf56c3234f86cdd83ull,
            .vs=(GfxShader*)(uintptr_t)0xdaf474883584e2c7ull,.depth_minus_w=1,.samples=1,
            .poly={.cull=NVN_FACE_BACK,.front=NVN_FRONT_FACE_CCW,.mode=NVN_POLYGON_MODE_FILL},
            .ds={.dt=1,.df=NVN_DEPTH_FUNC_EQUAL},.chmask={.mask=15},
            .color={.blend_en=1,.logic_op=NVN_LOGIC_OP_COPY,.alpha_func=NVN_ALPHA_FUNC_ALWAYS},
            .blend={{.src_rgb=NVN_BLEND_FUNC_ONE,.dst_rgb=NVN_BLEND_FUNC_SRC_ALPHA,.eq_rgb=NVN_BLEND_EQUATION_ADD}}};
        cam[147*4+2]=.5f;
        memcpy(cam+18*4,(const float[]){1600,896,1.f/1600,1.f/896},4*sizeof(float));
        vk_rt05_shadows=vk_rt03_ready=1;
        backed=(op!=UNBACKED); offset=(op==MISALIGNED_INDEX);
        backing_is_live=1;
        select_mirror=op==SYNCED_MIRROR || op==PENDING_GPU_WRITE;
        selected=emitted=preparations=begun=ended=0;
        sunlight=(typeof(sunlight)){.coverage=(VkQueryPool)(uintptr_t)42,.contact_coverage={.handle=(VkBuffer)(uintptr_t)43}};
        query_samples=op==EMPTY_TILES ? 0 : 16;
        filter_buffer=1;
        if (op==DISCARD) current.raster_discard=1;
        if (op==BOTH_FACES) current.poly.cull=NVN_FACE_FRONT_AND_BACK;
        if (op==ALPHA_ONLY) current.chmask.mask=8;
        if (op==NO_SOURCE_RGB) current.blend[0].src_rgb=NVN_BLEND_FUNC_ZERO;
        uint16_t indices[]={0,2,1,1,2,3};
        if (op==DEGENERATE) memset(indices,0,sizeof indices);
        p_draw_idx d={.prim=NVN_DRAW_PRIMITIVE_TRIANGLES,.itype=NVN_INDEX_TYPE_UNSIGNED_SHORT,
                      .count=op==OTHER_GEOMETRY ? 2 : 6,.instances=op==ONE_TILE ? 1 : 350,.ibuf=(uintptr_t)indices};
        pending_index_addr=op==PENDING_GPU_WRITE ? d.ibuf : 0;
        const VkPipeState material_pipe = {.vs=(GfxShader*)(uintptr_t)0x5c304d92ccd2171bull,
            .fs=(GfxShader*)(uintptr_t)0xc8ed0d19ffcee313ull,.samples=1,.prim=NVN_DRAW_PRIMITIVE_TRIANGLES,
            .poly={.cull=NVN_FACE_BACK,.front=NVN_FRONT_FACE_CCW,.mode=NVN_POLYGON_MODE_FILL},
            .ds={.dt=1,.dw=1,.df=NVN_DEPTH_FUNC_ALWAYS},.color={.alpha_func=NVN_ALPHA_FUNC_ALWAYS}};
        const VkViewport material_view={.y=896,.width=1600,.height=-896,.maxDepth=1};
        const p_draw_idx material_packet={.count=6,.itype=NVN_INDEX_TYPE_UNSIGNED_BYTE,.instances=350};
        ids=(VkTexImage){.format=VK_FORMAT_R8G8B8A8_UNORM,.width=1600,.height=896,.levels=1,.layers=1};
        bound=&ids;
        fs_mapping=vs_mapping=0x01020202;
        sampled_for_fixture=composite_sampled;
        rt03_frame.classes=&ids;
        rt05_material_draw(&ex,&material_pipe,material_view,&material_packet);
        assert(rt03_frame.material_ready==material.image);
        if (op==MATERIAL_CLEARED || op==OTHER_MATERIAL_CLEARED || op==MATERIAL_REBUILT) {
            VkTexImage cleared = material;
            if (op==OTHER_MATERIAL_CLEARED) cleared.image=(VkImage)(uintptr_t)11;
            ex.depth.img=&cleared;
            ex.depth.image=cleared.image;
            writes=0;
            clear_ds(&ex,&(p_clear_ds){.depth=0,.depth_mask=1});
            assert(writes==1);
            ex.depth.img=&material;
            ex.depth.image=material.image;
            if (op==MATERIAL_REBUILT) rt05_material_draw(&ex,&material_pipe,material_view,&material_packet);
        }
        if (op==INDIRECT) assert(bind_for_composite(&ex,NULL)==DRAW_READY);
        else op_draw_idx(&ex,&d);
        int changed_guide = op>=GUIDE_DEPTH_CHANGED && op<=GUIDE_FULL_NORMAL_CHANGED ? op-GUIDE_DEPTH_CHANGED : -1;
        int scene_write = op>=SCENE_COLOR_CHANGED && op<=SCENE_COLOR_STORAGE_REBOUND;
        int applied = op==NORMAL || op==SYNCED_MIRROR || op==OTHER_MATERIAL_CLEARED || op==MATERIAL_REBUILT ||
                      op==EMPTY_TILES || op==GUIDE_UNUSED_CHANNEL_SWIZZLE || scene_write || changed_guide>=0;
        assert(preparations==(op!=UNBACKED && op!=MISALIGNED_INDEX));
        assert(selected==applied);
        assert(emitted==(op!=UNBACKED && op!=MISALIGNED_INDEX && op!=INDIRECT));
        assert(begun==applied && ended==applied && rt03_frame.sampled==applied && !sunlight.sampled);
        assert(!!rt03_frame.material.img==applied);
        if (op==NORMAL || op==EMPTY_TILES) {
            filter_buffer=2;
            op_draw_idx(&ex,&d);
            assert(preparations==2 && emitted==2 && !selected);
            assert(begun==1 && ended==1 && rt03_frame.sampled==1);
            assert(rt03_frame.filter_lighting.buffer==(VkBuffer)(uintptr_t)1);
            assert(rt03_frame.filter_camera.buffer==(VkBuffer)(uintptr_t)1);
        }
        rt03_frame.c4[44 * 4]=1.f;
        const VkExecJob contact_job={.scene=ex.color[0],.depth={.image=linear.image},.sun={.image=raster.image},
                                     .pc={[4]=-1.f}};
        VkRt03Contact contact={0};
        assert(!!vk_rt03_contact(&ex,&contact_job,&contact)==applied);
        vk_rt06_ambient = 1;
        assert(!vk_rt03_contact(&ex,&contact_job,&contact));
        vk_rt06_ambient = 0;
        if (applied) {
            assert(contact.coverage.buffer==sunlight.contact_coverage.handle &&
                   contact.coverage.range==(1u + VK_RT05_COVERAGE_WIDTH * VK_RT05_COVERAGE_HEIGHT) * sizeof(uint32_t));
        }
        if (changed_guide>=0) {
            const VkTexImage *guide = &filter_guides[changed_guide];
            ex.pass_ncolor=2;
            ex.color[1]=(VkExecTarget){.img=guide,.image=guide->image,.layers=1};
            writes=0;
            clear_color(&ex,&(p_clear_color){.index=1,.mask=15});
            assert(writes==1 && !vk_rt03_contact(&ex,&contact_job,&contact));
        }
        if (op==SCENE_COLOR_CHANGED) {
            const VkTexImage scene={.image=ex.color[0].image};
            ex.color[0].img=&scene;
            writes=0;
            clear_color(&ex,&(p_clear_color){.mask=15,.rgba={1,1,1,1}});
            assert(writes==1 && !vk_rt03_contact(&ex,&contact_job,&contact));
        }
        if (op==SCENE_COLOR_DRAW) {
            VkPipeState later=current;
            later.vs=(GfxShader*)(uintptr_t)0x66db7195432acf62ull;
            later.fs=(GfxShader*)(uintptr_t)0x381ac14060e9617dull;
            VkViewport view={.maxDepth=1};
            test_c4[147*4+2]=.5f;
            test_c11[25*4]=13.f;
            rt05_draw_writes(&ex,&later,0,view,0);
            assert(vk_rt03_contact(&ex,&contact_job,&contact));
            test_c11[25*4]=0;
            assert(!rt05_disjoint_material(&ex,&later,view));
            assert(vk_rt05_replaces_rgb(&later,0,7));
            assert(!vk_rt05_replaces_rgb(&later,0,8));
            later.blend[0].dst_rgb=NVN_BLEND_FUNC_ONE;
            assert(!vk_rt05_replaces_rgb(&later,0,7));
            later.blend[0].dst_rgb=NVN_BLEND_FUNC_SRC_ALPHA;
            later.fs=(GfxShader*)(uintptr_t)RT05_NATIVE_CLASS_ZERO_FS;
            later.vs=(GfxShader*)(uintptr_t)0x51c37e90f6583b56ull;
            rt05_draw_writes(&ex,&later,0,view,1);
            assert(vk_rt03_contact(&ex,&contact_job,&contact));
        }
        if (op==SCENE_COLOR_DRAW || op==SCENE_COLOR_ADDITIVE) {
            VkPipeState write={.chmask={.mask=7},.color={.logic_op=NVN_LOGIC_OP_COPY}};
            if (op==SCENE_COLOR_ADDITIVE) {
                write.color.blend_en=1;
                write.blend[0]=(blend_st){.src_rgb=NVN_BLEND_FUNC_ONE,.dst_rgb=NVN_BLEND_FUNC_ONE,
                                         .eq_rgb=NVN_BLEND_EQUATION_ADD};
            }
            ex.in_pass=1;
            vk_dump_draw(&ex,&write,VK_NULL_HANDLE,&(VkPipeInfo){0},(VkViewport){0},NULL,0);
            assert(!!vk_rt03_contact(&ex,&contact_job,&contact)==(op==SCENE_COLOR_ADDITIVE));
        }
        if (op==SCENE_COLOR_STORAGE || op==SCENE_COLOR_STORAGE_REBOUND) {
            ids.image=ex.color[0].image;
            const GfxShaderRes res={.flags=4};
            bind_storage(&ex, &ids, &res, (VkImageView)(uintptr_t)42);
            if (op==SCENE_COLOR_STORAGE_REBOUND) ids.image=(VkImage)(uintptr_t)97;
            assert(!vk_rt03_contact(&ex,&contact_job,&contact));
        }
        sun_composite_results(VK_NULL_HANDLE);
        assert(sunlight.sampled==(applied && op!=EMPTY_TILES) && !sunlight.coverage_pending);
        if (op==NORMAL) {
            backed=0;
            filter_buffer=2;
            op_draw_idx(&ex,&d);
            assert(preparations==2 && emitted==2 && sunlight.sampled && begun==1 && ended==1);
            assert(rt03_frame.filter_lighting.buffer==(VkBuffer)(uintptr_t)1);
            assert(rt03_frame.filter_camera.buffer==(VkBuffer)(uintptr_t)1);
        }
    }
}
#pragma clang diagnostic pop
"""


def capture_pipeline_case():
    draw = (ROOT / 'runtime/vk_exec_draw.c').read_text(encoding='utf-8')
    start = draw.index('    if (vk_rt03_timing && capture_vs != raster_vs)')
    branch = draw[start:draw.index('    int rt07_point = 0;', start)]
    return r"""
static unsigned requests;
static VkPipeline completed;
static VkPipeline lookup_capture(const VkPipeState *variant, const VkPipeInfo **info, int request) {
    (void)variant;
    (void)info;
    if (request && !completed) ++requests;
    return completed;
}
#define vk_pipeline_graphics_capture lookup_capture
static int record_caster(void) {
    int vk_rt03_timing=1, vk_rt03_warm=0, capture=1, pg_hit=1;
    struct { struct { int st_pm; } B; } cache = {{1}}, *D = &cache;
    const GfxShader *raster_vs=(const GfxShader *)(uintptr_t)1, *vs=raster_vs;
    const GfxShader *capture_vs=(const GfxShader *)(uintptr_t)2;
    VkPipeState raster={0}, s={0};
    const VkPipeState *sp=&raster;
    const VkPipeInfo *capture_info=NULL;
    VkPipeline capture_pipe=VK_NULL_HANDLE;
""" + branch + r"""
    if (vs == raster_vs) {
        assert(sp == &raster && pg_hit && D->B.st_pm);
        return 0;
    }
    assert(sp == &s && vs == capture_vs && !pg_hit && !D->B.st_pm);
    return 1;
}
#undef vk_pipeline_graphics_capture
static void late_caster(void) {
    vk_rt05_shadows=0;
    assert(!record_caster() && requests == 0);
    vk_rt05_shadows=1;
    assert(!record_caster() && requests == 1);
    completed=(VkPipeline)(uintptr_t)1;
    assert(record_caster() && requests == 1);
}
"""


def main():
    source = (ROOT / 'runtime/vk_ray_probe.c').read_text(encoding='utf-8')
    harness = '''
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "input.h"
'''
    harness += class_clear_case()
    dump = (ROOT / 'runtime/vk_dump.c').read_text(encoding='utf-8')
    harness += '''
static uint64_t warm_frame = 1, dump_frame = UINT64_MAX;
static int64_t warm_world;
static unsigned warm_config, support_queries;
static int supported = 1;
int vk_rt03_timing = 1;

static uint64_t frame_now(void) { return warm_frame; }
int64_t frame_step_world_us(void) { return warm_world; }
unsigned cfg_version(void) { return warm_config; }
int vk_scene_capture_supported(void) {
    support_queries++;
    return supported;
}
'''
    harness += dump[dump.index('int vk_rt05_coverage_warm('):dump.index('int vk_rt05_scene_mask_pending(')]
    harness += '''
static void coverage_warm(void) {
    assert(!vk_rt05_coverage_warm() && support_queries == 0);
    warm_world = 1;
    for (unsigned i = 0; i < 1024; i++) assert(vk_rt05_coverage_warm());
    assert(support_queries == 1);
    warm_frame++;
    assert(vk_rt05_coverage_warm() && support_queries == 2);
    warm_config++;
    supported = 0;
    assert(!vk_rt05_coverage_warm() && support_queries == 3);
    assert(!vk_rt05_coverage_warm() && support_queries == 3);
    dump_frame = warm_frame;
    warm_frame++;
    assert(!vk_rt05_coverage_warm() && support_queries == 3);
}
'''
    harness += composite_case()
    harness += capture_pipeline_case()
    harness += definition(source, 'SunFrame')
    harness += definition(source, 'SunReprojection')
    harness += source[source.index('static SunReprojection sun_reprojection('):source.index('static void sun_reconstruct(')]
    harness += '''
int main(void) {
    vk_rt05_shadows = 0;
    vk_rt08_screen = 1;
    VkExec rt08_exec = {0};
    VkExecTarget rt08_scene = {.image = (VkImage)(uintptr_t)5, .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                               .width = 1600, .height = 896, .samples = 1, .layers = 1,
                               .view_type = VK_IMAGE_VIEW_TYPE_2D};
    assert(rt03_scene_view(&rt08_scene));
    assert(!rt08_class_zero(&rt08_exec));
    test_c4[147 * 4 + 2] = .5f;
    assert(rt08_class_zero(&rt08_exec));
    test_c11[25 * 4] = 1;
    assert(!rt08_class_zero(&rt08_exec));
    test_c4[147 * 4 + 2] = test_c11[25 * 4] = 0;
    rt08_scene.base_layer = 1;
    assert(!rt03_scene_view(&rt08_scene));
    const VkTexImage guide = {.image = (VkImage)(uintptr_t)51}, unrelated = {.image = (VkImage)(uintptr_t)52};
    rt08_light.guides[0] = guide.image;
    vk_dump_lighting_image_write(&rt08_exec, &unrelated, 0, 0);
    assert(!rt08_light.invalid);
    vk_dump_lighting_image_write(&rt08_exec, &guide, 0, 0);
    assert(rt08_light.invalid);
    vk_rt08_screen = 0;
    vk_rt05_shadows = 1;
    class_clear();
    coverage_warm();
    initial_sunlight();
    local_receiver_depth();
    pre_filter_depth_writes();
    post_filter_writes();
    pending_filter_writes();
    producer_packet();
    composite();
    late_caster();
    SunFrame old = {.camera_mode = INPUT_CAM_FREE_ROAM, .level = 1, .world_us = 8000000, .frame = 7};
    for (int i = 0; i < 3; ++i) old.camera.world_from_view[i][i] = 1;
    old.camera.sun[1] = 1;
    old.camera.projection[0] = 1.20628f;
    old.camera.projection[1] = 2.14451f;
    old.camera.projection[2] = .91284f;
    old.camera.projection[3] = 25000;
    SunFrame now = old;
    ++now.frame;
    now.world_us += 16667;
    now.eye[0] += 1.25f;
    now.camera.projection[1] = nextafterf(now.camera.projection[1], 3.f);
    now.camera.projection[2] = 1;
    SunReprojection motion = sun_reprojection(&old, &now, 1);
    assert(motion.previous_projection[2] == 1 && motion.previous_from_view[0][3] == 1.25f);
    assert(sun_reprojection(&old, &now, 0).previous_projection[2] == 0);
#define RESET(change) do { SunFrame t = now; change; assert(sun_reprojection(&old, &t, 1).previous_projection[2] == 0); } while (0)
    RESET(t.frame++);
    RESET(t.frame--);
    RESET(t.camera_mode = INPUT_CAM_SCOPE);
    RESET(t.camera_mode = INPUT_CAM_UNCLASSIFIED);
    RESET(t.level = 0);
    RESET(t.level++);
    RESET(t.config++);
    RESET(t.world_us = old.world_us - 1);
    RESET(t.world_us += 250000);
    for (int i = 0; i < 4; ++i) RESET(t.target[i] = (VkImage)(uintptr_t)1);
    RESET(t.camera.projection[0] *= .9f);
    RESET(t.eye[1] += 11);
    RESET(t.camera.world_from_view[0][0] = t.camera.world_from_view[1][1] = -1);
    RESET(t.camera.sun[1] = -1);
    return 0;
}
'''
    compiler = shutil.which('clang') or r'C:\msys64\ucrt64\bin\clang.exe'
    with tempfile.TemporaryDirectory(prefix='rt05-history-', dir=ROOT / 'build') as name:
        directory = Path(name)
        src, exe = directory / 'history.c', directory / 'history.exe'
        src.write_text(harness, encoding='utf-8')
        subprocess.run([compiler, '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-I', str(ROOT / 'runtime'),
                        '-I', str(Path(compiler).parent.parent / 'include/vma'), '-I', str(ROOT / 'toolchain/vma'),
                        str(src), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
    print('RT05 bound sunlight, guide and sampler mismatches, class view mapping, current green writes, indexed draw admission, lighting input writes, attachment clears, transfers, slot changes and history resets passed')


if __name__ == '__main__':
    main()
