"""Trace original finite two-light fixtures with the Vulkan ray-scene probe."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from rt02_scene import path_in_build, trace


def selected_points(directory):
    """Compile the production admission and lifecycle with original light and camera buffers."""
    dump = (ROOT / 'runtime/vk_dump.c').read_text(encoding='utf-8')
    executor = (ROOT / 'runtime/vk_exec.c').read_text(encoding='utf-8')
    draws = (ROOT / 'runtime/vk_exec_draw.c').read_text(encoding='utf-8')
    transfers = (ROOT / 'runtime/vk_exec_xfer.c').read_text(encoding='utf-8')
    textures = (ROOT / 'runtime/vk_texture.c').read_text(encoding='utf-8')

    def section(first, stop, source=dump):
        start = source.index(first)
        return source[start:source.index(stop, start)]

    harness = r"""
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vk_exec.h"
#include "tex.h"

int vk_rt03_warm;
static struct { uint64_t fence; float c4[45 * 4]; } rt03_frame;
static float camera[16][4], light[8][4];
typedef struct { VkTexImage pub; } Tex;
typedef struct {
    const Tex *ce;
    uint32_t cgen;
    int used, has_view, chas_view;
} TexSlot;
static Tex receiver_depth, alternate_depth;
static VkTexImage rgb_image, aux_image;
#define linear_depth receiver_depth.pub
static const TexSlot tslots[] = {
    [0] = {.ce=&receiver_depth,.used=1},
    [41] = {.ce=&receiver_depth,.used=1},
    [42] = {.ce=&alternate_depth,.used=1},
    [43] = {.ce=&receiver_depth,.used=1,.has_view=1,.chas_view=1},
    [44] = {.used=1},
    [45] = {.ce=&receiver_depth,.used=1,.chas_view=1},
};
static const uint64_t sinfo[46], submit_epoch = 1;
static const uint32_t agen[1], arev[1];
static const int ntslots = (int)(sizeof tslots / sizeof *tslots);
static VkTexImage depth_image = {.addr=4096,.bound=1};
static tex_t depth_texture = {.d={.target=NVN_TEXTURE_TARGET_2D,.format=NVN_FORMAT_DEPTH32F,.samples=1,.width=800,.height=448,.depth=1,.levels=1},
                              .mem=(uint8_t*)(uintptr_t)4096};
static tex_t light_texture = {.d={.target=NVN_TEXTURE_TARGET_2D_ARRAY,.format=NVN_FORMAT_R11G11B10F,.samples=1,.width=800,.height=448,.depth=2},
                              .mem=(uint8_t*)(uintptr_t)8192};
static tex_t aux_texture = {.d={.target=NVN_TEXTURE_TARGET_2D,.format=NVN_FORMAT_RGBA8,.samples=1,.width=800,.height=448,.depth=1,.levels=1},
                             .mem=(uint8_t*)(uintptr_t)12288};
static tex_t wrong_texture = {.d={.target=NVN_TEXTURE_TARGET_2D,.format=NVN_FORMAT_R16F,.samples=1,.width=800,.height=448,.depth=1},
                               .mem=(uint8_t*)(uintptr_t)16384};
static tex_t linear_texture = {.d={.target=NVN_TEXTURE_TARGET_2D,.format=NVN_FORMAT_R32F,.samples=1,.width=800,.height=448,.depth=1,.levels=1},
                                .mem=(uint8_t*)(uintptr_t)20480,.serial=5};
static tex_t small_texture = {.d={.target=NVN_TEXTURE_TARGET_2D,.format=NVN_FORMAT_RGBA8,.samples=1,.width=4,.height=4,.depth=1,.levels=1},
                               .mem=(uint8_t*)(uintptr_t)24576};
static tex_t unrelated_texture = {.d={.target=NVN_TEXTURE_TARGET_2D,.format=NVN_FORMAT_R32F,.samples=1,
                                     .width=800,.height=448,.depth=1,.levels=1},
                                  .mem=(uint8_t*)(uintptr_t)32768,.serial=17};
static tex_t unbacked_color = {.serial=30};
static tex_t unbacked_depth = {.serial=31};
static const p_set_rt light_targets = {
    .n=3,.color={&light_texture,&light_texture,&aux_texture},
    .cview={{.set_layers=1,.nlayers=1},{.set_layers=1,.min_layer=1,.nlayers=1}},
    .has_cview={1,1},.depth=&depth_texture
};
typedef struct {
    VkPipeState state;
    float camera[16][4], light[8][4];
    unsigned frame, rays, index_type, receiver;
    int elements;
    float viewport_x, viewport_near;
    p_scissor scissor;
    int small_target, bad_depth_view, bad_linear_view, clear_texture, unbound_pass, linear_view;
    int copy, copy_stride, copy_region, dispatch, misaligned_index_span, indirect_draw;
    int selected, ready, recorded, copied, clear, depth_clear, linear_clear, enabled, conditional, wrong_target;
} FixtureDraw;
static FixtureDraw fixture_draws[8];
static unsigned fixture_count, fixture_rays = 100;
static int fixture_clear, fixture_depth_clear, fixture_linear_clear, fixture_enabled = 1, fixture_conditional, fixture_wrong_target;
static unsigned fixture_index_type = NVN_INDEX_TYPE_UNSIGNED_SHORT, fixture_receiver = 41;
static int fixture_elements = 864;
static int fixture_small_target, fixture_bad_depth_view, fixture_bad_linear_view, fixture_clear_texture;
static int fixture_unbound_pass, fixture_mirrored_aux, fixture_contact_shadows, fixture_uncached_image, fixture_linear_view;
enum {
    NO_DRAW_ATTACHMENTS = 1, STANDALONE_DRAW_ATTACHMENT, RESOLVED_DEPTH_ATTACHMENT,
    UNBOUND_COLOR_ATTACHMENT, EMPTY_COLOR_ATTACHMENT, SPARSE_COLOR_ATTACHMENTS,
    UNBACKED_COLOR_ATTACHMENT, UNBACKED_DEPTH_ATTACHMENT, MIXED_COLOR_ATTACHMENTS, MIXED_DEPTH_ATTACHMENTS
};
enum { CLEAR_DEPTH = 1, CLEAR_MASKED_DEPTH, CLEAR_UNBOUND_DEPTH };
int vk_contact_strength(void) { return fixture_contact_shadows; }
static int fixture_direct_uniform_update, fixture_track_foreign;
static int fixture_pass_case;
enum {
    IMPORT_COPY = 1, POSSIBLE_MIRROR_COPY, REJECTED_IMPORT_COPY,
    COLD_OVERLAY_OVERLAP, COLD_OVERLAY_ADJACENT, CONDITIONAL_CLIPS, CONDITIONAL_VISIBLE,
    SHARED_CONDITION_CLIPS, SHARED_CONDITION_VISIBLE
};
int vk_mirror_on = 1;
int vk_exec_ub_tracks_foreign_writes(const VkExec *ex, int after_update) {
    return !ex->chunked && (fixture_track_foreign > 0 || (fixture_track_foreign < 0 && after_update));
}
static int fixture_feedback_layout = 1;
int vk_exec_barrier_may_merge(const VkExec *ex, int bits) {
    return ex->bmerge && (bits & 0x10) && !(bits & ~0x12) && fixture_feedback_layout;
}
int vk_exec_ub_overlay_blocked(const VkExec *ex, uint64_t addr, uint64_t size) {
    (void)ex;
    (void)addr;
    (void)size;
    return fixture_direct_uniform_update;
}
static int fixture_copy, fixture_copy_stride, fixture_copy_region, fixture_dispatch, fixture_short_texture_dst;
static int fixture_misaligned_index_span, fixture_indirect_draw, fixture_partial_buffer_write, fixture_disjoint_b2t;
static float fixture_viewport_x, fixture_viewport_near;
static p_scissor fixture_scissor = {0,0,800,448};
static unsigned rt04_step;
int vk_drawcut = 1;
enum {
    DISPATCH_EMPTY = 1, DISPATCH_UNBOUND, DISPATCH_UNBOUND_INDIRECT,
    DISPATCH_NO_CS, DISPATCH_NO_CS_INDIRECT, DISPATCH_WITH_CS, DISPATCH_INVALID_INDIRECT,
    DRAW_UNBOUND, DRAW_UNBOUND_INDEXED, DRAW_COMPUTE_ONLY, DRAW_COMPUTE_ONLY_INDEXED,
    REPORT_GPU_TIMESTAMP, REPORT_GPU_SAMPLES, REPORT_DISJOINT, REPORT_OVERLAP, SIGNAL_DISJOINT, SIGNAL_OVERLAP
};
static int fixture_pipeline_ready = 1, fixture_records_draw = 1;
static int fixture_shader_storage;
int vk_exec_shader_may_write_storage(const GfxShader *shader) { return shader && fixture_shader_storage; }
int vk_exec_color_view_format(const tex_t *tex, const view_t *view, int blocks, VkFormat *format) {
    if (tex != &linear_texture || view->format != NVN_FORMAT_RG16F || blocks) return 0;
    *format = VK_FORMAT_R16G16_SFLOAT;
    return 1;
}
int vk_exec_bind(VkExec *ex, uint32_t op, const void *payload) {
    const p_bind_state *binding = payload;
    if (op == OP_BIND_TEX) {
        const p_bind_handles *handles = payload;
        assert(handles->stage == NVN_SHADER_STAGE_FRAGMENT && handles->first == 0 && handles->n == 1);
        ex->tex[NVN_SHADER_STAGE_FRAGMENT][0] = handles->h[0];
        return 0;
    }
    assert(op == OP_BIND_STATE && (binding->kind == 2 || binding->kind == 4 || binding->kind == 5));
    if (binding->kind == 2) memcpy(&ex->pipe.chmask, binding->bytes, sizeof ex->pipe.chmask);
    else if (binding->kind == 4) memcpy(&ex->pipe.poly, binding->bytes, sizeof ex->pipe.poly);
    else memcpy(&ex->pipe.ds, binding->bytes, sizeof ex->pipe.ds);
    return 0;
}

static void fixture_log(const char *format, ...) { (void)format; }
#define rt_log fixture_log
static const uint8_t *uniform_data(int stage, int slot, uint64_t size) {
    assert(stage == GFX_STAGE_FS);
    if (slot == 3 && size == sizeof camera) return (const uint8_t *)camera;
    if (slot == 4 && size == sizeof light) return (const uint8_t *)light;
    return NULL;
}
static const uint8_t *snapshot_binding(const VkExec *ex, const p_bind_buf *binding, uint64_t size) {
    (void)ex;
    if (binding->size != size) return NULL;
    if (size == sizeof camera && binding->addr >= 65536) {
        uint64_t offset = binding->addr - 65536;
        uint64_t index = offset / sizeof camera;
        if (index < fixture_count && offset % sizeof camera == 0)
            return (const uint8_t *)fixture_draws[index].camera;
    }
    if (size == sizeof light && binding->addr && binding->addr % sizeof light == 0) {
        uint64_t index = binding->addr / sizeof light - 1;
        if (index < fixture_count) return (const uint8_t *)fixture_draws[index].light;
    }
    return NULL;
}

#define vk_exec_snapshot_uniform(ex, stage, slot, size) uniform_data(stage, slot, size)
#define vk_exec_snapshot_binding snapshot_binding
static int fixture_resolve(uint64_t addr, uint64_t size, VkMemSpan *span) {
    if (fixture_partial_buffer_write && addr == 376) {
        *span = (VkMemSpan){.buffer=(VkBuffer)(uintptr_t)1,.offset=376,.avail=4};
        return size <= span->avail;
    }
    if (fixture_partial_buffer_write && addr == 380) return 0;
    if (addr == 901000 || addr == 901004) {
        uintptr_t id = addr == 901000 ? 7 : 8;
        *span = (VkMemSpan){.buffer=(VkBuffer)id,.pool=(void *)id,.avail=4};
        return size <= span->avail;
    }
    if (addr == 900001 || addr == 900104) return 0;
    if (addr == 900100 || addr == 900200) {
        *span = (VkMemSpan){.buffer=(VkBuffer)(uintptr_t)2,.avail=4};
        return size <= span->avail;
    }
    if (addr == 900204) {
        *span = (VkMemSpan){.buffer=(VkBuffer)(uintptr_t)1,.offset=256,.avail=4};
        return size <= span->avail;
    }
    if (fixture_short_texture_dst && addr >= 380 && addr < 384) {
        *span = (VkMemSpan){.buffer=(VkBuffer)(uintptr_t)2,.offset=addr-380,.avail=384-addr};
        return size <= span->avail;
    }
    uint64_t offset = addr;
    if (addr >= 262144 && !(addr % 4096)) {
        uint64_t packet = (addr - 262144) / 4096;
        if (packet < fixture_count) offset += fixture_draws[packet].misaligned_index_span;
    }
    uint64_t uniform_end = (fixture_count + 1) * sizeof light;
    uint64_t avail = addr < uniform_end && size <= uniform_end - addr ? uniform_end - addr : size;
    *span = (VkMemSpan){.buffer=(VkBuffer)(uintptr_t)1,.offset=offset,.avail=avail};
    return 1;
}
#define vk_mem_resolve fixture_resolve
#define warn_once(...) ((void)0)
int tex_vk_format(int format, TexVkFormat *out) {
    VkFormat vk = format == NVN_FORMAT_DEPTH32F ? VK_FORMAT_D32_SFLOAT :
                  format == NVN_FORMAT_RGBA8 ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R32_SFLOAT;
    *out = (TexVkFormat){.vk=vk,.ideal=vk};
    return format == NVN_FORMAT_DEPTH32F || format == NVN_FORMAT_R32F || format == NVN_FORMAT_RGBA8;
}

int vk_texture_peek(const tex_t *tex, VkTexImage *image) {
    if (tex != &depth_texture && tex != &linear_texture && tex != &unrelated_texture &&
        tex != &aux_texture && tex != &small_texture) return 0;
    if ((tex == &unrelated_texture && fixture_uncached_image == 1) ||
        (tex == &linear_texture && fixture_uncached_image == 2)) return 0;
    *image = (VkTexImage){.type=VK_IMAGE_TYPE_2D,.width=tex->d.width,.height=tex->d.height,.depth=1,
                          .levels=tex->d.levels,.layers=tex->d.depth,.samples=1,
                          .image=tex == &depth_texture ? depth_image.image :
                                 tex == &linear_texture ? linear_depth.image :
                                 tex == &small_texture ? (VkImage)(uintptr_t)11 :
                                 tex == &unrelated_texture && fixture_disjoint_b2t ? (VkImage)(uintptr_t)12 : VK_NULL_HANDLE,
                          .usage=tex == &depth_texture ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT :
                                                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                          .mirrored=tex == &small_texture && fixture_mirrored_aux,
                          .format=tex == &depth_texture ? VK_FORMAT_D32_SFLOAT :
                                  tex->d.format == NVN_FORMAT_RGBA8 ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R32_SFLOAT,
                          .aspect=tex == &depth_texture ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT};
    return 1;
}
int nvn_fmt_bpb(int format, int *bw, int *bh) {
    assert(format == NVN_FORMAT_DEPTH32F || format == NVN_FORMAT_R32F);
    *bw = *bh = 1;
    return 4;
}
void vk_texture_lock(void) {}
void vk_texture_unlock(void) {}
uint64_t vk_texture_slot_token(int id) { return (unsigned)id; }
#define vk_rt07_scene_built() 1
#define shader_hash(shader) ((uint64_t)(uintptr_t)(shader))
uint32_t vk_pipeline_target_wmask(const VkPipeState *state, int target) {
    if (state->color_fmt[0] == NVN_FORMAT_R32F || state->color_fmt[0] == NVN_FORMAT_RG16F)
        return state->chmask.mask >> (4 * target) & 15;
    return 7;
}
static unsigned rt07_proxy_rays(VkExec *ex, const VkPipeState *state, const p_draw_idx *packet) {
    (void)ex;
    (void)state;
    assert(packet->ibuf >= 262144 && (packet->ibuf - 262144) % 4096 == 0);
    unsigned index = (unsigned)((packet->ibuf - 262144) / 4096);
    assert(index < fixture_count);
    if (fixture_draws[index].rays == 777) return ex->rt07_op ? 100 : 0;
    return fixture_draws[index].rays;
}
#define gfx_shader_spirv(shader, words) (*(words)=1, (const uint32_t[]){0})
#define vk_rt07_light_spirv(source, words, binding, result) do_patch(source, words, binding, result)
#define gfx_shader_storage_variant(shader, patch, words, binding, slot, writes) (shader)

static uint32_t *do_patch(const uint32_t *source, size_t words, unsigned binding, size_t *result) {
    assert(source && words == 1 && binding == 14);
    *result = words;
    return malloc(sizeof(uint32_t));
}
"""
    harness += section('static uint32_t level_extent(', '\n}', executor) + '\n}\n'
    harness += section('static void resolve_target_image(', '// scan: the state scan', executor)
    harness += section('int vk_exec_peek_render_target(', '/* The size of a pass', executor)
    harness += section('void vk_exec_noatt_dims(', '// Resolves ex->rt', executor)
    harness += section('VkRect2D vk_exec_scissor(', '// ---- clears', executor)
    harness += section('int vk_exec_resolve_draw_indices(', 'static int rt05_index_packet(', draws)
    harness += section('int vk_exec_resolve_indirect(', '// DrawElementsIndirect:', draws)
    harness += section('static uint32_t max1(', '\n', transfers) + '\n'
    copy_geometry = transfers.index('static int copy_format_supported(')
    copy_type = transfers.rindex('typedef struct {', 0, copy_geometry)
    harness += transfers[copy_type:transfers.index('// Resolves tex, its view', copy_geometry)]
    harness += '#undef VK_MEM_PICK\n#define VK_MEM_PICK(span) ((void)(span))\n'
    harness += section('static VkImageSubresourceLayers sub_layers(', 'static void copy_buffer_image(', transfers)
    harness += section('static int copy_samples_compatible(', 'static void copy_t2t(', transfers)
    harness += section('static uint64_t copy_b2b_chunk(', 'static void copy_b2b(', transfers)
    harness += section('static int clear_buf_span(', 'static void clear_buf(', transfers)
    harness += section('static int int_format(', 'static void clear_tex(', transfers)
    harness += section('uint64_t vk_exec_image_copy_buffer_size(', 'int vk_exec_xfer_scan(', transfers)
    harness += section('const VkTexImage *vk_texture_cached_slot_locked(', 'const VkTexImage *vk_texture_by_id_locked(', textures)
    harness += section('static int rt05_sunlight_target(', 'static int rt07_proxy_buffer(')
    harness += section('static int rt07_point_parameters(', 'static int rt07_depth_quad(')
    # Use the RT07 proof retirement branch without linking the unrelated sun filter.
    harness += '#define vk_dump_geometry_active() 1\nint vk_rt07_local = 1, vk_rt08_reflections;\n'
    harness += 'static void rt08_image_write(VkImage image) { (void)image; }\n'
    harness += section('void vk_dump_lighting_image_write(', '    rt05_filter_write(ex, image->image, 1, 1);') + '}\n'
    harness += r"""
static void draw_point(VkExec *ex, const VkPipeState *state, unsigned frame, float x, float y, int selected) {
    (void)ex;
    assert(fixture_count < sizeof fixture_draws / sizeof *fixture_draws);
    FixtureDraw *draw = &fixture_draws[fixture_count++];
    draw->state = *state;
    draw->frame = frame;
    draw->selected = selected;
    draw->rays = fixture_rays;
    draw->ready = fixture_pipeline_ready;
    draw->recorded = fixture_records_draw;
    draw->copied = rt07_points.depth_copied;
    draw->clear = fixture_clear;
    draw->misaligned_index_span = fixture_misaligned_index_span;
    draw->indirect_draw = fixture_indirect_draw;
    fixture_misaligned_index_span = fixture_indirect_draw = 0;
    draw->depth_clear = fixture_depth_clear;
    draw->linear_clear = fixture_linear_clear;
    fixture_linear_clear = 0;
    fixture_depth_clear = 0;
    draw->enabled = fixture_enabled;
    draw->conditional = fixture_conditional;
    draw->index_type = fixture_index_type;
    draw->receiver = fixture_receiver;
    draw->elements = fixture_elements;
    draw->small_target = fixture_small_target;
    draw->unbound_pass = fixture_unbound_pass;
    draw->linear_view = fixture_linear_view;
    fixture_linear_view = 0;
    draw->bad_depth_view = fixture_bad_depth_view;
    draw->bad_linear_view = fixture_bad_linear_view;
    draw->clear_texture = fixture_clear_texture;
    draw->copy = fixture_copy;
    draw->copy_stride = fixture_copy_stride;
    draw->copy_region = fixture_copy_region;
    draw->dispatch = fixture_dispatch;
    fixture_clear_texture = fixture_copy = fixture_copy_stride = fixture_copy_region = fixture_dispatch = 0;
    draw->viewport_x = fixture_viewport_x;
    draw->viewport_near = fixture_viewport_near;
    draw->scissor = fixture_scissor;
    draw->wrong_target = fixture_wrong_target;
    fixture_clear = 0;
    memcpy(draw->camera, camera, sizeof camera);
    memcpy(draw->light, light, sizeof light);
    draw->light[4][0] = draw->light[5][0] = x;
    draw->light[4][1] = draw->light[5][1] = y;
    draw->light[4][2] = draw->light[5][2] = -4;
}

static void finish_fixture_frame(VkExec *ex) {
    struct {
        op_hdr clear;
        p_clear_buf buffer;
        op_hdr enable;
        p_flag enabled;
        uint32_t enable_padding;
        op_hdr condition;
        p_render_cond predicate;
        op_hdr depth;
        p_bind_state compare;
        uint32_t depth_padding;
        op_hdr polygon;
        p_bind_state polygon_state;
        uint32_t polygon_padding;
        op_hdr channel;
        p_bind_state channel_state;
        uint32_t channel_padding;
        op_hdr raster;
        p_flag discard;
        uint32_t raster_padding;
        op_hdr target;
        p_set_rt attachments;
        op_hdr viewport;
        p_viewports view;
        op_hdr depth_range;
        p_depth_range range;
        op_hdr scissor;
        p_scissor clip;
        op_hdr clear_device;
        p_clear_ds clear_value;
        op_hdr clear_linear;
        p_clear_color linear_value;
        op_hdr clear_texture;
        p_clear_tex texture_clear;
        op_hdr stride;
        p_copy_stride copy_pitch;
        op_hdr copy_buffer;
        p_copy_b2t buffer_copy;
        op_hdr copy_image;
        p_copy_t2t image_copy;
        op_hdr bind_before_dispatch;
        p_bind_program before_dispatch;
        op_hdr dispatch;
        union {
            p_dispatch direct;
            p_dispatch_ind indirect;
            p_draw array_draw;
            p_draw_idx indexed_draw;
            p_report_counter report;
            p_signal_event signal;
        } interleaved;
        op_hdr bind_after_dispatch;
        p_bind_program after_dispatch;
        op_hdr texture;
        p_bind_handles sampled;
        struct {
            op_hdr bind;
            p_bind_buf location;
        } uniforms[4];
        op_hdr draw;
        p_draw_idx point;
        op_hdr end;
    } lists[8];
    struct {
        op_hdr call;
        p_jump target;
        op_hdr end;
    } callers[8];
    uint64_t handles[8];
    float saved_camera[16][4], saved_light[8][4];
    memcpy(saved_camera, camera, sizeof camera);
    memcpy(saved_light, light, sizeof light);
    uint64_t draw_number = 0;

    for (unsigned i=0; i<fixture_count; i++) {
        uint64_t address = (i+1) * sizeof light;
        int dispatch = fixture_draws[i].dispatch;
        int bind_compute = dispatch == DISPATCH_WITH_CS || dispatch == DISPATCH_INVALID_INDIRECT ||
                           dispatch == DRAW_COMPUTE_ONLY || dispatch == DRAW_COMPUTE_ONLY_INDEXED;
        int rebind = bind_compute || dispatch == DISPATCH_UNBOUND || dispatch == DISPATCH_UNBOUND_INDIRECT ||
                     dispatch == DRAW_UNBOUND || dispatch == DRAW_UNBOUND_INDEXED;
        static prog_t fixture_compute;
        lists[i] = (typeof(lists[0])){
            {OP_CLEAR_BUF, sizeof(op_hdr) + sizeof(p_clear_buf)},
            {.addr=fixture_draws[i].clear == 3 || fixture_draws[i].clear == 6 ? address + sizeof light :
                   fixture_draws[i].clear == 4 || fixture_draws[i].clear == 5 ? address + sizeof light - 8 :
                   fixture_draws[i].clear == 2 ? address : 1000000,
             .size=fixture_draws[i].clear == 4 || fixture_draws[i].clear == 5 ? 12 : fixture_draws[i].clear == 3 ? 2 : 4},
            {OP_RENDER_ENABLE, sizeof(op_hdr) + 8}, {fixture_draws[i].enabled}, 0,
            {fixture_draws[i].conditional ? OP_RENDER_COND : OP_BEGIN, sizeof(op_hdr) + sizeof(p_render_cond)}, {0},
            {OP_BIND_STATE, sizeof(op_hdr) + 32}, {.kind=5}, 0,
            {OP_BIND_STATE, sizeof(op_hdr) + 32}, {.kind=4}, 0,
            {OP_BIND_STATE, sizeof(op_hdr) + 32}, {.kind=2}, 0,
            {OP_RASTER_DISCARD, sizeof(op_hdr) + 8}, {fixture_draws[i].state.raster_discard}, 0,
            {OP_SET_RT, sizeof(op_hdr) + sizeof(p_set_rt)}, light_targets,
            {OP_VIEWPORTS, sizeof(op_hdr) + sizeof(p_viewports)}, {0,1,{{fixture_draws[i].viewport_x,0,800,448,0,1}}},
            {OP_DEPTH_RANGE, sizeof(op_hdr) + sizeof(p_depth_range)}, {fixture_draws[i].viewport_near,1},
            {OP_SCISSOR, sizeof(op_hdr) + sizeof(p_scissor)}, fixture_draws[i].scissor,
            {fixture_draws[i].depth_clear ? OP_CLEAR_DS : OP_BEGIN, sizeof(op_hdr) + sizeof(p_clear_ds)},
            {.depth_mask=fixture_draws[i].depth_clear != CLEAR_MASKED_DEPTH},
            {fixture_draws[i].linear_clear ? OP_CLEAR_COLOR : OP_BEGIN, sizeof(op_hdr) + sizeof(p_clear_color)},
            {.index=fixture_draws[i].linear_view ? 0 : 2,.mask=15},
            {fixture_draws[i].clear_texture ? OP_CLEAR_TEX : OP_BEGIN, sizeof(op_hdr) + sizeof(p_clear_tex)},
            {.tex=fixture_draws[i].clear_texture >= 9 ? &aux_texture :
                   fixture_draws[i].clear_texture % 2 ? &depth_texture : &linear_texture,
             .view={.set_levels=1,.base_level=fixture_draws[i].clear_texture == 5,
                    .set_layers=fixture_draws[i].clear_texture == 8,.min_layer=fixture_draws[i].clear_texture == 8,.nlayers=1},
             .has_view=fixture_draws[i].clear_texture == 5 || fixture_draws[i].clear_texture == 8,
             .r={0,0,0,(fixture_draws[i].clear_texture >= 5 && fixture_draws[i].clear_texture <= 7) ||
                         fixture_draws[i].clear_texture == 9 ? 400 : 800,
                 fixture_draws[i].clear_texture == 5 ? 224 : 448,1},
             .mask=fixture_draws[i].clear_texture == 3 || fixture_draws[i].clear_texture == 4 ? 7 : 15},
            {OP_COPY_STRIDE, sizeof(op_hdr) + sizeof(p_copy_stride)}, {fixture_draws[i].copy_stride},
            {fixture_draws[i].copy == OP_COPY_B2T || fixture_draws[i].copy == OP_COPY_T2B ? fixture_draws[i].copy : OP_BEGIN,
             sizeof(op_hdr) + sizeof(p_copy_b2t)},
            {.src=fixture_draws[i].copy_region == 7 ? 900001 : fixture_draws[i].copy_region == 9 ? 900100 :
                   fixture_draws[i].copy_region >= 8 ? 900000 : fixture_draws[i].copy_stride ? 380 : 1000000,
             .tex=fixture_draws[i].copy_region >= 7 ? &unrelated_texture :
                  fixture_draws[i].copy_region == 2 ? &linear_texture : &depth_texture,
             .view={.set_layers=1,.min_layer=1,.nlayers=fixture_draws[i].copy_region >= 9 ? 2 : 1},
             .has_view=fixture_draws[i].copy_region == 2 || fixture_draws[i].copy_region >= 9,
             .r={fixture_draws[i].copy_region == 1 ? 800 : 0,fixture_draws[i].copy_region == 4 ? 448 : 0,
                 0,1,fixture_draws[i].copy_stride >= 4 ? 2 : 1,fixture_draws[i].copy_region >= 9 ? 2 : 1}},
            {fixture_draws[i].copy == OP_COPY_T2T ? OP_COPY_T2T : OP_BEGIN, sizeof(op_hdr) + sizeof(p_copy_t2t)},
            {.src=fixture_draws[i].copy_region == 5 ? NULL : fixture_draws[i].copy_region == 6 ? &linear_texture : &depth_texture,
             .dst=&depth_texture,.sr={fixture_draws[i].copy_region == 3 ? 800 : 1,0,0,1,1,1},
             .dr={fixture_draws[i].copy_region == 1 ? 800 : 0,0,0,1,1,1}},
            {rebind ? OP_BIND_PROGRAM : OP_BEGIN, sizeof(op_hdr) + sizeof(p_bind_program)},
            {.prog = bind_compute ? &fixture_compute : NULL,
             .st = {{0},{0},{.ctl = bind_compute ? (const uint8_t *)camera : NULL}}},
            {dispatch ? OP_DISPATCH : OP_BEGIN, sizeof(op_hdr) + sizeof lists[i].interleaved},
            {.direct={dispatch != DISPATCH_EMPTY,15,1,0}},
            {rebind ? OP_BIND_PROGRAM : OP_BEGIN, sizeof(op_hdr) + sizeof(p_bind_program)},
            {.prog = ex->prog,.stages = ex->prog_stages,.serial = ex->prog_serial,
             .st = {ex->prog_st[0],ex->prog_st[1],ex->prog_st[2]}},
            {OP_BIND_TEX, sizeof(op_hdr) + sizeof(p_bind_handles)},
            {.stage=NVN_SHADER_STAGE_FRAGMENT,.n=1,.h={fixture_draws[i].receiver}},
            {
                {{OP_BIND_UBO, sizeof(op_hdr) + sizeof(p_bind_buf)}, {NVN_SHADER_STAGE_VERTEX, 0, 65536+i*sizeof camera, sizeof camera}},
                {{OP_BIND_UBO, sizeof(op_hdr) + sizeof(p_bind_buf)}, {NVN_SHADER_STAGE_FRAGMENT, 0, 65536+i*sizeof camera, sizeof camera}},
                {{OP_BIND_UBO, sizeof(op_hdr) + sizeof(p_bind_buf)}, {NVN_SHADER_STAGE_VERTEX, 1, address, sizeof light}},
                {{OP_BIND_UBO, sizeof(op_hdr) + sizeof(p_bind_buf)}, {NVN_SHADER_STAGE_FRAGMENT, 1, address, sizeof light}},
            },
            {OP_DRAW_IDX, sizeof(op_hdr) + sizeof(p_draw_idx)},
            {.prim=NVN_DRAW_PRIMITIVE_TRIANGLES,.itype=fixture_draws[i].index_type,.count=fixture_draws[i].elements,.instances=1,.ibuf=262144+i*4096},
            {OP_END, sizeof(op_hdr)}
        };
        if (fixture_draws[i].copy == OP_COPY_B2B) {
            lists[i].copy_image.op = OP_COPY_B2B;
            const p_copy_b2b copies[] = {
                {.src=address,.dst=address,.size=4},
                {.src=address-4,.dst=address,.size=8},
                {.src=900000,.dst=1000000,.size=4},
                {.src=900000,.dst=address,.size=4},
                {.src=900001,.dst=address,.size=4},
                {.src=900100,.dst=address,.size=8},
                {.src=900100,.dst=address-4,.size=8},
                {.src=900200,.dst=address-4,.size=8},
            };
            memcpy(&lists[i].image_copy, &copies[fixture_draws[i].copy_region], sizeof copies[0]);
        }
        if (fixture_draws[i].clear == 5 || fixture_draws[i].clear == 6) {
            lists[i].clear.op = OP_UPDATE_UB;
            const p_update_ub update = {.dst=lists[i].buffer.addr,.size=lists[i].buffer.size};
            memcpy(&lists[i].buffer, &update, sizeof update);
        }
        if (fixture_draws[i].copy_region >= 7) {
            const p_copy_b2t *copy = &lists[i].buffer_copy;
            VkTexImage image;
            Sub sub;
            int uncached = fixture_uncached_image;
            fixture_uncached_image = 0;
            assert(sub_peek(copy->tex, &copy->view, copy->has_view, &copy->r, &sub, &image) == 1);
            fixture_uncached_image = uncached;
            sub.bpb = nvn_fmt_bpb(copy->tex->d.format, &sub.bw, &sub.bh);
            VkMemSpan span;
            uint64_t bytes;
            assert(buffer_side(ex, &sub, copy->src, &bytes, NULL, &span) == !(fixture_draws[i].copy_region & 1));
            assert(bytes == (fixture_draws[i].copy_region >= 9 ? 8 : 4));
            uint64_t admitted_bytes;
            int admission = vk_exec_peek_buffer_image_copy(ex, copy, &admitted_bytes, &span);
            int backed = !(fixture_draws[i].copy_region & 1);
            assert(admission == (uncached && backed ? -1 : backed));
            if (admission > 0) assert(admitted_bytes == bytes);
        }
        if (fixture_draws[i].clear_texture >= 9)
            assert(vk_exec_texture_clear_may_record(&lists[i].texture_clear) == (fixture_draws[i].clear_texture == 10));
        memcpy(lists[i].compare.bytes, &fixture_draws[i].state.ds, sizeof fixture_draws[i].state.ds);
        memcpy(lists[i].polygon_state.bytes, &fixture_draws[i].state.poly, sizeof fixture_draws[i].state.poly);
        memcpy(lists[i].channel_state.bytes, &fixture_draws[i].state.chmask, sizeof fixture_draws[i].state.chmask);
        if (fixture_draws[i].linear_view)
            lists[i].attachments = (p_set_rt){.n=1,.color={&linear_texture},
                .has_cview={1},.cview={{.set_format=1,.format=fixture_draws[i].linear_view}},.depth=&depth_texture};
        if (fixture_draws[i].wrong_target) lists[i].attachments.color[2] = &wrong_texture;
        if (fixture_draws[i].linear_clear && !fixture_draws[i].linear_view)
            lists[i].attachments.color[2] = &linear_texture;
        if (fixture_draws[i].small_target) lists[i].attachments.color[2] = &small_texture;
        if (fixture_draws[i].unbound_pass == NO_DRAW_ATTACHMENTS) lists[i].attachments = (p_set_rt){0};
        if (fixture_draws[i].unbound_pass == STANDALONE_DRAW_ATTACHMENT)
            lists[i].attachments = (p_set_rt){.n=1,.color={&small_texture}};
        if (fixture_draws[i].unbound_pass == RESOLVED_DEPTH_ATTACHMENT)
            lists[i].attachments = (p_set_rt){.depth=&depth_texture};
        if (fixture_draws[i].unbound_pass == UNBOUND_COLOR_ATTACHMENT)
            lists[i].attachments = (p_set_rt){.n=1,.depth=&depth_texture};
        if (fixture_draws[i].unbound_pass == EMPTY_COLOR_ATTACHMENT)
            lists[i].attachments = (p_set_rt){.n=1};
        if (fixture_draws[i].unbound_pass == SPARSE_COLOR_ATTACHMENTS) {
            lists[i].attachments = (p_set_rt){.n=8,.depth=&depth_texture};
            lists[i].linear_value.index = 7;
        }
        if (fixture_draws[i].depth_clear == CLEAR_UNBOUND_DEPTH)
            lists[i].attachments.depth = NULL;
        if (fixture_draws[i].unbound_pass == UNBACKED_COLOR_ATTACHMENT)
            lists[i].attachments = (p_set_rt){.n=1,.color={&unbacked_color},.depth=&depth_texture};
        if (fixture_draws[i].unbound_pass == UNBACKED_DEPTH_ATTACHMENT)
            lists[i].attachments.depth = &unbacked_depth;
        if (fixture_draws[i].unbound_pass == MIXED_COLOR_ATTACHMENTS) {
            lists[i].attachments = (p_set_rt){.n=2,.color={&small_texture,&linear_texture}};
            lists[i].linear_value.index = 1;
        }
        if (fixture_draws[i].unbound_pass == MIXED_DEPTH_ATTACHMENTS)
            lists[i].attachments = (p_set_rt){.n=1,.color={&small_texture},.depth=&depth_texture};
        if (fixture_draws[i].bad_depth_view) {
            lists[i].attachments.has_dview = 1;
            lists[i].attachments.dview = (view_t){.set_levels=1,.base_level=1};
        }
        if (fixture_draws[i].bad_linear_view) {
            lists[i].attachments.has_cview[2] = 1;
            lists[i].attachments.cview[2] = (view_t){.set_levels=1,.base_level=1};
        }
        if (fixture_draws[i].linear_clear == 2) {
            lists[i].attachments.has_cview[2] = 1;
            lists[i].attachments.cview[2] = (view_t){.set_layers=1,.min_layer=1,.nlayers=1};
        }
        if (fixture_pass_case && i && i + 1 < fixture_count) {
            static prog_t unrelated;
            lists[i].attachments = (p_set_rt){0};
            lists[i].bind_before_dispatch.op = lists[i].bind_after_dispatch.op = OP_BIND_PROGRAM;
            int opens_pass = i == 1 || (fixture_pass_case >= SHARED_CONDITION_CLIPS && i < 4);
            lists[i].before_dispatch = opens_pass ? (p_bind_program){0} :
                (p_bind_program){.prog=&unrelated,.st={{.ctl=(const uint8_t *)camera}}};
            lists[i].dispatch.op = OP_DRAW;
            lists[i].interleaved.array_draw = (p_draw){.prim=NVN_DRAW_PRIMITIVE_TRIANGLES,.count=3,.instances=1};
            if (i > 1) lists[i].view.v[0][2] = lists[i].view.v[0][3] = 4;
            if (i == 2 && fixture_pass_case <= REJECTED_IMPORT_COPY) {
                const p_copy_b2b copy = {.src=fixture_pass_case == REJECTED_IMPORT_COPY ? 900001 : 901000,
                                         .dst=901004,.size=4};
                lists[i].copy_buffer.op = OP_COPY_B2B;
                memcpy(&lists[i].buffer_copy, &copy, sizeof copy);
            }
            if (fixture_pass_case == COLD_OVERLAY_OVERLAP || fixture_pass_case == COLD_OVERLAY_ADJACENT) {
                const p_update_ub update = {.dst=i == 1 ? 900204 : 900200,.size=4};
                if (i == 1) {
                    lists[i].clear.op = OP_UPDATE_UB;
                    memcpy(&lists[i].buffer, &update, sizeof update);
                    lists[i].copy_buffer.op = OP_COPY_T2B;
                    lists[i].buffer_copy = (p_copy_b2t){.tex=&unrelated_texture,
                        .src=fixture_pass_case == COLD_OVERLAY_OVERLAP ? 900200 : 900204,.r={0,0,0,1,1,1}};
                } else {
                    lists[i].copy_buffer.op = OP_UPDATE_UB;
                    memcpy(&lists[i].buffer_copy, &update, sizeof update);
                }
            }
            if (i == 2 && fixture_pass_case >= CONDITIONAL_CLIPS) {
                static const uint64_t counters[4] = {3,0,7,0};
                if (fixture_pass_case >= SHARED_CONDITION_CLIPS) {
                    lists[i].view.v[0][2] = 800;
                    lists[i].view.v[0][3] = 480;
                } else {
                    lists[i].view.v[0][3] = 500;
                }
                lists[i].condition.op = OP_RENDER_COND;
                lists[i].predicate = (p_render_cond){.mode=NVN_CONDITIONAL_RENDER_MODE_RENDER_IF_EQUAL,
                    .addr=(uint64_t)(uintptr_t)counters};
            }
            if (i == 3 && fixture_pass_case >= SHARED_CONDITION_CLIPS) {
                lists[i].enable.op = OP_BEGIN;
                lists[i].view.v[0][2] = fixture_pass_case == SHARED_CONDITION_CLIPS ? 16 : 32;
                lists[i].view.v[0][3] = 512;
            }
        }
        if (fixture_draws[i].indirect_draw) {
            p_draw_idx_ind indirect = {NVN_DRAW_PRIMITIVE_TRIANGLES, fixture_draws[i].index_type,
                                       lists[i].point.ibuf, 1000000};
            lists[i].draw.op = OP_DRAW_IDX_IND;
            memcpy(&lists[i].point, &indirect, sizeof indirect);
        }
        switch (dispatch) {
        case DISPATCH_UNBOUND_INDIRECT: case DISPATCH_NO_CS_INDIRECT: case DISPATCH_INVALID_INDIRECT:
            lists[i].dispatch.op = OP_DISPATCH_IND;
            lists[i].interleaved.indirect = (p_dispatch_ind){.ind=dispatch == DISPATCH_INVALID_INDIRECT ? 1000001 : 1000000};
            break;
        case DRAW_UNBOUND: case DRAW_COMPUTE_ONLY:
            lists[i].dispatch.op = OP_DRAW;
            lists[i].interleaved.array_draw = (p_draw){.prim=NVN_DRAW_PRIMITIVE_TRIANGLES,.count=3,.instances=1};
            break;
        case DRAW_UNBOUND_INDEXED: case DRAW_COMPUTE_ONLY_INDEXED:
            lists[i].dispatch.op = OP_DRAW_IDX;
            lists[i].interleaved.indexed_draw = (p_draw_idx){.prim=NVN_DRAW_PRIMITIVE_TRIANGLES,
                .itype=NVN_INDEX_TYPE_UNSIGNED_SHORT,.count=864,.instances=1,.ibuf=262144};
            break;
        case REPORT_GPU_TIMESTAMP: case REPORT_GPU_SAMPLES: case REPORT_DISJOINT: case REPORT_OVERLAP:
            lists[i].dispatch.op = OP_REPORT_COUNTER;
            lists[i].interleaved.report = (p_report_counter){
                .type=dispatch == REPORT_GPU_SAMPLES ? NVN_COUNTER_TYPE_SAMPLES_PASSED : NVN_COUNTER_TYPE_TIMESTAMP,
                .addr=dispatch == REPORT_GPU_TIMESTAMP || dispatch == REPORT_GPU_SAMPLES ? RT_GPU_VA_BASE + 0x1000 :
                      dispatch == REPORT_OVERLAP ? address + sizeof light : 900000};
            break;
        case SIGNAL_DISJOINT: case SIGNAL_OVERLAP:
            lists[i].dispatch.op = OP_SIGNAL_EVENT;
            lists[i].interleaved.signal = (p_signal_event){.value=17,
                .val=(volatile uint32_t *)(uintptr_t)(dispatch == SIGNAL_OVERLAP ? address + sizeof light : 900000)};
            break;
        default:
            break;
        }
        int cold_overlay_prefix = i == 1 &&
            (fixture_pass_case == COLD_OVERLAY_OVERLAP || fixture_pass_case == COLD_OVERLAY_ADJACENT);
        const op_hdr *first = (fixture_draws[i].clear || cold_overlay_prefix) ? &lists[i].clear : &lists[i].enable;
        callers[i] = (typeof(callers[0])){
            {OP_CALL, sizeof(op_hdr) + sizeof(p_jump)}, {(uint64_t)(uintptr_t)first}, {OP_END, sizeof(op_hdr)}
        };
        handles[i] = (uint64_t)(uintptr_t)&callers[i];
    }
    for (unsigned i=0; i<fixture_count; i++) {
        const FixtureDraw *draw = &fixture_draws[i];
        for (unsigned k=0; k<4; k++) {
            const p_bind_buf *binding = &lists[i].uniforms[k].location;
            ex->ubo[binding->stage][binding->index] = *binding;
        }
        ex->rt = lists[i].attachments;
        ex->pass_w = draw->small_target ? 4 : 800;
        ex->pass_h = draw->small_target ? 4 : 448;
        if (draw->unbound_pass == STANDALONE_DRAW_ATTACHMENT || draw->unbound_pass == MIXED_COLOR_ATTACHMENTS ||
            draw->unbound_pass == MIXED_DEPTH_ATTACHMENTS)
            ex->pass_w = ex->pass_h = 4;
        ex->color[2].format = draw->wrong_target ? VK_FORMAT_R16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
        if (draw->linear_clear) ex->color[2].format = VK_FORMAT_R32_SFLOAT;
        ex->tex[NVN_SHADER_STAGE_FRAGMENT][0] = draw->receiver;
        if (lists[i].dispatch.op == OP_DRAW || lists[i].dispatch.op == OP_DRAW_IDX) draw_number++;
        ex->fr.draws_seen = ++draw_number;
        ex->rt07_op = &lists[i].draw;
        ex->rt07_call_depth = 1;
        ex->rt07_returns[0] = &callers[i].end;
        ex->rt07_handles = handles + i + 1;
        ex->rt07_handle_count = fixture_count - i - 1;
        rt07_points.depth_copied = draw->copied;
        rt07_points.resolved_address = depth_image.addr;
        rt07_points.linear_address = linear_depth.addr;
        rt07_points.linear_serial = linear_texture.serial;
        ex->pipe = draw->state;
        ex->has_vp = 1;
        memcpy(ex->vp[0], lists[i].view.v[0], sizeof ex->vp[0]);
        ex->depth_range[0] = draw->viewport_near;
        ex->depth_range[1] = 1;
        ex->has_scissor = 1;
        ex->scissor = draw->scissor;
        ex->render_disabled = !draw->enabled;
        ex->has_render_cond = draw->conditional;
        fixture_rays = draw->rays;
        memcpy(camera, draw->camera, sizeof camera);
        memcpy(light, draw->light, sizeof light);
        unsigned rays_before = rt07_points.rays, seen_before = rt07_points.seen;
        VkRect2D scissor = vk_exec_scissor(ex);
        int drawable = draw->enabled && scissor.extent.width && scissor.extent.height;
        if (drawable && draw->depth_clear && draw->depth_clear != CLEAR_MASKED_DEPTH &&
            vk_exec_target_has_storage(ex->rt.depth) && !draw->bad_depth_view)
            vk_dump_lighting_image_write(ex, &depth_image, 0, 0);
        int color_slot = lists[i].linear_value.index;
        if (drawable && draw->linear_clear && !draw->bad_linear_view && ex->rt.color[color_slot] == &linear_texture)
            vk_dump_lighting_image_write(ex, &linear_depth, 0, lists[i].attachments.cview[color_slot].min_layer);
        const p_clear_tex *clear = &lists[i].texture_clear;
        unsigned level = clear->view.base_level;
        if (draw->clear_texture && clear->mask == 15 &&
            clear->r.width == (int32_t)(clear->tex->d.width >> level) &&
            clear->r.height == (int32_t)(clear->tex->d.height >> level)) {
            assert(level < clear->tex->d.levels);
            assert(!clear->view.set_layers || clear->view.min_layer < clear->tex->d.depth);
            VkTexImage *image = clear->tex == &linear_texture ? &linear_depth :
                                clear->tex == &aux_texture ? &aux_image : &depth_image;
            vk_dump_lighting_image_write(ex, image, level, clear->view.min_layer);
        }
        if ((draw->copy == OP_COPY_B2T || draw->copy == OP_COPY_T2T) &&
            (draw->copy_region == 0 || draw->copy_region == 2))
            vk_dump_lighting_image_write(ex, draw->copy_region == 2 ? &linear_depth : &depth_image,
                                         0, draw->copy_region == 2);
        ex->copy_stride = draw->copy_stride;
        if (!draw->indirect_draw) vk_rt07_plan_draw(ex, &lists[i].point);
        const VkViewport viewport = {draw->viewport_x,448,800,-448,draw->viewport_near,1};
        int records = drawable && draw->elements > 0;
        if (records && draw->indirect_draw) {
            p_draw_idx_ind indirect;
            memcpy(&indirect, &lists[i].point, sizeof indirect);
            VkMemSpan args, indices;
            records = vk_exec_resolve_draw_indirect(&indirect, &args, &indices, 0);
        } else if (records && draw->index_type == NVN_INDEX_TYPE_UNSIGNED_SHORT) {
            VkMemSpan indices;
            records = vk_exec_resolve_draw_indices(&lists[i].point, (uint64_t)draw->elements * sizeof(uint16_t),
                                                   sizeof(uint16_t), &indices, 0);
        }
        const GfxShader *variant = records && !draw->indirect_draw ?
            vk_rt07_point_shader(ex, &draw->state, &lists[i].point, viewport) : NULL;
        int augment = variant && draw->ready && vk_rt07_point_ready(ex->fr.draws_seen);
        if (records && !draw->state.raster_discard && draw->state.ds.dt && draw->state.ds.dw &&
            draw->state.ds.df != NVN_DEPTH_FUNC_NEVER && draw->state.poly.cull != NVN_FACE_FRONT_AND_BACK)
            vk_dump_lighting_image_write(ex, &depth_image, 0, 0);
        if (augment != draw->selected)
            fprintf(stderr, "RT07 fixture frame %u draw %u x=%g expected %d saw %d\n",
                    draw->frame, i, (double)light[4][0], draw->selected, augment);
        assert(augment == draw->selected);
        if (augment && draw->recorded) {
            vk_rt07_point_recorded();
            const float *point = rt07_points.current.world;
            printf("%u %g %g %g\n", draw->frame, point[0], point[1], point[2]);
        } else {
            assert(rt07_points.rays == rays_before && rt07_points.seen == seen_before);
        }
    }
    ex->rt07_op = NULL;
    memcpy(camera, saved_camera, sizeof camera);
    memcpy(light, saved_light, sizeof light);
    fixture_count = 0;
    fixture_rays = 100;
    rt07_present_points();
}

static void arrival(VkExec *ex, const VkPipeState *state, unsigned frame, float x, int selected) {
    light[3][0] = 200;
    light[3][1] = 160;
    light[3][2] = 80;
    draw_point(ex, state, frame, x, 0, selected);
    light[3][0] = 100;
    light[3][1] = 80;
    light[3][2] = 40;
}
int main(void) {
    static VkExec ex;
    static prog_t fixture_graphics;
    ex.prog = &fixture_graphics;
    ex.prog_st[0].ctl = (const uint8_t *)camera;
    ex.prog_st[1].ctl = (const uint8_t *)light;
    ex.in_pass = 1;
    ex.pass_layers = 1;
    ex.pass_ncolor = 3;
    ex.pass_w = 800;
    ex.pass_h = 448;
    ex.rt = light_targets;
    ex.tex[NVN_SHADER_STAGE_FRAGMENT][0] = 41;
    const VkImage rgb = (VkImage)(uintptr_t)1;
    linear_depth.image = (VkImage)(uintptr_t)2;
    linear_depth.addr = (uint64_t)(uintptr_t)linear_texture.mem;
    depth_image.image = (VkImage)(uintptr_t)3;
    ex.depth = (VkExecTarget){.image=depth_image.image,.format=VK_FORMAT_D32_SFLOAT,
        .width=800,.height=448,.view_type=VK_IMAGE_VIEW_TYPE_2D,.layers=1,.samples=1,.img=&depth_image};
    ex.color[0] = (VkExecTarget){.image=rgb,.format=VK_FORMAT_B10G11R11_UFLOAT_PACK32,.img=&rgb_image};
    ex.color[1] = ex.color[0];
    ex.color[1].base_layer = 1;
    ex.color[2].format = VK_FORMAT_R8G8B8A8_UNORM;
    ex.color[2].img = &aux_image;
    VkPipeState state = {.vs=(const GfxShader*)(uintptr_t)0xa2017299d1a04b7dull,
                         .fs=(const GfxShader*)(uintptr_t)0x7da836ffc48198f6ull,
                         .samples=1,.prim=NVN_DRAW_PRIMITIVE_TRIANGLES,
                         .poly={.cull=NVN_FACE_FRONT,.mode=NVN_POLYGON_MODE_FILL},.ds={.dt=1,.df=NVN_DEPTH_FUNC_GREATER},
                         .color={.alpha_func=NVN_ALPHA_FUNC_ALWAYS,.logic_op=NVN_LOGIC_OP_COPY,.blend_en=3}};
    state.blend[0].eq_rgb = NVN_BLEND_EQUATION_ADD;
    state.blend[0].src_rgb = state.blend[0].dst_rgb = NVN_BLEND_FUNC_ONE;
    state.blend[1] = state.blend[0];
    const va_st position_attribute = {.fmt=NVN_FORMAT_RGBA16F};
    memcpy(state.vattr, &position_attribute, sizeof position_attribute);
    state.vstream[0].stride = 16;
    ex.vbuf[0] = (NVNbufferRange){.address=524288,.size=RT07_PROXY_VERTICES*16};
    for (int i=0; i<3; i++) camera[7+i][i] = rt03_frame.c4[5*i] = 1;
    rt03_frame.c4[7*4] = rt03_frame.c4[8*4+1] = 1;
    rt03_frame.c4[14*4] = camera[12][0] = 1;
    rt03_frame.c4[14*4+1] = 25000;
    camera[12][1] = 24999;
    camera[13][0] = 1;
    camera[13][1] = -1;
    camera[15][0] = 800;
    camera[15][1] = 448;
    light[0][0] = 3;
    light[0][1] = .05f;
    light[0][3] = 1;
    light[3][0] = 100;
    light[3][1] = 80;
    light[3][2] = 40;
    light[5][3] = 4;
    light[6][3] = 2;
    for (unsigned frame=0; frame<7; frame++) {
        ex.fence = rt03_frame.fence = frame+1;
        rt07_points.depth = linear_depth.image;
        rt07_points.resolved_depth = ex.depth.image;
        if (frame == 1) {
            // Probe missing depth and invalid cameras outside the matched native submission.
            const p_draw_idx packet = {.prim=NVN_DRAW_PRIMITIVE_TRIANGLES,.itype=NVN_INDEX_TYPE_UNSIGNED_SHORT,
                                       .count=864,.instances=1};
            const VkViewport viewport = {0,448,800,-448,0,1};
            light[4][0] = light[5][0] = 2;
            light[4][2] = light[5][2] = -4;
            assert(!rt07_points.depth_copied && !vk_rt07_point_shader(&ex, &state, &packet, viewport));
            rt07_points.depth_copied = 1;
            camera[12][0] = 2;
            assert(!vk_rt07_point_shader(&ex, &state, &packet, viewport));
            camera[12][0] = 1;
            camera[13][0] = .5f;
            assert(!vk_rt07_point_shader(&ex, &state, &packet, viewport));
            camera[13][0] = 1;
        }
        rt07_points.depth_copied = 1;
        if (frame % 2) draw_point(&ex, &state, frame, 2, 0, 1);
        if (frame < 6) draw_point(&ex, &state, frame, -2, -.25f * (frame ? frame-1 : 0), frame != 0 && frame != 2);
        if (!(frame % 2)) draw_point(&ex, &state, frame, 2, 0, frame != 0);
        finish_fixture_frame(&ex);
        assert(rt07_points.count == (frame < 6 ? 2 : 1));
    }
    // A light appearing as another leaves must stay raster until its track persists.
    for (unsigned persists=0; persists<2; persists++) {
        memset(&rt07_points, 0, sizeof rt07_points);
        for (unsigned step=0; step<5; step++) {
            unsigned frame = 700 + persists*5 + step;
            ex.fence = rt03_frame.fence = frame+1;
            rt07_points.depth = linear_depth.image;
            rt07_points.resolved_depth = ex.depth.image;
            rt07_points.depth_copied = 1;
            draw_point(&ex, &state, frame, 2, 0, step != 0);
            if (!step) draw_point(&ex, &state, frame, -2, 0, 0);
            if (step == 1 || step == 2 || (persists && step == 3))
                draw_point(&ex, &state, frame, 4, 0, step == 3);
            finish_fixture_frame(&ex);
        }
    }
    // A replacement with changed intensity may arrive inside the missing light's tracking range.
    for (unsigned order=0; order<2; order++) {
        for (unsigned persists=0; persists<2; persists++) {
            memset(&rt07_points, 0, sizeof rt07_points);
            for (unsigned step=0; step<5; step++) {
                unsigned frame = 750 + order*10 + persists*5 + step;
                ex.fence = rt03_frame.fence = frame+1;
                rt07_points.depth = linear_depth.image;
                rt07_points.resolved_depth = ex.depth.image;
                rt07_points.depth_copied = 1;
                if (!order) draw_point(&ex, &state, frame, 2, 0, step != 0);
                if (step < 2) draw_point(&ex, &state, frame, -2, 0, step != 0);
                if (step == 2 || step == 3 || (persists && step == 4))
                    arrival(&ex, &state, frame, -1.75f, step == 4);
                if (order) draw_point(&ex, &state, frame, 2, 0, step != 0);
                finish_fixture_frame(&ex);
            }
        }
    }
    // Only native writable chunks can change the tracked light constants.
    for (unsigned copy=0; copy<8; copy++) {
        memset(&rt07_points, 0, sizeof rt07_points);
        for (unsigned step=0; step<2; step++) {
            unsigned frame = 780 + copy*2 + step;
            ex.fence = rt03_frame.fence = frame+1;
            rt07_points.depth = linear_depth.image;
            rt07_points.resolved_depth = ex.depth.image;
            rt07_points.depth_copied = 1;
            int selected = step && copy != 3 && copy != 5;
            draw_point(&ex, &state, frame, -2, 0, selected);
            if (step) {
                fixture_copy = OP_COPY_B2B;
                fixture_copy_region = copy;
            }
            draw_point(&ex, &state, frame, 2, 0, selected);
            finish_fixture_frame(&ex);
        }
    }
    // A light can enter both tracking ranges. Verify both trajectories in both submission orders.
    const float nearby[2][2][2] = {{{0,.65f},{-.3f,.32f}},{{2,2.75f},{2,2.35f}}};
    for (unsigned path=0; path<2; path++) {
        for (unsigned order=0; order<2; order++) {
            memset(&rt07_points, 0, sizeof rt07_points);
            for (unsigned step=0; step<3; step++) {
                unsigned frame = 7 + path*6 + order*3 + step;
                ex.fence = rt03_frame.fence = frame+1;
                rt07_points.depth = linear_depth.image;
                rt07_points.resolved_depth = ex.depth.image;
                rt07_points.depth_copied = 1;
                const float *points = nearby[path][step > 0];
                for (unsigned k=0; k<2; k++) {
                    unsigned index = order ^ k;
                    int tracked = step == 2 || (step == 1 && points[index] == nearby[path][0][index]);
                    draw_point(&ex, &state, frame, points[index], 0, tracked);
                }
                finish_fixture_frame(&ex);
                assert(rt07_points.count == 2);
            }
        }
    }
    // A new nearby point may compete for the only matching slot after one light was established.
    for (unsigned order=0; order<2; order++) {
        memset(&rt07_points, 0, sizeof rt07_points);
        for (unsigned step=0; step<6; step++) {
            unsigned frame = 19 + order*6 + step;
            ex.fence = rt03_frame.fence = frame+1;
            rt07_points.depth = linear_depth.image;
            rt07_points.resolved_depth = ex.depth.image;
            rt07_points.depth_copied = 1;
            if (step >= 2) {
                fixture_rays = 0;
                draw_point(&ex, &state, frame, 2.1f, 0, 0);
                fixture_rays = RT07_POINT_RAY_LIMIT + 1u;
                draw_point(&ex, &state, frame, 2.15f, 0, 0);
                fixture_rays = 100;
            }
            int second_first = (order + step) % 2;
            if (step >= 2 && second_first) draw_point(&ex, &state, frame, 2.25f, 0, step > 2);
            draw_point(&ex, &state, frame, 2, 0, step != 0);
            if (step >= 2 && !second_first) draw_point(&ex, &state, frame, 2.25f, 0, step > 2);
            finish_fixture_frame(&ex);
            assert(rt07_points.count == (step < 2 ? 1 : 2));
        }
    }
    // At capacity, a nearby newcomer cannot take an established slot in either draw order.
    memset(&rt07_points, 0, sizeof rt07_points);
    for (unsigned step=0; step<7; step++) {
        unsigned frame = 31 + step;
        ex.fence = rt03_frame.fence = frame+1;
        rt07_points.depth = linear_depth.image;
        rt07_points.resolved_depth = ex.depth.image;
        rt07_points.depth_copied = 1;
        if (step >= 2 && step <= 4 && step % 2 == 0) draw_point(&ex, &state, frame, 2.25f, 0, 0);
        if (step == 3) {
            fixture_pipeline_ready = 0;
            draw_point(&ex, &state, frame, 2.25f, 0, 0);
            fixture_pipeline_ready = 1;
            fixture_records_draw = 0;
        }
        if (step < 5) draw_point(&ex, &state, frame, 2, 0, step != 0);
        fixture_records_draw = 1;
        if (step >= 5) draw_point(&ex, &state, frame, 2.25f, 0, step == 6);
        draw_point(&ex, &state, frame, -2, 0, step != 0);
        finish_fixture_frame(&ex);
        assert(rt07_points.count == 2);
    }
    // Keep both draws raster when a new light appears at a stopped point's prediction.
    // Put the future incumbent behind a call and a second handle to exercise both cursors.
    for (unsigned order=0; order<2; order++) {
        memset(&rt07_points, 0, sizeof rt07_points);
        for (unsigned step=0; step<6; step++) {
            unsigned frame = 38 + order*6 + step;
            ex.fence = rt03_frame.fence = frame+1;
            rt07_points.depth = linear_depth.image;
            rt07_points.resolved_depth = ex.depth.image;
            rt07_points.depth_copied = 1;
            float position = step < 2 ? 2 : step == 2 ? 2.25f : step < 5 ? 2.5f : 2.75f;
            if (step == 4 && !order) arrival(&ex, &state, frame, 2.75f, 0);
            draw_point(&ex, &state, frame, position, step == 5 ? .125f : 0,
                       step == 1 || step == 3);
            if (step == 4 && order) arrival(&ex, &state, frame, 2.75f, 0);
            draw_point(&ex, &state, frame, -2, 0, step != 0);
            finish_fixture_frame(&ex);
            assert(rt07_points.count == 2);
        }
    }
    // The same draw may be exact for one track and a prediction for another.
    for (unsigned order=0; order<2; order++) {
        memset(&rt07_points, 0, sizeof rt07_points);
        for (unsigned step=0; step<4; step++) {
            unsigned frame = 50 + order*4 + step;
            ex.fence = rt03_frame.fence = frame+1;
            rt07_points.depth = linear_depth.image;
            rt07_points.resolved_depth = ex.depth.image;
            rt07_points.depth_copied = 1;
            if (order && step == 3) draw_point(&ex, &state, frame, 2.5f, 0, 1);
            draw_point(&ex, &state, frame, step < 2 ? 2 : step == 2 ? 2.25f : 2.4995f,
                       0, step == 1);
            if (!order || step < 3) draw_point(&ex, &state, frame, 2.5f, 0, step != 0);
            finish_fixture_frame(&ex);
            assert(rt07_points.count == 2);
        }
    }
    // Match the whole native submission before awarding any shadow slot.
    for (unsigned scenario=0; scenario<5; scenario++) {
        for (unsigned order=0; order<2; order++) {
            memset(&rt07_points, 0, sizeof rt07_points);
            for (unsigned step=0; step<4; step++) {
                unsigned frame = 58 + scenario*8 + order*4 + step;
                ex.fence = rt03_frame.fence = frame+1;
                rt07_points.depth = linear_depth.image;
                rt07_points.resolved_depth = ex.depth.image;
                rt07_points.depth_copied = 1;
                const int co_located = scenario == 0 || scenario == 3;
                float position = co_located || step < 2 ? 2 : step == 2 ? 2.25f : 2.50f;
                int augment_mover = step == 1 || (step == 2 && co_located) ||
                                    (step == 3 && scenario != 1 && scenario != 3 && scenario != 4);
                if (step == 3 && !order && scenario <= 1)
                    arrival(&ex, &state, frame, co_located ? 2 : 2.25f, 0);
                if (step == 3 && !order && scenario == 3) draw_point(&ex, &state, frame, 2, 0, 0);
                if (order) {
                    draw_point(&ex, &state, frame, -2, 0, step != 0 && !(step == 3 && scenario == 4));
                    if (step == 3 && (scenario == 2 || scenario == 4)) fixture_clear = scenario == 2 ? 1 : 2;
                }
                draw_point(&ex, &state, frame, position, 0, augment_mover);
                if (step == 3 && order && scenario <= 1)
                    arrival(&ex, &state, frame, co_located ? 2 : 2.25f, 0);
                if (step == 3 && order && scenario == 3) draw_point(&ex, &state, frame, 2, 0, 0);
                if (!order) {
                    if (step == 3 && (scenario == 2 || scenario == 4)) fixture_clear = scenario == 2 ? 1 : 2;
                    draw_point(&ex, &state, frame, -2, 0, step != 0 && !(step == 3 && scenario == 4));
                }
                finish_fixture_frame(&ex);
                assert(rt07_points.count == 2);
            }
        }
    }
    // Explicit exclusions leave the supported draw, while unknown conditional execution falls back.
    for (unsigned scenario=0; scenario<19; scenario++) {
        memset(&rt07_points, 0, sizeof rt07_points);
        for (unsigned step=0; step<3; step++) {
            unsigned frame = 98 + scenario*3 + step;
            ex.fence = rt03_frame.fence = frame+1;
            rt07_points.depth = linear_depth.image;
            rt07_points.resolved_depth = ex.depth.image;
            rt07_points.depth_copied = 1;
            unsigned unsupported = step == 1 ? 0 : 1;
            for (unsigned i=0; i<(step ? 2u : 1u); i++) {
                VkPipeState candidate = state;
                if (step && i == unsupported) {
                    if (scenario == 0) candidate.ds.df = NVN_DEPTH_FUNC_ALWAYS;
                    if (scenario == 1) fixture_enabled = 0;
                    if (scenario == 2) light[3][1] = 50;
                    if (scenario == 3) fixture_conditional = 1;
                    if (scenario == 4) camera[12][0] = 2;
                    if (scenario == 5) camera[13][0] = .5f;
                    if (scenario == 6) fixture_index_type = NVN_INDEX_TYPE_UNSIGNED_INT;
                    if (scenario == 7) fixture_wrong_target = 1;
                    if (scenario == 8) fixture_rays = 0;
                    if (scenario == 9) fixture_viewport_x = 1;
                    if (scenario == 10) fixture_viewport_near = .5f;
                    if (scenario >= 11 && scenario <= 13) fixture_receiver = 42 + scenario - 11;
                    if (scenario == 14) fixture_rays = 777;
                    if (scenario == 15) fixture_scissor.w = 0;
                    if (scenario == 16) fixture_scissor.x = 800;
                    if (scenario == 17) fixture_receiver = 45;
                    if (scenario == 18) fixture_receiver = 0;
                }
                draw_point(&ex, &candidate, frame, 2, 0, step && i != unsupported && scenario != 3 && scenario != 13);
                fixture_enabled = 1;
                fixture_conditional = 0;
                fixture_index_type = NVN_INDEX_TYPE_UNSIGNED_SHORT;
                fixture_wrong_target = 0;
                fixture_rays = 100;
                fixture_receiver = 41;
                fixture_scissor = (p_scissor){0,0,800,448};
                fixture_viewport_x = fixture_viewport_near = 0;
                camera[12][0] = camera[13][0] = 1;
                light[3][1] = 80;
            }
            finish_fixture_frame(&ex);
            assert(rt07_points.count == 1);
        }
    }
    // At capacity a new point can occupy the prediction after the original stops and changes intensity.
    for (unsigned order=0; order<2; order++) {
        memset(&rt07_points, 0, sizeof rt07_points);
        for (unsigned step=0; step<6; step++) {
            unsigned frame = 155 + order*6 + step;
            ex.fence = rt03_frame.fence = frame+1;
            rt07_points.depth = linear_depth.image;
            rt07_points.resolved_depth = ex.depth.image;
            rt07_points.depth_copied = 1;
            float position = step < 2 ? 2 : step == 2 ? 2.25f : 2.5f;
            if (step == 4 && !order) draw_point(&ex, &state, frame, 2.75f, 0, 0);
            if (step >= 4) {
                light[3][0] = 101;
                light[3][1] = 80.8f;
                light[3][2] = 40.4f;
            }
            draw_point(&ex, &state, frame, position, 0, step == 1 || step == 3 || step == 5);
            light[3][0] = 100;
            light[3][1] = 80;
            light[3][2] = 40;
            if (step == 4 && order) draw_point(&ex, &state, frame, 2.75f, 0, 0);
            draw_point(&ex, &state, frame, -2, 0, step != 0);
            finish_fixture_frame(&ex);
            assert(rt07_points.count == 2);
        }
    }
    // A definite depth write ends the proof. A conditional write matters only before a later candidate.
    for (unsigned scenario=0; scenario<14; scenario++) {
        memset(&rt07_points, 0, sizeof rt07_points);
        for (unsigned step=0; step<2; step++) {
            unsigned frame = (scenario < 12 ? 167 : 336) + scenario*2 + step;
            ex.fence = rt03_frame.fence = frame+1;
            rt07_points.depth = linear_depth.image;
            rt07_points.resolved_depth = ex.depth.image;
            rt07_points.depth_copied = 1;
            if (!step) {
                draw_point(&ex, &state, frame, 2, 0, 0);
                if (scenario == 9) draw_point(&ex, &state, frame, -2, 0, 0);
            } else if (scenario == 0) {
                draw_point(&ex, &state, frame, 2, 0, 1);
                fixture_depth_clear = 1;
                draw_point(&ex, &state, frame, 2, 0, 0);
            } else if (scenario >= 12) {
                arrival(&ex, &state, frame, 2, 0);
                VkPipeState writer = state;
                writer.ds.dw = 1;
                if (scenario == 12) writer.poly.cull = NVN_FACE_FRONT_AND_BACK;
                if (scenario == 13) writer.ds.df = NVN_DEPTH_FUNC_NEVER;
                draw_point(&ex, &writer, frame, 4, 0, 0);
                draw_point(&ex, &state, frame, 2, 0, 1);
            } else if (scenario >= 10) {
                draw_point(&ex, &state, frame, 2, 0, 1);
                fixture_linear_clear = 1;
                fixture_wrong_target = 1;
                fixture_conditional = scenario == 11;
                fixture_enabled = scenario == 10;
                fixture_elements = 0;
                draw_point(&ex, &state, frame, 4, 0, 0);
                fixture_wrong_target = fixture_conditional = 0;
                fixture_enabled = 1;
                fixture_elements = 864;
                draw_point(&ex, &state, frame, scenario == 10 ? 2 : -2, 0, 0);
            } else if (scenario == 1 || scenario == 3) {
                draw_point(&ex, &state, frame, 2, 0, scenario == 3);
                VkPipeState writer = state;
                writer.ds.dw = scenario == 1;
                fixture_depth_clear = fixture_wrong_target = scenario == 3;
                draw_point(&ex, &writer, frame, 4, 0, 0);
                fixture_wrong_target = 0;
                draw_point(&ex, &state, frame, 2, 0, 0);
            } else if (scenario == 2) {
                draw_point(&ex, &state, frame, -2, 0, 0);
                fixture_depth_clear = 1;
                fixture_scissor.w = 0;
                draw_point(&ex, &state, frame, 2, 0, 0);
                fixture_scissor.w = 800;
                draw_point(&ex, &state, frame, 2, 0, 1);
            } else if (scenario >= 4 && scenario <= 7) {
                draw_point(&ex, &state, frame, 2, 0, scenario != 5);
                fixture_depth_clear = fixture_conditional = 1;
                fixture_enabled = 0;
                fixture_index_type = NVN_INDEX_TYPE_UNSIGNED_INT;
                draw_point(&ex, &state, frame, 2, 0, 0);
                fixture_conditional = 0;
                fixture_enabled = 1;
                fixture_index_type = NVN_INDEX_TYPE_UNSIGNED_SHORT;
                if (scenario == 5) draw_point(&ex, &state, frame, 2, 0, 0);
                if (scenario == 6) draw_point(&ex, &state, frame, -2, 0, 0);
                if (scenario == 7) {
                    fixture_receiver = 0;
                    draw_point(&ex, &state, frame, 2, 0, 0);
                    fixture_receiver = 41;
                }
            } else {
                draw_point(&ex, &state, frame, 2, 0, scenario == 9);
                VkPipeState writer = state;
                writer.ds.dw = 1;
                writer.raster_discard = scenario == 9;
                if (scenario == 8) fixture_elements = 0;
                draw_point(&ex, &writer, frame, 4, 0, 0);
                fixture_elements = 864;
                draw_point(&ex, &state, frame, scenario == 9 ? -2 : 2, 0, scenario == 9);
            }
            finish_fixture_frame(&ex);
        }
    }
    // The current predicate is already evaluated. Only a future predicate is unknown.
    memset(&rt07_points, 0, sizeof rt07_points);
    for (unsigned step=0; step<3; step++) {
        unsigned frame = 191 + step;
        ex.fence = rt03_frame.fence = frame+1;
        rt07_points.depth = linear_depth.image;
        rt07_points.resolved_depth = ex.depth.image;
        rt07_points.depth_copied = 1;
        fixture_conditional = step != 0;
        fixture_enabled = step != 2;
        draw_point(&ex, &state, frame, 2, 0, step == 1);
        fixture_conditional = 0;
        fixture_enabled = 1;
        if (step == 2) draw_point(&ex, &state, frame, 2, 0, 1);
        finish_fixture_frame(&ex);
    }
    for (unsigned scenario=0; scenario<7; scenario++) {
        memset(&rt07_points, 0, sizeof rt07_points);
        for (unsigned step=0; step<2; step++) {
            unsigned frame = 194 + scenario*2 + step;
            ex.fence = rt03_frame.fence = frame+1;
            rt07_points.depth = linear_depth.image;
            rt07_points.resolved_depth = ex.depth.image;
            rt07_points.depth_copied = 1;
            if (!step) {
                draw_point(&ex, &state, frame, 2, 0, 0);
                if (scenario == 1 || scenario == 6) draw_point(&ex, &state, frame, -2, 0, 0);
            } else {
                draw_point(&ex, &state, frame, scenario ? 2 : 4, 0, scenario == 1 || scenario == 2 || scenario == 3 || scenario == 6);
                fixture_elements = 0;
                if (scenario == 0 || scenario == 1 || scenario == 6) {
                    fixture_small_target = scenario != 6;
                    fixture_scissor = (p_scissor){10,10,20,20};
                    fixture_depth_clear = 1;
                } else if (scenario == 2 || scenario == 3) {
                    fixture_clear_texture = scenario == 2 ? 1 : 2;
                    fixture_enabled = 0;
                } else if (scenario == 4) {
                    fixture_depth_clear = fixture_bad_depth_view = 1;
                } else {
                    fixture_linear_clear = fixture_bad_linear_view = 1;
                }
                draw_point(&ex, &state, frame, 4, 0, 0);
                fixture_elements = 864;
                fixture_small_target = fixture_bad_depth_view = fixture_bad_linear_view = 0;
                fixture_enabled = 1;
                fixture_scissor = (p_scissor){0,0,800,448};
                draw_point(&ex, &state, frame, scenario == 1 || scenario == 6 ? -2 : 2, 0, scenario <= 1);
            }
            finish_fixture_frame(&ex);
        }
    }
    enum {
        EMPTY_DEPTH, EMPTY_COLOR, EMPTY_DRAW, NO_DEPTH_MASK, EMPTY_DISPATCH,
        NO_PROGRAM_DISPATCH, NO_PROGRAM_INDIRECT, GRAPHICS_DISPATCH, GRAPHICS_INDIRECT, COMPUTE_DISPATCH,
        NO_PROGRAM_DRAW, NO_PROGRAM_INDEXED, COMPUTE_ONLY_DRAW, COMPUTE_ONLY_INDEXED,
        GPU_TIMESTAMP, GPU_SAMPLES, DISJOINT_COUNTER, OVERLAP_COUNTER, DISJOINT_EVENT, OVERLAP_EVENT,
        TO_DEPTH, IMAGE_TO_DEPTH, FROM_DEPTH, STRIDE_OVERLAP, BAD_STRIDED_COPY_SOURCE, BAD_STRIDED_COPY_DEST,
        EMPTY_PASS_DRAW, EMPTY_PASS_INDEXED, EMPTY_PASS_COMPUTE_DRAW, EMPTY_PASS_COMPUTE_INDEXED,
        AUX_PASS_DRAW, MIRRORED_AUX_PASS_DRAW, CONTACT_EMPTY_PASS_DRAW,
        UNCACHED_UNBACKED_COPY, UNCACHED_BACKED_COPY, UNCACHED_SHORT_ARRAY_COPY, UNCACHED_BACKED_ARRAY_COPY,
        MASKED_DEPTH, MASKED_COLOR, SIBLING_MIP,
        PARTIAL_COLOR, PARTIAL_DEPTH, PARTIAL_AUX_CLEAR, WHOLE_AUX_CLEAR,
        SHORT_BUFFER_FILL, PARTIAL_BUFFER_FILL, SHORT_UB_UPDATE, VALID_UB_UPDATE,
        MISALIGNED_INDEX,
        ODD_DEPTH_WRITER, ALIGNED_DEPTH_WRITER, ODD_INDIRECT_WRITER, ALIGNED_INDIRECT_WRITER, BAD_INDIRECT_DISPATCH,
        BAD_BUFFER_IMAGE_REGION, UNBACKED_B2T_SOURCE, BACKED_B2T_UNRELATED, CACHED_DISJOINT_B2T, UNCACHED_BAD_PITCH,
        BAD_IMAGE_IMAGE_REGION, BAD_IMAGE_IMAGE_SOURCE, COPY_SOURCE_MISSING,
        COPY_SOURCE_INCOMPATIBLE, SIBLING_LINEAR_TEXTURE, SIBLING_LINEAR_ATTACHMENT,
        SIBLING_LINEAR_COPY, CASE_COUNT
    };
    for (unsigned scenario=0; scenario<CASE_COUNT; scenario++) {
        unsigned frame = 220 + 2*scenario;
        int competing_at_same_position = scenario >= MASKED_DEPTH;
        int possible_light_write = scenario == STRIDE_OVERLAP || scenario == COMPUTE_DISPATCH ||
                                   scenario == OVERLAP_COUNTER || scenario == OVERLAP_EVENT ||
                                   scenario == MIRRORED_AUX_PASS_DRAW || scenario == CONTACT_EMPTY_PASS_DRAW ||
                                   scenario == UNCACHED_BACKED_COPY || scenario == UNCACHED_BACKED_ARRAY_COPY;
        fixture_contact_shadows = scenario == CONTACT_EMPTY_PASS_DRAW;
        fixture_mirrored_aux = scenario == MIRRORED_AUX_PASS_DRAW;
        fixture_uncached_image = (scenario >= UNCACHED_UNBACKED_COPY && scenario <= UNCACHED_BACKED_ARRAY_COPY) ||
                                 scenario == UNCACHED_BAD_PITCH;
        fixture_disjoint_b2t = scenario == CACHED_DISJOINT_B2T;
        int array_copy = scenario == UNCACHED_SHORT_ARRAY_COPY || scenario == UNCACHED_BACKED_ARRAY_COPY;
        unrelated_texture.d.target = array_copy ? NVN_TEXTURE_TARGET_2D_ARRAY : NVN_TEXTURE_TARGET_2D;
        unrelated_texture.d.depth = array_copy ? 3 : 1;
        fixture_short_texture_dst = scenario == BAD_STRIDED_COPY_DEST;
        fixture_partial_buffer_write = scenario == PARTIAL_BUFFER_FILL || scenario == SHORT_UB_UPDATE;
        memset(&rt07_points, 0, sizeof rt07_points);
        depth_texture.d.levels = depth_image.levels = scenario == SIBLING_MIP ? 2 : 1;
        linear_texture.d.target = scenario >= SIBLING_LINEAR_TEXTURE ? NVN_TEXTURE_TARGET_2D_ARRAY : NVN_TEXTURE_TARGET_2D;
        linear_texture.d.depth = scenario >= SIBLING_LINEAR_TEXTURE ? 2 : 1;
        ex.fence = rt03_frame.fence = frame+1;
        rt07_points.depth = linear_depth.image;
        rt07_points.resolved_depth = ex.depth.image;
        rt07_points.depth_copied = 1;
        draw_point(&ex, &state, frame, 2, 0, 0);
        if (!competing_at_same_position) draw_point(&ex, &state, frame, -2, 0, 0);
        finish_fixture_frame(&ex);

        frame++;
        ex.fence = rt03_frame.fence = frame+1;
        rt07_points.depth = linear_depth.image;
        rt07_points.resolved_depth = ex.depth.image;
        rt07_points.depth_copied = 1;
        if (scenario == MISALIGNED_INDEX) {
            draw_point(&ex, &state, frame, 2, 0, 1);
            fixture_misaligned_index_span = 1;
            draw_point(&ex, &state, frame, 2, 0, 0);
            finish_fixture_frame(&ex);
            continue;
        }
        if (competing_at_same_position) arrival(&ex, &state, frame, 2, 0);
        else draw_point(&ex, &state, frame, 2, 0, !possible_light_write);

        int depth_writer = scenario >= ODD_DEPTH_WRITER && scenario <= ALIGNED_INDIRECT_WRITER;
        fixture_elements = scenario == EMPTY_DRAW || depth_writer ? 864 : 0;
        if (scenario <= EMPTY_DRAW) fixture_scissor = (p_scissor){0,0,0,0};
        fixture_small_target = scenario == EMPTY_DEPTH || scenario == EMPTY_DRAW || scenario == NO_DEPTH_MASK;
        fixture_depth_clear = scenario == EMPTY_DEPTH ? CLEAR_DEPTH :
                              scenario == NO_DEPTH_MASK ? CLEAR_MASKED_DEPTH : 0;
        fixture_linear_clear = scenario == EMPTY_COLOR;
        fixture_dispatch = scenario >= EMPTY_DISPATCH && scenario <= COMPUTE_DISPATCH ? scenario - EMPTY_DISPATCH + DISPATCH_EMPTY : 0;
        if (scenario >= NO_PROGRAM_DRAW && scenario <= OVERLAP_EVENT)
            fixture_dispatch = scenario - NO_PROGRAM_DRAW + DRAW_UNBOUND;
        if (scenario >= EMPTY_PASS_DRAW && scenario <= EMPTY_PASS_COMPUTE_INDEXED) {
            fixture_dispatch = DRAW_UNBOUND + scenario - EMPTY_PASS_DRAW;
            fixture_unbound_pass = NO_DRAW_ATTACHMENTS;
        } else if (scenario >= AUX_PASS_DRAW && scenario <= CONTACT_EMPTY_PASS_DRAW) {
            fixture_dispatch = DRAW_UNBOUND;
            fixture_unbound_pass = scenario == CONTACT_EMPTY_PASS_DRAW ? NO_DRAW_ATTACHMENTS : STANDALONE_DRAW_ATTACHMENT;
        }
        if (fixture_uncached_image) {
            fixture_copy = OP_COPY_B2T;
            fixture_copy_region = scenario == UNCACHED_BAD_PITCH ? 8 : 7 + scenario - UNCACHED_UNBACKED_COPY;
            if (scenario == UNCACHED_BAD_PITCH) fixture_copy_stride = 2;
        }
        if (scenario == TO_DEPTH) fixture_copy = OP_COPY_B2T;
        if (scenario == IMAGE_TO_DEPTH) fixture_copy = OP_COPY_T2T;
        if (scenario == FROM_DEPTH || scenario == STRIDE_OVERLAP ||
            scenario == BAD_STRIDED_COPY_SOURCE || scenario == BAD_STRIDED_COPY_DEST)
            fixture_copy = OP_COPY_T2B;
        if (scenario == STRIDE_OVERLAP || scenario == BAD_STRIDED_COPY_SOURCE || scenario == BAD_STRIDED_COPY_DEST)
            fixture_copy_stride = 64;
        if (scenario == BAD_STRIDED_COPY_SOURCE) fixture_copy_region = 4;
        if (scenario >= MASKED_DEPTH && scenario <= PARTIAL_DEPTH)
            fixture_clear_texture = 3 + (int)(scenario - MASKED_DEPTH);
        if (scenario == PARTIAL_AUX_CLEAR || scenario == WHOLE_AUX_CLEAR)
            fixture_clear_texture = scenario == PARTIAL_AUX_CLEAR ? 9 : 10;
        fixture_clear = scenario == SHORT_BUFFER_FILL ? 3 : scenario == PARTIAL_BUFFER_FILL ? 4 :
                        scenario == SHORT_UB_UPDATE ? 5 : scenario == VALID_UB_UPDATE ? 6 : 0;
        if (depth_writer) {
            fixture_misaligned_index_span = scenario == ODD_DEPTH_WRITER || scenario == ODD_INDIRECT_WRITER;
            fixture_indirect_draw = scenario == ODD_INDIRECT_WRITER || scenario == ALIGNED_INDIRECT_WRITER;
        }
        if (scenario == BAD_INDIRECT_DISPATCH) fixture_dispatch = DISPATCH_INVALID_INDIRECT;
        if (scenario == BAD_BUFFER_IMAGE_REGION || scenario == BAD_IMAGE_IMAGE_REGION) {
            fixture_copy = scenario == BAD_BUFFER_IMAGE_REGION ? OP_COPY_B2T : OP_COPY_T2T;
            fixture_copy_region = 1;
        }
        if (scenario == UNBACKED_B2T_SOURCE || scenario == BACKED_B2T_UNRELATED || scenario == CACHED_DISJOINT_B2T) {
            fixture_copy = OP_COPY_B2T;
            fixture_copy_region = scenario == UNBACKED_B2T_SOURCE ? 7 : 8;
        }
        if (scenario == BAD_IMAGE_IMAGE_SOURCE || scenario == COPY_SOURCE_MISSING || scenario == COPY_SOURCE_INCOMPATIBLE) {
            fixture_copy = OP_COPY_T2T;
            fixture_copy_region = scenario == BAD_IMAGE_IMAGE_SOURCE ? 3 : scenario == COPY_SOURCE_MISSING ? 5 : 6;
        }
        if (scenario == SIBLING_LINEAR_TEXTURE) fixture_clear_texture = 8;
        if (scenario == SIBLING_LINEAR_ATTACHMENT) fixture_linear_clear = 2;
        if (scenario == SIBLING_LINEAR_COPY) {
            fixture_copy = OP_COPY_B2T;
            fixture_copy_region = 2;
        }
        VkPipeState middle = state;
        if (depth_writer) middle.ds.dt = middle.ds.dw = 1;
        draw_point(&ex, &middle, frame, 4, 0, 0);

        fixture_unbound_pass = 0;
        fixture_clear = 0;
        fixture_elements = 864;
        fixture_small_target = 0;
        fixture_scissor = (p_scissor){0,0,800,448};
        int eligible = !possible_light_write && scenario != TO_DEPTH && scenario != IMAGE_TO_DEPTH &&
                       scenario != ALIGNED_DEPTH_WRITER && scenario != ALIGNED_INDIRECT_WRITER &&
                       scenario != VALID_UB_UPDATE && scenario != BACKED_B2T_UNRELATED && scenario != WHOLE_AUX_CLEAR;
        draw_point(&ex, &state, frame, competing_at_same_position ? 2 : -2, 0, eligible);
        finish_fixture_frame(&ex);
    }

    linear_texture.d.target = NVN_TEXTURE_TARGET_2D;
    linear_texture.d.depth = 1;
    // The middle draw targets the same tracked image through different native views.
    const struct {
        int view, mask, cull, never, uncached, storage, scissor_x, clear, depth_only, depth_clear, no_color, mirrored, eligible;
    } writers[] = {
        {.view=NVN_FORMAT_R32F,.mask=VK_COLOR_COMPONENT_G_BIT,.eligible=1},
        {.view=NVN_FORMAT_RG16F,.mask=VK_COLOR_COMPONENT_G_BIT},
        {.view=NVN_FORMAT_RG16F,.mask=VK_COLOR_COMPONENT_B_BIT,.eligible=1},
        {.view=NVN_FORMAT_R32F,.mask=VK_COLOR_COMPONENT_R_BIT},
        {.view=NVN_FORMAT_R32F,.mask=VK_COLOR_COMPONENT_R_BIT,.cull=1,.eligible=1},
        {.view=NVN_FORMAT_R32F,.mask=VK_COLOR_COMPONENT_R_BIT,.never=1,.eligible=1},
        {.view=NVN_FORMAT_R32F,.mask=VK_COLOR_COMPONENT_G_BIT,.uncached=1},
        {.view=NVN_FORMAT_R32F,.mask=VK_COLOR_COMPONENT_G_BIT,.storage=1},
        {.view=NVN_FORMAT_R32F,.mask=VK_COLOR_COMPONENT_R_BIT,.scissor_x=800,.eligible=1},
        {.view=NVN_FORMAT_R32F,.mask=VK_COLOR_COMPONENT_R_BIT,.scissor_x=799},
        {.view=NVN_FORMAT_R32F,.scissor_x=800,.clear=1,.eligible=1},
        {.view=NVN_FORMAT_R32F,.scissor_x=799,.clear=1},
        {.depth_only=1,.scissor_x=800,.eligible=1},
        {.depth_only=1,.scissor_x=799},
        {.view=NVN_FORMAT_R32F,.depth_clear=CLEAR_UNBOUND_DEPTH,.eligible=1},
        {.view=NVN_FORMAT_R32F,.depth_clear=CLEAR_DEPTH},
        {.view=NVN_FORMAT_R32F,.scissor_x=16,.clear=1,.no_color=UNBOUND_COLOR_ATTACHMENT,.eligible=1},
        {.view=NVN_FORMAT_R32F,.scissor_x=16,.clear=1},
        {.view=NVN_FORMAT_R32F,.scissor_x=16,.clear=1,.no_color=EMPTY_COLOR_ATTACHMENT,.eligible=1},
        {.view=NVN_FORMAT_R32F,.depth_clear=CLEAR_UNBOUND_DEPTH,.no_color=NO_DRAW_ATTACHMENTS,.eligible=1},
        {.view=NVN_FORMAT_R32F,.scissor_x=16,.clear=1,.no_color=SPARSE_COLOR_ATTACHMENTS,.eligible=1},
        {.view=NVN_FORMAT_R32F,.clear=1,.no_color=UNBACKED_COLOR_ATTACHMENT,.scissor_x=16,.eligible=1},
        {.view=NVN_FORMAT_R32F,.depth_clear=CLEAR_DEPTH,.no_color=UNBACKED_DEPTH_ATTACHMENT,.eligible=1},
        {.view=NVN_FORMAT_R32F,.depth_clear=CLEAR_UNBOUND_DEPTH,.no_color=STANDALONE_DRAW_ATTACHMENT,.eligible=1},
        {.view=NVN_FORMAT_R32F,.depth_clear=CLEAR_UNBOUND_DEPTH,.no_color=STANDALONE_DRAW_ATTACHMENT,.mirrored=1},
        {.view=NVN_FORMAT_R32F,.mask=VK_COLOR_COMPONENT_R_BIT,.never=1,.no_color=UNBACKED_DEPTH_ATTACHMENT},
        {.view=NVN_FORMAT_R32F,.clear=1,.no_color=STANDALONE_DRAW_ATTACHMENT,.eligible=1},
        {.view=NVN_FORMAT_R32F,.clear=1,.scissor_x=16,.no_color=STANDALONE_DRAW_ATTACHMENT,.eligible=1},
        {.view=NVN_FORMAT_R32F,.clear=1,.scissor_x=16,.no_color=MIXED_COLOR_ATTACHMENTS,.eligible=1},
        {.view=NVN_FORMAT_R32F,.clear=1,.scissor_x=3,.no_color=MIXED_COLOR_ATTACHMENTS},
        {.view=NVN_FORMAT_R32F,.depth_clear=CLEAR_DEPTH,.scissor_x=16,.no_color=MIXED_DEPTH_ATTACHMENTS,.eligible=1},
        {.view=NVN_FORMAT_R32F,.depth_clear=CLEAR_DEPTH,.scissor_x=3,.no_color=MIXED_DEPTH_ATTACHMENTS},
    };
    for (unsigned i = 0; i < sizeof writers / sizeof writers[0]; i++) {
        unsigned frame = 600 + i;
        memset(&rt07_points, 0, sizeof rt07_points);
        fixture_uncached_image = writers[i].uncached ? 2 : 0;
        fixture_shader_storage = writers[i].storage;
        fixture_mirrored_aux = writers[i].mirrored;
        ex.fence = rt03_frame.fence = frame * 2;
        rt07_points.depth = linear_depth.image;
        rt07_points.resolved_depth = ex.depth.image;
        rt07_points.depth_copied = 1;
        draw_point(&ex, &state, frame, 2, 0, 0);
        draw_point(&ex, &state, frame, -2, 0, 0);
        finish_fixture_frame(&ex);

        ex.fence = rt03_frame.fence = frame * 2 + 1;
        rt07_points.depth = linear_depth.image;
        rt07_points.resolved_depth = ex.depth.image;
        rt07_points.depth_copied = 1;
        arrival(&ex, &state, frame, 2, 0);
        VkPipeState writer = state;
        writer.chmask.mask = writers[i].mask;
        writer.ds.dt = writer.ds.dw = writers[i].cull || writers[i].never || writers[i].depth_only;
        writer.ds.df = writers[i].never ? NVN_DEPTH_FUNC_NEVER : NVN_DEPTH_FUNC_ALWAYS;
        writer.poly.cull = writers[i].cull ? NVN_FACE_FRONT_AND_BACK : NVN_FACE_NONE;
        fixture_receiver = 42;
        fixture_linear_view = writers[i].view;
        if (writers[i].scissor_x) fixture_scissor = (p_scissor){writers[i].scissor_x,0,16,16};
        fixture_linear_clear = writers[i].clear;
        fixture_depth_clear = writers[i].depth_clear;
        if (writers[i].depth_clear && !writers[i].scissor_x)
            fixture_scissor = writers[i].no_color == STANDALONE_DRAW_ATTACHMENT ?
                             (p_scissor){1,1,2,2} : (p_scissor){16,16,16,16};
        if (writers[i].clear || writers[i].depth_clear) fixture_elements = 0;
        if (writers[i].depth_only) fixture_unbound_pass = RESOLVED_DEPTH_ATTACHMENT;
        if (writers[i].no_color) fixture_unbound_pass = writers[i].no_color;
        draw_point(&ex, &writer, frame, 4, 0, 0);
        fixture_unbound_pass = 0;
        fixture_scissor = (p_scissor){0,0,800,448};
        fixture_receiver = 41;
        fixture_elements = 864;
        draw_point(&ex, &state, frame, 2, 0, writers[i].eligible);
        finish_fixture_frame(&ex);
    }
    fixture_mirrored_aux = 0;
    fixture_uncached_image = fixture_shader_storage = 0;

    fixture_disjoint_b2t = 1;
    for (fixture_pass_case = IMPORT_COPY; fixture_pass_case <= SHARED_CONDITION_VISIBLE; fixture_pass_case++) {
        unsigned frame = 960 + fixture_pass_case;
        vk_mirror_on = fixture_pass_case == POSSIBLE_MIRROR_COPY;
        fixture_track_foreign = fixture_pass_case == COLD_OVERLAY_OVERLAP ||
                                fixture_pass_case == COLD_OVERLAY_ADJACENT ? -1 : 0;
        memset(&rt07_points, 0, sizeof rt07_points);
        ex.fence = rt03_frame.fence = frame * 2;
        rt07_points.depth = linear_depth.image;
        rt07_points.resolved_depth = ex.depth.image;
        rt07_points.depth_copied = 1;
        draw_point(&ex, &state, frame, 2, 0, 0);
        finish_fixture_frame(&ex);

        ex.fence = rt03_frame.fence = frame * 2 + 1;
        rt07_points.depth = linear_depth.image;
        rt07_points.resolved_depth = ex.depth.image;
        rt07_points.depth_copied = 1;
        arrival(&ex, &state, frame, 2, 0);
        fixture_elements = 0;
        draw_point(&ex, &state, frame, 4, 0, 0);
        int scissor_y = fixture_pass_case == CONDITIONAL_CLIPS || fixture_pass_case >= SHARED_CONDITION_CLIPS ? 460 : 0;
        fixture_scissor = (p_scissor){16,scissor_y,4,4};
        draw_point(&ex, &state, frame, 4, 0, 0);
        if (fixture_pass_case >= CONDITIONAL_CLIPS) draw_point(&ex, &state, frame, 4, 0, 0);
        if (fixture_pass_case >= SHARED_CONDITION_CLIPS) draw_point(&ex, &state, frame, 4, 0, 0);
        fixture_scissor = (p_scissor){0,0,800,448};
        fixture_elements = 864;
        int traced = fixture_pass_case == IMPORT_COPY || fixture_pass_case == COLD_OVERLAY_OVERLAP ||
                     fixture_pass_case == CONDITIONAL_CLIPS || fixture_pass_case == SHARED_CONDITION_CLIPS;
        draw_point(&ex, &state, frame, 2, 0, traced);
        finish_fixture_frame(&ex);
    }
    fixture_pass_case = fixture_disjoint_b2t = fixture_track_foreign = 0;
    vk_mirror_on = 1;

    VkExec no_attachment = {.pass_noatt=1,.in_pass=1,.pass_w=800,.pass_h=448,
                            .has_vp=1,.has_scissor=1,.scissor={16,0,4,4},.vp={{0,0,4,4,0,1}}};
    VkRect2D open_scissor = vk_exec_scissor(&no_attachment);
    assert(open_scissor.extent.width == 4 && open_scissor.extent.height == 4);
    Rt07NoAttPasses noatt = {0};
    assert(!rt07_plan_scissor_empty(&no_attachment, &(p_set_rt){0}, 0, 1, &noatt, 0));
    vk_exec_noatt_dims(&no_attachment, &no_attachment.pass_w, &no_attachment.pass_h);
    assert(!vk_exec_scissor(&no_attachment).extent.width);
    no_attachment.in_pass = 0;
    assert(rt07_plan_scissor_empty(&no_attachment, &(p_set_rt){0}, 0, 1, &noatt, 1));
    no_attachment.in_pass = 1;
    assert(rt07_plan_scissor_empty(&no_attachment, &(p_set_rt){0}, 0, 1, &noatt, 0));
    return 0;
}
"""
    source, probe = directory / 'selection.c', directory / 'selection.exe'
    source.write_text(harness, encoding='utf-8')
    compiler = Path(shutil.which('clang') or r'C:\msys64\ucrt64\bin\clang.exe')
    subprocess.run([str(compiler), '-std=gnu11', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'runtime'), '-I', str(compiler.parent.parent / 'include/vma'),
                    '-I', str(ROOT / 'toolchain/vma'), str(source), '-o', str(probe)], check=True)
    selected = [[] for _ in range(7)]
    for line in subprocess.check_output([str(probe)], text=True).splitlines():
        frame, *xyz = line.split()
        if int(frame) < len(selected):
            selected[int(frame)].append(tuple(map(float, xyz)))
    return [sorted(frame) for frame in selected]


def blocker(x, y, z):
    return [[x - .3, y - .3, z], [x + .3, y - .3, z], [x, y + .3, z]]


def sample(exe, out, name, triangles, lights, expected):
    positions = np.asarray(lights)
    distance = np.linalg.norm(positions, axis=1)
    rays = np.zeros((len(lights), 8), dtype='f4')
    rays[:, 3] = .025
    rays[:, 4:7] = positions / distance[:, None]
    rays[:, 7] = distance - .45
    hits = trace(exe, out, name, np.asarray(triangles, dtype='f4'), rays)
    blocked = hits['index'] != 0xffffffff
    np.testing.assert_array_equal(blocked, expected)
    return blocked


def compose(blocked):
    native_visibility = np.array([.4, .75])
    direct = np.array([[.6, 0, 0], [0, 0, .8]])
    visibility = np.minimum(native_visibility, ~blocked)
    return np.sum(visibility[:, None] * direct, axis=0)


def motion_capture(exe, out, panel_path):
    """Render matching receiver patches with visibility from the admitted points' Vulkan rays."""
    selected = selected_points(out)
    fixed = (2, 0, -4)
    expected = [[(-2, -max(0, i - 1) * .25, -4), fixed] for i in range(6)] + [[fixed]]
    assert selected == [[], expected[1], [fixed]] + expected[3:]
    w, h = 64, 48
    x, y = np.meshgrid(np.linspace(-.8, .8, w), np.linspace(.6, -.6, h))
    surface = np.stack((x, y, np.zeros_like(x)), axis=-1).reshape(-1, 3)
    batches = []
    for frame in selected:
        for position in frame:
            segment = np.asarray(position) - surface
            distance = np.linalg.norm(segment, axis=1)
            rays = np.zeros((w*h, 8), dtype='f4')
            rays[:, :3] = surface
            rays[:, 3] = .025
            rays[:, 4:7] = segment / distance[:, None]
            rays[:, 7] = distance - .45
            batches.append(rays)
    geometry = [blocker(-1, 0, -2), blocker(3, 0, -6), blocker(-1.9, 0, -3.8)]
    hits = trace(exe, out, 'motion', np.asarray(geometry, dtype='f4'), np.concatenate(batches))
    visibility = iter((hits['index'] == 0xffffffff).reshape(-1, h, w))
    panel = Image.new('RGB', (w*4 + 16, (h*2 + 8)*7 + 22), '#202020')
    labels = ImageDraw.Draw(panel)
    labels.text((4, 4), 'Raster only', fill='white')
    labels.text((w*2 + 12, 4), 'RT07 visibility', fill='white')
    visible_at_center, shadow_area = [], []
    for i, (present, traced) in enumerate(zip(expected, selected)):
        raster = np.zeros((h, w, 3)) + .08
        augment = raster.copy()
        for point in present:
            contribution = [.24, .12, .04] if point[0] < 0 else [.04, .18, .60]
            raster += contribution
            if point in traced:
                seen = next(visibility)
                if point == fixed:
                    assert seen.all()
                else:
                    visible_at_center.append(seen[h//2, w//2])
                    shadow_area.append(np.count_nonzero(~seen))
            else:
                seen = np.ones((h, w), dtype=bool)
            augment += seen[..., None] * contribution
        for j, pixels in enumerate((raster, augment)):
            tile = Image.fromarray(np.rint(pixels * 255).astype('u1'))
            panel.paste(tile.resize((w*2, h*2), Image.Resampling.NEAREST), (4+j*(w*2+8), 22+i*(h*2+8)))
    np.testing.assert_array_equal(visible_at_center, [False, False, True, True])
    assert 0 < shadow_area[-1] < shadow_area[0]
    print(f'RT07 native selection: 0, 2, 1, 2, 2, 2, 1 traces. Moving light shadow areas {shadow_area}.')
    if panel_path:
        assert not panel_path.exists()
        panel.save(panel_path)



def main():
    exe = path_in_build(Path(sys.argv[1]))
    build = path_in_build(ROOT / 'build')
    panel = path_in_build(Path(sys.argv[2])) if len(sys.argv) > 2 else None
    lights = [[-2, 0, 4], [2, 0, 4]]
    wall = blocker(-1, 0, 2)
    beyond = blocker(3, 0, 6)
    housing = blocker(-1.9, 0, 3.8)
    occupied = [wall, beyond, housing]
    with tempfile.TemporaryDirectory(dir=build, prefix='rt07-two-lights-') as directory:
        out = Path(directory)
        base = sample(exe, out, 'clear', [beyond, housing], lights, [False, False])
        one_blocked = sample(exe, out, 'one-blocked', occupied, lights, [True, False])
        moved = sample(exe, out, 'moved', occupied, [[-2, -2, 4], lights[1]], [False, False])
        removed = sample(exe, out, 'removed', occupied, [lights[1]], [False])
        motion_capture(exe, out, panel)
    np.testing.assert_allclose(compose(base), [.24, 0, .60])
    np.testing.assert_allclose(compose(one_blocked), [0, 0, .60])
    np.testing.assert_allclose(compose(moved), compose(base))
    np.testing.assert_array_equal(removed, [False])
    print('RT07 two lights, overlapping tracking ranges and nearby appearances in both orders, saturated and co-located lights, competing tracks, pending pipelines, disjoint and overlapping writes, proxy and camera fallback, and finite rays passed')


if __name__ == '__main__':
    main()

