// Bounded RT02 frame capture. The original draw writes its pre-clip triangles into a separate buffer.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk_exec.h"
#include "platform/platform.h"

int vk_scene_output_path(const char *requested, char *output, size_t cap, int directory) {
    // Both RT02 writers keep game-derived data under the executable's build directory.
    char build[PLAT_PATH_MAX];
    if (!plat_exe_path(build, sizeof build)) return 0;
    for (char *cut = plat_last_sep(build); cut; cut = plat_last_sep(build)) {
        *cut = 0;
        const char *parent = plat_last_sep(build);
        if (!parent || strcmp(parent + 1, "build")) continue;
        if (requested && *requested) {
            if (!plat_full_path(requested, output, cap)) return 0;
        } else if (!directory || snprintf(output, cap, "%s/rt02/%u", build, plat_process_id()) >= (int)cap) {
            return 0;
        }
        for (char *p = build; *p; ++p) if (*p == '\\') *p = '/';
        for (char *p = output; *p; ++p) if (*p == '\\') *p = '/';
        size_t n = strlen(build), end = strlen(output);
        while (end && output[end - 1] == '/') output[--end] = 0;
        if (end <= n + 1 || output[n] != '/' || strstr(output + n, "/../") || !strcmp(output + end - 3, "/..")) return 0;
#ifdef _WIN32
        // A colon below the drive prefix can select a named stream on an existing NTFS file.
        if (_strnicmp(output, build, n) || strchr(output + n + 1, ':')) return 0;
#else
        if (strncmp(output, build, n)) return 0;
#endif
        // A lexical prefix does not rule out a symlink or junction in the output path.
        if (plat_fs_kind(build) != PLAT_FS_DIR) return 0;
        for (char *p = output + n + 1; *p; ++p) {
            if (*p != '/') continue;
            *p = 0;
            int kind = plat_fs_kind(output);
            int ok = kind == PLAT_FS_DIR || (directory && kind == PLAT_FS_MISSING && plat_fs_mkdir(output) == PLAT_FS_OK);
            *p = '/';
            if (!ok) return 0;
        }
        // Do not open pre-existing files, which may themselves be links.
        return directory ? plat_fs_mkdir(output) == PLAT_FS_OK : plat_fs_kind(output) == PLAT_FS_MISSING;
    }
    return 0;
}

#define POSITION_BYTES (32u << 20)
#define DRAW_LIMIT 1024u
#define SHADER_LIMIT 1024u

typedef struct {
    uint64_t shader, fence, index_address, vertex_address, vertex_bytes, camera_address;
    uint64_t shape_address, skeleton_address;
    uint32_t skeleton_size;
    VkDeviceSize offset, capacity;
    VkViewport viewport;
    p_draw_idx draw;
    uint32_t pass, width, height, layer, attribute, stride;
    uint8_t restart, minus_w, have, masked, ray_cutout, cull, front_cw, material_varyings;
    VkDescriptorImageInfo opacity;
    const VkTexImage *opacity_image;
    uint64_t opacity_handle, opacity_token;
    uint32_t opacity_uploads;
    float alpha_cutoff;
    VkSceneVertexInput joints;
    struct {
        uint64_t handle, token;
        const VkTexImage *image;
        VkDescriptorImageInfo descriptor;
        uint32_t swizzle, width, height, levels, uploads;
        VkFormat format;
    } material[3];
    float camera[56], object[16], object_origin[3];
} SceneDraw;

static struct {
    VkBuffer buffer;
    VmaAllocation allocation;
    const uint8_t *map;
    VkDeviceSize max_range, used;
    int uv_supported;
    PFN_vkCmdBindTransformFeedbackBuffersEXT bind;
    PFN_vkCmdBeginTransformFeedbackEXT begin;
    PFN_vkCmdEndTransformFeedbackEXT end;
    struct {
        const GfxShader *original, *variant[2];
        uint64_t hash;
        int tried[2];
    } shader[SHADER_LIMIT];
    SceneDraw draw[DRAW_LIMIT];
    unsigned shaders, draws, synced, layout, indirect, non_indexed, topology, range, uniforms, budget;
} capture;

static SceneDraw tracked_rigid;
static uint32_t rigid_generation;

static int shadow_pass(const VkExec *ex) {
    return ex->pass_depth == VK_FORMAT_D16_UNORM && ex->pass_ncolor == 0 &&
           ex->pass_w == 800 && ex->pass_h == 800 && ex->depth.base_layer < 4;
}

static int camera_pass(const VkExec *ex) {
    return ex->pass_depth == VK_FORMAT_D32_SFLOAT && ex->pass_w == 1600 && ex->pass_h == 896;
}

#define TERRAIN_VS 0x13367fde95c1730cull
#define RIGID_VS 0x5882da1810e8f1b9ull
#define TERRAIN_FS 0xe51a7d7d769be616ull
#define SHADOW_FS 0x2a2a791c699a7ff0ull
#define SKINNED_CASCADE_VS 0xe279ec1dc32cd427ull
#define SKINNED_CAMERA_VS 0x881a1b9d43b264cfull
#define CUTOUT_CASCADE_VS 0x7fb150b76c4f5b28ull
#define CUTOUT_CASCADE_FS 0xbb111dd4977d7b94ull

static int cutout_vertex(uint64_t hash) {
    return hash == CUTOUT_CASCADE_VS || hash == 0x28f43bd9d7adbf1dull;
}

static int dynamic_depth_draw(const VkPipeState *state) {
    // Transform feedback runs before rasterizer discard and depth state take effect.
    return !state->raster_discard && state->poly.mode == NVN_POLYGON_MODE_FILL &&
           state->ds.dw && state->ds.dt && state->ds.df != NVN_DEPTH_FUNC_NEVER && !state->ds.st &&
           state->poly.cull != NVN_FACE_FRONT_AND_BACK && !state->ms.a2c && !state->color.blend_en;
}

static int rt08_material_shader(const VkExec *ex, uint64_t vs, uint64_t fs) {
    VkRect2D coverage = vk_exec_scissor(ex);
    return camera_pass(ex) && (vs == SKINNED_CAMERA_VS ||
           ((vk_rt08_screen || vk_rt11_fog_geometry) && vs == RIGID_VS)) && fs == 0xd943a4f396b5e2f2ull &&
           ex->pass_ncolor >= 4 && ex->color[1].format == VK_FORMAT_R8G8B8A8_SRGB &&
           ex->color[3].format == VK_FORMAT_R8G8B8A8_UNORM && dynamic_depth_draw(&ex->pipe) &&
           !coverage.offset.x && !coverage.offset.y && coverage.extent.width == ex->pass_w &&
           coverage.extent.height == ex->pass_h && ex->pass_samples == VK_SAMPLE_COUNT_1_BIT;
}

static int admitted_shader(const VkExec *ex, uint64_t vs, uint64_t fs) {
    if (vk_rt08_capture && !vk_rt08_trace) return rt08_material_shader(ex, vs, fs);
    if (vk_rt04_capture) {
        // The captured triangles precede raster scissoring and sample coverage.
        VkRect2D coverage = vk_exec_scissor(ex);
        if (coverage.offset.x || coverage.offset.y ||
            coverage.extent.width != ex->pass_w || coverage.extent.height != ex->pass_h ||
            ex->pass_samples != VK_SAMPLE_COUNT_1_BIT)
            return 0;
    }
    if (camera_pass(ex)) {
        if (vs == TERRAIN_VS) return fs == TERRAIN_FS;
        if (vk_rt04_capture && vs == SKINNED_CAMERA_VS)
            return fs == 0xd943a4f396b5e2f2ull && dynamic_depth_draw(&ex->pipe);
        return vs == RIGID_VS && (!vk_rt04_capture || dynamic_depth_draw(&ex->pipe)) &&
               (fs == 0xd943a4f396b5e2f2ull || fs == 0x0c9a5158959ee47dull ||
                fs == 0xcff8192ec07c11feull || fs == 0xfa8665a6789fa396ull);
    }
    if (vk_rt04_capture && capture.uv_supported && cutout_vertex(vs) && fs == CUTOUT_CASCADE_FS)
        return shadow_pass(ex) && ex->pipe.poly.cull == NVN_FACE_NONE && dynamic_depth_draw(&ex->pipe);
    // Other variants of the shadow shaders use fragment discard and cannot cast opaque rays.
    return shadow_pass(ex) && fs == SHADOW_FS && (!vk_rt04_capture || dynamic_depth_draw(&ex->pipe)) &&
           (vs == 0x71b358342e443a53ull || vs == 0xe73249e3045a352eull ||
            (vk_rt04_capture && vs == SKINNED_CASCADE_VS));
}

int vk_scene_capture_supported(void) {
    VkCtx *c = vk_ctx();
    if (rt_game_version != 143 || !c->ray_scratch_alignment || !c->has_transform_feedback ||
        cfg_bool("TOTK_REPLAY_ASYNC") || cfg_int("TOTK_REPLAY_WORKERS") > 0 ||
        strcmp(cfg_scene_upscaler(), "off") || strcmp(cfg_value("TOTK_FRAME_GEN"), "off"))
        return 0;
    VkPhysicalDeviceTransformFeedbackPropertiesEXT feedback = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &feedback};
    vkGetPhysicalDeviceProperties2(c->phys, &props);
    capture.max_range = feedback.maxTransformFeedbackBufferSize;
    VkDeviceSize stride = vk_rt08_capture ? 64 : 16;
    capture.uv_supported = capture.max_range >= 96 && feedback.maxTransformFeedbackBufferDataStride >= 32 &&
                           feedback.maxTransformFeedbackBufferDataSize >= 32 && feedback.maxTransformFeedbackStreamDataSize >= 32;
    capture.bind = (PFN_vkCmdBindTransformFeedbackBuffersEXT)vkGetDeviceProcAddr(c->device, "vkCmdBindTransformFeedbackBuffersEXT");
    capture.begin = (PFN_vkCmdBeginTransformFeedbackEXT)vkGetDeviceProcAddr(c->device, "vkCmdBeginTransformFeedbackEXT");
    capture.end = (PFN_vkCmdEndTransformFeedbackEXT)vkGetDeviceProcAddr(c->device, "vkCmdEndTransformFeedbackEXT");
    return capture.bind && capture.begin && capture.end && feedback.maxTransformFeedbackBuffers &&
           capture.max_range >= 3 * stride && feedback.maxTransformFeedbackBufferDataStride >= stride &&
           feedback.maxTransformFeedbackBufferDataSize >= stride && feedback.maxTransformFeedbackStreamDataSize >= stride;
}

int vk_scene_capture_allocate(int sun_shadow) {
    if (capture.buffer) return 1;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = POSITION_BYTES + DRAW_LIMIT * 4,
        .usage = VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT | VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT |
                 (sun_shadow ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0)};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    VkBuffer buffer;
    VmaAllocation allocation;
    if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &buffer, &allocation, &info) != VK_SUCCESS) return 0;
    if (!info.pMappedData) {
        vmaDestroyBuffer(vk_ctx()->vma, buffer, allocation);
        return 0;
    }
    capture.buffer = buffer;
    capture.allocation = allocation;
    capture.map = info.pMappedData;
    return 1;
}

static int shader_index(const GfxShader *shader) {
    if (!shader) return -1;
    for (unsigned i = 0; i < capture.shaders; ++i)
        if (capture.shader[i].original == shader) return (int)i;
    if (capture.shaders == SHADER_LIMIT) return -1;
    uint64_t count, hash = 0xcbf29ce484222325ull;
    const uint8_t *bytes = (const uint8_t *)gfx_shader_spirv(shader, &count);
    for (uint64_t i = 0; i < count * sizeof(uint32_t); ++i) hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    unsigned i = capture.shaders++;
    capture.shader[i].original = shader;
    capture.shader[i].hash = hash;
    return (int)i;
}

const GfxShader *vk_scene_capture_shader(const VkExec *ex, const GfxShader *vs, const GfxShader *fs) {
    if ((!camera_pass(ex) && !shadow_pass(ex)) || ex->pipe.color.alpha_func != NVN_ALPHA_FUNC_ALWAYS) return vs;
    int vertex = shader_index(vs);
    if (vertex < 0) return vs;
    uint64_t hash = capture.shader[vertex].hash;
    if (hash != TERRAIN_VS && hash != RIGID_VS && hash != 0x71b358342e443a53ull && hash != 0xe73249e3045a352eull &&
        !(vk_rt04_capture && (hash == SKINNED_CASCADE_VS || hash == SKINNED_CAMERA_VS || cutout_vertex(hash))) &&
        !(vk_rt08_capture && hash == SKINNED_CAMERA_VS))
        return vs;
    int fragment = shader_index(fs);
    if (fragment < 0 || !admitted_shader(ex, hash, capture.shader[fragment].hash)) return vs;
    int material = vk_rt08_capture && rt08_material_shader(ex, hash, capture.shader[fragment].hash);
    if (vk_rt08_trace && hash == SKINNED_CAMERA_VS && !material) return vs;
    if (!capture.shader[vertex].tried[material]) {
        capture.shader[vertex].tried[material] = 1;
        uint64_t count;
        size_t n;
        const uint32_t *words = gfx_shader_spirv(vs, &count);
        uint32_t *patched = material ? vk_scene_xfb_spirv_material(words, (size_t)count, &n) :
                            cutout_vertex(hash) ? vk_scene_xfb_spirv_uv(words, (size_t)count, &n) :
                                                 vk_scene_xfb_spirv(words, (size_t)count, &n);
        if (patched) {
            capture.shader[vertex].variant[material] = gfx_shader_capture_variant(vs, patched, n);
            free(patched);
        }
    }
    return capture.shader[vertex].variant[material] ? capture.shader[vertex].variant[material] : vs;
}

int vk_scene_capture_family(const VkExec *ex, const GfxShader *shader) {
    if (!camera_pass(ex) && !shadow_pass(ex)) return 0;
    for (unsigned i = 0; i < capture.shaders; ++i)
        for (unsigned material = 0; material < 2; ++material)
            if (capture.shader[i].variant[material] == shader) return (int)(2 * i + material + 1);
    capture.layout++;
    return 0;
}

void vk_scene_capture_skip(const VkExec *ex, VkSceneReject reason) {
    if (!camera_pass(ex) && !shadow_pass(ex)) return;
    switch (reason) {
    case VK_SCENE_RANGE: capture.range++; break;
    case VK_SCENE_INDIRECT: capture.indirect++; break;
    case VK_SCENE_NON_INDEXED: capture.non_indexed++; break;
    }
}

static int capture_position_valid(va_st attribute, const VkPipeState *state, int32_t base_vertex,
                                  VkDeviceSize vertex_bytes) {
    unsigned stream = attribute.stream;
    if (stream >= 16 || !state->vstream[stream].stride || state->vstream[stream].divisor) return 0;
    unsigned width;
    switch (vk_vertex_format((int)attribute.fmt, NULL)) {
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R16G16B16A16_SFLOAT: width = 8; break;
    case VK_FORMAT_R32G32B32_SFLOAT: width = 12; break;
    default: return 0;
    }
    // Index data belongs to the ordered GPU draw. Check the bound format and the lowest possible fetch here.
    uint64_t first = attribute.offset;
    if (base_vertex > 0) first += (uint64_t)base_vertex * state->vstream[stream].stride;
    return first + width <= vertex_bytes;
}

static int capture_opacity(VkExec *ex, SceneDraw *draw) {
    // The identified fragment shader tests slot 16 alpha against c11[33].z.
    const uint8_t *material = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 11, 34 * 16, 0);
    if (!material) return 0;
    memcpy(&draw->alpha_cutoff, material + 33 * 16 + 8, sizeof draw->alpha_cutoff);
    if (!(draw->alpha_cutoff > 0 && draw->alpha_cutoff <= 1)) return 0;

    vk_texture_lock();
    draw->opacity_handle = ex->tex[NVN_SHADER_STAGE_FRAGMENT][16];
    const VkTexImage *t = vk_exec_bound_sampled_locked(ex, GFX_STAGE_FS, 16, &draw->opacity, NULL);
    draw->opacity_image = t;
    draw->opacity_token = vk_texture_slot_token(NVN_HANDLE_TEX(draw->opacity_handle));
    int valid = draw->opacity_token && draw->opacity.sampler && draw->opacity.imageLayout == VK_IMAGE_LAYOUT_GENERAL &&
        draw->opacity.sampler == vk_sampler_by_id_locked(NVN_HANDLE_SAMP(draw->opacity_handle)) &&
        t && t->type == VK_IMAGE_TYPE_2D && t->layers == 1 && t->samples == 1 && !t->gone &&
        !t->gpu_owned && t->mirrored && !t->bound && t->image != ex->depth.image &&
        !(t->usage & VK_IMAGE_USAGE_STORAGE_BIT);
    if (valid) {
        int changed, written;
        vk_texture_debug(t, &draw->opacity_uploads, &changed, &written);
        valid = !written;
    }
    vk_texture_unlock();
    return valid;
}

static int capture_material(VkExec *ex, SceneDraw *draw) {
    // This native program reads color, the scalar material channel and the tangent-space map at slots 15–17.
    int valid = 1;
    vk_texture_lock();
    for (int i = 0; i < 3 && valid; i++) {
        int slot = 15 + i;
        uint64_t handle = ex->tex[NVN_SHADER_STAGE_FRAGMENT][slot];
        VkDescriptorImageInfo descriptor;
        uint32_t mapping;
        const VkTexImage *image = vk_exec_bound_sampled_locked(ex, GFX_STAGE_FS, slot, &descriptor, &mapping);
        valid = vk_texture_slot_token(NVN_HANDLE_TEX(handle)) && image && image->type == VK_IMAGE_TYPE_2D &&
                image->layers == 1 && image->samples == 1 && !image->gone && image->mirrored &&
                !image->gpu_owned && !image->bound && !(image->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                descriptor.imageLayout == VK_IMAGE_LAYOUT_GENERAL && descriptor.sampler &&
                descriptor.sampler == vk_sampler_by_id_locked(NVN_HANDLE_SAMP(handle));
        if (!valid) break;
        int changed, written;
        uint32_t uploads;
        vk_texture_debug(image, &uploads, &changed, &written);
        valid = !written;
        draw->material[i] = (typeof(draw->material[0])){
            .handle = handle, .token = vk_texture_slot_token(NVN_HANDLE_TEX(handle)),
            .image = image, .descriptor = descriptor, .uploads = uploads, .swizzle = mapping,
            .width = image->width, .height = image->height, .levels = image->levels, .format = image->format};
    }
    vk_texture_unlock();
    return valid;
}

int vk_scene_capture_draw(VkExec *ex, const VkPipeState *state, const p_draw_idx *draw, int family,
                           VkDeviceSize vertex_bytes, VkViewport viewport,
                           const uint8_t *camera, const uint8_t *object,
                           const VkSceneVertexInput *joints) {
    uint64_t hash = capture.shader[(family - 1) / 2].hash;
    if (draw->instances != 1 ||
        (draw->prim != NVN_DRAW_PRIMITIVE_TRIANGLES && draw->prim != NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP)) {
        capture.topology++;
        return 0;
    }
    va_st attribute;
    memcpy(&attribute, &state->vattr[0], sizeof attribute);
    if (!capture_position_valid(attribute, state, draw->base_vertex, vertex_bytes) ||
        draw->itype == NVN_INDEX_TYPE_UNSIGNED_BYTE) {
        capture.range++;
        return 0;
    }
    int skinned = hash == SKINNED_CAMERA_VS || hash == SKINNED_CASCADE_VS;
    if (!camera || (hash != TERRAIN_VS && !object) ||
        (skinned && (!joints->buffer || !vk_exec_bound_uniform(ex, GFX_STAGE_VS, 5, 48, 0)))) {
        capture.uniforms++;
        return 0;
    }
    int masked = cutout_vertex(hash);
    VkDeviceSize size = (draw->prim == NVN_DRAW_PRIMITIVE_TRIANGLES ? 16ull : 48ull) * (uint32_t)draw->count;
    int material = (family - 1) % 2;
    if (material) size *= 4;
    if (masked) size *= 2;
    if (capture.draws == DRAW_LIMIT || size > capture.max_range || size > POSITION_BYTES - capture.used) {
        capture.budget++;
        return 0;
    }
    const NVNbufferRange *vertex = &ex->vbuf[attribute.stream];
    SceneDraw *record = &capture.draw[capture.draws];
    *record = (SceneDraw){.shader = hash, .fence = ex->fence, .index_address = draw->ibuf,
        .vertex_address = vertex->address, .vertex_bytes = vertex_bytes, .camera_address = ex->ubo[0][1].addr,
        .offset = capture.used, .capacity = size, .viewport = viewport, .draw = *draw,
        .width = ex->pass_w, .height = ex->pass_h, .layer = ex->depth.base_layer, .attribute = state->vattr[0],
        .stride = state->vstream[attribute.stream].stride, .restart = state->prim_restart,
        .minus_w = state->depth_minus_w, .have = object ? 5 : 1, .masked = masked,
        .material_varyings = material,
        .cull = state->poly.cull, .front_cw = state->poly.front == NVN_FRONT_FACE_CW};
    if ((masked && !capture_opacity(ex, record)) || (material && !capture_material(ex, record))) {
        capture.uniforms++;
        return 0;
    }
    capture.draws++;
    memcpy(record->camera, camera, sizeof record->camera);
    if (object) memcpy(record->object, object, sizeof record->object);
    if (vk_rt04_capture) {
        record->shape_address = object ? ex->ubo[0][4].addr : 0;
        record->skeleton_address = skinned ? ex->ubo[0][2].addr : 0;
        record->skeleton_size = skinned ? ex->ubo[0][2].size : 0;
        if (skinned) record->joints = *joints;
        const uint8_t *shape = object ? vk_exec_bound_uniform(ex, GFX_STAGE_VS, 7, 128, 0) : NULL;
        if (shape) {
            memcpy(record->object_origin, shape + 7 * 16, sizeof record->object_origin);
            record->have |= 8;
        }
    }

    VkDeviceSize counter = POSITION_BYTES + (capture.draws - 1) * sizeof(uint32_t);
    rec_draw_indexed_xfb(ex->cb, capture.bind, capture.begin, capture.end, capture.buffer, capture.used, size, counter,
                         (VkDrawIndexedIndirectCommand){(uint32_t)draw->count, 1, 0, draw->base_vertex,
                                                        (uint32_t)draw->base_instance});
    capture.used += size;
    ex->recorded += 4;
    return 1;
}

static int rt08_material_current(const SceneDraw *draw) {
    if (!draw->material_varyings || draw->material[0].format != VK_FORMAT_BC1_RGBA_SRGB_BLOCK ||
        draw->material[1].format != VK_FORMAT_BC4_UNORM_BLOCK ||
        (draw->material[0].swizzle & 0x00ffffffu) != 0x00040302u)
        return 0;
    int textured = draw->shader == RIGID_VS && vk_rt08_screen;
    if (textured) {
        if (draw->material[1].swizzle != 0x02020202u || draw->material[2].format != VK_FORMAT_BC5_UNORM_BLOCK ||
            draw->material[2].swizzle != 0x01010302u)
            return 0;
    } else if (draw->material[1].swizzle != 0x01010101u || draw->material[2].format != VK_FORMAT_BC4_UNORM_BLOCK ||
               draw->material[2].swizzle != 0x01010202u) {
        return 0;
    }
    const uint32_t size = textured ? 512 : 1, levels = textured ? 10 : 1;
    int valid = 1;
    vk_texture_lock();
    for (unsigned i = 0; i < 3 && valid; ++i) {
        const typeof(draw->material[0]) *binding = &draw->material[i];
        const VkTexImage *image = binding->image;
        int slot = NVN_HANDLE_TEX(binding->handle);
        valid = binding->width == size && binding->height == size && binding->levels == levels &&
                image && !image->gone && !image->gpu_owned && binding->token == vk_texture_slot_token(slot) &&
                image == vk_texture_cached_slot_locked(slot, NULL) &&
                vk_exec_full_sampled_view_locked(image, binding->descriptor.imageView) &&
                binding->descriptor.sampler == vk_sampler_by_id_locked(NVN_HANDLE_SAMP(binding->handle));
        if (valid) {
            int changed, written;
            uint32_t uploads;
            vk_texture_debug(image, &uploads, &changed, &written);
            valid = !written && uploads == binding->uploads;
        }
    }
    vk_texture_unlock();
    return valid;
}

int vk_scene_capture_pass_end(VkExec *ex, unsigned pass) {
    if (capture.synced == capture.draws) return 0;
    for (unsigned i = capture.synced; i < capture.draws; ++i) capture.draw[i].pass = pass;
    capture.synced = capture.draws;
    VkMemoryBarrier2 barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT,
        .srcAccessMask = VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(ex->cb, &dep);
    ex->recorded++;
    return 1;
}

static float sun_dot(const float *a, const float *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

int vk_rt11_fog_camera_matches(const float view[12], const float other[12]) {
    // Independently formed view transforms can round differently in light and geometry passes.
    for (unsigned row = 0; row < 3; ++row) {
        for (unsigned col = 0; col < 3; ++col)
            if (!(fabsf(view[4 * row + col] - other[4 * row + col]) <= 2e-6f)) return 0;
        if (!(fabsf(view[4 * row + 3] - other[4 * row + 3]) <= .003f)) return 0;
    }
    return 1;
}

void vk_rt11_fog_record_scene(VkExec *ex, const float view[12], const float eye[3]) {
    // Fog traces only opaque geometry from the same camera and replay submission.
    VkSunCaster casters[VK_SUN_MAX_DRAWS];
    uint32_t draws = 0, triangles = 0;
    for (unsigned i = 0; i < capture.synced; ++i) {
        const SceneDraw *d = &capture.draw[i];
        if (d->fence != ex->fence || !d->material_varyings || d->masked || !d->minus_w ||
            d->width != 1600 || d->height != 896 || d->viewport.x != 0 || d->viewport.y != 896 ||
            d->viewport.width != 1600 || d->viewport.height != -896 || d->viewport.minDepth != 0 ||
            d->viewport.maxDepth != 1 || !vk_rt11_fog_camera_matches(d->camera, view))
            continue;
        const float *proj = d->camera + 28;
        if (!(proj[0] > 0 && proj[5] > 0) || !isfinite(proj[0]) || !isfinite(proj[5]) ||
            proj[1] || proj[2] || proj[3] || proj[4] || proj[6] || proj[7] ||
            proj[8] || proj[9] || proj[12] || proj[13] || proj[14] != -1 || proj[15])
            continue;
        uint32_t count = (uint32_t)(d->capacity / 192);
        if (!count || draws == VK_SUN_MAX_DRAWS || count > 32768u - triangles) continue;
        VkSunCaster *caster = &casters[draws++];
        *caster = (VkSunCaster){0};
        for (unsigned row = 0; row < 3; ++row) {
            float *clip_to_eye = caster->posed_clip_to_eye_rows + row * 4;
            clip_to_eye[0] = view[row] / proj[0];
            clip_to_eye[1] = view[row + 4] / proj[5];
            clip_to_eye[3] = -view[row + 8];
        }
        caster->range[0] = triangles;
        caster->range[1] = count;
        caster->range[2] = (uint32_t)(d->offset / 16);
        caster->range[3] = POSITION_BYTES / 4 + i;
        caster->pose[2] = d->cull;
        caster->pose[3] = d->front_cw | 4u;
        triangles += count;
    }
    if (!draws) return;
    float origin[4] = {eye[0], eye[1], eye[2], 0};
    vk_sun_shadow_record(ex, casters, draws, triangles, triangles, NULL, NULL, capture.buffer,
                         POSITION_BYTES + DRAW_LIMIT * 4, origin, NULL, NULL, NULL, NULL,
                         VK_NULL_HANDLE, VK_NULL_HANDLE, NULL);
}

static int same_mesh(const SceneDraw *a, const SceneDraw *b) {
    return a->index_address == b->index_address && a->vertex_address == b->vertex_address &&
           a->vertex_bytes == b->vertex_bytes && a->attribute == b->attribute && a->stride == b->stride &&
           a->restart == b->restart && a->draw.prim == b->draw.prim && a->draw.itype == b->draw.itype &&
           a->draw.count == b->draw.count && a->draw.base_vertex == b->draw.base_vertex &&
           a->draw.base_instance == b->draw.base_instance;
}

static int same_joint_input(const VkSceneVertexInput *a, const VkSceneVertexInput *b) {
    return a->buffer == b->buffer && a->offset == b->offset && a->size == b->size &&
           a->attribute == b->attribute && a->stride == b->stride;
}

// Camera and cascade position inputs must belong to the same submission.
static const SceneDraw *matched_position(const SceneDraw *shadow, const float *c4, uint64_t family) {
    for (unsigned i = 0; i < capture.synced; ++i) {
        const SceneDraw *camera = &capture.draw[i];
        if (camera->shader == family && camera->fence == shadow->fence &&
            camera->pass < shadow->pass && camera->shape_address == shadow->shape_address &&
            camera->skeleton_address == shadow->skeleton_address && camera->skeleton_size == shadow->skeleton_size &&
            same_mesh(camera, shadow) && same_joint_input(&camera->joints, &shadow->joints) &&
            (camera->have & shadow->have & 8) &&
            !memcmp(camera->object_origin, shadow->object_origin, sizeof camera->object_origin) &&
            !memcmp(camera->object, shadow->object, sizeof camera->object) &&
            !memcmp(camera->camera, c4, 12 * sizeof(float)) &&
            !memcmp(camera->camera + 28, c4 + 28, 16 * sizeof(float)))
            return camera;
    }
    return NULL;
}

static int rigid_transform(const SceneDraw *d, const float eye[4], VkTransformMatrixKHR *transform) {
    for (unsigned i = 0; i < 3; i++) {
        float *row = transform->matrix[i];
        memcpy(row, d->object + i * 4, 4 * sizeof(float));
        row[3] += d->object_origin[i] - eye[i];
        if (!(fabsf(sun_dot(row, row) - 1) < 1e-3f && fabsf(row[3]) < 10000))
            return 0;
        for (unsigned j = 0; j < i; j++)
            if (!(fabsf(sun_dot(row, transform->matrix[j])) < 1e-3f)) return 0;
    }
    return 1;
}

static int rigid_continuity(const SceneDraw *d) {
    if (!tracked_rigid.shape_address || tracked_rigid.shader != d->shader || !same_mesh(d, &tracked_rigid))
        return 0;
    // The two uniform copies for one c7 shape are one 256-byte block apart.
    uint64_t a = tracked_rigid.shape_address, b = d->shape_address;
    return a == b || a == b + 256 || b == a + 256;
}

static int opacity_current(const SceneDraw *draw) {
    // The draw's image and view stay alive through the submit fence. Slot reuse and image rewrites
    // invalidate the opacity sample even if a later descriptor happens to name the same view.
    const VkTexImage *image = draw->opacity_image;
    vk_texture_lock();
    int valid = !image->gone && !image->gpu_owned &&
        draw->opacity_token == vk_texture_slot_token(NVN_HANDLE_TEX(draw->opacity_handle)) &&
        draw->opacity.sampler == vk_sampler_by_id_locked(NVN_HANDLE_SAMP(draw->opacity_handle));
    if (valid) {
        uint32_t uploads;
        int last_change, written;
        vk_texture_debug(image, &uploads, &last_change, &written);
        valid = uploads == draw->opacity_uploads && !written;
    }
    vk_texture_unlock();
    return valid;
}

VkImageView vk_scene_capture_sun(VkExec *ex, const float *c4, const VkTexImage *device,
                                 const VkTexImage *linear, const VkTexImage *light, VkImageView classes, VkImage scene_image,
                                 const VkRt08Lighting *lighting) {
    if (!capture.buffer || !capture.draws || !capture.synced) {
        rt_log("rt03: caster capture unavailable: %u recorded draws, %u synchronized",
               capture.draws, capture.synced);
        return VK_NULL_HANDLE;
    }
    for (unsigned i = 0; i < 45 * 4; i++)
        if (!isfinite(c4[i])) return VK_NULL_HANDLE;
    const float *proj = c4 + 7 * 4, *range = c4 + 14 * 4, *direction = c4 + 44 * 4;
    if (!(proj[0] > 0 && proj[5] > 0 && range[0] > 0 && range[0] < range[1]) ||
        proj[1] || proj[2] || proj[3] || proj[4] || proj[6] || proj[7] ||
        proj[8] || proj[9] || proj[12] || proj[13] || proj[14] != -1 || proj[15])
        return VK_NULL_HANDLE;
    float length = sqrtf(sun_dot(direction, direction));
    if (!(length > 1e-6f)) return VK_NULL_HANDLE;
    VkSunReceiverParams params = {.projection = {proj[0], proj[5], range[0], range[1]},
                                  .clip_depth = {proj[10], proj[11], proj[14], proj[15]}};
    float eye[4] = {0}, world_sun[3];
    for (unsigned j = 0; j < 3; j++) params.sun[j] = -direction[j] / length;
    for (unsigned i = 0; i < 3; i++) {
        float *row = params.world_from_view[i];
        for (unsigned j = 0; j < 3; j++) row[j] = c4[j * 4 + i];
        if (fabsf(sun_dot(row, row) - 1) > 1e-4f ||
            (i && fabsf(sun_dot(row, params.world_from_view[i - 1])) > 1e-4f) ||
            (i == 2 && fabsf(sun_dot(row, params.world_from_view[0])) > 1e-4f))
            return VK_NULL_HANDLE;
        eye[i] = -row[0] * c4[3] - row[1] * c4[7] - row[2] * c4[11];
        world_sun[i] = sun_dot(row, params.sun);
    }
    if (!(world_sun[1] > 0)) return VK_NULL_HANDLE;
    const SceneDraw *probe = NULL;
    if (vk_rt04_capture && !vk_rt03_timing && vk_rt04_probe_indices) {
        for (unsigned i = 0; i < capture.synced; ++i) {
            const SceneDraw *d = &capture.draw[i];
            if (d->fence != ex->fence || d->width != 1600 || d->height != 896 ||
                (d->shader != RIGID_VS && d->shader != SKINNED_CAMERA_VS) ||
                (unsigned)d->draw.count != vk_rt04_probe_indices)
                continue;
            if (probe) return VK_NULL_HANDLE;
            probe = d;
        }
        if (!probe) return VK_NULL_HANDLE;
        params.debug = VK_SUN_DEBUG_MOTION;
    }
    VkSunCaster casters[VK_SUN_MAX_DRAWS];
    uint32_t draws = 0, triangles = 0, omitted = capture.budget;
    int matched_camera = 0;
    VkRt08Material hit_material = {0};
    const SceneDraw *water_donor = NULL;
    unsigned posed = 0, unmatched_pose = 0;
    const SceneDraw *rigid_draw = NULL;
    VkSunRigid rigid = {0};
    for (unsigned i = 0; i < capture.synced; i++) {
        const SceneDraw *d = &capture.draw[i];
        if (d->fence != ex->fence) continue;
        if (d->width == 1600 && d->height == 896 && d->minus_w && d->viewport.x == 0 &&
            d->viewport.y == 896 && d->viewport.width == 1600 && d->viewport.height == -896 &&
            d->viewport.minDepth == 0 && d->viewport.maxDepth == 1 &&
            !memcmp(d->camera, c4, 12 * sizeof(float)) && !memcmp(d->camera + 28, proj, 16 * sizeof(float)))
            {
                matched_camera = 1;
                if (vk_rt10_water && lighting && d->capacity <= 192u * VK_RT08_MAX_MATERIAL_TRIANGLES &&
                    (!water_donor || d->capacity > water_donor->capacity) && rt08_material_current(d))
                    water_donor = d;
            }
        if (d->width != 800 || d->height != 800 || d->masked) continue;
        const SceneDraw *pose = NULL;
        if (d->shader == SKINNED_CASCADE_VS) {
            pose = matched_position(d, c4, SKINNED_CAMERA_VS);
            if (!pose || d->viewport.height != -800 || d->viewport.width != 800) {
                unmatched_pose++;
                continue;
            }
        }
        if (vk_rt08_screen && lighting && !pose && !d->layer) {
            const SceneDraw *camera = matched_position(d, c4, RIGID_VS);
            if (camera && rt08_material_current(camera)) pose = camera;
        }
        if (probe && (pose ? pose : matched_position(d, c4, RIGID_VS)) != probe)
            continue;
        if (!(sun_dot(d->camera + 8, world_sun) > .9998f)) {
            rt_log("rt03: caster and receiver sunlight directions differ");
            return VK_NULL_HANDLE;
        }
        uint32_t count = (uint32_t)(d->capacity / 48);
        if (!count) continue;
        if (count > VK_SUN_MAX_TRIANGLES - triangles) {
            omitted++;
            continue;
        }
        VkTransformMatrixKHR transform;
        if (vk_rt04_tracking && d->shader != SKINNED_CASCADE_VS && d->layer == 0 && !d->restart &&
            d->draw.prim == NVN_DRAW_PRIMITIVE_TRIANGLES && count <= VK_SUN_MAX_RIGID_TRIANGLES &&
            (!rigid_draw || (!rigid_continuity(rigid_draw) && rigid_continuity(d))) &&
            matched_position(d, c4, RIGID_VS) && rigid_transform(d, eye, &transform)) {
            rigid_draw = d;
            rigid = (VkSunRigid){transform, draws, rigid_generation + !rigid_continuity(d)};
        }
        VkSunCaster *caster = &casters[draws++];
        *caster = (VkSunCaster){0};
        memcpy(caster->clip_from_world_rows, d->camera + 12, sizeof caster->clip_from_world_rows);
        if (pose) {
            // Perspective clip W is -view Z. Decode relative to the eye without inverting a world-space VP.
            for (unsigned row = 0; row < 3; ++row) {
                float *clip_to_eye = caster->posed_clip_to_eye_rows + row * 4;
                clip_to_eye[0] = params.world_from_view[row][0] / proj[0];
                clip_to_eye[1] = params.world_from_view[row][1] / proj[5];
                clip_to_eye[3] = -params.world_from_view[row][2];
            }
            caster->pose[0] = (uint32_t)(pose->offset / 16);
            caster->pose[1] = POSITION_BYTES / 4 + (unsigned)(pose - capture.draw);
            caster->pose[2] = d->cull;
            caster->pose[3] = d->front_cw | (pose->material_varyings ? 2u : 0u);
            if (lighting && count > hit_material.count && !d->layer && count <= VK_RT08_MAX_MATERIAL_TRIANGLES &&
                rt08_material_current(pose)) {
                hit_material = (VkRt08Material){
                    .base_color = pose->material[0].descriptor, .normal = pose->material[2].descriptor,
                    .parameters = pose->material[1].descriptor,
                    .lighting = lighting, .first = triangles, .count = count,
                    .feedback_first = (uint32_t)(pose->offset / 16)};
            }
        }
        caster->range[0] = triangles;
        caster->range[1] = count;
        caster->range[2] = (uint32_t)(d->offset / 16);
        caster->range[3] = POSITION_BYTES / 4 + i;
        triangles += count;
        posed += d->shader == SKINNED_CASCADE_VS;
        if (probe) {
            rt_log("rt04: motion proof camera draw %u, cascade draw %u, %u triangle slots",
                   (unsigned)(probe - capture.draw), i, count);
            break;
        }
    }
    if (vk_rt04_capture) rt_log("rt04: %u posed caster draws, %u without matching raster pose", posed, unmatched_pose);
    if (!draws && water_donor) {
        // Some views lack the cascade family. Camera-only geometry may contribute
        // when the trace can prove the reflected hit against current raster depth.
        VkSunCaster *caster = &casters[draws++];
        *caster = (VkSunCaster){0};
        for (unsigned row = 0; row < 3; row++) {
            float *clip_to_eye = caster->posed_clip_to_eye_rows + row * 4;
            clip_to_eye[0] = params.world_from_view[row][0] / proj[0];
            clip_to_eye[1] = params.world_from_view[row][1] / proj[5];
            clip_to_eye[3] = -params.world_from_view[row][2];
        }
        triangles = (uint32_t)(water_donor->capacity / 192);
        caster->range[1] = triangles;
        caster->range[2] = (uint32_t)(water_donor->offset / 16);
        caster->range[3] = POSITION_BYTES / 4 + (unsigned)(water_donor - capture.draw);
        caster->pose[2] = water_donor->cull;
        caster->pose[3] = water_donor->front_cw | 4u;
        hit_material = (VkRt08Material){
            .base_color = water_donor->material[0].descriptor, .normal = water_donor->material[2].descriptor,
            .parameters = water_donor->material[1].descriptor, .lighting = lighting,
            .count = triangles, .feedback_first = (uint32_t)(water_donor->offset / 16), .camera_only = 1};
        rt_log("rt10: %u camera donor triangles, only depth-matched reflection", triangles);
    }
    if (!matched_camera || !draws) {
        rt_log("rt03: caster capture has %u sunlight draws and %s matching receiver camera",
               draws, matched_camera ? "a" : "no");
        return VK_NULL_HANDLE;
    }
    const SceneDraw *material = NULL;
    uint32_t opaque = triangles, cutout_draws = 0;
    if (vk_rt04_capture && !probe) {
        for (unsigned i = 0; i < capture.synced; ++i) {
            SceneDraw *d = &capture.draw[i];
            if (!d->masked || d->fence != ex->fence || d->viewport.x != 0 || d->viewport.y != 800 ||
                d->viewport.width != 800 || d->viewport.height != -800 || !d->minus_w ||
                d->viewport.minDepth != 0 || d->viewport.maxDepth != 1 ||
                !(sun_dot(d->camera + 8, world_sun) > .9998f) || !opacity_current(d))
                continue;
            // All cutout primitives in this diagnostic share one actual raster view, sampler and cutoff.
            if (material && (material->opacity.imageView != d->opacity.imageView ||
                             material->opacity.sampler != d->opacity.sampler || material->alpha_cutoff != d->alpha_cutoff))
                continue;
            uint32_t count = (uint32_t)(d->capacity / 96);
            if (!count || draws == VK_SUN_MAX_DRAWS || count > VK_SUN_MAX_TRIANGLES - triangles ||
                count > VK_SUN_MAX_CUTOUT_TRIANGLES - (triangles - opaque)) {
                omitted++;
                continue;
            }
            material = d;
            d->ray_cutout = 1;
            VkSunCaster *caster = &casters[draws++];
            *caster = (VkSunCaster){0};
            memcpy(caster->clip_from_world_rows, d->camera + 12, sizeof caster->clip_from_world_rows);
            caster->range[0] = triangles;
            caster->range[1] = count;
            caster->range[2] = (uint32_t)(d->offset / 16);
            caster->range[3] = POSITION_BYTES / 4 + i;
            triangles += count;
            cutout_draws++;
        }
        if (material) params.sun[3] = material->alpha_cutoff;
        params.debug = vk_rt03_timing ? 0 : VK_SUN_DEBUG_CUTOUT;
        rt_log("rt04: %u cutout caster draws, %u cutout triangle slots", cutout_draws, triangles - opaque);
    }
    if (vk_rt05_shadows) {
        uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
        params.debug |= 4u | (vk_rt05_shadows == 2 ? 8u : 0u) | ((unsigned)(frame & 63) << 8);
        if (vk_rt05_shadows == 1 && vk_rt05_debug) params.debug |= 16u;
        if (vk_rt06_ambient) params.debug |= VK_SUN_DEBUG_AMBIENT;
    }
    if (vk_rt08_trace && !hit_material.count) {
        rt_log("rt08: no same-frame posed material and lighting match");
        return VK_NULL_HANDLE;
    }
    // Rays with no verified hit keep the raster visibility.
    if (omitted) rt_log("rt03: %u over-budget draws omitted from the bounded caster set", omitted);
    VkImageView result = vk_sun_shadow_record(ex, casters, draws, triangles, opaque,
        material ? &material->opacity : NULL, rigid_draw ? &rigid : NULL,
        capture.buffer, POSITION_BYTES + DRAW_LIMIT * 4, eye, &params, device, linear, light, classes, scene_image,
                                              vk_rt08_trace ? &hit_material : NULL);
    if (result && rigid_draw) {
        tracked_rigid = *rigid_draw;
        rigid_generation = rigid.generation;
    } else if (vk_rt04_tracking) {
        if (tracked_rigid.shape_address) rt_log("rt04: rigid caster retired from generation %u", rigid_generation);
        tracked_rigid.shape_address = 0;
    }
    return result;
}

static int write_bytes(const char *path, const void *bytes, size_t count) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    int ok = fwrite(bytes, 1, count, f) == count;
    return fclose(f) == 0 && ok;
}

static int write_capture(const char *directory) {
    char path[600];
    const char *stem = vk_rt08_capture ? "rt08" : vk_rt04_capture ? "rt04" : "rt02";
    snprintf(path, sizeof path, "%s/%s.csv", directory, stem);
    FILE *meta = fopen(path, "w");
    if (!meta) return 0;
    int ok = fprintf(meta, "draw,pass,fence,layer,w,h,shader,prim,itype,count,base,instance,instances,restart,"
                    "ib,vb,vbsize,va,stride,cam,clip_bytes,have,x,y,vpw,vph,near,far,minus_w") > 0;
    if (vk_rt04_capture)
        ok = ok && fputs(",shape,skeleton,skeleton_size,origin_x,origin_y,origin_z,masked,texture,alpha_cutoff,ray_cutout", meta) != EOF;
    if (vk_rt08_capture) {
        ok = ok && fputs(",material_varyings", meta) != EOF;
        for (int slot = 15; slot <= 17; slot++)
            ok = ok && fprintf(meta, ",tex%d,swizzle%d,fmt%d,texw%d,texh%d,mips%d",
                               slot, slot, slot, slot, slot, slot) > 0;
    }
    ok = ok && fputc('\n', meta) != EOF;
    for (unsigned i = 0; ok && i < capture.draws; ++i) {
        const SceneDraw *d = &capture.draw[i];
        uint32_t size;
        memcpy(&size, capture.map + POSITION_BYTES + i * sizeof size, sizeof size);
        if (size > d->capacity || size % (d->material_varyings ? 192u : d->masked ? 96u : 48u)) {
            ok = 0;
            break;
        }
        if (!size) continue;
        snprintf(path, sizeof path, "%s/%s-%03u.clip", directory, stem, i);
        ok = write_bytes(path, capture.map + d->offset, size);
        snprintf(path, sizeof path, "%s/%s-%03u.ubo", directory, stem, i);
        float constants[88] = {0};
        memcpy(constants, d->camera, sizeof d->camera);
        memcpy(constants + 72, d->object, sizeof d->object);
        ok = ok && write_bytes(path, constants, sizeof constants);
        ok = ok && fprintf(meta, "%u,%u,%llu,%u,%u,%u,%016llx,%d,%d,%d,%d,%d,%d,%u,%llx,%llx,%llu,%x,%u,%llx,"
            "%u,%u,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%u",
            i, d->pass, (unsigned long long)d->fence, d->layer, d->width, d->height, (unsigned long long)d->shader,
            d->draw.prim, d->draw.itype, d->draw.count, d->draw.base_vertex, d->draw.base_instance, d->draw.instances,
            d->restart, (unsigned long long)d->index_address, (unsigned long long)d->vertex_address,
            (unsigned long long)d->vertex_bytes, d->attribute, d->stride, (unsigned long long)d->camera_address,
            size, d->have, d->viewport.x, d->viewport.y, d->viewport.width, d->viewport.height,
            d->viewport.minDepth, d->viewport.maxDepth, d->minus_w) > 0;
        if (vk_rt04_capture)
            ok = ok && fprintf(meta, ",%llx,%llx,%u,%.9g,%.9g,%.9g,%u,%llx,%.9g,%u", (unsigned long long)d->shape_address,
                               (unsigned long long)d->skeleton_address, d->skeleton_size,
                               d->object_origin[0], d->object_origin[1], d->object_origin[2], d->masked,
                               (unsigned long long)d->opacity_handle, d->alpha_cutoff, d->ray_cutout) > 0;
        if (vk_rt08_capture) {
            ok = ok && fprintf(meta, ",%u", d->material_varyings) > 0;
            for (unsigned slot = 0; slot < 3; slot++)
                ok = ok && fprintf(meta, ",%llx,%x,%u,%u,%u,%u",
                    (unsigned long long)d->material[slot].handle, d->material[slot].swizzle,
                    d->material[slot].format, d->material[slot].width, d->material[slot].height,
                    d->material[slot].levels) > 0;
        }
        ok = ok && fputc('\n', meta) != EOF;
    }
    return fclose(meta) == 0 && ok;
}

void vk_scene_capture_reset(void) {
    if (!vk_sun_shadow_reset()) tracked_rigid.shape_address = 0;
    capture.used = 0;
    capture.draws = capture.synced = capture.layout = capture.indirect = capture.non_indexed = 0;
    capture.topology = capture.range = capture.uniforms = capture.budget = 0;
}

void vk_scene_capture_write(const char *directory) {
    if (!capture.buffer) return;
    int ok = capture.synced == capture.draws &&
             vmaInvalidateAllocation(vk_ctx()->vma, capture.allocation, 0, VK_WHOLE_SIZE) == VK_SUCCESS &&
             write_capture(directory);
    rt_log("%s capture: %s, %u draws, %llu bytes reserved, rejected %u layout, %u indirect, %u non-indexed, "
           "%u topology, %u range, %u uniforms, %u budget",
           vk_rt08_capture ? "rt08" : "rt02", ok ? "written" : "failed", capture.draws, (unsigned long long)capture.used, capture.layout,
           capture.indirect, capture.non_indexed, capture.topology, capture.range, capture.uniforms, capture.budget);
}

void vk_scene_capture_finish(const char *directory) {
    vk_sun_shadow_release();
    if (!capture.buffer) return;
    if (directory) vk_scene_capture_write(directory);
    vmaDestroyBuffer(vk_ctx()->vma, capture.buffer, capture.allocation);
    capture.buffer = VK_NULL_HANDLE;
}
