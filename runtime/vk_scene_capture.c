// Bounded RT02 frame capture. The original draw writes its pre-clip triangles into a separate buffer.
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
    VkDeviceSize offset, capacity;
    VkViewport viewport;
    p_draw_idx draw;
    uint32_t pass, width, height, layer, attribute, stride;
    uint8_t restart, minus_w, have;
    float camera[56], object[16];
} SceneDraw;

static struct {
    VkBuffer buffer;
    VmaAllocation allocation;
    const uint8_t *map;
    VkDeviceSize max_range, used;
    PFN_vkCmdBindTransformFeedbackBuffersEXT bind;
    PFN_vkCmdBeginTransformFeedbackEXT begin;
    PFN_vkCmdEndTransformFeedbackEXT end;
    struct {
        const GfxShader *original, *variant;
        uint64_t hash;
        int tried;
    } shader[SHADER_LIMIT];
    SceneDraw draw[DRAW_LIMIT];
    unsigned shaders, draws, synced, layout, indirect, non_indexed, topology, range, uniforms, budget;
} capture;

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

static int admitted_shader(const VkExec *ex, uint64_t vs, uint64_t fs) {
    if (camera_pass(ex)) {
        if (vs == TERRAIN_VS) return fs == TERRAIN_FS;
        return vs == RIGID_VS && (fs == 0xd943a4f396b5e2f2ull || fs == 0x0c9a5158959ee47dull ||
                                  fs == 0xcff8192ec07c11feull || fs == 0xfa8665a6789fa396ull);
    }
    // Other variants of the shadow shaders use fragment discard and cannot cast opaque rays.
    return shadow_pass(ex) && fs == SHADOW_FS && (vs == 0x71b358342e443a53ull || vs == 0xe73249e3045a352eull);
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
    capture.bind = (PFN_vkCmdBindTransformFeedbackBuffersEXT)vkGetDeviceProcAddr(c->device, "vkCmdBindTransformFeedbackBuffersEXT");
    capture.begin = (PFN_vkCmdBeginTransformFeedbackEXT)vkGetDeviceProcAddr(c->device, "vkCmdBeginTransformFeedbackEXT");
    capture.end = (PFN_vkCmdEndTransformFeedbackEXT)vkGetDeviceProcAddr(c->device, "vkCmdEndTransformFeedbackEXT");
    return capture.bind && capture.begin && capture.end && feedback.maxTransformFeedbackBuffers &&
           capture.max_range >= 48 && feedback.maxTransformFeedbackBufferDataStride >= 16 &&
           feedback.maxTransformFeedbackBufferDataSize >= 16 && feedback.maxTransformFeedbackStreamDataSize >= 16;
}

int vk_scene_capture_allocate(void) {
    if (capture.buffer) return 1;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = POSITION_BYTES + DRAW_LIMIT * 4,
        .usage = VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT | VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT};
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
    if (hash != TERRAIN_VS && hash != RIGID_VS && hash != 0x71b358342e443a53ull && hash != 0xe73249e3045a352eull)
        return vs;
    int fragment = shader_index(fs);
    if (fragment < 0 || !admitted_shader(ex, hash, capture.shader[fragment].hash)) return vs;
    if (!capture.shader[vertex].tried) {
        capture.shader[vertex].tried = 1;
        uint64_t count;
        size_t n;
        const uint32_t *words = gfx_shader_spirv(vs, &count);
        uint32_t *patched = vk_scene_xfb_spirv(words, (size_t)count, &n);
        if (patched) {
            capture.shader[vertex].variant = gfx_shader_capture_variant(vs, patched, n);
            free(patched);
        }
    }
    return capture.shader[vertex].variant ? capture.shader[vertex].variant : vs;
}

int vk_scene_capture_family(const VkExec *ex, const GfxShader *shader) {
    if (!camera_pass(ex) && !shadow_pass(ex)) return 0;
    for (unsigned i = 0; i < capture.shaders; ++i)
        if (capture.shader[i].variant == shader) return (int)i + 1;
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

int vk_scene_capture_begin(VkExec *ex, const VkPipeState *state, const p_draw_idx *draw, int family,
                           VkDeviceSize vertex_bytes, VkViewport viewport,
                           const uint8_t *camera, const uint8_t *object) {
    uint64_t hash = capture.shader[family - 1].hash;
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
    if (!camera || (hash != TERRAIN_VS && !object)) {
        capture.uniforms++;
        return 0;
    }
    VkDeviceSize size = (draw->prim == NVN_DRAW_PRIMITIVE_TRIANGLES ? 16ull : 48ull) * (uint32_t)draw->count;
    if (capture.draws == DRAW_LIMIT || size > capture.max_range || size > POSITION_BYTES - capture.used) {
        capture.budget++;
        return 0;
    }
    const NVNbufferRange *vertex = &ex->vbuf[attribute.stream];
    SceneDraw *record = &capture.draw[capture.draws++];
    *record = (SceneDraw){.shader = hash, .fence = ex->fence, .index_address = draw->ibuf,
        .vertex_address = vertex->address, .vertex_bytes = vertex_bytes, .camera_address = ex->ubo[0][1].addr,
        .offset = capture.used, .capacity = size, .viewport = viewport, .draw = *draw,
        .width = ex->pass_w, .height = ex->pass_h, .layer = ex->depth.base_layer, .attribute = state->vattr[0],
        .stride = state->vstream[attribute.stream].stride, .restart = state->prim_restart,
        .minus_w = state->depth_minus_w, .have = object ? 5 : 1};
    memcpy(record->camera, camera, sizeof record->camera);
    if (object) memcpy(record->object, object, sizeof record->object);

    // The recorder owns the command buffer until all earlier Vulkan calls have returned.
    rec_drain();
    capture.bind(ex->cb, 0, 1, &capture.buffer, &capture.used, &size);
    capture.begin(ex->cb, 0, 0, NULL, NULL);
    capture.used += size;
    ex->recorded += 2;
    return 1;
}

void vk_scene_capture_end(VkExec *ex) {
    VkDeviceSize counter = POSITION_BYTES + (capture.draws - 1) * sizeof(uint32_t);
    rec_drain();
    capture.end(ex->cb, 0, 1, &capture.buffer, &counter);
    ex->recorded++;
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

static int write_bytes(const char *path, const void *bytes, size_t count) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    int ok = fwrite(bytes, 1, count, f) == count;
    return fclose(f) == 0 && ok;
}

static int write_capture(const char *directory) {
    char path[600];
    snprintf(path, sizeof path, "%s/rt02.csv", directory);
    FILE *meta = fopen(path, "w");
    if (!meta) return 0;
    int ok = fprintf(meta, "draw,pass,fence,layer,w,h,shader,prim,itype,count,base,instance,instances,restart,"
                    "ib,vb,vbsize,va,stride,cam,clip_bytes,have,x,y,vpw,vph,near,far,minus_w\n") > 0;
    for (unsigned i = 0; ok && i < capture.draws; ++i) {
        const SceneDraw *d = &capture.draw[i];
        uint32_t size;
        memcpy(&size, capture.map + POSITION_BYTES + i * sizeof size, sizeof size);
        if (size > d->capacity || size % 48) {
            ok = 0;
            break;
        }
        if (!size) continue;
        snprintf(path, sizeof path, "%s/rt02-%03u.clip", directory, i);
        ok = write_bytes(path, capture.map + d->offset, size);
        snprintf(path, sizeof path, "%s/rt02-%03u.ubo", directory, i);
        float constants[88] = {0};
        memcpy(constants, d->camera, sizeof d->camera);
        memcpy(constants + 72, d->object, sizeof d->object);
        ok = ok && write_bytes(path, constants, sizeof constants);
        ok = ok && fprintf(meta, "%u,%u,%llu,%u,%u,%u,%016llx,%d,%d,%d,%d,%d,%d,%u,%llx,%llx,%llu,%x,%u,%llx,"
            "%u,%u,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%u\n",
            i, d->pass, (unsigned long long)d->fence, d->layer, d->width, d->height, (unsigned long long)d->shader,
            d->draw.prim, d->draw.itype, d->draw.count, d->draw.base_vertex, d->draw.base_instance, d->draw.instances,
            d->restart, (unsigned long long)d->index_address, (unsigned long long)d->vertex_address,
            (unsigned long long)d->vertex_bytes, d->attribute, d->stride, (unsigned long long)d->camera_address,
            size, d->have, d->viewport.x, d->viewport.y, d->viewport.width, d->viewport.height,
            d->viewport.minDepth, d->viewport.maxDepth, d->minus_w) > 0;
    }
    return fclose(meta) == 0 && ok;
}

void vk_scene_capture_finish(const char *directory) {
    if (!capture.buffer) return;
    if (directory) {
        int ok = capture.synced == capture.draws &&
                 vmaInvalidateAllocation(vk_ctx()->vma, capture.allocation, 0, VK_WHOLE_SIZE) == VK_SUCCESS &&
                 write_capture(directory);
        rt_log("rt02 capture: %s, %u draws, %llu bytes reserved, rejected %u layout, %u indirect, %u non-indexed, "
               "%u topology, %u range, %u uniforms, %u budget",
               ok ? "written" : "failed", capture.draws, (unsigned long long)capture.used, capture.layout,
               capture.indirect, capture.non_indexed, capture.topology, capture.range, capture.uniforms, capture.budget);
    }
    vmaDestroyBuffer(vk_ctx()->vma, capture.buffer, capture.allocation);
    capture.buffer = VK_NULL_HANDLE;
}
