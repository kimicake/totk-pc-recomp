#include <limits.h>
// TOTK_DUMP=<frame>: a frame dump for the Vulkan back end, which RenderDoc cannot capture (it hides
// VK_EXT_external_memory_host). Between presents frame-1 and frame, the replay's command buffers also copy, after each
// render pass, its colour and depth targets and, after each dispatch, the storage images it writes into host buffers;
// the completion thread turns them into 8-bit PNGs once the submission is done. 3D textures (LUTs, volumes) sampled or
// written in the frame are copied once each, slices side by side. Files in TOTK_DUMP_DIR (default "dump"):
//   pass_<seq>_t<i>_<w>x<h>_<vkformat>_<name>.png   colour target i (td: depth; img<slot>: storage image; lut<id>: 3D;
//                                                    a BC target drawn through a block view: its blocks as that view)
//   ..._tm.png                                       float formats: x/(1+x) of the same image (the plain one clamps)
//   passes.txt   per pass or dispatch: targets, draws, each distinct pipeline + texture set with its shaders' SPIR-V
//                hashes (sh_<hash>.spv written once) and the bound textures with their samplers
//   images.txt   per image: channel min/max, distinct texel values over the image and over its top quarter
// Sampled 8-bit 2D textures up to TEX2D_CAP texels are copied once each as pass_<seq>_tex<id>_... at the end of the pass
// that samples them; texture lines carry the storage address, mirror state, upload count and the image's and slot's
// swizzle. Copies and texture clears are logged as "copy/clear after pass N". TOTK_DUMP_LOG=<from> also logs the
// frames from..frame-1 to passes.txt, with PNGs only of targets up to 64K texels. TOTK_DUMP_BUF=<addr>:<size>[:...]
// snapshots one GPU buffer range after every logged pass (buf_<pass>.bin and bufs.txt, see buf_snap).
// PNGs are opaque (alpha dropped). Integer formats are scaled by the image maximum, depth by its min..max range, SNORM
// as x/2+1/2, UNORM and sRGB bytes written as stored. Caps: MAX_PASSES passes copied, PNG_CAP bytes of PNGs.
// TOTK_DUMP_TEX=<id>|<w>x<h>[,...]: those texture slots, or 2D textures of that size, are copied where first sampled,
// whatever their format.
// TOTK_DUMP_UBO=<n>: each listed pipeline also prints the first n vec4 of its user uniform blocks (c3 and up; 1 means 16,
// the cap is 4096), read from guest memory when the entry is listed. A block the submission rewrites with UpdateUniformBuffer shows its value from
// before the submission (vk_exec_draw.c upd_note).
// TOTK_DUMP_SKIP_RUNS=1: a render pass with the same targets as the render pass before it is logged but not copied
// (the terrain decals draw one pass each into the G-buffer and would use up both caps).
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "vk.h"
#include "vk_exec.h"
#include "platform/platform.h"

#define MAX_PASSES 400
#define PNG_CAP (2ull << 30)
#define INFLIGHT_CAP (3ull << 30)   // host buffers waiting for their submission
#define MAX_ENTS 48                 // distinct pipeline + texture sets listed per pass
#define MAX_LUTS 256                // 3D textures and small sampled 8-bit 2D textures dumped per frame
#define TEX2D_CAP (1u << 20)        // texels of a sampled 2D texture that is dumped

int vk_dump_armed;
static uint64_t dump_frame, log_from;   // log_from: TOTK_DUMP_LOG, first frame logged to passes.txt without images
static int64_t geometry_world_us;
static int rt03_capture, rt03_shadows;
int vk_rt03_ready, vk_rt03_timing, vk_rt03_warm;
int vk_rt04_capture, vk_rt04_tracking;
int vk_rt05_shadows, vk_rt05_debug;
int vk_rt06_ambient;
static int rt05_burst;
#define RT05_FRAMES 16
unsigned vk_rt04_probe_indices;
static int64_t rt04_times[8];
static unsigned rt04_steps, rt04_step;
static uint64_t rt04_previous_fence;
static int geometry_started;   // 1: capture buffer ready, -1: capture declined
static char dir[400];
static FILE *passes_f, *images_f;
static int seq, finished, copied;      // copied: passes and dispatches of the dump frame whose images were copied
static int skip_runs, dump_ubo;        // TOTK_DUMP_SKIP_RUNS, TOTK_DUMP_UBO (vec4 per block, 0 for none)
static uint32_t want_tex[16][2];       // TOTK_DUMP_TEX: slot id and 0, or width and height
static int nwant_tex;
static uint64_t last_targets;          // targets_sig of the last render pass; 0 after a dispatch
static const char *pass_skip;          // why the current pass copies nothing, or NULL
static volatile int64_t png_bytes, inflight;
static PlatMutex rec_lock = PLAT_MUTEX_INIT, img_lock = PLAT_MUTEX_INIT;

// ---- formats

enum { K_UNORM, K_SNORM, K_UINT, K_SINT, K_FLOAT, K_RGB10A2, K_BGR10A2, K_RG11B10, K_E5, K_R5G6B5, K_D16, K_D24, K_D32F };
enum { M_UNORM, M_SNORM, M_INT, M_FLOAT, M_DEPTH };
typedef struct { VkFormat vk; const char *name; uint8_t bytes, nc, bits, kind, bgr; } Fmt;

#define F(v, n, by, nc, bi, k) {VK_FORMAT_##v, n, by, nc, bi, k, 0}
static const Fmt fmts[] = {
    F(R8_UNORM, "r8", 1, 1, 8, K_UNORM), F(R8_SNORM, "r8sn", 1, 1, 8, K_SNORM), F(R8_UINT, "r8ui", 1, 1, 8, K_UINT),
    F(R8_SINT, "r8i", 1, 1, 8, K_SINT), F(R8_SRGB, "r8srgb", 1, 1, 8, K_UNORM),
    F(R8G8_UNORM, "rg8", 2, 2, 8, K_UNORM), F(R8G8_SNORM, "rg8sn", 2, 2, 8, K_SNORM),
    F(R8G8_UINT, "rg8ui", 2, 2, 8, K_UINT), F(R8G8_SINT, "rg8i", 2, 2, 8, K_SINT),
    F(R8G8B8A8_UNORM, "rgba8", 4, 4, 8, K_UNORM), F(R8G8B8A8_SNORM, "rgba8sn", 4, 4, 8, K_SNORM),
    F(R8G8B8A8_UINT, "rgba8ui", 4, 4, 8, K_UINT), F(R8G8B8A8_SINT, "rgba8i", 4, 4, 8, K_SINT),
    F(R8G8B8A8_SRGB, "rgba8srgb", 4, 4, 8, K_UNORM),
    {VK_FORMAT_B8G8R8A8_UNORM, "bgra8", 4, 4, 8, K_UNORM, 1}, {VK_FORMAT_B8G8R8A8_SRGB, "bgra8srgb", 4, 4, 8, K_UNORM, 1},
    F(A2B10G10R10_UNORM_PACK32, "rgb10a2", 4, 4, 10, K_RGB10A2), F(A2R10G10B10_UNORM_PACK32, "bgr10a2", 4, 4, 10, K_BGR10A2),
    F(R5G6B5_UNORM_PACK16, "r5g6b5", 2, 3, 5, K_R5G6B5),
    F(R16_UNORM, "r16", 2, 1, 16, K_UNORM), F(R16_SNORM, "r16sn", 2, 1, 16, K_SNORM), F(R16_UINT, "r16ui", 2, 1, 16, K_UINT),
    F(R16_SINT, "r16i", 2, 1, 16, K_SINT), F(R16_SFLOAT, "r16f", 2, 1, 16, K_FLOAT),
    F(R16G16_UNORM, "rg16", 4, 2, 16, K_UNORM), F(R16G16_SNORM, "rg16sn", 4, 2, 16, K_SNORM),
    F(R16G16_UINT, "rg16ui", 4, 2, 16, K_UINT), F(R16G16_SINT, "rg16i", 4, 2, 16, K_SINT),
    F(R16G16_SFLOAT, "rg16f", 4, 2, 16, K_FLOAT),
    F(R16G16B16A16_UNORM, "rgba16", 8, 4, 16, K_UNORM), F(R16G16B16A16_SNORM, "rgba16sn", 8, 4, 16, K_SNORM),
    F(R16G16B16A16_UINT, "rgba16ui", 8, 4, 16, K_UINT), F(R16G16B16A16_SINT, "rgba16i", 8, 4, 16, K_SINT),
    F(R16G16B16A16_SFLOAT, "rgba16f", 8, 4, 16, K_FLOAT),
    F(R32_UINT, "r32ui", 4, 1, 32, K_UINT), F(R32_SINT, "r32i", 4, 1, 32, K_SINT), F(R32_SFLOAT, "r32f", 4, 1, 32, K_FLOAT),
    F(R32G32_UINT, "rg32ui", 8, 2, 32, K_UINT), F(R32G32_SINT, "rg32i", 8, 2, 32, K_SINT),
    F(R32G32_SFLOAT, "rg32f", 8, 2, 32, K_FLOAT),
    F(R32G32B32A32_UINT, "rgba32ui", 16, 4, 32, K_UINT), F(R32G32B32A32_SINT, "rgba32i", 16, 4, 32, K_SINT),
    F(R32G32B32A32_SFLOAT, "rgba32f", 16, 4, 32, K_FLOAT),
    F(B10G11R11_UFLOAT_PACK32, "r11g11b10f", 4, 3, 11, K_RG11B10), F(E5B9G9R9_UFLOAT_PACK32, "rgb9e5", 4, 3, 9, K_E5),
    // depth aspect of depth formats, as vkCmdCopyImageToBuffer writes it
    F(D16_UNORM, "d16", 2, 1, 16, K_D16), F(D16_UNORM_S8_UINT, "d16s8", 2, 1, 16, K_D16),
    F(X8_D24_UNORM_PACK32, "d24", 4, 1, 24, K_D24), F(D24_UNORM_S8_UINT, "d24s8", 4, 1, 24, K_D24),
    F(D32_SFLOAT, "d32f", 4, 1, 32, K_D32F), F(D32_SFLOAT_S8_UINT, "d32fs8", 4, 1, 32, K_D32F),
};
#undef F

static const Fmt *fmt_of(VkFormat f) {
    for (size_t i = 0; i < sizeof fmts / sizeof fmts[0]; i++)
        if (fmts[i].vk == f) return &fmts[i];
    return NULL;
}

static const char *fmt_name(VkFormat f, char tmp[16]) {
    const Fmt *d = fmt_of(f);
    if (d) return d->name;
    snprintf(tmp, 16, "vk%d", (int)f);
    return tmp;
}

static int mode_of(const Fmt *f) {
    switch (f->kind) {
    case K_SNORM: return M_SNORM;
    case K_UINT: case K_SINT: return M_INT;
    case K_FLOAT: case K_RG11B10: case K_E5: return M_FLOAT;
    case K_D16: case K_D24: case K_D32F: return M_DEPTH;
    default: return M_UNORM;
    }
}

// Unsigned small float with a 5-bit exponent and mbits of mantissa (half: 10, R11G11B10: 6 and 5).
static float ufloat(uint32_t v, int mbits) {
    uint32_t e = v >> mbits, m = v & ((1u << mbits) - 1);
    if (e == 0) return ldexpf((float)m, -14 - mbits);
    if (e == 31) return m ? NAN : INFINITY;
    return ldexpf((float)(m | 1u << mbits), (int)e - 15 - mbits);
}

static int32_t sext(uint32_t v, int bits) { return bits >= 32 ? (int32_t)v : (int32_t)(v << (32 - bits)) >> (32 - bits); }

static void decode(const Fmt *f, const uint8_t *p, float o[4]) {
    uint32_t u = 0;
    o[0] = o[1] = o[2] = 0, o[3] = 1;
    switch (f->kind) {
    case K_RGB10A2: case K_BGR10A2:
        memcpy(&u, p, 4);
        o[0] = (u & 1023) / 1023.f, o[1] = (u >> 10 & 1023) / 1023.f, o[2] = (u >> 20 & 1023) / 1023.f, o[3] = (u >> 30) / 3.f;
        if (f->kind == K_BGR10A2) { float t = o[0]; o[0] = o[2], o[2] = t; }
        return;
    case K_RG11B10:
        memcpy(&u, p, 4);
        o[0] = ufloat(u & 2047, 6), o[1] = ufloat(u >> 11 & 2047, 6), o[2] = ufloat(u >> 22 & 1023, 5);
        return;
    case K_E5: {
        memcpy(&u, p, 4);
        float s = ldexpf(1.f, (int)(u >> 27) - 24);
        o[0] = (u & 511) * s, o[1] = (u >> 9 & 511) * s, o[2] = (u >> 18 & 511) * s;
        return;
    }
    case K_R5G6B5:
        memcpy(&u, p, 2);
        o[0] = (u >> 11 & 31) / 31.f, o[1] = (u >> 5 & 63) / 63.f, o[2] = (u & 31) / 31.f;
        return;
    case K_D16: memcpy(&u, p, 2); o[0] = u / 65535.f; return;
    case K_D24: memcpy(&u, p, 4); o[0] = (u & 0xffffff) / 16777215.f; return;
    case K_D32F: memcpy(&o[0], p, 4); return;
    }
    int cb = f->bits / 8;
    for (int c = 0; c < f->nc; c++) {
        u = 0;
        memcpy(&u, p + c * cb, (size_t)cb);
        float x;
        switch (f->kind) {
        case K_UNORM: x = (float)u / (float)((1ull << f->bits) - 1); break;
        case K_SNORM: x = fmaxf((float)sext(u, f->bits) / (float)((1u << (f->bits - 1)) - 1), -1.f); break;
        case K_UINT: x = (float)u; break;
        case K_SINT: x = (float)sext(u, f->bits); break;
        default:
            if (f->bits == 16) x = (u & 0x8000 ? -1.f : 1.f) * ufloat(u & 0x7fff, 10);
            else memcpy(&x, &u, 4);
        }
        o[c] = x;
    }
    if (f->bgr) { float t = o[0]; o[0] = o[2], o[2] = t; }
}

// ---- conversion on the completion thread

typedef struct {
    VkBuffer buf;
    VmaAllocation alloc;
    const uint8_t *map;
    uint64_t bytes;
    const Fmt *f;
    uint32_t w, h, d;   // d: 3D slices, laid side by side in the PNG
    char name[160];
    int raw, raw_only;
} Job;

// Distinct raw texel values among rows [y0, y1) of every slice.
static uint64_t distinct(const Job *j, uint32_t y0, uint32_t y1) {
    uint64_t n = (uint64_t)j->w * (y1 - y0) * j->d, cap = 1024;
    while (cap < 2 * n) cap *= 2;
    uint64_t *set = calloc(cap, sizeof *set), count = 0;
    if (!set) return 0;
    for (uint32_t z = 0; z < j->d; z++)
        for (uint32_t y = y0; y < y1; y++)
            for (uint32_t x = 0; x < j->w; x++) {
                const uint8_t *p = j->map + (((uint64_t)z * j->h + y) * j->w + x) * j->f->bytes;
                uint64_t a = 0, b = 0;
                memcpy(&a, p, j->f->bytes < 8 ? j->f->bytes : 8);
                if (j->f->bytes > 8) memcpy(&b, p + 8, j->f->bytes - 8u);
                uint64_t k = (a ^ (b * 0x9E3779B97F4A7C15ull)) + 1;
                if (!k) k = 1;
                uint64_t i = (k * 0xff51afd7ed558ccdull) >> 17;
                for (;; i++) {
                    uint64_t *s = &set[i & (cap - 1)];
                    if (*s == k) break;
                    if (!*s) { *s = k, count++; break; }
                }
            }
    free(set);
    return count;
}

static uint8_t u8(float x) { return x > 0 ? x < 1 ? (uint8_t)(x * 255.f + .5f) : 255 : 0; }

static void write_images(const Job *j) {
    uint32_t pw = j->w * j->d, ph = j->h;
    uint64_t n = (uint64_t)pw * ph;
    float *px = malloc(n * 16);
    uint8_t *out = malloc(n * 4);
    if (!px || !out) rt_fatal("vk_dump: out of memory for %s", j->name);
    float mn[4] = {INFINITY, INFINITY, INFINITY, INFINITY}, mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint64_t nans = 0;
    for (uint32_t z = 0; z < j->d; z++)
        for (uint32_t y = 0; y < j->h; y++)
            for (uint32_t x = 0; x < j->w; x++) {
                float *o = px + 4 * ((uint64_t)y * pw + (uint64_t)z * j->w + x);
                decode(j->f, j->map + (((uint64_t)z * j->h + y) * j->w + x) * j->f->bytes, o);
                for (int c = 0; c < 4; c++) {
                    if (isnan(o[c])) { nans++, o[c] = 0; continue; }
                    if (o[c] < mn[c]) mn[c] = o[c];
                    if (o[c] > mx[c]) mx[c] = o[c];
                }
            }
    int mode = mode_of(j->f), grey = j->f->nc == 1;
    float scale = 1, lo = mn[0], range = mx[0] - mn[0];
    if (mode == M_INT) {
        float m = 1;
        for (int c = 0; c < j->f->nc && c < 3; c++) m = fmaxf(m, fmaxf(fabsf(mx[c]), fabsf(mn[c])));
        scale = 1.f / m;
    }
    for (int pass = 0; pass < (mode == M_FLOAT ? 2 : 1); pass++) {
        for (uint64_t i = 0; i < n; i++) {
            const float *o = px + 4 * i;
            for (int c = 0; c < 3; c++) {
                float x = o[grey ? 0 : c];
                if (mode == M_SNORM) x = x * .5f + .5f;
                else if (mode == M_INT) x *= scale;
                else if (mode == M_DEPTH) x = range > 0 ? (x - lo) / range : 0;
                else if (mode == M_FLOAT && pass) x = x > 0 ? x / (1 + x) : 0;
                out[4 * i + c] = u8(x);
            }
            out[4 * i + 3] = 255;
        }
        char path[600];
        snprintf(path, sizeof path, "%s/%s%s.png", dir, j->name, pass ? "_tm" : "");
        rt_write_png(path, out, pw, ph);
    }
    uint64_t all = distinct(j, 0, j->h), top = distinct(j, 0, j->h / 4 ? j->h / 4 : 1);
    plat_mutex_lock(&img_lock);
    if (images_f) {
        fprintf(images_f, "%s %ux%ux%u min %g %g %g %g max %g %g %g %g distinct %llu top-quarter %llu nan %llu\n", j->name,
                j->w, j->h, j->d, mn[0], mn[1], mn[2], mn[3], mx[0], mx[1], mx[2], mx[3], (unsigned long long)all,
                (unsigned long long)top, (unsigned long long)nans);
        fflush(images_f);
    }
    plat_mutex_unlock(&img_lock);
    free(out);
    free(px);
}

static void job_done(void *arg) {
    Job *j = arg;
    VmaAllocator vma = vk_ctx()->vma;
    vmaInvalidateAllocation(vma, j->alloc, 0, VK_WHOLE_SIZE);
    if (j->raw) {
        char path[600];
        snprintf(path, sizeof path, "%s/%s.raw", dir, j->name);
        FILE *f = fopen(path, "wb");
        if (f) {
            fwrite(j->map, 1, j->bytes, f);
            fclose(f);
        }
    }
    if (!j->raw_only) write_images(j);
    vmaDestroyBuffer(vma, j->buf, j->alloc);
    plat_add64(&inflight, -(int64_t)j->bytes);
    free(j);
}

// ---- recording

// Records the copy of one subresource into a host buffer and queues its PNGs. Returns NULL, or why it was skipped.
// The buffer is w x h x d texels of vf; the image region is `ext` image texels at depth plane z (differs for the
// blocks of a BC image read as an uncompressed format of the block size, and for a 3D slice).
static const char *copy_region(VkExec *ex, VkImage image, VkFormat vf, VkImageAspectFlags aspect, uint32_t level,
                               uint32_t layer, uint32_t z, VkExtent3D ext, uint32_t w, uint32_t h, uint32_t d,
                               const char *name) {
    const Fmt *f = fmt_of(vf);
    if (!f) return "format not decoded";
    if (__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1 != dump_frame && (uint64_t)w * h * d > 65536)
        return "logged frame, large image";
    if (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    else if (aspect != VK_IMAGE_ASPECT_COLOR_BIT) return "stencil only";
    uint64_t bytes = (uint64_t)w * h * d * f->bytes;
    uint64_t est = ((uint64_t)h * (1 + 4ull * w * d) + 128) * (mode_of(f) == M_FLOAT ? 2 : 1);
    if ((uint64_t)png_bytes + est > PNG_CAP) return "PNG cap reached";
    if ((uint64_t)inflight + bytes > INFLIGHT_CAP) return "too many copies in flight";
    Job *j = calloc(1, sizeof *j);
    if (!j) rt_fatal("vk_dump: out of memory");
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &j->buf, &j->alloc, &info) != VK_SUCCESS || !info.pMappedData) {
        free(j);
        return "host buffer allocation failed";
    }
    j->map = info.pMappedData, j->bytes = bytes, j->f = f, j->w = w, j->h = h, j->d = d;
    // A completion job can outlive the replay frame that queued it.
    j->raw_only = vk_rt05_debug && (!strncmp(name, "rt05-", 5) || !strncmp(name, "rt06-", 5));
    j->raw = j->raw_only || (vk_dump_geometry_active() && d == 1 &&
             (((f->vk == VK_FORMAT_D32_SFLOAT || f->vk == VK_FORMAT_R32_SFLOAT) && w == 1600 && h == 896) ||
              (rt03_shadows && (!strcmp(name, "rt03-raster-light") || !strcmp(name, "rt03-corrected-light") ||
                               !strcmp(name, "rt03-ray-status") || !strcmp(name, "rt03-light-material") ||
                               !strncmp(name, "rt03-filter-", 12) || !strcmp(name, "rt04-cutout-status")))));
    snprintf(j->name, sizeof j->name, "%s", name);
    VkMemoryBarrier2 pre = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                            .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                            .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT};
    VkMemoryBarrier2 post = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                             .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                             .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                             .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &pre};
    vkCmdPipelineBarrier2(ex->cb, &di);
    VkBufferImageCopy r = {.imageSubresource = {aspect, level, layer, 1}, .imageOffset = {0, 0, (int32_t)z},
                           .imageExtent = ext};   // packed rows: a BC row of ext.width texels is w blocks
    vkCmdCopyImageToBuffer(ex->cb, image, VK_IMAGE_LAYOUT_GENERAL, j->buf, 1, &r);
    di.pMemoryBarriers = &post;
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->recorded += 3;
    plat_add64(&png_bytes, (int64_t)est);
    plat_add64(&inflight, (int64_t)bytes);
    vk_completion_add(ex->fence, job_done, j);
    return NULL;
}

static const char *copy_out(VkExec *ex, VkImage image, VkFormat vf, VkImageAspectFlags aspect, uint32_t level,
                            uint32_t layer, uint32_t w, uint32_t h, uint32_t d, const char *name) {
    return copy_region(ex, image, vf, aspect, level, layer, 0, (VkExtent3D){w, h, d}, w, h, d, name);
}

// ---- TOTK_DUMP_BUF=<addr>:<size>[:<off>:<stride>:<w>:<h>]: after every pass and dispatch that is logged, the GPU
// buffer range is copied to a host buffer; when it differs from the previous copy it goes to buf_<pass>.bin, and
// bufs.txt gets the changed bytes' extent plus, with the grid arguments, one map per dword of the w x h records of
// `stride` bytes at `off` (each record a letter: its value's index in the table under the map).

static uint64_t bd_addr, bd_size, bd_off, bd_stride;
static uint32_t bd_w, bd_h;
static uint8_t *bd_prev;
static FILE *bufs_f;

typedef struct { VkBuffer buf; VmaAllocation alloc; const uint8_t *map; int pass; } BufJob;

static void buf_grid(const uint8_t *m) {
    for (uint32_t dw = 0; dw < bd_stride / 4; dw++) {
        uint32_t vals[52];
        int nv = 0, over = 0;
        fprintf(bufs_f, "  dword %u:\n", dw);
        for (uint32_t y = 0; y < bd_h; y++) {
            char line[260];
            uint32_t x;
            for (x = 0; x < bd_w && x < 256; x++) {
                uint64_t o = bd_off + ((uint64_t)y * bd_w + x) * bd_stride + dw * 4;
                if (o + 4 > bd_size) { line[x] = ' '; continue; }
                uint32_t v;
                memcpy(&v, m + o, 4);
                int k = 0;
                while (k < nv && vals[k] != v) k++;
                if (k == nv) {
                    if (nv < 52) vals[nv++] = v;
                    else { over = 1; line[x] = '?'; continue; }
                }
                line[x] = (char)(k < 26 ? 'a' + k : 'A' + k - 26);
            }
            line[x] = 0;
            fprintf(bufs_f, "    %2u %s\n", y, line);
        }
        for (int k = 0; k < nv; k++) fprintf(bufs_f, "%s%c=%08x", k % 8 ? " " : "    ", k < 26 ? 'a' + k : 'A' + k - 26, vals[k]);
        fprintf(bufs_f, "%s\n", over ? " (more: ?)" : "");
    }
}

static void buf_done(void *arg) {
    BufJob *j = arg;
    vmaInvalidateAllocation(vk_ctx()->vma, j->alloc, 0, VK_WHOLE_SIZE);
    plat_mutex_lock(&img_lock);
    if (bufs_f) {
        uint64_t lo = bd_size, hi = 0;
        for (uint64_t i = 0; i < bd_size; i++)
            if (!bd_prev || j->map[i] != bd_prev[i]) { if (i < lo) lo = i; hi = i + 1; }
        if (hi) {
            char path[600];
            snprintf(path, sizeof path, "%s/buf_%04d.bin", dir, j->pass);
            FILE *f = fopen(path, "wb");
            if (f) fwrite(j->map, 1, bd_size, f), fclose(f);
            fprintf(bufs_f, "after pass %04d: bytes %#llx..%#llx changed\n", j->pass, (unsigned long long)lo,
                    (unsigned long long)hi);
            if (bd_stride) buf_grid(j->map);
            fflush(bufs_f);
            if (!bd_prev) bd_prev = malloc(bd_size);
            if (bd_prev) memcpy(bd_prev, j->map, bd_size);
        }
    }
    plat_mutex_unlock(&img_lock);
    vmaDestroyBuffer(vk_ctx()->vma, j->buf, j->alloc);
    free(j);
}

static void buf_snap(VkExec *ex, int pass) {
    if (!bd_size) return;
    VkMemSpan s;
    if (!vk_mem_resolve(bd_addr, bd_size, &s) || s.avail < bd_size) return;
    VK_MEM_PICK(s);   // the GPU's view of the buffer
    BufJob *j = calloc(1, sizeof *j);
    if (!j) rt_fatal("vk_dump: out of memory");
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bd_size,
                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &j->buf, &j->alloc, &info) != VK_SUCCESS || !info.pMappedData) {
        free(j);
        return;
    }
    j->map = info.pMappedData, j->pass = pass;
    VkMemoryBarrier2 mb[2] = {
        {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT},
        {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb[0]};
    vkCmdPipelineBarrier2(ex->cb, &di);
    VkBufferCopy c = {s.offset, 0, bd_size};
    vkCmdCopyBuffer(ex->cb, s.buffer, j->buf, 1, &c);
    di.pMemoryBarriers = &mb[1];
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->recorded += 3;
    vk_completion_add(ex->fence, buf_done, j);
}

static int rt05_mode(void) {
    if (vk_rt06_ambient) return 1;
    const char *value = cfg_get("TOTK_RT05_SHADOWS");
    return value && !strcmp(value, "2") ? 2 : value && !strcmp(value, "1");
}

static int active(void) {
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    return !finished && geometry_started >= 0 && (f == dump_frame || (log_from && f >= log_from && f < dump_frame));
}
static uint64_t frame_now(void) { return __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1; }

void vk_dump_geometry_prepare(void) {
    if (geometry_started || !geometry_world_us || frame_now() != dump_frame) return;
    // Frame generation can be enabled after arming the capture.
    if (rt05_burst) {
        vk_rt05_shadows = rt05_mode();
        if (!vk_rt05_shadows || frame_step_world_us() <= 0) {
            geometry_started = -1;
            return;
        }
    }
    if (!vk_scene_capture_supported()) {
        geometry_started = -1;
        rt_log("rt02 capture: replay settings changed before the capture frame");
        return;
    }
    geometry_started = (rt05_burst || vk_scene_capture_allocate(rt03_shadows)) ? 1 : -1;
    if (geometry_started == 1 && rt03_capture && !vk_rt03_timing && !vk_sun_shadow_mode_prepare()) {
        rt_log("rt03: could not reserve the lighting mode capture");
        rt03_capture = rt03_shadows = 0;
    }
    if (geometry_started == 1 && rt03_shadows && !vk_rt03_timing && !vk_sun_shadow_prepare()) {
        rt_log("rt03: GPU shadow resources unavailable, using raster sunlight");
        vk_sun_shadow_release();
        rt03_shadows = 0;
    }
    if (geometry_started < 0) rt_log("rt02 capture: buffer allocation failed");
}

int vk_dump_rt05_pending(void) {
    return rt05_burst && vk_rt03_timing;
}

int vk_dump_geometry_active(void) {
    return geometry_started == 1 && !finished && frame_now() == dump_frame;
}

typedef struct { char *s; size_t n, cap; } Str;

__attribute__((format(printf, 2, 3))) static void sp(Str *b, const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    int k = vsnprintf(NULL, 0, fmt, a);
    va_end(a);
    if (k < 0) return;
    if (b->n + (size_t)k + 1 > b->cap) {
        b->cap = (b->n + (size_t)k + 1) * 2;
        b->s = realloc(b->s, b->cap);
        if (!b->s) rt_fatal("vk_dump: out of memory");
    }
    va_start(a, fmt);
    vsnprintf(b->s + b->n, (size_t)k + 1, fmt, a);
    va_end(a);
    b->n += (size_t)k;
}

// SPIR-V hash of a shader. Only a diagnostic capture exports the binary.
static uint64_t shader_hash(const GfxShader *s) {
    static struct { const GfxShader *s; uint64_t h; } tab[1024];
    static int n;
    if (!s) return 0;
    for (int i = 0; i < n; i++)
        if (tab[i].s == s) return tab[i].h;
    uint64_t words = 0, h = 0xcbf29ce484222325ull;
    const uint32_t *w = gfx_shader_spirv(s, &words);
    const uint8_t *b = (const uint8_t *)w;
    for (uint64_t i = 0; i < words * 4; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    if (!vk_rt03_timing) {
        char path[600];
        snprintf(path, sizeof path, "%s/sh_%016llx.spv", dir, (unsigned long long)h);
        FILE *f = fopen(path, "wb");
        if (f) fwrite(w, 4, (size_t)words, f), fclose(f);
    }
    if (n < 1024) tab[n].s = s, tab[n].h = h, n++;
    return h;
}

// This translated direct-light shader runs depth tests early and has a single return with no discard.
#define RT05_COMPOSITE_FS 0xf56c3234f86cdd83ull
#define RT05_NATIVE_CLASS_ZERO_FS 0x4ce3ef553340e9d5ull
#define RT05_CLASS_MODULATION_FS 0x3e4a8f8563a07311ull

enum { RT05_COVERAGE_SPARE_WORDS = 192 };

// Zero rejects the input. SIZE_MAX rejects a rewrite that exceeded the scratch buffer.
static size_t rt05_coverage_spirv(const uint32_t *source, size_t words, uint32_t *out, size_t capacity,
                                 unsigned coverage_kind) {
    enum {
        ENTRY_POINT = 15, EXECUTION_MODE = 16, TYPE_BOOL = 20, TYPE_INT = 21, TYPE_ARRAY = 29, TYPE_STRUCT = 30, TYPE_POINTER = 32,
        CONSTANT = 43, FUNCTION = 54, FUNCTION_END = 56, VARIABLE = 59, LOAD = 61, ACCESS_CHAIN = 65,
        DECORATE = 71, MEMBER_DECORATE = 72, EXTRACT = 81, CONVERT_F_TO_U = 109, BITCAST = 124,
        ADD = 128, MULTIPLY = 132, SELECT = 169, NOT_EQUAL = 171, UGREATER = 172,
        SHIFT_LEFT = 196, ATOMIC_UMIN = 237, ATOMIC_OR = 241,
        SELECTION_MERGE = 247,
        LABEL = 248, BRANCH = 249, BRANCH_CONDITIONAL = 250, RETURN = 253
    };
    enum { UINT = 1, FLOAT = 4, VEC4 = 5, INPUT_VEC4 = 53 };
    uint32_t bool_type = coverage_kind == VK_RT05_COVERED ? 106 : 96;
    enum {
        FRAG_COORD, MASK_ARRAY, MASK_BLOCK, MASK_PTR, WORD_PTR, MASK, ZERO, ONE, MARK, WIDTH, TWO, ONE_FLOAT_BITS,
        HEADER_PTR, HEADER, ENABLED, SET_PIXEL, FINISH, COORD, FLOAT_X, FLOAT_Y,
        X, Y, ROW, PIXEL, WORD, PIXEL_PTR, FLOAT_Z, DEPTH_BITS, DEPTH_KEY, OUTSIDE,
        CLASS_KEY, PREVIOUS, ADDED_IDS
    };
    enum { INPUT = 1, STORAGE_BUFFER = 12, BLOCK = 2, ARRAY_STRIDE = 6, BUILTIN = 11,
           BINDING = 33, DESCRIPTOR_SET = 34, OFFSET = 35, FRAG_COORD_BUILTIN = 15, DEPTH_REPLACING = 12 };
    if (words < 5 || source[0] != 0x07230203) return 0;
    if (capacity < 5) return SIZE_MAX;
    uint32_t base = source[3], coord = 0, input_vec4 = INPUT_VEC4, entry = 0;
    if (base > UINT32_MAX - ADDED_IDS) return 0;
    int class_mask = coverage_kind >= VK_RT05_UNVERIFIED_CLASS;
    int depth_key = coverage_kind == VK_RT05_UNVERIFIED_DEPTH;
    int modulation = coverage_kind == VK_RT05_CLASS_MODULATION;
    if (class_mask) input_vec4 = bool_type = 0;
    for (size_t i = 5; i < words;) {
        const uint32_t *op = source + i;
        uint32_t length = *op >> 16;
        if (!length || length > words - i) return 0;
        switch (*op & 0xffff) {
        case ENTRY_POINT:
            if (length < 4) return 0;
            if (class_mask) entry = op[2];
            break;
        case EXECUTION_MODE:
            if (length < 3) return 0;
            if (class_mask && op[2] == DEPTH_REPLACING) depth_key = 0;
            break;
        case TYPE_BOOL:
            if (length < 2) return 0;
            if (class_mask) bool_type = op[1];
            break;
        case TYPE_INT:
            if (length < 4) return 0;
            break;
        case TYPE_POINTER:
            if (length < 4) return 0;
            if (class_mask && op[2] == INPUT && op[3] == VEC4) input_vec4 = op[1];
            break;
        case DECORATE:
            if (length < 3) return 0;
            if (op[2] == BUILTIN) {
                if (length < 4) return 0;
                if (class_mask && op[3] == FRAG_COORD_BUILTIN) coord = op[1];
            }
            break;
        case FUNCTION:
            if (length < 5) return 0;
            break;
        }
        i += length;
    }
    if (class_mask && (!input_vec4 || !bool_type || !entry)) return 0;
    memcpy(out, source, 5 * sizeof *out);
    out[3] = base + ADDED_IDS;
    size_t n = 5;
#define ID(name) (base + (name))
#define RESERVE(count) do { if ((count) > capacity - n) return SIZE_MAX; } while (0)
#define EMIT(op, ...) do { \
        const uint32_t args[] = {__VA_ARGS__}; \
        RESERVE(1 + sizeof args / sizeof *args); \
        out[n++] = (uint32_t)(sizeof args / sizeof *args + 1) << 16 | (op); \
        memcpy(out + n, args, sizeof args); \
        n += sizeof args / sizeof *args; \
    } while (0)
    int in_entry = !class_mask, declared = 0;
    for (size_t i = 5; i < words;) {
        uint32_t length = source[i] >> 16;
        switch (source[i] & 0xffff) {
        case ENTRY_POINT:
            if (coord) break;
            if (length == UINT16_MAX) return 0;
            RESERVE(length + 1);
            memcpy(out + n, source + i, length * sizeof *out);
            out[n] += 1u << 16;
            n += length;
            out[n++] = ID(FRAG_COORD);
            i += length;
            continue;
        case TYPE_INT:
            if (source[i + 1] != UINT) break;
            if (!coord) EMIT(DECORATE, ID(FRAG_COORD), BUILTIN, FRAG_COORD_BUILTIN);
            EMIT(DECORATE, ID(MASK_ARRAY), ARRAY_STRIDE, sizeof(uint32_t));
            EMIT(DECORATE, ID(MASK_BLOCK), BLOCK);
            EMIT(MEMBER_DECORATE, ID(MASK_BLOCK), 0, OFFSET, 0);
            EMIT(DECORATE, ID(MASK), DESCRIPTOR_SET, 0);
            EMIT(DECORATE, ID(MASK), BINDING, VK_RT05_COVERAGE_BINDING);
            break;
        case FUNCTION:
            if (class_mask) in_entry = source[i + 2] == entry;
            if (declared) break;
            declared = 1;
            EMIT(TYPE_ARRAY, ID(MASK_ARRAY), UINT);
            EMIT(TYPE_STRUCT, ID(MASK_BLOCK), ID(MASK_ARRAY));
            EMIT(TYPE_POINTER, ID(MASK_PTR), STORAGE_BUFFER, ID(MASK_BLOCK));
            EMIT(TYPE_POINTER, ID(WORD_PTR), STORAGE_BUFFER, UINT);
            EMIT(CONSTANT, UINT, ID(ZERO), 0);
            EMIT(CONSTANT, UINT, ID(ONE), 1);
            EMIT(CONSTANT, UINT, ID(MARK), coverage_kind);
            EMIT(CONSTANT, UINT, ID(WIDTH), VK_RT05_COVERAGE_WIDTH);
            if (depth_key || modulation) {
                EMIT(CONSTANT, UINT, ID(TWO), 2);
                EMIT(CONSTANT, UINT, ID(ONE_FLOAT_BITS), 0x3f800000u);
            }
            if (!coord) EMIT(VARIABLE, input_vec4, ID(FRAG_COORD), INPUT);
            EMIT(VARIABLE, ID(MASK_PTR), ID(MASK), STORAGE_BUFFER);
            break;
        case FUNCTION_END:
            if (class_mask) in_entry = 0;
            break;
        case RETURN:
            if (!in_entry) break;
            // Word zero is the enable flag. Rejected composites bind the read-only zero buffer.
            EMIT(ACCESS_CHAIN, ID(WORD_PTR), ID(HEADER_PTR), ID(MASK), ID(ZERO), ID(ZERO));
            EMIT(LOAD, UINT, ID(HEADER), ID(HEADER_PTR));
            EMIT(NOT_EQUAL, bool_type, ID(ENABLED), ID(HEADER), ID(ZERO));
            EMIT(SELECTION_MERGE, ID(FINISH), 0);
            EMIT(BRANCH_CONDITIONAL, ID(ENABLED), ID(SET_PIXEL), ID(FINISH));
            EMIT(LABEL, ID(SET_PIXEL));
            EMIT(LOAD, VEC4, ID(COORD), coord ? coord : ID(FRAG_COORD));
            EMIT(EXTRACT, FLOAT, ID(FLOAT_X), ID(COORD), 0);
            EMIT(EXTRACT, FLOAT, ID(FLOAT_Y), ID(COORD), 1);
            EMIT(CONVERT_F_TO_U, UINT, ID(X), ID(FLOAT_X));
            EMIT(CONVERT_F_TO_U, UINT, ID(Y), ID(FLOAT_Y));
            EMIT(MULTIPLY, UINT, ID(ROW), ID(Y), ID(WIDTH));
            EMIT(ADD, UINT, ID(PIXEL), ID(ROW), ID(X));
            EMIT(ADD, UINT, ID(WORD), ID(PIXEL), ID(ONE));
            EMIT(ACCESS_CHAIN, ID(WORD_PTR), ID(PIXEL_PTR), ID(MASK), ID(ZERO), ID(WORD));
            if (depth_key || modulation) {
                // The exact modulation shader stores its binary multiplier in %81 before writing RGBA.
                if (modulation) EMIT(LOAD, FLOAT, ID(FLOAT_Z), 81);
                else EMIT(EXTRACT, FLOAT, ID(FLOAT_Z), ID(COORD), 2);
                EMIT(BITCAST, UINT, ID(DEPTH_BITS), ID(FLOAT_Z));
                EMIT(SHIFT_LEFT, UINT, ID(DEPTH_KEY), ID(DEPTH_BITS), ID(TWO));
                EMIT(UGREATER, bool_type, ID(OUTSIDE), ID(DEPTH_BITS), ID(ONE_FLOAT_BITS));
                EMIT(SELECT, UINT, ID(CLASS_KEY), ID(OUTSIDE), ID(ZERO), ID(DEPTH_KEY));
                EMIT(ATOMIC_UMIN, UINT, ID(PREVIOUS), ID(PIXEL_PTR), ID(ONE), ID(ZERO), ID(CLASS_KEY));
            } else if (class_mask) {
                EMIT(ATOMIC_UMIN, UINT, ID(PREVIOUS), ID(PIXEL_PTR), ID(ONE), ID(ZERO), ID(ZERO));
            } else {
                // Set separate composite bits without ordering their fragment stores.
                EMIT(ATOMIC_OR, UINT, ID(PREVIOUS), ID(PIXEL_PTR), ID(ONE), ID(ZERO), ID(MARK));
            }
            EMIT(BRANCH, ID(FINISH));
            EMIT(LABEL, ID(FINISH));
            break;
        }
        RESERVE(length);
        memcpy(out + n, source + i, length * sizeof *out);
        n += length;
        i += length;
    }
#undef EMIT
#undef RESERVE
#undef ID
    return n;
}

const GfxShader *vk_rt05_coverage_shader(const GfxShader *fs, int *kind) {
    static const GfxShader *variants[2];
    if (!vk_ctx()->has_fragment_stores) return NULL;
    uint64_t hash = shader_hash(fs);
    if (hash == RT05_COMPOSITE_FS) *kind = VK_RT05_COVERED;
    else if (hash == RT05_NATIVE_CLASS_ZERO_FS) *kind = VK_RT05_REPLACED;
    else return NULL;
    const GfxShader **variant = &variants[*kind - 1];
    if (*variant) return *variant;
    uint64_t words = 0;
    const uint32_t *source = gfx_shader_spirv(fs, &words);
    // The exact shader hash above fixes the types, interface and return that the patch uses.
    if (words > SIZE_MAX / sizeof(uint32_t) - RT05_COVERAGE_SPARE_WORDS) return NULL;
    size_t capacity = (size_t)words + RT05_COVERAGE_SPARE_WORDS;
    uint32_t *module = malloc(capacity * sizeof *module);
    if (!module) return NULL;
    size_t size = rt05_coverage_spirv(source, (size_t)words, module, capacity, (unsigned)*kind);
    if (size && size != SIZE_MAX) *variant = gfx_shader_coverage_variant(fs, module, size, VK_RT05_COVERAGE_BINDING);
    free(module);
    return *variant;
}

static void rt05_class_patch_full(void);

const GfxShader *vk_rt05_class_shader(const GfxShader *fs, int kind) {
    static struct { const GfxShader *source, *variant; int kind, full; } cache[128];
    static unsigned count;
    if (!fs || !vk_ctx()->has_fragment_stores) return NULL;
    unsigned slot = 0;
    for (; slot < count; slot++)
        if (cache[slot].source == fs && cache[slot].kind == kind) break;
    if (slot == count) {
        if (count == sizeof cache / sizeof cache[0]) return NULL;
        uint64_t words = 0;
        const uint32_t *source = gfx_shader_spirv(fs, &words);
        if (words > SIZE_MAX / sizeof(uint32_t) - RT05_COVERAGE_SPARE_WORDS) return NULL;
        size_t capacity = (size_t)words + RT05_COVERAGE_SPARE_WORDS;
        uint32_t *module = malloc(capacity * sizeof *module);
        if (!module) return NULL;
        size_t size = rt05_coverage_spirv(source, (size_t)words, module, capacity, (unsigned)kind);
        int full = size == SIZE_MAX;
        const GfxShader *variant = size && !full ? gfx_shader_coverage_variant(fs, module, size, VK_RT05_COVERAGE_BINDING) : NULL;
        free(module);
        cache[count++] = (typeof(cache[0])){fs, variant, kind, full};
    }
    // An uninstrumented class writer leaves this capture on native lighting.
    if (cache[slot].full && vk_dump_geometry_active()) rt05_class_patch_full();
    return cache[slot].variant;
}

// Per pass: distinct pipeline + texture sets, draws, 3D textures to copy at its end.
typedef struct { VkPipeline p; uint64_t th; int draws; char *text; } Ent;
static Ent ents[MAX_ENTS];
static int nents, ents_over, pass_draws;
typedef struct { VkImage image; VkFormat format; uint32_t w, h, d; int id, is2d; } Lut;
static Lut luts[MAX_LUTS];          // queued for the next pass end or dispatch
static int nluts;
static VkImage luts_done[MAX_LUTS];
static int nluts_done;

static void queue_lut(const VkTexImage *t, int id) {
    if (frame_now() != dump_frame) return;
    for (int i = 0; i < nluts_done; i++)
        if (luts_done[i] == t->image) return;
    if (nluts_done == MAX_LUTS) return;
    luts_done[nluts_done++] = t->image;
    luts[nluts++] = (Lut){t->image, t->format, t->width, t->height, t->type == VK_IMAGE_TYPE_3D ? t->depth : 1, id,
                          t->type != VK_IMAGE_TYPE_3D};
}

// The uncompressed format of a BC format's block size, UNDEFINED for other formats: a BC texture is dumped as its raw
// blocks (one texel per block), which shows at least whether it was ever written.
static VkFormat block_format(VkFormat f) {
    if (f == VK_FORMAT_BC4_UNORM_BLOCK || f == VK_FORMAT_BC4_SNORM_BLOCK ||
        (f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_BC1_RGBA_SRGB_BLOCK))
        return VK_FORMAT_R32G32_UINT;
    if (f >= VK_FORMAT_BC2_UNORM_BLOCK && f <= VK_FORMAT_BC7_SRGB_BLOCK) return VK_FORMAT_R32G32B32A32_UINT;
    return VK_FORMAT_UNDEFINED;
}

static void flush_luts(VkExec *ex, int n) {
    char fn[16];
    for (int i = 0; i < nluts; i++) {
        const Lut *l = &luts[i];
        char name[160];
        VkFormat bf = block_format(l->format);
        snprintf(name, sizeof name, "pass_%04d_%s%d_%ux%ux%u_%d_%s%s", n, l->is2d ? "tex" : "lut", l->id, l->w, l->h, l->d,
                 (int)l->format, fmt_name(l->format, fn), bf ? "_blocks" : "");
        const char *why = bf ? copy_region(ex, l->image, bf, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 0,
                                           (VkExtent3D){l->w, l->h, l->d}, (l->w + 3) / 4, (l->h + 3) / 4, l->d, name)
                             : copy_out(ex, l->image, l->format, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, l->w, l->h, l->d, name);
        fprintf(passes_f, "  %s tex %d -> %s.png%s%s\n", l->is2d ? "2D" : "3D", l->id, name, why ? " skipped: " : "",
                why ? why : "");
    }
    nluts = 0;
}

static int nvn_stage(int gfx_stage) { return gfx_stage == GFX_STAGE_VS ? 0 : gfx_stage == GFX_STAGE_FS ? 1 : 5; }

static const char *decl_type(uint16_t t, char tmp[24]) {
    static const char *base[] = {"?", "1D", "buffer", "2D", "3D", "cube"};
    snprintf(tmp, 24, "%s%s%s%s", base[(t & 0xff) < 6 ? t & 0xff : 0], t & 0x100 ? "Array" : "", t & 0x200 ? "MS" : "",
             t & 0x400 ? "Shadow" : "");
    return tmp;
}

static const char *wrap_name(int w) {
    static const char *n[] = {"clamp", "repeat", "mirror_clamp", "mirror_clamp_edge", "mirror_clamp_border",
                              "clamp_border", "mirrored_repeat", "clamp_edge"};
    return w >= 0 && w < 8 ? n[w] : "?";
}

static uint64_t handle_of(const VkExec *ex, int st, int slot, int img) {
    if (img) return slot >= 0 && slot < 32 ? ex->img[st][slot] : 0;
    return slot >= 0 && slot < 128 ? ex->tex[st][slot] : 0;
}

// The textures, images and samplers of info's bindings; 3D textures are queued for a copy.
static void describe_bindings(Str *b, const VkExec *ex, const VkPipeInfo *info) {
    static const char *stn[6] = {"vs", "fs", "?", "?", "?", "cs"};
    for (uint32_t i = 0; i < info->n_bindings; i++) {
        const VkPipeBinding *bd = &info->bindings[i];
        const GfxShaderRes *r = bd->res;
        if (r && bd->kind == GFX_RES_SSBO) {   // where the address lives (c0: the stage's NVN slot table) and the stage's slots
            int st = nvn_stage(bd->stage);
            sp(b, "    %s ssbo at c%d+%#x%s, bound:", stn[st], r->cbuf_slot, r->handle * 4, r->flags & 1 ? " written" : "");
            for (int k = 0; k < 16; k++)
                if (ex->ssbo[st][k].addr)
                    sp(b, " %d=%#llx+%#llx", k, (unsigned long long)ex->ssbo[st][k].addr, (unsigned long long)ex->ssbo[st][k].size);
            sp(b, "\n");
            continue;
        }
        if (r && bd->kind == GFX_RES_UBO && dump_ubo && r->slot >= 3 && r->slot - 3 < 18) {
            int st = nvn_stage(bd->stage);
            const p_bind_buf *u = &ex->ubo[st][r->slot - 3];
            VkMemSpan ms;
            sp(b, "    %s ubo c%d addr %#llx size %#llx", stn[st], r->slot, (unsigned long long)u->addr, (unsigned long long)u->size);
            if (u->addr && vk_mem_resolve(u->addr, 1, &ms)) {
                uint64_t n = u->size && u->size < ms.avail ? u->size : ms.avail;
                const float *f = (const float *)(uintptr_t)u->addr;
                for (uint64_t k = 0; k < (uint64_t)dump_ubo && (k + 1) * 16 <= n; k++)
                    sp(b, "%s[%llu] %g %g %g %g", k % 4 ? " " : "\n      ", (unsigned long long)k, f[4 * k], f[4 * k + 1],
                       f[4 * k + 2], f[4 * k + 3]);
            } else {
                sp(b, " (not mapped)");
            }
            sp(b, "\n");
            continue;
        }
        if (!r || (bd->kind != GFX_RES_TEX && bd->kind != GFX_RES_IMG)) continue;
        int st = nvn_stage(bd->stage), img = bd->kind == GFX_RES_IMG;
        char dt[24], fn[16];
        if (bd->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || bd->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
            sp(b, "    %s %s slot %d: buffer texture (zero view bound)\n", stn[st], img ? "img" : "tex", r->slot);
            continue;
        }
        for (uint32_t k = 0; k < (bd->count ? bd->count : 1u); k++) {
            int slot = r->slot + (int)k;
            uint64_t h = handle_of(ex, st, slot, img);
            sp(b, "    %s %s slot %d decl %s%s: ", stn[st], img ? "img" : "tex", slot, decl_type(r->type, dt),
               img && (r->flags & 4) ? " store" : "");
            if (!h) { sp(b, "no handle (dummy)\n"); continue; }
            view_t v;
            int hv = 0;
            const VkTexImage *t = vk_texture_by_id(NVN_HANDLE_TEX(h), &v, &hv);
            if (!t) { sp(b, "tex %d unresolved (dummy)\n", NVN_HANDLE_TEX(h)); continue; }
            static const char *vt[] = {"1D", "2D", "3D", "cube", "1DArray", "2DArray", "cubeArray"};
            sp(b, "tex %d %s(%d) %ux%ux%u levels %u layers %u image %s", NVN_HANDLE_TEX(h), fmt_name(t->format, fn),
               (int)t->format, t->width, t->height, t->depth, t->levels, t->layers,
               t->view_type <= 6 ? vt[t->view_type] : "?");
            if (hv && v.set_format) sp(b, " view-nvn-fmt %#x", v.format);
            if (hv && v.set_levels) sp(b, " view-levels %u+%u", v.base_level, v.nlevels);
            if (hv && v.set_layers) sp(b, " view-layers %u+%u", v.min_layer, v.nlayers);
            samp_par s;
            if (img) {
                // storage image: no sampler
            } else if (r->separate) {
                sp(b, " | separate sampler (not replayed: default sampler)");
            } else if (vk_sampler_params(NVN_HANDLE_SAMP(h), &s)) {
                static const char *minn[] = {"N", "L", "N_mipN", "L_mipN", "N_mipL", "L_mipL"};
                int mf = s.minf;
                sp(b, " | samp %d: mag %s min %s (vk min %s mip %s) wrap %s/%s/%s aniso %g lod %g..%g bias %g%s",
                   NVN_HANDLE_SAMP(h), s.magf == 1 ? "L" : "N", mf < 6 ? minn[mf] : "?",
                   mf == 1 || mf == 3 || mf == 5 ? "L" : "N", mf <= 1 ? "none" : mf >= 4 ? "L" : "N",
                   wrap_name(s.ws), wrap_name(s.wt), wrap_name(s.wr), s.aniso, s.lod_min, s.lod_max, s.lod_bias,
                   s.cmp_mode ? " compare" : "");
            } else {
                sp(b, " | samp %d empty (default sampler)", NVN_HANDLE_SAMP(h));
            }
            uint32_t ups;
            int last, wr;
            vk_texture_debug(t, &ups, &last, &wr);
            sp(b, " | addr %#llx mirrored %d gpu_owned %d bound %d uploads %u last-check %d written-since %d",
               (unsigned long long)t->addr, t->mirrored, t->gpu_owned, t->bound, ups, last, wr);
            uint8_t ssw[4] = {0};
            vk_texture_slot_swz(NVN_HANDLE_TEX(h), ssw);
            sp(b, " | swz image %u%u%u%u slot %u%u%u%u", t->swz[0], t->swz[1], t->swz[2], t->swz[3], ssw[0], ssw[1], ssw[2],
               ssw[3]);
            if (hv && v.set_swizzle) sp(b, " view %u%u%u%u", v.swz[0], v.swz[1], v.swz[2], v.swz[3]);
            sp(b, "\n");
            int wanted = 0;
            for (int k = 0; k < nwant_tex; k++)
                wanted |= want_tex[k][1] ? want_tex[k][0] == t->width && want_tex[k][1] == t->height
                                         : want_tex[k][0] == (uint32_t)NVN_HANDLE_TEX(h);
            if (t->type == VK_IMAGE_TYPE_3D) queue_lut(t, NVN_HANDLE_TEX(h));
            else if (wanted && t->type == VK_IMAGE_TYPE_2D && t->samples == 1) queue_lut(t, NVN_HANDLE_TEX(h));
            else if (!img && t->type == VK_IMAGE_TYPE_2D && t->samples == 1 && (uint64_t)t->width * t->height <= TEX2D_CAP &&
                     (t->format == VK_FORMAT_R8_UNORM || t->format == VK_FORMAT_R8G8_UNORM ||
                      t->format == VK_FORMAT_R8G8B8A8_UNORM || t->format == VK_FORMAT_R8G8B8A8_SRGB ||
                      t->format == VK_FORMAT_B8G8R8A8_UNORM || t->format == VK_FORMAT_B8G8R8A8_SRGB))
                queue_lut(t, NVN_HANDLE_TEX(h));
        }
    }
}

static uint64_t bindings_hash(const VkExec *ex, const VkPipeInfo *info) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t i = 0; i < info->n_bindings; i++) {
        const VkPipeBinding *bd = &info->bindings[i];
        if (bd->res && bd->kind == GFX_RES_SSBO) {
            int st = nvn_stage(bd->stage), slot = bd->res->slot;
            if (slot >= 0 && slot < 16) h = (h ^ ex->ssbo[st][slot].addr) * 0x100000001b3ull;
            continue;
        }
        if (!bd->res || (bd->kind != GFX_RES_TEX && bd->kind != GFX_RES_IMG)) continue;
        for (uint32_t k = 0; k < (bd->count ? bd->count : 1u); k++)
            h = (h ^ handle_of(ex, nvn_stage(bd->stage), bd->res->slot + (int)k, bd->kind == GFX_RES_IMG)) * 0x100000001b3ull;
    }
    return h;
}

// A diagnostic takes the same depth inputs and c4 bytes as the lighting draws. Reject ambiguous passes.
static struct {
    const VkTexImage *device, *linear;
    VkDescriptorBufferInfo mode;
    float c4[45 * 4];
    int valid, invalid;
} rt03_light;

static struct {
    VkImage scene, device, linear;
    VkImage raster, class_input, material_ready;
    const VkTexImage *depth[2];
    VkImageView shadow;
    VkExecTarget material;
    const VkTexImage *classes;
    uint64_t class_fence, class_token, class_mask_fence;
    int class_slot, class_rewritten, class_green_written, class_patch_full;
    const VkTexImage *guides[3];
    VkDescriptorBufferInfo filter_lighting, filter_camera;
    float c4[45 * 4];
    uint64_t fence;
    int last_filter, sampled, depth_invalid;
} rt03_frame;

static const VkTexImage *rt05_bound_texture(VkExec *ex, int stage, int slot, unsigned channels, samp_par *sampler) {
    VkDescriptorImageInfo descriptor;
    uint32_t mapping;
    const VkTexImage *image = vk_exec_bound_sampled_locked(ex, stage, slot, &descriptor, &mapping);
    if (!image || image->gone || descriptor.imageLayout != VK_IMAGE_LAYOUT_GENERAL || image->levels != 1) return NULL;
    for (unsigned i = 0; i < channels; i++)
        if ((uint8_t)(mapping >> (8 * i)) != NVN_TEXTURE_SWIZZLE_R + i) return NULL;
    int id = NVN_HANDLE_SAMP(ex->tex[nvn_stage(stage)][slot]);
    if (sampler && !vk_sampler_bound_params_locked(id, descriptor.sampler, sampler)) return NULL;
    return image;
}

static const VkTexImage *rt03_texture_input(VkExec *ex, int slot, VkFormat format, uint32_t width,
                                           uint32_t height, unsigned channels, samp_par *sampler) {
    uint64_t texture = ex->tex[nvn_stage(GFX_STAGE_FS)][slot];
    int has_view = 0;
    const VkTexImage *t;
    if (vk_rt05_shadows) {
        vk_texture_lock();
        t = rt05_bound_texture(ex, GFX_STAGE_FS, slot, channels, sampler);
        vk_texture_unlock();
    } else {
        t = vk_texture_by_id(NVN_HANDLE_TEX(texture), NULL, &has_view);
        if (sampler && !vk_sampler_params(NVN_HANDLE_SAMP(texture), sampler)) return NULL;
    }
    if (!t || has_view || t->format != format || t->width != width || t->height != height || t->samples != 1 ||
        t->type != VK_IMAGE_TYPE_2D || t->layers != 1 || !(t->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
        t->image == ex->depth.image)
        return VK_NULL_HANDLE;
    for (uint32_t i = 0; i < 8; i++)
        if (t->image == ex->color[i].image) return VK_NULL_HANDLE;
    return t;
}

static int rt03_sun_contract(VkExec *ex, const uint8_t *camera) {
    const uint8_t *light_block = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 9, 6 * 16, 1);
    if (!light_block) return 0;
    float cascade[4], light[8];
    memcpy(cascade, camera + 44 * 16, sizeof cascade);
    memcpy(light, light_block + 4 * 16, sizeof light);
    if (!(fmaxf(light[4], fmaxf(light[5], light[6])) > 0)) return 0;
    float alignment = 0, cascade_length = 0, light_length = 0;
    for (unsigned i = 0; i < 3; i++) {
        alignment += cascade[i] * light[i];
        cascade_length += cascade[i] * cascade[i];
        light_length += light[i] * light[i];
    }
    return alignment > .9998f * sqrtf(cascade_length * light_length);
}

static int rt05_fullscreen_producer(const VkExec *ex, const VkPipeState *state, VkViewport viewport) {
    if (state->raster_discard || state->prim != NVN_DRAW_PRIMITIVE_TRIANGLES || state->prim_restart || state->samples != 1 ||
        state->poly.mode != NVN_POLYGON_MODE_FILL || state->poly.cull != NVN_FACE_BACK ||
        state->poly.front != NVN_FRONT_FACE_CCW || state->poly.offset_en || vk_pipeline_volume_bias(state) ||
        state->color.alpha_func != NVN_ALPHA_FUNC_ALWAYS || state->ms.a2c ||
        viewport.x || viewport.y != ex->pass_h || viewport.width != ex->pass_w || viewport.height != -(float)ex->pass_h ||
        viewport.minDepth != 0 || viewport.maxDepth != 1)
        return 0;
    VkRect2D scissor = vk_exec_scissor(ex);
    return !scissor.offset.x && !scissor.offset.y && scissor.extent.width == ex->pass_w && scissor.extent.height == ex->pass_h;
}

static int rt05_sunlight_target(const VkExecTarget *target) {
    return target->image && target->width == 800 && target->height == 448 && !target->level && !target->base_layer &&
           target->layers == 1 && target->view_type == VK_IMAGE_VIEW_TYPE_2D && target->samples == 1;
}

static int rt05_sunlight_producer(const VkExec *ex, const VkPipeState *state, VkViewport viewport,
                                  const p_draw_idx *packet, uint64_t fragment) {
    uint64_t vertex = fragment == 0xdb4505863f537878ull ? 0x59b16ee94b9f8f7bull : 0x658299dc62ca1bb1ull;
    // The private image replaces the sampled sunlight at its native extent.
    return rt05_sunlight_target(&ex->color[0]) && packet && packet->count == 6 && packet->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT && packet->instances == 1 &&
           rt05_fullscreen_producer(ex, state, viewport) && shader_hash(state->vs) == vertex &&
           (vk_pipeline_target_wmask(state, 0) & 8) && !(state->color.blend_en & 1) &&
           state->color.logic_op == NVN_LOGIC_OP_COPY && ex->depth.format == VK_FORMAT_D16_UNORM &&
           state->ds.dt && !state->ds.dw && state->ds.df == NVN_DEPTH_FUNC_EQUAL && !state->ds.st;
}

// The depth downsample must sample the current G-buffer material plane.
static void rt05_class_binding(VkExec *ex, const VkPipeState *state, VkViewport viewport, const p_draw_idx *packet) {
    if (!rt03_frame.classes || ex->fence != rt03_frame.class_fence ||
        ex->pass_w != 800 || ex->pass_h != 448 || ex->color[7].format != VK_FORMAT_R32_SFLOAT ||
        shader_hash(state->fs) != 0xab5dc86e95207e85ull) return;
    rt03_frame.class_token = 0;
    // The class swizzle is sampled by a depth-only downsample with color writes disabled.
    if (!packet || packet->count != 6 || packet->itype != NVN_INDEX_TYPE_UNSIGNED_BYTE || packet->instances != 350 ||
        !rt05_fullscreen_producer(ex, state, viewport) || shader_hash(state->vs) != 0xe5b7b53fff4c5a9bull ||
        ex->depth.format != VK_FORMAT_D16_UNORM || !state->ds.dt || !state->ds.dw ||
        state->ds.df != NVN_DEPTH_FUNC_ALWAYS || state->ds.st) return;
    vk_texture_lock();
    // The native downsample decodes material from sampled red. RT05 also reads the physical green motion class.
    const VkTexImage *image = rt05_bound_texture(ex, GFX_STAGE_FS, 0, 1, NULL);
    int slot = NVN_HANDLE_TEX(ex->tex[NVN_SHADER_STAGE_FRAGMENT][0]);
    if (image == rt03_frame.classes && rt05_bound_texture(ex, GFX_STAGE_VS, 0, 1, NULL) == image) {
        rt03_frame.class_slot = slot;
        rt03_frame.class_token = vk_texture_slot_token(slot);
    }
    vk_texture_unlock();
}

static VkImageView rt05_class_view(const VkExec *ex) {
    if (!rt03_frame.class_token || ex->fence != rt03_frame.class_fence) return VK_NULL_HANDLE;
    const VkTexImage *image = rt03_frame.classes;
    vk_texture_lock();
    int valid = image && vk_texture_slot_token(rt03_frame.class_slot) == rt03_frame.class_token &&
                vk_texture_cached_slot_locked(rt03_frame.class_slot) == image && !image->gone;
    VkImageView view = valid ? vk_exec_target_view(image, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
    vk_texture_unlock();
    return view;
}

static void rt05_material_draw(VkExec *ex, const VkPipeState *state, VkViewport viewport, const p_draw_idx *packet) {
    if (!vk_rt03_ready || !ex->depth.image || ex->fence != rt03_frame.fence ||
        ex->pass_w != 1600 || ex->pass_h != 896 || ex->color[0].image != rt03_frame.scene ||
        ex->depth.format != VK_FORMAT_D16_UNORM || !ex->depth.img || ex->depth.level || ex->depth.base_layer ||
        ex->depth.samples != 1 || ex->depth.layers != 1 ||
        !packet || packet->count != 6 || packet->itype != NVN_INDEX_TYPE_UNSIGNED_BYTE || packet->instances != 350 ||
        shader_hash(state->vs) != 0x5c304d92ccd2171bull || shader_hash(state->fs) != 0xc8ed0d19ffcee313ull ||
        !rt05_fullscreen_producer(ex, state, viewport) || vk_pipeline_target_wmask(state, 0) ||
        !state->ds.dt || !state->ds.dw || state->ds.df != NVN_DEPTH_FUNC_ALWAYS || state->ds.st)
        return;

    vk_texture_lock();
    const VkTexImage *source = rt05_bound_texture(ex, GFX_STAGE_FS, 0, 1, NULL);
    if (source && !source->gone && source->format == VK_FORMAT_R8G8B8A8_UNORM &&
        source->width == 1600 && source->height == 896 && source->levels == 1 && source->layers == 1 &&
        (!rt03_frame.classes || source == rt03_frame.classes) &&
        rt05_bound_texture(ex, GFX_STAGE_VS, 0, 1, NULL) == source)
        rt03_frame.material_ready = ex->depth.image;
    vk_texture_unlock();
}

static void rt05_filter_write(const VkExec *ex, VkImage image, int writes_alpha, int replaces_scene_rgb) {
    if (!vk_rt05_shadows || !image) return;
    int depth = image == rt03_frame.linear || image == rt03_frame.device;
    if (depth && !rt03_frame.fence) rt03_frame.depth_invalid = 1;
    if (ex->fence != rt03_frame.fence) return;
    // The covered contribution can survive later additive lights, but a replacement invalidates contact coverage.
    if (replaces_scene_rgb && image == rt03_frame.scene) rt03_frame.material = (VkExecTarget){0};
    if (!rt03_frame.raster) return;
    if (image == rt03_frame.material_ready) {
        rt03_frame.material_ready = VK_NULL_HANDLE;
        rt03_frame.material = (VkExecTarget){0};
    }
    // A guide write can retire the later contact correction without undoing the completed composite.
    if (rt03_frame.material.img) {
        for (unsigned i = 0; i < 3; i++) {
            if (rt03_frame.guides[i] && image == rt03_frame.guides[i]->image) {
                rt03_frame.material = (VkExecTarget){0};
                break;
            }
        }
    }
    // Sunlight supplies alpha first. The remaining channels become final at the RGB filter.
    int raster = image == rt03_frame.raster && (writes_alpha || rt03_frame.last_filter || vk_rt03_ready);
    int classes = image == rt03_frame.class_input && vk_rt03_ready;
    if (!depth && !raster && !classes) return;
    rt03_frame.last_filter = 0;
    vk_rt03_ready = 0;
    rt03_frame.raster = VK_NULL_HANDLE;
    rt03_frame.shadow = VK_NULL_HANDLE;
    rt03_frame.material = (VkExecTarget){0};
}

static int rt05_linear_depth_producer(const VkPipeState *state) {
    if (state->ds.df != NVN_DEPTH_FUNC_LEQUAL) return 0;

    // These depth-tested producers encode view Z in target 7. The ray shader rejects mismatched pixels.
    static const uint64_t shaders[][2] = {
        {0x8c171ee866c4152bull, 0x7b7d07cd75b9c324ull},
        {0x5212dec89c4a4a7full, 0x1d8b7d0b59fbc0aaull},
        {0x55ecd01c172a94b6ull, 0x53bfe59f4a322ebfull},
        {0x78b40585a24076e4ull, 0x1d8b7d0b59fbc0aaull},
        {0xd7413ed55996b234ull, 0xce84eeb81f18e617ull},
    };
    uint64_t vs = shader_hash(state->vs), fs = shader_hash(state->fs);
    for (unsigned i = 0; i < sizeof shaders / sizeof shaders[0]; i++)
        if (vs == shaders[i][0] && fs == shaders[i][1]) return 1;
    return 0;
}

static int rt05_disjoint_material(VkExec *ex, const VkPipeState *state, VkViewport viewport) {
    const VkExecTarget *d = &ex->depth, *m = &rt03_frame.material;
    if (d->image != m->image || d->level != m->level || d->base_layer != m->base_layer || d->layers != m->layers ||
        d->format != VK_FORMAT_D16_UNORM || d->samples != 1 || state->samples != 1 ||
        !state->ds.dt || state->ds.dw || state->ds.df != NVN_DEPTH_FUNC_EQUAL || state->ds.st ||
        !state->depth_minus_w || state->poly.offset_en || viewport.minDepth != 0 || viewport.maxDepth != 1)
        return 0;

    // These native fullscreen composites encode c11[25].x into the same D16 class grid.
    // Their fragment shaders test that depth early. A nonzero class cannot touch the admitted class-zero pixels.
    uint64_t vs = shader_hash(state->vs), fs = shader_hash(state->fs);
    switch (vs) {
    case 0xffade771bd23a92bull:
        if (fs != 0x359471aab3ebf813ull && fs != 0x97f2233545068749ull) return 0;
        break;
    case 0xd9912cbe6b3033b7ull:
        if (fs != 0xd9c53e5912379acdull) return 0;
        break;
    case 0x66db7195432acf62ull:
        if (fs != 0x35f377f821a4dfbbull && fs != 0xb02520796be7c545ull && fs != 0x8bf1c3e33a0aab1cull &&
            fs != 0x2219ba0cf1da999cull && fs != 0x5dbe889de9c7adccull && fs != 0x381ac14060e9617dull)
            return 0;
        break;
    default:
        return 0;
    }
    const uint8_t *c4 = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 4, 148 * 16, 0);
    const uint8_t *c11 = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 11, 26 * 16, 0);
    if (!c4 || !c11) return 0;
    float offset, material;
    memcpy(&offset, c4 + 147 * 16 + 8, sizeof offset);
    memcpy(&material, c11 + 25 * 16, sizeof material);
    return offset == .5f && material >= 1 && material < 256;
}

int vk_rt05_replaces_rgb(const VkPipeState *state, unsigned target, uint32_t mask) {
    const blend_st *blend = &state->blend[target];
    int additive = (state->color.blend_en & (1u << target)) && state->color.logic_op == NVN_LOGIC_OP_COPY &&
                   blend->dst_rgb == NVN_BLEND_FUNC_ONE && blend->eq_rgb == NVN_BLEND_EQUATION_ADD;
    return (mask & 7) && !additive && !state->raster_discard;
}

static void rt05_draw_writes(VkExec *ex, const VkPipeState *state,
                             int gbuffer_depth_update, VkViewport viewport, int measured_replacement) {
    for (unsigned i = 0; i < ex->pass_ncolor; ++i) {
        if (!ex->color[i].image || (gbuffer_depth_update && i == 7)) continue;
        uint32_t mask = vk_pipeline_target_wmask(state, (int)i);
        if (!mask) continue;
        int replaces_rgb = vk_rt05_replaces_rgb(state, i, mask);
        if (replaces_rgb && !i && vk_rt05_scene_mask_pending(ex) &&
            (measured_replacement || rt05_disjoint_material(ex, state, viewport)))
            replaces_rgb = 0;
        rt05_filter_write(ex, ex->color[i].image, (mask & 8) != 0, replaces_rgb);
    }
    if (!gbuffer_depth_update && state->ds.dt && state->ds.dw) rt05_filter_write(ex, ex->depth.image, 0, 0);
}

static void rt03_lighting_draw(VkExec *ex, const VkPipeState *state, VkViewport viewport, const p_draw_idx *packet) {
    if (vk_rt05_shadows) {
        rt05_class_binding(ex, state, viewport, packet);
        rt05_material_draw(ex, state, viewport, packet);
    }
    if (rt03_frame.material.img && ex->depth.image == rt03_frame.material.image && state->ds.dw)
        rt03_frame.material = (VkExecTarget){0};
    if (ex->pass_w == 800 && ex->pass_h == 448 && ex->pass_ncolor == 1 &&
        ex->color[0].image == rt03_frame.raster && rt03_frame.fence == ex->fence && !vk_rt03_ready) {
        int override = 0;
        const VkTexImage *source = vk_rt05_shadows ?
            rt03_texture_input(ex, 0, VK_FORMAT_R8G8B8A8_UNORM, 400, 224, 3, NULL) :
            vk_texture_by_id(NVN_HANDLE_TEX(ex->tex[nvn_stage(GFX_STAGE_FS)][0]), NULL, &override);
        // The final filter updates RGB and retains the raster alpha from the preceding pass.
        int writes = !vk_rt05_shadows || (rt05_sunlight_target(&ex->color[0]) && packet &&
            packet->count == 3 && packet->instances == 1 && rt05_fullscreen_producer(ex, state, viewport) &&
            shader_hash(state->vs) == 0x42ee118250f86761ull && vk_pipeline_target_wmask(state, 0) == 7 &&
            !(state->color.blend_en & 1) && state->color.logic_op == NVN_LOGIC_OP_COPY && !state->ds.dt && !state->ds.st);
        rt03_frame.last_filter = pass_draws == 1 && writes && shader_hash(state->fs) == 0xdf84611abe1df0aaull &&
                                 source && !override && source->format == VK_FORMAT_R8G8B8A8_UNORM &&
                                 source->width == 400 && source->height == 224;
    }
    if (ex->pass_w != 800 || ex->pass_h != 448 || ex->pass_ncolor != 8 ||
        ex->color[0].format != VK_FORMAT_R8G8B8A8_UNORM || rt03_light.invalid)
        return;
    uint64_t fs = shader_hash(state->fs);
    int known = fs == 0x7ea5ea0fe00fa2a2ull || fs == 0xdb4505863f537878ull || fs == 0xbfc6ac5af20e4579ull;
    if (vk_rt05_shadows && known && !rt05_sunlight_producer(ex, state, viewport, packet, fs)) {
        rt03_light.invalid = 1;
        return;
    }
    const uint8_t *block = known && ex->ubo[nvn_stage(GFX_STAGE_FS)][1].size == 0x940 ?
                           vk_exec_bound_uniform(ex, GFX_STAGE_FS, 4, sizeof rt03_light.c4, 0) : NULL;
    if (block && !rt03_sun_contract(ex, block)) {
        rt03_light.invalid = 1;
        rt_log("rt03: unverified sunlight parameters, keeping raster lighting");
        return;
    }
    VkDescriptorBufferInfo mode = vk_exec_uniform_descriptor(ex, GFX_STAGE_FS, 13, 4 * 16);
    const VkTexImage *d = block && mode.buffer ? rt03_texture_input(ex, 7, VK_FORMAT_D32_SFLOAT, 1600, 896, 1, NULL) : NULL;
    // This native material draw reads device depth only. Keep the linear depth already proved by this pass.
    const VkTexImage *l = NULL;
    if (d) {
        l = vk_rt05_shadows && fs == 0xdb4505863f537878ull ? rt03_light.linear :
            rt03_texture_input(ex, 4, VK_FORMAT_R32_SFLOAT, 1600, 896, 1, NULL);
    }
    if (!l || (rt03_light.valid && (rt03_light.device != d || rt03_light.linear != l ||
                                   rt03_light.mode.buffer != mode.buffer || rt03_light.mode.offset != mode.offset ||
                                   memcmp(rt03_light.c4, block, sizeof rt03_light.c4)))) {
        rt03_light.invalid = 1;
        return;
    }
    rt03_light.valid = 1;
    rt03_light.device = d;
    rt03_light.linear = l;
    rt03_light.mode = mode;
    memcpy(rt03_light.c4, block, sizeof rt03_light.c4);
}

static void rt05_export(VkExec *ex, VkImage image, VkFormat format, unsigned w, unsigned h, const char *signal) {
    char name[64];
    snprintf(name, sizeof name, "%s-%02u-%s", vk_rt06_ambient ? "rt06" : "rt05", rt04_step, signal);
    const char *why = image ? copy_out(ex, image, format, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, w, h, 1, name) : "no image";
    if (why) rt_log("rt05: %s export failed: %s", name, why);
}

static int rt03_scene_view(const VkExecTarget *target) {
    // RT05 history keys the scene by image, so every consumer must address the same color subresource.
    return !vk_rt05_shadows || (target->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
        target->width == 1600 && target->height == 896 && target->samples == 1 &&
        !target->level && !target->base_layer && target->layers == 1 && !target->is3d && !target->blocks &&
        target->view_type == VK_IMAGE_VIEW_TYPE_2D);
}

int vk_rt05_coverage_warm(void) {
    // A stepped replay can skip the caster warmup frame, so request coverage variants as the draws appear.
    if (!vk_rt03_timing || dump_frame != UINT64_MAX || frame_step_world_us() <= 0) return 0;
    static struct { uint64_t frame; unsigned config; int supported; } cache;
    uint64_t frame = frame_now();
    unsigned config = cfg_version();
    // Capture support queries Vulkan properties and commands. Share the result across the frame's draws.
    if (cache.frame != frame || cache.config != config) {
        cache.supported = vk_scene_capture_supported();
        cache.frame = frame;
        cache.config = config;
    }
    return cache.supported;
}

int vk_rt05_scene_mask_pending(const VkExec *ex) {
    return vk_rt05_shadows && vk_rt03_ready && rt03_frame.material.img && ex->fence == rt03_frame.fence &&
           ex->pass_w == VK_RT05_COVERAGE_WIDTH && ex->pass_h == VK_RT05_COVERAGE_HEIGHT &&
           ex->color[0].image == rt03_frame.scene && rt03_scene_view(&ex->color[0]);
}

static int rt03_gbuffer(const VkExec *ex) {
    return ex->pass_w == 1600 && ex->pass_h == 896 && ex->depth.format == VK_FORMAT_D32_SFLOAT &&
           ex->color[5].format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && ex->color[7].format == VK_FORMAT_R32_SFLOAT &&
           ex->color[5].image && ex->color[7].image && rt03_scene_view(&ex->color[5]);
}

int vk_dump_rt05_class_mask_ready(const VkExec *ex) {
    return rt03_frame.class_mask_fence && rt03_frame.class_mask_fence == ex->fence;
}

void vk_dump_rt05_class_begin(VkExec *ex) {
    if (!vk_rt05_shadows || !vk_dump_geometry_active() || !rt03_gbuffer(ex) ||
        rt03_frame.class_mask_fence || ex->pass_layers != 1)
        return;
    VkDescriptorBufferInfo mask = vk_sun_composite_mask();
    if (!mask.buffer) return;
    vkCmdFillBuffer(ex->cb, mask.buffer, sizeof(uint32_t), mask.range - sizeof(uint32_t), VK_RT05_EMPTY_COVERAGE);
    vkCmdFillBuffer(ex->cb, mask.buffer, 0, sizeof(uint32_t), 1);
    VkMemoryBarrier2 barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT, .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    vkCmdPipelineBarrier2(ex->cb, &(VkDependencyInfo){.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
    ex->recorded += 3;
    rt03_frame.class_mask_fence = ex->fence;
}

int vk_rt05_class_write(const VkExec *ex, const VkPipeState *state) {
    if (!vk_rt05_shadows || !ex->in_pass || !rt03_gbuffer(ex) ||
        state->raster_discard || state->poly.cull == NVN_FACE_FRONT_AND_BACK)
        return 0;
    GfxShaderIo output[32];
    uint32_t outputs = state->fs ? gfx_shader_outputs(state->fs, output) : 0;
    int green = ex->color[0].image && (vk_pipeline_target_wmask(state, 0) & 2) &&
                (outputs & 1) && !output[0].packed && output[0].comps >= 2;
    const blend_st *blend = &state->blend[0];
    int copy = state->color.logic_op == NVN_LOGIC_OP_COPY &&
               (!(state->color.blend_en & 1) ||
                (blend->eq_rgb == NVN_BLEND_EQUATION_ADD &&
                 blend->src_rgb == NVN_BLEND_FUNC_ONE && blend->dst_rgb == NVN_BLEND_FUNC_ZERO));
    if (green && copy) return 1;
    if (green && !(state->ds.dt && state->ds.dw) && !(outputs & (1u << 7)) &&
        state->color.logic_op == NVN_LOGIC_OP_COPY && (state->color.blend_en & 1) &&
        blend->src_rgb == NVN_BLEND_FUNC_DST_COLOR && blend->dst_rgb == NVN_BLEND_FUNC_ZERO &&
        blend->eq_rgb == NVN_BLEND_EQUATION_ADD && shader_hash(state->fs) == RT05_CLASS_MODULATION_FS)
        return VK_RT05_CLASS_MODULATION;
    if (state->color.logic_op == NVN_LOGIC_OP_COPY && (state->color.blend_en & 1) &&
        blend->src_rgb == NVN_BLEND_FUNC_ZERO && blend->dst_rgb == NVN_BLEND_FUNC_ONE &&
        (blend->eq_rgb == NVN_BLEND_EQUATION_ADD || blend->eq_rgb == NVN_BLEND_EQUATION_REVERSE_SUB))
        green = 0;
    if (state->ds.dt && state->ds.dw && !state->poly.offset_en && !state->raster_discard)
        return VK_RT05_UNVERIFIED_DEPTH;
    if (green || (state->ds.dt && state->ds.dw) ||
        ((outputs & (1u << 7)) && (vk_pipeline_target_wmask(state, 7) & 1)))
        return VK_RT05_UNVERIFIED_CLASS;
    return 0;
}

void vk_dump_rt05_class_drawn(const VkExec *ex, const VkPipeState *state, int tracked) {
    if (rt03_frame.class_rewritten) return;
    int writes = vk_rt05_class_write(ex, state);
    if (writes == 1) {
        rt03_frame.class_green_written = 1;
    } else if (writes >= VK_RT05_UNVERIFIED_CLASS && !tracked) {
        // A new receiver can otherwise inherit green from a previous draw.
        rt03_frame.class_rewritten = 1;
        rt03_frame.classes = NULL;
        rt03_frame.class_token = 0;
    }
}

void vk_dump_rt05_image_write(const VkExec *ex, const VkTexImage *image) {
    if (!image || ex->chunked || !vk_dump_geometry_active()) return;
    rt05_filter_write(ex, image->image, 1, 1);
    // The initial sunlight can be overwritten before pass end publishes its raster image.
    if (vk_rt05_shadows && ex->in_pass && rt03_light.valid &&
        (image->image == ex->color[0].image || image->image == rt03_light.device->image ||
         image->image == rt03_light.linear->image))
        rt03_light.invalid = 1;
    // A clear inside the G-buffer precedes publication. A transfer can end the pass and then overwrite its guide.
    if ((ex->in_pass && ex->color[0].img == image && rt03_gbuffer(ex)) ||
        (ex->fence == rt03_frame.class_fence && rt03_frame.classes == image)) {
        rt03_frame.class_rewritten = 1;
        rt03_frame.classes = NULL;
        rt03_frame.class_token = 0;
    }
}

static void rt03_lighting_end(VkExec *ex, int pass) {
    if (vk_rt05_shadows && rt03_frame.classes && rt03_frame.class_fence == ex->fence) {
        for (unsigned i = 0; i < ex->pass_ncolor; i++) {
            if (ex->color[i].img != rt03_frame.classes) continue;
            rt03_frame.classes = NULL;
            rt03_frame.class_token = 0;
            break;
        }
    }
    if (rt03_shadows && !rt03_frame.fence && rt03_gbuffer(ex)) {
        rt03_frame.scene = ex->color[5].image;
        rt03_frame.device = ex->depth.image;
        rt03_frame.linear = ex->color[7].image;
        if (vk_rt05_shadows) {
            const VkExecTarget *ids = &ex->color[0];
            rt03_frame.class_fence = ex->fence;
            rt03_frame.class_token = 0;
            rt03_frame.classes = rt03_frame.class_green_written && !rt03_frame.class_rewritten && ids->img && ids->format == VK_FORMAT_R8G8B8A8_UNORM &&
                ids->width == 1600 && ids->height == 896 && ids->samples == 1 && ids->layers == 1 &&
                !ids->level && !ids->base_layer && ids->view_type == VK_IMAGE_VIEW_TYPE_2D &&
                ids->img->image == ids->image && ids->img->format == ids->format &&
                ids->img->levels == 1 && ids->img->layers == 1 &&
                (ids->img->usage & VK_IMAGE_USAGE_SAMPLED_BIT) && !(ids->img->usage & VK_IMAGE_USAGE_STORAGE_BIT) ? ids->img : NULL;
        }
    }
    rt03_frame.class_green_written = 0;
    if (rt03_light.valid && !rt03_light.invalid) {
        if (!vk_sun_shadow_copy_mode(ex, &rt03_light.mode)) rt03_light.invalid = 1;
        if (rt03_shadows && !rt03_light.invalid && rt03_frame.scene && !rt03_frame.fence &&
            (!vk_rt05_shadows || !rt03_frame.depth_invalid) &&
            rt03_frame.device == rt03_light.device->image && rt03_frame.linear == rt03_light.linear->image) {
            rt03_frame.fence = ex->fence;
            rt03_frame.raster = ex->color[0].image;
            rt03_frame.depth[0] = rt03_light.device;
            rt03_frame.depth[1] = rt03_light.linear;
            memcpy(rt03_frame.c4, rt03_light.c4, sizeof rt03_frame.c4);
        }
    }
    if (rt03_light.valid && !rt03_light.invalid && !vk_rt03_timing) {
        char device[48], linear[48];
        snprintf(device, sizeof device, "rt03-%04d-device", pass);
        snprintf(linear, sizeof linear, "rt03-%04d-linear", pass);
        if (ex->nfbl) vk_exec_barrier(ex);
        const char *d = copy_out(ex, rt03_light.device->image, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT,
                                 0, 0, 1600, 896, 1, device);
        const char *l = copy_out(ex, rt03_light.linear->image, VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
                                 0, 0, 1600, 896, 1, linear);
        if (!d && !l) {
            fprintf(passes_f, "  rt03 lighting %04d fence %llu c4", pass, (unsigned long long)ex->fence);
            for (unsigned i = 0; i < sizeof rt03_light.c4 / sizeof(float); i++)
                fprintf(passes_f, " %a", (double)rt03_light.c4[i]);
            fputc('\n', passes_f);
        } else {
            rt_log("rt03 capture: lighting inputs unavailable, device %s, linear %s", d ? d : "ok", l ? l : "ok");
        }
    }
    memset(&rt03_light, 0, sizeof rt03_light);
    if (rt03_frame.last_filter && !rt03_frame.class_patch_full &&
        ex->color[0].image == rt03_frame.raster && ex->fence == rt03_frame.fence &&
        ex->color[0].img && !ex->color[0].level && !ex->color[0].base_layer && ex->color[0].samples == 1) {
        if (ex->nfbl) vk_exec_barrier(ex);
        VkImageView classes = vk_rt05_shadows ? rt05_class_view(ex) : VK_NULL_HANDLE;
        rt03_frame.shadow = vk_scene_capture_sun(ex, rt03_frame.c4, rt03_frame.depth[0], rt03_frame.depth[1],
                                                 ex->color[0].img, classes, rt03_frame.scene);
        if (rt03_frame.shadow) {
            rt03_frame.class_input = classes ? rt03_frame.classes->image : VK_NULL_HANDLE;
            vk_rt03_ready = 1;
        } else rt_log("rt03: same-frame inputs could not be verified, using raster sunlight");
        if (rt03_frame.shadow && vk_rt05_debug) {
            if (vk_rt06_ambient)
                rt05_export(ex, vk_sun_raw_image(), VK_FORMAT_R8G8B8A8_UNORM, 800, 448, "raw");
            rt05_export(ex, vk_sun_debug_image(), VK_FORMAT_R8G8B8A8_UNORM, 800, 448, "debug");
            if (vk_rt05_shadows == 1)
                rt05_export(ex, vk_sun_cutout_image(), VK_FORMAT_R8G8B8A8_UNORM, 800, 448, "reference");
            rt05_export(ex, vk_sun_shadow_image(1), VK_FORMAT_R8G8B8A8_UNORM, 800, 448, "status");
            rt05_export(ex, rt03_frame.raster, VK_FORMAT_R8G8B8A8_UNORM, 800, 448, "raster");
            rt05_export(ex, vk_sun_shadow_image(0), VK_FORMAT_R8G8B8A8_UNORM, 800, 448, "corrected");
            rt05_export(ex, rt03_frame.linear, VK_FORMAT_R32_SFLOAT, 1600, 896, "depth");
            if (classes && (rt03_frame.classes->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
                rt05_export(ex, rt03_frame.classes->image, VK_FORMAT_R8G8B8A8_UNORM, 1600, 896, "classes");
            const float *c4 = rt03_frame.c4;
            rt_log("%s: step %u real frame %llu world us %lld classes %d view "
                   "%a %a %a %a %a %a %a %a %a %a %a %a projection %a %a near/far %a %a",
                   vk_rt06_ambient ? "rt06" : "rt05", rt04_step, (unsigned long long)frame_now(),
                   (long long)frame_step_world_us(), !!classes,
                   c4[0], c4[1], c4[2], c4[3], c4[4], c4[5], c4[6], c4[7], c4[8], c4[9], c4[10], c4[11],
                   c4[28], c4[33], c4[56], c4[57]);
        }
        if (rt03_frame.shadow && !vk_rt03_timing) {
            const char *before = copy_out(ex, rt03_frame.raster, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                                          0, 0, 800, 448, 1, "rt03-raster-light");
            const char *after = copy_out(ex, vk_sun_shadow_image(0), VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                                         0, 0, 800, 448, 1, "rt03-corrected-light");
            const char *status = copy_out(ex, vk_sun_shadow_image(1), VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                                          0, 0, 800, 448, 1, "rt03-ray-status");
            if (before || after || status) rt_log("rt03: sunlight image capture failed");
            VkImage cutout = vk_sun_cutout_image();
            if (cutout && !vk_rt04_probe_indices && copy_out(ex, cutout, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                                   0, 0, 800, 448, 1, "rt04-cutout-status"))
                rt_log("rt04: cutout decision capture failed");
        }
    }
    rt03_frame.last_filter = 0;
    if (rt03_frame.sampled && ex->color[0].image == rt03_frame.scene && ex->depth.format == VK_FORMAT_D16_UNORM) {
        rt_log("rt03: sunlight sampled by %d composite bindings", rt03_frame.sampled);
        if (rt03_frame.material.img && !vk_rt03_timing) {
            if (ex->nfbl) vk_exec_barrier(ex);
            if (copy_out(ex, rt03_frame.material.image, VK_FORMAT_D16_UNORM, VK_IMAGE_ASPECT_DEPTH_BIT,
                         0, 0, 1600, 896, 1, "rt03-light-material"))
                rt_log("rt03: light material capture failed");
            static const char *const names[] = {"rt03-filter-depth", "rt03-filter-guide", "rt03-filter-normal"};
            for (unsigned i = 0; i < 3; i++) {
                const VkTexImage *t = rt03_frame.guides[i];
                if (copy_out(ex, t->image, t->format, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, t->width, t->height, 1, names[i]))
                    rt_log("rt03: could not capture %s", names[i]);
            }
            vk_sun_shadow_copy_filter(ex, &rt03_frame.filter_lighting, &rt03_frame.filter_camera);
        }
        rt03_frame.sampled = 0;
        vk_exec_draw_new_cb(ex);
    }
}

static void rt05_class_patch_full(void) {
    rt03_frame.class_patch_full = 1;
    vk_rt03_ready = 0;
}

static int rt03_clamped_sampler(const samp_par *sampler) {
    return sampler->ws == NVN_WRAP_MODE_CLAMP_TO_EDGE && sampler->wt == NVN_WRAP_MODE_CLAMP_TO_EDGE &&
           sampler->aniso <= 1 && sampler->cmp_mode == NVN_COMPARE_MODE_NONE &&
           sampler->reduction == NVN_SAMPLER_REDUCTION_AVERAGE;
}

int vk_rt03_sun_pending(const VkExec *ex, const VkPipeState *state) {
    return vk_rt03_ready && !vk_rt04_probe_indices && ex->fence == rt03_frame.fence && ex->pass_w == 1600 && ex->pass_h == 896 &&
           ex->color[0].image == rt03_frame.scene && rt03_scene_view(&ex->color[0]) && ex->depth.format == VK_FORMAT_D16_UNORM &&
           shader_hash(state->fs) == RT05_COMPOSITE_FS;
}

VkImageView vk_rt03_sun_view(VkExec *ex, uint64_t texture, const VkPipeState *state, VkViewport viewport,
                             const p_draw_idx *indexed) {
    if (!vk_rt03_sun_pending(ex, state)) return VK_NULL_HANDLE;
    if (vk_rt05_shadows) {
        if (!rt03_frame.material_ready || rt03_frame.material_ready != ex->depth.image ||
            !vk_sun_composite_ready(ex))
            return VK_NULL_HANDLE;
        // The game's direct-light tiles use an indexed quad and add source RGB to the scaled scene color.
        if (!indexed || indexed->prim != NVN_DRAW_PRIMITIVE_TRIANGLES || indexed->count != 6 ||
            indexed->itype != NVN_INDEX_TYPE_UNSIGNED_SHORT || indexed->base_vertex || indexed->base_instance ||
            indexed->instances != 350 || state->raster_discard || state->poly.mode != NVN_POLYGON_MODE_FILL ||
            state->poly.cull != NVN_FACE_BACK || state->poly.front != NVN_FRONT_FACE_CCW || state->samples != 1 ||
            state->ms.a2c || (vk_pipeline_target_wmask(state, 0) & 7) != 7 || !(state->color.blend_en & 1) ||
            state->color.logic_op != NVN_LOGIC_OP_COPY || state->blend[0].src_rgb != NVN_BLEND_FUNC_ONE ||
            state->blend[0].dst_rgb != NVN_BLEND_FUNC_SRC_ALPHA || state->blend[0].eq_rgb != NVN_BLEND_EQUATION_ADD)
            return VK_NULL_HANDLE;
    }
    int override = 0;
    samp_par sunlight_sampler;
    const VkTexImage *t = vk_rt05_shadows ?
        rt03_texture_input(ex, 16, VK_FORMAT_R8G8B8A8_UNORM, 800, 448, 4, &sunlight_sampler) :
        vk_texture_by_id(NVN_HANDLE_TEX(texture), NULL, &override);
    if (!t || override || t->image != rt03_frame.raster) return VK_NULL_HANDLE;
    if (!vk_rt05_shadows && !vk_sampler_params(NVN_HANDLE_SAMP(texture), &sunlight_sampler)) return VK_NULL_HANDLE;
    // The fullscreen direct-light draw tests the D16 material class at depth 0.5.
    if (!ex->depth.img || !(ex->depth.img->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
        ex->depth.level || ex->depth.base_layer || ex->depth.samples != 1 ||
        shader_hash(state->vs) != 0xdaf474883584e2c7ull || !state->ds.dt || state->ds.dw ||
        state->ds.df != NVN_DEPTH_FUNC_EQUAL || state->ds.st || !state->depth_minus_w || state->poly.offset_en ||
        state->color.alpha_func != NVN_ALPHA_FUNC_ALWAYS || viewport.x || viewport.y != 896 ||
        viewport.width != 1600 || viewport.height != -896 || viewport.minDepth != 0 || viewport.maxDepth != 1)
        return VK_NULL_HANDLE;
    VkRect2D sc = vk_exec_scissor(ex);
    if (sc.offset.x || sc.offset.y || sc.extent.width != 1600 || sc.extent.height != 896) return VK_NULL_HANDLE;
    const uint8_t *c4 = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 4, 148 * 16, 0);
    const uint8_t *c11 = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 11, 26 * 16, 0);
    if (!c4 || !c11) return VK_NULL_HANDLE;
    float offset, material;
    memcpy(&offset, c4 + 16 * 147 + 8, sizeof offset);
    memcpy(&material, c11 + 16 * 25, sizeof material);
    if (offset != .5f || material != 0) return VK_NULL_HANDLE;
    // The admitted composite can shift alpha within the original 2x2 tap cell only at this viewport scale.
    const float dims[] = {1600, 896, 1.0f / 1600, 1.0f / 896};
    if (memcmp(c4 + 18 * 16, dims, sizeof dims)) return VK_NULL_HANDLE;
    samp_par inputs[4];
    const VkTexImage *depth = rt03_texture_input(ex, 4, VK_FORMAT_R32_SFLOAT, 1600, 896, 1, &inputs[0]);
    const VkTexImage *guides[] = {rt03_texture_input(ex, 5, VK_FORMAT_R32_SFLOAT, 800, 448, 1, &inputs[1]),
        rt03_texture_input(ex, 18, VK_FORMAT_R8G8B8A8_UNORM, 800, 448, 1, &inputs[2]),
        rt03_texture_input(ex, 1, VK_FORMAT_R8G8B8A8_UNORM, 1600, 896, 2, &inputs[3])};
    VkDescriptorBufferInfo lighting = vk_exec_uniform_descriptor(ex, GFX_STAGE_FS, 13, 20 * 16);
    VkDescriptorBufferInfo filter_camera = vk_exec_uniform_descriptor(ex, GFX_STAGE_FS, 4, 19 * 16);
    int samplers = rt03_clamped_sampler(&sunlight_sampler) && sunlight_sampler.magf == NVN_MAG_FILTER_LINEAR &&
                   (sunlight_sampler.minf & 1) && t->levels == 1 && depth && guides[0] && guides[1] && guides[2];
    for (unsigned i = 0; samplers && i < sizeof inputs / sizeof inputs[0]; i++)
        samplers = rt03_clamped_sampler(&inputs[i]);
    const uint8_t *fragment_camera = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 4, 19 * 16, 1);
    int grid = fragment_camera && !memcmp(fragment_camera + 18 * 16, dims, sizeof dims);
    if (!depth || depth->image != rt03_frame.linear || !guides[0] || !guides[1] || !guides[2] ||
        !lighting.buffer || !filter_camera.buffer || !grid || !samplers) {
        rt_log("rt03: composite filter inputs unverified: depth %d, guides %d/%d/%d, lighting %d, camera %d, grid %d, samplers %d",
               depth && depth->image == rt03_frame.linear, guides[0] != NULL, guides[1] != NULL, guides[2] != NULL,
               lighting.buffer != VK_NULL_HANDLE, filter_camera.buffer != VK_NULL_HANDLE, grid, samplers);
        return VK_NULL_HANDLE;
    }
    memcpy(rt03_frame.guides, guides, sizeof guides);
    rt03_frame.filter_lighting = lighting;
    rt03_frame.filter_camera = filter_camera;
    if (!vk_rt05_shadows) {
        rt03_frame.material = ex->depth;
        rt03_frame.sampled++;
    }
    return rt03_frame.shadow;
}

void vk_dump_rt05_composite_drawn(const VkExec *ex) {
    if (!vk_rt03_ready || ex->fence != rt03_frame.fence) return;
    rt03_frame.material = ex->depth;
    rt03_frame.sampled++;
}

VkImageView vk_rt03_contact(const VkExec *ex, const VkExecJob *job, VkRt03Contact *contact) {
    if (vk_rt06_ambient) return VK_NULL_HANDLE;
    const float *c4 = rt03_frame.c4;
    if (!rt03_frame.material.img || ex->fence != rt03_frame.fence || job->scene.image != rt03_frame.scene ||
        !rt03_scene_view(&job->scene) ||
        job->depth.image != rt03_frame.linear || job->sun.image != rt03_frame.raster ||
        job->pc[0] != c4[7 * 4] || job->pc[1] != c4[8 * 4 + 1] ||
        job->pc[2] != c4[14 * 4 + 1] || job->pc[15] != c4[14 * 4])
        return VK_NULL_HANDLE;
    const float *sun = c4 + 44 * 4;
    float alignment = -(job->pc[4] * sun[0] + job->pc[5] * sun[1] + job->pc[6] * sun[2]);
    float length = sqrtf(sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]);
    if (!(alignment > .9998f * length)) return VK_NULL_HANDLE;
    contact->material = vk_exec_target_view(rt03_frame.material.img, VK_FORMAT_D16_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                           VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1, 0);
    if (!contact->material) return VK_NULL_HANDLE;
    for (unsigned i = 0; i < 3; i++) {
        const VkTexImage *t = rt03_frame.guides[i];
        contact->guides[i] = vk_exec_target_view(t, t->format, VK_IMAGE_VIEW_TYPE_2D,
                                                VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
        if (!contact->guides[i]) return VK_NULL_HANDLE;
    }
    if (vk_rt05_shadows && !vk_sun_contact_coverage(contact)) return VK_NULL_HANDLE;
    contact->lighting = rt03_frame.filter_lighting;
    contact->camera = rt03_frame.filter_camera;
    return vk_sun_shadow_status();
}

void vk_dump_draw(VkExec *ex, const VkPipeState *s, VkPipeline p, const VkPipeInfo *info, VkViewport viewport,
                  const p_draw_idx *verified_packet, int measured_replacement) {
    plat_mutex_lock(&rec_lock);
    if (!active()) goto out;
    pass_draws++;
    if (rt03_capture && vk_dump_geometry_active()) {
        if (vk_rt05_shadows && (rt03_frame.raster || rt03_frame.device)) {
            // A resumed G-buffer pass can keep producing the published depth pair.
            int gbuffer_depth_update = !rt03_frame.raster && rt03_gbuffer(ex) && ex->color[5].image == rt03_frame.scene &&
                ex->depth.image == rt03_frame.device && ex->color[7].image == rt03_frame.linear &&
                !ex->depth.level && !ex->depth.base_layer && ex->depth.samples == 1 && ex->depth.layers == 1 &&
                !ex->color[7].level && !ex->color[7].base_layer && ex->color[7].samples == 1 && ex->color[7].layers == 1 &&
                s->ds.dt && s->fs && (vk_pipeline_target_wmask(s, 7) & 1) &&
                !(s->color.blend_en & (1u << 7)) && s->color.logic_op == NVN_LOGIC_OP_COPY &&
                (s->ds.dw || rt05_linear_depth_producer(s));
            rt05_draw_writes(ex, s, gbuffer_depth_update, viewport, measured_replacement);
        }
        rt03_lighting_draw(ex, s, viewport, verified_packet);
    }
    if (vk_rt03_timing) goto out;
    uint64_t th = bindings_hash(ex, info);
    for (int i = 0; i < nents; i++)
        if (ents[i].p == p && ents[i].th == th) {
            ents[i].draws++;
            goto out;
        }
    if (nents == MAX_ENTS) {
        ents_over++;
        goto out;
    }
    Str b = {0};
    sp(&b, "vs %016llx fs %016llx prog %llu prim %d\n", (unsigned long long)shader_hash(s->vs),
       (unsigned long long)shader_hash(s->fs), (unsigned long long)(ex->prog ? ex->prog->serial : 0), s->prim);
    describe_bindings(&b, ex, info);
    ents[nents++] = (Ent){p, th, 1, b.s};
out:
    plat_mutex_unlock(&rec_lock);
}

static void target_line(VkExec *ex, const VkExecTarget *t, const char *tag, int n) {
    char fn[16], name[160];
    if (!t->image) {
        fprintf(passes_f, "  %s: nvn %#x target %d %ux%u: not renderable, left out\n", tag, t->tex->d.format,
                t->tex->d.target, t->tex->d.width, t->tex->d.height);
        return;
    }
    snprintf(name, sizeof name, "pass_%04d_%s_%ux%u_%d_%s", n, tag, t->width, t->height, (int)t->format,
             fmt_name(t->format, fn));
    // a block view: the plane's blocks, read as the view format (one texel per block)
    uint32_t tw = t->tex->d.width >> t->level ? t->tex->d.width >> t->level : 1;
    uint32_t th = t->tex->d.height >> t->level ? t->tex->d.height >> t->level : 1;
    (void)n;
    const char *why = pass_skip ? pass_skip : t->samples > 1 ? "multisampled" :
                      t->blocks ? copy_region(ex, t->image, t->format, t->aspect, t->level, t->is3d ? 0 : t->base_layer,
                                              t->is3d ? t->base_layer : 0, (VkExtent3D){tw, th, 1}, t->width,
                                              t->height, 1, name) :
                      t->is3d ? "3D slice (the volume is dumped as lut<id> where it is sampled)" :
                      copy_out(ex, t->image, t->format, t->aspect, t->level, t->base_layer, t->width, t->height, 1, name);
    fprintf(passes_f, "  %s: nvn %#x %s(%d) %ux%u level %u layers %u+%u samples %u addr %#llx -> %s.png%s%s\n", tag,
            t->nvn_format, fmt_name(t->format, fn), (int)t->format, t->width, t->height, t->level, t->base_layer,
            t->layers, t->samples, (unsigned long long)(uintptr_t)t->tex->mem, name, why ? " skipped: " : "",
            why ? why : "");
}

static uint64_t targets_sig(const VkExec *ex) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < 9; i++) {
        const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
        uint64_t v[3] = {(uint64_t)(uintptr_t)t->image, t->level, t->base_layer};
        for (int k = 0; k < 3; k++) h = (h ^ v[k]) * 1099511628211ull;
    }
    return h;
}

// Sets pass_skip for the pass or dispatch being logged and counts it when it copies.
static void pass_decide(int same_targets) {
    if (frame_now() != dump_frame) copied = 0;
    pass_skip = copied >= MAX_PASSES ? "pass cap" : same_targets ? "same targets as the previous pass" : NULL;
    if (!pass_skip) copied++;
}

void vk_dump_pass_end(VkExec *ex) {
    plat_mutex_lock(&rec_lock);
    if (!active()) goto out;
    int n = seq++;
    if (vk_rt03_timing) {
        if (vk_dump_geometry_active()) {
            vk_scene_capture_pass_end(ex, (unsigned)n);
            rt03_lighting_end(ex, n);
        }
        pass_draws = 0;
        goto out;
    }
    uint64_t sig = targets_sig(ex);
    int geometry = vk_dump_geometry_active() && vk_scene_capture_pass_end(ex, (unsigned)n);
    pass_decide(!geometry && skip_runs && sig == last_targets);
    last_targets = sig;
    // The pass has ended, but its feedback attachments still need GENERAL for the image copies.
    if (!pass_skip && ex->nfbl) vk_exec_barrier(ex);
    fprintf(passes_f, "pass %04d: render pass, draws %d, area %ux%u layers %u, fence %llu, frame %llu\n", n, pass_draws,
            ex->pass_w, ex->pass_h, ex->pass_layers, (unsigned long long)ex->fence, (unsigned long long)frame_now());
    for (int i = 0; i < 8; i++) {
        if (!ex->color[i].tex) continue;
        char tag[8];
        snprintf(tag, sizeof tag, "t%d", i);
        target_line(ex, &ex->color[i], tag, n);
    }
    if (ex->depth.tex) target_line(ex, &ex->depth, "td", n);
    if (rt03_capture && vk_dump_geometry_active()) rt03_lighting_end(ex, n);
    for (int i = 0; i < nents; i++) {
        fprintf(passes_f, "  pipe %d (draws %d): %s", i, ents[i].draws, ents[i].text);
        free(ents[i].text);
    }
    if (ents_over) fprintf(passes_f, "  ... %d more draws with other pipeline/texture sets\n", ents_over);
    if (!pass_skip) flush_luts(ex, n);
    else nluts = 0;
    buf_snap(ex, n);
    fflush(passes_f);
    nents = ents_over = pass_draws = 0;
out:
    plat_mutex_unlock(&rec_lock);
}

void vk_dump_dispatch(VkExec *ex, const GfxShader *cs, VkPipeline p, const VkPipeInfo *info, const p_dispatch *d) {
    if (vk_rt03_timing) {
        if (vk_rt05_shadows) rt03_frame.class_token = 0, rt03_frame.classes = NULL;
        return;
    }
    (void)p;
    plat_mutex_lock(&rec_lock);
    if (!active()) goto out;
    int n = seq++;
    pass_decide(0);
    last_targets = 0;
    Str b = {0};
    describe_bindings(&b, ex, info);
    fprintf(passes_f, "pass %04d: dispatch %dx%dx%d cs %016llx prog %llu caller %#llx, fence %llu\n%s", n, d->x, d->y,
            d->z, (unsigned long long)shader_hash(cs), (unsigned long long)(ex->prog ? ex->prog->serial : 0),
            (unsigned long long)d->caller, (unsigned long long)ex->fence, b.s ? b.s : "");
    free(b.s);
    for (uint32_t i = 0; i < info->n_bindings && !pass_skip; i++) {   // storage images the dispatch writes
        const VkPipeBinding *bd = &info->bindings[i];
        if (!bd->res || bd->kind != GFX_RES_IMG || !(bd->res->flags & 4) || bd->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
            continue;
        uint64_t h = handle_of(ex, 5, bd->res->slot, 1);
        view_t v;
        int hv = 0;
        const VkTexImage *t = h ? vk_texture_by_id(NVN_HANDLE_TEX(h), &v, &hv) : NULL;
        if (!t) continue;
        uint32_t lv = hv && v.set_levels ? v.base_level : 0, layer = hv && v.set_layers ? v.min_layer : 0;
        if (lv >= t->levels || layer >= t->layers) continue;
        uint32_t w = t->width >> lv ? t->width >> lv : 1, hh = t->height >> lv ? t->height >> lv : 1;
        uint32_t dd = t->type == VK_IMAGE_TYPE_3D ? (t->depth >> lv ? t->depth >> lv : 1) : 1;
        char fn[16], name[160];
        snprintf(name, sizeof name, "pass_%04d_img%d_%ux%u%s_%d_%s", n, bd->res->slot, w, hh, dd > 1 ? "x3d" : "",
                 (int)t->format, fmt_name(t->format, fn));
        if (t->type == VK_IMAGE_TYPE_3D) {   // a written volume: this copy replaces the sampled-3D one
            for (int k = 0; k < nluts_done; k++)
                if (luts_done[k] == t->image) luts_done[k] = VK_NULL_HANDLE;
        }
        const char *why = t->samples > 1 ? "multisampled" :
                          copy_out(ex, t->image, t->format, t->aspect, lv, layer, w, hh, dd, name);
        fprintf(passes_f, "  writes img slot %d level %u layer %u depth %u -> %s.png%s%s\n", bd->res->slot, lv, layer,
                dd, name, why ? " skipped: " : "", why ? why : "");
    }
    if (!pass_skip) flush_luts(ex, n);
    else nluts = 0;
    buf_snap(ex, n);
    fflush(passes_f);
out:
    plat_mutex_unlock(&rec_lock);
}

static const char *tex_desc(const tex_t *t, char *buf, size_t n) {
    if (!t) return "null";
    snprintf(buf, n, "addr %#llx nvn-fmt %#x %ux%ux%u", (unsigned long long)(uintptr_t)t->mem, t->d.format, t->d.width,
             t->d.height, t->d.depth);
    return buf;
}

static void region_desc(const NVNcopyRegion *r, char *buf, size_t n) {
    snprintf(buf, n, "(%d,%d,%d %dx%dx%d)", r->xoffset, r->yoffset, r->zoffset, r->width, r->height, r->depth);
}

void vk_dump_copy(VkExec *ex, uint32_t op, const void *payload) {
    if (vk_rt03_timing) return;
    (void)ex;
    plat_mutex_lock(&rec_lock);
    if (!active()) goto out;
    char a[96], b[96], ra[64], rb[64];
    switch (op) {
    case OP_COPY_B2B: {
        const p_copy_b2b *p = payload;
        fprintf(passes_f, "copy after pass %d: buffer %#llx -> buffer %#llx, %llu bytes\n", seq - 1,
                (unsigned long long)p->src, (unsigned long long)p->dst, (unsigned long long)p->size);
        break;
    }
    case OP_COPY_B2T: case OP_COPY_T2B: {
        const p_copy_b2t *p = payload;
        region_desc(&p->r, ra, sizeof ra);
        fprintf(passes_f, "copy after pass %d: %s buffer %#llx %s texture %s region %s flags %#x\n", seq - 1,
                op == OP_COPY_B2T ? "buffer->texture" : "texture->buffer", (unsigned long long)p->src,
                op == OP_COPY_B2T ? "->" : "<-", tex_desc(p->tex, a, sizeof a), ra, p->flags);
        break;
    }
    case OP_COPY_T2T: {
        const p_copy_t2t *p = payload;
        region_desc(&p->sr, ra, sizeof ra);
        region_desc(&p->dr, rb, sizeof rb);
        fprintf(passes_f, "copy after pass %d: texture %s %s -> texture %s %s flags %#x\n", seq - 1,
                tex_desc(p->src, a, sizeof a), ra, tex_desc(p->dst, b, sizeof b), rb, p->flags);
        break;
    }
    case OP_CLEAR_TEX: {
        const p_clear_tex *p = payload;
        region_desc(&p->r, ra, sizeof ra);
        fprintf(passes_f, "clear after pass %d: texture %s region %s mask %#x\n", seq - 1, tex_desc(p->tex, a, sizeof a),
                ra, p->mask);
        break;
    }
    default: break;
    }
out:
    plat_mutex_unlock(&rec_lock);
}

static void make_dirs(char *path) { plat_file_mkdir_p(path); }

static unsigned capture_times(const char *value, int64_t *times, unsigned limit) {
    unsigned count = 0;
    for (; count < limit; count++) {
        char *end;
        unsigned long long ms = strtoull(value, &end, 10);
        if (end == value || !ms || ms > 3600000 || (*end && *end != ',')) return 0;
        int64_t us = (int64_t)ms * 1000;
        if (count && us <= times[count - 1]) return 0;
        times[count] = us;
        if (!*end) return count + 1;
        value = end + 1;
    }
    return 0;
}

void vk_dump_init(int before_guest) {
    const char *burst = cfg_get("TOTK_DUMP_RT05");
    const char *ambient = cfg_get("TOTK_DUMP_RT06");
    int ambient_requested = (!burst || !*burst) && ambient && *ambient;
    if (ambient_requested) burst = ambient;
    int requested = burst && *burst;
    if (before_guest != requested || (!before_guest && rt05_burst)) return;
    vk_rt06_ambient = ambient_requested;
    if (before_guest && (!rt05_mode() || (rt_config()->gpu && !strcmp(rt_config()->gpu, "null")) || !vk_init()))
        return;
    const char *d = cfg_get("TOTK_DUMP_DIR");
    const char *shadow = cfg_get("TOTK_DUMP_RT03");
    const char *dynamic = cfg_get("TOTK_DUMP_RT04");
    rt05_burst = requested;
    if (rt05_burst) {
        vk_rt05_shadows = rt05_mode();
        if (!vk_rt05_shadows) return;
        const char *debug = cfg_get(vk_rt06_ambient ? "TOTK_RT06_DEBUG" : "TOTK_RT05_DEBUG");
        vk_rt05_debug = debug && !strcmp(debug, "1");
    }
    const char *geometry = rt05_burst ? burst : dynamic && *dynamic ? dynamic :
                           shadow && *shadow ? shadow : cfg_get("TOTK_DUMP_RT02");
    if (geometry && *geometry) {
        int rt04 = rt05_burst || (dynamic && *dynamic);
        rt04_steps = capture_times(geometry, rt04_times, rt04 && !rt05_burst ? sizeof rt04_times / sizeof *rt04_times : 1);
        if (!rt04_steps)
            rt_log("rt02 capture: specify 1 to 3600000 world milliseconds");
        else if (rt04_steps > 1 && !(cfg_get("TOTK_RT03_TIMING") && cfg_bool("TOTK_RT03_TIMING")))
            rt_log("rt04: multiple capture times require TOTK_RT03_TIMING=1");
        else if (!vk_scene_capture_supported()) rt_log("rt02 capture: unsupported game, device or replay settings");
        else if (!vk_scene_output_path(d, dir, sizeof dir, 1))
            rt_log("rt02 capture: cannot create a fresh output directory under the executable's build directory");
        else {
            geometry_world_us = rt04_times[0];
            vk_rt04_capture = rt04;
            vk_rt04_tracking = rt04_steps > 1;
            if (rt05_burst) rt04_steps = RT05_FRAMES;
            int timing = cfg_get("TOTK_RT03_TIMING") && cfg_bool("TOTK_RT03_TIMING");
            const char *probe = rt04 && !rt05_burst && !timing ? cfg_get("TOTK_RT04_PROBE_INDICES") : NULL;
            if (probe && *probe) {
                char *end;
                unsigned long count = strtoul(probe, &end, 10);
                vk_rt04_probe_indices = !*end && count > 0 && count <= INT_MAX ? (unsigned)count : UINT_MAX;
            }
            rt03_capture = vk_rt04_capture || (shadow && *shadow);
            const char *apply = vk_rt04_capture ? "TOTK_RT04_SHADOWS" : "TOTK_RT03_SHADOWS";
            rt03_shadows = rt05_burst || vk_rt04_probe_indices || (rt03_capture && cfg_get(apply) && cfg_bool(apply));
        }
    }
    if ((rt05_burst || (dynamic && *dynamic) || (shadow && *shadow)) && !rt03_capture) return;
    const char *e = cfg_get("TOTK_DUMP");
    dump_frame = geometry_world_us ? UINT64_MAX : e && *e ? strtoull(e, NULL, 10) : 0;
    if (!dump_frame) return;
    if (rt05_burst || (rt03_capture && cfg_get("TOTK_RT03_TIMING") && cfg_bool("TOTK_RT03_TIMING"))) {
        if (!rt03_shadows) return;
        // RT05 reaches this initialization before guest startup, while no game textures are resident.
        uint64_t started = rt05_burst ? plat_now_ms() : 0;
        if (!vk_sun_shadow_prepare() || !vk_scene_capture_allocate(1)) {
            rt_log("rt03: timing run could not reserve the shadow resources");
            vk_sun_shadow_release();
            return;
        }
        if (rt05_burst) rt_log("rt05: shadow resources ready before guest startup in %llu ms",
                               (unsigned long long)(plat_now_ms() - started));
        vk_rt03_timing = 1;
        return;
    }
    const char *lf = cfg_get("TOTK_DUMP_LOG");
    if (lf && *lf) log_from = strtoull(lf, NULL, 10);
    const char *sr = cfg_get("TOTK_DUMP_SKIP_RUNS");
    skip_runs = sr && *sr && *sr != '0';
    const char *du = cfg_get("TOTK_DUMP_UBO");
    dump_ubo = du && *du ? atoi(du) : 0;
    if (dump_ubo == 1) dump_ubo = 16;
    if (dump_ubo > 4096) dump_ubo = 4096;
    if (dump_ubo < 0) dump_ubo = 0;
    const char *wt = cfg_get("TOTK_DUMP_TEX");
    for (char *q = (char *)wt; q && *q && nwant_tex < 16; q += *q == ',') {
        uint32_t *w = want_tex[nwant_tex++];
        w[0] = (uint32_t)strtoul(q, &q, 10);
        w[1] = *q == 'x' ? (uint32_t)strtoul(q + 1, &q, 10) : 0;
    }
    if (!geometry_world_us) {
        snprintf(dir, sizeof dir, "%s", d && *d ? d : "dump");
        make_dirs(dir);
    }
    char path[600];
    snprintf(path, sizeof path, "%s/passes.txt", dir);
    passes_f = fopen(path, "w");
    snprintf(path, sizeof path, "%s/images.txt", dir);
    images_f = fopen(path, "w");
    if (!passes_f || !images_f) rt_fatal("vk_dump: cannot write to %s", dir);
    const char *bf = cfg_get("TOTK_DUMP_BUF");
    if (bf && *bf) {
        char *q;
        bd_addr = strtoull(bf, &q, 0);
        if (*q == ':') bd_size = strtoull(q + 1, &q, 0);
        if (*q == ':') bd_off = strtoull(q + 1, &q, 0);
        if (*q == ':') bd_stride = strtoull(q + 1, &q, 0) & ~3ull;
        if (*q == ':') bd_w = (uint32_t)strtoul(q + 1, &q, 0);
        if (*q == ':') bd_h = (uint32_t)strtoul(q + 1, &q, 0);
        if (!bd_w || !bd_h) bd_stride = 0;
        snprintf(path, sizeof path, "%s/bufs.txt", dir);
        if (bd_size && !(bufs_f = fopen(path, "w"))) bd_size = 0;
    }
    vk_dump_armed = 1;
    if (geometry_world_us) rt_log("rt02 capture: requested at %lld world ms in %s", (long long)(geometry_world_us / 1000), dir);
    else rt_log("vk_dump: frame %llu goes to %s", (unsigned long long)dump_frame, dir);
}

static void rt03_timing_complete(void *arg) {
    (void)arg;
    vk_scene_capture_finish(NULL);
}

void vk_dump_present(uint64_t frame) {
    if (geometry_world_us && dump_frame == UINT64_MAX) {
        int64_t world_us = frame_step_world_us();
        if (world_us >= geometry_world_us) {
            if (rt04_previous_fence) {
                // The cache is bounded to one allocation, so never overwrite an in-flight frame.
                if (vk_sync_fence_done() < rt04_previous_fence) return;
                vk_scene_capture_reset();
                rt04_previous_fence = 0;
            }
            dump_frame = frame + 1;
            if (vk_rt03_timing) vk_dump_armed = 1;
        }
        // Warm RT05's capture variants near the requested scene, after unrelated load-time pipeline work.
        int64_t remaining = geometry_world_us - world_us;
        vk_rt03_warm = vk_rt03_timing && world_us > 0 && remaining > 50000 && !(frame & 31) &&
                       (!rt05_burst || (remaining <= 2000000 && rt05_mode() && vk_scene_capture_supported()));
        if (rt05_burst && vk_rt03_warm) {
            static int reported;
            if (!reported) {
                rt_log("rt05: first pipeline warmup after present %llu, world %lld us",
                       (unsigned long long)frame, (long long)world_us);
                reported = 1;
            }
        }
    }
    if (frame != dump_frame) return;
    plat_mutex_lock(&rec_lock);
    finished = 1;
    plat_mutex_unlock(&rec_lock);
    if (vk_rt03_timing) {
        vk_rt03_ready = vk_dump_armed = 0;
        if (rt05_burst && ++rt04_step < rt04_steps) {
            // RT04 owns one host-written caster arena. Its last reader must retire before the next scene records.
            if (vk_sync_fence_wait(vk_sync_issued(), UINT64_MAX)) {
                vk_scene_capture_reset();
                geometry_started = finished = seq = 0;
                dump_frame = frame + 1;
                rt03_frame = (typeof(rt03_frame)){0};
                rt03_light = (typeof(rt03_light)){0};
                vk_dump_armed = 1;
                return;
            }
        }
        if (vk_rt04_tracking && ++rt04_step < rt04_steps) {
            rt04_previous_fence = vk_sync_issued();
            geometry_world_us = rt04_times[rt04_step];
            geometry_started = finished = seq = 0;
            dump_frame = UINT64_MAX;
            rt03_frame = (typeof(rt03_frame)){0};
            rt03_light = (typeof(rt03_light)){0};
            return;
        }
        vk_rt03_timing = 0;
        // The selected present follows every replay submission that can read these resources.
        vk_completion_add(vk_sync_issued(), rt03_timing_complete, NULL);
        return;
    }
    // A declined capture has no copies unless earlier frames were requested with TOTK_DUMP_LOG.
    if (geometry_started >= 0 || log_from) vk_sync_finish();
    vk_rt03_ready = 0;
    if (geometry_started == 1) {
        if (rt03_capture) vk_sun_shadow_save_mode(dir);
        vk_scene_capture_finish(dir);
    }
    plat_mutex_lock(&img_lock);
    fclose(images_f);
    images_f = NULL;
    if (bufs_f) fclose(bufs_f), bufs_f = NULL;
    plat_mutex_unlock(&img_lock);
    fclose(passes_f);
    passes_f = NULL;
    if (geometry_started < 0) {
        vk_dump_armed = 0;
        return;
    }
    rt_log("vk_dump: frame %llu: %d passes and dispatches, about %llu MB of PNGs in %s", (unsigned long long)frame, seq,
           (unsigned long long)(png_bytes >> 20), dir);
}
