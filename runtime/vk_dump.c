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
#include "vk_rt07_depth.h"
#include "platform/platform.h"

#define MAX_PASSES 400
#define PNG_CAP (2ull << 30)
#define INFLIGHT_CAP (3ull << 30)   // host buffers waiting for their submission
#define MAX_ENTS 48                 // distinct pipeline + texture sets listed per pass
#define MAX_LUTS 256                // 3D textures and small sampled 8-bit 2D textures dumped per frame
#define TEX2D_CAP (1u << 20)        // texels of a sampled 2D texture that is dumped

int vk_dump_armed;
static uint64_t dump_frame, log_from;   // log_from: TOTK_DUMP_LOG, first frame logged to passes.txt without images
static int64_t geometry_world_us, rt11_timing_until_us;
static int rt03_capture, rt03_shadows;
int vk_rt03_ready, vk_rt03_timing, vk_rt03_warm;
int vk_rt04_capture, vk_rt04_tracking;
int vk_rt05_shadows, vk_rt05_debug;
int vk_rt06_ambient, vk_rt07_local, vk_rt08_capture, vk_rt08_trace, vk_rt08_screen, vk_rt09_diffuse, vk_rt09_history_debug;
int vk_rt10_water;
static int rt05_burst, rt07_resources_ready, rt09_resources_ready;
static unsigned rt09_windows, rt09_window;
#define RT05_FRAMES 16
#define RT08_TIMING_FRAMES 16
unsigned vk_rt04_probe_indices;
static int64_t rt04_times[8];
static unsigned rt04_steps, rt04_step;
static uint64_t rt04_previous_fence;
static int geometry_started;   // 1: capture buffer ready, -1: capture declined
static char dir[400];
static int rt11_fog_samples, rt11_fog_effect, rt11_solar_capture;
int vk_rt11_fog_visual, vk_rt11_fog_audit;
static int rt11_fog_raster, rt11_fog_timing_control;
static unsigned rt11_timed_native_pass = VK_RT11_PASS_COUNT;
static uint64_t rt11_solar_fence;
static unsigned rt11_solar_writers;
static VkImage rt11_solar_image, rt11_solar_depth;
static uint64_t rt11_solar_depth_fence;
static unsigned rt11_solar_light_draws;
static int rt11_solar_depth_pending, rt11_solar_pass_written;
static float rt11_solar_direction[3];
static const GfxShader *rt11_solar_writer_variant;
int vk_rt11_fog_geometry;
static FILE *passes_f, *images_f;
static int seq, finished, copied;      // copied: passes and dispatches of the dump frame whose images were copied
static int skip_runs, dump_ubo;        // TOTK_DUMP_SKIP_RUNS, TOTK_DUMP_UBO (vec4 per block, 0 for none)
static uint32_t want_tex[16][2];       // TOTK_DUMP_TEX: slot id and 0, or width and height
static int nwant_tex;
static uint64_t last_targets;          // targets_sig of the last render pass; 0 after a dispatch
static const char *pass_skip;          // why the current pass copies nothing, or NULL
static volatile int64_t png_bytes, inflight;
// Dump layout transitions can flush overlaid uniform updates while recording a pass.
static PlatRMutex rec_lock = PLAT_RMUTEX_INIT;
static PlatMutex img_lock = PLAT_MUTEX_INIT;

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
    j->raw_only = !strncmp(name, "rt11-fog-sweep-", 15) || (vk_rt05_debug && (!strncmp(name, "rt05-", 5) || !strncmp(name, "rt06-", 5))) ||
                  (vk_rt10_water && (!strncmp(name, "rt10-glass-", 11) || !strcmp(name, "rt10-opaque-color") ||
                                    !strcmp(name, "rt11-water-sun")));
    // A compressed material probe needs the original block before the PNG's display mapping.
    int material_block = vk_rt08_capture && w == 1 && h == 1 && d == 1 &&
                         vf == VK_FORMAT_R32G32_UINT && strstr(name, "_blocks");
    j->raw = j->raw_only || material_block ||
             (rt11_fog_samples && w == 400 && h == 224 && d == 1 && vf == VK_FORMAT_R16G16B16A16_SFLOAT) ||
             (vk_dump_geometry_active() && d == 1 &&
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

// Follow the destination of the watched 304-byte native lighting payload.
static uint64_t bd_addr, bd_size, bd_off, bd_stride, bd_copy_dest;
static uint32_t bd_w, bd_h;
static uint8_t *bd_prev;
static FILE *bufs_f;

typedef struct { VkBuffer buf; VmaAllocation alloc; const uint8_t *map; uint64_t address; int pass, copied; } BufJob;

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
    if (j->copied || (bd_size == 304 && !bd_stride)) {
        // The lighting receipt needs a fresh observation at the producer even when bytes are unchanged.
        char path[600];
        snprintf(path, sizeof path, "%s/buf_%s_%04d_%llx.bin", dir, j->copied ? "copy" : "src",
                 j->pass, (unsigned long long)j->address);
        FILE *f = fopen(path, "wb");
        if (f) fwrite(j->map, 1, bd_size, f), fclose(f);
    } else if (bufs_f) {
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

static void buf_snap_range(VkExec *ex, int pass, uint64_t address, int copied) {
    VkMemSpan s;
    if (!vk_mem_resolve(address, bd_size, &s) || s.avail < bd_size) return;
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
    j->map = info.pMappedData, j->pass = pass, j->address = address, j->copied = copied;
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

static void buf_snap(VkExec *ex, int pass) {
    if (!bd_size) return;
    buf_snap_range(ex, pass, bd_addr, 0);
    if (bd_copy_dest) buf_snap_range(ex, pass, bd_copy_dest, 1);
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
    if (rt11_fog_timing_control) {
        // The raster control records timestamps without enabling transform feedback or building a scene.
        geometry_started = 2;
        return;
    }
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
    geometry_started = (rt05_burst || vk_rt07_local || vk_scene_capture_allocate(rt03_shadows || vk_rt11_fog_geometry)) ? 1 : -1;
    if (geometry_started == 1 && vk_rt11_fog_geometry && !vk_sun_shadow_prepare()) {
        rt_log("rt11: GPU fog scene resources unavailable");
        vk_sun_shadow_release();
        vk_rt11_fog_geometry = 0;
    }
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

int vk_dump_verified_inputs_pending(void) {
    return (rt05_burst || vk_rt07_local) && vk_rt03_timing;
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

static uint64_t rt11_sunlight_hash(const GfxShader *shader) {
    return shader && shader == rt11_solar_writer_variant ? 0xbfc6ac5af20e4579ull : shader_hash(shader);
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
    if (size && size != SIZE_MAX)
        *variant = gfx_shader_storage_variant(fs, module, size, VK_RT05_COVERAGE_BINDING, GFX_SSBO_RT05_COVERAGE, 1);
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
        const GfxShader *variant = size && !full ?
            gfx_shader_storage_variant(fs, module, size, VK_RT05_COVERAGE_BINDING, GFX_SSBO_RT05_COVERAGE, 1) : NULL;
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

enum {
    RT07_LIGHT_LIMIT = 2, RT07_LIGHT_BINDING = 14,
    RT07_POINT_RAY_LIMIT = 800 * 448 * 4, RT07_RAY_LIMIT = RT07_LIGHT_LIMIT * RT07_POINT_RAY_LIMIT,
    RT07_PROXY_INDICES = 864, RT07_PROXY_VERTICES = 514,
};

typedef struct {
    float world[3], profile[3], priority;
} Rt07Point;

typedef struct {
    Rt07Point points[RT07_LIGHT_LIMIT];
    unsigned count;
} Rt07PointList;

typedef struct {
    Rt07Point position, expected;
    int pending;
} Rt07Track;

typedef struct {
    Rt07Point sole, corroborated;
    uint64_t sole_draw, corroborated_draw;
    unsigned count, corroborations, depth_writes;
    int distinct_positions, depth_conflict;
} Rt07Choice;

static struct {
    VkImage depth, resolved_depth, tile_depth;
    VkDescriptorBufferInfo tiles;
    uint64_t tile_fence, linear_address, linear_serial, resolved_address;
    int copy_pending, depth_copied, no_color_depth_draws;
    Rt07Point current;
    Rt07Track tracks[RT07_LIGHT_LIMIT];
    Rt07PointList matches[RT07_LIGHT_LIMIT], fresh;
    Rt07Choice choices[RT07_LIGHT_LIMIT];
    p_set_rt plan_targets;
    p_prog_stage plan_stages[3];
    const prog_t *plan_program;
    const GfxShader *plan_read_only_fs;
    uint64_t plan_serial;
    int plan_stage_mask, program_known, plan_started, plan_ready;
    unsigned count, seen, exact;
    unsigned observed, admitted, applied, rays, current_slot, current_rays;
} rt07_points;

static float rt07_point_distance_squared(const Rt07Point *a, const Rt07Point *b) {
    float x = a->world[0] - b->world[0];
    float y = a->world[1] - b->world[1];
    float z = a->world[2] - b->world[2];
    return x*x + y*y + z*z;
}

static int rt07_same_position(const Rt07Point *a, const Rt07Point *b) {
    return a->world[0] == b->world[0] && a->world[1] == b->world[1] && a->world[2] == b->world[2];
}

static int rt07_same_profile(const Rt07Point *a, const Rt07Point *b) {
    return !memcmp(a->profile, b->profile, sizeof a->profile);
}

static int rt07_point_precedes(const Rt07Point *a, const Rt07Point *b) {
    if (a->priority != b->priority) return a->priority < b->priority;
    for (unsigned i = 0; i < 3; i++)
        if (a->world[i] != b->world[i]) return a->world[i] < b->world[i];
    for (unsigned i = 0; i < 3; i++)
        if (a->profile[i] != b->profile[i]) return a->profile[i] < b->profile[i];
    return 0;
}

static void rt07_offer_point(Rt07PointList *list, Rt07Point point) {
    for (unsigned i = 0; i < list->count; i++) {
        if (!rt07_same_position(&point, &list->points[i])) continue;
        if (!rt07_point_precedes(&point, &list->points[i])) return;
        for (unsigned j = i + 1; j < list->count; j++) list->points[j - 1] = list->points[j];
        list->count--;
        break;
    }
    unsigned i = 0;
    while (i < list->count && !rt07_point_precedes(&point, &list->points[i])) i++;
    if (i == RT07_LIGHT_LIMIT) return;
    if (list->count < RT07_LIGHT_LIMIT) list->count++;
    for (unsigned j = list->count - 1; j > i; j--) list->points[j] = list->points[j - 1];
    list->points[i] = point;
}

static float rt07_track_cost(const Rt07Track *track, const Rt07Point *point) {
    if (rt07_same_position(&track->position, point)) return -4;
    float distance = rt07_point_distance_squared(&track->position, point);
    if (!(distance < .25f)) return 1;
    float motion = rt07_point_distance_squared(&track->position, &track->expected);
    if (motion > 0 && rt07_point_distance_squared(&track->expected, point) <= fminf(1e-6f, motion * .25f))
        return -.5f;
    return distance;
}

static int rt07_point_packet(const p_draw_idx *packet) {
    return packet && packet->count == RT07_PROXY_INDICES && packet->instances == 1 &&
           packet->prim == NVN_DRAW_PRIMITIVE_TRIANGLES && packet->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT &&
           !packet->base_vertex && !packet->base_instance;
}

static int rt07_point_viewport(VkViewport view) {
    return !view.x && view.y == 448 && view.width == 800 && view.height == -448 &&
           view.minDepth == 0 && view.maxDepth == 1;
}

static int rt07_warm_light(const float light[8][4]) {
    // The warm point-volume family uses the measured native depth offset and fade width.
    return light[0][0] > 0 && light[0][0] <= 9 && light[0][1] > 0 && light[0][3] == 1 &&
           light[3][0] > 0 && light[3][0] < 2000000 && fabsf(light[3][1] / light[3][0] - .8f) < 1e-4f &&
           fabsf(light[3][2] / light[3][0] - .4f) < 1e-4f && light[5][3] == 4 && light[6][3] == 2;
}

static int rt07_point_state(const VkPipeState *state) {
    if (state->poly.cull != NVN_FACE_FRONT || state->poly.mode != NVN_POLYGON_MODE_FILL ||
        state->raster_discard || state->color.alpha_func != NVN_ALPHA_FUNC_ALWAYS ||
        !state->ds.dt || state->ds.dw || state->ds.df != NVN_DEPTH_FUNC_GREATER || state->ds.st ||
        state->color.logic_op != NVN_LOGIC_OP_COPY)
        return 0;
    for (unsigned i = 0; i < 2; i++) {
        const blend_st *blend = &state->blend[i];
        if (!(state->color.blend_en & (1u << i)) || (vk_pipeline_target_wmask(state, i) & 7) != 7 ||
            blend->eq_rgb != NVN_BLEND_EQUATION_ADD || blend->src_rgb != NVN_BLEND_FUNC_ONE ||
            blend->dst_rgb != NVN_BLEND_FUNC_ONE)
            return 0;
    }
    return 1;
}

static int rt07_point_position(const uint8_t *camera_bytes, const float light[8][4], Rt07Point *point) {
    float camera[16][4];
    memcpy(camera, camera_bytes, sizeof camera);
    if (camera[15][0] != 800 || camera[15][1] != 448) return 0;
    const float *projection = rt03_frame.c4 + 7 * 4;
    const float *range = rt03_frame.c4 + 14 * 4;
    if (!(camera[12][0] == range[0] && camera[12][1] == range[1] - range[0] &&
          fabsf(camera[13][0] * projection[0] - 1) < 1e-5f &&
          fabsf(camera[13][1] * projection[5] + 1) < 1e-5f && !camera[13][2] && !camera[13][3]))
        return 0;
    for (unsigned i = 0; i < 3; i++) {
        const float *row = camera[7 + i];
        float eye = row[3], center = row[3];
        for (unsigned j = 0; j < 3; j++) {
            if (!(fabsf(row[j] - rt03_frame.c4[j * 4 + i]) < 1e-5f)) return 0;
            eye += row[j] * rt03_frame.c4[j * 4 + 3];
            center += row[j] * light[5][j];
        }
        if (!(fabsf(eye) < .02f && fabsf(center - light[4][i]) < .02f)) return 0;
    }
    float depth = -light[5][2], x = light[5][0], y = light[5][1];
    if (!(depth > 0 && depth < 64 && fabsf(x) < depth + light[0][0] && fabsf(y) < depth + light[0][0])) return 0;
    memcpy(point->world, light[4], sizeof point->world);
    point->profile[0] = light[0][0];
    point->profile[1] = light[0][1];
    point->profile[2] = light[3][0];
    point->priority = (x*x + y*y) / (depth*depth) + depth * .02f - light[0][0] * .04f;
    return 1;
}

static void rt07_plan_candidate(Rt07Choice choices[RT07_LIGHT_LIMIT], const Rt07Point *point,
                                uint64_t draw_number, unsigned depth_writes) {
    for (unsigned i = 0; i < rt07_points.count; i++) {
        const Rt07Track *track = &rt07_points.tracks[i];
        if (rt07_track_cost(track, point) >= 0) continue;
        Rt07Choice *choice = &choices[i];
        if (!choice->count) {
            choice->depth_writes = depth_writes;
        } else {
            if (!rt07_same_position(&choice->sole, point)) choice->distinct_positions = 1;
            if (choice->depth_writes != depth_writes) choice->depth_conflict = 1;
        }
        choice->sole = *point;
        choice->sole_draw = draw_number;
        choice->count++;
        if (rt07_same_profile(&track->position, point)) {
            choice->corroborated = *point;
            choice->corroborated_draw = draw_number;
            choice->corroborations++;
        }
    }
}

typedef struct {
    VkMemSpan span;
    uint64_t address, size;
    int foreign;
} Rt07Write;

static int rt07_plan_write_span(Rt07Write *writes, unsigned *count, uint64_t address, uint64_t size, VkMemSpan span,
                                int foreign) {
    if (*count == 16) return 0;
    writes[(*count)++] = (Rt07Write){.span = span, .address = address, .size = size, .foreign = foreign};
    return 1;
}

static int rt07_plan_write(Rt07Write *writes, unsigned *count, uint64_t address, uint64_t size) {
    if (!size) return 1;
    VkMemSpan span;
    return vk_mem_resolve(address, size, &span) && span.avail >= size &&
           rt07_plan_write_span(writes, count, address, size, span, 0);
}

static int rt07_disjoint(uint64_t a, uint64_t a_size, uint64_t b, uint64_t b_size) {
    return a <= b ? b - a >= a_size : a - b >= b_size;
}

static int rt07_plan_uniform_overlay_blocked(const VkExec *ex, const p_update_ub *update,
                                               const Rt07Write *writes, unsigned count) {
    if (vk_exec_ub_overlay_blocked(ex, update->dst, update->size)) return 1;
    for (unsigned i = 0; i < count; i++) {
        const Rt07Write *write = &writes[i];
        if (write->foreign && !rt07_disjoint(update->dst, update->size, write->address, write->size)) return 1;
    }
    return 0;
}

static int rt07_plan_unchanged(const Rt07Write *writes, unsigned count, uint64_t address, uint64_t size) {
    if (!count) return 1;
    VkMemSpan source;
    if (!vk_mem_resolve(address, size, &source) || source.avail < size) return 0;
    for (unsigned i = 0; i < count; i++) {
        const Rt07Write *write = &writes[i];
        if (source.buffer == write->span.buffer) {
            if (!rt07_disjoint(source.offset, size, write->span.offset, write->size)) return 0;
        } else if (source.alloc && source.alloc == write->span.alloc) {
            if (!rt07_disjoint(source.alloc_offset, size, write->span.alloc_offset, write->size)) return 0;
        } else if (!source.alloc && !write->span.alloc) {
            if (!rt07_disjoint(address, size, write->address, write->size)) return 0;
        }
    }
    return 1;
}

static const uint8_t *rt07_plan_read(const VkExec *ex, const p_bind_buf *binding, uint64_t size,
                                    const Rt07Write *writes, unsigned count) {
    if (!rt07_plan_unchanged(writes, count, binding->addr, size)) return NULL;
    return vk_exec_snapshot_binding(ex, binding, size);
}

static const NVNbufferRange *rt07_proxy_range(const VkExec *ex, const VkPipeState *pipe) {
    va_st attr;
    memcpy(&attr, pipe->vattr, sizeof attr);
    if (attr.stream >= 16 || attr.fmt != NVN_FORMAT_RGBA16F || attr.offset ||
        pipe->vstream[attr.stream].stride != 16 || pipe->vstream[attr.stream].divisor)
        return NULL;
    const NVNbufferRange *range = &ex->vbuf[attr.stream];
    return range->size == RT07_PROXY_VERTICES * 16 ? range : NULL;
}

static unsigned rt07_proxy_rays(VkExec *ex, const VkPipeState *state, const p_draw_idx *packet);

static int rt07_plan_receiver(const VkExec *state) {
    uint64_t handle = state->tex[NVN_SHADER_STAGE_FRAGMENT][0];
    if (!handle || !rt07_points.depth) return 0;
    int slot = NVN_HANDLE_TEX(handle);
    int has_view;
    vk_texture_lock();
    const VkTexImage *image = vk_texture_cached_slot_locked(slot, &has_view);
    int result = image ? !has_view && !image->gone && image->image == rt07_points.depth :
                         vk_texture_slot_token(slot) ? -1 : 0;
    vk_texture_unlock();
    return result;
}

static int rt07_planned_draw(VkExec *state, const p_draw_idx *packet, const Rt07Point *point,
                              const Rt07Write *writes, unsigned count) {
    int competes = 0;
    for (unsigned i = 0; i < rt07_points.count; i++)
        competes |= rt07_track_cost(&rt07_points.tracks[i], point) < 0;
    if (!competes) return 0;
    int receiver = rt07_plan_receiver(state);
    if (receiver <= 0) return receiver;
    const NVNbufferRange *vertices = rt07_proxy_range(state, &state->pipe);
    if (!vertices) return 0;
    if (!rt07_plan_unchanged(writes, count, vertices->address, vertices->size) ||
        !rt07_plan_unchanged(writes, count, packet->ibuf, RT07_PROXY_INDICES * sizeof(uint16_t)))
        return -1;
    unsigned rays = rt07_proxy_rays(state, &state->pipe, packet);
    return rays && rays <= RT07_POINT_RAY_LIMIT;
}

static int rt07_plan_attachment(const tex_t *tex, const view_t *view, int has_view, int format, unsigned layer) {
    if (!tex || !tex->mem || tex->d.format != format || tex->d.samples > 1 ||
        tex->d.width != 800 || tex->d.height != 448 ||
        (tex->d.target != NVN_TEXTURE_TARGET_2D && tex->d.target != NVN_TEXTURE_TARGET_2D_ARRAY))
        return 0;
    unsigned layers = tex->d.target == NVN_TEXTURE_TARGET_2D ? 1 : tex->d.depth;
    if (has_view) {
        if ((view->set_format && view->format != format) || (view->set_levels && view->base_level)) return 0;
        if (view->set_layers)
            return view->min_layer == layer && layer < layers && (view->nlayers == 1 || layer + 1 == layers);
    }
    return !layer && layers == 1;
}

static int rt07_depth_texture(const tex_t *tex, const tex_t *depth) {
    return tex && tex->serial == depth->serial && tex->mem == depth->mem;
}

static int rt07_linear_texture(const tex_t *tex) {
    return tex && rt07_points.linear_address && tex->d.format == NVN_FORMAT_R32F &&
           (uint64_t)(uintptr_t)tex->mem == rt07_points.linear_address;
}

static int rt07_empty_scissor(const VkExec *state) {
    const p_scissor *s = &state->scissor;
    return state->has_scissor && (s->w <= 0 || s->h <= 0 ||
           (int64_t)s->x + s->w <= 0 || (int64_t)s->y + s->h <= 0);
}

static int rt07_base_subresource(const view_t *view, int has_view) {
    return !has_view || ((!view->set_levels || !view->base_level) && (!view->set_layers || !view->min_layer));
}

// All augmented draws use one verified native program, render-target set and submission fence.
// Plan before recording any of its augmented points, so an uncertain read affects both draw orders.
static int rt07_stage_bound(const prog_t *program, const p_prog_stage *stage) {
    return program && (!vk_drawcut || stage->ctl);
}

static int rt07_peek_unbound_2d(const tex_t *tex, VkTexImage *image) {
    return vk_texture_peek(tex, image) && image->image && image->type == VK_IMAGE_TYPE_2D &&
           !image->block_views && !image->bound && !image->mirrored;
}

static int rt07_receiver_subresource(VkImage image, uint32_t level, uint32_t layer) {
    return image && !level && !layer && (image == rt07_points.depth || image == rt07_points.resolved_depth);
}

static int rt07_fragments_can_pass(const VkPipeState *state, int prim, int has_depth) {
    if (state->raster_discard || (has_depth && state->ds.dt && state->ds.df == NVN_DEPTH_FUNC_NEVER))
        return 0;
    int triangle = (prim >= NVN_DRAW_PRIMITIVE_TRIANGLES && prim <= NVN_DRAW_PRIMITIVE_POLYGON) ||
                   prim == NVN_DRAW_PRIMITIVE_TRIANGLES_ADJACENCY || prim == NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP_ADJACENCY;
    return !triangle || state->poly.cull != NVN_FACE_FRONT_AND_BACK;
}

static int rt07_color_target_can_write(const VkExecTarget *color, const VkPipeState *state, unsigned slot) {
    if (!color->image) return 0;
    uint32_t mask = vk_pipeline_target_wmask(state, slot);
    if (color->format == VK_FORMAT_R32_SFLOAT) mask &= VK_COLOR_COMPONENT_R_BIT;
    if (color->format == VK_FORMAT_R16G16_SFLOAT) mask &= VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
    return mask != 0;
}

static int rt07_draw_can_write_color_or_depth(const VkPipeState *state, int prim, int has_depth,
                                               int writes_depth_target, const VkExecTarget *colors, unsigned count) {
    if (!rt07_fragments_can_pass(state, prim, has_depth)) return 0;
    if (writes_depth_target && state->ds.dt && state->ds.dw) return 1;
    for (unsigned i = 0; i < count; i++)
        if (rt07_color_target_can_write(&colors[i], state, i)) return 1;
    return 0;
}

static int rt07_pass_preserves_inputs(const p_set_rt *targets) {
    // A pass begin can flush contact shadows from earlier targets.
    if (targets->depth || vk_contact_strength()) return 0;
    if (!targets->n) return 1;
    const tex_t *color = targets->color[0];
    VkTexImage image;
    return targets->n == 1 && color && !targets->has_cview[0] && color->d.format == NVN_FORMAT_RGBA8 &&
           rt07_peek_unbound_2d(color, &image) && !rt07_receiver_subresource(image.image, 0, 0);
}

typedef struct {
    VkExecTarget color[8], depth;
    uint32_t width, height, scale;
} Rt07PlanPass;

static int rt07_plan_cached_pass(const p_set_rt *targets, Rt07PlanPass *pass) {
    if (targets->n < 0 || targets->n > 8) return 0;
    *pass = (Rt07PlanPass){.width = UINT32_MAX, .height = UINT32_MAX, .scale = 1};
    for (int i = 0; i < targets->n; i++) {
        VkExecTarget *color = &pass->color[i];
        if (!vk_exec_peek_render_target(targets->color[i], &targets->cview[i], targets->has_cview[i], 0, color))
            return 0;
        if (color->image) vk_exec_target_extent(color, &pass->width, &pass->height, &pass->scale);
    }
    if (!vk_exec_peek_render_target(targets->depth, &targets->dview, targets->has_dview, 1, &pass->depth))
        return 0;
    if (pass->depth.image) vk_exec_target_extent(&pass->depth, &pass->width, &pass->height, &pass->scale);
    return 1;
}

static int rt07_target_tracks_receiver(const VkExecTarget *target) {
    return target && rt07_receiver_subresource(target->image, target->level, target->base_layer);
}

typedef struct {
    // A zero extent is a closed pass. An empty list leaves the open extent unknown.
    VkExtent2D extent[4];
    unsigned count;
} Rt07NoAttPasses;

static int rt07_record_noatt_extent(Rt07NoAttPasses *passes, VkExtent2D extent) {
    for (unsigned i = 0; i < passes->count; i++) {
        if (passes->extent[i].width == extent.width && passes->extent[i].height == extent.height) return 1;
    }
    if (passes->count == sizeof passes->extent / sizeof *passes->extent) return 0;
    passes->extent[passes->count++] = extent;
    return 1;
}

static int rt07_plan_extent_scissor_empty(const VkExec *plan, VkExtent2D extent, int scale) {
    if (!plan->has_scissor) return 0;
    VkRect2D scissor = vk_exec_scissor_for_extent(&plan->scissor, extent.width, extent.height, scale);
    return !scissor.extent.width || !scissor.extent.height;
}

static int rt07_plan_scissor_empty(const VkExec *plan, const p_set_rt *targets, int same_targets, int visible,
                                   Rt07NoAttPasses *noatt, int draw) {
    Rt07NoAttPasses previous = plan->in_pass ? *noatt : (Rt07NoAttPasses){.count = 1};
    if (draw) noatt->count = 0;
    if (same_targets) return !visible;
    int empty = rt07_empty_scissor(plan);
    Rt07PlanPass pass;
    if (vk_contact_strength() || !rt07_plan_cached_pass(targets, &pass)) return empty;
    if (pass.width != UINT32_MAX)
        return empty || rt07_plan_extent_scissor_empty(plan, (VkExtent2D){pass.width, pass.height}, pass.scale);
    if (!previous.count) return empty;

    VkExtent2D requested;
    vk_exec_noatt_dims(plan, &requested.width, &requested.height);
    Rt07NoAttPasses next = {0};
    int all_clipped = 1;
    for (unsigned i = 0; i < previous.count; i++) {
        VkExtent2D extent = previous.extent[i];
        if (!extent.width || vk_exec_noatt_extent_grows(requested.width, requested.height, extent.width, extent.height))
            extent = requested;
        if (draw && !rt07_record_noatt_extent(&next, extent)) return empty;
        all_clipped &= rt07_plan_extent_scissor_empty(plan, extent, pass.scale);
    }
    if (draw) *noatt = next;
    return empty || all_clipped;
}

static int rt07_plan_draw_preserves_inputs(const VkExec *plan, const p_set_rt *targets, int prim) {
    Rt07PlanPass pass;
    if (!rt07_points.plan_read_only_fs || vk_contact_strength() || !rt07_plan_cached_pass(targets, &pass))
        return 0;
    VkPipeState state = plan->pipe;
    state.fs = rt07_points.plan_read_only_fs;
    for (unsigned i = 0; i < 8; i++) {
        state.color_fmt[i] = pass.color[i].image ? pass.color[i].nvn_format : 0;
        if (!rt07_target_tracks_receiver(&pass.color[i])) pass.color[i].image = VK_NULL_HANDLE;
    }
    int has_depth = pass.depth.image && (pass.depth.aspect & VK_IMAGE_ASPECT_DEPTH_BIT);
    return !rt07_draw_can_write_color_or_depth(&state, prim, has_depth,
                                               has_depth && rt07_target_tracks_receiver(&pass.depth), pass.color, targets->n);
}

static int rt07_plan_clear_preserves_inputs(const p_set_rt *targets, int index, const p_clear_ds *clear_ds,
                                            int *may_open) {
    Rt07PlanPass pass;
    *may_open = vk_exec_target_has_storage(clear_ds ? targets->depth : targets->color[index]);
    if (!rt07_plan_cached_pass(targets, &pass)) return 0;
    const VkExecTarget *target = clear_ds ? &pass.depth : vk_exec_clear_color_target(pass.color, targets->n, index);
    if (!target || !target->image || (clear_ds && !vk_exec_clear_ds_aspects(clear_ds, target->aspect))) {
        *may_open = 0;
        return 1;
    }
    return !vk_contact_strength() && !rt07_target_tracks_receiver(target);
}

// Use the same image identity and subresource as native proof retirement.
static int rt07_plan_image_write(const tex_t *tex, const view_t *view, int has_view, const NVNcopyRegion *region) {
    VkTexImage image;
    if (vk_contact_strength() || !rt07_peek_unbound_2d(tex, &image)) return -1;
    uint32_t level = has_view && view->set_levels ? view->base_level : 0;
    uint32_t layer = has_view && view->set_layers ? view->min_layer : 0;
    return rt07_receiver_subresource(image.image, level, layer + (uint32_t)region->zoffset);
}

static int rt07_plan_points(const VkExec *ex) {
    if (!ex->rt07_op) return 0;
    // Uniform snapshots contain imported host pools. Bound attachments use device allocations.
    const op_hdr *returns[VK_EXEC_CALL_DEPTH];
    unsigned depth = ex->rt07_call_depth;
    memcpy(returns, ex->rt07_returns, depth * sizeof *returns);
    const uint64_t *handles = ex->rt07_handles;
    unsigned remaining = ex->rt07_handle_count;
    const op_hdr *op = ex->rt07_op;
    const p_set_rt *targets = &ex->rt;
    uint64_t draw_number = ex->fr.draws_seen;
    VkExec state = {.pipe = ex->pipe, .fence = ex->fence, .has_vp = ex->has_vp, .in_pass = ex->in_pass,
                    .pass_w = 800, .pass_h = 448, .has_scissor = ex->has_scissor, .scissor = ex->scissor,
                    .copy_stride = ex->copy_stride};
    state.tex[NVN_SHADER_STAGE_FRAGMENT][0] = ex->tex[NVN_SHADER_STAGE_FRAGMENT][0];
    memcpy(state.vbuf, ex->vbuf, sizeof state.vbuf);
    memcpy(state.vp[0], ex->vp[0], sizeof state.vp[0]);
    memcpy(state.depth_range, ex->depth_range, sizeof state.depth_range);
    p_bind_buf *vs = state.ubo[NVN_SHADER_STAGE_VERTEX], *fs = state.ubo[NVN_SHADER_STAGE_FRAGMENT];
    memcpy(vs, ex->ubo[NVN_SHADER_STAGE_VERTEX], 2 * sizeof *vs);
    memcpy(fs, ex->ubo[NVN_SHADER_STAGE_FRAGMENT], 2 * sizeof *fs);
    // Replay has already evaluated any predicate before the current packet.
    int rendering = !ex->render_disabled, conditional = 0;
    VkRect2D scissor = vk_exec_scissor(&state);
    int visible = scissor.extent.width && scissor.extent.height;
    int same_program = 1, same_targets = 1, same_depth = 1, may_write = 0;
    Rt07NoAttPasses noatt = {0}, skipped = {0};
    int vertex_bound = rt07_stage_bound(ex->prog, &ex->prog_st[0]);
    int compute_bound = rt07_stage_bound(ex->prog, &ex->prog_st[2]);
    unsigned write_count = 0, depth_writes = 0;
    int uniform_update_seen = 0;
    Rt07Write writes[16];
    for (unsigned steps = 0; steps < 32768; steps++) {
        if (!op || op->size < sizeof *op || (op->size & 7) || op->op >= OP_COUNT_) return 0;
        const void *payload = nvn_op_payload(op);
        switch (op->op) {
        case OP_END:
            if (depth) op = returns[--depth];
            else if (remaining) op = nvn_op_first(*handles++), remaining--;
            else return 1;
            continue;
        case OP_CALL:
            if (depth == VK_EXEC_CALL_DEPTH) return 0;
            returns[depth++] = nvn_op_next(op);
            // fall through
        case OP_JUMP:
            op = nvn_op_first(((const p_jump *)payload)->target);
            continue;
        case OP_BIND_UBO: {
            const p_bind_buf *binding = payload;
            if (binding->index >= 0 && binding->index < 2) {
                if (binding->stage == NVN_SHADER_STAGE_VERTEX) vs[binding->index] = *binding;
                if (binding->stage == NVN_SHADER_STAGE_FRAGMENT) fs[binding->index] = *binding;
            }
            break;
        }
        case OP_BIND_PROGRAM: {
            const p_bind_program *program = payload;
            same_program = program->prog == ex->prog && program->serial == ex->prog_serial &&
                           program->stages == ex->prog_stages &&
                           !memcmp(program->st, ex->prog_st, sizeof ex->prog_st);
            vertex_bound = rt07_stage_bound(program->prog, &program->st[0]);
            compute_bound = rt07_stage_bound(program->prog, &program->st[2]);
            break;
        }
        case OP_SET_RT:
            // Native set_rt closes the pass only when attachments change.
            if (memcmp(targets, payload, sizeof *targets)) state.in_pass = 0;
            targets = payload;
            same_targets = !memcmp(&ex->rt, targets, sizeof ex->rt);
            same_depth = rt07_depth_texture(targets->depth, ex->rt.depth);
            break;
        case OP_BARRIER:
            if (!vk_exec_barrier_may_merge(ex, ((const p_barrier *)payload)->bits))
                state.in_pass = 0;
            break;
        case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_BIND_VBUF:
        case OP_BIND_TEX:
            vk_exec_bind(&state, op->op, payload);
            break;
        case OP_VIEWPORTS: {
            const p_viewports *viewports = payload;
            state.has_vp = 1;
            if (!viewports->first && viewports->n > 0) memcpy(state.vp[0], viewports->v[0], sizeof state.vp[0]);
            break;
        }
        case OP_SCISSOR:
            state.scissor = *(const p_scissor *)payload;
            state.has_scissor = 1;
            scissor = vk_exec_scissor(&state);
            visible = scissor.extent.width && scissor.extent.height;
            break;
        case OP_DEPTH_RANGE: {
            const p_depth_range *range = payload;
            state.depth_range[0] = range->n;
            state.depth_range[1] = range->f;
            break;
        }
        case OP_RASTER_DISCARD:
            state.pipe.raster_discard = ((const p_flag *)payload)->value != 0;
            break;
        case OP_RENDER_ENABLE: case OP_RENDER_COND:
            // Replay evaluates the condition once. Draws advance the enabled path until the next render command.
            if (conditional && state.in_pass) {
                if (!skipped.count) noatt.count = 0;
                for (unsigned i = 0; noatt.count && i < skipped.count; i++) {
                    if (!rt07_record_noatt_extent(&noatt, skipped.extent[i])) noatt.count = 0;
                }
            }
            conditional = op->op == OP_RENDER_COND;
            if (conditional) skipped = state.in_pass ? noatt : (Rt07NoAttPasses){.count = 1};
            else rendering = ((const p_flag *)payload)->value != 0;
            break;
        case OP_DRAW_IDX: {
            const p_draw_idx *draw = payload;
            if (draw->count <= 0 || draw->itype < NVN_INDEX_TYPE_UNSIGNED_BYTE ||
                draw->itype > NVN_INDEX_TYPE_UNSIGNED_INT) {
                draw_number++;
                break;
            }
            VkMemSpan indices;
            uint32_t index_size = 1u << (unsigned)draw->itype;
            if (!vk_exec_resolve_draw_indices(draw, (uint64_t)draw->count * index_size, index_size, &indices, 0)) {
                draw_number++;
                break;
            }
            const float *v = state.vp[0];
            VkViewport viewport = {0,448,800,-448,state.depth_range[0],state.depth_range[1]};
            if (state.has_vp) {
                viewport.x = v[0];
                viewport.y = v[1] + v[3];
                viewport.width = v[2];
                viewport.height = -v[3];
            }
            if ((rendering || conditional) && visible && same_program && same_targets && rt07_point_packet(draw) &&
                rt07_point_state(&state.pipe) && rt07_point_viewport(viewport) &&
                fs[0].addr == vs[0].addr && fs[1].addr == vs[1].addr) {
                if (may_write) return 0;
                float light[8][4];
                const uint8_t *bytes = rt07_plan_read(ex, &fs[1], sizeof light, writes, write_count);
                if (!bytes) return 0;
                memcpy(light, bytes, sizeof light);
                if (rt07_warm_light(light)) {
                    const uint8_t *camera = rt07_plan_read(ex, &fs[0], 16 * 16, writes, write_count);
                    if (!camera) return 0;
                    Rt07Point point;
                    if (rt07_point_position(camera, light, &point)) {
                        int admitted = rt07_planned_draw(&state, draw, &point, writes, write_count);
                        if (admitted < 0 || (admitted && conditional)) return 0;
                        if (admitted) rt07_plan_candidate(rt07_points.choices, &point, draw_number, depth_writes);
                    }
                }
            }
            // fall through
        }
        case OP_DRAW: case OP_DRAW_IDX_IND: {
            draw_number++;
            if (op->op == OP_DRAW && ((const p_draw *)payload)->count <= 0) break;
            if (!(rendering || conditional)) break;
            if (op->op == OP_DRAW_IDX_IND) {
                VkMemSpan args, indices;
                if (!vk_exec_resolve_draw_indirect(payload, &args, &indices, 0)) break;
            }
            int clipped = rt07_plan_scissor_empty(&state, targets, same_targets, visible, &noatt, 1);
            // prepare_draw can open a pass before it rejects a scissor or program.
            state.in_pass = 1;
            if (clipped || (!vertex_bound && (same_targets || rt07_pass_preserves_inputs(targets)))) break;
            // Replay can still skip a possible depth writer during pipeline or resource preparation.
            int prim = op->op == OP_DRAW ? ((const p_draw *)payload)->prim :
                       op->op == OP_DRAW_IDX ? ((const p_draw_idx *)payload)->prim :
                                             ((const p_draw_idx_ind *)payload)->prim;
            if (same_program && !same_targets && rt07_plan_draw_preserves_inputs(&state, targets, prim))
                break;
            if (visible && same_depth && state.pipe.ds.dt && state.pipe.ds.dw &&
                rt07_fragments_can_pass(&state.pipe, prim, 1) &&
                rt07_base_subresource(&targets->dview, targets->has_dview))
                depth_writes++;
            may_write |= !same_program || !same_targets;
            break;
        }
        case OP_UPDATE_UB: {
            const p_update_ub *update = payload;
            VkMemSpan span;
            if (update->size && vk_mem_resolve(update->dst, update->size, &span)) {
                // The first backed update initializes the native overlay mode.
                uniform_update_seen = 1;
                if (rt07_plan_uniform_overlay_blocked(ex, update, writes, write_count)) state.in_pass = 0;
                may_write |= !rt07_plan_write_span(writes, &write_count, update->dst, update->size, span, 0);
            }
            break;
        }
        case OP_COPY_B2B: case OP_CLEAR_BUF: {
            const p_copy_b2b *copy = op->op == OP_COPY_B2B ? payload : NULL;
            const p_clear_buf *fill = copy ? NULL : payload;
            uint64_t src = copy ? copy->src : 0;
            uint64_t dst = copy ? copy->dst : fill->addr;
            uint64_t left = copy ? copy->size : fill->size;
            int admitted_prefix = 1;
            while (left) {
                VkMemSpan span;
                int admitted = 1;
                uint64_t n = copy ? vk_exec_buffer_copy_write(src, dst, left, &span, &admitted)
                                  : vk_exec_buffer_fill_write(dst, left, &span);
                if (!n) break;
                // Native replay stops at the first rejected chunk.
                admitted_prefix &= admitted;
                if (admitted_prefix) state.in_pass = 0;
                int foreign = admitted_prefix && vk_exec_ub_tracks_foreign_writes(ex, uniform_update_seen);
                if (!rt07_plan_write_span(writes, &write_count, dst, n, span, foreign)) {
                    may_write = 1;
                    break;
                }
                src += n, dst += n, left -= n;
            }
            break;
        }
        case OP_COPY_STRIDE:
            state.copy_stride = ((const p_copy_stride *)payload)->stride;
            break;
        case OP_COPY_T2B: {
            const p_copy_b2t *copy = payload;
            VkMemSpan span;
            uint64_t bytes;
            int admission = vk_exec_peek_buffer_image_copy(&state, copy, &bytes, &span);
            if (!admission) break;
            VkTexImage source;
            if (admission < 0 || !rt07_peek_unbound_2d(copy->tex, &source)) {
                may_write = 1;
                break;
            }
            state.in_pass = 0;
            may_write |= !rt07_plan_write_span(writes, &write_count, copy->src, bytes, span,
                                              vk_exec_ub_tracks_foreign_writes(ex, uniform_update_seen));
            break;
        }
        case OP_COPY_B2T: {
            if (!vk_exec_image_copy_may_record(&state, op->op, payload)) break;
            const p_copy_b2t *copy = payload;
            int effect = rt07_plan_image_write(copy->tex, &copy->view, copy->has_view, &copy->r);
            if (effect < 0) may_write = 1;
            else {
                state.in_pass = 0;
                depth_writes += effect;
            }
            break;
        }
        case OP_COPY_T2T: {
            if (!vk_exec_image_copy_may_record(&state, op->op, payload)) break;
            const p_copy_t2t *copy = payload;
            VkTexImage source;
            int effect = rt07_plan_image_write(copy->dst, &copy->dv, copy->has_dv, &copy->dr);
            // Acquiring a mirrored or uncached source can also record an upload.
            if (effect < 0 || !rt07_peek_unbound_2d(copy->src, &source)) may_write = 1;
            else {
                state.in_pass = 0;
                depth_writes += effect;
            }
            break;
        }
        case OP_CLEAR_TEX: {
            const p_clear_tex *clear = payload;
            const tex_t *tex = clear->tex;
            const NVNcopyRegion *r = &clear->r;
            if (!tex || (clear->mask & 15) != 15 || r->xoffset || r->yoffset ||
                (clear->has_view && clear->view.set_format && clear->view.format != tex->d.format) ||
                !vk_exec_texture_clear_may_record(clear))
                break;
            int effect = rt07_plan_image_write(tex, &clear->view, clear->has_view, r);
            if (effect < 0) {
                may_write = 1;
                break;
            }
            state.in_pass = 0;
            if (!effect) break;
            int is_depth = rt07_depth_texture(tex, ex->rt.depth);
            int format = is_depth ? NVN_FORMAT_DEPTH32F : NVN_FORMAT_R32F;
            int certified = is_depth || tex->serial == rt07_points.linear_serial;
            if (certified && r->depth <= 1 && rt07_plan_attachment(tex, &clear->view, clear->has_view, format, 0))
                return 1;
            depth_writes++;
            break;
        }
        case OP_DISPATCH: {
            const p_dispatch *dispatch = payload;
            if (compute_bound && dispatch->x > 0 && dispatch->y > 0 && dispatch->z > 0) may_write = 1;
            break;
        }
        case OP_DISPATCH_IND: {
            const p_dispatch_ind *dispatch = payload;
            VkMemSpan args;
            if (compute_bound && vk_exec_resolve_indirect(dispatch->ind, sizeof(VkDispatchIndirectCommand), &args)) may_write = 1;
            break;
        }
        case OP_REPORT_COUNTER: {
            const p_report_counter *report = payload;
            if (!nvn_gpu_only(report->addr))
                may_write |= !rt07_plan_write(writes, &write_count, report->addr, sizeof(NVNcounterData));
            break;
        }
        case OP_SIGNAL_EVENT: {
            const p_signal_event *event = payload;
            may_write |= !rt07_plan_write(writes, &write_count, (uintptr_t)event->val, sizeof *event->val);
            break;
        }
        case OP_CLEAR_DS: {
            const p_clear_ds *clear = payload;
            const VkImageAspectFlags aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
            if (!(rendering || conditional) || !vk_exec_clear_ds_aspects(clear, aspects)) break;
            int clipped = rt07_plan_scissor_empty(&state, targets, same_targets, visible, &noatt, 0);
            int may_open;
            int preserves = rt07_plan_clear_preserves_inputs(targets, 0, clear, &may_open);
            if (may_open) {
                state.in_pass = 1;
                noatt.count = 0;
            }
            if (clipped) break;
            if (same_depth) {
                if (!visible || !clear->depth_mask || !rt07_base_subresource(&targets->dview, targets->has_dview)) break;
                // Other attachments can shrink the native pass, but any nonempty extent includes its origin.
                if (!conditional && (same_targets || (!scissor.offset.x && !scissor.offset.y &&
                    rt07_plan_attachment(targets->depth, &targets->dview, targets->has_dview, NVN_FORMAT_DEPTH32F, 0))))
                    return 1;
                depth_writes++;
                break;
            }
            if (preserves) break;
            may_write |= !same_targets;
            break;
        }
        case OP_CLEAR_COLOR: {
            const p_clear_color *clear = payload;
            if (!(rendering || conditional) || (clear->mask & 15) != 15 ||
                clear->index < 0 || clear->index >= 8 || clear->index >= targets->n)
                break;
            const tex_t *tex = targets->color[clear->index];
            int clipped = rt07_plan_scissor_empty(&state, targets, same_targets, visible, &noatt, 0);
            int may_open;
            int preserves = rt07_plan_clear_preserves_inputs(targets, clear->index, NULL, &may_open);
            if (may_open) {
                state.in_pass = 1;
                noatt.count = 0;
            }
            if (clipped || preserves) break;
            if (rt07_linear_texture(tex)) {
                int i = clear->index;
                if (!rt07_base_subresource(&targets->cview[i], targets->has_cview[i])) break;
                if (!conditional && visible && !scissor.offset.x && !scissor.offset.y &&
                    tex->serial == rt07_points.linear_serial &&
                    rt07_plan_attachment(tex, &targets->cview[i], targets->has_cview[i], NVN_FORMAT_R32F, 0))
                    return 1;
                depth_writes++;
                break;
            }
            may_write |= !same_targets;
            break;
        }
        default:
            break;
        }
        // Transfers, barriers and target changes that close the pass do so on both predicate paths.
        if (conditional && !state.in_pass) skipped = (Rt07NoAttPasses){.count = 1};
        op = nvn_op_next(op);
    }
    return 0;
}

static int rt07_same_program(const VkExec *ex) {
    return rt07_points.plan_program == ex->prog && rt07_points.plan_serial == ex->prog_serial &&
           rt07_points.plan_stage_mask == ex->prog_stages &&
           !memcmp(rt07_points.plan_stages, ex->prog_st, sizeof ex->prog_st);
}

void vk_rt07_plan_draw(const VkExec *ex, const p_draw_idx *packet) {
    if (!rt07_points.count || rt07_points.plan_started || !rt07_points.program_known ||
        !rt07_point_packet(packet) || !rt07_same_program(ex) || !rt07_points.depth_copied ||
        rt03_frame.fence != ex->fence || ex->rt.n != 3 ||
        !rt07_plan_attachment(ex->rt.depth, &ex->rt.dview, ex->rt.has_dview, NVN_FORMAT_DEPTH32F, 0) ||
        (uint64_t)(uintptr_t)ex->rt.depth->mem != rt07_points.resolved_address ||
        !rt07_plan_attachment(ex->rt.color[0], &ex->rt.cview[0], ex->rt.has_cview[0], NVN_FORMAT_R11G11B10F, 0) ||
        !rt07_plan_attachment(ex->rt.color[1], &ex->rt.cview[1], ex->rt.has_cview[1], NVN_FORMAT_R11G11B10F, 1) ||
        ex->rt.color[0]->mem != ex->rt.color[1]->mem ||
        !rt07_plan_attachment(ex->rt.color[2], &ex->rt.cview[2], ex->rt.has_cview[2], NVN_FORMAT_RGBA8, 0))
        return;
    rt07_points.plan_targets = ex->rt;
    rt07_points.plan_started = 1;
    rt07_points.plan_ready = rt07_plan_points(ex);
}

static const Rt07Point *rt07_planned_point(unsigned slot, uint64_t draw_number) {
    const Rt07Choice *choice = &rt07_points.choices[slot];
    // A predicted position and the old position can both be occupied after an arrival or intensity change.
    if (!rt07_points.plan_ready || choice->distinct_positions || choice->depth_conflict) return NULL;
    // A match also names the replayed command occurrence, even when a command handle is called twice.
    if (choice->count == 1) return draw_number == choice->sole_draw ? &choice->sole : NULL;
    return choice->corroborations == 1 && draw_number == choice->corroborated_draw ? &choice->corroborated : NULL;
}

int vk_rt07_point_ready(uint64_t draw_number) {
    Rt07Point point = rt07_points.current;
    rt07_offer_point(&rt07_points.fresh, point);
    unsigned slot = RT07_LIGHT_LIMIT;
    float best = 0;
    for (unsigned i = 0; i < rt07_points.count; i++) {
        float cost = rt07_track_cost(&rt07_points.tracks[i], &point);
        if (cost >= 1) continue;
        const Rt07Point *wanted = rt07_planned_point(i, draw_number);
        int planned = wanted && rt07_same_position(wanted, &point) && rt07_same_profile(wanted, &point);
        point.priority = planned ? cost - 8 : cost;
        rt07_offer_point(&rt07_points.matches[i], point);
        if (!planned) continue;
        if (cost < best) {
            best = cost;
            slot = i;
        } else if (cost == best) {
            slot = RT07_LIGHT_LIMIT;
        }
    }
    if (slot == RT07_LIGHT_LIMIT || (rt07_points.seen & (1u << slot)) || rt07_points.tracks[slot].pending)
        return 0;
    rt07_points.current_slot = slot;
    return 1;
}

static void rt07_present_points(void) {
    rt_log("rt07: frame %u, %u point draws, %u admitted, %u traced, %u native, at most %u of %u queries",
           rt04_step, rt07_points.observed, rt07_points.admitted, rt07_points.applied,
           rt07_points.observed - rt07_points.applied, rt07_points.rays, RT07_RAY_LIMIT);

    // Keep exact positions first, then choose distinct observations for the two tracks.
    const Rt07PointList *a = &rt07_points.matches[0], *b = &rt07_points.matches[1];
    unsigned chosen[RT07_LIGHT_LIMIT] = {a->count, b->count};
    float best = 2;
    for (unsigned i = 0; i <= a->count; i++) {
        for (unsigned j = 0; j <= b->count; j++) {
            if (i < a->count && j < b->count && rt07_same_position(&a->points[i], &b->points[j])) continue;
            float cost = (i < a->count ? a->points[i].priority : 1)
                       + (j < b->count ? b->points[j].priority : 1);
            if (cost < best) {
                best = cost;
                chosen[0] = i;
                chosen[1] = j;
            }
        }
    }
    unsigned n = 0;
    Rt07Track next[RT07_LIGHT_LIMIT];
    for (unsigned i = 0; i < rt07_points.count; i++) {
        const Rt07PointList *matches = &rt07_points.matches[i];
        if (chosen[i] == matches->count) continue;
        const Rt07Point point = matches->points[chosen[i]];
        const Rt07Track *track = &rt07_points.tracks[i];
        // Proximity alone does not carry over motion when the light profile also changes.
        int pending = rt07_points.count == RT07_LIGHT_LIMIT && rt07_track_cost(track, &point) > 0 &&
                      !rt07_same_profile(&track->position, &point);
        next[n] = (Rt07Track){.position = point, .expected = point, .pending = pending};
        if (!pending) {
            for (unsigned j = 0; j < 3; j++)
                next[n].expected.world[j] += point.world[j] - track->position.world[j];
        }
        n++;
    }
    for (unsigned i = 0; i < rt07_points.fresh.count && n < RT07_LIGHT_LIMIT; i++) {
        const Rt07Point point = rt07_points.fresh.points[i];
        if (!n || !rt07_same_position(&point, &next[0].position)) {
            // Wait for one more observation before replacing a light in a full selection.
            next[n++] = (Rt07Track){.position = point, .expected = point,
                                  .pending = rt07_points.count == RT07_LIGHT_LIMIT};
        }
    }
    memcpy(rt07_points.tracks, next, n * sizeof *next);
    rt07_points.count = n;
    if (!n) rt07_points.program_known = 0;
    rt07_points.depth = rt07_points.resolved_depth = rt07_points.tile_depth = VK_NULL_HANDLE;
    rt07_points.tiles = (VkDescriptorBufferInfo){0};
    rt07_points.tile_fence = 0;
    rt07_points.copy_pending = rt07_points.depth_copied = rt07_points.no_color_depth_draws = 0;
    rt07_points.matches[0].count = rt07_points.matches[1].count = rt07_points.fresh.count = 0;
    rt07_points.seen = rt07_points.exact = rt07_points.observed = 0;
    rt07_points.plan_started = rt07_points.plan_ready = 0;
    memset(rt07_points.choices, 0, sizeof rt07_points.choices);
    rt07_points.admitted = rt07_points.applied = rt07_points.rays = 0;
}

static int rt07_proxy_buffer(void *output, uint64_t address, size_t size, uint64_t signature) {
    VkMemSpan span;
    if (!address || !vk_mem_resolve(address, size, &span) || vk_mem_span_inplace(&span) != 1 ||
        vk_mem_gpu_write_pending(address, size))
        return 0;
    memcpy(output, (const void *)(uintptr_t)address, size);
    const uint8_t *bytes = output;
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < size; i++) hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    return hash == signature;
}

static unsigned rt07_proxy_rays(VkExec *ex, const VkPipeState *state, const p_draw_idx *packet) {
    const NVNbufferRange *range = rt07_proxy_range(ex, state);
    if (!range) return 0;
    uint16_t indices[RT07_PROXY_INDICES];
    _Float16 vertices[RT07_PROXY_VERTICES * 8];
    if (!rt07_proxy_buffer(indices, packet->ibuf, sizeof indices, 0xb8da914a8af3e765ull) ||
        !rt07_proxy_buffer(vertices, range->address, sizeof vertices, 0x8a63139f6f9ddc89ull)) return 0;
    const uint8_t *bytes = vk_exec_snapshot_uniform(ex, GFX_STAGE_VS, 3, 16 * 16);
    const uint8_t *params = vk_exec_snapshot_uniform(ex, GFX_STAGE_VS, 4, 8 * 16);
    if (!bytes || !params) return 0;
    float projection[4][4], light[5][4], pixel[RT07_PROXY_VERTICES][2];
    memcpy(projection, bytes, sizeof projection);
    memcpy(light, params, sizeof light);
    for (unsigned i = 0; i < RT07_PROXY_VERTICES; i++) {
        float v[3];
        for (unsigned j = 0; j < 3; j++)
            v[j] = fmaf((float)vertices[i * 8 + j] * light[0][0], 2, light[4][j]);
        const float *r = projection[3];
        float w = fmaf(v[2], r[2], fmaf(v[1], r[1], v[0] * r[0])) + r[3];
        if (!(w >= 1)) return 0;
        for (unsigned j = 0; j < 2; j++) {
            r = projection[j];
            float coord = fmaf(v[2], r[2], fmaf(v[1], r[1], v[0] * r[0])) + r[3];
            pixel[i][j] = (1 + (j ? -coord : coord) / w) * (j ? 224 : 400);
            if (!isfinite(pixel[i][j])) return 0;
        }
    }
    unsigned rays = 0;
    for (unsigned i = 0; i < RT07_PROXY_INDICES; i += 3) {
        unsigned area = 1;
        for (unsigned j = 0; j < 2; j++) {
            float x = pixel[indices[i]][j], y = pixel[indices[i+1]][j], z = pixel[indices[i+2]][j];
            // Charge the clipped bounding rectangle of every triangle, including culled ones and a pixel of padding.
            float lo = fmaxf(0, floorf(fminf(x, fminf(y, z))) - 1);
            float hi = fminf(j ? 448 : 800, ceilf(fmaxf(x, fmaxf(y, z))) + 1);
            area *= (unsigned)fmaxf(0, hi - lo);
        }
        rays += area;
    }
    return rays;
}

static int rt07_point_parameters(VkExec *ex, Rt07Point *point) {
    if (ex->ubo[NVN_SHADER_STAGE_FRAGMENT][0].addr != ex->ubo[NVN_SHADER_STAGE_VERTEX][0].addr ||
        ex->ubo[NVN_SHADER_STAGE_FRAGMENT][1].addr != ex->ubo[NVN_SHADER_STAGE_VERTEX][1].addr)
        return 0;
    const uint8_t *light_bytes = vk_exec_snapshot_uniform(ex, GFX_STAGE_FS, 4, 8 * 16);
    const uint8_t *camera_bytes = vk_exec_snapshot_uniform(ex, GFX_STAGE_FS, 3, 16 * 16);
    if (!light_bytes || !camera_bytes) return 0;
    float light[8][4];
    memcpy(light, light_bytes, sizeof light);
    return rt07_warm_light(light) && rt07_point_position(camera_bytes, light, point);
}

const GfxShader *vk_rt07_point_shader(VkExec *ex, const VkPipeState *state, const p_draw_idx *packet,
                                     VkViewport viewport) {
    if (!rt07_point_packet(packet) ||
        state->samples != 1 || state->prim != NVN_DRAW_PRIMITIVE_TRIANGLES || state->prim_restart ||
        !rt07_point_state(state) || !rt07_point_viewport(viewport) ||
        ex->pass_ncolor != 3 || ex->pass_layers != 1 || ex->depth.format != VK_FORMAT_D32_SFLOAT ||
        !rt05_sunlight_target(&ex->depth) ||
        ex->color[0].format != VK_FORMAT_B10G11R11_UFLOAT_PACK32 || ex->color[0].image != ex->color[1].image ||
        ex->color[0].base_layer || ex->color[1].base_layer != 1 || ex->color[0].level || ex->color[1].level ||
        ex->color[2].format != VK_FORMAT_R8G8B8A8_UNORM ||
        shader_hash(state->vs) != 0xa2017299d1a04b7dull || shader_hash(state->fs) != 0x7da836ffc48198f6ull)
        return NULL;
    if (!vk_rt03_warm) {
        rt07_points.observed++;
        if (rt03_frame.fence != ex->fence || ex->depth.image != rt07_points.resolved_depth ||
            !rt07_points.depth_copied || !vk_rt07_scene_built()) return NULL;
        Rt07Point point;
        if (rt07_plan_receiver(ex) != 1 || !rt07_point_parameters(ex, &point)) return NULL;
        if (!rt07_points.program_known) {
            memcpy(rt07_points.plan_stages, ex->prog_st, sizeof ex->prog_st);
            rt07_points.plan_program = ex->prog;
            rt07_points.plan_read_only_fs = vk_exec_shader_may_write_storage(state->vs) ||
                                           vk_exec_shader_may_write_storage(state->fs) ? NULL : state->fs;
            rt07_points.plan_serial = ex->prog_serial;
            rt07_points.plan_stage_mask = ex->prog_stages;
            rt07_points.program_known = 1;
        }
        if (!rt07_same_program(ex) ||
            (rt07_points.plan_started && memcmp(&rt07_points.plan_targets, &ex->rt, sizeof ex->rt)))
            return NULL;
        rt07_points.admitted++;
        if (rt07_points.exact == (1u << RT07_LIGHT_LIMIT) - 1) return NULL;
        unsigned rays = rt07_proxy_rays(ex, state, packet);
        if (!rays || rays > RT07_POINT_RAY_LIMIT) return NULL;
        rt07_points.current = point;
        rt07_points.current_rays = rays;
    }
    static const GfxShader *variant;
    static int tried;
    if (!tried) {
        tried = 1;
        uint64_t words;
        size_t patched_words;
        const uint32_t *source = gfx_shader_spirv(state->fs, &words);
        uint32_t *patched = vk_rt07_light_spirv(source, (size_t)words, RT07_LIGHT_BINDING, &patched_words);
        if (patched)
            variant = gfx_shader_storage_variant(state->fs, patched, patched_words,
                                                 RT07_LIGHT_BINDING, GFX_SSBO_RT07_SCENE, 0);
        free(patched);
    }
    return variant;
}

void vk_rt07_point_recorded(void) {
    const float *p = rt07_points.current.world;
    rt_log("rt07: selected point %.4f %.4f %.4f", (double)p[0], (double)p[1], (double)p[2]);
    unsigned slot = rt07_points.current_slot;
    rt07_points.seen |= 1u << slot;
    if (rt07_same_position(&rt07_points.current, &rt07_points.tracks[slot].position))
        rt07_points.exact |= 1u << slot;
    rt07_points.rays += rt07_points.current_rays;
    rt07_points.applied++;
}

static int rt07_depth_quad(const VkExec *ex, const VkPipeState *state, VkViewport viewport, const p_draw_idx *packet) {
    return packet && packet->count == 6 && packet->itype == NVN_INDEX_TYPE_UNSIGNED_BYTE &&
           packet->instances == 350 && ex->pass_layers == 1 && rt05_sunlight_target(&ex->depth) &&
           rt05_fullscreen_producer(ex, state, viewport) && state->ds.dt && state->ds.dw &&
           state->ds.df == NVN_DEPTH_FUNC_ALWAYS && !state->ds.st;
}

// The half-depth pass binds a subrange of the same per-tile buffer used by the native device-depth resolve.
static void rt07_depth_draw(VkExec *ex, const VkPipeState *state, VkViewport viewport, const p_draw_idx *packet) {
    int has_depth = ex->pass_depth != VK_FORMAT_UNDEFINED;
    if (!rt07_draw_can_write_color_or_depth(state, state->prim, has_depth, has_depth, ex->color, ex->pass_ncolor)) {
        rt07_points.no_color_depth_draws++;
        return;
    }
    enum { tile_count = 350, tile_bytes = 16, tile_offset = 448 };
    const uint64_t tile_address = ex->ssbo[NVN_SHADER_STAGE_VERTEX][0].addr;
    if (ex->pass_ncolor == 8 && ex->pass_w == 800 && ex->pass_h == 448 &&
        ex->depth.format == VK_FORMAT_D16_UNORM && ex->color[7].format == VK_FORMAT_R32_SFLOAT && shader_hash(state->vs) == 0xe5b7b53fff4c5a9bull &&
        shader_hash(state->fs) == 0xab5dc86e95207e85ull) {
        rt07_points.tile_depth = VK_NULL_HANDLE;
        if (rt07_depth_quad(ex, state, viewport, packet) && rt05_sunlight_target(&ex->color[7]) &&
            tile_address && !(tile_address & 15)) {
            rt07_points.tiles = vk_exec_storage_descriptor(ex, GFX_STAGE_VS, 0, tile_count * tile_bytes);
            rt07_points.tile_depth = ex->color[7].image;
            rt07_points.tile_fence = ex->fence;
        }
    }
    if (!rt07_points.depth || ex->fence != rt03_frame.fence) return;
    if (ex->pass_ncolor == 1 && ex->color[0].image == rt07_points.depth && !ex->color[0].level && !ex->color[0].base_layer &&
        shader_hash(state->vs) == 0x520408517a4cccc6ull && shader_hash(state->fs) == 0x9e3096252731437bull) {
        rt07_points.resolved_depth = VK_NULL_HANDLE;
        rt07_points.copy_pending = rt07_points.depth_copied = 0;
        if (ex->depth.format != VK_FORMAT_D32_SFLOAT || !rt05_sunlight_target(&ex->color[0]) ||
            !rt07_depth_quad(ex, state, viewport, packet) || rt07_points.tile_fence != ex->fence ||
            rt07_points.tile_depth != rt07_points.depth || !tile_address || (tile_address & 15))
            return;
        const VkDescriptorBufferInfo tiles = vk_exec_storage_descriptor(ex, GFX_STAGE_VS, 0,
                                                                       tile_offset + tile_count * tile_bytes);
        if (!tiles.buffer || tiles.buffer != rt07_points.tiles.buffer ||
            tiles.offset + tile_offset != rt07_points.tiles.offset) return;
        const uint8_t *vertex = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 3, 148 * 16, 1);
        const uint8_t *fragment = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 3, 7 * 16, 1);
        if (!vertex || !fragment) return;
        uint32_t grid[2];
        float scale[2], projection[3];
        memcpy(grid, vertex + 146 * 16 + 8, sizeof grid);
        memcpy(scale, vertex + 147 * 16, sizeof scale);
        memcpy(projection, fragment + 6 * 16, sizeof projection);
        const float *range = rt03_frame.c4 + 14 * 4;
        if (grid[0] != 25 || grid[1] != 14 || scale[0] != 1 || scale[1] != 1 ||
            projection[0] != range[0] || projection[1] != range[1] || projection[2] != range[1] - range[0])
            return;
        vk_texture_lock();
        const VkTexImage *image = rt05_bound_texture(ex, GFX_STAGE_FS, 0, 1, NULL);
        if (image && image->image == rt07_points.depth) {
            rt07_points.linear_address = image->addr;
            rt07_points.linear_serial = ex->color[0].tex ? ex->color[0].tex->serial : 0;
            rt07_points.resolved_depth = ex->depth.image;
            rt07_points.copy_pending = 1;
        }
        vk_texture_unlock();
        return;
    }
    if (ex->depth.image == rt07_points.resolved_depth && !ex->depth.level && !ex->depth.base_layer &&
        state->ds.dt && state->ds.dw)
        rt07_points.resolved_depth = VK_NULL_HANDLE;
    for (unsigned i = 0; i < ex->pass_ncolor; i++)
        if (ex->color[i].image == rt07_points.depth && !ex->color[i].level && !ex->color[i].base_layer &&
            rt07_color_target_can_write(&ex->color[i], state, i)) {
            rt07_points.depth = rt07_points.resolved_depth = VK_NULL_HANDLE;
            return;
        }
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
                vk_texture_cached_slot_locked(rt03_frame.class_slot, NULL) == image && !image->gone;
    VkImageView view = valid ? vk_exec_target_view(image, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
    vk_texture_unlock();
    return view;
}

static const VkTexImage *rt10_classes(void);
static int rt10_image_target(const VkExecTarget *target, VkFormat format, VkImageAspectFlags aspect,
                             unsigned width, unsigned height);

static int rt10_material_depth(const VkExec *ex) {
    return rt10_image_target(&ex->depth, VK_FORMAT_D16_UNORM, VK_IMAGE_ASPECT_DEPTH_BIT, 1600, 896);
}
static const VkTexImage *rt10_sampled_source(VkExec *ex, int stage, int slot, VkImage expected,
                                             unsigned width, unsigned height, unsigned channels, int linear);

static int rt10_full_frame(VkExec *ex, const VkPipeState *state, VkViewport vp) {
    VkRect2D sc = vk_exec_scissor(ex);
    return !state->raster_discard && state->prim == NVN_DRAW_PRIMITIVE_TRIANGLES &&
        !state->prim_restart && state->samples == 1 && !state->poly.offset_en &&
        state->poly.mode == NVN_POLYGON_MODE_FILL &&
        (state->poly.cull == NVN_FACE_NONE ||
         (state->poly.cull == NVN_FACE_BACK && state->poly.front == NVN_FRONT_FACE_CCW)) &&
        !vk_pipeline_volume_bias(state) && !state->ms.a2c && state->color.alpha_func == NVN_ALPHA_FUNC_ALWAYS &&
        !vp.x && vp.width == ex->pass_w && vp.minDepth == 0 && vp.maxDepth == 1 &&
        ((vp.y == ex->pass_h && vp.height == -(float)ex->pass_h) || (!vp.y && vp.height == ex->pass_h)) &&
        !sc.offset.x && !sc.offset.y && sc.extent.width == ex->pass_w && sc.extent.height == ex->pass_h;
}

static int rt10_class_depth_ubo(VkExec *ex) {
    const uint8_t *u = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 3, 8 * 16, 1);
    if (!u) return 0;
    uint32_t mask;
    float offset;
    memcpy(&mask, u + 16, sizeof mask);
    memcpy(&offset, u + 7 * 16 + 8, sizeof offset);
    return mask == 0xaf && offset == .5f;
}

static void rt05_material_draw(VkExec *ex, const VkPipeState *state, VkViewport viewport, const p_draw_idx *packet) {
    int ready = vk_rt10_water ? vk_rt10_transport_ready() || vk_rt11_caustic_binding(ex).buffer : vk_rt03_ready;
    if (!ready || !ex->depth.image || ex->fence != rt03_frame.fence ||
        ex->pass_w != 1600 || ex->pass_h != 896 || ex->color[0].image != rt03_frame.scene ||
        ex->depth.format != VK_FORMAT_D16_UNORM || !ex->depth.img || ex->depth.level || ex->depth.base_layer ||
        ex->depth.samples != 1 || ex->depth.layers != 1 ||
        !packet || packet->count != 6 || packet->itype != NVN_INDEX_TYPE_UNSIGNED_BYTE || packet->instances != 350 ||
        shader_hash(state->vs) != 0x5c304d92ccd2171bull || shader_hash(state->fs) != 0xc8ed0d19ffcee313ull ||
        !(vk_rt10_water ? rt10_full_frame(ex, state, viewport) && rt10_class_depth_ubo(ex) :
                          rt05_fullscreen_producer(ex, state, viewport)) || vk_pipeline_target_wmask(state, 0) ||
        !state->ds.dt || !state->ds.dw || state->ds.df != NVN_DEPTH_FUNC_ALWAYS || state->ds.st)
        return;

    if (vk_rt10_water) {
        if (!rt10_material_depth(ex)) return;
        const VkTexImage *classes = rt10_classes();
        const uint8_t *vs_tiles = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 3, 8 * 16, 1);
        const uint8_t *fs_tiles = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 3, 8 * 16, 1);
        if (classes && vs_tiles && fs_tiles && !memcmp(vs_tiles, fs_tiles, 8 * 16) &&
            rt10_sampled_source(ex, GFX_STAGE_FS, 0, classes->image, 1600, 896, 1, 0) &&
            rt10_sampled_source(ex, GFX_STAGE_VS, 0, classes->image, 1600, 896, 1, 0))
            rt03_frame.material_ready = ex->depth.image;
        return;
    }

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
    int same_grid = vk_rt10_water ? d->image == rt03_frame.material_ready && !d->level &&
                    !d->base_layer && d->layers == 1 :
                    d->image == m->image && d->level == m->level &&
                    d->base_layer == m->base_layer && d->layers == m->layers;
    if (!same_grid || d->format != VK_FORMAT_D16_UNORM || d->samples != 1 || state->samples != 1 ||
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
    if (vk_rt10_water) {
        if (state->ds.dw && ex->depth.image == rt03_frame.material_ready)
            rt03_frame.material_ready = VK_NULL_HANDLE;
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
    uint64_t fs = rt11_sunlight_hash(state->fs);
    int known = fs == 0x7ea5ea0fe00fa2a2ull || fs == 0xdb4505863f537878ull || fs == 0xbfc6ac5af20e4579ull;
    const char *water_sun = known && vk_rt10_water && !vk_rt03_timing ? cfg_get("TOTK_RT11_WATER_SUN") : NULL;
    if (water_sun && !strcmp(water_sun, "1"))
        rt_log("rt11: native sun fragment %016llx, mask %#x, blend %#x, depth %d/%d/%d",
               (unsigned long long)fs, vk_pipeline_target_wmask(state, 0), state->color.blend_en & 1,
               state->ds.dt, state->ds.dw, state->ds.df);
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
    // Verified consumers key the scene by image and must address the same color subresource.
    return !(vk_rt05_shadows || vk_rt08_screen) || (target->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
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

static void rt08_image_write(VkImage image);
static void rt11_fog_grid_write(const VkExec *ex, VkImage image);
static void rt10_water_image_write(VkImage image);
static void rt10_opaque_image_write(VkImage image);
static void rt10_glass_image_write(VkImage image, const VkExec *explicit_write);

void vk_dump_lighting_image_write(const VkExec *ex, const VkTexImage *image, uint32_t level, uint32_t layer) {
    if (!image || ex->chunked || !vk_dump_geometry_active()) return;
    if (!level && !layer) {
        rt11_fog_grid_write(ex, image->image);
        if (rt11_solar_capture) {
            // Keep the mask certificate across the two passes, including transfers between them.
            if (image->image == rt11_solar_depth) {
                rt11_solar_depth = VK_NULL_HANDLE;
                rt11_solar_image = VK_NULL_HANDLE;
            }
            if (image->image == rt11_solar_image) rt11_solar_image = VK_NULL_HANDLE;
            if (ex->in_pass && (image->image == ex->color[0].image || image->image == ex->depth.image))
                rt11_solar_pass_written = 1;
        }
    }
    if (vk_rt08_screen) rt08_image_write(image->image);
    if (vk_rt10_water) {
        if (image->image == rt03_frame.material_ready) rt03_frame.material_ready = VK_NULL_HANDLE;
        rt10_water_image_write(image->image);
        rt10_opaque_image_write(image->image);
        rt10_glass_image_write(image->image, ex);
    }
    if (vk_rt07_local) {
        // The native R32 sampler view and copied D32 receiver both use mip 0 and layer 0.
        if (!rt07_receiver_subresource(image->image, level, layer)) return;
        if (image->image == rt07_points.depth)
            rt07_points.depth = rt07_points.resolved_depth = VK_NULL_HANDLE;
        if (image->image == rt07_points.resolved_depth)
            rt07_points.resolved_depth = VK_NULL_HANDLE;
        return;
    }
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

static struct {
    VkRt08Lighting data;
    const VkTexImage *image, *classes, *normals;
    VkImage guides[5];
    uint64_t fence, handle, token;
    int invalid, sampled;
    uint32_t opaque_classes;
    int opaque_resolved;
    uint64_t water_fence, water_invalid_fence;
    VkImage water_targets[4];
    float water_camera[11 * 4];
} rt08_light;

static const VkTexImage *rt10_classes(void) { return rt08_light.classes; }

static void rt10_opaque_image_write(VkImage image) {
    if (!image || image != rt03_frame.scene) return;
    rt08_light.opaque_classes = 0;
    if (rt08_light.opaque_resolved && !rt08_light.sampled) rt08_light.invalid = 1;
}

static void rt08_image_write(VkImage image) {
    if (!image) return;
    for (unsigned i = 0; i < sizeof rt08_light.guides / sizeof *rt08_light.guides; i++)
        if (rt08_light.guides[i] == image) rt08_light.invalid = 1;
}

static int rt08_image_view(const VkExecTarget *target) {
    const VkTexImage *image = target->img;
    return image && target->image == image->image && target->view_type == VK_IMAGE_VIEW_TYPE_2D &&
        !target->level && !target->base_layer && target->layers == 1 && target->samples == 1 &&
        image->format == VK_FORMAT_R8G8B8A8_UNORM && target->format == image->format &&
        image->width == VK_RT08_WIDTH && image->height == VK_RT08_HEIGHT &&
        image->levels == 1 && image->layers == 1 && (image->usage & VK_IMAGE_USAGE_SAMPLED_BIT);
}

static void rt10_water_image_write(VkImage image) {
    if (!image || !rt08_light.water_fence) return;
    for (unsigned i = 0; i < sizeof rt08_light.water_targets / sizeof *rt08_light.water_targets; ++i) {
        if (rt08_light.water_targets[i] == image) {
            rt08_light.water_invalid_fence = rt08_light.water_fence;
            rt08_light.water_fence = 0;
            return;
        }
    }
}

static int rt10_water_draw(VkExec *ex, const VkPipeState *state, unsigned outputs) {
    if (state->raster_discard || rt08_light.water_invalid_fence == ex->fence ||
        !rt03_gbuffer(ex) || !rt08_image_view(&ex->color[0]) || !rt08_image_view(&ex->color[3]) ||
        !rt10_image_target(&ex->depth, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT, 1600, 896) ||
        !rt10_image_target(&ex->color[7], VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 1600, 896))
        return 0;
    uint64_t vs = shader_hash(state->vs), fs = shader_hash(state->fs);
    int primary = vs == 0x61abd2549cff3cdcull && fs == 0xbfa23547c3a731c4ull;
    const unsigned inputs = (1u << 0) | (1u << 3) | (1u << 7);
    unsigned writes = outputs & inputs;
    if ((state->color.blend_en & writes) ||
        ((writes & (1u << 0)) && !(vk_pipeline_target_wmask(state, 0) & 1)) ||
        ((writes & (1u << 3)) && (vk_pipeline_target_wmask(state, 3) & 7) != 7) ||
        ((writes & (1u << 7)) && !(vk_pipeline_target_wmask(state, 7) & 1)))
        return 0;
    if (primary ? writes != inputs || !state->ds.dt || !state->ds.dw : rt08_light.water_fence != ex->fence)
        return 0;

    // The verified lake sequence updates wave normals and paired depth between water draws.
    static const uint64_t continuation[][2] = {
        {0x61abd2549cff3cdcull, 0x67b918ffdde32d94ull},
        {0x5e8d84c4c38f9351ull, 0xad777c9a97d3c025ull},
        {0x8c171ee866c4152bull, 0x7b7d07cd75b9c324ull},
        {0xd7413ed55996b234ull, 0xce84eeb81f18e617ull},
        {0xb7d0cd299f416738ull, 0xbfa23547c3a731c4ull},
        {0xf1b21d0211aa632cull, 0xbfa23547c3a731c4ull},
    };
    int recognized = primary;
    for (unsigned i = 0; !recognized && i < sizeof continuation / sizeof *continuation; ++i)
        recognized = vs == continuation[i][0] && fs == continuation[i][1];
    if (!recognized || state->color.logic_op != NVN_LOGIC_OP_COPY) return 0;

    const uint8_t *camera = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 4, sizeof rt08_light.water_camera, 0);
    if (!camera) return 0;
    const VkImage targets[] = {ex->color[0].image, ex->color[3].image, ex->depth.image, ex->color[7].image};
    if (rt08_light.water_fence == ex->fence)
        return !memcmp(targets, rt08_light.water_targets, sizeof targets) &&
               !memcmp(camera, rt08_light.water_camera, sizeof rt08_light.water_camera);
    rt08_light.water_fence = ex->fence;
    memcpy(rt08_light.water_targets, targets, sizeof targets);
    memcpy(rt08_light.water_camera, camera, sizeof rt08_light.water_camera);
    return 1;
}

static const unsigned rt10_glass_targets[] = {1, 4, 5, 7};
static const VkFormat rt10_glass_formats[] = {VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_R8G8B8A8_UNORM,
                                             VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_R32_SFLOAT};
static const char *const rt10_glass_sources[] = {"rt10-glass-radiance", "rt10-glass-weight",
                                                "rt10-glass-addend", "rt10-glass-depth"};

static struct {
    uint64_t fence, snapshot;
    const VkTexImage *images[4];
    VkImage sources[4];
    VkImage prior;
    unsigned producer_draws;
    uint64_t depth_fence, class_fence, half_packed_fence;
    VkImage class_depth, pending_class, half_packed, pending_half_packed;
    struct {
        VkImage linear, device;
        float camera[11][4];
    } depth, pending_depth;
    int pending;
    float params[12], camera[15 * 4], pending_camera[15 * 4];
    uint64_t wet_color_fence, wet_fence;
    VkBuffer wet_guide;
    VkImage wet_device;
    float wet_camera[15 * 4];
} rt10_glass;

static void rt10_glass_image_write(VkImage image, const VkExec *explicit_write) {
    if (!image) return;
    if (explicit_write && rt10_glass.producer_draws) {
        for (unsigned i = 0; i < 3; i++) {
            if (explicit_write->color[rt10_glass_targets[i]].image == image) {
                rt10_glass.producer_draws = 0;
                break;
            }
        }
    }
    if (explicit_write) {
        if (image == rt10_glass.prior) rt10_glass.snapshot = 0;
        if (image == explicit_write->depth.image || image == explicit_write->color[0].image ||
            image == explicit_write->color[3].image || image == explicit_write->color[5].image ||
            image == explicit_write->color[7].image)
            rt10_glass.pending = 0;
    }
    if (rt10_glass.depth.linear == image) rt10_glass.depth_fence = 0;
    if (rt10_glass.depth.device == image) rt10_glass.depth_fence = 0;
    if (rt10_glass.wet_device == image && rt10_glass.wet_fence &&
        rt08_light.water_fence != rt10_glass.wet_fence) {
        // A discarded depth snapshot cannot be replaced after an unverified draw.
        rt10_glass.wet_color_fence = rt10_glass.wet_fence = 0;
    }
    int full_classes = rt08_light.classes && rt08_light.classes->image == image;
    if (rt10_glass.class_depth == image || full_classes) rt10_glass.class_fence = 0;
    if (rt10_glass.pending_class == image || full_classes) rt10_glass.pending_class = VK_NULL_HANDLE;
    if (rt10_glass.half_packed == image) rt10_glass.half_packed_fence = 0;
    if (rt10_glass.pending_half_packed == image) rt10_glass.pending_half_packed = VK_NULL_HANDLE;
    if (rt10_glass.pending_depth.linear == image || rt10_glass.pending_depth.device == image)
        rt10_glass.pending_depth.linear = VK_NULL_HANDLE;
    for (unsigned i = 0; i < 4; i++)
        if (rt10_glass.sources[i] == image) {
            rt10_glass.fence = 0;
            return;
        }
}

static int rt10_fullscreen_raster(VkExec *ex, const VkPipeState *state, VkViewport viewport) {
    return rt05_fullscreen_producer(ex, state, viewport) && state->color.logic_op == NVN_LOGIC_OP_COPY;
}

static int rt10_image_target(const VkExecTarget *t, VkFormat format, VkImageAspectFlags aspect,
                             unsigned width, unsigned height) {
    return t->img && !t->img->gone && t->image && t->image == t->img->image &&
        t->format == format && t->img->format == format &&
        t->width == width && t->height == height && t->img->width == width && t->img->height == height &&
        t->view_type == VK_IMAGE_VIEW_TYPE_2D && t->img->type == VK_IMAGE_TYPE_2D &&
        t->aspect == aspect && t->img->aspect == aspect && !t->level && !t->base_layer &&
        t->samples == 1 && t->layers == 1 && t->img->levels == 1 && t->img->layers == 1 && t->img->samples == 1;
}

static int rt03_clamped_sampler(const samp_par *sampler);

static const VkTexImage *rt10_sampled_source(VkExec *ex, int stage, int slot, VkImage expected,
                                             unsigned width, unsigned height, unsigned channels, int linear) {
    if (!expected) return NULL;
    vk_texture_lock();
    VkDescriptorImageInfo descriptor;
    uint32_t mapping;
    const VkTexImage *image = vk_exec_bound_sampled_locked(ex, stage, slot, &descriptor, &mapping);
    samp_par sampler;
    int sampler_id = NVN_HANDLE_SAMP(ex->tex[nvn_stage(stage)][slot]);
    int min_filter = linear ? NVN_MIN_FILTER_LINEAR_MIPMAP_LINEAR : NVN_MIN_FILTER_NEAREST;
    int mag_filter = linear ? NVN_MAG_FILTER_LINEAR : NVN_MAG_FILTER_NEAREST;
    int same = image && image->image == expected && !image->gone &&
        image->width == width && image->height == height && image->type == VK_IMAGE_TYPE_2D &&
        image->levels == 1 && image->layers == 1 && image->samples == 1 &&
        descriptor.imageLayout == VK_IMAGE_LAYOUT_GENERAL &&
        vk_exec_full_sampled_view_locked(image, descriptor.imageView) &&
        vk_sampler_bound_params_locked(sampler_id, descriptor.sampler, &sampler) &&
        rt03_clamped_sampler(&sampler) &&
        sampler.minf == min_filter && sampler.magf == mag_filter;
    for (unsigned i = 0; same && i < channels; ++i)
        same = (uint8_t)(mapping >> (8 * i)) == NVN_TEXTURE_SWIZZLE_R + i;
    vk_texture_unlock();
    return same ? image : NULL;
}

static void rt10_glass_depth_draw(VkExec *ex, const VkPipeState *state, VkViewport viewport,
                                  const p_draw_idx *packet) {
    if (ex->pass_w != 800 || ex->pass_h != 448 || pass_draws != 1 ||
        !rt10_fullscreen_raster(ex, state, viewport))
        return;
    uint64_t fs = shader_hash(state->fs), vs = shader_hash(state->vs);
    if (fs == 0x8d97683beb0b0c2aull && vs == 0x0ccaee833c744fb1ull &&
        packet && packet->count == 3 && packet->instances == 1 &&
        !state->ds.dt && !state->ds.st && rt08_light.normals &&
        rt10_image_target(&ex->color[0], VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 800, 448) &&
        vk_pipeline_target_wmask(state, 0) == 15 && !(state->color.blend_en & 1) &&
        rt10_sampled_source(ex, GFX_STAGE_FS, 0, rt08_light.normals->image, 1600, 896, 4, 0) &&
        rt10_sampled_source(ex, GFX_STAGE_VS, 0, rt08_light.normals->image, 1600, 896, 4, 0)) {
        rt10_glass.pending_half_packed = ex->color[0].image;
        return;
    }
    if (!state->ds.dt || !state->ds.dw || state->ds.st ||
        state->ds.df != NVN_DEPTH_FUNC_ALWAYS || !state->depth_minus_w)
        return;
    if (fs == 0x74006e67aa2b4799ull && vs == 0x1dc62a3e3f10c45aull &&
        packet && packet->count == 3 && packet->instances == 1 &&
        rt10_image_target(&ex->color[0], VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 800, 448) &&
        (vk_pipeline_target_wmask(state, 0) & 1) && !(state->color.blend_en & 1)) {
        const VkTexImage *device = rt10_sampled_source(ex, GFX_STAGE_FS, 0, rt03_frame.device, 1600, 896, 1, 0);
        const uint8_t *camera = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 3, 14 * 16, 0);
        if (!device || device->format != VK_FORMAT_D32_SFLOAT || !camera) return;
        float (*pending)[4] = rt10_glass.pending_depth.camera;
        memcpy(pending[0], camera, sizeof pending[0]);
        memcpy(pending[1], camera + 4 * 16, 3 * 16);
        memcpy(pending[4], camera + 10 * 16, 4 * 16);
        memcpy(pending[8], camera + 7 * 16, 3 * 16);
        rt10_glass.pending_depth.linear = ex->color[0].image;
        rt10_glass.pending_depth.device = device->image;
        return;
    }
    if (fs == 0x9f25b70f96099edbull && vs == 0x74f5aac11b60399bull &&
        packet && packet->count == 6 && packet->instances == 350 &&
        rt10_image_target(&ex->depth, VK_FORMAT_D16_UNORM, VK_IMAGE_ASPECT_DEPTH_BIT, 800, 448) &&
        rt10_class_depth_ubo(ex) && rt08_light.classes &&
        rt10_sampled_source(ex, GFX_STAGE_FS, 0, rt08_light.classes->image, 1600, 896, 1, 0) &&
        rt10_sampled_source(ex, GFX_STAGE_VS, 0, rt08_light.classes->image, 1600, 896, 1, 0)) {
        const uint8_t *vs_tiles = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 3, 8 * 16, 1);
        const uint8_t *fs_tiles = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 3, 8 * 16, 1);
        if (vs_tiles && fs_tiles && !memcmp(vs_tiles, fs_tiles, 8 * 16))
            rt10_glass.pending_class = ex->depth.image;
    }
}

static void rt10_glass_source_draw(VkExec *ex, const VkPipeState *state, VkViewport viewport,
                                   const p_draw_idx *packet) {
    // The two tiled draws and four single quads populate the same class grid.
    static const struct { uint64_t vs, fs; unsigned instances; float material; } programs[] = {
        {0x632167cbdd49ed16ull, 0x97f1452ea9f2a4b0ull, 350, 0},
        {0x504048d9809ea183ull, 0x74d0a001ecf8883dull, 350, 0},
        {0x72dd73e81e2a6513ull, 0x318e194fe47b4824ull, 1, 2},
        {0x43e7cf7b1ba153caull, 0x9efa260d6a9b956eull, 1, 8},
        {0x72dd73e81e2a6513ull, 0xbf996c38aa03e61bull, 1, 6},
        {0x72dd73e81e2a6513ull, 0xd95fa910d773c957ull, 1, 128},
    };
    if (ex->pass_w != 800 || ex->pass_h != 448 || pass_draws < 1 ||
        (unsigned)pass_draws > sizeof programs / sizeof *programs ||
        rt10_glass.producer_draws != (unsigned)pass_draws - 1 ||
        rt10_glass.depth_fence != ex->fence || rt10_glass.class_fence != ex->fence ||
        ex->color[7].image != rt10_glass.depth.linear || ex->depth.image != rt10_glass.class_depth)
        return;
    const typeof(programs[0]) *program = &programs[pass_draws - 1];
    if (program->vs != shader_hash(state->vs) || program->fs != shader_hash(state->fs) ||
        !packet || packet->count != 6 || packet->instances != program->instances ||
        !rt10_fullscreen_raster(ex, state, viewport) || !state->ds.dt || state->ds.dw ||
        state->ds.st || !state->depth_minus_w ||
        state->ds.df != (pass_draws == 4 ? NVN_DEPTH_FUNC_LEQUAL : NVN_DEPTH_FUNC_EQUAL) ||
        (state->color.blend_en & ((1u << 1) | (1u << 4) | (1u << 5))) ||
        (vk_pipeline_target_wmask(state, 1) & 7) != 7 ||
        !(vk_pipeline_target_wmask(state, 4) & 8) ||
        (vk_pipeline_target_wmask(state, 5) & 7) != 7)
        return;
    // The last composite uses full device depth. The other five use its downsample.
    int full_depth = pass_draws == 6;
    if (!rt10_sampled_source(ex, GFX_STAGE_FS, full_depth ? 7 : 5,
                             full_depth ? rt10_glass.depth.device : rt10_glass.depth.linear,
                             full_depth ? 1600 : 800, full_depth ? 896 : 448, 1, 0) ||
        (!full_depth && (rt10_glass.half_packed_fence != ex->fence ||
         !rt10_sampled_source(ex, GFX_STAGE_FS, 1, rt10_glass.half_packed, 800, 448, 4, 0))))
        return;
    const uint8_t *tiles = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 11, 26 * 16, 1);
    const uint8_t *camera = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 4, sizeof rt10_glass.camera, 0);
    float material[2];
    if (!tiles || !camera) return;
    memcpy(material, tiles + 25 * 16, sizeof material);
    if (material[0] != program->material || material[1] != .5f) return;
    if (pass_draws == 1) {
        // The downsample stores depth in the camera's near/far range.
        const float (*depth_camera)[4] = rt10_glass.depth.camera;
        if (memcmp(camera + 14 * 16, depth_camera[0], 2 * sizeof(float)) ||
            memcmp(camera, depth_camera[1], 3 * 16) ||
            memcmp(camera + 7 * 16, depth_camera[4], 4 * 16) ||
            memcmp(camera + 11 * 16, depth_camera[8], 3 * 16))
            return;
        memcpy(rt10_glass.pending_camera, camera, sizeof rt10_glass.pending_camera);
    } else if (memcmp(rt10_glass.pending_camera, camera, sizeof rt10_glass.pending_camera)) return;
    rt10_glass.producer_draws++;
}

static void rt10_glass_source_end(VkExec *ex) {
    if (rt10_glass.pending_depth.linear && pass_draws == 1 &&
        rt10_glass.pending_depth.linear == ex->color[0].image) {
        rt10_glass.depth = rt10_glass.pending_depth;
        rt10_glass.depth_fence = ex->fence;
    }
    if (rt10_glass.pending_class && pass_draws == 1 && rt10_glass.pending_class == ex->depth.image) {
        rt10_glass.class_depth = rt10_glass.pending_class;
        rt10_glass.class_fence = ex->fence;
    }
    if (rt10_glass.pending_half_packed && pass_draws == 1 && rt10_glass.pending_half_packed == ex->color[0].image) {
        rt10_glass.half_packed = rt10_glass.pending_half_packed;
        rt10_glass.half_packed_fence = ex->fence;
    }
    rt10_glass.pending_depth.linear = rt10_glass.pending_class = rt10_glass.pending_half_packed = VK_NULL_HANDLE;
    unsigned draws = rt10_glass.producer_draws;
    rt10_glass.producer_draws = 0;
    if (draws != 6 || pass_draws != 6 || rt10_glass.depth_fence != ex->fence ||
        rt10_glass.class_fence != ex->fence || rt10_glass.half_packed_fence != ex->fence) return;
    for (unsigned i = 0; i < 4; i++) {
        const VkExecTarget *t = &ex->color[rt10_glass_targets[i]];
        if (!rt10_image_target(t, rt10_glass_formats[i], VK_IMAGE_ASPECT_COLOR_BIT, 800, 448) ||
            !(t->img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) return;
    }
    rt10_glass.fence = ex->fence;
    memcpy(rt10_glass.camera, rt10_glass.pending_camera, sizeof rt10_glass.camera);
    for (unsigned i = 0; i < 4; i++) {
        const VkExecTarget *t = &ex->color[rt10_glass_targets[i]];
        rt10_glass.images[i] = t->img;
        rt10_glass.sources[i] = t->image;
    }
    if (rt10_glass.wet_color_fence != ex->fence && rt08_light.water_fence != ex->fence) {
        rt10_glass.wet_guide = vk_rt10_copy_opaque_guide(ex, rt10_glass.sources, VK_NULL_HANDLE);
        if (rt10_glass.wet_guide) {
            rt10_glass.wet_color_fence = ex->fence;
            rt10_glass.wet_device = rt10_glass.depth.device;
            memcpy(rt10_glass.wet_camera, rt10_glass.camera, sizeof rt10_glass.wet_camera);
        }
    }
    if (!vk_rt03_timing) {
        vk_exec_barrier(ex);
        rec_drain();
        for (unsigned i = 0; i < 4; i++) {
            const VkExecTarget *t = &ex->color[rt10_glass_targets[i]];
            const char *failure = copy_region(ex, t->image, t->format, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 0,
                                              (VkExtent3D){800, 448, 1}, 800, 448, 1, rt10_glass_sources[i]);
            if (failure) rt_log("rt10: could not export %s (%s)", rt10_glass_sources[i], failure);
        }
    }
}

static int rt10_glass_native_targets(const VkExec *ex) {
    return rt10_image_target(&ex->depth, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT, 1600, 896) &&
        rt10_image_target(&ex->color[7], VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 1600, 896) &&
        rt10_image_target(&ex->color[5], VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_ASPECT_COLOR_BIT, 1600, 896);
}

static int rt10_glass_shaders(const GfxShader *vs, const GfxShader *fs) {
    return shader_hash(vs) == 0x4f84719c73f6186eull && shader_hash(fs) == 0xf75fd597a7dc4402ull;
}

void vk_dump_rt10_interface_before(VkExec *ex, const GfxShader *vs, const GfxShader *fs) {
    if (shader_hash(fs) == 0xbfa23547c3a731c4ull) {
        const VkExecTarget *depth = &ex->depth;
        const VkTexImage *image = depth->img;
        if (rt10_glass.wet_color_fence != ex->fence || rt10_glass.wet_fence == ex->fence ||
            rt08_light.water_fence == ex->fence || !rt03_gbuffer(ex) || !image || image->gone ||
            depth->image != rt10_glass.wet_device || image->image != depth->image ||
            depth->width != 1600 || depth->height != 896 || image->width != 1600 || image->height != 896 ||
            depth->aspect != VK_IMAGE_ASPECT_DEPTH_BIT || depth->level || depth->base_layer ||
            depth->layers != 1 || depth->samples != 1 || !(image->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return;
        // Native draws can write opaque depth after the color guide is ready.
        if (vk_rt10_copy_opaque_guide(ex, NULL, image->image)) {
            rt10_glass.wet_fence = ex->fence;
            if (!vk_rt03_timing) {
                const char *failure = copy_region(ex, image->image, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT,
                                                  0, 0, 0, (VkExtent3D){1600, 896, 1}, 1600, 896, 1,
                                                  "rt10-opaque-device");
                if (failure) rt_log("rt10: could not export pre-water opaque device depth (%s)", failure);
            }
            vk_exec_pass_begin(ex);
        }
        return;
    }
    if (!rt10_glass_shaders(vs, fs) || rt10_glass.fence != ex->fence ||
        ex->chunked || !rt03_gbuffer(ex) || !rt10_glass_native_targets(ex) ||
        !(ex->depth.img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
        !(ex->color[5].img->usage & VK_IMAGE_USAGE_STORAGE_BIT))
        return;
    rt10_glass.snapshot = 0;
    if (vk_rt10_glass_snapshot(ex, ex->depth.image)) {
        rt10_glass.snapshot = ex->fence;
        rt10_glass.prior = ex->depth.image;
        if (!vk_rt03_timing) {
            const char *failure = copy_region(ex, ex->depth.image, VK_FORMAT_D32_SFLOAT,
                                              VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 0,
                                              (VkExtent3D){1600, 896, 1}, 1600, 896, 1,
                                              "rt10-glass-prior-depth");
            if (failure) rt_log("rt10: could not export pre-glass device depth (%s)", failure);
        }
        vk_exec_pass_begin(ex);
    }
}

static void rt10_glass_material_draw(VkExec *ex, const VkPipeState *state, VkViewport vp) {
    if (!rt10_glass_shaders(state->vs, state->fs) || rt10_glass.snapshot != ex->fence ||
        rt10_glass.fence != ex->fence || rt10_glass.prior != ex->depth.image || pass_draws != 1 ||
        !rt10_full_frame(ex, state, vp) || !rt03_gbuffer(ex) ||
        !rt08_image_view(&ex->color[0]) || !rt08_image_view(&ex->color[3]) ||
        !state->depth_minus_w || !state->ds.dt || !state->ds.dw || state->ds.st ||
        state->ds.df != NVN_DEPTH_FUNC_LEQUAL || state->color.blend_en ||
        state->color.logic_op != NVN_LOGIC_OP_COPY ||
        (vk_pipeline_target_wmask(state, 0) & 3) != 3 ||
        (vk_pipeline_target_wmask(state, 3) & 7) != 7 ||
        (vk_pipeline_target_wmask(state, 5) & 7) != 7 ||
        !(vk_pipeline_target_wmask(state, 7) & 1))
        return;
    static const int slots[] = {13, 14, 27};
    for (unsigned i = 0; i < 3; i++) {
        if (!rt10_sampled_source(ex, GFX_STAGE_FS, slots[i], rt10_glass.sources[i], 800, 448, i == 1 ? 4 : 3, 1))
            return;
    }
    const uint8_t *material = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 11, 25 * 16, 0);
    const uint8_t *camera = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 4, 15 * 16, 0);
    if (!material || !camera || memcmp(camera, rt10_glass.camera, sizeof rt10_glass.camera)) return;
    float m[25][4], c[15][4];
    memcpy(m, material, sizeof m);
    memcpy(c, camera, sizeof c);
    if (m[24][2] != .05f || m[24][3] != .05f || m[12][3] != .55f ||
        !(c[7][0] > 0 && c[8][1] > 0 && c[14][0] > 0 && c[14][1] > c[14][0]) ||
        c[10][2] != -1 || c[10][3] != 0) return;
    const float params[12] = {c[7][0], c[8][1], c[14][0], c[14][1],
                              c[9][2], c[9][3], c[10][2], c[10][3],
                              m[24][2], m[12][3], 0, (float)!vk_rt03_timing};
    memcpy(rt10_glass.params, params, sizeof params);
    rt10_glass.pending = 1;
}

static void rt10_glass_scene_copy(VkExec *ex, const char *name) {
    const VkExecTarget *scene = &ex->color[5];
    const char *failure = copy_region(ex, scene->image, scene->format, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 0,
                                     (VkExtent3D){1600, 896, 1}, 1600, 896, 1, name);
    if (failure) rt_log("rt10: could not export %s (%s)", name, failure);
}

static void rt10_glass_pass_end(VkExec *ex) {
    int pending = rt10_glass.pending;
    rt10_glass.pending = 0;
    if (!pending || pass_draws != 1 || rt10_glass.fence != ex->fence ||
        rt10_glass.snapshot != ex->fence || rt10_glass.prior != ex->depth.image || !rt03_gbuffer(ex) ||
        !rt10_glass_native_targets(ex) || !rt08_image_view(&ex->color[0]) || !rt08_image_view(&ex->color[3]))
        return;
    const VkTexImage *images[] = {rt10_glass.images[0], rt10_glass.images[1], rt10_glass.images[2],
        rt10_glass.images[3], ex->color[0].img, ex->color[3].img, ex->depth.img, ex->color[7].img, ex->color[5].img};
    VkImageView views[9];
    for (unsigned i = 0; i < 9; i++) {
        VkImageAspectFlags aspect = i == 6 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        if (!images[i] || images[i]->gone || images[i]->samples != 1 ||
            !(images[i]->usage & (i == 8 ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT)))
            return;
        views[i] = vk_exec_target_view(images[i], images[i]->format, VK_IMAGE_VIEW_TYPE_2D, aspect, 0, 0, 1, 0);
        if (!views[i]) return;
    }
    if (!vk_rt03_timing) {
        vk_exec_barrier(ex);
        rec_drain();
        rt10_glass_scene_copy(ex, "rt10-glass-native");
        fputs("rt10 glass params", passes_f);
        for (unsigned i = 0; i < 10; i++) fprintf(passes_f, " %a", (double)rt10_glass.params[i]);
        fputc('\n', passes_f);
    }
    vk_rt10_glass_trace(ex, views, rt10_glass.params);
    vk_texture_storage_written(ex->color[5].img);
    if (!vk_rt03_timing) rt10_glass_scene_copy(ex, "rt10-glass-resolved");
    rt_log("rt10: traced verified dispenser interface at world %lld us", (long long)frame_step_world_us());
}

const GfxShader *vk_rt11_sunlight_shader(VkExec *ex, const VkPipeState *state, VkViewport viewport,
                                         const p_draw_idx *packet, int capture) {
    if (!rt11_solar_capture || shader_hash(state->fs) != 0xbfc6ac5af20e4579ull ||
        ex->pass_ncolor != 8 ||
        !rt10_image_target(&ex->color[0], VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 800, 448) ||
        !rt05_sunlight_producer(ex, state, viewport, packet, 0xbfc6ac5af20e4579ull))
        return NULL;
    if (capture && (!ex->in_pass || pass_draws != 2 || rt11_solar_light_draws != 2 ||
        rt11_solar_pass_written || ex->depth.image != rt11_solar_depth || ex->fence != rt11_solar_depth_fence ||
        !vk_rt11_solar_has_coverage(ex))) return NULL;
    static int attempted;
    if (!attempted) {
        attempted = 1;
        uint64_t words;
        size_t patched;
        const uint32_t *original = gfx_shader_spirv(state->fs, &words);
        uint32_t *code = vk_rt11_sunlight_spirv(original, (size_t)words, &patched);
        if (code)
            rt11_solar_writer_variant = gfx_shader_storage_variant(state->fs, code, patched, 18,
                                                                   GFX_SSBO_RT11_SUN_COVERAGE, 1);
        free(code);
        if (!rt11_solar_writer_variant) rt_log("rt11: native sunlight writer unavailable");
    }
    return rt11_solar_writer_variant;
}

static void rt11_solar_depth_draw(VkExec *ex, const VkPipeState *state, VkViewport viewport,
                                 const p_draw_idx *packet) {
    if (pass_draws != 1 || rt11_solar_pass_written || shader_hash(state->vs) != 0xe5b7b53fff4c5a9bull ||
        !rt10_image_target(&ex->depth, VK_FORMAT_D16_UNORM, VK_IMAGE_ASPECT_DEPTH_BIT, 800, 448) ||
        !rt07_depth_quad(ex, state, viewport, packet))
        return;

    const VkTexImage *classes = rt10_classes();
    vk_texture_lock();
    int matches = classes && rt05_bound_texture(ex, GFX_STAGE_FS, 0, 1, NULL) == classes &&
                  rt05_bound_texture(ex, GFX_STAGE_VS, 0, 1, NULL) == classes;
    vk_texture_unlock();
    if (!matches) return;
    rt11_solar_depth = ex->depth.image;
    rt11_solar_depth_fence = ex->fence;
    rt11_solar_depth_pending = 1;
}

static void rt11_solar_capture_draw(VkExec *ex, const VkPipeState *state, VkViewport viewport,
                                    const p_draw_idx *packet, uint64_t fs) {
    static const uint64_t order[] = {0x7ea5ea0fe00fa2a2ull, 0xdb4505863f537878ull, 0xbfc6ac5af20e4579ull};
    if (rt11_solar_pass_written || pass_draws != (int)rt11_solar_light_draws + 1 ||
        rt11_solar_light_draws >= sizeof order / sizeof *order || fs != order[rt11_solar_light_draws] ||
        !rt05_sunlight_producer(ex, state, viewport, packet, fs))
        return;
    if (++rt11_solar_light_draws != sizeof order / sizeof *order ||
        state->fs != rt11_solar_writer_variant || !vk_rt11_solar_has_coverage(ex)) return;
    if (rt11_solar_fence != ex->fence) {
        rt11_solar_fence = ex->fence;
        rt11_solar_writers = 0;
    }
    rt11_solar_image = VK_NULL_HANDLE;
    if (rt11_solar_writers++ || !rt03_light.valid || rt03_light.invalid) return;
    const uint8_t *tiles = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 11, 26 * 16, 1);
    if (!tiles) return;
    float material;
    memcpy(&material, tiles + 25 * 16, sizeof material);
    if (material != 48.f) return;
    const uint8_t *sun = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 9, 6 * 16, 1);
    // The writer's direct light must agree with the earlier lighting inputs used by the energy cap.
    if (!sun || rt08_light.fence != ex->fence ||
        memcmp(sun + 5 * 16, rt08_light.data.sunlight, 3 * sizeof(float))) return;
    float direction[3];
    memcpy(direction, sun + 4 * 16, sizeof direction);
    float length2 = 0;
    for (unsigned row = 0; row < 3; ++row) {
        float world = 0;
        for (unsigned col = 0; col < 3; ++col)
            world += rt03_light.c4[4 * col + row] * direction[col];
        rt11_solar_direction[row] = world;
        length2 += world * world;
    }
    if (!(length2 > 1e-12f) || !isfinite(length2)) return;
    float inverse = 1.f / sqrtf(length2);
    for (unsigned row = 0; row < 3; ++row) rt11_solar_direction[row] *= inverse;
    if (rt11_solar_direction[1] < -.05f) rt11_solar_image = ex->color[0].image;
}

static void rt08_lighting_draw(VkExec *ex, const VkPipeState *state, VkViewport viewport, const p_draw_idx *packet) {
    uint64_t fs = rt11_sunlight_hash(state->fs);
    if (rt11_solar_capture) {
        if (state->ds.dt && state->ds.dw && ex->depth.image == rt11_solar_depth)
            rt11_solar_depth = VK_NULL_HANDLE;
        if (fs == 0xab5dc86e95207e85ull)
            rt11_solar_depth_draw(ex, state, viewport, packet);
        else if (rt11_solar_depth && ex->depth.image == rt11_solar_depth && ex->fence == rt11_solar_depth_fence)
            rt11_solar_capture_draw(ex, state, viewport, packet, fs);
    }
    if (fs != 0x7ea5ea0fe00fa2a2ull || !rt03_light.valid || rt03_light.invalid || rt08_light.invalid)
        return;
    const uint8_t *light = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 9, 6 * 16, 1);
    float color[4];
    if (!light || !rt05_sunlight_producer(ex, state, viewport, packet, fs)) {
        rt_log("rt08: lighting packet declined, sunlight %d verified quad %d",
               light != NULL, packet != NULL);
        rt08_light.invalid = 1;
        return;
    }
    memcpy(color, light + 5 * 16, sizeof color);
    uint64_t handle = ex->tex[nvn_stage(GFX_STAGE_FS)][9];
    VkDescriptorImageInfo view;
    uint32_t swizzle;
    vk_texture_lock();
    const VkTexImage *image = vk_exec_bound_sampled_locked(ex, GFX_STAGE_FS, 9, &view, &swizzle);
    uint64_t slot_token = vk_texture_slot_token(NVN_HANDLE_TEX(handle));
    int measured_depth = rt05_bound_texture(ex, GFX_STAGE_FS, 7, 1, NULL) == rt03_light.device &&
                         rt05_bound_texture(ex, GFX_STAGE_FS, 4, 1, NULL) == rt03_light.linear;
    if (vk_rt08_screen) {
        VkRt08Lighting *data = &rt08_light.data;
        const VkTexImage *normals = rt05_bound_texture(ex, GFX_STAGE_FS, 1, 4, NULL);
        measured_depth = measured_depth && rt08_light.classes && normals && normals == rt08_light.normals &&
            vk_exec_bound_sampled_locked(ex, GFX_STAGE_FS, 1, &data->normals, NULL) == normals &&
            vk_exec_bound_sampled_locked(ex, GFX_STAGE_FS, 7, &data->device_depth, NULL) == rt03_light.device &&
            vk_exec_bound_sampled_locked(ex, GFX_STAGE_FS, 4, &data->linear_depth, NULL) == rt03_light.linear;
    }
    int valid = image && slot_token && !image->gone && image->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
                image->view_type == VK_IMAGE_VIEW_TYPE_CUBE && image->width == 64 && image->height == 64 &&
                image->levels == 5 && image->layers == 6 && image->samples == 1 &&
                (swizzle & 0x00ffffffu) == 0x00040302u && view.imageLayout == VK_IMAGE_LAYOUT_GENERAL &&
                view.sampler && view.sampler == vk_sampler_by_id_locked(NVN_HANDLE_SAMP(handle));
    if (!valid || !measured_depth)
        rt_log("rt08: lighting bindings declined, environment %d depth pair %d format %d view %d mapping %#x",
               valid, measured_depth, image ? image->format : 0,
               image ? image->view_type : 0, image ? swizzle : 0);
    valid &= measured_depth;
    vk_texture_unlock();
    for (unsigned i = 0; i < 3; ++i) valid &= color[i] >= 0 && color[i] <= 64;
    if (!valid || (rt08_light.image && (rt08_light.image != image || rt08_light.fence != ex->fence ||
        rt08_light.token != slot_token || rt08_light.handle != handle ||
        memcmp(&rt08_light.data.environment, &view, sizeof view) ||
        memcmp(rt08_light.data.sunlight, color, sizeof color)))) {
        rt08_light.invalid = 1;
        return;
    }
    rt08_light.data.environment = view;
    memcpy(rt08_light.data.sunlight, color, sizeof color);
    rt08_light.image = image;
    rt08_light.fence = ex->fence;
    rt08_light.handle = handle;
    rt08_light.token = slot_token;
    if (vk_rt08_screen) {
        rt08_light.guides[0] = rt08_light.classes->image;
        rt08_light.guides[1] = rt08_light.normals->image;
        rt08_light.guides[2] = rt03_light.device->image;
        rt08_light.guides[3] = rt03_light.linear->image;
        rt08_light.guides[4] = image->image;
    }
}

static const VkRt08Lighting *rt08_lighting_current(VkExec *ex) {
    if (rt08_light.invalid || !rt08_light.image || rt08_light.fence != ex->fence) return NULL;
    vk_texture_lock();
    const VkTexImage *image = rt08_light.image;
    int slot = NVN_HANDLE_TEX(rt08_light.handle);
    int valid = !image->gone && image == vk_texture_cached_slot_locked(slot, NULL) &&
                rt08_light.token == vk_texture_slot_token(slot) &&
                rt08_light.data.environment.sampler == vk_sampler_by_id_locked(NVN_HANDLE_SAMP(rt08_light.handle));
    vk_texture_unlock();
    for (unsigned i = 0; i < ex->pass_ncolor; ++i) valid &= ex->color[i].img != image;
    if (valid && vk_rt10_water) {
        const VkImage targets[] = {rt08_light.classes->image, rt08_light.normals->image,
                                  rt03_light.device->image, rt03_light.linear->image};
        valid = rt08_light.water_fence == ex->fence &&
            !memcmp(targets, rt08_light.water_targets, sizeof targets) &&
            !memcmp(rt08_light.water_camera, rt03_light.c4, sizeof rt08_light.water_camera);
    }
    if (valid && vk_rt08_screen) {
        const VkTexImage *classes = rt08_light.classes;
        VkImageView view = !classes->gone ? vk_exec_target_view(classes, classes->format,
            VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
        valid = view != VK_NULL_HANDLE && !rt08_light.normals->gone;
        rt08_light.data.classes = (VkDescriptorImageInfo){rt08_light.data.device_depth.sampler,
            view, VK_IMAGE_LAYOUT_GENERAL};
    }
    rt08_light.data.opaque_guide = vk_rt10_water && rt10_glass.wet_fence == ex->fence &&
        !memcmp(rt10_glass.wet_camera, rt03_light.c4, sizeof rt10_glass.wet_camera) ?
        rt10_glass.wet_guide : VK_NULL_HANDLE;
    if (vk_rt10_water && !vk_rt03_timing)
        rt_log("rt10: opaque snapshot selected %d", rt08_light.data.opaque_guide != VK_NULL_HANDLE);
    return valid ? &rt08_light.data : NULL;
}

void vk_dump_rt10_opaque_color(VkExec *ex, const GfxShader *vs, const GfxShader *fs) {
    const VkExecTarget *target = &ex->color[0];
    if (!vk_rt10_camera_pending() || !rt08_light.opaque_classes ||
        rt08_light.invalid || rt08_light.fence != ex->fence ||
        target->image != rt03_frame.scene || !rt03_scene_view(target) ||
        !target->img || target->img->gone || !(target->img->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
        !rt08_light.data.normals.sampler ||
        ex->depth.image != rt03_frame.material_ready || !rt10_material_depth(ex) ||
        shader_hash(vs) != 0xd9912cbe6b3033b7ull || shader_hash(fs) != 0xd9c53e5912379acdull)
        return;
    VkImageView view = vk_exec_target_view(target->img, target->format, VK_IMAGE_VIEW_TYPE_2D,
                                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    if (!view) return;
    vk_exec_barrier(ex);
    if (!vk_rt03_timing && (target->img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        const char *failure = copy_region(ex, target->image, target->format, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 0,
                                          (VkExtent3D){1600, 896, 1}, 1600, 896, 1, "rt10-opaque-color");
        if (failure) rt_log("rt10: could not export pre-water opaque color (%s)", failure);
    }
    vk_rt10_resolve_color(ex, view, rt08_light.data.normals.sampler, rt08_light.opaque_classes);
    rt08_light.opaque_resolved = !vk_rt10_camera_pending();
    vk_exec_pass_begin(ex);
}

const GfxShader *vk_rt08_reflection_shader(VkExec *ex, const VkPipeState *state,
                                           const p_draw_idx *packet, VkViewport viewport) {
    int caustics = vk_rt10_water && (vk_rt11_caustic_binding(ex).buffer ||
                                       (vk_rt03_warm && rt11_solar_capture == 3));
    if ((!vk_rt03_warm && (rt08_light.invalid || rt08_light.sampled || rt08_light.fence != ex->fence ||
         (!caustics && !vk_rt08_pixel_binding().buffer) || ex->color[0].image != rt03_frame.scene)) ||
        shader_hash(state->fs) != (vk_rt10_water ? 0xd9c53e5912379acdull : RT05_NATIVE_CLASS_ZERO_FS) ||
        shader_hash(state->vs) != (vk_rt10_water ? 0xd9912cbe6b3033b7ull : 0x51c37e90f6583b56ull) ||
        !packet || packet->count != 6 ||
        (vk_rt10_water ? packet->instances < 1 || packet->instances > 350 : packet->instances != 350) ||
        ex->pass_w != VK_RT08_WIDTH || ex->pass_h != VK_RT08_HEIGHT ||
        !rt03_scene_view(&ex->color[0]) ||
        ex->depth.format != VK_FORMAT_D16_UNORM || !state->ds.dt || state->ds.dw || state->ds.st ||
        state->ds.df != NVN_DEPTH_FUNC_EQUAL ||
        !(vk_rt10_water ? rt10_full_frame(ex, state, viewport) : rt05_fullscreen_producer(ex, state, viewport)) ||
        (vk_pipeline_target_wmask(state, 0) & 7) != 7 ||
        (vk_rt10_water && (!rt10_material_depth(ex) || !state->depth_minus_w || !(state->color.blend_en & 1) ||
                         state->blend[0].src_rgb != NVN_BLEND_FUNC_ONE ||
                         state->blend[0].dst_rgb != NVN_BLEND_FUNC_SRC_ALPHA ||
                         state->blend[0].eq_rgb != NVN_BLEND_EQUATION_ADD ||
                         state->color.logic_op != NVN_LOGIC_OP_COPY ||
                         (!vk_rt03_warm && ex->depth.image != rt03_frame.material_ready))))
        return NULL;

    static const GfxShader *original, *variants[2];
    static unsigned attempted;
    if (original != state->fs) {
        original = state->fs;
        variants[0] = variants[1] = NULL;
        attempted = 0;
    }
    if (!(attempted & (1u << caustics))) {
        attempted |= 1u << caustics;
        uint64_t source_words;
        const uint32_t *source = gfx_shader_spirv(original, &source_words);
        size_t words;
        int proof = vk_rt09_fragment_proof();
        uint32_t *patched = vk_rt10_water ? vk_rt10_water_spirv(source, (size_t)source_words, &words, caustics) :
                            vk_rt09_diffuse ? vk_rt09_diffuse_spirv(source, (size_t)source_words, &words, proof) :
                                             vk_rt08_reflection_spirv(source, (size_t)source_words, &words);
        if (patched) {
            const GfxShaderRes storage[] = {
                {.binding = VK_RT08_BINDING, .slot = GFX_SSBO_RT08_PIXELS, .flags = proof, .cbuf_slot = -1, .count = 1},
                {.binding = 15, .slot = GFX_SSBO_RT11_CAUSTICS, .cbuf_slot = -1, .count = 1}};
            variants[caustics] = gfx_shader_variant_with_storage(original, patched, words, storage, caustics ? 2 : 1);
        }
        free(patched);
    }
    return variants[caustics];
}

static int rt08_native_material(VkExec *ex) {
    const uint8_t *camera = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 4, 148 * 16, 1);
    const uint8_t *tiles = vk_exec_bound_uniform(ex, GFX_STAGE_VS, 11, 26 * 16, 1);
    if (!camera || !tiles) return -1;
    float offset, material;
    memcpy(&offset, camera + 147 * 16 + 8, sizeof offset);
    memcpy(&material, tiles + 25 * 16, sizeof material);
    return offset == .5f && material >= 0 && material < 256 && material == truncf(material) ?
           (int)material : -1;
}

static int rt10_camera_matches(VkExec *ex) {
    const uint8_t *fragment = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 4, sizeof rt08_light.water_camera, 0);
    return fragment && !memcmp(fragment, rt08_light.water_camera, sizeof rt08_light.water_camera);
}

static int rt08_material_matches(VkExec *ex) {
    return vk_rt10_water ? rt08_native_material(ex) == 35 && rt10_camera_matches(ex) : rt08_native_material(ex) == 0;
}

static void rt10_opaque_color_draw(VkExec *ex, const VkPipeState *state, VkViewport vp, const p_draw_idx *packet) {
    if (state->raster_discard || rt08_light.sampled) return;
    int pending = vk_rt10_camera_pending();
    if (!pending && !rt08_light.opaque_resolved) return;
    // A secondary scene writer cannot carry the class proof of the native color-0 composite.
    for (unsigned i = pending ? 1 : 0; i < ex->pass_ncolor; ++i) {
        if (ex->color[i].image != rt03_frame.scene || !(vk_pipeline_target_wmask(state, (int)i) & 7))
            continue;
        rt10_opaque_image_write(ex->color[i].image);
        return;
    }
    if (!pending || ex->color[0].image != rt03_frame.scene ||
        !(vk_pipeline_target_wmask(state, 0) & 7))
        return;
    int class_zero = shader_hash(state->vs) == 0x51c37e90f6583b56ull &&
                     shader_hash(state->fs) == RT05_NATIVE_CLASS_ZERO_FS &&
                     ex->depth.image == rt03_frame.material_ready && state->ds.dt &&
                     !state->ds.dw && state->ds.df == NVN_DEPTH_FUNC_EQUAL && !state->ds.st;
    int separate = rt05_disjoint_material(ex, state, vp);
    if (!class_zero && !separate) {
        rt08_light.opaque_classes = 0;
        return;
    }

    int material = rt08_native_material(ex);
    if (material < 0 || (class_zero && material != 0)) {
        rt08_light.opaque_classes = 0;
        return;
    }
    if (separate && (material < 8 || material > 13)) {
        if (material == 0) rt08_light.opaque_classes &= ~1u;
        return;
    }
    uint32_t bit = 1u << material;
    int full_packet = packet && packet->count == 6 && packet->instances == (class_zero ? 350 : 1);
    const blend_st *blend = &state->blend[0];
    int valid_blend = !(state->color.blend_en & 1) ||
        (blend->src_rgb == NVN_BLEND_FUNC_ONE && blend->eq_rgb == NVN_BLEND_EQUATION_ADD &&
         (blend->dst_rgb == NVN_BLEND_FUNC_SRC_ALPHA || blend->dst_rgb == NVN_BLEND_FUNC_ZERO));
    int full = rt10_fullscreen_raster(ex, state, vp) && rt10_material_depth(ex) && state->depth_minus_w &&
               rt10_camera_matches(ex) && valid_blend &&
               (vk_pipeline_target_wmask(state, 0) & 7) == 7 && full_packet;
    if (!vk_rt03_timing) rt_log("rt10: opaque class %d certified %d", material, full);
    if (full) rt08_light.opaque_classes |= bit;
    else rt08_light.opaque_classes &= ~bit;
}

int vk_rt08_reflection_bound(VkExec *ex, int caustics) {
    if (rt08_light.invalid || (!vk_rt08_pixel_binding().buffer && !caustics) || !rt08_material_matches(ex) ||
        (vk_rt09_diffuse && !vk_sun_composite_ready(ex))) return 0;
    const int slots[] = {1, 4, 9};
    const VkDescriptorImageInfo expected[] = {rt08_light.data.normals, rt08_light.data.linear_depth,
                                              rt08_light.data.environment};
    int valid = 1;
    vk_texture_lock();
    unsigned count = vk_rt10_water ? 2 : sizeof slots / sizeof *slots;
    for (unsigned i = 0; i < count; i++) {
        VkDescriptorImageInfo got;
        const VkTexImage *image = vk_exec_bound_sampled_locked(ex, GFX_STAGE_FS, slots[i], &got, NULL);
        valid = valid && image && !image->gone && got.imageView == expected[i].imageView &&
            got.sampler == expected[i].sampler && got.imageLayout == expected[i].imageLayout;
    }
    vk_texture_unlock();
    if (valid) {
        rt08_light.sampled = 1;
        rt_log(caustics ? "rt11: native water composite bound caustics at world %lld us" :
               vk_rt10_water ? "rt10: native water composite bound transport at world %lld us" :
               vk_rt09_diffuse ? "rt09: native class-zero composite bound diffuse radiance at world %lld us" :
                                 "rt08: native class-zero composite bound the reflection result at world %lld us",
               (long long)frame_step_world_us());
    }
    return valid;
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
        if (vk_rt08_screen && rt08_image_view(&ex->color[0]) && rt08_image_view(&ex->color[3])) {
            rt08_light.classes = ex->color[0].img;
            rt08_light.normals = ex->color[3].img;
        }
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
        if (!vk_rt07_local && !vk_sun_shadow_copy_mode(ex, &rt03_light.mode)) rt03_light.invalid = 1;
        if (rt03_shadows && !rt03_light.invalid && rt03_frame.scene && !rt03_frame.fence &&
            (!vk_rt05_shadows || !rt03_frame.depth_invalid) &&
            rt03_frame.device == rt03_light.device->image && rt03_frame.linear == rt03_light.linear->image) {
            rt03_frame.fence = ex->fence;
            rt03_frame.raster = ex->color[0].image;
            rt03_frame.depth[0] = rt03_light.device;
            rt03_frame.depth[1] = rt03_light.linear;
            memcpy(rt03_frame.c4, rt03_light.c4, sizeof rt03_frame.c4);
            const char *water_sun = vk_rt10_water && !vk_rt03_timing ? cfg_get("TOTK_RT11_WATER_SUN") : NULL;
            if (water_sun && !strcmp(water_sun, "1") &&
                rt10_image_target(&ex->color[0], VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 800, 448)) {
                if (ex->nfbl) vk_exec_barrier(ex);
                const char *why = copy_out(ex, rt03_frame.raster, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                                           0, 0, 800, 448, 1, "rt11-water-sun");
                if (why) rt_log("rt11: native sunlight capture failed: %s", why);
            }
            if (vk_rt07_local || vk_rt08_trace) {
                if (ex->nfbl) vk_exec_barrier(ex);
                const VkRt08Lighting *lighting = vk_rt08_trace ? rt08_lighting_current(ex) : NULL;
                if (vk_rt08_trace && !lighting) rt_log("rt08: native sunlight or environment binding unverified");
                if (rt11_solar_capture && pass_draws == 3 && rt11_solar_light_draws == 3 &&
                    !rt11_solar_pass_written && rt11_solar_fence == ex->fence &&
                    rt11_solar_depth == ex->depth.image && rt11_solar_depth_fence == ex->fence &&
                    rt11_solar_image == ex->color[0].image &&
                    rt10_image_target(&ex->color[0], VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 800, 448) &&
                    (ex->color[0].img->usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
                    VkImageView view = vk_exec_target_view(ex->color[0].img, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
                    vk_rt11_solar_record(ex, lighting, view, rt03_frame.c4, rt11_solar_direction,
                                         rt11_solar_capture - 1);
                }
                vk_scene_capture_sun(ex, rt03_frame.c4, rt03_frame.depth[0], rt03_frame.depth[1],
                                     ex->color[0].img, VK_NULL_HANDLE, rt03_frame.scene, lighting);
                if (vk_rt07_local)
                    rt07_points.depth = ex->color[7].format == VK_FORMAT_R32_SFLOAT && rt05_sunlight_target(&ex->color[7]) ?
                                        ex->color[7].image : VK_NULL_HANDLE;
            }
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
    if (vk_rt07_local || vk_rt08_trace) return;
    if (rt03_frame.last_filter && !rt03_frame.class_patch_full &&
        ex->color[0].image == rt03_frame.raster && ex->fence == rt03_frame.fence &&
        ex->color[0].img && !ex->color[0].level && !ex->color[0].base_layer && ex->color[0].samples == 1) {
        if (ex->nfbl) vk_exec_barrier(ex);
        VkImageView classes = vk_rt05_shadows ? rt05_class_view(ex) : VK_NULL_HANDLE;
        rt03_frame.shadow = vk_scene_capture_sun(ex, rt03_frame.c4, rt03_frame.depth[0], rt03_frame.depth[1],
                                                 ex->color[0].img, classes, rt03_frame.scene, NULL);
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

static void rt07_dump_proxy(const char *name, uint64_t address, uint64_t size) {
    VkMemSpan span;
    if (!address || !size || !vk_mem_resolve(address, size, &span) ||
        !vk_mem_span_inplace(&span) || vk_mem_gpu_write_pending(address, size))
        return;
    char path[500];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite((const void *)(uintptr_t)address, 1, (size_t)size, f);
        fclose(f);
    }
}

static void rt07_dump_light(Str *out, VkExec *ex, const VkPipeState *state, uint64_t vs, uint64_t fs,
                            const p_draw_idx *packet, VkViewport viewport) {
    if (!dump_ubo || vs != 0xa2017299d1a04b7dull || fs != 0x7da836ffc48198f6ull ||
        ex->pass_w != 800 || ex->pass_h != 448)
        return;
    const uint8_t *camera = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 3, 16 * 16, 1);
    const uint8_t *light = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 4, 8 * 16, 1);
    if (!camera || !light) {
        sp(out, "    rt07 point light: no CPU snapshot of the bound blocks\n");
        return;
    }
    sp(out, "    rt07 point light: cull %u front %u count %d instances %d blend %u depth %u/%u/%u\n",
       state->poly.cull, state->poly.front, packet ? packet->count : 0, packet ? packet->instances : 0,
       state->color.blend_en, state->ds.dt, state->ds.dw, state->ds.df);
    sp(out, "    rt07 point viewport: %g %g %g %g %g %g, attachments %u samples %u discard %u alpha %u logic %u stencil %u\n",
       viewport.x, viewport.y, viewport.width, viewport.height, viewport.minDepth, viewport.maxDepth,
       ex->pass_ncolor, state->samples, state->raster_discard, state->color.alpha_func,
       state->color.logic_op, state->ds.st);
    for (unsigned i = 0; i < 2; i++) {
        const blend_st *blend = &state->blend[i];
        sp(out, "    rt07 point blend %u: mask %u op %u source %u destination %u\n",
           i, vk_pipeline_target_wmask(state, i), blend->eq_rgb, blend->src_rgb, blend->dst_rgb);
    }
    if (packet && packet->count == 864) {
        va_st attr;
        memcpy(&attr, state->vattr, sizeof attr);
        const NVNbufferRange *vertices = attr.stream < 16 ? &ex->vbuf[attr.stream] : NULL;
        sp(out, "    rt07 point proxy: index %llx type %d base %d, vertex %llx bytes %llu format %u offset %u stride %u\n",
           (unsigned long long)packet->ibuf, packet->itype, packet->base_vertex,
           (unsigned long long)(vertices ? vertices->address : 0),
           (unsigned long long)(vertices ? vertices->size : 0), attr.fmt, attr.offset,
           vertices ? state->vstream[attr.stream].stride : 0);
        static int exported;
        if (!exported && vertices && vertices->size <= 65536 && packet->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT) {
            exported = 1;
            rt07_dump_proxy("rt07-proxy-indices.bin", packet->ibuf, 864 * sizeof(uint16_t));
            rt07_dump_proxy("rt07-proxy-vertices.bin", vertices->address, vertices->size);
        }
    }
    for (unsigned bank = 0; bank < 2; bank++) {
        unsigned rows = bank ? 8 : 16;
        const uint8_t *bytes = bank ? light : camera;
        sp(out, "    rt07 bound fs c%u", bank + 3);
        for (unsigned i = 0; i < rows; i++) {
            float v[4];
            memcpy(v, bytes + i * sizeof v, sizeof v);
            sp(out, "\n      [%u] %a %a %a %a", i, (double)v[0], (double)v[1], (double)v[2], (double)v[3]);
        }
        sp(out, "\n");
    }
}

static struct {
    uint64_t fence;
    VkImage grid;
    float light[3], color[3], domain[3], inverse_extent, view[12], eye[3];
    unsigned lights, grids, scene_attempted;
    int grid_cleared;
    int companion_written, scene_published, consumer_bound;
    VkImage fog_output, visual_fog, visual_half;
} rt11_fog_frame;

static void rt11_fog_grid_write(const VkExec *ex, VkImage image) {
    if (image && rt11_fog_frame.fence == ex->fence && image == rt11_fog_frame.grid) {
        rt11_fog_frame.grid = VK_NULL_HANDLE;
        rt11_fog_frame.companion_written = rt11_fog_frame.scene_published = 0;
    }
}

// Save the selected emitter's RGB contribution separately from the original light grid.
// The native alpha-over blend uses the same destination and alpha with or without this
// emitter. Subtract one UNORM step from the source delta before publishing its share.
static uint32_t *rt11_grid_spirv(const uint32_t *source, size_t words, size_t *patched_words) {
    enum {
        DECORATE = 71, MEMBER_DECORATE = 72, TYPE_VECTOR = 23, TYPE_ARRAY = 29, TYPE_STRUCT = 30,
        TYPE_POINTER = 32, VARIABLE = 59, CONSTANT = 43, LOAD = 61, STORE = 62, ACCESS_CHAIN = 65,
        I_EQUAL = 170, SELECT = 169, F_MUL = 133, F_SUB = 131, I_MUL = 132, I_ADD = 128,
        EXT_INST = 12, F_TO_I = 110, CONSTRUCT = 80, EXTRACT = 81,
    };
    enum {
        UINT = 1, INT = 6, FLOAT = 4, VEC4 = 5, BOOL = 58, GLSL = 502,
        ZERO_I = 484, TWO_I = 519, THREE_I = 509, ZERO = 537, ONE = 823,
        FUNCTION = 7, STORAGE = 12, F_MAX = 40, F_CLAMP = 43, FMA = 50,
    };
    enum {
        VALUE_PTR, ADDR, ARRAY, BLOCK, BLOCK_PTR, TEXEL_PTR, COMPANION, WIDTH, QUANTIZATION_MARGIN,
        LIGHT, SELECTED, ALPHA, FRAGMENT, X, Y, COL, ROW, OFFSET, INDEX, PIXEL_PTR, TEXEL,
        FIRST_COMPONENT,
    };
    enum {
        AMOUNT, OLD_AMOUNT, PRODUCT, CHOSEN, RAW, NUMERATOR, WEIGHTED, CONTRIBUTION,
        WITHOUT, BASE, TOTAL, DELTA, ROUNDED, EFFECTIVE, COMPONENT_IDS,
    };
    *patched_words = 0;
    if (words != 8895 || source[0] != 0x07230203 || source[3] != 1824) return NULL;
    // These five insertion sites belong to the verified native producer.
    const size_t extra_words = 512;
    uint32_t *out = malloc((words + extra_words) * sizeof *out);
    if (!out) return NULL;
    memcpy(out, source, 5 * sizeof *out);
    const uint32_t bound = source[3];
    out[3] += FIRST_COMPONENT + 3 * COMPONENT_IDS;
    size_t n = 5, input = 5;
#define ID(id) (bound + (id))
#define RGB(channel, id) (bound + FIRST_COMPONENT + (channel) * COMPONENT_IDS + (id))
#define COPY_TO(offset) do { \
        size_t count = (offset) - input; \
        if (count > words + extra_words - n) goto fail; \
        memcpy(out + n, source + input, count * sizeof *out); \
        n += count; \
        input = (offset); \
    } while (0)
#define EMIT(op, ...) do { \
        const uint32_t operands[] = {__VA_ARGS__}; \
        size_t count = sizeof operands / sizeof *operands; \
        if (count + 1 > words + extra_words - n) goto fail; \
        out[n++] = (uint32_t)(count + 1) << 16 | (op); \
        memcpy(out + n, operands, count * sizeof *out); \
        n += count; \
    } while (0)
    COPY_TO(648);
    EMIT(DECORATE, ID(BLOCK), 2);
    EMIT(DECORATE, ID(ARRAY), 6, 16);
    EMIT(MEMBER_DECORATE, ID(BLOCK), 0, 35, 0);
    EMIT(MEMBER_DECORATE, ID(BLOCK), 1, 35, 8);
    EMIT(MEMBER_DECORATE, ID(BLOCK), 2, 35, 16);
    EMIT(MEMBER_DECORATE, ID(BLOCK), 3, 35, 32);
    EMIT(DECORATE, ID(COMPANION), 34, 0);
    EMIT(DECORATE, ID(COMPANION), 33, 14);

    COPY_TO(1001);
    EMIT(TYPE_POINTER, ID(VALUE_PTR), FUNCTION, FLOAT);
    EMIT(TYPE_VECTOR, ID(ADDR), UINT, 2);
    EMIT(TYPE_ARRAY, ID(ARRAY), VEC4);
    EMIT(TYPE_STRUCT, ID(BLOCK), ID(ADDR), ID(ADDR), VEC4, ID(ARRAY));
    EMIT(TYPE_POINTER, ID(BLOCK_PTR), STORAGE, ID(BLOCK));
    EMIT(TYPE_POINTER, ID(TEXEL_PTR), STORAGE, VEC4);
    EMIT(VARIABLE, ID(BLOCK_PTR), ID(COMPANION), STORAGE);
    EMIT(CONSTANT, INT, ID(WIDTH), 200);
    EMIT(CONSTANT, FLOAT, ID(QUANTIZATION_MARGIN), 0xbb808081u);

    COPY_TO(1888);
    for (unsigned c = 0; c < 3; ++c)
        EMIT(VARIABLE, ID(VALUE_PTR), RGB(c, AMOUNT), FUNCTION, ZERO);

    COPY_TO(4186);
    // Local light index and the RGB factors of the first native light loop.
    const uint32_t rgb[] = {918, 931, 942}, strength[] = {908, 921, 934};
    EMIT(LOAD, INT, ID(LIGHT), 129);
    EMIT(I_EQUAL, BOOL, ID(SELECTED), ID(LIGHT), ZERO_I);
    for (unsigned c = 0; c < 3; ++c) {
        EMIT(LOAD, FLOAT, RGB(c, OLD_AMOUNT), RGB(c, AMOUNT));
        EMIT(F_MUL, FLOAT, RGB(c, PRODUCT), rgb[c], strength[c]);
        EMIT(SELECT, FLOAT, RGB(c, CHOSEN), ID(SELECTED), RGB(c, PRODUCT), RGB(c, OLD_AMOUNT));
        EMIT(STORE, RGB(c, AMOUNT), RGB(c, CHOSEN));
    }

    COPY_TO(8893);
    const uint32_t full_rgb[] = {1789, 1805, 1821}, scale[] = {1776, 1792, 1808};
    EMIT(EXT_INST, FLOAT, ID(ALPHA), GLSL, F_CLAMP, 1823, ZERO, ONE);
    for (unsigned c = 0; c < 3; ++c) {
        EMIT(LOAD, FLOAT, RGB(c, RAW), RGB(c, AMOUNT));
        EMIT(F_MUL, FLOAT, RGB(c, NUMERATOR), RGB(c, RAW), 1757);
        EMIT(F_MUL, FLOAT, RGB(c, WEIGHTED), RGB(c, NUMERATOR), 1787);
        EMIT(F_MUL, FLOAT, RGB(c, CONTRIBUTION), RGB(c, WEIGHTED), scale[c]);
        EMIT(F_SUB, FLOAT, RGB(c, WITHOUT), full_rgb[c], RGB(c, CONTRIBUTION));
        EMIT(EXT_INST, FLOAT, RGB(c, BASE), GLSL, F_CLAMP, RGB(c, WITHOUT), ZERO, ONE);
        EMIT(EXT_INST, FLOAT, RGB(c, TOTAL), GLSL, F_CLAMP, full_rgb[c], ZERO, ONE);
        EMIT(F_SUB, FLOAT, RGB(c, DELTA), RGB(c, TOTAL), RGB(c, BASE));
        EMIT(EXT_INST, FLOAT, RGB(c, ROUNDED), GLSL, FMA, ID(ALPHA), RGB(c, DELTA), ID(QUANTIZATION_MARGIN));
        EMIT(EXT_INST, FLOAT, RGB(c, EFFECTIVE), GLSL, F_MAX, RGB(c, ROUNDED), ZERO);
    }
    EMIT(LOAD, VEC4, ID(FRAGMENT), 31);
    EMIT(EXTRACT, FLOAT, ID(X), ID(FRAGMENT), 0);
    EMIT(EXTRACT, FLOAT, ID(Y), ID(FRAGMENT), 1);
    EMIT(F_TO_I, INT, ID(COL), ID(X));
    EMIT(F_TO_I, INT, ID(ROW), ID(Y));
    EMIT(I_MUL, INT, ID(OFFSET), ID(ROW), ID(WIDTH));
    EMIT(I_ADD, INT, ID(INDEX), ID(OFFSET), ID(COL));
    EMIT(ACCESS_CHAIN, ID(TEXEL_PTR), ID(PIXEL_PTR), ID(COMPANION), THREE_I, ID(INDEX));
    EMIT(CONSTRUCT, VEC4, ID(TEXEL), RGB(0, EFFECTIVE), RGB(1, EFFECTIVE), RGB(2, EFFECTIVE),
         vk_rt11_fog_audit ? ONE : ZERO);
    EMIT(STORE, ID(PIXEL_PTR), ID(TEXEL));
    COPY_TO(words);
#undef EMIT
#undef COPY_TO
#undef RGB
#undef ID
    *patched_words = n;
    return out;
fail:
    free(out);
    return NULL;
}

// Select the strongest owned sample inside the native march. Trace one ray after
// it finishes and remove that sample's RGB integral only when the ray is blocked.
static uint32_t *rt11_fog_spirv(const uint32_t *source, size_t words, size_t *patched_words) {
    enum {
        CAPABILITY = 17, EXTENSION = 10, DECORATE = 71, MEMBER_DECORATE = 72, TYPE_VECTOR = 23,
        TYPE_RUNTIME_ARRAY = 29, TYPE_STRUCT = 30, TYPE_POINTER = 32, VARIABLE = 59,
        CONSTANT = 43, LOAD = 61, STORE = 62, ACCESS_CHAIN = 65, SELECT = 169,
        F_MUL = 133, F_SUB = 131, I_MUL = 132, I_ADD = 128, F_DIV = 136, VECTOR_SCALE = 142,
        EXT_INST = 12, F_TO_I = 110, CONSTRUCT = 80, EXTRACT = 81, SHUFFLE = 79,
        F_ORDERED_GREATER = 186, F_ORDERED_LESS = 184, AND = 167, NOT = 168,
        BITWISE_OR = 197, I_NOT_EQUAL = 171, U_LESS = 176, ATOMIC_IADD = 234,
        PHI = 245, SELECTION_MERGE = 247, LOOP_MERGE = 246, LABEL = 248,
        BRANCH = 249, BRANCH_CONDITIONAL = 250, CONSTANT_FALSE = 42, CONSTANT_COMPOSITE = 44,
        CONVERT_AS = 4447, TYPE_QUERY = 4472, QUERY_INIT = 4473, QUERY_PROCEED = 4477,
        QUERY_INTERSECTION = 4479, TYPE_AS = 5341,
    };
    enum {
        UINT = 1, INT = 6, FLOAT = 4, VEC4 = 5, BOOL = 197, GLSL = 284,
        ZERO_I = 237, ONE_I = 232, TWO_I = 243, THREE_I = 252,
        ZERO = 272, ONE = 294, INPUT = 1, FUNCTION = 7, STORAGE = 12,
        FLOOR = 8, F_MIN = 37, F_MAX = 40, F_CLAMP = 43, S_CLAMP = 45, MIX = 46, LENGTH = 66,
    };
    enum {
        VEC3, UINT2, GRID_ARRAY, BUFFER_BLOCK, BLOCK_PTR, ADDRESS_PTR, TEXEL_PTR, PARTICIPATING_BUF,
        COUNTER_PTR, HELPER_PTR, HELPER, FLOAT_PTR, SAMPLE_PTR, SCATTER_PTR, FALSE_B,
        SCENE_T, QUERY_T, QUERY_PTR, QUERY, BEST_WEIGHT, BEST_POS, BEST_SCATTER,
        WIDTH, MAX_TEXEL, WIDTH_F, HALF, THRESHOLD, START_BIAS, END_MARGIN, MIN_RANGE, RANGE,
        FLAGS, MASK, COMMITTED, ZERO_U,
        GRID_JOIN, SAMPLE_GRID, NATIVE_GREEN, NATIVE_WEIGHT, STRONG_NATIVE, SAMPLE_ELIGIBLE,
        U, V, CLAMP_U, CLAMP_V, SCALED_U, SCALED_V, X, Y, FLOOR_X, FLOOR_Y,
        WEIGHT_X, WEIGHT_Y, IX, IY, NX, NY, COL0, COL1, ROW0, ROW1,
        ROW_OFFSET0, ROW_OFFSET1, WEIGHT_X4, WEIGHT_Y4, MIX0, MIX1, OWNED_RGB,
        CANDIDATE, METRIC, PREVIOUS, STRONG, STRONGER, BETTER, STORE_CANDIDATE, SAMPLE_JOIN,
        CANDIDATE_X, CANDIDATE_Y, CANDIDATE_Z, POS, PEAK, LIT, IS_HELPER, PRIMARY, SHOULD_TRACE,
        FINAL_JOIN, CHECK_SAMPLE, ADDRESS_SLOT, ADDRESS, LOW_WORD, HIGH_WORD, ALL_BITS, LOADED,
        LIGHT_SLOT, LIGHT4, LIGHT, ORIGIN, TOWARD, DISTANCE, FAR_ENOUGH, NEAR_ENOUGH, RANGE_OK, VALID,
        TRACE, INNER_JOIN, RAY_COUNTER, RAY_OLD_COUNT, TLAS, INV_RANGE, DIRECTION, STOP,
        TRACE_LOOP, TRACE_STEP, TRACE_FINISH, TRACE_CONTINUE, MORE, HIT_TYPE, HIT, BLOCKED,
        SUBTRACT, SUBTRACT_JOIN, HIT_COUNTER, HIT_OLD_COUNT, REMOVED_RGB,
        FIRST_CORNER, FIRST_COLOR = FIRST_CORNER + 4 * 3, IDS = FIRST_COLOR + 3 * 5,
        ZERO_VEC4 = IDS, LOSS_TRACK, GRID_PIXELS, PROOF_CAPACITY, PROOF_STRIDE, NO_HIT, UINT_PTR, HIT_TRACK,
        LOSS, PROOF_RECORD, PROOF_VALID, WRITE_PROOF, PROOF_JOIN,
        PIXEL_COORD, PIXEL_X, PIXEL_Y, PROOF_OFFSET, PROOF_INDEX, PROOF_LOCATION_INDEX, PROOF_SOURCE_INDEX,
        NORMALIZATION, SCATTER_FACTOR, COMMON_FACTOR, PROOF_PTR, PROOF_VALUE, ACTUAL_LOSS,
        PROOF_LOCATION_PTR, PROOF_LOCATION, PROOF_SOURCE_PTR, PROOF_SOURCE,
        PROOF_RGB, PROOF_IDS = PROOF_RGB + 12,
        AUDIT_BASE = PROOF_IDS, AUDIT_CAPACITY, AUDIT_VALID, WRITE_AUDIT, AUDIT_JOIN,
        AUDIT_INDEX, AUDIT_PTR, AUDIT_RAY, AUDIT_IDS,
    };
    enum { CORNER_INDEX, CORNER_POINTER, CORNER_RGB };
    enum { REMOVED_COMPONENT, TOTAL_COMPONENT, DELTA, NONNEGATIVE_COMPONENT, REMAINING_COMPONENT };
    enum { LOSS_COMPONENT, LIGHT_RESPONSE, COLOR_LOSS, CLAMPED_LOSS };
    *patched_words = 0;
    if (words != 5200 || source[0] != 0x07230203 || source[3] != 931) return NULL;
    const size_t extra_words = vk_rt11_fog_audit ? 1512 : vk_rt11_fog_visual ? 1376 : 1024;
    uint32_t *out = malloc((words + extra_words) * sizeof *out);
    if (!out) return NULL;
    memcpy(out, source, 5 * sizeof *out);
    const uint32_t bound = source[3];
    out[3] += vk_rt11_fog_audit ? AUDIT_IDS : vk_rt11_fog_visual ? PROOF_IDS : IDS;
    size_t n = 5, input = 5;
#define ID(id) (bound + (id))
#define CORNER(point, id) ID(FIRST_CORNER + (point) * 3 + (id))
#define RGB(channel, id) ID(FIRST_COLOR + (channel) * 5 + (id))
#define PROOF_COLOR(channel, id) ID(PROOF_RGB + (channel) * 4 + (id))
#define COPY_TO(offset) do { \
        size_t count = (offset) - input; \
        if (count > words + extra_words - n) goto fail; \
        memcpy(out + n, source + input, count * sizeof *out); \
        n += count; \
        input = (offset); \
    } while (0)
#define EMIT(op, ...) do { \
        const uint32_t operands[] = {__VA_ARGS__}; \
        size_t count = sizeof operands / sizeof *operands; \
        if (count + 1 > words + extra_words - n) goto fail; \
        out[n++] = (uint32_t)(count + 1) << 16 | (op); \
        memcpy(out + n, operands, count * sizeof *out); \
        n += count; \
    } while (0)
    COPY_TO(25);
    EMIT(CAPABILITY, 4472);
    EMIT(EXTENSION, 0x5f565053u, 0x5f52484bu, 0x5f796172u, 0x72657571u, 0x00000079u);
    COPY_TO(44);
    const size_t entry = n;
    COPY_TO(56);
    out[entry] += 1u << 16;
    out[n++] = ID(HELPER);
    COPY_TO(816);
    EMIT(DECORATE, ID(BUFFER_BLOCK), 2);
    EMIT(DECORATE, ID(GRID_ARRAY), 6, 16);
    EMIT(MEMBER_DECORATE, ID(BUFFER_BLOCK), 0, 35, 0);
    EMIT(MEMBER_DECORATE, ID(BUFFER_BLOCK), 1, 35, 8);
    EMIT(MEMBER_DECORATE, ID(BUFFER_BLOCK), 2, 35, 16);
    EMIT(MEMBER_DECORATE, ID(BUFFER_BLOCK), 3, 35, 32);
    EMIT(DECORATE, ID(PARTICIPATING_BUF), 34, 0);
    EMIT(DECORATE, ID(PARTICIPATING_BUF), 33, 14);
    EMIT(DECORATE, ID(HELPER), 11, 23);

    COPY_TO(1148);
    EMIT(TYPE_VECTOR, ID(VEC3), FLOAT, 3);
    EMIT(TYPE_VECTOR, ID(UINT2), UINT, 2);
    EMIT(TYPE_RUNTIME_ARRAY, ID(GRID_ARRAY), VEC4);
    EMIT(TYPE_STRUCT, ID(BUFFER_BLOCK), ID(UINT2), ID(UINT2), VEC4, ID(GRID_ARRAY));
    EMIT(TYPE_POINTER, ID(BLOCK_PTR), STORAGE, ID(BUFFER_BLOCK));
    EMIT(TYPE_POINTER, ID(ADDRESS_PTR), STORAGE, ID(UINT2));
    EMIT(TYPE_POINTER, ID(TEXEL_PTR), STORAGE, VEC4);
    EMIT(TYPE_POINTER, ID(COUNTER_PTR), STORAGE, UINT);
    EMIT(VARIABLE, ID(BLOCK_PTR), ID(PARTICIPATING_BUF), STORAGE);
    EMIT(TYPE_POINTER, ID(HELPER_PTR), INPUT, BOOL);
    EMIT(VARIABLE, ID(HELPER_PTR), ID(HELPER), INPUT);
    EMIT(TYPE_POINTER, ID(FLOAT_PTR), FUNCTION, FLOAT);
    EMIT(TYPE_POINTER, ID(SAMPLE_PTR), FUNCTION, ID(VEC3));
    EMIT(TYPE_POINTER, ID(SCATTER_PTR), FUNCTION, VEC4);
    EMIT(CONSTANT_FALSE, BOOL, ID(FALSE_B));
    EMIT(TYPE_AS, ID(SCENE_T));
    EMIT(TYPE_QUERY, ID(QUERY_T));
    EMIT(TYPE_POINTER, ID(QUERY_PTR), FUNCTION, ID(QUERY_T));
    EMIT(CONSTANT, INT, ID(WIDTH), 200);
    EMIT(CONSTANT, INT, ID(MAX_TEXEL), 199);
    EMIT(CONSTANT, FLOAT, ID(WIDTH_F), 0x43480000);
    EMIT(CONSTANT, FLOAT, ID(HALF), 0x3f000000);
    EMIT(CONSTANT, FLOAT, ID(THRESHOLD), 0x3727c5ac);
    EMIT(CONSTANT, FLOAT, ID(START_BIAS), 0x3ccccccd);
    EMIT(CONSTANT, FLOAT, ID(END_MARGIN), 0x3e19999a);
    EMIT(CONSTANT, FLOAT, ID(MIN_RANGE), 0x3e800000);
    EMIT(CONSTANT, FLOAT, ID(RANGE), 0x42800000);
    EMIT(CONSTANT, UINT, ID(FLAGS), 132);
    EMIT(CONSTANT, UINT, ID(MASK), 255);
    EMIT(CONSTANT, UINT, ID(COMMITTED), 1);
    EMIT(CONSTANT, UINT, ID(ZERO_U), 0);
    if (vk_rt11_fog_visual) {
        EMIT(CONSTANT_COMPOSITE, VEC4, ID(ZERO_VEC4), ZERO, ZERO, ZERO, ZERO);
        EMIT(TYPE_POINTER, ID(UINT_PTR), FUNCTION, UINT);
        EMIT(CONSTANT, UINT, ID(GRID_PIXELS), 40000);
        EMIT(CONSTANT, UINT, ID(PROOF_CAPACITY), 400 * 224);
        EMIT(CONSTANT, UINT, ID(PROOF_STRIDE), 3);
        EMIT(CONSTANT, UINT, ID(NO_HIT), UINT32_MAX);
        if (vk_rt11_fog_audit) {
            EMIT(CONSTANT, UINT, ID(AUDIT_BASE), 40000 + 3 * 400 * 224);
            EMIT(CONSTANT, UINT, ID(AUDIT_CAPACITY), 2 * 400 * 224);
        }
    }
    COPY_TO(1155);
    EMIT(VARIABLE, ID(QUERY_PTR), ID(QUERY), FUNCTION);
    EMIT(VARIABLE, ID(FLOAT_PTR), ID(BEST_WEIGHT), FUNCTION, ZERO);
    EMIT(VARIABLE, ID(SAMPLE_PTR), ID(BEST_POS), FUNCTION);
    EMIT(VARIABLE, ID(SCATTER_PTR), ID(BEST_SCATTER), FUNCTION);
    if (vk_rt11_fog_visual) {
        EMIT(VARIABLE, ID(SCATTER_PTR), ID(LOSS_TRACK), FUNCTION, ID(ZERO_VEC4));
        EMIT(VARIABLE, ID(UINT_PTR), ID(HIT_TRACK), FUNCTION, ID(NO_HIT));
    }
    COPY_TO(1487);
    // An unverified draw binds the small zero buffer. It may read the address but skips grid loads.
    EMIT(ACCESS_CHAIN, ID(ADDRESS_PTR), ID(ADDRESS_SLOT), ID(PARTICIPATING_BUF), ZERO_I);
    EMIT(LOAD, ID(UINT2), ID(ADDRESS), ID(ADDRESS_SLOT));
    EMIT(EXTRACT, UINT, ID(LOW_WORD), ID(ADDRESS), 0);
    EMIT(EXTRACT, UINT, ID(HIGH_WORD), ID(ADDRESS), 1);
    EMIT(BITWISE_OR, UINT, ID(ALL_BITS), ID(LOW_WORD), ID(HIGH_WORD));
    EMIT(I_NOT_EQUAL, BOOL, ID(LOADED), ID(ALL_BITS), ID(ZERO_U));

    COPY_TO(3875);
    // %664 is the sanitized native fog-grid coordinate and %693 its native density weight.
    // A zero native grid channel or density cannot contribute the selected emitter's green scattering.
    EMIT(EXTRACT, FLOAT, ID(NATIVE_GREEN), 665, 1);
    EMIT(F_MUL, FLOAT, ID(NATIVE_WEIGHT), ID(NATIVE_GREEN), 693);
    EMIT(F_ORDERED_GREATER, BOOL, ID(STRONG_NATIVE), ID(NATIVE_WEIGHT), ZERO);
    EMIT(AND, BOOL, ID(SAMPLE_ELIGIBLE), ID(LOADED), ID(STRONG_NATIVE));
    EMIT(SELECTION_MERGE, ID(GRID_JOIN), 0);
    EMIT(BRANCH_CONDITIONAL, ID(SAMPLE_ELIGIBLE), ID(SAMPLE_GRID), ID(GRID_JOIN));
    EMIT(LABEL, ID(SAMPLE_GRID));
    EMIT(EXTRACT, FLOAT, ID(U), 664, 0);
    EMIT(EXTRACT, FLOAT, ID(V), 664, 1);
    EMIT(EXT_INST, FLOAT, ID(CLAMP_U), GLSL, F_CLAMP, ID(U), ZERO, ONE);
    EMIT(EXT_INST, FLOAT, ID(CLAMP_V), GLSL, F_CLAMP, ID(V), ZERO, ONE);
    EMIT(F_MUL, FLOAT, ID(SCALED_U), ID(CLAMP_U), ID(WIDTH_F));
    EMIT(F_MUL, FLOAT, ID(SCALED_V), ID(CLAMP_V), ID(WIDTH_F));
    EMIT(F_SUB, FLOAT, ID(X), ID(SCALED_U), ID(HALF));
    EMIT(F_SUB, FLOAT, ID(Y), ID(SCALED_V), ID(HALF));
    EMIT(EXT_INST, FLOAT, ID(FLOOR_X), GLSL, FLOOR, ID(X));
    EMIT(EXT_INST, FLOAT, ID(FLOOR_Y), GLSL, FLOOR, ID(Y));
    EMIT(F_SUB, FLOAT, ID(WEIGHT_X), ID(X), ID(FLOOR_X));
    EMIT(F_SUB, FLOAT, ID(WEIGHT_Y), ID(Y), ID(FLOOR_Y));
    EMIT(F_TO_I, INT, ID(IX), ID(FLOOR_X));
    EMIT(F_TO_I, INT, ID(IY), ID(FLOOR_Y));
    EMIT(I_ADD, INT, ID(NX), ID(IX), ONE_I);
    EMIT(I_ADD, INT, ID(NY), ID(IY), ONE_I);
    EMIT(EXT_INST, INT, ID(COL0), GLSL, S_CLAMP, ID(IX), ZERO_I, ID(MAX_TEXEL));
    EMIT(EXT_INST, INT, ID(COL1), GLSL, S_CLAMP, ID(NX), ZERO_I, ID(MAX_TEXEL));
    EMIT(EXT_INST, INT, ID(ROW0), GLSL, S_CLAMP, ID(IY), ZERO_I, ID(MAX_TEXEL));
    EMIT(EXT_INST, INT, ID(ROW1), GLSL, S_CLAMP, ID(NY), ZERO_I, ID(MAX_TEXEL));
    EMIT(I_MUL, INT, ID(ROW_OFFSET0), ID(ROW0), ID(WIDTH));
    EMIT(I_MUL, INT, ID(ROW_OFFSET1), ID(ROW1), ID(WIDTH));
    for (unsigned c = 0; c < 4; ++c) {
        EMIT(I_ADD, INT, CORNER(c, CORNER_INDEX), ID((c & 2) ? ROW_OFFSET1 : ROW_OFFSET0), ID((c & 1) ? COL1 : COL0));
        EMIT(ACCESS_CHAIN, ID(TEXEL_PTR), CORNER(c, CORNER_POINTER), ID(PARTICIPATING_BUF), THREE_I, CORNER(c, CORNER_INDEX));
        EMIT(LOAD, VEC4, CORNER(c, CORNER_RGB), CORNER(c, CORNER_POINTER));
    }
    EMIT(CONSTRUCT, VEC4, ID(WEIGHT_X4), ID(WEIGHT_X), ID(WEIGHT_X), ID(WEIGHT_X), ID(WEIGHT_X));
    EMIT(CONSTRUCT, VEC4, ID(WEIGHT_Y4), ID(WEIGHT_Y), ID(WEIGHT_Y), ID(WEIGHT_Y), ID(WEIGHT_Y));
    EMIT(EXT_INST, VEC4, ID(MIX0), GLSL, MIX, CORNER(0, CORNER_RGB), CORNER(1, CORNER_RGB), ID(WEIGHT_X4));
    EMIT(EXT_INST, VEC4, ID(MIX1), GLSL, MIX, CORNER(2, CORNER_RGB), CORNER(3, CORNER_RGB), ID(WEIGHT_X4));
    EMIT(EXT_INST, VEC4, ID(OWNED_RGB), GLSL, MIX, ID(MIX0), ID(MIX1), ID(WEIGHT_Y4));
    EMIT(VECTOR_SCALE, VEC4, ID(CANDIDATE), ID(OWNED_RGB), 693);
    EMIT(EXTRACT, FLOAT, ID(METRIC), ID(CANDIDATE), 1);
    EMIT(LOAD, FLOAT, ID(PREVIOUS), ID(BEST_WEIGHT));
    EMIT(F_ORDERED_GREATER, BOOL, ID(STRONG), ID(METRIC), ID(THRESHOLD));
    EMIT(F_ORDERED_GREATER, BOOL, ID(STRONGER), ID(METRIC), ID(PREVIOUS));
    EMIT(AND, BOOL, ID(BETTER), ID(STRONG), ID(STRONGER));
    EMIT(SELECTION_MERGE, ID(SAMPLE_JOIN), 0);
    EMIT(BRANCH_CONDITIONAL, ID(BETTER), ID(STORE_CANDIDATE), ID(SAMPLE_JOIN));
    EMIT(LABEL, ID(STORE_CANDIDATE));
    EMIT(F_SUB, FLOAT, ID(CANDIDATE_X), 514, 313);
    EMIT(F_SUB, FLOAT, ID(CANDIDATE_Y), 590, 318);
    EMIT(F_SUB, FLOAT, ID(CANDIDATE_Z), 521, 261);
    EMIT(CONSTRUCT, ID(VEC3), ID(POS), ID(CANDIDATE_X), ID(CANDIDATE_Y), ID(CANDIDATE_Z));
    EMIT(STORE, ID(BEST_WEIGHT), ID(METRIC));
    EMIT(STORE, ID(BEST_SCATTER), ID(CANDIDATE));
    EMIT(STORE, ID(BEST_POS), ID(POS));
    EMIT(BRANCH, ID(SAMPLE_JOIN));
    EMIT(LABEL, ID(SAMPLE_JOIN));
    EMIT(BRANCH, ID(GRID_JOIN));
    EMIT(LABEL, ID(GRID_JOIN));

    COPY_TO(4408);
    // Subtract from the three accumulated RGB values before native scattering normalization.
    EMIT(LOAD, FLOAT, ID(PEAK), ID(BEST_WEIGHT));
    EMIT(F_ORDERED_GREATER, BOOL, ID(LIT), ID(PEAK), ID(THRESHOLD));
    EMIT(LOAD, BOOL, ID(IS_HELPER), ID(HELPER));
    EMIT(NOT, BOOL, ID(PRIMARY), ID(IS_HELPER));
    EMIT(AND, BOOL, ID(SHOULD_TRACE), ID(LIT), ID(PRIMARY));
    EMIT(SELECTION_MERGE, ID(FINAL_JOIN), 0);
    EMIT(BRANCH_CONDITIONAL, ID(SHOULD_TRACE), ID(CHECK_SAMPLE), ID(FINAL_JOIN));
    EMIT(LABEL, ID(CHECK_SAMPLE));
    EMIT(ACCESS_CHAIN, ID(TEXEL_PTR), ID(LIGHT_SLOT), ID(PARTICIPATING_BUF), TWO_I);
    EMIT(LOAD, VEC4, ID(LIGHT4), ID(LIGHT_SLOT));
    EMIT(SHUFFLE, ID(VEC3), ID(LIGHT), ID(LIGHT4), ID(LIGHT4), 0, 1, 2);
    EMIT(LOAD, ID(VEC3), ID(ORIGIN), ID(BEST_POS));
    EMIT(F_SUB, ID(VEC3), ID(TOWARD), ID(LIGHT), ID(ORIGIN));
    EMIT(EXT_INST, FLOAT, ID(DISTANCE), GLSL, LENGTH, ID(TOWARD));
    EMIT(F_ORDERED_GREATER, BOOL, ID(FAR_ENOUGH), ID(DISTANCE), ID(MIN_RANGE));
    EMIT(F_ORDERED_LESS, BOOL, ID(NEAR_ENOUGH), ID(DISTANCE), ID(RANGE));
    EMIT(AND, BOOL, ID(RANGE_OK), ID(FAR_ENOUGH), ID(NEAR_ENOUGH));
    EMIT(AND, BOOL, ID(VALID), ID(LOADED), ID(RANGE_OK));
    EMIT(SELECTION_MERGE, ID(INNER_JOIN), 0);
    EMIT(BRANCH_CONDITIONAL, ID(VALID), ID(TRACE), ID(INNER_JOIN));
    EMIT(LABEL, ID(TRACE));
    EMIT(ACCESS_CHAIN, ID(COUNTER_PTR), ID(RAY_COUNTER), ID(PARTICIPATING_BUF), ONE_I, ZERO_I);
    EMIT(ATOMIC_IADD, UINT, ID(RAY_OLD_COUNT), ID(RAY_COUNTER), ID(COMMITTED), ID(ZERO_U), ID(COMMITTED));
    EMIT(CONVERT_AS, ID(SCENE_T), ID(TLAS), ID(ADDRESS));
    EMIT(F_DIV, FLOAT, ID(INV_RANGE), ONE, ID(DISTANCE));
    EMIT(VECTOR_SCALE, ID(VEC3), ID(DIRECTION), ID(TOWARD), ID(INV_RANGE));
    EMIT(F_SUB, FLOAT, ID(STOP), ID(DISTANCE), ID(END_MARGIN));
    if (vk_rt11_fog_audit) {
        EMIT(U_LESS, BOOL, ID(AUDIT_VALID), ID(RAY_OLD_COUNT), ID(AUDIT_CAPACITY));
        EMIT(SELECTION_MERGE, ID(AUDIT_JOIN), 0);
        EMIT(BRANCH_CONDITIONAL, ID(AUDIT_VALID), ID(WRITE_AUDIT), ID(AUDIT_JOIN));
        EMIT(LABEL, ID(WRITE_AUDIT));
        EMIT(I_ADD, UINT, ID(AUDIT_INDEX), ID(RAY_OLD_COUNT), ID(AUDIT_BASE));
        EMIT(ACCESS_CHAIN, ID(TEXEL_PTR), ID(AUDIT_PTR), ID(PARTICIPATING_BUF), THREE_I, ID(AUDIT_INDEX));
        EMIT(CONSTRUCT, VEC4, ID(AUDIT_RAY), ID(ORIGIN), ID(STOP));
        EMIT(STORE, ID(AUDIT_PTR), ID(AUDIT_RAY));
        EMIT(BRANCH, ID(AUDIT_JOIN));
        EMIT(LABEL, ID(AUDIT_JOIN));
    }
    EMIT(QUERY_INIT, ID(QUERY), ID(TLAS), ID(FLAGS), ID(MASK), ID(ORIGIN), ID(START_BIAS), ID(DIRECTION), ID(STOP));
    EMIT(BRANCH, ID(TRACE_LOOP));
    EMIT(LABEL, ID(TRACE_LOOP));
    EMIT(LOOP_MERGE, ID(TRACE_FINISH), ID(TRACE_CONTINUE), 0);
    EMIT(BRANCH, ID(TRACE_STEP));
    EMIT(LABEL, ID(TRACE_STEP));
    EMIT(QUERY_PROCEED, BOOL, ID(MORE), ID(QUERY));
    EMIT(BRANCH_CONDITIONAL, ID(MORE), ID(TRACE_CONTINUE), ID(TRACE_FINISH));
    EMIT(LABEL, ID(TRACE_CONTINUE));
    EMIT(BRANCH, ID(TRACE_LOOP));
    EMIT(LABEL, ID(TRACE_FINISH));
    EMIT(QUERY_INTERSECTION, UINT, ID(HIT_TYPE), ID(QUERY), ID(COMMITTED));
    EMIT(I_NOT_EQUAL, BOOL, ID(HIT), ID(HIT_TYPE), ID(ZERO_U));
    EMIT(BRANCH, ID(INNER_JOIN));
    EMIT(LABEL, ID(INNER_JOIN));
    EMIT(PHI, BOOL, ID(BLOCKED), ID(FALSE_B), ID(CHECK_SAMPLE), ID(HIT), ID(TRACE_FINISH));
    EMIT(SELECTION_MERGE, ID(SUBTRACT_JOIN), 0);
    EMIT(BRANCH_CONDITIONAL, ID(BLOCKED), ID(SUBTRACT), ID(SUBTRACT_JOIN));
    EMIT(LABEL, ID(SUBTRACT));
    EMIT(ACCESS_CHAIN, ID(COUNTER_PTR), ID(HIT_COUNTER), ID(PARTICIPATING_BUF), ONE_I, ONE_I);
    EMIT(ATOMIC_IADD, UINT, ID(HIT_OLD_COUNT), ID(HIT_COUNTER), ID(COMMITTED), ID(ZERO_U), ID(COMMITTED));
    EMIT(LOAD, VEC4, ID(REMOVED_RGB), ID(BEST_SCATTER));
    const uint32_t accumulator[] = {109, 111, 113};
    for (unsigned c = 0; c < 3; ++c) {
        EMIT(EXTRACT, FLOAT, RGB(c, REMOVED_COMPONENT), ID(REMOVED_RGB), c);
        EMIT(LOAD, FLOAT, RGB(c, TOTAL_COMPONENT), accumulator[c]);
        EMIT(F_SUB, FLOAT, RGB(c, DELTA), RGB(c, TOTAL_COMPONENT), RGB(c, REMOVED_COMPONENT));
        EMIT(EXT_INST, FLOAT, RGB(c, NONNEGATIVE_COMPONENT), GLSL, F_MAX, RGB(c, DELTA), ZERO);
        EMIT(EXT_INST, FLOAT, RGB(c, REMAINING_COMPONENT), GLSL, F_MIN,
             RGB(c, NONNEGATIVE_COMPONENT), RGB(c, TOTAL_COMPONENT));
        EMIT(STORE, accumulator[c], RGB(c, REMAINING_COMPONENT));
        if (vk_rt11_fog_visual)
            EMIT(F_SUB, FLOAT, PROOF_COLOR(c, CLAMPED_LOSS), RGB(c, TOTAL_COMPONENT), RGB(c, REMAINING_COMPONENT));
    }
    if (vk_rt11_fog_visual) {
        EMIT(CONSTRUCT, VEC4, ID(ACTUAL_LOSS), PROOF_COLOR(0, CLAMPED_LOSS), PROOF_COLOR(1, CLAMPED_LOSS),
             PROOF_COLOR(2, CLAMPED_LOSS), ZERO);
        EMIT(STORE, ID(LOSS_TRACK), ID(ACTUAL_LOSS));
        EMIT(STORE, ID(HIT_TRACK), ID(HIT_OLD_COUNT));
    }
    EMIT(BRANCH, ID(SUBTRACT_JOIN));
    EMIT(LABEL, ID(SUBTRACT_JOIN));
    EMIT(BRANCH, ID(FINAL_JOIN));
    EMIT(LABEL, ID(FINAL_JOIN));
    if (vk_rt11_fog_visual) {
        COPY_TO(words - 2);
        EMIT(LOAD, VEC4, ID(LOSS), ID(LOSS_TRACK));
        EMIT(LOAD, UINT, ID(PROOF_RECORD), ID(HIT_TRACK));
        EMIT(U_LESS, BOOL, ID(PROOF_VALID), ID(PROOF_RECORD), ID(PROOF_CAPACITY));
        EMIT(SELECTION_MERGE, ID(PROOF_JOIN), 0);
        EMIT(BRANCH_CONDITIONAL, ID(PROOF_VALID), ID(WRITE_PROOF), ID(PROOF_JOIN));
        EMIT(LABEL, ID(WRITE_PROOF));
        EMIT(LOAD, VEC4, ID(PIXEL_COORD), 41);
        EMIT(EXTRACT, FLOAT, ID(PIXEL_X), ID(PIXEL_COORD), 0);
        EMIT(EXTRACT, FLOAT, ID(PIXEL_Y), ID(PIXEL_COORD), 1);
        EMIT(I_MUL, UINT, ID(PROOF_OFFSET), ID(PROOF_RECORD), ID(PROOF_STRIDE));
        EMIT(I_ADD, UINT, ID(PROOF_INDEX), ID(PROOF_OFFSET), ID(GRID_PIXELS));
        EMIT(I_ADD, UINT, ID(PROOF_LOCATION_INDEX), ID(PROOF_INDEX), ID(COMMITTED));
        // Native output is linear in the accumulated scattering for a fixed density and guide.
        // Save the output-space RGB decrease and the unchanged source alpha from this invocation.
        EMIT(F_MUL, FLOAT, ID(NORMALIZATION), 795, 788);
        EMIT(F_MUL, FLOAT, ID(SCATTER_FACTOR), ID(NORMALIZATION), 266);
        EMIT(EXT_INST, FLOAT, ID(COMMON_FACTOR), GLSL, 50, ID(SCATTER_FACTOR), 808, ID(SCATTER_FACTOR));
        const uint32_t light_response[] = {850, 885, 920};
        for (unsigned c = 0; c < 3; ++c) {
            EMIT(EXTRACT, FLOAT, PROOF_COLOR(c, LOSS_COMPONENT), ID(LOSS), c);
            EMIT(F_MUL, FLOAT, PROOF_COLOR(c, LIGHT_RESPONSE), ID(COMMON_FACTOR), light_response[c]);
            EMIT(F_MUL, FLOAT, PROOF_COLOR(c, COLOR_LOSS), PROOF_COLOR(c, LOSS_COMPONENT),
                 PROOF_COLOR(c, LIGHT_RESPONSE));
        }
        EMIT(CONSTRUCT, VEC4, ID(PROOF_VALUE), PROOF_COLOR(0, COLOR_LOSS), PROOF_COLOR(1, COLOR_LOSS),
             PROOF_COLOR(2, COLOR_LOSS), 930);
        EMIT(ACCESS_CHAIN, ID(TEXEL_PTR), ID(PROOF_PTR), ID(PARTICIPATING_BUF), THREE_I, ID(PROOF_INDEX));
        EMIT(STORE, ID(PROOF_PTR), ID(PROOF_VALUE));
        EMIT(CONSTRUCT, VEC4, ID(PROOF_LOCATION), ID(PIXEL_X), ID(PIXEL_Y), ZERO, ONE);
        EMIT(ACCESS_CHAIN, ID(TEXEL_PTR), ID(PROOF_LOCATION_PTR),
             ID(PARTICIPATING_BUF), THREE_I, ID(PROOF_LOCATION_INDEX));
        EMIT(STORE, ID(PROOF_LOCATION_PTR), ID(PROOF_LOCATION));
        EMIT(I_ADD, UINT, ID(PROOF_SOURCE_INDEX), ID(PROOF_LOCATION_INDEX), ID(COMMITTED));
        EMIT(CONSTRUCT, VEC4, ID(PROOF_SOURCE), 851, 886, 921, 930);
        EMIT(ACCESS_CHAIN, ID(TEXEL_PTR), ID(PROOF_SOURCE_PTR),
             ID(PARTICIPATING_BUF), THREE_I, ID(PROOF_SOURCE_INDEX));
        EMIT(STORE, ID(PROOF_SOURCE_PTR), ID(PROOF_SOURCE));
        EMIT(BRANCH, ID(PROOF_JOIN));
        EMIT(LABEL, ID(PROOF_JOIN));
    }
    COPY_TO(words);
#undef EMIT
#undef COPY_TO
#undef PROOF_COLOR
#undef RGB
#undef CORNER
#undef ID
    *patched_words = n;
    return out;
fail:
    free(out);
    return NULL;
}

static const GfxShader *rt11_fog_variants[2];
static const GfxShader *rt11_fog_variant(unsigned part, const GfxShader *original) {
    static int attempted[2];
    if (attempted[part]) return rt11_fog_variants[part];
    attempted[part] = 1;
    uint64_t native_words;
    size_t patched_words;
    const uint32_t *native = gfx_shader_spirv(original, &native_words);
    uint32_t *code = part ? rt11_fog_spirv(native, (size_t)native_words, &patched_words) :
                            rt11_grid_spirv(native, (size_t)native_words, &patched_words);
    if (code)
        rt11_fog_variants[part] = gfx_shader_storage_variant(original, code, patched_words, 14,
                                                               GFX_SSBO_RT11_FOG, 1);
    free(code);
    if (!rt11_fog_variants[part])
        rt_log("rt11: native %s shader variant unavailable", part ? "fog" : "grid");
    return rt11_fog_variants[part];
}

// Follow the first local emitter from its 3D light volume to the XZ light grid and
// the native fog draw. The light grid by itself contains no emitter height.
static void rt11_fog_inputs(VkExec *ex, const VkPipeState *state) {
    if (rt11_fog_frame.fence != ex->fence) {
        memset(&rt11_fog_frame, 0, sizeof rt11_fog_frame);
        rt11_fog_frame.fence = ex->fence;
    }
    uint64_t fs = state->fs == rt11_fog_variants[0] && state->fs ? 0xdb085a07307146a2ull :
                  shader_hash(state->fs);
    if (state->raster_discard) return;
    if (fs == 0x23cfc1de4ab53d5dull && shader_hash(state->vs) == 0xa2017299d1a04b7dull) {
        if (rt11_fog_frame.lights++) return;
        const uint8_t *uniform = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 4, 5 * 16, 0);
        const uint8_t *camera = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 3, 10 * 16, 1);
        if (!uniform || !camera) return;
        memcpy(rt11_fog_frame.color, uniform + 3 * 16, sizeof rt11_fog_frame.color);
        memcpy(rt11_fog_frame.light, uniform + 4 * 16, sizeof rt11_fog_frame.light);
        memcpy(rt11_fog_frame.view, camera + 4 * 16, sizeof rt11_fog_frame.view);
        for (unsigned row = 0; row < 3; ++row)
            memcpy(&rt11_fog_frame.eye[row], camera + (7 + row) * 16 + 12, sizeof rt11_fog_frame.eye[row]);
        return;
    }
    if (fs == 0xdb085a07307146a2ull && shader_hash(state->vs) == 0x1044ec33b5ebc4fbull) {
        if (rt11_fog_frame.grids++ || rt11_fog_frame.lights != 1 ||
            !rt10_image_target(&ex->color[0], VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 200, 200))
            return;
        const uint8_t *uniform = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 3, 6 * 16, 0);
        if (!uniform) return;
        float domain[3], xz[2], color[3];
        memcpy(domain, uniform + 16, sizeof domain);
        memcpy(xz, uniform + 4 * 16, sizeof xz);
        memcpy(color, uniform + 5 * 16, sizeof color);
        if (!(isfinite(rt11_fog_frame.light[1]) && domain[2] > 0 && isfinite(domain[2]) &&
              fabsf(rt11_fog_frame.light[0] - (domain[0] + xz[0])) < .015f &&
              fabsf(rt11_fog_frame.light[2] - (domain[1] + xz[1])) < .015f &&
              rt11_fog_frame.color[0] > 0 && color[0] > 0))
            return;
        for (unsigned i = 1; i < 3; ++i) {
            float from_grid = color[i] * rt11_fog_frame.color[0];
            float from_volume = rt11_fog_frame.color[i] * color[0];
            if (!(from_grid > 0 && isfinite(from_grid) && isfinite(from_volume) &&
                  fabsf(from_grid - from_volume) <= from_grid * .002f))
                return;
        }
        memcpy(rt11_fog_frame.domain, domain, sizeof domain);
        rt11_fog_frame.inverse_extent = 1.f / (200.f * domain[2]);
        rt11_fog_frame.grid = ex->color[0].image;
        rt11_fog_frame.companion_written = state->fs == rt11_fog_variants[0];
        return;
    }
}

static int rt11_fog_matches(VkExec *ex) {
    const uint8_t *uniform = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 15, 53 * 16, 0);
    const uint8_t *camera = vk_exec_bound_uniform(ex, GFX_STAGE_FS, 8, 30 * 16, 1);
    float domain[3], view[12], eye[3];
    if (!uniform || !camera || rt11_fog_frame.grids != 1 || rt11_fog_frame.lights != 1 || !rt11_fog_frame.grid ||
        !rt10_image_target(&ex->color[0], VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 400, 224))
        return 0;
    memcpy(view, camera, sizeof view);
    memcpy(eye, camera + 29 * 16, sizeof eye);
    if (!vk_rt11_fog_camera_matches(view, rt11_fog_frame.view)) return 0;
    for (unsigned i = 0; i < 3; ++i)
        if (!(fabsf(eye[i] - rt11_fog_frame.eye[i]) <= .003f)) return 0;
    memcpy(domain, uniform + 52 * 16, sizeof domain);
    if (!(domain[0] == rt11_fog_frame.domain[0] && domain[1] == rt11_fog_frame.domain[1] &&
          fabsf(domain[2] - rt11_fog_frame.inverse_extent) < 1e-8f))
        return 0;
    vk_texture_lock();
    samp_par sampler;
    const VkTexImage *grid = rt05_bound_texture(ex, GFX_STAGE_FS, 20, 4, &sampler);
    const VkTexImage *depth = rt05_bound_texture(ex, GFX_STAGE_FS, 4, 1, NULL);
    const VkTexImage *medium = rt05_bound_texture(ex, GFX_STAGE_FS, 11, 2, NULL);
    int match = grid && grid->image == rt11_fog_frame.grid && rt03_clamped_sampler(&sampler) &&
                sampler.minf == NVN_MIN_FILTER_LINEAR && sampler.magf == NVN_MAG_FILTER_LINEAR &&
                depth && depth->format == VK_FORMAT_R32_SFLOAT && depth->width == 400 && depth->height == 224 &&
                medium && medium->format == VK_FORMAT_R16G16_SFLOAT && medium->width == 256 && medium->height == 256;
    vk_texture_unlock();
    return match;
}

int vk_rt11_fog_bound(VkExec *ex) {
    rt11_fog_frame.consumer_bound = rt11_fog_frame.scene_published &&
                                    rt11_fog_frame.fence == ex->fence && rt11_fog_matches(ex);
    return rt11_fog_frame.consumer_bound;
}

const GfxShader *vk_rt11_fog_shader(VkExec *ex, const VkPipeState *state, VkViewport viewport) {
    if (!rt11_fog_effect || (!vk_rt03_warm && !vk_dump_geometry_active()) ||
        !vk_rt11_fog_binding().buffer || state->raster_discard)
        return NULL;
    uint64_t fs = shader_hash(state->fs);
    if (fs == 0xdb085a07307146a2ull && shader_hash(state->vs) == 0x1044ec33b5ebc4fbull) {
        unsigned mask = vk_pipeline_target_wmask(state, 0);
        const blend_st *blend = &state->blend[0];
        // The companion shader isolates the emitter portion that survives this native alpha blend.
        int alpha_over = (state->color.blend_en & 1) && blend->src_rgb == NVN_BLEND_FUNC_SRC_ALPHA &&
                         blend->dst_rgb == NVN_BLEND_FUNC_ONE_MINUS_SRC_ALPHA && blend->eq_rgb == NVN_BLEND_EQUATION_ADD &&
                         state->color.logic_op == NVN_LOGIC_OP_COPY;
        if (ex->pass_ncolor == 1 && !ex->depth.image && ex->pass_w == 200 && ex->pass_h == 200 &&
            rt10_full_frame(ex, state, viewport) && alpha_over &&
            (mask & 7) == 7 && (vk_rt03_warm || (rt11_fog_frame.fence == ex->fence &&
            rt11_fog_frame.lights == 1 && rt11_fog_frame.grid_cleared && !rt11_fog_frame.grids)) &&
            rt10_image_target(&ex->color[0], VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 200, 200))
            return rt11_fog_variant(0, state->fs);
    }
    if (!rt11_fog_raster && fs == 0x26197f3599c778d6ull && shader_hash(state->vs) == 0x9c1ff502c9654844ull &&
        (vk_rt03_warm || (rt11_fog_frame.scene_published && rt11_fog_frame.fence == ex->fence)) &&
        rt10_image_target(&ex->color[0], VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 400, 224))
        return rt11_fog_variant(1, state->fs);
    return NULL;
}

static void rt11_native_pass_draw(VkExec *ex, const VkPipeState *state) {
    if (!state->fs || state->raster_discard || rt11_timed_native_pass != VK_RT11_PASS_COUNT) return;
    unsigned pass;
    if ((rt11_fog_effect || rt11_fog_timing_control) && ex->pass_w == 200 && ex->pass_h == 200 &&
        (state->fs == rt11_fog_variants[0] || shader_hash(state->fs) == 0xdb085a07307146a2ull))
        pass = VK_RT11_PASS_GRID;
    else if ((rt11_fog_effect || rt11_fog_timing_control) && ex->pass_w == 400 && ex->pass_h == 224 &&
             (state->fs == rt11_fog_variants[1] || shader_hash(state->fs) == 0x26197f3599c778d6ull))
        pass = VK_RT11_PASS_FOG;
    else if (vk_rt10_water && ex->pass_w == 800 && ex->pass_h == 448 &&
             rt11_sunlight_hash(state->fs) == 0xbfc6ac5af20e4579ull)
        pass = VK_RT11_PASS_SUNLIGHT;
    else if (vk_rt10_water && ex->color[0].image == rt03_frame.scene &&
             shader_hash(state->vs) == 0xd9912cbe6b3033b7ull && rt08_native_material(ex) == 35)
        pass = VK_RT11_PASS_WATER;
    else return;
    rt11_timed_native_pass = pass;
    vk_rt11_native_times_mark(ex, pass, 0);
}

void vk_dump_draw(VkExec *ex, const VkPipeState *s, VkPipeline p, const VkPipeInfo *info, VkViewport viewport,
                  const p_draw_idx *verified_packet, int measured_replacement) {
    plat_rmutex_lock(&rec_lock);
    if (!active()) goto out;
    pass_draws++;
    if (vk_rt03_timing && rt11_timing_until_us) rt11_native_pass_draw(ex, s);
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
        if (vk_rt10_water) {
            unsigned targets = 0;
            if (s->fs && !s->raster_discard) {
                GfxShaderIo outputs[32];
                targets = gfx_shader_outputs(s->fs, outputs);
            }
            int water_draw = rt10_water_draw(ex, s, targets);
            for (unsigned i = 0; i < ex->pass_ncolor; i++) {
                VkImage image = ex->color[i].image;
                if (!image || !(targets & (1u << i)) || !vk_pipeline_target_wmask(s, (int)i)) continue;
                if (!water_draw) rt10_water_image_write(image);
                rt10_glass_image_write(image, NULL);
            }
            if (!s->raster_discard && s->ds.dt && s->ds.dw) {
                if (!water_draw) rt10_water_image_write(ex->depth.image);
                rt10_glass_image_write(ex->depth.image, NULL);
            }
            rt10_glass_depth_draw(ex, s, viewport, verified_packet);
            rt10_glass_source_draw(ex, s, viewport, verified_packet);
            rt10_glass_material_draw(ex, s, viewport);
        }
        rt03_lighting_draw(ex, s, viewport, verified_packet);
        if (vk_rt10_water) rt10_opaque_color_draw(ex, s, viewport, verified_packet);
        if (vk_rt10_water && !vk_rt03_timing) {
            uint64_t vs = shader_hash(s->vs);
            if (vs == 0xd9912cbe6b3033b7ull || vs == 0x5c304d92ccd2171bull) {
                rt_log("rt10: %s, packet %d x %d, class depth %d, guides %d, viewport %g %g %g %g, fullscreen %d, blend %d %d/%d eq %d, depth %d/%d/%d minus W %d, mask %#x, bound %d",
                       vs == 0xd9912cbe6b3033b7ull ? "water composite" : "class producer",
                       verified_packet ? verified_packet->count : 0, verified_packet ? verified_packet->instances : 0,
                       ex->depth.image == rt03_frame.material_ready,
                       !rt08_light.invalid && rt08_light.fence == ex->fence,
                       (double)viewport.x, (double)viewport.y, (double)viewport.width, (double)viewport.height,
                       rt10_full_frame(ex, s, viewport), (int)(s->color.blend_en & 1),
                       s->blend[0].src_rgb, s->blend[0].dst_rgb, s->blend[0].eq_rgb,
                       s->ds.dt, s->ds.dw, s->ds.df, s->depth_minus_w, vk_pipeline_target_wmask(s, 0), rt08_light.sampled);
            }
        }
        if (vk_rt07_local) rt07_depth_draw(ex, s, viewport, verified_packet);
        if (vk_rt08_trace) rt08_lighting_draw(ex, s, viewport, verified_packet);
        if (vk_rt08_screen) {
            for (unsigned i = 0; i < ex->pass_ncolor; i++)
                if (vk_pipeline_target_wmask(s, (int)i)) rt08_image_write(ex->color[i].image);
            if (s->ds.dt && s->ds.dw) rt08_image_write(ex->depth.image);
        }
    }
    if (rt11_fog_frame.grid && s->fs && !s->raster_discard) {
        GfxShaderIo outputs[32];
        unsigned writes = gfx_shader_outputs(s->fs, outputs);
        for (unsigned i = 0; i < ex->pass_ncolor; ++i)
            if ((writes & (1u << i)) && vk_pipeline_target_wmask(s, (int)i) &&
                !ex->color[i].level && !ex->color[i].base_layer)
                rt11_fog_grid_write(ex, ex->color[i].image);
    }
    if (rt11_fog_samples && (ex->pass_w == 800 || ex->pass_w == 200 || ex->pass_w == 400)) {
        if (vk_rt11_fog_visual && ex->fence == rt11_fog_frame.fence) {
            uint64_t fs = shader_hash(s->fs);
            if (s->fs && ex->pass_w == 400 && ex->pass_h == 224 &&
                (s->fs == rt11_fog_variants[1] || fs == 0x26197f3599c778d6ull))
                rt11_fog_frame.visual_fog = ex->color[0].image;
            if (ex->pass_w == 800 && ex->pass_h == 448 && fs == 0x94061e5d85607528ull)
                rt11_fog_frame.visual_half = ex->color[0].image;
        }
        if (s->fs && s->fs == rt11_fog_variants[1]) {
            if (rt11_fog_frame.consumer_bound) {
                rt11_fog_frame.fog_output = ex->color[0].image;
                if (!vk_rt03_timing) rt_log("rt11: fog fragment bound current scene and companion light grid");
            } else if (!vk_rt03_timing) rt_log("rt11: native fog bindings unavailable for visibility");
        } else {
            rt11_fog_inputs(ex, s);
            if (!vk_rt03_timing && shader_hash(s->fs) == 0x26197f3599c778d6ull && rt11_fog_matches(ex))
                rt_log("rt11: native fog emitter at %a %a %a, grid cell %.4g m", (double)rt11_fog_frame.light[0],
                       (double)rt11_fog_frame.light[1], (double)rt11_fog_frame.light[2], (double)rt11_fog_frame.domain[2]);
        }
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
    uint64_t vs = shader_hash(s->vs), fs = shader_hash(s->fs);
    sp(&b, "vs %016llx fs %016llx prog %llu prim %d\n", (unsigned long long)vs,
       (unsigned long long)fs, (unsigned long long)(ex->prog ? ex->prog->serial : 0), s->prim);
    describe_bindings(&b, ex, info);
    rt07_dump_light(&b, ex, s, vs, fs, verified_packet, viewport);
    ents[nents++] = (Ent){p, th, 1, b.s};
out:
    plat_rmutex_unlock(&rec_lock);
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

static void rt07_copy_resolved_depth(VkExec *ex) {
    if (!rt07_points.copy_pending) return;
    rt07_points.copy_pending = 0;
    if (ex->fence != rt03_frame.fence || pass_draws - rt07_points.no_color_depth_draws != 1 || !rt07_points.resolved_depth ||
        rt07_points.resolved_depth != ex->depth.image || !ex->depth.img ||
        ex->depth.img->image != ex->depth.image || !(ex->depth.img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
        return;
    VkDescriptorBufferInfo storage = vk_rt07_scene_binding();
    if (!storage.buffer || storage.range < VK_RT07_STORAGE_BYTES) return;
    if (ex->nfbl) vk_exec_barrier(ex);

    // The resolve may skip tiles. Compare against what it actually left in D32, with no guest readback.
    VkMemoryBarrier2 barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT};
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(ex->cb, &dep);
    const VkBufferImageCopy copy = {.bufferOffset = storage.offset + VK_RT07_DEPTH_OFFSET,
        .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
        .imageExtent = {VK_RT07_DEPTH_W, VK_RT07_DEPTH_H, 1}};
    vkCmdCopyImageToBuffer(ex->cb, ex->depth.image, VK_IMAGE_LAYOUT_GENERAL, storage.buffer, 1, &copy);
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier2(ex->cb, &dep);
    ex->recorded += 3;
    rt07_points.resolved_address = ex->depth.img->addr;
    rt07_points.depth_copied = 1;
}

static void rt11_fog_visual_target(VkExec *ex, const VkExecTarget *target, const char *layer) {
    if (!target->img || !(target->img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || target->samples != 1 ||
        target->level || target->base_layer || target->layers != 1)
        return;
    char name[96];
    snprintf(name, sizeof name, "rt11-fog-sweep-%02u-%s", rt04_step, layer);
    const char *failure = copy_out(ex, target->image, target->format, target->aspect, 0, 0,
                                  target->width, target->height, 1, name);
    if (failure) rt_log("rt11: %s capture failed: %s", name, failure);
}

static void rt11_fog_pass_end(VkExec *ex) {
    if (rt11_fog_effect && rt11_fog_frame.fence == ex->fence && rt11_fog_frame.lights == 1 &&
        !rt11_fog_frame.grids && !rt11_fog_frame.grid_cleared)
        rt11_fog_frame.grid_cleared = vk_rt11_fog_clear_grid(ex);
    if (vk_rt11_fog_visual && ex->fence == rt11_fog_frame.fence) {
        if (rt11_fog_frame.visual_fog && rt11_fog_frame.visual_fog == ex->color[0].image) {
            if (vk_rt11_fog_visual == 1) {
                rt11_fog_visual_target(ex, &ex->color[0], "quarter");
                if (ex->depth.image) rt11_fog_visual_target(ex, &ex->depth, "depth");
            }
            rt11_fog_frame.visual_fog = VK_NULL_HANDLE;
            rt_log("rt11: visual slot %u at world %lld us", rt04_step, (long long)frame_step_world_us());
        }
        if (rt11_fog_frame.visual_half && rt11_fog_frame.visual_half == ex->color[0].image) {
            if (vk_rt11_fog_visual == 1) rt11_fog_visual_target(ex, &ex->color[0], "half");
            rt11_fog_frame.visual_half = VK_NULL_HANDLE;
        }
    }
    if (vk_rt11_fog_geometry && vk_dump_geometry_active() && !rt11_fog_frame.scene_attempted &&
        rt11_fog_frame.fence == ex->fence && rt11_fog_frame.grids == 1 &&
        rt11_fog_frame.grid && ex->color[0].image == rt11_fog_frame.grid) {
        rt11_fog_frame.scene_attempted = 1;
        vk_rt11_fog_record_scene(ex, rt11_fog_frame.view, rt11_fog_frame.eye);
        if (rt11_fog_frame.companion_written)
            rt11_fog_frame.scene_published = vk_rt11_fog_publish(ex, rt11_fog_frame.light, rt11_fog_frame.eye);
    }
    if (vk_rt11_fog_geometry && rt11_fog_frame.fence == ex->fence && rt11_fog_frame.fog_output &&
        rt11_fog_frame.fog_output == ex->color[0].image) {
        vk_rt11_fog_finish(ex);
        rt11_fog_frame.fog_output = VK_NULL_HANDLE;
    }
}

void vk_dump_pass_end(VkExec *ex) {
    plat_rmutex_lock(&rec_lock);
    if (!active()) goto out;
    if (rt11_solar_depth_pending && (pass_draws != 1 || rt11_solar_pass_written ||
        !rt11_solar_depth || !vk_rt11_solar_clear_coverage(ex, rt11_solar_capture - 1)))
        rt11_solar_depth = VK_NULL_HANDLE;
    rt11_solar_depth_pending = 0;
    if (vk_rt09_diffuse) vk_rt09_composite_end(ex);
    int n = seq++;
    if (vk_rt03_timing) {
        if (rt11_timing_until_us) {
            if (rt11_timed_native_pass != VK_RT11_PASS_COUNT) {
                vk_rt11_native_times_mark(ex, rt11_timed_native_pass, 1);
                rt11_timed_native_pass = VK_RT11_PASS_COUNT;
            }
            vk_rt11_native_times_begin_frame(ex);
        }
        if (vk_dump_geometry_active()) {
            if (vk_rt10_water) {
                rt10_glass_pass_end(ex);
                rt10_glass_source_end(ex);
            }
            vk_scene_capture_pass_end(ex, (unsigned)n);
            if (vk_rt11_fog_geometry) rt11_fog_pass_end(ex);
            rt03_lighting_end(ex, n);
            if (vk_rt07_local) rt07_copy_resolved_depth(ex);
        }
        pass_draws = rt07_points.no_color_depth_draws = 0;
        goto out;
    }
    if (vk_rt10_water && vk_dump_geometry_active()) rt10_glass_source_end(ex);
    uint64_t sig = targets_sig(ex);
    int geometry = vk_dump_geometry_active() && vk_scene_capture_pass_end(ex, (unsigned)n);
    if (vk_rt11_fog_geometry) rt11_fog_pass_end(ex);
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
    if (rt03_capture && vk_dump_geometry_active()) {
        if (vk_rt10_water) rt10_glass_pass_end(ex);
        rt03_lighting_end(ex, n);
    }
    for (int i = 0; i < nents; i++) {
        fprintf(passes_f, "  pipe %d (draws %d): %s", i, ents[i].draws, ents[i].text);
        free(ents[i].text);
    }
    if (ents_over) fprintf(passes_f, "  ... %d more draws with other pipeline/texture sets\n", ents_over);
    if (!pass_skip) flush_luts(ex, n);
    else nluts = 0;
    buf_snap(ex, n);
    fflush(passes_f);
    nents = ents_over = pass_draws = rt07_points.no_color_depth_draws = 0;
out:
    rt11_solar_pass_written = rt11_solar_light_draws = 0;
    plat_rmutex_unlock(&rec_lock);
}

void vk_dump_dispatch(VkExec *ex, const GfxShader *cs, VkPipeline p, const VkPipeInfo *info, const p_dispatch *d) {
    if (vk_rt03_timing) {
        if (vk_rt05_shadows) rt03_frame.class_token = 0, rt03_frame.classes = NULL;
        return;
    }
    (void)p;
    plat_rmutex_lock(&rec_lock);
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
    plat_rmutex_unlock(&rec_lock);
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
    plat_rmutex_lock(&rec_lock);
    if (!active()) goto out;
    char a[96], b[96], ra[64], rb[64];
    switch (op) {
    case OP_COPY_B2B: {
        const p_copy_b2b *p = payload;
        fprintf(passes_f, "copy after pass %d: buffer %#llx -> buffer %#llx, %llu bytes\n", seq - 1,
                (unsigned long long)p->src, (unsigned long long)p->dst, (unsigned long long)p->size);
        if (bd_size == 304 && p->src == bd_addr && p->size == bd_size && !bd_stride)
            bd_copy_dest = p->dst;
        break;
    }
    case OP_UPDATE_UB: {
        const p_update_ub *p = payload;
        fprintf(passes_f, "update after pass %d: buffer %#llx, %llu bytes\n", seq - 1,
                (unsigned long long)p->dst, (unsigned long long)p->size);
        break;
    }
    case OP_CLEAR_BUF: {
        const p_clear_buf *p = payload;
        fprintf(passes_f, "clear after pass %d: buffer %#llx, %llu bytes\n", seq - 1,
                (unsigned long long)p->addr, (unsigned long long)p->size);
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
    plat_rmutex_unlock(&rec_lock);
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
    const char *local = cfg_get("TOTK_DUMP_RT07");
    int local_requested = (!burst || !*burst) && local && *local;
    if (local_requested) burst = local;
    int requested = burst && *burst;
    const char *shadow = cfg_get("TOTK_DUMP_RT03");
    const char *dynamic = cfg_get("TOTK_DUMP_RT04");
    const char *diffuse = cfg_get("TOTK_DUMP_RT09");
    const char *water = cfg_get("TOTK_DUMP_RT10");
    int timing = cfg_get("TOTK_RT03_TIMING") && cfg_bool("TOTK_RT03_TIMING");
    int diffuse_startup = diffuse && *diffuse && !requested && !(shadow && *shadow) &&
                          !(dynamic && *dynamic) && timing;
    int water_startup = water && *water && !(diffuse && *diffuse) && !requested &&
                        !(shadow && *shadow) && !(dynamic && *dynamic) && timing;
    int startup_burst = (requested && !local_requested) || diffuse_startup || water_startup;
    if (before_guest != startup_burst || (!before_guest && (rt05_burst || vk_rt07_local))) return;
    vk_rt06_ambient = ambient_requested;
    if (before_guest && ((!diffuse_startup && !water_startup && !rt05_mode()) ||
        (rt_config()->gpu && !strcmp(rt_config()->gpu, "null")) || !vk_init())) return;
    vk_rt07_local = local_requested;
    const char *d = cfg_get("TOTK_DUMP_DIR");
    rt05_burst = requested && !local_requested;
    if (rt05_burst) {
        vk_rt05_shadows = rt05_mode();
        if (!vk_rt05_shadows) return;
        const char *debug = cfg_get(vk_rt06_ambient ? "TOTK_RT06_DEBUG" : "TOTK_RT05_DEBUG");
        vk_rt05_debug = debug && !strcmp(debug, "1");
    }
    const char *fog_stage = cfg_get("TOTK_DUMP_RT11");
    const char *material = diffuse && *diffuse ? diffuse : water && *water ? water :
                           fog_stage && *fog_stage ? fog_stage : cfg_get("TOTK_DUMP_RT08");
    int material_requested = material && *material && !requested && !(dynamic && *dynamic) && !(shadow && *shadow);
    const char *geometry = requested ? burst : dynamic && *dynamic ? dynamic :
                           shadow && *shadow ? shadow : material_requested ? material : cfg_get("TOTK_DUMP_RT02");
    if (geometry && *geometry) {
        int rt04 = requested || (dynamic && *dynamic);
        vk_rt08_capture = material_requested;
        rt11_fog_effect = material_requested && fog_stage && material == fog_stage;
        const char *fog = material_requested ? cfg_get("TOTK_RT11_FOG_SAMPLES") : NULL;
        rt11_fog_samples = rt11_fog_effect || (fog && !strcmp(fog, "1"));
        const char *trace = material_requested ? cfg_get("TOTK_RT08_TRACE") : NULL;
        const char *reflections = material_requested ? cfg_get("TOTK_RT08_REFLECTIONS") : NULL;
        vk_rt09_diffuse = material_requested && diffuse && *diffuse;
        vk_rt10_water = material_requested && !vk_rt09_diffuse && water && *water;
        const char *solar_paths = vk_rt10_water ? cfg_get("TOTK_RT11_SOLAR_PATHS") : NULL;
        int caustics = vk_rt10_water && cfg_get("TOTK_RT11_CAUSTICS") && cfg_bool("TOTK_RT11_CAUSTICS");
        rt11_solar_capture = caustics || (solar_paths && !strcmp(solar_paths, "3")) ? 3 :
                             !timing && solar_paths && !strcmp(solar_paths, "2") ? 2 :
                             !timing && solar_paths && !strcmp(solar_paths, "1");
        vk_rt09_history_debug = vk_rt09_diffuse && cfg_get("TOTK_RT09_DEBUG") && cfg_bool("TOTK_RT09_DEBUG");
        vk_rt08_screen = vk_rt10_water || vk_rt09_diffuse || (reflections && !strcmp(reflections, "1"));
        vk_rt08_trace = vk_rt08_screen || (trace && !strcmp(trace, "1"));
        const char *fog_geometry = rt11_fog_samples && !vk_rt08_trace && !timing ? cfg_get("TOTK_RT11_FOG_GEOMETRY") : NULL;
        rt11_fog_effect = rt11_fog_effect && !vk_rt08_trace;
        const char *visual = rt11_fog_effect && timing ? cfg_get("TOTK_RT11_FOG_VISUAL") : NULL;
        vk_rt11_fog_visual = visual && !strcmp(visual, "2") ? 2 : visual && !strcmp(visual, "1");
        const char *fog_raster = rt11_fog_effect && timing ? cfg_get("TOTK_RT11_FOG_RASTER") : NULL;
        rt11_fog_raster = fog_raster && !strcmp(fog_raster, "1");
        rt11_fog_timing_control = rt11_fog_raster && !vk_rt11_fog_visual;
        if (rt11_fog_timing_control) rt11_fog_effect = rt11_fog_samples = vk_rt08_capture = 0;
        const char *audit = vk_rt11_fog_visual && !rt11_fog_raster ? cfg_get("TOTK_RT11_FOG_AUDIT") : NULL;
        vk_rt11_fog_audit = audit && !strcmp(audit, "1");
        vk_rt11_fog_geometry = (rt11_fog_effect && !timing) || (fog_geometry && !strcmp(fog_geometry, "1"));
        unsigned limit = rt04 && !requested ? sizeof rt04_times / sizeof *rt04_times :
                         vk_rt09_history_debug && timing ? 2 : 1;
        rt04_steps = capture_times(geometry, rt04_times, limit);
        if (!rt04_steps)
            rt_log("rt02 capture: specify 1 to 3600000 world milliseconds");
        else if (rt04_steps > 1 && !timing)
            rt_log("rt04: multiple capture times require TOTK_RT03_TIMING=1");
        else if (!vk_scene_capture_supported()) rt_log("rt02 capture: unsupported game, device or replay settings");
        else if (!vk_scene_output_path(d, dir, sizeof dir, 1))
            rt_log("rt02 capture: cannot create a fresh output directory under the executable's build directory");
        else {
            geometry_world_us = rt04_times[0];
            const char *timing_ms = timing && vk_rt11_fog_visual != 1 && (rt11_fog_effect || rt11_fog_timing_control || vk_rt10_water) ?
                                    cfg_get("TOTK_RT11_TIMING_MS") : NULL;
            if (timing_ms) {
                char *end;
                unsigned long ms = strtoul(timing_ms, &end, 10);
                if (!*end && ms && ms <= 120000)
                    rt11_timing_until_us = geometry_world_us + (int64_t)ms * 1000;
            }
            vk_rt04_capture = rt04 || vk_rt08_trace;
            vk_rt04_tracking = !vk_rt09_diffuse && rt04_steps > 1;
            if (vk_rt09_diffuse) rt09_windows = rt04_steps;
            if (requested) rt04_steps = RT05_FRAMES;
            if ((vk_rt08_screen || rt11_fog_effect) && timing) rt04_steps = RT08_TIMING_FRAMES;
            const char *visual_frames = vk_rt11_fog_visual ? cfg_get("TOTK_RT11_FOG_VISUAL_FRAMES") : NULL;
            if (visual_frames) {
                char *end;
                unsigned long frames = strtoul(visual_frames, &end, 10);
                if (!*end && frames >= RT08_TIMING_FRAMES && frames <= 96) rt04_steps = (unsigned)frames;
            }
            const char *probe = rt04 && !requested && !timing ? cfg_get("TOTK_RT04_PROBE_INDICES") : NULL;
            if (probe && *probe) {
                char *end;
                unsigned long count = strtoul(probe, &end, 10);
                vk_rt04_probe_indices = !*end && count > 0 && count <= INT_MAX ? (unsigned)count : UINT_MAX;
            }
            rt03_capture = vk_rt04_capture || (shadow && *shadow);
            const char *apply = vk_rt04_capture ? "TOTK_RT04_SHADOWS" : "TOTK_RT03_SHADOWS";
            rt03_shadows = requested || vk_rt08_trace || vk_rt04_probe_indices || (rt03_capture && cfg_get(apply) && cfg_bool(apply));
        }
    }
    if ((requested || (dynamic && *dynamic) || (shadow && *shadow)) && !rt03_capture) return;
    if (material_requested && !geometry_world_us) {
        vk_rt08_capture = vk_rt08_trace = vk_rt08_screen = vk_rt09_diffuse = vk_rt10_water = 0;
        return;
    }
    const char *e = cfg_get("TOTK_DUMP");
    dump_frame = geometry_world_us ? UINT64_MAX : e && *e ? strtoull(e, NULL, 10) : 0;
    if (!dump_frame) return;
    if ((rt11_fog_effect || rt11_fog_timing_control) && timing) {
        vk_rt03_timing = 1;
        return;
    }
    if (requested || (rt03_capture && timing)) {
        if (!rt03_shadows) return;
        if (vk_rt07_local) {
            vk_rt03_timing = 1;
            return;
        }
        uint64_t started = requested || diffuse_startup || water_startup ? plat_now_ms() : 0;
        vk_rt03_timing = 1;
        // Compile the RT09 compute pipelines before any timed frames. Defer its arenas until load.
        int ready = diffuse_startup ? vk_rt09_prepare_pipelines() :
                    vk_sun_shadow_prepare() && vk_scene_capture_allocate(1);
        if (!ready) {
            rt_log(diffuse_startup ? "rt09: diffuse pipelines unavailable, using native lighting" :
                                     "rt03: timing run could not reserve the shadow resources");
            vk_sun_shadow_release();
            dump_frame = 0;
            geometry_world_us = 0;
            vk_rt03_timing = 0;
            return;
        }
        if (requested) rt_log("rt05: shadow resources ready before guest startup in %llu ms",
                              (unsigned long long)(plat_now_ms() - started));
        if (diffuse_startup) rt_log("rt09: diffuse pipelines ready before guest startup in %llu ms",
                                  (unsigned long long)(plat_now_ms() - started));
        if (water_startup) {
            if (rt11_solar_capture == 3) {
                uint64_t solar_started = plat_now_ms();
                if (vk_rt11_solar_prepare(2))
                    rt_log("rt11: shore resources ready before guest startup in %llu ms",
                           (unsigned long long)(plat_now_ms() - solar_started));
                else rt11_solar_capture = 0;
            }
            if (vk_rt10_prepare_glass())
                rt_log("rt10: glass pipeline and timing buffers ready before guest startup in %llu ms",
                       (unsigned long long)(plat_now_ms() - started));
            else rt_log("rt10: glass compute unavailable, preserving native glass");
        }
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
    if (geometry_world_us)
        rt_log("%s capture: requested at %lld world ms in %s", vk_rt10_water ? "rt10" : vk_rt08_capture ? "rt08" : "rt02",
               (long long)(geometry_world_us / 1000), dir);
    else rt_log("vk_dump: frame %llu goes to %s", (unsigned long long)dump_frame, dir);
}

static void rt03_timing_complete(void *arg) {
    (void)arg;
    vk_scene_capture_finish(NULL);
}

void vk_dump_present(uint64_t frame) {
    if (geometry_world_us && dump_frame == UINT64_MAX) {
        int64_t world_us = frame_step_world_us();
        int64_t remaining = geometry_world_us - world_us;
        int rt09_first_warm = 0;
        if (vk_rt03_timing && rt11_timing_until_us && world_us > 0 && remaining <= 2000000)
            vk_rt11_native_times_prepare();
        // Enable the fog capture resources in the scene warmup, after the common native start.
        if (rt11_fog_effect && vk_rt03_timing && !vk_rt11_fog_binding().buffer &&
            world_us > 0 && remaining <= 2000000) {
            vk_rt11_fog_geometry = 1;
            if (!vk_scene_capture_supported() || !vk_sun_shadow_prepare() ||
                !vk_rt11_fog_binding().buffer || !vk_scene_capture_allocate(1)) {
                rt_log("rt11: fog resources unavailable, retaining native fog");
                vk_scene_capture_finish(NULL);
                dump_frame = geometry_world_us = 0;
                vk_rt03_timing = vk_rt11_fog_geometry = 0;
                return;
            }
            rt_log("rt11: fog resources ready at world %lld us", (long long)world_us);
        }
        if (vk_rt07_local && !rt07_resources_ready && world_us > 0 && remaining <= 2000000) {
            uint64_t started = plat_now_ms();
            if (!vk_scene_capture_supported() || !vk_sun_shadow_prepare() || !vk_scene_capture_allocate(1)) {
                rt_log("rt07: shadow resources unavailable, using raster local lighting");
                vk_sun_shadow_release();
                dump_frame = geometry_world_us = 0;
                vk_rt03_timing = vk_rt07_local = 0;
                return;
            }
            rt07_resources_ready = 1;
            rt_log("rt07: shadow resources ready at world %lld us in %llu ms", (long long)world_us,
                   (unsigned long long)(plat_now_ms() - started));
        }
        if (vk_rt09_diffuse && vk_rt03_timing && !rt09_resources_ready && world_us > 0 && remaining <= 2000000) {
            uint64_t started = plat_now_ms();
            if (!vk_sun_shadow_prepare() || !vk_scene_capture_allocate(1)) {
                rt_log("rt09: diffuse resources unavailable, using native lighting");
                vk_sun_shadow_release();
                dump_frame = geometry_world_us = 0;
                vk_rt03_timing = 0;
                return;
            }
            rt09_resources_ready = rt09_first_warm = 1;
            rt_log("rt09: diffuse resources ready at world %lld us in %llu ms", (long long)world_us,
                   (unsigned long long)(plat_now_ms() - started));
        }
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
        // Warm capture variants near the requested scene, after unrelated load-time pipeline work.
        vk_rt03_warm = vk_rt03_timing && !rt11_fog_timing_control && world_us > 0 && remaining > 50000 &&
                       (rt09_first_warm || !(frame & 31)) &&
                       (!(rt05_burst || vk_rt07_local || vk_rt09_diffuse || vk_rt10_water || rt11_fog_effect) ||
                        (remaining <= 2000000 &&
                         (vk_rt07_local || vk_rt09_diffuse || vk_rt10_water || rt11_fog_effect || rt05_mode()) &&
                         vk_scene_capture_supported()));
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
    plat_rmutex_lock(&rec_lock);
    finished = 1;
    plat_rmutex_unlock(&rec_lock);
    if (vk_rt03_timing) {
        vk_rt03_ready = vk_dump_armed = 0;
        if (vk_rt09_history_debug && vk_sync_fence_wait(vk_sync_issued(), UINT64_MAX))
            vk_rt09_save_history(dir, rt04_step + RT08_TIMING_FRAMES * rt09_window, frame);
        if (vk_rt07_local) rt07_present_points();
        int next_frame = 0;
        if (rt05_burst || vk_rt07_local || vk_rt08_screen || rt11_fog_effect || rt11_fog_timing_control) {
            ++rt04_step;
            next_frame = rt11_timing_until_us ? frame_step_world_us() < rt11_timing_until_us :
                         rt04_step < rt04_steps;
        }
        if (next_frame || rt09_window + 1 < rt09_windows) {
            // RT04 owns one host-written caster arena. Its last reader must retire before the next scene records.
            if (vk_sync_fence_wait(vk_sync_issued(), UINT64_MAX)) {
                if (vk_rt11_fog_visual) vk_rt11_fog_save(dir, rt04_step - 1);
                if (vk_rt11_fog_audit && rt04_step == 1) vk_scene_capture_write(dir);
                vk_scene_capture_reset();
                geometry_started = finished = seq = 0;
                dump_frame = frame + 1;
                rt03_frame = (typeof(rt03_frame)){0};
                rt03_light = (typeof(rt03_light)){0};
                if (vk_rt08_screen) rt08_light = (typeof(rt08_light)){0};
                if (next_frame) vk_dump_armed = 1;
                else {
                    geometry_world_us = rt04_times[++rt09_window];
                    rt04_step = 0;
                    dump_frame = UINT64_MAX;
                    rt_log("rt09: history suspended until world %lld us", (long long)geometry_world_us);
                }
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
        if (vk_rt11_fog_visual && vk_sync_fence_wait(vk_sync_issued(), UINT64_MAX))
            vk_rt11_fog_save(dir, rt04_step - 1);
        vk_rt03_timing = 0;
        // The selected present follows every replay submission that can read these resources.
        vk_completion_add(vk_sync_issued(), rt03_timing_complete, NULL);
        return;
    }
    int64_t capture_world = frame_step_world_us();
    // A declined capture has no copies unless earlier frames were requested with TOTK_DUMP_LOG.
    if (geometry_started >= 0 || log_from) vk_sync_finish();
    vk_rt03_ready = 0;
    if (geometry_started == 1) {
        if (rt03_capture) vk_sun_shadow_save_mode(dir);
        if (vk_rt08_trace) vk_rt08_save_hits(dir);
        if (vk_rt10_water) vk_rt10_glass_save(dir);
        if (rt11_solar_capture) vk_rt11_solar_save(dir);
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
    if (vk_rt08_capture && geometry_world_us)
        rt_log("vk_dump: captured frame %llu at world %lld us", (unsigned long long)frame, (long long)capture_world);
    rt_log("vk_dump: frame %llu: %d passes and dispatches, about %llu MB of PNGs in %s", (unsigned long long)frame, seq,
           (unsigned long long)(png_bytes >> 20), dir);
}
