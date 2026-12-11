// What the bind ops changed in a context's bound slots since its last prepared draw (VkExec.dirt, TOTK_BIND_INC in
// vk_exec_draw.c): a bit per slot, per NVN stage, set only when the bytes an op writes differ from those it replaces.
typedef struct {
    uint32_t prog;                       // the program pointer or its stage mask
    uint32_t ubo[6];                     // uniform slots 0..17 (OP_BIND_UBO index)
    uint32_t ssbo[6];                    // storage slots 0..15
    uint64_t tex[6][2];                  // texture handles 0..127
    uint32_t img[6];                     // image handles 0..31
    uint32_t vbuf;                       // vertex buffer ranges 0..15
} VkExecDirty;

// The op-stream replay of the Vulkan back end. vk_exec.c walks the command
// handles of a submission, keeps render targets, passes, clears and fixed-function state; draws, binds and dispatches
// (vk_exec_draw.c) and copies, counters, events and conditional rendering (vk_exec_xfer.c) plug in through the two
// hooks at the bottom.
// Runs on the submitting thread under vk_sync_submit's lock; a chunked replay (TOTK_REPLAY_WORKERS, vk_exec.c) records
// on several threads, each with a VkExec of its own, and shares only the locked tables named where they are declared.
// The op loop follows MacNativeGames nvn_mtl.m (MIT, Copyright (c) 2026 jhaizhou) and the pass handling LAS Recomp
// (MIT, Copyright (c) 2026 Peiikai); vk_exec.c names the sources.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "nvn_api.h"
#include "vk.h"

// Dynamic state the next draw must record (VkExec.dirty). vk_exec_record sets them all at the start of each command
// buffer; the state ops set theirs; vk_exec_draw.c clears what it recorded.
enum {
    VK_EXEC_DIRTY_VIEWPORT = 1 << 0,     // viewports or depth range
    VK_EXEC_DIRTY_SCISSOR = 1 << 1,
    VK_EXEC_DIRTY_DEPTH_BIAS = 1 << 2,   // polygon offset
    VK_EXEC_DIRTY_BLEND_CONST = 1 << 3,
    VK_EXEC_DIRTY_STENCIL = 1 << 4,      // compare and write masks, references
    VK_EXEC_DIRTY_ALL = (1 << 5) - 1,
};

// One render target of OP_SET_RT, resolved to its vk_texture.c image for the current command buffer.
typedef struct {
    const tex_t *tex;                    // texture pin of ex->rt (nvn_pins_sweep keeps it); NULL: no target in this slot
    VkImage image;                       // VK_NULL_HANDLE: no target or not renderable (logged once)
    VkFormat format;                     // view format: the view's when it reinterprets a same-size format
    VkImageViewType view_type;           // 2D, or 2D_ARRAY for more than one layer
    VkImageAspectFlags aspect;
    uint32_t level, base_layer, layers;  // subresource of the view; of a 3D image: depth planes
    uint8_t is3d;                        // a 3D image (colour only), viewed through 2D views of its slices
    uint8_t blocks;                      // a BC image viewed as one texel per block (VkTexImage.block_views)
    uint32_t width, height, samples;     // extent of that level; with blocks, in blocks
    int32_t nvn_format;                  // NVNformat of the view (VkPipeState.color_fmt / depth_fmt)
    const VkTexImage *img;               // the image (fb_usage, fb_learned)
    uint8_t scale;                       // VkTexImage.scale
} VkExecTarget;

// TOTK_TRACE=gfx: replay counters of the current frame, logged and reset at each present (vk_exec_frame_log).
typedef struct {
    uint64_t passes, draws_seen, draws, clears, copies, dispatches, submits;
    uint64_t barrier_bit[8];                  // the game's Barrier calls that carry NVN barrier bit 0..7 (TOTK_TRACE=gfx)
    uint64_t barrier_merged;                  // the game's Barrier calls the open pass went on through (barrier_merge)
    uint64_t barrier_undone;                  // passes a draw then ended for a read the merge cannot order (merge_guard)
    uint64_t undone_color, undone_depth;      // of those, for sampling a colour target / the depth target the draw does
                                              // not write itself (vk_exec_draw.c merge_unwritten_reads)
    uint64_t pass_end_rt, pass_end_barrier;   // passes ended by other render targets, by the game's own Barrier (TOTK_TRACE=gfx)
    uint64_t fb_draws, fb_barriers, fb_restarts, fb_layouts;   // feedback loops: draws sampling a written target of
                                                               // their pass, in-pass barriers, pass restarts, layout
                                                               // transitions
} VkExecFrame;

// A record the scan of a chunked replay planned before an op: a contact shadow march (vk_contact.c: vk_contact_plan
// decides it in replay order, vk_contact_exec records it), or DLSS's copy of the lit scene or its evaluation
// (vk_dlaa.c: vk_dlaa_plan, vk_dlaa_exec), or frame generation's copy of the picture before the HUD (vk_dlaa.c:
// vk_dlaa_hud_plan, vk_dlaa_exec). The chunk that holds the op records it.
enum { VK_JOB_CONTACT, VK_JOB_DLSS_MASK, VK_JOB_DLSS, VK_JOB_FG_HUD };
typedef struct VkExecJob {
    const void *op;                      // vk_exec.c: the op it precedes in a scanned submission
    int kind;                            // VK_JOB_*
    int chunk;                           // vk_exec.c: the chunk that holds the op
    VkExecTarget scene, depth;           // contact: the scene colour and the linear depth; DLSS: the light target to copy
                                         // (mask) or the scaling pass's target (evaluation; no tex: in place);
                                         // frame generation: the picture to copy
    VkExecTarget sun;                    // contact: the half-resolution lighting target whose alpha is sun visibility
                                         // (no img: none in this frame)
    float pc[16];                        // the march's push constants
} VkExecJob;

// An OP_UPDATE_UB of the submission: [lo, hi) of guest memory takes data (vk_exec_draw.c ubo_ptr reads them).
typedef struct { uint64_t lo, hi; const uint8_t *data; } VkExecUpd;

enum { VK_EXEC_CALL_DEPTH = 8 };

struct VkExecDraw;   // vk_exec_draw.c: the memos and command buffer state of one recording context

// The replay state and one recording context. NVN state is queue state and carries over from one submission to the
// next, as in MacNativeGames' and LAS Recomp's replays. The "per command buffer" fields are reset by vk_exec_record.
// The fields from rt up to views are that queue state (VK_EXEC_STATE_BEGIN/END); the rest belongs to the context that
// records with it.
typedef struct VkExec {
    // ---- per command buffer
    VkCommandBuffer cb;                  // being recorded
    uint64_t fence;                      // timeline value the submission signals (vk_completion_add)
    int recorded;                        // Vulkan commands recorded so far; every handler adds the ones it records
    int in_pass;                         // inside vkCmdBeginRendering
    uint32_t dirty;                      // VK_EXEC_DIRTY_*
    // Pass marks (vk.h vk_pass_mark_begin): the open pass's record (NULL: none or marks off), vk_exec_frame.draws when
    // it began, and the passes and dispatches this submission marked so far.
    VkPassMark *mark;
    uint64_t mark_draws0;
    uint32_t mark_passes, mark_dispatches;

    // ---- render targets (OP_SET_RT) and the current pass
    p_set_rt rt;                         // last OP_SET_RT payload (a change ends the open pass); rt.n 0, no depth: none
    int rt_resolved;                   // color[] and depth hold this command buffer's images for rt
    VkExecTarget color[8], depth;        // resolved targets
    uint32_t pass_w, pass_h, pass_layers;            // render area and layer count of the open (or next) pass
    uint32_t pass_scale;                             // its targets' VkTexImage.scale: game viewports and scissors
                                                     // are multiplied by it
    int pass_noatt;                                   // the pass has no attachment: its size follows the draws (vk_exec_noatt_dims)
    VkFormat pass_color[8], pass_depth, pass_stencil; // attachment formats of the pass (VkPipelineRenderingCreateInfo);
                                                      // VK_FORMAT_UNDEFINED: none
    uint32_t pass_ncolor, pass_samples;               // colorAttachmentCount and rasterization samples of the pass

    // ---- fixed-function state (vk_exec.c keeps it; vk_exec_draw.c records it before draws)
    float vp[16][6];                     // OP_VIEWPORTS: x, y, w, h, near, far
    int has_vp;                          // a viewport was set; else the render area
    p_scissor scissor;                   // OP_SCISSOR (scissor 0)
    int has_scissor;                     // a scissor was set; else unbounded
    float depth_range[2];                // OP_DEPTH_RANGE: overrides the viewports' near and far
    uint32_t st_vmask[2], st_wmask[2], st_ref[2];   // OP_STENCIL per face (0 front, 1 back): compare mask, write mask, ref
    float point_size;                    // OP_BIND_STATE kind 6: NVN point size for the support buffer; 0 = never set = 1
    p_poly_offset poly_offset;           // OP_POLY_OFFSET: depth bias factor, units, clamp
    int8_t volume_bias;                  // the sign of the volume bias recorded in place of poly_offset: set by prepare_draw, used by record_fixed
    p_prim_restart prim_restart;         // OP_PRIM_RESTART: applied to indexed strip and fan draws (op_draw_idx)
    float blend_color[4];                // OP_BLEND_COLOR
    int64_t copy_stride;                 // OP_COPY_STRIDE: row stride of buffer <-> texture copies (vk_exec_xfer.c)
    const dpool_t *tex_pool, *samp_pool; // OP_SET_TEX_POOL, OP_SET_SAMP_POOL
    // Pipeline inputs. vk_exec.c writes depth_clamp (OP_DEPTH_CLAMP), raster_discard (OP_RASTER_DISCARD) and, at pass
    // begin, color_fmt, depth_fmt and samples; vk_exec_draw.c owns every other field (shaders, prim, y_flip, state
    // objects, vertex input). Every write that changes it bumps pipe_gen.
    VkPipeState pipe;
    // TOTK_DRAWCUT: the shader answers pipe gives (vk_pipeline_answers), vertex attribute types valid with bit 0 of
    // ans_ok, fragment output types with bit 1. A write that changes pipe.vattr or pipe.color_fmt clears its bit.
    uint8_t ans_ok, ans_attr[16], ans_frag[8];

    // ---- vk_exec_draw.c slots (draws, binds, dispatch): left empty by vk_exec.c
    const prog_t *prog;                  // OP_BIND_PROGRAM
    int32_t prog_stages;
    uint64_t prog_serial;                // the program's serial and stages at the bind (p_bind_program)
    p_prog_stage prog_st[3];
    NVNbufferRange vbuf[16];             // OP_BIND_VBUF
    p_bind_buf ubo[6][18], ssbo[6][16];  // OP_BIND_UBO / OP_BIND_SSBO per stage and index
    uint64_t tex[6][128], samp[6][128], img[6][32];   // OP_BIND_TEX / OP_BIND_SAMP / OP_BIND_IMG handles per stage

    // ---- vk_exec_xfer.c slots (render enable, conditional rendering): left empty by vk_exec.c
    int render_disabled;                 // OP_RENDER_ENABLE false or a failed OP_RENDER_COND: clears and draws skip
    p_render_cond render_cond;           // last OP_RENDER_COND
    int has_render_cond;
    // samples-passed counting (vk_exec_xfer.c): a reset since the last report, a report since the last reset, the game
    // reported twice without a reset (every draw counts from then on)
    int oq_counting, oq_reported, oq_keep;

    // ---- internal to vk_exec.c
    VkExecFrame fr;                      // counters of this context, added to vk_exec_frame at the end of a submission
    int split_draws, part_start;         // draws and dispatches since the last part; recorded at its start
    uint64_t part_t0;                    // replay time at its start
    void *views;                         // image views created for this command buffer (freed at its fence)
    int nviews, cap_views;
    int barrier_at;                      // recorded right after the last full barrier (-1: none yet)

    // Feedback loops (vk.h VkCtx.feedback, vk_exec_draw.c feedback_prepare). Learned targets are attached in
    // ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT; they stay in it across consecutive passes and go back to GENERAL at the next
    // full barrier that is not a pass begin.
    VkImage fbl_img[9];                  // images in the feedback layout now
    VkImageAspectFlags fbl_aspect[9];
    int nfbl;
    uint32_t fbl_mask;                   // attachments of the open pass in that layout: bit i colour i, bit 8 depth
    uint32_t fb_dirty;                   // attachments of the open pass written by a draw or clear since the pass began
                                         // or the last in-pass barrier
    const void *fb_fs;                   // feedback_scan's memo: fragment shader, texture bind serial, pass serial
    uint32_t fb_serial, fb_pass, fb_sampled;
    // barrier_merge (vk_exec.c barrier_merges): bmerge is TOTK_BARRIER_MERGE, read once when the context is reset;
    // pass_storage: a draw of the open pass may write a storage buffer or image; pass_merged: the open pass went on
    // through a game Barrier. Both are cleared by the full barrier of every pass begin (barrier_to).
    uint8_t bmerge, pass_storage, pass_merged;
    const void *bm_vs;                   // merge_guard's memo: vertex shader, texture bind serial, pass serial, answer
    uint32_t bm_serial, bm_pass, bm_hit;
    uint32_t tex_serial, pass_serial;    // bumped by every texture or image bind and pass begin
    // TOTK_BIND_INC (vk_exec_draw.c): the slots the bind ops changed since this context's last prepared draw, cleared
    // by that draw; vk_exec_draw_new_cb and copy_state set every bit. pipe_gen: bumped by every write that changes
    // pipe (the state object and vertex input binds, OP_DEPTH_CLAMP, OP_RASTER_DISCARD, the target formats of
    // resolve_rt, copy_state); an equal value says pipe holds what it held then. fbl_serial: bumped whenever the images
    // in the feedback layout (fbl_img, nfbl) may have changed. Outside the copied state: each context counts its own.
    VkExecDirty dirt;
    uint64_t pipe_gen;
    uint32_t fbl_serial;

    // ---- vk_exec_xfer.c: the occlusion query of the open pass and the queries closed since the last report or reset
    int oq_open;                         // slot of the active query, -1 none
    uint32_t *oq_seg, oq_nseg, oq_capseg;
    int oq_lost;                         // the segment missed a draw (ring full)

    struct VkExecDraw *draw;             // vk_exec_draw.c, made on the context's first draw op

    // ---- a chunk of a scanned submission (vk_exec.c): the scan's answers, taken in op order
    int chunked;                         // records a chunk: what depends on earlier chunks comes from the scan
    const VkExecUpd *upd;                // the submission's inline uniform updates
    const uint8_t *cond;                 // its RENDER_COND results (1 renders)
    const VkExecJob *jobs;               // its planned records (contact shadows, DLSS, frame generation)
    uint32_t njobs;
    uint32_t upd_n, cond_i, job_i;       // updates, results and records before the op being recorded
    uint32_t drop_n;                     // ops before it that may write uniform ranges (vk_usnap_drop_at)
    const uint32_t *wpos;                // the positions of the draws and dispatches among those ops (vk_exec_draw_writes)
    uint32_t wpos_i, wpos_end;           // the next of them, and the end of the chunk's
    uint32_t pos;                        // ops of the submission up to and with it (the scan's too)

    // RT07 uses the remainder of the current synchronous submission to resolve uncertain motion.
    const op_hdr *rt07_op, *rt07_returns[VK_EXEC_CALL_DEPTH];
    const uint64_t *rt07_handles;
    unsigned rt07_call_depth, rt07_handle_count;
} VkExec;

#define VK_EXEC_STATE_BEGIN offsetof(VkExec, rt)
#define VK_EXEC_STATE_END offsetof(VkExec, fr)

// Begins dynamic rendering with the current targets unless a pass is open (a full memory barrier precedes it). Call
// before a draw or an attachment clear.
void vk_exec_pass_begin(VkExec *ex);
// Ends the open pass (no-op without one) and marks its targets GPU-written. Call before copies and dispatches.
void vk_exec_pass_end(VkExec *ex);
// Full memory barrier (all commands, all memory); ends the open pass first. Copies and dispatches order themselves with
// it. Skipped when nothing was recorded since the last one.
void vk_exec_barrier(VkExec *ex);
int vk_exec_barrier_merge_on(void);   // TOTK_BARRIER_MERGE, read once (vk_exec.c barrier_merges)
int vk_exec_barrier_may_merge(const VkExec *ex, int bits);
// UpdateUniformBuffer overlays (vk_exec_draw.c): the copies into the real buffers that updates inside a pass left for
// the next barrier (barrier_to records them first), and a GPU write of another kind into [addr, addr+n) of this
// submission (a copy, a fill, a storage write), which retires the overlays it touches.
void vk_exec_ub_flush(VkExec *ex);
int vk_exec_ub_pending(const VkExec *ex);
// Disabled overlays or an already-recorded foreign write force the uniform update to use a barrier.
int vk_exec_ub_overlay_blocked(const VkExec *ex, uint64_t addr, uint64_t size);
int vk_exec_ub_tracks_foreign_writes(const VkExec *ex, int after_update);   // overlaid updates of ex's submission wait for their copies
void vk_exec_ub_foreign(VkExec *ex, uint64_t addr, uint64_t n);
void vk_exec_ub_perf(void);
// vk_texture.c (TOTK_TEX_ALIAS): commands that must run at the replay's current position. vk_exec_inline_begin returns
// the command buffer being recorded after a full barrier (an open pass is ended; *reopen says so), or VK_NULL_HANDLE
// when this thread is not recording a replay. vk_exec_inline_end begins the pass again when it was open.
// vk_exec_inline_buffer: a device buffer for transfers, destroyed when the submission completes.
VkCommandBuffer vk_exec_inline_begin(int *reopen);
void vk_exec_inline_end(int reopen);
// vk_exec_draw.c: forget what the command buffer being recorded has bound (pipeline, sets, dynamic state, vertex
// buffers): the replay continues in a new one (vk_sync_split).
void vk_exec_draw_new_cb(VkExec *ex);
// TOTK_DRAWCUT (0, 1 default, ab): per-draw work the replay can do without; vk_exec_drawcut_begin reads the switch at
// the start of each submission (vk_exec_record) into vk_drawcut, which the other threads only read.
extern int vk_drawcut;
void vk_exec_drawcut_begin(void);
// Everything a context's next draw reads may differ from its last prepared draw's (VkExec.dirt, pipe_gen, fbl_serial):
// its bound state was replaced or its command buffer state lost.
static inline void vk_exec_dirty_all(VkExec *ex) {
    __builtin_memset(&ex->dirt, 0xff, sizeof ex->dirt);
    ex->pipe_gen++, ex->fbl_serial++;
}
// vk_exec_draw.c: the fragment stage of the draw being recorded samples img through one of its bound combined
// textures (OP_BIND_TEX, the handles tex_info swaps; vk_dlaa.c vk_dlaa_skip_draw). Takes the texture lock.
int vk_exec_draw_samples(VkExec *ex, const GfxShader *fs, const VkTexImage *img);
// The recording threads of the chunked replay as this run read TOTK_REPLAY_WORKERS (0 off), -1 before the first
// submission read it (the settings menu shows it).
int vk_exec_replay_workers(void);
// The native draw may store through a graphics-stage descriptor.
int vk_exec_shader_may_write_storage(const GfxShader *shader);
// vk_exec_draw.c, for the state scan of a chunked replay: the storage ranges the shaders of a draw (dispatch 0) or a
// dispatch at state s write, as {address, size} into out; their count, or -1 when there are more than max or a stage's
// shader is not known yet (no context has translated it). Reads uniform blocks through s->upd like a chunk.
int vk_exec_draw_writes(const VkExec *s, int dispatch, uint64_t (*out)[2], int max);
int vk_exec_resolve_draw_indices(const p_draw_idx *d, uint64_t bytes, uint32_t index_size, VkMemSpan *span, int report);
int vk_exec_resolve_indirect(uint64_t address, uint64_t bytes, VkMemSpan *span);
int vk_exec_resolve_draw_indirect(const p_draw_idx_ind *draw, VkMemSpan *args, VkMemSpan *indices, int report);
// vk_exec_draw.c: the vertex and fragment shader of the last draw recorded into this command buffer (NULL: none yet).
void vk_exec_draw_shaders(const VkExec *ex, const GfxShader **vs, const GfxShader **fs);
VkBuffer vk_exec_inline_buffer(VkDeviceSize size);
// vk_exec.c: the stand-in a 3D BC render target is drawn through goes with its image (vk_exec_image_gone).
void vk_exec_bc_gone(VkImage image);
// vk_hdr.c: with TOTK_HDR=1, notes a draw into a presented window texture (vk_hdr_track: set by the first present).
extern int vk_hdr_track;
void vk_hdr_draw(VkExec *ex, const VkPipeInfo *info);
// Scissor 0 clipped to the render area of the open pass; extent 0: nothing to draw.
static inline int vk_exec_target_has_storage(const tex_t *tex) {
    return tex && tex->mem;
}
static inline const VkExecTarget *vk_exec_clear_color_target(const VkExecTarget *colors, int count, int index) {
    return index >= 0 && index < count && colors[index].image ? &colors[index] : NULL;
}
static inline VkImageAspectFlags vk_exec_clear_ds_aspects(const p_clear_ds *clear, VkImageAspectFlags bound) {
    VkImageAspectFlags requested = clear->depth_mask ? VK_IMAGE_ASPECT_DEPTH_BIT : 0;
    if ((clear->stencil_mask & 255) == 255) requested |= VK_IMAGE_ASPECT_STENCIL_BIT;
    return requested & bound;
}
// Resolves the native view from cached metadata without uploading or rebinding storage.
int vk_exec_peek_render_target(const tex_t *tex, const view_t *view, int has_view, int depth_slot, VkExecTarget *target);
static inline void vk_exec_target_extent(const VkExecTarget *target, uint32_t *w, uint32_t *h, uint32_t *scale) {
    if (target->width < *w) *w = target->width;
    if (target->height < *h) *h = target->height;
    if (target->scale > *scale) *scale = target->scale;
}
VkRect2D vk_exec_scissor(const VkExec *ex);
VkRect2D vk_exec_scissor_for_extent(const p_scissor *scissor, uint32_t width, uint32_t height, uint32_t scale);
void vk_exec_noatt_dims(const VkExec *ex, uint32_t *w, uint32_t *h);   // pass size when no attachment is set
static inline int vk_exec_noatt_extent_grows(uint32_t w, uint32_t h, uint32_t open_w, uint32_t open_h) {
    return w > open_w || h > open_h;
}
// 1: every target of the current pass (any 1: at least one, and not only the depth target while a colour target is
// rendered for the first time) was rendered in the previous presented frame (per-frame targets); 0 otherwise, or when
// the pass has none.
int vk_exec_targets_recent(VkExec *ex, int any);
// The current pass's targets with their formats, extents and the frames they were last rendered in (diagnostics).
void vk_exec_targets_describe(VkExec *ex, char *buf, size_t cap);
int vk_exec_tfr_check(void);   // --probe-vkexec: a new target replaces a way of its own set; 1 when it does

extern VkExecFrame vk_exec_frame;
void vk_exec_frame_written(const tex_t *t);                    // vk_texture_gpu_written: t rendered or copied into
uint64_t vk_exec_recording_fence(void);                        // fence of the submission this thread records, else 0
uint32_t vk_exec_replay_pos(void);                             // the op this thread records in a chunk, else UINT32_MAX
// A chunk that is about to make a texture entry whose content depends on the textures at its storage (vk_texture.c
// entry_of): whether a chunk before it is still being recorded, and the wait until none is. The caller holds no lock
// but the texture lock, which it releases for the wait.
int vk_exec_chunk_behind(void);
void vk_exec_chunk_settle(void);
void vk_exec_frame_log(const tex_t *presented, uint64_t frame);

// TOTK_DUMP=<frame> (vk_dump.c): between presents frame-1 and frame, every pass's targets and every dispatch's storage
// images are copied out and written as PNGs to TOTK_DUMP_DIR (default "dump"), with passes.txt (targets, pipelines,
// textures, samplers) and images.txt (per image value statistics). The hooks run only when vk_dump_armed is set.
extern int vk_dump_armed;
void vk_dump_pass_end(VkExec *ex);       // after vkCmdEndRendering
void vk_dump_geometry_prepare(void);
int vk_dump_geometry_active(void);
uint32_t *vk_scene_xfb_spirv(const uint32_t *words, size_t count, size_t *patched_count);
uint32_t *vk_scene_xfb_spirv_uv(const uint32_t *words, size_t count, size_t *patched_count);
uint32_t *vk_scene_xfb_spirv_material(const uint32_t *words, size_t count, size_t *patched_count);
extern int vk_rt08_capture, vk_rt08_trace, vk_rt08_screen, vk_rt09_diffuse, vk_rt09_history_debug, vk_rt10_water;
int vk_scene_capture_supported(void);
int vk_scene_capture_allocate(int sun_shadow);
const GfxShader *vk_scene_capture_shader(const VkExec *ex, const GfxShader *vs, const GfxShader *fs);
int vk_scene_capture_family(const VkExec *ex, const GfxShader *shader);
typedef enum { VK_SCENE_RANGE, VK_SCENE_INDIRECT, VK_SCENE_NON_INDEXED } VkSceneReject;
void vk_scene_capture_skip(const VkExec *ex, VkSceneReject reason);
typedef struct {
    VkBuffer buffer;
    VkDeviceSize offset, size;
    uint32_t attribute, stride;
} VkSceneVertexInput;
int vk_scene_capture_draw(VkExec *ex, const VkPipeState *state, const p_draw_idx *draw, int family,
                           VkDeviceSize vertex_bytes, VkViewport viewport,
                           const uint8_t *camera, const uint8_t *object,
                           const VkSceneVertexInput *joints);
int vk_scene_capture_pass_end(VkExec *ex, unsigned pass);
void vk_scene_capture_finish(const char *directory);
void vk_scene_capture_write(const char *directory);

#define VK_SUN_MAX_DRAWS 1024u
#define VK_SUN_MAX_TRIANGLES 262144u
#define VK_SUN_MAX_CUTOUT_TRIANGLES 4096u
#define VK_SUN_MAX_RIGID_TRIANGLES 1024u
typedef struct {
    float clip_from_world_rows[16], posed_clip_to_eye_rows[16];
    uint32_t range[4], pose[4];
} VkSunCaster;
typedef struct {
    VkTransformMatrixKHR transform;
    uint32_t draw, generation;
} VkSunRigid;
typedef struct {
    float projection[4], clip_depth[4], world_from_view[3][4], sun[4];
    uint32_t debug;
} VkSunReceiverParams;
enum {
    VK_RT08_MAX_MATERIAL_TRIANGLES = 1024, VK_RT08_WIDTH = 1600, VK_RT08_HEIGHT = 896,
    VK_RT08_BINDING = 14, VK_RT08_PIXELS = VK_RT08_WIDTH * VK_RT08_HEIGHT
};
typedef struct {
    VkDescriptorImageInfo environment, device_depth, linear_depth, classes, normals;
    float sunlight[4];
    VkBuffer opaque_guide;
} VkRt08Lighting;
typedef struct {
    VkDescriptorImageInfo base_color, normal, parameters;
    const VkRt08Lighting *lighting;
    uint32_t first, count, feedback_first;
    int camera_only;
} VkRt08Material;
int vk_rt10_transport_ready(void);
int vk_rt10_camera_pending(void);
void vk_rt10_resolve_color(VkExec *ex, VkImageView view, VkSampler sampler, uint32_t classes);
void vk_dump_rt10_opaque_color(VkExec *ex, const GfxShader *vs, const GfxShader *fs);
void vk_dump_rt10_interface_before(VkExec *ex, const GfxShader *vs, const GfxShader *fs);
VkBuffer vk_rt10_copy_opaque_guide(VkExec *ex, const VkImage images[4], VkImage depth);
int vk_rt10_prepare_glass(void);
int vk_rt11_solar_prepare(int mode);
void vk_rt11_solar_record(VkExec *ex, const VkRt08Lighting *lighting,
                          VkImageView native_sun, const float camera[45 * 4], const float solar[3], int mode);
void vk_rt11_solar_save(const char *directory);
int vk_rt11_solar_clear_coverage(VkExec *ex, int mode);
int vk_rt11_solar_has_coverage(const VkExec *ex);
int vk_rt11_solar_claim_coverage(const VkExec *ex);
VkDescriptorBufferInfo vk_rt11_solar_coverage_binding(void);
const GfxShader *vk_rt11_sunlight_shader(VkExec *ex, const VkPipeState *state, VkViewport viewport,
                                         const p_draw_idx *packet, int capture);
VkDescriptorBufferInfo vk_rt11_caustic_binding(const VkExec *ex);
int vk_rt10_glass_snapshot(VkExec *ex, VkImage device_depth);
void vk_rt10_glass_trace(VkExec *ex, const VkImageView views[9], const float params[12]);
void vk_rt10_glass_save(const char *directory);
void vk_rt08_save_hits(const char *directory);
void vk_rt09_save_history(const char *directory, unsigned step, uint64_t present);
uint32_t *vk_rt11_sunlight_spirv(const uint32_t *source, size_t words, size_t *written);
uint32_t *vk_rt10_water_spirv(const uint32_t *source, size_t words, size_t *written, int caustics);
uint32_t *vk_rt08_reflection_spirv(const uint32_t *source, size_t words, size_t *written);
uint32_t *vk_rt09_diffuse_spirv(const uint32_t *source, size_t words, size_t *written, int proof);
int vk_rt09_fragment_proof(void);
void vk_rt09_composite_end(VkExec *ex);
VkDescriptorBufferInfo vk_rt08_pixel_binding(void);
const GfxShader *vk_rt08_reflection_shader(VkExec *ex, const VkPipeState *state,
                                           const p_draw_idx *packet, VkViewport viewport);
int vk_rt08_reflection_bound(VkExec *ex, int caustics);
int vk_rt09_prepare_pipelines(void);
int vk_sun_shadow_prepare(void);
extern int vk_rt07_local, vk_rt11_fog_geometry, vk_rt11_fog_visual, vk_rt11_fog_audit;
int vk_rt11_fog_camera_matches(const float view[12], const float other[12]);
void vk_rt11_fog_record_scene(VkExec *ex, const float view[12], const float eye[3]);
VkDescriptorBufferInfo vk_rt11_fog_binding(void);
int vk_rt11_fog_clear_grid(VkExec *ex);
int vk_rt11_fog_bound(VkExec *ex);
int vk_rt11_fog_publish(VkExec *ex, const float light[3], const float eye[3]);
void vk_rt11_fog_finish(VkExec *ex);
void vk_rt11_fog_save(const char *directory, unsigned frame);
enum { VK_RT11_PASS_GRID, VK_RT11_PASS_FOG, VK_RT11_PASS_WATER, VK_RT11_PASS_SUNLIGHT,
       VK_RT11_PASS_GRID_CLEAR, VK_RT11_PASS_FOG_HEADER, VK_RT11_PASS_SUN_CLEAR, VK_RT11_PASS_COUNT };
void vk_rt11_native_times_prepare(void);
void vk_rt11_native_times_begin_frame(VkExec *ex);
void vk_rt11_native_times_mark(VkExec *ex, unsigned pass, int end);
const GfxShader *vk_rt11_fog_shader(VkExec *ex, const VkPipeState *state, VkViewport viewport);
uint32_t *vk_rt07_light_spirv(const uint32_t *source, size_t words, uint16_t binding, size_t *result_words);
VkDescriptorBufferInfo vk_rt07_scene_binding(void);
int vk_rt07_scene_built(void);
const GfxShader *vk_rt07_point_shader(VkExec *ex, const VkPipeState *state, const p_draw_idx *packet,
                                     VkViewport viewport);
void vk_rt07_plan_draw(const VkExec *ex, const p_draw_idx *packet);
int vk_rt07_point_ready(uint64_t draw_number);
void vk_rt07_point_recorded(void);
void vk_rt07_point_timestamp(VkExec *ex, int end);
const uint8_t *vk_exec_snapshot_uniform(VkExec *ex, int stage, int slot, uint64_t bytes);
const uint8_t *vk_exec_snapshot_binding(const VkExec *ex, const p_bind_buf *binding, uint64_t bytes);
int vk_sun_shadow_mode_prepare(void);
int vk_sun_shadow_copy_mode(VkExec *ex, const VkDescriptorBufferInfo *source);
void vk_sun_shadow_copy_filter(VkExec *ex, const VkDescriptorBufferInfo *lighting, const VkDescriptorBufferInfo *camera);
void vk_sun_shadow_save_mode(const char *directory);
VkImageView vk_sun_shadow_record(VkExec *ex, const VkSunCaster *caster, uint32_t draws, uint32_t triangles,
                                uint32_t opaque, const VkDescriptorImageInfo *opacity, const VkSunRigid *rigid,
                                VkBuffer feedback, VkDeviceSize feedback_bytes, const float eye[4], const VkSunReceiverParams *params,
                                const VkTexImage *device, const VkTexImage *linear, const VkTexImage *light, VkImageView classes,
                                VkImage scene_image, const VkRt08Material *hit_material);
VkImage vk_sun_shadow_image(int status);
VkImage vk_sun_cutout_image(void);
VkImage vk_sun_debug_image(void);
enum { VK_RT05_COVERAGE_WIDTH = 1600, VK_RT05_COVERAGE_HEIGHT = 896, VK_RT05_COVERAGE_BINDING = 14 };
enum { VK_RT05_COVERED = 1, VK_RT05_REPLACED = 2, VK_RT05_UNVERIFIED_CLASS = 4, VK_RT05_UNVERIFIED_DEPTH = 8, VK_RT05_CLASS_MODULATION = 9 };
#define VK_RT05_EMPTY_COVERAGE UINT32_C(0xfffffffc)
const GfxShader *vk_rt05_coverage_shader(const GfxShader *fs, int *kind);
const GfxShader *vk_rt05_class_shader(const GfxShader *fs, int kind);
int vk_rt05_class_write(const VkExec *ex, const VkPipeState *state);
void vk_dump_rt05_class_begin(VkExec *ex);
int vk_dump_rt05_class_mask_ready(const VkExec *ex);
int vk_rt05_coverage_warm(void);
int vk_rt05_scene_mask_pending(const VkExec *ex);
int vk_rt05_replaces_rgb(const VkPipeState *state, unsigned target, uint32_t mask);
VkDescriptorBufferInfo vk_sun_composite_mask(void);
int vk_sun_composite_ready(const VkExec *ex);
VkQueryPool vk_sun_composite_query(void);
VkImageView vk_sun_shadow_status(void);
int vk_sun_shadow_reset(void);
void vk_sun_shadow_release(void);
void vk_scene_capture_reset(void);
VkImageView vk_scene_capture_sun(VkExec *ex, const float *c4, const VkTexImage *device,
                                 const VkTexImage *linear, const VkTexImage *light, VkImageView classes, VkImage scene_image,
                                 const VkRt08Lighting *lighting);
extern int vk_rt03_ready, vk_rt03_timing, vk_rt03_warm;
extern int vk_rt04_capture, vk_rt04_tracking;
extern int vk_rt05_shadows, vk_rt05_debug;
int vk_dump_verified_inputs_pending(void);
extern unsigned vk_rt04_probe_indices;
extern int vk_rt06_ambient;
enum { VK_SUN_DEBUG_CUTOUT = 1, VK_SUN_DEBUG_MOTION = 2, VK_SUN_DEBUG_AMBIENT = 32 };
VkImage vk_sun_raw_image(void);
int vk_rt03_sun_pending(const VkExec *ex, const VkPipeState *state);
VkImageView vk_rt03_sun_view(VkExec *ex, uint64_t texture, const VkPipeState *state, VkViewport viewport,
                             const p_draw_idx *indexed);
void vk_dump_rt05_composite_drawn(const VkExec *ex);
void vk_dump_rt05_class_drawn(const VkExec *ex, const VkPipeState *state, int tracked);
typedef struct {
    VkImageView material, guides[3];   // half depth, half normal guide, full normal
    VkDescriptorBufferInfo lighting, camera, coverage;
} VkRt03Contact;
int vk_sun_contact_coverage(VkRt03Contact *contact);
VkImageView vk_rt03_contact(const VkExec *ex, const VkExecJob *job, VkRt03Contact *contact);
VkDescriptorBufferInfo vk_exec_zero_uniform(uint64_t bytes);
// Reports the effective NVN component selectors of the actual descriptor, packed one byte per channel.
const VkTexImage *vk_exec_bound_sampled_locked(VkExec *ex, int stage, int slot, VkDescriptorImageInfo *out,
                                               uint32_t *mapping);
VkDescriptorBufferInfo vk_exec_uniform_descriptor(VkExec *ex, int gfx_stage, int slot, uint64_t bytes);
VkDescriptorBufferInfo vk_exec_storage_descriptor(VkExec *ex, int gfx_stage, int slot, uint64_t bytes);
int vk_exec_full_sampled_view_locked(const VkTexImage *image, VkImageView view);
const uint8_t *vk_exec_bound_uniform(VkExec *ex, int gfx_stage, int slot, uint64_t bytes, int allow_scratch);
void vk_dump_draw(VkExec *ex, const VkPipeState *s, VkPipeline p, const VkPipeInfo *info, VkViewport viewport,
                  const p_draw_idx *verified_packet, int measured_replacement);
void vk_dump_dispatch(VkExec *ex, const GfxShader *cs, VkPipeline p, const VkPipeInfo *info, const p_dispatch *d);
void vk_dump_lighting_image_write(const VkExec *ex, const VkTexImage *image, uint32_t level, uint32_t layer);
void vk_dump_copy(VkExec *ex, uint32_t op, const void *payload);   // exports copies and clears during transfer replay
void vk_dump_present(uint64_t frame);    // vk_be_present: waits for the dump frame's copies and closes the logs

// c0, the NVN driver constant bank of one stage (vk_exec_draw.c; TOTK_FIX_C0=0 binds zeros instead): bank is
// VK_C0_BYTES, stage an NVN stage (0 vertex, 1 fragment, 5 compute), ssbo and ubo the 16 bound slots of that stage.
#define VK_C0_BYTES 0x800u
void vk_c0_fill(uint8_t bank[VK_C0_BYTES], int stage, const p_bind_buf ssbo[16], const p_bind_buf ubo[16],
                const uint32_t dispatch[3], uint32_t base_instance);

// Handler hooks. vk_exec.c defines both WEAK: they stop with rt_fatal naming the op.
// vk_exec_draw.c: OP_DRAW, OP_DRAW_IDX, OP_DISPATCH, OP_BIND_* (program, state, vattr, vstream, vbuf, ubo, ssbo, tex,
// samp, img), OP_UPDATE_UB, OP_DRAW_IDX_IND, OP_DISPATCH_IND. payload: nvn_op_payload of the record.
void vk_exec_op_draw(VkExec *ex, uint32_t op, const void *payload);
int vk_exec_bind(VkExec *ex, uint32_t op, const void *payload);   // a bind op's writes into ex; 1: VkExecDraw.bind_gen
// The aspect a sampled view of img reads (vk_exec_draw.c get_view): stencil for a view in STENCIL depth-stencil mode.
VkImageAspectFlags vk_exec_view_aspect(const VkTexImage *img, const view_t *v, int hv);
int vk_exec_color_view_format(const tex_t *tex, const view_t *view, int blocks, VkFormat *format);
VkImageView vk_exec_target_view(const VkTexImage *img, VkFormat format, VkImageViewType type, uint32_t aspect,
                                uint32_t level, uint32_t base, uint32_t layers, int blocks);   // kept for the image's life
// vk_exec_xfer.c: OP_COPY_B2B, OP_COPY_B2T, OP_COPY_T2B, OP_COPY_T2T, OP_CLEAR_TEX, OP_SIGNAL_EVENT, OP_REPORT_COUNTER,
// OP_RESET_COUNTER, OP_RENDER_ENABLE, OP_RENDER_COND, OP_CLEAR_BUF.
void vk_exec_op_xfer(VkExec *ex, uint32_t op, const void *payload);
// vk_dlaa.c: once DLSS has scaled the scene this frame, passes larger than the scene's light target vk_dlaa_swap_img
// sample DLSS's output vk_dlaa_swap_view in its place, so the game's scaling draw scales DLSS's picture.
extern const VkTexImage *vk_dlaa_swap_img;
extern VkImageView vk_dlaa_swap_view;
// The state scan's part of the transfer ops: render enable, conditional rendering (returns the condition: 1 renders),
// samples-passed counting state and the pending reports conditions read. Returns 1 for every other op.
// The state scan of a chunked replay (vk_exec.c): the textures op uses go live in replay order (vk_texture_revive); pos:
// the op's place in the submission. 1 when one of them has no entry yet.
int vk_exec_xfer_revive(uint32_t op, const void *payload, uint32_t pos);
int vk_exec_xfer_scan(VkExec *ex, uint32_t op, const void *payload);
// The next writable copy or fill chunk before mirror selection, or zero when replay would stop.
// Return the possible write size and tell the caller if this chunk is definitely admitted.
uint64_t vk_exec_buffer_copy_write(uint64_t src, uint64_t dst, uint64_t left, VkMemSpan *span, int *admitted);
uint64_t vk_exec_buffer_fill_write(uint64_t dst, uint64_t left, VkMemSpan *span);
// The guest memory a COPY_B2B, COPY_T2B or CLEAR_BUF op makes the GPU write, as far as the scan can tell without the
// texture's image: [*addr, *addr + return value).
uint64_t vk_exec_xfer_written(const VkExec *ex, uint32_t op, const void *payload, uint64_t *addr);
uint64_t vk_exec_image_copy_buffer_size(const VkExec *ex, const p_copy_b2t *copy);
int vk_exec_peek_buffer_image_copy(const VkExec *ex, const p_copy_b2t *p, uint64_t *bytes, VkMemSpan *span);
int vk_exec_image_copy_may_record(const VkExec *ex, uint32_t op, const void *payload);
int vk_exec_texture_clear_may_record(const p_clear_tex *p);
// vk_contact.c: a pass about to begin (its targets resolved, no pass open), and a dispatch or copy about to be recorded.
// vk_contact_plan is what they do in replay order (pass: the first; else the second), for the scan; 1: a march is due (j).
void vk_contact_pass_begin(VkExec *ex);
void vk_contact_flush(VkExec *ex);
int vk_contact_plan(const VkExec *ex, int pass, VkExecJob *j);
void vk_contact_exec(VkExec *ex, const VkExecJob *j);
// vk_exec_xfer.c, samples-passed counting: a draw about to be recorded in the open pass (begins an occlusion query
// when counting and none is active), and the open pass about to end (ends the active query).
void vk_exec_oq_draw(VkExec *ex);
void vk_exec_oq_pass_end(VkExec *ex);
void vk_exec_oq_forget(VkExec *ex);
void vk_exec_oq_flush(VkExec *ex);    // the end of a chunk: its closed queries counted as a segment without a report   // vk_exec_xfer_shutdown: the context's queries belonged to the old pool
// vk_exec.c: fn on every recording context (teardown, the device idle).
void vk_exec_contexts(void (*fn)(VkExec *ex));
