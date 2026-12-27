/*
 * NV2A render back-end interface.
 *
 * The pushbuffer executor (nv2a_pb_exec.c) decodes what a title asks the GPU
 * to do. By default it carries that out itself, on the CPU, into guest memory.
 * A game project can instead register a back end -- a D3D11 renderer, say --
 * and the executor hands it the work in already-decoded form:
 *
 *   surface state + clears, triangles (transformed to surface pixels, with
 *   per-vertex colour and texel-space UVs), the texture each batch samples,
 *   and the flip that ends a frame.
 *
 * Everything is called on the NV2A poll thread, one call at a time, so a back
 * end may create its window and device lazily on the first call and pump its
 * window messages from flip().
 *
 * Fixed-function, pre-transformed and vertex-program batches all arrive the
 * same way: the executor transforms fixed-function vertices itself, runs
 * vertex programs on the CPU (nv2a_vsh_interp.c) and clips at the near plane,
 * so a back end only ever sees surface pixels. Blend, depth, alpha, cull and
 * stencil state arrive in Nv2aRenderState.
 *
 * ponytail: register-combiner state and texture stages 1-3 are not passed on:
 * a back end sees stage 0 and the diffuse colour. Extend Nv2aBatch when that
 * matters rather than adding callbacks.
 */
#ifndef NV2A_BACKEND_H
#define NV2A_BACKEND_H

#include <stdint.h>

#include "nv2a_combiner.h"

/* The colour surface being drawn into, in real (anti-aliased) pixels.
 * aa_sx/aa_sy give the anti-aliasing factor, so width/aa_sx is the logical
 * size the title thinks it renders at (e.g. 640x480). */
typedef struct {
    uint32_t color_va;          /* guest address of pixel (0,0) */
    uint32_t width, height;     /* clip rectangle size, real pixels */
    uint32_t pitch;             /* bytes per row */
    uint32_t bytes_per_pixel;   /* 2 or 4 */
    uint32_t aa_sx, aa_sy;      /* 1 or 2 each */
    /* Where the clip rectangle starts, real pixels; vertices are in surface
     * pixels from the surface's own (0,0), not the clip's. */
    uint32_t clip_x, clip_y;
    /* SURFACE_FORMAT bits 4-7: 1 Z16, 2 Z24S8 -- the range z is in. */
    uint32_t zeta_format;
    /* SURFACE_FORMAT bits 0-3: 3 R5G6B5, 1/2 X1R5G5B5, 4-8 the 32-bit ones. */
    uint32_t color_format;
    /* SURFACE_FORMAT type (bits 8-11) 2: the pixels are in guest memory in
     * the swizzled (Morton) order a swizzled texture reads, not rows. */
    uint32_t swizzled;
    /* The area a clear covers, real pixels, x1/y1 past the end. Filled for
     * clear() only. */
    uint32_t clear_x0, clear_y0, clear_x1, clear_y1;
} Nv2aSurface;

/* A texture as the title programmed it. uv in Nv2aVertex are in texels. */
typedef struct {
    uint32_t offset;            /* guest address of texel (0,0) */
    uint32_t width, height;
    uint32_t pitch;             /* linear formats only */
    uint32_t color;             /* NV097 colour-format code */
    uint32_t addr_u, addr_v;    /* NV097 wrap mode per axis (1 wrap, 3 clamp) */
    /* Mip levels stored after level 0 (the format word's MIPMAP_LEVELS; 1 for
     * a linear texture) and the raw SET_TEXTURE_FILTER word (MIN in bits
     * 16-23). A back end that ignores them samples level 0. */
    uint32_t levels, filter;
    /* Guest address of the 256-entry A8R8G8B8 CLUT a palettised (P8) format
     * indexes; 0 when the format has none. */
    uint32_t palette;
    /* FORMAT's CUBEMAP bit: six faces, nv2a_backend_texture_face_bytes
     * apart, in the order +X -X +Y -Y +Z -Z. */
    uint32_t cube;
} Nv2aTexture;

typedef struct {
    float    x, y, z;           /* surface pixels; z as the title produced it */
    float    rhw;               /* 1/w, 1 for pre-transformed batches */
    uint32_t diffuse;           /* 0xAARRGGBB */
    float    u, v;              /* texels */
} Nv2aVertex;

/* Render state as the title set it, in NV2A's own (OpenGL) enum values:
 * blend factors GL_ZERO/GL_ONE/0x300..0x308/0x8001..0x8004, equations
 * GL_FUNC_ADD 0x8006 etc., compare functions GL_NEVER 0x200 .. GL_ALWAYS 0x207.
 * color_mask uses NV2A's bytes: A 0x01000000, R 0x00010000, G 0x100, B 0x1. */
typedef struct {
    uint32_t blend_enable, blend_src, blend_dst, blend_eq, blend_color;
    uint32_t alpha_test_enable, alpha_func, alpha_ref;   /* ref 0..255 */
    uint32_t depth_test_enable, depth_func, depth_write;
    uint32_t color_mask;
    uint32_t cull_enable, cull_face, front_face;
    uint32_t zeta_va;                                    /* 0: no depth surface */
    float    depth_min, depth_max;                       /* SET_CLIP_MIN/MAX */
    /* SET_STENCIL_*: compare function as above; ops GL_KEEP 0x1E00, GL_ZERO 0,
     * GL_REPLACE 0x1E01, GL_INCR 0x1E02, GL_DECR 0x1E03, GL_INVERT 0x150A,
     * GL_INCR_WRAP 0x8507, GL_DECR_WRAP 0x8508. Reset values GL_ALWAYS, masks
     * 0xFF, GL_KEEP. A title can confine a pass to the pixels an earlier pass
     * marked (a full-screen quad that only marked pixels pass); a back end
     * that ignores these draws that pass over the whole surface. */
    uint32_t stencil_enable, stencil_func, stencil_ref, stencil_func_mask;
    uint32_t stencil_write_mask, stencil_fail, stencil_zfail, stencil_zpass;
    /* SET_SHADOW_DEPTH_FUNC, low three bits NEVER..ALWAYS: how a projective
     * lookup into a depth-format texture compares r/q with the stored depth. */
    uint32_t shadow_func;
    /* Texture-shader state the dot-product and bump modes read:
     * SET_DOT_RGBMAPPING (stage n's mapping in bits 4(n-1)..), 
     * SET_SHADER_OTHER_STAGE_INPUT (stage 2's source in bit 16, stage 3's in
     * bits 20-21), per-stage SET_TEXTURE_SET_BUMP_ENV_MAT (00 01 10 11),
     * _SCALE and _OFFSET, and SET_EYE_VECTOR. */
    uint32_t dot_mapping, other_stage_input;
    float    bump_mat[4][4], bump_scale[4], bump_offset[4];
    float    eye[3];
    /* SET_ZPASS_PIXEL_COUNT_ENABLE: this draw's samples that pass the depth
     * and stencil tests count toward the visibility report in progress. */
    uint32_t zpass_enable;
    /* SET_CONTROL0: bit 16 Z_PERSPECTIVE_ENABLE (D3D's W-buffer: depth is
     * eye distance, interpolated perspective-correct), bit 12 float Z. */
    uint32_t control0;
} Nv2aRenderState;

/* The PS4 gather record (nv2a_pb_exec.c gather_run): what the back end
 * needs to read a batch's vertices from guest memory itself -- the vertex
 * arrays as the title set them, the current values, which arrays fixed
 * function reads its colour and first texture coordinates from, and the
 * unique guest vertex indices (then, for INLINE_ARRAY, the payload). */
typedef struct { uint32_t offset, type, size, stride; } Nv2aAttr;
typedef struct {
    Nv2aAttr   attr[16];
    float      imm[16][4];
    uint32_t   ffp, ffp_need;
    int32_t    color_slot, tc0_slot;
    uint32_t   inline_active, inline_count;
    uint32_t   nu;
    uint32_t   data[];
} Nv2aGatherRec;

/* A batch whose vertex program the back end runs itself (Nv2aBackend.
 * gpu_vertex_programs). The executor gathers each distinct vertex's sixteen
 * inputs as floats and the triangle list that indexes them; the program and
 * c[] are the executor's live copies. Outputs are taken exactly as the CPU
 * interpreter (nv2a_vsh_interp.c) produces them: oPos with w 0/+inf read as
 * 1, x and y times aa, colours clamped, fog through the fog unit. */
typedef struct {
    const float     (*inputs)[16][4];
    uint32_t          ninputs;
    const uint32_t   *indices;          /* triangle list, into inputs */
    uint32_t          nindices;
    const uint32_t  (*program)[4];      /* start slot through FINAL */
    uint32_t          ninstr;
    const float     (*constants)[4];    /* c[0..191] */
    float             aa_sx, aa_sy;
    uint32_t          fog_enable, fog_mode;
    float             fog_param[2];
    /* Non-NULL: a fixed-function batch (Nv2aBackend.gpu_ffp), not a program.
     * program/constants are unused; ffp_f and ffp_k are the fixed-function
     * state packed in the program block's layout (nv2a_pb_exec.c
     * ffp_pack_state), and the inputs are gathered with fixed-function
     * meaning: v0 position, v1 weights, v2 normal, v3 diffuse, v4 specular,
     * v5 fog coordinate, v9..v12 texture coordinates. */
    const float     (*ffp_f)[4];        /* 192 */
    const uint32_t  (*ffp_k)[4];        /* 136 */
    /* Non-NULL (PS4): `inputs` is not gathered; the back end calls
     * gather_fn(gather, out) to write the ninputs vertices itself, from
     * guest memory, on its own thread. `gather` is gather_bytes long and
     * self-contained (the pipe copies it). */
    const void       *gather;
    uint32_t          gather_bytes;
    void            (*gather_fn)(const void *gather, float (*out)[16][4]);
    uint32_t          prog_rev, const_rev;  /* non-zero: revision counters */
} Nv2aVshBatch;

typedef struct {
    const Nv2aVertex  *vertices;    /* triangle list: count is a multiple of 3 */
    uint32_t           count;
    const Nv2aTexture *texture;     /* NULL: untextured */
    const Nv2aRenderState *state;

    /* Everything the register combiners read, for a back end that runs them
     * on the GPU. `full` is parallel to `vertices` (same count); NULL when
     * the executor had no per-vertex outputs to give, as for a screen-space
     * batch, and a back end then shades as `vertices` and `texture` say:
     * diffuse, times the texel when textured. */
    const struct Nv2aVertexFull *full;
    /* NULL: no combiner program was set; shade as above. */
    const Nv2aCombiner *combiner;
    /* Texture stage i, or NULL where SHADER_STAGE_PROGRAM's mode for it is 0
     * or the stage holds no valid texture. */
    const Nv2aTexture *stage[4];
    /* FOG_COLOR as r,g,b in [0,1] (the register is R in bits 0-7). */
    float fog_color[3];
    /* Non-NULL: vertices/full are unused and `count` is vsh->nindices. */
    const Nv2aVshBatch *vsh;
} Nv2aBatch;

/* RECOMP_GPU_PROF=1: where the GPU thread's time goes, nanoseconds summed,
 * printed with each [GPU] report (nv2a_pb_exec.c). */
enum { NV2A_PROF_WALK, NV2A_PROF_VSH, NV2A_PROF_DRAW, NV2A_PROF_PRESENT, NV2A_PROF_FLIP, NV2A_PROF_XFORM, NV2A_PROF_XFORM_N, NV2A_PROF_BATCH, NV2A_PROF_N };
extern uint64_t g_nv2a_prof[NV2A_PROF_N];
int nv2a_prof_on(void);

/* One vertex as the vertex program (or fixed function) produced it.
 * pos: x, y in surface pixels, z in the depth buffer's range, w the clip w;
 * perspective-correct attributes interpolate by 1/w as the rasteriser does.
 * d0/d1 and fog interpolate linearly in screen space, as the NV2A's do.
 * tex: each stage's coordinate as written (normalised for swizzled and DXT
 * formats, texels for linear ones), before the divide by q. fog: the
 * fixed-function fog factor already applied to oFog (1 = no fog). */
typedef struct Nv2aVertexFull {
    float pos[4];
    float d0[4], d1[4];
    float tex[4][4];
    float fog;
} Nv2aVertexFull;

typedef struct {
    /* flags: CLEAR_SURFACE bits (Z 0x1, stencil 0x2, colour 0xF0).
     * zstencil: SET_ZSTENCIL_CLEAR_VALUE (depth in the top 24 bits for Z24S8). */
    void (*clear)(const Nv2aSurface *s, const Nv2aRenderState *rs,
                  uint32_t flags, uint32_t argb, uint32_t zstencil);
    void (*draw)(const Nv2aSurface *s, const Nv2aBatch *b);
    void (*flip)(void);
    /* Optional: the executor wrote guest memory itself (a 2D blit) at
     * [va, va + bytes); a back end that keeps surfaces off guest memory
     * re-reads any it holds there. */
    void (*guest_write)(uint32_t va, uint32_t bytes);
    /* Optional: copy a w x h rectangle between two surfaces the back end
     * holds, on its side, without guest memory. Returns 0 when either end
     * is not one of its surfaces (the executor then copies in memory). */
    int (*blit)(uint32_t src_va, uint32_t src_pitch, uint32_t sx, uint32_t sy,
                uint32_t dst_va, uint32_t dst_pitch, uint32_t dx, uint32_t dy,
                uint32_t w, uint32_t h, uint32_t bpp);
    /* Optional, together: visibility reports for a back end that draws
     * (the CPU rasteriser's count is 0 when it does not run).
     * report_clear is CLEAR_REPORT_VALUE; report_get is GET_REPORT, which
     * must eventually write the 16-byte report at guest va -- the 64-bit
     * stamp given, the passed-sample count in guest pixels, then 0 (done).
     * The title polls that slot, so it may be written once the GPU has
     * finished, from report_poll or the next present sync. */
    void (*report_clear)(void);
    void (*report_get)(uint32_t va, uint64_t stamp);
    void (*report_poll)(void);
    /* Nonzero: draw() takes Nv2aBatch.vsh batches. */
    int gpu_vertex_programs;
    /* Nonzero: it also takes fixed-function ones (Nv2aVshBatch.ffp_f). */
    int gpu_ffp;
#if defined(__XSDK__) || defined(NV2A_VPROG_PC_TEST)
    /* Optional: whether the GPU can run this program (the 360 compiles each
     * program to a shader of its own, and one may not fit); 0 sends the
     * batch through the CPU interpreter. */
    int (*program_ok)(const uint32_t (*prog)[4], uint32_t ninstr);
#endif
} Nv2aBackend;

/* Register (or, with NULL, remove) the back end. Call before the title starts
 * submitting work; the executor must also be enabled (RECOMP_PB_EXEC). */
void nv2a_backend_register(const Nv2aBackend *backend);

/* Register a back end that must synchronize a surface into guest memory
 * before the flip's window snapshot or framebuffer dump. present_sync runs
 * synchronously on the executor thread and must complete pending GPU work and
 * readback before returning; it must not present a window. flip still runs
 * after the snapshot and dump. A NULL present_sync disables synchronization;
 * a NULL backend removes both registrations. A later nv2a_backend_register
 * call replaces both registrations. */
void nv2a_backend_register_with_present_sync(const Nv2aBackend *backend,
                                             void (*present_sync)(void));
/* Set while present_sync runs for a flip, rather than for the CPU wanting
 * guest memory (a 2D blit, a kick sync): a back end may then leave surfaces
 * unwritten until memory is wanted. */
extern int g_nv2a_flip_present;
/* What the GPU thread is doing right now, for samplers on other threads:
 * 0 idle, 1 walking the pushbuffer, 2 a flip held for vblank, 3 the sync
 * after a walk, 5 the sync at a semaphore release, 6 a software method
 * waiting for the title's ISR, 10 + k a Vulkan
 * back-end timer region k (nv2a_vk.c VT_*). Diagnostic only. */
extern volatile int g_nv2a_gpu_state;

/* A back end that reads only Nv2aBatch.full when it is set says so, and the
 * executor then skips filling `vertices` for those batches. */
void nv2a_backend_set_full_only(int enable);

/* Decode a whole texture to 0xAARRGGBB, row-major, width*height entries.
 * Handles every format the executor can sample (swizzled, linear, DXT).
 * Returns 0 if the format is not supported. */
int nv2a_backend_decode_texture(const Nv2aTexture *tex, uint32_t *argb_out);
/* 32-bit ARGB/XRGB textures straight to B8G8R8A8 bytes; 0: another format
 * (use nv2a_backend_decode_texture) */
int nv2a_backend_decode_texture_le(const Nv2aTexture *tex, uint8_t *dst);

/* Bytes of guest memory the texture's level 0 occupies (what a back end
 * hashes to see whether it changed), and whether its coordinates arrive
 * normalised (swizzled and DXT formats) rather than in texels (linear). */
uint32_t nv2a_backend_texture_bytes(const Nv2aTexture *tex);
/* Bytes from one cube face to the next (the face with its mips, aligned). */
uint32_t nv2a_backend_texture_face_bytes(const Nv2aTexture *tex);
int nv2a_backend_texture_normalized(const Nv2aTexture *tex);
/* Whether [va, va + bytes) is guest memory a back end may read or write. */
int nv2a_backend_guest_span_ok(uint32_t va, uint32_t bytes);

/* Where BACK_END_WRITE_SEMAPHORE_RELEASE (0x1D70) values land: the guest VA
 * of the semaphore the title reads GPU progress from (for XDK D3D, the
 * pointer at device+0x30). The executor writes each release there once it
 * has executed everything before it -- which is
 * what lets D3D's fence waits and ring-space checks see real progress.
 *
 * ponytail: the title supplies the address instead of the executor resolving
 * the semaphore context DMA object through RAMIN. */
void nv2a_pb_set_semaphore_target(uint32_t guest_va);

#endif /* NV2A_BACKEND_H */
