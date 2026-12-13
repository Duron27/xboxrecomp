/**
 * NV2A Vulkan back end: what its two halves share.
 *
 * nv2a_vk.c owns the device and draws; nv2a_vk_shader.c turns one register
 * combiner program into GLSL and GLSL into SPIR-V.
 */
#ifndef XBOXRECOMP_NV2A_VK_INTERNAL_H
#define XBOXRECOMP_NV2A_VK_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "nv2a_combiner.h"

/* Everything a fragment shader is generated from. Compared with memcmp, so
 * whoever fills one starts from a zeroed key. The constants (factor0/1,
 * final_c0/c1, fog colour, alpha reference) are not part of it: they arrive
 * in the uniform block, so a fade that animates a constant draws with the
 * same shader. */
typedef struct {
    uint32_t has_rc;                  /* 0: diffuse, times texture 0 if bound */
    uint32_t color_icw[8], alpha_icw[8], color_ocw[8], alpha_ocw[8];
    uint32_t final0, final1;
    uint32_t control;                 /* stage count and flags */
    uint32_t stage_modes;             /* SHADER_STAGE_PROGRAM */
    uint32_t tex0;                    /* has_rc == 0: texture 0 is bound */
    uint32_t alpha_func;              /* 0: no alpha test, else GL enum */
    /* Stages whose texture is a depth format (bit per stage), which of those
     * hold 24-bit depth, and the compare (Nv2aRenderState.shadow_func & 7). */
    uint32_t shadow_stages, shadow_d24, shadow_func;
    /* SET_DOT_RGBMAPPING and SET_SHADER_OTHER_STAGE_INPUT, for the
     * dot-product and bump modes. */
    uint32_t dot_mapping, other_stage_input;
    uint32_t wbuffer;                 /* SET_CONTROL0 Z_PERSPECTIVE: depth from 1/w */
    uint32_t dbg;                     /* RECOMP_VK_DBG view bits (nv2a_vk.c) */
} Nv2aVkShaderKey;

/* The uniform block every fragment shader reads (std140). */
typedef struct {
    float c0[8][4], c1[8][4];         /* per-stage SET_COMBINER_FACTOR0/1 */
    float fc0[4], fc1[4];             /* SET_SPECULAR_FOG_FACTOR 0/1 */
    float fog[4];                     /* fog colour, a unused */
    float tscale[4][4];               /* xy: coordinate scale per stage */
    float misc[4];                    /* x: alpha reference, 0..255 */
    float bump[4][4];                 /* per stage: BUMP_ENV_MAT 00 01 10 11 */
    float bumpls[4][4];               /* per stage: x scale, y offset */
    float eye[4];                     /* SET_EYE_VECTOR */
} Nv2aVkUniforms;

/* GLSL source for the key's fragment shader; free() it. */
char *nv2a_vk_gen_fragment(const Nv2aVkShaderKey *k);
/* The one vertex shader. Static storage. */
const char *nv2a_vk_vertex_source(void);
/* The vertex shader that runs NV2A vertex programs (Nv2aVshBatch). */
const char *nv2a_vk_vertex_program_source(void);
/* The fixed-function vertex shader (Nv2aVshBatch.ffp_f), same block. */
const char *nv2a_vk_vertex_ffp_source(void);
#if defined(__XSDK__)
const char *nv2a_vk_vertex_ffp_fast_unlit_source(void);
const char *nv2a_vk_vertex_ffp_fast_lit_source(void);
#endif

/* Its uniform block, binding 9 (std140). */
typedef struct {
    float    c[192][4];
    uint32_t prog[136][4];
    float    p0[4];                   /* aa_sx, aa_sy, instructions, fog on */
    float    p1[4];                   /* fog mode, fog param 0, 1 */
} Nv2aVkVshUniforms;

/* The fixed-function shader's block, binding 9 too (std140): only what
 * s_vs_ffp reads, so a draw uploads 1.6 KB, not the program block's 5 KB --
 * fixed-function state changes every draw (each object's matrices). */
typedef struct {
    float    f[92][4];
#if defined(__XSDK__)
    float    k[10][4];
#else
    uint32_t k[8][4];
#endif
    float    p0[4];
    float    p1[4];
} Nv2aVkFfpUniforms;

/* GLSL -> SPIR-V. stage: 0 vertex, 1 fragment. Returns malloc'd words, or
 * NULL with the compiler's log on stderr. */
uint32_t *nv2a_vk_compile(const char *src, int stage, size_t *nwords);
#if defined(__XSDK__) || defined(NV2A_VPROG_PC_TEST)
/* An NV2A vertex program as its own vertex shader (nv2a_vk_vprog.c): the
 * GLSL's length, or -1 if cap was too small. */
int nv2a_vk_vprog_glsl(const uint32_t (*prog)[4], uint32_t ninstr, char *buf, size_t cap);
#endif

#endif
