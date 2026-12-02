/**
 * NV2A register combiners as generated GLSL, and GLSL to SPIR-V.
 *
 * Every rule here mirrors nv2a_rc_eval (src/kernel/nv2a_combiner.c), which
 * stays the reference: the CPU rasteriser and this shader must give the same
 * pixel, and a frame dump of each is how the two are compared. What differs
 * is when the decisions are made. The CPU version decodes the ICW/OCW bits for
 * every pixel; here they are decoded once, while writing the shader, so the
 * shader is straight-line arithmetic on named registers.
 *
 * That is also what the Xbox 360 needs. vulkan4xenon's shader compiler (xost)
 * takes no bitwise operations, no switch and no helper function with control
 * flow in it; a generated program needs none of them.
 *
 * Interpolation: the NV2A interpolates the colours and fog linearly in screen
 * space and the texture coordinates with perspective. xost has no
 * noperspective, so the vertex shader sends colour * w and w, both
 * interpolated with perspective, and their ratio here is the screen-space
 * linear value.
 */
#include "nv2a_vk_internal.h"

#include <glslang/Include/glslang_c_interface.h>
#include <glslang/Public/resource_limits_c.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char *p; size_t n, cap; } Buf;

static void emit(Buf *b, const char *fmt, ...)
{
    va_list ap;
    int need;

    for (;;) {
        va_start(ap, fmt);
        need = vsnprintf(b->p ? b->p + b->n : NULL, b->p ? b->cap - b->n : 0,
                         fmt, ap);
        va_end(ap);
        if (need < 0)
            return;
        if (b->p && b->n + (size_t)need < b->cap) {
            b->n += (size_t)need;
            return;
        }
        b->cap = (b->cap ? b->cap * 2 : 8192) + (size_t)need;
        b->p = (char *)realloc(b->p, b->cap);
        if (!b->p)
            return;
    }
}

static const char *s_vs =
    "#version 450\n"
    "layout(location = 0) in vec4 a_pos;\n"
    "layout(location = 1) in vec4 a_d0;\n"
    "layout(location = 2) in vec4 a_d1;\n"
    "layout(location = 3) in vec4 a_t0;\n"
    "layout(location = 4) in vec4 a_t1;\n"
    "layout(location = 5) in vec4 a_t2;\n"
    "layout(location = 6) in vec4 a_t3;\n"
    "layout(location = 7) in vec4 a_fog;\n"
    "layout(push_constant) uniform P { vec4 vp; } pc;\n"
    "layout(location = 0) out vec4 v_d0w;\n"
    "layout(location = 1) out vec4 v_d1w;\n"
    "layout(location = 2) out vec4 v_t0;\n"
    "layout(location = 3) out vec4 v_t1;\n"
    "layout(location = 4) out vec4 v_t2;\n"
    "layout(location = 5) out vec4 v_t3;\n"
    "layout(location = 6) out vec4 v_lin;\n"
    "void main() {\n"
    "    float w = a_pos.w;\n"
    /* The NV2A rasterises from 12.4 fixed point: x and y truncated to a
     * sixteenth of a pixel, which is why D3D adds 1/32 to its half-pixel
     * offset. Unsnapped, a full-surface quad at 0.53125 missed row and
     * column 0 (pixel centres 0.5): Morrowind's ripple textures kept a
     * stale edge that wrapped into a grid of dark lines on the water.
     * pc.vp.w: 16 (the snap), 0 for none (RECOMP_VK_NO_SNAP). */
    "    vec2 sp = pc.vp.w > 0.0 ? floor(a_pos.xy * pc.vp.w) / pc.vp.w : a_pos.xy;\n"
    "    gl_Position = vec4((sp.x * pc.vp.x - 1.0) * w,\n"
    "                       (sp.y * pc.vp.y - 1.0) * w,\n"
    "                       a_pos.z * pc.vp.z * w, w);\n"
    "    v_d0w = a_d0 * w;\n"
    "    v_d1w = a_d1 * w;\n"
    "    v_t0 = a_t0; v_t1 = a_t1; v_t2 = a_t2; v_t3 = a_t3;\n"
    "    v_lin = vec4(a_fog.x * w, w, 0.0, 0.0);\n"
    "    {\n"
    "        /* For a W-buffer (SET_CONTROL0 Z_PERSPECTIVE): z/w and 1/w, both\n"
    "         * linear in screen space; the fragment depth is their ratio. */\n"
    "        float zw = gl_Position.w != 0.0 ? 1.0 / gl_Position.w : 0.0;\n"
    "        v_lin.z = gl_Position.z * zw * zw;\n"
    "        v_lin.w = zw;\n"
    "    }\n"
    "}\n";

const char *nv2a_vk_vertex_source(void)
{
    return s_vs;
}

/* The NV2A vertex program interpreter (nv2a_vsh_interp.c, vsh_run_decoded and
 * vsh_finish) as a vertex shader: the program words and c[] arrive in the
 * binding-9 block, the sixteen inputs as attributes. The tail is s_vs: the
 * outputs are the same screen-space vertex the CPU path hands over. */
static const char *s_vs_prog =
    "#version 450\n"
    "layout(location = 0) in vec4 a_in[16];\n"
    "layout(push_constant) uniform P { vec4 vp; } pc;\n"
    "layout(set = 0, binding = 9, std140) uniform VSH {\n"
    "    vec4 c[192];\n"
    "    uvec4 prog[136];\n"
    "    vec4 p0;\n"      /* aa_sx, aa_sy, instruction count, fog enable */
    "    vec4 p1;\n"      /* fog mode, fog param 0, fog param 1 */
    "} U;\n"
    "layout(location = 0) out vec4 v_d0w;\n"
    "layout(location = 1) out vec4 v_d1w;\n"
    "layout(location = 2) out vec4 v_t0;\n"
    "layout(location = 3) out vec4 v_t1;\n"
    "layout(location = 4) out vec4 v_t2;\n"
    "layout(location = 5) out vec4 v_t3;\n"
    "layout(location = 6) out vec4 v_lin;\n"
    "vec4 vin[16];\n"
    "vec4 R[13];\n"          /* R0..R11, then oPos */
    "vec4 O[13];\n"
    "int a0;\n"
    "uint fld(uvec4 ins, int dw, int lo, int w) { return (ins[dw] >> uint(lo)) & ((1u << uint(w)) - 1u); }\n"
    "vec4 wm(vec4 d, vec4 s, uint m) {\n"
    /* Whole-vector selects, no component stores: xost refuses a vector
     * stored in part before it is stored whole. */
    "    return mix(d, s, bvec4((m & 8u) != 0u, (m & 4u) != 0u, (m & 2u) != 0u, (m & 1u) != 0u));\n"
    "}\n"
    "vec4 src(uvec4 ins, int which) {\n"
    "    uint neg, swz, mux, reg;\n"
    "    if (which == 0) { neg = fld(ins,1,8,1); swz = fld(ins,1,0,8); mux = fld(ins,2,26,2); reg = fld(ins,2,28,4); }\n"
    "    else if (which == 1) { neg = fld(ins,2,25,1); swz = fld(ins,2,17,8); mux = fld(ins,2,11,2); reg = fld(ins,2,13,4); }\n"
    "    else { neg = fld(ins,2,10,1); swz = fld(ins,2,2,8); mux = fld(ins,3,28,2); reg = (fld(ins,2,0,2) << 2) | fld(ins,3,30,2); }\n"
    "    vec4 s;\n"
    "    if (mux == 1u) s = R[reg <= 12u ? reg : 0u];\n"
    "    else if (mux == 2u) s = vin[fld(ins,1,9,4)];\n"
    "    else {\n"
    "        int ci = int(fld(ins,1,13,8));\n"
    "        if (fld(ins,3,1,1) != 0u) ci += a0;\n"
    "        if (ci < 0 || ci >= 192) ci = 0;\n"
    "        s = U.c[ci];\n"
    "    }\n"
    "    vec4 r = vec4(s[(swz >> 6) & 3u], s[(swz >> 4) & 3u], s[(swz >> 2) & 3u], s[swz & 3u]);\n"
    "    return neg != 0u ? -r : r;\n"
    "}\n"
    /* One return per function: xost (the Xbox 360's SPIR-V to Xenos compiler)
     * refuses functions that return from more than one place. */
    "vec4 mac(uint op, vec4 a, vec4 b, vec4 c) {\n"
    "    vec4 r = a;\n"
    "    if (op == 2u) r = a * b;\n"
    "    else if (op == 3u) r = a + c;\n"
    "    else if (op == 4u) r = a * b + c;\n"
    "    else if (op == 5u) r = vec4(dot(a.xyz, b.xyz));\n"
    "    else if (op == 6u) r = vec4(dot(a.xyz, b.xyz) + b.w);\n"
    "    else if (op == 7u) r = vec4(dot(a, b));\n"
    "    else if (op == 8u) r = vec4(1.0, a.y * b.y, a.z, b.w);\n"
    "    else if (op == 9u) r = mix(b, a, lessThan(a, b));\n"
    "    else if (op == 10u) r = mix(b, a, greaterThanEqual(a, b));\n"
    "    else if (op == 11u) r = vec4(lessThan(a, b));\n"
    "    else if (op == 12u) r = vec4(greaterThanEqual(a, b));\n"
    "    else if (op == 13u) a0 = int(floor(a.x + 0.001));\n"
    "    return r;\n"
    "}\n"
    "#define INF uintBitsToFloat(0x7F800000u)\n"
    "vec4 ilu(uint op, vec4 c) {\n"
    "    float x = c.x;\n"
    "    vec4 r = c;\n"
    "    if (op == 2u) r = vec4(x == 0.0 ? INF : 1.0 / x);\n"
    "    else if (op == 3u) {\n"
    "        float f = 1.0 / x;\n"
    "        if (abs(f) < 5.42101e-20) f = f < 0.0 ? -5.42101e-20 : 5.42101e-20;\n"
    "        if (abs(f) > 1.884467e19) f = f < 0.0 ? -1.884467e19 : 1.884467e19;\n"
    "        r = vec4(f);\n"
    "    }\n"
    "    else if (op == 4u) r = vec4(1.0 / sqrt(abs(x)));\n"
    "    else if (op == 5u) { float fl = floor(x); r = vec4(exp2(fl), x - fl, exp2(x), 1.0); }\n"
    "    else if (op == 6u) {\n"
    "        float ax = abs(x);\n"
    "        if (ax == 0.0) r = vec4(-INF, 1.0, -INF, 1.0);\n"
    "        else {\n"
    "            float e = floor(log2(ax));\n"
    "            r = vec4(e, ax / exp2(e), log2(ax), 1.0);\n"
    "        }\n"
    "    }\n"
    "    else if (op == 7u) {\n"
    "        float nl = max(c.x, 0.0), nh = max(c.y, 0.0);\n"
    "        float p = clamp(c.w, -127.9961, 127.9961);\n"
    "        float sp = nh > 0.0 ? pow(nh, p) : (p > 0.0 ? 0.0 : (p == 0.0 ? 1.0 : INF));\n"
    "        r = vec4(1.0, nl, c.x > 0.0 ? sp : 0.0, 1.0);\n"
    "    }\n"
    "    return r;\n"
    "}\n"
    "float fogf(float d) {\n"
    "    uint mode = uint(U.p1.x);\n"
    "    float px = U.p1.y, py = U.p1.z, f;\n"
    "    if (U.p0.w == 0.0) f = 1.0;\n"
    "    else if (isinf(d)) f = (mode == 0x801u || mode == 0x802u || mode == 0x803u) ? 0.0 : 1.0;\n"
    "    else {\n"
    "        if (mode == 0x800u || mode == 0x802u) f = px + exp2(d * py * 16.0) - 1.5;\n"
    "        else if (mode == 0x801u || mode == 0x803u) f = px + exp2(-d * d * py * py * 32.0) - 1.5;\n"
    "        else f = px + d * py - 1.0;\n"
    "        if (mode == 0x802u || mode == 0x803u || mode == 0x804u) f = abs(f);\n"
    "        if (isnan(f)) f = 1.0;\n"
    "    }\n"
    "    return clamp(f, 0.0, 1.0);\n"
    "}\n"
    "void main() {\n"
    "    for (int k = 0; k < 16; k++) vin[k] = a_in[k];\n"
    "    for (int k = 0; k < 13; k++) {\n"
    "        R[k] = vec4(0.0);\n"
    "        O[k] = (k == 3 || k == 4 || k >= 9) ? vec4(0.0, 0.0, 0.0, 1.0) : vec4(0.0);\n"
    "    }\n"
    "    a0 = 0;\n"
    "    int n = int(U.p0.z);\n"
    "    for (int i = 0; i < n; i++) {\n"
    "        uvec4 ins = U.prog[i];\n"
    "        uint m = fld(ins,1,21,4), il = fld(ins,1,25,3);\n"
    "        vec4 a = vec4(0.0), b = vec4(0.0), c = vec4(0.0);\n"
    "        if (m != 0u) a = src(ins, 0);\n"
    "        if (m == 2u || (m >= 4u && m <= 12u)) b = src(ins, 1);\n"
    "        if (m == 3u || m == 4u || il != 0u) c = src(ins, 2);\n"
    "        vec4 mr = vec4(0.0), ir = vec4(0.0);\n"
    "        if (m != 0u) mr = mac(m, a, b, c);\n"
    "        if (il != 0u) ir = ilu(il, c);\n"
    "        uint td = fld(ins,3,20,4);\n"
    "        uint mm = (m == 0u || m == 13u) ? 0u : fld(ins,3,24,4);\n"
    "        uint im = il == 0u ? 0u : fld(ins,3,16,4);\n"
    "        uint idst = m != 0u ? 1u : td;\n"
    "        if (mm != 0u && td <= 12u) R[td] = wm(R[td], mr, mm);\n"
    "        if (im != 0u && idst <= 12u) R[idst] = wm(R[idst], ir, im);\n"
    "        uint om = fld(ins,3,12,4);\n"
    "        if (om != 0u && fld(ins,3,11,1) != 0u) {\n"
    "            vec4 s = fld(ins,3,2,1) != 0u ? ir : mr;\n"
    "            uint oa = fld(ins,3,3,8);\n"
    "            if (oa == 0u) R[12] = wm(R[12], s, om);\n"
    "            else if (oa < 13u) O[oa] = wm(O[oa], s, om);\n"
    "        }\n"
    "        if (fld(ins,3,0,1) != 0u) break;\n"
    "    }\n"
    "    vec4 r12 = R[12];\n"
    "    float w = ((r12.w == 0.0 || isinf(r12.w)) && (floatBitsToUint(r12.w) >> 31) == 0u) ? 1.0 : r12.w;\n"
    "    vec4 pos = vec4(r12.x * U.p0.x, r12.y * U.p0.y, r12.z, w);\n"
    "    vec2 sp = pc.vp.w > 0.0 ? floor(pos.xy * pc.vp.w) / pc.vp.w : pos.xy;\n"
    "    gl_Position = vec4((sp.x * pc.vp.x - 1.0) * w,\n"
    "                       (sp.y * pc.vp.y - 1.0) * w,\n"
    "                       pos.z * pc.vp.z * w, w);\n"
    "    v_d0w = clamp(O[3], 0.0, 1.0) * w;\n"
    "    v_d1w = clamp(O[4], 0.0, 1.0) * w;\n"
    "    v_t0 = O[9]; v_t1 = O[10]; v_t2 = O[11]; v_t3 = O[12];\n"
    "    {\n"
    "        /* For a W-buffer (SET_CONTROL0 Z_PERSPECTIVE): z/w and 1/w, both\n"
    "         * linear in screen space; the fragment depth is their ratio. */\n"
    "        float zw = gl_Position.w != 0.0 ? 1.0 / gl_Position.w : 0.0;\n"
    "        v_lin = vec4(fogf(O[5].x) * w, w, gl_Position.z * zw * zw, zw);\n"
    "    }\n"
    "}\n";

const char *nv2a_vk_vertex_program_source(void)
{
    return s_vs_prog;
}

/* Register n as a GLSL vec4 (the register numbers of nv2a_combiner.c). */
static const char *reg(uint32_t n)
{
    static const char *names[16] = {
        "vec4(0.0)", "C0", "C1", "FOG", "V0", "V1", "vec4(0.0)", "vec4(0.0)",
        "T0", "T1", "T2", "T3", "R0", "R1", "SUM", "EF"
    };
    return names[n & 0xF];
}

/* A register that can be written (zero and the unused 6/7 cannot). */
static int writable(uint32_t n)
{
    n &= 0xF;
    return n != 0 && n != 6 && n != 7;
}

/* PS_INPUTMAPPING applied to `x` (nv2a_combiner.c map_in). */
static void map_in(Buf *b, const char *x, uint32_t byte)
{
    switch ((byte >> 5) & 7) {
    case 0:  emit(b, "max(%s, 0.0)", x); break;
    case 1:  emit(b, "(1.0 - clamp(%s, 0.0, 1.0))", x); break;
    case 2:  emit(b, "(2.0 * max(%s, 0.0) - 1.0)", x); break;
    case 3:  emit(b, "(-2.0 * max(%s, 0.0) + 1.0)", x); break;
    case 4:  emit(b, "(max(%s, 0.0) - 0.5)", x); break;
    case 5:  emit(b, "(-max(%s, 0.0) + 0.5)", x); break;
    case 6:  emit(b, "(%s)", x); break;
    default: emit(b, "(-(%s))", x); break;
    }
}

static void read_rgb(Buf *b, const char *dst, uint32_t byte)
{
    char x[48];
    snprintf(x, sizeof x, (byte & 0x10) ? "vec3(%s.a)" : "%s.rgb", reg(byte));
    emit(b, "        vec3 %s = ", dst);
    map_in(b, x, byte);
    emit(b, ";\n");
}

static void read_alpha(Buf *b, const char *dst, uint32_t byte)
{
    char x[48];
    snprintf(x, sizeof x, (byte & 0x10) ? "%s.a" : "%s.b", reg(byte));
    emit(b, "        float %s = ", dst);
    map_in(b, x, byte);
    emit(b, ";\n");
}

/* PS_COMBINEROUTPUT scale/bias then the clamp to [-1, 1]. */
static void map_out(Buf *b, const char *x, uint32_t mapping)
{
    const char *f;
    switch (mapping) {
    case 0x08: f = "clamp(%s - 0.5, -1.0, 1.0)"; break;
    case 0x10: f = "clamp(%s * 2.0, -1.0, 1.0)"; break;
    case 0x18: f = "clamp((%s - 0.5) * 2.0, -1.0, 1.0)"; break;
    case 0x20: f = "clamp(%s * 4.0, -1.0, 1.0)"; break;
    case 0x30: f = "clamp(%s * 0.5, -1.0, 1.0)"; break;
    default:   f = "clamp(%s, -1.0, 1.0)"; break;
    }
    emit(b, f, x);
}

/* A projective lookup into a depth texture is a shadow-map test on the NV2A:
 * the stored depth, in the depth buffer's own units, compared with r/q by
 * SET_SHADOW_DEPTH_FUNC, 1 where it passes and 0 where not (xemu psh.c).
 * PROJECT2D reads the depth itself. The texture holds depth normalised to
 * [0,1] as the depth buffer drew it, so it is scaled back to units first. */
static void stage_shadow(Buf *b, int st, uint32_t mode, int d24, uint32_t func)
{
    static const char *const ops[8] = { NULL, "<", "==", "<=", ">", "!=", ">=", NULL };

    emit(b, "    float q%d = v_t%d.w == 0.0 ? 1.0 : v_t%d.w;\n", st, st, st);
    emit(b, "    float D%d = texture(s%d, v_t%d.xy / q%d * u.tscale[%d].xy).r;\n",
         st, st, st, st, st);
    if (mode != 2) {
        emit(b, "    vec4 T%d = vec4(D%d);\n", st, st);
        return;
    }
    func &= 7;
    if (!ops[func]) {
        emit(b, "    vec4 T%d = vec4(%s);\n", st, func == 7 ? "1.0" : "0.0");
        return;
    }
    emit(b, "    vec4 T%d = vec4(D%d * %s %s v_t%d.z / q%d ? 1.0 : 0.0);\n",
         st, st, d24 ? "16777215.0" : "65535.0", ops[func], st, st);
}

static void stage_fetch(Buf *b, int st, uint32_t mode)
{
    switch (mode) {
    case 0:
        emit(b, "    vec4 T%d = vec4(0.0, 0.0, 0.0, 1.0);\n", st);
        break;
    case 1: case 2:                              /* PROJECT2D / 3D */
        emit(b, "    float q%d = v_t%d.w == 0.0 ? 1.0 : v_t%d.w;\n", st, st, st);
        emit(b, "    vec4 T%d = texture(s%d, v_t%d.xy / q%d * u.tscale[%d].xy);\n",
             st, st, st, st, st);
        break;
    case 3:
        /* ponytail: no cube maps yet; the CPU path's fallback for a stage
         * without six faces, the coordinate as 2D. */
        emit(b, "    vec4 T%d = texture(s%d, v_t%d.xy * u.tscale[%d].xy);\n",
             st, st, st, st);
        break;
    case 4:                                      /* PASSTHRU */
        emit(b, "    vec4 T%d = clamp(v_t%d, 0.0, 1.0);\n", st, st);
        break;
    default:
        /* ponytail: CLIPPLANE kills nothing yet, and the bump-env and
         * dot-product modes read zero, as the CPU path's do. */
        emit(b, "    vec4 T%d = vec4(0.0);\n", st);
        break;
    }
}

/* The texture-shader modes past plain lookups (xemu psh.c). A dot stage
 * dots its texture coordinate with the colour an earlier stage fetched --
 * the previous stage, or for stages 2 and 3 the one
 * SET_SHADER_OTHER_STAGE_INPUT names -- mapped to [-1,1] the way
 * SET_DOT_RGBMAPPING says; stage 3 then looks up with the three dots
 * (a normal), or reflects the eye vector about them. Normal-mapped
 * environment reflections are built from these. */
static int stage_input(const Nv2aVkShaderKey *k, int st)
{
    if (st == 2) return (int)(k->other_stage_input >> 16 & 1);
    if (st == 3) return (int)(k->other_stage_input >> 20 & 3);
    return st - 1;
}

static void dot_of(Buf *b, const Nv2aVkShaderKey *k, int st, const char *name)
{
    uint32_t m = st >= 1 ? (k->dot_mapping >> (4 * (st - 1))) & 7 : 0;
    emit(b, "    %s = dot(v_t%d.xyz, dm%u(T%d));\n", name, st,
         m > 4 ? 5u : m, stage_input(k, st));
}

static void stage_tex(Buf *b, const Nv2aVkShaderKey *k, int st, uint32_t mode)
{
    char nm[16];
    int in = stage_input(k, st > 0 ? st : 1);

    snprintf(nm, sizeof nm, "dot%d", st);
    switch (mode) {
    case 3:                                      /* CUBE_MAP */
        emit(b, "    vec4 T%d = texture(sc%d, v_t%d.xyz);\n", st, st, st);
        return;
    case 6: case 7:                              /* BUMPENVMAP(_LUM) */
        if (st == 0)
            break;
        /* du, dv: blue and green, the low bytes (D3D's V8U8 and
         * X8L8V8U8 put U lowest; xemu reads .bg), two's complement. */
        emit(b, "    vec2 ds%d = floor(T%d.bg * 255.0 + 0.5);\n", st, in);
        emit(b, "    ds%d = mix(ds%d, ds%d - 256.0, step(128.0, ds%d)) / 127.0;\n",
             st, st, st, st);
        emit(b, "    vec4 T%d = texture(s%d, v_t%d.xy * u.tscale[%d].xy + vec2("
                "dot(u.bump[%d].xz, ds%d), dot(u.bump[%d].yw, ds%d)));\n",
             st, st, st, st, st, st, st, st);
        if (mode == 7)
            /* L is the third byte (X8L8V8U8): red. */
            emit(b, "    T%d.rgb *= clamp(T%d.r * u.bumpls[%d].x + u.bumpls[%d].y, 0.0, 1.0);\n",
                 st, in, st, st);
        return;
    case 0x0F:                                   /* DEPENDENT_AR */
    case 0x10:                                   /* DEPENDENT_GB */
        if (st == 0)
            break;
        emit(b, "    vec4 T%d = texture(s%d, T%d.%s);\n", st, st, in,
             mode == 0x0F ? "ar" : "gb");
        return;
    case 0x11:                                   /* DOT_PRODUCT */
    case 0x0A:                                   /* DOT_ZW (no depth replace) */
        if (st == 0)
            break;
        dot_of(b, k, st, nm);
        emit(b, "    vec4 T%d = vec4(0.0);\n", st);
        return;
    case 0x09:                                   /* DOT_ST */
        if (st < 2)
            break;
        dot_of(b, k, st, nm);
        emit(b, "    vec4 T%d = texture(s%d, vec2(dot%d, dot%d) * u.tscale[%d].xy);\n",
             st, st, st - 1, st, st);
        return;
    case 0x0B:                                   /* DOT_RFLCT_DIFF (stage 2) */
        if (st != 2)
            break;
        dot_of(b, k, 2, nm);
        dot_of(b, k, 3, "dot3d");
        emit(b, "    vec4 T2 = texture(sc2, vec3(dot1, dot2, dot3d));\n");
        return;
    case 0x0C:                                   /* DOT_RFLCT_SPEC */
    case 0x12:                                   /* DOT_RFLCT_SPEC_CONST */
        if (st != 3)
            break;
        dot_of(b, k, 3, nm);
        emit(b, "    vec3 n3 = vec3(dot1, dot2, dot3);\n");
        if (mode == 0x12)
            emit(b, "    vec3 e3 = u.eye.xyz;\n");
        else
            emit(b, "    vec3 e3 = vec3(v_t1.w, v_t2.w, v_t3.w);\n");
        emit(b, "    float nn3 = dot(n3, n3);\n");
        emit(b, "    vec3 r3 = nn3 > 0.0 ? 2.0 * n3 * dot(n3, e3) / nn3 - e3 : e3;\n");
        emit(b, "    vec4 T3 = texture(sc3, r3);\n");
        return;
    case 0x0E:                                   /* DOT_STR_CUBE */
    case 0x0D:                                   /* DOT_STR_3D: no 3D textures */
        if (st != 3)
            break;
        dot_of(b, k, 3, nm);
        if (mode == 0x0E)
            emit(b, "    vec4 T3 = texture(sc3, vec3(dot1, dot2, dot3));\n");
        else
            emit(b, "    vec4 T3 = texture(s3, vec2(dot1, dot2));\n");
        return;
    default:
        break;
    }
    stage_fetch(b, st, mode);
}

static void alpha_test(Buf *b, uint32_t func)
{
    const char *op;
    switch (func) {
    case 0:     return;
    case 0x200: emit(b, "    discard;\n"); return;
    case 0x201: op = "<";  break;
    case 0x202: op = "=="; break;
    case 0x203: op = "<="; break;
    case 0x204: op = ">";  break;
    case 0x205: op = "!="; break;
    case 0x206: op = ">="; break;
    default:    return;                          /* ALWAYS */
    }
    emit(b, "    float a8 = floor(o.a * 255.0 + 0.5);\n");
    emit(b, "    if (!(a8 %s u.misc.x)) discard;\n", op);
}

char *nv2a_vk_gen_fragment(const Nv2aVkShaderKey *k)
{
    Buf b = {0};
    uint32_t n = k->control & 0xFF, flags = k->control >> 8, s;
    int st;

    emit(&b,
         "#version 450\n"
         "layout(location = 0) in vec4 v_d0w;\n"
         "layout(location = 1) in vec4 v_d1w;\n"
         "layout(location = 2) in vec4 v_t0;\n"
         "layout(location = 3) in vec4 v_t1;\n"
         "layout(location = 4) in vec4 v_t2;\n"
         "layout(location = 5) in vec4 v_t3;\n"
         "layout(location = 6) in vec4 v_lin;\n"
         "layout(location = 0) out vec4 o_color;\n"
         "layout(set = 0, binding = 0) uniform sampler2D s0;\n"
         "layout(set = 0, binding = 1) uniform sampler2D s1;\n"
         "layout(set = 0, binding = 2) uniform sampler2D s2;\n"
         "layout(set = 0, binding = 3) uniform sampler2D s3;\n"
         "layout(set = 0, binding = 5) uniform samplerCube sc0;\n"
         "layout(set = 0, binding = 6) uniform samplerCube sc1;\n"
         "layout(set = 0, binding = 7) uniform samplerCube sc2;\n"
         "layout(set = 0, binding = 8) uniform samplerCube sc3;\n"
         "layout(set = 0, binding = 4, std140) uniform U {\n"
         "    vec4 c0[8]; vec4 c1[8]; vec4 fc0; vec4 fc1; vec4 fog;\n"
         "    vec4 tscale[4]; vec4 misc;\n"
         "    vec4 bump[4]; vec4 bumpls[4]; vec4 eye;\n"
         "} u;\n"
         /* SET_DOT_RGBMAPPING: 0 as is; 1 D3D signed, biased with 0x80 as
          * 0 (Morrowind's water normal map: z 0xFB, x and y 0x7E); 2 GL
          * signed, 2x-1; 3 NV signed, two's complement. 4 HILO as GL;
          * 5-7 HILO hemisphere, z rebuilt from x and y. */
         "vec3 sb(vec4 c) { vec3 v = floor(c.rgb * 255.0 + 0.5);\n"
         "    return mix(v, v - 256.0, step(128.0, v)); }\n"
         "vec3 dm0(vec4 c) { return c.rgb; }\n"
         "vec3 dm1(vec4 c) { return (floor(c.rgb * 255.0 + 0.5) - 128.0) / 127.0; }\n"
         "vec3 dm2(vec4 c) { return c.rgb * 2.0 - 1.0; }\n"
         "vec3 dm3(vec4 c) { return sb(c) / 127.0; }\n"
         "vec3 dm4(vec4 c) { return c.rgb * 2.0 - 1.0; }\n"
         "vec3 dm5(vec4 c) { vec2 v = c.rg * 2.0 - 1.0;\n"
         "    return vec3(v, sqrt(max(0.0, 1.0 - dot(v, v)))); }\n"
         "void main() {\n"
         "    float iw = 1.0 / v_lin.y;\n"
         "    vec4 V0 = v_d0w * iw;\n"
         "    vec4 V1 = v_d1w * iw;\n"
         "    vec4 o;\n");
    if (k->wbuffer)
        /* W-buffer: the hardware stores eye distance, interpolated
         * perspective-correct -- not z/w, linear across the screen, as the
         * rasteriser would. A title's z is w times a constant there, so the
         * linear form put a large triangle's middle (a floor, a counter)
         * at the wrong depth against small ones: hands through the counter.
         * 1/w <= 0 is behind the eye, clipped before any fragment: the far
         * plane stands in. Not gl_FragCoord.z, which the 360's shader
         * compiler (xost) refuses: its pixel parameters hold no depth, and
         * every W-buffer draw (Morrowind's world) was dropped. */
        emit(&b, "    gl_FragDepth = v_lin.w > 0.0 ? clamp(v_lin.z / v_lin.w, 0.0, 1.0)\n"
                 "                                 : 1.0;\n");

    if (!k->has_rc) {
        if (k->tex0) {
            stage_fetch(&b, 0, 1);
            emit(&b, "    o = clamp(V0 * T0, 0.0, 1.0);\n");
        } else {
            emit(&b, "    o = clamp(V0, 0.0, 1.0);\n");
        }
        alpha_test(&b, k->alpha_func);
        emit(&b, "    o_color = o;\n}\n");
        return b.p;
    }

    emit(&b, "    vec4 FOG = vec4(u.fog.rgb, v_lin.x * iw);\n");
    /* Every dot-stage result, declared once: a later stage reads earlier
     * ones, which a malformed program may not have computed. */
    emit(&b, "    float dot1 = 0.0, dot2 = 0.0, dot3 = 0.0, dot3d = 0.0;\n");
    for (st = 0; st < 4; st++)
    {
        uint32_t mode = (k->stage_modes >> (st * 5)) & 0x1F;
        if ((k->shadow_stages >> st & 1) && (mode == 1 || mode == 2))
            stage_shadow(&b, st, mode, k->shadow_d24 >> st & 1, k->shadow_func);
        else
            stage_tex(&b, k, st, mode);
    }
    emit(&b, "    vec4 C0 = vec4(0.0), C1 = vec4(0.0);\n");
    emit(&b, "    vec4 R1 = vec4(0.0), SUM = vec4(0.0), EF = vec4(0.0);\n");
    /* r0.a starts as texture 0's alpha, or 1 with stage 0 off (psh.c). */
    emit(&b, "    vec4 R0 = vec4(0.0, 0.0, 0.0, %s);\n",
         (k->stage_modes & 0x1F) ? "T0.a" : "1.0");

    if (n > 8)
        n = 8;
    for (s = 0; s < n; s++) {
        uint32_t icw = k->color_icw[s], ocw = k->color_ocw[s];
        uint32_t aicw = k->alpha_icw[s], aocw = k->alpha_ocw[s];
        uint32_t fl = ocw >> 12, afl = aocw >> 12;

        emit(&b, "    {   /* stage %u */\n", s);
        emit(&b, "        C0 = u.c0[%u]; C1 = u.c1[%u];\n",
             (flags & 0x010) ? s : 0, (flags & 0x100) ? s : 0);
        if ((fl & 4) || (afl & 4)) {
            if (flags & 1)
                emit(&b, "        bool mux = R0.a >= 0.5;\n");
            else
                emit(&b, "        bool mux = mod(abs(trunc(R0.a * 255.0)), 2.0) >= 0.5;\n");
        }
        read_rgb(&b, "A", icw >> 24);  read_rgb(&b, "B", icw >> 16);
        read_rgb(&b, "C", icw >> 8);   read_rgb(&b, "D", icw);
        read_alpha(&b, "aA", aicw >> 24); read_alpha(&b, "aB", aicw >> 16);
        read_alpha(&b, "aC", aicw >> 8);  read_alpha(&b, "aD", aicw);

        emit(&b, "        vec3 pab = %s;\n", (fl & 2) ? "vec3(dot(A, B))" : "A * B");
        emit(&b, "        vec3 pcd = %s;\n", (fl & 1) ? "vec3(dot(C, D))" : "C * D");
        emit(&b, "        vec3 sum = %s;\n",
             (fl & 4) ? "mux ? pcd : pab" : "pab + pcd");
        emit(&b, "        vec3 ab = ");  map_out(&b, "pab", fl & 0x38);  emit(&b, ";\n");
        emit(&b, "        vec3 cd = ");  map_out(&b, "pcd", fl & 0x38);  emit(&b, ";\n");
        emit(&b, "        vec3 ms = ");  map_out(&b, "sum", fl & 0x38);  emit(&b, ";\n");
        emit(&b, "        float apab = aA * aB, apcd = aC * aD;\n");
        emit(&b, "        float asum = %s;\n",
             (afl & 4) ? "mux ? apcd : apab" : "apab + apcd");
        emit(&b, "        float aab = ");  map_out(&b, "apab", afl & 0x38); emit(&b, ";\n");
        emit(&b, "        float acd = ");  map_out(&b, "apcd", afl & 0x38); emit(&b, ";\n");
        emit(&b, "        float ams = ");  map_out(&b, "asum", afl & 0x38); emit(&b, ";\n");

        /* RGB destinations; blue-to-alpha also writes the destination's .a. */
        if (writable(ocw >> 4)) {
            emit(&b, "        %s.rgb = ab;\n", reg(ocw >> 4));
            if (fl & 0x80)
                emit(&b, "        %s.a = ab.b;\n", reg(ocw >> 4));
        }
        if (writable(ocw)) {
            emit(&b, "        %s.rgb = cd;\n", reg(ocw));
            if (fl & 0x40)
                emit(&b, "        %s.a = cd.b;\n", reg(ocw));
        }
        if (writable(ocw >> 8))
            emit(&b, "        %s.rgb = ms;\n", reg(ocw >> 8));
        if (writable(aocw >> 4)) emit(&b, "        %s.a = aab;\n", reg(aocw >> 4));
        if (writable(aocw))      emit(&b, "        %s.a = acd;\n", reg(aocw));
        if (writable(aocw >> 8)) emit(&b, "        %s.a = ams;\n", reg(aocw >> 8));
        emit(&b, "    }\n");
    }

    if (k->final0 || k->final1) {
        uint32_t f0 = k->final0, f1 = k->final1, ff = f1 & 0xFF;

        emit(&b, "    {   /* final combiner */\n");
        emit(&b, "        C0 = u.fc0; C1 = u.fc1;\n");
        emit(&b, "        vec3 sa = %s, sb = %s;\n",
             (ff & 0x40) ? "1.0 - V1.rgb" : "V1.rgb",
             (ff & 0x20) ? "1.0 - R0.rgb" : "R0.rgb");
        emit(&b, "        SUM = vec4(%s, 0.0);\n",
             (ff & 0x80) ? "clamp(sa + sb, 0.0, 1.0)" : "sa + sb");
        read_rgb(&b, "E", f1 >> 24);
        read_rgb(&b, "F", f1 >> 16);
        emit(&b, "        EF = vec4(E * F, 0.0);\n");
        read_rgb(&b, "A", f0 >> 24); read_rgb(&b, "B", f0 >> 16);
        read_rgb(&b, "C", f0 >> 8);  read_rgb(&b, "D", f0);
        read_alpha(&b, "G", f1 >> 8);
        emit(&b, "        o = vec4(D + C * (1.0 - A) + B * A, G);\n");
        emit(&b, "    }\n");
    } else {
        emit(&b, "    o = R0;\n");
    }
    emit(&b, "    o = clamp(o, 0.0, 1.0);\n");
    alpha_test(&b, k->alpha_func);
    /* Debug views for texture-shader batches (RECOMP_VK_DBG): alpha 0 so
     * a blend of 1 - src alpha shows them as they are. */
    if (k->has_rc && k->stage_modes) {
        if (k->dbg & 32)  emit(&b, "    o = vec4(o.aaa, 0.0);\n");
        if (k->dbg & 64)  emit(&b, "    o = vec4(T0.rgb, 0.0);\n");
        if (k->dbg & 128) emit(&b, "    o = vec4(T3.rgb, 0.0);\n");
        if (k->dbg & 256) emit(&b, "    o = vec4(V0.rgb, 0.0);\n");
        if (k->dbg & 512) emit(&b, "    o = vec4(T0.aaa, 0.0);\n");
    }
    emit(&b, "    o_color = o;\n}\n");
    return b.p;
}

uint32_t *nv2a_vk_compile(const char *src, int stage, size_t *nwords)
{
    static int inited;
    glslang_stage_t gst = stage == 2 ? GLSLANG_STAGE_COMPUTE
                        : stage ? GLSLANG_STAGE_FRAGMENT : GLSLANG_STAGE_VERTEX;   /* 0 vertex, 1 fragment, 2 compute */
    glslang_input_t in;
    glslang_shader_t *sh;
    glslang_program_t *pr;
    uint32_t *words = NULL;

    if (!inited) {
        glslang_initialize_process();
        inited = 1;
    }
    memset(&in, 0, sizeof in);
    in.language = GLSLANG_SOURCE_GLSL;
    in.stage = gst;
    in.client = GLSLANG_CLIENT_VULKAN;
    in.client_version = GLSLANG_TARGET_VULKAN_1_0;
    in.target_language = GLSLANG_TARGET_SPV;
    in.target_language_version = GLSLANG_TARGET_SPV_1_0;
    in.code = src;
    in.default_version = 450;
    in.default_profile = GLSLANG_NO_PROFILE;
    in.messages = GLSLANG_MSG_DEFAULT_BIT;
    in.resource = glslang_default_resource();

    sh = glslang_shader_create(&in);
    if (!sh)
        return NULL;
    if (!glslang_shader_preprocess(sh, &in) || !glslang_shader_parse(sh, &in)) {
        fprintf(stderr, "[nv2a-vk] shader: %s\n%s\n",
                glslang_shader_get_info_log(sh), src);
        glslang_shader_delete(sh);
        return NULL;
    }
    pr = glslang_program_create();
    glslang_program_add_shader(pr, sh);
    if (!glslang_program_link(pr, GLSLANG_MSG_SPV_RULES_BIT | GLSLANG_MSG_VULKAN_RULES_BIT)) {
        fprintf(stderr, "[nv2a-vk] link: %s\n", glslang_program_get_info_log(pr));
    } else {
        size_t n;
        glslang_program_SPIRV_generate(pr, gst);
        n = glslang_program_SPIRV_get_size(pr);
        words = (uint32_t *)malloc(n * sizeof *words);
        if (words) {
            glslang_program_SPIRV_get(pr, words);
            *nwords = n;
        }
    }
    glslang_program_delete(pr);
    glslang_shader_delete(sh);
    return words;
}
