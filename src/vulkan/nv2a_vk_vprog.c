/* NV2A vertex programs translated to GLSL, one shader per program (Xbox 360).
 *
 * The other back ends run every program through one interpreter shader
 * (nv2a_vk_shader.c s_vs_prog), the program words in its block. The 360's
 * compiler (xost) can't take that shader: a Xenos vertex shader has 256
 * constant registers, and c[192] with the 136-instruction program is 330; and
 * xost has no stores into, or run-time reads of, local arrays (the register
 * file R[] and the outputs O[]). Here each program becomes straight-line code
 * instead: its registers, swizzles, masks and operations fixed, so only c[]
 * and the aa/fog block rows are constants. Semantics are the interpreter's
 * (nv2a_vsh_interp.c), instruction by instruction: sources read before the
 * writes, the MAC write, then the ILU's, then the output's; R12 is oPos.
 *
 * Built for the 360 only (__XSDK__); NV2A_VPROG_PC_TEST also builds it into
 * a PC test build, and NV2A_VPROG_TEST alone (tmp/xostcheck). */
#if defined(__XSDK__) || defined(NV2A_VPROG_TEST) || defined(NV2A_VPROG_PC_TEST)
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    char *p;
    size_t n, cap;
    int over;
} Out;

static void put(Out *o, const char *fmt, ...)
{
    va_list ap;
    int k;
    if (o->over)
        return;
    va_start(ap, fmt);
    k = vsnprintf(o->p + o->n, o->cap - o->n, fmt, ap);
    va_end(ap);
    if (k < 0 || (size_t)k >= o->cap - o->n)
        o->over = 1;
    else
        o->n += (size_t)k;
}

static uint32_t fld(const uint32_t *ins, int dw, int lo, int w)
{
    return (ins[dw] >> lo) & ((1u << w) - 1u);
}

/* The head: the interpreter's outputs, so pipelines and the vertex layout
 * stay the same; the inputs, one variable each, follow it (nv2a_vk_vprog_glsl). The block is the interpreter's without the
 * program (Nv2aVkVprogUniforms): xost places a whole block in constant
 * registers, read or not, and with prog[] p0/p1 would be past 256. */
static const char s_head[] =
    "#version 450\n"
    "layout(push_constant) uniform P { vec4 vp; } pc;\n"
    "layout(set = 0, binding = 9, std140) uniform VSH {\n"
    "    vec4 c[192];\n"
    "    vec4 p0;\n"
    "    vec4 p1;\n"
    "} U;\n"
    "layout(location = 0) out vec4 v_d0w;\n"
    "layout(location = 1) out vec4 v_d1w;\n"
    "layout(location = 2) out vec4 v_t0;\n"
    "layout(location = 3) out vec4 v_t1;\n"
    "layout(location = 4) out vec4 v_t2;\n"
    "layout(location = 5) out vec4 v_t3;\n"
    "layout(location = 6) out vec4 v_lin;\n"
    /* No bitcasts or integer selects in xost: infinity as the largest
     * float's overflow, and a constant's index fixed here (out of range is
     * c[0], as the interpreter's) or, relative to a0, the hardware's. */
    "const float INF = 3.4e38 * 10.0;\n"
    "vec4 i_rcp(vec4 c) { float x = c.x; return vec4(x == 0.0 ? INF : 1.0 / x); }\n"
    "vec4 i_rcc(vec4 c) {\n"
    "    float f = 1.0 / c.x;\n"
    "    if (abs(f) < 5.42101e-20) f = f < 0.0 ? -5.42101e-20 : 5.42101e-20;\n"
    "    if (abs(f) > 1.884467e19) f = f < 0.0 ? -1.884467e19 : 1.884467e19;\n"
    "    return vec4(f);\n"
    "}\n"
    "vec4 i_rsq(vec4 c) { return vec4(1.0 / sqrt(abs(c.x))); }\n"
    "vec4 i_exp(vec4 c) { float x = c.x, fl = floor(x); return vec4(exp2(fl), x - fl, exp2(x), 1.0); }\n"
    "vec4 i_log(vec4 c) {\n"
    "    float ax = abs(c.x);\n"
    "    float e = floor(log2(ax));\n"
    "    vec4 r = vec4(e, ax / exp2(e), log2(ax), 1.0);\n"
    "    return ax == 0.0 ? vec4(-INF, 1.0, -INF, 1.0) : r;\n"
    "}\n"
    "vec4 i_lit(vec4 c) {\n"
    "    float nl = max(c.x, 0.0), nh = max(c.y, 0.0);\n"
    "    float p = clamp(c.w, -127.9961, 127.9961);\n"
    "    float sp = nh > 0.0 ? pow(nh, p) : (p > 0.0 ? 0.0 : (p == 0.0 ? 1.0 : INF));\n"
    "    return vec4(1.0, nl, c.x > 0.0 ? sp : 0.0, 1.0);\n"
    "}\n"
    "float fogf(float d) {\n"
    "    float mode = U.p1.x;\n"   /* 0x800.. as a float: xost has no float to uint */
    "    float px = U.p1.y, py = U.p1.z, f;\n"
    "    if (U.p0.w == 0.0) f = 1.0;\n"
    "    else if (abs(d) == INF) f = (mode == 2049.0 || mode == 2050.0 || mode == 2051.0) ? 0.0 : 1.0;\n"
    "    else {\n"
    "        if (mode == 2048.0 || mode == 2050.0) f = px + exp2(d * py * 16.0) - 1.5;\n"
    "        else if (mode == 2049.0 || mode == 2051.0) f = px + exp2(-d * d * py * py * 32.0) - 1.5;\n"
    "        else f = px + d * py - 1.0;\n"
    "        if (mode == 2050.0 || mode == 2051.0 || mode == 2052.0) f = abs(f);\n"
    "        if (f != f) f = 1.0;\n"
    "    }\n"
    "    return clamp(f, 0.0, 1.0);\n"
    "}\n"
    "void main() {\n";

/* The tail: the interpreter's, from R12 and the outputs. */
static const char s_tail[] =
    /* w 0 or +inf reads as 1 (the interpreter also keeps a -0 w; no
     * bitcasts here to tell it from +0). */
    "    float w = (R12.w == 0.0 || R12.w == INF) ? 1.0 : R12.w;\n"
    "    vec4 pos = vec4(R12.x * U.p0.x, R12.y * U.p0.y, R12.z, w);\n"
    "    vec2 sp = pc.vp.w > 0.0 ? floor(pos.xy * pc.vp.w) / pc.vp.w : pos.xy;\n"
    "    gl_Position = vec4((sp.x * pc.vp.x - 1.0) * w,\n"
    "                       (sp.y * pc.vp.y - 1.0) * w,\n"
    "                       pos.z * pc.vp.z * w, w);\n"
    "    v_d0w = clamp(O3, 0.0, 1.0) * w;\n"
    "    v_d1w = clamp(O4, 0.0, 1.0) * w;\n"
    "    v_t0 = O9; v_t1 = O10; v_t2 = O11; v_t3 = O12;\n"
    "    v_lin = vec4(fogf(O5.x) * w, w, w * pc.vp.z, w);\n"
    "}\n";

/* The outputs the tail reads; a write to any other goes nowhere, as in the
 * interpreter, whose O[] the tail never reads past these. */
static int kept_output(uint32_t oa)
{
    return oa == 3 || oa == 4 || oa == 5 || (oa >= 9 && oa <= 12);
}

/* A source operand, swizzled and negated. */
static void source(Out *o, const uint32_t *ins, int which)
{
    static const char comp[] = "xyzw";
    uint32_t neg, swz, mux, reg;
    if (which == 0) {
        neg = fld(ins, 1, 8, 1); swz = fld(ins, 1, 0, 8); mux = fld(ins, 2, 26, 2); reg = fld(ins, 2, 28, 4);
    } else if (which == 1) {
        neg = fld(ins, 2, 25, 1); swz = fld(ins, 2, 17, 8); mux = fld(ins, 2, 11, 2); reg = fld(ins, 2, 13, 4);
    } else {
        neg = fld(ins, 2, 10, 1); swz = fld(ins, 2, 2, 8); mux = fld(ins, 3, 28, 2);
        reg = (fld(ins, 2, 0, 2) << 2) | fld(ins, 3, 30, 2);
    }
    put(o, "%s", neg ? "-" : "");
    if (mux == 1)
        put(o, "R%u", reg <= 12 ? reg : 0);
    else if (mux == 2)
        put(o, "V%u", fld(ins, 1, 9, 4));
    else if (fld(ins, 3, 1, 1))
        put(o, "U.c[%u + a0]", fld(ins, 1, 13, 8));
    else
        put(o, "U.c[%u]", fld(ins, 1, 13, 8) < 192 ? fld(ins, 1, 13, 8) : 0);
    put(o, ".%c%c%c%c", comp[(swz >> 6) & 3], comp[(swz >> 4) & 3], comp[(swz >> 2) & 3], comp[swz & 3]);
}

/* dst = s under write mask m (x 8, y 4, z 2, w 1): a whole-vector select,
 * xost taking no stores into part of a vector it holds as a value. */
static void masked(Out *o, const char *dst, const char *s, uint32_t m)
{
    if (m == 15)
        put(o, "        %s = %s;\n", dst, s);
    else if (m)
        put(o, "        %s = mix(%s, %s, bvec4(%s, %s, %s, %s));\n", dst, dst, s,
            m & 8 ? "true" : "false", m & 4 ? "true" : "false",
            m & 2 ? "true" : "false", m & 1 ? "true" : "false");
}

static const char *const s_mac[] = {
    NULL,                                       /* 0 NOP */
    "a",                                        /* 1 MOV */
    "a * b",                                    /* 2 MUL */
    "a + c",                                    /* 3 ADD */
    "a * b + c",                                /* 4 MAD */
    "vec4(dot(a.xyz, b.xyz))",                  /* 5 DP3 */
    "vec4(dot(a.xyz, b.xyz) + b.w)",            /* 6 DPH */
    "vec4(dot(a, b))",                          /* 7 DP4 */
    "vec4(1.0, a.y * b.y, a.z, b.w)",           /* 8 DST */
    "mix(b, a, lessThan(a, b))",                /* 9 MIN */
    "mix(b, a, greaterThanEqual(a, b))",        /* 10 MAX */
    "vec4(lessThan(a, b))",                     /* 11 SLT */
    "vec4(greaterThanEqual(a, b))",             /* 12 SGE */
    "a",                                        /* 13 ARL */
    "a", "a",                                   /* 14, 15: as the interpreter's default */
};

static const char *const s_ilu[] = {
    NULL, "c", "i_rcp(c)", "i_rcc(c)", "i_rsq(c)", "i_exp(c)", "i_log(c)", "i_lit(c)",
};

/* The inputs the program reads: each one fetched holds a register for the
 * whole shader, and a program reads a few of the sixteen. */
static uint32_t inputs_read(const uint32_t (*prog)[4], uint32_t ninstr)
{
    uint32_t i, used = 0;
    for (i = 0; i < ninstr; i++) {
        const uint32_t *ins = prog[i];
        uint32_t m = fld(ins, 1, 21, 4), il = fld(ins, 1, 25, 3);
        int reads_v = (m != 0 && fld(ins, 2, 26, 2) == 2)
                   || ((m == 2 || (m >= 4 && m <= 12)) && fld(ins, 2, 11, 2) == 2)
                   || ((m == 3 || m == 4 || il != 0) && fld(ins, 3, 28, 2) == 2);
        if (reads_v)
            used |= 1u << fld(ins, 1, 9, 4);
        if (fld(ins, 3, 0, 1))
            break;
    }
    return used;
}

int nv2a_vk_vprog_glsl(const uint32_t (*prog)[4], uint32_t ninstr, char *buf, size_t cap)
{
    Out o = { buf, 0, cap, 0 };
    uint32_t i, k, used = inputs_read(prog, ninstr);

    /* One input variable per attribute: xost gives a vertex input one fetch,
     * from its location, and doesn't split an array (the interpreter's
     * a_in[16] fetched nothing usable on the 360). */
    put(&o, "%.*s", (int)(strstr(s_head, "void main() {\n") - s_head), s_head);
    for (k = 0; k < 16; k++)
        if (used & (1u << k))
            put(&o, "layout(location = %u) in vec4 a_in%u;\n", k, k);
    put(&o, "void main() {\n");
    for (k = 0; k < 16; k++)
        if (used & (1u << k))
            put(&o, "    vec4 V%u = a_in%u;\n", k, k);
    for (k = 0; k < 13; k++)
        put(&o, "    vec4 R%u = vec4(0.0);\n", k);
    for (k = 0; k < 13; k++)
        if (kept_output(k))
            put(&o, "    vec4 O%u = %s;\n", k, k == 5 ? "vec4(0.0)" : "vec4(0.0, 0.0, 0.0, 1.0)");
    put(&o, "    int a0 = 0;\n");
    for (i = 0; i < ninstr; i++) {
        const uint32_t *ins = prog[i];
        uint32_t m = fld(ins, 1, 21, 4), il = fld(ins, 1, 25, 3);
        uint32_t td = fld(ins, 3, 20, 4);
        uint32_t mm = (m == 0 || m == 13) ? 0 : fld(ins, 3, 24, 4);
        uint32_t im = il == 0 ? 0 : fld(ins, 3, 16, 4);
        uint32_t idst = m != 0 ? 1 : td;
        uint32_t om = fld(ins, 3, 11, 1) ? fld(ins, 3, 12, 4) : 0;
        uint32_t oa = fld(ins, 3, 3, 8);
        int need_b = m == 2 || (m >= 4 && m <= 12);
        int need_c = m == 3 || m == 4 || il != 0;
        char dst[8];

        put(&o, "    { /* %u: %08X %08X %08X */\n", i, ins[1], ins[2], ins[3]);
        put(&o, "        vec4 a = ");
        if (m != 0) source(&o, ins, 0); else put(&o, "vec4(0.0)");
        put(&o, ";\n        vec4 b = ");
        if (need_b) source(&o, ins, 1); else put(&o, "vec4(0.0)");
        put(&o, ";\n        vec4 c = ");
        if (need_c) source(&o, ins, 2); else put(&o, "vec4(0.0)");
        put(&o, ";\n        vec4 mr = %s;\n", m ? s_mac[m] : "vec4(0.0)");
        put(&o, "        vec4 ir = %s;\n", il ? s_ilu[il] : "vec4(0.0)");
        if (m == 13)
            put(&o, "        a0 = int(floor(a.x + 0.001));\n");
        if (mm && td <= 12) {
            snprintf(dst, sizeof dst, "R%u", td);
            masked(&o, dst, "mr", mm);
        }
        if (im && idst <= 12) {
            snprintf(dst, sizeof dst, "R%u", idst);
            masked(&o, dst, "ir", im);
        }
        if (om) {
            const char *s = fld(ins, 3, 2, 1) ? "ir" : "mr";
            if (oa == 0)
                masked(&o, "R12", s, om);
            else if (oa < 13 && kept_output(oa)) {
                snprintf(dst, sizeof dst, "O%u", oa);
                masked(&o, dst, s, om);
            }
        }
        put(&o, "    }\n");
        if (fld(ins, 3, 0, 1))
            break;
    }
    put(&o, "%s", s_tail);
    return o.over ? -1 : (int)o.n;
}
#endif
