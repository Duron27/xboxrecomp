#include "../kernel/xbox_va.h"
/*
 * MCPX APU GP/EP: the two DSP56300s run for real, on whatever engine
 * apu_dsp_core.h was built with. Glue around the core: the DSP's DMA unit,
 * the scatter-gather scratch and FIFO memory, reset and bootstrap, and the
 * per-frame run. Derived from xemu's hw/xbox/mcpx/apu/dsp/dsp_dma.c and
 * gp_ep.c (both LGPL-2+); none of xemu's GPL DSP core is used.
 *
 * Copyright (c) 2015 espes
 * Copyright (c) 2020-2025 Matt Borgerson
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * What differs from xemu, and why:
 *
 * - The GP and EP windows (APU + 0x30000 / + 0x50000) are not trapped here:
 *   they are plain guest RAM, because titles fill them with rep movsd. So
 *   the core's X/Y/P memory IS that RAM (apu_dsp_core.h regions point into
 *   it), and GPRST/EPRST are read from it each frame instead of arriving as
 *   register writes. Reset and bootstrap are edges seen by that poll.
 * - Asserts on what a title programs became logged refusals: a bad DMA block
 *   stops that DMA, not the emulator.
 * - The run loop has a cycle cap: firmware that never halts costs one
 *   frame's cap, not the APU thread.
 */
#include "apu_state.h"
#include "apu_dsp_core.h"
#include "fpconv.h"

#include <stdlib.h>
#include <string.h>

#define APU_WIN_GP_VA 0xFE830000u
#define APU_WIN_EP_VA 0xFE850000u
#define WIN_X     0x0000u
#define WIN_MIX   0x5000u     /* GP mix buffer: DSP X:$1400, also X:$C00 */
#define WIN_Y     0x6000u
#define WIN_P     0xA000u
#define WIN_RST   0xFFFCu
#define RST_RUN   (NV_PAPU_GPRST_GPRST | NV_PAPU_GPRST_GPDSPRST)

#define INT_START_FRAME (1u << 1)
#define INT_DMA_EOL     (1u << 7)

#define DMA_CTL_ACTION     0x7u
#define DMA_CTL_FROZEN     (1u << 3)
#define DMA_CTL_RUNNING    (1u << 4)
#define DMA_CTL_STOPPED    (1u << 5)
#define NODE_PTR_VAL       0x3fffu
#define NODE_PTR_EOL       (1u << 14)

/* A frame is 32 samples at 48 kHz, 0.67 ms; the GP is clocked near 160 MHz,
 * so ~100k cycles a frame. Forty times that is a program that lost its way. */
#define FRAME_CYCLE_CAP 4000000

typedef struct ApuDsp {
    MCPXAPUState *d;
    ApuDspCore *core;
    const char *name;
    bool is_gp;
    uint8_t *win;              /* the guest window, host address */
    uint32_t rst_seen;         /* GPRST/EPRST at the last poll */
    bool needs_boot;           /* held in reset since the last bootstrap */
    uint32_t interrupts;
    /* DMA unit */
    uint32_t dma_config, dma_control, dma_start, dma_next;
    bool dma_eol;
    uint32_t dma_reads;        /* RUNNING -> STOPPED after 3 control reads */
    uint8_t *xfer;
    size_t xfer_cap;
    uint64_t frames, capped;
} ApuDsp;

static ApuDsp s_gp, s_ep;
static bool s_active;
static const int16_t s_silence[256][2];

static void say_once(int *flag, const char *fmt, uint32_t a, uint32_t b)
{
    if ((*flag)++ < 3)
        fprintf(stderr, fmt, a, b);
}

/* ── System memory: scatter-gather pages ─────────────────────────────── */

/* Byte range [addr, addr+len) of a space mapped by an SGE table (8 bytes an
 * entry, the physical page in the first dword). dir: 1 = DSP to memory. */
static void sg_rw(MCPXAPUState *d, uint32_t table, uint32_t max_sge,
                  uint8_t *buf, uint32_t addr, size_t len, bool dir)
{
    (void)d;
    uint32_t entry = addr / TARGET_PAGE_SIZE;
    uint32_t in_page = addr % TARGET_PAGE_SIZE;

    while (len > 0) {
        size_t n = TARGET_PAGE_SIZE - in_page;
        if (n > len) n = len;
        if (!table || entry > max_sge) {
            static int shown;
            say_once(&shown, "[DSP] scatter-gather page %u past the table's"
                     " last (%u): rest of the transfer dropped\n", entry, max_sge);
            if (!dir) memset(buf, 0, len);
            return;
        }
        uint32_t page = xbox_le32(mcpx_apu_phys(table + entry * 8));
        uint8_t *p = mcpx_apu_phys(page + in_page);
        if (dir) memcpy(p, buf, n);
        else     memcpy(buf, p, n);
        buf += n;
        len -= n;
        entry++;
        in_page = 0;
    }
}

static void scratch_rw(ApuDsp *s, uint8_t *buf, uint32_t addr, size_t len, bool dir)
{
    MCPXAPUState *d = s->d;
    if (s->is_gp)
        sg_rw(d, d->regs[NV_PAPU_GPSADDR], d->regs[NV_PAPU_GPSMAXSGE], buf, addr, len, dir);
    else
        sg_rw(d, d->regs[NV_PAPU_EPSADDR], d->regs[NV_PAPU_EPSMAXSGE], buf, addr, len, dir);
}

/* A FIFO is a ring [base, end) in the FIFO SG space; cur is its register. */
static void fifo_rw(ApuDsp *s, uint8_t *buf, unsigned idx, size_t len, bool dir)
{
    MCPXAPUState *d = s->d;
    uint32_t reg0, table, max_sge;
    unsigned count;

    if (s->is_gp) {
        reg0 = dir ? NV_PAPU_GPOFBASE0 : NV_PAPU_GPIFBASE0;
        count = dir ? GP_OUTPUT_FIFO_COUNT : GP_INPUT_FIFO_COUNT;
        table = d->regs[NV_PAPU_GPFADDR];
        max_sge = d->regs[NV_PAPU_GPFMAXSGE];
    } else {
        reg0 = dir ? NV_PAPU_EPOFBASE0 : NV_PAPU_EPIFBASE0;
        count = dir ? EP_OUTPUT_FIFO_COUNT : EP_INPUT_FIFO_COUNT;
        table = d->regs[NV_PAPU_EPFADDR];
        max_sge = d->regs[NV_PAPU_EPFMAXSGE];
    }
    if (idx >= count) {
        static int shown;
        say_once(&shown, "[DSP] FIFO %u of %u refused\n", idx, count);
        return;
    }
    uint32_t base = d->regs[reg0 + 0x10 * idx] & 0x00FFFFFF;
    uint32_t end = d->regs[reg0 + 4 + 0x10 * idx] & 0x00FFFFFF;
    uint32_t cur_reg = reg0 + 8 + 0x10 * idx;
    uint32_t cur = d->regs[cur_reg] & 0x00FFFFFF;

    /* The EP's output FIFO 0 is the AC'97 stream: it is what we play. Like
     * xemu, take the samples here and send silence on to memory. */
    if (!s->is_gp && dir && idx == 0) {
        if (len == sizeof(d->monitor.frame_buf)) {
            memcpy(d->monitor.frame_buf, buf, len);
        } else {
            static int shown;
            say_once(&shown, "[DSP] EP FIFO 0 write of %u bytes (a period is"
                     " %u): not played\n", (uint32_t)len,
                     (uint32_t)sizeof(d->monitor.frame_buf));
        }
        if (len <= sizeof(s_silence))
            buf = (uint8_t *)s_silence;
    }

    if (end <= base) {
        static int shown;
        say_once(&shown, "[DSP] FIFO with end 0x%X <= base 0x%X: dropped\n", end, base);
        return;
    }
    if (cur >= end) cur = base + (cur - base) % (end - base);
    if (cur < base) cur = base;
    while (len > 0) {
        size_t n = end - cur;
        if (n > len) n = len;
        sg_rw(d, table, max_sge, buf, cur, n, dir);
        buf += n;
        len -= n;
        cur += (uint32_t)n;
        if (cur >= end) cur = base;
    }
    d->regs[cur_reg] = (d->regs[cur_reg] & ~0x00FFFFFFu) | cur;
}

/* ── The DSP's DMA unit ──────────────────────────────────────────────── */

/* DSP DMA addresses: X below $1800, Y $1800-$1FFF, P $2800-$37FF. */
static bool dma_space(uint32_t a, int *space, uint32_t *addr)
{
    if (a < 0x1800)                 { *space = APU_DSP_X; *addr = a; }
    else if (a < 0x2000)            { *space = APU_DSP_Y; *addr = a - 0x1800; }
    else if (a >= 0x2800 && a < 0x3800) { *space = APU_DSP_P; *addr = a - 0x2800; }
    else return false;
    return true;
}

static void scratch_circular(ApuDsp *s, uint32_t base, uint32_t *off,
                             uint32_t size, uint8_t *buf, size_t len, bool dir)
{
    if (*off >= size) *off = 0;
    while (len > 0) {
        size_t n = size - *off;
        if (n > len) n = len;
        scratch_rw(s, buf, base + *off, n, dir);
        *off += (uint32_t)n;
        if (*off >= size) *off = 0;
        buf += n;
        len -= n;
    }
}

static void dma_run(ApuDsp *s)
{
    if (!(s->dma_control & DMA_CTL_RUNNING) || (s->dma_control & DMA_CTL_FROZEN))
        return;

    int guard = 0;
    while (!(s->dma_next & NODE_PTR_EOL)) {
        int bspace, mspace;
        uint32_t baddr, maddr;
        if (++guard > 4096 || !dma_space(s->dma_next & NODE_PTR_VAL, &bspace, &baddr)) {
            static int shown;
            say_once(&shown, "[DSP] DMA block pointer 0x%X unusable (%u blocks"
                     " walked): DMA stopped\n", s->dma_next, (uint32_t)guard);
            s->dma_next |= NODE_PTR_EOL;
            s->dma_eol = true;
            break;
        }
        ApuDspCore *c = s->core;
        uint32_t next    = apu_dsp_core_read(c, bspace, baddr + 0);
        uint32_t control = apu_dsp_core_read(c, bspace, baddr + 1);
        uint32_t count   = apu_dsp_core_read(c, bspace, baddr + 2);
        uint32_t dsp_off = apu_dsp_core_read(c, bspace, baddr + 3);
        uint32_t sc_off  = apu_dsp_core_read(c, bspace, baddr + 4);
        uint32_t sc_base = apu_dsp_core_read(c, bspace, baddr + 5);
        uint32_t sc_size = apu_dsp_core_read(c, bspace, baddr + 6) + 1;

        s->dma_next = next;
        if (next & NODE_PTR_EOL)
            s->dma_eol = true;

        bool interleave = control & 1;
        bool to_mem = (control >> 1) & 1;
        bool writeback = (control >> 4) & 1;
        uint32_t buf_id = (control >> 5) & 0xf;
        uint32_t format = (control >> 10) & 0x7;
        unsigned item;
        uint32_t mask;
        switch (format) {
        case 0: item = 1; mask = 0xff; break;
        case 1: item = 2; mask = 0xffff; break;
        case 2: case 6: item = 4; mask = 0x00ffffff; break;
        default: {
            static int shown;
            say_once(&shown, "[DSP] DMA format %u (control 0x%X) not handled\n",
                     format, control);
            continue;
        }
        }
        if (!dma_space(dsp_off, &mspace, &maddr)) {
            static int shown;
            say_once(&shown, "[DSP] DMA to DSP address 0x%X out of range"
                     " (control 0x%X)\n", dsp_off, control);
            continue;
        }

        uint32_t channels = (count & 0xF) + 1, blocks = count >> 4;
        size_t len = (size_t)count * item;
        if (to_mem && interleave)
            len = (size_t)blocks * channels * item;
        if (len > s->xfer_cap) {
            uint8_t *nb = realloc(s->xfer, len);
            if (!nb) continue;
            s->xfer = nb;
            s->xfer_cap = len;
        }
        uint8_t *b = s->xfer;

        if (to_mem) {
            /* 8-bit items aren't in xemu either: no title seen uses them. */
            if (interleave) {
                for (uint32_t i = 0; i < blocks; i++)
                    for (uint32_t ch = 0; ch < channels; ch++) {
                        uint32_t v = apu_dsp_core_read(c, mspace, maddr + ch * blocks + i);
                        size_t at = ((size_t)i * channels + ch) * item;
                        if (item == 2) { uint16_t h = (uint16_t)(v >> 8); memcpy(b + at, &h, 2); }
                        else if (item == 4) memcpy(b + at, &v, 4);
                    }
            } else {
                for (uint32_t i = 0; i < count; i++) {
                    uint32_t v = apu_dsp_core_read(c, mspace, maddr + i);
                    if (item == 2) { uint16_t h = (uint16_t)(v >> 8); memcpy(b + i * 2, &h, 2); }
                    else if (item == 4) memcpy(b + i * 4, &v, 4);
                }
            }
            if (buf_id <= 3)        fifo_rw(s, b, buf_id, len, true);
            else if (buf_id == 0xE) scratch_circular(s, sc_base, &sc_off, sc_size, b, len, true);
            else if (buf_id == 0xF) scratch_rw(s, b, sc_base + sc_off, len, true);
            else {
                static int shown;
                say_once(&shown, "[DSP] DMA to buffer 0x%X (control 0x%X) not handled\n",
                         buf_id, control);
            }
        } else {
            if (buf_id == 0xE)      scratch_circular(s, sc_base, &sc_off, sc_size, b, len, false);
            else if (buf_id == 0xF) scratch_rw(s, b, sc_base + sc_off, len, false);
            else if (buf_id <= 3)   fifo_rw(s, b, buf_id, len, false);
            else {
                static int shown;
                say_once(&shown, "[DSP] DMA from buffer 0x%X (control 0x%X) not handled\n",
                         buf_id, control);
                continue;
            }
            for (uint32_t i = 0; i < count; i++) {
                uint32_t v = 0;
                if (item == 1) v = b[i];
                else if (item == 2) { uint16_t h; memcpy(&h, b + i * 2, 2); v = (uint32_t)h << 8; }
                else { memcpy(&v, b + i * 4, 4); v &= mask; }
                apu_dsp_core_write(c, mspace, maddr + i, v);
            }
        }
        if (writeback)
            apu_dsp_core_write(c, bspace, baddr + 4, sc_off);
    }
}

static uint32_t dma_control_read(ApuDsp *s)
{
    if ((s->dma_control & DMA_CTL_RUNNING) && ++s->dma_reads > 2) {
        s->dma_control = (s->dma_control & ~DMA_CTL_RUNNING) | DMA_CTL_STOPPED;
        s->dma_reads = 0;
    }
    return s->dma_control;
}

static void dma_control_write(ApuDsp *s, uint32_t v)
{
    switch (v & DMA_CTL_ACTION) {
    case 1: /* start */
        s->dma_control = (s->dma_control | DMA_CTL_RUNNING) & ~DMA_CTL_STOPPED;
        s->dma_reads = 0;
        break;
    case 2: /* stop */
        s->dma_control = (s->dma_control | DMA_CTL_STOPPED) & ~DMA_CTL_RUNNING;
        break;
    case 3: s->dma_control |= DMA_CTL_FROZEN; break;
    case 4: s->dma_control &= ~DMA_CTL_FROZEN; break;
    default: break;
    }
    dma_run(s);
}

/* ── Peripherals, X:$FFFF80 up ───────────────────────────────────────── */

static uint32_t periph_read(void *opaque, uint32_t addr)
{
    ApuDsp *s = opaque;
    switch (addr) {
    case 0xFFFFB3: return 0;
    case 0xFFFFC5: return s->interrupts | (s->dma_eol ? INT_DMA_EOL : 0);
    case 0xFFFFD4: return s->dma_next;
    case 0xFFFFD5: return s->dma_start;
    case 0xFFFFD6: return dma_control_read(s);
    case 0xFFFFD7: return s->dma_config;
    default:       return 0xababa;
    }
}

static void periph_write(void *opaque, uint32_t addr, uint32_t v)
{
    ApuDsp *s = opaque;
    switch (addr) {
    case 0xFFFFC4:
        if (v & 1) apu_dsp_core_set_halted(s->core, true);
        break;
    case 0xFFFFC5:
        s->interrupts &= ~v;
        if (v & INT_DMA_EOL) s->dma_eol = false;
        break;
    case 0xFFFFD4: s->dma_next = v; break;
    case 0xFFFFD5: s->dma_start = v; break;
    case 0xFFFFD6: dma_control_write(s, v); break;
    case 0xFFFFD7: s->dma_config = v; break;
    default: break;
    }
}

/* ── Reset, bootstrap ────────────────────────────────────────────────── */

static void dsp_reset(ApuDsp *s)
{
    apu_dsp_core_reset(s->core);
    s->interrupts = 0;
    s->dma_config = s->dma_control = s->dma_start = s->dma_next = 0;
    s->dma_eol = false;
    s->dma_reads = 0;
}

/* Out of reset: the boot ROM's job, done here. The first 0x800 words of
 * scratch become program memory. */
static void dsp_bootstrap(ApuDsp *s)
{
    uint32_t *p = (uint32_t *)(s->win + WIN_P);
    scratch_rw(s, (uint8_t *)p, 0, 0x800 * 4, false);
    for (int i = 0; i < 0x800; i++)
        p[i] &= 0x00ffffff;
    apu_dsp_core_invalidate(s->core);
    fprintf(stderr, "[DSP] %s bootstrapped from scratch (first words %06X"
            " %06X %06X %06X)\n", s->name, p[0], p[1], p[2], p[3]);
}

/* GPRST/EPRST live in the untrapped window, so they're sampled once a
 * frame. Any sample with either bit clear resets the core and arms the
 * bootstrap; the first sample with both set runs it. A title that drops
 * and raises reset inside one frame (0.67 ms) isn't seen; DirectSound
 * waits far longer than that around its resets. */
static bool dsp_poll_rst(ApuDsp *s)
{
    uint32_t rst = *(volatile uint32_t *)(s->win + WIN_RST);
    bool run = (rst & RST_RUN) == RST_RUN;

    if (!run) {
        if (!s->needs_boot || rst != s->rst_seen) {
            dsp_reset(s);
            s->needs_boot = true;
        }
    } else if (s->needs_boot) {
        dsp_reset(s);
        dsp_bootstrap(s);
        s->needs_boot = false;
        if (!s->is_gp)
            s->d->ep_frame_div = 0;   /* xemu: EP frames count from its reset */
    }
    s->rst_seen = rst;
    return run && !s->needs_boot;
}

static uint32_t dsp_run_frame(ApuDsp *s)
{
    s->interrupts |= INT_START_FRAME;
    apu_dsp_core_set_halted(s->core, false);
    apu_dsp_core_set_cycles(s->core, 0);
    int ran = 0;
    do {
        apu_dsp_core_run(s->core, 1000);
        ran += 1000;
    } while (!apu_dsp_core_halted(s->core) && ran < FRAME_CYCLE_CAP);
    s->frames++;
    if (ran >= FRAME_CYCLE_CAP && !apu_dsp_core_halted(s->core)) {
        if (s->capped++ < 3)
            fprintf(stderr, "[DSP] %s ran %d cycles without halting: frame cut"
                    " short (frame %llu)\n", s->name, FRAME_CYCLE_CAP,
                    (unsigned long long)s->frames);
    }
    return apu_dsp_core_cycles(s->core);
}

/* ── Setup and the frame ─────────────────────────────────────────────── */

static bool dsp_create(ApuDsp *s, MCPXAPUState *d, bool is_gp)
{
    memset(s, 0, sizeof *s);
    s->d = d;
    s->is_gp = is_gp;
    s->name = is_gp ? "GP" : "EP";
    s->win = XBOX_VA8((is_gp ? APU_WIN_GP_VA : APU_WIN_EP_VA));
    s->needs_boot = true;

    uint32_t *w = (uint32_t *)s->win;
    /* Both cores get the GP's shape (xemu does too). X:$C00-$FFF and
     * X:$1400-$17FF are one buffer, the mix buffer the VP fills; for the GP
     * that is the window's MIXBUF at 0x5000. Not visible this way: a title
     * writing X:$C00 through XMEM (window 0x3000), which lands beside it. */
    ApuDspRegion x[] = {
        { 0x0000, 0x0C00, w + WIN_X / 4 },
        { 0x0C00, 0x1000, w + WIN_MIX / 4 },
        { 0x1400, 0x1800, w + WIN_MIX / 4 },
    };
    ApuDspRegion y[] = { { 0x0000, 0x0800, w + WIN_Y / 4 } };
    ApuDspRegion p[] = { { 0x0000, 0x1000, w + WIN_P / 4 } };
    ApuDspMap map = {
        .x = x, .x_count = 3, .y = y, .y_count = 1, .p = p, .p_count = 1,
        .periph_opaque = s, .periph_read = periph_read, .periph_write = periph_write,
    };
    s->core = apu_dsp_core_create(&map);
    return s->core != NULL;
}

bool apu_dsp_engine_init(MCPXAPUState *d)
{
    const char *e = getenv("RECOMP_APU_DSP");
    s_active = false;
    if (e && (!strcmp(e, "0") || !strcmp(e, "off"))) {
        fprintf(stderr, "[DSP] GP/EP emulation off (RECOMP_APU_DSP=%s):"
                " passthrough mixdown\n", e);
        return false;
    }
    if (!dsp_create(&s_gp, d, true) || !dsp_create(&s_ep, d, false)) {
        apu_dsp_core_destroy(s_gp.core);
        apu_dsp_core_destroy(s_ep.core);
        memset(&s_gp, 0, sizeof s_gp);
        memset(&s_ep, 0, sizeof s_ep);
        fprintf(stderr, "[DSP] no DSP56300 engine in this build (%s):"
                " passthrough mixdown\n", apu_dsp_core_engine());
        return false;
    }
    s_active = true;
    d->monitor.point = MCPX_APU_DEBUG_MON_GP_OR_EP;
    d->gp.realtime = d->ep.realtime = true;
    fprintf(stderr, "[DSP] GP and EP emulated (engine: %s)\n", apu_dsp_core_engine());
    return true;
}

void apu_dsp_engine_finalize(void)
{
    if (!s_active) return;
    s_active = false;
    apu_dsp_core_destroy(s_gp.core);
    apu_dsp_core_destroy(s_ep.core);
    free(s_gp.xfer);
    free(s_ep.xfer);
    memset(&s_gp, 0, sizeof s_gp);
    memset(&s_ep, 0, sizeof s_ep);
}

bool apu_dsp_engine_active(void) { return s_active; }

void apu_dsp_engine_frame(MCPXAPUState *d, float mixbins[NUM_MIXBINS][NUM_SAMPLES_PER_FRAME])
{
    bool gp_on = dsp_poll_rst(&s_gp);
    bool ep_on = dsp_poll_rst(&s_ep);

    /* The VP's mix bins into the GP's mix buffer, X:$1400 + bin * 32. */
    uint32_t *mix = (uint32_t *)(s_gp.win + WIN_MIX);
    for (int b = 0; b < NUM_MIXBINS; b++)
        for (int i = 0; i < NUM_SAMPLES_PER_FRAME; i++)
            mix[b * NUM_SAMPLES_PER_FRAME + i] = float_to_24b(mixbins[b][i]);

    g_dbg.gp.cycles = 0;
    g_dbg.ep.cycles = 0;
    if (gp_on) {
        g_dbg.gp.cycles = dsp_run_frame(&s_gp);
        if (!ep_on) {
            /* No EP: the GP's first two output bins are the stereo pair. */
            int off = (d->ep_frame_div % 8) * NUM_SAMPLES_PER_FRAME;
            for (int i = 0; i < NUM_SAMPLES_PER_FRAME; i++) {
                d->monitor.frame_buf[off + i][0] = (int16_t)(mix[i] >> 8);
                d->monitor.frame_buf[off + i][1] = (int16_t)(mix[0x20 + i] >> 8);
            }
        }
    }
    if (ep_on && d->ep_frame_div % 8 == 0)
        g_dbg.ep.cycles = dsp_run_frame(&s_ep);
}
