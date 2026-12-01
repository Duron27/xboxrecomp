/*
 * apu_dsp_jit.c -- the DSP56300 engine on xemu's dsp56300 library
 * (github.com/xemu-project/dsp56300, MIT; a Cranelift JIT behind a C API).
 * Built with XBOXRECOMP_DSP=jit; otherwise the stubs at the end answer.
 */
#include "apu_dsp_core.h"

#include <stdlib.h>

#ifdef XBOXRECOMP_DSP_JIT
#include <dsp56300.h>

struct ApuDspCore {
    Dsp56300Jit *jit;
};

static Dsp56300MemoryRegion *regions(const ApuDspRegion *r, int n)
{
    Dsp56300MemoryRegion *out = calloc((size_t)n + 1, sizeof *out);
    for (int i = 0; out && i < n; i++) {
        out[i].start = r[i].start;
        out[i].end = r[i].end;
        out[i].kind = DSP56300_REGION_BUFFER;
        out[i].data.buffer.base = r[i].words;
        out[i].data.buffer.offset = 0;
    }
    return out;
}

ApuDspCore *apu_dsp_core_create(const ApuDspMap *map)
{
    ApuDspCore *c = calloc(1, sizeof *c);
    Dsp56300MemoryRegion *x = regions(map->x, map->x_count + 1);
    Dsp56300MemoryRegion *y = regions(map->y, map->y_count);
    Dsp56300MemoryRegion *p = regions(map->p, map->p_count);

    if (c && x && y && p) {
        /* The peripherals last in X: the slot regions() left spare. */
        Dsp56300MemoryRegion *pr = &x[map->x_count];
        pr->start = 0xFFFF80;
        pr->end = 0x1000000;
        pr->kind = DSP56300_REGION_CALLBACK;
        pr->data.callback.opaque = map->periph_opaque;
        pr->data.callback.read = map->periph_read;
        pr->data.callback.write = map->periph_write;

        Dsp56300CreateInfo info = {
            .memory_map = {
                .x_regions = x, .x_count = (uint32_t)map->x_count + 1,
                .y_regions = y, .y_count = (uint32_t)map->y_count,
                .p_regions = p, .p_count = (uint32_t)map->p_count,
            },
        };
        c->jit = dsp56300_create(&info);
    }
    /* The library copies the map; the region arrays are ours to free. */
    free(x);
    free(y);
    free(p);
    if (!c || !c->jit) {
        free(c);
        return NULL;
    }
    return c;
}

void apu_dsp_core_destroy(ApuDspCore *c)
{
    if (!c) return;
    dsp56300_destroy(c->jit);
    free(c);
}

const char *apu_dsp_core_engine(void) { return "jit"; }

void apu_dsp_core_reset(ApuDspCore *c) { dsp56300_reset(c->jit); }
void apu_dsp_core_run(ApuDspCore *c, int cycles) { dsp56300_run(c->jit, cycles); }
bool apu_dsp_core_halted(ApuDspCore *c) { return dsp56300_halt_requested(c->jit); }
void apu_dsp_core_set_halted(ApuDspCore *c, bool h) { dsp56300_set_halt_requested(c->jit, h); }
uint32_t apu_dsp_core_cycles(ApuDspCore *c) { return dsp56300_cycle_count(c->jit); }
void apu_dsp_core_set_cycles(ApuDspCore *c, uint32_t n) { dsp56300_set_cycle_count(c->jit, n); }
void apu_dsp_core_invalidate(ApuDspCore *c) { dsp56300_invalidate_cache(c->jit); }

uint32_t apu_dsp_core_read(ApuDspCore *c, int space, uint32_t addr)
{
    return dsp56300_read_memory(c->jit, (Dsp56300MemSpace)space, addr);
}

void apu_dsp_core_write(ApuDspCore *c, int space, uint32_t addr, uint32_t v)
{
    dsp56300_write_memory(c->jit, (Dsp56300MemSpace)space, addr, v);
}

#else /* no engine in this build */

ApuDspCore *apu_dsp_core_create(const ApuDspMap *map) { (void)map; return NULL; }
void apu_dsp_core_destroy(ApuDspCore *c) { (void)c; }
const char *apu_dsp_core_engine(void) { return "none"; }
void apu_dsp_core_reset(ApuDspCore *c) { (void)c; }
void apu_dsp_core_run(ApuDspCore *c, int cycles) { (void)c; (void)cycles; }
bool apu_dsp_core_halted(ApuDspCore *c) { (void)c; return true; }
void apu_dsp_core_set_halted(ApuDspCore *c, bool h) { (void)c; (void)h; }
uint32_t apu_dsp_core_cycles(ApuDspCore *c) { (void)c; return 0; }
void apu_dsp_core_set_cycles(ApuDspCore *c, uint32_t n) { (void)c; (void)n; }
void apu_dsp_core_invalidate(ApuDspCore *c) { (void)c; }
uint32_t apu_dsp_core_read(ApuDspCore *c, int s, uint32_t a) { (void)c; (void)s; (void)a; return 0; }
void apu_dsp_core_write(ApuDspCore *c, int s, uint32_t a, uint32_t v) { (void)c; (void)s; (void)a; (void)v; }

#endif
