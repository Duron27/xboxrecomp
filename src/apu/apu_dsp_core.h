/*
 * apu_dsp_core.h -- one DSP56300 core of the MCPX (the GP or the EP), behind
 * whatever engine the build picked.
 *
 * Engines, chosen at configure time (CMake XBOXRECOMP_DSP):
 *   jit   xemu's dsp56300 library (MIT, Rust + Cranelift): x86-64 and arm64
 *         hosts. apu_dsp_jit.c. Defines XBOXRECOMP_DSP_JIT.
 *   none  no engine: apu_dsp_core_create returns NULL and the APU keeps its
 *         passthrough mixdown (and the DirectSound handshake stand-ins).
 * A 360 build (big-endian PowerPC, no Cranelift backend) needs an engine of
 * its own behind this same interface; until then it builds with none.
 *
 * Memory is the caller's: the core reads and writes the buffers it is given
 * in place, one 24-bit DSP word per 32-bit host word. The APU hands it the
 * guest's own GP/EP windows, so what the title writes there through plain
 * stores is what the DSP sees, and the reverse.
 */
#ifndef APU_DSP_CORE_H
#define APU_DSP_CORE_H

#include <stdbool.h>
#include <stdint.h>

typedef struct ApuDspCore ApuDspCore;

enum { APU_DSP_X = 0, APU_DSP_Y = 1, APU_DSP_P = 2 };

/* One stretch of a DSP address space, backed by words[0 .. end-start). */
typedef struct ApuDspRegion {
    uint32_t start, end;
    uint32_t *words;
} ApuDspRegion;

typedef struct ApuDspMap {
    const ApuDspRegion *x; int x_count;
    const ApuDspRegion *y; int y_count;
    const ApuDspRegion *p; int p_count;
    /* X:$FFFF80..$FFFFFF, the on-chip peripherals. */
    void *periph_opaque;
    uint32_t (*periph_read)(void *opaque, uint32_t addr);
    void (*periph_write)(void *opaque, uint32_t addr, uint32_t value);
} ApuDspMap;

/* NULL when the build has no engine, or the engine failed to start. */
ApuDspCore *apu_dsp_core_create(const ApuDspMap *map);
void apu_dsp_core_destroy(ApuDspCore *c);
const char *apu_dsp_core_engine(void);   /* "jit", "none" */

void apu_dsp_core_reset(ApuDspCore *c);
void apu_dsp_core_run(ApuDspCore *c, int cycles);
bool apu_dsp_core_halted(ApuDspCore *c);
void apu_dsp_core_set_halted(ApuDspCore *c, bool halted);
uint32_t apu_dsp_core_cycles(ApuDspCore *c);
void apu_dsp_core_set_cycles(ApuDspCore *c, uint32_t n);
/* Program memory changed behind the core's back: drop translated code. */
void apu_dsp_core_invalidate(ApuDspCore *c);
uint32_t apu_dsp_core_read(ApuDspCore *c, int space, uint32_t addr);
void apu_dsp_core_write(ApuDspCore *c, int space, uint32_t addr, uint32_t v);

#endif
