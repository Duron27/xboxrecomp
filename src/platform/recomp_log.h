/*
 * recomp_log.h -- RECOMP_LOG=quiet: launch without the diagnostic chatter.
 *
 * The runtime prints a lot while a title runs: the first kernel calls one by
 * one, every file opened, heap and contiguous allocations, a GPU report every
 * few seconds with its method histogram, USB interrupts... It is what makes a
 * log worth reading after a failure, but a title in normal play pays for every
 * line (on the 360 each one goes to a file and over the network).
 *
 * RECOMP_LOG=quiet (or 0) turns those off. Errors, crashes, missing files and
 * the per-report fps line still print, and every debug switch (RECOMP_TRACE_*,
 * RECOMP_*_DUMP, RECOMP_KERNEL_LOG_BUDGET...) still works when set. Unset, or
 * any other value, logs exactly as before.
 */
#ifndef RECOMP_LOG_H
#define RECOMP_LOG_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline int recomp_log_quiet(void)
{
    static int quiet = -1;
    if (quiet < 0) {
        const char *e = getenv("RECOMP_LOG");
        quiet = e && (!strcmp(e, "quiet") || !strcmp(e, "0"));
    }
    return quiet;
}

/* fprintf(stderr, ...) that RECOMP_LOG=quiet silences. */
#define RECOMP_VLOG(...) \
    do { if (!recomp_log_quiet()) fprintf(stderr, __VA_ARGS__); } while (0)

#endif
