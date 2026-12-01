/*
 * xbhost_shm.h -- a game shown inside another program's window.
 *
 * A front end (Theseus) creates a file in /dev/shm, sizes it with
 * XBHOST_FILE_BYTES and passes its path in RECOMP_HOST_SHM. xbeloader then
 * opens no window of its own: each finished frame goes into one of three
 * slots here, and the front end draws the newest one in its own window. Keys
 * come back the other way, as SDL scancode state, plus a request to quit.
 *
 * Three slots so neither side ever waits: the game writes a slot that is
 * neither the newest nor the one the host says it is reading, then publishes
 * it. Pixels are B,G,R,X bytes (little-endian X8R8G8B8), top row first,
 * width * 4 bytes per row.
 *
 * The same file is in Theseus (desktop/xbhost_shm.h); keep the two equal and
 * bump XBHOST_VERSION on any change.
 */
#ifndef XBHOST_SHM_H
#define XBHOST_SHM_H

#include <stdint.h>

#define XBHOST_MAGIC        0x54534858u   /* "XHST" */
#define XBHOST_VERSION      3u
#define XBHOST_SLOTS        3u
#define XBHOST_MAX_W        3072u         /* 768 x 4 (widest 480 mode, render scale 4) */
#define XBHOST_MAX_H        1920u
#define XBHOST_SLOT_BYTES   (XBHOST_MAX_W * XBHOST_MAX_H * 4u)
#define XBHOST_HEADER_BYTES 4096u
#define XBHOST_FILE_BYTES   ((uint64_t)XBHOST_HEADER_BYTES + (uint64_t)XBHOST_SLOTS * XBHOST_SLOT_BYTES)

typedef struct XbHostShm {
    uint32_t magic;                 /* written by the host */
    uint32_t version;

    /* Game -> host. latest is the newest complete slot, valid once
     * frame_seq is non-zero; frame_seq goes up by one per frame. */
    volatile uint32_t frame_seq;
    volatile uint32_t latest;
    uint32_t w[XBHOST_SLOTS], h[XBHOST_SLOTS];
    volatile uint32_t game_pid;     /* set when the game attaches */
    char title[128];                /* the XBE's title, UTF-8 */

    /* Host -> game. */
    volatile uint32_t reading;      /* slot being copied, or ~0u for none */
    volatile uint32_t quit;         /* non-zero: the game should exit */
    uint8_t keys[512];              /* SDL_Scancode -> pressed */
} XbHostShm;

static inline uint8_t *xbhost_slot(XbHostShm *s, uint32_t i)
{
    return (uint8_t *)s + XBHOST_HEADER_BYTES + (uint64_t)i * XBHOST_SLOT_BYTES;
}

#endif
