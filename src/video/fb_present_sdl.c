/**
 * Show the guest framebuffer in a window: the POSIX half of fb_present.c.
 *
 * fb_present.c is Win32 GDI and runs its window on a thread of its own. That
 * cannot work on macOS, where AppKit -- and so SDL's video and event pump --
 * only runs on the process main thread, and the guest would otherwise own
 * that thread for the whole run. So the shape is inverted here:
 *
 *   process main thread   SDL window, the one SDL event loop, the presents
 *   "guest-main" pthread  the boot sequence and the recompiled entry point
 *
 * A title opts in by handing its boot sequence to xbox_HostWindowMain()
 * from main(). With RECOMP_FB_WINDOW set (the same switch as the Win32
 * window) it opens the window, starts the guest on a pthread with at least
 * the main thread's stack and, on macOS, its QoS, and pumps events and
 * presents until the guest returns or the window is closed. Without it, or
 * with RECOMP_HEADLESS=1, no display, or SDL video failing, the guest runs
 * on the calling thread exactly as before.
 *
 * Frames come from the executor's flip (xbox_FramebufferWindowPresent, on
 * the executor's thread). The flip copies the finished surface into a free
 * slot of three and publishes it with an index swap under a mutex held for a
 * few instructions, so the executor never waits for the window and the
 * window never reads guest memory the rasteriser may be writing. The surface
 * format is the GDI window's: 640x480, bpp from pitch / 640, 2 = R5G6B5,
 * 4 = X8R8G8B8. Before the first flip the window reads the AvSetDisplayMode
 * surface directly, as the GDI window does, for a title that never flips.
 *
 * Closing the window ends the process: the window owns the main thread, and
 * lifted code cannot be stopped mid-flight. atexit handlers still run.
 *
 * Knobs: RECOMP_PRESENT_VSYNC=0 presents without waiting for the display;
 * RECOMP_WINDOW_SCALE=<n> sizes the window (default 2);
 * RECOMP_FULLSCREEN=1 starts in borderless desktop fullscreen.
 */
#if !defined(_WIN32)

#include "../platform/recomp_exit_hook.h"
#include <SDL.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <signal.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>

#include "video_player.h"
#include "keyboard_sdl.h"     /* src/input: keys into the pad stand-in */
#include "xinput_xbox.h"
#include "xbhost_shm.h"

#include "../kernel/xbox_va.h"
#include "platform/host_time.h"

/* The display width: 640, or 720/768 for the widescreen modes titles
 * pick when the console says widescreen (AvSetDisplayMode, see
 * xbox_FramebufferWindowSetMode). The height is always 480. */
static volatile uint32_t s_fb_w = 640u;
#define FB_W s_fb_w
#define FB_H 480u

/* ── Handoff: three slots, one each for writer, reader and the ready frame ── */

struct fb_slot {
    uint8_t *px;
    size_t   cap;
    uint32_t bpp;
    uint32_t w, h;                     /* FB_W x FB_H, or the render scale's */
};

/* The Vulkan back end's frame at its render scale (RECOMP_VK_SCALE), when it
 * has one for this surface; weak, so a build without Vulkan links. */
extern int nv2a_vk_hires_frame(uint32_t va, uint32_t pitch, const uint8_t **px,
                               uint32_t *w, uint32_t *h, uint32_t *bpp)
    __attribute__((weak));
#if defined(__XSDK__) || defined(__ORBIS__)
/* Console builds (Xbox 360 / PS4): no window system; the Vulkan back end shows
 * each frame on the display itself, on the flip's thread (s_display). */
extern int nv2a_vk_display_frame(const uint8_t *px, uint32_t w, uint32_t h, uint32_t bpp)
    __attribute__((weak));
extern int nv2a_vk_display_surface(uint32_t va, uint32_t pitch, uint32_t w, uint32_t h)
    __attribute__((weak));
static int s_display;
void xbox_InputInit(void);
#endif

/* What the window takes from SDL, and gives back on every way out. */
#define FBWIN_SDL_SUBSYSTEMS \
    (SDL_INIT_VIDEO | SDL_INIT_EVENTS | SDL_INIT_GAMECONTROLLER)

static struct fb_slot  s_slot[3];
static int             s_back = 0, s_ready = 1, s_front = 2;
static uint64_t        s_ready_seq;          /* frames published */
static pthread_mutex_t s_lock = PTHREAD_MUTEX_INITIALIZER;
static volatile int    s_running;            /* window up: flips copy */
static Uint32          s_frame_event;        /* wakes the main loop */
static volatile int    s_wake_pending;
static volatile int    s_in_present;         /* executor inside Present */
static volatile uint32_t s_fb_va, s_fb_pitch; /* AvSetDisplayMode surface */

/* Counted at the flip, read once a second for the title bar. */
static uint64_t s_flips;
static uint32_t s_frame_draws;

static uint64_t now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ull + (uint64_t)ts.tv_nsec / 1000000ull;
}

void xbox_FramebufferWindowSetMode(uint32_t width)
{
    /* 640, 720 (widescreen 480 modes) or up to 768 (the XDK's 768x480
     * "widescreen 480i" a few titles and homebrew pick). */
    if (width >= 640u && width <= 768u && width % 16u == 0)
        s_fb_w = width;
}

void xbox_FramebufferWindowSet(uint32_t fb_va, uint32_t pitch)
{
    s_fb_va = fb_va;
    if (pitch)
        s_fb_pitch = pitch;
}

/* The surface's supersampling factor: 1, or 2 for a 2x2 anti-aliased surface
 * (#162) -- a 1280x960 draw surface behind a 640x480 display. Set by the
 * pushbuffer executor just before each present. */
static uint32_t s_fb_aa = 1;
static int s_fb_aa_known;            /* the executor has said, at least once */
/* The flipped surface's bytes per pixel and horizontal AA factor, from the
 * executor; 0 until it says. */
static volatile uint32_t s_fb_bpp_hint, s_fb_sx_hint;
void xbox_FramebufferWindowSetFormat(uint32_t bpp, uint32_t sx)
{
    s_fb_bpp_hint = (bpp == 2 || bpp == 4) ? bpp : 0;
    s_fb_sx_hint = sx == 2 ? 2 : 1;
}
void xbox_FramebufferWindowSetAA(uint32_t sy) { s_fb_aa = sy == 2 ? 2 : 1; s_fb_aa_known = 1; }

/* The window is opened by xbox_HostWindowMain, on the main thread. */
void xbox_FramebufferWindowStart(void) {}

/* The back slot is filled: make it the ready one. An unshown ready frame is
 * overwritten (dropped), never waited for. */
static void publish_wh(uint32_t bpp, uint32_t w, uint32_t h)
{
    s_slot[s_back].bpp = bpp;          /* only this thread touches s_back */
    s_slot[s_back].w = w;
    s_slot[s_back].h = h;
#if defined(__XSDK__) || defined(__ORBIS__)
    if (s_display) {
        if (nv2a_vk_display_frame)
            nv2a_vk_display_frame(s_slot[s_back].px, w, h, bpp);
        __atomic_add_fetch(&s_ready_seq, 1, __ATOMIC_RELAXED);
        return;
    }
#endif
    pthread_mutex_lock(&s_lock);
    {
        int t = s_ready;
        s_ready = s_back;
        s_back = t;
        s_ready_seq++;
    }
    pthread_mutex_unlock(&s_lock);

    /* Wake the main loop, once per batch of frames it has not looked at. */
    if (!__atomic_exchange_n(&s_wake_pending, 1, __ATOMIC_ACQ_REL)) {
        SDL_Event ev;
        memset(&ev, 0, sizeof ev);
        ev.type = s_frame_event;
        /* Not queued (full, or filtered): clear the latch, or no frame
         * would wake the loop again before its timeout. */
        if (SDL_PushEvent(&ev) <= 0)
            __atomic_store_n(&s_wake_pending, 0, __ATOMIC_RELEASE);
    }
}

#define publish(bpp) publish_wh((bpp), FB_W, FB_H)

#if !defined(__XSDK__) && !defined(__ORBIS__)
#define XBOX_PVIDEO_HOST 1
#include "pvideo_scanout.h"

/* ── PVIDEO, the video overlay (desktop) ──
 * Movies (XMV, Bink) are shown through the NV2A's overlay: a YUY2 frame in
 * guest memory, scaled over the framebuffer at scanout. The title fills a
 * bank, sets its bit in BUFFER and waits for the hardware to take it, which
 * it does at vblank. The register aperture is plain memory here (see
 * xbox_memory_layout.c), so the vblank takes the bank itself: it copies the
 * pixels, clears the bit, and the window draws the copy over every frame
 * until the next one or STOP. STOP is a command, as nv2a_core.c's
 * pvideo_write treats it on Windows: it drops the pending banks and the
 * overlay, and reads back as 0. */
#define PV_APERTURE 0xFD008000u
static pthread_mutex_t s_pv_lock = PTHREAD_MUTEX_INITIALIZER;
static uint8_t  *s_pv_src;                 /* the shown bank's YUY2 */
static size_t    s_pv_cap, s_pv_bytes;
static uint32_t  s_pv_regs[0x1000 / 4];    /* PVIDEO as it was when taken */
static unsigned  s_pv_bank;
static int       s_pv_on;
static uint64_t  s_pv_seq;                 /* bumped per new frame or stop */

static void pv_wake(void)
{
    if (!__atomic_exchange_n(&s_wake_pending, 1, __ATOMIC_ACQ_REL)) {
        SDL_Event ev;
        memset(&ev, 0, sizeof ev);
        ev.type = s_frame_event;
        if (SDL_PushEvent(&ev) <= 0)
            __atomic_store_n(&s_wake_pending, 0, __ATOMIC_RELEASE);
    }
}

/* Called by the kernel's vblank (kernel_bridge.c). */
void xbox_PvideoVblank(void)
{
    volatile uint32_t *r;
    uint32_t buffer;
    unsigned bank, i;

    if (!__atomic_load_n(&s_running, __ATOMIC_ACQUIRE) || !s_frame_event)
        return;
    r = (volatile uint32_t *)XBOX_VA8(PV_APERTURE);
    {   /* RECOMP_PVIDEO_TRACE=1: the overlay's registers whenever they change */
        static int on = -1;
        static uint32_t last[8];
        static unsigned n, same;
        if (on < 0)
            on = getenv("RECOMP_PVIDEO_TRACE") != NULL;
        if (on) {
            uint32_t v[8] = { r[NV_PVIDEO_STOP / 4], r[NV_PVIDEO_BUFFER / 4],
                              r[NV_PVIDEO_SIZE_IN / 4], r[NV_PVIDEO_SIZE_IN / 4 + 1],
                              r[NV_PVIDEO_FORMAT / 4], r[NV_PVIDEO_FORMAT / 4 + 1],
                              r[NV_PVIDEO_OFFSET / 4], r[NV_PVIDEO_OFFSET / 4 + 1] };
            n++;
            if (memcmp(v, last, sizeof v)) {
                fprintf(stderr, "  [PVIDEO] vbl %u (+%u): stop %X buffer %X size %08X %08X fmt %08X %08X off %08X %08X shown %d bank %u\n",
                        n, same, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], s_pv_on, s_pv_bank);
                memcpy(last, v, sizeof v);
                same = 0;
            } else
                same++;
        }
    }
    if (__atomic_load_n(&r[NV_PVIDEO_STOP / 4], __ATOMIC_ACQUIRE) & 1u) {
        __atomic_store_n(&r[NV_PVIDEO_STOP / 4], 0u, __ATOMIC_RELEASE);
        __atomic_and_fetch(&r[NV_PVIDEO_BUFFER / 4],
                           ~(uint32_t)(NV_PVIDEO_BUFFER_0_USE | NV_PVIDEO_BUFFER_1_USE),
                           __ATOMIC_ACQ_REL);
        pthread_mutex_lock(&s_pv_lock);
        if (s_pv_on) {
            s_pv_on = 0;
            s_pv_seq++;
        }
        pthread_mutex_unlock(&s_pv_lock);
        pv_wake();
        return;
    }
    /* The XDK also hides the overlay by setting the shown bank's SIZE_IN to
     * all ones (as fb_present.c's fb_overlay checks on Windows). */
    pthread_mutex_lock(&s_pv_lock);
    if (s_pv_on && r[(NV_PVIDEO_SIZE_IN + s_pv_bank * 4) / 4] == UINT32_MAX) {
        s_pv_on = 0;
        s_pv_seq++;
        pthread_mutex_unlock(&s_pv_lock);
        pv_wake();
    } else {
        pthread_mutex_unlock(&s_pv_lock);
    }
    buffer = __atomic_load_n(&r[NV_PVIDEO_BUFFER / 4], __ATOMIC_ACQUIRE);
    for (bank = 0; bank < 2; bank++) {
        uint32_t bit = 1u << (bank * 4u);
        uint64_t physical, bytes;
        unsigned pitch, height;

        if (!(buffer & bit))
            continue;
        physical = (uint64_t)r[(NV_PVIDEO_BASE + bank * 4) / 4] +
                   r[(NV_PVIDEO_OFFSET + bank * 4) / 4];
        pitch = r[(NV_PVIDEO_FORMAT + bank * 4) / 4] & NV_PVIDEO_FORMAT_PITCH;
        height = (r[(NV_PVIDEO_SIZE_IN + bank * 4) / 4] >> 16) & 0x7ffu;
        bytes = (uint64_t)pitch * height;
        if (bytes && physical + bytes <= 0x04000000u) {
            pthread_mutex_lock(&s_pv_lock);
            if (s_pv_cap < bytes) {
                uint8_t *n = (uint8_t *)realloc(s_pv_src, (size_t)bytes);
                if (n) {
                    s_pv_src = n;
                    s_pv_cap = (size_t)bytes;
                }
            }
            if (s_pv_cap >= bytes) {
                memcpy(s_pv_src, XBOX_VA8(0x80000000u + (uint32_t)physical), (size_t)bytes);
                for (i = 0; i < 0x1000 / 4; i++)
                    s_pv_regs[i] = r[i];
                s_pv_regs[NV_PVIDEO_BUFFER / 4] = bit;
                s_pv_regs[NV_PVIDEO_STOP / 4] = 0;
                s_pv_bytes = (size_t)bytes;
                s_pv_bank = bank;
                s_pv_on = 1;
                s_pv_seq++;
            }
            pthread_mutex_unlock(&s_pv_lock);
        }
        /* Taken (or unshowable): hand the bank back either way, or the
         * title waits on it forever. */
        __atomic_and_fetch(&r[NV_PVIDEO_BUFFER / 4], ~bit, __ATOMIC_ACQ_REL);
        pv_wake();
    }
}

static uint64_t pv_seq(void)
{
    return __atomic_load_n(&s_pv_seq, __ATOMIC_ACQUIRE);
}

/* The frame px (w x h, bpp 2 or 4, pitch bytes a row; NULL for black) with
 * the overlay drawn over it, as 32-bit pixels. Returns NULL when no overlay
 * is up, and the caller shows px as it is. Main loop thread only. */
static const uint32_t *pv_compose(const uint8_t *px, uint32_t bpp, size_t pitch,
                                  uint32_t w, uint32_t h)
{
    static uint32_t *ovl, *out;              /* FB_W x FB_H RGB, w x h result */
    static size_t out_cap;
    static uint64_t ovl_seq;
    static int ovl_ok, keyed;
    static uint32_t key;
    uint32_t x, y, kx, ky;

    pthread_mutex_lock(&s_pv_lock);
    if (!s_pv_on) {
        pthread_mutex_unlock(&s_pv_lock);
        return NULL;
    }
    if (ovl_seq != s_pv_seq) {
        uint32_t regs[0x1000 / 4];
        ovl_seq = s_pv_seq;
        if (!ovl)
            ovl = (uint32_t *)malloc((size_t)768u * FB_H * 4);
        memcpy(regs, s_pv_regs, sizeof regs);
        keyed = (regs[(NV_PVIDEO_FORMAT + s_pv_bank * 4) / 4] & NV_PVIDEO_FORMAT_DISPLAY) != 0;
        key = regs[NV_PVIDEO_COLOR_KEY / 4] & 0xffffffu;
        /* Decoded once per frame onto transparent black; the colour key is
         * applied against the real frame below. */
        regs[(NV_PVIDEO_FORMAT + s_pv_bank * 4) / 4] &= ~(uint32_t)NV_PVIDEO_FORMAT_DISPLAY;
        ovl_ok = 0;
        if (ovl) {
            memset(ovl, 0, (size_t)FB_W * FB_H * 4);
            ovl_ok = pvideo_scanout(regs, s_pv_src, s_pv_bytes, ovl, FB_W, FB_H, s_pv_bank);
            if (!ovl_ok) {
                static int said;
                if (!said++)
                    fprintf(stderr, "  [PVIDEO] overlay format 0x%08X not shown (YUY2 only)\n",
                            regs[(NV_PVIDEO_FORMAT + s_pv_bank * 4) / 4]);
            }
        }
    }
    pthread_mutex_unlock(&s_pv_lock);
    if (!ovl_ok)
        return NULL;

    if (!w || !h) {
        w = FB_W;
        h = FB_H;
        px = NULL;
    }
    if (out_cap < (size_t)w * h) {
        uint32_t *n = (uint32_t *)realloc(out, (size_t)w * h * 4);
        if (!n)
            return NULL;
        out = n;
        out_cap = (size_t)w * h;
    }
    kx = w / FB_W ? w / FB_W : 1;
    ky = h / FB_H ? h / FB_H : 1;
    for (y = 0; y < h; y++) {
        uint32_t *d = out + (size_t)y * w;
        const uint32_t *o = ovl + (size_t)(y / ky < FB_H ? y / ky : FB_H - 1) * FB_W;
        if (!px) {
            memset(d, 0, (size_t)w * 4);
        } else if (bpp == 4) {
            memcpy(d, px + (size_t)y * pitch, (size_t)w * 4);
        } else {
            const uint16_t *s16 = (const uint16_t *)(px + (size_t)y * pitch);
            for (x = 0; x < w; x++) {
                uint16_t c = s16[x];
                uint32_t rr = (c >> 11) & 31, g = (c >> 5) & 63, b = c & 31;
                d[x] = ((rr << 3 | rr >> 2) << 16) | ((g << 2 | g >> 4) << 8) | (b << 3 | b >> 2);
            }
        }
        for (x = 0; x < w; x++) {
            uint32_t ox = x / kx, v;
            if (ox >= FB_W)
                break;
            v = o[ox];
            if (!(v >> 24))
                continue;                       /* outside the overlay */
            if (keyed && (d[x] & 0xffffffu) != key)
                continue;
            d[x] = v;
        }
    }
    return out;
}
#endif /* desktop PVIDEO */

static void present_copy(uint32_t fb_va, uint32_t pitch)
{
    struct fb_slot *s = &s_slot[s_back];
    const uint8_t *src;
    uint32_t sy = s_fb_aa, sx, bpp, y;
    size_t need;

    /* An anti-aliased surface is twice as wide as the display (2x1 and 2x2),
     * and 2x2 twice as tall as well: the pitch gives the width factor, the
     * executor's hint the height one. Taken as 8 bpp, every flip of the
     * dashboard's 1280x960 surface was dropped and the window stayed black;
     * taken as 2x2, one title's 1280x480 (2x1) surface showed as three
     * squeezed screens, rows read past the bottom of the frame. */
    /* With the pixel size known, the width factor is whichever the (padded)
     * pitch holds: 2x when two samples a pixel fit. */
    if (s_fb_bpp_hint && pitch >= FB_W * s_fb_bpp_hint)
        sx = (s_fb_bpp_hint == 4 && pitch >= FB_W * 8) ? 8 : s_fb_bpp_hint;
    else
        sx = (pitch % FB_W) ? 0 : pitch / FB_W;
    switch (sx) {
    case 2: case 4: bpp = sx; sx = 1; break;
    case 8:         sx = 2; bpp = 4; break;
    default: {
        static uint32_t warned;
        if (warned != pitch) {
            warned = pitch;
            fprintf(stderr, "  [FBWIN] can't show a pitch-%u surface on a %u-wide display\n", pitch, FB_W);
        }
        return;
    }
    }
    if (sx == 2 && !s_fb_aa_known)
        sy = 2;                         /* no hint yet: the dashboard's 2x2 */
    if (sx == 1)
        sy = 1;
#if defined(__XSDK__) || defined(__ORBIS__)
    /* Console: the frame from the GPU's image, guest memory untouched (and
     * written back first when it isn't). */
    if (s_display && sx == 1 && bpp == 4 && nv2a_vk_display_surface) {
        if (nv2a_vk_display_surface(fb_va, pitch, FB_W, FB_H)) {
            __atomic_add_fetch(&s_ready_seq, 1, __ATOMIC_RELAXED);
            return;
        }
    } else if (s_display && nv2a_vk_display_surface) {
        nv2a_vk_display_surface(fb_va, pitch, 0, 0);    /* written back, if left */
    }
#endif
    if (sx == 1 && nv2a_vk_hires_frame) {
        const uint8_t *hp;
        uint32_t hw, hh, hb;
        if (nv2a_vk_hires_frame(fb_va, pitch, &hp, &hw, &hh, &hb)
                && hw % FB_W == 0 && hw <= FB_W * 4 && hh >= FB_H * (hw / FB_W)) {
            size_t n = (size_t)hw * hh * hb;
            if (s->cap < n) {
                uint8_t *p = (uint8_t *)realloc(s->px, n);
                if (!p)
                    return;
                s->px = p;
                s->cap = n;
            }
            /* The frame is the top-left of the surface (it may be taller). */
            memcpy(s->px, hp, (size_t)hw * hh * hb);
            publish_wh(hb, hw, FB_H * (hw / FB_W));
            return;
        }
    }
    need = (size_t)FB_W * FB_H * bpp;
    if (s->cap < need) {
        uint8_t *n = (uint8_t *)realloc(s->px, need);
        if (!n)
            return;
        s->px = n;
        s->cap = need;
    }
    src = (const uint8_t *)(uintptr_t)XBOX_VA8(fb_va);
    if (sx == 1) {
        for (y = 0; y < FB_H; y++)
            memcpy(s->px + (size_t)y * FB_W * bpp, src + (size_t)y * pitch,
                   (size_t)FB_W * bpp);
    } else {
        /* Box filter over the sx x sy samples of each pixel, per channel,
         * which is what the NV2A's AA resolve does on the way to the
         * display. */
        for (y = 0; y < FB_H; y++) {
            const uint8_t *r0 = src + (size_t)(sy * y) * pitch;
            const uint8_t *r1 = sy == 2 ? r0 + pitch : r0;
            uint8_t *d = s->px + (size_t)y * FB_W * 4;
            uint32_t x, c;
            for (x = 0; x < FB_W; x++, d += 4, r0 += 8, r1 += 8)
                for (c = 0; c < 4; c++)
                    d[c] = (uint8_t)((r0[c] + r0[4 + c] + r1[c] + r1[4 + c] + 2) >> 2);
        }
    }
    publish(bpp);
}

/* Called by the pushbuffer executor when the title flips. */
void xbox_FramebufferWindowPresent(uint32_t fb_va, uint32_t pitch)
{
    /* Dekker-style handshake with the close path: each side stores its own
     * flag and then loads the other's, all seq_cst, so either the window sees
     * this present in flight or this present sees the window closing. */
    if (!__atomic_load_n(&s_running, __ATOMIC_SEQ_CST) || !fb_va || !pitch)
        return;
    __atomic_add_fetch(&s_in_present, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&s_running, __ATOMIC_SEQ_CST))
        present_copy(fb_va, pitch);
    __atomic_sub_fetch(&s_in_present, 1, __ATOMIC_SEQ_CST);
}

/* Title bar: "<XBE title> | FPS: n | draws: n", as the GDI window shows it.
 * Written by the loader and the flip, read once a second by the main
 * thread; a torn read shows one stale value for a second. */
static char s_title[128] = "Xbox Recomp";

void xbox_FramebufferWindowSetTitle(const uint16_t *name, int max_chars)
{
    char buf[sizeof s_title];
    size_t o = 0;
    int i;

    /* UTF-16 (the certificate's title) to UTF-8 for SDL. BMP only: a lone
     * surrogate becomes '?'. */
    for (i = 0; i < max_chars && name[i]; i++) {
        uint32_t c = name[i];
        if (c >= 0xD800 && c <= 0xDFFF)
            c = '?';
        if (c < 0x80) {
            if (o + 1 >= sizeof buf) break;
            buf[o++] = (char)c;
        } else if (c < 0x800) {
            if (o + 2 >= sizeof buf) break;
            buf[o++] = (char)(0xC0 | (c >> 6));
            buf[o++] = (char)(0x80 | (c & 0x3F));
        } else {
            if (o + 3 >= sizeof buf) break;
            buf[o++] = (char)(0xE0 | (c >> 12));
            buf[o++] = (char)(0x80 | ((c >> 6) & 0x3F));
            buf[o++] = (char)(0x80 | (c & 0x3F));
        }
    }
    if (o) {
        buf[o] = 0;
        memcpy(s_title, buf, o + 1);
    }
}

void xbox_FramebufferWindowFrameStats(uint32_t draws)
{
    __atomic_add_fetch(&s_flips, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&s_frame_draws, draws, __ATOMIC_RELAXED);
}

/* ── The guest thread ─────────────────────────────────────────────────── */

static int (*s_guest_main)(void);
static volatile int s_guest_rc;
static Uint32 s_guest_done_event;

static void *guest_thread(void *arg)
{
    SDL_Event ev;

    (void)arg;
    xbox_HostThreadPlace(XBOX_THREAD_GUEST);
    s_guest_rc = s_guest_main();
    memset(&ev, 0, sizeof ev);
    ev.type = s_guest_done_event;
    SDL_PushEvent(&ev);
    return NULL;
}

static int start_guest(void)
{
    pthread_attr_t attr;
    pthread_t th;
#if defined(__XSDK__) || defined(__ORBIS__)
    /* Console: the interpreter keeps guest stacks in guest memory. */
    size_t stack = 4u << 20;
#else
    struct rlimit rl;
    size_t stack = 64u << 20;
#endif
    int rc;

#if !defined(__XSDK__) && !defined(__ORBIS__)
    /* At least the main thread's stack (8 MB by default), and generously
     * more: lifted code recurses on the native stack. */
    if (getrlimit(RLIMIT_STACK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY
            && rl.rlim_cur > stack)
        stack = (size_t)rl.rlim_cur;
#endif

    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, stack);
#if defined(__APPLE__)
    /* Same scheduling class as the thread it replaces, so moving the guest
     * off the main thread does not move it to the efficiency cores. */
    {
        qos_class_t qos;
        int rel;
        if (pthread_get_qos_class_np(pthread_self(), &qos, &rel) == 0
                && qos != QOS_CLASS_UNSPECIFIED)
            pthread_attr_set_qos_class_np(&attr, qos, rel);
    }
#endif
    rc = pthread_create(&th, &attr, guest_thread, NULL);
    pthread_attr_destroy(&attr);
    if (rc != 0)
        return 0;
    pthread_detach(th);
    return 1;
}

/* ── The window, on the process main thread ───────────────────────────── */

/* RECOMP_FXAA=1: an edge-smoothing pass over the shown frame (32-bit only),
 * after FXAA's local contrast test and its blend across the edge, without
 * the end-of-edge search. It works on the picture the window shows, never
 * on guest memory, so nothing a title reads back changes. On this thread,
 * not the guest's. */
static inline int fxaa_luma(uint32_t c)
{
    return (int)(((c >> 16) & 0xFF) * 77 + ((c >> 8) & 0xFF) * 150 + (c & 0xFF) * 29) >> 8;
}

static inline uint32_t fxaa_mix(uint32_t a, uint32_t b, int t)   /* t of 256 */
{
    uint32_t r = 0;
    int k;
    for (k = 0; k < 24; k += 8) {
        int ca = (int)((a >> k) & 0xFF), cb = (int)((b >> k) & 0xFF);
        r |= (uint32_t)(ca + (((cb - ca) * t) >> 8)) << k;
    }
    return r;
}

static void fxaa(const uint8_t *src, size_t pitch, uint32_t *dst, unsigned w, unsigned h)
{
    unsigned x, y;
    for (y = 0; y < h; y++) {
        const uint32_t *r = (const uint32_t *)(src + y * pitch);
        const uint32_t *ru = (const uint32_t *)(src + (y ? y - 1 : y) * pitch);
        const uint32_t *rd = (const uint32_t *)(src + (y + 1 < h ? y + 1 : y) * pitch);
        uint32_t *o = dst + (size_t)y * w;
        for (x = 0; x < w; x++) {
            unsigned xl = x ? x - 1 : x, xr = x + 1 < w ? x + 1 : x;
            uint32_t c = r[x];
            int lc = fxaa_luma(c), ln = fxaa_luma(ru[x]), ls = fxaa_luma(rd[x]);
            int lw = fxaa_luma(r[xl]), le = fxaa_luma(r[xr]);
            int mx = lc, mn = lc, range, hz, vt, sub, t;
            if (ln > mx) mx = ln; if (ls > mx) mx = ls; if (lw > mx) mx = lw; if (le > mx) mx = le;
            if (ln < mn) mn = ln; if (ls < mn) mn = ls; if (lw < mn) mn = lw; if (le < mn) mn = le;
            range = mx - mn;
            if (range < 8 || range * 8 < mx) {           /* FXAA's 1/32, 1/8 thresholds */
                o[x] = c;
                continue;
            }
            /* Edge direction from the second differences across each axis,
             * diagonals included as FXAA does. */
            {
                int lnw = fxaa_luma(ru[xl]), lne = fxaa_luma(ru[xr]);
                int lsw = fxaa_luma(rd[xl]), lse = fxaa_luma(rd[xr]);
                hz = abs(lnw + lsw - 2 * lw) + 2 * abs(ln + ls - 2 * lc) + abs(lne + lse - 2 * le);
                vt = abs(lnw + lne - 2 * ln) + 2 * abs(lw + le - 2 * lc) + abs(lsw + lse - 2 * ls);
                /* Subpixel amount: how far the centre is from its 3x3 average. */
                sub = abs(((2 * (ln + ls + lw + le) + lnw + lne + lsw + lse) / 12) - lc) * 256 / range;
            }
            if (sub > 256) sub = 256;
            t = sub * sub / 256 * 3 / 4;                 /* FXAA's subpix 0.75, squared */
            if (t < 64) t = 64;                          /* a real edge: at least a quarter */
            if (hz >= vt) {                              /* horizontal edge: blend vertically */
                uint32_t n = abs(ln - lc) >= abs(ls - lc) ? ru[x] : rd[x];
                o[x] = fxaa_mix(c, n, t / 2);
            } else {
                uint32_t n = abs(lw - lc) >= abs(le - lc) ? r[xl] : r[xr];
                o[x] = fxaa_mix(c, n, t / 2);
            }
        }
    }
}

static int env_on(const char *name)
{
    const char *e = getenv(name);
    return e && *e && *e != '0';
}

/* ── Hosted: frames into a front end's window (RECOMP_HOST_SHM) ─────────
 *
 * No window here. The guest runs on its pthread as usual; this thread copies
 * each published frame into the shared file (xbhost_shm.h), turns the host's
 * key state into key events for the pad stand-in, and exits when the host
 * asks or goes away. Game controllers are read by this process, as always:
 * SDL delivers them without a window once background events are allowed. */
static int host_shm_main(const char *path, int (*guest_main)(void))
{
    XbHostShm *shm;
    uint8_t keys[512];
    uint64_t shown_seq = 0;
#if defined(XBOX_PVIDEO_HOST)
    uint64_t shown_pv = 0;
#endif
    pid_t parent = getppid();
    int fd, fx = env_on("RECOMP_FXAA"), guest_done = 0;

    fd = open(path, O_RDWR);
    if (fd < 0) {
        fprintf(stderr, "  [HOST] cannot open %s; running headless\n", path);
        return guest_main();
    }
    shm = (XbHostShm *)mmap(NULL, XBHOST_FILE_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (shm == MAP_FAILED || shm->magic != XBHOST_MAGIC || shm->version != XBHOST_VERSION) {
        fprintf(stderr, "  [HOST] %s is not a version %u host buffer; running headless\n",
                path, XBHOST_VERSION);
        return guest_main();
    }

    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
    if (SDL_Init(SDL_INIT_EVENTS | SDL_INIT_GAMECONTROLLER) != 0) {
        fprintf(stderr, "  [HOST] SDL unavailable (%s); running headless\n", SDL_GetError());
        return guest_main();
    }
    s_guest_done_event = SDL_RegisterEvents(2);
    s_frame_event = s_guest_done_event + 1;
    s_guest_main = guest_main;
    xbox_InputSetMainPump(1);
    xbox_InputDeviceEvent(NULL);    /* the pads already there */
    xbox_InputSdlInit();
    memset(keys, 0, sizeof keys);
    shm->game_pid = (uint32_t)getpid();
    /* No window of our own: when the host goes, so do we, at once, even if
     * it dies without asking (the getppid check below covers a host that
     * was already gone). */
    prctl(PR_SET_PDEATHSIG, SIGTERM, 0, 0, 0);
    if (getppid() != parent)
        recomp_quit(0);
    s_running = 1;
    if (!start_guest()) {
        s_running = 0;
        xbox_InputSetMainPump(0);
        return guest_main();
    }
    fprintf(stderr, "  [HOST] frames go to %s; no window of our own\n", path);

    while (!guest_done) {
        SDL_Event ev;
        uint64_t seq;
        int sc;

        /* Woken by each frame; the timeout keeps keys and quit responsive. */
        if (SDL_WaitEventTimeout(&ev, 8)) {
            do {
                xbox_InputDeviceEvent(&ev);
                if (ev.type == s_guest_done_event)
                    guest_done = 1;
                else if (ev.type == s_frame_event)
                    __atomic_store_n(&s_wake_pending, 0, __ATOMIC_RELEASE);
            } while (SDL_PollEvent(&ev));
        }
        if (shm->quit || getppid() != parent)
            break;

        /* The host's keys, as the events a window would have delivered. */
        for (sc = 1; sc < 512; sc++) {
            uint8_t k = shm->keys[sc] ? 1 : 0;
            if (k == keys[sc])
                continue;
            keys[sc] = k;
            memset(&ev, 0, sizeof ev);
            ev.type = k ? SDL_KEYDOWN : SDL_KEYUP;
            ev.key.keysym.scancode = (SDL_Scancode)sc;
            ev.key.keysym.sym = SDL_GetKeyFromScancode((SDL_Scancode)sc);
            xbox_InputSdlEvent(&ev);
        }

        pthread_mutex_lock(&s_lock);
        seq = s_ready_seq;
        if (seq != shown_seq) {
            int t = s_front;
            s_front = s_ready;
            s_ready = t;
        }
        pthread_mutex_unlock(&s_lock);
#if defined(XBOX_PVIDEO_HOST)
        {
            uint64_t pvs = pv_seq();
            if (seq == shown_seq && pvs == shown_pv)
                continue;
            shown_pv = pvs;
        }
#else
        if (seq == shown_seq)
            continue;
#endif
        shown_seq = seq;

        {
            const struct fb_slot *f = &s_slot[s_front];
            uint32_t w = f->w ? f->w : FB_W, h = f->h ? f->h : FB_H, y, x, slot;
            uint32_t latest = shm->latest, reading = shm->reading;
            uint8_t *dst;
#if defined(XBOX_PVIDEO_HOST)
            const uint32_t *ovl = NULL;
            /* The movie overlay over the frame (over black before the
             * first flip). */
            if (f->px && (f->bpp == 2 || f->bpp == 4))
                ovl = pv_compose(f->px, f->bpp, (size_t)w * f->bpp, w, h);
            else if ((ovl = pv_compose(NULL, 0, 0, 0, 0)) != NULL) {
                w = FB_W;
                h = FB_H;
            }
            if ((!ovl && !f->px) || w > XBHOST_MAX_W || h > XBHOST_MAX_H)
                continue;
#else
            if (!f->px || w > XBHOST_MAX_W || h > XBHOST_MAX_H)
                continue;
#endif
            for (slot = 0; slot < XBHOST_SLOTS; slot++)
                if ((!shm->frame_seq || slot != latest) && slot != reading)
                    break;
            if (slot == XBHOST_SLOTS)
                continue;
            dst = xbhost_slot(shm, slot);
#if defined(XBOX_PVIDEO_HOST)
            if (ovl && fx && w == FB_W) {
                fxaa((const uint8_t *)ovl, (size_t)w * 4, (uint32_t *)dst, w, h);
            } else if (ovl) {
                memcpy(dst, ovl, (size_t)w * h * 4);
            } else
#endif
            if (f->bpp == 4 && fx && w == FB_W) {
                fxaa(f->px, (size_t)w * 4, (uint32_t *)dst, w, h);
            } else if (f->bpp == 4) {
                memcpy(dst, f->px, (size_t)w * h * 4);
            } else if (f->bpp == 2) {
                const uint16_t *s16 = (const uint16_t *)f->px;
                uint32_t *d32 = (uint32_t *)dst;
                for (y = 0; y < h; y++)
                    for (x = 0; x < w; x++) {
                        uint16_t c = s16[(size_t)y * w + x];
                        uint32_t r = (c >> 11) & 31, g = (c >> 5) & 63, b = c & 31;
                        d32[(size_t)y * w + x] = ((r << 3 | r >> 2) << 16) |
                                                 ((g << 2 | g >> 4) << 8) | (b << 3 | b >> 2);
                    }
            } else {
                continue;
            }
            shm->w[slot] = w;
            shm->h[slot] = h;
            snprintf(shm->title, sizeof shm->title, "%s", s_title);
            __atomic_store_n(&shm->latest, slot, __ATOMIC_RELEASE);
            __atomic_add_fetch(&shm->frame_seq, 1, __ATOMIC_RELEASE);
        }
    }

    __atomic_store_n(&s_running, 0, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&s_in_present, __ATOMIC_SEQ_CST))
        sched_yield();
    fprintf(stderr, "  [HOST] %s\n", guest_done ? "guest returned" : "host asked us to quit");
    fflush(stdout);
    fflush(stderr);
    if (!guest_done)
        recomp_quit(0);
    return s_guest_rc;
}

int xbox_HostWindowMain(int (*guest_main)(void))
{
    SDL_Window *win;
    SDL_Renderer *ren;
    SDL_Texture *tex = NULL;
    uint32_t tex_bpp = 0, tex_w = 0, tex_h = 0, fw = FB_W, fh = FB_H;
    uint64_t shown_seq = 0, t_title = 0, flips_title = 0;
#if defined(XBOX_PVIDEO_HOST)
    uint64_t shown_pv = 0;
#endif
    const char *e;
    int vsync, scale, quit = 0, guest_done = 0, dirty = 1;

    /* Ctrl-C and SIGTERM keep their default meaning; SDL would turn them
     * into an SDL_QUIT that a headless run never reads. Set before the
     * headless return: audio and input start SDL subsystems there too. */
    SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
    if (!env_on("RECOMP_FB_WINDOW") || env_on("RECOMP_HEADLESS"))
        return guest_main();
    e = getenv("RECOMP_HOST_SHM");
    if (e && *e)
        return host_shm_main(e, guest_main);

    e = getenv("RECOMP_PRESENT_VSYNC");
    vsync = !e || env_on("RECOMP_PRESENT_VSYNC");
    e = getenv("RECOMP_WINDOW_SCALE");
    scale = e ? atoi(e) : 2;
    if (scale < 1 || scale > 8)
        scale = 2;

#if defined(__XSDK__) || defined(__ORBIS__)
    /* No windows on console: flips go to the display (publish_wh), and the
     * guest runs on this thread. */
    if (nv2a_vk_display_frame) {
        fprintf(stderr, "  [FBWIN] Console: frames go to the display through Vulkan\n");
        s_display = 1;
        s_running = 1;
        /* The pads (SDL-xenon's xsdk joystick driver): with no window's
         * SDL_Init, nothing else starts SDL's game controllers. */
        xbox_InputInit();
        return guest_main();
    }
#endif
    SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "nearest");
    if (SDL_Init(FBWIN_SDL_SUBSYSTEMS) != 0) {
        fprintf(stderr, "  [FBWIN] SDL video unavailable (%s); running headless\n",
                SDL_GetError());
        return guest_main();
    }
    /* Honor the same fullscreen environment setting as the Windows presenter. */
    Uint32 window_flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI;
    if (env_on("RECOMP_FULLSCREEN"))
        window_flags |= SDL_WINDOW_FULLSCREEN_DESKTOP;

    /* RECOMP_VIDEO_WIDESCREEN=1 tells the title the console is set to 16:9
     * (kernel_xbox.c, video_flags). A title that honours it renders an
     * anamorphic 640x480 -- squeezed horizontally -- as it would for a 16:9
     * TV, so the window shows it stretched to 16:9. A title without 16:9
     * support ignores the flag and is shown stretched too. */
    int disp_w = env_on("RECOMP_VIDEO_WIDESCREEN") ? (int)(FB_H * 16u / 9u) : (int)FB_W;

    win = SDL_CreateWindow(s_title, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                           disp_w * scale, (int)FB_H * scale,
                           window_flags);
    ren = win ? SDL_CreateRenderer(win, -1,
                                   vsync ? SDL_RENDERER_PRESENTVSYNC : 0)
              : NULL;
    if (!ren) {
        fprintf(stderr, "  [FBWIN] SDL window/renderer failed (%s); running headless\n",
                SDL_GetError());
        if (win)
            SDL_DestroyWindow(win);
        SDL_QuitSubSystem(FBWIN_SDL_SUBSYSTEMS);
        return guest_main();
    }
    SDL_RenderSetLogicalSize(ren, disp_w, (int)FB_H);
    {
        SDL_RendererInfo ri;
        if (SDL_GetRendererInfo(ren, &ri) == 0)
            fprintf(stderr, "  [FBWIN] framebuffer window open (%ux%u, SDL %s renderer,"
                    " vsync %s); guest runs on a pthread\n",
                    FB_W, FB_H, ri.name, vsync ? "on" : "off");
    }

    s_guest_done_event = SDL_RegisterEvents(2);
    if (s_guest_done_event == (Uint32)-1) {
        fprintf(stderr, "  [FBWIN] SDL_RegisterEvents failed; running headless\n");
        SDL_DestroyRenderer(ren);
        SDL_DestroyWindow(win);
        SDL_QuitSubSystem(FBWIN_SDL_SUBSYSTEMS);
        return guest_main();
    }
    s_frame_event = s_guest_done_event + 1;
    s_guest_main = guest_main;
    /* This thread pumps SDL events from here on, which also updates the
     * game controllers; the input layer then only reads them. */
    xbox_InputSetMainPump(1);
    xbox_InputDeviceEvent(NULL);    /* the pads already there */
    xbox_InputSdlInit();
    s_running = 1;
    if (!start_guest()) {
        fprintf(stderr, "  [FBWIN] cannot start the guest thread; running headless\n");
        s_running = 0;
        xbox_InputSetMainPump(0);
        SDL_DestroyRenderer(ren);
        SDL_DestroyWindow(win);
        SDL_QuitSubSystem(FBWIN_SDL_SUBSYSTEMS);
        return guest_main();
    }

    while (!quit && !guest_done) {
        SDL_Event ev;
        uint64_t seq, now;
        const uint8_t *px = NULL;
        uint32_t bpp = 0, pitch = 0;

        /* Before the first flip, poll at the display rate: the window then
         * reads the display surface itself. After, the flip's event wakes
         * the loop. */
        if (SDL_WaitEventTimeout(&ev, shown_seq ? 100 : 16)) {
            do {
                /* Keys for the pad stand-in, and the window events that
                 * release them; it only reads the event. */
                xbox_InputSdlEvent(&ev);
                xbox_InputDeviceEvent(&ev);
                if (ev.type == SDL_QUIT)
                    quit = 1;
                else if (ev.type == s_guest_done_event)
                    guest_done = 1;
                else if (ev.type == s_frame_event)
                    __atomic_store_n(&s_wake_pending, 0, __ATOMIC_RELEASE);
                else if (ev.type == SDL_WINDOWEVENT
                         && (ev.window.event == SDL_WINDOWEVENT_EXPOSED
                             || ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED))
                    dirty = 1;
            } while (SDL_PollEvent(&ev));
        }

        pthread_mutex_lock(&s_lock);
        seq = s_ready_seq;
        if (seq != shown_seq) {
            int t = s_front;
            s_front = s_ready;
            s_ready = t;
        }
        pthread_mutex_unlock(&s_lock);

        if (seq != shown_seq) {
            shown_seq = seq;
            px = s_slot[s_front].px;
            bpp = s_slot[s_front].bpp;
            fw = s_slot[s_front].w ? s_slot[s_front].w : FB_W;
            fh = s_slot[s_front].h ? s_slot[s_front].h : FB_H;
            pitch = fw * bpp;
        } else if (!shown_seq && s_fb_va && s_fb_pitch) {
            /* No flip yet: the display surface, as the GDI window reads it. */
            bpp = s_fb_pitch / FB_W;
            pitch = s_fb_pitch;
            fw = FB_W;
            fh = FB_H;
            if (bpp == 2 || bpp == 4)
                px = (const uint8_t *)(uintptr_t)XBOX_VA8(s_fb_va);
        }
#if defined(XBOX_PVIDEO_HOST)
        {
            /* A new movie frame (or the overlay going away) redraws the
             * last frame with it, flip or not. */
            uint64_t pvs = pv_seq();
            int changed = pvs != shown_pv;
            shown_pv = pvs;
            if (changed && !px && shown_seq && s_slot[s_front].px) {
                px = s_slot[s_front].px;
                bpp = s_slot[s_front].bpp;
                fw = s_slot[s_front].w ? s_slot[s_front].w : FB_W;
                fh = s_slot[s_front].h ? s_slot[s_front].h : FB_H;
                pitch = fw * bpp;
            }
            if (px || changed) {
                const uint32_t *c = pv_compose(px, bpp, pitch, px ? fw : 0, px ? fh : 0);
                if (c) {
                    if (!px) {
                        fw = FB_W;
                        fh = FB_H;
                    }
                    px = (const uint8_t *)c;
                    bpp = 4;
                    pitch = fw * 4;
                }
            }
        }
#endif
        if (px) {
            if (!tex || bpp != tex_bpp || fw != tex_w || fh != tex_h) {
                if (tex)
                    SDL_DestroyTexture(tex);
                tex = SDL_CreateTexture(ren, bpp == 4 ? SDL_PIXELFORMAT_RGB888
                                                      : SDL_PIXELFORMAT_RGB565,
                                        SDL_TEXTUREACCESS_STREAMING,
                                        (int)fw, (int)fh);
                tex_bpp = bpp;
                tex_w = fw;
                tex_h = fh;
#if SDL_VERSION_ATLEAST(2, 0, 12)
                /* A frame above 640x480 is filtered into the window, which
                 * is usually smaller than it; nearest would alias it again. */
                if (tex && fw > FB_W)
                    SDL_SetTextureScaleMode(tex, SDL_ScaleModeLinear);
#endif
            }
            if (tex) {
                static int fx = -1;
                static uint32_t *fxbuf;
                if (fx < 0)
                    fx = env_on("RECOMP_FXAA");
                if (fx && bpp == 4 && fw == FB_W && (fxbuf || (fxbuf = malloc((size_t)768u * FB_H * 4)))) {
                    fxaa(px, pitch, fxbuf, FB_W, FB_H);
                    SDL_UpdateTexture(tex, NULL, fxbuf, (int)FB_W * 4);
                } else {
                    SDL_UpdateTexture(tex, NULL, px, (int)pitch);
                }
            }
            dirty = 1;
        }
        if (dirty) {
            dirty = 0;
            SDL_SetRenderDrawColor(ren, 0, 0, 0, 255);
            SDL_RenderClear(ren);
            if (tex) {
                /* 640 and 720 wide are anamorphic: the TV stretches them to
                 * the screen. A wider mode (768x480) is drawn at its own
                 * shape, centred, with bars at the sides. */
                int lw, lh;
                SDL_RenderGetLogicalSize(ren, &lw, &lh);
                if (FB_W > 720u && lw && lh) {
                    SDL_Rect d;
                    d.h = lh;
                    d.w = (int)((uint64_t)lh * FB_W / FB_H);
                    if (d.w > lw) d.w = lw;
                    d.x = (lw - d.w) / 2;
                    d.y = 0;
                    SDL_RenderCopy(ren, tex, NULL, &d);
                } else {
                    SDL_RenderCopy(ren, tex, NULL, NULL);
                }
            }
            SDL_RenderPresent(ren);
        }

        now = now_ms();
        if (now - t_title >= 1000) {
            uint64_t f = __atomic_load_n(&s_flips, __ATOMIC_RELAXED);
            char tb[192];
            snprintf(tb, sizeof tb, "%s | FPS: %.1f | draws: %u", s_title,
                     t_title ? (double)(f - flips_title) * 1000.0 / (double)(now - t_title)
                             : 0.0,
                     (unsigned)__atomic_load_n(&s_frame_draws, __ATOMIC_RELAXED));
            SDL_SetWindowTitle(win, tb);
            t_title = now;
            flips_title = f;
        }
    }

    /* No present may be mid-publish (it pushes an SDL event) once SDL goes. */
    __atomic_store_n(&s_running, 0, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&s_in_present, __ATOMIC_SEQ_CST))
        sched_yield();
    fprintf(stderr, "  [FBWIN] %s\n", quit ? "window closed" : "guest returned");
    fflush(stdout);
    fflush(stderr);

    /* Window and renderer go first, on this thread as AppKit wants. SDL_Quit
     * is only safe once nothing else uses SDL: the USB and guest threads read
     * the game controllers, so with one open SDL stays up and exit()
     * reclaims it. The main-pump flag stays set, so those threads do not
     * start calling SDL_GameControllerUpdate while SDL goes down. */
    if (tex)
        SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    if (!xbox_InputAnyOpen())
        SDL_Quit();
    else
        SDL_QuitSubSystem(FBWIN_SDL_SUBSYSTEMS);
    if (quit)
        recomp_quit(0);
    return s_guest_rc;
}

#endif /* !_WIN32 */
