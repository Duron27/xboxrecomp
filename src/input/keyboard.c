/*
 * The keyboard as a pad on port 0. See keyboard.h.
 *
 * A title that waits on PRESS START is unreachable on a machine with no
 * controller plugged in, which is most machines someone brings this up on.
 * The whole point of a recompilation is to be able to look at the thing
 * running, and a build nobody can press a button in cannot be looked at.
 *
 * Off by default, because a keyboard silently acting as player 1 is
 * surprising when a real pad is what you meant to use. RECOMP_KEYBOARD=1
 * turns it on. It only ever answers for port 0, and is merged on top of a
 * pad connected there (xinput_device.c), so a real controller keeps working.
 *
 * Keys come from the game's window, which only receives them while it has
 * the focus, so typing in another window does not drive the game. Losing
 * the focus releases every key, or a key held across Alt-Tab or Cmd-Tab
 * would stay held for ever.
 */
#include "keyboard.h"
#include "input_map.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "platform/host_time.h"

/* Reading this needs no lock. Each entry is written only by the window's
 * thread and read only by the game's poll, one byte at a time, and a press
 * seen a poll late is indistinguishable from one made a poll later. */
static volatile unsigned char s_key_down[256];
static volatile long s_key_presses[256];       /* xbox_FramebufferKeyPresses */

#if defined(__linux__) && !defined(__ORBIS__) && !defined(__XSDK__)
/* Desktop: a tap reads as held for at least KEY_TAP_MS. The pad is polled,
 * and a title polling slower than a quick key tap (one title
 * at its frame rate) saw the key up at every poll and never the press; a
 * controller button is never let go that fast. RECOMP_KEY_TAP_MS changes
 * it, 0 off. */
#define XBOX_KEY_TAP_HOLD 1
static volatile uint64_t s_key_hold_until[256];   /* ms, monotonic */

static uint64_t key_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

static unsigned key_tap_ms(void)
{
    static int ms = -1;
    if (ms < 0) {
        const char *e = getenv("RECOMP_KEY_TAP_MS");
        ms = e && *e ? atoi(e) : 120;
        if (ms < 0) ms = 0;
    }
    return (unsigned)ms;
}
#endif

void xbox_InputKeySet(int vk, int down)
{
    if ((unsigned)vk < 256) {
#if defined(XBOX_KEY_TAP_HOLD)
        if (down && !s_key_down[vk])
            s_key_hold_until[vk] = key_now_ms() + key_tap_ms();
#endif
        if (down && !s_key_down[vk])
            s_key_presses[vk]++;
        s_key_down[vk] = down ? 1 : 0;
    }
}

int xbox_FramebufferKeyPresses(int vk)
{
    long n;
    if ((unsigned)vk > 255)
        return 0;
    n = s_key_presses[vk];
    s_key_presses[vk] -= n;
    return (int)n;
}

void xbox_InputKeysClear(void)
{
    memset((void *)s_key_down, 0, sizeof s_key_down);
#if defined(XBOX_KEY_TAP_HOLD)
    memset((void *)s_key_hold_until, 0, sizeof s_key_hold_until);
#endif
}

/* Mouse look: motion the window saw since the game last polled, in mouse
 * counts. Written by the window's thread, drained by the poll. */
static long s_mouse_dx, s_mouse_dy;

void xbox_InputMouseMove(int dx, int dy)
{
    __atomic_add_fetch(&s_mouse_dx, dx, __ATOMIC_RELAXED);
    __atomic_add_fetch(&s_mouse_dy, dy, __ATOMIC_RELAXED);
}

static double env_num(const char *name, double def)
{
    const char *v = getenv(name);
    double d = v && *v ? strtod(v, NULL) : 0.0;
    return d > 0.0 ? d : def;
}

/* The mouse's speed as a right-stick deflection: the title turns at a rate
 * set by the deflection, so speed (counts per second, not counts per poll)
 * keeps the turn the same whatever the poll rate. A poll that saw no motion
 * keeps the last deflection for MOUSE_HOLD seconds, so polling faster than
 * the mouse reports does not flicker the stick to centre and back. Small
 * motions start at RECOMP_MOUSE_DZ of full throw so the title's own dead
 * zone does not eat them. RECOMP_MOUSE_SENS scales, RECOMP_MOUSE_INVERT_Y
 * flips the vertical. Returns 0 while the mouse is still. */
static int mouse_stick(short *rx, short *ry)
{
    static double last_t, hold_x, hold_y, hold_until;
    double t, dt, sens, full, dz, v[2], out[2];
    long dx = __atomic_exchange_n(&s_mouse_dx, 0, __ATOMIC_RELAXED);
    long dy = __atomic_exchange_n(&s_mouse_dy, 0, __ATOMIC_RELAXED);
    int i;

    t = xbox_HostNowNs() * 1e-9;
    dt = t - last_t;
    last_t = t;
    if (!dx && !dy) {
        if (t < hold_until) {
            *rx = (short)hold_x; *ry = (short)hold_y;
            return 1;
        }
        return 0;
    }
    if (dt < 1.0 / 240.0) dt = 1.0 / 240.0;
    if (dt > 0.1) dt = 0.1;
    sens = env_num("RECOMP_MOUSE_SENS", 1.0);
    full = env_num("RECOMP_MOUSE_FULL", 1200.0);  /* counts/s for full throw */
    dz = env_num("RECOMP_MOUSE_DZ", 0.25);
    v[0] = dx / dt * sens;
    v[1] = dy / dt * sens;     /* mouse up is stick down: look up, as titles read it */
    if (getenv("RECOMP_MOUSE_INVERT_Y"))
        v[1] = -v[1];
    for (i = 0; i < 2; i++) {
        double m = fabs(v[i]) / full;
        if (m == 0.0) { out[i] = 0.0; continue; }
        m = dz + (1.0 - dz) * (m > 1.0 ? 1.0 : m);
        out[i] = (v[i] < 0 ? -m : m) * 32767.0;
    }
    hold_x = out[0]; hold_y = out[1];
    hold_until = t + 0.05;
    *rx = (short)out[0]; *ry = (short)out[1];
    return 1;
}

int xbox_InputWin32SideVk(int vk, uint32_t lparam)
{
    unsigned scan = (lparam >> 16) & 0xFF;
    int extended = (lparam >> 24) & 1;

    switch (vk) {
    case XBOX_VK_SHIFT:
        /* Right Shift is its own scan code, not an extended key. */
        return scan == 0x36 ? XBOX_VK_RSHIFT : XBOX_VK_LSHIFT;
    case XBOX_VK_CONTROL:
        return extended ? XBOX_VK_RCONTROL : XBOX_VK_LCONTROL;
    case XBOX_VK_MENU:
        return extended ? XBOX_VK_RMENU : XBOX_VK_LMENU;
    }
    return 0;
}

int xbox_InputWin32MouseVk(unsigned msg, uint32_t wparam, int *down)
{
    /* winuser.h's message numbers; no window header here. */
    switch (msg) {
    case 0x0201: *down = 1; return XBOX_VK_LBUTTON;   /* WM_LBUTTONDOWN */
    case 0x0202: *down = 0; return XBOX_VK_LBUTTON;   /* WM_LBUTTONUP */
    case 0x0204: *down = 1; return XBOX_VK_RBUTTON;   /* WM_RBUTTONDOWN */
    case 0x0205: *down = 0; return XBOX_VK_RBUTTON;   /* WM_RBUTTONUP */
    case 0x0207: *down = 1; return XBOX_VK_MBUTTON;   /* WM_MBUTTONDOWN */
    case 0x0208: *down = 0; return XBOX_VK_MBUTTON;   /* WM_MBUTTONUP */
    case 0x020B:                                      /* WM_XBUTTONDOWN */
    case 0x020C:                                      /* WM_XBUTTONUP */
        *down = msg == 0x020B;
        switch (wparam >> 16) {                       /* GET_XBUTTON_WPARAM */
        case 1: return XBOX_VK_XBUTTON1;
        case 2: return XBOX_VK_XBUTTON2;
        }
        return 0;
    }
    return 0;
}

int xbox_FramebufferKeyDown(int vk)
{
    if ((unsigned)vk > 255)
        return 0;
    return s_key_down[vk] != 0;
}

/* The one map, on every host. Z X C V for A B X Y is the usual emulator
 * row. The left thumb is W/S/A/D, because Mac laptops have no numeric
 * keypad and a title may walk on the stick, not the d-pad; keypad 8/2/4/6
 * drive the left stick too. Arrows stay the d-pad: as a stick
 * too they would feed the menus two sources for one press. */
const xbox_key_row xbox_key_map[] = {
    { "Up arrow",        { XBOX_VK_UP },     XBOX_KEY_BUTTON, XBOX_GAMEPAD_DPAD_UP,     0, "D-pad up" },
    { "Down arrow",      { XBOX_VK_DOWN },   XBOX_KEY_BUTTON, XBOX_GAMEPAD_DPAD_DOWN,   0, "D-pad down" },
    { "Left arrow",      { XBOX_VK_LEFT },   XBOX_KEY_BUTTON, XBOX_GAMEPAD_DPAD_LEFT,   0, "D-pad left" },
    { "Right arrow",     { XBOX_VK_RIGHT },  XBOX_KEY_BUTTON, XBOX_GAMEPAD_DPAD_RIGHT,  0, "D-pad right" },
    { "Enter",           { XBOX_VK_RETURN }, XBOX_KEY_BUTTON, XBOX_GAMEPAD_START,       0, "START" },
    { "Backspace",       { XBOX_VK_BACK },   XBOX_KEY_BUTTON, XBOX_GAMEPAD_BACK,        0, "BACK" },
    { "Shift",           { XBOX_VK_SHIFT },  XBOX_KEY_BUTTON, XBOX_GAMEPAD_LEFT_THUMB,  0, "Left stick click" },
    { "Ctrl",            { XBOX_VK_CONTROL },XBOX_KEY_BUTTON, XBOX_GAMEPAD_RIGHT_THUMB, 0, "Right stick click" },
    { "Z",               { 'Z' },            XBOX_KEY_ANALOG, XBOX_BUTTON_A,            0, "A" },
    { "X",               { 'X' },            XBOX_KEY_ANALOG, XBOX_BUTTON_B,            0, "B" },
    { "C",               { 'C' },            XBOX_KEY_ANALOG, XBOX_BUTTON_X,            0, "X" },
    { "V",               { 'V' },            XBOX_KEY_ANALOG, XBOX_BUTTON_Y,            0, "Y" },
    { "Q",               { 'Q' },            XBOX_KEY_ANALOG, XBOX_BUTTON_WHITE,        0, "White" },
    { "E",               { 'E' },            XBOX_KEY_ANALOG, XBOX_BUTTON_BLACK,        0, "Black" },
    { "1",               { '1' },            XBOX_KEY_ANALOG, XBOX_BUTTON_LTRIGGER,     0, "Left trigger" },
    { "3",               { '3' },            XBOX_KEY_ANALOG, XBOX_BUTTON_RTRIGGER,     0, "Right trigger" },
    { "W or keypad 8",   { 'W', XBOX_VK_NUMPAD8 }, XBOX_KEY_AXIS, XBOX_KEY_LY, +1, "Left stick up" },
    { "S or keypad 2",   { 'S', XBOX_VK_NUMPAD2 }, XBOX_KEY_AXIS, XBOX_KEY_LY, -1, "Left stick down" },
    { "A or keypad 4",   { 'A', XBOX_VK_NUMPAD4 }, XBOX_KEY_AXIS, XBOX_KEY_LX, -1, "Left stick left" },
    { "D or keypad 6",   { 'D', XBOX_VK_NUMPAD6 }, XBOX_KEY_AXIS, XBOX_KEY_LX, +1, "Left stick right" },
    { "I",               { 'I' },            XBOX_KEY_AXIS,   XBOX_KEY_RY,             +1, "Right stick up" },
    { "K",               { 'K' },            XBOX_KEY_AXIS,   XBOX_KEY_RY,             -1, "Right stick down" },
    { "J",               { 'J' },            XBOX_KEY_AXIS,   XBOX_KEY_RX,             -1, "Right stick left" },
    { "L",               { 'L' },            XBOX_KEY_AXIS,   XBOX_KEY_RX,             +1, "Right stick right" },
};
const size_t xbox_key_map_count = sizeof xbox_key_map / sizeof xbox_key_map[0];

/* The control a row of the map drives. The digital controls are the
 * wButtons bits in order and the analog ones the bAnalogButtons[] slots
 * (input_map.h), so the row's target says which. */
static int row_control(const xbox_key_row *r)
{
    static const uint8_t axis_control[4][2] = {      /* [axis][sign > 0] */
        [XBOX_KEY_LX] = { INPUT_LSTICK_LEFT, INPUT_LSTICK_RIGHT },
        [XBOX_KEY_LY] = { INPUT_LSTICK_DOWN, INPUT_LSTICK_UP },
        [XBOX_KEY_RX] = { INPUT_RSTICK_LEFT, INPUT_RSTICK_RIGHT },
        [XBOX_KEY_RY] = { INPUT_RSTICK_DOWN, INPUT_RSTICK_UP },
    };
    int bit;

    switch (r->kind) {
    case XBOX_KEY_BUTTON:
        for (bit = 0; bit < 8; bit++)
            if (r->target == 1u << bit)
                return INPUT_DPAD_UP + bit;
        break;
    case XBOX_KEY_ANALOG:
        if (r->target < 8)
            return INPUT_A + r->target;
        break;
    case XBOX_KEY_AXIS:
        if (r->target < 4)
            return axis_control[r->target][r->sign > 0];
        break;
    }
    return -1;
}

void xbox_InputKeyboardBindings(InputBindings *b)
{
    memset(b, 0, sizeof *b);
    /* Full deflection on a diagonal, as this map has always given. */
    b->diagonal = INPUT_DIAGONAL_FULL;
    for (size_t i = 0; i < xbox_key_map_count; i++) {
        const xbox_key_row *r = &xbox_key_map[i];
        int c = row_control(r);
        for (int k = 0; k < 2; k++)
            if (c >= 0 && r->vk[k] && b->count[c] < INPUT_BINDINGS_PER_CONTROL)
                b->key[c][b->count[c]++] = r->vk[k];
    }
}

void xbox_InputKeyboardState(XBOX_INPUT_STATE *out)
{
    static DWORD packet;
    InputBindings b;
    uint8_t down[INPUT_KEY_COUNT];

    /* One snapshot of the table, so a poll sees one set of keys. */
    for (int vk = 0; vk < INPUT_KEY_COUNT; vk++)
        down[vk] = s_key_down[vk];
#if defined(XBOX_KEY_TAP_HOLD)
    {
        uint64_t now = key_now_ms();
        for (int vk = 0; vk < INPUT_KEY_COUNT && vk < 256; vk++)
            if (!down[vk] && now < s_key_hold_until[vk])
                down[vk] = 1;
    }
#endif
    xbox_InputKeyboardBindings(&b);

    memset(out, 0, sizeof *out);
    /* Buttons set their bit, analog keys read 255 (a title that reads
     * these as a pressure never sees a press if they are 1), stick keys
     * are full deflection and opposite keys cancel. */
    xbox_InputMap_KeysResolve(&b, down, &out->Gamepad);
    /* The mouse owns the right stick while it moves; I J K L otherwise. */
    {
        short rx, ry;
        if (mouse_stick(&rx, &ry)) {
            out->Gamepad.sThumbRX = rx;
            out->Gamepad.sThumbRY = ry;
        }
    }

    /* The title's input layer looks for button edges, so the packet number
     * has to move whenever the state does or a press is never noticed. */
    out->dwPacketNumber = ++packet;
}

int xbox_InputKeyboardPoll(XBOX_INPUT_STATE *out)
{
    const char *v = getenv("RECOMP_KEYBOARD");
    if (!v || !*v || *v == '0')
        return 0;
    xbox_InputKeyboardState(out);
    return 1;
}
