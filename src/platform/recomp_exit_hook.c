/*
 * recomp_exit_hook.c - the hook a window runs before ExitProcess
 * (recomp_exit_hook.h).
 */
#include "recomp_exit_hook.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

/* Set by whichever thread notes the first miss, read by the window thread:
 * an aligned pointer store, so the reader sees the old or the new hook. */
static recomp_exit_hook_fn volatile s_hook;

void recomp_exit_hook_set(recomp_exit_hook_fn fn)
{
    s_hook = fn;
}

void recomp_exit_hook_run(const char *why)
{
    recomp_exit_hook_fn fn = s_hook;
    if (fn != NULL)
        fn(why);
}

int recomp_at_exit(void (*fn)(void))
{
    int r = atexit(fn);
#if !defined(_WIN32) && !defined(__APPLE__)
    at_quick_exit(fn);
#endif
    return r;
}

/* A loader inside a front end (Theseus on the PS4): ending the process
 * would drop the player on the system menu, so the front end takes over
 * instead -- it relaunches itself into its dashboard, or into the next image
 * of a quick reboot. Plain pointers, not weak symbols: the PS4's FSELF
 * builder rejects an unresolved weak reference. NULL: exit as usual. */
void (*recomp_host_return)(int code);
void (*recomp_host_relaunch)(const char *xbe, const char *page_file);

void recomp_quit(int code)
{
    fflush(NULL);
    if (recomp_host_return)
        recomp_host_return(code);
#if !defined(_WIN32) && !defined(__APPLE__)
    quick_exit(code);
#else
    exit(code);
#endif
}
