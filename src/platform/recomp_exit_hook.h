/*
 * recomp_exit_hook.h - work that must run when a window ends the process.
 *
 * The Win32 windows end the run with ExitProcess, which skips atexit. The
 * kernel's exit-time reports (the missing-file summary) register here, and
 * each window calls recomp_exit_hook_run before ExitProcess. It lives in the
 * platform layer because the D3D library is linked without the kernel in
 * its standalone tests, so it cannot call the kernel by name.
 */
#ifndef RECOMP_EXIT_HOOK_H
#define RECOMP_EXIT_HOOK_H

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*recomp_exit_hook_fn)(const char *why);

/* One hook; a second call replaces the first. Any thread. */
void recomp_exit_hook_set(recomp_exit_hook_fn fn);

/* Calls the hook, if one is set, with why ("window"). */
void recomp_exit_hook_run(const char *why);

/* Ends the run while other threads may still be inside the GPU driver
 * (a window closed, the host said quit, the title went back to the
 * dashboard). exit() would run the driver's own teardown under those
 * threads -- the NVIDIA driver faults in vk_present_sync -- so this flushes
 * stdio and runs only our handlers (registered with recomp_at_exit) through
 * quick_exit. */
void recomp_quit(int code);

/* atexit + at_quick_exit: runs on a normal exit and on recomp_quit. */
int recomp_at_exit(void (*fn)(void));

/* Set by a front end that hosts the loader in its own process (see
 * recomp_exit_hook.c); recomp_quit and the quick reboot call them. */
extern void (*recomp_host_return)(int code);
extern void (*recomp_host_relaunch)(const char *xbe, const char *page_file);

#ifdef __cplusplus
}
#endif

#endif /* RECOMP_EXIT_HOOK_H */
