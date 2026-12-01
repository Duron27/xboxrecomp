/* xsdk_compat: the few POSIX calls newlib on xsdk leaves out, for the Xbox
 * 360 build only (src/platform/CMakeLists.txt adds this file under XSDK). */
#ifdef __XSDK__
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <sys/times.h>
#include <time.h>
#include <unistd.h>

int usleep(useconds_t us)
{
    struct timespec ts = { (time_t)(us / 1000000u), (long)(us % 1000000u) * 1000L };
    return nanosleep(&ts, NULL);
}

/* No parent process: the PC build's child-window mode never runs here. */
pid_t getppid(void) { return 1; }

/* newlib's clock() asks times(): process time as the monotonic clock. */
clock_t times(struct tms *t)
{
    struct timespec ts;
    clock_t c;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    c = (clock_t)((unsigned long long)ts.tv_sec * CLOCKS_PER_SEC
                  + (unsigned long long)ts.tv_nsec / (1000000000ull / CLOCKS_PER_SEC));
    if (t) {
        t->tms_utime = c;
        t->tms_stime = 0;
        t->tms_cutime = 0;
        t->tms_cstime = 0;
    }
    return c;
}

/* No signals: a suspended thread parks at its next poll instead
 * (w32_SuspendThread only signals when a suspend signal was set). */
int pthread_kill(pthread_t t, int sig) { (void)t; (void)sig; return ENOSYS; }

/* No exec: relaunching an XBE (XLaunchNewImage) needs an in-process
 * restart on the 360; until then the launch fails and says so. */
int execl(const char *path, const char *arg, ...)
{
    (void)path; (void)arg;
    errno = ENOSYS;
    return -1;
}
#endif
