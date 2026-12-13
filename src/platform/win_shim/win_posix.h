/*
 * win_posix.h - the few POSIX calls the loader (xbeloader main.c,
 * interp_cpu.c) makes, on Windows: pthread mutexes, condition variables and
 * threads over SRW locks / CONDITION_VARIABLE / CreateThread, clock_gettime,
 * nanosleep, sched_yield, setenv. Included in place of <pthread.h>,
 * <unistd.h> and friends under #ifdef _WIN32; other hosts never see it.
 */
#ifndef XBOXRECOMP_WIN_POSIX_H
#define XBOXRECOMP_WIN_POSIX_H
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "win_mman.h"

/* ---- threads -------------------------------------------------------- */
typedef SRWLOCK            pthread_mutex_t;
typedef CONDITION_VARIABLE pthread_cond_t;
typedef HANDLE             pthread_t;
typedef int                pthread_attr_t;
typedef int                pthread_mutexattr_t;
typedef int                pthread_condattr_t;
#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
#define PTHREAD_COND_INITIALIZER  CONDITION_VARIABLE_INIT

static __inline int pthread_mutex_init(pthread_mutex_t *m, const pthread_mutexattr_t *a)
{ (void)a; InitializeSRWLock(m); return 0; }
static __inline int pthread_mutex_destroy(pthread_mutex_t *m) { (void)m; return 0; }
static __inline int pthread_mutex_lock(pthread_mutex_t *m) { AcquireSRWLockExclusive(m); return 0; }
static __inline int pthread_mutex_trylock(pthread_mutex_t *m) { return TryAcquireSRWLockExclusive(m) ? 0 : 16 /* EBUSY */; }
static __inline int pthread_mutex_unlock(pthread_mutex_t *m) { ReleaseSRWLockExclusive(m); return 0; }
static __inline int pthread_cond_init(pthread_cond_t *c, const pthread_condattr_t *a)
{ (void)a; InitializeConditionVariable(c); return 0; }
static __inline int pthread_cond_destroy(pthread_cond_t *c) { (void)c; return 0; }
static __inline int pthread_cond_signal(pthread_cond_t *c) { WakeConditionVariable(c); return 0; }
static __inline int pthread_cond_broadcast(pthread_cond_t *c) { WakeAllConditionVariable(c); return 0; }
static __inline int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m)
{ return SleepConditionVariableSRW(c, m, INFINITE, 0) ? 0 : 22; }

#ifndef CLOCK_REALTIME
#define CLOCK_REALTIME  0
#define CLOCK_MONOTONIC 1
#endif
typedef int clockid_t;

static __inline int clock_gettime(clockid_t id, struct timespec *ts)
{
    if (id == CLOCK_MONOTONIC) {
        static LARGE_INTEGER f;
        LARGE_INTEGER c;
        if (!f.QuadPart) QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&c);
        ts->tv_sec  = (time_t)(c.QuadPart / f.QuadPart);
        ts->tv_nsec = (long)((c.QuadPart % f.QuadPart) * 1000000000LL / f.QuadPart);
        return 0;
    }
    return timespec_get(ts, TIME_UTC) ? 0 : -1;
}

/* abs: CLOCK_REALTIME, as pthread_cond_timedwait takes it. */
static __inline int pthread_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m,
                                           const struct timespec *abs)
{
    struct timespec now;
    long long ms;
    timespec_get(&now, TIME_UTC);
    ms = (long long)(abs->tv_sec - now.tv_sec) * 1000 + (abs->tv_nsec - now.tv_nsec) / 1000000;
    if (ms < 0) ms = 0;
    if (SleepConditionVariableSRW(c, m, (DWORD)ms, 0))
        return 0;
    return GetLastError() == ERROR_TIMEOUT ? 138 /* ETIMEDOUT */ : 22;
}

typedef struct { void *(*fn)(void *); void *arg; } xbr_thread_start;
static unsigned __stdcall xbr_thread_tramp(void *p)
{
    xbr_thread_start s = *(xbr_thread_start *)p;
    free(p);
    s.fn(s.arg);
    return 0;
}
static __inline int pthread_create(pthread_t *t, const pthread_attr_t *a,
                                   void *(*fn)(void *), void *arg)
{
    xbr_thread_start *s = (xbr_thread_start *)malloc(sizeof *s);
    uintptr_t h;
    if (!s) return 12;
    s->fn = fn; s->arg = arg;
    h = _beginthreadex(NULL, a ? (unsigned)*a : 0, xbr_thread_tramp, s, 0, NULL);
    if (!h) { free(s); return 11; }
    *t = (HANDLE)h;
    return 0;
}
/* pthread_attr_t holds the stack size only (0: the default). */
static __inline int pthread_attr_init(pthread_attr_t *a) { *a = 0; return 0; }
static __inline int pthread_attr_destroy(pthread_attr_t *a) { (void)a; return 0; }
static __inline int pthread_attr_setstacksize(pthread_attr_t *a, size_t size) { *a = (int)size; return 0; }
static __inline int pthread_detach(pthread_t t) { CloseHandle(t); return 0; }
static __inline int pthread_join(pthread_t t, void **ret)
{ (void)ret; WaitForSingleObject(t, INFINITE); CloseHandle(t); return 0; }
#define pthread_self() ((pthread_t)(uintptr_t)GetCurrentThreadId())

/* ---- time, scheduling, environment ---------------------------------- */
static __inline int nanosleep(const struct timespec *req, struct timespec *rem)
{
    (void)rem;
    Sleep((DWORD)(req->tv_sec * 1000 + req->tv_nsec / 1000000));
    return 0;
}
static __inline int usleep(unsigned us) { Sleep(us / 1000); return 0; }
static __inline int sched_yield(void) { SwitchToThread(); return 0; }

static __inline int setenv(const char *name, const char *value, int overwrite)
{
    if (!overwrite && getenv(name)) return 0;
    return _putenv_s(name, value) == 0 ? 0 : -1;
}
static __inline int unsetenv(const char *name) { return _putenv_s(name, "") == 0 ? 0 : -1; }

#ifndef strcasecmp
#define strcasecmp  _stricmp
#define strncasecmp _strnicmp
#endif

#endif /* _WIN32 */
#endif
