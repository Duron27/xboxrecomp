/*
 * host_time.c - see host_time.h.
 *
 * Windows (and Wine): QueryPerformanceCounter, and a high-resolution
 * waitable timer per thread (Windows 10 1803+; Wine has it too), which waits
 * to the 100 ns unit where Sleep rounds to the system tick. Without one,
 * Sleep in whole milliseconds, rounded up.
 * POSIX: CLOCK_MONOTONIC and nanosleep.
 */
#include "host_time.h"

#ifdef _WIN32
#include <windows.h>
/* Not xbox_winnt.h's XBOX_THREAD_LOCAL: that header is the POSIX build's
 * Win32 vocabulary and is not included on Windows here. */
#if defined(_MSC_VER)
#define HOST_THREAD_LOCAL __declspec(thread)
#else
#define HOST_THREAD_LOCAL _Thread_local
#endif
#else
#include <time.h>
#include <pthread.h>
#ifdef __APPLE__
#include <stdio.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#endif
#if defined(__ORBIS__)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#endif
#endif

uint64_t xbox_HostNowNs(void)
{
#ifdef _WIN32
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;

    if (!freq.QuadPart)
        QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    /* Split so the product never overflows: QPC runs at 10 MHz under Wine
     * and on most hosts, and t * 1e9 would wrap after 29 minutes. */
    return (uint64_t)(t.QuadPart / freq.QuadPart) * 1000000000ull
           + (uint64_t)(t.QuadPart % freq.QuadPart) * 1000000000ull
             / (uint64_t)freq.QuadPart;
#elif defined(__ORBIS__)
    /* clock_gettime is a system call on the PS4, and the GPU executor and
     * back end read this clock around every draw: 16% of the walker's
     * time. The Jaguar's TSC is invariant; libkernel gives its rate. */
    extern uint64_t sceKernelGetTscFrequency(void);
    static uint64_t mult;               /* ns per tick, 32.32 fixed point */
    uint32_t lo, hi;
    if (!mult) {
        uint64_t f = sceKernelGetTscFrequency();
        mult = f ? (uint64_t)(((unsigned __int128)1000000000u << 32) / f) : 0;
        if (!mult) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
        }
    }
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return (uint64_t)(((unsigned __int128)(((uint64_t)hi << 32) | lo) * mult) >> 32);
#elif defined(__XSDK__)
    /* Xenon timebase runs at exactly 49.875 MHz (3192 MHz / 64):
     * 1e9 / 49875000 = 20 + 20/399 ns/tick. Avoids clock_gettime's 64-bit
     * software divisions on hot GPU/JIT/kernel timer paths. */
    uint32_t hi, lo, chk;
    uint64_t ticks;
    do {
        __asm__ __volatile__("mftbu %0" : "=r"(hi));
        __asm__ __volatile__("mftb %0" : "=r"(lo));
        __asm__ __volatile__("mftbu %0" : "=r"(chk));
    } while (hi != chk);
    ticks = ((uint64_t)hi << 32) | lo;
    return ticks * 20ull
         + (uint64_t)hi * 215286566ull
         + (((uint64_t)lo * 215286566ull) >> 32);
#else
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

void xbox_HostSleepNs(uint64_t ns)
{
    if (!ns)
        return;
#ifdef _WIN32
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
    {
        static HOST_THREAD_LOCAL HANDLE timer;
        static HOST_THREAD_LOCAL int timer_failed;

        if (!timer && !timer_failed) {
            timer = CreateWaitableTimerExW(NULL, NULL,
                                           CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                           TIMER_ALL_ACCESS);
            timer_failed = !timer;
        }
        if (timer) {
            LARGE_INTEGER due;
            due.QuadPart = -(LONGLONG)((ns + 99u) / 100u);   /* relative, 100 ns */
            if (SetWaitableTimer(timer, &due, 0, NULL, NULL, FALSE) &&
                WaitForSingleObject(timer, INFINITE) == WAIT_OBJECT_0)
                return;
        }
        Sleep((DWORD)((ns + 999999u) / 1000000u));
    }
#else
    {
        struct timespec ts = { (time_t)(ns / 1000000000u),
                               (long)(ns % 1000000000u) };
        nanosleep(&ts, NULL);
    }
#endif
}

/* The timer thread's wakeable sleep. The deadline is the instant the
 * nanosleep would have ended at (the same clock, the same slop on both
 * hosts), so the vblank schedule keeps its edges; what changes is that
 * KeInsertQueueDpc can end it early. On Windows the high-resolution waitable
 * timer stays, with an auto-reset event beside it: an event signalled before
 * the wait stays signalled, which is the latch. POSIX latches it in a flag
 * under the condition variable's mutex. A wait that returns early for any
 * other reason (a spurious wake-up) costs the caller one pass, which it
 * handles anyway. */
#ifdef _WIN32
static HANDLE s_timer_wake;             /* auto-reset */
static INIT_ONCE s_timer_wake_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK timer_wake_init(PINIT_ONCE once, PVOID param, PVOID *ctx)
{
    (void)once; (void)param; (void)ctx;
    s_timer_wake = CreateEventW(NULL, FALSE, FALSE, NULL);
    return TRUE;
}

void xbox_HostTimerSleepNs(uint64_t ns)
{
    static HOST_THREAD_LOCAL HANDLE timer;
    static HOST_THREAD_LOCAL int timer_failed;
    HANDLE hs[2];

    InitOnceExecuteOnce(&s_timer_wake_once, timer_wake_init, NULL, NULL);
    if (!ns || !s_timer_wake) {
        xbox_HostSleepNs(ns);
        return;
    }
    if (!timer && !timer_failed) {
        timer = CreateWaitableTimerExW(NULL, NULL,
                                       CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                       TIMER_ALL_ACCESS);
        timer_failed = !timer;
    }
    if (timer) {
        LARGE_INTEGER due;
        due.QuadPart = -(LONGLONG)((ns + 99u) / 100u);
        if (SetWaitableTimer(timer, &due, 0, NULL, NULL, FALSE)) {
            hs[0] = s_timer_wake;
            hs[1] = timer;
            WaitForMultipleObjects(2, hs, FALSE, INFINITE);
            return;
        }
    }
    WaitForSingleObject(s_timer_wake, (DWORD)((ns + 999999u) / 1000000u));
}

void xbox_HostTimerWake(void)
{
    InitOnceExecuteOnce(&s_timer_wake_once, timer_wake_init, NULL, NULL);
    if (s_timer_wake)
        SetEvent(s_timer_wake);
}
#else
static pthread_mutex_t s_timer_wake_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t s_timer_wake_cv;
static pthread_once_t s_timer_wake_once = PTHREAD_ONCE_INIT;
static int s_timer_wake_pending;

static void timer_wake_init(void)
{
#ifdef __APPLE__
    /* No pthread_condattr_setclock: the relative wait below is on the
     * monotonic clock already. */
    pthread_cond_init(&s_timer_wake_cv, NULL);
#else
    pthread_condattr_t a;
    pthread_condattr_init(&a);
    pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
    pthread_cond_init(&s_timer_wake_cv, &a);
    pthread_condattr_destroy(&a);
#endif
}

void xbox_HostTimerSleepNs(uint64_t ns)
{
    pthread_once(&s_timer_wake_once, timer_wake_init);
    pthread_mutex_lock(&s_timer_wake_lock);
    if (ns && !s_timer_wake_pending) {
#ifdef __APPLE__
        struct timespec rel = { (time_t)(ns / 1000000000u),
                                (long)(ns % 1000000000u) };
        pthread_cond_timedwait_relative_np(&s_timer_wake_cv,
                                           &s_timer_wake_lock, &rel);
#else
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        ts.tv_sec += (time_t)(ns / 1000000000u);
        ts.tv_nsec += (long)(ns % 1000000000u);
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&s_timer_wake_cv, &s_timer_wake_lock, &ts);
#endif
    }
    s_timer_wake_pending = 0;
    pthread_mutex_unlock(&s_timer_wake_lock);
}

void xbox_HostTimerWake(void)
{
    pthread_once(&s_timer_wake_once, timer_wake_init);
    pthread_mutex_lock(&s_timer_wake_lock);
    s_timer_wake_pending = 1;
    pthread_cond_signal(&s_timer_wake_cv);
    pthread_mutex_unlock(&s_timer_wake_lock);
}
#endif

#if defined(__ORBIS__)
/* libkernel; declared here rather than through <orbis/libkernel.h>, whose
 * other declarations clash with the compat layer's. */
extern void *scePthreadSelf(void);
extern int32_t scePthreadGetprio(void *thread, int32_t *prio);
extern int32_t scePthreadSetprio(void *thread, int32_t prio);
#endif

#if defined(__XSDK__)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xsdk/thread.h>
#endif

/* PS4 / 360: raise the calling thread above the guest and the GPU's busy
 * threads: for threads that wake briefly and that someone spins on -- the
 * timer (ISRs, DPCs, vblanks) and the vblank ack. Elsewhere nothing. */
void xbox_HostThreadUrgent(const char *name)
{
#if defined(__XSDK__)
    /* Keep the 60 Hz vblank timer and its ack above normal priority-0 guest
     * threads on hw 3 so software vblanks don't slip by 15-35 ms. Do not raise
     * polling threads (pfb-ack). */
    if (name && (!strcmp(name, "timer") || !strcmp(name, "vblank-ack"))) {
        xsdk_thread_move(3);
        xsdk_thread_set_priority(XSDK_CURRENT_THREAD, 2, NULL);
    }
#elif defined(__ORBIS__)
    const char *e = getenv("RECOMP_PS4_TIMER_PRIO");
    int32_t want = e && *e ? (int32_t)atoi(e) : 300, was = -1, now = -1;
    void *self = scePthreadSelf();
    int r;
    scePthreadGetprio(self, &was);
    r = scePthreadSetprio(self, want);
    scePthreadGetprio(self, &now);
    {
        /* A core of its own each: the timer thread runs the XDK DPC, which
         * spins on PMC_INTR_0 until the vblank-ack thread clears it; on one
         * core at one FIFO priority the ack never ran under the spin. */
        extern int32_t scePthreadSetaffinity(void *thread, uint64_t mask);
        int core = name && !strcmp(name, "timer") ? 5
                 : name && !strcmp(name, "pfb-ack") ? 3 : 4;
        int ra = scePthreadSetaffinity(self, 1ull << core);
        fprintf(stderr, "[KERNEL] %s thread priority %d -> %d (result 0x%08X), core %d (0x%08X)\n",
                name ? name : "?", (int)was, (int)now, (unsigned)r, core, (unsigned)ra);
    }
#else
    (void)name;
#endif
}

void xbox_HostTimerThreadInit(void)
{
    xbox_HostThreadUrgent("timer");
#ifdef __APPLE__
    /* A 60 Hz period. The computation budget is generous because the timer
     * thread runs guest ISRs and DPCs between sleeps, and it is preemptible.
     * XNU demotes a real-time thread only after seconds of continuous work
     * past its budget, so a guest routine that spins on this thread can hold
     * a core for that long before the scheduler steps in. Refused (a
     * sandbox, a future macOS), the thread stays a normal one: the vblank
     * grid keeps its rate and only the wake-up jitter is the old one. */
    mach_timebase_info_data_t tb;
    thread_time_constraint_policy_data_t p;
    double per_ms;

    if (mach_timebase_info(&tb) != KERN_SUCCESS || !tb.numer)
        return;
    per_ms = 1e6 * (double)tb.denom / (double)tb.numer;
    p.period = (uint32_t)(per_ms * 1000.0 / 60.0);
    p.computation = (uint32_t)(per_ms * 2.0);
    p.constraint = (uint32_t)(per_ms * 8.0);
    p.preemptible = 1;
    {
        kern_return_t kr = thread_policy_set(
            pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
            (thread_policy_t)&p, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
        if (kr != KERN_SUCCESS)
            fprintf(stderr, "[KERNEL] timer thread: time-constraint policy refused"
                    " (%d); vblank wake-ups may run late by a few ms\n", (int)kr);
    }
#endif
}

void xbox_HostThreadPlace(int role)
{
#if defined(__XSDK__)
    /* Core 0 (hw 0,1): guest threads (main on 0, workers on 1).
     * Core 1 (hw 2,3): GPU pushbuffer walker on 2, light services on 3.
     * Core 2 (hw 4,5): Vulkan render backend on 4, audio on 5. */
    static const uint32_t hw[5] = { 0, 2, 5, 3, 4 };
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("RECOMP_XSDK_PLACE");
        on = !e || atoi(e) != 0;
    }
    /* RECOMP_XSDK_GUEST_HW=0,3,1: the title's threads go round these
     * hardware threads in creation order instead of all on 0. Guest code
     * still runs one thread at a time (the JIT lock, interp_cpu.c), but a
     * thread's kernel calls run outside it: Morrowind's loader shared
     * thread 0 with a thread freeing a huge array (a million heap-lock
     * kernel calls a second) and crawled. */
    if (on && role == XBOX_THREAD_GUEST) {
        static uint32_t list[6], count = (uint32_t)-1, next;
        static __thread int placed;     /* a guest thread is placed once */
        if (placed)
            return;
        placed = 1;
        if (count == (uint32_t)-1) {
            const char *g = getenv("RECOMP_XSDK_GUEST_HW");
            count = 0;
            while (g && *g && count < 6) {
                char *end;
                long v = strtol(g, &end, 10);
                if (end == g)
                    break;
                if (v >= 0 && v <= 5)
                    list[count++] = (uint32_t)v;
                g = *end ? end + 1 : end;
            }
            if (count)
                fprintf(stderr, "  [KERNEL] guest threads spread over %u hardware"
                                " threads (RECOMP_XSDK_GUEST_HW=%s)\n",
                        (unsigned)count, getenv("RECOMP_XSDK_GUEST_HW"));
        }
        if (count) {
            uint32_t i = __atomic_fetch_add(&next, 1, __ATOMIC_RELAXED);
            /* Keep list[0] dedicated to the main guest thread (i == 0) when
             * more than one hardware thread is listed, so worker threads don't
             * contend with the main thread on the same hw thread. */
            uint32_t idx = (count > 1 && i > 0) ? 1u + ((i - 1u) % (count - 1u)) : (i % count);
            xsdk_thread_move(list[idx]);
            return;
        }
    }
    if (on && role >= 0 && role < 5)
        xsdk_thread_move(hw[role]);
#elif defined(__ORBIS__)
    /* RECOMP_GUEST_CPUS puts the title's threads on one core (the PS4 has
     * cores 0-5); every other thread -- the GPU walker above all, which
     * polls in 50 us sleeps while a software method waits -- is kept off
     * it. Sharing it at the same FIFO priority, the walker woke a time
     * slice late after each sleep: ~11 ms a trap, a second in ten. */
    if (role != XBOX_THREAD_GUEST) {
        extern void *scePthreadSelf(void);
        extern int32_t scePthreadSetaffinity(void *thread, uint64_t mask);
        const char *m = getenv("RECOMP_GUEST_CPUS");
        int core = -1;
        if (m && !strcmp(m, "one"))
            core = 0;
        else if (m && *m >= '0' && *m <= '5' && !m[1])
            core = *m - '0';
        /* Not core 3 either: the PFB-flush ack polls there without
         * sleeping while kickoffs come (xbox_HostThreadUrgent). */
        extern int32_t scePthreadSetprio(void *thread, int32_t prio);
        if (role == XBOX_THREAD_GPU && core != 1) {
            /* The walker and the render back end hand work to each other;
             * at one FIFO priority on a shared core they ran by turns, the
             * process at ~1.1 cores. A core each. (Raising them to 500 as
             * well made software-method waits 45% of the walker.) */
            scePthreadSetaffinity(scePthreadSelf(), 1u << 1);
        } else if (role == XBOX_THREAD_RENDER && core != 2) {
            scePthreadSetaffinity(scePthreadSelf(), 1u << 2);
        }
        else if (core >= 0)
            scePthreadSetaffinity(scePthreadSelf(),
                                  0x3Fu & ~(1u << core) & ~(1u << 3) & ~(1u << 1) & ~(1u << 2));
    }
#else
    (void)role;
#endif
}
