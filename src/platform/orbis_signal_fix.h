/*
 * orbis_signal_fix.h - FreeBSD signal ABI for code built with OpenOrbis (PS4).
 *
 * OpenOrbis's <signal.h> is musl's: Linux signal numbers, Linux SA_* flags,
 * a Linux ucontext_t and a Linux stack_t, over a kernel that is FreeBSD 9.
 * struct sigaction and siginfo_t happen to be FreeBSD-shaped already. Code
 * that installs fault handlers and reads the interrupted context (xbeloader's
 * native CPU, the trapped-MMIO decoder) gets the FreeBSD values here.
 *
 * Force-included (-include) into every TU of the PS4 native build, so it must
 * come before any system header: it sets _GNU_SOURCE for musl's greg_t.
 *
 * The context: ucontext_t is redirected to a FreeBSD amd64 layout whose
 * mcontext (at +0x40 on the PS4, measured) is viewed as gregs[], one 8-byte
 * slot per field, with REG_* naming the slots. Code written against Linux's
 * uc_mcontext.gregs[REG_RIP] then reads the right word unchanged.
 */
#ifndef XBOXRECOMP_ORBIS_SIGNAL_FIX_H
#define XBOXRECOMP_ORBIS_SIGNAL_FIX_H

#if defined(__ORBIS__)

#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <signal.h>
#include <ucontext.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Signal numbers (FreeBSD) ─────────────────────────────── */
#undef SIGBUS
#define SIGBUS    10
#undef SIGSYS
#define SIGSYS    12
#undef SIGURG
#define SIGURG    16
#undef SIGSTOP
#define SIGSTOP   17
#undef SIGTSTP
#define SIGTSTP   18
#undef SIGCONT
#define SIGCONT   19
#undef SIGCHLD
#define SIGCHLD   20
#undef SIGIO
#define SIGIO     23
#undef SIGXCPU
#define SIGXCPU   24
#undef SIGXFSZ
#define SIGXFSZ   25
#undef SIGVTALRM
#define SIGVTALRM 26
#undef SIGPROF
#define SIGPROF   27
#undef SIGWINCH
#define SIGWINCH  28
#undef SIGUSR1
#define SIGUSR1   30
#undef SIGUSR2
#define SIGUSR2   31
#undef SIGRTMIN
#define SIGRTMIN  65
#undef SIGRTMAX
#define SIGRTMAX  126

/* ── sigaction flags (FreeBSD) ────────────────────────────── */
#undef SA_ONSTACK
#define SA_ONSTACK   0x0001
#undef SA_RESTART
#define SA_RESTART   0x0002
#undef SA_RESETHAND
#define SA_RESETHAND 0x0004
#undef SA_NODEFER
#define SA_NODEFER   0x0010
#undef SA_NOCLDWAIT
#define SA_NOCLDWAIT 0x0020
#undef SA_SIGINFO
#define SA_SIGINFO   0x0040
#undef SA_NOCLDSTOP
#define SA_NOCLDSTOP 0x0008

/* The header's macro names a member the union does not have. */
#undef sa_sigaction
#define sa_sigaction __sa_handler.__sa_sigaction

/* ── Context (FreeBSD amd64 mcontext, as 8-byte slots) ────── */
#define XBOX_FBSD_MC_OFFSET 0x40

typedef struct xbox_fbsd_mcontext {
    long long gregs[28];            /* onstack .. ownedfp, see REG_* */
    uint8_t   fxsave[512] __attribute__((aligned(16)));  /* mc_fpstate */
    long long spare[8 + 4];
} xbox_fbsd_mcontext_t;

typedef struct xbox_fbsd_ucontext {
    uint8_t              head[XBOX_FBSD_MC_OFFSET];   /* uc_sigmask, ... */
    xbox_fbsd_mcontext_t uc_mcontext;
} xbox_fbsd_ucontext_t;

_Static_assert(offsetof(xbox_fbsd_ucontext_t, uc_mcontext) == 0x40, "fbsd uc");
_Static_assert(offsetof(xbox_fbsd_mcontext_t, fxsave) == 0xE0, "fbsd mc_fpstate");

#define ucontext_t xbox_fbsd_ucontext_t

#undef REG_R8
#undef REG_R9
#undef REG_R10
#undef REG_R11
#undef REG_R12
#undef REG_R13
#undef REG_R14
#undef REG_R15
#undef REG_RDI
#undef REG_RSI
#undef REG_RBP
#undef REG_RBX
#undef REG_RDX
#undef REG_RAX
#undef REG_RCX
#undef REG_RSP
#undef REG_RIP
#undef REG_EFL
#undef REG_CSGSFS
#undef REG_ERR
#undef REG_TRAPNO
#undef REG_CR2
#define REG_RDI    1
#define REG_RSI    2
#define REG_RDX    3
#define REG_RCX    4
#define REG_R8     5
#define REG_R9     6
#define REG_RAX    7
#define REG_RBX    8
#define REG_RBP    9
#define REG_R10    10
#define REG_R11    11
#define REG_R12    12
#define REG_R13    13
#define REG_R14    14
#define REG_R15    15
#define REG_TRAPNO 16       /* u32 trapno, u16 fs, u16 gs */
#define REG_CR2    17       /* mc_addr */
#define REG_ERR    19
#define REG_RIP    20
#define REG_CSGSFS 21       /* mc_cs: the low 16 bits are CS, as on Linux */
#define REG_EFL    22
#define REG_RSP    23

/* ── Calls: raw FreeBSD syscalls ──────────────────────────── */
static inline long xbox_fbsd_syscall3(long n, long a, long b, long c)
{
    long ret;
    uint8_t cf;
    register long r10 __asm__("r10") = 0;
    __asm__ volatile("syscall\n\tsetc %1"
                     : "=a"(ret), "=q"(cf), "+D"(a), "+S"(b), "+d"(c), "+r"(r10)
                     : "a"(n) : "rcx", "r11", "r8", "r9", "memory", "cc");
    return cf ? -ret : ret;
}

#define XBOX_FBSD_SYS_sigaltstack 53
#define XBOX_FBSD_SYS_sysarch     165
#define XBOX_FBSD_SYS_sigaction   416
#define XBOX_FBSD_SYS_thr_self    432
#define XBOX_FBSD_AMD64_GET_FSBASE 128
#define XBOX_FBSD_AMD64_SET_FSBASE 129
#define XBOX_FBSD_AMD64_GET_GSBASE 130
#define XBOX_FBSD_AMD64_SET_GSBASE 131

static inline int xbox_ps4_sigaction_raw(int sig, const struct sigaction *act,
                                         struct sigaction *old)
{
    long r = xbox_fbsd_syscall3(XBOX_FBSD_SYS_sigaction, sig, (long)act, (long)old);
    return r < 0 ? -1 : 0;
}

/* FreeBSD's stack_t is { sp, size, flags }; musl's is { sp, flags, size }. */
static inline int xbox_ps4_sigaltstack(const stack_t *ss, stack_t *old)
{
    struct { void *sp; size_t size; int flags; } n, o;
    long r;
    if (ss) {
        n.sp = ss->ss_sp;
        n.size = ss->ss_size;
        n.flags = ss->ss_flags;
    }
    r = xbox_fbsd_syscall3(XBOX_FBSD_SYS_sigaltstack, ss ? (long)&n : 0,
                           old ? (long)&o : 0, 0);
    if (r < 0)
        return -1;
    if (old) {
        old->ss_sp = o.sp;
        old->ss_size = o.size;
        old->ss_flags = o.flags;
    }
    return 0;
}

/* sigaction() goes through xbox_ps4_sigaction: the native CPU defines it
 * (it wraps every handler, see native_cpu.c); other programs get the raw
 * call from a weak default in the runtime. */
int xbox_ps4_sigaction(int sig, const struct sigaction *act, struct sigaction *old);

static inline void (*xbox_ps4_signal(int sig, void (*h)(int)))(int)
{
    struct sigaction sa, old;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = h;
    if (xbox_ps4_sigaction(sig, &sa, &old) != 0)
        return SIG_ERR;
    return old.sa_handler;
}

#define sigaction(s, a, o) xbox_ps4_sigaction((s), (a), (o))
#define sigaltstack(s, o)  xbox_ps4_sigaltstack((s), (o))
#define signal(s, h)       xbox_ps4_signal((s), (h))

#ifdef __cplusplus
}
#endif

#endif /* __ORBIS__ */
#endif /* XBOXRECOMP_ORBIS_SIGNAL_FIX_H */
