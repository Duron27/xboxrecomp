/* XBOX_HOST_X64_FAULTS: guest code runs on an x86-64 host CPU and its faults
 * reach a POSIX signal handler with a Linux-shaped ucontext_t (gregs[],
 * fpregs), so trapped MMIO can be decoded and emulated (mmio_decode_x86_64.h).
 *
 * Linux x86-64; and the PS4 when titles run natively (flat model, not the
 * guest-address table): its musl headers carry the Linux ucontext_t, and
 * xbeloader's PS4 signal entry builds one from the FreeBSD frame. */
#pragma once
#if defined(__x86_64__) && (defined(__linux__) \
        || (defined(__ORBIS__) && !defined(XBOX_GUEST_TABLE)))
#define XBOX_HOST_X64_FAULTS 1
#endif
