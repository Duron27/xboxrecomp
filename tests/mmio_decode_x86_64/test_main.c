/*
 * mmio_decode_x86_64 - the Linux x86-64 trapped-MMIO decoder.
 *
 * Like tests/mmio_decode (its Windows twin) this needs no device and no fault:
 * the decoder only reads instruction bytes at RIP and edits a ucontext, so a
 * buffer of hand-encoded instructions makes it a pure function.
 *
 * Covers the integer ALU forms GCC folds a device read into. The first one
 * seen in the wild was `and ecx, [rdx+rax]` (23 0C 02), XAPI masking an OHCI
 * port-status register in the Xbox dashboard; undecoded, it killed the
 * process the moment a pad was plugged in. Flags matter as much as values --
 * the compiler branches on them -- so each case compares RFLAGS against the
 * same operation run natively.
 */
#if defined(__x86_64__) && defined(__linux__)
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include "mmio_decode_x86_64.h"

static int failures;
#define CHECK_U64(name, got, want) \
    do { uint64_t g_=(uint64_t)(got), w_=(uint64_t)(want); \
         if (g_ != w_) { \
            printf("FAIL: %s (got 0x%llX, want 0x%llX)\n", name, \
                   (unsigned long long)g_, (unsigned long long)w_); \
            failures++; } } while (0)

static struct {
    uint32_t off; uint64_t val; int size; int reads, writes;
    uint64_t next_read;
} dev;

static uint64_t t_read(void *d, uint32_t off, int size)
{
    (void)d; dev.off = off; dev.size = size; dev.reads++;
    return dev.next_read & mmio_x86_size_mask(size);
}
static void t_write(void *d, uint32_t off, uint64_t v, int size)
{
    (void)d; dev.off = off; dev.val = v; dev.size = size; dev.writes++;
}

static uint64_t reg(ucontext_t *uc, int r) { return mmio_x86_get_reg(uc, r); }
static uint64_t efl(ucontext_t *uc)
{
    return (uint64_t)uc->uc_mcontext.gregs[REG_EFL] & MMIO_X86_FLAGS_MASK;
}

/* Run one instruction; RIP must land exactly past `len` bytes. */
static int run(const char *name, const uint8_t *code, size_t len,
               ucontext_t *uc, uint64_t device_value)
{
    int r;
    memset(&dev, 0, sizeof dev);
    dev.next_read = device_value;
    uc->uc_mcontext.gregs[REG_RIP] = (greg_t)(uintptr_t)code;
    r = mmio_emulate_x86_64(uc, 0x0C, NULL, t_read, t_write);
    if (r)
        CHECK_U64(name, (uintptr_t)uc->uc_mcontext.gregs[REG_RIP] - (uintptr_t)code, len);
    return r;
}

/* Native reference flags for op(a, b) at 32 bits. */
#define NATIVE32(insn, a, b, out, fl) do { uint32_t x_=(a), y_=(b); \
    __asm__ volatile(insn " %2, %0\n\tpushfq\n\tpopq %1" \
                     : "+r"(x_), "=r"(fl) : "r"(y_) : "cc"); (out) = x_; } while (0)

int main(void)
{
    ucontext_t uc;
    uint64_t want, wfl;

    /* and ecx, [rdx+rax] -- the instruction from the dashboard. 32-bit
     * destination: bits 63:32 of rcx must clear. */
    {
        static const uint8_t c[] = { 0x23, 0x0C, 0x02 };
        memset(&uc, 0, sizeof uc);
        mmio_x86_put_reg(&uc, 1, 0xDEADBEEF000000F0ULL);    /* rcx */
        uc.uc_mcontext.gregs[REG_EFL] = 0x202;
        if (!run("and ecx,[rdx+rax]", c, sizeof c, &uc, 0x0000000F)) {
            printf("FAIL: and ecx,[rdx+rax] not decoded\n"); failures++;
        }
        NATIVE32("andl", 0x000000F0u, 0x0000000Fu, want, wfl);
        CHECK_U64("and: rcx", reg(&uc, 1), want);
        CHECK_U64("and: flags (ZF)", efl(&uc), wfl & MMIO_X86_FLAGS_MASK);
        CHECK_U64("and: no write", dev.writes, 0);
        CHECK_U64("and: IF kept", (uint64_t)uc.uc_mcontext.gregs[REG_EFL] & 0x200, 0x200);
    }

    /* or [rax], ecx -- read-modify-write. */
    {
        static const uint8_t c[] = { 0x09, 0x08 };
        memset(&uc, 0, sizeof uc);
        mmio_x86_put_reg(&uc, 1, 0x00000100);
        run("or [rax],ecx", c, sizeof c, &uc, 0x00000003);
        CHECK_U64("or: written", dev.val, 0x103);
        CHECK_U64("or: one write", dev.writes, 1);
    }

    /* cmp ecx, [rax] -- flags only, nothing written anywhere. */
    {
        static const uint8_t c[] = { 0x3B, 0x08 };
        memset(&uc, 0, sizeof uc);
        mmio_x86_put_reg(&uc, 1, 5);
        run("cmp ecx,[rax]", c, sizeof c, &uc, 7);
        NATIVE32("cmpl", 5u, 7u, want, wfl);
        CHECK_U64("cmp: rcx unchanged", reg(&uc, 1), 5);
        CHECK_U64("cmp: flags (CF SF)", efl(&uc), wfl & MMIO_X86_FLAGS_MASK);
        CHECK_U64("cmp: no write", dev.writes, 0);
    }

    /* sub ecx, [rax] with borrow out. */
    {
        static const uint8_t c[] = { 0x2B, 0x08 };
        memset(&uc, 0, sizeof uc);
        mmio_x86_put_reg(&uc, 1, 1);
        run("sub ecx,[rax]", c, sizeof c, &uc, 2);
        NATIVE32("subl", 1u, 2u, want, wfl);   /* ecx - [mem] */
        CHECK_U64("sub: rcx", reg(&uc, 1), want);
        CHECK_U64("sub: flags", efl(&uc), wfl & MMIO_X86_FLAGS_MASK);
    }

    /* add rcx, [rax] -- REX.W, 64-bit read. */
    {
        static const uint8_t c[] = { 0x48, 0x03, 0x08 };
        memset(&uc, 0, sizeof uc);
        mmio_x86_put_reg(&uc, 1, 0x100000000ULL);
        run("add rcx,[rax]", c, sizeof c, &uc, 0x22);
        CHECK_U64("add64: rcx", reg(&uc, 1), 0x100000022ULL);
        CHECK_U64("add64: read size", dev.size, 8);
    }

    /* and dword [rax], -16 (83 /4 ib, sign-extended). */
    {
        static const uint8_t c[] = { 0x83, 0x20, 0xF0 };
        memset(&uc, 0, sizeof uc);
        run("and [rax],-16", c, sizeof c, &uc, 0x1234567F);
        CHECK_U64("and imm8: written", dev.val, 0x12345670);
    }

    /* or dword [rax+0x0C], 0x80000000 (81 /1 id, disp8). */
    {
        static const uint8_t c[] = { 0x81, 0x48, 0x0C, 0x00, 0x00, 0x00, 0x80 };
        memset(&uc, 0, sizeof uc);
        run("or [rax+0xC],imm32", c, sizeof c, &uc, 1);
        CHECK_U64("or imm32: written", dev.val, 0x80000001);
    }

    /* cmp byte [rax], 3 (80 /7 ib) -- no write. */
    {
        static const uint8_t c[] = { 0x80, 0x38, 0x03 };
        memset(&uc, 0, sizeof uc);
        run("cmp byte [rax],3", c, sizeof c, &uc, 3);
        CHECK_U64("cmp8: ZF", efl(&uc) & 0x40, 0x40);
        CHECK_U64("cmp8: read size", dev.size, 1);
        CHECK_U64("cmp8: no write", dev.writes, 0);
    }

    /* test [rax], ecx (85) and test dword [rax], imm32 (F7 /0). */
    {
        static const uint8_t c1[] = { 0x85, 0x08 };
        static const uint8_t c2[] = { 0xF7, 0x00, 0x00, 0x01, 0x00, 0x00 };
        memset(&uc, 0, sizeof uc);
        mmio_x86_put_reg(&uc, 1, 0x10);
        run("test [rax],ecx", c1, sizeof c1, &uc, 0x01);
        CHECK_U64("test r: ZF set", efl(&uc) & 0x40, 0x40);
        run("test [rax],imm32", c2, sizeof c2, &uc, 0x100);
        CHECK_U64("test imm: ZF clear", efl(&uc) & 0x40, 0);
        CHECK_U64("test: no write", dev.writes, 0);
    }

    /* xor al, [rax] with a legacy high-byte register: xor ah, [rax] (32 20). */
    {
        static const uint8_t c[] = { 0x32, 0x20 };
        memset(&uc, 0, sizeof uc);
        mmio_x86_put_reg(&uc, 0, 0xFF00);       /* ah = 0xFF */
        run("xor ah,[rax]", c, sizeof c, &uc, 0x0F);
        CHECK_U64("xor ah: rax", reg(&uc, 0) & 0xFFFF, 0xF000);
    }

    /* adc ecx, [rax] consumes CF: must be refused, not stepped over. */
    {
        static const uint8_t c[] = { 0x13, 0x08 };
        memset(&uc, 0, sizeof uc);
        if (run("adc", c, sizeof c, &uc, 1)) {
            printf("FAIL: adc reported as handled\n"); failures++;
        }
    }

    printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
#else
#include <stdio.h>
int main(void) { puts("skip: Linux x86-64 only"); return 77; }
#endif
