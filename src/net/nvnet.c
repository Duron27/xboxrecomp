/* MCPX Ethernet controller (nForce MAC) and a libslirp host network.
 *
 * Register behaviour follows the nForce MAC as forcedeth and xemu document
 * it (offsets and bit meanings are the hardware's; this is a separate
 * implementation). What the XNET driver in a title relies on:
 *
 *   - Two descriptor rings in guest memory (TX at 0x100, RX at 0x104, sizes
 *     at 0x108: TX in the low half, RX in the high half, both minus one).
 *     A descriptor is { u32 buffer (physical), u16 length, u16 flags }.
 *     TX: the driver fills buffers, sets VALID (bit 15) and LASTPACKET (bit
 *     0) on a frame's final descriptor, length minus one, and kicks
 *     (TX_RX_CONTROL bit 0). The controller sends, clears VALID, raises TX.
 *     RX: the driver hands buffers over with AVAIL (bit 15); the controller
 *     fills one per frame, writes the length and DESCRIPTORVALID|BIT4, and
 *     raises RX.
 *   - IRQ_STATUS (0x000) and MII_STATUS (0x180) are write-1-to-clear; the
 *     line is level: asserted while IRQ_STATUS & IRQ_MASK.
 *   - The PHY sits at MDIO address 1 behind MDIO_ADDR/MDIO_DATA; an access
 *     completes at once (INUSE reads clear).
 *
 * Threads: the guest's register accesses fault into xbox_NicHandleMmio (a
 * signal handler), which only stores, does MDIO, and wakes the net thread
 * through an eventfd. The net thread owns slirp (not thread-safe), walks the
 * rings, and delivers the interrupt the way the OHCI model does. */
#define _GNU_SOURCE 1
#include "../platform/recomp_log.h"
#include "nvnet.h"
#include "../platform/mmio_decode_x86_64.h"
#include "../kernel/xbox_memory_layout.h"
#include "../kernel/xbox_va.h"
#include "../kernel/kernel.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(XBOX_NET_SLIRP) && defined(__linux__) && defined(__x86_64__)
#define NIC_ENABLED 1
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <sys/eventfd.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <slirp/libslirp.h>
#endif

/* ── Registers ─────────────────────────────────────────────── */

enum {
    NIC_IRQ_STATUS   = 0x000,
    NIC_IRQ_MASK     = 0x004,
    NIC_POLL_INTERVAL = 0x00C,
    NIC_TX_CONTROL   = 0x084,
    NIC_RX_CONTROL   = 0x094,
    NIC_MAC_A        = 0x0A8,
    NIC_MAC_B        = 0x0AC,
    NIC_TX_RING      = 0x100,
    NIC_RX_RING      = 0x104,
    NIC_RING_SIZE    = 0x108,
    NIC_TX_CUR       = 0x11C,
    NIC_RX_CUR       = 0x120,
    NIC_SETUP5       = 0x130,
    NIC_TX_NEXT      = 0x134,
    NIC_RX_NEXT      = 0x138,
    NIC_TXRX_CONTROL = 0x144,
    NIC_MII_STATUS   = 0x180,
    NIC_ADAPTER_CTL  = 0x188,
    NIC_MDIO_ADDR    = 0x190,
    NIC_MDIO_DATA    = 0x194,
};

#define IRQ_RX          0x02u
#define IRQ_TX          0x10u
#define IRQ_TIMER       0x20u
#define IRQ_MII         0x40u
#define TXRX_KICK       0x01u
#define TXRX_CLEAR_IRQ  0x02u
#define TXRX_DMA_OFF    0x04u
#define TXRX_IDLE       0x08u
#define TXRX_RESET      0x10u
#define MDIO_INUSE      0x8000u
#define MDIO_WRITE      0x0400u
#define ADAPTER_LINKUP  0x04u
#define MII_LINKCHANGE  0x08u

#define TX_LAST         0x0001u
#define TX_ERRORS       0x7C08u     /* retry, deferred, carrier, late, underflow, error */
#define TX_VALID        0x8000u
#define RX_DESC_VALID   0x0001u
#define RX_BIT4         0x0010u
#define RX_AVAIL        0x8000u

#define NIC_VECTOR      4           /* the MCPX routes the MAC to IRQ 4 */
#define PHY_ADDR        1

static volatile uint32_t s_reg[XBOX_NIC_SIZE / 4];
static uint16_t s_phy[32];
static int s_enabled;
static volatile unsigned s_ack_seq;     /* writes to IRQ_STATUS, for the stuck check */
static const uint8_t s_mac[6] = { 0x00, 0x50, 0xF2, 0x4E, 0x56, 0x01 };   /* Microsoft OUI */

void xbox_NicMacAddress(uint8_t mac[6])
{
    memcpy(mac, s_mac, 6);
}

#define REG(off) s_reg[(off) / 4]

static void phy_reset(void)
{
    memset(s_phy, 0, sizeof s_phy);
    s_phy[0] = 0x1100;      /* BMCR: autonegotiation on, full duplex */
    s_phy[1] = 0x782D;      /* BMSR: 10/100 half/full, autoneg able+complete, link up */
    s_phy[4] = 0x01E1;      /* ANAR: 10/100 half/full, 802.3 */
    s_phy[5] = 0x45E1;      /* ANLPAR: the same, acknowledged */
}

int xbox_NicOwnsAddress(uint32_t va)
{
    return s_enabled && va >= XBOX_NIC_BASE && va < XBOX_NIC_BASE + 0x1000u;
}

#if defined(NIC_ENABLED)

static int s_wake_fd = -1;
static volatile int s_tx_kick;

int xbox_IrqlCurrent(void);
static int s_trace;
static int64_t cb_clock_ns(void *opaque);

static void wake(void)
{
    uint64_t one = 1;
    if (s_wake_fd >= 0) {
        ssize_t r = write(s_wake_fd, &one, sizeof one);   /* async-signal-safe */
        (void)r;
    }
}

/* ── Register accesses (signal handler context) ───────────── */

static uint64_t nic_read(void *dev, uint32_t off, int size)
{
    uint32_t v;
    (void)dev;
    if (off >= XBOX_NIC_SIZE)
        return 0;
    v = REG(off & ~3u);
    v >>= (off & 3u) * 8;
    if (size == 1) return v & 0xFF;
    if (size == 2) return v & 0xFFFF;
    return v;
}

static void mdio_access(uint32_t addr)
{
    uint32_t phy = (addr >> 5) & 0x1F, reg = addr & 0x1F;
    if (addr & MDIO_WRITE) {
        if (phy == PHY_ADDR && reg != 1)        /* BMSR is read-only */
            s_phy[reg] = (uint16_t)REG(NIC_MDIO_DATA);
    } else {
        REG(NIC_MDIO_DATA) = phy == PHY_ADDR ? s_phy[reg] : 0xFFFFu;
    }
    REG(NIC_MDIO_ADDR) = addr & ~MDIO_INUSE;
}

static void nic_write32(uint32_t off, uint32_t v)
{
    switch (off) {
    case NIC_IRQ_STATUS:
    case NIC_MII_STATUS:
        __atomic_and_fetch(&REG(off), ~v, __ATOMIC_SEQ_CST);
        s_ack_seq++;
        break;
    case NIC_IRQ_MASK:
        REG(off) = v;
        if (s_trace)
            fprintf(stderr, "  [NET] %.3f mask %08X by tid %lu irql %d\n", cb_clock_ns(NULL) / 1e6, v,
                    (unsigned long)GetCurrentThreadId(), xbox_IrqlCurrent());
        wake();
        break;
    case NIC_MDIO_ADDR:
        mdio_access(v);
        break;
    case NIC_TXRX_CONTROL:
        REG(off) = (v & ~TXRX_IDLE) | (REG(off) & TXRX_IDLE);
        if (v & TXRX_RESET) {
            REG(NIC_TX_CUR) = REG(NIC_TX_NEXT) = REG(NIC_TX_RING);
            REG(NIC_RX_CUR) = REG(NIC_RX_NEXT) = REG(NIC_RX_RING);
        }
        if (v & TXRX_CLEAR_IRQ)
            __atomic_store_n(&REG(NIC_IRQ_STATUS), 0, __ATOMIC_SEQ_CST);
        else if (v == 0)
            REG(NIC_SETUP5) = 0x80000000u;      /* the driver waits for bit 31 */
        if (v & TXRX_KICK) {
            s_tx_kick = 1;
            wake();
        }
        break;
    case NIC_RX_CONTROL:
    case NIC_TX_CONTROL:
        REG(off) = v;
        wake();
        break;
    default:
        REG(off) = v;
        break;
    }
}

static void nic_write(void *dev, uint32_t off, uint64_t val, int size)
{
    (void)dev;
    if (off >= XBOX_NIC_SIZE)
        return;
    if (size == 8) {
        nic_write32(off, (uint32_t)val);
        nic_write32(off + 4, (uint32_t)(val >> 32));
    } else if (size == 4) {
        nic_write32(off, (uint32_t)val);
    } else {        /* narrow store: merge into the word */
        uint32_t sh = (off & 3u) * 8, m = (size == 1 ? 0xFFu : 0xFFFFu) << sh;
        uint32_t w = (REG(off & ~3u) & ~m) | (((uint32_t)val << sh) & m);
        nic_write32(off & ~3u, w);
    }
}

int xbox_NicMmioAccess(uint32_t va, int size, int is_write, uint64_t *val)
{
    if (!xbox_NicOwnsAddress(va))
        return 0;
    if (is_write)
        nic_write(NULL, va - XBOX_NIC_BASE, *val, size);
    else if (size == 8)
        *val = nic_read(NULL, va - XBOX_NIC_BASE, 4)
             | (nic_read(NULL, va - XBOX_NIC_BASE + 4, 4) << 32);
    else
        *val = nic_read(NULL, va - XBOX_NIC_BASE, size);
    return 1;
}

int xbox_NicHandleMmio(void *ucv, uint32_t va)
{
    if (!xbox_NicOwnsAddress(va))
        return 0;
    return mmio_emulate_x86_64((ucontext_t *)ucv, va - XBOX_NIC_BASE, NULL, nic_read, nic_write);
}

/* ── Guest memory (bus master: descriptors and buffers are physical) ──
 * Resolved as the OHCI model resolves them (see bus_resolve in ohci.c). */
#define CONTIG_BASE 0x80000000u
#define CONTIG_SIZE (64u * 1024u * 1024u)

static uint32_t bus_resolve(uint32_t addr)
{
    uint32_t alias = xbox_PhysRamAlias();
    if (alias && addr >= alias && addr - alias < XBOX_CONTIG_SIZE)
        return addr - alias;
    if (addr >= g_xbox_image_lo && addr < g_xbox_image_hi)
        return addr;
    if (addr && addr < xbox_ContiguousAllocatedBytes())
        return CONTIG_BASE + addr;
    return addr;
}

static uint8_t *dma_ptr(uint32_t addr, uint32_t len)
{
    uint32_t va = bus_resolve(addr);
    size_t mapped = xbox_GetMappedSize();
    if (!va || !len)
        return NULL;
    if (va >= CONTIG_BASE && (uint64_t)va + len <= (uint64_t)CONTIG_BASE + CONTIG_SIZE)
        return XBOX_VA8(va);
    if ((uint64_t)va + len <= (uint64_t)mapped)
        return XBOX_VA8(va);
    return NULL;
}

typedef struct { uint32_t buf; uint16_t len, flags; } Desc;

static int desc_load(uint32_t addr, Desc *d)
{
    uint8_t *p = dma_ptr(addr, 8);
    if (!p) return 0;
    /* Guest memory: little-endian fields. */
    d->buf = xbox_le32(p); d->len = xbox_le16(p + 4); d->flags = xbox_le16(p + 6);
    return 1;
}

static void desc_store(uint32_t addr, const Desc *d)
{
    uint8_t *p = dma_ptr(addr, 8);
    if (!p) return;
    xbox_st_le16(p + 4, d->len);
    __atomic_store_n((uint16_t *)(p + 6), (uint16_t)XBOX_LE16(d->flags), __ATOMIC_RELEASE);   /* flags last */
}

/* The descriptor the controller works on: NEXT, kept inside the ring. */
static uint32_t ring_cur(uint32_t base_reg, uint32_t next_reg, uint32_t cur_reg, uint32_t count)
{
    uint32_t base = REG(base_reg), cur = REG(next_reg);
    if (cur < base || cur + 8 > base + count * 8)
        cur = base;
    REG(cur_reg) = cur;
    return cur;
}

static void ring_advance(uint32_t base_reg, uint32_t next_reg, uint32_t cur_reg, uint32_t count)
{
    uint32_t base = REG(base_reg), next = REG(cur_reg) + 8;
    if (next >= base + count * 8)
        next = base;
    REG(next_reg) = next;
}

static uint32_t tx_count(void) { return (REG(NIC_RING_SIZE) & 0xFFFFu) + 1; }
static uint32_t rx_count(void) { return (REG(NIC_RING_SIZE) >> 16) + 1; }

static void raise_irq(uint32_t bits)
{
    __atomic_or_fetch(&REG(NIC_IRQ_STATUS), bits, __ATOMIC_SEQ_CST);
}

/* ── slirp ─────────────────────────────────────────────────── */

static Slirp *s_slirp;
static unsigned long s_tx_frames, s_rx_frames, s_rx_dropped;
/* RECOMP_NET_STATS=1: a line a second while traffic flows. */
static int s_stats;
static unsigned long long s_rx_bytes, s_tx_bytes;
static unsigned long s_rx_nobuf, s_rxq_peak, s_irqs;
static int64_t s_rx_pending_ns;
static int s_rx_stalled;
/* Receive pacing: the MCPX NIC is a 100 Mbit/s part, and frames reach the
 * driver at wire speed (a full frame every ~120 us), with the title's own
 * threads running in between. Handed the whole NAT queue in one burst, XNet
 * acknowledged 40-odd segments before the title read any of them, its
 * window fell below one segment, and it reopened the window only on its
 * 200 ms delayed-ACK timer: a download ran at 64 KB per 200 ms. Paced at
 * the wire rate the title reads as data arrives. RECOMP_NET_RX_MBPS
 * (default 100; 0 = no pacing). */
static int64_t s_rx_next_ns;
static int64_t s_rx_ns_per_byte_x1000 = 80000;   /* 100 Mbit/s: 80 ns a byte */
static unsigned long s_irq_posted;
extern volatile long g_dpc_stat_here, g_dpc_stat_skip, g_dpc_stat_timer;                 /* first rx not yet answered */
static int64_t s_ack_lat_sum, s_ack_lat_max;
static unsigned long s_ack_lat_n;

#define RXQ_LEN 256
#define FRAME_MAX 1536
static struct { uint16_t len; uint8_t data[FRAME_MAX]; } s_rxq[RXQ_LEN];
static unsigned s_rxq_head, s_rxq_tail;     /* net thread only */

static slirp_ssize_t cb_send_packet(const void *buf, size_t len, void *opaque)
{
    unsigned next = (s_rxq_tail + 1) % RXQ_LEN;
    (void)opaque;
    if (len > FRAME_MAX || next == s_rxq_head) {
        s_rx_dropped++;
        return (slirp_ssize_t)len;
    }
    memcpy(s_rxq[s_rxq_tail].data, buf, len);
    if (len < 60) {                         /* the wire minimum */
        memset(s_rxq[s_rxq_tail].data + len, 0, 60 - len);
        len = 60;
    }
    s_rxq[s_rxq_tail].len = (uint16_t)len;
    s_rxq_tail = next;
    {
        unsigned long depth = (s_rxq_tail + RXQ_LEN - s_rxq_head) % RXQ_LEN;
        if (depth > s_rxq_peak) s_rxq_peak = depth;
    }
    return (slirp_ssize_t)len;
}

static void cb_guest_error(const char *msg, void *opaque)
{
    (void)opaque;
    fprintf(stderr, "  [NET] slirp: %s\n", msg);
}

static int64_t cb_clock_ns(void *opaque)
{
    struct timespec ts;
    (void)opaque;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000ll + ts.tv_nsec;
}

typedef struct {
    int used;
    int64_t expire_ms;          /* -1: not armed */
    SlirpTimerCb cb;            /* old API */
    void *cb_opaque;
    SlirpTimerId id;            /* new API */
} NetTimer;
static NetTimer s_timers[8];

static void *timer_alloc(void)
{
    int i;
    for (i = 0; i < 8; i++)
        if (!s_timers[i].used) {
            memset(&s_timers[i], 0, sizeof s_timers[i]);
            s_timers[i].used = 1;
            s_timers[i].expire_ms = -1;
            return &s_timers[i];
        }
    return NULL;
}

static void *cb_timer_new(SlirpTimerCb cb, void *cb_opaque, void *opaque)
{
    NetTimer *t = timer_alloc();
    (void)opaque;
    if (t) { t->cb = cb; t->cb_opaque = cb_opaque; }
    return t;
}

static void *cb_timer_new_opaque(SlirpTimerId id, void *cb_opaque, void *opaque)
{
    NetTimer *t = timer_alloc();
    (void)opaque;
    if (t) { t->id = id; t->cb_opaque = cb_opaque; }
    return t;
}

static void cb_timer_free(void *t, void *opaque) { (void)opaque; if (t) ((NetTimer *)t)->used = 0; }
static void cb_timer_mod(void *t, int64_t expire_ms, void *opaque) { (void)opaque; if (t) ((NetTimer *)t)->expire_ms = expire_ms; }
static void cb_poll_socket(slirp_os_socket fd, void *opaque) { (void)fd; (void)opaque; }
static void cb_poll_fd(int fd, void *opaque) { (void)fd; (void)opaque; }
static void cb_notify(void *opaque) { (void)opaque; wake(); }

static void run_timers(void)
{
    int64_t now = cb_clock_ns(NULL) / 1000000;
    int i;
    for (i = 0; i < 8; i++) {
        NetTimer *t = &s_timers[i];
        if (t->used && t->expire_ms >= 0 && now >= t->expire_ms) {
            t->expire_ms = -1;
            if (t->cb) t->cb(t->cb_opaque);
            else slirp_handle_timer(s_slirp, t->id, t->cb_opaque);
        }
    }
}

#define MAX_FDS 256
static struct pollfd s_pfd[MAX_FDS];
static int s_npfd;

static int cb_add_poll(slirp_os_socket fd, int ev, void *opaque)
{
    short e = 0;
    (void)opaque;
    if (s_npfd >= MAX_FDS) return -1;
    if (ev & SLIRP_POLL_IN) e |= POLLIN;
    if (ev & SLIRP_POLL_OUT) e |= POLLOUT;
    if (ev & SLIRP_POLL_PRI) e |= POLLPRI;
    s_pfd[s_npfd].fd = fd;
    s_pfd[s_npfd].events = e;
    s_pfd[s_npfd].revents = 0;
    return s_npfd++;
}

static int cb_get_revents(int idx, void *opaque)
{
    short r;
    int ev = 0;
    (void)opaque;
    if (idx < 0 || idx >= s_npfd) return 0;
    r = s_pfd[idx].revents;
    if (r & POLLIN) ev |= SLIRP_POLL_IN;
    if (r & POLLOUT) ev |= SLIRP_POLL_OUT;
    if (r & POLLPRI) ev |= SLIRP_POLL_PRI;
    if (r & POLLERR) ev |= SLIRP_POLL_ERR;
    if (r & POLLHUP) ev |= SLIRP_POLL_HUP;
    return ev;
}

/* One line per frame under RECOMP_NET_TRACE: protocol, addresses, ports,
 * and for DNS the name asked. */
static void trace_frame(const char *dir, const uint8_t *f, uint32_t len)
{
    char line[256];
    int n = snprintf(line, sizeof line, "  [NET] %.3f %s %u bytes", cb_clock_ns(NULL) / 1e6, dir, len);
    if (len >= 14 && f[12] == 0x08 && f[13] == 0x06) {
        n += snprintf(line + n, sizeof line - n, " ARP");
    } else if (len >= 34 && f[12] == 0x08 && f[13] == 0x00) {
        const uint8_t *ip = f + 14, *l4 = ip + (ip[0] & 15) * 4;
        n += snprintf(line + n, sizeof line - n, " %s %u.%u.%u.%u -> %u.%u.%u.%u",
                      ip[9] == 6 ? "TCP" : ip[9] == 17 ? "UDP" : ip[9] == 1 ? "ICMP" : "IP",
                      ip[12], ip[13], ip[14], ip[15], ip[16], ip[17], ip[18], ip[19]);
        if ((ip[9] == 6 || ip[9] == 17) && l4 + 4 <= f + len) {
            unsigned sp = l4[0] << 8 | l4[1], dp = l4[2] << 8 | l4[3];
            n += snprintf(line + n, sizeof line - n, " port %u -> %u", sp, dp);
            if (ip[9] == 6 && l4 + 16 <= f + len)
                n += snprintf(line + n, sizeof line - n, " flags %02X win %u seq %u ack %u", l4[13],
                              l4[14] << 8 | l4[15],
                              (unsigned)(l4[4] << 24 | l4[5] << 16 | l4[6] << 8 | l4[7]),
                              (unsigned)(l4[8] << 24 | l4[9] << 16 | l4[10] << 8 | l4[11]));
            if (ip[9] == 17 && (dp == 53 || sp == 53) && l4 + 20 <= f + len) {
                const uint8_t *q = l4 + 8 + 12;
                n += snprintf(line + n, sizeof line - n, " dns rcode %u an %u ", l4[8 + 3] & 15, l4[8 + 6] << 8 | l4[8 + 7]);
                while (q < f + len && *q && n < (int)sizeof line - 70) {
                    unsigned l = *q++;
                    n += snprintf(line + n, sizeof line - n, "%.*s.", (int)l, (const char *)q);
                    q += l;
                }
            }
        }
    }
    fprintf(stderr, "%s\n", line);
}

/* RECOMP_NET_TRACE=2: a TLS request's plaintext is still in guest memory
 * when its segments go out. Find "GET /" or "POST /" request lines in the
 * low 64 MB and print the new ones, so an HTTPS client's requests can be
 * read without breaking its TLS. process_vm_readv on ourselves turns an
 * unmapped page into a short read instead of a fault. */
static void trace_http_requests(void)
{
    static char seen[64][160];
    static unsigned nseen;
    static uint8_t buf[65536 + 256];
    uint32_t va;
    for (va = 0x10000; va < 0x04000000u; va += 65536) {
        struct iovec local = { buf, sizeof buf }, remote = { XBOX_VA8(va), sizeof buf };
        ssize_t got = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
        ssize_t i;
        if (got <= 0)
            continue;
        for (i = 0; i + 16 < got && i < 65536; i++) {
            char line[160];
            unsigned k, j;
            if (memcmp(buf + i, "GET /", 5) && memcmp(buf + i, "POST /", 6))
                continue;
            for (k = 0; k < sizeof line - 1 && i + k < got && buf[i + k] >= 0x20 && buf[i + k] < 0x7F; k++)
                line[k] = (char)buf[i + k];
            line[k] = 0;
            if (k < 12 || !strstr(line, " HTTP/"))
                continue;
            for (j = 0; j < nseen && j < 64; j++)
                if (!strcmp(seen[j], line)) break;
            if (j < nseen && j < 64)
                continue;
            snprintf(seen[nseen++ % 64], sizeof seen[0], "%s", line);
            fprintf(stderr, "  [NET] http request at 0x%08X: %s\n", va + (uint32_t)i, line);
        }
    }
}

/* ── The controller's work (net thread) ───────────────────── */

static int dma_on(void) { return !(REG(NIC_TXRX_CONTROL) & TXRX_DMA_OFF); }

static void do_tx(void)
{
    static uint8_t frame[16384];
    static uint32_t off;
    uint32_t n = tx_count(), i;
    int sent = 0;

    if (!(REG(NIC_TX_CONTROL) & 1) || !dma_on())
        return;
    __atomic_and_fetch(&REG(NIC_TXRX_CONTROL), ~TXRX_IDLE, __ATOMIC_SEQ_CST);
    for (i = 0; i < n; i++) {
        uint32_t at = ring_cur(NIC_TX_RING, NIC_TX_NEXT, NIC_TX_CUR, n), len;
        uint8_t *src;
        Desc d;
        if (!desc_load(at, &d) || !(d.flags & TX_VALID))
            break;
        len = (uint32_t)d.len + 1;
        src = dma_ptr(d.buf, len);
        if (src && off + len <= sizeof frame) {
            memcpy(frame + off, src, len);
            off += len;
        }
        if (d.flags & TX_LAST) {
            if (s_trace)
                trace_frame("tx", frame, off);
            if (s_trace > 1 && off > 54 + 100 && frame[23] == 6 && frame[36] == 0x01 && frame[37] == 0xBB)
                trace_http_requests();      /* a large segment to port 443 */
            slirp_input(s_slirp, frame, (int)off);
            s_tx_frames++;
            s_tx_bytes += off;
            if (s_rx_pending_ns) {
                int64_t l = cb_clock_ns(NULL) - s_rx_pending_ns;
                s_ack_lat_sum += l; s_ack_lat_n++;
                if (l > s_ack_lat_max) s_ack_lat_max = l;
                s_rx_pending_ns = 0;
            }
            off = 0;
            sent = 1;
        }
        d.flags &= (uint16_t)~(TX_VALID | TX_ERRORS);
        desc_store(at, &d);
        ring_advance(NIC_TX_RING, NIC_TX_NEXT, NIC_TX_CUR, n);
    }
    __atomic_or_fetch(&REG(NIC_TXRX_CONTROL), TXRX_IDLE, __ATOMIC_SEQ_CST);
    if (sent)
        raise_irq(IRQ_TX);
}

static void do_rx(void)
{
    uint32_t n = rx_count();
    int got = 0;

    while (s_rxq_head != s_rxq_tail && (REG(NIC_RX_CONTROL) & 1) && dma_on()) {
        uint32_t at = ring_cur(NIC_RX_RING, NIC_RX_NEXT, NIC_RX_CUR, n);
        uint32_t len = s_rxq[s_rxq_head].len;
        uint8_t *dst;
        Desc d;
        if (s_rx_ns_per_byte_x1000) {
            int64_t now = cb_clock_ns(NULL);
            if (now < s_rx_next_ns)
                break;                      /* still on the wire */
            if (s_rx_next_ns < now - 1000000)
                s_rx_next_ns = now;         /* idle line: no credit beyond 1 ms */
            s_rx_next_ns += ((int64_t)len + 24) * s_rx_ns_per_byte_x1000 / 1000;
        }
        if (!desc_load(at, &d) || !(d.flags & RX_AVAIL)) {
            if (s_trace && !s_rx_stalled)
                fprintf(stderr, "  [NET] %.3f rx ring full, %u queued\n", cb_clock_ns(NULL) / 1e6,
                        (unsigned)((s_rxq_tail + RXQ_LEN - s_rxq_head) % RXQ_LEN));
            s_rx_stalled = 1;
            s_rx_nobuf++;
            break;                          /* the driver has no buffer: keep it */
        }
        dst = dma_ptr(d.buf, len);
        if (dst && (uint32_t)d.len + 1 >= len) {
            memcpy(dst, s_rxq[s_rxq_head].data, len);
            d.len = (uint16_t)len;
            if (s_trace && s_rx_stalled)
                fprintf(stderr, "  [NET] %.3f rx ring has room again\n", cb_clock_ns(NULL) / 1e6);
            s_rx_stalled = 0;
            s_rx_frames++;
            s_rx_bytes += len;
            if (s_trace)
                trace_frame("rx", dst, len);
        } else {
            d.len = 0;
            s_rx_dropped++;
        }
        d.flags = RX_BIT4 | RX_DESC_VALID;
        desc_store(at, &d);
        ring_advance(NIC_RX_RING, NIC_RX_NEXT, NIC_RX_CUR, n);
        s_rxq_head = (s_rxq_head + 1) % RXQ_LEN;
        got = 1;
    }
    if (got) {
        if (!s_rx_pending_ns) s_rx_pending_ns = cb_clock_ns(NULL);
        raise_irq(IRQ_RX);
    }
}

/* The controller's timer: IRQ_STATUS bit 5 every POLLING_INTERVAL ticks
 * (97 ticks a millisecond; the driver's usual 970 is 10 ms) while the driver
 * has it unmasked. XNET's own timers run off it. */
static void do_timer(void)
{
    static int64_t next_ns;
    int64_t now = cb_clock_ns(NULL), period;
    uint32_t ticks = REG(NIC_POLL_INTERVAL) & 0xFFFF;
    if (!(REG(NIC_IRQ_MASK) & IRQ_TIMER) || !ticks) {
        next_ns = 0;
        return;
    }
    period = (int64_t)ticks * 1000000 / 97;
    if (period < 1000000) period = 1000000;
    if (!next_ns || now - next_ns > 100 * period)
        next_ns = now + period;
    if (now >= next_ns) {
        raise_irq(IRQ_TIMER);
        next_ns += period;
    }
}

/* ── Interrupt delivery (as ohci.c delivers its own) ──────── */

typedef void (*recomp_func_t)(void);
extern recomp_func_t recomp_lookup(uint32_t xbox_va);
extern int  xbox_worker_stack_alloc(void);
extern void xbox_worker_stack_free(int slot);
extern uint32_t xbox_GetConnectedInterrupt(uint32_t vector);
extern uint32_t xbox_AllocThreadTib(void);
extern __thread uint32_t g_eax, g_ecx, g_edx, g_esp, g_ebx, g_esi, g_edi, g_fs_base;

/* BOOLEAN ServiceRoutine(PKINTERRUPT, PVOID context), stdcall, on g_esp. */
static int nic_isr_call(void)
{
    uint32_t kint = xbox_GetConnectedInterrupt(NIC_VECTOR), routine, context;
    recomp_func_t fn;
    int irql;
    if (!kint)
        return -1;
    routine = xbox_rd32((kint) + 0);
    context = xbox_rd32((kint) + 4);
    if (!routine || !(fn = recomp_lookup(routine)))
        return -1;
    g_esp -= 4; xbox_wr32(g_esp, context);
    g_esp -= 4; xbox_wr32(g_esp, kint);
    g_esp -= 4; xbox_wr32(g_esp, 0xDEADBEEFu);
    irql = xbox_IrqlEnterInterrupt(16);
    fn();
    xbox_IrqlLeaveInterrupt(irql);
    return (int)(g_eax & 1u);
}

static void nic_isr_on_holder(void) { nic_isr_call(); }

static void deliver_irq(void)
{
    static unsigned held_off, repeats, last_ack;
    static int warned;
    int gated, slot, claimed;

    if (!(REG(NIC_IRQ_STATUS) & REG(NIC_IRQ_MASK)) || !xbox_GetConnectedInterrupt(NIC_VECTOR))
        return;
    xbox_IrqSetHandler(XBOX_IRQ_NIC, nic_isr_on_holder);
    if (xbox_IrqSafePointsOn()) {
        int how = xbox_IrqPost(XBOX_IRQ_NIC);
        if (how == XBOX_IRQ_POSTED) {
            s_irq_posted++;
            return;
        }
        gated = how == XBOX_IRQ_GATED;
        if (!gated)
            xbox_IrqNoteUngated(XBOX_IRQ_NIC);
    } else {
        gated = xbox_DispatchGateOn() ? xbox_DispatchGateTryEnter() : !xbox_IrqlBlocksInterrupts();
        if (!gated && ++held_off <= 200)    /* ~200 ms of 1 ms passes */
            return;
        if (!gated)
            xbox_IrqNoteUngated(XBOX_IRQ_NIC);
        held_off = 0;
    }
    /* A source the driver never acknowledges would spin the ISR for ever. */
    if (s_ack_seq == last_ack) {
        if (++repeats > 2000) {
            if (!warned++)
                fprintf(stderr, "  [NET] interrupt status %08X never acknowledged; holding the line\n",
                        REG(NIC_IRQ_STATUS));
            if (gated)
                xbox_DispatchGateLeave();
            return;
        }
    } else {
        repeats = 0;
        last_ack = s_ack_seq;
    }
    slot = xbox_worker_stack_alloc();
    if (slot >= 0) {
        g_esp = XBOX_WORKER_STACK_TOP(slot);
        g_eax = g_ecx = g_edx = g_ebx = g_esi = g_edi = 0;
        claimed = nic_isr_call();
        s_irqs++;
        /* The ISR's DPC (XNet's receive work) runs now, still holding the
         * gate on this worker stack, as the console runs DPCs the moment
         * the interrupt returns below DISPATCH. Left to the timer thread it
         * ran a millisecond or two later per pass and handled about one
         * frame each time: downloads crawled at under 1 MB/s. */
        if (gated)
            xbox_DpcDrainHere();
        xbox_worker_stack_free(slot);
        if (s_trace) {
            static unsigned n;
            if (n++ < 20)
                RECOMP_VLOG("  [NET] irq %08X -> ISR %s\n", REG(NIC_IRQ_STATUS),
                        claimed < 0 ? "not callable" : claimed ? "claimed it" : "declined it");
        }
    }
    if (gated)
        xbox_DispatchGateLeave();
}

static void *net_thread(void *unused)
{
    unsigned long last_report = 0;
    (void)unused;
    g_fs_base = xbox_AllocThreadTib();
    if (!g_fs_base) {
        fprintf(stderr, "  [NET] no TIB for the network thread; network off\n");
        return NULL;
    }
    for (;;) {
        uint32_t timeout = 1;                   /* ms: the timer and the level-irq repeat */
        int r;
        s_npfd = 0;
        s_pfd[0].fd = s_wake_fd;
        s_pfd[0].events = POLLIN;
        s_pfd[0].revents = 0;
        s_npfd = 1;
        slirp_pollfds_fill_socket(s_slirp, &timeout, cb_add_poll, NULL);
        if (timeout > 1) timeout = 1;
        {
            struct timespec ts;
            int64_t wait_ns = (int64_t)timeout * 1000000;
            if (s_rxq_head != s_rxq_tail && s_rx_ns_per_byte_x1000) {
                int64_t due = s_rx_next_ns - cb_clock_ns(NULL);
                if (due < wait_ns)
                    wait_ns = due > 0 ? due : 0;
            }
            ts.tv_sec = 0;
            ts.tv_nsec = (long)wait_ns;
            r = ppoll(s_pfd, (nfds_t)s_npfd, &ts, NULL);
        }
        if (r > 0 && (s_pfd[0].revents & POLLIN)) {
            uint64_t v;
            ssize_t rr = read(s_wake_fd, &v, sizeof v);
            (void)rr;
        }
        slirp_pollfds_poll(s_slirp, r < 0 && errno != EINTR, cb_get_revents, NULL);
        run_timers();
        if (s_tx_kick) {
            s_tx_kick = 0;
            do_tx();
        }
        do_rx();
        do_timer();
        if (s_trace) {
            static uint32_t last_mask = ~0u;
            if (REG(NIC_IRQ_MASK) != last_mask) {
                last_mask = REG(NIC_IRQ_MASK);
                fprintf(stderr, "  [NET] irq mask %08X, polling interval %u\n", last_mask,
                        REG(NIC_POLL_INTERVAL));
            }
        }
        deliver_irq();
        if (s_stats) {
            static int64_t t0;
            static unsigned long long rx0, tx0;
            static unsigned long drop0, nobuf0, irq0, post0;
            static long here0, timer0, skip0;
            int64_t now = cb_clock_ns(NULL);
            if (!t0) t0 = now;
            if (now - t0 >= 1000000000ll) {
                if (s_rx_bytes != rx0 || s_tx_bytes != tx0)
                    fprintf(stderr, "  [NET] rx %.1f KB/s tx %.1f KB/s, dropped %lu, no rx buffer %lu, "
                                    "queue peak %lu, irqs %lu (+%lu posted), rx->tx avg %.2f ms max %.2f ms, "
                                    "dpcs on guest %ld timer %ld skipped %ld\n",
                            (s_rx_bytes - rx0) / 1024.0, (s_tx_bytes - tx0) / 1024.0,
                            s_rx_dropped - drop0, s_rx_nobuf - nobuf0, s_rxq_peak, s_irqs - irq0,
                            s_irq_posted - post0,
                            s_ack_lat_n ? s_ack_lat_sum / 1e6 / s_ack_lat_n : 0.0, s_ack_lat_max / 1e6,
                            g_dpc_stat_here - here0, g_dpc_stat_timer - timer0, g_dpc_stat_skip - skip0);
                post0 = s_irq_posted; here0 = g_dpc_stat_here; timer0 = g_dpc_stat_timer; skip0 = g_dpc_stat_skip;
                s_ack_lat_sum = s_ack_lat_max = 0; s_ack_lat_n = 0;
                rx0 = s_rx_bytes; tx0 = s_tx_bytes; drop0 = s_rx_dropped; nobuf0 = s_rx_nobuf;
                irq0 = s_irqs; s_rxq_peak = 0; t0 = now;
            }
        }
        if (s_tx_frames + s_rx_frames >= last_report + 200) {
            last_report = s_tx_frames + s_rx_frames;
            fprintf(stderr, "  [NET] %lu frames sent, %lu received, %lu dropped\n",
                    s_tx_frames, s_rx_frames, s_rx_dropped);
        }
    }
    return NULL;
}

void xbox_NicInit(void)
{
    static int done;
    const char *env = getenv("RECOMP_NET");
    SlirpConfig cfg;
    static SlirpCb cb;
    pthread_t th;
    DWORD old;
    LPVOID at;

    if (done)
        return;
    done = 1;
    if (env && env[0] == '0')
        return;
    s_trace = getenv("RECOMP_NET_TRACE") ? atoi(getenv("RECOMP_NET_TRACE")) : 0;
    s_stats = getenv("RECOMP_NET_STATS") != NULL;
    if (getenv("RECOMP_NET_RX_MBPS")) {
        long mbps = atol(getenv("RECOMP_NET_RX_MBPS"));
        s_rx_ns_per_byte_x1000 = mbps > 0 ? 8000000 / mbps : 0;
    }
    if (getenv("RECOMP_NET_TRACE") && !s_trace)
        s_trace = 1;

    memset(&cfg, 0, sizeof cfg);
    cfg.version = 6;        /* 6: register_poll_socket; older ones call register_poll_fd */
    cfg.in_enabled = true;
    inet_pton(AF_INET, "10.0.2.0", &cfg.vnetwork);
    inet_pton(AF_INET, "255.255.255.0", &cfg.vnetmask);
    inet_pton(AF_INET, "10.0.2.2", &cfg.vhost);
    inet_pton(AF_INET, "10.0.2.15", &cfg.vdhcp_start);
    inet_pton(AF_INET, "10.0.2.3", &cfg.vnameserver);
    cfg.vhostname = "xbox";
    cfg.if_mtu = 1500;
    cfg.if_mru = 1500;
    cb.send_packet = cb_send_packet;
    cb.guest_error = cb_guest_error;
    cb.clock_get_ns = cb_clock_ns;
    cb.timer_new = cb_timer_new;
    cb.timer_new_opaque = cb_timer_new_opaque;
    cb.timer_free = cb_timer_free;
    cb.timer_mod = cb_timer_mod;
    cb.register_poll_socket = cb_poll_socket;
    cb.unregister_poll_socket = cb_poll_socket;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    cb.register_poll_fd = cb_poll_fd;       /* every callback set: none is ever NULL */
    cb.unregister_poll_fd = cb_poll_fd;
#pragma GCC diagnostic pop
    cb.notify = cb_notify;
    s_slirp = slirp_new(&cfg, &cb, NULL);
    s_wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (!s_slirp || s_wake_fd < 0) {
        fprintf(stderr, "  [NET] slirp could not start; no network adapter\n");
        return;
    }

    memset((void *)s_reg, 0, sizeof s_reg);
    REG(NIC_TXRX_CONTROL) = TXRX_IDLE;
    REG(NIC_ADAPTER_CTL) = ADAPTER_LINKUP;
    phy_reset();

    /* The registers must fault to be answered: the page goes inaccessible
     * and the SIGSEGV path routes it here (xbox_PosixMmioFault). */
    at = (LPVOID)(uintptr_t)XBOX_VA8(XBOX_NIC_BASE);
    if (!VirtualProtect(at, 0x1000, PAGE_NOACCESS, &old)) {
        fprintf(stderr, "  [NET] cannot trap 0x%08X; no network adapter\n", XBOX_NIC_BASE);
        return;
    }
    s_enabled = 1;
    if (pthread_create(&th, NULL, net_thread, NULL) != 0) {
        s_enabled = 0;
        return;
    }
    pthread_detach(th);
    fprintf(stderr, "  NET: nForce MAC at 0x%08X (IRQ %d), MAC %02X:%02X:%02X:%02X:%02X:%02X, "
                    "NAT 10.0.2.0/24 via libslirp\n", XBOX_NIC_BASE, NIC_VECTOR,
            s_mac[0], s_mac[1], s_mac[2], s_mac[3], s_mac[4], s_mac[5]);
}

#else   /* no slirp or no decoder: the adapter does not exist */

void xbox_NicInit(void) {}
int xbox_NicHandleMmio(void *ucv, uint32_t va) { (void)ucv; (void)va; return 0; }
int xbox_NicMmioAccess(uint32_t va, int size, int is_write, uint64_t *val)
{ (void)va; (void)size; (void)is_write; (void)val; return 0; }

#endif
