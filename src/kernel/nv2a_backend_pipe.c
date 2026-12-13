/*
 * nv2a_backend_pipe.c - the render back end on a thread of its own.
 *
 * The GPU thread did two jobs in turn: walk the pushbuffer (decode methods,
 * gather vertices, run fixed function or vertex programs on the CPU) and then
 * hand each batch to the back end, which records it for the host GPU. On the
 * PS4 each was about a third of that thread's time, one after the other, on
 * one slow core. Here the walk only copies a batch into a queue and goes on;
 * a second thread feeds the queue to the back end. The two overlap.
 *
 * Order is kept: every back-end call goes through the queue or waits for it
 * to empty first.
 *   queued:  clear, draw, report_clear, report_get
 *   drained: flip, guest_write, blit, present_sync -- they read or write
 *            guest memory, or present, on the walk's clock
 * report_poll comes from the ack thread too: it runs when the back end is
 * free, and otherwise the worker polls when it next runs out of work.
 *
 * A batch points into the executor's buffers, which the next batch reuses, so
 * draw copies it whole: vertices, per-vertex outputs, texture and render
 * state, combiners, and a vertex-program batch's inputs, indices, program and
 * constants. Guest memory a batch names (textures) is read when the worker
 * gets to it, as the hardware reads it when it gets there; a title knows the
 * GPU is done with memory from a semaphore release, and the executor drains
 * the queue before writing one (nv2a_backend_pipe_drain).
 *
 * RECOMP_GPU_PIPELINE: 1 on, 0 off; on by default on the PS4 only.
 */
#include "nv2a_backend.h"
#include "platform/host_time.h"   /* xbox_HostThreadPlace */

#if defined(_WIN32)
#include "../platform/win_shim/win_posix.h"   /* pthreads over SRW locks */
#else
#include <pthread.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { OP_CLEAR, OP_DRAW, OP_REPORT_CLEAR, OP_REPORT_GET, OP_RELEASE };

typedef struct PipeItem {
    int op;
    Nv2aSurface surf;
    /* OP_CLEAR */
    Nv2aRenderState rs;
    uint32_t flags, argb, zstencil;
    /* OP_DRAW: batch and the copies its pointers name, in `mem` */
    Nv2aBatch batch;
    /* OP_REPORT_GET */
    uint32_t va;
    uint64_t stamp;
    uint64_t ring_end;       /* the ring position past this item; 0: from malloc */
    unsigned char mem[];
} PipeItem;

#define PIPE_SLOTS 4096u
/* Items live in one ring, freed in the order they were queued: a malloc
 * per draw (tens of KB with a vertex program's constants) was a system call
 * each way on the PS4, and that cost the GPU thread more than it saved. */
#if defined(__XSDK__)
#define PIPE_RING_BYTES ((uint64_t)8u << 20)
#else
#define PIPE_RING_BYTES ((uint64_t)32u << 20)
#endif

static const Nv2aBackend *s_real;
static void (*s_real_present_sync)(void);
static Nv2aBackend s_pipe;

static pthread_mutex_t s_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t s_have = PTHREAD_COND_INITIALIZER;     /* worker: items */
static pthread_cond_t s_room = PTHREAD_COND_INITIALIZER;     /* producer: room / drained */
static pthread_mutex_t s_be = PTHREAD_MUTEX_INITIALIZER;     /* the real back end */
static PipeItem *s_q[PIPE_SLOTS];
static unsigned s_head, s_tail;          /* produce at head, consume at tail */
static unsigned char *s_ring;
static uint64_t s_wpos, s_rpos;          /* allocated up to / freed up to */
static int s_busy;                       /* worker is running an item */
static int s_worker_waiting;             /* worker sleeping on s_have */
static int s_room_waiters;               /* producer/drain sleeping on s_room */
static volatile int s_poll_wanted;
static int s_started;

volatile int g_nv2a_pipe_busy;           /* for samplers: worker in the back end */
volatile unsigned g_nv2a_pipe_depth;

static uint32_t s_pipe_prog_rev, s_pipe_const_rev, s_pipe_ninstr;
static uint32_t s_be_prog[136][4];
static float    s_be_const[192][4];

static void run_item(PipeItem *it)
{
    switch (it->op) {
    case OP_CLEAR:
        s_real->clear(&it->surf, &it->rs, it->flags, it->argb, it->zstencil);
        break;
    case OP_DRAW:
        if (it->batch.vsh && !it->batch.vsh->ffp_f) {
            Nv2aVshBatch *cv = (Nv2aVshBatch *)(void *)it->batch.vsh;
            if (cv->program)
                memcpy(s_be_prog, cv->program, (size_t)(cv->ninstr > 136 ? 136 : cv->ninstr) * 16);
            else
                cv->program = (const uint32_t (*)[4])s_be_prog;
            if (cv->constants)
                memcpy(s_be_const, cv->constants, sizeof s_be_const);
            else
                cv->constants = (const float (*)[4])s_be_const;
        }
        s_real->draw(&it->surf, &it->batch);
        break;
    case OP_REPORT_CLEAR:
        s_real->report_clear();
        break;
    case OP_REPORT_GET:
        s_real->report_get(it->va, it->stamp);
        break;
    case OP_RELEASE: {
        /* The semaphore, written when the back end reaches it: what was
         * queued before it is recorded, as the GPU releases it once the
         * work ahead of it is done. */
        extern void nv2a_pb_exec_sem_write(uint32_t va, uint32_t value);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        nv2a_pb_exec_sem_write(it->va, (uint32_t)it->stamp);
        break;
    }
    }
}

#if defined(__ORBIS__) || defined(__XSDK__)
__thread int t_nv2a_pipe_worker;
/* What the back end's thread is doing (sampled by wall clock, native_cpu.c):
 * 1 gather, 2 textures, 3 descriptors, 4 recording, 5 submit/sync, 6 setup. */
volatile int g_nv2a_be_state;
#define PIPE_STATE_SET(v) (g_nv2a_gpu_state = (v))
#else
#define PIPE_STATE_SET(v) ((void)0)
#endif
extern volatile int g_nv2a_gpu_state;

static void *worker(void *arg)
{
    (void)arg;
#if defined(__ORBIS__) || defined(__XSDK__)
    t_nv2a_pipe_worker = 1;
    xbox_HostThreadPlace(XBOX_THREAD_RENDER);   /* a core of its own */
#endif
    for (;;) {
        unsigned t = s_tail;
        unsigned h = __atomic_load_n(&s_head, __ATOMIC_ACQUIRE);
        if (h == t) {
            pthread_mutex_lock(&s_mu);
            __atomic_store_n(&s_worker_waiting, 1, __ATOMIC_SEQ_CST);
            while (__atomic_load_n(&s_head, __ATOMIC_SEQ_CST) == s_tail) {
                if (__atomic_load_n(&s_room_waiters, __ATOMIC_SEQ_CST))
                    pthread_cond_broadcast(&s_room);
                if (s_poll_wanted && s_real->report_poll) {
                    s_poll_wanted = 0;
                    __atomic_store_n(&s_worker_waiting, 0, __ATOMIC_SEQ_CST);
                    pthread_mutex_unlock(&s_mu);
                    pthread_mutex_lock(&s_be);
                    s_real->report_poll();
                    pthread_mutex_unlock(&s_be);
                    pthread_mutex_lock(&s_mu);
                    __atomic_store_n(&s_worker_waiting, 1, __ATOMIC_SEQ_CST);
                    continue;
                }
                pthread_cond_wait(&s_have, &s_mu);
            }
            __atomic_store_n(&s_worker_waiting, 0, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&s_mu);
            continue;
        }

        g_nv2a_pipe_busy = 1;
        __atomic_store_n(&s_busy, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_lock(&s_be);
        while (t != h) {
            PipeItem *it = s_q[t % PIPE_SLOTS];
            run_item(it);
            t++;
            if (it->ring_end)
                __atomic_store_n(&s_rpos, it->ring_end, __ATOMIC_RELEASE);
            else
                free(it);
            __atomic_store_n(&s_tail, t, __ATOMIC_RELEASE);
            if (__atomic_load_n(&s_room_waiters, __ATOMIC_SEQ_CST)) {
                pthread_mutex_lock(&s_mu);
                pthread_cond_broadcast(&s_room);
                pthread_mutex_unlock(&s_mu);
            }
            if (t == h)
                h = __atomic_load_n(&s_head, __ATOMIC_ACQUIRE);
        }
        pthread_mutex_unlock(&s_be);
        __atomic_store_n(&s_busy, 0, __ATOMIC_SEQ_CST);
        g_nv2a_pipe_busy = 0;
        if (__atomic_load_n(&s_room_waiters, __ATOMIC_SEQ_CST)) {
            pthread_mutex_lock(&s_mu);
            pthread_cond_broadcast(&s_room);
            pthread_mutex_unlock(&s_mu);
        }
    }
    return NULL;
}

static void push(PipeItem *it)
{
    if (s_head - __atomic_load_n(&s_tail, __ATOMIC_ACQUIRE) >= PIPE_SLOTS) {
        int st = g_nv2a_gpu_state;
        pthread_mutex_lock(&s_mu);
        __atomic_add_fetch(&s_room_waiters, 1, __ATOMIC_SEQ_CST);
        PIPE_STATE_SET(4);                    /* pipe full */
        while (s_head - __atomic_load_n(&s_tail, __ATOMIC_SEQ_CST) >= PIPE_SLOTS)
            pthread_cond_wait(&s_room, &s_mu);
        PIPE_STATE_SET(st);
        __atomic_sub_fetch(&s_room_waiters, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_unlock(&s_mu);
    }
    s_q[s_head % PIPE_SLOTS] = it;
    __atomic_store_n(&s_head, s_head + 1, __ATOMIC_RELEASE);
    if (__atomic_load_n(&s_worker_waiting, __ATOMIC_SEQ_CST)) {
        pthread_mutex_lock(&s_mu);
        pthread_cond_signal(&s_have);
        pthread_mutex_unlock(&s_mu);
    }
}

void nv2a_backend_pipe_drain(void)
{
    if (!s_started)
        return;
    pthread_mutex_lock(&s_mu);
    __atomic_add_fetch(&s_room_waiters, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&s_head, __ATOMIC_SEQ_CST) != __atomic_load_n(&s_tail, __ATOMIC_SEQ_CST)
        || __atomic_load_n(&s_busy, __ATOMIC_SEQ_CST)) {
        int st = g_nv2a_gpu_state;
        PIPE_STATE_SET(7);                    /* pipe drain */
        while (__atomic_load_n(&s_head, __ATOMIC_SEQ_CST) != __atomic_load_n(&s_tail, __ATOMIC_SEQ_CST)
               || __atomic_load_n(&s_busy, __ATOMIC_SEQ_CST))
            pthread_cond_wait(&s_room, &s_mu);
        PIPE_STATE_SET(st);
    }
    __atomic_sub_fetch(&s_room_waiters, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&s_mu);
}

static PipeItem *item_new(int op, size_t extra)
{
    uint64_t n = (sizeof(PipeItem) + extra + 63u) & ~(uint64_t)63u;
    uint64_t off, skip;
    PipeItem *it;
    if (n > PIPE_RING_BYTES / 2) {
        it = (PipeItem *)malloc(sizeof *it + extra);
        if (!it) {
            fprintf(stderr, "[GPU] pipeline: out of memory (%zu bytes)\n", sizeof *it + extra);
            abort();
        }
        if (op != OP_DRAW)
            memset(it, 0, sizeof *it);
        it->op = op;
        it->ring_end = 0;
        return it;
    }
    off = s_wpos % PIPE_RING_BYTES;
    skip = off + n > PIPE_RING_BYTES ? PIPE_RING_BYTES - off : 0;
    if (s_wpos + skip + n - __atomic_load_n(&s_rpos, __ATOMIC_ACQUIRE) > PIPE_RING_BYTES) {
        int st = g_nv2a_gpu_state;
        pthread_mutex_lock(&s_mu);
        __atomic_add_fetch(&s_room_waiters, 1, __ATOMIC_SEQ_CST);
        PIPE_STATE_SET(4);                /* pipe full (ring bytes) */
        while (s_wpos + skip + n - __atomic_load_n(&s_rpos, __ATOMIC_SEQ_CST) > PIPE_RING_BYTES)
            pthread_cond_wait(&s_room, &s_mu);
        PIPE_STATE_SET(st);
        __atomic_sub_fetch(&s_room_waiters, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_unlock(&s_mu);
    }
    s_wpos += skip;
    it = (PipeItem *)(s_ring + s_wpos % PIPE_RING_BYTES);
    s_wpos += n;
    if (op != OP_DRAW)
        memset(it, 0, sizeof *it);
    it->op = op;
    it->ring_end = s_wpos;
    return it;
}

/* ── Queued calls ─────────────────────────────────────────── */

static void p_clear(const Nv2aSurface *s, const Nv2aRenderState *rs,
                    uint32_t flags, uint32_t argb, uint32_t zstencil)
{
    PipeItem *it = item_new(OP_CLEAR, 0);
    it->surf = *s;
    if (rs) it->rs = *rs;
    it->flags = flags; it->argb = argb; it->zstencil = zstencil;
    push(it);
}

/* Bump allocation in the item's tail, 16-byte aligned. */
typedef struct { unsigned char *p; size_t used, cap; } Arena;
static void *arena_copy(Arena *a, const void *src, size_t n)
{
    void *d;
    if (!src || !n)
        return NULL;
    a->used = (a->used + 15u) & ~(size_t)15u;
    d = a->p + a->used;
    a->used += n;
    if (a->used > a->cap) {
        fprintf(stderr, "[GPU] pipeline: batch copy overran (%zu > %zu)\n", a->used, a->cap);
        abort();
    }
    memcpy(d, src, n);
    return d;
}

static size_t al16(size_t n) { return (n + 15u) & ~(size_t)15u; }

static void p_draw(const Nv2aSurface *s, const Nv2aBatch *b)
{
    const Nv2aVshBatch *v = b->vsh;
    size_t need = 0, nv = v ? 0 : b->count;
    PipeItem *it;
    Arena a;
    Nv2aBatch *c;
    int i;

    if (b->vertices) need += al16(nv * sizeof(Nv2aVertex));
    if (b->full) need += al16(nv * sizeof(Nv2aVertexFull));
    if (b->texture) need += al16(sizeof(Nv2aTexture));
    if (b->state) need += al16(sizeof(Nv2aRenderState));
    if (b->combiner) need += al16(sizeof(Nv2aCombiner));
    for (i = 0; i < 4; i++)
        if (b->stage[i]) need += al16(sizeof(Nv2aTexture));
    int copy_prog = 0, copy_const = 0;
    if (v) {
        copy_prog = v->program && !(v->prog_rev && v->prog_rev == s_pipe_prog_rev && v->ninstr == s_pipe_ninstr);
        copy_const = v->constants && !(v->const_rev && v->const_rev == s_pipe_const_rev);
        need += al16(sizeof *v);
        if (v->inputs) need += al16((size_t)v->ninputs * sizeof v->inputs[0]);
        if (v->indices) need += al16((size_t)v->nindices * sizeof v->indices[0]);
        if (copy_prog) need += al16((size_t)v->ninstr * sizeof v->program[0]);
        if (copy_const) need += al16(192 * sizeof v->constants[0]);
        if (v->ffp_f) need += al16(92 * sizeof v->ffp_f[0]);
        if (v->ffp_k) need += al16(8 * sizeof v->ffp_k[0]);
        if (v->gather) need += al16(v->gather_bytes);
    }
    it = item_new(OP_DRAW, need + 16);
    it->surf = *s;
    a.p = it->mem; a.used = 0; a.cap = need + 16;
    c = &it->batch;
    *c = *b;
    c->vertices = (const Nv2aVertex *)arena_copy(&a, b->vertices, nv * sizeof(Nv2aVertex));
    c->full = (const Nv2aVertexFull *)arena_copy(&a, b->full, nv * sizeof(Nv2aVertexFull));
    c->texture = (const Nv2aTexture *)arena_copy(&a, b->texture, sizeof(Nv2aTexture));
    c->state = (const Nv2aRenderState *)arena_copy(&a, b->state, sizeof(Nv2aRenderState));
    c->combiner = (const Nv2aCombiner *)arena_copy(&a, b->combiner, sizeof(Nv2aCombiner));
    for (i = 0; i < 4; i++)
        c->stage[i] = (const Nv2aTexture *)arena_copy(&a, b->stage[i], sizeof(Nv2aTexture));
    if (v) {
        Nv2aVshBatch *cv = (Nv2aVshBatch *)arena_copy(&a, v, sizeof *v);
        cv->inputs = (const float (*)[16][4])arena_copy(&a, v->inputs, (size_t)v->ninputs * sizeof v->inputs[0]);
        cv->indices = (const uint32_t *)arena_copy(&a, v->indices, (size_t)v->nindices * sizeof v->indices[0]);
        cv->program = copy_prog ? (const uint32_t (*)[4])arena_copy(&a, v->program, (size_t)v->ninstr * sizeof v->program[0]) : NULL;
        cv->constants = copy_const ? (const float (*)[4])arena_copy(&a, v->constants, 192 * sizeof v->constants[0]) : NULL;
        if (copy_prog) { s_pipe_prog_rev = v->prog_rev; s_pipe_ninstr = v->ninstr; }
        if (copy_const) { s_pipe_const_rev = v->const_rev; }
        cv->ffp_f = (const float (*)[4])arena_copy(&a, v->ffp_f, 92 * sizeof v->ffp_f[0]);
        cv->ffp_k = (const uint32_t (*)[4])arena_copy(&a, v->ffp_k, 8 * sizeof v->ffp_k[0]);
        cv->gather = v->gather ? arena_copy(&a, v->gather, v->gather_bytes) : NULL;
        c->vsh = cv;
    }
    push(it);
}

static void p_report_clear(void)
{
    push(item_new(OP_REPORT_CLEAR, 0));
}

/* A semaphore release, in order behind the queued work (PS4): the walk goes
 * on instead of draining the queue at every release, which held the title,
 * the walk and the back end in lockstep. 0 when the pipeline is not
 * running: the caller drains and writes it itself. */
int nv2a_backend_pipe_release(uint32_t va, uint32_t value)
{
    PipeItem *it;
    if (!s_started)
        return 0;
    it = item_new(OP_RELEASE, 0);
    it->va = va;
    it->stamp = value;
    push(it);
    return 1;
}

static void p_report_get(uint32_t va, uint64_t stamp)
{
    PipeItem *it = item_new(OP_REPORT_GET, 0);
    it->va = va; it->stamp = stamp;
    push(it);
}

/* From the GPU thread and the ack thread: now if the back end is free and
 * nothing is queued ahead (a report must not be polled past its own
 * report_get), else when the worker next runs dry. */
#if defined(__XSDK__)
volatile unsigned g_pipe_poll_dbg[2];   /* polls run now / handed to the worker */
#endif
static void p_report_poll(void)
{
    int now = 0;
    pthread_mutex_lock(&s_mu);
    if (s_head == s_tail && !s_busy && pthread_mutex_trylock(&s_be) == 0)
        now = 1;
    else {
#if defined(__XSDK__)
        g_pipe_poll_dbg[1]++;
#endif
        s_poll_wanted = 1;
        pthread_cond_signal(&s_have);
    }
    pthread_mutex_unlock(&s_mu);
    if (now) {
#if defined(__XSDK__)
        g_pipe_poll_dbg[0]++;
#endif
        s_real->report_poll();
        pthread_mutex_unlock(&s_be);
    }
}

/* ── Drained calls ────────────────────────────────────────── */

static void p_flip(void)
{
    nv2a_backend_pipe_drain();
    pthread_mutex_lock(&s_be);
    s_real->flip();
    pthread_mutex_unlock(&s_be);
}

static void p_guest_write(uint32_t va, uint32_t bytes)
{
    nv2a_backend_pipe_drain();
    pthread_mutex_lock(&s_be);
    s_real->guest_write(va, bytes);
    pthread_mutex_unlock(&s_be);
}

static int p_blit(uint32_t src_va, uint32_t src_pitch, uint32_t sx, uint32_t sy,
                  uint32_t dst_va, uint32_t dst_pitch, uint32_t dx, uint32_t dy,
                  uint32_t w, uint32_t h, uint32_t bpp)
{
    int r;
    nv2a_backend_pipe_drain();
    pthread_mutex_lock(&s_be);
    r = s_real->blit(src_va, src_pitch, sx, sy, dst_va, dst_pitch, dx, dy, w, h, bpp);
    pthread_mutex_unlock(&s_be);
    return r;
}

static void p_present_sync(void)
{
    nv2a_backend_pipe_drain();
    pthread_mutex_lock(&s_be);
    s_real_present_sync();
    pthread_mutex_unlock(&s_be);
}

int nv2a_backend_pipe_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("RECOMP_GPU_PIPELINE");
#if defined(__ORBIS__) || defined(__XSDK__)
        on = !(e && e[0] == '0');
#else
        on = e && e[0] && e[0] != '0';
#endif
    }
    return on;
}

/* Wrap a back end, or return it unchanged when the pipeline is off or it has
 * nothing to queue. *present_sync is replaced along with it. */
const Nv2aBackend *nv2a_backend_pipe_wrap(const Nv2aBackend *real, void (**present_sync)(void))
{
    pthread_t th;
    if (!real || !real->draw || !nv2a_backend_pipe_enabled())
        return real;
    if (s_started)
        return &s_pipe;
    s_ring = (unsigned char *)malloc((size_t)PIPE_RING_BYTES);
    if (!s_ring) {
        fprintf(stderr, "[GPU] pipeline: no %u MB ring, back end runs inline\n",
                (unsigned)(PIPE_RING_BYTES >> 20));
        return real;
    }
    s_real = real;
    s_pipe = *real;
    s_pipe.clear = real->clear ? p_clear : NULL;
    s_pipe.draw = p_draw;
    s_pipe.flip = real->flip ? p_flip : NULL;
    s_pipe.guest_write = real->guest_write ? p_guest_write : NULL;
    s_pipe.blit = real->blit ? p_blit : NULL;
    s_pipe.report_clear = real->report_clear ? p_report_clear : NULL;
    s_pipe.report_get = real->report_get ? p_report_get : NULL;
    s_pipe.report_poll = real->report_poll ? p_report_poll : NULL;
    if (*present_sync) {
        s_real_present_sync = *present_sync;
        *present_sync = p_present_sync;
    }
    {
        /* The back end compiles shaders on this thread (Mesa's compiler on
         * the PS4), which a default stack does not hold: 64 KB there. */
        pthread_attr_t attr;
        int rc;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 8u << 20);
        rc = pthread_create(&th, &attr, worker, NULL);
        pthread_attr_destroy(&attr);
        if (rc != 0) {
            fprintf(stderr, "[GPU] pipeline: no worker thread, back end runs inline\n");
            return real;
        }
    }
    pthread_detach(th);
    s_started = 1;
    fprintf(stderr, "[GPU] pipeline on: the back end runs on its own thread (RECOMP_GPU_PIPELINE=0 for inline)\n");
    return &s_pipe;
}
