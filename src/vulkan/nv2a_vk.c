/**
 * NV2A render back end on Vulkan 1.0 (nv2a_backend.h).
 *
 * The pushbuffer executor still walks the title's commands, runs its vertex
 * programs and assembles triangles; what it hands over here is drawn on the
 * GPU: the rasterising, depth, stencil, blending, texture sampling and the
 * register combiners (as generated shaders, nv2a_vk_shader.c), which are what
 * kept the CPU rasteriser at a few frames a second.
 *
 * Guest memory stays the truth between frames. Each colour surface the title
 * draws into is a Vulkan image, uploaded from guest memory the first time it
 * is used, and every surface drawn into is read back at the present
 * (present_sync), so the window, the frame dumps and a title that reads its
 * own frame all see what they did before. A texture whose memory a surface
 * drawn this frame overlaps (render to texture) reads the surface back first.
 *
 * Vulkan 1.0 core and nothing else -- render passes, not dynamic rendering;
 * no extended dynamic state -- because vulkan4xenon, the Xbox 360's Vulkan,
 * is a 1.0 subset, and this back end is meant to run there too.
 *
 * ponytail list (each is the CPU rasteriser's behaviour as well, unless said):
 *  - no culling (the CPU path draws both faces too);
 *  - level 0 only, no cube maps, no palettised textures;
 *  - a partial colour-channel clear clears every channel (CPU: masks it);
 *  - guest-memory writes to a surface after it is first uploaded, other than
 *    through this back end, are not seen.
 */
#include "nv2a_vk.h"
#include "nv2a_vk_internal.h"
#if defined(__XSDK__)
#include "nv2a_vk_ffp_spv.h"
#endif

#include "nv2a_backend.h"

#include <vulkan/vulkan.h>

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include "../platform/win_shim/win_posix.h"   /* clock_gettime */
#endif

#include "../d3d/d3d8_swizzle.h"

#include "../kernel/xbox_va.h"
#if defined(__XSDK__) && defined(__ALTIVEC__)
#include <altivec.h>
#undef vector
#undef pixel
#undef bool
#endif

#define VK_OK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "[nv2a-vk] %s failed: %d (%s:%d)\n", #x, (int)r_, \
            __FILE__, __LINE__); return 0; } } while (0)

#define MAX_SURFS     64
#define MAX_ZSURFS    32
#define MAX_FBS       32
#define MAX_TEXS      1024
#define MAX_SAMPLERS  64
#define MAX_SHADERS   512
#define MAX_PIPES     2048
#define MAX_SETS      16384
#define MAX_CMDS      64
#if defined(__XSDK__)
/* Xbox 360: each kick() ends the render pass, resolving 10 MB eDRAM color+depth
 * to RAM and reloading it on the next draw. Keep a whole frame in one pass. */
#define SEGMENT_DRAWS 4096
#else
#define SEGMENT_DRAWS 128
#endif

#if defined(__XSDK__)
/* Xbox 360: vulkan4xenon's physical GPU memory shares the console's 512 MB
 * with the title, guest RAM and the JIT pool. Keep staging rings modest while
 * giving V.ubuf enough headroom for dense scenes without mid-frame syncs. */
#define VBUF_BYTES      (8u << 20)
#define VBCACHE_BYTES   (10u << 20)
#define UBUF_BYTES      (8u << 20)
#define STAGE_BYTES     (4u << 20)
#define UP_STAGE_BYTES  (4u << 20)
#else
#define VBUF_BYTES    (96u << 20)
#define UBUF_BYTES    (16u << 20)
#define STAGE_BYTES   (64u << 20)
#endif

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    uint8_t *map;
    VkDeviceSize size, used;
} Ring;

typedef struct {
    uint32_t va, w, h, pitch, bpp, fmtcode;
    VkFormat fmt;
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    int dirty;
    /* Lazy write-back (RECOMP_VK_LAZY_READBACK): drawn since guest memory was
     * last written back, which a frame's end left for later -- for when
     * memory is wanted (sync_mem). `mhash` is still guest memory's. */
    int stale;
    /* Sampled as a texture (render to texture, or the dashboard reading its
     * own frame back): a GPU copy of the surface, remade when drawn since.
     * `ver` counts draws and clears into the surface. */
    uint32_t ver, copy_ver, copy_w, copy_h;
    uint64_t wrote;             /* V.zclock when last drawn, cleared or copied into */
    VkImage copy_img;
    VkDeviceMemory copy_mem;
    VkImageView copy_view, copy_view_x;   /* x: alpha reads 1 (X8R8G8B8) */
    int swz;                    /* swizzled in guest memory (power-of-two size) */
    /* Guest memory as of the last upload or write-back, and the sync epoch
     * it was last compared in: memory the CPU rewrote since (a texture
     * loaded where a render target once was) makes the image stale. */
    uint64_t mhash;
    uint32_t mepoch;
    uint32_t mframe;     /* PS4: frame of the last refresh check, +1 */
    /* At a render scale above 1 (RECOMP_VK_SCALE): `img` is w*scale by
     * h*scale, and `down` a chain halving it, mip level i at
     * w*scale >> (i+1); its last level is w by h, the size guest memory
     * holds. Write-backs box-filter down it, uploads widen up from it. */
    VkImage down;
    VkDeviceMemory down_mem;
#if defined(__ORBIS__)
    VkImageView down_view;
    VkFramebuffer down_fb, up_fb;
#endif
    /* This surface's scale: V.scale for one at least the display's size,
     * 1 for a title's small off-screen targets (64x64 ripple simulations,
     * 128x128 maps). Those are where the console's exact pixel rules
     * matter -- one title's ripples ping-pong through texture reads, and at
     * 2x a quad edge through a pixel centre half-covered their edge texels
     * and the water grid came back -- and smoothing them shows nothing. */
    uint32_t sc, sc_log;
} Surf;

static uint64_t hash_bytes(const uint8_t *p, size_t n);

/* RECOMP_VK_STATS: where the back end's time goes, printed with its line */
enum { VT_SUBMIT, VT_WAIT, VT_READBACK, VT_TEXHASH, VT_DECODE, VT_REFRESH, VT_DISPLAY, VT_FLUSHSYNC, VT_N };
static double s_vt[VT_N];
#if defined(__ORBIS__) || defined(__XSDK__)
uint64_t xbox_HostNowNs(void);
#endif
static double vt_now(void)
{
#if defined(__ORBIS__) || defined(__XSDK__)
    return (double)xbox_HostNowNs() * 1e-9;   /* hardware timebase/TSC: no syscall */
#endif
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
/* The state is the walker's (the wall split in the sampling profile): the
 * pipe's worker thread leaves it alone, or its time reads as the walker's. */
#if defined(__ORBIS__) || defined(__XSDK__)
extern __thread int t_nv2a_pipe_worker;
#define VT0K(k) double vt0_ = vt_now(); int vst_ = g_nv2a_gpu_state; \
    if (!t_nv2a_pipe_worker) g_nv2a_gpu_state = 10 + (k)
#define VT_ADD(k) (s_vt[k] += vt_now() - vt0_, \
    (void)(t_nv2a_pipe_worker ? 0 : (g_nv2a_gpu_state = vst_)))
#else
#define VT0K(k) double vt0_ = vt_now(); int vst_ = g_nv2a_gpu_state; g_nv2a_gpu_state = 10 + (k)
#define VT_ADD(k) (s_vt[k] += vt_now() - vt0_, g_nv2a_gpu_state = vst_)
#endif
static int ensure_down(Surf *s);
static void surf_reduce(Surf *s);

typedef struct {
    uint32_t va, w, h;
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    /* A depth-format texture on this buffer (a shadow map) samples a copy,
     * depth aspect only, made again when `ver` (draws that write depth, and
     * depth clears) has moved since. */
    uint32_t ver, copy_ver, copy_w, copy_h;
    uint64_t wrote;             /* V.zclock when depth was last written */
    VkImage copy_img;
    VkDeviceMemory copy_mem;
    VkImageView copy_view;
    VkImageView copy_sview;     /* the copy's stencil aspect, for the packed view */
    /* A colour-format texture on this buffer reads the depth buffer's raw
     * bytes (one title's depth glow: LIN_R8G8B8A8 over Z24S8). The packed image
     * holds what guest memory would: (depth24 << 8 | stencil) per texel at
     * guest size, decoded as that colour format. */
    VkImage pk_img;
    VkDeviceMemory pk_mem;
    VkImageView pk_view;
    VkDescriptorSet pk_set;
    uint32_t pk_ver, pk_fmt, pk_w, pk_h;
    uint64_t used;              /* V.zclock when last bound: recycling picks the oldest */
    uint32_t sc;                /* the scale of the colour surface it was made for */
} ZSurf;

typedef struct {
    int surf, zsurf;            /* zsurf -1: none */
    VkFramebuffer fb;
    VkRenderPass rp;
} Fb;

typedef struct {
    uint32_t offset, w, h, pitch, color;
    uint64_t hash;
    uint32_t palette;
    uint32_t cube;              /* six layers, a cube view */
    uint32_t epoch;             /* the sync epoch the hash was checked in */
    uint32_t release;           /* and g_nv2a_release_gen then */
    uint32_t last_used;
#if defined(__XSDK__)
    uint32_t non_surf_gen;      /* matches V.surf_list_gen when known not to alias any surface */
    uint16_t slab_idx;          /* 1-based texture slab index; 0 = dedicated VkDeviceMemory */
    uint16_t slab_pg;           /* first 4 KB page in slab */
    uint16_t slab_np;           /* number of 4 KB pages in slab */
#endif
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
} Tex;

typedef struct {
    uint32_t key;
    VkSampler s;
} Samp;

typedef struct {
    Nv2aVkShaderKey key;
    VkShaderModule mod;
} Shader;

typedef struct {
    uint32_t shader, rp;
    uint32_t blend_enable, blend_src, blend_dst, blend_eq;
    uint32_t color_mask;
    uint32_t depth_test, depth_func, depth_write;
    uint32_t stencil_enable, stencil_func, s_fail, s_zfail, s_zpass;
    uint32_t cull, front_cw;          /* VkCullModeFlags; SET_FRONT_FACE is CW */
    uint32_t dbg;                     /* s_vk_dbg bits (a live test switch) */
    uint32_t vsh;                     /* runs the vertex program (Nv2aVshBatch) */
#if defined(__XSDK__) || defined(NV2A_VPROG_PC_TEST)
    uint32_t vprog;                   /* its own shader: s_vprog index + 1 */
#endif
    uint32_t vlayout;                 /* PS4 GPU fetch: s_vlayouts index + 1, 0 none */
} PipeKey;

typedef struct {
    PipeKey key;
    VkPipeline p;
} Pipe;

/* The vertex the shaders read: 8 vec4 attributes. */
typedef struct {
    float pos[4], d0[4], d1[4], t[4][4], fog[4];
} GpuVert;

#define QUERY_POOL_SIZE 4096
#define MAX_REPORTS 512

static struct {
    int ready, failed;
    VkInstance inst;
    VkPhysicalDevice phys;
    VkPhysicalDeviceMemoryProperties memprops;
    VkPhysicalDeviceProperties props;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkCommandPool pool;
    /* A frame is several submits: every SEGMENT_DRAWS draws the work so far
     * goes to the GPU, so it draws while the executor goes on; the sync at
     * the present waits for the last one. */
    VkCommandBuffer cmds[MAX_CMDS];
    uint32_t cur, seg_draws;
    VkCommandBuffer cmd;
    VkFence fence;
    int recording;
    uint32_t epoch;

    Ring vbuf, ubuf, stage;
#if defined(__XSDK__)
    Ring up_stage;              /* MEMORY_TYPE_GPU (WC) for Xenos drawn_upload */
    Ring vbcache;               /* persistent GPU-memory static VB/IB cache */
    uint32_t vbc_gen;
    int vbc_reset_pending;
#endif
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkDescriptorPool dpool;
    uint32_t sets_used;
    VkShaderModule vs;
    VkShaderModule vs_prog;     /* the vertex program interpreter */
    VkShaderModule vs_ffp;      /* fixed function (Nv2aVshBatch.ffp_f) */
#if defined(__XSDK__)
    VkShaderModule vs_ffp_unlit, vs_ffp_lit; /* fast40 specialized FFP shaders */
#endif
    /* The last binding-9 block uploaded, and where, this epoch: titles draw
     * many batches with the same program and constants. */
    Nv2aVkVshUniforms vsh_last;
    VkDeviceSize vsh_last_off;
    uint32_t vsh_last_epoch;
    uint32_t vsh_last_prog_rev, vsh_last_const_rev;
    float vsh_last_p0[4], vsh_last_p1[4];
    int vsh_last_valid;
    size_t vsh_last_size;           /* bytes of vsh_last in use: program or FFP block */
#if defined(__XSDK__)
    Nv2aVkUniforms un_last;
    VkDeviceSize un_last_off;
    uint32_t un_last_epoch;
    int un_last_valid;
    uint32_t ffp_k_last[7][4];
    float ffp_k_f[10][4];
    int ffp_k_f_valid;
    uint32_t surf_list_gen;
#endif
    VkFormat zfmt;

    /* Render passes: [colour format index][has depth]. */
    VkRenderPass rps[3][2];
    VkFormat rp_fmt[3];

    Surf surfs[MAX_SURFS];  int nsurfs;
    ZSurf zsurfs[MAX_ZSURFS]; int nzsurfs;
    uint64_t zclock;
    Fb fbs[MAX_FBS]; int nfbs;
    Tex texs[MAX_TEXS]; int ntexs;
    int16_t tex_ht[4096];       /* open-addressed hash table: idx + 1, 0 empty */
    Samp samps[MAX_SAMPLERS]; int nsamps;
    Shader shaders[MAX_SHADERS]; int nshaders;
    int16_t shader_ht[1024];    /* open-addressed hash table: idx + 1, 0 empty */
    Pipe pipes[MAX_PIPES]; int npipes;
    int16_t pipe_ht[8192];      /* open-addressed hash table: idx + 1, 0 empty */

    VkImage white_img;
    VkDeviceMemory white_mem;
    VkImageView white_view;
    /* The same for a cube stage with no cube bound. */
    VkImage white_cube_img;
    VkDeviceMemory white_cube_mem;
    VkImageView white_cube;

    int active_fb;              /* render pass in progress on fbs[i], or -1 */
    uint32_t *decode;           /* texture decode scratch */
    size_t decode_cap;

    uint64_t draws, tris, syncs, tex_uploads, readback_bytes, surf_copies;
    uint32_t scale, scale_log;  /* internal resolution: 1, 2 or 4 times the guest's */

    /* Visibility reports (CLEAR_REPORT_VALUE .. GET_REPORT). Every draw
     * with zpass counting on gets an occlusion query of its own; a report
     * is the sum over its group, in guest pixels (q_div undoes the render
     * scale). The pool is reset in the first command buffer after each
     * sync, when every query in it has been read. */
    VkQueryPool qpool;
    uint32_t q_next, q_reset, q_group, q_carry;
    uint8_t q_div[QUERY_POOL_SIZE];
    struct { uint32_t va, first, count, carry; uint64_t stamp; } rep[MAX_REPORTS];
    int nrep;
    int precise_occlusion;

    /* The depth-as-colour pack pass (zsurf_as_color). */
    VkDescriptorSetLayout pk_dsl;
    VkPipelineLayout pk_layout;
    VkPipeline pk_pipe;
    VkDescriptorPool pk_pool;
    VkSampler pk_samp;
    int pk_state;               /* 0 untried, 1 ready, -1 unavailable */
    float aniso;            /* sampler anisotropy, 0 = off */
} V;

static uint8_t *guest(uint32_t va)
{
    return XBOX_VA8(va);
}

/* ---- memory ------------------------------------------------------------ */

static int mem_type(uint32_t bits, VkMemoryPropertyFlags want)
{
    uint32_t i;
    for (i = 0; i < V.memprops.memoryTypeCount; i++)
        if ((bits & (1u << i))
            && (V.memprops.memoryTypes[i].propertyFlags & want) == want)
            return (int)i;
    return -1;
}

static int alloc_bind_image(VkImage img, VkDeviceMemory *mem)
{
    VkMemoryRequirements req;
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    int t;

    vkGetImageMemoryRequirements(V.dev, img, &req);
    t = mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (t < 0)
        t = mem_type(req.memoryTypeBits, 0);
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = (uint32_t)t;
    VK_OK(vkAllocateMemory(V.dev, &ai, NULL, mem));
    VK_OK(vkBindImageMemory(V.dev, img, *mem, 0));
    return 1;
}

#if defined(__XSDK__)
/* Xbox 360: xsdk_gpu_alloc rounds every vkAllocateMemory up to 64 KB
 * (MEM_LARGE_PAGES), so 400+ small textures (4-32 KB each) burn 25-40 MB of
 * physical RAM. Xenos textures only need 4 KB alignment, and vulkan4xenon's
 * vkBindImageMemory honors memoryOffset. Suballocate <=512 KB textures from
 * 1 MB (256 x 4 KB page) GPU slabs with a simple bitmask free-list. */
#define TEX_SLAB_PAGES  256u
#define TEX_SLAB_BYTES  (TEX_SLAB_PAGES << 12)
#define TEX_SLAB_MAX    64u
typedef struct {
    VkDeviceMemory mem;
    uint32_t used[TEX_SLAB_PAGES / 32u];
    uint16_t free_pages;
} TexSlab;
static TexSlab s_tex_slabs[TEX_SLAB_MAX];
static uint32_t s_ntex_slabs;

static void tex_slab_free(Tex *x)
{
    if (x->slab_idx) {
        TexSlab *s = &s_tex_slabs[x->slab_idx - 1u];
        uint32_t p, end = (uint32_t)x->slab_pg + x->slab_np;
        for (p = x->slab_pg; p < end; p++)
            s->used[p >> 5] &= ~(1u << (p & 31u));
        s->free_pages = (uint16_t)(s->free_pages + x->slab_np);
        x->slab_idx = x->slab_pg = x->slab_np = 0;
    } else if (x->mem) {
        vkFreeMemory(V.dev, x->mem, NULL);
        x->mem = VK_NULL_HANDLE;
    }
}

static int tex_alloc_bind_image(Tex *x, uint32_t w, uint32_t h, uint32_t layers,
                                VkImageCreateFlags flags)
{
    VkImageCreateInfo ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    VkMemoryRequirements req;
    uint32_t np, si, p, run, start;

    ci.flags = flags;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_B8G8R8A8_UNORM;
    ci.extent.width = w;
    ci.extent.height = h;
    ci.extent.depth = 1;
    ci.mipLevels = 1;
    ci.arrayLayers = layers;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_OK(vkCreateImage(V.dev, &ci, NULL, &x->img));

    vkGetImageMemoryRequirements(V.dev, x->img, &req);
    static int slabs = -1;
    if (slabs < 0)
        slabs = !(getenv("RECOMP_VK_TEX_SLAB") && atoi(getenv("RECOMP_VK_TEX_SLAB")) == 0);
    if (slabs && req.alignment <= 4096u && req.size <= (TEX_SLAB_BYTES / 2u)) {
        np = (uint32_t)((req.size + 4095u) >> 12);
        if (!np) np = 1;
        for (si = 0; si < s_ntex_slabs; si++) {
            TexSlab *s = &s_tex_slabs[si];
            if (s->free_pages < np)
                continue;
            run = 0;
            start = 0;
            for (p = 0; p < TEX_SLAB_PAGES; p++) {
                if (!(s->used[p >> 5] & (1u << (p & 31u)))) {
                    if (!run) start = p;
                    if (++run == np) {
                        for (p = start; p < start + np; p++)
                            s->used[p >> 5] |= 1u << (p & 31u);
                        s->free_pages = (uint16_t)(s->free_pages - np);
                        if (vkBindImageMemory(V.dev, x->img, s->mem,
                                              (VkDeviceSize)start << 12) == VK_SUCCESS) {
                            x->slab_idx = (uint16_t)(si + 1u);
                            x->slab_pg = (uint16_t)start;
                            x->slab_np = (uint16_t)np;
                            x->mem = VK_NULL_HANDLE;
                            return 1;
                        }
                        for (p = start; p < start + np; p++)
                            s->used[p >> 5] &= ~(1u << (p & 31u));
                        s->free_pages = (uint16_t)(s->free_pages + np);
                        vkDestroyImage(V.dev, x->img, NULL);
                        x->img = VK_NULL_HANDLE;
                        return 0;
                    }
                } else {
                    run = 0;
                }
            }
        }
        if (s_ntex_slabs < TEX_SLAB_MAX) {
            int t = mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
            TexSlab *s = &s_tex_slabs[s_ntex_slabs];
            if (t < 0) t = mem_type(req.memoryTypeBits, 0);
            ai.allocationSize = TEX_SLAB_BYTES;
            ai.memoryTypeIndex = (uint32_t)t;
            if (vkAllocateMemory(V.dev, &ai, NULL, &s->mem) == VK_SUCCESS) {
                memset(s->used, 0, sizeof s->used);
                for (p = 0; p < np; p++)
                    s->used[p >> 5] |= 1u << (p & 31u);
                s->free_pages = (uint16_t)(TEX_SLAB_PAGES - np);
                si = s_ntex_slabs++;
                if (vkBindImageMemory(V.dev, x->img, s->mem, 0) == VK_SUCCESS) {
                    x->slab_idx = (uint16_t)(si + 1u);
                    x->slab_pg = 0;
                    x->slab_np = (uint16_t)np;
                    x->mem = VK_NULL_HANDLE;
                    return 1;
                }
                for (p = 0; p < np; p++)
                    s->used[p >> 5] &= ~(1u << (p & 31u));
                s->free_pages = TEX_SLAB_PAGES;
                vkDestroyImage(V.dev, x->img, NULL);
                x->img = VK_NULL_HANDLE;
                return 0;
            }
        }
    }
    if (!alloc_bind_image(x->img, &x->mem)) {
        vkDestroyImage(V.dev, x->img, NULL);
        x->img = VK_NULL_HANDLE;
        return 0;
    }
    return 1;
}
#endif

#if defined(__ORBIS__)
/* ---- GPU vertex fetch (PS4, RECOMP_VK_GPU_FETCH=1) ----------------------
 * The vertex shaders read the title's vertex arrays where they are: guest
 * RAM's contiguous window, imported as one buffer (the PS4 GPU uses the
 * process's virtual addresses; guest RAM is mapped GPU-visible with
 * RECOMP_PS4_GPU_RAM=1), each NV2A array a binding with its stride and a
 * Vulkan vertex format. Inputs a batch does not fetch come from one
 * per-instance block of 16 vec4s. Nothing is gathered on the CPU. */
#define GF_WINDOW   0x80000000u
#define GF_BYTES    0x04000000u                 /* 64 MB */
typedef struct {
    uint32_t fmt[16];                           /* VkFormat; 0: from the block */
    uint32_t stride[16];
    uint8_t  aoff[16];                          /* sub-4-byte offset (0..3) */
} VLayout;
static VLayout s_vlayouts[256];
static uint32_t s_nvlayouts;
static VkBuffer s_gram_buf;
static VkDeviceMemory s_gram_mem;
static int s_gfetch = -1;
static const uint8_t *s_gram_base;            /* the CPU view of s_gram_buf */
static uint32_t s_gf_hit, s_gf_miss[5], s_gf_mtype, s_gf_msize;

static int gfetch_init(void)
{
    const char *e = getenv("RECOMP_VK_GPU_FETCH"), *r = getenv("RECOMP_PS4_GPU_RAM");
    VkImportMemoryHostPointerInfoEXT imp = { VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT };
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    VkMemoryRequirements req;
    int t;
    s_gfetch = 0;
    if (!(e && e[0] == '1') || !(r && r[0] == '1'))
        return 0;
    bi.size = GF_BYTES;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(V.dev, &bi, NULL, &s_gram_buf) != VK_SUCCESS)
        return 0;
    vkGetBufferMemoryRequirements(V.dev, s_gram_buf, &req);
    t = mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    {
        extern void *xbox_ps4_gpu_ram_alias(void);
        void *ga = xbox_ps4_gpu_ram_alias();
        imp.pHostPointer = ga ? ga : guest(GF_WINDOW);
        s_gram_base = (const uint8_t *)imp.pHostPointer;
    }
    ai.pNext = &imp;
    ai.allocationSize = GF_BYTES;
    ai.memoryTypeIndex = t < 0 ? 0 : (uint32_t)t;
    if (vkAllocateMemory(V.dev, &ai, NULL, &s_gram_mem) != VK_SUCCESS
        || vkBindBufferMemory(V.dev, s_gram_buf, s_gram_mem, 0) != VK_SUCCESS) {
        fprintf(stderr, "[nv2a-vk] GPU vertex fetch: guest RAM import failed\n");
        return 0;
    }
    s_gfetch = 1;
    fprintf(stderr, "[nv2a-vk] GPU vertex fetch on: guest RAM %p (64 MB) as a vertex buffer\n",
            (void *)imp.pHostPointer);
    return 1;
}

static uint32_t gfetch_format(uint32_t type, uint32_t size)
{
    static const uint32_t f32[5] = { 0, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
                                     VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT };
    static const uint32_t u8n[5] = { 0, VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM,
                                     VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8A8_UNORM };
    static const uint32_t s16n[5] = { 0, VK_FORMAT_R16_SNORM, VK_FORMAT_R16G16_SNORM,
                                      VK_FORMAT_R16G16B16_SNORM, VK_FORMAT_R16G16B16A16_SNORM };
    static const uint32_t s16[5] = { 0, VK_FORMAT_R16_SSCALED, VK_FORMAT_R16G16_SSCALED,
                                     VK_FORMAT_R16G16B16_SSCALED, VK_FORMAT_R16G16B16A16_SSCALED };
    if (size < 1 || size > 4)
        return 0;
    switch (type) {
    case 0: return size == 4 ? VK_FORMAT_B8G8R8A8_UNORM : 0;   /* D3DCOLOR */
    case 2: return f32[size];
    case 4: return u8n[size];
    case 1: return s16n[size];
    case 5: return s16[size];
    case 6: return size == 1 ? VK_FORMAT_R32_SFLOAT : 0;      /* 11:11:10: unpacked in VS */
    default: return 0;
    }
}

/* This batch's vertex layout, binding offsets and constant block, or 0 when
 * the CPU gather must take it (inline data, a format the fetch lacks, an
 * array outside guest RAM's window, no room for another layout). */
static int gfetch_build(const Nv2aGatherRec *g, uint32_t *vlayout, uint32_t *narrays,
                        uint32_t *cmp_mask, VkDeviceSize offs[16], uint32_t strides[16],
                        float konst[16][4])
{
    VLayout L;
    uint32_t loc, i, na = 0, cm = 0;
    if (s_gfetch < 0)
        gfetch_init();
    if (!s_gfetch)
        return 0;
    if (g->inline_active) {
        s_gf_miss[0]++;
        return 0;
    }
    memset(&L, 0, sizeof L);
    for (loc = 0; loc < 16; loc++) {
        int src = (int)loc, used = 1;
        const Nv2aAttr *a;
        konst[loc][0] = konst[loc][1] = konst[loc][2] = 0.0f;
        konst[loc][3] = 1.0f;
        if (g->ffp) {
            if (loc == 3) src = g->color_slot;
            else if (loc == 9) src = g->tc0_slot;
            used = loc == 0 || loc == 3 || (loc >= 9 && loc <= 12)
                || (loc == 1 && (g->ffp_need & 2)) || (loc == 2 && (g->ffp_need & 4))
                || (loc == 4 && (g->ffp_need & 16)) || (loc == 5 && (g->ffp_need & 32));
        }
        if (src < 0 || src >= 16)
            return 0;
        a = &g->attr[src];
        if (!used)
            continue;
        if (a->size && a->stride && a->offset) {
            uint32_t f = gfetch_format(a->type, a->size), off;
            if (!f) {
                s_gf_miss[1]++;
                s_gf_mtype = a->type;
                s_gf_msize = a->size;
                return 0;
            }
            if (a->offset < GF_BYTES)
                off = a->offset;
            else if (a->offset >= GF_WINDOW && a->offset < GF_WINDOW + GF_BYTES)
                off = a->offset - GF_WINDOW;
            else {
                s_gf_miss[3]++;
                return 0;
            }
            L.fmt[loc] = f;
            L.stride[loc] = a->stride;
            L.aoff[loc] = (uint8_t)(off & 3u);
            if (a->type == 6)
                cm |= 1u << loc;
            strides[na] = a->stride;
            offs[na++] = off & ~3u;
        } else if (!a->size && (!g->ffp || loc == 2)) {
            memcpy(konst[loc], g->imm[src], sizeof konst[loc]);   /* the current value */
        }
    }
    {
        static uint32_t s_last_vl;
        if (s_last_vl < s_nvlayouts && !memcmp(&s_vlayouts[s_last_vl], &L, sizeof L)) {
            i = s_last_vl;
        } else {
            for (i = 0; i < s_nvlayouts; i++)
                if (!memcmp(&s_vlayouts[i], &L, sizeof L))
                    break;
            if (i == s_nvlayouts) {
                if (s_nvlayouts == 256) {
                    s_gf_miss[4]++;
                    return 0;
                }
                s_vlayouts[s_nvlayouts++] = L;
            }
            s_last_vl = i;
        }
    }
    *vlayout = i + 1;
    *narrays = na;
    *cmp_mask = cm;
    s_gf_hit++;
    return 1;
}
#endif

static int ring_init(Ring *r, VkDeviceSize size, VkBufferUsageFlags usage)
{
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    VkMemoryRequirements req;
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    int t;

    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_OK(vkCreateBuffer(V.dev, &bi, NULL, &r->buf));
    vkGetBufferMemoryRequirements(V.dev, r->buf, &req);
    /* Readbacks want cached memory; everything else is written once. */
    t = mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                 | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                 | ((usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT)
                    ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0));
    if (t < 0)
        t = mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                     | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (t < 0)
        return 0;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = (uint32_t)t;
    VK_OK(vkAllocateMemory(V.dev, &ai, NULL, &r->mem));
    VK_OK(vkBindBufferMemory(V.dev, r->buf, r->mem, 0));
    VK_OK(vkMapMemory(V.dev, r->mem, 0, size, 0, (void **)&r->map));
    r->size = size;
    r->used = 0;
    return 1;
}

/* Space in a ring, or NULL when it is full until the next sync. */
static uint8_t *ring_take(Ring *r, VkDeviceSize bytes, VkDeviceSize align,
                          VkDeviceSize *off)
{
    VkDeviceSize o = (r->used + align - 1) / align * align;
    if (o + bytes > r->size)
        return NULL;
    r->used = o + bytes;
    *off = o;
    return r->map + o;
}

/* ---- commands and the sync -------------------------------------------- */

#if defined(__ORBIS__) || defined(__XSDK__)
/* Bumped wherever bound state may be lost: a new command buffer, a new
 * render pass, an attachment clear (the PS4 driver's clears draw, and leave
 * the next pipeline bind to restore its state). */
static uint32_t s_bind_gen = 1;
#define BIND_GEN_BUMP() (s_bind_gen++)
#else
#define BIND_GEN_BUMP() ((void)0)
#endif
static int begin_cmd(void)
{
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    if (V.recording)
        return 1;
    if (V.cur >= MAX_CMDS)
        return 0;
    V.cmd = V.cmds[V.cur];
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_OK(vkBeginCommandBuffer(V.cmd, &bi));
    BIND_GEN_BUMP();
    V.recording = 1;
    if (V.q_reset && V.qpool) {
        vkCmdResetQueryPool(V.cmd, V.qpool, 0, QUERY_POOL_SIZE);
        V.q_reset = 0;
    }
    return 1;
}

/* Packed 16-bit surface formats (R5G6B5/A1R5G5B5 _PACK16) are host-order
 * words to Vulkan; guest memory holds them little-endian. B8G8R8A8 is
 * bytes and needs nothing. Empty on a little-endian host. */
static void stage_swap16(void *p, size_t bytes, uint32_t bpp)
{
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    uint16_t *w = (uint16_t *)p;
    size_t i;
    if (bpp != 2)
        return;
    for (i = 0; i < bytes / 2; i++)
        w[i] = __builtin_bswap16(w[i]);
#else
    (void)p; (void)bytes; (void)bpp;
#endif
}

/* ---- visibility reports -------------------------------------------------- */

#if defined(__XSDK__)
/* Report diagnostics, printed by nv2a_pb_exec_report_tick: gets, writes,
 * polls, pending, cmd index, recording, oldest pending first/count, q_next */
volatile unsigned g_rep_dbg[9];
#endif
static void report_write(uint32_t va, uint64_t stamp, uint32_t count)
{
    uint8_t *p = guest(va);
#if defined(__XSDK__)
    g_rep_dbg[1]++;
#endif

    xbox_st_le32(p, (uint32_t)stamp);
    xbox_st_le32(p + 4, (uint32_t)(stamp >> 32));
    xbox_st_le32(p + 8, count);
    xbox_st_le32(p + 12, 0);                /* done */
}

/* Sum of queries [first, first+count) in guest pixels; 0 if any is not yet
 * available (and `wait` is 0). */
static int query_sum(uint32_t first, uint32_t count, int wait, uint32_t *sum)
{
    uint64_t r[2 * 64];
    uint32_t done = 0, total = 0;

    while (done < count) {
        uint32_t n = count - done > 64 ? 64 : count - done, k;
        VkResult vr = vkGetQueryPoolResults(V.dev, V.qpool, first + done, n,
                                            sizeof r, r, 16,
                                            VK_QUERY_RESULT_64_BIT
                                            | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT
                                            | (wait ? VK_QUERY_RESULT_WAIT_BIT : 0));
        if (vr != VK_SUCCESS && vr != VK_NOT_READY)
            return 0;
        for (k = 0; k < n; k++) {
            if (!r[2 * k + 1])
                return 0;
            total += (uint32_t)(r[2 * k] / V.q_div[first + done + k]);
        }
        done += n;
    }
    *sum = total;
    return 1;
}

/* Write every report whose queries have finished. `all`: after a sync's
 * wait, when every recorded query has. */
static void report_resolve(int all)
{
    int i, j = 0;

    for (i = 0; i < V.nrep; i++) {
        uint32_t sum = 0;
        if (V.rep[i].count && !query_sum(V.rep[i].first, V.rep[i].count, all, &sum)) {
            if (!all) {
                V.rep[j++] = V.rep[i];
                continue;
            }
            sum = 0;
        }
        report_write(V.rep[i].va, V.rep[i].stamp, sum + V.rep[i].carry);
    }
    V.nrep = j;
}

static void vk_report_clear(void)
{
    V.q_group = V.q_next;
    V.q_carry = 0;
}

#if defined(__ORBIS__) || defined(__XSDK__)
extern volatile int g_nv2a_be_state;
#define BE_STATE(x) (g_nv2a_be_state = (x))
#else
#define BE_STATE(x) ((void)0)
#endif
static int kick(void);
static int sync(void);

static void vk_report_get(uint32_t va, uint64_t stamp)
{
    uint32_t count = V.q_next - V.q_group;
#if defined(__XSDK__)
    g_rep_dbg[0]++;
#endif

    if (!V.qpool || (!count && !V.nrep)) {
        report_write(va, stamp, V.q_carry);
    } else {
        if (V.nrep == MAX_REPORTS)
            sync();                          /* resolves them all */
        count = V.q_next - V.q_group;
        V.rep[V.nrep].va = va;
        V.rep[V.nrep].stamp = stamp;
        V.rep[V.nrep].first = V.q_group;
        V.rep[V.nrep].count = count;
        V.rep[V.nrep].carry = V.q_carry;
        V.nrep++;
#if defined(__XSDK__)
        /* kick() submits nothing once the frame's command buffers run out:
         * the queries would then wait for the next sync, while the title
         * spins on this very report and never reaches one. Sync instead. */
        if (V.recording && V.cur + 2 >= MAX_CMDS)
            sync();                          /* resolves them all */
        else
#endif
        kick();                              /* so the answer is on its way */
    }
    V.q_group = V.q_next;
    V.q_carry = 0;
}

static void vk_report_poll(void)
{
    if (V.nrep)
        report_resolve(0);
#if defined(__XSDK__)
    g_rep_dbg[2]++;
    g_rep_dbg[3] = (unsigned)V.nrep;
    g_rep_dbg[4] = (unsigned)V.cur;
    g_rep_dbg[5] = (unsigned)V.recording;
    g_rep_dbg[6] = V.nrep ? V.rep[0].first : 0;
    g_rep_dbg[7] = V.nrep ? V.rep[0].count : 0;
    g_rep_dbg[8] = V.q_next;
#endif
}

static void end_pass(void)
{
    if (V.active_fb >= 0) {
        vkCmdEndRenderPass(V.cmd);
        V.active_fb = -1;
    }
}

static void barrier(VkImage img, VkImageAspectFlags aspect,
                    VkImageLayout from, VkImageLayout to,
                    VkAccessFlags src_access, VkAccessFlags dst_access)
{
    VkImageMemoryBarrier b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };

    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange.aspectMask = aspect;
    b.subresourceRange.levelCount = 1;
    b.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
    vkCmdPipelineBarrier(V.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                         0, NULL, 0, NULL, 1, &b);
}

typedef struct { uint32_t surf; VkDeviceSize off; } Readback;

/* Send what is recorded to the GPU without waiting for it. */
static int kick(void)
{
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };

    if (!V.recording || V.cur + 2 >= MAX_CMDS)
        return 1;
    end_pass();
    VK_OK(vkEndCommandBuffer(V.cmd));
    si.commandBufferCount = 1;
    si.pCommandBuffers = &V.cmd;
    VK_OK(vkQueueSubmit(V.queue, 1, &si, VK_NULL_HANDLE));
    V.recording = 0;
    V.cur++;
    V.seg_draws = 0;
    return 1;
}

/* Submit everything recorded, wait, and write every surface drawn into back
 * to guest memory. Afterwards the rings and descriptor pool start over. */
/* Write-backs at a frame's end only when guest memory is wanted: the 360
 * reads a surface back at a CPU word at a time from GPU memory (some 75 ms a
 * 640x480 frame), and the display takes frames from the GPU there
 * (nv2a_vk_display_surface). A surface is still written back when a texture
 * reads its memory, the executor's CPU blit or a kick sync wants it, or it is
 * remade or recycled; a title's CPU reading its own frame otherwise sees the
 * last one written back. RECOMP_VK_LAZY_READBACK=0/1; on by default on the
 * 360 only. */
static int s_rb_force;
static int lazy_readback(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("RECOMP_VK_LAZY_READBACK");
#if defined(__XSDK__) || defined(__ORBIS__)
        on = !(e && e[0] == '0');
#else
        on = e && e[0] == '1';
#endif
    }
    return on && !s_rb_force;
}
/* A sync that leaves guest memory holding every surface drawn. */
static int sync_mem(void)
{
    int r;
    s_rb_force++;
    r = sync();
    s_rb_force--;
    return r;
}

static int sync(void)
{
    BE_STATE(5);
    Readback rb[MAX_SURFS];
    int nrb = 0, i;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };

    if (!V.recording && !V.cur) {
        for (i = 0; i < V.nsurfs && !lazy_readback(); i++)
            if (V.surfs[i].stale)
                break;
        if (lazy_readback() || i == V.nsurfs)
            return 1;
    }
    if (!V.recording && !begin_cmd())
        return 0;
    end_pass();
    /* Readbacks go at the end of the staging ring; uploads recorded earlier
     * in the same buffer stay valid until the wait below. */
    for (i = 0; i < V.nsurfs; i++) {
        Surf *s = &V.surfs[i];
        VkDeviceSize off;
        VkBufferImageCopy c;

        if (!s->dirty && !s->stale)
            continue;
        if (lazy_readback()) {
            s->stale = 1;
            s->dirty = 0;
            continue;
        }
        if (!ring_take(&V.stage, (VkDeviceSize)s->pitch * s->h, 256, &off)) {
            /* No room behind the uploads: submit those first. */
            V.stage.used = V.stage.size;
            break;
        }
        barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        memset(&c, 0, sizeof c);
        c.bufferOffset = off;
        c.bufferRowLength = s->w;
        c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        c.imageSubresource.layerCount = 1;
        c.imageExtent.width = s->w;
        c.imageExtent.height = s->h;
        c.imageExtent.depth = 1;
        if (s->sc > 1 && ensure_down(s)) {
            surf_reduce(s);
#if defined(__ORBIS__)
            c.imageSubresource.mipLevel = 0;
#else
            c.imageSubresource.mipLevel = s->sc_log - 1;
#endif
            vkCmdCopyImageToBuffer(V.cmd, s->down, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   V.stage.buf, 1, &c);
        } else {
            vkCmdCopyImageToBuffer(V.cmd, s->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   V.stage.buf, 1, &c);
        }
        barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        rb[nrb].surf = (uint32_t)i;
        rb[nrb].off = off;
        nrb++;
    }
    VK_OK(vkEndCommandBuffer(V.cmd));
    si.commandBufferCount = 1;
    si.pCommandBuffers = &V.cmd;
    VK_OK(vkResetFences(V.dev, 1, &V.fence));
    {
        VT0K(VT_SUBMIT);
        VK_OK(vkQueueSubmit(V.queue, 1, &si, V.fence));
        VT_ADD(VT_SUBMIT);
    }
    {
        VT0K(VT_WAIT);
        VK_OK(vkWaitForFences(V.dev, 1, &V.fence, VK_TRUE, UINT64_MAX));
        VT_ADD(VT_WAIT);
    }
    V.recording = 0;
    V.cur = 0;
    if (V.qpool && V.q_next) {
        /* Every query has finished: write the reports, fold a test still
         * open into its carry, and start the pool over. */
        uint32_t open = 0;
        report_resolve(1);
        if (V.q_next > V.q_group)
            query_sum(V.q_group, V.q_next - V.q_group, 1, &open);
        V.q_carry += open;
        V.q_next = V.q_group = 0;
        V.q_reset = 1;
    }
    V.seg_draws = 0;
    VK_OK(vkResetCommandPool(V.dev, V.pool, 0));
    VT0K(VT_READBACK);
    for (i = 0; i < nrb; i++) {
        Surf *s = &V.surfs[rb[i].surf];
        uint32_t row = s->w * s->bpp, y;
        const uint8_t *src = V.stage.map + rb[i].off;
        uint8_t *dst = guest(s->va);
        stage_swap16((void *)src, (size_t)row * s->h, s->bpp);
        if (s->swz)
            xbox_swizzle_rect(dst, src, s->w, s->h, s->bpp);
        else
            for (y = 0; y < s->h; y++)
                memcpy(dst + (size_t)y * s->pitch, src + (size_t)y * row, row);
        s->dirty = s->stale = 0;
        s->mhash = hash_bytes(dst, (size_t)s->pitch * s->h);
        s->mepoch = V.epoch + 1;           /* the epoch this sync starts */
        V.readback_bytes += (uint64_t)row * s->h;
        static int rb_trace = -1;
        if (rb_trace < 0)
            rb_trace = getenv("RECOMP_VK_RB_TRACE") != NULL;
        if (rb_trace) {
            uint32_t nz = 0, k;
            for (k = 0; k < row * s->h; k += 64)
                nz += dst[k] != 0;
            fprintf(stderr, "[nv2a-vk] write-back %08X %ux%u%s nonzero %u/%u\n",
                    s->va, s->w, s->h, s->swz ? " swz" : "", nz, row * s->h / 64);
        }
    }
    VT_ADD(VT_READBACK);
    V.vbuf.used = V.ubuf.used = V.stage.used = 0;
#if defined(__XSDK__)
    V.up_stage.used = 0;
    if (V.vbc_reset_pending) {
        V.vbcache.used = 0;
        if (!++V.vbc_gen) V.vbc_gen = 1;
        V.vbc_reset_pending = 0;
    }
#endif
    vkResetDescriptorPool(V.dev, V.dpool, 0);
#if defined(__ORBIS__)
    {
        extern void ps4_blit_reset_pool(void);
        ps4_blit_reset_pool();
    }
#endif
    V.sets_used = 0;
    V.epoch++;
    V.syncs++;
    /* A surface that did not fit is still dirty: go again for it. */
    for (i = 0; i < V.nsurfs; i++)
        if ((V.surfs[i].dirty || (V.surfs[i].stale && !lazy_readback())) && begin_cmd())
            return sync();
    return 1;
}

/* ---- device ------------------------------------------------------------ */

static VkRenderPass make_rp(VkFormat color, int depth)
{
    VkAttachmentDescription a[2];
    VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkAttachmentReference zref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sp;
    VkSubpassDependency dep[2];
    VkRenderPassCreateInfo ci = { VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    VkRenderPass rp = VK_NULL_HANDLE;

    memset(a, 0, sizeof a);
    a[0].format = color;
    a[0].samples = VK_SAMPLE_COUNT_1_BIT;
    a[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    a[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    a[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    a[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    a[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    a[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    a[1] = a[0];
    a[1].format = V.zfmt;
    a[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    a[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
    a[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    a[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    memset(&sp, 0, sizeof sp);
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = 1;
    sp.pColorAttachments = &cref;
    sp.pDepthStencilAttachment = depth ? &zref : NULL;
    memset(dep, 0, sizeof dep);
    dep[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dep[0].dstSubpass = 0;
    dep[0].srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    dep[0].dstStageMask = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
    dep[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dep[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                         | VK_ACCESS_SHADER_READ_BIT;
    dep[1] = dep[0];
    dep[1].srcSubpass = 0;
    dep[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dep[1].srcStageMask = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
    dep[1].dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    dep[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dep[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT
                         | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
    ci.attachmentCount = depth ? 2 : 1;
    ci.pAttachments = a;
    ci.subpassCount = 1;
    ci.pSubpasses = &sp;
    ci.dependencyCount = 2;
    ci.pDependencies = dep;
    if (vkCreateRenderPass(V.dev, &ci, NULL, &rp) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return rp;
}

static void barrier_lv(VkImage img, uint32_t level, VkImageLayout from, VkImageLayout to,
                       VkAccessFlags src_access, VkAccessFlags dst_access)
{
    VkImageMemoryBarrier b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };

    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange.baseMipLevel = level;
    b.subresourceRange.levelCount = 1;
    b.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(V.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                         0, NULL, 0, NULL, 1, &b);
}

static void blit_lv(VkImage src, uint32_t sl, uint32_t sw, uint32_t sh,
                    VkImage dst, uint32_t dl, uint32_t dw, uint32_t dh, VkFilter f)
{
    VkImageBlit r;
    memset(&r, 0, sizeof r);
    r.srcSubresource.aspectMask = r.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    r.srcSubresource.mipLevel = sl;
    r.dstSubresource.mipLevel = dl;
    r.srcSubresource.layerCount = r.dstSubresource.layerCount = 1;
    r.srcOffsets[1].x = (int32_t)sw; r.srcOffsets[1].y = (int32_t)sh; r.srcOffsets[1].z = 1;
    r.dstOffsets[1].x = (int32_t)dw; r.dstOffsets[1].y = (int32_t)dh; r.dstOffsets[1].z = 1;
    vkCmdBlitImage(V.cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r, f);
}

static int make_view(VkImage img, VkFormat fmt, VkImageAspectFlags aspect,
                     VkImageView *out)
{
    VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    vi.image = img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange.aspectMask = aspect;
    vi.subresourceRange.levelCount = 1;
    vi.subresourceRange.layerCount = 1;
    VK_OK(vkCreateImageView(V.dev, &vi, NULL, out));
    return 1;
}

static int make_image_ex(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                         uint32_t layers, VkImageCreateFlags flags,
                         VkImage *img, VkDeviceMemory *mem)
{
    VkImageCreateInfo ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    ci.flags = flags;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent.width = w;
    ci.extent.height = h;
    ci.extent.depth = 1;
    ci.mipLevels = 1;
    ci.arrayLayers = layers;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_OK(vkCreateImage(V.dev, &ci, NULL, img));
    return alloc_bind_image(*img, mem);
}

static int make_image(uint32_t w, uint32_t h, VkFormat fmt,
                      VkImageUsageFlags usage, VkImage *img, VkDeviceMemory *mem)
{
    return make_image_ex(w, h, fmt, usage, 1, 0, img, mem);
}

static int make_image_mips(uint32_t w, uint32_t h, VkFormat fmt, uint32_t levels,
                           VkImageUsageFlags usage, VkImage *img, VkDeviceMemory *mem)
{
    VkImageCreateInfo ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent.width = w;
    ci.extent.height = h;
    ci.extent.depth = 1;
    ci.mipLevels = levels;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_OK(vkCreateImage(V.dev, &ci, NULL, img));
    return alloc_bind_image(*img, mem);
}

static int make_view_cube(VkImage img, VkFormat fmt, VkImageView *out)
{
    VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    vi.image = img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    vi.format = fmt;
    vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange.levelCount = 1;
    vi.subresourceRange.layerCount = 6;
    VK_OK(vkCreateImageView(V.dev, &vi, NULL, out));
    return 1;
}

static VkShaderModule make_module(const char *src, int stage)
{
    size_t n = 0;
    uint32_t *words = nv2a_vk_compile(src, stage, &n);
    VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    VkShaderModule m = VK_NULL_HANDLE;

    if (!words)
        return VK_NULL_HANDLE;
    ci.codeSize = n * 4;
    ci.pCode = words;
    if (vkCreateShaderModule(V.dev, &ci, NULL, &m) != VK_SUCCESS)
        m = VK_NULL_HANDLE;
    free(words);
    return m;
}
#if defined(__XSDK__)
static VkShaderModule make_module_spv(const uint32_t *words, size_t nbytes)
{
    VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    VkShaderModule m = VK_NULL_HANDLE;
    ci.codeSize = nbytes;
    ci.pCode = words;
    if (vkCreateShaderModule(V.dev, &ci, NULL, &m) != VK_SUCCESS)
        m = VK_NULL_HANDLE;
    return m;
}
#endif

#if defined(__XSDK__) || defined(NV2A_VPROG_PC_TEST)
/* ---- Vertex programs on the 360: a shader per program ------------------
 *
 * xost can't take the interpreter shader (nv2a_vk_vprog.c says why), so each
 * distinct program is translated and compiled once, here, and kept: the
 * executor asks first (vk_program_ok, from its thread), and a program that
 * doesn't compile goes through the CPU interpreter instead; the draw finds
 * the same entry for its pipeline. Entries are never removed. vulkan4xenon
 * keeps what xost made on the disk, so a program compiles once per console. */
#define VPROG_MAX 1024
typedef struct {
    uint64_t hash;
    uint32_t n;
    uint32_t (*words)[4];
    VkShaderModule mod;               /* VK_NULL_HANDLE: it failed */
} VProg;
static VProg s_vprog[VPROG_MAX];
static int s_nvprog;
static int s_vprog_lock;
static uint64_t hash_bytes(const uint8_t *p, size_t n);

static void vprog_lock(void)
{
    while (__atomic_exchange_n(&s_vprog_lock, 1, __ATOMIC_ACQUIRE))
        ;
}

static void vprog_unlock(void)
{
    __atomic_store_n(&s_vprog_lock, 0, __ATOMIC_RELEASE);
}

/* Its entry, compiled now if new; -1 if it can't run on the GPU. */
static int vprog_index(const uint32_t (*prog)[4], uint32_t ninstr)
{
    static char glsl[96 * 1024];
    uint32_t n = ninstr > 136 ? 136 : ninstr;
    uint64_t h = hash_bytes((const uint8_t *)prog, (size_t)n * 16) ^ n;
    int i, r = -1;

    vprog_lock();
    for (i = 0; i < s_nvprog; i++) {
        if (s_vprog[i].hash == h && s_vprog[i].n == n && !memcmp(s_vprog[i].words, prog, (size_t)n * 16)) {
            r = s_vprog[i].mod ? i : -1;
            vprog_unlock();
            return r;
        }
    }
    if (s_nvprog < VPROG_MAX) {
        VProg *e = &s_vprog[s_nvprog];
        e->hash = h;
        e->n = n;
        e->words = malloc((size_t)n * 16);
        e->mod = VK_NULL_HANDLE;
        if (e->words) {
            memcpy(e->words, prog, (size_t)n * 16);
            if (nv2a_vk_vprog_glsl(prog, n, glsl, sizeof glsl) > 0)
                e->mod = make_module(glsl, 0);
            fprintf(stderr, "[nv2a-vk] vertex program %d (%u instructions): %s\n", s_nvprog, n,
                    e->mod ? "on the GPU" : "on the CPU (its shader didn't compile)");
            {
                uint32_t k;     /* the words, to rebuild its GLSL off the console */
                for (k = 0; k < n; k++)
                    fprintf(stderr, "[nv2a-vk]   vp%d %u: %08X %08X %08X %08X\n", s_nvprog, k,
                            prog[k][0], prog[k][1], prog[k][2], prog[k][3]);
            }
            r = e->mod ? s_nvprog : -1;
            s_nvprog++;
        }
    }
    vprog_unlock();
    return r;
}

static int vk_program_ok(const uint32_t (*prog)[4], uint32_t ninstr)
{
    return vprog_index(prog, ninstr) >= 0;
}
#endif

static int format_attachable(VkFormat f, VkFormatFeatureFlags need)
{
    VkFormatProperties p;
    vkGetPhysicalDeviceFormatProperties(V.phys, f, &p);
    return (p.optimalTilingFeatures & need) == need;
}

static int init_device(void)
{
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    VkPhysicalDevice devs[8];
    uint32_t ndev = 8, i, nq = 0, pick = 0;
    VkQueueFamilyProperties qf[16];
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkDescriptorSetLayoutBinding binds[10];
    VkDescriptorSetLayoutCreateInfo dlci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    VkPushConstantRange pcr = { VK_SHADER_STAGE_VERTEX_BIT, 0, 16 };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    VkDescriptorPoolSize psz[2];
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    const char *want = getenv("RECOMP_VK_DEVICE");

    app.pApplicationName = "xboxrecomp-nv2a";
    app.apiVersion = VK_API_VERSION_1_0;
    ici.pApplicationInfo = &app;
#if defined(__XSDK__)
    {
        /* The Xbox 360 shows frames itself (nv2a_vk_display_frame): a
         * display-plane surface, as there is no window system. */
        static const char *const iext[] = { VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_DISPLAY_EXTENSION_NAME };
        ici.enabledExtensionCount = 2;
        ici.ppEnabledExtensionNames = iext;
    }
#endif
    VK_OK(vkCreateInstance(&ici, NULL, &V.inst));
    VK_OK(vkEnumeratePhysicalDevices(V.inst, &ndev, devs));
    if (!ndev)
        return 0;
    /* A discrete GPU over an integrated one, unless RECOMP_VK_DEVICE says. */
    for (i = 0; i < ndev; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            pick = i;
            break;
        }
    }
    if (want && (uint32_t)atoi(want) < ndev)
        pick = (uint32_t)atoi(want);
    V.phys = devs[pick];
    vkGetPhysicalDeviceProperties(V.phys, &V.props);
    vkGetPhysicalDeviceMemoryProperties(V.phys, &V.memprops);
    fprintf(stderr, "[nv2a-vk] device %u of %u: %s\n", pick, ndev, V.props.deviceName);

    vkGetPhysicalDeviceQueueFamilyProperties(V.phys, &nq, NULL);
    if (nq > 16) nq = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(V.phys, &nq, qf);
    for (i = 0; i < nq; i++)
        if (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
            break;
    if (i == nq)
        return 0;
    V.qfam = i;
    qci.queueFamilyIndex = V.qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    {
        /* Exact visibility counts: titles compare them with thresholds. */
        static VkPhysicalDeviceFeatures have, use;
        vkGetPhysicalDeviceFeatures(V.phys, &have);
        use.occlusionQueryPrecise = have.occlusionQueryPrecise;
        V.precise_occlusion = have.occlusionQueryPrecise;
        /* RECOMP_TEX_ANISO=8|16: anisotropic filtering on linear samplers
         * (a quality option the console doesn't have; off by default). */
        if (have.samplerAnisotropy) {
            const char *e = getenv("RECOMP_TEX_ANISO");
            int a = e ? atoi(e) : 0;
            VkPhysicalDeviceProperties pp;
            vkGetPhysicalDeviceProperties(V.phys, &pp);
            if (a > 1) {
                use.samplerAnisotropy = VK_TRUE;
                V.aniso = (float)a < pp.limits.maxSamplerAnisotropy ? (float)a : pp.limits.maxSamplerAnisotropy;
                fprintf(stderr, "[nv2a-vk] anisotropic filtering %.0fx\n", V.aniso);
            }
        }
        dci.pEnabledFeatures = &use;
    }
#if defined(__XSDK__) || defined(__ORBIS__)
    {
        static const char *const dext[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = dext;
    }
#endif
    VK_OK(vkCreateDevice(V.phys, &dci, NULL, &V.dev));
    {
        VkQueryPoolCreateInfo qpci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qpci.queryType = VK_QUERY_TYPE_OCCLUSION;
        qpci.queryCount = QUERY_POOL_SIZE;
        if (vkCreateQueryPool(V.dev, &qpci, NULL, &V.qpool) != VK_SUCCESS)
            V.qpool = VK_NULL_HANDLE;
        V.q_reset = 1;
    }
    vkGetDeviceQueue(V.dev, V.qfam, 0, &V.queue);

    pci.queueFamilyIndex = V.qfam;
    VK_OK(vkCreateCommandPool(V.dev, &pci, NULL, &V.pool));
    cai.commandPool = V.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = MAX_CMDS;
    VK_OK(vkAllocateCommandBuffers(V.dev, &cai, V.cmds));
    VK_OK(vkCreateFence(V.dev, &fci, NULL, &V.fence));

    if (!ring_init(&V.vbuf, VBUF_BYTES, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                                       | VK_BUFFER_USAGE_INDEX_BUFFER_BIT)
     || !ring_init(&V.ubuf, UBUF_BYTES, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
     || !ring_init(&V.stage, STAGE_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                        | VK_BUFFER_USAGE_TRANSFER_DST_BIT)
#if defined(__XSDK__)
     || !ring_init(&V.up_stage, UP_STAGE_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
     || !ring_init(&V.vbcache, VBCACHE_BYTES, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                                            | VK_BUFFER_USAGE_INDEX_BUFFER_BIT)
#endif
       )
        return 0;

    memset(binds, 0, sizeof binds);
    for (i = 0; i < 4; i++) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    binds[4].binding = 4;
    binds[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    binds[4].descriptorCount = 1;
    binds[4].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    /* 5..8: the same four stages as cube maps. A stage's 2D binding or its
     * cube binding is the real one, by the texture; the other reads white. */
    for (i = 5; i < 9; i++) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    binds[9].binding = 9;
    binds[9].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    binds[9].descriptorCount = 1;
    binds[9].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    dlci.bindingCount = 10;
    dlci.pBindings = binds;
    VK_OK(vkCreateDescriptorSetLayout(V.dev, &dlci, NULL, &V.dsl));
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &V.dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VK_OK(vkCreatePipelineLayout(V.dev, &plci, NULL, &V.layout));
    psz[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    psz[0].descriptorCount = MAX_SETS * 8;
    psz[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    psz[1].descriptorCount = MAX_SETS * 2;
    dpci.maxSets = MAX_SETS;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = psz;
    VK_OK(vkCreateDescriptorPool(V.dev, &dpci, NULL, &V.dpool));

    V.zfmt = format_attachable(VK_FORMAT_D24_UNORM_S8_UINT,
                               VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
           ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_D32_SFLOAT_S8_UINT;
    V.rp_fmt[0] = VK_FORMAT_B8G8R8A8_UNORM;
    V.rp_fmt[1] = VK_FORMAT_R5G6B5_UNORM_PACK16;
    V.rp_fmt[2] = VK_FORMAT_A1R5G5B5_UNORM_PACK16;
    for (i = 0; i < 3; i++) {
        if (!format_attachable(V.rp_fmt[i], VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
                                          | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT))
            continue;
        V.rps[i][0] = make_rp(V.rp_fmt[i], 0);
        V.rps[i][1] = make_rp(V.rp_fmt[i], 1);
    }
    {
        /* RECOMP_VK_SCALE=2 or 4: draw at that multiple of the guest's
         * resolution and box-filter down on every write-back (supersampling:
         * every edge, texture and alpha test is smoothed). Guest memory and
         * everything a title reads back stay at its own size. Needs blits
         * with a linear filter on every colour format in use. */
        const char *e = getenv("RECOMP_VK_SCALE");
        int k = e ? atoi(e) : 1;
        V.scale = k >= 4 ? 4u : k >= 2 ? 2u : 1u;
        V.scale_log = V.scale == 4 ? 2u : V.scale == 2 ? 1u : 0u;
        for (i = 0; V.scale > 1 && i < 3; i++)
            if (V.rps[i][0] && !format_attachable(V.rp_fmt[i], VK_FORMAT_FEATURE_BLIT_SRC_BIT
                                                  | VK_FORMAT_FEATURE_BLIT_DST_BIT
                                                  | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
                fprintf(stderr, "[nv2a-vk] render scale off: format %d cannot be filtered\n", (int)V.rp_fmt[i]);
                V.scale = 1;
                V.scale_log = 0;
            }
        if (V.scale > 1)
            fprintf(stderr, "[nv2a-vk] render scale %ux\n", V.scale);
    }
    if (!V.rps[0][0])
        return 0;

#if defined(__XSDK__)
    {
        /* Cache compiled Xenos shader microcode on disk so s_vs_ffp (32s cold)
         * and one title's vertex/combiner shaders load in milliseconds on
         * subsequent boots and quick reboots. */
        extern void v4x_set_shader_cache(const char *directory);
        v4x_set_shader_cache("game:\\shadercache");
    }
#endif
    V.vs = make_module(nv2a_vk_vertex_source(), 0);
    if (!V.vs)
        return 0;
    /* RECOMP_VK_CPU_VSH=1: vertex programs on the CPU, as when the shader fails */
    if (!getenv("RECOMP_VK_CPU_VSH") || atoi(getenv("RECOMP_VK_CPU_VSH")) == 0) {
#if defined(__XSDK__) || defined(NV2A_VPROG_PC_TEST)
        /* A shader per program (vprog_index); this one, MOV oPos, v0, only
         * shows the path works (xost takes the translator's shaders). */
        uint32_t probe[1][4] = { { 0 } };
        int vp;
        probe[0][1] = (1u << 21)            /* MAC MOV */
                    | 0x1Bu;                /* src0 .xyzw, input v0 */
        probe[0][2] = 2u << 26;             /* src0 from an input */
        probe[0][3] = (15u << 12) | (1u << 11)   /* to an output, all of it: */
                    | 1u;                   /* oPos (0), from the MAC; FINAL */
        vp = vprog_index((const uint32_t (*)[4])probe, 1);
        V.vs_prog = vp >= 0 ? s_vprog[vp].mod : VK_NULL_HANDLE;
#else
        V.vs_prog = make_module(nv2a_vk_vertex_program_source(), 0);
#endif
    }
    if (!V.vs_prog)
        fprintf(stderr, "[nv2a-vk] vertex program shader failed: programs run on the CPU\n");
    /* RECOMP_VK_CPU_FFP=1: fixed function on the CPU, as when the shader fails */
    if (V.vs_prog && (!getenv("RECOMP_VK_CPU_FFP") || atoi(getenv("RECOMP_VK_CPU_FFP")) == 0)) {
        V.vs_ffp = make_module(nv2a_vk_vertex_ffp_source(), 0);
        if (!V.vs_ffp)
            fprintf(stderr, "[nv2a-vk] fixed-function shader failed: fixed function runs on the CPU\n");
#if defined(__XSDK__)
        if (V.vs_ffp && !(getenv("RECOMP_VK_FFP_SPLIT") && atoi(getenv("RECOMP_VK_FFP_SPLIT")) == 0)) {
            V.vs_ffp_unlit = make_module_spv(s_spv_ffp_fast_unlit, sizeof s_spv_ffp_fast_unlit);
            V.vs_ffp_lit   = make_module_spv(s_spv_ffp_fast_lit, sizeof s_spv_ffp_fast_lit);
        }
#endif
    }

    /* The texture an unbound stage samples: white, as the CPU path's
     * failed fetch reads. */
    if (!make_image(1, 1, VK_FORMAT_B8G8R8A8_UNORM,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    &V.white_img, &V.white_mem)
     || !make_view(V.white_img, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                   &V.white_view))
        return 0;
    if (!begin_cmd())
        return 0;
    {
        VkClearColorValue white = {{1.0f, 1.0f, 1.0f, 1.0f}};
        VkImageSubresourceRange r = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        barrier(V.white_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(V.cmd, V.white_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &white, 1, &r);
        barrier(V.white_img, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        if (!make_image_ex(1, 1, VK_FORMAT_B8G8R8A8_UNORM,
                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           6, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                           &V.white_cube_img, &V.white_cube_mem)
         || !make_view_cube(V.white_cube_img, VK_FORMAT_B8G8R8A8_UNORM, &V.white_cube))
            return 0;
        r.layerCount = 6;
        barrier(V.white_cube_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(V.cmd, V.white_cube_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &white, 1, &r);
        barrier(V.white_cube_img, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    V.active_fb = -1;
    return sync();
}

static int ensure(void)
{
    if (V.ready)
        return 1;
    if (V.failed)
        return 0;
    if (!init_device()) {
        V.failed = 1;
        fprintf(stderr, "[nv2a-vk] initialisation failed\n");
        return 0;
    }
    V.ready = 1;
    return 1;
}

/* ---- surfaces ---------------------------------------------------------- */

static int fmt_index(uint32_t code, uint32_t bpp)
{
    if (bpp == 4 && code >= 4 && code <= 8)
        return 0;
    if (bpp == 2 && code == 3)
        return 1;
    if (bpp == 2 && (code == 1 || code == 2))
        return 2;
    return -1;
}

static void destroy_copy(Surf *s)
{
    if (!s->copy_img)
        return;
    vkDestroyImageView(V.dev, s->copy_view, NULL);
    vkDestroyImageView(V.dev, s->copy_view_x, NULL);
    vkDestroyImage(V.dev, s->copy_img, NULL);
    vkFreeMemory(V.dev, s->copy_mem, NULL);
    s->copy_img = VK_NULL_HANDLE;
}

static void destroy_zcopy(ZSurf *z)
{
    if (z->pk_img) {
        if (z->pk_set)
            vkFreeDescriptorSets(V.dev, V.pk_pool, 1, &z->pk_set);
        vkDestroyImageView(V.dev, z->pk_view, NULL);
        vkDestroyImage(V.dev, z->pk_img, NULL);
        vkFreeMemory(V.dev, z->pk_mem, NULL);
        z->pk_img = VK_NULL_HANDLE;
        z->pk_set = VK_NULL_HANDLE;
    }
    if (!z->copy_img)
        return;
    if (z->copy_sview)
        vkDestroyImageView(V.dev, z->copy_sview, NULL);
    z->copy_sview = VK_NULL_HANDLE;
    vkDestroyImageView(V.dev, z->copy_view, NULL);
    vkDestroyImage(V.dev, z->copy_img, NULL);
    vkFreeMemory(V.dev, z->copy_mem, NULL);
    z->copy_img = VK_NULL_HANDLE;
}

static void destroy_fbs_of(int surf, int zsurf)
{
    int i;
    for (i = 0; i < V.nfbs; ) {
        if ((surf >= 0 && V.fbs[i].surf == surf)
         || (zsurf >= 0 && V.fbs[i].zsurf == zsurf)) {
            vkDestroyFramebuffer(V.dev, V.fbs[i].fb, NULL);
            V.fbs[i] = V.fbs[--V.nfbs];
        } else {
            i++;
        }
    }
}

#if defined(__ORBIS__)
static struct {
    int ready, failed;
    VkRenderPass rp;
    VkSampler samp_near, samp_lin;
    VkDescriptorSetLayout dsl;
    VkDescriptorPool dpool;
    VkPipelineLayout pl;
    VkPipeline pipe;
} B;

void ps4_blit_reset_pool(void)
{
    if (B.dpool)
        vkResetDescriptorPool(V.dev, B.dpool, 0);
}

static int ps4_blit_init(void)
{
    static const char *const vs_src =
        "#version 450\n"
        "layout(location = 0) out vec2 uv;\n"
        "void main() {\n"
        "    float x = gl_VertexIndex == 1 ? 2.0 : 0.0;\n"
        "    float y = gl_VertexIndex == 2 ? 2.0 : 0.0;\n"
        "    uv = vec2(x, y);\n"
        "    gl_Position = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);\n"
        "}\n";
    static const char *const fs_src =
        "#version 450\n"
        "layout(set = 0, binding = 0) uniform sampler2D tex;\n"
        "layout(location = 0) in vec2 uv;\n"
        "layout(location = 0) out vec4 col;\n"
        "void main() { col = texture(tex, uv); }\n";
    VkAttachmentDescription ad;
    VkAttachmentReference ar = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sd;
    VkRenderPassCreateInfo rpci = { VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    VkSamplerCreateInfo smci = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    VkDescriptorSetLayoutBinding b = { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                       VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
    VkDescriptorSetLayoutCreateInfo dlci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64 };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    VkShaderModule vs, fs;
    VkPipelineShaderStageCreateInfo st[2];
    VkPipelineVertexInputStateCreateInfo vin = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    VkPipelineColorBlendAttachmentState cba;
    VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dy = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    VkGraphicsPipelineCreateInfo gp = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    VkResult r;

    if (B.ready) return 1;
    if (B.failed) return 0;
    memset(&ad, 0, sizeof ad);
    ad.format = VK_FORMAT_B8G8R8A8_UNORM;
    ad.samples = VK_SAMPLE_COUNT_1_BIT;
    ad.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ad.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ad.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ad.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    ad.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ad.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    memset(&sd, 0, sizeof sd);
    sd.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sd.colorAttachmentCount = 1;
    sd.pColorAttachments = &ar;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &ad;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sd;
    if (vkCreateRenderPass(V.dev, &rpci, NULL, &B.rp) != VK_SUCCESS) { B.failed = 1; return 0; }
    smci.addressModeU = smci.addressModeV = smci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    smci.magFilter = smci.minFilter = VK_FILTER_NEAREST;
    if (vkCreateSampler(V.dev, &smci, NULL, &B.samp_near) != VK_SUCCESS) { B.failed = 1; return 0; }
    smci.magFilter = smci.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(V.dev, &smci, NULL, &B.samp_lin) != VK_SUCCESS) { B.failed = 1; return 0; }
    dlci.bindingCount = 1;
    dlci.pBindings = &b;
    if (vkCreateDescriptorSetLayout(V.dev, &dlci, NULL, &B.dsl) != VK_SUCCESS) { B.failed = 1; return 0; }
    dpci.maxSets = 64;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(V.dev, &dpci, NULL, &B.dpool) != VK_SUCCESS) { B.failed = 1; return 0; }
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &B.dsl;
    if (vkCreatePipelineLayout(V.dev, &plci, NULL, &B.pl) != VK_SUCCESS) { B.failed = 1; return 0; }
    vs = make_module(vs_src, 0);
    fs = make_module(fs_src, 1);
    if (!vs || !fs) { B.failed = 1; return 0; }
    memset(st, 0, sizeof st);
    st[0].sType = st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT; st[0].module = vs; st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; st[1].module = fs; st[1].pName = "main";
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    vp.viewportCount = 1; vp.scissorCount = 1;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    memset(&cba, 0, sizeof cba);
    cba.colorWriteMask = 0xF;
    cb.attachmentCount = 1; cb.pAttachments = &cba;
    dy.dynamicStateCount = 2; dy.pDynamicStates = dyn;
    gp.stageCount = 2; gp.pStages = st;
    gp.pVertexInputState = &vin; gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vp; gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms; gp.pColorBlendState = &cb;
    gp.pDynamicState = &dy; gp.layout = B.pl; gp.renderPass = B.rp;
    r = vkCreateGraphicsPipelines(V.dev, VK_NULL_HANDLE, 1, &gp, NULL, &B.pipe);
    vkDestroyShaderModule(V.dev, vs, NULL);
    vkDestroyShaderModule(V.dev, fs, NULL);
    if (r != VK_SUCCESS) { B.failed = 1; return 0; }
    B.ready = 1;
    return 1;
}

static void ps4_blit_draw(VkImageView src_view, VkFramebuffer dst_fb, uint32_t dw, uint32_t dh, int linear)
{
    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    VkDescriptorImageInfo dii;
    VkWriteDescriptorSet wds = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    VkRenderPassBeginInfo rbi = { VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    VkViewport vp = { 0.0f, 0.0f, (float)dw, (float)dh, 0.0f, 1.0f };
    VkRect2D sc = { { 0, 0 }, { dw, dh } };
    VkDescriptorSet ds;

    if (!B.ready) return;
    dsai.descriptorPool = B.dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &B.dsl;
    if (vkAllocateDescriptorSets(V.dev, &dsai, &ds) != VK_SUCCESS)
        return;
    dii.sampler = linear ? B.samp_lin : B.samp_near;
    dii.imageView = src_view;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    wds.dstSet = ds;
    wds.dstBinding = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds.pImageInfo = &dii;
    vkUpdateDescriptorSets(V.dev, 1, &wds, 0, NULL);
    rbi.renderPass = B.rp;
    rbi.framebuffer = dst_fb;
    rbi.renderArea.extent.width = dw;
    rbi.renderArea.extent.height = dh;
    vkCmdBeginRenderPass(V.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdSetViewport(V.cmd, 0, 1, &vp);
    vkCmdSetScissor(V.cmd, 0, 1, &sc);
    vkCmdBindPipeline(V.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, B.pipe);
    vkCmdBindDescriptorSets(V.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, B.pl, 0, 1, &ds, 0, NULL);
    vkCmdDraw(V.cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(V.cmd);
}
#endif

static void destroy_down(Surf *s)
{
    if (!s->down)
        return;
#if defined(__ORBIS__)
    if (s->up_fb) { vkDestroyFramebuffer(V.dev, s->up_fb, NULL); s->up_fb = VK_NULL_HANDLE; }
    if (s->down_fb) { vkDestroyFramebuffer(V.dev, s->down_fb, NULL); s->down_fb = VK_NULL_HANDLE; }
    if (s->down_view) { vkDestroyImageView(V.dev, s->down_view, NULL); s->down_view = VK_NULL_HANDLE; }
#endif
    vkDestroyImage(V.dev, s->down, NULL);
    vkFreeMemory(V.dev, s->down_mem, NULL);
    s->down = VK_NULL_HANDLE;
}

static int ensure_down(Surf *s)
{
    if (s->down)
        return 1;
#if defined(__ORBIS__)
    if (!ps4_blit_init())
        return 0;
    if (!make_image(s->w, s->h, s->fmt,
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                    | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                    &s->down, &s->down_mem)
     || !make_view(s->down, s->fmt, VK_IMAGE_ASPECT_COLOR_BIT, &s->down_view))
        return 0;
    {
        VkFramebufferCreateInfo fbi = { VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        fbi.renderPass = B.rp;
        fbi.attachmentCount = 1;
        fbi.layers = 1;
        fbi.pAttachments = &s->down_view;
        fbi.width = s->w;
        fbi.height = s->h;
        if (vkCreateFramebuffer(V.dev, &fbi, NULL, &s->down_fb) != VK_SUCCESS)
            return 0;
        fbi.pAttachments = &s->view;
        fbi.width = s->w * s->sc;
        fbi.height = s->h * s->sc;
        if (vkCreateFramebuffer(V.dev, &fbi, NULL, &s->up_fb) != VK_SUCCESS)
            return 0;
    }
    return 1;
#else
    return make_image_mips(s->w * s->sc / 2, s->h * s->sc / 2, s->fmt, s->sc_log,
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           &s->down, &s->down_mem);
#endif
}

/* Box-filter the scaled image down to guest size: each halving blit's
 * linear filter averages exactly 2x2 texels. Expects `img` in
 * TRANSFER_SRC; leaves the down chain's last level (w x h) in TRANSFER_SRC. */
static void surf_reduce(Surf *s)
{
#if defined(__ORBIS__)
    barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
    barrier(s->down, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    ps4_blit_draw(s->view, s->down_fb, s->w, s->h, 1);
    barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    barrier(s->down, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
#else
    uint32_t l, w = s->w * s->sc, h = s->h * s->sc;
    VkImage src = s->img;
    uint32_t sl = 0;

    for (l = 0; l < s->sc_log; l++) {
        barrier_lv(s->down, l, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   0, VK_ACCESS_TRANSFER_WRITE_BIT);
        blit_lv(src, sl, w, h, s->down, l, w / 2, h / 2, VK_FILTER_LINEAR);
        barrier_lv(s->down, l, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        src = s->down;
        sl = l;
        w /= 2;
        h /= 2;
    }
#endif
}

/* Upload a surface's rows from guest memory (recorded; outside a pass). */
static int surf_upload(Surf *s)
{
    VkDeviceSize off;
    uint8_t *dst = ring_take(&V.stage, (VkDeviceSize)s->w * s->bpp * s->h, 256, &off);
    VkBufferImageCopy c;
    uint32_t y, row = s->w * s->bpp;

    if (!dst) {
        if (!sync() || !begin_cmd())
            return 0;
        dst = ring_take(&V.stage, (VkDeviceSize)row * s->h, 256, &off);
        if (!dst)
            return 0;
    }
    if (s->swz)
        xbox_unswizzle_rect(dst, guest(s->va), s->w, s->h, s->bpp);
    else
        for (y = 0; y < s->h; y++)
            memcpy(dst + (size_t)y * row, guest(s->va) + (size_t)y * s->pitch, row);
    stage_swap16(dst, (size_t)row * s->h, s->bpp);
    memset(&c, 0, sizeof c);
    c.bufferOffset = off;
    c.bufferRowLength = s->w;
    c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    c.imageSubresource.layerCount = 1;
    c.imageExtent.width = s->w;
    c.imageExtent.height = s->h;
    c.imageExtent.depth = 1;
    if (s->sc > 1) {
#if defined(__ORBIS__)
        if (!ensure_down(s))
            return 0;
        c.imageSubresource.mipLevel = 0;
        barrier(s->down, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBufferToImage(V.cmd, V.stage.buf, s->down,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        barrier(s->down, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        ps4_blit_draw(s->down_view, s->up_fb, s->w * s->sc, s->h * s->sc, 0);
        s->mhash = hash_bytes(guest(s->va), (size_t)s->pitch * s->h);
        s->mepoch = V.epoch;
        return 1;
#else
        /* Into the w x h level, then widened to the image (nearest: each
         * guest pixel becomes a scale x scale block). */
        uint32_t last = s->sc_log - 1;
        if (!ensure_down(s))
            return 0;
        c.imageSubresource.mipLevel = last;
        barrier_lv(s->down, last, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBufferToImage(V.cmd, V.stage.buf, s->down,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        barrier_lv(s->down, last, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        blit_lv(s->down, last, s->w, s->h, s->img, 0, s->w * s->sc, s->h * s->sc,
                VK_FILTER_NEAREST);
#endif
    } else {
        barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBufferToImage(V.cmd, V.stage.buf, s->img,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    }
    barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    s->mhash = hash_bytes(guest(s->va), (size_t)s->pitch * s->h);
    s->mepoch = V.epoch;
    return 1;
}

/* A surface the GPU has not drawn into since it last matched guest memory,
 * whose memory the CPU has since rewritten: read it again, so neither a
 * draw on top of it nor a texture read of it sees the old picture, and the
 * next write-back does not put the old picture over the CPU's. Checked
 * once per sync epoch. RECOMP_VK_SURF_REFRESH=0 turns it off. */
#if defined(__ORBIS__) || defined(__XSDK__)
/* Frames shown (vk_flip): check surfaces once per frame instead of every sync epoch. */
static uint32_t s_vk_frames;
#endif
static void surf_refresh(Surf *s)
{
    static int on = -1;
    uint64_t h;

    if (on < 0) {
        const char *e = getenv("RECOMP_VK_SURF_REFRESH");
        on = !(e && strcmp(e, "0") == 0);
    }
#if defined(__ORBIS__) || defined(__XSDK__)
    /* Once per frame, not per sync epoch: an epoch ends at every fence
     * release, many a frame, and hashing each surface (1.2 MB for a 640x480
     * back buffer) that often was 31% of the GPU thread. A CPU write into a
     * render target is still seen by the next frame. */
    if (!on || s->dirty || s->mframe == s_vk_frames + 1)
        return;
    s->mframe = s_vk_frames + 1;
#else
    if (!on || s->dirty || s->mepoch == V.epoch)
        return;
    s->mepoch = V.epoch;
#endif
    {
        VT0K(VT_REFRESH);
        h = hash_bytes(guest(s->va), (size_t)s->pitch * s->h);
        VT_ADD(VT_REFRESH);
    }
    if (h == s->mhash)
        return;
    if (!V.recording && !begin_cmd())
        return;
    end_pass();
    if (surf_upload(s))
        s->ver++;
}

/* The image for the surface `ns` describes, made (and filled from guest
 * memory) on first use. -1 when this back end cannot draw into it. */
/* A swizzled surface's layout is only defined at power-of-two sizes. */
static int surf_swizzled(const Nv2aSurface *ns, uint32_t w, uint32_t h)
{
    return ns->swizzled && w && h && !(w & (w - 1)) && !(h & (h - 1))
           && ns->pitch == w * ns->bytes_per_pixel;
}

static int get_surf(const Nv2aSurface *ns)
{
    uint32_t bpp = ns->bytes_per_pixel, w, h;
    int fi = fmt_index(ns->color_format, bpp), i;
    Surf *s;

    if (fi < 0 || !V.rps[fi][0] || !ns->pitch || ns->pitch % bpp)
        return -1;
    w = ns->pitch / bpp;
    h = ns->clip_y + ns->height;
    if (!w || !h || w > 8192 || h > 8192
        || !nv2a_backend_guest_span_ok(ns->color_va, ns->pitch * h))
        return -1;
    for (i = 0; i < V.nsurfs; i++) {
        s = &V.surfs[i];
        if (s->va != ns->color_va)
            continue;
        if (s->w == w && s->bpp == bpp && s->fmt == V.rp_fmt[fi] && s->h >= h) {
            int swz = surf_swizzled(ns, s->w, s->h);
            {   /* RECOMP_VK_SWZ_TRACE: a known surface's layout changing */
                static int tr = -1;
                if (tr < 0)
                    tr = getenv("RECOMP_VK_SWZ_TRACE") != NULL;
                if (tr && swz != s->swz)
                    fprintf(stderr, "[nv2a-vk] surface %08X %ux%u layout %s -> %s%s (swizzle bit %u, pitch %u)\n",
                            s->va, s->w, s->h, s->swz ? "swz" : "linear", swz ? "swz" : "linear",
                            s->dirty ? " while dirty" : "", (unsigned)ns->swizzled, (unsigned)ns->pitch);
            }
            /* Layout changed (swizzled <-> linear at the same address).
             * Memory holds what each draw wrote, in the layout it was drawn
             * with: write the pixels back in the old layout, then reload
             * the image from memory read in the new one. Keeping only the
             * latest layout wrote everything back in it -- one title draws
             * its 64x64 save thumbnail switching between the two, ends on
             * linear, and copies the target raw into a texture it
             * compresses as swizzled: scrambled blocks. */
            if (swz != s->swz) {
                if ((s->dirty || s->stale) && (!sync_mem() || !begin_cmd()))
                    return -1;
                s->swz = swz;
                if (!V.recording && !begin_cmd())
                    return -1;
                end_pass();
                if (surf_upload(s))
                    s->ver++;
                return i;
            }
            surf_refresh(s);
            return i;
        }
        /* Same memory, a new shape (or taller): write back and remake.
         * Always finish recorded work first, as for depth below: it may
         * name this image even when nothing is left to write back (the
         * upload that filled it). Freeing it under that let the copy
         * engine write into unmapped memory: Xid 31, device lost (one
         * title flips a target between 512x512 and 160x120 at a level
         * load and took the desktop's GPU context down with it). */
        if (!sync_mem() || !begin_cmd())
            return -1;
        end_pass();
        destroy_fbs_of(i, -1);
        destroy_copy(s);
        destroy_down(s);
        vkDestroyImageView(V.dev, s->view, NULL);
        vkDestroyImage(V.dev, s->img, NULL);
        vkFreeMemory(V.dev, s->mem, NULL);
        if (s->h > h && s->w == w)
            h = s->h;
        break;
    }
    if (i == V.nsurfs) {
        if (V.nsurfs == MAX_SURFS) {
            /* Recycle the oldest; write it back first. */
            if (!sync_mem() || !begin_cmd())
                return -1;
            end_pass();
            i = 0;
            destroy_fbs_of(0, -1);
            destroy_copy(&V.surfs[0]);
            destroy_down(&V.surfs[0]);
            vkDestroyImageView(V.dev, V.surfs[0].view, NULL);
            vkDestroyImage(V.dev, V.surfs[0].img, NULL);
            vkFreeMemory(V.dev, V.surfs[0].mem, NULL);
        } else {
            V.nsurfs++;
        }
    }
    s = &V.surfs[i];
    memset(s, 0, sizeof *s);
    s->va = ns->color_va;
    s->w = w;
    s->h = h;
    s->pitch = ns->pitch;
    s->bpp = bpp;
    s->fmtcode = ns->color_format;
    s->fmt = V.rp_fmt[fi];
    s->swz = surf_swizzled(ns, w, h);
    s->sc = w >= 640 && h >= 400 ? V.scale : 1u;
    s->sc_log = s->sc == 4 ? 2u : s->sc == 2 ? 1u : 0u;
    {
        static int n;
        if (n++ < 200)
            fprintf(stderr, "[nv2a-vk] surface %08X %ux%u bpp %u fmt %u%s (swizzle bit %u, pitch %u)\n",
                    ns->color_va, w, h, bpp, ns->color_format, s->swz ? " swizzled" : "",
                    (unsigned)ns->swizzled, (unsigned)ns->pitch);
    }
    if (!make_image(w * s->sc, h * s->sc, s->fmt, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                    | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                    | VK_IMAGE_USAGE_SAMPLED_BIT, &s->img, &s->mem)
     || !make_view(s->img, s->fmt, VK_IMAGE_ASPECT_COLOR_BIT, &s->view)) {
        V.nsurfs = i;            /* drop the half-made one */
        return -1;
    }
    end_pass();
    if (!surf_upload(s))
        return -1;
#if defined(__XSDK__)
    V.surf_list_gen++;
#endif
    return i;
}

static int get_zsurf(uint32_t va, uint32_t w, uint32_t h, uint32_t sc)
{
    int i;
    ZSurf *z;

    for (i = 0; i < V.nzsurfs; i++) {
        z = &V.zsurfs[i];
        /* One depth image per guest buffer AND render scale. A title that
         * keeps its 640x480 depth buffer bound while it draws into a 32x32
         * target (one title's light probes, between the characters and the
         * glows) asks for it at scale 1, the scene at 2: matching on the
         * address alone threw the scene's depth away and made it again,
         * cleared, each time -- and everything drawn after showed through
         * the characters. The small target gets its own; the scene's is
         * kept. */
        if (z->va != va || z->sc != sc)
            continue;
        if (z->w >= w && z->h >= h) {
            z->used = ++V.zclock;
            return i;
        }
        if (!sync() || !begin_cmd())       /* recorded work may name it */
            return -1;
        end_pass();
        destroy_fbs_of(-1, i);
        destroy_zcopy(z);
        vkDestroyImageView(V.dev, z->view, NULL);
        vkDestroyImage(V.dev, z->img, NULL);
        vkFreeMemory(V.dev, z->mem, NULL);
        if (z->w > w) w = z->w;
        if (z->h > h) h = z->h;
        break;
    }
    if (i == V.nzsurfs) {
        if (V.nzsurfs == MAX_ZSURFS) {
            /* Full: recycle the one bound longest ago. Refusing instead
             * dropped every draw into each render target made after the
             * eighth (one title: a Load Game screen's thumbnails used them
             * up, then its water reflection and inventory portrait never
             * drew). Depth is not kept in guest memory, so nothing is
             * written back; a title that comes back to it finds it cleared,
             * as it would one it had never drawn into. */
            int k;
            /* Recorded work may still name it: finish that first. */
            if (!sync() || !begin_cmd())
                return -1;
            for (i = 0, k = 1; k < V.nzsurfs; k++)
                if (V.zsurfs[k].used < V.zsurfs[i].used)
                    i = k;
            z = &V.zsurfs[i];
            end_pass();
            destroy_fbs_of(-1, i);
            destroy_zcopy(z);
            vkDestroyImageView(V.dev, z->view, NULL);
            vkDestroyImage(V.dev, z->img, NULL);
            vkFreeMemory(V.dev, z->mem, NULL);
        } else {
            V.nzsurfs++;
        }
    }
    z = &V.zsurfs[i];
    memset(z, 0, sizeof *z);
    z->used = ++V.zclock;
    z->va = va;
    z->w = w;
    z->h = h;
    z->sc = sc;
    if (!make_image(w * z->sc, h * z->sc, V.zfmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                    | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    &z->img, &z->mem)
     || !make_view(z->img, V.zfmt,
                   VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, &z->view)) {
        V.nzsurfs = i;
        return -1;
    }
    end_pass();
    {
        /* A new depth buffer reads as far (the CPU path's 3.4e38). */
        VkClearDepthStencilValue far_z = { 1.0f, 0 };   /* not `far`: a windows.h macro */
        VkImageSubresourceRange r = { VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                                      0, 1, 0, 1 };
        barrier(z->img, r.aspectMask, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearDepthStencilImage(V.cmd, z->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    &far_z, 1, &r);
        barrier(z->img, r.aspectMask, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    }
#if defined(__XSDK__)
    V.surf_list_gen++;
#endif
    return i;
}

/* Begin (or keep) the render pass into surface si with depth zi (-1 none). */
static int begin_pass(int si, int zi, VkRenderPass *rp_out)
{
    Surf *s = &V.surfs[si];
    int fi = fmt_index(s->fmtcode, s->bpp), i;
    VkRenderPass rp = V.rps[fi][zi >= 0];
    VkRenderPassBeginInfo bi = { VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };

    for (i = 0; i < V.nfbs; i++)
        if (V.fbs[i].surf == si && V.fbs[i].zsurf == zi)
            break;
    if (i == V.nfbs) {
        VkImageView views[2] = { s->view, zi >= 0 ? V.zsurfs[zi].view : VK_NULL_HANDLE };
        VkFramebufferCreateInfo fci = { VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        if (zi >= 0 && (V.zsurfs[zi].w < s->w || V.zsurfs[zi].h < s->h
                        || V.zsurfs[zi].sc != s->sc))
            return 0;
        if (V.nfbs == MAX_FBS) {
            end_pass();
            vkDestroyFramebuffer(V.dev, V.fbs[0].fb, NULL);
            V.fbs[0] = V.fbs[--V.nfbs];
            i = V.nfbs;
        }
        fci.renderPass = rp;
        fci.attachmentCount = zi >= 0 ? 2 : 1;
        fci.pAttachments = views;
        fci.width = s->w * s->sc;
        fci.height = s->h * s->sc;
        fci.layers = 1;
        VK_OK(vkCreateFramebuffer(V.dev, &fci, NULL, &V.fbs[i].fb));
        V.fbs[i].surf = si;
        V.fbs[i].zsurf = zi;
        V.fbs[i].rp = rp;
        V.nfbs++;
    }
    *rp_out = rp;
    if (V.active_fb == i)
        return 1;
    end_pass();
    bi.renderPass = rp;
    bi.framebuffer = V.fbs[i].fb;
    bi.renderArea.extent.width = s->w * s->sc;
    bi.renderArea.extent.height = s->h * s->sc;
    vkCmdBeginRenderPass(V.cmd, &bi, VK_SUBPASS_CONTENTS_INLINE);
    BIND_GEN_BUMP();
    V.active_fb = i;
    return 1;
}

/* The pass's colour image to guest memory before anything reads it there. */
static int flush_overlapping(uint32_t va, uint32_t bytes)
{
    int i;
    for (i = 0; i < V.nsurfs; i++) {
        Surf *s = &V.surfs[i];
        if ((s->dirty || s->stale) && va < s->va + s->pitch * s->h && s->va < va + bytes) {
            int ok;
            VT0K(VT_FLUSHSYNC);
            ok = sync_mem() && begin_cmd();
            VT_ADD(VT_FLUSHSYNC);
            return ok;
        }
    }
    return 1;
}

/* ---- textures ---------------------------------------------------------- */

/* The multiply-chain hash: one dependent 64-bit multiply per 8 bytes. */
static uint64_t hash_bytes_mul(const uint8_t *p, size_t n)
{
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n, v;
    size_t i;
    for (i = 0; i + 8 <= n; i += 8) {
        memcpy(&v, p + i, 8);
        h = (h ^ v) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
    }
    for (; i < n; i++)
        h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

/* Fletcher-style, four independent 32-bit lanes of sums and sums of sums:
 * adds only, no dependent chain longer than one add per 16 bytes. The hashes
 * only tell "changed since last time" within one run (nothing keeps them), and
 * a sum of sums sees any change of a word as well as words moved within a
 * lane. On the Xenon a 64-bit multiply is slow and the multiply chain above
 * costs ~9 ms a frame in one title's menu (texture hash ~350 + surface hash
 * ~195 ms per 60 frames, console log 2026-12-01). RECOMP_HASH_BENCH=1 compares. */
static uint64_t hash_bytes_fl(const uint8_t *p, size_t n)
{
    uint32_t a0 = (uint32_t)n, a1 = 0x9E3779B9u, a2 = 0x7F4A7C15u, a3 = 0x85EBCA6Bu;
    uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    size_t i = 0;
#if defined(__XSDK__) && defined(__ALTIVEC__)
    /* Align to 16 bytes for VMX vec_ld, then hash 128 bytes/iter across two
     * independent 4-lane Fletcher vector accumulators with 1 KB dcbt prefetch. */
    while (i < n && ((uintptr_t)(p + i) & 15u)) {
        a0 += p[i++]; b0 += a0;
    }
    if (n - i >= 16) {
        __vector unsigned int va0 = { a0, a1, a2, a3 };
        __vector unsigned int vb0 = { b0, b1, b2, b3 };
        __vector unsigned int va1 = { 0xC2B2AE35u, 0x27D4EB2Fu, 0x165667B1u, 0xD3A2646Cu };
        __vector unsigned int vb1 = { 0, 0, 0, 0 };
        uint32_t ta[4] __attribute__((aligned(16)));
        uint32_t tb[4] __attribute__((aligned(16)));

        for (; i + 128 <= n; i += 128) {
            const unsigned int *q = (const unsigned int *)(p + i);
            __builtin_prefetch(p + i + 1024);
            __vector unsigned int w0 = vec_ld(0, q);
            __vector unsigned int w1 = vec_ld(16, q);
            __vector unsigned int w2 = vec_ld(32, q);
            __vector unsigned int w3 = vec_ld(48, q);
            va0 = vec_add(va0, w0); vb0 = vec_add(vb0, va0);
            va1 = vec_add(va1, w1); vb1 = vec_add(vb1, va1);
            va0 = vec_add(va0, w2); vb0 = vec_add(vb0, va0);
            va1 = vec_add(va1, w3); vb1 = vec_add(vb1, va1);
            __vector unsigned int w4 = vec_ld(64, q);
            __vector unsigned int w5 = vec_ld(80, q);
            __vector unsigned int w6 = vec_ld(96, q);
            __vector unsigned int w7 = vec_ld(112, q);
            va0 = vec_add(va0, w4); vb0 = vec_add(vb0, va0);
            va1 = vec_add(va1, w5); vb1 = vec_add(vb1, va1);
            va0 = vec_add(va0, w6); vb0 = vec_add(vb0, va0);
            va1 = vec_add(va1, w7); vb1 = vec_add(vb1, va1);
        }
        for (; i + 16 <= n; i += 16) {
            __vector unsigned int w = vec_ld(0, (const unsigned int *)(p + i));
            va0 = vec_add(va0, w); vb0 = vec_add(vb0, va0);
        }
        va0 = vec_xor(va0, vec_rl(va1, (__vector unsigned int){ 5, 11, 17, 23 }));
        vb0 = vec_add(vb0, vec_rl(vb1, (__vector unsigned int){ 7, 13, 19, 29 }));
        vec_st(va0, 0, ta);
        vec_st(vb0, 0, tb);
        a0 = ta[0]; a1 = ta[1]; a2 = ta[2]; a3 = ta[3];
        b0 = tb[0]; b1 = tb[1]; b2 = tb[2]; b3 = tb[3];
    }
    for (; i < n; i++) {
        a0 += p[i]; b0 += a0;
    }
#else
    uint32_t w[4];
    /* The Xenon is in order and its own prefetcher does little: a plain loop
     * waits out each 128-byte line's miss (~400 MB/s on 4 MB). dcbt 1 KB ahead. */
    for (; i + 128 <= n; i += 128) {
        size_t j;
        __builtin_prefetch(p + i + 1024);
        for (j = 0; j < 128; j += 16) {
            memcpy(w, p + i + j, 16);
            a0 += w[0]; b0 += a0;
            a1 += w[1]; b1 += a1;
            a2 += w[2]; b2 += a2;
            a3 += w[3]; b3 += a3;
        }
    }
    for (; i + 16 <= n; i += 16) {
        memcpy(w, p + i, 16);
        a0 += w[0]; b0 += a0;
        a1 += w[1]; b1 += a1;
        a2 += w[2]; b2 += a2;
        a3 += w[3]; b3 += a3;
    }
    for (; i < n; i++) {
        a0 += p[i]; b0 += a0;
    }
#endif
    return ((uint64_t)(a0 ^ (a1 << 7 | a1 >> 25) ^ (a2 << 13 | a2 >> 19) ^ (a3 << 21 | a3 >> 11)) << 32)
         ^ (uint64_t)(b0 + (b1 << 3 | b1 >> 29) + (b2 << 11 | b2 >> 21) + (b3 << 17 | b3 >> 15));
}

static uint64_t hash_bytes(const uint8_t *p, size_t n)
{
#if defined(__XSDK__)
    return hash_bytes_fl(p, n);
#else
    (void)hash_bytes_fl;
    return hash_bytes_mul(p, n);
#endif
}

/* RECOMP_HASH_BENCH=1: once, time both hashes over 4 MB (the console's cost) */
static void hash_bench_once(void)
{
    static int done;
    const char *e;
    uint8_t *buf;
    double t0, t1, t2;
    uint64_t h1 = 0, h2 = 0;
    int r;
    if (done) return;
    done = 1;
    e = getenv("RECOMP_HASH_BENCH");
    if (!e || !atoi(e)) return;
    buf = malloc(4u << 20);
    if (!buf) return;
    for (r = 0; r < (4 << 20); r++) buf[r] = (uint8_t)(r * 2654435761u >> 13);
    t0 = vt_now();
    for (r = 0; r < 8; r++) h1 ^= hash_bytes_mul(buf, 4u << 20);
    t1 = vt_now();
    for (r = 0; r < 8; r++) h2 ^= hash_bytes_fl(buf, 4u << 20);
    t2 = vt_now();
    fprintf(stderr, "[hash-bench] 4 MB: multiply chain %.2f ms, fletcher lanes %.2f ms (%llx %llx)\n",
            (t1 - t0) * 1e3 / 8, (t2 - t1) * 1e3 / 8, (unsigned long long)h1, (unsigned long long)h2);
    free(buf);
}

/* A texture that is one of the surfaces drawn here -- same memory, pitch and
 * a linear format with the same texels -- comes from the surface image, on
 * the GPU, rather than through guest memory: a readback, a CPU decode and an
 * upload of the whole frame, every frame, for the dashboard's own resolve.
 * NULL when `t` is no surface. */
static VkImageView surface_as_texture(const Nv2aTexture *t)
{
    int i;

    for (i = 0; i < V.nsurfs; i++) {
        Surf *s = &V.surfs[i];
        VkImageCopy c;
        /* Linear A8R8G8B8 / X8R8G8B8 / R5G6B5, or their swizzled forms
         * (0x06 / 0x07 / 0x05): a swizzled render target -- one title's
         * water reflection -- read through guest memory came back as the
         * linear write-back decoded as swizzled, scrambled blocks. The
         * surface's own image has no layout to get wrong. Addresses are
         * compared physical: surfaces are set physical, textures through
         * the 0x80000000 mirror. */
        int swz = t->color == 0x06 || t->color == 0x07 || t->color == 0x05;
        int ok32 = s->bpp == 4 && (t->color == 0x12 || t->color == 0x1E
                                   || t->color == 0x06 || t->color == 0x07);
        int ok16 = s->fmt == VK_FORMAT_R5G6B5_UNORM_PACK16
                   && (t->color == 0x11 || t->color == 0x05);

        if ((s->va & 0x0FFFFFFFu) != (t->offset & 0x0FFFFFFFu)
            || (!swz && s->pitch != t->pitch) || !(ok32 || ok16)
            || t->width > s->w || t->height > s->h)
            continue;
        if (swz && (t->width != s->w || t->height != s->h))
            continue;
        surf_refresh(s);
        if (s->copy_img && (s->copy_w != t->width || s->copy_h != t->height)) {
            end_pass();
            if (!sync() || !begin_cmd())
                return V.white_view;
            destroy_copy(s);
        }
        if (!s->copy_img) {
            VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            if (!make_image(t->width * s->sc, t->height * s->sc, s->fmt,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            &s->copy_img, &s->copy_mem)
             || !make_view(s->copy_img, s->fmt, VK_IMAGE_ASPECT_COLOR_BIT, &s->copy_view))
                return V.white_view;
            vi.image = s->copy_img;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = s->fmt;
            vi.components.a = VK_COMPONENT_SWIZZLE_ONE;
            vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            vi.subresourceRange.levelCount = 1;
            vi.subresourceRange.layerCount = 1;
            if (vkCreateImageView(V.dev, &vi, NULL, &s->copy_view_x) != VK_SUCCESS)
                return V.white_view;
            s->copy_w = t->width;
            s->copy_h = t->height;
            s->copy_ver = s->ver - 1;          /* stale: copy below */
            end_pass();
            barrier(s->copy_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, VK_ACCESS_SHADER_READ_BIT);
        }
        if (s->copy_ver != s->ver) {
            end_pass();
            barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            barrier(s->copy_img, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            memset(&c, 0, sizeof c);
            c.srcSubresource.aspectMask = c.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            c.srcSubresource.layerCount = c.dstSubresource.layerCount = 1;
            c.extent.width = t->width * s->sc;
            c.extent.height = t->height * s->sc;
            c.extent.depth = 1;
#if defined(__XSDK__)
            /* vulkan4xenon runs vkCmdCopyImage on the CPU (full GPU idle wait +
             * 80 MB/s uncached WC download + re-tile), while vkCmdBlitImage on
             * 8-bit 2D images > 16x16 runs asynchronously on the Xenos GPU. */
            if ((s->fmt == VK_FORMAT_B8G8R8A8_UNORM || s->fmt == VK_FORMAT_R8G8B8A8_UNORM)
                && c.extent.width > 16 && c.extent.height > 16) {
                VkImageBlit bl;
                memset(&bl, 0, sizeof bl);
                bl.srcSubresource.aspectMask = bl.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                bl.srcSubresource.layerCount = bl.dstSubresource.layerCount = 1;
                bl.srcOffsets[1].x = bl.dstOffsets[1].x = (int32_t)c.extent.width;
                bl.srcOffsets[1].y = bl.dstOffsets[1].y = (int32_t)c.extent.height;
                bl.srcOffsets[1].z = bl.dstOffsets[1].z = 1;
                vkCmdBlitImage(V.cmd, s->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               s->copy_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &bl, VK_FILTER_NEAREST);
            } else
#endif
            vkCmdCopyImage(V.cmd, s->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           s->copy_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
            barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            barrier(s->copy_img, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            s->copy_ver = s->ver;
            V.surf_copies++;
        }
        return t->color == 0x1E || t->color == 0x07 ? s->copy_view_x : s->copy_view;
    }
    return VK_NULL_HANDLE;
}

/* NV097 depth formats: SZ/LU X8_Y24 fixed and float, Y16 fixed and float. */
static int tex_is_depth(uint32_t fmt)
{
    return fmt >= 0x2A && fmt <= 0x31;
}

static int tex_is_d24(uint32_t fmt)
{
    return fmt == 0x2A || fmt == 0x2B || fmt == 0x2E || fmt == 0x2F;
}

/* A depth-format texture over a depth buffer drawn here: a shadow map. The
 * depth buffer lives only on the GPU, so guest memory holds nothing to
 * decode; the texture is a copy of the buffer's depth aspect. NULL when no
 * depth buffer is at that address. */
/* The up-to-date copy of the depth buffer under `t`: its index, -1 when no
 * depth buffer is there, -2 when the copy could not be made. */
static int zsurf_copy(const Nv2aTexture *t)
{
    const VkImageAspectFlags ds = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    int i;

    for (i = 0; i < V.nzsurfs; i++) {
        ZSurf *z = &V.zsurfs[i];
        VkImageCopy c;

        if ((z->va & 0x0FFFFFFFu) != (t->offset & 0x0FFFFFFFu)
            || t->width > z->w || t->height > z->h)
            continue;
        if (z->copy_img && (z->copy_w != t->width || z->copy_h != t->height)) {
            end_pass();
            if (!sync() || !begin_cmd())
                return -2;
            destroy_zcopy(z);
        }
        if (!z->copy_img) {
            if (!make_image(t->width * z->sc, t->height * z->sc, V.zfmt,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            &z->copy_img, &z->copy_mem)
             || !make_view(z->copy_img, V.zfmt, VK_IMAGE_ASPECT_DEPTH_BIT, &z->copy_view))
                return -2;
            if (!make_view(z->copy_img, V.zfmt, VK_IMAGE_ASPECT_STENCIL_BIT, &z->copy_sview))
                z->copy_sview = VK_NULL_HANDLE;
            z->copy_w = t->width;
            z->copy_h = t->height;
            z->copy_ver = z->ver - 1;
            end_pass();
            barrier(z->copy_img, ds, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, VK_ACCESS_SHADER_READ_BIT);
        }
        if (z->copy_ver != z->ver) {
            end_pass();
            barrier(z->img, ds, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            barrier(z->copy_img, ds, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            {
                /* Depth and stencil: a colour read of the buffer wants both. */
                VkImageCopy cc[2];
                memset(&c, 0, sizeof c);
                c.srcSubresource.aspectMask = c.dstSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                c.srcSubresource.layerCount = c.dstSubresource.layerCount = 1;
                c.extent.width = t->width * z->sc;
                c.extent.height = t->height * z->sc;
                c.extent.depth = 1;
                cc[0] = cc[1] = c;
                cc[1].srcSubresource.aspectMask = cc[1].dstSubresource.aspectMask
                    = VK_IMAGE_ASPECT_STENCIL_BIT;
                vkCmdCopyImage(V.cmd, z->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               z->copy_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 2, cc);
            }
            barrier(z->img, ds, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            barrier(z->copy_img, ds, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            z->copy_ver = z->ver;
            V.surf_copies++;
        }
        return i;
    }
    return -1;
}

/* A depth-format texture over a depth buffer drawn here: a shadow map. */
static VkImageView zsurf_as_texture(const Nv2aTexture *t)
{
    int i = zsurf_copy(t);
    return i == -2 ? V.white_view : i < 0 ? VK_NULL_HANDLE : V.zsurfs[i].copy_view;
}

static const char s_pack_src[] =
    "#version 450\n"
    "layout(local_size_x = 8, local_size_y = 8) in;\n"
    "layout(set = 0, binding = 0) uniform sampler2D zd;\n"
    "layout(set = 0, binding = 1) uniform usampler2D zs;\n"
    "layout(set = 0, binding = 2, rgba8) uniform writeonly image2D outi;\n"
    "layout(push_constant) uniform P { ivec4 p; } pc;   /* sc, format, w, h */\n"
    "void main() {\n"
    "    ivec2 g = ivec2(gl_GlobalInvocationID.xy);\n"
    "    if (g.x >= pc.p.z || g.y >= pc.p.w) return;\n"
    "    ivec2 at = g * pc.p.x;\n"
    "    uint d = uint(clamp(texelFetch(zd, at, 0).r, 0.0, 1.0) * 16777215.0 + 0.5);\n"
    "    uint w = (d << 8) | (texelFetch(zs, at, 0).r & 0xFFu);\n"
    "    uvec4 b = uvec4(w >> 24, (w >> 16) & 0xFFu, (w >> 8) & 0xFFu, w & 0xFFu);\n"
    "    vec4 o;   /* r g b a, as the CPU decoder reads the dword */\n"
    "    int f = pc.p.y;\n"
    "    if (f == 0x41)      o = vec4(b.x, b.y, b.z, b.w);   /* R8G8B8A8 */\n"
    "    else if (f == 0x40) o = vec4(b.z, b.y, b.x, b.w);   /* B8G8R8A8 */\n"
    "    else if (f == 0x3F) o = vec4(b.w, b.z, b.y, b.x);   /* A8B8G8R8 */\n"
    "    else if (f == 0x1E) o = vec4(b.y, b.z, b.w, 255.0); /* X8R8G8B8 */\n"
    "    else                o = vec4(b.y, b.z, b.w, b.x);   /* A8R8G8B8 */\n"
    "    imageStore(outi, g, o / 255.0);\n"
    "}\n";

static int pack_init(void)
{
    VkDescriptorSetLayoutBinding bd[3];
    VkDescriptorSetLayoutCreateInfo lci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 16 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    VkDescriptorPoolSize ps[2];
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    VkSamplerCreateInfo sci = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    VkFormatProperties fp;
    size_t n = 0;
    uint32_t *words;
    VkShaderModuleCreateInfo mci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    VkShaderModule m = VK_NULL_HANDLE;
    int i;

    if (V.pk_state)
        return V.pk_state > 0;
    V.pk_state = -1;
    vkGetPhysicalDeviceFormatProperties(V.phys, VK_FORMAT_R8G8B8A8_UNORM, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
        return 0;
    memset(bd, 0, sizeof bd);
    for (i = 0; i < 3; i++) {
        bd[i].binding = i;
        bd[i].descriptorCount = 1;
        bd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bd[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                     : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    lci.bindingCount = 3;
    lci.pBindings = bd;
    if (vkCreateDescriptorSetLayout(V.dev, &lci, NULL, &V.pk_dsl) != VK_SUCCESS)
        return 0;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &V.pk_dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(V.dev, &pli, NULL, &V.pk_layout) != VK_SUCCESS)
        return 0;
    words = nv2a_vk_compile(s_pack_src, 2, &n);
    if (!words)
        return 0;
    mci.codeSize = n * 4;
    mci.pCode = words;
    i = vkCreateShaderModule(V.dev, &mci, NULL, &m) == VK_SUCCESS;
    free(words);
    if (!i)
        return 0;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = m;
    ci.stage.pName = "main";
    ci.layout = V.pk_layout;
    i = vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &V.pk_pipe) == VK_SUCCESS;
    vkDestroyShaderModule(V.dev, m, NULL);
    if (!i)
        return 0;
    ps[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    ps[0].descriptorCount = MAX_ZSURFS * 2;
    ps[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    ps[1].descriptorCount = MAX_ZSURFS;
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = MAX_ZSURFS;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = ps;
    if (vkCreateDescriptorPool(V.dev, &dpi, NULL, &V.pk_pool) != VK_SUCCESS)
        return 0;
    sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(V.dev, &sci, NULL, &V.pk_samp) != VK_SUCCESS)
        return 0;
    V.pk_state = 1;
    return 1;
}

/* A 32-bit colour-format texture over a depth buffer drawn here: the title
 * reads the depth buffer's bytes (Z24S8, depth in the top 24 bits, stencil
 * in the bottom 8) as colour -- a depth-of-field or depth glow pass. Guest
 * memory never sees the depth buffer, so the bytes are made on the GPU from
 * its copy. NULL when no depth buffer is there or the pass is unavailable. */
static VkImageView zsurf_as_color(const Nv2aTexture *t)
{
    ZSurf *z;
    int i, k, fmt = (int)t->color;

    if (fmt != 0x12 && fmt != 0x1E && fmt != 0x3F && fmt != 0x40 && fmt != 0x41)
        return VK_NULL_HANDLE;
    for (i = 0; i < V.nzsurfs; i++)
        if ((V.zsurfs[i].va & 0x0FFFFFFFu) == (t->offset & 0x0FFFFFFFu)
            && V.zsurfs[i].w >= t->width && V.zsurfs[i].h >= t->height)
            break;
    if (i == V.nzsurfs || !V.zsurfs[i].ver || t->pitch != V.zsurfs[i].w * 4u)
        return VK_NULL_HANDLE;
    /* The memory may since have been a colour target: it holds what was
     * written last. (Halo 2's loading screen copies the frame over its menus'
     * depth buffer to blur it, and read back depth: a yellow-green screen.) */
    for (k = 0; k < V.nsurfs; k++)
        if ((V.surfs[k].va & 0x0FFFFFFFu) == (t->offset & 0x0FFFFFFFu)
            && V.surfs[k].bpp == 4 && V.surfs[k].wrote > V.zsurfs[i].wrote)
            return VK_NULL_HANDLE;
    if (!pack_init())
        return VK_NULL_HANDLE;
    i = zsurf_copy(t);
    if (i < 0)
        return i == -2 ? V.white_view : VK_NULL_HANDLE;
    z = &V.zsurfs[i];
    if (!z->copy_sview)
        return VK_NULL_HANDLE;
    if (z->pk_img && (z->pk_w != t->width || z->pk_h != t->height)) {
        end_pass();
        if (!sync() || !begin_cmd())
            return V.white_view;
        if (z->pk_set)
            vkFreeDescriptorSets(V.dev, V.pk_pool, 1, &z->pk_set);
        vkDestroyImageView(V.dev, z->pk_view, NULL);
        vkDestroyImage(V.dev, z->pk_img, NULL);
        vkFreeMemory(V.dev, z->pk_mem, NULL);
        z->pk_img = VK_NULL_HANDLE;
        z->pk_set = VK_NULL_HANDLE;
    }
    if (!z->pk_img) {
        VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        VkDescriptorImageInfo ii[3];
        VkWriteDescriptorSet w[3];
        int k;

        if (!make_image(t->width, t->height, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        &z->pk_img, &z->pk_mem)
         || !make_view(z->pk_img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                       &z->pk_view))
            return V.white_view;
        ai.descriptorPool = V.pk_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &V.pk_dsl;
        if (vkAllocateDescriptorSets(V.dev, &ai, &z->pk_set) != VK_SUCCESS) {
            z->pk_set = VK_NULL_HANDLE;
            return V.white_view;
        }
        ii[0].sampler = ii[1].sampler = V.pk_samp;
        ii[0].imageView = z->copy_view;
        ii[1].imageView = z->copy_sview;
        ii[0].imageLayout = ii[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ii[2].sampler = VK_NULL_HANDLE;
        ii[2].imageView = z->pk_view;
        ii[2].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        memset(w, 0, sizeof w);
        for (k = 0; k < 3; k++) {
            w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[k].dstSet = z->pk_set;
            w[k].dstBinding = k;
            w[k].descriptorCount = 1;
            w[k].descriptorType = k < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                        : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[k].pImageInfo = &ii[k];
        }
        vkUpdateDescriptorSets(V.dev, 3, w, 0, NULL);
        z->pk_w = t->width;
        z->pk_h = t->height;
        z->pk_ver = z->copy_ver - 1;
        end_pass();
        barrier(z->pk_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, VK_ACCESS_SHADER_READ_BIT);
    }
    if (z->pk_ver != z->copy_ver || z->pk_fmt != (uint32_t)fmt) {
        int32_t pc[4];
        pc[0] = (int32_t)z->sc;
        pc[1] = fmt;
        pc[2] = (int32_t)t->width;
        pc[3] = (int32_t)t->height;
        end_pass();
        barrier(z->pk_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(V.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, V.pk_pipe);
        vkCmdBindDescriptorSets(V.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, V.pk_layout, 0, 1,
                                &z->pk_set, 0, NULL);
        vkCmdPushConstants(V.cmd, V.pk_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
        vkCmdDispatch(V.cmd, (t->width + 7) / 8, (t->height + 7) / 8, 1);
        barrier(z->pk_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT);
        z->pk_ver = z->copy_ver;
        z->pk_fmt = (uint32_t)fmt;
        V.surf_copies++;
    }
    return z->pk_view;
}

/* The image view for texture `t`, decoded and uploaded when its guest
 * memory has changed (checked once per sync epoch). */
static uint32_t tex_ht_hash(uint32_t offset, uint32_t w, uint32_t h,
                            uint32_t color, uint32_t palette, uint32_t cube)
{
    uint32_t k = offset ^ (offset >> 12) ^ (w * 0x9e3779b1u) ^ (h * 0x85ebca77u)
               ^ (color * 0xc2b2ae3du) ^ palette ^ (cube << 20);
    k ^= k >> 16;
    return k & 4095u;
}

static void tex_ht_insert(int idx)
{
    const Tex *c = &V.texs[idx];
    uint32_t s = tex_ht_hash(c->offset, c->w, c->h, c->color, c->palette, c->cube);
    while (V.tex_ht[s])
        s = (s + 1u) & 4095u;
    V.tex_ht[s] = (int16_t)(idx + 1);
}

static void tex_ht_rebuild(void)
{
    int i;
    memset(V.tex_ht, 0, sizeof V.tex_ht);
    for (i = 0; i < V.ntexs; i++)
        tex_ht_insert(i);
}

/* A texture the decoder can't read is drawn as solid white (tinted by the
 * draw's colour, a flat block): say which format, once each. */
static void tex_undecodable(const Nv2aTexture *t)
{
    static uint32_t told[8];
    uint32_t c = t->color & 0xFF;
    if (told[c >> 5] >> (c & 31) & 1)
        return;
    told[c >> 5] |= 1u << (c & 31);
    fprintf(stderr, "[nv2a-vk] texture %08X %ux%u fmt 0x%02X can't be decoded: drawn white\n",
            t->offset, t->width, t->height, c);
}

/* The checks of this epoch hold until the title is told the GPU is done with
 * its memory (a semaphore release or D3D's kick marker). It may then rewrite
 * a texture it has drawn with: Crimson Skies writes every label of a menu into
 * one texture in turn, and all of them showed the first one's text.
 * RECOMP_VK_TEX_RECHECK=0: once per epoch only. */
static uint32_t tex_release_gen(void)
{
#if defined(__XSDK__) || defined(__ORBIS__)
    return 0;           /* the back end runs behind the walker there */
#else
    extern uint32_t g_nv2a_release_gen;
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("RECOMP_VK_TEX_RECHECK");
        on = !(e && e[0] == '0');
    }
    return on ? g_nv2a_release_gen : 0;
#endif
}

static VkImageView get_tex(const Nv2aTexture *t)
{
    uint32_t bytes, i;
    uint32_t cube = t->cube ? 1u : 0u, layers = cube ? 6u : 1u;
    uint32_t face;
    Tex *x = NULL;
    uint64_t h;
    uint32_t slot;

#if defined(__XSDK__)
    if (!t->width || !t->height || t->width > 4096 || t->height > 4096)
        return V.white_view;
    slot = tex_ht_hash(t->offset, t->width, t->height, t->color, t->palette, cube);
    while (V.tex_ht[slot]) {
        Tex *c = &V.texs[V.tex_ht[slot] - 1];
        if (c->offset == t->offset && c->w == t->width && c->h == t->height
            && c->pitch == t->pitch && c->color == t->color
            && c->palette == t->palette && c->cube == cube) {
            x = c;
            break;
        }
        slot = (slot + 1u) & 4095u;
    }
    if (x && x->epoch == V.epoch && x->non_surf_gen && x->non_surf_gen == V.surf_list_gen) {
        x->last_used = V.epoch;
        return x->view;
    }
#endif
    bytes = nv2a_backend_texture_bytes(t);
    face = cube ? nv2a_backend_texture_face_bytes(t) : 0u;

    if (cube)
        bytes += face * 5u;

    if (!t->width || !t->height || t->width > 4096 || t->height > 4096
        || !bytes || !nv2a_backend_guest_span_ok(t->offset, bytes))
        return V.white_view;
    if (!cube) {
        VkImageView v = tex_is_depth(t->color) ? zsurf_as_texture(t) : zsurf_as_color(t);
        if (!v && !tex_is_depth(t->color))
            v = surface_as_texture(t);
        if (v)
            return v;
    }
#if !defined(__XSDK__)
    slot = tex_ht_hash(t->offset, t->width, t->height, t->color, t->palette, cube);
    while (V.tex_ht[slot]) {
        Tex *c = &V.texs[V.tex_ht[slot] - 1];
        if (c->offset == t->offset && c->w == t->width && c->h == t->height
            && c->pitch == t->pitch && c->color == t->color
            && c->palette == t->palette && c->cube == cube) {
            x = c;
            break;
        }
        slot = (slot + 1u) & 4095u;
    }
#endif
    if (x && x->epoch == V.epoch && x->release == tex_release_gen()) {
        x->last_used = V.epoch;
#if defined(__XSDK__)
        if (V.surf_list_gen) {
            int si2, alias = 0;
            for (si2 = 0; si2 < V.nsurfs && !alias; si2++)
                if (V.surfs[si2].va == t->offset) alias = 1;
            for (si2 = 0; si2 < V.nzsurfs && !alias; si2++)
                if (V.zsurfs[si2].va == t->offset) alias = 1;
            if (!alias)
                x->non_surf_gen = V.surf_list_gen;
        }
#endif
        return x->view;
    }
    if (!flush_overlapping(t->offset, bytes))
        return V.white_view;
    hash_bench_once();
    {
        VT0K(VT_TEXHASH);
        h = hash_bytes(guest(t->offset), bytes);
        VT_ADD(VT_TEXHASH);
    }
    /* A P8 texture is its indices and its CLUT: a title that rewrites only
     * the palette (a fade, a recoloured font) changes what it looks like. */
    if (t->palette && nv2a_backend_guest_span_ok(t->palette, 1024))
        h ^= hash_bytes(guest(t->palette), 1024) * 0x9E3779B97F4A7C15ull;
    if (x && x->hash == h) {
        x->release = tex_release_gen();
        x->epoch = x->last_used = V.epoch;
        return x->view;
    }
    if (!x) {
        int evicted = 0;
        if (V.ntexs == MAX_TEXS) {
            /* Evict the least recently used. Nothing in flight uses it: the
             * last sync waited for the GPU, and this epoch has not drawn
             * with a texture older than the epoch it was last used in. */
            uint32_t old = 0;
            for (i = 1; i < MAX_TEXS; i++)
                if (V.texs[i].last_used < V.texs[old].last_used)
                    old = i;
            if (V.texs[old].last_used == V.epoch)
                return V.white_view;
            x = &V.texs[old];
            vkDestroyImageView(V.dev, x->view, NULL);
            vkDestroyImage(V.dev, x->img, NULL);
#if defined(__XSDK__)
            tex_slab_free(x);
#else
            vkFreeMemory(V.dev, x->mem, NULL);
#endif
            evicted = 1;
        } else {
            x = &V.texs[V.ntexs++];
        }
        memset(x, 0, sizeof *x);
        x->offset = t->offset;
        x->w = t->width;
        x->h = t->height;
        x->pitch = t->pitch;
        x->color = t->color;
        x->palette = t->palette;
        x->cube = cube;
#if defined(__XSDK__)
        if (!tex_alloc_bind_image(x, x->w, x->h, layers,
                                  cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0)
         || !(cube ? make_view_cube(x->img, VK_FORMAT_B8G8R8A8_UNORM, &x->view)
                   : make_view(x->img, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                               &x->view))) {
            if (x->img) {
                vkDestroyImage(V.dev, x->img, NULL);
                x->img = VK_NULL_HANDLE;
            }
            tex_slab_free(x);
            if (!evicted)
                V.ntexs--;
            else
                tex_ht_rebuild();
            return V.white_view;
        }
#else
        if (!make_image_ex(x->w, x->h, VK_FORMAT_B8G8R8A8_UNORM,
                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           layers, cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
                           &x->img, &x->mem)
         || !(cube ? make_view_cube(x->img, VK_FORMAT_B8G8R8A8_UNORM, &x->view)
                   : make_view(x->img, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                               &x->view))) {
            if (!evicted)
                V.ntexs--;
            else
                tex_ht_rebuild();
            return V.white_view;
        }
#endif
        x->epoch = (uint32_t)-1;
        if (evicted)
            tex_ht_rebuild();
        else
            tex_ht_insert((int)(x - V.texs));
    }
    {
        size_t n = (size_t)x->w * x->h * layers, fn = (size_t)x->w * x->h;
        VkDeviceSize off;
        uint8_t *dst;
        VkBufferImageCopy c;
        VkImageLayout from = x->hash || x->epoch != (uint32_t)-1
                           ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                           : VK_IMAGE_LAYOUT_UNDEFINED;
        uint8_t le[6];                  /* layer i decoded as image bytes already */

#if defined(__XSDK__)
        VT0K(VT_DECODE);
        end_pass();
        /* Xenos hardware drawn_upload (vulkan4xenon command_buffer.c) takes
         * 4 KB-aligned GPU write-combined buffers for 2D 32-bit textures whose
         * width is a multiple of 32 and dimensions exceed 16 and fit in eDRAM. */
        int use_gpu_up = (layers == 1 && x->w > 16 && x->h > 16
                          && (x->w & 31u) == 0 && fn <= (1024u * 1024u));
        Ring *up_ring = use_gpu_up ? &V.up_stage : &V.stage;
        VkDeviceSize up_align = use_gpu_up ? 4096 : 256;
        dst = ring_take(up_ring, n * 4, up_align, &off);
        if (!dst) {
            if (!sync() || !begin_cmd())
                return V.white_view;
            dst = ring_take(up_ring, n * 4, up_align, &off);
            if (!dst)
                return V.white_view;
        }
        for (i = 0; i < layers; i++) {
            Nv2aTexture f = *t;
            uint32_t *d = (uint32_t *)dst + i * fn;
            f.offset = t->offset + i * face;
            f.cube = 0;
            le[i] = (uint8_t)nv2a_backend_decode_texture_le(&f, (uint8_t *)d);
            if (le[i])
                continue;
            /* Never read back from write-combined GPU memory: decode + bswap32
             * in cached scratch V.decode, then stream-copy into up_ring. */
            if (use_gpu_up) {
                if (V.decode_cap < fn) {
                    uint32_t *nb = (uint32_t *)realloc(V.decode, fn * 4);
                    if (!nb)
                        return V.white_view;
                    V.decode = nb;
                    V.decode_cap = fn;
                }
                if (!nv2a_backend_decode_texture(&f, V.decode)) {
                    size_t k;
                    tex_undecodable(&f);
                    for (k = 0; k < fn; k++)
                        d[k] = 0xFFFFFFFFu;
                    continue;
                }
                {
                    size_t k;
                    for (k = 0; k < fn; k++)
                        V.decode[k] = __builtin_bswap32(V.decode[k]);
                }
                memcpy(d, V.decode, fn * 4);
            } else {
                if (!nv2a_backend_decode_texture(&f, d)) {
                    size_t k;
                    tex_undecodable(&f);
                    for (k = 0; k < fn; k++)
                        d[k] = 0xFFFFFFFFu;
                    continue;
                }
                {
                    size_t k;
                    for (k = 0; k < fn; k++)
                        d[k] = __builtin_bswap32(d[k]);
                }
            }
        }
        memset(&c, 0, sizeof c);
        c.bufferOffset = off;
        c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        c.imageSubresource.layerCount = layers;
        c.imageExtent.width = x->w;
        c.imageExtent.height = x->h;
        c.imageExtent.depth = 1;
        barrier(x->img, VK_IMAGE_ASPECT_COLOR_BIT, from,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBufferToImage(V.cmd, up_ring->buf, x->img,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
#else
        if (n > V.decode_cap) {
            free(V.decode);
            V.decode = (uint32_t *)malloc(n * 4);
            V.decode_cap = V.decode ? n : 0;
            if (!V.decode)
                return V.white_view;
        }
        VT0K(VT_DECODE);
        for (i = 0; i < layers; i++) {
            Nv2aTexture f = *t;
            f.offset = t->offset + i * face;
            f.cube = 0;
            le[i] = (uint8_t)nv2a_backend_decode_texture_le(&f, (uint8_t *)(V.decode + i * fn));
            if (le[i])
                continue;
            if (!nv2a_backend_decode_texture(&f, V.decode + i * fn)) {
                size_t k;
                for (k = 0; k < fn; k++)
                    V.decode[i * fn + k] = 0xFFFFFFFFu;
            }
        }
        end_pass();
        dst = ring_take(&V.stage, n * 4, 256, &off);
        if (!dst) {
            if (!sync() || !begin_cmd())
                return V.white_view;
            dst = ring_take(&V.stage, n * 4, 256, &off);
            if (!dst)
                return V.white_view;
        }
        /* Decoded texels are host-order 0xAARRGGBB words; the image is
         * B8G8R8A8, which is their little-endian bytes. */
        for (i = 0; i < layers; i++) {
            uint32_t *d = (uint32_t *)dst + i * fn;
            const uint32_t *sx = V.decode + i * fn;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            if (!le[i]) {
                size_t k;
                for (k = 0; k < fn; k++)
                    d[k] = __builtin_bswap32(sx[k]);
                continue;
            }
#endif
            memcpy(d, sx, fn * 4);
        }
        memset(&c, 0, sizeof c);
        c.bufferOffset = off;
        c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        c.imageSubresource.layerCount = layers;
        c.imageExtent.width = x->w;
        c.imageExtent.height = x->h;
        c.imageExtent.depth = 1;
        barrier(x->img, VK_IMAGE_ASPECT_COLOR_BIT, from,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBufferToImage(V.cmd, V.stage.buf, x->img,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
#endif
        barrier(x->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT);
        V.tex_uploads++;
        VT_ADD(VT_DECODE);
        static int tex_log = -1;
        if (tex_log < 0)
            tex_log = getenv("RECOMP_VK_TEX_LOG") != NULL;
        if (tex_log)
            fprintf(stderr, "[nv2a-vk] texture %08X %ux%u pitch %u fmt 0x%02X epoch %u\n",
                    t->offset, t->width, t->height, t->pitch, t->color, V.epoch);
    }
    x->hash = h;
    x->release = tex_release_gen();
    x->epoch = x->last_used = V.epoch;
    return x->view;
}

static VkSamplerAddressMode addr_mode(uint32_t a)
{
    static int force = -1;
    if (force < 0) {        /* RECOMP_VK_ADDR_FORCE=n: every axis mode n (a test) */
        const char *e = getenv("RECOMP_VK_ADDR_FORCE");
        force = e ? atoi(e) : 0;
    }
    if (force)
        a = (uint32_t)force;
    switch (a) {
    case 1:  return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case 2:  return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case 4:  return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

static VkSampler get_sampler(const Nv2aTexture *t)
{
    uint32_t mag = t ? (t->filter >> 24) & 0xF : 0, min = t ? (t->filter >> 16) & 0xFF : 0;
    /* Depth is compared texel by texel, never blended between texels. */
    uint32_t linear = (mag == 2 || min == 2 || min == 4 || min == 6)
                    && !(t && tex_is_depth(t->color));
    uint32_t key = (t ? (t->addr_u & 0xF) | (t->addr_v & 0xF) << 4 : 0x33) | linear << 8;
    VkSamplerCreateInfo ci = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    int i;

    for (i = 0; i < V.nsamps; i++)
        if (V.samps[i].key == key)
            return V.samps[i].s;
    if (V.nsamps == MAX_SAMPLERS)
        return V.samps[0].s;
    ci.magFilter = ci.minFilter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    ci.addressModeU = addr_mode(key & 0xF);
    ci.addressModeV = addr_mode((key >> 4) & 0xF);
    ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    ci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    ci.maxLod = 0.0f;
    if (linear && V.aniso > 1.0f) {
        ci.anisotropyEnable = VK_TRUE;
        ci.maxAnisotropy = V.aniso;
    }
    if (vkCreateSampler(V.dev, &ci, NULL, &V.samps[i].s) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    V.samps[i].key = key;
    V.nsamps++;
    return V.samps[i].s;
}

/* ---- pipelines --------------------------------------------------------- */

static int get_shader(const Nv2aVkShaderKey *k)
{
    int i;
    char *src;
    uint32_t sslot;
#if defined(__XSDK__)
    static Nv2aVkShaderKey s_last_sk;
    static int s_last_idx = -1;
    if (s_last_idx >= 0 && s_last_idx < V.nshaders && !memcmp(&s_last_sk, k, sizeof *k))
        return s_last_idx;
#endif
    {
        const uint32_t *w = (const uint32_t *)k;
        uint32_t h = 2166136261u;
        for (i = 0; i < (int)(sizeof *k / 4); i++)
            h = (h ^ w[i]) * 16777619u;
        sslot = (h ^ (h >> 10)) & 1023u;
    }
    while (V.shader_ht[sslot]) {
        int idx = V.shader_ht[sslot] - 1;
        if (!memcmp(&V.shaders[idx].key, k, sizeof *k)) {
#if defined(__XSDK__)
            s_last_sk = *k;
            s_last_idx = idx;
#endif
            return idx;
        }
        sslot = (sslot + 1u) & 1023u;
    }
    if (V.nshaders == MAX_SHADERS)
        return -1;
    i = V.nshaders;
    src = nv2a_vk_gen_fragment(k);
    if (!src)
        return -1;
    if (getenv("RECOMP_VK_SHADER_DUMP"))
        fprintf(stderr, "[nv2a-vk] shader %d:\n%s\n", V.nshaders, src);
    V.shaders[i].mod = make_module(src, 1);
    free(src);
    if (!V.shaders[i].mod)
        return -1;
    V.shaders[i].key = *k;
    V.shader_ht[sslot] = (int16_t)(i + 1);
    V.nshaders++;
    return i;
}

static VkBlendFactor blend_factor(uint32_t f)
{
    switch (f) {
    case 0x0000: return VK_BLEND_FACTOR_ZERO;
    case 0x0001: return VK_BLEND_FACTOR_ONE;
    case 0x0300: return VK_BLEND_FACTOR_SRC_COLOR;
    case 0x0301: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 0x0302: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 0x0303: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 0x0304: return VK_BLEND_FACTOR_DST_ALPHA;
    case 0x0305: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 0x0306: return VK_BLEND_FACTOR_DST_COLOR;
    case 0x0307: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 0x0308: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 0x8001: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 0x8002: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 0x8003: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 0x8004: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    default:     return VK_BLEND_FACTOR_ONE;
    }
}

static VkBlendOp blend_op(uint32_t e)
{
    switch (e) {
    case 0x800A: return VK_BLEND_OP_SUBTRACT;
    case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case 0x8007: return VK_BLEND_OP_MIN;
    case 0x8008: return VK_BLEND_OP_MAX;
    default:     return VK_BLEND_OP_ADD;
    }
}

static VkCompareOp compare_op(uint32_t f)
{
    switch (f) {
    case 0x200: return VK_COMPARE_OP_NEVER;
    case 0x201: return VK_COMPARE_OP_LESS;
    case 0x202: return VK_COMPARE_OP_EQUAL;
    case 0x203: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case 0x204: return VK_COMPARE_OP_GREATER;
    case 0x205: return VK_COMPARE_OP_NOT_EQUAL;
    case 0x206: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    default:    return VK_COMPARE_OP_ALWAYS;
    }
}

static VkStencilOp stencil_op(uint32_t o)
{
    switch (o) {
    case 0x0000: return VK_STENCIL_OP_ZERO;
    case 0x1E01: return VK_STENCIL_OP_REPLACE;
    case 0x1E02: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case 0x1E03: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case 0x150A: return VK_STENCIL_OP_INVERT;
    case 0x8507: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case 0x8508: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    default:     return VK_STENCIL_OP_KEEP;
    }
}

static uint32_t s_vk_dbg;   /* RECOMP_VK_DBG switches, see dbg_poll */

static VkPipeline get_pipe(const PipeKey *k, VkRenderPass rp, int has_depth)
{
    VkPipelineShaderStageCreateInfo st[2];
    VkVertexInputBindingDescription vb = { 0, sizeof(GpuVert), VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription va[16];
    uint32_t nva = 8;
    VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    VkPipelineDepthStencilStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    VkPipelineColorBlendAttachmentState cba;
    VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                             VK_DYNAMIC_STATE_BLEND_CONSTANTS,
                             VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                             VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
                             VK_DYNAMIC_STATE_STENCIL_REFERENCE };
    VkPipelineDynamicStateCreateInfo dy = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    VkGraphicsPipelineCreateInfo ci = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    VkStencilOpState so;
    int i;
    uint32_t pslot;
    {
        const uint32_t *w = (const uint32_t *)k;
        uint32_t h = 2166136261u;
        for (i = 0; i < (int)(sizeof *k / 4); i++)
            h = (h ^ w[i]) * 16777619u;
        pslot = (h ^ (h >> 13)) & 8191u;
    }
    while (V.pipe_ht[pslot]) {
        int idx = V.pipe_ht[pslot] - 1;
        if (!memcmp(&V.pipes[idx].key, k, sizeof *k))
            return V.pipes[idx].p;
        pslot = (pslot + 1u) & 8191u;
    }
    if (V.npipes == MAX_PIPES)
        return VK_NULL_HANDLE;

    memset(st, 0, sizeof st);
    st[0].sType = st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = k->vsh == 2 ? V.vs_ffp : k->vsh ? V.vs_prog : V.vs;
#if defined(__XSDK__)
    if (k->vsh == 3 && V.vs_ffp_unlit)
        st[0].module = V.vs_ffp_unlit;
    else if (k->vsh == 4 && V.vs_ffp_lit)
        st[0].module = V.vs_ffp_lit;
#endif
#if defined(__XSDK__) || defined(NV2A_VPROG_PC_TEST)
    if (k->vsh == 1 && k->vprog)
        st[0].module = s_vprog[k->vprog - 1].mod;
#endif
    st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = V.shaders[k->shader].mod;
    st[1].pName = "main";
    if (k->vsh) {                       /* v0..v15, 256 bytes a vertex */
        nva = 16;
        vb.stride = 16 * 16;
    }
    for (i = 0; i < (int)nva; i++) {
        va[i].location = (uint32_t)i;
        va[i].binding = 0;
        va[i].format = VK_FORMAT_R32G32B32A32_SFLOAT;
        va[i].offset = (uint32_t)(i * 16);
    }
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &vb;
#if defined(__XSDK__)
    if (k->vsh == 3 && k->vlayout == 1) {
        /* Specialized fast40 unlit FFP vertex: only 3 active vfetch attrs (0, 3, 9). */
        static const uint32_t locs[3] = { 0, 3, 9 };
        static const VkFormat fmts[3] = {
            VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R32G32_SFLOAT
        };
        static const uint32_t offs[3] = { 0, 28, 32 };
        vb.stride = 40;
        nva = 3;
        for (i = 0; i < 3; i++) {
            va[i].location = locs[i];
            va[i].binding = 0;
            va[i].format = fmts[i];
            va[i].offset = offs[i];
        }
    } else if (k->vsh == 4 && k->vlayout == 1) {
        /* Specialized fast40 lit FFP vertex: only 4 active vfetch attrs (0, 2, 3, 9). */
        static const uint32_t locs[4] = { 0, 2, 3, 9 };
        static const VkFormat fmts[4] = {
            VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT,
            VK_FORMAT_B8G8R8A8_UNORM,      VK_FORMAT_R32G32_SFLOAT
        };
        static const uint32_t offs[4] = { 0, 16, 28, 32 };
        vb.stride = 40;
        nva = 4;
        for (i = 0; i < 4; i++) {
            va[i].location = locs[i];
            va[i].binding = 0;
            va[i].format = fmts[i];
            va[i].offset = offs[i];
        }
    } else if (k->vsh == 2 && k->vlayout == 1) {
        /* Compact FFP vertex (40 bytes): pos(vec4), nrm(vec3), bgra(ubyte4n), tc0(vec2).
         * Unused FFP locations point at offset 0 (VERTEX rate) so stream_count == 1
         * and vulkan4xenon stays on its plain() non-instanced fast path. */
        static const uint32_t locs[10] = { 0, 1, 2, 3, 4, 5, 9, 10, 11, 12 };
        static const VkFormat fmts[10] = {
            VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_FORMAT_R32G32B32_SFLOAT,    VK_FORMAT_B8G8R8A8_UNORM,
            VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_FORMAT_R32G32_SFLOAT,       VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT
        };
        static const uint32_t offs[10] = { 0, 0, 16, 28, 0, 0, 32, 0, 0, 0 };
        vb.stride = 40;
        nva = 10;
        for (i = 0; i < 10; i++) {
            va[i].location = locs[i];
            va[i].binding = 0;
            va[i].format = fmts[i];
            va[i].offset = offs[i];
        }
    } else if (k->vsh == 2 && k->vlayout == 2) {
        /* Full FFP vertex (160 bytes): 10 active vec4 slots packed contiguously. */
        static const uint32_t locs[10] = { 0, 1, 2, 3, 4, 5, 9, 10, 11, 12 };
        vb.stride = 160;
        nva = 10;
        for (i = 0; i < 10; i++) {
            va[i].location = locs[i];
            va[i].binding = 0;
            va[i].format = VK_FORMAT_R32G32B32A32_SFLOAT;
            va[i].offset = (uint32_t)(i * 16);
        }
    }
#endif
#if defined(__ORBIS__)
    VkVertexInputBindingDescription gvb[16];
    if (k->vlayout) {
        /* GPU fetch: compact active array bindings 0..na-1 from guest RAM;
         * if any input is constant, binding na is the per-instance block
         * (total bindings always <= 16). */
        const VLayout *L = &s_vlayouts[k->vlayout - 1];
        uint32_t nb = 0, cb;
        for (i = 0; i < 16; i++) {
            if (L->fmt[i]) {
                gvb[nb].binding = nb;
                gvb[nb].stride = L->stride[i];
                gvb[nb].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
                va[i].location = (uint32_t)i;
                va[i].binding = nb;
                va[i].format = (VkFormat)L->fmt[i];
                va[i].offset = L->aoff[i];
                nb++;
            }
        }
        if (nb < 16) {
            cb = nb++;
            gvb[cb].binding = cb;
            gvb[cb].stride = 256;
            gvb[cb].inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
            for (i = 0; i < 16; i++) {
                if (!L->fmt[i]) {
                    va[i].location = (uint32_t)i;
                    va[i].binding = cb;
                    va[i].format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    va[i].offset = (uint32_t)(i * 16);
                }
            }
        }
        vi.vertexBindingDescriptionCount = nb;
        vi.pVertexBindingDescriptions = gvb;
        nva = 16;
    }
#endif
    vi.vertexAttributeDescriptionCount = nva;
    vi.pVertexAttributeDescriptions = va;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    /* NV2A screen space and the framebuffer here are both y-down, so the
     * title's winding carries over as it is. */
    rs.cullMode = (k->dbg & 8) ? VK_CULL_MODE_NONE : k->cull;
    rs.frontFace = k->front_cw ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    if (has_depth) {
        /* Depth is written only while it is tested, as on the console:
         * D3D turns ZENABLE off with the test bit alone and leaves
         * DEPTH_MASK (ZWRITEENABLE) on. Written regardless, one title's 2D
         * screens filled its depth buffer with 0 and the intro movies,
         * drawn tested at 0.004, never showed -- 30 s of black. */
        ds.depthTestEnable = k->depth_test ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = k->depth_test && k->depth_write ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = k->depth_test ? compare_op(k->depth_func) : VK_COMPARE_OP_ALWAYS;
        ds.stencilTestEnable = k->stencil_enable && !(k->dbg & 1) ? VK_TRUE : VK_FALSE;
        if (k->dbg & 4) {
            ds.depthTestEnable = VK_FALSE;
            ds.depthWriteEnable = VK_FALSE;
        }
#if defined(__ORBIS__)
        {   /* Test switches: depth off for W-buffer (1024) or other (2048) draws. */
            int wb = (int)k->shader < V.nshaders && V.shaders[k->shader].key.wbuffer;
            if ((k->dbg & (wb ? 1024u : 2048u)) != 0) {
                ds.depthTestEnable = VK_FALSE;
                ds.depthWriteEnable = VK_FALSE;
            }
        }
#endif
        memset(&so, 0, sizeof so);
        so.failOp = stencil_op(k->s_fail);
        so.depthFailOp = stencil_op(k->s_zfail);
        so.passOp = stencil_op(k->s_zpass);
        so.compareOp = compare_op(k->stencil_func);
        ds.front = ds.back = so;
    }
    memset(&cba, 0, sizeof cba);
    cba.blendEnable = k->blend_enable && !(k->dbg & 2)
                      && !((k->dbg & 16) && k->blend_src == 0x303 && k->blend_dst == 0x302)
                      ? VK_TRUE : VK_FALSE;
    cba.srcColorBlendFactor = cba.srcAlphaBlendFactor = blend_factor(k->blend_src);
    cba.dstColorBlendFactor = cba.dstAlphaBlendFactor = blend_factor(k->blend_dst);
    cba.colorBlendOp = cba.alphaBlendOp = blend_op(k->blend_eq);
    /* SET_COLOR_MASK: alpha bit 24, red 16, green 8, blue 0. */
    cba.colorWriteMask = ((k->color_mask & 0x00010000u) ? VK_COLOR_COMPONENT_R_BIT : 0)
                       | ((k->color_mask & 0x00000100u) ? VK_COLOR_COMPONENT_G_BIT : 0)
                       | ((k->color_mask & 0x00000001u) ? VK_COLOR_COMPONENT_B_BIT : 0)
                       | ((k->color_mask & 0x01000000u) ? VK_COLOR_COMPONENT_A_BIT : 0);
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    dy.dynamicStateCount = sizeof dyn / sizeof dyn[0];
    dy.pDynamicStates = dyn;
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = has_depth ? &ds : NULL;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dy;
    ci.layout = V.layout;
    ci.renderPass = rp;
    if (vkCreateGraphicsPipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL,
                                  &V.pipes[V.npipes].p) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    V.pipes[V.npipes].key = *k;
    V.pipe_ht[pslot] = (int16_t)(V.npipes + 1);
    return V.pipes[V.npipes++].p;
}

/* ---- the back end ------------------------------------------------------ */

static float zmax_of(const Nv2aSurface *s)
{
    return s->zeta_format == 1 ? 65535.0f : 16777215.0f;
}

#if defined(__ORBIS__)
/* PS4 depth diagnostics (60-frame stats line): the depth each kind of draw
 * writes, [0] normal, [1] W-buffer; CPU-transformed draws only. */
static struct {
    unsigned n, gpu, write, func[8];
    float dmin, dmax;
} s_zst[2];
static unsigned s_zclr_n;
static float s_zclr_min = 9, s_zclr_max = -9;
#endif

static void set_viewport(const Nv2aSurface *ns, const Surf *s)
{
    VkViewport vp = { 0.0f, 0.0f, (float)(s->w * s->sc), (float)(s->h * s->sc), 0.0f, 1.0f };
    VkRect2D sc;
    uint32_t x1 = ns->clip_x + ns->width, y1 = ns->clip_y + ns->height;

    if (x1 > s->w) x1 = s->w;
    if (y1 > s->h) y1 = s->h;
    sc.offset.x = (int32_t)(ns->clip_x < x1 ? ns->clip_x : x1);
    sc.offset.y = (int32_t)(ns->clip_y < y1 ? ns->clip_y : y1);
    sc.extent.width = (x1 - (uint32_t)sc.offset.x) * s->sc;
    sc.extent.height = (y1 - (uint32_t)sc.offset.y) * s->sc;
    sc.offset.x *= (int32_t)s->sc;
    sc.offset.y *= (int32_t)s->sc;
#if defined(__XSDK__)
    {
        static VkViewport last_vp;
        static VkRect2D last_sc;
        static uint32_t vp_gen;
        if (vp_gen != s_bind_gen || memcmp(&last_vp, &vp, sizeof vp) != 0) {
            vkCmdSetViewport(V.cmd, 0, 1, &vp);
            last_vp = vp;
        }
        if (vp_gen != s_bind_gen || memcmp(&last_sc, &sc, sizeof sc) != 0) {
            vkCmdSetScissor(V.cmd, 0, 1, &sc);
            last_sc = sc;
        }
        vp_gen = s_bind_gen;
    }
#else
    vkCmdSetViewport(V.cmd, 0, 1, &vp);
    vkCmdSetScissor(V.cmd, 0, 1, &sc);
#endif
}

/* Surface and depth images for a draw or clear, the render pass begun. */
static int target(const Nv2aSurface *ns, const Nv2aRenderState *rs,
                  int *si_out, int *zi_out, VkRenderPass *rp)
{
    int si, zi = -1;

    if (!ensure() || !begin_cmd())
        return 0;
#if defined(__XSDK__)
    {
        static uint32_t c_va, c_w, c_h, c_p, c_fmt, c_bpp, c_zva, c_gen, c_ep;
        static int c_si = -1, c_zi = -1;
        uint32_t zva = rs ? rs->zeta_va : 0u;
        if (c_si >= 0 && c_gen == V.surf_list_gen && c_ep == V.epoch
            && c_va == ns->color_va && c_w == ns->width && c_h == ns->height
            && c_p == ns->pitch && c_fmt == ns->color_format
            && c_bpp == ns->bytes_per_pixel && c_zva == zva) {
            *si_out = c_si;
            *zi_out = c_zi;
            (void)rp;
            return 1;
        }
        si = get_surf(ns);
        if (si < 0) {
            static int n;
            if (n++ < 50)
                fprintf(stderr, "[nv2a-vk] surface refused: %08X pitch %u clip %u+%u x %u+%u fmt %u bpp %u\n",
                        ns->color_va, ns->pitch, ns->clip_x, ns->width, ns->clip_y, ns->height,
                        ns->color_format, ns->bytes_per_pixel);
            return 0;
        }
        if (zva) {
            zi = get_zsurf(zva, V.surfs[si].w, V.surfs[si].h, V.surfs[si].sc);
            if (zi < 0) {
                static int n;
                if (n++ < 50)
                    fprintf(stderr, "[nv2a-vk] depth refused: %08X for %08X %ux%u\n",
                            zva, V.surfs[si].va, V.surfs[si].w, V.surfs[si].h);
                return 0;
            }
        }
        c_va = ns->color_va; c_w = ns->width; c_h = ns->height;
        c_p = ns->pitch; c_fmt = ns->color_format; c_bpp = ns->bytes_per_pixel;
        c_zva = zva; c_gen = V.surf_list_gen; c_ep = V.epoch;
        c_si = si; c_zi = zi;
        *si_out = si;
        *zi_out = zi;
        (void)rp;
        return 1;
    }
#endif
    si = get_surf(ns);
    if (si < 0) {
        static int n;
        if (n++ < 50)
            fprintf(stderr, "[nv2a-vk] surface refused: %08X pitch %u clip %u+%u x %u+%u fmt %u bpp %u\n",
                    ns->color_va, ns->pitch, ns->clip_x, ns->width, ns->clip_y, ns->height,
                    ns->color_format, ns->bytes_per_pixel);
        return 0;
    }
    if (rs && rs->zeta_va) {
        zi = get_zsurf(rs->zeta_va, V.surfs[si].w, V.surfs[si].h, V.surfs[si].sc);
        if (zi < 0) {
            static int n;
            if (n++ < 50)
                fprintf(stderr, "[nv2a-vk] depth refused: %08X for %08X %ux%u\n",
                        rs->zeta_va, V.surfs[si].va, V.surfs[si].w, V.surfs[si].h);
            return 0;
        }
    }
    *si_out = si;
    *zi_out = zi;
    (void)rp;
    return 1;
}

/* Clear only some of the colour channels (mask: VkColorComponentFlags).
 * vkCmdClearAttachments always writes all four, so this is a draw over the
 * area. A title that resets just the alpha of the frame it has drawn lost the
 * whole picture before. 0 when it can't be done here. */
static int clear_channels(const Surf *s, int has_depth, VkRenderPass rp, uint32_t mask,
                          const float *color, const VkRect2D *area)
{
    static const char *const vs_src =
        "#version 450\n"
        "void main() {\n"
        "    float x = gl_VertexIndex == 1 ? 3.0 : -1.0;\n"
        "    float y = gl_VertexIndex == 2 ? 3.0 : -1.0;\n"
        "    gl_Position = vec4(x, y, 0.0, 1.0);\n"
        "}\n";
    static const char *const fs_src =
        "#version 450\n"
        "layout(push_constant) uniform P { vec4 color; } p;\n"
        "layout(location = 0) out vec4 col;\n"
        "void main() { col = p.color; }\n";
    static VkPipelineLayout layout;
    static VkShaderModule vs, fs;
    static VkPipeline pipes[3][2][16];
    static int failed;
    int fi = fmt_index(s->fmtcode, s->bpp);
    VkPipeline *p;
    VkViewport vp = { 0.0f, 0.0f, (float)(s->w * s->sc), (float)(s->h * s->sc), 0.0f, 1.0f };

    if (failed || fi < 0)
        return 0;
    if (!layout) {
        VkPushConstantRange pcr = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16 };
        VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        vs = make_module(vs_src, 0);
        fs = make_module(fs_src, 1);
        if (!vs || !fs || vkCreatePipelineLayout(V.dev, &pli, NULL, &layout) != VK_SUCCESS) {
            failed = 1;
            return 0;
        }
    }
    p = &pipes[fi][has_depth != 0][mask & 15];
    if (!*p) {
        VkPipelineShaderStageCreateInfo st[2];
        VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        VkPipelineViewportStateCreateInfo vps = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        VkPipelineRasterizationStateCreateInfo ra = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        VkPipelineDepthStencilStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
        VkPipelineColorBlendAttachmentState cba;
        VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dy = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        VkGraphicsPipelineCreateInfo gp = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };

        memset(st, 0, sizeof st);
        st[0].sType = st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vs;
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = fs;
        st[0].pName = st[1].pName = "main";
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        vps.viewportCount = vps.scissorCount = 1;
        ra.polygonMode = VK_POLYGON_MODE_FILL;
        ra.cullMode = VK_CULL_MODE_NONE;
        ra.lineWidth = 1.0f;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        memset(&cba, 0, sizeof cba);
        cba.colorWriteMask = mask;
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn;
        gp.stageCount = 2;
        gp.pStages = st;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &ra;
        gp.pMultisampleState = &ms;
        gp.pDepthStencilState = has_depth ? &ds : NULL;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &dy;
        gp.layout = layout;
        gp.renderPass = rp;
        if (vkCreateGraphicsPipelines(V.dev, VK_NULL_HANDLE, 1, &gp, NULL, p) != VK_SUCCESS) {
            *p = VK_NULL_HANDLE;
            failed = 1;
            return 0;
        }
    }
    vkCmdBindPipeline(V.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, *p);
    vkCmdSetViewport(V.cmd, 0, 1, &vp);
    vkCmdSetScissor(V.cmd, 0, 1, area);
    vkCmdPushConstants(V.cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, color);
    vkCmdDraw(V.cmd, 3, 1, 0, 0);
    BIND_GEN_BUMP();
    return 1;
}

static void vk_clear(const Nv2aSurface *ns, const Nv2aRenderState *rs,
                     uint32_t flags, uint32_t argb, uint32_t zstencil)
{
    int si, zi;
    VkRenderPass rp;
    VkClearAttachment ca[2];
    VkClearRect cr;
    uint32_t n = 0, x1, y1;
    Surf *s;

    if (ns->clear_x0 >= ns->clear_x1 || ns->clear_y0 >= ns->clear_y1)
        return;
    {
        static int lg = -1;
        if (lg < 0) lg = getenv("RECOMP_VK_CLEAR_LOG") != NULL;
        if (lg)
            fprintf(stderr, "[nv2a-vk] clear %08X flags %X zeta %08X z %08X clip %u+%u %u+%u\n",
                    ns->color_va, flags, rs ? rs->zeta_va : 0, zstencil,
                    ns->clip_x, ns->width, ns->clip_y, ns->height);
    }
    if (!target(ns, (flags & 3) ? rs : NULL, &si, &zi, &rp))
        return;
    s = &V.surfs[si];
    if (!begin_pass(si, zi, &rp))
        return;
    x1 = ns->clear_x1 < s->w ? ns->clear_x1 : s->w;
    y1 = ns->clear_y1 < s->h ? ns->clear_y1 : s->h;
    if (ns->clear_x0 >= x1 || ns->clear_y0 >= y1)
        return;
    cr.rect.offset.x = (int32_t)(ns->clear_x0 * s->sc);
    cr.rect.offset.y = (int32_t)(ns->clear_y0 * s->sc);
    cr.rect.extent.width = (x1 - ns->clear_x0) * s->sc;
    cr.rect.extent.height = (y1 - ns->clear_y0) * s->sc;
    cr.baseArrayLayer = 0;
    cr.layerCount = 1;
    if (flags & 0xF0) {
        ca[n].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ca[n].colorAttachment = 0;
        /* The clear value is a pixel of the surface's own format (xemu
         * pgraph_get_clear_color). On a 16-bit target, 0x0000FFFF is white;
         * read as ARGB it was cyan, and one title's light maps, cleared so and
         * multiplied over the scene, took the red out of it: a green lobby. */
        float *cv = ca[n].clearValue.color.float32;
        switch (ns->color_format) {
        case 1: case 2:                                     /* X1R5G5B5 */
            cv[0] = (float)((argb >> 10) & 0x1F) / 31.0f;
            cv[1] = (float)((argb >> 5) & 0x1F) / 31.0f;
            cv[2] = (float)(argb & 0x1F) / 31.0f;
            cv[3] = 1.0f;
            break;
        case 3:                                             /* R5G6B5 */
            cv[0] = (float)((argb >> 11) & 0x1F) / 31.0f;
            cv[1] = (float)((argb >> 5) & 0x3F) / 63.0f;
            cv[2] = (float)(argb & 0x1F) / 31.0f;
            cv[3] = 1.0f;
            break;
        default:
            cv[0] = (float)((argb >> 16) & 0xFF) / 255.0f;
            cv[1] = (float)((argb >> 8) & 0xFF) / 255.0f;
            cv[2] = (float)(argb & 0xFF) / 255.0f;
            cv[3] = (float)(argb >> 24) / 255.0f;
            break;
        }
        /* CLEAR_SURFACE picks the channels: red 0x10, green 0x20, blue 0x40,
         * alpha 0x80. */
        if ((flags & 0xF0) == 0xF0
         || !clear_channels(s, zi >= 0, rp,
                            ((flags & 0x10) ? VK_COLOR_COMPONENT_R_BIT : 0)
                            | ((flags & 0x20) ? VK_COLOR_COMPONENT_G_BIT : 0)
                            | ((flags & 0x40) ? VK_COLOR_COMPONENT_B_BIT : 0)
                            | ((flags & 0x80) ? VK_COLOR_COMPONENT_A_BIT : 0), cv, &cr.rect))
            n++;
        s->dirty = 1;
        s->ver++;
        s->wrote = ++V.zclock;
    }
    if (zi >= 0 && (flags & 3)) {
        float z;
        V.zsurfs[zi].ver++;
        V.zsurfs[zi].wrote = ++V.zclock;
        z = ns->zeta_format == 1 ? (float)(zstencil & 0xFFFF)
                                       : (float)(zstencil >> 8);
        ca[n].aspectMask = ((flags & 1) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0)
                         | ((flags & 2) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        ca[n].colorAttachment = 0;
        ca[n].clearValue.depthStencil.depth = z / zmax_of(ns);
#if defined(__ORBIS__)
        if (flags & 1) {
            float d = z / zmax_of(ns);
            s_zclr_n++;
            if (d < s_zclr_min) s_zclr_min = d;
            if (d > s_zclr_max) s_zclr_max = d;
        }
#endif
        ca[n].clearValue.depthStencil.stencil = ns->zeta_format == 1 ? 0 : (zstencil & 0xFF);
        n++;
    }
    if (!n)
        return;
    vkCmdClearAttachments(V.cmd, n, ca, 1, &cr);
    BIND_GEN_BUMP();
}

/* RECOMP_VK_DRAWDIAG: what became of the draws, every 120 flips. */
static uint64_t s_dd[8];
static uint32_t s_dd_last[5];

static void drawdiag(void)
{
    static int on = -1;
    static uint32_t flips;
    if (on < 0)
        on = getenv("RECOMP_VK_DRAWDIAG") != NULL;
    if (!on || ++flips % 120)
        return;
    fprintf(stderr, "[nv2a-vk] drawdiag flip %u: calls %llu, no count %llu, too big %llu, vsh missing %llu, "
            "no target %llu, drawn %llu (vsh %llu, wbuffer %llu); last surf %08X zeta %08X control0 %08X count %u rc %u\n",
            flips, (unsigned long long)s_dd[0], (unsigned long long)s_dd[1], (unsigned long long)s_dd[2],
            (unsigned long long)s_dd[3], (unsigned long long)s_dd[4], (unsigned long long)s_dd[5],
            (unsigned long long)s_dd[6], (unsigned long long)s_dd[7],
            s_dd_last[0], s_dd_last[1], s_dd_last[2], s_dd_last[3], s_dd_last[4]);
    memset(s_dd, 0, sizeof s_dd);
}

/* RECOMP_VK_STATS: where a draw's time goes on this thread (seconds). */
static double s_dt_total, s_dt_desc, s_dt_pipe, s_dt_kick, s_dt_gather, s_dt_rec;
static unsigned long long s_dt_n;
#if defined(__XSDK__)
static unsigned s_x360_vl_cnt[3]; /* 0=256B, 1=40B fast, 2=160B full */
static unsigned s_x360_vbc_hits, s_x360_vbc_misses;

/* Persistent GPU-memory static vertex/index cache (fast40 layout).
 * Keyed by attribute layout + vertex/index counts + sampled vertex/index hash
 * so static meshes are gathered & byte-swapped once and reused across frames. */
typedef struct {
    uint64_t key_hash;
    uint64_t data_hash;
    uint32_t nu, nindices;
    uint32_t off[4];
    uint32_t fmt[4];
    uint32_t ffp_need2;
    uint32_t voff, ioff;
    uint32_t idx16;
    uint32_t gen;
} X360VbcEntry;
#define X360_VBC_HT_SIZE 4096u
static X360VbcEntry s_x360_vbc[X360_VBC_HT_SIZE];

static inline uint32_t x360_le32u(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return __builtin_bswap32(v);
}

static inline int16_t x360_les16(const uint8_t *p)
{
    uint16_t v;
    memcpy(&v, p, 2);
    return (int16_t)__builtin_bswap16(v);
}

static inline uint32_t x360_f32u(float f)
{
    uint32_t v;
    memcpy(&v, &f, 4);
    return v;
}

static inline uint32_t x360_attr_eb(const Nv2aAttr *a)
{
    if (!a->size) return 0;
    switch (a->type) {
    case 2: return a->size * 4u;
    case 1: case 5: return a->size * 2u;
    case 0: case 6: return 4u;
    default: return a->size;
    }
}

static const uint8_t *x360_attr_fast_base(const Nv2aGatherRec *g, const Nv2aAttr *a, uint32_t max_ix)
{
    uint32_t eb;
    uint64_t span;
    if (!a->size || !a->stride)
        return NULL;
    eb = x360_attr_eb(a);
    span = (uint64_t)max_ix * a->stride + eb;
    if (g->inline_active) {
        if ((uint64_t)a->offset + span > (uint64_t)g->inline_count * 4u)
            return NULL;
        return (const uint8_t *)(g->data + g->nu) + a->offset;
    }
    if (!a->offset || span == 0 || span > 0x04000000ull)
        return NULL;
    {
        uint32_t va0 = a->offset;
        uint32_t va1 = va0 + (uint32_t)span;
        if (va1 < va0)
            return NULL;
        if ((va0 >= 0x80000000u && va1 <= 0x84000000u)
            || (va0 >= 0xF0000000u && va1 <= 0xF4000000u)
            || (va0 >= 0x00010000u && va1 <= 0x04000000u)) {
            const uint8_t *p0 = XBOX_VA8(va0);
            const uint8_t *pe = XBOX_VA8(va1 - 1u);
            if (p0 && pe && (size_t)(pe - p0) == (size_t)(va1 - 1u - va0))
                return p0;
        }
    }
    return NULL;
}

static const uint8_t *x360_attr_ptr_slow(const Nv2aGatherRec *g, const Nv2aAttr *a, uint32_t ix)
{
    uint32_t eb;
    if (!a->size || !a->stride)
        return NULL;
    eb = x360_attr_eb(a);
    if (g->inline_active) {
        size_t at = (size_t)a->offset + (size_t)ix * a->stride;
        if (at + eb > (size_t)g->inline_count * 4u)
            return NULL;
        return (const uint8_t *)(g->data + g->nu) + at;
    } else {
        uint64_t at = (uint64_t)a->offset + (uint64_t)ix * a->stride;
        if (!a->offset || at > 0xFFFFFFFFull || !nv2a_backend_guest_span_ok((uint32_t)at, eb))
            return NULL;
        return XBOX_VA8((uint32_t)at);
    }
}

static void x360_decode_vec4(const Nv2aAttr *a, const uint8_t *p, uint32_t out[4])
{
    uint32_t i;
    out[0] = 0u; out[1] = 0u; out[2] = 0u; out[3] = 0x3F800000u;
    if (!p) return;
    switch (a->type) {
    case 2:
        for (i = 0; i < a->size && i < 4; i++)
            out[i] = x360_le32u(p + i * 4);
        break;
    case 0:
        out[0] = x360_f32u((float)p[2] * (1.0f / 255.0f));
        out[1] = x360_f32u((float)p[1] * (1.0f / 255.0f));
        out[2] = x360_f32u((float)p[0] * (1.0f / 255.0f));
        out[3] = x360_f32u((float)p[3] * (1.0f / 255.0f));
        break;
    case 4:
        for (i = 0; i < a->size && i < 4; i++)
            out[i] = x360_f32u((float)p[i] * (1.0f / 255.0f));
        break;
    case 1:
        for (i = 0; i < a->size && i < 4; i++)
            out[i] = x360_f32u((float)x360_les16(p + i * 2) * (1.0f / 32767.0f));
        break;
    case 5:
        for (i = 0; i < a->size && i < 4; i++)
            out[i] = x360_f32u((float)x360_les16(p + i * 2));
        break;
    case 6: {
        uint32_t v = x360_le32u(p);
        out[0] = x360_f32u((float)((int32_t)(v << 21) >> 21) * (1.0f / 1023.0f));
        out[1] = x360_f32u((float)((int32_t)(v << 10) >> 21) * (1.0f / 1023.0f));
        out[2] = x360_f32u((float)((int32_t)v >> 22) * (1.0f / 511.0f));
        break;
    }
    default: break;
    }
}

/* Compact 40-byte FFP gather: pure uint32_t sequential WC writes (zero float
 * pipeline / zero LHS stalls on Xenon PowerPC). */
static void x360_gather_ffp_fast(const Nv2aGatherRec *g, uint32_t *dst)
{
    const uint32_t nu = g->nu;
    const uint32_t *ixs = g->data;
    const Nv2aAttr *a_pos = &g->attr[0];
    const Nv2aAttr *a_nrm = &g->attr[2];
    const Nv2aAttr *a_col = &g->attr[g->color_slot];
    const Nv2aAttr *a_tc0 = &g->attr[g->tc0_slot];
    int need_nrm = (g->ffp_need & (1u << 2)) != 0;
    int has_nrm = need_nrm && a_nrm->size != 0 && a_nrm->stride != 0;
    int has_col = a_col->size != 0 && a_col->stride != 0;
    int has_tc0 = a_tc0->size != 0 && a_tc0->stride != 0;
    uint32_t nrm_def[3] = { 0u, 0u, 0x3F800000u };
    uint32_t max_ix = 0, u;
    const uint8_t *b_pos, *b_nrm, *b_col, *b_tc0;

    if (need_nrm && !a_nrm->size)
        memcpy(nrm_def, g->imm[2], 12);
    for (u = 0; u < nu; u++)
        if (ixs[u] > max_ix) max_ix = ixs[u];
    b_pos = x360_attr_fast_base(g, a_pos, max_ix);
    b_nrm = has_nrm ? x360_attr_fast_base(g, a_nrm, max_ix) : NULL;
    b_col = has_col ? x360_attr_fast_base(g, a_col, max_ix) : NULL;
    b_tc0 = has_tc0 ? x360_attr_fast_base(g, a_tc0, max_ix) : NULL;

    if (b_pos && a_pos->type == 2 && (a_pos->size == 3 || a_pos->size == 4)
        && (!has_nrm || (b_nrm && a_nrm->type == 2 && a_nrm->size >= 3))
        && (!has_col || (b_col && (a_col->type == 0 || a_col->type == 4)))
        && (!has_tc0 || (b_tc0 && a_tc0->type == 2 && a_tc0->size == 2))) {
        const uint32_t s_pos = a_pos->stride;
        const uint32_t s_nrm = a_nrm->stride;
        const uint32_t s_col = a_col->stride;
        const uint32_t s_tc0 = a_tc0->stride;
        const int pos4 = a_pos->size == 4;
        const int col_rgba = has_col && a_col->type == 4;
        const uint32_t nd0 = nrm_def[0], nd1 = nrm_def[1], nd2 = nrm_def[2];
        /* Single interleaved VB fast path: one multiply (ix * stride) per vertex. */
        if (!col_rgba
            && (!has_nrm || s_nrm == s_pos)
            && (!has_col || s_col == s_pos)
            && (!has_tc0 || s_tc0 == s_pos)) {
            const ptrdiff_t d_nrm = has_nrm ? (b_nrm - b_pos) : 0;
            const ptrdiff_t d_col = has_col ? (b_col - b_pos) : 0;
            const ptrdiff_t d_tc0 = has_tc0 ? (b_tc0 - b_pos) : 0;
            for (u = 0; u < nu; u++, dst += 10) {
                const uint8_t *pp = b_pos + (size_t)ixs[u] * s_pos;
                dst[0] = x360_le32u(pp);
                dst[1] = x360_le32u(pp + 4);
                dst[2] = x360_le32u(pp + 8);
                dst[3] = pos4 ? x360_le32u(pp + 12) : 0x3F800000u;
                if (has_nrm) {
                    const uint8_t *pn = pp + d_nrm;
                    dst[4] = x360_le32u(pn);
                    dst[5] = x360_le32u(pn + 4);
                    dst[6] = x360_le32u(pn + 8);
                } else {
                    dst[4] = nd0; dst[5] = nd1; dst[6] = nd2;
                }
                if (has_col) {
                    uint32_t bgra;
                    memcpy(&bgra, pp + d_col, 4);
                    dst[7] = bgra;
                } else {
                    dst[7] = 0x000000FFu;
                }
                if (has_tc0) {
                    const uint8_t *pt = pp + d_tc0;
                    dst[8] = x360_le32u(pt);
                    dst[9] = x360_le32u(pt + 4);
                } else {
                    dst[8] = 0u; dst[9] = 0u;
                }
            }
            return;
        }
        for (u = 0; u < nu; u++, dst += 10) {
            uint32_t ix = ixs[u];
            const uint8_t *pp = b_pos + ix * s_pos;
            dst[0] = x360_le32u(pp);
            dst[1] = x360_le32u(pp + 4);
            dst[2] = x360_le32u(pp + 8);
            dst[3] = pos4 ? x360_le32u(pp + 12) : 0x3F800000u;
            if (has_nrm) {
                const uint8_t *pn = b_nrm + ix * s_nrm;
                dst[4] = x360_le32u(pn);
                dst[5] = x360_le32u(pn + 4);
                dst[6] = x360_le32u(pn + 8);
            } else {
                dst[4] = nd0;
                dst[5] = nd1;
                dst[6] = nd2;
            }
            if (has_col) {
                const uint8_t *pc2 = b_col + ix * s_col;
                if (!col_rgba) {
                    uint32_t bgra;
                    memcpy(&bgra, pc2, 4);
                    dst[7] = bgra;
                } else {
                    uint8_t b0 = a_col->size >= 3 ? pc2[2] : 0;
                    uint8_t g0 = a_col->size >= 2 ? pc2[1] : 0;
                    uint8_t r0 = pc2[0];
                    uint8_t a0 = a_col->size >= 4 ? pc2[3] : 255;
                    dst[7] = ((uint32_t)b0 << 24) | ((uint32_t)g0 << 16) | ((uint32_t)r0 << 8) | a0;
                }
            } else {
                dst[7] = 0x000000FFu;           /* {0,0,0,255} -> (0,0,0,1) */
            }
            if (has_tc0) {
                const uint8_t *pt = b_tc0 + ix * s_tc0;
                dst[8] = x360_le32u(pt);
                dst[9] = x360_le32u(pt + 4);
            } else {
                dst[8] = 0u;
                dst[9] = 0u;
            }
        }
        return;
    }

    for (u = 0; u < nu; u++, dst += 10) {
        uint32_t ix = ixs[u], tmp[4];
        const uint8_t *p;
        p = b_pos ? b_pos + ix * a_pos->stride : x360_attr_ptr_slow(g, a_pos, ix);
        x360_decode_vec4(a_pos, p, tmp);
        dst[0] = tmp[0]; dst[1] = tmp[1]; dst[2] = tmp[2]; dst[3] = tmp[3];
        if (has_nrm) {
            p = b_nrm ? b_nrm + ix * a_nrm->stride : x360_attr_ptr_slow(g, a_nrm, ix);
            x360_decode_vec4(a_nrm, p, tmp);
            dst[4] = tmp[0]; dst[5] = tmp[1]; dst[6] = tmp[2];
        } else {
            dst[4] = nrm_def[0]; dst[5] = nrm_def[1]; dst[6] = nrm_def[2];
        }
        if (has_col) {
            p = b_col ? b_col + ix * a_col->stride : x360_attr_ptr_slow(g, a_col, ix);
            if (!p) {
                dst[7] = 0x000000FFu;
            } else if (a_col->type == 0) {
                uint32_t bgra;
                memcpy(&bgra, p, 4);
                dst[7] = bgra;
            } else {
                uint8_t b0 = a_col->size >= 3 ? p[2] : 0;
                uint8_t g0 = a_col->size >= 2 ? p[1] : 0;
                uint8_t r0 = p[0];
                uint8_t a0 = a_col->size >= 4 ? p[3] : 255;
                dst[7] = ((uint32_t)b0 << 24) | ((uint32_t)g0 << 16) | ((uint32_t)r0 << 8) | a0;
            }
        } else {
            dst[7] = 0x000000FFu;
        }
        if (has_tc0) {
            p = b_tc0 ? b_tc0 + ix * a_tc0->stride : x360_attr_ptr_slow(g, a_tc0, ix);
            x360_decode_vec4(a_tc0, p, tmp);
            dst[8] = tmp[0]; dst[9] = tmp[1];
        } else {
            dst[8] = 0u; dst[9] = 0u;
        }
    }
}

/* Full 160-byte FFP gather: 10 active slots (0,1,2,3,4,5,9,10,11,12) packed
 * contiguously with hoisted guest base pointers. */
static void x360_gather_ffp_full(const Nv2aGatherRec *g, uint32_t *dst)
{
    static const int slots[10] = { 0, 1, 2, 3, 4, 5, 9, 10, 11, 12 };
    const uint32_t nu = g->nu;
    const uint32_t *ixs = g->data;
    const Nv2aAttr *at[10];
    const uint8_t *base[10];
    int active[10];
    uint32_t def[10][4];
    uint32_t max_ix = 0, u;
    int s;

    for (u = 0; u < nu; u++)
        if (ixs[u] > max_ix) max_ix = ixs[u];
    for (s = 0; s < 10; s++) {
        int sl = slots[s];
        if (sl == 3) sl = g->color_slot;
        else if (sl == 9) sl = g->tc0_slot;
        at[s] = &g->attr[sl];
        def[s][0] = 0u; def[s][1] = 0u; def[s][2] = 0u; def[s][3] = 0x3F800000u;
        if (slots[s] == 2) {
            def[s][2] = 0x3F800000u; def[s][3] = 0u;
            if ((g->ffp_need & (1u << 2)) && !at[s]->size)
                memcpy(def[s], g->imm[2], 16);
        }
        active[s] = at[s]->size != 0 && at[s]->stride != 0;
        if (slots[s] == 1 && !(g->ffp_need & (1u << 1))) active[s] = 0;
        if (slots[s] == 2 && !(g->ffp_need & (1u << 2))) active[s] = 0;
        if (slots[s] == 4 && !(g->ffp_need & (1u << 4))) active[s] = 0;
        if (slots[s] == 5 && !(g->ffp_need & (1u << 5))) active[s] = 0;
        base[s] = active[s] ? x360_attr_fast_base(g, at[s], max_ix) : NULL;
    }
    for (u = 0; u < nu; u++, dst += 40) {
        uint32_t ix = ixs[u];
        for (s = 0; s < 10; s++) {
            uint32_t *d = dst + s * 4;
            if (!active[s]) {
                d[0] = def[s][0]; d[1] = def[s][1]; d[2] = def[s][2]; d[3] = def[s][3];
            } else if (base[s] && at[s]->type == 2) {
                const uint8_t *p = base[s] + ix * at[s]->stride;
                uint32_t sz = at[s]->size;
                d[0] = x360_le32u(p);
                d[1] = sz >= 2 ? x360_le32u(p + 4) : 0u;
                d[2] = sz >= 3 ? x360_le32u(p + 8) : 0u;
                d[3] = sz >= 4 ? x360_le32u(p + 12) : 0x3F800000u;
            } else {
                const uint8_t *p = base[s] ? base[s] + ix * at[s]->stride : x360_attr_ptr_slow(g, at[s], ix);
                x360_decode_vec4(at[s], p, d);
            }
        }
    }
}

static void x360_copy_indices16(void *dst, const uint32_t *src, uint32_t n)
{
    uint32_t *d32 = (uint32_t *)dst;
    uint32_t k = 0;
    for (; k + 1 < n; k += 2)
        *d32++ = ((uint32_t)(uint16_t)src[k] << 16) | (uint32_t)(uint16_t)src[k + 1];
    if (k < n)
        *(uint16_t *)d32 = (uint16_t)src[k];
}

/* Build lookup key and fast sampled content hash for a fast40 FFP batch.
 * Returns 1 if cacheable (contiguous fast guest RAM pos buffer, non-inline),
 * 0 otherwise. */
static int x360_vbc_key(const Nv2aGatherRec *g, const uint32_t *indices, uint32_t nindices,
                        int idx16, int vl, X360VbcEntry *out)
{
    const Nv2aAttr *a0 = &g->attr[0];
    const Nv2aAttr *a2 = &g->attr[2];
    const Nv2aAttr *a3 = &g->attr[g->color_slot];
    const Nv2aAttr *a9 = &g->attr[g->tc0_slot];
    uint32_t nu = g->nu;
    const uint32_t *ixs = g->data;
    uint32_t need_nrm = (g->ffp_need & (1u << 2)) ? 1u : 0u;
    uint32_t max_ix = 0, s, step;
    const uint8_t *bp;
    uint64_t kh = 14695981039346656037ull, dh = 14695981039346656037ull;

    if (g->inline_active || nu < 8u || nindices < 12u || !a0->size || !a0->stride)
        return 0;
    /* Fast 3-point sample (first, middle, last) to minimize L2 misses per draw
     * while catching dynamic/skinned VBs and distinct sub-draws of a shared VB. */
    {
        uint32_t i0 = ixs[0], im = ixs[nu >> 1], il = ixs[nu - 1u];
        max_ix = i0;
        if (im > max_ix) max_ix = im;
        if (il > max_ix) max_ix = il;
        dh = (dh ^ (((uint64_t)i0 << 32) | il)) * 1099511628211ull;
        dh = (dh ^ im) * 1099511628211ull;
        bp = x360_attr_fast_base(g, a0, max_ix);
        if (!bp)
            return 0;
        {
            const uint8_t *p0 = bp + (size_t)i0 * a0->stride;
            const uint8_t *pm = bp + (size_t)im * a0->stride;
            const uint8_t *pl = bp + (size_t)il * a0->stride;
            uint32_t w0, w1, w2;
            memcpy(&w0, p0, 4); memcpy(&w1, p0 + 4, 4); memcpy(&w2, p0 + 8, 4);
            dh = (dh ^ ((uint64_t)w0 | ((uint64_t)w1 << 32))) * 1099511628211ull;
            dh = (dh ^ w2) * 1099511628211ull;
            memcpy(&w0, pm, 4); memcpy(&w1, pm + 4, 4); memcpy(&w2, pm + 8, 4);
            dh = (dh ^ ((uint64_t)w0 | ((uint64_t)w1 << 32))) * 1099511628211ull;
            dh = (dh ^ w2) * 1099511628211ull;
            memcpy(&w0, pl, 4); memcpy(&w1, pl + 4, 4); memcpy(&w2, pl + 8, 4);
            dh = (dh ^ ((uint64_t)w0 | ((uint64_t)w1 << 32))) * 1099511628211ull;
            dh = (dh ^ w2) * 1099511628211ull;
        }
    }
    if (need_nrm && !a2->size) {
        uint32_t im2[3];
        memcpy(im2, g->imm[2], 12);
        dh = (dh ^ ((uint64_t)im2[0] | ((uint64_t)im2[1] << 32))) * 1099511628211ull;
        dh = (dh ^ im2[2]) * 1099511628211ull;
    }
    if (vl == 2) {
        static const uint8_t extra_slots[6] = { 1, 4, 5, 10, 11, 12 };
        int ei;
        dh = (dh ^ g->ffp_need) * 1099511628211ull;
        for (ei = 0; ei < 6; ei++) {
            const Nv2aAttr *ae = &g->attr[extra_slots[ei]];
            uint32_t af = (ae->size && ae->stride)
                ? ((ae->type & 15u) | ((ae->size & 15u) << 4) | ((ae->stride & 255u) << 8)) : 0u;
            uint32_t ao = af ? ae->offset : 0u;
            dh = (dh ^ (((uint64_t)ao << 32) | af)) * 1099511628211ull;
        }
    }
    /* Sample 3 indices (first, mid, last). */
    dh = (dh ^ (((uint64_t)indices[0] << 32) | indices[nindices - 1u])) * 1099511628211ull;
    dh = (dh ^ indices[nindices >> 1]) * 1099511628211ull;
    (void)s; (void)step;

    out->nu = nu;
    out->nindices = nindices;
    out->off[0] = a0->offset;
    out->off[1] = (need_nrm && a2->size && a2->stride) ? a2->offset : 0u;
    out->off[2] = (a3->size && a3->stride) ? a3->offset : 0u;
    out->off[3] = (a9->size && a9->stride) ? a9->offset : 0u;
    out->fmt[0] = (a0->type & 15u) | ((a0->size & 15u) << 4) | ((a0->stride & 255u) << 8);
    out->fmt[1] = out->off[1] ? ((a2->type & 15u) | ((a2->size & 15u) << 4) | ((a2->stride & 255u) << 8)) : 0u;
    out->fmt[2] = out->off[2] ? ((a3->type & 15u) | ((a3->size & 15u) << 4) | ((a3->stride & 255u) << 8)) : 0u;
    out->fmt[3] = out->off[3] ? ((a9->type & 15u) | ((a9->size & 15u) << 4) | ((a9->stride & 255u) << 8)) : 0u;
    out->ffp_need2 = need_nrm;
    out->idx16 = (uint32_t)idx16 | ((uint32_t)vl << 1);

    kh = (kh ^ (((uint64_t)nu << 32) | nindices)) * 1099511628211ull;
    kh = (kh ^ (((uint64_t)out->off[0] << 32) | out->off[1])) * 1099511628211ull;
    kh = (kh ^ (((uint64_t)out->off[2] << 32) | out->off[3])) * 1099511628211ull;
    kh = (kh ^ (((uint64_t)out->fmt[0] << 32) | out->fmt[1])) * 1099511628211ull;
    kh = (kh ^ (((uint64_t)out->fmt[2] << 32) | out->fmt[3])) * 1099511628211ull;
    kh = (kh ^ dh) * 1099511628211ull;
    out->key_hash = kh;
    out->data_hash = dh;
    return 1;
}

static int x360_vbc_find(const X360VbcEntry *k, uint32_t *slot_out)
{
    uint32_t base = (uint32_t)(k->key_hash ^ (k->key_hash >> 32)) & (X360_VBC_HT_SIZE - 1u);
    uint32_t p, empty_slot = base;
    int have_empty = 0;
    for (p = 0; p < 4u; p++) {
        uint32_t sl = (base + p) & (X360_VBC_HT_SIZE - 1u);
        const X360VbcEntry *e = &s_x360_vbc[sl];
        if (!e->gen || e->gen != V.vbc_gen) {
            if (!have_empty) { empty_slot = sl; have_empty = 1; }
            continue;
        }
        if (e->key_hash == k->key_hash && e->data_hash == k->data_hash
            && e->nu == k->nu && e->nindices == k->nindices
            && e->ffp_need2 == k->ffp_need2 && e->idx16 == k->idx16
            && e->off[0] == k->off[0] && e->off[1] == k->off[1]
            && e->off[2] == k->off[2] && e->off[3] == k->off[3]
            && e->fmt[0] == k->fmt[0] && e->fmt[1] == k->fmt[1]
            && e->fmt[2] == k->fmt[2] && e->fmt[3] == k->fmt[3]) {
            *slot_out = sl;
            return 1;
        }
    }
    *slot_out = empty_slot;
    return 0;
}
#endif
static void vk_draw_body(const Nv2aSurface *ns, const Nv2aBatch *b);
static void vk_draw(const Nv2aSurface *ns, const Nv2aBatch *b)
{
    double t = vt_now();
    BE_STATE(6);
    vk_draw_body(ns, b);
    BE_STATE(0);
    s_dt_total += vt_now() - t;
    s_dt_n++;
}
static void vk_draw_body(const Nv2aSurface *ns, const Nv2aBatch *b)
{
    double td_;
    const Nv2aRenderState *rs = b->state;
    const Nv2aTexture *tex[4] = { NULL, NULL, NULL, NULL };
    VkImageView views[4], cviews[4];
    VkSampler samps[4];
    Nv2aVkShaderKey sk;
    PipeKey pk;
    Nv2aVkUniforms un;
    VkDeviceSize voff, uoff;
    GpuVert *gv;
    void *um;
    VkDescriptorSet set;
    VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    VkDescriptorImageInfo ii[4], ci[4];
    VkDescriptorBufferInfo bi, bi9;
    VkWriteDescriptorSet w[4];
    VkPipeline pipe;
    VkRenderPass rp;
    float pc[4], blend[4];
    uint32_t i, k, uoff32;
    const Nv2aVshBatch *vsh = V.vs_prog && (!b->vsh || !b->vsh->ffp_f || V.vs_ffp) ? b->vsh : NULL;
    int si, zi, st, has_rc = b->combiner && (b->full || vsh);
#if defined(__XSDK__)
    uint32_t x360_vl = 0, x360_vstride = 256;
    int x360_idx16 = 0;
    if (vsh) {
        x360_idx16 = vsh->ninputs <= 65535u;
        if (vsh->ffp_f && vsh->gather) {
            const Nv2aGatherRec *g = (const Nv2aGatherRec *)vsh->gather;
            int extra_tex = has_rc && (b->stage[1] || b->stage[2] || b->stage[3]);
            if (g->ffp
                && !(g->ffp_need & (1u << 1))
                && !g->attr[4].size && !g->attr[5].size
                && !extra_tex && !g->attr[10].size && !g->attr[11].size && !g->attr[12].size
                && (!g->attr[g->tc0_slot].size || g->attr[g->tc0_slot].size <= 2)
                && (!g->attr[g->color_slot].size || g->attr[g->color_slot].type == 0 || g->attr[g->color_slot].type == 4)) {
                x360_vl = 1;
                x360_vstride = 40;
            } else if (g->ffp) {
                x360_vl = 2;
                x360_vstride = 160;
            }
        }
    }
    VkDeviceSize vbytes = vsh ? (VkDeviceSize)vsh->ninputs * x360_vstride
                                + (VkDeviceSize)vsh->nindices * (x360_idx16 ? 2u : 4u) + 16
                              : (VkDeviceSize)b->count * sizeof(GpuVert);
#else
    VkDeviceSize vbytes = vsh ? (VkDeviceSize)vsh->ninputs * 256 + (VkDeviceSize)vsh->nindices * 4 + 16
                              : (VkDeviceSize)b->count * sizeof(GpuVert);
#endif
    VkDeviceSize ioff = 0, vshoff = 0;
    uint32_t dyn[2];

#if defined(__ORBIS__)
    /* GPU vertex fetch: the vertices stay in guest RAM; the ring takes the
     * constant block and the title's own indices. */
    int gf = 0;
    uint32_t gf_layout = 0, gf_narrays = 0, gf_cmp_mask = 0;
    VkDeviceSize gf_offs[16];
    uint32_t gf_strides[16], gf_min = 0, gf_max = 0, gf_snap = 0;
    VkDeviceSize gf_snap_at = 0;
    float gf_konst[16][4];
    if (vsh && vsh->gather && vsh->nindices > 36
        && gfetch_build((const Nv2aGatherRec *)vsh->gather, &gf_layout, &gf_narrays,
                        &gf_cmp_mask, gf_offs, gf_strides, gf_konst)) {
        /* Snapshot: the arrays' bytes this batch indexes are copied into the
         * ring now, as the CPU gather reads them now. Read live by the GPU
         * later, a title rewriting the arrays each frame (one title's
         * stencil shadow geometry) was sometimes caught half-written: the
         * shadows flickered into long streaks. Over 4 MB of span, or with
         * RECOMP_VK_GF_SNAPSHOT=0, the GPU reads guest RAM as before. */
        static int snap_on = -1;
        const Nv2aGatherRec *g = (const Nv2aGatherRec *)vsh->gather;
        if (snap_on < 0) {
            const char *e = getenv("RECOMP_VK_GF_SNAPSHOT");
            snap_on = !(e && e[0] == '0');
        }
        gf = 1;
        vbytes = 256 + (VkDeviceSize)vsh->nindices * 4 + 16;
        if (snap_on && s_gram_base) {
            uint32_t lo = 0xFFFFFFFFu, hi = 0, k3, a3;
            VkDeviceSize span = 0;
            for (k3 = 0; k3 < vsh->nindices; k3++) {
                uint32_t v = g->nu ? g->data[vsh->indices[k3]] : vsh->indices[k3];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            for (a3 = 0; a3 < gf_narrays; a3++)
                span += (((VkDeviceSize)(hi - lo + 1) * gf_strides[a3] + 4 + 15) & ~(VkDeviceSize)15);
            if (lo <= hi && span <= (4u << 20)) {
                int fits = 1;
                for (a3 = 0; a3 < gf_narrays; a3++)
                    if (gf_offs[a3] + (VkDeviceSize)hi * gf_strides[a3] + gf_strides[a3] + 4 > GF_BYTES)
                        fits = 0;
                if (fits) {
                    gf_snap = 1;
                    gf_min = lo;
                    gf_max = hi;
                    gf_snap_at = (vbytes + 15) & ~(VkDeviceSize)15;
                    vbytes = gf_snap_at + span;
                }
            }
        }
    }
#endif
    s_dd[0]++;
    if (!b->count || vbytes > V.vbuf.size || (b->vsh && !vsh)) {
        s_dd[b->count ? (vbytes > V.vbuf.size ? 2 : 3) : 1]++;
        return;
    }
    if (!target(ns, rs, &si, &zi, &rp)) {
        s_dd[4]++;
        return;
    }
    s_dd[5]++;
    if (vsh) s_dd[6]++;
    if ((rs->control0 >> 16) & 1u) s_dd[7]++;
    s_dd_last[0] = ns->color_va; s_dd_last[1] = rs->zeta_va; s_dd_last[2] = rs->control0;
    s_dd_last[3] = b->count; s_dd_last[4] = (uint32_t)has_rc;

    /* Textures first: uploads and readbacks happen outside a pass. */
    memset(&un, 0, sizeof un);
    if (has_rc) {
        for (st = 0; st < 4; st++)
            tex[st] = b->stage[st];
    } else {
        tex[0] = b->texture;
    }
    BE_STATE(2);
    for (st = 0; st < 4; st++) {
        views[st] = tex[st] ? get_tex(tex[st]) : V.white_view;
        cviews[st] = V.white_cube;
        if (tex[st] && tex[st]->cube) {
            cviews[st] = views[st] != V.white_view ? views[st] : V.white_cube;
            views[st] = V.white_view;
        }
        samps[st] = get_sampler(tex[st]);
        un.tscale[st][0] = un.tscale[st][1] = 1.0f;
        /* Linear textures take texel coordinates. The screen-space batch's
         * (b->full NULL) are normalised below, as it converts them. */
        if (tex[st] && (b->full || vsh) && !nv2a_backend_texture_normalized(tex[st])) {
            un.tscale[st][0] = 1.0f / (float)tex[st]->width;
            un.tscale[st][1] = 1.0f / (float)tex[st]->height;
        }
    }
    /* get_tex may have synced: the surface's images are still valid (they
     * only change in get_surf), so the pass just begins again. */

    memset(&sk, 0, sizeof sk);
    sk.dbg = s_vk_dbg & ~0xFu;
    sk.has_rc = (uint32_t)has_rc;
    if (has_rc) {
        const Nv2aCombiner *c = b->combiner;
        memcpy(sk.color_icw, c->color_icw, sizeof sk.color_icw);
        memcpy(sk.alpha_icw, c->alpha_icw, sizeof sk.alpha_icw);
        memcpy(sk.color_ocw, c->color_ocw, sizeof sk.color_ocw);
        memcpy(sk.alpha_ocw, c->alpha_ocw, sizeof sk.alpha_ocw);
        sk.final0 = c->final0;
        sk.final1 = c->final1;
        sk.control = c->control;
        sk.stage_modes = c->stage_program;
#if defined(__XSDK__)
        {   /* only the stages the combiner runs */
            uint32_t nst = c->control & 0xFu;
            if (nst > 8) nst = 8;
            for (i = 0; i < nst; i++) {
                nv2a_rc_unpack(c->factor0[i], un.c0[i]);
                nv2a_rc_unpack(c->factor1[i], un.c1[i]);
            }
        }
#else
        for (i = 0; i < 8; i++) {
            nv2a_rc_unpack(c->factor0[i], un.c0[i]);
            nv2a_rc_unpack(c->factor1[i], un.c1[i]);
        }
#endif
        nv2a_rc_unpack(c->final_c0, un.fc0);
        nv2a_rc_unpack(c->final_c1, un.fc1);
    } else {
        sk.tex0 = tex[0] != NULL;
    }
    sk.alpha_func = rs->alpha_test_enable ? (rs->alpha_func ? rs->alpha_func : 0x207) : 0;
    sk.wbuffer = (rs->control0 >> 16) & 1u;      /* Z_PERSPECTIVE_ENABLE (xemu nv2a_regs.h) */
    if (sk.wbuffer) {
        static int said;
        if (!said++)
            fprintf(stderr, "[nv2a-vk] W-buffer in use (SET_CONTROL0 %08X): depth from 1/w\n",
                    rs->control0);
    }
    if (has_rc) {
#if defined(__XSDK__)
        /* bump matrices and eye: only texture-shader modes past PASS_THROUGH read them */
        uint32_t sm = sk.stage_modes;
        int need_bump = ((sm & 0x1Fu) > 4u) || (((sm >> 5) & 0x1Fu) > 4u)
                     || (((sm >> 10) & 0x1Fu) > 4u) || (((sm >> 15) & 0x1Fu) > 4u);
#else
        const int need_bump = 1;
#endif
        sk.dot_mapping = rs->dot_mapping & 0xFFFu;
        sk.other_stage_input = rs->other_stage_input & 0x00310000u;
        if (need_bump) {
            for (st = 0; st < 4; st++) {
                memcpy(un.bump[st], rs->bump_mat[st], sizeof un.bump[st]);
                un.bumpls[st][0] = rs->bump_scale[st];
                un.bumpls[st][1] = rs->bump_offset[st];
            }
            memcpy(un.eye, rs->eye, sizeof rs->eye);
        }
    }
    if (has_rc)
        for (st = 0; st < 4; st++)
            if (tex[st] && tex_is_depth(tex[st]->color)) {
                sk.shadow_stages |= 1u << st;
                sk.shadow_d24 |= (uint32_t)tex_is_d24(tex[st]->color) << st;
                sk.shadow_func = rs->shadow_func & 7;
            }
    un.fog[0] = b->fog_color[0];
    un.fog[1] = b->fog_color[1];
    un.fog[2] = b->fog_color[2];
    un.misc[0] = (float)(rs->alpha_ref & 0xFF);

    memset(&pk, 0, sizeof pk);
#if defined(__ORBIS__)
    pk.vlayout = gf ? gf_layout : 0;
#elif defined(__XSDK__)
    pk.vlayout = x360_vl;
#endif
    pk.shader = (uint32_t)get_shader(&sk);
    if ((int)pk.shader < 0)
        return;
    pk.rp = (uint32_t)(fmt_index(V.surfs[si].fmtcode, V.surfs[si].bpp) * 2 + (zi >= 0));
    pk.blend_enable = rs->blend_enable;
    pk.dbg = s_vk_dbg;
    /* SET_CULL_FACE_ENABLE / SET_CULL_FACE (GL_FRONT 0x404, GL_BACK 0x405,
     * GL_FRONT_AND_BACK 0x408) / SET_FRONT_FACE (GL_CW 0x900, GL_CCW 0x901).
     * Unculled, a first-person camera inside the player's own head saw the
     * inside of it: one title's ship hold was a brown wall. */
    static int no_cull = -1, cull_flip;
    if (no_cull < 0) {
        no_cull = getenv("RECOMP_VK_NO_CULL") != NULL;
        cull_flip = getenv("RECOMP_VK_CULL_FLIP") != NULL;
    }
    if (rs->cull_enable && !no_cull) {
        pk.cull = rs->cull_face == 0x404 ? VK_CULL_MODE_FRONT_BIT
                : rs->cull_face == 0x408 ? VK_CULL_MODE_FRONT_AND_BACK
                : VK_CULL_MODE_BACK_BIT;
        pk.front_cw = rs->front_face == 0x900;
        if (cull_flip)
            pk.front_cw = !pk.front_cw;
    }
    if (rs->blend_enable) {
        pk.blend_src = rs->blend_src;
        pk.blend_dst = rs->blend_dst;
        pk.blend_eq = rs->blend_eq;
    }
    pk.color_mask = rs->color_mask & 0x01010101u;
    pk.vsh = vsh ? (vsh->ffp_f ? 2u : 1u) : 0u;
#if defined(__XSDK__)
    if (pk.vsh == 2u && x360_vl == 1 && !vsh->ffp_k[0][0] && !vsh->ffp_k[1][3]) {
        if (!vsh->ffp_k[1][0] && V.vs_ffp_unlit)
            pk.vsh = 3u;
        else if (vsh->ffp_k[1][0] && V.vs_ffp_lit)
            pk.vsh = 4u;
    }
#endif
#if defined(__XSDK__) || defined(NV2A_VPROG_PC_TEST)
    if (pk.vsh == 1) {
        int vp = vprog_index(vsh->program, vsh->ninstr);
        if (vp < 0)
            return;           /* program_ok refused it before; not reached */
        pk.vprog = (uint32_t)vp + 1;
    }
#endif
    if (zi >= 0) {
        pk.depth_test = rs->depth_test_enable;
        pk.depth_func = rs->depth_test_enable ? rs->depth_func : 0;
        pk.depth_write = rs->depth_write;
        pk.stencil_enable = rs->stencil_enable;
        if (rs->stencil_enable) {
            pk.stencil_func = rs->stencil_func;
            pk.s_fail = rs->stencil_fail;
            pk.s_zfail = rs->stencil_zfail;
            pk.s_zpass = rs->stencil_zpass;
        }
    }

    BE_STATE(6);
    /* The vertex program's block (binding 9): program, c[], aa and fog.
     * Uploaded again only when it changed this epoch -- titles draw many
     * batches with the same program and constants. */
    static Nv2aVkVshUniforms vu;
    static Nv2aVkFfpUniforms fu;
    const void *vsrc = &vu;
    size_t vsz = sizeof vu;
    void *vm = NULL;
    int vsh_new = 0, vsh_direct = 0;
    uint32_t vsh_ninstr = 0;
    float vsh_p0[4], vsh_p1[4];
    if (vsh) {
        uint32_t ninstr = vsh->ninstr > 136 ? 136 : vsh->ninstr;
        if (vsh->ffp_f) {
            vsz = sizeof fu;
            ninstr = 0;
        } else {
            vsz = sizeof vu;
        }
        vsh_ninstr = ninstr;
        vsh_p0[0] = vsh->aa_sx;
        vsh_p0[1] = vsh->aa_sy;
        vsh_p0[2] = (float)ninstr;
        vsh_p0[3] = vsh->fog_enable ? 1.0f : 0.0f;
        vsh_p1[0] = (float)vsh->fog_mode;
        vsh_p1[1] = vsh->fog_param[0];
        vsh_p1[2] = vsh->fog_param[1];
#if defined(__ORBIS__)
        vsh_p1[3] = gf ? (float)gf_cmp_mask : 0.0f;
#else
        vsh_p1[3] = 0.0f;
#endif
        vsh_new = 1;
        if (!vsh->ffp_f && vsh->prog_rev && vsh->const_rev) {
            vsh_direct = 1;
            if (V.vsh_last_valid && V.vsh_last_epoch == V.epoch && V.vsh_last_size == vsz
                && V.vsh_last_prog_rev == vsh->prog_rev
                && V.vsh_last_const_rev == vsh->const_rev
                && !memcmp(V.vsh_last_p0, vsh_p0, 16)
                && !memcmp(V.vsh_last_p1, vsh_p1, 16))
                vsh_new = 0;
        } else if (V.vsh_last_valid && V.vsh_last_epoch == V.epoch && V.vsh_last_size == vsz) {
            if (vsh->ffp_f) {
                const Nv2aVkFfpUniforms *lf = (const Nv2aVkFfpUniforms *)(const void *)&V.vsh_last;
                if (!memcmp(lf->p0, vsh_p0, 16) && !memcmp(lf->p1, vsh_p1, 16)
#if defined(__XSDK__)
                    && !memcmp(V.ffp_k_last, vsh->ffp_k, sizeof V.ffp_k_last)
#else
                    && !memcmp(lf->k, vsh->ffp_k, sizeof lf->k)
#endif
                    && !memcmp(lf->f, vsh->ffp_f, sizeof lf->f))
                    vsh_new = 0;
            } else {
                const Nv2aVkVshUniforms *lv = (const Nv2aVkVshUniforms *)(const void *)&V.vsh_last;
                if (!memcmp(lv->p0, vsh_p0, 16) && !memcmp(lv->p1, vsh_p1, 16)
#if !defined(__XSDK__) && !defined(NV2A_VPROG_PC_TEST)   /* the 360's block holds no program */
                    && !memcmp(lv->prog, vsh->program, (size_t)ninstr * 16)
#endif
                    && !memcmp(lv->c, vsh->constants, sizeof lv->c))
                    vsh_new = 0;
            }
        }
        if (vsh_new && !vsh_direct) {
            if (vsh->ffp_f) {
#if defined(__XSDK__)
                /* Only convert the 40 int->float k[] flags when ffp_k changed,
                 * and stream ffp_f + cached k[] directly into vm below (saving
                 * 2 redundant 1.6 KB copies per draw). */
                if (!V.ffp_k_f_valid || memcmp(V.ffp_k_last, vsh->ffp_k, sizeof V.ffp_k_last) != 0) {
                    const uint32_t (*sk)[4] = vsh->ffp_k;
                    uint32_t hvc = (sk[1][1] & 8u) != 0u;
                    uint32_t cm = sk[0][2];
                    uint32_t mask = sk[0][1];
                    int st2, c2;
                    V.ffp_k_f[0][0] = (float)sk[0][0];
                    V.ffp_k_f[0][1] = (float)((sk[1][1] & 16u) != 0u);
                    V.ffp_k_f[0][2] = (float)((sk[1][1] & 32u) != 0u);
                    V.ffp_k_f[0][3] = (float)sk[0][3];
                    V.ffp_k_f[1][0] = (float)sk[1][0];
                    V.ffp_k_f[1][1] = (float)sk[1][1];
                    V.ffp_k_f[1][2] = (float)sk[1][2];
                    V.ffp_k_f[1][3] = (float)sk[1][3];
                    for (st2 = 0; st2 < 4; st2++)
                        for (c2 = 0; c2 < 4; c2++)
                            V.ffp_k_f[2 + st2][c2] = (float)sk[2 + st2][c2];
                    for (c2 = 0; c2 < 4; c2++)
                        V.ffp_k_f[6][c2] = (float)sk[6][c2];
                    V.ffp_k_f[7][0] = (float)(hvc && ((cm >> 2) & 3u) == 1u);
                    V.ffp_k_f[7][1] = (float)(hvc && ((cm >> 4) & 3u) == 1u);
                    V.ffp_k_f[7][2] = (float)(hvc && (cm & 3u) == 1u);
                    V.ffp_k_f[7][3] = (float)hvc;
                    for (c2 = 0; c2 < 4; c2++) {
                        V.ffp_k_f[8][c2] = (float)((mask >> (2 * c2)) & 3u);
                        V.ffp_k_f[9][c2] = (float)((mask >> (8 + 2 * c2)) & 3u);
                    }
                    memcpy(V.ffp_k_last, vsh->ffp_k, sizeof V.ffp_k_last);
                    V.ffp_k_f_valid = 1;
                }
                vsrc = NULL;            /* streamed directly into vm below */
#else
                memcpy(fu.f, vsh->ffp_f, sizeof fu.f);
                memcpy(fu.k, vsh->ffp_k, sizeof fu.k);
                memcpy(fu.p0, vsh_p0, 16);
                memcpy(fu.p1, vsh_p1, 16);
                vsrc = &fu;
#endif
            } else {
                memcpy(vu.c, vsh->constants, sizeof vu.c);
#if defined(__XSDK__) || defined(NV2A_VPROG_PC_TEST)
                /* The 360's per-program shaders read c[192], p0, p1: the
                 * block without the program, so p0/p1 sit in prog[0..1]. */
                memcpy(vu.prog[0], vsh_p0, 16);
                memcpy(vu.prog[1], vsh_p1, 16);
#else
                memcpy(vu.prog, vsh->program, (size_t)ninstr * 16);
#endif
                memcpy(vu.p0, vsh_p0, 16);
                memcpy(vu.p1, vsh_p1, 16);
                vsrc = &vu;
            }
        } else if (!vsh_direct) {
            vsrc = &V.vsh_last;
        }
        vshoff = V.vsh_last_off;
    }

    /* Vertices and uniforms; a full ring syncs and starts over. */
#if defined(__XSDK__)
    int x360_use_vbc = 0, x360_vbc_elig = 0, x360_vbc_insert = 0;
    X360VbcEntry x360_vk;
    uint32_t x360_vslot = 0;
    if (vsh && (x360_vl == 1 || x360_vl == 2) && vsh->gather && V.vbcache.buf
        && x360_vbc_key((const Nv2aGatherRec *)vsh->gather, vsh->indices, vsh->nindices, x360_idx16, x360_vl, &x360_vk)) {
        x360_vbc_elig = 1;
        if (x360_vbc_find(&x360_vk, &x360_vslot)) {
            x360_use_vbc = 1;
            voff = s_x360_vbc[x360_vslot].voff;
            ioff = s_x360_vbc[x360_vslot].ioff;
            gv = (GpuVert *)(void *)1;  /* cached in V.vbcache */
        } else if (V.vbcache.used + vbytes + 16 <= V.vbcache.size) {
            x360_vbc_insert = 1;
            gv = (GpuVert *)(void *)1;  /* allocated from V.vbcache after sync check */
        } else {
            V.vbc_reset_pending = 1;
            gv = (GpuVert *)ring_take(&V.vbuf, vbytes, 16, &voff);
        }
    } else {
        gv = (GpuVert *)ring_take(&V.vbuf, vbytes, 16, &voff);
    }
    {
        int un_new = 1;
        if (V.un_last_valid && V.un_last_epoch == V.epoch
            && !memcmp(&V.un_last, &un, sizeof un)) {
            un_new = 0;
            uoff = V.un_last_off;
            um = (void *)1;
        } else {
            um = ring_take(&V.ubuf, sizeof un, V.props.limits.minUniformBufferOffsetAlignment, &uoff);
        }
        if (vsh_new)
            vm = ring_take(&V.ubuf, vsz, V.props.limits.minUniformBufferOffsetAlignment, &vshoff);
        if (!gv || !um || (vsh_new && !vm) || V.sets_used == MAX_SETS) {
            if (!sync() || !begin_cmd())
                return;
            /* sync() may have reset V.vbcache; re-check cache eligibility cleanly */
            x360_use_vbc = 0;
            x360_vbc_insert = 0;
            if (x360_vbc_elig && x360_vbc_find(&x360_vk, &x360_vslot)) {
                x360_use_vbc = 1;
                voff = s_x360_vbc[x360_vslot].voff;
                ioff = s_x360_vbc[x360_vslot].ioff;
                gv = (GpuVert *)(void *)1;
            } else if (x360_vbc_elig && V.vbcache.used + vbytes + 16 <= V.vbcache.size) {
                x360_vbc_insert = 1;
                gv = (GpuVert *)(void *)1;
            } else {
                gv = (GpuVert *)ring_take(&V.vbuf, vbytes, 16, &voff);
            }
            un_new = 1;
            um = ring_take(&V.ubuf, sizeof un,
                           V.props.limits.minUniformBufferOffsetAlignment, &uoff);
            if (vsh) {                     /* the sync started a new epoch */
                vm = ring_take(&V.ubuf, vsz,
                               V.props.limits.minUniformBufferOffsetAlignment, &vshoff);
                if (!vm)
                    return;
            }
            if (!gv || !um)
                return;
            /* The textures checked above are still this epoch's images. */
            for (st = 0; st < 4; st++)
                views[st] = tex[st] ? get_tex(tex[st]) : V.white_view;
        }
        if (un_new) {
            memcpy(um, &un, sizeof un);
            V.un_last = un;
            V.un_last_off = uoff;
            V.un_last_epoch = V.epoch;
            V.un_last_valid = 1;
        }
    }
#else
    gv = (GpuVert *)ring_take(&V.vbuf, vbytes, 16, &voff);
    um = ring_take(&V.ubuf, sizeof un, V.props.limits.minUniformBufferOffsetAlignment, &uoff);
    if (vsh_new)
        vm = ring_take(&V.ubuf, vsz, V.props.limits.minUniformBufferOffsetAlignment, &vshoff);
    if (!gv || !um || (vsh_new && !vm) || V.sets_used == MAX_SETS) {
        if (!sync() || !begin_cmd())
            return;
        gv = (GpuVert *)ring_take(&V.vbuf, vbytes, 16, &voff);
        um = ring_take(&V.ubuf, sizeof un,
                       V.props.limits.minUniformBufferOffsetAlignment, &uoff);
        if (vsh) {                     /* the sync started a new epoch */
            vm = ring_take(&V.ubuf, vsz,
                           V.props.limits.minUniformBufferOffsetAlignment, &vshoff);
            if (!vm)
                return;
        }
        if (!gv || !um)
            return;
        /* The textures checked above are still this epoch's images. */
        for (st = 0; st < 4; st++)
            views[st] = tex[st] ? get_tex(tex[st]) : V.white_view;
    }
    memcpy(um, &un, sizeof un);
#endif
    if (vsh) {
#if defined(__ORBIS__)
        if (gf) {
            /* The constant block, then the guest vertex index of each corner. */
            const Nv2aGatherRec *g = (const Nv2aGatherRec *)vsh->gather;
            uint32_t *ix = (uint32_t *)((uint8_t *)gv + 256), k2;
            memcpy(gv, gf_konst, 256);
            if (!g->nu) {
                memcpy(ix, vsh->indices, (size_t)vsh->nindices * 4);
            } else {
                for (k2 = 0; k2 < vsh->nindices; k2++)
                    ix[k2] = g->data[vsh->indices[k2]];
            }
            if (gf_snap) {
                VkDeviceSize at = gf_snap_at;
                uint32_t a4;
                for (k2 = 0; k2 < vsh->nindices; k2++)
                    ix[k2] -= gf_min;
                for (a4 = 0; a4 < gf_narrays; a4++) {
                    size_t n = (size_t)(gf_max - gf_min + 1) * gf_strides[a4] + 4;
                    memcpy((uint8_t *)gv + at,
                           s_gram_base + gf_offs[a4] + (VkDeviceSize)gf_min * gf_strides[a4], n);
                    gf_offs[a4] = voff + at;         /* now an offset in the ring */
                    at += (n + 15) & ~(size_t)15;
                }
            }
            ioff = voff + 256;
        } else
#endif
        {
            td_ = vt_now();
#if defined(__XSDK__)
            s_x360_vl_cnt[x360_vl]++;
            if (x360_use_vbc) {
                s_x360_vbc_hits++;
            } else if (x360_vbc_insert) {
                void *cv = ring_take(&V.vbcache, vbytes, 16, &voff);
                if (cv) {
                    BE_STATE(1);
                    if (x360_vl == 1)
                        x360_gather_ffp_fast((const Nv2aGatherRec *)vsh->gather, (uint32_t *)cv);
                    else
                        x360_gather_ffp_full((const Nv2aGatherRec *)vsh->gather, (uint32_t *)cv);
                    BE_STATE(6);
                    ioff = voff + (VkDeviceSize)vsh->ninputs * x360_vstride;
                    if (x360_idx16)
                        x360_copy_indices16((uint8_t *)cv + (size_t)vsh->ninputs * x360_vstride,
                                            vsh->indices, vsh->nindices);
                    else
                        memcpy((uint8_t *)cv + (size_t)vsh->ninputs * x360_vstride, vsh->indices,
                               (size_t)vsh->nindices * 4);
                    x360_vk.voff = (uint32_t)voff;
                    x360_vk.ioff = (uint32_t)ioff;
                    if (!V.vbc_gen) V.vbc_gen = 1;
                    x360_vk.gen = V.vbc_gen;
                    s_x360_vbc[x360_vslot] = x360_vk;
                    x360_use_vbc = 1;
                    s_x360_vbc_misses++;
                } else {
                    return;
                }
            } else {
                if (x360_vl == 1) {
                    BE_STATE(1);
                    x360_gather_ffp_fast((const Nv2aGatherRec *)vsh->gather, (uint32_t *)(void *)gv);
                    BE_STATE(6);
                } else if (x360_vl == 2) {
                    BE_STATE(1);
                    x360_gather_ffp_full((const Nv2aGatherRec *)vsh->gather, (uint32_t *)(void *)gv);
                    BE_STATE(6);
                } else if (vsh->gather_fn) {
                    BE_STATE(1);
                    vsh->gather_fn(vsh->gather, (float (*)[16][4])(void *)gv);
                    BE_STATE(6);
                } else {
                    memcpy(gv, vsh->inputs, (size_t)vsh->ninputs * 256);
                }
                ioff = voff + (VkDeviceSize)vsh->ninputs * x360_vstride;
                if (x360_idx16)
                    x360_copy_indices16((uint8_t *)gv + (size_t)vsh->ninputs * x360_vstride,
                                        vsh->indices, vsh->nindices);
                else
                    memcpy((uint8_t *)gv + (size_t)vsh->ninputs * x360_vstride, vsh->indices,
                           (size_t)vsh->nindices * 4);
            }
#else
            if (vsh->gather_fn) {
                BE_STATE(1);
                vsh->gather_fn(vsh->gather, (float (*)[16][4])(void *)gv);
                BE_STATE(6);
            }
            else
                memcpy(gv, vsh->inputs, (size_t)vsh->ninputs * 256);
            ioff = voff + (VkDeviceSize)vsh->ninputs * 256;
            memcpy((uint8_t *)gv + (size_t)vsh->ninputs * 256, vsh->indices,
                   (size_t)vsh->nindices * 4);
#endif
            s_dt_gather += vt_now() - td_;
        }
        if (vm) {
            if (vsh_direct) {
                Nv2aVkVshUniforms *dv = (Nv2aVkVshUniforms *)vm;
                memcpy(dv->c, vsh->constants, sizeof dv->c);
#if defined(__XSDK__) || defined(NV2A_VPROG_PC_TEST)
                memcpy(dv->prog[0], vsh_p0, 16);       /* as above */
                memcpy(dv->prog[1], vsh_p1, 16);
                (void)vsh_ninstr;
#else
                memcpy(dv->prog, vsh->program, (size_t)vsh_ninstr * 16);
#endif
                memcpy(dv->p0, vsh_p0, 16);
                memcpy(dv->p1, vsh_p1, 16);
                V.vsh_last_prog_rev = vsh->prog_rev;
                V.vsh_last_const_rev = vsh->const_rev;
                memcpy(V.vsh_last_p0, vsh_p0, 16);
                memcpy(V.vsh_last_p1, vsh_p1, 16);
            } else {
#if defined(__XSDK__)
                if (vsh->ffp_f) {
                    Nv2aVkFfpUniforms *df = (Nv2aVkFfpUniforms *)vm;
                    Nv2aVkFfpUniforms *lf = (Nv2aVkFfpUniforms *)(void *)&V.vsh_last;
                    const uint32_t (*sk)[4] = vsh->ffp_k;
                    /* Write only active FFP uniform ranges into uncached GPU UBO RAM:
                     * 0..7 (composite + mv0), 20..22 (vpoff/scene/mat), 88 (fog plane);
                     * 8..19 only when skinned, 24..55 only when lit, 56..87 only when texgen. */
                    memcpy(df->f[0], vsh->ffp_f[0], 8 * 16);
                    if (sk[0][0])
                        memcpy(df->f[8], vsh->ffp_f[8], 12 * 16);
                    memcpy(df->f[20], vsh->ffp_f[20], 3 * 16);
                    if (sk[1][0] && sk[0][1])
                        memcpy(df->f[24], vsh->ffp_f[24], 32 * 16);
                    if (sk[1][3])
                        memcpy(df->f[56], vsh->ffp_f[56], 32 * 16);
                    if (vsh->fog_enable)
                        memcpy(df->f[88], vsh->ffp_f[88], 16);
                    memcpy(df->k, V.ffp_k_f, sizeof df->k);
                    memcpy(df->p0, vsh_p0, 16);
                    memcpy(df->p1, vsh_p1, 16);
                    memcpy(lf->f, vsh->ffp_f, sizeof lf->f);
                    memcpy(lf->p0, vsh_p0, 16);
                    memcpy(lf->p1, vsh_p1, 16);
                } else {
                    memcpy(vm, vsrc, vsz);
                    memcpy(&V.vsh_last, vsrc, vsz);
                }
#else
                memcpy(vm, vsrc, vsz);
                memcpy(&V.vsh_last, vsrc, vsz);
#endif
                V.vsh_last_prog_rev = 0;
                V.vsh_last_const_rev = 0;
            }
            V.vsh_last_size = vsz;
            V.vsh_last_off = vshoff;
            V.vsh_last_epoch = V.epoch;
            V.vsh_last_valid = 1;
        }
    }
    for (i = 0; !vsh && i < b->count; i++) {
        GpuVert *o = &gv[i];
        if (b->full) {
            const Nv2aVertexFull *f = &b->full[i];
            memcpy(o->pos, f->pos, sizeof o->pos);
            memcpy(o->d0, f->d0, sizeof o->d0);
            memcpy(o->d1, f->d1, sizeof o->d1);
            memcpy(o->t, f->tex, sizeof o->t);
            o->fog[0] = f->fog;
            o->fog[1] = o->fog[2] = o->fog[3] = 0.0f;
        } else {
            const Nv2aVertex *v = &b->vertices[i];
            float tw = tex[0] ? (float)tex[0]->width : 1.0f;
            float th = tex[0] ? (float)tex[0]->height : 1.0f;
            memset(o, 0, sizeof *o);
            o->pos[0] = v->x;
            o->pos[1] = v->y;
            o->pos[2] = v->z;
            o->pos[3] = 1.0f;
            nv2a_rc_unpack(v->diffuse, o->d0);
            for (k = 0; k < 4; k++)
                o->t[k][3] = 1.0f;
            o->t[0][0] = v->u / tw;
            o->t[0][1] = v->v / th;
            o->fog[0] = 1.0f;
        }
    }
#if defined(__ORBIS__)
    if (zi >= 0 && rs->depth_test_enable) {
        int wb = (int)sk.wbuffer != 0;
        float zm = 1.0f / zmax_of(ns);
        s_zst[wb].n++;
        s_zst[wb].write += rs->depth_write != 0;
        s_zst[wb].func[rs->depth_func & 7]++;
        if (vsh)
            s_zst[wb].gpu++;
        else
            for (i = 0; i < b->count; i++) {
                float d = wb ? gv[i].pos[3] * zm : gv[i].pos[2] * zm;
                if (s_zst[wb].n == 1 && i == 0) s_zst[wb].dmin = s_zst[wb].dmax = d;
                if (d < s_zst[wb].dmin) s_zst[wb].dmin = d;
                if (d > s_zst[wb].dmax) s_zst[wb].dmax = d;
            }
    }
#endif

    td_ = vt_now();
    BE_STATE(3);
#if defined(__ORBIS__) || defined(__XSDK__)
    /* Per-epoch descriptor set hash cache (2048 slots): every unique
     * (views[4], cviews[4], samps[4], vsz) is allocated and updated once per
     * epoch instead of once per draw. */
    typedef struct {
        VkDescriptorSet set;
        VkImageView views[4], cviews[4];
        VkSampler samps[4];
        VkDeviceSize vsz;
        uint32_t epoch;
    } DsEntry;
    static DsEntry ds_ht[2048];
    uint32_t ds_slot;
    {
        uint64_t dh = (uint64_t)vsz * 0x9e3779b97f4a7c15ull;
        for (st = 0; st < 4; st++) {
            dh = (dh ^ (uint64_t)(uintptr_t)views[st]) * 0x100000001b3ull;
            dh = (dh ^ (uint64_t)(uintptr_t)cviews[st]) * 0x100000001b3ull;
            dh = (dh ^ (uint64_t)(uintptr_t)samps[st]) * 0x100000001b3ull;
        }
        ds_slot = (uint32_t)((dh ^ (dh >> 16)) & 2047u);
    }
    {
        uint32_t probe;
        for (probe = 0; probe < 8; probe++) {
            DsEntry *e = &ds_ht[(ds_slot + probe) & 2047u];
            if (e->epoch != V.epoch) {
                ds_slot = (ds_slot + probe) & 2047u;
                break;
            }
            if (e->vsz == (VkDeviceSize)vsz
                && !memcmp(e->views, views, sizeof e->views)
                && !memcmp(e->cviews, cviews, sizeof e->cviews)
                && !memcmp(e->samps, samps, sizeof e->samps)) {
                set = e->set;
                goto have_set;
            }
        }
    }
#endif
    dai.descriptorPool = V.dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &V.dsl;
    if (vkAllocateDescriptorSets(V.dev, &dai, &set) != VK_SUCCESS)
        return;
    V.sets_used++;
    for (st = 0; st < 4; st++) {
        ii[st].sampler = samps[st];
        ii[st].imageView = views[st];
        ii[st].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ci[st] = ii[st];
        ci[st].imageView = cviews[st];
    }
    bi.buffer = V.ubuf.buf;
    bi.offset = 0;
    bi.range = sizeof un;
    memset(w, 0, sizeof w);
    w[0].sType = w[1].sType = w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = w[1].dstSet = w[2].dstSet = set;
    w[2].dstBinding = 5;
    w[2].descriptorCount = 4;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[2].pImageInfo = ci;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 4;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = ii;
    w[1].dstBinding = 4;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    w[1].pBufferInfo = &bi;
    bi9.buffer = V.ubuf.buf;
    bi9.offset = 0;
    bi9.range = vsz;
    w[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[3].dstSet = set;
    w[3].dstBinding = 9;
    w[3].descriptorCount = 1;
    w[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    w[3].pBufferInfo = &bi9;
    vkUpdateDescriptorSets(V.dev, 4, w, 0, NULL);
#if defined(__ORBIS__) || defined(__XSDK__)
    {
        DsEntry *e = &ds_ht[ds_slot];
        e->set = set;
        e->epoch = V.epoch;
        e->vsz = (VkDeviceSize)vsz;
        memcpy(e->views, views, sizeof e->views);
        memcpy(e->cviews, cviews, sizeof e->cviews);
        memcpy(e->samps, samps, sizeof e->samps);
    }
have_set:
#endif
    s_dt_desc += vt_now() - td_;
    td_ = vt_now();
    BE_STATE(4);

    if (!begin_pass(si, zi, &rp))
        return;
    pipe = get_pipe(&pk, rp, zi >= 0);
    s_dt_pipe += vt_now() - td_;
    if (!pipe)
        return;
    td_ = vt_now();
#if defined(__ORBIS__) || defined(__XSDK__)
    {   /* Rebinding the bound pipeline re-emits all its state */
        static VkPipeline bound;
        static uint32_t bound_gen;
        if (pipe != bound || bound_gen != s_bind_gen) {
            vkCmdBindPipeline(V.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            bound = pipe;
            bound_gen = s_bind_gen;
        }
    }
#else
    vkCmdBindPipeline(V.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
#endif
    set_viewport(ns, &V.surfs[si]);
#if defined(__XSDK__)
    {
        static uint32_t last_bc, last_cm, last_wm, last_sr, st_gen;
        if (st_gen != s_bind_gen || last_bc != rs->blend_color) {
            blend[0] = (float)((rs->blend_color >> 16) & 0xFF) / 255.0f;
            blend[1] = (float)((rs->blend_color >> 8) & 0xFF) / 255.0f;
            blend[2] = (float)(rs->blend_color & 0xFF) / 255.0f;
            blend[3] = (float)(rs->blend_color >> 24) / 255.0f;
            vkCmdSetBlendConstants(V.cmd, blend);
            last_bc = rs->blend_color;
        }
        if (zi >= 0) {
            uint32_t cm = rs->stencil_func_mask & 0xFF;
            uint32_t wm = rs->stencil_write_mask & 0xFF;
            uint32_t sr = rs->stencil_ref & 0xFF;
            if (st_gen != s_bind_gen || last_cm != cm) {
                vkCmdSetStencilCompareMask(V.cmd, VK_STENCIL_FACE_FRONT_AND_BACK, cm);
                last_cm = cm;
            }
            if (st_gen != s_bind_gen || last_wm != wm) {
                vkCmdSetStencilWriteMask(V.cmd, VK_STENCIL_FACE_FRONT_AND_BACK, wm);
                last_wm = wm;
            }
            if (st_gen != s_bind_gen || last_sr != sr) {
                vkCmdSetStencilReference(V.cmd, VK_STENCIL_FACE_FRONT_AND_BACK, sr);
                last_sr = sr;
            }
        }
        st_gen = s_bind_gen;
    }
#else
    blend[0] = (float)((rs->blend_color >> 16) & 0xFF) / 255.0f;
    blend[1] = (float)((rs->blend_color >> 8) & 0xFF) / 255.0f;
    blend[2] = (float)(rs->blend_color & 0xFF) / 255.0f;
    blend[3] = (float)(rs->blend_color >> 24) / 255.0f;
    vkCmdSetBlendConstants(V.cmd, blend);
    if (zi >= 0) {
        vkCmdSetStencilCompareMask(V.cmd, VK_STENCIL_FACE_FRONT_AND_BACK,
                                   rs->stencil_func_mask & 0xFF);
        vkCmdSetStencilWriteMask(V.cmd, VK_STENCIL_FACE_FRONT_AND_BACK,
                                 rs->stencil_write_mask & 0xFF);
        vkCmdSetStencilReference(V.cmd, VK_STENCIL_FACE_FRONT_AND_BACK,
                                 rs->stencil_ref & 0xFF);
    }
#endif
    uoff32 = (uint32_t)uoff;
    dyn[0] = uoff32;
    dyn[1] = (uint32_t)vshoff;            /* binding 9; 0 when unused */
    vkCmdBindDescriptorSets(V.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, V.layout, 0, 1,
                            &set, 2, dyn);
#if defined(__ORBIS__)
    if (gf) {
        VkBuffer bufs[16];
        VkDeviceSize o2[16];
        uint32_t nb;
        for (nb = 0; nb < gf_narrays; nb++) {
            bufs[nb] = gf_snap ? V.vbuf.buf : s_gram_buf;
            o2[nb] = gf_offs[nb];
        }
        if (gf_narrays < 16) {
            bufs[nb] = V.vbuf.buf;
            o2[nb] = voff;
            nb++;
        }
        vkCmdBindVertexBuffers(V.cmd, 0, nb, bufs, o2);
    } else
#endif
#if defined(__XSDK__)
    {
        VkBuffer vbuf_use = x360_use_vbc ? V.vbcache.buf : V.vbuf.buf;
        vkCmdBindVertexBuffers(V.cmd, 0, 1, &vbuf_use, &voff);
        if (vsh)
            vkCmdBindIndexBuffer(V.cmd, vbuf_use, ioff,
                                 x360_idx16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
    }
#else
    vkCmdBindVertexBuffers(V.cmd, 0, 1, &V.vbuf.buf, &voff);
    if (vsh)
        vkCmdBindIndexBuffer(V.cmd, V.vbuf.buf, ioff, VK_INDEX_TYPE_UINT32);
#endif
    pc[0] = 2.0f / (float)V.surfs[si].w;
    pc[1] = 2.0f / (float)V.surfs[si].h;
    pc[2] = 1.0f / zmax_of(ns);
    {
        static int snap = -1;
        if (snap < 0)
            snap = getenv("RECOMP_VK_NO_SNAP") == NULL;
        pc[3] = snap ? 16.0f : 0.0f;          /* vertex shader: 1/16 px snap */
    }
#if defined(__XSDK__)
    {
        static float last_pc[4];
        static uint32_t pc_gen;
        if (pc_gen != s_bind_gen || memcmp(last_pc, pc, sizeof pc) != 0) {
            vkCmdPushConstants(V.cmd, V.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof pc, pc);
            memcpy(last_pc, pc, sizeof pc);
            pc_gen = s_bind_gen;
        }
    }
#else
    vkCmdPushConstants(V.cmd, V.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof pc, pc);
#endif
    {
        int q = rs->zpass_enable && V.qpool && V.q_next < QUERY_POOL_SIZE && !V.q_reset;
        if (q)
            vkCmdBeginQuery(V.cmd, V.qpool, V.q_next,
                            V.precise_occlusion ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
        if (vsh)
            vkCmdDrawIndexed(V.cmd, vsh->nindices, 1, 0, 0, 0);
        else
            vkCmdDraw(V.cmd, b->count, 1, 0, 0);
        if (q) {
            uint32_t sc = V.surfs[si].sc ? V.surfs[si].sc : 1;
            vkCmdEndQuery(V.cmd, V.qpool, V.q_next);
            V.q_div[V.q_next] = (uint8_t)(sc * sc);
            V.q_next++;
        }
    }
    s_dt_rec += vt_now() - td_;
    if (zi >= 0 && rs->depth_test_enable && rs->depth_write) {
        V.zsurfs[zi].ver++;
        V.zsurfs[zi].wrote = ++V.zclock;
    }
    if (pk.color_mask) {
        V.surfs[si].dirty = 1;
        V.surfs[si].ver++;
        V.surfs[si].wrote = ++V.zclock;
    }
    V.draws++;
    V.tris += b->count / 3;
    if (++V.seg_draws >= SEGMENT_DRAWS) {
        td_ = vt_now();
        BE_STATE(5);
        kick();
        s_dt_kick += vt_now() - td_;
    }
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void vk_present_sync(void)
{
    static uint32_t frames;
    static double t0;
    static int stats = -1;
    /* frame pacing: the longest frame of the 60, what grew most in it, and
     * how many ran long (the average hides a stutter) */
    static double tf, vprev[VT_N], worst, wv[VT_N];
    static uint64_t up_prev, wup;
    static unsigned long100, long250, stall_rep;
    static unsigned s_hist[7];

    if (!V.ready)
        return;
    if (g_nv2a_flip_present)
        sync();
    else
        sync_mem();
    if (!t0)
        t0 = now_s();
    if (stats < 0)
        stats = getenv("RECOMP_VK_STATS") != NULL;
    if (stats) {
        double t = now_s(), dt = tf ? t - tf : 0;
        int k;
        if (dt > 0.100) long100++;
        if (dt > 0.500)
            fprintf(stderr, "[nv2a-vk] stall: %.0f ms between presents, ended at monotonic %.3f\n",
                    dt * 1e3, t);
        if (dt > 0.250)
            long250++;
        {
            static double stall_s = -1.0;
            if (stall_s < 0.0) {
                const char *se = getenv("RECOMP_STALL_MS");
                int sms = se ? atoi(se) : 0;
                stall_s = sms > 0 ? sms * 1e-3 : 0.250;
            }
            if (dt > stall_s) {
                extern void xbox_stall_report(double, double) __attribute__((weak));
                if (stall_rep++ < 3 && xbox_stall_report)
                    xbox_stall_report(tf, t);
            }
        }
        if (tf) {                      /* frame-interval histogram, ms */
            static const double edge[6] = { 0.020, 0.030, 0.036, 0.045, 0.060, 0.100 };
            int h = 0;
            while (h < 6 && dt >= edge[h]) h++;
            s_hist[h]++;
        }
        if (dt > worst) {
            worst = dt;
            for (k = 0; k < VT_N; k++) wv[k] = s_vt[k] - vprev[k];
            wup = V.tex_uploads - up_prev;
        }
        tf = t;
        memcpy(vprev, s_vt, sizeof vprev);
        up_prev = V.tex_uploads;
    }
    if (stats && ++frames % 60 == 0) {
        double t = now_s();
        char sbuf[1024];
        int sn = snprintf(sbuf, sizeof sbuf,
                "[nv2a-vk] pacing: longest frame %.0f ms (%llu texture uploads; ms submit %.0f hash %.0f"
                " decode %.0f surface hash %.0f display %.0f), frames over 100 ms %u, over 250 ms %u\n"
                "[nv2a-vk] frame intervals: <20ms %u, 20-30 %u, 30-36 %u, 36-45 %u, 45-60 %u, 60-100 %u, >100 %u\n"
                "[nv2a-vk] %u frames, %.1f fps: %llu draws %llu tris, %llu syncs, "
                "%llu texture uploads, %llu surface copies, %llu MB read back, %d shaders %d pipelines\n"
                "[nv2a-vk] draws in 60 frames: %llu, %.0f ms recording (%.1f us each): gather %.0f, descriptors %.0f, pass+pipeline %.0f, rec %.0f, kicks %.0f\n"
                "[nv2a-vk] ms in 60 frames: submit %.0f, wait %.0f, readback copy %.0f, texture hash %.0f, "
                "texture decode+stage %.0f, surface hash %.0f, display %.0f, syncs for texture reads %.0f\n"
#if defined(__XSDK__)
                "[nv2a-vk] x360 vlayout 60f: fast40 %u, full160 %u, vsh256 %u | vbcache hits %u misses %u | tex %d (%u slabs)\n"
#endif
                ,
                worst * 1e3, (unsigned long long)wup, wv[VT_SUBMIT] * 1e3, wv[VT_TEXHASH] * 1e3,
                wv[VT_DECODE] * 1e3, wv[VT_REFRESH] * 1e3, wv[VT_DISPLAY] * 1e3, long100, long250,
                s_hist[0], s_hist[1], s_hist[2], s_hist[3], s_hist[4], s_hist[5], s_hist[6],
                frames, 60.0 / (t - t0), (unsigned long long)V.draws, (unsigned long long)V.tris,
                (unsigned long long)V.syncs, (unsigned long long)V.tex_uploads,
                (unsigned long long)V.surf_copies, (unsigned long long)(V.readback_bytes >> 20), V.nshaders, V.npipes,
                s_dt_n, s_dt_total * 1e3, s_dt_n ? s_dt_total * 1e6 / s_dt_n : 0.0,
                s_dt_gather * 1e3, s_dt_desc * 1e3, s_dt_pipe * 1e3, s_dt_rec * 1e3, s_dt_kick * 1e3,
                s_vt[VT_SUBMIT] * 1e3, s_vt[VT_WAIT] * 1e3, s_vt[VT_READBACK] * 1e3, s_vt[VT_TEXHASH] * 1e3,
                s_vt[VT_DECODE] * 1e3, s_vt[VT_REFRESH] * 1e3, s_vt[VT_DISPLAY] * 1e3, s_vt[VT_FLUSHSYNC] * 1e3
#if defined(__XSDK__)
                , s_x360_vl_cnt[1], s_x360_vl_cnt[2], s_x360_vl_cnt[0],
                s_x360_vbc_hits, s_x360_vbc_misses, V.ntexs, s_ntex_slabs
#endif
                );
        if (sn > 0) {
            size_t len = (size_t)sn < sizeof sbuf ? (size_t)sn : sizeof sbuf - 1;
            fwrite(sbuf, 1, len, stderr);
        }
        memset(s_hist, 0, sizeof s_hist);
        worst = 0;
        long100 = long250 = stall_rep = 0;
        s_dt_total = s_dt_desc = s_dt_pipe = s_dt_kick = s_dt_gather = s_dt_rec = 0; s_dt_n = 0;
#if defined(__XSDK__)
        s_x360_vl_cnt[0] = s_x360_vl_cnt[1] = s_x360_vl_cnt[2] = 0;
        s_x360_vbc_hits = s_x360_vbc_misses = 0;
#endif
#if defined(__ORBIS__)
        {
            int w;
            for (w = 0; w < 2; w++) {
                fprintf(stderr, "[nv2a-vk] depth %s: %u tested draws (%u on GPU, %u write), depth %.6g..%.6g, "
                        "func never/less/eq/le/gt/ne/ge/always %u/%u/%u/%u/%u/%u/%u/%u\n",
                        w ? "W-buffer" : "normal", s_zst[w].n, s_zst[w].gpu, s_zst[w].write,
                        s_zst[w].dmin, s_zst[w].dmax,
                        s_zst[w].func[0], s_zst[w].func[1], s_zst[w].func[2], s_zst[w].func[3],
                        s_zst[w].func[4], s_zst[w].func[5], s_zst[w].func[6], s_zst[w].func[7]);
            }
            fprintf(stderr, "[nv2a-vk] depth clears %u, value %.6g..%.6g\n", s_zclr_n, s_zclr_min, s_zclr_max);
            memset(s_zst, 0, sizeof s_zst);
            s_zclr_n = 0; s_zclr_min = 9; s_zclr_max = -9;
        }
        if (s_gfetch == 1) {
            fprintf(stderr, "[nv2a-vk] gfetch 60f: hit %u, miss inline %u fmt %u (last t=%u sz=%u) align %u range %u full %u, layouts %u\n",
                    s_gf_hit, s_gf_miss[0], s_gf_miss[1], s_gf_mtype, s_gf_msize,
                    s_gf_miss[2], s_gf_miss[3], s_gf_miss[4], s_nvlayouts);
            s_gf_hit = 0;
            memset(s_gf_miss, 0, sizeof s_gf_miss);
        }
#endif
        memset(s_vt, 0, sizeof s_vt);
        memset(vprev, 0, sizeof vprev);
        t0 = t;
    }
}

/* RECOMP_VK_SURF_STATS: which surfaces were drawn into, every 60 flips --
 * how a render-to-texture pass (a map, a portrait) is found. */
/* RECOMP_VK_DBG=<file>: a number read from the file every 30 flips, its
 * bits turning state off in every pipeline while the title runs: 1 stencil
 * test, 2 blending, 4 depth test, 8 culling. A test switch only. s_vk_dbg is
 * declared above get_pipe. */

static void dbg_poll(void)
{
    static const char *path = (const char *)-1;
    static uint32_t flips;
    FILE *f;
    if (path == (const char *)-1)
        path = getenv("RECOMP_VK_DBG");
    if (!path || ++flips % 30)
        return;
    f = fopen(path, "r");
    if (f) {
        unsigned v = 0;
        if (fscanf(f, "%u", &v) == 1 && v != s_vk_dbg) {
            s_vk_dbg = v;
            fprintf(stderr, "[nv2a-vk] debug switches %u\n", v);
        }
        fclose(f);
    }
}

static void surf_stats(void)
{
    static int on = -1;
    static uint32_t flips, last_ver[256];
    int i;
    if (on < 0)
        on = getenv("RECOMP_VK_SURF_STATS") != NULL;
    if (!on || ++flips % 60)
        return;
    for (i = 0; i < V.nsurfs && i < 256; i++) {
        Surf *s = &V.surfs[i];
        if (s->ver != last_ver[i] && !(s->w == 640 && s->h == 480))
            fprintf(stderr, "[nv2a-vk] flip %u: surface %08X %ux%u%s drawn %u\n", flips,
                    s->va, s->w, s->h, s->swz ? " swz" : "", s->ver - last_ver[i]);
        last_ver[i] = s->ver;
    }
}

static void vk_flip(void)
{
#if defined(__ORBIS__) || defined(__XSDK__)
    s_vk_frames++;
#endif
    surf_stats();
    dbg_poll();
    drawdiag();
}

/* Guest memory under a surface changed without a draw (a 2D blit): the
 * surface image is stale, so it is read again. The executor synced first,
 * so nothing is dirty. */
static void vk_guest_write(uint32_t va, uint32_t bytes)
{
    int i;
    if (!V.ready)
        return;
    for (i = 0; i < V.nsurfs; i++) {
        Surf *s = &V.surfs[i];
        uint32_t lo = s->va & 0x0FFFFFFFu, hi = lo + s->pitch * s->h, a = va & 0x0FFFFFFFu;
        if (a < hi && lo < a + bytes) {
            if (!V.recording && !begin_cmd())
                return;
            end_pass();
            surf_upload(s);
            s->ver++;
        }
    }
}

/* The surface holding [va, va + pitch * rows) at this pitch, -1 if none. */
static int surf_at(uint32_t va, uint32_t pitch, uint32_t bpp)
{
    int i;
    for (i = 0; i < V.nsurfs; i++) {
        Surf *s = &V.surfs[i];
        if ((s->va & 0x0FFFFFFFu) == (va & 0x0FFFFFFFu) && s->pitch == pitch
            && s->bpp == bpp && !s->swz)
            return i;
    }
    return -1;
}

static int vk_blit(uint32_t src_va, uint32_t src_pitch, uint32_t sx, uint32_t sy,
                   uint32_t dst_va, uint32_t dst_pitch, uint32_t dx, uint32_t dy,
                   uint32_t w, uint32_t h, uint32_t bpp)
{
    int si, di;
    Surf *s, *d;
    VkImageCopy c;

    if (!V.ready)
        return 0;
    si = surf_at(src_va, src_pitch, bpp);
    di = surf_at(dst_va, dst_pitch, bpp);
    if (si < 0 || di < 0 || si == di)
        return 0;
    s = &V.surfs[si];
    d = &V.surfs[di];
    if (s->fmt != d->fmt || s->sc != d->sc || sx + w > s->w || sy + h > s->h || dx + w > d->w || dy + h > d->h)
        return 0;
    if (!V.recording && !begin_cmd())
        return 0;
    end_pass();
    barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    barrier(d->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    memset(&c, 0, sizeof c);
    c.srcSubresource.aspectMask = c.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    c.srcSubresource.layerCount = c.dstSubresource.layerCount = 1;
    c.srcOffset.x = (int32_t)(sx * s->sc); c.srcOffset.y = (int32_t)(sy * s->sc);
    c.dstOffset.x = (int32_t)(dx * s->sc); c.dstOffset.y = (int32_t)(dy * s->sc);
    c.extent.width = w * s->sc; c.extent.height = h * s->sc; c.extent.depth = 1;
    vkCmdCopyImage(V.cmd, s->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   d->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    barrier(d->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    d->dirty = 1;
    d->ver++;
    d->wrote = ++V.zclock;
    return 1;
}

/* The frame the window is about to show, at the render scale: called by the
 * window presenter on this thread, after the flip's sync. The surface at
 * `va` qualifies when it is scaled and guest memory still holds exactly its
 * last write-back -- the CPU drawing over a frame (a video) changes the
 * memory, and the window then takes guest memory as before. The pixels stay
 * valid until the next call into this back end. */
int nv2a_vk_hires_frame(uint32_t va, uint32_t pitch, const uint8_t **px,
                        uint32_t *w, uint32_t *h, uint32_t *bpp)
{
    int i;

    if (!V.ready || !V.scale || V.scale < 2)
        return 0;
    for (i = 0; i < V.nsurfs; i++) {
        Surf *s = &V.surfs[i];
        VkBufferImageCopy c;
        VkDeviceSize off;
        uint32_t fw, fh;

        if ((s->va & 0x0FFFFFFFu) != (va & 0x0FFFFFFFu) || s->pitch != pitch
            || s->sc < 2 || s->swz || s->dirty)
            continue;
        if (hash_bytes(guest(s->va), (size_t)s->pitch * s->h) != s->mhash)
            return 0;
        fw = s->w * s->sc;
        fh = s->h * s->sc;
        if (!V.recording && !begin_cmd())
            return 0;
        end_pass();
        if (!ring_take(&V.stage, (VkDeviceSize)fw * fh * s->bpp, 256, &off))
            return 0;
        barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        memset(&c, 0, sizeof c);
        c.bufferOffset = off;
        c.bufferRowLength = fw;
        c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        c.imageSubresource.layerCount = 1;
        c.imageExtent.width = fw;
        c.imageExtent.height = fh;
        c.imageExtent.depth = 1;
        vkCmdCopyImageToBuffer(V.cmd, s->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               V.stage.buf, 1, &c);
        barrier(s->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        if (!sync())                       /* waits; the ring's bytes stay put */
            return 0;
        *px = V.stage.map + off;
        *w = fw;
        *h = fh;
        *bpp = s->bpp;
        return 1;
    }
    return 0;
}

static Nv2aBackend s_vk_backend = { vk_clear, vk_draw, vk_flip, vk_guest_write, vk_blit,
                                     vk_report_clear, vk_report_get, vk_report_poll, 0 };

int nv2a_vk_register(void)
{
    if (!ensure())
        return 0;
    s_vk_backend.gpu_vertex_programs = V.vs_prog != VK_NULL_HANDLE;
    s_vk_backend.gpu_ffp = V.vs_ffp != VK_NULL_HANDLE;
#if defined(__XSDK__) || defined(NV2A_VPROG_PC_TEST)
    s_vk_backend.program_ok = vk_program_ok;
#endif
    nv2a_backend_register_with_present_sync(&s_vk_backend, vk_present_sync);
    nv2a_backend_set_full_only(1);
    return 1;
}

#if defined(__XSDK__) || defined(__ORBIS__)
/* ---- Console display (Xbox 360 / PS4) -----------------------------------
 *
 * Neither console has a desktop window system: the frame the window presenter
 * would show (fb_present_sdl.c, on this back end's thread after the flip's
 * sync) is drawn here onto a Vulkan swapchain (VK_KHR_display on Xbox 360,
 * VideoOut-backed swapchain via vulkan-ps4 on PS4), 4:3 centred (pillarboxed)
 * on the 16:9 output. */
static struct {
    int failed, ready;
    VkSurfaceKHR surface;
    VkSwapchainKHR swap;
    VkExtent2D ext;
    uint32_t nimg;
    VkImage img[4];
    VkImageView view[4];
    VkFramebuffer fb[4];
    VkRenderPass rp;
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkSemaphore acq, done;
    Ring up;
    VkImage src;
    VkDeviceMemory src_mem;
    VkImageView src_view;
    uint32_t sw, sh;
    VkSampler samp;
    VkDescriptorSetLayout dsl;
    VkDescriptorPool dpool;
    VkDescriptorSet ds;
    VkPipelineLayout pl;
    VkPipeline pipe;
} D;

static const char *const s_disp_vs =
    "#version 450\n"
    "layout(location = 0) out vec2 uv;\n"
    "void main() {\n"
    "    float x = gl_VertexIndex == 1 ? 2.0 : 0.0;\n"
    "    float y = gl_VertexIndex == 2 ? 2.0 : 0.0;\n"
    "    uv = vec2(x, y);\n"
    "    gl_Position = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);\n"
    "}\n";
static const char *const s_disp_fs =
    "#version 450\n"
    "layout(set = 0, binding = 0) uniform sampler2D tex;\n"
    "layout(location = 0) in vec2 uv;\n"
    "layout(location = 0) out vec4 col;\n"
    "void main() { col = vec4(texture(tex, uv).rgb, 1.0); }\n";

#define DISP_FAIL(what) do { fprintf(stderr, "[nv2a-vk] display: %s failed\n", what); D.failed = 1; return 0; } while (0)

static int disp_init(void)
{
    uint32_t i;
#if !defined(__ORBIS__)
    uint32_t dc = 1, mc = 1;
    VkDisplayPropertiesKHR dp;
    VkDisplayModePropertiesKHR mp;
    VkDisplaySurfaceCreateInfoKHR dsci = { VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR };
    VkSurfaceCapabilitiesKHR caps;
#endif
    VkSwapchainCreateInfoKHR sci = { VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
    VkAttachmentDescription ad;
    VkAttachmentReference ar = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sd;
    VkRenderPassCreateInfo rpci = { VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkSemaphoreCreateInfo semci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    VkSamplerCreateInfo smci = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    VkDescriptorSetLayoutBinding b = { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
    VkDescriptorSetLayoutCreateInfo dlci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };

#if defined(__ORBIS__)
    /* PS4 (vulkan-ps4): vkCreateSwapchainKHR opens GnmVideoOut directly. */
    D.surface = VK_NULL_HANDLE;
    D.ext.width = 1920;
    D.ext.height = 1080;
    sci.surface = D.surface;
    sci.minImageCount = 3;
#else
    if (vkGetPhysicalDeviceDisplayPropertiesKHR(V.phys, &dc, &dp) != VK_SUCCESS || !dc
            || vkGetDisplayModePropertiesKHR(V.phys, dp.display, &mc, &mp) != VK_SUCCESS || !mc)
        DISP_FAIL("VK_KHR_display query");
    dsci.displayMode = mp.displayMode;
    dsci.transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    dsci.alphaMode = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR;
    dsci.imageExtent = mp.parameters.visibleRegion;
    if (vkCreateDisplayPlaneSurfaceKHR(V.inst, &dsci, NULL, &D.surface) != VK_SUCCESS)
        DISP_FAIL("vkCreateDisplayPlaneSurfaceKHR");
    D.ext = mp.parameters.visibleRegion;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(V.phys, D.surface, &caps);
    if (caps.currentExtent.width != 0xFFFFFFFFu && caps.currentExtent.width)
        D.ext = caps.currentExtent;
    sci.surface = D.surface;
    sci.minImageCount = caps.minImageCount < 2 ? 2 : caps.minImageCount;
    if (caps.maxImageCount && sci.minImageCount > caps.maxImageCount)
        sci.minImageCount = caps.maxImageCount;
#endif
    sci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sci.imageExtent = D.ext;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;
    if (vkCreateSwapchainKHR(V.dev, &sci, NULL, &D.swap) != VK_SUCCESS)
        DISP_FAIL("vkCreateSwapchainKHR");
    D.nimg = 4;
    if (vkGetSwapchainImagesKHR(V.dev, D.swap, &D.nimg, D.img) != VK_SUCCESS)
        DISP_FAIL("vkGetSwapchainImagesKHR");

    memset(&ad, 0, sizeof ad);
    ad.format = VK_FORMAT_B8G8R8A8_UNORM;
    ad.samples = VK_SAMPLE_COUNT_1_BIT;
    ad.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ad.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ad.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ad.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    ad.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ad.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    memset(&sd, 0, sizeof sd);
    sd.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sd.colorAttachmentCount = 1;
    sd.pColorAttachments = &ar;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &ad;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sd;
    if (vkCreateRenderPass(V.dev, &rpci, NULL, &D.rp) != VK_SUCCESS)
        DISP_FAIL("vkCreateRenderPass");
    for (i = 0; i < D.nimg; i++) {
        VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        VkFramebufferCreateInfo fbi = { VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        vi.image = D.img[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_B8G8R8A8_UNORM;
        vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vi.subresourceRange.levelCount = 1;
        vi.subresourceRange.layerCount = 1;
        if (vkCreateImageView(V.dev, &vi, NULL, &D.view[i]) != VK_SUCCESS)
            DISP_FAIL("swapchain image view");
        fbi.renderPass = D.rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &D.view[i];
        fbi.width = D.ext.width;
        fbi.height = D.ext.height;
        fbi.layers = 1;
        if (vkCreateFramebuffer(V.dev, &fbi, NULL, &D.fb[i]) != VK_SUCCESS)
            DISP_FAIL("swapchain framebuffer");
    }

    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = V.qfam;
    if (vkCreateCommandPool(V.dev, &pci, NULL, &D.pool) != VK_SUCCESS)
        DISP_FAIL("command pool");
    cai.commandPool = D.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(V.dev, &cai, &D.cmd) != VK_SUCCESS)
        DISP_FAIL("command buffer");
    if (vkCreateFence(V.dev, &fci, NULL, &D.fence) != VK_SUCCESS
            || vkCreateSemaphore(V.dev, &semci, NULL, &D.acq) != VK_SUCCESS
            || vkCreateSemaphore(V.dev, &semci, NULL, &D.done) != VK_SUCCESS)
        DISP_FAIL("sync objects");

    smci.magFilter = smci.minFilter = VK_FILTER_LINEAR;
    smci.addressModeU = smci.addressModeV = smci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    smci.maxLod = 0.0f;
    if (vkCreateSampler(V.dev, &smci, NULL, &D.samp) != VK_SUCCESS)
        DISP_FAIL("sampler");
    dlci.bindingCount = 1;
    dlci.pBindings = &b;
    if (vkCreateDescriptorSetLayout(V.dev, &dlci, NULL, &D.dsl) != VK_SUCCESS)
        DISP_FAIL("descriptor set layout");
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(V.dev, &dpci, NULL, &D.dpool) != VK_SUCCESS)
        DISP_FAIL("descriptor pool");
    dsai.descriptorPool = D.dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &D.dsl;
    if (vkAllocateDescriptorSets(V.dev, &dsai, &D.ds) != VK_SUCCESS)
        DISP_FAIL("descriptor set");
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &D.dsl;
    if (vkCreatePipelineLayout(V.dev, &plci, NULL, &D.pl) != VK_SUCCESS)
        DISP_FAIL("pipeline layout");

    {
        VkShaderModule vs = make_module(s_disp_vs, 0), fs = make_module(s_disp_fs, 1);
        VkPipelineShaderStageCreateInfo st[2];
        VkPipelineVertexInputStateCreateInfo vin = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        VkPipelineColorBlendAttachmentState cba;
        VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dy = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        VkGraphicsPipelineCreateInfo gp = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
        VkResult r;

        if (!vs || !fs)
            DISP_FAIL("present shaders");
        memset(st, 0, sizeof st);
        st[0].sType = st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vs;
        st[0].pName = "main";
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = fs;
        st[1].pName = "main";
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        vp.viewportCount = 1;
        vp.scissorCount = 1;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        memset(&cba, 0, sizeof cba);
        cba.colorWriteMask = 0xF;
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn;
        gp.stageCount = 2;
        gp.pStages = st;
        gp.pVertexInputState = &vin;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vp;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &dy;
        gp.layout = D.pl;
        gp.renderPass = D.rp;
        r = vkCreateGraphicsPipelines(V.dev, VK_NULL_HANDLE, 1, &gp, NULL, &D.pipe);
        vkDestroyShaderModule(V.dev, vs, NULL);
        vkDestroyShaderModule(V.dev, fs, NULL);
        if (r != VK_SUCCESS)
            DISP_FAIL("present pipeline");
    }
    fprintf(stderr, "[nv2a-vk] display: %u-image swapchain %ux%u\n", D.nimg, D.ext.width, D.ext.height);
    D.ready = 1;
    return 1;
}

/* The source image, w x h; remade when the frame size changes. */
static int disp_source(uint32_t w, uint32_t h, int need_up)
{
    VkImageCreateInfo ii = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    VkDescriptorImageInfo dii;
    VkWriteDescriptorSet wds = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };

    if (D.src && D.sw == w && D.sh == h && (!need_up || (VkDeviceSize)w * h * 4 <= D.up.size))
        return 1;
    /* The upload buffer: one frame of B8G8R8A8, grown when a CPU frame needs more. */
    if (need_up && (VkDeviceSize)w * h * 4 > D.up.size) {
        if (D.up.buf) {
            vkUnmapMemory(V.dev, D.up.mem);
            vkDestroyBuffer(V.dev, D.up.buf, NULL);
            vkFreeMemory(V.dev, D.up.mem, NULL);
            memset(&D.up, 0, sizeof D.up);
        }
        if (!ring_init(&D.up, (VkDeviceSize)w * h * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
            fprintf(stderr, "[nv2a-vk] display: upload buffer (%u KB) failed\n", w * h * 4 / 1024);
            return 0;
        }
    }
    if (D.src) {
        vkDestroyImageView(V.dev, D.src_view, NULL);
        vkDestroyImage(V.dev, D.src, NULL);
        vkFreeMemory(V.dev, D.src_mem, NULL);
        D.src = VK_NULL_HANDLE;
    }
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_B8G8R8A8_UNORM;
    ii.extent.width = w;
    ii.extent.height = h;
    ii.extent.depth = 1;
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(V.dev, &ii, NULL, &D.src) != VK_SUCCESS || !alloc_bind_image(D.src, &D.src_mem))
        DISP_FAIL("source image");
    vi.image = D.src;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = VK_FORMAT_B8G8R8A8_UNORM;
    vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange.levelCount = 1;
    vi.subresourceRange.layerCount = 1;
    if (vkCreateImageView(V.dev, &vi, NULL, &D.src_view) != VK_SUCCESS)
        DISP_FAIL("source view");
    dii.sampler = D.samp;
    dii.imageView = D.src_view;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    wds.dstSet = D.ds;
    wds.dstBinding = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds.pImageInfo = &dii;
    vkUpdateDescriptorSets(V.dev, 1, &wds, 0, NULL);
    D.sw = w;
    D.sh = h;
    return 1;
}

/* Shows one frame: w x h pixels, bpp 4 (X8R8G8B8, guest byte order) or 2
 * (R5G6B5, little-endian), rows packed. Called on this back end's thread. */
static int display_frame(const uint8_t *px, const Surf *gs, uint32_t w, uint32_t h, uint32_t bpp);
int nv2a_vk_display_frame(const uint8_t *px, uint32_t w, uint32_t h, uint32_t bpp)
{
    int r;
    VT0K(VT_DISPLAY);
    r = display_frame(px, NULL, w, h, bpp);
    VT_ADD(VT_DISPLAY);
    return r;
}

/* Shows the w x h top-left of the X8R8G8B8 surface at va straight from its
 * image, on the GPU: 1 when shown. 0 leaves it to guest memory, written back
 * first if a lazy write-back left it behind: the surface isn't one drawn
 * here at 1x, or the CPU has written its memory since (a video). */
int nv2a_vk_display_surface(uint32_t va, uint32_t pitch, uint32_t w, uint32_t h)
{
    int i, r = 0;
    VT0K(VT_DISPLAY);
    if (!V.ready || D.failed)
        return 0;
    for (i = 0; i < V.nsurfs; i++) {
        Surf *s = &V.surfs[i];
        int same;
        if ((s->va & 0x0FFFFFFFu) != (va & 0x0FFFFFFFu) || s->pitch != pitch)
            continue;
        same = hash_bytes(guest(s->va), (size_t)s->pitch * s->h) == s->mhash;
        if (w && same && s->bpp == 4 && s->fmt == VK_FORMAT_B8G8R8A8_UNORM
#if !defined(__ORBIS__)
            && s->sc == 1
#endif
            && !s->swz && s->w >= w && s->h >= h && !s->dirty)
            r = display_frame(NULL, s, w * s->sc, h * s->sc, 4);
        else if (s->stale && same)
            sync_mem();                 /* written back, for guest memory's frame */
        else if (s->stale)
            s->stale = 0;               /* the CPU drew over it since: memory's frame it is
                                         * (and the image's, at its next use: surf_refresh) */
        break;
    }
    VT_ADD(VT_DISPLAY);
    return r;
}

static int display_frame_now(const uint8_t *px, const Surf *gs, uint32_t w, uint32_t h, uint32_t bpp);

#if defined(__XSDK__) || defined(__ORBIS__)
static int s_disp_inflight;
/* xsdk's _exit closes the presenter, the display and the GPU from whichever
 * thread exits; a frame being presented meanwhile asserts in
 * xsdk_present_begin, and that abort's second _exit froze the console (off
 * the network until powered off, 2026-12-01). nv2a_vk_display_stop, before
 * an exit, waits out the frame in flight and keeps further ones out. A flag,
 * not a pthread mutex: <pthread.h> brings unistd's sync() into this file.
 * Only the exit ever contends, so a busy frame is skipped, not waited for. */
static int s_disp_busy;
static int display_frame(const uint8_t *px, const Surf *gs, uint32_t w, uint32_t h, uint32_t bpp)
{
    int r;
    if (__atomic_exchange_n(&s_disp_busy, 1, __ATOMIC_ACQUIRE))
        return 0;
    r = display_frame_now(px, gs, w, h, bpp);
    __atomic_store_n(&s_disp_busy, 0, __ATOMIC_RELEASE);
    return r;
}
void nv2a_vk_display_stop(void)
{
    while (__atomic_exchange_n(&s_disp_busy, 1, __ATOMIC_ACQUIRE))
        ;                               /* held until the title ends */
#if defined(__XSDK__)
    if (s_disp_inflight && V.dev && D.fence) {
        vkWaitForFences(V.dev, 1, &D.fence, VK_TRUE, UINT64_MAX);
        s_disp_inflight = 0;
    }
#endif
}
#else
static int display_frame(const uint8_t *px, const Surf *gs, uint32_t w, uint32_t h, uint32_t bpp)
{
    return display_frame_now(px, gs, w, h, bpp);
}
void nv2a_vk_display_stop(void)
{
}
#endif

static int display_frame_now(const uint8_t *px, const Surf *gs, uint32_t w, uint32_t h, uint32_t bpp)
{
    uint32_t idx, i;
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkBufferImageCopy c;
    VkRenderPassBeginInfo rbi = { VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    VkClearValue clr;
    VkViewport vp;
    VkRect2D sc;
    VkPipelineStageFlags wst = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    VkPresentInfoKHR pi = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
    VkImageMemoryBarrier b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    uint32_t *dst;
    uint32_t dw, dh;

    if (!V.ready || D.failed || (bpp != 4 && bpp != 2))
        return 0;
    if (!D.ready && !disp_init())
        return 0;
#if defined(__ORBIS__) || defined(__XSDK__)
    /* The last frame's display work, waited for here, before its upload
     * buffer and command buffer are reused, rather than right after its
     * present (and before disp_source may remake them): the walker runs on while the GPU shows it (15% of its time). */
    if (s_disp_inflight) {
        vkWaitForFences(V.dev, 1, &D.fence, VK_TRUE, UINT64_MAX);
        s_disp_inflight = 0;
    }
#endif
    if (!disp_source(w, h, gs == NULL))
        return 0;
    if (vkAcquireNextImageKHR(V.dev, D.swap, UINT64_MAX, D.acq, VK_NULL_HANDLE, &idx) != VK_SUCCESS)
        return 0;

    /* X8R8G8B8 in guest memory is B,G,R,X bytes: B8G8R8A8 as it stands. */
    dst = (uint32_t *)D.up.map;
    if (gs) {
        /* from the surface's image, below */
    } else if (bpp == 4) {
        memcpy(dst, px, (size_t)w * h * 4);
    } else {
        uint8_t *o = D.up.map;
        for (i = 0; i < w * h; i++) {
            uint32_t v = (uint32_t)px[2 * i] | (uint32_t)px[2 * i + 1] << 8;
            uint32_t r = (v >> 11) & 31, g = (v >> 5) & 63, bl = v & 31;
            o[4 * i + 0] = (uint8_t)(bl << 3 | bl >> 2);
            o[4 * i + 1] = (uint8_t)(g << 2 | g >> 4);
            o[4 * i + 2] = (uint8_t)(r << 3 | r >> 2);
            o[4 * i + 3] = 0xFF;
        }
    }

    vkResetCommandBuffer(D.cmd, 0);
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(D.cmd, &bi);
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = D.src;
    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange.levelCount = 1;
    b.subresourceRange.layerCount = 1;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(D.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, NULL, 0, NULL, 1, &b);
    if (gs) {
        VkImageBlit ic;
        VkImageMemoryBarrier sb = b;
        sb.image = gs->img;
        sb.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        sb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        sb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        sb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(D.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, NULL, 0, NULL, 1, &sb);
        /* A blit, not a copy: vulkan4xenon draws a blit on the GPU, where a
         * whole-level copy goes a row at a time through the CPU. */
        memset(&ic, 0, sizeof ic);
        ic.srcSubresource.aspectMask = ic.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ic.srcSubresource.layerCount = ic.dstSubresource.layerCount = 1;
        ic.srcOffsets[1].x = ic.dstOffsets[1].x = (int32_t)w;
        ic.srcOffsets[1].y = ic.dstOffsets[1].y = (int32_t)h;
        ic.srcOffsets[1].z = ic.dstOffsets[1].z = 1;
        vkCmdBlitImage(D.cmd, gs->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       D.src, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic, VK_FILTER_NEAREST);
        sb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        sb.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        sb.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        sb.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        vkCmdPipelineBarrier(D.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, NULL, 0, NULL, 1, &sb);
    } else {
        memset(&c, 0, sizeof c);
        c.bufferRowLength = w;
        c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        c.imageSubresource.layerCount = 1;
        c.imageExtent.width = w;
        c.imageExtent.height = h;
        c.imageExtent.depth = 1;
        vkCmdCopyBufferToImage(D.cmd, D.up.buf, D.src, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    }
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(D.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, NULL, 0, NULL, 1, &b);

    memset(&clr, 0, sizeof clr);
    rbi.renderPass = D.rp;
    rbi.framebuffer = D.fb[idx];
    rbi.renderArea.extent = D.ext;
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clr;
    vkCmdBeginRenderPass(D.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    /* 16:9 when RECOMP_VIDEO_WIDESCREEN=1, else 4:3, as tall as the output, centred. */
    {
        static int wide = -1;
        if (wide < 0) {
            const char *e = getenv("RECOMP_VIDEO_WIDESCREEN");
            wide = e && strcmp(e, "1") == 0;
        }
        dh = D.ext.height;
        dw = wide ? (dh * 16 / 9) : (dh * 4 / 3);
        if (dw > D.ext.width) {
            dw = D.ext.width;
            dh = wide ? (dw * 9 / 16) : (dw * 3 / 4);
        }
    }
    vp.x = (float)((D.ext.width - dw) / 2);
    vp.y = (float)((D.ext.height - dh) / 2);
    vp.width = (float)dw;
    vp.height = (float)dh;
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;
    sc.offset.x = (int32_t)vp.x;
    sc.offset.y = (int32_t)vp.y;
    sc.extent.width = dw;
    sc.extent.height = dh;
    vkCmdSetViewport(D.cmd, 0, 1, &vp);
    vkCmdSetScissor(D.cmd, 0, 1, &sc);
    vkCmdBindPipeline(D.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, D.pipe);
    vkCmdBindDescriptorSets(D.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, D.pl, 0, 1, &D.ds, 0, NULL);
    vkCmdDraw(D.cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(D.cmd);
    vkEndCommandBuffer(D.cmd);

    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &D.acq;
    si.pWaitDstStageMask = &wst;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &D.cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &D.done;
    vkResetFences(V.dev, 1, &D.fence);
    if (vkQueueSubmit(V.queue, 1, &si, D.fence) != VK_SUCCESS)
        return 0;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &D.done;
    pi.swapchainCount = 1;
    pi.pSwapchains = &D.swap;
    pi.pImageIndices = &idx;
    vkQueuePresentKHR(V.queue, &pi);
    /* The upload buffer and command buffer are reused next frame. */
#if defined(__ORBIS__) || defined(__XSDK__)
    s_disp_inflight = 1;
#else
    vkWaitForFences(V.dev, 1, &D.fence, VK_TRUE, UINT64_MAX);
#endif
    {
        static uint32_t shown;
        if (!shown++)
            fprintf(stderr, "[nv2a-vk] display: first frame shown (%ux%u, %u bpp)\n", w, h, bpp * 8);
    }
    return 1;
}
#endif
