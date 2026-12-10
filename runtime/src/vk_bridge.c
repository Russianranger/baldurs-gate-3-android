#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef __ANDROID__
#include <android/log.h>
#include <android/native_window.h>
#define VK_USE_PLATFORM_ANDROID_KHR
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BG3VK", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "BG3VK", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "BG3VK", __VA_ARGS__)
#else
#define LOGI(...) do { fprintf(stderr, "[vk] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define LOGW(...) do { fprintf(stderr, "[vk][WARN] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define LOGE(...) do { fprintf(stderr, "[vk][ERR] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#endif

#include <vulkan/vulkan.h>

/* ============================================================================
 * Native Vulkan 1.3 Direct SysV -> ARM64/x86-64 Bridge
 *
 * BG3 loads libvulkan.so.1 via dlopen/dlsym("vkGetInstanceProcAddr") and calls
 * ~200 Vulkan functions directly. Because almost all Vulkan functions take only
 * integer/pointer/handle arguments (64-bit LP64 identical on x86-64 & ARM64!),
 * we handle the ~10 float-arg functions explicitly and forward every other vk*
 * function directly with zero translation overhead!
 *
 * Surface bridge on Android:
 *   - Advertise VK_KHR_xlib_surface in vkEnumerateInstanceExtensionProperties
 *   - Replace VK_KHR_xlib_surface with VK_KHR_android_surface in vkCreateInstance
 *   - Implement vkCreateXlibSurfaceKHR via vkCreateAndroidSurfaceKHR(ANativeWindow*)
 *   - Sanitize VkSwapchainCreateInfoKHR (preTransform, compositeAlpha, minImageCount)
 * ============================================================================ */

static void *g_vk_lib = NULL;
static PFN_vkGetInstanceProcAddr g_vk_gipa = NULL;
static PFN_vkGetDeviceProcAddr g_vk_gdpa = NULL;
static VkInstance g_vk_instance = VK_NULL_HANDLE;
static pthread_mutex_t g_vk_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct VkSymCache {
    char name[96];
    void *host_fn;
    uint64_t tramp_va;
} VkSymCache;

#define MAX_VK_SYMS 512
static VkSymCache g_vk_syms[MAX_VK_SYMS];
static int g_vk_sym_count = 0;

/* Generic integer/pointer/handle Vulkan dispatcher (handles up to 12 integer/pointer args). */
typedef uint64_t (*VkGenericFn)(uint64_t, uint64_t, uint64_t, uint64_t,
                                uint64_t, uint64_t, uint64_t, uint64_t,
                                uint64_t, uint64_t, uint64_t, uint64_t);

static int32_t vk_generic_tramp(SeCpu *c, void *ctx) {
    VkGenericFn fn = (VkGenericFn)ctx;
    uint64_t r = fn(
        SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c),
        SYSV_ARG3(c), SYSV_ARG4(c), SYSV_ARG5(c),
        sysv_stack_arg(c, 0), sysv_stack_arg(c, 1),
        sysv_stack_arg(c, 2), sysv_stack_arg(c, 3),
        sysv_stack_arg(c, 4), sysv_stack_arg(c, 5)
    );
    return sysv_ret(c, r);
}

/* Exact-arity zero-stack-read fast thunks for hot per-frame vkCmd* / vkQueue* calls. */
typedef uint64_t (*VkFn1)(uint64_t);
typedef uint64_t (*VkFn2)(uint64_t, uint64_t);
typedef uint64_t (*VkFn3)(uint64_t, uint64_t, uint64_t);
typedef uint64_t (*VkFn4)(uint64_t, uint64_t, uint64_t, uint64_t);
typedef uint64_t (*VkFn5)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
typedef uint64_t (*VkFn6)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
typedef uint64_t (*VkFn8)(uint64_t, uint64_t, uint64_t, uint64_t,
                          uint64_t, uint64_t, uint64_t, uint64_t);
typedef uint64_t (*VkFn10)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                           uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

/* Direct 1-arg CodeTable thunks for hot per-frame Vulkan functions:
 * JIT callers hit the inline 1-slot CodeTable fast-path and BLR straight here
 * with zero Rust helper frame, zero call_depth churn, and zero bg3_dispatch lookup! */
#define DEF_VK_DIR1(fnname) \
    static VkFn1 g_vkd_##fnname = NULL; \
    static int32_t vk_dir_##fnname(SeCpu *c) { \
        return sysv_ret(c, g_vkd_##fnname(SYSV_ARG0(c))); \
    }
#define DEF_VK_DIR2(fnname) \
    static VkFn2 g_vkd_##fnname = NULL; \
    static int32_t vk_dir_##fnname(SeCpu *c) { \
        return sysv_ret(c, g_vkd_##fnname(SYSV_ARG0(c), SYSV_ARG1(c))); \
    }
#define DEF_VK_DIR3(fnname) \
    static VkFn3 g_vkd_##fnname = NULL; \
    static int32_t vk_dir_##fnname(SeCpu *c) { \
        return sysv_ret(c, g_vkd_##fnname(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c))); \
    }
#define DEF_VK_DIR4(fnname) \
    static VkFn4 g_vkd_##fnname = NULL; \
    static int32_t vk_dir_##fnname(SeCpu *c) { \
        return sysv_ret(c, g_vkd_##fnname(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c))); \
    }
#define DEF_VK_DIR5(fnname) \
    static VkFn5 g_vkd_##fnname = NULL; \
    static int32_t vk_dir_##fnname(SeCpu *c) { \
        return sysv_ret(c, g_vkd_##fnname(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c), SYSV_ARG4(c))); \
    }
#define DEF_VK_DIR6(fnname) \
    static VkFn6 g_vkd_##fnname = NULL; \
    static int32_t vk_dir_##fnname(SeCpu *c) { \
        return sysv_ret(c, g_vkd_##fnname(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c), SYSV_ARG4(c), SYSV_ARG5(c))); \
    }
#define DEF_VK_DIR8(fnname) \
    static VkFn8 g_vkd_##fnname = NULL; \
    static int32_t vk_dir_##fnname(SeCpu *c) { \
        return sysv_ret(c, g_vkd_##fnname(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c), \
                                          SYSV_ARG4(c), SYSV_ARG5(c), sysv_stack_arg(c, 0), sysv_stack_arg(c, 1))); \
    }
#define DEF_VK_DIR10(fnname) \
    static VkFn10 g_vkd_##fnname = NULL; \
    static int32_t vk_dir_##fnname(SeCpu *c) { \
        return sysv_ret(c, g_vkd_##fnname(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c), SYSV_ARG4(c), \
                                          SYSV_ARG5(c), sysv_stack_arg(c, 0), sysv_stack_arg(c, 1), \
                                          sysv_stack_arg(c, 2), sysv_stack_arg(c, 3))); \
    }

DEF_VK_DIR1(vkEndCommandBuffer)
DEF_VK_DIR1(vkCmdEndRenderPass)
DEF_VK_DIR1(vkCmdEndRendering)
DEF_VK_DIR1(vkCmdEndRenderingKHR)
DEF_VK_DIR2(vkBeginCommandBuffer)
DEF_VK_DIR2(vkResetCommandBuffer)
DEF_VK_DIR2(vkCmdBeginRendering)
DEF_VK_DIR2(vkCmdBeginRenderingKHR)
DEF_VK_DIR2(vkCmdNextSubpass)
DEF_VK_DIR2(vkCmdPipelineBarrier2)
DEF_VK_DIR2(vkCmdPipelineBarrier2KHR)
DEF_VK_DIR2(vkGetFenceStatus)
DEF_VK_DIR3(vkCmdBindPipeline)
DEF_VK_DIR3(vkCmdBeginRenderPass)
DEF_VK_DIR3(vkCmdDispatchIndirect)
DEF_VK_DIR3(vkCmdExecuteCommands)
DEF_VK_DIR3(vkCmdEndQuery)
DEF_VK_DIR3(vkResetFences)
DEF_VK_DIR3(vkCmdSetStencilReference)
DEF_VK_DIR3(vkCmdSetStencilCompareMask)
DEF_VK_DIR3(vkCmdSetStencilWriteMask)
DEF_VK_DIR4(vkCmdBindIndexBuffer)
DEF_VK_DIR4(vkCmdSetViewport)
DEF_VK_DIR4(vkCmdSetScissor)
DEF_VK_DIR4(vkCmdDispatch)
DEF_VK_DIR4(vkCmdBeginQuery)
DEF_VK_DIR4(vkCmdResetQueryPool)
DEF_VK_DIR4(vkCmdWriteTimestamp)
DEF_VK_DIR4(vkQueueSubmit)
DEF_VK_DIR4(vkQueueSubmit2)
DEF_VK_DIR4(vkQueueSubmit2KHR)
DEF_VK_DIR5(vkCmdDraw)
DEF_VK_DIR5(vkCmdDrawIndirect)
DEF_VK_DIR5(vkCmdDrawIndexedIndirect)
DEF_VK_DIR5(vkCmdBindVertexBuffers)
DEF_VK_DIR5(vkCmdCopyBuffer)
DEF_VK_DIR5(vkCmdFillBuffer)
DEF_VK_DIR5(vkCmdUpdateBuffer)
static uint64_t vk_now_ns(void);
static uint64_t g_vk_acq_acc_ns = 0;
static uint64_t g_vk_fence_acc_ns = 0;
int g_bg3_present_tid = 0;
uint64_t g_bg3_present_sleep_ns = 0;
uint64_t g_bg3_yield_cnt = 0;
uint64_t g_bg3_futex_cnt = 0;

DEF_VK_DIR5(vkUpdateDescriptorSets)
static VkFn5 g_vkd_vkWaitForFences = NULL;
static int32_t vk_dir_vkWaitForFences(SeCpu *c) {
    uint64_t t0 = vk_now_ns();
    uint64_t r = g_vkd_vkWaitForFences(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c), SYSV_ARG4(c));
    uint64_t dt = vk_now_ns() - t0;
    if (dt > 50000ULL) __atomic_fetch_add(&g_vk_fence_acc_ns, dt, __ATOMIC_RELAXED);
    if (__builtin_expect((int32_t)r < 0, 0)) {
        static int logged_err = 0;
        if (logged_err < 5) {
            logged_err++;
            LOGE("vkWaitForFences -> %d (dt=%.1fms)", (int)(int32_t)r, (double)dt / 1e6);
        }
    }
    return sysv_ret(c, r);
}
DEF_VK_DIR6(vkCmdDrawIndexed)
DEF_VK_DIR6(vkCmdPushConstants)
DEF_VK_DIR6(vkCmdCopyBufferToImage)
DEF_VK_DIR6(vkCmdCopyImageToBuffer)
DEF_VK_DIR8(vkCmdBindDescriptorSets)
DEF_VK_DIR10(vkCmdPipelineBarrier)

#define TRY_REG_VK_DIR(n, fnname) \
    if (strcmp(name, #fnname) == 0) { \
        g_vkd_##fnname = (VkFn##n)host_fn; \
        if ((n) <= 8 && strcmp(#fnname, "vkWaitForFences") != 0) { \
            va = bg3_register_fast_trampoline(tname, vk_dir_##fnname, host_fn); \
            w64_jit_register_fast_sysv(va, host_fn); \
        } else { \
            va = bg3_register_trampoline(tname, vk_dir_##fnname); \
            w64_jit_register_direct(va, (const void *)vk_dir_##fnname); \
        } \
    } else

static VkPhysicalDevice g_vk_phys_dev = VK_NULL_HANDLE;

typedef struct VkCheckedCtx {
    VkGenericFn fn;
    char name[64];
} VkCheckedCtx;

static int32_t vk_checked_tramp(SeCpu *c, void *ctx) {
    VkCheckedCtx *cc = (VkCheckedCtx *)ctx;
    uint64_t r = cc->fn(
        SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c),
        SYSV_ARG3(c), SYSV_ARG4(c), SYSV_ARG5(c),
        sysv_stack_arg(c, 0), sysv_stack_arg(c, 1),
        sysv_stack_arg(c, 2), sysv_stack_arg(c, 3),
        sysv_stack_arg(c, 4), sysv_stack_arg(c, 5)
    );
    if ((int32_t)r < 0 && !(((int32_t)r == VK_ERROR_OUT_OF_POOL_MEMORY || (int32_t)r == VK_ERROR_FRAGMENTED_POOL) && strcmp(cc->name, "vkAllocateDescriptorSets") == 0)) {
        LOGW("%s returned VkResult=%d", cc->name, (int32_t)r);
    }
    return sysv_ret(c, r);
}

/* Explicit float-argument Vulkan thunks (SysV passes floats in xmm0..xmmN). */
static int32_t vk_thunk_CmdSetLineWidth(SeCpu *c, void *ctx) {
    PFN_vkCmdSetLineWidth fn = (PFN_vkCmdSetLineWidth)ctx;
    fn((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c), sysv_farg_f(c, 0));
    return sysv_ret_void(c);
}
static int32_t vk_thunk_CmdSetDepthBias(SeCpu *c, void *ctx) {
    PFN_vkCmdSetDepthBias fn = (PFN_vkCmdSetDepthBias)ctx;
    fn((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
       sysv_farg_f(c, 0), sysv_farg_f(c, 1), sysv_farg_f(c, 2));
    return sysv_ret_void(c);
}
static int32_t vk_thunk_CmdSetDepthBounds(SeCpu *c, void *ctx) {
    PFN_vkCmdSetDepthBounds fn = (PFN_vkCmdSetDepthBounds)ctx;
    fn((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
       sysv_farg_f(c, 0), sysv_farg_f(c, 1));
    return sysv_ret_void(c);
}
static int32_t vk_thunk_CmdSetBlendConstants(SeCpu *c, void *ctx) {
    /* blendConstants is const float[4] (a pointer in rsi -> integer arg!). */
    PFN_vkCmdSetBlendConstants fn = (PFN_vkCmdSetBlendConstants)ctx;
    fn((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c), (const float *)(uintptr_t)SYSV_ARG1(c));
    return sysv_ret_void(c);
}
static int32_t vk_thunk_CmdSetFragmentShadingRateKHR(SeCpu *c, void *ctx) {
    typedef void (*Fn)(VkCommandBuffer, const VkExtent2D *, const void *);
    ((Fn)ctx)((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
              (const VkExtent2D *)(uintptr_t)SYSV_ARG1(c),
              (const void *)(uintptr_t)SYSV_ARG2(c));
    return sysv_ret_void(c);
}

/* Instance extension enumeration: advertise VK_KHR_xlib_surface on Android! */
static int32_t vk_custom_EnumerateInstanceExtensionProperties(SeCpu *c, void *ctx) {
    PFN_vkEnumerateInstanceExtensionProperties fn = (PFN_vkEnumerateInstanceExtensionProperties)ctx;
    const char *layer = (const char *)(uintptr_t)SYSV_ARG0(c);
    uint32_t *count = (uint32_t *)(uintptr_t)SYSV_ARG1(c);
    VkExtensionProperties *props = (VkExtensionProperties *)(uintptr_t)SYSV_ARG2(c);
#ifdef __ANDROID__
    if (!layer && count) {
        if (!props) {
            uint32_t n = 0;
            VkResult r = fn(NULL, &n, NULL);
            if (r == VK_SUCCESS) *count = n + 1; /* + VK_KHR_xlib_surface */
            return sysv_ret(c, (uint64_t)(int64_t)r);
        } else {
            uint32_t cap = *count;
            uint32_t n = cap > 0 ? cap - 1 : 0;
            VkResult r = fn(NULL, &n, props);
            if ((r == VK_SUCCESS || r == VK_INCOMPLETE) && n < cap) {
                memset(&props[n], 0, sizeof(props[n]));
                snprintf(props[n].extensionName, VK_MAX_EXTENSION_NAME_SIZE, "VK_KHR_xlib_surface");
                props[n].specVersion = 6;
                *count = n + 1;
            } else {
                *count = n;
            }
            return sysv_ret(c, (uint64_t)(int64_t)r);
        }
    }
#endif
    VkResult r = fn(layer, count, props);
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

/* Instance creation: swap VK_KHR_xlib_surface -> VK_KHR_android_surface on Android,
 * strip unsupported optional debug/wayland extensions cleanly. */
static int32_t vk_custom_CreateInstance(SeCpu *c, void *ctx) {
    PFN_vkCreateInstance fn = (PFN_vkCreateInstance)ctx;
    const VkInstanceCreateInfo *in = (const VkInstanceCreateInfo *)(uintptr_t)SYSV_ARG0(c);
    const VkAllocationCallbacks *alloc = (const VkAllocationCallbacks *)(uintptr_t)SYSV_ARG1(c);
    VkInstance *out_inst = (VkInstance *)(uintptr_t)SYSV_ARG2(c);
    (void)alloc; /* Ignore guest allocator callbacks (would need SysV thunking). */

    if (!in || !out_inst) return sysv_ret(c, (uint64_t)(int64_t)VK_ERROR_INITIALIZATION_FAILED);

    VkInstanceCreateInfo ci = *in;
    const char *exts[64];
    uint32_t ec = 0;
#ifdef __ANDROID__
    int has_android_surf = 0;
#endif
    for (uint32_t i = 0; i < in->enabledExtensionCount && ec < 62; i++) {
        const char *e = in->ppEnabledExtensionNames[i];
        if (!e) continue;
        LOGI("vkCreateInstance req ext: %s", e);
#ifdef __ANDROID__
        if (strcmp(e, "VK_KHR_xlib_surface") == 0 || strcmp(e, "VK_KHR_wayland_surface") == 0) {
            if (!has_android_surf) {
                exts[ec++] = "VK_KHR_android_surface";
                has_android_surf = 1;
            }
            continue;
        }
#endif
        exts[ec++] = e;
    }
    ci.enabledExtensionCount = ec;
    ci.ppEnabledExtensionNames = exts;
    ci.enabledLayerCount = 0;
    ci.ppEnabledLayerNames = NULL;

    VkResult r = fn(&ci, NULL, out_inst);
    LOGI("vkCreateInstance -> %d (inst=%p)", r, (void *)*out_inst);
    if (r == VK_SUCCESS) {
        g_vk_instance = *out_inst;
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

/* Filter problematic Adreno compute/subgroup extensions on Android so BG3 uses standard FP32 paths.
 * BG3_ALLOW_FP16=1 / BG3_ALLOW_SUBGRP=1 allow benchmarking native Adreno FP16 & subgroup control. */
static int is_blocked_dev_ext(const char *name) {
#ifdef __ANDROID__
    if (!name) return 1;
    if (strcmp(name, "VK_EXT_subgroup_size_control") == 0) {
        const char *e = getenv("BG3_ALLOW_SUBGRP");
        return !(e && e[0] == '1');
    }
    if (strcmp(name, "VK_KHR_shader_float16_int8") == 0) {
        const char *e = getenv("BG3_ALLOW_FP16");
        return !(e && e[0] == '1');
    }
    const char *blk = getenv("BG3_BLOCK_EXT");
    if (blk && blk[0] && strstr(blk, name)) {
        return 1;
    }
#else
    (void)name;
#endif
    return 0;
}

/* ============================================================================
 * Hardware Vulkan GPU Pass Profiler (enabled only when BG3_VK_PROFILE=1)
 * Uses core Vulkan 1.2/1.3 timestamp queries + host reset for exact Adreno
 * microsecond pass/dispatch breakdown without pipeline stalls.
 * ============================================================================ */
#define PROF_MAX_SLOTS 2048
#define PROF_MAX_RECS  1024
#define PROF_HT_SIZE   4096
#define PROF_HT_MASK   (PROF_HT_SIZE - 1)

typedef struct ProfRPInfo {
    uint64_t handle;
    uint64_t load_rp; /* Cloned LOAD-op render pass for temporal shadow cascade reuse */
    uint32_t att_cnt;
    uint32_t fmts[8];
    uint8_t load_ops[8];
    uint8_t store_ops[8];
    uint8_t depth_idx;
} ProfRPInfo;

typedef struct ProfFBInfo {
    uint64_t handle;
    uint64_t rp;
    uint32_t w, h;
} ProfFBInfo;

typedef struct ProfCBInfo {
    uint64_t handle;
    uint32_t level;
    int32_t open_rec;
    uint32_t cur_draws;
    uint32_t cur_cpipe;
    uint64_t cur_cpipe_h;
    uint64_t cur_cvrs3_prep;
    uint8_t skip_draws;
    uint8_t in_zpre_rp;
    uint8_t skip_gpipe;
    uint8_t is_vt_cpipe;
    uint8_t is_cvrs3_cpipe;
} ProfCBInfo;

typedef struct ProfPipeInfo {
    uint64_t handle;
    uint32_t id;
} ProfPipeInfo;

typedef struct ProfShaderInfo {
    uint64_t handle;
    uint32_t exec_model;
    uint32_t wg_x, wg_y, wg_z;
    uint32_t bytes;
    uint32_t falu;
    uint32_t tex;
    uint32_t imgw;
    uint32_t fp16_dec;
    uint8_t is_cvrs3;
} ProfShaderInfo;

typedef struct ProfRec {
    uint32_t slot;
    uint32_t draws;
    uint32_t kind; /* 1=RP, 2=DRP, 3=DISP, 4=DISPI */
    uint32_t a, b, c;
    char desc[64];
} ProfRec;

static int g_prof_on = -1;
static int g_vrs_mode = -1;     /* BG3_VRS: 0=off, 1=safe smooth-pass only (1x1 G-Buffer!), 2+=legacy G-Buffer VRS */
static int g_shad_mode = -1;    /* BG3_SHAD: 0=off, 1=safe distant sun cascades only (k>=2), 2+=aggressive */
static int g_skip_vel = -1;     /* BG3_SKIP_VEL: 0=off (default=0 for FSR2/TAA safety), 1=skip 1080p velocity draws */
static int g_ubwc_opt = -1;     /* BG3_UBWC: 0=off, 1=G-Buffer UBWC + RO-depth STORE_OP_NONE (Android default=1) */
static int g_vt_amort = -1;     /* BG3_VT_AMORT: 0=off, 1=amortize heavy VT feedback compute 1/3 frames (default=0) */
static int g_has_store_op_none = 0; /* Set when device supports Vulkan 1.3 or VK_KHR_load_store_op_none */
static PFN_vkCmdSetFragmentShadingRateKHR g_vrs_cmd = NULL;
static uint64_t g_frame_idx = 0;
static uint32_t g_frame_shad_cs_idx = 0;
static uint32_t g_frame_shad_ls_idx = 0;
static uint32_t g_frame_shad_pt_idx = 0;
static uint32_t g_cpipe_next_id = 1;
static ProfPipeInfo g_prof_cpipes[PROF_HT_SIZE];
static ProfShaderInfo g_prof_shaders[PROF_HT_SIZE];
#define ZPRE_HT_SIZE 16384
#define ZPRE_HT_MASK (ZPRE_HT_SIZE - 1)
static uint64_t g_discard_shaders[ZPRE_HT_SIZE];
static uint64_t g_zpre_skip_pipes[ZPRE_HT_SIZE];
static uint64_t g_vt_amort_pipes[ZPRE_HT_SIZE];

typedef struct Cvrs3PipeMap {
    uint64_t pipe;
    uint64_t prep_pipe;
} Cvrs3PipeMap;
static Cvrs3PipeMap g_cvrs3_pipe_map[ZPRE_HT_SIZE];

typedef struct Cvrs3LayoutCache {
    VkPipelineLayout layout;
    VkPipeline prep_pipe;
} Cvrs3LayoutCache;
#define CVRS3_LAYOUT_CACHE_MAX 64
static Cvrs3LayoutCache g_cvrs3_layouts[CVRS3_LAYOUT_CACHE_MAX];
static int g_cvrs3_layout_cnt = 0;

/* Packed Wave64 CVRS (mode=3) GPU scratch buffer + per-layout 1-thread prep compute pipeline */
static VkDevice g_cvrs_dev = VK_NULL_HANDLE;
static PFN_vkCreateComputePipelines g_cvrs_ccp = NULL;
static VkShaderModule g_cvrs_prep_sm = VK_NULL_HANDLE;
static VkBuffer g_cvrs_buf = VK_NULL_HANDLE;
static VkDeviceMemory g_cvrs_mem = VK_NULL_HANDLE;
static VkDeviceAddress g_cvrs_bda = 0;
static VkDeviceAddress g_cvrs_meta_bda = 0;
static VkPipelineLayout g_cvrs_prep_layout = VK_NULL_HANDLE;
static VkPipeline g_cvrs_prep_pipe = VK_NULL_HANDLE;
static PFN_vkCmdCopyBuffer g_cvrs_cmd_copy = NULL;
static PFN_vkCmdPipelineBarrier g_cvrs_cmd_barrier = NULL;
static PFN_vkCmdBindPipeline g_cvrs_cmd_bind = NULL;
static PFN_vkCmdDispatch g_cvrs_cmd_disp = NULL;
static PFN_vkCmdUpdateBuffer g_cvrs_cmd_upd = NULL;

static PFN_vkCmdBeginRenderPass2 g_vkd_vkCmdBeginRenderPass2 = NULL;
static PFN_vkCmdEndRenderPass2 g_vkd_vkCmdEndRenderPass2 = NULL;
static PFN_vkCmdBeginRenderPass2 g_vkd_vkCmdBeginRenderPass2KHR = NULL;
static PFN_vkCmdEndRenderPass2 g_vkd_vkCmdEndRenderPass2KHR = NULL;

/* Clean-room 1-thread indirect dispatch packer (LocalSize 1x1x1, PhysicalStorageBuffer64, 0 descriptor sets).
 * Reads n = buf[0] (offset 0), writes {(n+3)>>2, buf[1], buf[2], n} at offset 16..31.
 * Placeholders: lo32 at word 109 (0x11223344), hi32 at word 113 (0x55667788). */
static const uint32_t k_cvrs_prep_spv[273] = {
    0x07230203u, 0x00010500u, 0x0008000bu, 0x00000035u, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u,
    0x000014e3u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
    0x000014e4u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u,
    0x00000004u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00050048u, 0x00000008u, 0x00000000u,
    0x00000023u, 0x00000000u, 0x00050048u, 0x00000008u, 0x00000001u, 0x00000023u, 0x00000004u, 0x00050048u,
    0x00000008u, 0x00000002u, 0x00000023u, 0x00000008u, 0x00050048u, 0x00000008u, 0x00000003u, 0x00000023u,
    0x0000000cu, 0x00050048u, 0x00000008u, 0x00000004u, 0x00000023u, 0x00000010u, 0x00050048u, 0x00000008u,
    0x00000005u, 0x00000023u, 0x00000014u, 0x00050048u, 0x00000008u, 0x00000006u, 0x00000023u, 0x00000018u,
    0x00050048u, 0x00000008u, 0x00000007u, 0x00000023u, 0x0000001cu, 0x00030047u, 0x00000008u, 0x00000002u,
    0x00040047u, 0x00000034u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
    0x00000002u, 0x00030027u, 0x00000006u, 0x000014e5u, 0x00040015u, 0x00000007u, 0x00000020u, 0x00000000u,
    0x000a001eu, 0x00000008u, 0x00000007u, 0x00000007u, 0x00000007u, 0x00000007u, 0x00000007u, 0x00000007u,
    0x00000007u, 0x00000007u, 0x00040020u, 0x00000006u, 0x000014e5u, 0x00000008u, 0x00040017u, 0x0000000bu,
    0x00000007u, 0x00000002u, 0x0004002bu, 0x00000007u, 0x0000000cu, 0x11223344u, 0x0004002bu, 0x00000007u,
    0x0000000du, 0x55667788u, 0x0005002cu, 0x0000000bu, 0x0000000eu, 0x0000000cu, 0x0000000du, 0x00040015u,
    0x00000013u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000013u, 0x00000014u, 0x00000000u, 0x00040020u,
    0x00000015u, 0x000014e5u, 0x00000007u, 0x0004002bu, 0x00000013u, 0x00000019u, 0x00000004u, 0x0004002bu,
    0x00000007u, 0x0000001bu, 0x00000003u, 0x0004002bu, 0x00000007u, 0x0000001du, 0x00000002u, 0x0004002bu,
    0x00000013u, 0x00000021u, 0x00000005u, 0x0004002bu, 0x00000013u, 0x00000023u, 0x00000001u, 0x0004002bu,
    0x00000013u, 0x00000028u, 0x00000006u, 0x0004002bu, 0x00000013u, 0x0000002au, 0x00000002u, 0x0004002bu,
    0x00000013u, 0x0000002fu, 0x00000007u, 0x00040017u, 0x00000032u, 0x00000007u, 0x00000003u, 0x0004002bu,
    0x00000007u, 0x00000033u, 0x00000001u, 0x0006002cu, 0x00000032u, 0x00000034u, 0x00000033u, 0x00000033u,
    0x00000033u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
    0x0004007cu, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x00050041u, 0x00000015u, 0x00000016u, 0x0000000fu,
    0x00000014u, 0x0006003du, 0x00000007u, 0x00000017u, 0x00000016u, 0x00000002u, 0x00000004u, 0x00050080u,
    0x00000007u, 0x0000001cu, 0x00000017u, 0x0000001bu, 0x000500c2u, 0x00000007u, 0x0000001eu, 0x0000001cu,
    0x0000001du, 0x00050041u, 0x00000015u, 0x0000001fu, 0x0000000fu, 0x00000019u, 0x0005003eu, 0x0000001fu,
    0x0000001eu, 0x00000002u, 0x00000004u, 0x00050041u, 0x00000015u, 0x00000024u, 0x0000000fu, 0x00000023u,
    0x0006003du, 0x00000007u, 0x00000025u, 0x00000024u, 0x00000002u, 0x00000004u, 0x00050041u, 0x00000015u,
    0x00000026u, 0x0000000fu, 0x00000021u, 0x0005003eu, 0x00000026u, 0x00000025u, 0x00000002u, 0x00000004u,
    0x00050041u, 0x00000015u, 0x0000002bu, 0x0000000fu, 0x0000002au, 0x0006003du, 0x00000007u, 0x0000002cu,
    0x0000002bu, 0x00000002u, 0x00000004u, 0x00050041u, 0x00000015u, 0x0000002du, 0x0000000fu, 0x00000028u,
    0x0005003eu, 0x0000002du, 0x0000002cu, 0x00000002u, 0x00000004u, 0x00050041u, 0x00000015u, 0x00000031u,
    0x0000000fu, 0x0000002fu, 0x0005003eu, 0x00000031u, 0x00000017u, 0x00000002u, 0x00000004u, 0x000100fdu,
    0x00010038u,
};

static VkDevice g_prof_dev = VK_NULL_HANDLE;
static VkQueryPool g_prof_pool = VK_NULL_HANDLE;
static float g_prof_ts_period = 1.0f;
static PFN_vkCmdWriteTimestamp g_prof_cmd_ts = NULL;
static PFN_vkResetQueryPool g_prof_reset_qp = NULL;
static PFN_vkGetQueryPoolResults g_prof_get_qpr = NULL;
static volatile int g_prof_state = 0; /* 0=idle, 1=capturing, 2=wait_readback */
static int g_prof_wait_frames = 0;
static uint32_t g_prof_slot = 0;
static uint32_t g_prof_rec_cnt = 0;
static ProfRec g_prof_recs[PROF_MAX_RECS];
static ProfRPInfo g_prof_rps[PROF_HT_SIZE];
static ProfFBInfo g_prof_fbs[PROF_HT_SIZE];
static ProfCBInfo g_prof_cbs[PROF_HT_SIZE];
static pthread_mutex_t g_prof_meta_lock = PTHREAD_MUTEX_INITIALIZER;

static uint64_t g_pf_rp = 0, g_pf_drp = 0, g_pf_draw = 0, g_pf_drawidx = 0;
static uint64_t g_pf_drawind = 0, g_pf_disp = 0, g_pf_dispi = 0, g_pf_bar = 0;
static uint64_t g_pf_zpre_skip = 0, g_pf_zpre_kept = 0;
static uint32_t g_stat_zp_skip = 0, g_stat_zp_disc = 0, g_stat_zp_cull0 = 0;
static uint32_t g_stat_gb_eq_nodisc = 0, g_stat_gb_eq_disc = 0, g_stat_gb_eq_cull0 = 0, g_stat_gb_w1 = 0;
static int g_cvrs_mode = -1;     /* BG3_CVRS: 0=off (default=0 for native 1x1 sharp lighting), 1=2x1, 2=2x2, 3=Wave64 4-tile packed 2x2 */
static int g_fast_dither = -1;   /* BG3_FAST_DITHER: 0=off (native BG3 16x16 dither resolve), 1=opt-in 2-tap horizontal resolve */
static int g_fp16_mode = -1;     /* BG3_FP16: 0=off, 1=fragment RelaxedPrecision, 2=fragment+compute */
static uint32_t g_cvrs_patched = 0;
static uint32_t g_cvrs_sg_fallback = 0;
static uint32_t g_dither_patched = 0;
static uint32_t g_fp16_patched = 0;
static uint64_t g_fp16_ops_total = 0;
static int g_swapchain_mailbox = 0;
static int g_swap_rb = -1;       /* BG3_SWAP_RB: 0=off, 1=hardware R<->B swap before vkQueuePresentKHR */
static uint32_t g_swaprb_qfam = 0;

static inline int vk_swap_rb_enabled(void) {
    if (g_swap_rb < 0) {
        const char *e = getenv("BG3_SWAP_RB");
        g_swap_rb = (e && e[0] == '1') ? 1 : 0;
    }
    return g_swap_rb;
}

#define SWAPRB_MAX_IMGS 16
/* Clean-room fullscreen triangle VS + texelFetch().bgra FS (SPIR-V 1.0, 0 vertex buffers). */
static const uint32_t k_swaprb_vert_spv[184] = {
    0x07230203u, 0x00010000u, 0x000d000au, 0x00000029u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x0000001fu, 0x00040047u,
    0x0000000cu, 0x0000000bu, 0x0000002au, 0x00050048u, 0x0000001du, 0x00000000u, 0x0000000bu, 0x00000000u,
    0x00050048u, 0x0000001du, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000001du, 0x00000002u,
    0x0000000bu, 0x00000003u, 0x00050048u, 0x0000001du, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00030047u,
    0x0000001du, 0x00000002u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
    0x00000006u, 0x00000020u, 0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u, 0x00040020u, 0x0000000bu,
    0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000001u, 0x0004002bu, 0x0000000au,
    0x0000000eu, 0x00000001u, 0x00020014u, 0x0000000fu, 0x0004002bu, 0x00000006u, 0x00000011u, 0x40400000u,
    0x0004002bu, 0x00000006u, 0x00000012u, 0xbf800000u, 0x0004002bu, 0x0000000au, 0x00000015u, 0x00000002u,
    0x00040017u, 0x00000019u, 0x00000006u, 0x00000004u, 0x00040015u, 0x0000001au, 0x00000020u, 0x00000000u,
    0x0004002bu, 0x0000001au, 0x0000001bu, 0x00000001u, 0x0004001cu, 0x0000001cu, 0x00000006u, 0x0000001bu,
    0x0006001eu, 0x0000001du, 0x00000019u, 0x00000006u, 0x0000001cu, 0x0000001cu, 0x00040020u, 0x0000001eu,
    0x00000003u, 0x0000001du, 0x0004003bu, 0x0000001eu, 0x0000001fu, 0x00000003u, 0x0004002bu, 0x0000000au,
    0x00000020u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000022u, 0x00000000u, 0x0004002bu, 0x00000006u,
    0x00000023u, 0x3f800000u, 0x00040020u, 0x00000027u, 0x00000003u, 0x00000019u, 0x00050036u, 0x00000002u,
    0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x0000000au, 0x0000000du,
    0x0000000cu, 0x000500aau, 0x0000000fu, 0x00000010u, 0x0000000du, 0x0000000eu, 0x000600a9u, 0x00000006u,
    0x00000013u, 0x00000010u, 0x00000011u, 0x00000012u, 0x000500aau, 0x0000000fu, 0x00000016u, 0x0000000du,
    0x00000015u, 0x000600a9u, 0x00000006u, 0x00000017u, 0x00000016u, 0x00000011u, 0x00000012u, 0x00070050u,
    0x00000019u, 0x00000026u, 0x00000013u, 0x00000017u, 0x00000022u, 0x00000023u, 0x00050041u, 0x00000027u,
    0x00000028u, 0x0000001fu, 0x00000020u, 0x0003003eu, 0x00000028u, 0x00000026u, 0x000100fdu, 0x00010038u,
};
static const uint32_t k_swaprb_frag_spv[157] = {
    0x07230203u, 0x00010000u, 0x000d000au, 0x0000001bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000010u, 0x00030010u,
    0x00000004u, 0x00000007u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000du,
    0x00000022u, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000010u,
    0x0000000bu, 0x0000000fu, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
    0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
    0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u, 0x0000000au,
    0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu,
    0x0000000bu, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu,
    0x0000000du, 0x00000000u, 0x00040020u, 0x0000000fu, 0x00000001u, 0x00000007u, 0x0004003bu, 0x0000000fu,
    0x00000010u, 0x00000001u, 0x00040017u, 0x00000011u, 0x00000006u, 0x00000002u, 0x00040015u, 0x00000014u,
    0x00000020u, 0x00000001u, 0x00040017u, 0x00000015u, 0x00000014u, 0x00000002u, 0x0004002bu, 0x00000014u,
    0x00000017u, 0x00000000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
    0x00000005u, 0x0004003du, 0x0000000bu, 0x0000000eu, 0x0000000du, 0x0004003du, 0x00000007u, 0x00000012u,
    0x00000010u, 0x0007004fu, 0x00000011u, 0x00000013u, 0x00000012u, 0x00000012u, 0x00000000u, 0x00000001u,
    0x0004006eu, 0x00000015u, 0x00000016u, 0x00000013u, 0x00040064u, 0x0000000au, 0x00000018u, 0x0000000eu,
    0x0007005fu, 0x00000007u, 0x00000019u, 0x00000018u, 0x00000016u, 0x00000002u, 0x00000017u, 0x0009004fu,
    0x00000007u, 0x0000001au, 0x00000019u, 0x00000019u, 0x00000002u, 0x00000001u, 0x00000000u, 0x00000003u,
    0x0003003eu, 0x00000009u, 0x0000001au, 0x000100fdu, 0x00010038u,
};

typedef struct SwapRBState {
    int ready;
    VkDevice dev;
    VkSwapchainKHR swapchain;
    VkFormat sc_fmt;
    uint32_t width;
    uint32_t height;
    uint32_t img_cnt;
    VkImage sc_imgs[SWAPRB_MAX_IMGS];
    VkImageView sc_views[SWAPRB_MAX_IMGS];
    VkFramebuffer fbs[SWAPRB_MAX_IMGS];
    VkImage tmp_img;
    VkDeviceMemory tmp_mem;
    VkImageView tmp_view;
    VkSampler sampler;
    VkDescriptorSetLayout dsl;
    VkDescriptorPool dpool;
    VkDescriptorSet dset;
    VkRenderPass rp;
    VkPipelineLayout playout;
    VkPipeline pipe;
    VkCommandPool pool;
    VkCommandBuffer cbs[SWAPRB_MAX_IMGS];
    VkSemaphore sems[SWAPRB_MAX_IMGS];
    VkFence fences[SWAPRB_MAX_IMGS];
    uint8_t fence_busy[SWAPRB_MAX_IMGS];
    PFN_vkQueueSubmit queue_submit;
    PFN_vkWaitForFences wait_fences;
    PFN_vkResetFences reset_fences;
} SwapRBState;

static SwapRBState g_swaprb;

static void vk_swaprb_cleanup(VkDevice dev) {
    if (!g_swaprb.dev) return;
    if (!dev) dev = g_swaprb.dev;
    if (dev != g_swaprb.dev || !g_vk_gdpa) return;
    PFN_vkDeviceWaitIdle dwi = (PFN_vkDeviceWaitIdle)g_vk_gdpa(dev, "vkDeviceWaitIdle");
    if (dwi) dwi(dev);
    PFN_vkDestroyFence df = (PFN_vkDestroyFence)g_vk_gdpa(dev, "vkDestroyFence");
    PFN_vkDestroySemaphore ds = (PFN_vkDestroySemaphore)g_vk_gdpa(dev, "vkDestroySemaphore");
    PFN_vkDestroyCommandPool dcp = (PFN_vkDestroyCommandPool)g_vk_gdpa(dev, "vkDestroyCommandPool");
    PFN_vkDestroyFramebuffer dfb = (PFN_vkDestroyFramebuffer)g_vk_gdpa(dev, "vkDestroyFramebuffer");
    PFN_vkDestroyImageView div = (PFN_vkDestroyImageView)g_vk_gdpa(dev, "vkDestroyImageView");
    PFN_vkDestroyPipeline dp = (PFN_vkDestroyPipeline)g_vk_gdpa(dev, "vkDestroyPipeline");
    PFN_vkDestroyPipelineLayout dpl = (PFN_vkDestroyPipelineLayout)g_vk_gdpa(dev, "vkDestroyPipelineLayout");
    PFN_vkDestroyRenderPass drp = (PFN_vkDestroyRenderPass)g_vk_gdpa(dev, "vkDestroyRenderPass");
    PFN_vkDestroyDescriptorPool ddp = (PFN_vkDestroyDescriptorPool)g_vk_gdpa(dev, "vkDestroyDescriptorPool");
    PFN_vkDestroyDescriptorSetLayout ddsl = (PFN_vkDestroyDescriptorSetLayout)g_vk_gdpa(dev, "vkDestroyDescriptorSetLayout");
    PFN_vkDestroySampler dsmp = (PFN_vkDestroySampler)g_vk_gdpa(dev, "vkDestroySampler");
    PFN_vkDestroyImage di = (PFN_vkDestroyImage)g_vk_gdpa(dev, "vkDestroyImage");
    PFN_vkFreeMemory fm = (PFN_vkFreeMemory)g_vk_gdpa(dev, "vkFreeMemory");
    for (uint32_t i = 0; i < g_swaprb.img_cnt && i < SWAPRB_MAX_IMGS; i++) {
        if (g_swaprb.fences[i] && df) df(dev, g_swaprb.fences[i], NULL);
        if (g_swaprb.sems[i] && ds) ds(dev, g_swaprb.sems[i], NULL);
        if (g_swaprb.fbs[i] && dfb) dfb(dev, g_swaprb.fbs[i], NULL);
        if (g_swaprb.sc_views[i] && div) div(dev, g_swaprb.sc_views[i], NULL);
    }
    if (g_swaprb.pool && dcp) dcp(dev, g_swaprb.pool, NULL);
    if (g_swaprb.pipe && dp) dp(dev, g_swaprb.pipe, NULL);
    if (g_swaprb.playout && dpl) dpl(dev, g_swaprb.playout, NULL);
    if (g_swaprb.rp && drp) drp(dev, g_swaprb.rp, NULL);
    if (g_swaprb.dpool && ddp) ddp(dev, g_swaprb.dpool, NULL);
    if (g_swaprb.dsl && ddsl) ddsl(dev, g_swaprb.dsl, NULL);
    if (g_swaprb.sampler && dsmp) dsmp(dev, g_swaprb.sampler, NULL);
    if (g_swaprb.tmp_view && div) div(dev, g_swaprb.tmp_view, NULL);
    if (g_swaprb.tmp_img && di) di(dev, g_swaprb.tmp_img, NULL);
    if (g_swaprb.tmp_mem && fm) fm(dev, g_swaprb.tmp_mem, NULL);
    memset(&g_swaprb, 0, sizeof(g_swaprb));
}

static void vk_swaprb_init(VkDevice dev, VkSwapchainKHR sc, VkFormat sc_fmt, uint32_t w, uint32_t h) {
    vk_swaprb_cleanup(dev);
    if (!dev || !sc || !w || !h || !g_vk_gdpa || !g_vk_gipa || !g_vk_phys_dev) return;

    PFN_vkGetSwapchainImagesKHR get_imgs = (PFN_vkGetSwapchainImagesKHR)g_vk_gdpa(dev, "vkGetSwapchainImagesKHR");
    PFN_vkCreateImage create_img = (PFN_vkCreateImage)g_vk_gdpa(dev, "vkCreateImage");
    PFN_vkGetImageMemoryRequirements get_imr = (PFN_vkGetImageMemoryRequirements)g_vk_gdpa(dev, "vkGetImageMemoryRequirements");
    PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)g_vk_gdpa(dev, "vkAllocateMemory");
    PFN_vkBindImageMemory bind_img = (PFN_vkBindImageMemory)g_vk_gdpa(dev, "vkBindImageMemory");
    PFN_vkCreateImageView create_iv = (PFN_vkCreateImageView)g_vk_gdpa(dev, "vkCreateImageView");
    PFN_vkCreateSampler create_smp = (PFN_vkCreateSampler)g_vk_gdpa(dev, "vkCreateSampler");
    PFN_vkCreateDescriptorSetLayout create_dsl = (PFN_vkCreateDescriptorSetLayout)g_vk_gdpa(dev, "vkCreateDescriptorSetLayout");
    PFN_vkCreateDescriptorPool create_dp = (PFN_vkCreateDescriptorPool)g_vk_gdpa(dev, "vkCreateDescriptorPool");
    PFN_vkAllocateDescriptorSets alloc_ds = (PFN_vkAllocateDescriptorSets)g_vk_gdpa(dev, "vkAllocateDescriptorSets");
    PFN_vkUpdateDescriptorSets upd_ds = (PFN_vkUpdateDescriptorSets)g_vk_gdpa(dev, "vkUpdateDescriptorSets");
    PFN_vkCreateRenderPass create_rp = (PFN_vkCreateRenderPass)g_vk_gdpa(dev, "vkCreateRenderPass");
    PFN_vkCreateFramebuffer create_fb = (PFN_vkCreateFramebuffer)g_vk_gdpa(dev, "vkCreateFramebuffer");
    PFN_vkCreatePipelineLayout create_pl = (PFN_vkCreatePipelineLayout)g_vk_gdpa(dev, "vkCreatePipelineLayout");
    PFN_vkCreateShaderModule create_sm = (PFN_vkCreateShaderModule)g_vk_gdpa(dev, "vkCreateShaderModule");
    PFN_vkDestroyShaderModule destroy_sm = (PFN_vkDestroyShaderModule)g_vk_gdpa(dev, "vkDestroyShaderModule");
    PFN_vkCreateGraphicsPipelines create_gp = (PFN_vkCreateGraphicsPipelines)g_vk_gdpa(dev, "vkCreateGraphicsPipelines");
    PFN_vkCreateCommandPool create_cp = (PFN_vkCreateCommandPool)g_vk_gdpa(dev, "vkCreateCommandPool");
    PFN_vkAllocateCommandBuffers alloc_cb = (PFN_vkAllocateCommandBuffers)g_vk_gdpa(dev, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer begin_cb = (PFN_vkBeginCommandBuffer)g_vk_gdpa(dev, "vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)g_vk_gdpa(dev, "vkEndCommandBuffer");
    PFN_vkCmdPipelineBarrier cmd_bar = (PFN_vkCmdPipelineBarrier)g_vk_gdpa(dev, "vkCmdPipelineBarrier");
    PFN_vkCmdCopyImage cmd_copy = (PFN_vkCmdCopyImage)g_vk_gdpa(dev, "vkCmdCopyImage");
    PFN_vkCmdBeginRenderPass cmd_brp = (PFN_vkCmdBeginRenderPass)g_vk_gdpa(dev, "vkCmdBeginRenderPass");
    PFN_vkCmdEndRenderPass cmd_erp = (PFN_vkCmdEndRenderPass)g_vk_gdpa(dev, "vkCmdEndRenderPass");
    PFN_vkCmdBindPipeline cmd_bp = (PFN_vkCmdBindPipeline)g_vk_gdpa(dev, "vkCmdBindPipeline");
    PFN_vkCmdBindDescriptorSets cmd_bds = (PFN_vkCmdBindDescriptorSets)g_vk_gdpa(dev, "vkCmdBindDescriptorSets");
    PFN_vkCmdDraw cmd_draw = (PFN_vkCmdDraw)g_vk_gdpa(dev, "vkCmdDraw");
    PFN_vkCreateSemaphore create_sem = (PFN_vkCreateSemaphore)g_vk_gdpa(dev, "vkCreateSemaphore");
    PFN_vkCreateFence create_fence = (PFN_vkCreateFence)g_vk_gdpa(dev, "vkCreateFence");
    PFN_vkQueueSubmit q_submit = (PFN_vkQueueSubmit)g_vk_gdpa(dev, "vkQueueSubmit");
    PFN_vkWaitForFences w_fences = (PFN_vkWaitForFences)g_vk_gdpa(dev, "vkWaitForFences");
    PFN_vkResetFences r_fences = (PFN_vkResetFences)g_vk_gdpa(dev, "vkResetFences");
    PFN_vkGetPhysicalDeviceMemoryProperties get_mp =
        (PFN_vkGetPhysicalDeviceMemoryProperties)g_vk_gipa(g_vk_instance, "vkGetPhysicalDeviceMemoryProperties");
    if (!get_imgs || !create_img || !get_imr || !alloc_mem || !bind_img || !create_iv ||
        !create_smp || !create_dsl || !create_dp || !alloc_ds || !upd_ds || !create_rp ||
        !create_fb || !create_pl || !create_sm || !destroy_sm || !create_gp || !create_cp ||
        !alloc_cb || !begin_cb || !end_cb || !cmd_bar || !cmd_copy || !cmd_brp || !cmd_erp ||
        !cmd_bp || !cmd_bds || !cmd_draw || !create_sem || !create_fence || !q_submit ||
        !w_fences || !r_fences || !get_mp) {
        LOGW("VKOPT SWAP_RB: missing required Vulkan entrypoints");
        return;
    }

    uint32_t cnt = 0;
    if (get_imgs(dev, sc, &cnt, NULL) != VK_SUCCESS || cnt == 0) return;
    if (cnt > SWAPRB_MAX_IMGS) cnt = SWAPRB_MAX_IMGS;
    if (get_imgs(dev, sc, &cnt, g_swaprb.sc_imgs) != VK_SUCCESS) return;

    g_swaprb.dev = dev;
    g_swaprb.swapchain = sc;
    g_swaprb.sc_fmt = sc_fmt;
    g_swaprb.width = w;
    g_swaprb.height = h;
    g_swaprb.img_cnt = cnt;
    g_swaprb.queue_submit = q_submit;
    g_swaprb.wait_fences = w_fences;
    g_swaprb.reset_fences = r_fences;

    /* Same-format staging image so vkCmdCopyImage is an exact bit copy on every driver. */
    VkImageCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = sc_fmt;
    ici.extent.width = w;
    ici.extent.height = h;
    ici.extent.depth = 1;
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (create_img(dev, &ici, NULL, &g_swaprb.tmp_img) != VK_SUCCESS) {
        LOGW("VKOPT SWAP_RB: vkCreateImage failed");
        vk_swaprb_cleanup(dev);
        return;
    }

    VkMemoryRequirements mr;
    memset(&mr, 0, sizeof(mr));
    get_imr(dev, g_swaprb.tmp_img, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    memset(&mp, 0, sizeof(mp));
    get_mp(g_vk_phys_dev, &mp);
    uint32_t mt = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            mt = i; break;
        }
    }
    if (mt == UINT32_MAX) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if (mr.memoryTypeBits & (1u << i)) { mt = i; break; }
        }
    }
    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mt;
    if (mt == UINT32_MAX || alloc_mem(dev, &mai, NULL, &g_swaprb.tmp_mem) != VK_SUCCESS ||
        bind_img(dev, g_swaprb.tmp_img, g_swaprb.tmp_mem, 0) != VK_SUCCESS) {
        LOGW("VKOPT SWAP_RB: image memory alloc/bind failed");
        vk_swaprb_cleanup(dev);
        return;
    }

    VkImageViewCreateInfo ivci;
    memset(&ivci, 0, sizeof(ivci));
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = g_swaprb.tmp_img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = sc_fmt;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.layerCount = 1;
    if (create_iv(dev, &ivci, NULL, &g_swaprb.tmp_view) != VK_SUCCESS) {
        LOGW("VKOPT SWAP_RB: tmp ImageView failed");
        vk_swaprb_cleanup(dev);
        return;
    }

    VkSamplerCreateInfo smpci;
    memset(&smpci, 0, sizeof(smpci));
    smpci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    smpci.magFilter = VK_FILTER_NEAREST;
    smpci.minFilter = VK_FILTER_NEAREST;
    smpci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    smpci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    smpci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (create_smp(dev, &smpci, NULL, &g_swaprb.sampler) != VK_SUCCESS) {
        vk_swaprb_cleanup(dev);
        return;
    }

    VkDescriptorSetLayoutBinding dslb;
    memset(&dslb, 0, sizeof(dslb));
    dslb.binding = 0;
    dslb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    dslb.descriptorCount = 1;
    dslb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo dslci;
    memset(&dslci, 0, sizeof(dslci));
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1;
    dslci.pBindings = &dslb;
    if (create_dsl(dev, &dslci, NULL, &g_swaprb.dsl) != VK_SUCCESS) {
        vk_swaprb_cleanup(dev);
        return;
    }

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 };
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (create_dp(dev, &dpci, NULL, &g_swaprb.dpool) != VK_SUCCESS) {
        vk_swaprb_cleanup(dev);
        return;
    }
    VkDescriptorSetAllocateInfo dsai;
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = g_swaprb.dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &g_swaprb.dsl;
    if (alloc_ds(dev, &dsai, &g_swaprb.dset) != VK_SUCCESS) {
        vk_swaprb_cleanup(dev);
        return;
    }
    VkDescriptorImageInfo dii;
    memset(&dii, 0, sizeof(dii));
    dii.sampler = g_swaprb.sampler;
    dii.imageView = g_swaprb.tmp_view;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet wds;
    memset(&wds, 0, sizeof(wds));
    wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds.dstSet = g_swaprb.dset;
    wds.dstBinding = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds.pImageInfo = &dii;
    upd_ds(dev, 1, &wds, 0, NULL);

    VkAttachmentDescription att;
    memset(&att, 0, sizeof(att));
    att.format = sc_fmt;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subd;
    memset(&subd, 0, sizeof(subd));
    subd.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subd.colorAttachmentCount = 1;
    subd.pColorAttachments = &cref;
    VkSubpassDependency dep;
    memset(&dep, 0, sizeof(dep));
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpci;
    memset(&rpci, 0, sizeof(rpci));
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subd;
    rpci.dependencyCount = 1;
    rpci.pDependencies = &dep;
    if (create_rp(dev, &rpci, NULL, &g_swaprb.rp) != VK_SUCCESS) {
        LOGW("VKOPT SWAP_RB: vkCreateRenderPass failed");
        vk_swaprb_cleanup(dev);
        return;
    }

    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &g_swaprb.dsl;
    if (create_pl(dev, &plci, NULL, &g_swaprb.playout) != VK_SUCCESS) {
        vk_swaprb_cleanup(dev);
        return;
    }

    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vsci;
    memset(&vsci, 0, sizeof(vsci));
    vsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsci.codeSize = sizeof(k_swaprb_vert_spv);
    vsci.pCode = k_swaprb_vert_spv;
    VkShaderModuleCreateInfo fsci;
    memset(&fsci, 0, sizeof(fsci));
    fsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    fsci.codeSize = sizeof(k_swaprb_frag_spv);
    fsci.pCode = k_swaprb_frag_spv;
    if (create_sm(dev, &vsci, NULL, &vs) != VK_SUCCESS ||
        create_sm(dev, &fsci, NULL, &fs) != VK_SUCCESS) {
        if (vs) destroy_sm(dev, vs, NULL);
        if (fs) destroy_sm(dev, fs, NULL);
        LOGW("VKOPT SWAP_RB: shader module creation failed");
        vk_swaprb_cleanup(dev);
        return;
    }

    VkPipelineShaderStageCreateInfo stages[2];
    memset(stages, 0, sizeof(stages));
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi;
    memset(&vi, 0, sizeof(vi));
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia;
    memset(&ia, 0, sizeof(ia));
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp = { 0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f };
    VkRect2D scis = { {0, 0}, {w, h} };
    VkPipelineViewportStateCreateInfo vps;
    memset(&vps, 0, sizeof(vps));
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &scis;
    VkPipelineRasterizationStateCreateInfo rs;
    memset(&rs, 0, sizeof(rs));
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms;
    memset(&ms, 0, sizeof(ms));
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba;
    memset(&cba, 0, sizeof(cba));
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb_st;
    memset(&cb_st, 0, sizeof(cb_st));
    cb_st.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb_st.attachmentCount = 1;
    cb_st.pAttachments = &cba;
    VkGraphicsPipelineCreateInfo gpci;
    memset(&gpci, 0, sizeof(gpci));
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb_st;
    gpci.layout = g_swaprb.playout;
    gpci.renderPass = g_swaprb.rp;
    gpci.subpass = 0;
    VkResult pr = create_gp(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &g_swaprb.pipe);
    destroy_sm(dev, vs, NULL);
    destroy_sm(dev, fs, NULL);
    if (pr != VK_SUCCESS) {
        LOGW("VKOPT SWAP_RB: vkCreateGraphicsPipelines failed (%d)", (int)pr);
        vk_swaprb_cleanup(dev);
        return;
    }

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = g_swaprb_qfam;
    if (create_cp(dev, &cpci, NULL, &g_swaprb.pool) != VK_SUCCESS) {
        vk_swaprb_cleanup(dev);
        return;
    }

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = g_swaprb.pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = cnt;
    if (alloc_cb(dev, &cbai, g_swaprb.cbs) != VK_SUCCESS) {
        vk_swaprb_cleanup(dev);
        return;
    }

    VkSemaphoreCreateInfo sci;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    for (uint32_t i = 0; i < cnt; i++) {
        ivci.image = g_swaprb.sc_imgs[i];
        if (create_iv(dev, &ivci, NULL, &g_swaprb.sc_views[i]) != VK_SUCCESS) {
            vk_swaprb_cleanup(dev);
            return;
        }
        VkFramebufferCreateInfo fbci;
        memset(&fbci, 0, sizeof(fbci));
        fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass = g_swaprb.rp;
        fbci.attachmentCount = 1;
        fbci.pAttachments = &g_swaprb.sc_views[i];
        fbci.width = w;
        fbci.height = h;
        fbci.layers = 1;
        if (create_fb(dev, &fbci, NULL, &g_swaprb.fbs[i]) != VK_SUCCESS ||
            create_sem(dev, &sci, NULL, &g_swaprb.sems[i]) != VK_SUCCESS ||
            create_fence(dev, &fci, NULL, &g_swaprb.fences[i]) != VK_SUCCESS) {
            vk_swaprb_cleanup(dev);
            return;
        }

        VkCommandBuffer cb = g_swaprb.cbs[i];
        VkCommandBufferBeginInfo cbbi;
        memset(&cbbi, 0, sizeof(cbbi));
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (begin_cb(cb, &cbbi) != VK_SUCCESS) {
            vk_swaprb_cleanup(dev);
            return;
        }

        /* 1. Transition sc_img (PRESENT_SRC -> TRANSFER_SRC) and tmp_img (UNDEFINED -> TRANSFER_DST). */
        VkImageMemoryBarrier b1[2];
        memset(b1, 0, sizeof(b1));
        b1[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b1[0].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b1[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b1[0].oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        b1[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b1[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1[0].image = g_swaprb.sc_imgs[i];
        b1[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        b1[0].subresourceRange.levelCount = 1;
        b1[0].subresourceRange.layerCount = 1;

        b1[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b1[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b1[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b1[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b1[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1[1].image = g_swaprb.tmp_img;
        b1[1].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        b1[1].subresourceRange.levelCount = 1;
        b1[1].subresourceRange.layerCount = 1;

        cmd_bar(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, NULL, 0, NULL, 2, b1);

        /* 2. Exact same-format copy sc_img -> tmp_img. */
        VkImageCopy ic;
        memset(&ic, 0, sizeof(ic));
        ic.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ic.srcSubresource.layerCount = 1;
        ic.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ic.dstSubresource.layerCount = 1;
        ic.extent.width = w;
        ic.extent.height = h;
        ic.extent.depth = 1;
        cmd_copy(cb, g_swaprb.sc_imgs[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 g_swaprb.tmp_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);

        /* 3. Transition tmp_img -> SHADER_READ_ONLY_OPTIMAL for fragment sampling. */
        VkImageMemoryBarrier b2;
        memset(&b2, 0, sizeof(b2));
        b2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.image = g_swaprb.tmp_img;
        b2.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        b2.subresourceRange.levelCount = 1;
        b2.subresourceRange.layerCount = 1;
        cmd_bar(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                0, 0, NULL, 0, NULL, 1, &b2);

        /* 4. Fullscreen triangle R<->B channel swap pass directly into sc_img (finalLayout = PRESENT_SRC_KHR). */
        VkRenderPassBeginInfo rpbi;
        memset(&rpbi, 0, sizeof(rpbi));
        rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass = g_swaprb.rp;
        rpbi.framebuffer = g_swaprb.fbs[i];
        rpbi.renderArea.extent.width = w;
        rpbi.renderArea.extent.height = h;
        cmd_brp(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        cmd_bp(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_swaprb.pipe);
        cmd_bds(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_swaprb.playout, 0, 1, &g_swaprb.dset, 0, NULL);
        cmd_draw(cb, 3, 1, 0, 0);
        cmd_erp(cb);

        if (end_cb(cb) != VK_SUCCESS) {
            vk_swaprb_cleanup(dev);
            return;
        }
    }

    g_swaprb.ready = 1;
    LOGI("VKOPT SWAP_RB: shader pass active %ux%u fmt=%d imgs=%u qfam=%u",
         w, h, (int)sc_fmt, cnt, g_swaprb_qfam);
}

static inline int vk_cvrs_mode(void) {
    if (g_cvrs_mode < 0) {
        const char *e = getenv("BG3_CVRS");
        /* Default OFF (0): native 1x1 per-pixel deferred lighting avoids 2x2 coarse pixelation
         * at 1080p and avoids double-downscaling / temporal shimmer when combined with FSR 2.2. */
        g_cvrs_mode = (e && e[0]) ? atoi(e) : 0;
    }
    return g_cvrs_mode;
}

static inline int vk_fp16_mode(void) {
    if (g_fp16_mode < 0) {
        const char *e = getenv("BG3_FP16");
        g_fp16_mode = (e && e[0]) ? atoi(e) : 0;
    }
    return g_fp16_mode;
}

static inline int vk_fast_dither_enabled(void) {
    if (g_fast_dither < 0) {
        const char *e = getenv("BG3_FAST_DITHER");
        /* Default OFF (0): keep BG3's native 16x16 shared-memory dither-resolve shader so
         * solid surfaces stay 100% 1:1 native sharpness and 2x2 dithered foliage resolves cleanly. */
        g_fast_dither = (e && e[0] == '1') ? 1 : 0;
    }
    return g_fast_dither;
}

/* Clean-room zero-shared-memory 2-tap horizontal dither-resolve compute shader (LocalSize 16x16x1).
 * Matches descriptor interface: Set 0 Binding 4 ViewportUBO (vp_min@24, vp_max@32),
 * Set 1 Binding 0 texture2D src_color, Binding 1 utexture2D src_flags, Binding 2 image2D rgba32f dst_color. */
static const uint32_t k_fast_dither_spv[565] = {
    0x07230203u, 0x00010300u, 0x0008000bu, 0x0000008au, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0006000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00060010u, 0x00000004u,
    0x00000011u, 0x00000010u, 0x00000010u, 0x00000001u, 0x00040047u, 0x0000000cu, 0x0000000bu, 0x0000001cu,
    0x00050048u, 0x00000011u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000011u, 0x00000001u,
    0x00000023u, 0x00000008u, 0x00050048u, 0x00000011u, 0x00000002u, 0x00000023u, 0x00000010u, 0x00050048u,
    0x00000011u, 0x00000003u, 0x00000023u, 0x00000018u, 0x00050048u, 0x00000011u, 0x00000004u, 0x00000023u,
    0x00000020u, 0x00030047u, 0x00000011u, 0x00000002u, 0x00040047u, 0x00000013u, 0x00000022u, 0x00000000u,
    0x00040047u, 0x00000013u, 0x00000021u, 0x00000004u, 0x00040047u, 0x0000003bu, 0x00000022u, 0x00000001u,
    0x00040047u, 0x0000003bu, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000043u, 0x00000022u, 0x00000001u,
    0x00040047u, 0x00000043u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000073u, 0x00000022u, 0x00000001u,
    0x00040047u, 0x00000073u, 0x00000021u, 0x00000002u, 0x00030047u, 0x00000073u, 0x00000019u, 0x00040047u,
    0x00000078u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
    0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u,
    0x00040017u, 0x0000000au, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000bu, 0x00000001u, 0x0000000au,
    0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000001u, 0x00030016u, 0x0000000fu, 0x00000020u, 0x00040017u,
    0x00000010u, 0x0000000fu, 0x00000002u, 0x0007001eu, 0x00000011u, 0x00000010u, 0x00000010u, 0x00000007u,
    0x00000007u, 0x00000007u, 0x00040020u, 0x00000012u, 0x00000002u, 0x00000011u, 0x0004003bu, 0x00000012u,
    0x00000013u, 0x00000002u, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000014u,
    0x00000015u, 0x00000003u, 0x00040020u, 0x00000016u, 0x00000002u, 0x00000007u, 0x00020014u, 0x0000001au,
    0x0004002bu, 0x00000006u, 0x0000001bu, 0x00000000u, 0x0004002bu, 0x00000014u, 0x0000001fu, 0x00000004u,
    0x00040020u, 0x00000020u, 0x00000002u, 0x00000006u, 0x0004002bu, 0x00000006u, 0x00000027u, 0x00000001u,
    0x00040017u, 0x00000031u, 0x00000014u, 0x00000002u, 0x00040017u, 0x00000036u, 0x0000000fu, 0x00000004u,
    0x00090019u, 0x00000039u, 0x0000000fu, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u,
    0x00000000u, 0x00040020u, 0x0000003au, 0x00000000u, 0x00000039u, 0x0004003bu, 0x0000003au, 0x0000003bu,
    0x00000000u, 0x0004002bu, 0x00000014u, 0x0000003eu, 0x00000000u, 0x00090019u, 0x00000041u, 0x00000006u,
    0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00040020u, 0x00000042u,
    0x00000000u, 0x00000041u, 0x0004003bu, 0x00000042u, 0x00000043u, 0x00000000u, 0x00040017u, 0x00000046u,
    0x00000006u, 0x00000004u, 0x0004002bu, 0x00000006u, 0x0000004au, 0x00000004u, 0x00040017u, 0x00000061u,
    0x0000000fu, 0x00000003u, 0x0004002bu, 0x0000000fu, 0x00000067u, 0x3f000000u, 0x00090019u, 0x00000071u,
    0x0000000fu, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000002u, 0x00000001u, 0x00040020u,
    0x00000072u, 0x00000000u, 0x00000071u, 0x0004003bu, 0x00000072u, 0x00000073u, 0x00000000u, 0x0004002bu,
    0x00000006u, 0x00000077u, 0x00000010u, 0x0006002cu, 0x0000000au, 0x00000078u, 0x00000077u, 0x00000077u,
    0x00000027u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
    0x000300f7u, 0x00000079u, 0x00000000u, 0x000300fbu, 0x0000001bu, 0x0000007au, 0x000200f8u, 0x0000007au,
    0x0004003du, 0x0000000au, 0x0000000du, 0x0000000cu, 0x0007004fu, 0x00000007u, 0x0000000eu, 0x0000000du,
    0x0000000du, 0x00000000u, 0x00000001u, 0x00050041u, 0x00000016u, 0x00000017u, 0x00000013u, 0x00000015u,
    0x0004003du, 0x00000007u, 0x00000018u, 0x00000017u, 0x00050080u, 0x00000007u, 0x00000019u, 0x0000000eu,
    0x00000018u, 0x00050051u, 0x00000006u, 0x0000001eu, 0x00000019u, 0x00000000u, 0x00060041u, 0x00000020u,
    0x00000021u, 0x00000013u, 0x0000001fu, 0x0000001bu, 0x0004003du, 0x00000006u, 0x00000022u, 0x00000021u,
    0x000500acu, 0x0000001au, 0x00000023u, 0x0000001eu, 0x00000022u, 0x000400a8u, 0x0000001au, 0x00000024u,
    0x00000023u, 0x000300f7u, 0x00000026u, 0x00000000u, 0x000400fau, 0x00000024u, 0x00000025u, 0x00000026u,
    0x000200f8u, 0x00000025u, 0x00050051u, 0x00000006u, 0x00000029u, 0x00000019u, 0x00000001u, 0x00060041u,
    0x00000020u, 0x0000002au, 0x00000013u, 0x0000001fu, 0x00000027u, 0x0004003du, 0x00000006u, 0x0000002bu,
    0x0000002au, 0x000500acu, 0x0000001au, 0x0000002cu, 0x00000029u, 0x0000002bu, 0x000200f9u, 0x00000026u,
    0x000200f8u, 0x00000026u, 0x000700f5u, 0x0000001au, 0x0000002du, 0x00000023u, 0x0000007au, 0x0000002cu,
    0x00000025u, 0x000300f7u, 0x0000002fu, 0x00000000u, 0x000400fau, 0x0000002du, 0x0000002eu, 0x0000002fu,
    0x000200f8u, 0x0000002eu, 0x000200f9u, 0x00000079u, 0x000200f8u, 0x0000002fu, 0x0004007cu, 0x00000031u,
    0x00000035u, 0x00000019u, 0x0004003du, 0x00000039u, 0x0000003cu, 0x0000003bu, 0x0007005fu, 0x00000036u,
    0x0000003fu, 0x0000003cu, 0x00000035u, 0x00000002u, 0x0000003eu, 0x0004003du, 0x00000041u, 0x00000044u,
    0x00000043u, 0x0007005fu, 0x00000046u, 0x00000047u, 0x00000044u, 0x00000035u, 0x00000002u, 0x0000003eu,
    0x00050051u, 0x00000006u, 0x00000048u, 0x00000047u, 0x00000001u, 0x000500c2u, 0x00000006u, 0x0000004bu,
    0x00000048u, 0x0000004au, 0x000500c7u, 0x00000006u, 0x0000004cu, 0x0000004bu, 0x00000027u, 0x000500abu,
    0x0000001au, 0x0000004du, 0x0000004cu, 0x0000001bu, 0x000300f7u, 0x0000004fu, 0x00000000u, 0x000400fau,
    0x0000004du, 0x0000004eu, 0x0000004fu, 0x000200f8u, 0x0000004eu, 0x000500c6u, 0x00000006u, 0x00000053u,
    0x0000001eu, 0x00000027u, 0x00060041u, 0x00000020u, 0x00000054u, 0x00000013u, 0x00000015u, 0x0000001bu,
    0x0004003du, 0x00000006u, 0x00000055u, 0x00000054u, 0x0008000cu, 0x00000006u, 0x00000058u, 0x00000001u,
    0x0000002cu, 0x00000053u, 0x00000055u, 0x00000022u, 0x00050051u, 0x00000006u, 0x0000005au, 0x00000019u,
    0x00000001u, 0x00050050u, 0x00000007u, 0x0000005bu, 0x00000058u, 0x0000005au, 0x0004007cu, 0x00000031u,
    0x0000005fu, 0x0000005bu, 0x0007005fu, 0x00000036u, 0x00000060u, 0x0000003cu, 0x0000005fu, 0x00000002u,
    0x0000003eu, 0x0008004fu, 0x00000061u, 0x00000063u, 0x0000003fu, 0x0000003fu, 0x00000000u, 0x00000001u,
    0x00000002u, 0x0008004fu, 0x00000061u, 0x00000065u, 0x00000060u, 0x00000060u, 0x00000000u, 0x00000001u,
    0x00000002u, 0x00050081u, 0x00000061u, 0x00000066u, 0x00000063u, 0x00000065u, 0x0005008eu, 0x00000061u,
    0x00000068u, 0x00000066u, 0x00000067u, 0x00050051u, 0x0000000fu, 0x0000006bu, 0x00000068u, 0x00000000u,
    0x00060052u, 0x00000036u, 0x00000084u, 0x0000006bu, 0x0000003fu, 0x00000000u, 0x00050051u, 0x0000000fu,
    0x0000006du, 0x00000068u, 0x00000001u, 0x00060052u, 0x00000036u, 0x00000086u, 0x0000006du, 0x00000084u,
    0x00000001u, 0x00050051u, 0x0000000fu, 0x00000070u, 0x00000068u, 0x00000002u, 0x00060052u, 0x00000036u,
    0x00000088u, 0x00000070u, 0x00000086u, 0x00000002u, 0x000200f9u, 0x0000004fu, 0x000200f8u, 0x0000004fu,
    0x000700f5u, 0x00000036u, 0x00000089u, 0x0000003fu, 0x0000002fu, 0x00000088u, 0x0000004eu, 0x0004003du,
    0x00000071u, 0x00000074u, 0x00000073u, 0x00040063u, 0x00000074u, 0x00000035u, 0x00000089u, 0x000200f9u,
    0x00000079u, 0x000200f8u, 0x00000079u, 0x000100fdu, 0x00010038u,
};

static int g_half_fog = -1;     /* BG3_HALF_FOG: 0=off, 1=run 3D fog froxels (20x12x32, 7x4x12) every 2nd frame */
static int g_no_zpre = -1;      /* BG3_NO_ZPRE: 0=off, 1=skip redundant Depth Prepass on Adreno LRZ */
static VkCompareOp g_zpre_cmp_op = VK_COMPARE_OP_GREATER_OR_EQUAL;
static uint32_t g_zpre_log_cnt = 0;
static uint32_t g_gbuf_log_cnt = 0;
static uint32_t g_gbuf_patched = 0;
static int g_cp_opt_init = 0;
static uint32_t g_skip_cp[8];
static int g_skip_cp_cnt = 0;
static uint32_t g_half_cp[8];
static int g_half_cp_cnt = 0;

static inline int vk_prof_enabled(void) {
    if (g_prof_on < 0) {
        const char *e = getenv("BG3_VK_PROFILE");
        g_prof_on = (e && e[0]) ? atoi(e) : 0;
    }
    return g_prof_on;
}

static inline int vk_half_fog_enabled(void) {
    if (g_half_fog < 0) {
        const char *e = getenv("BG3_HALF_FOG");
        g_half_fog = (e && e[0] == '1') ? 1 : 0;
    }
    return g_half_fog;
}

static inline int vk_no_zpre_enabled(void) {
    if (g_no_zpre < 0) {
        const char *e = getenv("BG3_NO_ZPRE");
        /* Default OFF: skipping BG3's Z-Prepass drops faces whose G-Buffer shader uses discard/stencil
         * and creates character silhouette/hairline artifacts. Opt-in via BG3_NO_ZPRE=1 only. */
        g_no_zpre = (e && e[0]) ? atoi(e) : 0;
    }
    return g_no_zpre;
}

static inline int vk_vt_amort_enabled(void) {
    if (g_vt_amort < 0) {
        const char *e = getenv("BG3_VT_AMORT");
        g_vt_amort = (e && e[0]) ? atoi(e) : 0;
    }
    return g_vt_amort;
}

static void vk_init_cp_lists(void) {
    if (g_cp_opt_init) return;
    g_cp_opt_init = 1;
    const char *s = getenv("BG3_SKIP_CP");
    while (s && *s && g_skip_cp_cnt < 8) {
        uint32_t v = (uint32_t)strtoul(s, (char **)&s, 10);
        if (v > 0) g_skip_cp[g_skip_cp_cnt++] = v;
        while (*s == ',' || *s == ' ') s++;
    }
    const char *h = getenv("BG3_HALF_CP");
    while (h && *h && g_half_cp_cnt < 8) {
        uint32_t v = (uint32_t)strtoul(h, (char **)&h, 10);
        if (v > 0) g_half_cp[g_half_cp_cnt++] = v;
        while (*h == ',' || *h == ' ') h++;
    }
}

static inline int vk_cp_opt_active(void) {
    vk_init_cp_lists();
    return g_skip_cp_cnt > 0 || g_half_cp_cnt > 0;
}

static inline int vk_cp_in_list(uint32_t id, const uint32_t *lst, int cnt) {
    for (int i = 0; i < cnt; i++) if (lst[i] == id) return 1;
    return 0;
}

static inline int vk_vrs_mode(void) {
    if (g_vrs_mode < 0) {
        const char *e = getenv("BG3_VRS");
        /* Default OFF: 4x4 VRS on R8_UNORM shadow mask & 2x2 on HDR/G-Buffer caused
         * shadow-block jumping on foliage/castle walls and black hair. Opt-in via BG3_VRS=1|2. */
        g_vrs_mode = (e && e[0]) ? atoi(e) : 0;
    }
    return g_vrs_mode;
}

static inline int vk_shad_mode(void) {
    if (g_shad_mode < 0) {
        const char *e = getenv("BG3_SHAD");
        /* Default OFF: BG3 transitions shadow maps with oldLayout=UNDEFINED before BeginRenderPass,
         * so skipping CLEAR+draw on odd frames causes 24 Hz distant shadow flicker on Adreno. */
        g_shad_mode = (e && e[0]) ? atoi(e) : 0;
    }
    return g_shad_mode;
}

static inline int vk_skip_vel_enabled(void) {
    if (g_skip_vel < 0) {
        const char *e = getenv("BG3_SKIP_VEL");
        g_skip_vel = (e && e[0] == '1') ? 1 : 0;
    }
    return g_skip_vel;
}

static inline int vk_ubwc_enabled(void) {
    if (g_ubwc_opt < 0) {
        const char *e = getenv("BG3_UBWC");
#ifdef __ANDROID__
        g_ubwc_opt = (e && e[0]) ? atoi(e) : 1;
#else
        g_ubwc_opt = (e && e[0] == '1') ? 1 : 0;
#endif
    }
    return g_ubwc_opt;
}

static inline int vk_hooks_active(void) {
    return vk_prof_enabled() || vk_vrs_mode() > 0 || vk_shad_mode() > 0 ||
           vk_skip_vel_enabled() || vk_no_zpre_enabled() || vk_ubwc_enabled() ||
           vk_cvrs_mode() >= 3;
}

static inline uint32_t prof_hash(uint64_t h);
static uint32_t prof_get_cpipe_id(uint64_t pipe);

static void prof_store_shader(const ProfShaderInfo *si) {
    if (!si || !si->handle) return;
    pthread_mutex_lock(&g_prof_meta_lock);
    uint32_t idx = prof_hash(si->handle);
    for (uint32_t i = 0; i < 64; i++) {
        ProfShaderInfo *e = &g_prof_shaders[(idx + i) & PROF_HT_MASK];
        if (e->handle == si->handle || e->handle == 0) {
            *e = *si;
            break;
        }
    }
    pthread_mutex_unlock(&g_prof_meta_lock);
}

static void zpre_set_insert(uint64_t *ht, uint64_t h) {
    if (!h) return;
    pthread_mutex_lock(&g_prof_meta_lock);
    uint32_t idx = (uint32_t)((h ^ (h >> 33)) * 0xff51afd7ed558ccdULL >> 50) & ZPRE_HT_MASK;
    for (uint32_t i = 0; i < 64; i++) {
        uint64_t *slot = &ht[(idx + i) & ZPRE_HT_MASK];
        if (*slot == h || *slot == 0) { *slot = h; break; }
    }
    pthread_mutex_unlock(&g_prof_meta_lock);
}

static int zpre_set_has(const uint64_t *ht, uint64_t h) {
    if (!h) return 0;
    uint32_t idx = (uint32_t)((h ^ (h >> 33)) * 0xff51afd7ed558ccdULL >> 50) & ZPRE_HT_MASK;
    for (uint32_t i = 0; i < 64; i++) {
        uint64_t v = __atomic_load_n(&ht[(idx + i) & ZPRE_HT_MASK], __ATOMIC_RELAXED);
        if (v == h) return 1;
        if (v == 0) return 0;
    }
    return 0;
}

static int prof_lookup_shader(uint64_t h, ProfShaderInfo *out) {
    if (!h) return 0;
    pthread_mutex_lock(&g_prof_meta_lock);
    uint32_t idx = prof_hash(h);
    int ok = 0;
    for (uint32_t i = 0; i < 64; i++) {
        ProfShaderInfo *e = &g_prof_shaders[(idx + i) & PROF_HT_MASK];
        if (e->handle == h) { *out = *e; ok = 1; break; }
        if (e->handle == 0) break;
    }
    pthread_mutex_unlock(&g_prof_meta_lock);
    return ok;
}

static uint32_t *vk_rewrite_cvrs_spv(const uint32_t *words, uint32_t nwords, int mode,
                                     uint64_t meta_bda, uint32_t *out_nwords, int *out_packed) {
    if (out_packed) *out_packed = 0;
    if (!words || nwords < 20 || words[0] != 0x07230203u || mode <= 0) return NULL;
    int packed = (mode >= 3 && meta_bda != 0);
    uint32_t bound = words[3];
    uint32_t u32_ty = 0, v2u_ty = 0, v3u_ty = 0, bool_ty = 0;
    uint32_t c0 = 0, c1 = 0, c2 = 0, c4 = 0, c15 = 0;
    uint32_t lii_var = 0, wg_var = 0;
    uint32_t first_fn = 0, first_type = 0, ext_pos = 0;
    int has_wg_var = 0, has_wgsize_builtin = 0, has_sg_wide = 0, has_barrier = 0;
    for (uint32_t pos = 5; pos < nwords; ) {
        uint32_t w = words[pos], wc = w >> 16, op = w & 0xffffu;
        if (wc == 0 || pos + wc > nwords) return NULL;
        if (op == 11 && ext_pos == 0) ext_pos = pos;
        if (op == 71 && wc >= 4 && words[pos + 2] == 11) {
            if (words[pos + 3] == 29) lii_var = words[pos + 1]; /* BuiltIn LocalInvocationIndex */
            else if (words[pos + 3] == 26) wg_var = words[pos + 1]; /* BuiltIn WorkgroupId */
            else if (words[pos + 3] == 25 || words[pos + 3] == 27 || words[pos + 3] == 28) has_wgsize_builtin = 1; /* WorkgroupSize / LocalInvocationId / GlobalInvocationId */
        } else if (op == 20 && wc == 2) {
            bool_ty = words[pos + 1];
        } else if (op == 21 && wc == 4 && words[pos + 2] == 32 && words[pos + 3] == 0) {
            u32_ty = words[pos + 1];
        } else if (op == 23 && wc == 4 && u32_ty && words[pos + 2] == u32_ty) {
            if (words[pos + 3] == 2) v2u_ty = words[pos + 1];
            else if (words[pos + 3] == 3) v3u_ty = words[pos + 1];
        } else if (op == 43 && wc == 4 && u32_ty && words[pos + 1] == u32_ty) {
            uint32_t cv = words[pos + 3];
            if (cv == 0) c0 = words[pos + 2];
            else if (cv == 1) c1 = words[pos + 2];
            else if (cv == 2) c2 = words[pos + 2];
            else if (cv == 4) c4 = words[pos + 2];
            else if (cv == 15) c15 = words[pos + 2];
        } else if (op == 59 && wc >= 4 && words[pos + 3] == 4) {
            has_wg_var = 1; /* Workgroup storage class */
        } else if (op == 224) {
            has_barrier = 1; /* OpControlBarrier */
        } else if (op >= 332 && op <= 365 && !(op >= 343 && op <= 346)) {
            has_sg_wide = 1; /* Subgroup-wide OpGroupNonUniform* (excluding Quad ops) */
        } else if (op == 54 && first_fn == 0) {
            first_fn = pos;
        }
        if (first_type == 0 && op >= 19 && op <= 33) {
            first_type = pos;
        }
        pos += wc;
    }
    if (has_wg_var || has_wgsize_builtin || !u32_ty || !v2u_ty || !lii_var || !first_fn) return NULL;
    if (packed && (has_sg_wide || has_barrier)) {
        uint32_t fc = __atomic_add_fetch(&g_cvrs_sg_fallback, 1, __ATOMIC_RELAXED);
        if (fc <= 5) {
            LOGI("VKOPT CVRS3: shader has sg_wide=%d barrier=%d -> safe fallback to CVRS=2 (#%u)",
                 has_sg_wide, has_barrier, fc);
        }
        packed = 0;
    }
    if (packed && (!v3u_ty || !bool_ty || !wg_var || !first_type || !ext_pos)) packed = 0;

    uint32_t cap = nwords + 256;
    uint32_t *out = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    if (!out) return NULL;
    uint32_t o = 0;
    for (uint32_t i = 0; i < 5; i++) out[o++] = words[i];

    int need_c0 = (c0 == 0), need_c1 = (c1 == 0), need_c2 = (mode >= 2 && c2 == 0);
    int need_c4 = (packed && c4 == 0), need_c15 = (packed && c15 == 0);
    if (need_c0) c0 = bound++;
    if (need_c1) c1 = bound++;
    if (need_c2) c2 = bound++;
    if (need_c4) c4 = bound++;
    if (need_c15) c15 = bound++;
    uint32_t id_10 = bound++;
    uint32_t id_01 = (mode >= 2) ? bound++ : 0;
    uint32_t id_11 = (mode >= 2) ? bound++ : 0;
    uint32_t id_bda_lo = 0, id_bda_hi = 0, id_bda_v2 = 0;
    uint32_t id_meta_st = 0, id_ptr_meta = 0, id_ptr_u32 = 0;
    uint32_t id_sub_tile = 0, id_tile_idx = 0;
    if (packed) {
        id_bda_lo = bound++;
        id_bda_hi = bound++;
        id_bda_v2 = bound++;
        id_meta_st = bound++;
        id_ptr_meta = bound++;
        id_ptr_u32 = bound++;
        id_sub_tile = bound++;
        id_tile_idx = bound++;
    }
    static const uint32_t k_psb_ext_words[8] = {
        0x5f565053u, 0x5f52484bu, 0x73796870u, 0x6c616369u,
        0x6f74735fu, 0x65676172u, 0x6675625fu, 0x00726566u
    }; /* "SPV_KHR_physical_storage_buffer\0" */

    int shifted = 0, wg_patched = 0, writes = 0, ls_patched = 0;
    int cap_done = 0, oob_done = 0;
    uint32_t seen_merge = 0, seen_switch = 0;
    for (uint32_t pos = 5; pos < nwords; ) {
        if (o + 128 >= cap) {
            cap = cap * 2;
            uint32_t *tmp = (uint32_t *)realloc(out, (size_t)cap * sizeof(uint32_t));
            if (!tmp) { free(out); return NULL; }
            out = tmp;
        }
        uint32_t w = words[pos], wc = w >> 16, op = w & 0xffffu;
        if (packed && !cap_done && op != 17) {
            out[o++] = (2u << 16) | 17u;
            out[o++] = 5347u; /* PhysicalStorageBufferAddresses */
            cap_done = 1;
        }
        if (packed && pos == ext_pos) {
            out[o++] = (9u << 16) | 10u; /* OpExtension */
            for (int k = 0; k < 8; k++) out[o++] = k_psb_ext_words[k];
        }
        if (packed && pos == first_type) {
            out[o++] = (5u << 16) | 72u; out[o++] = id_meta_st; out[o++] = 0u; out[o++] = 35u; out[o++] = 0u;
            out[o++] = (3u << 16) | 71u; out[o++] = id_meta_st; out[o++] = 2u;
        }
        if (pos == first_fn) {
            if (need_c0) { out[o++] = (4u << 16) | 43u; out[o++] = u32_ty; out[o++] = c0; out[o++] = 0u; }
            if (need_c1) { out[o++] = (4u << 16) | 43u; out[o++] = u32_ty; out[o++] = c1; out[o++] = 1u; }
            if (need_c2) { out[o++] = (4u << 16) | 43u; out[o++] = u32_ty; out[o++] = c2; out[o++] = 2u; }
            if (need_c4) { out[o++] = (4u << 16) | 43u; out[o++] = u32_ty; out[o++] = c4; out[o++] = 4u; }
            if (need_c15) { out[o++] = (4u << 16) | 43u; out[o++] = u32_ty; out[o++] = c15; out[o++] = 15u; }
            out[o++] = (5u << 16) | 44u; out[o++] = v2u_ty; out[o++] = id_10; out[o++] = c1; out[o++] = c0;
            if (mode >= 2) {
                out[o++] = (5u << 16) | 44u; out[o++] = v2u_ty; out[o++] = id_01; out[o++] = c0; out[o++] = c1;
                out[o++] = (5u << 16) | 44u; out[o++] = v2u_ty; out[o++] = id_11; out[o++] = c1; out[o++] = c1;
            }
            if (packed) {
                out[o++] = (4u << 16) | 43u; out[o++] = u32_ty; out[o++] = id_bda_lo; out[o++] = (uint32_t)(meta_bda & 0xffffffffu);
                out[o++] = (4u << 16) | 43u; out[o++] = u32_ty; out[o++] = id_bda_hi; out[o++] = (uint32_t)(meta_bda >> 32);
                out[o++] = (5u << 16) | 44u; out[o++] = v2u_ty; out[o++] = id_bda_v2; out[o++] = id_bda_lo; out[o++] = id_bda_hi;
                out[o++] = (3u << 16) | 30u; out[o++] = id_meta_st; out[o++] = u32_ty;
                out[o++] = (4u << 16) | 32u; out[o++] = id_ptr_meta; out[o++] = 5349u; out[o++] = id_meta_st;
                out[o++] = (4u << 16) | 32u; out[o++] = id_ptr_u32; out[o++] = 5349u; out[o++] = u32_ty;
            }
        }
        if (o + wc * 5 + 96 >= cap) {
            cap = (cap + wc * 5 + 128) * 2;
            uint32_t *tmp = (uint32_t *)realloc(out, (size_t)cap * sizeof(uint32_t));
            if (!tmp) { free(out); return NULL; }
            out = tmp;
        }
        if (packed && op == 14 && wc == 3 && words[pos + 1] == 0) {
            out[o++] = words[pos];
            out[o++] = 5348u; /* PhysicalStorageBuffer64 */
            out[o++] = words[pos + 2];
        } else if (op == 16 && wc == 6 && words[pos + 2] == 17 &&
                   words[pos + 3] == 8 && words[pos + 4] == 8 && words[pos + 5] == 1) {
            out[o++] = words[pos];
            out[o++] = words[pos + 1];
            out[o++] = words[pos + 2];
            out[o++] = packed ? 8u : 4u;
            out[o++] = packed ? 8u : ((mode >= 2) ? 4u : 8u);
            out[o++] = 1u;
            ls_patched = 1;
        } else if (op == 61 && wc >= 4 && words[pos + 1] == u32_ty && words[pos + 3] == lii_var) {
            uint32_t orig_id = words[pos + 2];
            uint32_t fresh_id = bound++;
            out[o++] = words[pos];
            out[o++] = u32_ty;
            out[o++] = fresh_id;
            for (uint32_t k = 3; k < wc; k++) out[o++] = words[pos + k];
            if (packed) {
                uint32_t m15_id = bound++;
                out[o++] = (5u << 16) | 194u; out[o++] = u32_ty; out[o++] = id_sub_tile; out[o++] = fresh_id; out[o++] = c4;
                out[o++] = (5u << 16) | 199u; out[o++] = u32_ty; out[o++] = m15_id; out[o++] = fresh_id; out[o++] = c15;
                out[o++] = (5u << 16) | 196u; out[o++] = u32_ty; out[o++] = orig_id; out[o++] = m15_id; out[o++] = c2;
            } else {
                out[o++] = (5u << 16) | 196u; /* OpShiftLeftLogical */
                out[o++] = u32_ty;
                out[o++] = orig_id;
                out[o++] = fresh_id;
                out[o++] = (mode >= 2) ? c2 : c1;
            }
            shifted++;
        } else if (packed && op == 61 && wc >= 4 && words[pos + 1] == v3u_ty && words[pos + 3] == wg_var && shifted == 1) {
            uint32_t orig_wg = words[pos + 2];
            uint32_t raw_wg = bound++, wgx = bound++, wgx4 = bound++;
            out[o++] = words[pos];
            out[o++] = v3u_ty;
            out[o++] = raw_wg;
            for (uint32_t k = 3; k < wc; k++) out[o++] = words[pos + k];
            out[o++] = (5u << 16) | 81u; out[o++] = u32_ty; out[o++] = wgx; out[o++] = raw_wg; out[o++] = 0u;
            out[o++] = (5u << 16) | 196u; out[o++] = u32_ty; out[o++] = wgx4; out[o++] = wgx; out[o++] = c2;
            out[o++] = (5u << 16) | 197u; out[o++] = u32_ty; out[o++] = id_tile_idx; out[o++] = wgx4; out[o++] = id_sub_tile;
            out[o++] = (6u << 16) | 82u; out[o++] = v3u_ty; out[o++] = orig_wg; out[o++] = id_tile_idx; out[o++] = raw_wg; out[o++] = 0u;
            wg_patched++;
        } else if (packed && op == 247 && wc == 3 && shifted == 1 && wg_patched == 1 && !seen_merge &&
                   pos + wc < nwords && (words[pos + wc] & 0xffffu) == 251u) {
            seen_merge = words[pos + 1];
            for (uint32_t k = 0; k < wc; k++) out[o++] = words[pos + k];
        } else if (packed && op == 251 && wc >= 3 && seen_merge && !seen_switch) {
            seen_switch = words[pos + 2];
            for (uint32_t k = 0; k < wc; k++) out[o++] = words[pos + k];
        } else if (packed && op == 248 && wc == 2 && seen_switch && words[pos + 1] == seen_switch && !oob_done) {
            for (uint32_t k = 0; k < wc; k++) out[o++] = words[pos + k];
            uint32_t id_ptr = bound++, id_ep = bound++, id_nt = bound++;
            uint32_t id_oob = bound++, id_ex = bound++, id_ct = bound++;
            out[o++] = (4u << 16) | 124u; out[o++] = id_ptr_meta; out[o++] = id_ptr; out[o++] = id_bda_v2;
            out[o++] = (5u << 16) | 65u; out[o++] = id_ptr_u32; out[o++] = id_ep; out[o++] = id_ptr; out[o++] = c0;
            out[o++] = (6u << 16) | 61u; out[o++] = u32_ty; out[o++] = id_nt; out[o++] = id_ep; out[o++] = 2u; out[o++] = 4u;
            out[o++] = (5u << 16) | 175u; out[o++] = bool_ty; out[o++] = id_oob; out[o++] = id_tile_idx; out[o++] = id_nt;
            out[o++] = (3u << 16) | 247u; out[o++] = id_ct; out[o++] = 0u;
            out[o++] = (4u << 16) | 250u; out[o++] = id_oob; out[o++] = id_ex; out[o++] = id_ct;
            out[o++] = (2u << 16) | 248u; out[o++] = id_ex;
            out[o++] = (2u << 16) | 249u; out[o++] = seen_merge;
            out[o++] = (2u << 16) | 248u; out[o++] = id_ct;
            oob_done = 1;
        } else if (op == 99 && wc >= 4) {
            for (uint32_t k = 0; k < wc; k++) out[o++] = words[pos + k];
            uint32_t coord = words[pos + 2];
            uint32_t offsets[3] = { id_10, id_01, id_11 };
            int n_ext = (mode >= 2) ? 3 : 1;
            for (int e = 0; e < n_ext; e++) {
                uint32_t cid = bound++;
                out[o++] = (5u << 16) | 128u; /* OpIAdd */
                out[o++] = v2u_ty;
                out[o++] = cid;
                out[o++] = coord;
                out[o++] = offsets[e];
                out[o++] = words[pos];
                out[o++] = words[pos + 1];
                out[o++] = cid;
                for (uint32_t k = 3; k < wc; k++) out[o++] = words[pos + k];
            }
            writes++;
        } else {
            for (uint32_t k = 0; k < wc; k++) out[o++] = words[pos + k];
        }
        pos += wc;
    }
    if (!ls_patched || shifted != 1 || writes < 1 || writes > 4 || (packed && (wg_patched != 1 || !oob_done))) {
        free(out);
        if (packed) {
            return vk_rewrite_cvrs_spv(words, nwords, 2, 0, out_nwords, out_packed);
        }
        return NULL;
    }
    out[3] = bound;
    *out_nwords = o;
    if (out_packed) *out_packed = packed;
    return out;
}

static inline int fp16_is_safe_glsl_op(uint32_t ext_op) {
    switch (ext_op) {
        case 4:  /* FAbs */
        case 6:  /* FSign */
        case 8:  /* Floor */
        case 9:  /* Ceil */
        case 10: /* Fract */
        case 31: /* Sqrt */
        case 37: /* FMin */
        case 40: /* FMax */
        case 43: /* FClamp */
        case 46: /* FMix */
        case 48: /* Step */
        case 49: /* SmoothStep */
        case 50: /* Fma */
        case 69: /* Normalize */
        case 71: /* Reflect */
        case 79: /* NMin */
        case 80: /* NMax */
        case 81: /* NClamp */
            return 1;
        default:
            return 0;
    }
}

/* Safe core SPIR-V 1.0 RelaxedPrecision (FP16 ALU) injector.
 * Only adds OpDecorate %id RelaxedPrecision in the Annotations section for safe f32/vec2/vec3/vec4
 * color/BRDF/lighting ALU ops, keeping all UVs, image coordinates, depth, BuiltIns, matrix transforms,
 * world-position math, divisions, bitcasts, and StorageBuffer writes strictly FP32. */
static uint32_t *vk_inject_fp16_spv(const uint32_t *words, uint32_t nwords,
                                    uint32_t *out_nwords, uint32_t *out_dec) {
    if (out_dec) *out_dec = 0;
    if (!words || nwords < 20 || words[0] != 0x07230203u) return NULL;
    uint32_t bound = words[3];
    if (bound < 16 || bound > 131072u) return NULL;

    uint8_t *is_f32_ty = (uint8_t *)calloc(bound, 1);
    uint8_t *already_rp = (uint8_t *)calloc(bound, 1);
    uint8_t *unsafe = (uint8_t *)calloc(bound, 1); /* bit0: must stay FP32, bit1: forward pos-taint */
    uint8_t *cand = (uint8_t *)calloc(bound, 1);
    if (!is_f32_ty || !already_rp || !unsafe || !cand) {
        free(is_f32_ty); free(already_rp); free(unsafe); free(cand);
        return NULL;
    }

    uint32_t glsl_ext_id = 0;
    uint32_t f32_scalar_ty = 0;
    uint32_t annot_pos = 0;
    uint32_t first_fn = 0;

    /* Pass 1: Header, decorations, types, constants, globals */
    for (uint32_t pos = 5; pos < nwords; ) {
        uint32_t w = words[pos], wc = w >> 16, op = w & 0xffffu;
        if (wc == 0 || pos + wc > nwords) { first_fn = 0; break; }
        if (op == 54) { first_fn = pos; break; }
        if (annot_pos == 0 && ((op >= 19 && op <= 39) || (op >= 41 && op <= 52) || op == 59)) {
            annot_pos = pos;
        }
        if (op == 11 && wc >= 5) {
            /* OpExtInstImport "GLSL.std.450" */
            if (words[pos + 2] == 0x4c534c47u && words[pos + 3] == 0x6474732eu && words[pos + 4] == 0x3035342eu) {
                glsl_ext_id = words[pos + 1];
            }
        } else if (op == 71 && wc >= 3) {
            uint32_t tid = words[pos + 1], dec = words[pos + 2];
            if (tid < bound) {
                if (dec == 0) already_rp[tid] = 1;       /* RelaxedPrecision */
                else if (dec == 11) unsafe[tid] |= 3u;   /* BuiltIn */
            }
        } else if (op == 22 && wc >= 3 && words[pos + 2] == 32) {
            uint32_t tid = words[pos + 1];
            if (tid < bound) { is_f32_ty[tid] = 1; f32_scalar_ty = tid; }
        } else if (op == 23 && wc == 4) {
            uint32_t tid = words[pos + 1], comp = words[pos + 2], cnt = words[pos + 3];
            if (tid < bound && comp < bound && is_f32_ty[comp] && cnt >= 2 && cnt <= 4) {
                is_f32_ty[tid] = 1;
            }
        } else if (op == 32 && wc == 4) {
            uint32_t tid = words[pos + 1], sc = words[pos + 2];
            if (tid < bound && (sc == 12 || sc == 5349 || sc == 4)) unsafe[tid] |= 1u;
        } else if (op == 59 && wc >= 4) {
            uint32_t vid = words[pos + 2], sc = words[pos + 3];
            if (vid < bound && (sc == 12 || sc == 5349 || sc == 4)) unsafe[vid] |= 1u;
        } else if (op == 43 && wc == 4 && f32_scalar_ty && words[pos + 1] == f32_scalar_ty) {
            uint32_t cid = words[pos + 2];
            uint32_t abs_w = words[pos + 3] & 0x7fffffffu;
            /* Large (>256.0f) or tiny (<1e-3f) constants indicate world coords / depth / epsilon */
            if (cid < bound && (abs_w > 0x43800000u || (abs_w != 0u && abs_w < 0x3a83126fu))) {
                unsafe[cid] |= 2u;
            }
        }
        pos += wc;
    }

    if (!first_fn || !annot_pos || !f32_scalar_ty) {
        free(is_f32_ty); free(already_rp); free(unsafe); free(cand);
        return NULL;
    }

    /* Pass 2: Seed function-body candidates and FP32 safety taints */
    for (uint32_t pos = first_fn; pos < nwords; ) {
        uint32_t w = words[pos], wc = w >> 16, op = w & 0xffffu;
        if (wc == 0 || pos + wc > nwords) break;
        switch (op) {
            case 65: case 66: /* OpAccessChain / OpInBoundsAccessChain */
                if (wc >= 4) {
                    uint32_t res = words[pos + 2], base = words[pos + 3];
                    if (res < bound && base < bound && (unsafe[base] & 3u)) {
                        unsafe[res] |= (unsafe[base] & 3u);
                    }
                }
                break;
            case 61: /* OpLoad */
                if (wc >= 4) {
                    uint32_t res = words[pos + 2], ptr = words[pos + 3];
                    if (res < bound && ptr < bound && (unsafe[ptr] & 3u)) {
                        unsafe[res] |= (unsafe[ptr] & 3u);
                    }
                }
                break;
            case 62: /* OpStore */
                if (wc >= 3) {
                    uint32_t ptr = words[pos + 1], val = words[pos + 2];
                    if (ptr < bound && val < bound && (unsafe[ptr] & 1u)) {
                        unsafe[val] |= 1u;
                    }
                }
                break;
            case 87: case 88: case 91: case 92: case 95: case 98: /* Image sample/fetch/read (no dref) */
                if (wc >= 5) {
                    uint32_t cid = words[pos + 4];
                    if (cid < bound) unsafe[cid] |= 1u;
                    for (uint32_t k = 6; k < wc; k++) {
                        uint32_t oid = words[pos + k];
                        if (oid < bound) unsafe[oid] |= 1u;
                    }
                }
                break;
            case 89: case 90: case 93: case 94: case 96: case 97: /* Image dref/gather */
                if (wc >= 6) {
                    uint32_t cid = words[pos + 4], did = words[pos + 5];
                    if (cid < bound) unsafe[cid] |= 1u;
                    if (did < bound) unsafe[did] |= 1u;
                    for (uint32_t k = 7; k < wc; k++) {
                        uint32_t oid = words[pos + k];
                        if (oid < bound) unsafe[oid] |= 1u;
                    }
                }
                break;
            case 99: /* OpImageWrite: coord stays FP32, texel color can be FP16 */
                if (wc >= 4) {
                    uint32_t cid = words[pos + 2];
                    if (cid < bound) unsafe[cid] |= 1u;
                }
                break;
            case 109: case 110: case 111: case 112: case 124: /* ConvertFTo*/ /*SToF/UToF/Bitcast */
                if (wc >= 4) {
                    uint32_t res = words[pos + 2], src = words[pos + 3];
                    if (res < bound) unsafe[res] |= 1u;
                    if (src < bound) unsafe[src] |= 1u;
                }
                break;
            case 143: case 144: case 145: case 146: case 147: /* Matrix ops */
                if (wc >= 5) {
                    uint32_t res = words[pos + 2], a = words[pos + 3], b = words[pos + 4];
                    if (res < bound) unsafe[res] |= 3u;
                    if (a < bound) unsafe[a] |= 1u;
                    if (b < bound) unsafe[b] |= 1u;
                }
                break;
            case 136: case 139: case 141: /* OpFDiv / OpFRem / OpFMod */
                if (wc >= 5) {
                    uint32_t res = words[pos + 2];
                    if (res < bound) unsafe[res] |= 3u;
                }
                break;
            case 79: case 80: case 81: case 82:
            case 127: case 129: case 131: case 133: case 142: case 148: case 169:
                if (wc >= 4) {
                    uint32_t rty = words[pos + 1], res = words[pos + 2];
                    if (rty < bound && is_f32_ty[rty] && res < bound && !already_rp[res]) {
                        cand[res] = 1;
                    }
                }
                break;
            case 12: /* OpExtInst */
                if (wc >= 6 && glsl_ext_id && words[pos + 3] == glsl_ext_id &&
                    fp16_is_safe_glsl_op(words[pos + 4])) {
                    uint32_t rty = words[pos + 1], res = words[pos + 2];
                    if (rty < bound && is_f32_ty[rty] && res < bound && !already_rp[res]) {
                        cand[res] = 1;
                    }
                }
                break;
            default:
                break;
        }
        pos += wc;
    }

    /* Pass 3a: Forward position/depth/div taint (2 hops -> keeps worldPos, L=lightPos-worldPos, dot(L,L) FP32) */
    for (int hop = 0; hop < 2; hop++) {
        uint8_t set_mask = (hop == 0) ? 3u : 1u;
        for (uint32_t pos = first_fn; pos < nwords; ) {
            uint32_t w = words[pos], wc = w >> 16, op = w & 0xffffu;
            if (wc == 0 || pos + wc > nwords) break;
            if (wc >= 4) {
                uint32_t res = words[pos + 2];
                if (res < bound && cand[res]) {
                    uint32_t start = 3, end = wc;
                    if (op == 79 || op == 82) end = (wc > 5) ? 5 : wc;
                    else if (op == 81) end = 4;
                    else if (op == 12) start = 5;
                    for (uint32_t k = start; k < end; k++) {
                        uint32_t oid = words[pos + k];
                        if (oid < bound && (unsafe[oid] & 2u)) {
                            unsafe[res] |= set_mask;
                            break;
                        }
                    }
                }
            }
            pos += wc;
        }
    }

    /* Pass 3b: Backward taint (4 passes -> keeps every UV/coord/matrix/bitcast producer FP32) */
    for (int iter = 0; iter < 4; iter++) {
        int changed = 0;
        for (uint32_t pos = first_fn; pos < nwords; ) {
            uint32_t w = words[pos], wc = w >> 16, op = w & 0xffffu;
            if (wc == 0 || pos + wc > nwords) break;
            if (wc >= 4) {
                uint32_t res = words[pos + 2];
                if (res < bound && (unsafe[res] & 1u)) {
                    if (op == 245) { /* OpPhi: value operands at 3, 5, 7... */
                        for (uint32_t k = 3; k + 1 < wc; k += 2) {
                            uint32_t oid = words[pos + k];
                            if (oid < bound && !(unsafe[oid] & 1u)) { unsafe[oid] |= 1u; changed = 1; }
                        }
                    } else if (cand[res] || op == 136 || op == 139 || op == 141) {
                        uint32_t start = 3, end = wc;
                        if (op == 79 || op == 82) end = (wc > 5) ? 5 : wc;
                        else if (op == 81) end = 4;
                        else if (op == 12) start = 5;
                        for (uint32_t k = start; k < end; k++) {
                            uint32_t oid = words[pos + k];
                            if (oid < bound && !(unsafe[oid] & 1u)) { unsafe[oid] |= 1u; changed = 1; }
                        }
                    }
                }
            }
            pos += wc;
        }
        if (!changed) break;
    }

    uint32_t dec_cnt = 0;
    for (uint32_t id = 1; id < bound; id++) {
        if (cand[id] && !(unsafe[id] & 1u) && !already_rp[id]) dec_cnt++;
    }
    if (dec_cnt < 8) {
        free(is_f32_ty); free(already_rp); free(unsafe); free(cand);
        return NULL;
    }

    uint32_t new_nwords = nwords + dec_cnt * 3u;
    uint32_t *out = (uint32_t *)malloc((size_t)new_nwords * sizeof(uint32_t));
    if (!out) {
        free(is_f32_ty); free(already_rp); free(unsafe); free(cand);
        return NULL;
    }
    memcpy(out, words, (size_t)annot_pos * sizeof(uint32_t));
    uint32_t o = annot_pos;
    for (uint32_t id = 1; id < bound; id++) {
        if (cand[id] && !(unsafe[id] & 1u) && !already_rp[id]) {
            out[o++] = (3u << 16) | 71u; /* OpDecorate */
            out[o++] = id;
            out[o++] = 0u;               /* RelaxedPrecision */
        }
    }
    memcpy(out + o, words + annot_pos, (size_t)(nwords - annot_pos) * sizeof(uint32_t));
    o += (nwords - annot_pos);

    free(is_f32_ty); free(already_rp); free(unsafe); free(cand);
    *out_nwords = o;
    if (out_dec) *out_dec = dec_cnt;
    return out;
}

static void cvrs3_map_insert(uint64_t pipe, uint64_t prep_pipe) {
    if (!pipe || !prep_pipe) return;
    pthread_mutex_lock(&g_prof_meta_lock);
    uint32_t idx = (uint32_t)((pipe ^ (pipe >> 33)) * 0xff51afd7ed558ccdULL >> 50) & ZPRE_HT_MASK;
    for (uint32_t i = 0; i < 64; i++) {
        Cvrs3PipeMap *slot = &g_cvrs3_pipe_map[(idx + i) & ZPRE_HT_MASK];
        if (slot->pipe == pipe || slot->pipe == 0) {
            slot->prep_pipe = prep_pipe;
            __atomic_store_n(&slot->pipe, pipe, __ATOMIC_RELEASE);
            break;
        }
    }
    pthread_mutex_unlock(&g_prof_meta_lock);
}

static inline uint64_t cvrs3_map_lookup(uint64_t pipe) {
    if (!pipe) return 0;
    uint32_t idx = (uint32_t)((pipe ^ (pipe >> 33)) * 0xff51afd7ed558ccdULL >> 50) & ZPRE_HT_MASK;
    for (uint32_t i = 0; i < 64; i++) {
        const Cvrs3PipeMap *slot = &g_cvrs3_pipe_map[(idx + i) & ZPRE_HT_MASK];
        uint64_t p = __atomic_load_n(&slot->pipe, __ATOMIC_ACQUIRE);
        if (p == pipe) return slot->prep_pipe;
        if (p == 0) return 0;
    }
    return 0;
}

/* Create or reuse a 1-thread CVRS3 prep pipeline compiled with BG3's EXACT VkPipelineLayout so
 * binding prep_pipe before DISPI NEVER disturbs previously bound descriptor sets or push constants! */
static VkPipeline cvrs3_get_prep_for_layout(VkPipelineLayout layout) {
    if (!layout || !g_cvrs_dev || !g_cvrs_ccp || !g_cvrs_prep_sm) return g_cvrs_prep_pipe;
    pthread_mutex_lock(&g_prof_meta_lock);
    for (int i = 0; i < g_cvrs3_layout_cnt; i++) {
        if (g_cvrs3_layouts[i].layout == layout) {
            VkPipeline p = g_cvrs3_layouts[i].prep_pipe;
            pthread_mutex_unlock(&g_prof_meta_lock);
            return p;
        }
    }
    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = g_cvrs_prep_sm;
    cpci.stage.pName = "main";
    cpci.layout = layout;
    VkPipeline prep = VK_NULL_HANDLE;
    VkResult pr = g_cvrs_ccp(g_cvrs_dev, VK_NULL_HANDLE, 1, &cpci, NULL, &prep);
    if (pr == VK_SUCCESS && prep) {
        if (g_cvrs3_layout_cnt < CVRS3_LAYOUT_CACHE_MAX) {
            g_cvrs3_layouts[g_cvrs3_layout_cnt].layout = layout;
            g_cvrs3_layouts[g_cvrs3_layout_cnt].prep_pipe = prep;
            g_cvrs3_layout_cnt++;
            LOGI("VKOPT CVRS3: cached layout-matched prep_pipe #%d (layout=%p pipe=%p)",
                 g_cvrs3_layout_cnt, (void *)layout, (void *)prep);
        }
    } else {
        LOGW("VKOPT CVRS3: layout-matched prep_pipe failed (%d) for layout=%p", (int)pr, (void *)layout);
        prep = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&g_prof_meta_lock);
    return prep;
}

static int32_t vk_opt_CreateShaderModule(SeCpu *c, void *ctx) {
    PFN_vkCreateShaderModule fn = (PFN_vkCreateShaderModule)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    const VkShaderModuleCreateInfo *in = (const VkShaderModuleCreateInfo *)(uintptr_t)SYSV_ARG1(c);
    const VkAllocationCallbacks *al = (const VkAllocationCallbacks *)(uintptr_t)SYSV_ARG2(c);
    VkShaderModule *out = (VkShaderModule *)(uintptr_t)SYSV_ARG3(c);
    if (!in || !in->pCode || in->codeSize < 20 || (in->codeSize & 3) != 0 || !out) {
        return sysv_ret(c, (uint64_t)(int64_t)fn(dev, in, al, out));
    }

    const uint32_t *words = in->pCode;
    uint32_t nwords = (uint32_t)(in->codeSize >> 2);
    if (words[0] != 0x07230203u) {
        return sysv_ret(c, (uint64_t)(int64_t)fn(dev, in, al, out));
    }
    ProfShaderInfo si;
    memset(&si, 0, sizeof(si));
    si.exec_model = 0xffffffffu;
    si.bytes = (uint32_t)in->codeSize;
    int in_fn = 0;
    int has_discard = 0;
    int wg_vars = 0;
    int has_barrier = 0;

    for (uint32_t pos = 5; pos < nwords; ) {
        uint32_t w = words[pos];
        uint32_t wc = w >> 16;
        uint32_t op = w & 0xffffu;
        if (wc == 0 || pos + wc > nwords) break;
        if (op == 15 && wc >= 3) {
            si.exec_model = words[pos + 1];
        } else if (op == 16 && wc >= 6 && words[pos + 2] == 17) {
            si.wg_x = words[pos + 3];
            si.wg_y = words[pos + 4];
            si.wg_z = words[pos + 5];
        } else if (op == 59 && wc >= 4 && words[pos + 3] == 4) {
            wg_vars++;
        } else if (op == 54) {
            in_fn = 1;
        } else if (in_fn) {
            switch (op) {
                case 127: case 129: case 131: case 133: case 136: case 142: case 148:
                    si.falu++;
                    break;
                case 87: case 88: case 89: case 90: case 95: case 98:
                    si.tex++;
                    break;
                case 99:
                    si.imgw++;
                    break;
                case 224: /* OpControlBarrier */
                    has_barrier = 1;
                    break;
                case 252: /* OpKill */
                case 238: /* OpDemoteToHelperInvocation */
                    has_discard = 1;
                    break;
                default:
                    break;
            }
        }
        pos += wc;
    }

    VkShaderModuleCreateInfo mod_ci = *in;
    const VkShaderModuleCreateInfo *use_ci = in;
    uint32_t *rewritten = NULL;
    uint32_t cvrs_nw = 0;
    uint32_t *fp16_buf = NULL;
    if (si.exec_model == 5) {
        if (vk_fast_dither_enabled() &&
            si.wg_x == 16 && si.wg_y == 16 && si.wg_z == 1 &&
            si.falu >= 4 && si.falu <= 16 && si.tex == 2 && si.imgw == 3 &&
            wg_vars == 2 && has_barrier) {
            mod_ci.codeSize = sizeof(k_fast_dither_spv);
            mod_ci.pCode = k_fast_dither_spv;
            use_ci = &mod_ci;
            uint32_t dc = __atomic_add_fetch(&g_dither_patched, 1, __ATOMIC_RELAXED);
            LOGI("VKOPT FAST_DITHER: replaced 16x16 dither resolve shader #%u (orig=%uB -> %zuB)",
                 dc, si.bytes, sizeof(k_fast_dither_spv));
        } else if (vk_cvrs_mode() > 0 &&
                   si.wg_x == 8 && si.wg_y == 8 && si.wg_z == 1 &&
                   si.falu >= 400 && si.falu <= 2400 && si.tex >= 20 && si.imgw == 2 && wg_vars == 0) {
            /* Only patch homogeneous single-material interior tile shaders (falu=715..1628).
             * Keep mixed-material / hair-silhouette / face-edge uber-tile shaders (falu~4000, ~307KB)
             * at native 1x1 per-pixel lighting so wispy hair tips & character edges have zero dots! */
            int is_packed = 0;
            rewritten = vk_rewrite_cvrs_spv(words, nwords, vk_cvrs_mode(), g_cvrs_meta_bda, &cvrs_nw, &is_packed);
            if (rewritten) {
                mod_ci.codeSize = (size_t)cvrs_nw * sizeof(uint32_t);
                mod_ci.pCode = rewritten;
                use_ci = &mod_ci;
                si.is_cvrs3 = (uint8_t)(is_packed ? 1 : 0);
                uint32_t cc = __atomic_add_fetch(&g_cvrs_patched, 1, __ATOMIC_RELAXED);
                if (cc <= 5 || (cc % 20) == 0) {
                    LOGI("VKOPT CVRS(mode=%d,packed=%d): patched 8x8 deferred lighting shader #%u (falu=%u tex=%u)",
                         vk_cvrs_mode(), is_packed, cc, si.falu, si.tex);
                }
            }
        }
    }

    int fp16_m = vk_fp16_mode();
    if (fp16_m > 0 &&
        ((si.exec_model == 4 && si.falu >= 16) ||
         (fp16_m >= 2 && si.exec_model == 5 && si.falu >= 40 && use_ci->pCode != k_fast_dither_spv))) {
        uint32_t fnw = 0, dec_cnt = 0;
        const uint32_t *src_w = use_ci->pCode;
        uint32_t src_nw = (uint32_t)(use_ci->codeSize >> 2);
        fp16_buf = vk_inject_fp16_spv(src_w, src_nw, &fnw, &dec_cnt);
        if (fp16_buf) {
            mod_ci.codeSize = (size_t)fnw * sizeof(uint32_t);
            mod_ci.pCode = fp16_buf;
            use_ci = &mod_ci;
            si.fp16_dec = dec_cnt;
            uint32_t fc = __atomic_add_fetch(&g_fp16_patched, 1, __ATOMIC_RELAXED);
            uint64_t tot = __atomic_add_fetch(&g_fp16_ops_total, (uint64_t)dec_cnt, __ATOMIC_RELAXED);
            if (fc <= 5 || (fc % 250) == 0) {
                LOGI("VKOPT FP16: relaxed shader #%u (stage=%u falu=%u dec=%u total_ops=%llu)",
                     fc, si.exec_model, si.falu, dec_cnt, (unsigned long long)tot);
            }
        }
    }

    VkResult r = fn(dev, use_ci, al, out);
    if (r != VK_SUCCESS && fp16_buf && rewritten && cvrs_nw > 0) {
        LOGW("VKOPT FP16+CVRS shader failed (VkResult=%d), retrying CVRS only", (int)r);
        mod_ci.pCode = rewritten;
        mod_ci.codeSize = (size_t)cvrs_nw * sizeof(uint32_t);
        r = fn(dev, &mod_ci, al, out);
    }
    if (r != VK_SUCCESS && use_ci != in) {
        LOGW("VKOPT shader rewrite failed (VkResult=%d), falling back to original", (int)r);
        si.is_cvrs3 = 0;
        r = fn(dev, in, al, out);
    }
    free(fp16_buf);
    free(rewritten);
    if (r != VK_SUCCESS || !*out) {
        return sysv_ret(c, (uint64_t)(int64_t)r);
    }

    if (si.exec_model == 5 && (vk_prof_enabled() || vk_vt_amort_enabled() || si.is_cvrs3)) {
        si.handle = (uint64_t)(uintptr_t)*out;
        prof_store_shader(&si);
    }
    if (has_discard && si.exec_model == 4) {
        zpre_set_insert(g_discard_shaders, (uint64_t)(uintptr_t)*out);
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static int32_t vk_opt_CreateComputePipelines(SeCpu *c, void *ctx) {
    PFN_vkCreateComputePipelines fn = (PFN_vkCreateComputePipelines)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    VkPipelineCache cache = (VkPipelineCache)(uintptr_t)SYSV_ARG1(c);
    uint32_t count = (uint32_t)SYSV_ARG2(c);
    const VkComputePipelineCreateInfo *in = (const VkComputePipelineCreateInfo *)(uintptr_t)SYSV_ARG3(c);
    const VkAllocationCallbacks *al = (const VkAllocationCallbacks *)(uintptr_t)SYSV_ARG4(c);
    VkPipeline *out = (VkPipeline *)(uintptr_t)SYSV_ARG5(c);
    VkResult r = fn(dev, cache, count, in, al, out);
    if (r == VK_SUCCESS && in && out) {
        for (uint32_t i = 0; i < count; i++) {
            ProfShaderInfo si;
            if (prof_lookup_shader((uint64_t)(uintptr_t)in[i].stage.module, &si)) {
                if (si.is_cvrs3) {
                    VkPipeline prep = cvrs3_get_prep_for_layout(in[i].layout);
                    if (prep) {
                        cvrs3_map_insert((uint64_t)(uintptr_t)out[i], (uint64_t)(uintptr_t)prep);
                    }
                }
                if (vk_vt_amort_enabled() && si.tex >= 200 && si.imgw == 0) {
                    zpre_set_insert(g_vt_amort_pipes, (uint64_t)(uintptr_t)out[i]);
                }
                if (vk_prof_enabled()) {
                    uint32_t pid = prof_get_cpipe_id((uint64_t)(uintptr_t)out[i]);
                    LOGI("VKPROF CPIPE p=%u bytes=%u wg=%ux%ux%u falu=%u tex=%u imgw=%u",
                         pid, si.bytes, si.wg_x, si.wg_y, si.wg_z, si.falu, si.tex, si.imgw);
                }
            }
        }
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static inline uint32_t prof_hash(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (uint32_t)(h & PROF_HT_MASK);
}

static uint32_t prof_get_cpipe_id(uint64_t pipe) {
    if (!pipe) return 0;
    uint32_t idx = prof_hash(pipe);
    for (uint32_t i = 0; i < 64; i++) {
        ProfPipeInfo *e = &g_prof_cpipes[(idx + i) & PROF_HT_MASK];
        if (e->handle == pipe) return e->id;
        if (e->handle == 0) {
            pthread_mutex_lock(&g_prof_meta_lock);
            if (e->handle == 0) {
                e->handle = pipe;
                e->id = g_cpipe_next_id++;
            }
            uint32_t id = e->id;
            pthread_mutex_unlock(&g_prof_meta_lock);
            return id;
        }
    }
    return 0;
}

static ProfCBInfo *prof_find_cb(uint64_t cb, int create) {
    uint32_t idx = prof_hash(cb);
    for (uint32_t i = 0; i < 64; i++) {
        ProfCBInfo *e = &g_prof_cbs[(idx + i) & PROF_HT_MASK];
        if (e->handle == cb) return e;
        if (create && e->handle == 0) {
            e->handle = cb;
            e->level = 0;
            e->open_rec = -1;
            e->cur_draws = 0;
            e->cur_cpipe = 0;
            e->skip_draws = 0;
            return e;
        }
    }
    return NULL;
}

static __thread uint64_t t_last_cb_h = 0;
static __thread ProfCBInfo *t_last_cbi = NULL;

static inline ProfCBInfo *prof_find_cb_fast(uint64_t cb, int create) {
    if (__builtin_expect(cb == t_last_cb_h && t_last_cbi != NULL, 1)) {
        return t_last_cbi;
    }
    ProfCBInfo *e = prof_find_cb(cb, create);
    if (e) {
        t_last_cb_h = cb;
        t_last_cbi = e;
    }
    return e;
}

static void prof_store_rp(uint64_t rp, uint64_t load_rp, uint32_t att_cnt, const uint32_t *fmts,
                          const uint8_t *lops, const uint8_t *sops, uint8_t depth_idx) {
    pthread_mutex_lock(&g_prof_meta_lock);
    uint32_t idx = prof_hash(rp);
    for (uint32_t i = 0; i < 64; i++) {
        ProfRPInfo *e = &g_prof_rps[(idx + i) & PROF_HT_MASK];
        if (e->handle == rp || e->handle == 0) {
            e->handle = rp;
            e->load_rp = load_rp;
            e->att_cnt = att_cnt > 8 ? 8 : att_cnt;
            e->depth_idx = depth_idx;
            for (uint32_t k = 0; k < e->att_cnt; k++) {
                e->fmts[k] = fmts[k];
                e->load_ops[k] = lops[k];
                e->store_ops[k] = sops[k];
            }
            break;
        }
    }
    pthread_mutex_unlock(&g_prof_meta_lock);
}

static int prof_lookup_rp(uint64_t rp, ProfRPInfo *out) {
    pthread_mutex_lock(&g_prof_meta_lock);
    uint32_t idx = prof_hash(rp);
    int ok = 0;
    for (uint32_t i = 0; i < 64; i++) {
        ProfRPInfo *e = &g_prof_rps[(idx + i) & PROF_HT_MASK];
        if (e->handle == rp) { *out = *e; ok = 1; break; }
        if (e->handle == 0) break;
    }
    pthread_mutex_unlock(&g_prof_meta_lock);
    return ok;
}

static void prof_store_fb(uint64_t fb, uint64_t rp, uint32_t w, uint32_t h) {
    pthread_mutex_lock(&g_prof_meta_lock);
    uint32_t idx = prof_hash(fb);
    for (uint32_t i = 0; i < 64; i++) {
        ProfFBInfo *e = &g_prof_fbs[(idx + i) & PROF_HT_MASK];
        if (e->handle == fb || e->handle == 0) {
            e->handle = fb; e->rp = rp; e->w = w; e->h = h;
            break;
        }
    }
    pthread_mutex_unlock(&g_prof_meta_lock);
}

static int prof_alloc_rec(uint32_t kind, const char *desc, uint32_t *out_slot) {
    if (__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) != 1) return -1;
    uint32_t r = __atomic_fetch_add(&g_prof_rec_cnt, 1, __ATOMIC_RELAXED);
    if (r >= PROF_MAX_RECS) return -1;
    uint32_t s = __atomic_fetch_add(&g_prof_slot, 2, __ATOMIC_RELAXED);
    if (s + 2 > PROF_MAX_SLOTS) return -1;
    g_prof_recs[r].slot = s;
    g_prof_recs[r].draws = 0;
    g_prof_recs[r].kind = kind;
    snprintf(g_prof_recs[r].desc, sizeof(g_prof_recs[r].desc), "%s", desc);
    *out_slot = s;
    return (int)r;
}

static void prof_finish_and_dump(void) {
    if (!g_prof_dev || !g_prof_pool || !g_prof_get_qpr) return;
    uint32_t nrec = __atomic_load_n(&g_prof_rec_cnt, __ATOMIC_ACQUIRE);
    if (nrec > PROF_MAX_RECS) nrec = PROF_MAX_RECS;
    uint32_t nslot = __atomic_load_n(&g_prof_slot, __ATOMIC_ACQUIRE);
    if (nslot > PROF_MAX_SLOTS) nslot = PROF_MAX_SLOTS;
    if (nrec == 0 || nslot < 2) return;

    uint64_t ts[PROF_MAX_SLOTS];
    memset(ts, 0, sizeof(ts));
    VkResult qr = g_prof_get_qpr(g_prof_dev, g_prof_pool, 0, nslot,
                                 (size_t)nslot * sizeof(uint64_t), ts,
                                 sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (qr != VK_SUCCESS) {
        LOGW("VKPROF getQueryPoolResults=%d (nslot=%u nrec=%u)", (int)qr, nslot, nrec);
        return;
    }

    typedef struct Agg {
        char desc[64];
        double ms;
        uint32_t count;
        uint32_t draws;
    } Agg;
    Agg aggs[256];
    int nagg = 0;
    double total_ms = 0.0;
    uint32_t valid = 0;
    for (uint32_t i = 0; i < nrec; i++) {
        uint32_t s = g_prof_recs[i].slot;
        if (s + 1 >= nslot) continue;
        uint64_t t0 = ts[s], t1 = ts[s + 1];
        if (t0 == 0 || t1 < t0) continue;
        double ms = (double)(t1 - t0) * (double)g_prof_ts_period / 1e6;
        if (ms > 200.0) continue; /* discard cross-frame outlier */
        total_ms += ms;
        valid++;
        int found = -1;
        for (int j = 0; j < nagg; j++) {
            if (strcmp(aggs[j].desc, g_prof_recs[i].desc) == 0) { found = j; break; }
        }
        if (found < 0 && nagg < 256) {
            found = nagg++;
            snprintf(aggs[found].desc, sizeof(aggs[found].desc), "%s", g_prof_recs[i].desc);
            aggs[found].ms = 0.0;
            aggs[found].count = 0;
            aggs[found].draws = 0;
        }
        if (found >= 0) {
            aggs[found].ms += ms;
            aggs[found].count++;
            aggs[found].draws += g_prof_recs[i].draws;
        }
    }
    for (int i = 1; i < nagg; i++) {
        Agg key = aggs[i];
        int j = i - 1;
        while (j >= 0 && aggs[j].ms < key.ms) { aggs[j + 1] = aggs[j]; j--; }
        aggs[j + 1] = key;
    }
    LOGI("VKPROF === FRAME GPU BREAKDOWN: sum=%.2fms valid=%u/%u rp=%llu drp=%llu draw=%llu drawIdx=%llu drawInd=%llu disp=%llu dispi=%llu bar=%llu zskip=%llu zkept=%llu ===",
         total_ms, valid, nrec,
         (unsigned long long)__atomic_exchange_n(&g_pf_rp, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_drp, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_draw, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_drawidx, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_drawind, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_disp, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_dispi, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_bar, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_zpre_skip, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_zpre_kept, 0, __ATOMIC_RELAXED));
    LOGI("VKPROF ZPRE_PIPES zp_skip=%u zp_disc=%u zp_cull0=%u | gb_eq_nodisc=%u gb_eq_disc=%u gb_eq_cull0=%u gb_w1=%u",
         g_stat_zp_skip, g_stat_zp_disc, g_stat_zp_cull0,
         g_stat_gb_eq_nodisc, g_stat_gb_eq_disc, g_stat_gb_eq_cull0, g_stat_gb_w1);
    int top = nagg < 25 ? nagg : 25;
    for (int i = 0; i < top; i++) {
        LOGI("VKPROF #%02d %6.2fms (%5.1f%%) n=%3u draws=%4u | %s",
             i + 1, aggs[i].ms, total_ms > 0.01 ? (aggs[i].ms * 100.0 / total_ms) : 0.0,
             aggs[i].count, aggs[i].draws, aggs[i].desc);
    }
    if (vk_prof_enabled() >= 2) {
        int seq_n = 0;
        for (uint32_t i = 0; i < nrec && seq_n < 50; i++) {
            uint32_t s = g_prof_recs[i].slot;
            if (s + 1 >= nslot) continue;
            uint64_t t0 = ts[s], t1 = ts[s + 1];
            if (t0 == 0 || t1 < t0) continue;
            double ms = (double)(t1 - t0) * (double)g_prof_ts_period / 1e6;
            if (ms >= 0.12 && ms <= 200.0) {
                LOGI("VKPROF SEQ %02d %5.2fms d=%4u | %s", seq_n++, ms, g_prof_recs[i].draws, g_prof_recs[i].desc);
            }
        }
    }
}

static int32_t vk_prof_AllocateCommandBuffers(SeCpu *c, void *ctx) {
    PFN_vkAllocateCommandBuffers fn = (PFN_vkAllocateCommandBuffers)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    const VkCommandBufferAllocateInfo *ai = (const VkCommandBufferAllocateInfo *)(uintptr_t)SYSV_ARG1(c);
    VkCommandBuffer *cbs = (VkCommandBuffer *)(uintptr_t)SYSV_ARG2(c);
    VkResult r = fn(dev, ai, cbs);
    if (r == VK_SUCCESS && ai && cbs) {
        pthread_mutex_lock(&g_prof_meta_lock);
        for (uint32_t i = 0; i < ai->commandBufferCount; i++) {
            ProfCBInfo *e = prof_find_cb((uint64_t)(uintptr_t)cbs[i], 1);
            if (e) { e->level = (uint32_t)ai->level; e->open_rec = -1; e->cur_draws = 0; }
        }
        pthread_mutex_unlock(&g_prof_meta_lock);
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static int32_t vk_prof_CreateRenderPass(SeCpu *c, void *ctx) {
    PFN_vkCreateRenderPass fn = (PFN_vkCreateRenderPass)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    const VkRenderPassCreateInfo *ci = (const VkRenderPassCreateInfo *)(uintptr_t)SYSV_ARG1(c);
    const VkAllocationCallbacks *al = (const VkAllocationCallbacks *)(uintptr_t)SYSV_ARG2(c);
    VkRenderPass *out = (VkRenderPass *)(uintptr_t)SYSV_ARG3(c);
    VkRenderPassCreateInfo ci_mod;
    VkAttachmentDescription atts_mod[16];
    const VkRenderPassCreateInfo *ci_use = ci;
    if (vk_ubwc_enabled() && g_has_store_op_none && ci && ci->attachmentCount > 0 && ci->attachmentCount <= 16 && ci->pAttachments && ci->pSubpasses) {
        int changed = 0;
        memcpy(atts_mod, ci->pAttachments, sizeof(VkAttachmentDescription) * ci->attachmentCount);
        for (uint32_t i = 0; i < ci->attachmentCount; i++) {
            uint32_t fmt = (uint32_t)atts_mod[i].format;
            if (fmt >= 124 && fmt <= 130 &&
                atts_mod[i].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
                atts_mod[i].storeOp == VK_ATTACHMENT_STORE_OP_STORE) {
                int all_ro = (ci->subpassCount > 0);
                for (uint32_t s = 0; s < ci->subpassCount && all_ro; s++) {
                    const VkAttachmentReference *dr = ci->pSubpasses[s].pDepthStencilAttachment;
                    if (dr && dr->attachment == i &&
                        dr->layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
                        all_ro = 0;
                    }
                }
                if (all_ro) {
                    /* VK_ATTACHMENT_STORE_OP_NONE (1000301000, Vulkan 1.3 core) skips GMEM->DDR writeback
                     * WITHOUT discarding/invalidating the depth/stencil buffer (unlike DONT_CARE!). */
                    atts_mod[i].storeOp = (VkAttachmentStoreOp)1000301000;
                    atts_mod[i].stencilStoreOp = (VkAttachmentStoreOp)1000301000;
                    changed = 1;
                }
            }
        }
        if (changed) {
            ci_mod = *ci;
            ci_mod.pAttachments = atts_mod;
            ci_use = &ci_mod;
        }
    }
    VkResult r = fn(dev, ci_use, al, out);
    if (r == VK_SUCCESS && ci && out && *out) {
        uint32_t fmts[8] = {0}; uint8_t lops[8] = {0}, sops[8] = {0}; uint8_t di = 255;
        uint32_t n = ci->attachmentCount > 8 ? 8 : ci->attachmentCount;
        for (uint32_t i = 0; i < n; i++) {
            fmts[i] = (uint32_t)ci->pAttachments[i].format;
            lops[i] = (uint8_t)ci->pAttachments[i].loadOp;
            sops[i] = (uint8_t)ci->pAttachments[i].storeOp;
            if (fmts[i] >= 124 && fmts[i] <= 130) di = (uint8_t)i;
        }
        VkRenderPass load_rp = VK_NULL_HANDLE;
        if (vk_shad_mode() > 0 && n == 1 &&
            (fmts[0] == VK_FORMAT_D16_UNORM || fmts[0] == VK_FORMAT_D32_SFLOAT) &&
            ci->pAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            VkAttachmentDescription att = ci->pAttachments[0];
            att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            if (att.initialLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
                att.initialLayout = att.finalLayout;
            }
            VkRenderPassCreateInfo lci = *ci;
            lci.pAttachments = &att;
            if (fn(dev, &lci, NULL, &load_rp) != VK_SUCCESS) load_rp = VK_NULL_HANDLE;
        }
        prof_store_rp((uint64_t)(uintptr_t)*out, (uint64_t)(uintptr_t)load_rp, n, fmts, lops, sops, di);
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static int32_t vk_prof_CreateRenderPass2(SeCpu *c, void *ctx) {
    PFN_vkCreateRenderPass2 fn = (PFN_vkCreateRenderPass2)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    const VkRenderPassCreateInfo2 *ci = (const VkRenderPassCreateInfo2 *)(uintptr_t)SYSV_ARG1(c);
    const VkAllocationCallbacks *al = (const VkAllocationCallbacks *)(uintptr_t)SYSV_ARG2(c);
    VkRenderPass *out = (VkRenderPass *)(uintptr_t)SYSV_ARG3(c);
    VkRenderPassCreateInfo2 ci_mod;
    VkAttachmentDescription2 atts_mod[16];
    const VkRenderPassCreateInfo2 *ci_use = ci;
    if (vk_ubwc_enabled() && g_has_store_op_none && ci && ci->attachmentCount > 0 && ci->attachmentCount <= 16 && ci->pAttachments && ci->pSubpasses) {
        int changed = 0;
        memcpy(atts_mod, ci->pAttachments, sizeof(VkAttachmentDescription2) * ci->attachmentCount);
        for (uint32_t i = 0; i < ci->attachmentCount; i++) {
            uint32_t fmt = (uint32_t)atts_mod[i].format;
            if (fmt >= 124 && fmt <= 130 &&
                atts_mod[i].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
                atts_mod[i].storeOp == VK_ATTACHMENT_STORE_OP_STORE) {
                int all_ro = (ci->subpassCount > 0);
                for (uint32_t s = 0; s < ci->subpassCount && all_ro; s++) {
                    const VkAttachmentReference2 *dr = ci->pSubpasses[s].pDepthStencilAttachment;
                    if (dr && dr->attachment == i &&
                        dr->layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
                        all_ro = 0;
                    }
                }
                if (all_ro) {
                    atts_mod[i].storeOp = (VkAttachmentStoreOp)1000301000;
                    atts_mod[i].stencilStoreOp = (VkAttachmentStoreOp)1000301000;
                    changed = 1;
                }
            }
        }
        if (changed) {
            ci_mod = *ci;
            ci_mod.pAttachments = atts_mod;
            ci_use = &ci_mod;
        }
    }
    VkResult r = fn(dev, ci_use, al, out);
    if (r == VK_SUCCESS && ci && out && *out) {
        uint32_t fmts[8] = {0}; uint8_t lops[8] = {0}, sops[8] = {0}; uint8_t di = 255;
        uint32_t n = ci->attachmentCount > 8 ? 8 : ci->attachmentCount;
        for (uint32_t i = 0; i < n; i++) {
            fmts[i] = (uint32_t)ci->pAttachments[i].format;
            lops[i] = (uint8_t)ci->pAttachments[i].loadOp;
            sops[i] = (uint8_t)ci->pAttachments[i].storeOp;
            if (fmts[i] >= 124 && fmts[i] <= 130) di = (uint8_t)i;
        }
        VkRenderPass load_rp = VK_NULL_HANDLE;
        if (vk_shad_mode() > 0 && n == 1 &&
            (fmts[0] == VK_FORMAT_D16_UNORM || fmts[0] == VK_FORMAT_D32_SFLOAT) &&
            ci->pAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            VkAttachmentDescription2 att = ci->pAttachments[0];
            att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            if (att.initialLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
                att.initialLayout = att.finalLayout;
            }
            VkRenderPassCreateInfo2 lci = *ci;
            lci.pAttachments = &att;
            if (fn(dev, &lci, NULL, &load_rp) != VK_SUCCESS) load_rp = VK_NULL_HANDLE;
        }
        prof_store_rp((uint64_t)(uintptr_t)*out, (uint64_t)(uintptr_t)load_rp, n, fmts, lops, sops, di);
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static int32_t vk_opt_CreateGraphicsPipelines(SeCpu *c, void *ctx) {
    PFN_vkCreateGraphicsPipelines fn = (PFN_vkCreateGraphicsPipelines)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    VkPipelineCache cache = (VkPipelineCache)(uintptr_t)SYSV_ARG1(c);
    uint32_t count = (uint32_t)SYSV_ARG2(c);
    const VkGraphicsPipelineCreateInfo *in = (const VkGraphicsPipelineCreateInfo *)(uintptr_t)SYSV_ARG3(c);
    const VkAllocationCallbacks *al = (const VkAllocationCallbacks *)(uintptr_t)SYSV_ARG4(c);
    VkPipeline *out = (VkPipeline *)(uintptr_t)SYSV_ARG5(c);
    if ((!g_vrs_cmd && !vk_no_zpre_enabled() && vk_prof_enabled() < 2) || !in || count == 0) {
        return sysv_ret(c, (uint64_t)(int64_t)fn(dev, cache, count, in, al, out));
    }
    VkGraphicsPipelineCreateInfo *mod = (VkGraphicsPipelineCreateInfo *)malloc(sizeof(*mod) * count);
    VkPipelineDynamicStateCreateInfo *dyn = (VkPipelineDynamicStateCreateInfo *)calloc(count, sizeof(*dyn));
    VkPipelineDepthStencilStateCreateInfo *ds_buf = (VkPipelineDepthStencilStateCreateInfo *)calloc(count, sizeof(*ds_buf));
    VkDynamicState **state_bufs = (VkDynamicState **)calloc(count, sizeof(*state_bufs));
    if (!mod || !dyn || !ds_buf || !state_bufs) {
        free(mod); free(dyn); free(ds_buf); free(state_bufs);
        return sysv_ret(c, (uint64_t)(int64_t)fn(dev, cache, count, in, al, out));
    }
    uint8_t *zpre_skip_flags = (uint8_t *)calloc(count, 1);
    int no_zpre = vk_no_zpre_enabled();
    for (uint32_t i = 0; i < count; i++) {
        mod[i] = in[i];
        if (g_vrs_cmd) {
            const VkPipelineDynamicStateCreateInfo *orig = in[i].pDynamicState;
            uint32_t n = orig ? orig->dynamicStateCount : 0;
            int has_fsr = 0;
            for (uint32_t j = 0; j < n; j++) {
                if (orig->pDynamicStates[j] == VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR) {
                    has_fsr = 1;
                    break;
                }
            }
            if (!has_fsr) {
                state_bufs[i] = (VkDynamicState *)malloc(sizeof(VkDynamicState) * (n + 1));
                if (state_bufs[i]) {
                    if (orig && n > 0) memcpy(state_bufs[i], orig->pDynamicStates, sizeof(VkDynamicState) * n);
                    state_bufs[i][n] = VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR;
                    dyn[i].sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
                    dyn[i].pNext = orig ? orig->pNext : NULL;
                    dyn[i].flags = orig ? orig->flags : 0;
                    dyn[i].dynamicStateCount = n + 1;
                    dyn[i].pDynamicStates = state_bufs[i];
                    mod[i].pDynamicState = &dyn[i];
                }
            }
        }
        if ((no_zpre || vk_prof_enabled() >= 2) && in[i].renderPass && in[i].pDepthStencilState) {
            ProfRPInfo rpi;
            if (prof_lookup_rp((uint64_t)(uintptr_t)in[i].renderPass, &rpi)) {
                const VkPipelineDepthStencilStateCreateInfo *ds = in[i].pDepthStencilState;
                VkCullModeFlags cull = in[i].pRasterizationState ? in[i].pRasterizationState->cullMode : VK_CULL_MODE_NONE;
                int has_discard = 0;
                for (uint32_t s = 0; s < in[i].stageCount; s++) {
                    if (in[i].pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT &&
                        zpre_set_has(g_discard_shaders, (uint64_t)(uintptr_t)in[i].pStages[s].module)) {
                        has_discard = 1;
                        break;
                    }
                }
                if (rpi.att_cnt == 1 && rpi.fmts[0] == VK_FORMAT_D24_UNORM_S8_UINT && ds->depthTestEnable) {
                    if (ds->depthWriteEnable &&
                        (ds->depthCompareOp == VK_COMPARE_OP_LESS ||
                         ds->depthCompareOp == VK_COMPARE_OP_LESS_OR_EQUAL ||
                         ds->depthCompareOp == VK_COMPARE_OP_GREATER ||
                         ds->depthCompareOp == VK_COMPARE_OP_GREATER_OR_EQUAL)) {
                        VkCompareOp op = (ds->depthCompareOp == VK_COMPARE_OP_LESS || ds->depthCompareOp == VK_COMPARE_OP_LESS_OR_EQUAL)
                            ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_GREATER_OR_EQUAL;
                        __atomic_store_n(&g_zpre_cmp_op, op, __ATOMIC_RELAXED);
                    }
                    if (has_discard) __atomic_fetch_add(&g_stat_zp_disc, 1, __ATOMIC_RELAXED);
                    else if (cull == VK_CULL_MODE_NONE) __atomic_fetch_add(&g_stat_zp_cull0, 1, __ATOMIC_RELAXED);
                    else __atomic_fetch_add(&g_stat_zp_skip, 1, __ATOMIC_RELAXED);
                    if (no_zpre && !ds->stencilTestEnable && cull != VK_CULL_MODE_NONE && (no_zpre >= 2 || !has_discard) && zpre_skip_flags) {
                        zpre_skip_flags[i] = 1;
                    }
                    uint32_t lc = __atomic_fetch_add(&g_zpre_log_cnt, 1, __ATOMIC_RELAXED);
                    if (lc < 5) {
                        LOGI("VKOPT ZPRE pipe: test=%u write=%u cmp=%d cull=%u disc=%d",
                             ds->depthTestEnable, ds->depthWriteEnable, (int)ds->depthCompareOp, (unsigned)cull, has_discard);
                    }
                } else if (rpi.att_cnt == 6 && rpi.depth_idx < rpi.att_cnt &&
                           rpi.fmts[rpi.depth_idx] == VK_FORMAT_D24_UNORM_S8_UINT) {
                    uint32_t lc = __atomic_fetch_add(&g_gbuf_log_cnt, 1, __ATOMIC_RELAXED);
                    if (lc < 8) {
                        LOGI("VKOPT GBUF pipe: test=%u write=%u cmp=%d cull=%u disc=%d",
                             ds->depthTestEnable, ds->depthWriteEnable, (int)ds->depthCompareOp, (unsigned)cull, has_discard);
                    }
                    if (ds->depthWriteEnable) {
                        __atomic_fetch_add(&g_stat_gb_w1, 1, __ATOMIC_RELAXED);
                    } else if (ds->depthTestEnable && ds->depthCompareOp == VK_COMPARE_OP_EQUAL) {
                        if (has_discard) __atomic_fetch_add(&g_stat_gb_eq_disc, 1, __ATOMIC_RELAXED);
                        else if (cull == VK_CULL_MODE_NONE) __atomic_fetch_add(&g_stat_gb_eq_cull0, 1, __ATOMIC_RELAXED);
                        else __atomic_fetch_add(&g_stat_gb_eq_nodisc, 1, __ATOMIC_RELAXED);
                    }
                    if (no_zpre && cull != VK_CULL_MODE_NONE &&
                        ds->depthTestEnable && !ds->depthWriteEnable &&
                        (ds->depthCompareOp == VK_COMPARE_OP_EQUAL ||
                         ds->depthCompareOp == VK_COMPARE_OP_GREATER_OR_EQUAL ||
                         ds->depthCompareOp == VK_COMPARE_OP_LESS_OR_EQUAL)) {
                        ds_buf[i] = *ds;
                        ds_buf[i].depthWriteEnable = VK_TRUE;
                        if (ds_buf[i].depthCompareOp == VK_COMPARE_OP_EQUAL) {
                            ds_buf[i].depthCompareOp = __atomic_load_n(&g_zpre_cmp_op, __ATOMIC_RELAXED);
                        }
                        mod[i].pDepthStencilState = &ds_buf[i];
                        uint32_t pc = __atomic_add_fetch(&g_gbuf_patched, 1, __ATOMIC_RELAXED);
                        if (pc <= 3 || (pc % 500) == 0) {
                            LOGI("VKOPT NO_ZPRE: patched opaque G-Buffer pipes=%u (cmp -> %d, write=1)",
                                 pc, (int)ds_buf[i].depthCompareOp);
                        }
                    }
                }
            }
        }
    }
    VkResult r = fn(dev, cache, count, mod, al, out);
    if (r == VK_SUCCESS && out && zpre_skip_flags) {
        for (uint32_t i = 0; i < count; i++) {
            if (zpre_skip_flags[i] && out[i]) {
                zpre_set_insert(g_zpre_skip_pipes, (uint64_t)(uintptr_t)out[i]);
            }
        }
    }
    free(zpre_skip_flags);
    for (uint32_t i = 0; i < count; i++) free(state_bufs[i]);
    free(state_bufs);
    free(ds_buf);
    free(dyn);
    free(mod);
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static void vk_fast_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline pipe) {
    if (bp == VK_PIPELINE_BIND_POINT_COMPUTE) {
        if (vk_prof_enabled() || vk_cp_opt_active() || vk_vt_amort_enabled() || vk_cvrs_mode() >= 3) {
            ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 0);
            if (cbi) {
                uint64_t ph = (uint64_t)(uintptr_t)pipe;
                cbi->cur_cpipe_h = ph;
                if (__builtin_expect(vk_prof_enabled() || vk_cp_opt_active(), 0)) {
                    cbi->cur_cpipe = prof_get_cpipe_id(ph);
                }
                if (__builtin_expect(vk_vt_amort_enabled(), 0)) {
                    cbi->is_vt_cpipe = (uint8_t)zpre_set_has(g_vt_amort_pipes, ph);
                }
                if (vk_cvrs_mode() >= 3) {
                    uint64_t prep = cvrs3_map_lookup(ph);
                    cbi->cur_cvrs3_prep = prep;
                    cbi->is_cvrs3_cpipe = (uint8_t)(prep != 0);
                }
            }
        }
    } else if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS && vk_no_zpre_enabled()) {
        ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 0);
        if (cbi) cbi->skip_gpipe = (uint8_t)zpre_set_has(g_zpre_skip_pipes, (uint64_t)(uintptr_t)pipe);
    }
    ((PFN_vkCmdBindPipeline)g_vkd_vkCmdBindPipeline)(cb, bp, pipe);
}

static int32_t vk_opt_CmdBindPipeline_tramp(SeCpu *c) {
    vk_fast_CmdBindPipeline((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
                            (VkPipelineBindPoint)SYSV_ARG1(c),
                            (VkPipeline)(uintptr_t)SYSV_ARG2(c));
    return sysv_ret_void(c);
}

static void vk_opt_apply_rp_policies(VkCommandBuffer cb, const VkRenderPassBeginInfo *bi,
                                     VkRenderPassBeginInfo *bi_mod, const VkRenderPassBeginInfo **bi_use,
                                     ProfCBInfo *cbi, int has_rp, const ProfRPInfo *rpi,
                                     VkExtent2D *out_vrs) {
    *bi_use = bi;
    out_vrs->width = 1;
    out_vrs->height = 1;
    if (cbi) { cbi->skip_draws = 0; cbi->in_zpre_rp = 0; }
    if (!bi || !has_rp) return;

    uint32_t w = bi->renderArea.extent.width;
    uint32_t h = bi->renderArea.extent.height;
    uint32_t att_cnt = rpi->att_cnt;
    uint32_t f0 = att_cnt > 0 ? rpi->fmts[0] : 0;
    uint32_t df = rpi->depth_idx < att_cnt ? rpi->fmts[rpi->depth_idx] : 0;
    uint64_t fidx = __atomic_load_n(&g_frame_idx, __ATOMIC_RELAXED);

    /* 1. Temporal Shadow Cascade Amortization (mode=1: distant sun cascades k>=2 ONLY, zero flicker!) */
    int sm = vk_shad_mode();
    if (sm > 0 && fidx >= 12 && att_cnt == 1) {
        if ((w == 1024 || w == 2048) && h == w && f0 == VK_FORMAT_D16_UNORM) {
            if (rpi->load_ops[0] == VK_ATTACHMENT_LOAD_OP_CLEAR && rpi->load_rp != 0) {
                uint32_t k = __atomic_fetch_add(&g_frame_shad_cs_idx, 1, __ATOMIC_RELAXED);
                int skip = 0;
                if (sm == 1) {
                    /* Safe default: NEVER skip near (k=0) or mid (k=1) cascades around characters/faces;
                     * only stagger distant sun cascades (k>=2) every 2nd frame. */
                    if (k >= 2 && ((fidx + k) & 1ULL) != 0) skip = 1;
                } else if (sm == 2) {
                    if (k == 1 && (fidx % 3ULL) != 0) skip = 1;
                    else if (k == 2 && (fidx % 3ULL) != 1) skip = 1;
                    else if (k >= 3 && (fidx % 3ULL) != 2) skip = 1;
                } else {
                    if (k == 0 && (fidx & 1ULL) != 0) skip = 1;
                    else if (k == 1 && (fidx & 3ULL) != 1) skip = 1;
                    else if (k == 2 && (fidx & 3ULL) != 3) skip = 1;
                    else if (k >= 3 && (fidx & 7ULL) != 5) skip = 1;
                }
                if (skip) {
                    *bi_mod = *bi;
                    bi_mod->renderPass = (VkRenderPass)(uintptr_t)rpi->load_rp;
                    *bi_use = bi_mod;
                    if (cbi) cbi->skip_draws = 1;
                    return;
                }
            } else if (sm >= 2 && rpi->load_ops[0] == VK_ATTACHMENT_LOAD_OP_LOAD) {
                uint32_t k = __atomic_fetch_add(&g_frame_shad_ls_idx, 1, __ATOMIC_RELAXED);
                uint64_t mod = (sm >= 3) ? 4ULL : 3ULL;
                int skip = (((fidx + k) % mod) != 0);
                if (skip) {
                    if (cbi) cbi->skip_draws = 1;
                    return;
                }
            }
        } else if (sm >= 2 && w <= 512 && h == w && f0 == VK_FORMAT_D32_SFLOAT &&
                   rpi->load_ops[0] == VK_ATTACHMENT_LOAD_OP_CLEAR && rpi->load_rp != 0) {
            /* Point-light shadow maps (opt-in sm>=2 only; sm=1 updates every frame for zero flicker!) */
            uint32_t k = __atomic_fetch_add(&g_frame_shad_pt_idx, 1, __ATOMIC_RELAXED);
            uint64_t mod = (sm >= 3) ? 4ULL : 3ULL;
            int skip = (((fidx + k) % mod) != 0);
            if (skip) {
                *bi_mod = *bi;
                bi_mod->renderPass = (VkRenderPass)(uintptr_t)rpi->load_rp;
                *bi_use = bi_mod;
                if (cbi) cbi->skip_draws = 1;
                return;
            }
        }
    }

    /* 2. Skip redundant 1080p motion-vector draws when FSR & TAA are disabled */
    if (vk_skip_vel_enabled() && fidx >= 12 && w >= 1280 && h >= 720 &&
        att_cnt == 2 && f0 == VK_FORMAT_R16G16_SFLOAT && df == VK_FORMAT_D24_UNORM_S8_UINT &&
        rpi->load_ops[0] == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
        if (cbi) cbi->skip_draws = 1;
        return;
    }

    /* 2b. Skip opaque Depth Prepass draws on Adreno LRZ (opt-in BG3_NO_ZPRE>=1 only) */
    if (vk_no_zpre_enabled() && fidx >= 12 && w >= 1280 && h >= 720 &&
        att_cnt == 1 && f0 == VK_FORMAT_D24_UNORM_S8_UINT &&
        rpi->load_ops[0] == VK_ATTACHMENT_LOAD_OP_LOAD) {
        if (cbi) cbi->in_zpre_rp = 1;
        return;
    }

    /* 3. Selective Hardware VRS:
     * mode=1 (DEFAULT): NEVER apply VRS to G-Buffer/Decals (att_cnt>=4) so dithered hair,
     * eyelashes, and character faces stay strictly 1x1 native resolution! Only accelerate smooth
     * full-screen passes (Sky 4x4, Shadow/AO Mask 4x4, Velocity 2x2, HDR Transparents/Bloom 2x2).
     * mode>=2: opt-in legacy aggressive G-Buffer VRS. */
    int vrs = vk_vrs_mode();
    if (vrs > 0 && g_vrs_cmd && w >= 1280 && h >= 720) {
        uint32_t vw = (vrs >= 4) ? 4 : 2;
        uint32_t vh = (vrs >= 2) ? 2 : 1;
        uint32_t fx_w = (vrs == 3) ? 4 : 2;
        uint32_t fx_h = (vrs == 3) ? 4 : 2;
        if (vrs >= 2 && att_cnt >= 4 && df == VK_FORMAT_D24_UNORM_S8_UINT) {
            out_vrs->width = (att_cnt == 5) ? fx_w : vw;
            out_vrs->height = (att_cnt == 5) ? fx_h : vh;
        } else if (att_cnt == 2 && f0 == VK_FORMAT_A2B10G10R10_UNORM_PACK32 && df == VK_FORMAT_D24_UNORM_S8_UINT) {
            /* Smooth sky/atmosphere pass: safe at 4x4 with zero visible blockiness */
            out_vrs->width = 4; out_vrs->height = 4;
        } else if (att_cnt == 2 && f0 == VK_FORMAT_R16G16_SFLOAT && df == VK_FORMAT_D24_UNORM_S8_UINT) {
            /* Velocity pass */
            out_vrs->width = 2; out_vrs->height = 2;
        } else if (f0 == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            /* Transparents / particles / HDR post passes (2x2 keeps fire/speculars crisp, never touches hair/faces) */
            out_vrs->width = fx_w; out_vrs->height = fx_h;
        } else if (att_cnt == 1 && f0 == VK_FORMAT_R8_UNORM) {
            /* Smooth screen-space shadow/AO mask: safe at 4x4 */
            out_vrs->width = 4; out_vrs->height = 4;
        }
    }
}

static int32_t vk_prof_CreateFramebuffer(SeCpu *c, void *ctx) {
    PFN_vkCreateFramebuffer fn = (PFN_vkCreateFramebuffer)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    const VkFramebufferCreateInfo *ci = (const VkFramebufferCreateInfo *)(uintptr_t)SYSV_ARG1(c);
    const VkAllocationCallbacks *al = (const VkAllocationCallbacks *)(uintptr_t)SYSV_ARG2(c);
    VkFramebuffer *out = (VkFramebuffer *)(uintptr_t)SYSV_ARG3(c);
    VkResult r = fn(dev, ci, al, out);
    if (r == VK_SUCCESS && ci && out && *out) {
        prof_store_fb((uint64_t)(uintptr_t)*out, (uint64_t)(uintptr_t)ci->renderPass, ci->width, ci->height);
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static void vk_fast_CmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo *bi, VkSubpassContents sc) {
    ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 1);
    ProfRPInfo rpi;
    memset(&rpi, 0, sizeof(rpi));
    int has_rp = bi ? prof_lookup_rp((uint64_t)(uintptr_t)bi->renderPass, &rpi) : 0;

    VkRenderPassBeginInfo bi_mod;
    const VkRenderPassBeginInfo *bi_use = bi;
    VkExtent2D vrs_size = {1, 1};
    vk_opt_apply_rp_policies(cb, bi, &bi_mod, &bi_use, cbi, has_rp, &rpi, &vrs_size);

    if (__builtin_expect(__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1, 0)) {
        __atomic_fetch_add(&g_pf_rp, 1, __ATOMIC_RELAXED);
        if (cbi && cbi->level == 0 && g_prof_cmd_ts && g_prof_pool && bi) {
            char ls[20] = "";
            for (uint32_t i = 0; i < rpi.att_cnt && i < 8; i++) {
                ls[i * 2] = rpi.load_ops[i] == 0 ? 'L' : (rpi.load_ops[i] == 1 ? 'C' : 'D');
                ls[i * 2 + 1] = rpi.store_ops[i] == 0 ? 'S' : 'X';
                ls[i * 2 + 2] = '\0';
            }
            char desc[64];
            snprintf(desc, sizeof(desc), "RP %ux%u a=%u f0=%u df=%u %s%s",
                     bi->renderArea.extent.width, bi->renderArea.extent.height,
                     has_rp ? rpi.att_cnt : 0,
                     (has_rp && rpi.att_cnt > 0) ? rpi.fmts[0] : 0,
                     (has_rp && rpi.depth_idx < rpi.att_cnt) ? rpi.fmts[rpi.depth_idx] : 0,
                     ls, cbi->skip_draws ? " SKIP" : "");
            uint32_t slot = 0;
            int rec = prof_alloc_rec(1, desc, &slot);
            if (rec >= 0) {
                g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_prof_pool, slot);
                cbi->open_rec = rec;
                cbi->cur_draws = 0;
            }
        }
    }
    ((PFN_vkCmdBeginRenderPass)g_vkd_vkCmdBeginRenderPass)(cb, bi_use, sc);
    if (g_vrs_cmd && sc == VK_SUBPASS_CONTENTS_INLINE) {
        VkFragmentShadingRateCombinerOpKHR ops[2] = {
            VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
            VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR
        };
        g_vrs_cmd(cb, &vrs_size, ops);
    }
}

static int32_t vk_prof_CmdBeginRenderPass_tramp(SeCpu *c) {
    vk_fast_CmdBeginRenderPass((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
                               (const VkRenderPassBeginInfo *)(uintptr_t)SYSV_ARG1(c),
                               (VkSubpassContents)SYSV_ARG2(c));
    return sysv_ret_void(c);
}

static void vk_fast_CmdEndRenderPass(VkCommandBuffer cb) {
    ((PFN_vkCmdEndRenderPass)g_vkd_vkCmdEndRenderPass)(cb);
    ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 0);
    if (cbi) {
        cbi->skip_draws = 0;
        cbi->in_zpre_rp = 0;
        if (__builtin_expect(cbi->open_rec >= 0 && g_prof_cmd_ts && g_prof_pool, 0)) {
            int rec = cbi->open_rec;
            cbi->open_rec = -1;
            g_prof_recs[rec].draws = cbi->cur_draws;
            g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_prof_pool, g_prof_recs[rec].slot + 1);
        }
    }
}

static int32_t vk_prof_CmdEndRenderPass_tramp(SeCpu *c) {
    vk_fast_CmdEndRenderPass((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c));
    return sysv_ret_void(c);
}

static void vk_fast_CmdBeginRenderPass2_impl(PFN_vkCmdBeginRenderPass2 fn, VkCommandBuffer cb,
                                             const VkRenderPassBeginInfo *bi, const VkSubpassBeginInfo *sbi) {
    ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 1);
    ProfRPInfo rpi;
    memset(&rpi, 0, sizeof(rpi));
    int has_rp = bi ? prof_lookup_rp((uint64_t)(uintptr_t)bi->renderPass, &rpi) : 0;

    VkRenderPassBeginInfo bi_mod;
    const VkRenderPassBeginInfo *bi_use = bi;
    VkExtent2D vrs_size = {1, 1};
    vk_opt_apply_rp_policies(cb, bi, &bi_mod, &bi_use, cbi, has_rp, &rpi, &vrs_size);

    if (__builtin_expect(__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1, 0)) {
        __atomic_fetch_add(&g_pf_rp, 1, __ATOMIC_RELAXED);
        if (cbi && cbi->level == 0 && g_prof_cmd_ts && g_prof_pool && bi) {
            char ls[20] = "";
            for (uint32_t i = 0; i < rpi.att_cnt && i < 8; i++) {
                ls[i * 2] = rpi.load_ops[i] == 0 ? 'L' : (rpi.load_ops[i] == 1 ? 'C' : 'D');
                ls[i * 2 + 1] = rpi.store_ops[i] == 0 ? 'S' : 'X';
                ls[i * 2 + 2] = '\0';
            }
            char desc[64];
            snprintf(desc, sizeof(desc), "RP2 %ux%u a=%u f0=%u df=%u %s%s",
                     bi->renderArea.extent.width, bi->renderArea.extent.height,
                     has_rp ? rpi.att_cnt : 0,
                     (has_rp && rpi.att_cnt > 0) ? rpi.fmts[0] : 0,
                     (has_rp && rpi.depth_idx < rpi.att_cnt) ? rpi.fmts[rpi.depth_idx] : 0,
                     ls, cbi->skip_draws ? " SKIP" : "");
            uint32_t slot = 0;
            int rec = prof_alloc_rec(1, desc, &slot);
            if (rec >= 0) {
                g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_prof_pool, slot);
                cbi->open_rec = rec;
                cbi->cur_draws = 0;
            }
        }
    }
    fn(cb, bi_use, sbi);
    if (g_vrs_cmd && sbi && sbi->contents == VK_SUBPASS_CONTENTS_INLINE) {
        VkFragmentShadingRateCombinerOpKHR ops[2] = {
            VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
            VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR
        };
        g_vrs_cmd(cb, &vrs_size, ops);
    }
}

static void vk_fast_CmdBeginRenderPass2(VkCommandBuffer cb, const VkRenderPassBeginInfo *bi, const VkSubpassBeginInfo *sbi) {
    vk_fast_CmdBeginRenderPass2_impl(g_vkd_vkCmdBeginRenderPass2, cb, bi, sbi);
}
static int32_t vk_prof_CmdBeginRenderPass2_tramp(SeCpu *c) {
    vk_fast_CmdBeginRenderPass2((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
                                (const VkRenderPassBeginInfo *)(uintptr_t)SYSV_ARG1(c),
                                (const VkSubpassBeginInfo *)(uintptr_t)SYSV_ARG2(c));
    return sysv_ret_void(c);
}
static void vk_fast_CmdBeginRenderPass2KHR(VkCommandBuffer cb, const VkRenderPassBeginInfo *bi, const VkSubpassBeginInfo *sbi) {
    vk_fast_CmdBeginRenderPass2_impl(g_vkd_vkCmdBeginRenderPass2KHR, cb, bi, sbi);
}
static int32_t vk_prof_CmdBeginRenderPass2KHR_tramp(SeCpu *c) {
    vk_fast_CmdBeginRenderPass2KHR((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
                                   (const VkRenderPassBeginInfo *)(uintptr_t)SYSV_ARG1(c),
                                   (const VkSubpassBeginInfo *)(uintptr_t)SYSV_ARG2(c));
    return sysv_ret_void(c);
}

static void vk_fast_CmdEndRenderPass2_impl(PFN_vkCmdEndRenderPass2 fn, VkCommandBuffer cb, const VkSubpassEndInfo *sei) {
    fn(cb, sei);
    ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 0);
    if (cbi) {
        cbi->skip_draws = 0;
        cbi->in_zpre_rp = 0;
        if (__builtin_expect(cbi->open_rec >= 0 && g_prof_cmd_ts && g_prof_pool, 0)) {
            int rec = cbi->open_rec;
            cbi->open_rec = -1;
            g_prof_recs[rec].draws = cbi->cur_draws;
            g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_prof_pool, g_prof_recs[rec].slot + 1);
        }
    }
}

static void vk_fast_CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo *sei) {
    vk_fast_CmdEndRenderPass2_impl(g_vkd_vkCmdEndRenderPass2, cb, sei);
}
static int32_t vk_prof_CmdEndRenderPass2_tramp(SeCpu *c) {
    vk_fast_CmdEndRenderPass2((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
                              (const VkSubpassEndInfo *)(uintptr_t)SYSV_ARG1(c));
    return sysv_ret_void(c);
}
static void vk_fast_CmdEndRenderPass2KHR(VkCommandBuffer cb, const VkSubpassEndInfo *sei) {
    vk_fast_CmdEndRenderPass2_impl(g_vkd_vkCmdEndRenderPass2KHR, cb, sei);
}
static int32_t vk_prof_CmdEndRenderPass2KHR_tramp(SeCpu *c) {
    vk_fast_CmdEndRenderPass2KHR((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
                                 (const VkSubpassEndInfo *)(uintptr_t)SYSV_ARG1(c));
    return sysv_ret_void(c);
}

static int32_t vk_prof_CmdBeginRendering(SeCpu *c, void *ctx) {
    PFN_vkCmdBeginRendering fn = (PFN_vkCmdBeginRendering)ctx;
    VkCommandBuffer cb = (VkCommandBuffer)(uintptr_t)SYSV_ARG0(c);
    const VkRenderingInfo *ri = (const VkRenderingInfo *)(uintptr_t)SYSV_ARG1(c);
    if (__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1) {
        __atomic_fetch_add(&g_pf_drp, 1, __ATOMIC_RELAXED);
        ProfCBInfo *cbi = prof_find_cb((uint64_t)(uintptr_t)cb, 0);
        if (cbi && cbi->level == 0 && g_prof_cmd_ts && g_prof_pool && ri) {
            char desc[64];
            snprintf(desc, sizeof(desc), "DRP %ux%u c=%u d=%d s=%d",
                     ri->renderArea.extent.width, ri->renderArea.extent.height,
                     ri->colorAttachmentCount, ri->pDepthAttachment != NULL, ri->pStencilAttachment != NULL);
            uint32_t slot = 0;
            int rec = prof_alloc_rec(2, desc, &slot);
            if (rec >= 0) {
                g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_prof_pool, slot);
                cbi->open_rec = rec;
                cbi->cur_draws = 0;
            }
        }
    }
    fn(cb, ri);
    return sysv_ret_void(c);
}

static int32_t vk_prof_CmdEndRendering(SeCpu *c, void *ctx) {
    PFN_vkCmdEndRendering fn = (PFN_vkCmdEndRendering)ctx;
    VkCommandBuffer cb = (VkCommandBuffer)(uintptr_t)SYSV_ARG0(c);
    fn(cb);
    ProfCBInfo *cbi = prof_find_cb((uint64_t)(uintptr_t)cb, 0);
    if (cbi && cbi->open_rec >= 0 && g_prof_cmd_ts && g_prof_pool) {
        int rec = cbi->open_rec;
        cbi->open_rec = -1;
        g_prof_recs[rec].draws = cbi->cur_draws;
        g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_prof_pool, g_prof_recs[rec].slot + 1);
    }
    return sysv_ret_void(c);
}

static void vk_fast_CmdDispatch(VkCommandBuffer cb, uint32_t gx, uint32_t gy, uint32_t gz) {
    ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 0);
    uint64_t fidx = __atomic_load_n(&g_frame_idx, __ATOMIC_RELAXED);
    if (fidx >= 12) {
        if (__builtin_expect(vk_half_fog_enabled(), 0) && ((gx == 20 && gy == 12 && gz == 32) || (gx == 7 && gy == 4 && gz == 12))) {
            if ((fidx & 1ULL) != 0) return;
        }
        int vt_m = vk_vt_amort_enabled();
        if (__builtin_expect(vt_m > 0 && cbi && cbi->is_vt_cpipe && gx >= 80 && gy >= 45 && gz == 1, 0)) {
            uint64_t vt_per = (vt_m >= 2) ? (uint64_t)vt_m : 3ULL;
            if ((fidx % vt_per) != 0) return;
        }
        if (__builtin_expect(cbi && cbi->cur_cpipe && vk_cp_opt_active(), 0)) {
            if (vk_cp_in_list(cbi->cur_cpipe, g_skip_cp, g_skip_cp_cnt)) return;
            if ((fidx & 1ULL) != 0 && vk_cp_in_list(cbi->cur_cpipe, g_half_cp, g_half_cp_cnt)) return;
        }
    }
    int rec = -1;
    if (__builtin_expect(__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1, 0)) {
        __atomic_fetch_add(&g_pf_disp, 1, __ATOMIC_RELAXED);
        if (cbi && cbi->level == 0 && cbi->open_rec < 0 && g_prof_cmd_ts && g_prof_pool) {
            char desc[64];
            if ((gx >= 30 && gy >= 17) || gz >= 8) {
                snprintf(desc, sizeof(desc), "DISP %ux%ux%u p=%u", gx, gy, gz, cbi->cur_cpipe);
            } else {
                snprintf(desc, sizeof(desc), "DISP %ux%ux%u", gx, gy, gz);
            }
            uint32_t slot = 0;
            rec = prof_alloc_rec(3, desc, &slot);
            if (rec >= 0) g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_prof_pool, slot);
        }
    }
    PFN_vkCmdDispatch fn = (PFN_vkCmdDispatch)g_vkd_vkCmdDispatch;
    if (__builtin_expect(cbi && cbi->is_cvrs3_cpipe && g_cvrs_buf && g_cvrs_cmd_upd && g_cvrs_cmd_barrier, 0)) {
        uint32_t meta_vals[4] = { (gx + 3u) >> 2u, gy, gz, gx };
        VkMemoryBarrier mb1 = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT };
        g_cvrs_cmd_barrier(cb,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb1, 0, NULL, 0, NULL);
        g_cvrs_cmd_upd(cb, g_cvrs_buf, 16, 16, meta_vals);
        VkMemoryBarrier mb2 = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
        g_cvrs_cmd_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 1, &mb2, 0, NULL, 0, NULL);
        fn(cb, (gx + 3u) >> 2u, gy, gz);
    } else {
        fn(cb, gx, gy, gz);
    }
    if (__builtin_expect(rec >= 0 && g_prof_cmd_ts && g_prof_pool, 0)) {
        g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_prof_pool, g_prof_recs[rec].slot + 1);
    }
}

static int32_t vk_prof_CmdDispatch_tramp(SeCpu *c) {
    vk_fast_CmdDispatch((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
                        (uint32_t)SYSV_ARG1(c), (uint32_t)SYSV_ARG2(c), (uint32_t)SYSV_ARG3(c));
    return sysv_ret_void(c);
}

static void vk_fast_CmdDispatchIndirect(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off) {
    ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 0);
    uint64_t fidx = __atomic_load_n(&g_frame_idx, __ATOMIC_RELAXED);
    if (__builtin_expect(fidx >= 12 && cbi && cbi->cur_cpipe && vk_cp_opt_active(), 0)) {
        if (vk_cp_in_list(cbi->cur_cpipe, g_skip_cp, g_skip_cp_cnt)) return;
        if ((fidx & 1ULL) != 0 && vk_cp_in_list(cbi->cur_cpipe, g_half_cp, g_half_cp_cnt)) return;
    }
    int rec = -1;
    if (__builtin_expect(__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1, 0)) {
        __atomic_fetch_add(&g_pf_dispi, 1, __ATOMIC_RELAXED);
        if (cbi && cbi->level == 0 && cbi->open_rec < 0 && g_prof_cmd_ts && g_prof_pool) {
            char desc[64];
            snprintf(desc, sizeof(desc), "DISPI p=%u", cbi->cur_cpipe);
            uint32_t slot = 0;
            rec = prof_alloc_rec(4, desc, &slot);
            if (rec >= 0) g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_prof_pool, slot);
        }
    }
    PFN_vkCmdDispatchIndirect fn = (PFN_vkCmdDispatchIndirect)g_vkd_vkCmdDispatchIndirect;
    if (cbi && cbi->is_cvrs3_cpipe && cbi->cur_cpipe_h && cbi->cur_cvrs3_prep && g_cvrs_buf &&
        g_cvrs_cmd_copy && g_cvrs_cmd_barrier && g_cvrs_cmd_bind && g_cvrs_cmd_disp) {
        VkMemoryBarrier mb1 = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT };
        g_cvrs_cmd_barrier(cb,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb1, 0, NULL, 0, NULL);
        VkBufferCopy cp = { off, 0, 12 };
        g_cvrs_cmd_copy(cb, buf, g_cvrs_buf, 1, &cp);
        VkMemoryBarrier mb2 = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
        g_cvrs_cmd_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 1, &mb2, 0, NULL, 0, NULL);
        /* Layout-matched prep_pipe preserves all bound descriptor sets & push constants per Vulkan spec! */
        g_cvrs_cmd_bind(cb, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)(uintptr_t)cbi->cur_cvrs3_prep);
        g_cvrs_cmd_disp(cb, 1, 1, 1);
        VkMemoryBarrier mb3 = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT };
        g_cvrs_cmd_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 1, &mb3, 0, NULL, 0, NULL);
        g_cvrs_cmd_bind(cb, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)(uintptr_t)cbi->cur_cpipe_h);
        fn(cb, g_cvrs_buf, 16);
    } else {
        fn(cb, buf, off);
    }
    if (__builtin_expect(rec >= 0 && g_prof_cmd_ts && g_prof_pool, 0)) {
        g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_prof_pool, g_prof_recs[rec].slot + 1);
    }
}

static int32_t vk_prof_CmdDispatchIndirect_tramp(SeCpu *c) {
    vk_fast_CmdDispatchIndirect((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c),
                                (VkBuffer)(uintptr_t)SYSV_ARG1(c),
                                (VkDeviceSize)SYSV_ARG2(c));
    return sysv_ret_void(c);
}

static void vk_fast_CmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) {
    ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 0);
    if (__builtin_expect(cbi && (cbi->skip_draws || (cbi->in_zpre_rp && cbi->skip_gpipe)), 0)) return;
    if (__builtin_expect(__atomic_load_n(&g_prof_state, __ATOMIC_RELAXED) == 1, 0)) {
        __atomic_fetch_add(&g_pf_draw, 1, __ATOMIC_RELAXED);
        if (cbi) cbi->cur_draws++;
    }
    ((PFN_vkCmdDraw)g_vkd_vkCmdDraw)(cb, vc, ic, fv, fi);
}

static int32_t vk_prof_CmdDraw_tramp(SeCpu *c) {
    vk_fast_CmdDraw((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c), (uint32_t)SYSV_ARG1(c),
                    (uint32_t)SYSV_ARG2(c), (uint32_t)SYSV_ARG3(c), (uint32_t)SYSV_ARG4(c));
    return sysv_ret_void(c);
}

static void vk_fast_CmdDrawIndexed(VkCommandBuffer cb, uint32_t ic, uint32_t insc,
                                   uint32_t fi, int32_t vo, uint32_t finst) {
    ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 0);
    if (__builtin_expect(cbi != NULL, 1)) {
        if (__builtin_expect(cbi->skip_draws, 0)) return;
        if (__builtin_expect(cbi->in_zpre_rp, 0)) {
            if (cbi->skip_gpipe) {
                if (__builtin_expect(__atomic_load_n(&g_prof_state, __ATOMIC_RELAXED) == 1, 0)) {
                    __atomic_fetch_add(&g_pf_zpre_skip, 1, __ATOMIC_RELAXED);
                }
                return;
            } else if (__builtin_expect(__atomic_load_n(&g_prof_state, __ATOMIC_RELAXED) == 1, 0)) {
                __atomic_fetch_add(&g_pf_zpre_kept, 1, __ATOMIC_RELAXED);
            }
        }
    }
    if (__builtin_expect(__atomic_load_n(&g_prof_state, __ATOMIC_RELAXED) == 1, 0)) {
        __atomic_fetch_add(&g_pf_drawidx, 1, __ATOMIC_RELAXED);
        if (cbi) cbi->cur_draws++;
    }
    ((PFN_vkCmdDrawIndexed)g_vkd_vkCmdDrawIndexed)(cb, ic, insc, fi, vo, finst);
}

static int32_t vk_prof_CmdDrawIndexed_tramp(SeCpu *c) {
    vk_fast_CmdDrawIndexed((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c), (uint32_t)SYSV_ARG1(c),
                           (uint32_t)SYSV_ARG2(c), (uint32_t)SYSV_ARG3(c),
                           (int32_t)SYSV_ARG4(c), (uint32_t)SYSV_ARG5(c));
    return sysv_ret_void(c);
}

static void vk_fast_CmdDrawIndirect(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, uint32_t dc, uint32_t st) {
    ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 0);
    if (__builtin_expect(cbi && (cbi->skip_draws || (cbi->in_zpre_rp && cbi->skip_gpipe)), 0)) return;
    ((PFN_vkCmdDrawIndirect)g_vkd_vkCmdDrawIndirect)(cb, buf, off, dc, st);
}

static int32_t vk_prof_CmdDrawIndirect_tramp(SeCpu *c) {
    vk_fast_CmdDrawIndirect((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c), (VkBuffer)(uintptr_t)SYSV_ARG1(c),
                            (VkDeviceSize)SYSV_ARG2(c), (uint32_t)SYSV_ARG3(c), (uint32_t)SYSV_ARG4(c));
    return sysv_ret_void(c);
}

static void vk_fast_CmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, uint32_t dc, uint32_t st) {
    ProfCBInfo *cbi = prof_find_cb_fast((uint64_t)(uintptr_t)cb, 0);
    if (__builtin_expect(cbi && (cbi->skip_draws || (cbi->in_zpre_rp && cbi->skip_gpipe)), 0)) return;
    if (__builtin_expect(__atomic_load_n(&g_prof_state, __ATOMIC_RELAXED) == 1, 0)) {
        __atomic_fetch_add(&g_pf_drawind, 1, __ATOMIC_RELAXED);
        if (cbi) cbi->cur_draws++;
    }
    ((PFN_vkCmdDrawIndexedIndirect)g_vkd_vkCmdDrawIndexedIndirect)(cb, buf, off, dc, st);
}

static int32_t vk_prof_CmdDrawIndexedIndirect_tramp(SeCpu *c) {
    vk_fast_CmdDrawIndexedIndirect((VkCommandBuffer)(uintptr_t)SYSV_ARG0(c), (VkBuffer)(uintptr_t)SYSV_ARG1(c),
                                   (VkDeviceSize)SYSV_ARG2(c), (uint32_t)SYSV_ARG3(c), (uint32_t)SYSV_ARG4(c));
    return sysv_ret_void(c);
}

static int32_t vk_prof_CmdPipelineBarrier(SeCpu *c, void *ctx) {
    if (__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1) {
        __atomic_fetch_add(&g_pf_bar, 1, __ATOMIC_RELAXED);
    }
    return sysv_ret(c, ((VkFn10)ctx)(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c), SYSV_ARG4(c),
                                     SYSV_ARG5(c), sysv_stack_arg(c, 0), sysv_stack_arg(c, 1),
                                     sysv_stack_arg(c, 2), sysv_stack_arg(c, 3)));
}

static int32_t vk_custom_EnumerateDeviceExtensionProperties(SeCpu *c, void *ctx) {
    PFN_vkEnumerateDeviceExtensionProperties fn = (PFN_vkEnumerateDeviceExtensionProperties)ctx;
    VkPhysicalDevice pd = (VkPhysicalDevice)(uintptr_t)SYSV_ARG0(c);
    const char *layer = (const char *)(uintptr_t)SYSV_ARG1(c);
    uint32_t *count = (uint32_t *)(uintptr_t)SYSV_ARG2(c);
    VkExtensionProperties *props = (VkExtensionProperties *)(uintptr_t)SYSV_ARG3(c);
    VkResult r = fn(pd, layer, count, props);
#ifdef __ANDROID__
    if ((r == VK_SUCCESS || r == VK_INCOMPLETE) && count && props) {
        uint32_t out = 0;
        for (uint32_t i = 0; i < *count; i++) {
            if (!is_blocked_dev_ext(props[i].extensionName)) {
                if (out != i) props[out] = props[i];
                out++;
            }
        }
        *count = out;
    }
#endif
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static int32_t vk_custom_CreateBuffer(SeCpu *c, void *ctx) {
    PFN_vkCreateBuffer fn = (PFN_vkCreateBuffer)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    const VkBufferCreateInfo *in = (const VkBufferCreateInfo *)(uintptr_t)SYSV_ARG1(c);
    const VkAllocationCallbacks *al = (const VkAllocationCallbacks *)(uintptr_t)SYSV_ARG2(c);
    VkBuffer *out = (VkBuffer *)(uintptr_t)SYSV_ARG3(c);
    if (in && (in->usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) &&
        !(in->usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
        VkBufferCreateInfo bci = *in;
        bci.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        return sysv_ret(c, (uint64_t)(int64_t)fn(dev, &bci, al, out));
    }
    return sysv_ret(c, (uint64_t)(int64_t)fn(dev, in, al, out));
}

static void vk_init_cvrs3_device(VkPhysicalDevice pd, VkDevice dev) {
    PFN_vkCreateBuffer cb_fn = (PFN_vkCreateBuffer)g_vk_gdpa(dev, "vkCreateBuffer");
    PFN_vkGetBufferMemoryRequirements gmr_fn = (PFN_vkGetBufferMemoryRequirements)g_vk_gdpa(dev, "vkGetBufferMemoryRequirements");
    PFN_vkAllocateMemory am_fn = (PFN_vkAllocateMemory)g_vk_gdpa(dev, "vkAllocateMemory");
    PFN_vkBindBufferMemory bbm_fn = (PFN_vkBindBufferMemory)g_vk_gdpa(dev, "vkBindBufferMemory");
    PFN_vkGetBufferDeviceAddress bda_fn = (PFN_vkGetBufferDeviceAddress)g_vk_gdpa(dev, "vkGetBufferDeviceAddress");
    if (!bda_fn) bda_fn = (PFN_vkGetBufferDeviceAddress)g_vk_gdpa(dev, "vkGetBufferDeviceAddressKHR");
    PFN_vkGetPhysicalDeviceMemoryProperties gmp_fn =
        (PFN_vkGetPhysicalDeviceMemoryProperties)g_vk_gipa(g_vk_instance, "vkGetPhysicalDeviceMemoryProperties");
    PFN_vkCreatePipelineLayout cpl_fn = (PFN_vkCreatePipelineLayout)g_vk_gdpa(dev, "vkCreatePipelineLayout");
    PFN_vkCreateShaderModule csm_fn = (PFN_vkCreateShaderModule)g_vk_gdpa(dev, "vkCreateShaderModule");
    PFN_vkCreateComputePipelines ccp_fn = (PFN_vkCreateComputePipelines)g_vk_gdpa(dev, "vkCreateComputePipelines");
    PFN_vkDestroyShaderModule dsm_fn = (PFN_vkDestroyShaderModule)g_vk_gdpa(dev, "vkDestroyShaderModule");
    g_cvrs_cmd_copy = (PFN_vkCmdCopyBuffer)g_vk_gdpa(dev, "vkCmdCopyBuffer");
    g_cvrs_cmd_barrier = (PFN_vkCmdPipelineBarrier)g_vk_gdpa(dev, "vkCmdPipelineBarrier");
    g_cvrs_cmd_bind = (PFN_vkCmdBindPipeline)g_vk_gdpa(dev, "vkCmdBindPipeline");
    g_cvrs_cmd_disp = (PFN_vkCmdDispatch)g_vk_gdpa(dev, "vkCmdDispatch");
    g_cvrs_cmd_upd = (PFN_vkCmdUpdateBuffer)g_vk_gdpa(dev, "vkCmdUpdateBuffer");

    if (!cb_fn || !gmr_fn || !am_fn || !bbm_fn || !bda_fn || !gmp_fn || !cpl_fn || !csm_fn || !ccp_fn ||
        !g_cvrs_cmd_copy || !g_cvrs_cmd_barrier || !g_cvrs_cmd_bind || !g_cvrs_cmd_disp) {
        LOGW("VKOPT CVRS3: missing Vulkan entrypoints; falling back to CVRS mode=2");
        return;
    }

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 256;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (cb_fn(dev, &bci, NULL, &g_cvrs_buf) != VK_SUCCESS) {
        LOGW("VKOPT CVRS3: vkCreateBuffer failed");
        return;
    }

    VkMemoryRequirements mr;
    memset(&mr, 0, sizeof(mr));
    gmr_fn(dev, g_cvrs_buf, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    memset(&mp, 0, sizeof(mp));
    gmp_fn(pd, &mp);
    uint32_t mt = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            mt = i; break;
        }
    }
    if (mt == UINT32_MAX) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if (mr.memoryTypeBits & (1u << i)) { mt = i; break; }
        }
    }
    if (mt == UINT32_MAX) {
        LOGW("VKOPT CVRS3: no suitable memory type");
        return;
    }

    VkMemoryAllocateFlagsInfo afi;
    memset(&afi, 0, sizeof(afi));
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &afi;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mt;
    if (am_fn(dev, &mai, NULL, &g_cvrs_mem) != VK_SUCCESS || bbm_fn(dev, g_cvrs_buf, g_cvrs_mem, 0) != VK_SUCCESS) {
        LOGW("VKOPT CVRS3: alloc/bind failed");
        return;
    }

    VkBufferDeviceAddressInfo bda_i;
    memset(&bda_i, 0, sizeof(bda_i));
    bda_i.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bda_i.buffer = g_cvrs_buf;
    g_cvrs_bda = bda_fn(dev, &bda_i);
    if (!g_cvrs_bda) {
        LOGW("VKOPT CVRS3: vkGetBufferDeviceAddress returned 0");
        return;
    }

    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    if (cpl_fn(dev, &plci, NULL, &g_cvrs_prep_layout) != VK_SUCCESS) {
        LOGW("VKOPT CVRS3: vkCreatePipelineLayout failed");
        return;
    }

    uint32_t prep_spv[273];
    memcpy(prep_spv, k_cvrs_prep_spv, sizeof(prep_spv));
    prep_spv[109] = (uint32_t)(g_cvrs_bda & 0xffffffffu);
    prep_spv[113] = (uint32_t)(g_cvrs_bda >> 32);
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sizeof(prep_spv);
    smci.pCode = prep_spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (csm_fn(dev, &smci, NULL, &sm) != VK_SUCCESS) {
        LOGW("VKOPT CVRS3: prep shader module creation failed");
        return;
    }
    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = g_cvrs_prep_layout;
    VkResult pr = ccp_fn(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &g_cvrs_prep_pipe);
    if (pr != VK_SUCCESS || !g_cvrs_prep_pipe) {
        if (dsm_fn) dsm_fn(dev, sm, NULL);
        LOGW("VKOPT CVRS3: prep pipeline creation failed (%d)", (int)pr);
        g_cvrs_prep_pipe = VK_NULL_HANDLE;
        return;
    }
    /* Keep prep shader module alive so cvrs3_get_prep_for_layout() compiles layout-matched prep pipelines */
    g_cvrs_dev = dev;
    g_cvrs_ccp = ccp_fn;
    g_cvrs_prep_sm = sm;
    g_cvrs_meta_bda = g_cvrs_bda + 28ULL;
    LOGI("VKOPT CVRS3: Wave64 4-tile packer active (buf_bda=0x%llx meta_bda=0x%llx prep_sm=%p)",
         (unsigned long long)g_cvrs_bda, (unsigned long long)g_cvrs_meta_bda, (void *)g_cvrs_prep_sm);
}

/* Device creation: ignore guest allocation callbacks (pass NULL) and filter unsupported exts. */
static int32_t vk_custom_CreateDevice(SeCpu *c, void *ctx) {
    PFN_vkCreateDevice fn = (PFN_vkCreateDevice)ctx;
    VkPhysicalDevice pd = (VkPhysicalDevice)(uintptr_t)SYSV_ARG0(c);
    const VkDeviceCreateInfo *in = (const VkDeviceCreateInfo *)(uintptr_t)SYSV_ARG1(c);
    VkDevice *out_dev = (VkDevice *)(uintptr_t)SYSV_ARG3(c);

    if (!in || !out_dev) return sysv_ret(c, (uint64_t)(int64_t)VK_ERROR_INITIALIZATION_FAILED);

    /* Query supported device extensions so we never fail on an optional missing ext. */
    PFN_vkEnumerateDeviceExtensionProperties edep =
        (PFN_vkEnumerateDeviceExtensionProperties)g_vk_gipa(g_vk_instance, "vkEnumerateDeviceExtensionProperties");
    uint32_t sup_n = 0;
    VkExtensionProperties *sup = NULL;
    if (edep) {
        edep(pd, NULL, &sup_n, NULL);
        if (sup_n > 0) {
            sup = (VkExtensionProperties *)calloc(sup_n, sizeof(*sup));
            edep(pd, NULL, &sup_n, sup);
        }
    }

    VkDeviceCreateInfo ci = *in;
    const char *exts[128];
    uint32_t ec = 0;
    int vrs_already = 0;
    for (uint32_t i = 0; i < in->enabledExtensionCount && ec < 128; i++) {
        const char *e = in->ppEnabledExtensionNames[i];
        int ok = !is_blocked_dev_ext(e) && (sup == NULL);
        if (!is_blocked_dev_ext(e) && sup != NULL) {
            for (uint32_t j = 0; j < sup_n; j++) {
                if (strcmp(sup[j].extensionName, e) == 0) { ok = 1; break; }
            }
        }
        if (ok) {
            if (strcmp(e, "VK_KHR_fragment_shading_rate") == 0) vrs_already = 1;
            exts[ec++] = e;
            LOGI("vkCreateDevice: enable ext %s", e);
        } else {
            LOGW("vkCreateDevice: stripping unsupported ext %s", e);
        }
    }
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR vrs_feat;
    int vrs_injected = 0;
    if (vk_vrs_mode() > 0 && sup && ec < 128) {
        int has_vrs = 0;
        for (uint32_t j = 0; j < sup_n; j++) {
            if (strcmp(sup[j].extensionName, "VK_KHR_fragment_shading_rate") == 0) {
                has_vrs = 1;
                break;
            }
        }
        if (has_vrs) {
            /* Verify GPU actually supports pipelineFragmentShadingRate before enabling */
            int sup_pfsr = 0;
            PFN_vkGetPhysicalDeviceFeatures2 gpdf2 =
                (PFN_vkGetPhysicalDeviceFeatures2)g_vk_gipa(g_vk_instance, "vkGetPhysicalDeviceFeatures2");
            if (gpdf2) {
                VkPhysicalDeviceFragmentShadingRateFeaturesKHR q_vrs;
                memset(&q_vrs, 0, sizeof(q_vrs));
                q_vrs.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;
                VkPhysicalDeviceFeatures2 q_f2;
                memset(&q_f2, 0, sizeof(q_f2));
                q_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                q_f2.pNext = &q_vrs;
                gpdf2(pd, &q_f2);
                sup_pfsr = (q_vrs.pipelineFragmentShadingRate == VK_TRUE);
            }
            if (sup_pfsr) {
                if (!vrs_already) {
                    exts[ec++] = "VK_KHR_fragment_shading_rate";
                }
                int has_vrs_struct = 0;
                for (const VkBaseInStructure *s = (const VkBaseInStructure *)ci.pNext; s; s = s->pNext) {
                    if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR) {
                        has_vrs_struct = 1;
                        break;
                    }
                }
                if (!has_vrs_struct) {
                    memset(&vrs_feat, 0, sizeof(vrs_feat));
                    vrs_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;
                    vrs_feat.pNext = (void *)ci.pNext;
                    vrs_feat.pipelineFragmentShadingRate = VK_TRUE;
                    ci.pNext = &vrs_feat;
                }
                vrs_injected = 1;
                LOGI("VKOPT VRS: requesting VK_KHR_fragment_shading_rate (mode=%d)", vk_vrs_mode());
            } else {
                LOGI("VKOPT VRS: extension present but pipelineFragmentShadingRate=0; skipping");
            }
        }
    }
    VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat;
    VkBool32 *bda_patched_field = NULL;
    VkBool32 bda_saved_val = VK_FALSE;
    int bda_enabled = 0;
    if (vk_cvrs_mode() >= 3) {
        int sup_bda = 0;
        PFN_vkGetPhysicalDeviceFeatures2 gpdf2 =
            (PFN_vkGetPhysicalDeviceFeatures2)g_vk_gipa(g_vk_instance, "vkGetPhysicalDeviceFeatures2");
        if (gpdf2) {
            VkPhysicalDeviceBufferDeviceAddressFeatures q_bda;
            memset(&q_bda, 0, sizeof(q_bda));
            q_bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
            VkPhysicalDeviceFeatures2 q_f2;
            memset(&q_f2, 0, sizeof(q_f2));
            q_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            q_f2.pNext = &q_bda;
            gpdf2(pd, &q_f2);
            sup_bda = (q_bda.bufferDeviceAddress == VK_TRUE);
        }
        if (sup_bda) {
            int found_struct = 0;
            for (VkBaseOutStructure *s = (VkBaseOutStructure *)ci.pNext; s; s = s->pNext) {
                if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
                    VkPhysicalDeviceVulkan12Features *v12 = (VkPhysicalDeviceVulkan12Features *)s;
                    bda_patched_field = &v12->bufferDeviceAddress;
                    bda_saved_val = v12->bufferDeviceAddress;
                    v12->bufferDeviceAddress = VK_TRUE;
                    found_struct = 1;
                    break;
                } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) {
                    VkPhysicalDeviceBufferDeviceAddressFeatures *bf = (VkPhysicalDeviceBufferDeviceAddressFeatures *)s;
                    bda_patched_field = &bf->bufferDeviceAddress;
                    bda_saved_val = bf->bufferDeviceAddress;
                    bf->bufferDeviceAddress = VK_TRUE;
                    found_struct = 1;
                    break;
                }
            }
            if (!found_struct) {
                memset(&bda_feat, 0, sizeof(bda_feat));
                bda_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
                bda_feat.pNext = (void *)ci.pNext;
                bda_feat.bufferDeviceAddress = VK_TRUE;
                ci.pNext = &bda_feat;
            }
            int bda_ext_already = 0;
            for (uint32_t j = 0; j < ec; j++) {
                if (strcmp(exts[j], "VK_KHR_buffer_device_address") == 0) { bda_ext_already = 1; break; }
            }
            if (!bda_ext_already && sup && ec < 128) {
                for (uint32_t j = 0; j < sup_n; j++) {
                    if (strcmp(sup[j].extensionName, "VK_KHR_buffer_device_address") == 0) {
                        exts[ec++] = "VK_KHR_buffer_device_address";
                        break;
                    }
                }
            }
            bda_enabled = 1;
            LOGI("VKOPT CVRS3: requesting bufferDeviceAddress=1 (existing_struct=%d)", found_struct);
        } else {
            LOGI("VKOPT CVRS3: bufferDeviceAddress unsupported; falling back to mode=2");
        }
    }
    if (vk_prof_enabled() && sup) {
        const char *interesting[] = {
            "VK_KHR_shader_float16_int8", "VK_EXT_subgroup_size_control",
            "VK_KHR_fragment_shading_rate", "VK_EXT_fragment_density_map",
            "VK_QCOM_fragment_density_map_offset", "VK_QCOM_render_pass_transform",
            "VK_QCOM_render_pass_shader_resolve", "VK_QCOM_tile_properties",
            "VK_EXT_host_query_reset", NULL
        };
        for (int k = 0; interesting[k]; k++) {
            int has = 0;
            for (uint32_t j = 0; j < sup_n; j++) {
                if (strcmp(sup[j].extensionName, interesting[k]) == 0) { has = 1; break; }
            }
            LOGI("VKPROF gpu_ext %s = %d", interesting[k], has);
        }
    }
    free(sup);
    ci.enabledExtensionCount = ec;
    ci.ppEnabledExtensionNames = exts;
    ci.enabledLayerCount = 0;
    ci.ppEnabledLayerNames = NULL;

    VkResult r = fn(pd, &ci, NULL, out_dev);
    if (bda_patched_field) *bda_patched_field = bda_saved_val;
    if (r == VK_SUCCESS) {
        g_vk_phys_dev = pd;
        /* Track graphics queue family for optional present-time R<->B channel swap. */
        g_swaprb_qfam = (in->queueCreateInfoCount > 0 && in->pQueueCreateInfos)
                            ? in->pQueueCreateInfos[0].queueFamilyIndex : 0;
        {
            PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qfp =
                (PFN_vkGetPhysicalDeviceQueueFamilyProperties)g_vk_gipa(
                    g_vk_instance, "vkGetPhysicalDeviceQueueFamilyProperties");
            if (get_qfp && in->queueCreateInfoCount > 0 && in->pQueueCreateInfos) {
                uint32_t qfc = 0;
                get_qfp(pd, &qfc, NULL);
                if (qfc > 0 && qfc <= 32) {
                    VkQueueFamilyProperties qfps[32];
                    get_qfp(pd, &qfc, qfps);
                    for (uint32_t qi = 0; qi < in->queueCreateInfoCount; qi++) {
                        uint32_t fam = in->pQueueCreateInfos[qi].queueFamilyIndex;
                        if (fam < qfc && (qfps[fam].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                            g_swaprb_qfam = fam;
                            break;
                        }
                    }
                }
            }
        }
        /* Detect Vulkan 1.3 (core VK_ATTACHMENT_STORE_OP_NONE) so RO-depth optimization never uses DONT_CARE */
        {
            PFN_vkGetPhysicalDeviceProperties gpdp_ver =
                (PFN_vkGetPhysicalDeviceProperties)g_vk_gipa(g_vk_instance, "vkGetPhysicalDeviceProperties");
            if (gpdp_ver) {
                VkPhysicalDeviceProperties vp;
                memset(&vp, 0, sizeof(vp));
                gpdp_ver(pd, &vp);
                g_has_store_op_none = (vp.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0));
            }
        }
        if (bda_enabled && *out_dev) {
            vk_init_cvrs3_device(pd, *out_dev);
        }
        if (vrs_injected && *out_dev) {
            g_vrs_cmd = (PFN_vkCmdSetFragmentShadingRateKHR)g_vk_gdpa(*out_dev, "vkCmdSetFragmentShadingRateKHR");
            LOGI("VKOPT active: vrs=%d cmd=%p shad=%d zpre=%d ubwc=%d cvrs=%d fp16=%d fog=%d vt=%d vel=%d",
                 vk_vrs_mode(), (void *)g_vrs_cmd, vk_shad_mode(), vk_no_zpre_enabled(),
                 vk_ubwc_enabled(), vk_cvrs_mode(), vk_fp16_mode(), vk_half_fog_enabled(),
                 vk_vt_amort_enabled(), vk_skip_vel_enabled());
        } else if (vk_hooks_active() || vk_ubwc_enabled()) {
            LOGI("VKOPT active: vrs=0 shad=%d zpre=%d ubwc=%d cvrs=%d fp16=%d fog=%d vt=%d vel=%d",
                 vk_shad_mode(), vk_no_zpre_enabled(), vk_ubwc_enabled(),
                 vk_cvrs_mode(), vk_fp16_mode(), vk_half_fog_enabled(),
                 vk_vt_amort_enabled(), vk_skip_vel_enabled());
        }
        if (vk_prof_enabled() && *out_dev) {
            g_prof_dev = *out_dev;
            PFN_vkGetPhysicalDeviceProperties gpdp =
                (PFN_vkGetPhysicalDeviceProperties)g_vk_gipa(g_vk_instance, "vkGetPhysicalDeviceProperties");
            if (gpdp) {
                VkPhysicalDeviceProperties props;
                memset(&props, 0, sizeof(props));
                gpdp(pd, &props);
                g_prof_ts_period = props.limits.timestampPeriod;
                LOGI("VKPROF gpu='%s' api=0x%x tsPeriod=%.3fns tsCG=%u",
                     props.deviceName, props.apiVersion, g_prof_ts_period,
                     props.limits.timestampComputeAndGraphics);
            }
            PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR gpfsr =
                (PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR)g_vk_gipa(g_vk_instance, "vkGetPhysicalDeviceFragmentShadingRatesKHR");
            if (gpfsr) {
                uint32_t rc = 0;
                if (gpfsr(pd, &rc, NULL) == VK_SUCCESS && rc > 0) {
                    if (rc > 16) rc = 16;
                    VkPhysicalDeviceFragmentShadingRateKHR rates[16];
                    for (uint32_t i = 0; i < rc; i++) {
                        memset(&rates[i], 0, sizeof(rates[i]));
                        rates[i].sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR;
                    }
                    if (gpfsr(pd, &rc, rates) == VK_SUCCESS) {
                        char rbuf[256] = "";
                        size_t rp = 0;
                        for (uint32_t i = 0; i < rc && rp + 24 < sizeof(rbuf); i++) {
                            rp += (size_t)snprintf(rbuf + rp, sizeof(rbuf) - rp, "%s%ux%u(s=%u)",
                                                   i ? "," : "", rates[i].fragmentSize.width,
                                                   rates[i].fragmentSize.height, (unsigned)rates[i].sampleCounts);
                        }
                        LOGI("VKPROF VRS_RATES: %s", rbuf);
                    }
                }
            }
            PFN_vkCreateQueryPool cqp = (PFN_vkCreateQueryPool)g_vk_gdpa(*out_dev, "vkCreateQueryPool");
            g_prof_cmd_ts = (PFN_vkCmdWriteTimestamp)g_vk_gdpa(*out_dev, "vkCmdWriteTimestamp");
            g_prof_reset_qp = (PFN_vkResetQueryPool)g_vk_gdpa(*out_dev, "vkResetQueryPool");
            g_prof_get_qpr = (PFN_vkGetQueryPoolResults)g_vk_gdpa(*out_dev, "vkGetQueryPoolResults");
            if (cqp && g_prof_cmd_ts && g_prof_reset_qp && g_prof_get_qpr) {
                VkQueryPoolCreateInfo qci;
                memset(&qci, 0, sizeof(qci));
                qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qci.queryCount = PROF_MAX_SLOTS;
                VkResult qr = cqp(*out_dev, &qci, NULL, &g_prof_pool);
                LOGI("VKPROF queryPool=%p res=%d", (void *)g_prof_pool, (int)qr);
            }
        }
    }
    LOGI("vkCreateDevice (exts=%u) -> %d (dev=%p)", ec, r, (void *)*out_dev);
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

/* vkCreateXlibSurfaceKHR -> Android vkCreateAndroidSurfaceKHR! */
static int32_t vk_custom_CreateXlibSurfaceKHR(SeCpu *c, void *ctx) {
    (void)ctx;
    VkInstance inst = (VkInstance)(uintptr_t)SYSV_ARG0(c);
    VkSurfaceKHR *out_surf = (VkSurfaceKHR *)(uintptr_t)SYSV_ARG3(c);
#ifdef __ANDROID__
    PFN_vkCreateAndroidSurfaceKHR cas =
        (PFN_vkCreateAndroidSurfaceKHR)g_vk_gipa(inst, "vkCreateAndroidSurfaceKHR");
    ANativeWindow *win = (ANativeWindow *)bg3_android_get_window();
    if (!cas || !win || !out_surf) {
        LOGE("vkCreateXlibSurfaceKHR->Android failed: cas=%p win=%p", (void *)cas, (void *)win);
        return sysv_ret(c, (uint64_t)(int64_t)VK_ERROR_SURFACE_LOST_KHR);
    }
    VkAndroidSurfaceCreateInfoKHR asci;
    memset(&asci, 0, sizeof(asci));
    asci.sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
    asci.window = win;
    VkResult r = cas(inst, &asci, NULL, out_surf);
    LOGI("vkCreateXlibSurfaceKHR -> vkCreateAndroidSurfaceKHR(win=%p) = %d (surf=0x%llx)",
         (void *)win, r, (unsigned long long)*out_surf);
    return sysv_ret(c, (uint64_t)(int64_t)r);
#else
    (void)inst;
    if (out_surf) *out_surf = (VkSurfaceKHR)0x1ULL;
    LOGI("vkCreateXlibSurfaceKHR (headless host stub) -> VK_SUCCESS");
    return sysv_ret(c, (uint64_t)(int64_t)VK_SUCCESS);
#endif
}

static int32_t vk_custom_GetPhysicalDeviceXlibPresentationSupportKHR(SeCpu *c, void *ctx) {
    (void)ctx;
    return sysv_ret(c, VK_TRUE);
}

/* Android SurfaceFlinger presents RGBA_8888 natively. Some Qualcomm/custom drivers
 * advertise BGRA (B8G8R8A8_UNORM/SRGB) alongside RGBA, which BG3's Windows-first
 * format picker prefers, causing a Red/Blue channel swap ("blue filter" — Issue #2).
 * Filter out B8G8R8A8_* whenever R8G8B8A8_* is available (BG3_ALLOW_BGRA_SWAPCHAIN=1
 * disables filtering for diagnostics). */
static int bg3_allow_bgra_swapchain(void) {
    const char *e = getenv("BG3_ALLOW_BGRA_SWAPCHAIN");
    return e && e[0] == '1';
}

static int vk_is_rgba_fmt(VkFormat f) {
    return f == VK_FORMAT_R8G8B8A8_UNORM || f == VK_FORMAT_R8G8B8A8_SRGB;
}

static int vk_is_bgra_fmt(VkFormat f) {
    return f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_B8G8R8A8_SRGB;
}

static int32_t vk_custom_GetPhysicalDeviceSurfaceFormatsKHR(SeCpu *c, void *ctx) {
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR fn = (PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)ctx;
    VkPhysicalDevice pd = (VkPhysicalDevice)(uintptr_t)SYSV_ARG0(c);
    VkSurfaceKHR surf = (VkSurfaceKHR)(uintptr_t)SYSV_ARG1(c);
    uint32_t *pCount = (uint32_t *)(uintptr_t)SYSV_ARG2(c);
    VkSurfaceFormatKHR *pFormats = (VkSurfaceFormatKHR *)(uintptr_t)SYSV_ARG3(c);
    if (!pCount) return sysv_ret(c, (uint64_t)(int64_t)VK_ERROR_INITIALIZATION_FAILED);
#ifdef __ANDROID__
    if (!bg3_allow_bgra_swapchain()) {
        uint32_t total = 0;
        VkResult r = fn(pd, surf, &total, NULL);
        if (r != VK_SUCCESS || total == 0) {
            *pCount = 0;
            return sysv_ret(c, (uint64_t)(int64_t)r);
        }
        if (total > 64) total = 64;
        VkSurfaceFormatKHR raw[64];
        r = fn(pd, surf, &total, raw);
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) return sysv_ret(c, (uint64_t)(int64_t)r);
        int has_rgba = 0;
        for (uint32_t i = 0; i < total; i++) {
            if (vk_is_rgba_fmt(raw[i].format)) { has_rgba = 1; break; }
        }
        VkSurfaceFormatKHR filtered[64];
        uint32_t fcount = 0;
        for (uint32_t i = 0; i < total; i++) {
            if (has_rgba && vk_is_bgra_fmt(raw[i].format)) continue;
            filtered[fcount++] = raw[i];
        }
        if (fcount == 0) {
            memcpy(filtered, raw, total * sizeof(VkSurfaceFormatKHR));
            fcount = total;
        }
        static int logged = 0;
        if (!logged && pFormats != NULL) {
            logged = 1;
            char rbuf[160] = "", fbuf[160] = "";
            size_t rp = 0, fp = 0;
            for (uint32_t i = 0; i < total && rp + 16 < sizeof(rbuf); i++)
                rp += (size_t)snprintf(rbuf + rp, sizeof(rbuf) - rp, "%s%d", i ? "," : "", (int)raw[i].format);
            for (uint32_t i = 0; i < fcount && fp + 16 < sizeof(fbuf); i++)
                fp += (size_t)snprintf(fbuf + fp, sizeof(fbuf) - fp, "%s%d", i ? "," : "", (int)filtered[i].format);
            LOGI("SurfaceFormatsKHR raw=[%s] -> exposed=[%s] (has_rgba=%d)", rbuf, fbuf, has_rgba);
        }
        if (!pFormats) {
            *pCount = fcount;
            return sysv_ret(c, VK_SUCCESS);
        }
        uint32_t to_copy = (*pCount < fcount) ? *pCount : fcount;
        memcpy(pFormats, filtered, to_copy * sizeof(VkSurfaceFormatKHR));
        VkResult out_res = (*pCount < fcount) ? VK_INCOMPLETE : VK_SUCCESS;
        *pCount = to_copy;
        return sysv_ret(c, (uint64_t)(int64_t)out_res);
    }
#endif
    VkResult r = fn(pd, surf, pCount, pFormats);
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static int32_t vk_custom_GetPhysicalDeviceSurfaceFormats2KHR(SeCpu *c, void *ctx) {
    PFN_vkGetPhysicalDeviceSurfaceFormats2KHR fn = (PFN_vkGetPhysicalDeviceSurfaceFormats2KHR)ctx;
    VkPhysicalDevice pd = (VkPhysicalDevice)(uintptr_t)SYSV_ARG0(c);
    const VkPhysicalDeviceSurfaceInfo2KHR *pInfo = (const VkPhysicalDeviceSurfaceInfo2KHR *)(uintptr_t)SYSV_ARG1(c);
    uint32_t *pCount = (uint32_t *)(uintptr_t)SYSV_ARG2(c);
    VkSurfaceFormat2KHR *pFormats = (VkSurfaceFormat2KHR *)(uintptr_t)SYSV_ARG3(c);
    if (!pCount) return sysv_ret(c, (uint64_t)(int64_t)VK_ERROR_INITIALIZATION_FAILED);
#ifdef __ANDROID__
    if (!bg3_allow_bgra_swapchain()) {
        uint32_t total = 0;
        VkResult r = fn(pd, pInfo, &total, NULL);
        if (r != VK_SUCCESS || total == 0) {
            *pCount = 0;
            return sysv_ret(c, (uint64_t)(int64_t)r);
        }
        if (total > 64) total = 64;
        VkSurfaceFormat2KHR raw[64];
        for (uint32_t i = 0; i < total; i++) {
            memset(&raw[i], 0, sizeof(raw[i]));
            raw[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
        }
        r = fn(pd, pInfo, &total, raw);
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) return sysv_ret(c, (uint64_t)(int64_t)r);
        int has_rgba = 0;
        for (uint32_t i = 0; i < total; i++) {
            if (vk_is_rgba_fmt(raw[i].surfaceFormat.format)) { has_rgba = 1; break; }
        }
        VkSurfaceFormat2KHR filtered[64];
        uint32_t fcount = 0;
        for (uint32_t i = 0; i < total; i++) {
            if (has_rgba && vk_is_bgra_fmt(raw[i].surfaceFormat.format)) continue;
            filtered[fcount++] = raw[i];
        }
        if (fcount == 0) {
            memcpy(filtered, raw, total * sizeof(VkSurfaceFormat2KHR));
            fcount = total;
        }
        if (!pFormats) {
            *pCount = fcount;
            return sysv_ret(c, VK_SUCCESS);
        }
        uint32_t to_copy = (*pCount < fcount) ? *pCount : fcount;
        for (uint32_t i = 0; i < to_copy; i++) {
            pFormats[i].surfaceFormat = filtered[i].surfaceFormat;
        }
        VkResult out_res = (*pCount < fcount) ? VK_INCOMPLETE : VK_SUCCESS;
        *pCount = to_copy;
        return sysv_ret(c, (uint64_t)(int64_t)out_res);
    }
#endif
    VkResult r = fn(pd, pInfo, pCount, pFormats);
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

/* Sanitize Android swapchain parameters (compositeAlpha, preTransform, minImageCount). */
static int32_t vk_custom_CreateSwapchainKHR(SeCpu *c, void *ctx) {
    PFN_vkCreateSwapchainKHR fn = (PFN_vkCreateSwapchainKHR)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    const VkSwapchainCreateInfoKHR *in = (const VkSwapchainCreateInfoKHR *)(uintptr_t)SYSV_ARG1(c);
    VkSwapchainKHR *out_sc = (VkSwapchainKHR *)(uintptr_t)SYSV_ARG3(c);
    if (!in || !out_sc) return sysv_ret(c, (uint64_t)(int64_t)VK_ERROR_INITIALIZATION_FAILED);

    VkSwapchainCreateInfoKHR ci = *in;
#ifdef __ANDROID__
    if (ci.compositeAlpha == 0) ci.compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    if (ci.preTransform == 0) ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    if (ci.minImageCount < 2) ci.minImageCount = 2;
    /* Cap swapchain extent to user-selected resolution ceiling while preserving aspect ratio. */
    if (g_bg3_max_width > 0 && g_bg3_max_height > 0 &&
        (int)ci.imageExtent.width > g_bg3_max_width) {
        double scale = (double)g_bg3_max_width / (double)ci.imageExtent.width;
        ci.imageExtent.width = (uint32_t)g_bg3_max_width;
        ci.imageExtent.height = (uint32_t)((double)ci.imageExtent.height * scale);
    }
    /* Query supported present modes and honor BG3_PRESENT_MODE override (e.g. mailbox/immediate). */
    if (g_vk_gipa && g_vk_instance && g_vk_phys_dev && ci.surface) {
        PFN_vkGetPhysicalDeviceSurfacePresentModesKHR get_pm =
            (PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)g_vk_gipa(
                g_vk_instance, "vkGetPhysicalDeviceSurfacePresentModesKHR");
        if (get_pm) {
            uint32_t pm_count = 0;
            VkPresentModeKHR pms[16];
            if (get_pm(g_vk_phys_dev, ci.surface, &pm_count, NULL) == VK_SUCCESS && pm_count > 0) {
                if (pm_count > 16) pm_count = 16;
                get_pm(g_vk_phys_dev, ci.surface, &pm_count, pms);
                char mbuf[128] = "";
                size_t mp = 0;
                int has_mailbox = 0, has_immediate = 0;
                for (uint32_t i = 0; i < pm_count; i++) {
                    if (pms[i] == VK_PRESENT_MODE_MAILBOX_KHR) has_mailbox = 1;
                    if (pms[i] == VK_PRESENT_MODE_IMMEDIATE_KHR) has_immediate = 1;
                    mp += (size_t)snprintf(mbuf + mp, sizeof(mbuf) - mp, "%s%d", i ? "," : "", (int)pms[i]);
                }
                const char *pm_env = getenv("BG3_PRESENT_MODE");
                VkPresentModeKHR req_pm = ci.presentMode;
                if (pm_env && strcmp(pm_env, "immediate") == 0 && has_immediate) {
                    ci.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
                } else if (pm_env && strcmp(pm_env, "mailbox") == 0 && has_mailbox) {
                    ci.presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
                    if (ci.minImageCount < 3) ci.minImageCount = 3;
                } else {
                    /* Default FIFO: matches BG3's native swapchain sync (zero dropped frames,
                     * zero SurfaceFlinger/OLED MAILBOX flicker on Android 15/16 handhelds). */
                    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
                }
                g_swapchain_mailbox = (ci.presentMode == VK_PRESENT_MODE_MAILBOX_KHR);
                LOGI("Swapchain presentModes=[%s] game_req=%d selected=%d", mbuf, (int)req_pm, (int)ci.presentMode);
            }
        }
    }
    if (vk_swap_rb_enabled() && g_vk_gipa && g_vk_instance && g_vk_phys_dev && ci.surface) {
        PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR get_caps =
            (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)g_vk_gipa(
                g_vk_instance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
        if (get_caps) {
            VkSurfaceCapabilitiesKHR caps;
            memset(&caps, 0, sizeof(caps));
            if (get_caps(g_vk_phys_dev, ci.surface, &caps) == VK_SUCCESS) {
                VkImageUsageFlags want = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
                ci.imageUsage |= (want & caps.supportedUsageFlags);
            }
        }
    }
#endif
    VkResult r = fn(dev, &ci, NULL, out_sc);
    LOGI("vkCreateSwapchainKHR (%ux%u fmt=%d cs=%d imgs=%u pm=%d usage=0x%x) -> %d",
         ci.imageExtent.width, ci.imageExtent.height, (int)ci.imageFormat,
         (int)ci.imageColorSpace, ci.minImageCount, (int)ci.presentMode,
         (unsigned)ci.imageUsage, r);
    if (r == VK_SUCCESS && vk_swap_rb_enabled() && out_sc && *out_sc) {
        vk_swaprb_init(dev, *out_sc, ci.imageFormat, ci.imageExtent.width, ci.imageExtent.height);
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static int32_t vk_custom_DestroySwapchainKHR(SeCpu *c, void *ctx) {
    PFN_vkDestroySwapchainKHR fn = (PFN_vkDestroySwapchainKHR)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    VkSwapchainKHR sc = (VkSwapchainKHR)(uintptr_t)SYSV_ARG1(c);
    if (g_swaprb.ready && g_swaprb.swapchain == sc) {
        vk_swaprb_cleanup(dev);
    }
    fn(dev, sc, NULL);
    return sysv_ret_void(c);
}

static int32_t vk_custom_AcquireNextImageKHR(SeCpu *c, void *ctx) {
    PFN_vkAcquireNextImageKHR fn = (PFN_vkAcquireNextImageKHR)ctx;
    uint64_t t0 = vk_now_ns();
    VkResult r = fn((VkDevice)(uintptr_t)SYSV_ARG0(c),
                    (VkSwapchainKHR)(uintptr_t)SYSV_ARG1(c),
                    SYSV_ARG2(c),
                    (VkSemaphore)(uintptr_t)SYSV_ARG3(c),
                    (VkFence)(uintptr_t)SYSV_ARG4(c),
                    (uint32_t *)(uintptr_t)SYSV_ARG5(c));
    __atomic_fetch_add(&g_vk_acq_acc_ns, vk_now_ns() - t0, __ATOMIC_RELAXED);
    if (r == VK_SUBOPTIMAL_KHR) r = VK_SUCCESS;
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static int32_t vk_custom_AcquireNextImage2KHR(SeCpu *c, void *ctx) {
    PFN_vkAcquireNextImage2KHR fn = (PFN_vkAcquireNextImage2KHR)ctx;
    uint64_t t0 = vk_now_ns();
    VkResult r = fn((VkDevice)(uintptr_t)SYSV_ARG0(c),
                    (const VkAcquireNextImageInfoKHR *)(uintptr_t)SYSV_ARG1(c),
                    (uint32_t *)(uintptr_t)SYSV_ARG2(c));
    __atomic_fetch_add(&g_vk_acq_acc_ns, vk_now_ns() - t0, __ATOMIC_RELAXED);
    if (r == VK_SUBOPTIMAL_KHR) r = VK_SUCCESS;
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

/* Read cached /proc/meminfo MemAvailable in MiB (refreshed at most every 500 ms). */
static uint64_t vk_read_mem_available_mb(void) {
    static uint64_t last_ns = 0;
    static uint64_t cached_mb = 4096;
    uint64_t now = vk_now_ns();
    if (last_ns != 0 && (now - last_ns) < 500000000ULL) return cached_mb;
    last_ns = now;
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return cached_mb;
    char line[128];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long kb = 0;
            if (sscanf(line + 13, "%llu", &kb) == 1) {
                cached_mb = (uint64_t)(kb / 1024ULL);
            }
            break;
        }
    }
    fclose(f);
    return cached_mb;
}

static void vk_get_vram_caps(VkDeviceSize *out_heap, VkDeviceSize *out_budget) {
    uint64_t phys_mb = bg3_phys_ram_mb();
    uint64_t heap_mb = 6144ULL;
    uint64_t budg_mb = 5120ULL;
    if (bg3_is_low_ram()) {
        /* 8 GB Android device profile: cap unified VRAM so BG3's VMA & VT streamer stay inside lmkd limits. */
        heap_mb = 2048ULL;
        budg_mb = 1536ULL;
    } else if (phys_mb <= 13500ULL) {
        /* 12 GB Android device profile. */
        heap_mb = 4096ULL;
        budg_mb = 3276ULL;
    }
    const char *e = getenv("BG3_VRAM_CAP_MB");
    if (e && e[0]) {
        uint64_t v = (uint64_t)strtoull(e, NULL, 10);
        if (v >= 1024ULL && v <= 8192ULL) {
            heap_mb = v;
            budg_mb = (v * 4ULL) / 5ULL;
        }
    }
    static int logged = 0;
    if (!logged) {
        logged = 1;
        LOGI("VKOPT VRAM: phys=%llu MiB low_ram=%d heap_cap=%llu MiB budget_cap=%llu MiB",
             (unsigned long long)phys_mb, bg3_is_low_ram(),
             (unsigned long long)heap_mb, (unsigned long long)budg_mb);
    }
    if (out_heap) *out_heap = (VkDeviceSize)heap_mb * 1024ULL * 1024ULL;
    if (out_budget) *out_budget = (VkDeviceSize)budg_mb * 1024ULL * 1024ULL;
}

/* Adaptive unified VRAM cap on Android so BG3's VMA / VirtualTexture / streaming pools
 * stay comfortably inside Android lmkd's foreground process ceiling (incl. 8 GB devices). */
static void clamp_vk_mem_props(VkPhysicalDeviceMemoryProperties *props) {
#ifdef __ANDROID__
    if (!props) return;
    VkDeviceSize max_heap = 0;
    vk_get_vram_caps(&max_heap, NULL);
    for (uint32_t i = 0; i < props->memoryHeapCount && i < VK_MAX_MEMORY_HEAPS; i++) {
        if (props->memoryHeaps[i].size > max_heap) {
            props->memoryHeaps[i].size = max_heap;
        }
    }
#else
    (void)props;
#endif
}

static int32_t vk_custom_GetPhysicalDeviceMemoryProperties(SeCpu *c, void *ctx) {
    PFN_vkGetPhysicalDeviceMemoryProperties fn = (PFN_vkGetPhysicalDeviceMemoryProperties)ctx;
    VkPhysicalDeviceMemoryProperties *props = (VkPhysicalDeviceMemoryProperties *)(uintptr_t)SYSV_ARG1(c);
    fn((VkPhysicalDevice)(uintptr_t)SYSV_ARG0(c), props);
    clamp_vk_mem_props(props);
    return sysv_ret_void(c);
}

static int32_t vk_custom_GetPhysicalDeviceMemoryProperties2(SeCpu *c, void *ctx) {
    PFN_vkGetPhysicalDeviceMemoryProperties2 fn = (PFN_vkGetPhysicalDeviceMemoryProperties2)ctx;
    VkPhysicalDeviceMemoryProperties2 *props2 = (VkPhysicalDeviceMemoryProperties2 *)(uintptr_t)SYSV_ARG1(c);
    fn((VkPhysicalDevice)(uintptr_t)SYSV_ARG0(c), props2);
    if (props2) {
        clamp_vk_mem_props(&props2->memoryProperties);
#ifdef __ANDROID__
        /* Clamp VkPhysicalDeviceMemoryBudgetPropertiesEXT with real-time MemAvailable pressure feedback. */
        VkDeviceSize max_budget = 0;
        vk_get_vram_caps(NULL, &max_budget);
        int low_ram = bg3_is_low_ram();
        uint64_t avail_mb = low_ram ? vk_read_mem_available_mb() : 4096ULL;
        if (low_ram && avail_mb < 1536ULL) {
            /* Dynamically tighten reported budget as system MemAvailable drops so BG3 evicts VT/assets cleanly. */
            uint64_t dyn_mb = (avail_mb > 768ULL) ? (900ULL + ((avail_mb - 768ULL) * 636ULL) / 768ULL) : 900ULL;
            VkDeviceSize dyn_b = (VkDeviceSize)dyn_mb * 1024ULL * 1024ULL;
            if (dyn_b < max_budget) max_budget = dyn_b;
        }
        for (VkBaseOutStructure *s = (VkBaseOutStructure *)props2->pNext; s; s = s->pNext) {
            if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
                VkPhysicalDeviceMemoryBudgetPropertiesEXT *b = (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)s;
                for (uint32_t i = 0; i < VK_MAX_MEMORY_HEAPS; i++) {
                    if (b->heapBudget[i] > max_budget) b->heapBudget[i] = max_budget;
                    if (low_ram && avail_mb < 1024ULL && b->heapBudget[i] > 0) {
                        VkDeviceSize pressure_usage = (b->heapBudget[i] * 92ULL) / 100ULL;
                        if (b->heapUsage[i] < pressure_usage) b->heapUsage[i] = pressure_usage;
                    }
                }
            }
        }
#endif
    }
    return sysv_ret_void(c);
}

static int32_t vk_custom_CreateImage(SeCpu *c, void *ctx) {
    PFN_vkCreateImage fn = (PFN_vkCreateImage)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    const VkImageCreateInfo *in = (const VkImageCreateInfo *)(uintptr_t)SYSV_ARG1(c);
    const VkAllocationCallbacks *alloc = (const VkAllocationCallbacks *)(uintptr_t)SYSV_ARG2(c);
    VkImage *out_img = (VkImage *)(uintptr_t)SYSV_ARG3(c);
    if (!in || !out_img) return sysv_ret(c, (uint64_t)(int64_t)VK_ERROR_INITIALIZATION_FAILED);
    VkImageCreateInfo mod = *in;
    const VkImageCreateInfo *use_ci = in;
    if (vk_ubwc_enabled() &&
        in->extent.width >= 960 &&
        in->format == VK_FORMAT_R8G8B8A8_UNORM &&
        (in->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
        (in->usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
        mod.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
        use_ci = &mod;
        LOGI("VKOPT UBWC: strip STORAGE_BIT on %ux%u fmt=%d (0x%x -> 0x%x)",
             in->extent.width, in->extent.height, (int)in->format, in->usage, mod.usage);
    }
    VkResult r = fn(dev, use_ci, alloc, out_img);
    if (r < 0) {
        LOGW("vkCreateImage(%ux%u fmt=%d usage=0x%x flags=0x%x) -> %d",
             in->extent.width, in->extent.height, (int)in->format, in->usage, in->flags, (int)r);
    } else if (vk_prof_enabled() &&
               (in->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
               (in->extent.width >= 640 || in->extent.height >= 480)) {
        LOGI("VKPROF RT_IMG %ux%ux%u fmt=%d mips=%u lay=%u smp=%u usage=0x%x flags=0x%x",
             in->extent.width, in->extent.height, in->extent.depth,
             (int)in->format, in->mipLevels, in->arrayLayers, (unsigned)in->samples,
             in->usage, in->flags);
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static uint64_t vk_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int vk_read_adreno_gpu_busy(void) {
#ifdef __ANDROID__
    FILE *f = fopen("/sys/class/kgsl/kgsl-3d0/gpubusy", "r");
    if (!f) return -1;
    unsigned long long busy = 0, total = 0;
    int ok = (fscanf(f, "%llu %llu", &busy, &total) == 2);
    fclose(f);
    if (!ok || total == 0) return -1;
    int pct = (int)((busy * 100ULL) / total);
    return pct > 100 ? 100 : pct;
#else
    return -1;
#endif
}

static int32_t vk_custom_QueuePresentKHR(SeCpu *c, void *ctx) {
    PFN_vkQueuePresentKHR fn = (PFN_vkQueuePresentKHR)ctx;
#ifdef __ANDROID__
    if (__atomic_load_n(&g_bg3_present_tid, __ATOMIC_RELAXED) == 0) {
        __atomic_store_n(&g_bg3_present_tid, (int)gettid(), __ATOMIC_RELAXED);
    }
#endif
    uint64_t t_pre = vk_now_ns();
    VkQueue queue = (VkQueue)(uintptr_t)SYSV_ARG0(c);
    const VkPresentInfoKHR *pin = (const VkPresentInfoKHR *)(uintptr_t)SYSV_ARG1(c);
    VkPresentInfoKHR pi_mod;
    const VkPresentInfoKHR *puse = pin;
    if (g_swaprb.ready && pin && pin->swapchainCount == 1 && pin->pSwapchains &&
        pin->pImageIndices && pin->pSwapchains[0] == g_swaprb.swapchain) {
        uint32_t idx = pin->pImageIndices[0];
        if (idx < g_swaprb.img_cnt) {
            if (g_swaprb.fence_busy[idx]) {
                g_swaprb.wait_fences(g_swaprb.dev, 1, &g_swaprb.fences[idx], VK_TRUE, 2000000000ULL);
                g_swaprb.reset_fences(g_swaprb.dev, 1, &g_swaprb.fences[idx]);
                g_swaprb.fence_busy[idx] = 0;
            }
            VkPipelineStageFlags wait_stages[16];
            uint32_t wcnt = pin->waitSemaphoreCount > 16 ? 16 : pin->waitSemaphoreCount;
            for (uint32_t wi = 0; wi < wcnt; wi++) wait_stages[wi] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSubmitInfo si;
            memset(&si, 0, sizeof(si));
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.waitSemaphoreCount = wcnt;
            si.pWaitSemaphores = wcnt > 0 ? pin->pWaitSemaphores : NULL;
            si.pWaitDstStageMask = wcnt > 0 ? wait_stages : NULL;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &g_swaprb.cbs[idx];
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &g_swaprb.sems[idx];
            if (g_swaprb.queue_submit(queue, 1, &si, g_swaprb.fences[idx]) == VK_SUCCESS) {
                g_swaprb.fence_busy[idx] = 1;
                pi_mod = *pin;
                pi_mod.waitSemaphoreCount = 1;
                pi_mod.pWaitSemaphores = &g_swaprb.sems[idx];
                puse = &pi_mod;
            }
        }
    }
    VkResult r = fn(queue, puse);
    uint64_t t_post = vk_now_ns();
    if (r == VK_SUBOPTIMAL_KHR) r = VK_SUCCESS;

    static uint64_t frames = 0;
    static uint64_t win_start_ns = 0;
    static uint64_t last_ns = 0;
    static uint64_t pres_acc_ns = 0;
    static uint64_t pace_acc_ns = 0;
    static uint64_t next_pace_ns = 0;
    static int pace_init = 0;
    static uint64_t pace_period_ns = 0;
    static double dt_ms_ring[128];
    static int win_frames = 0;

    if (!pace_init) {
        pace_init = 1;
        const char *cap_env = getenv("BG3_FPS_CAP");
        int cap = 60;
        if (cap_env && cap_env[0] != '\0') {
            cap = atoi(cap_env);
        }
        if (cap > 0 && cap <= 240) {
            pace_period_ns = 1000000000ULL / (uint64_t)cap;
            LOGI("Host kernel-sleep pacer enabled: cap=%d (period=%.2fms)",
                 cap, (double)pace_period_ns / 1e6);
        } else if (g_swapchain_mailbox) {
            /* Safety ceiling at 120 FPS in MAILBOX uncapped mode so loading screens don't spin at 1300 FPS. */
            pace_period_ns = 1000000000ULL / 120ULL;
            LOGI("Host kernel-sleep pacer: MAILBOX safety ceiling 120 FPS (8.33ms)");
        } else {
            pace_period_ns = 0;
            LOGI("Host frame pacer disabled (uncapped)");
        }
    }

    /* Drift-compensated kernel-sleep frame pacer (0% CPU & 0% GPU while idling!).
     * Only sleeps when the frame finished ahead of the 16.67ms budget; zero cost when behind. */
    uint64_t t_end = t_post;
    if (pace_period_ns > 0) {
        if (next_pace_ns == 0 || t_post >= next_pace_ns) {
            next_pace_ns = t_post + pace_period_ns;
        } else {
            struct timespec ts;
            ts.tv_sec = (time_t)(next_pace_ns / 1000000000ULL);
            ts.tv_nsec = (long)(next_pace_ns % 1000000000ULL);
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
            t_end = vk_now_ns();
            if (t_end > t_post) {
                pace_acc_ns += (t_end - t_post);
            }
            next_pace_ns += pace_period_ns;
            if (t_end > next_pace_ns) {
                next_pace_ns = t_end + pace_period_ns;
            }
        }
    }

    frames++;
    __atomic_fetch_add(&g_frame_idx, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&g_frame_shad_cs_idx, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_frame_shad_ls_idx, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_frame_shad_pt_idx, 0, __ATOMIC_RELAXED);
    if (vk_prof_enabled() && g_prof_dev && g_prof_pool && g_prof_reset_qp) {
        int st = __atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE);
        if (st == 1) {
            __atomic_store_n(&g_prof_state, 2, __ATOMIC_RELEASE);
            g_prof_wait_frames = 5;
        } else if (st == 2) {
            if (--g_prof_wait_frames <= 0) {
                prof_finish_and_dump();
                __atomic_store_n(&g_prof_state, 0, __ATOMIC_RELEASE);
            }
        } else if (st == 0 && frames >= 30 && (frames % 100) == 30) {
            g_prof_reset_qp(g_prof_dev, g_prof_pool, 0, PROF_MAX_SLOTS);
            __atomic_store_n(&g_prof_slot, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_prof_rec_cnt, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_pf_rp, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_pf_drp, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_pf_draw, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_pf_drawidx, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_pf_drawind, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_pf_disp, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_pf_dispi, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_pf_bar, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_pf_zpre_skip, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_pf_zpre_kept, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_prof_state, 1, __ATOMIC_RELEASE);
        }
    }
    if (win_start_ns == 0) {
        win_start_ns = t_end;
        last_ns = t_end;
    } else {
        double dt_ms = (double)(t_end - last_ns) / 1e6;
        last_ns = t_end;
        pres_acc_ns += (t_post - t_pre);
        if (win_frames < 128) {
            dt_ms_ring[win_frames] = dt_ms;
        }
        win_frames++;
        uint64_t elapsed_ns = t_end - win_start_ns;
        if (win_frames >= 120 || elapsed_ns >= 2000000000ULL) {
            double sec = (double)elapsed_ns / 1e9;
            double fps = sec > 0.001 ? ((double)win_frames / sec) : 0.0;
            double avg_ms = win_frames > 0 ? ((sec * 1000.0) / (double)win_frames) : 0.0;
            double pres_ms = win_frames > 0 ? ((double)pres_acc_ns / 1e6 / (double)win_frames) : 0.0;
            double pace_ms = win_frames > 0 ? ((double)pace_acc_ns / 1e6 / (double)win_frames) : 0.0;
            int n = win_frames < 128 ? win_frames : 128;
            /* Insertion sort small array for exact P95 & max frame time. */
            for (int i = 1; i < n; i++) {
                double key = dt_ms_ring[i];
                int j = i - 1;
                while (j >= 0 && dt_ms_ring[j] > key) {
                    dt_ms_ring[j + 1] = dt_ms_ring[j];
                    j--;
                }
                dt_ms_ring[j + 1] = key;
            }
            double p95_ms = n > 0 ? dt_ms_ring[(n * 95) / 100 >= n ? n - 1 : (n * 95) / 100] : 0.0;
            double max_ms = n > 0 ? dt_ms_ring[n - 1] : 0.0;
            double acq_ms = (double)__atomic_exchange_n(&g_vk_acq_acc_ns, 0, __ATOMIC_RELAXED) / 1e6 / (double)win_frames;
            double wait_ms = (double)__atomic_exchange_n(&g_vk_fence_acc_ns, 0, __ATOMIC_RELAXED) / 1e6 / (double)win_frames;
            double slp_ms = (double)__atomic_exchange_n(&g_bg3_present_sleep_ns, 0, __ATOMIC_RELAXED) / 1e6 / (double)win_frames;
            unsigned long long y_pf = (unsigned long long)(__atomic_exchange_n(&g_bg3_yield_cnt, 0, __ATOMIC_RELAXED) / (uint64_t)win_frames);
            unsigned long long f_pf = (unsigned long long)(__atomic_exchange_n(&g_bg3_futex_cnt, 0, __ATOMIC_RELAXED) / (uint64_t)win_frames);
            int gpu_pct = vk_read_adreno_gpu_busy();
            if (bg3_is_low_ram()) {
                uint64_t avail_mb = vk_read_mem_available_mb();
                LOGI("PERF fps=%.1f avg=%.1fms p95=%.1fms max=%.1fms pres=%.1fms pace=%.1fms acq=%.1fms wait=%.1fms slp=%.1fms sy=%llu fx=%llu gpu=%d%% memAvail=%lluMB frames=%llu",
                     fps, avg_ms, p95_ms, max_ms, pres_ms, pace_ms, acq_ms, wait_ms, slp_ms, y_pf, f_pf, gpu_pct, (unsigned long long)avail_mb, (unsigned long long)frames);
            } else {
                LOGI("PERF fps=%.1f avg=%.1fms p95=%.1fms max=%.1fms pres=%.1fms pace=%.1fms acq=%.1fms wait=%.1fms slp=%.1fms sy=%llu fx=%llu gpu=%d%% frames=%llu",
                     fps, avg_ms, p95_ms, max_ms, pres_ms, pace_ms, acq_ms, wait_ms, slp_ms, y_pf, f_pf, gpu_pct, (unsigned long long)frames);
            }
            win_start_ns = t_end;
            pres_acc_ns = 0;
            pace_acc_ns = 0;
            win_frames = 0;
        }
    }
    if (bg3_is_low_ram() && (frames % 180ULL) == 0ULL) {
        bg3_reclaim_memory(0);
    }
    if (frames <= 5) {
        LOGI("vkQueuePresentKHR frame=%llu res=%d", (unsigned long long)frames, (int)r);
    }
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

/* Ignore guest VkAllocationCallbacks in vkCreate* / vkDestroy* / vkAllocateMemory?
 * BG3 passes NULL for pAllocator in release builds; if non-NULL ever appears we can
 * wrap it, and for CreateInstance/CreateDevice/CreateSwapchain we already pass NULL. */

static uint64_t wrap_vk_symbol(const char *name, void *host_fn) {
    if (!name) return 0;

    /* Special overrides that work even if host_fn is NULL (like vkCreateXlibSurfaceKHR on Android!). */
    if (strcmp(name, "vkCreateXlibSurfaceKHR") == 0) {
        return bg3_register_trampoline_ctx("vk:vkCreateXlibSurfaceKHR", vk_custom_CreateXlibSurfaceKHR, host_fn);
    }
    if (strcmp(name, "vkGetPhysicalDeviceXlibPresentationSupportKHR") == 0) {
        return bg3_register_trampoline_ctx("vk:vkGetPhysicalDeviceXlibPresentationSupportKHR",
                                           vk_custom_GetPhysicalDeviceXlibPresentationSupportKHR, host_fn);
    }
    if (!host_fn) return 0;

    pthread_mutex_lock(&g_vk_lock);
    for (int i = 0; i < g_vk_sym_count; i++) {
        if (strcmp(g_vk_syms[i].name, name) == 0 && g_vk_syms[i].host_fn == host_fn) {
            uint64_t va = g_vk_syms[i].tramp_va;
            pthread_mutex_unlock(&g_vk_lock);
            return va;
        }
    }
    pthread_mutex_unlock(&g_vk_lock);

    char tname[128];
    snprintf(tname, sizeof(tname), "vk:%s", name);
    uint64_t va = 0;
    if (strcmp(name, "vkEnumerateInstanceExtensionProperties") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_EnumerateInstanceExtensionProperties, host_fn);
    } else if (strcmp(name, "vkEnumerateDeviceExtensionProperties") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_EnumerateDeviceExtensionProperties, host_fn);
    } else if (strcmp(name, "vkCreateInstance") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_CreateInstance, host_fn);
    } else if (strcmp(name, "vkCreateDevice") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_CreateDevice, host_fn);
    } else if (strcmp(name, "vkGetPhysicalDeviceSurfaceFormatsKHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_GetPhysicalDeviceSurfaceFormatsKHR, host_fn);
    } else if (strcmp(name, "vkGetPhysicalDeviceSurfaceFormats2KHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_GetPhysicalDeviceSurfaceFormats2KHR, host_fn);
    } else if (strcmp(name, "vkCreateSwapchainKHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_CreateSwapchainKHR, host_fn);
    } else if (strcmp(name, "vkDestroySwapchainKHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_DestroySwapchainKHR, host_fn);
    } else if (strcmp(name, "vkAcquireNextImageKHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_AcquireNextImageKHR, host_fn);
    } else if (strcmp(name, "vkAcquireNextImage2KHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_AcquireNextImage2KHR, host_fn);
    } else if (strcmp(name, "vkCreateImage") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_CreateImage, host_fn);
    } else if (vk_cvrs_mode() >= 3 && strcmp(name, "vkCreateBuffer") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_CreateBuffer, host_fn);
    } else if (strcmp(name, "vkGetPhysicalDeviceMemoryProperties") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_GetPhysicalDeviceMemoryProperties, host_fn);
    } else if (strcmp(name, "vkGetPhysicalDeviceMemoryProperties2") == 0 ||
               strcmp(name, "vkGetPhysicalDeviceMemoryProperties2KHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_GetPhysicalDeviceMemoryProperties2, host_fn);
    } else if (strcmp(name, "vkQueuePresentKHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_QueuePresentKHR, host_fn);
    } else if (strcmp(name, "vkCmdSetLineWidth") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_thunk_CmdSetLineWidth, host_fn);
    } else if (strcmp(name, "vkCmdSetDepthBias") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_thunk_CmdSetDepthBias, host_fn);
    } else if (strcmp(name, "vkCmdSetDepthBounds") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_thunk_CmdSetDepthBounds, host_fn);
    } else if (strcmp(name, "vkCmdSetBlendConstants") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_thunk_CmdSetBlendConstants, host_fn);
    } else if (strcmp(name, "vkCmdSetFragmentShadingRateKHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_thunk_CmdSetFragmentShadingRateKHR, host_fn);
    } else if ((vk_prof_enabled() || vk_no_zpre_enabled() || vk_vt_amort_enabled() || vk_cvrs_mode() > 0 || vk_fast_dither_enabled() || vk_fp16_mode() > 0) && strcmp(name, "vkCreateShaderModule") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_opt_CreateShaderModule, host_fn);
    } else if ((vk_prof_enabled() || vk_vt_amort_enabled() || vk_cvrs_mode() >= 3) && strcmp(name, "vkCreateComputePipelines") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_opt_CreateComputePipelines, host_fn);
    } else if ((vk_vrs_mode() > 0 || vk_no_zpre_enabled() || vk_prof_enabled() >= 2) && strcmp(name, "vkCreateGraphicsPipelines") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_opt_CreateGraphicsPipelines, host_fn);
    } else if ((vk_prof_enabled() || vk_cp_opt_active() || vk_no_zpre_enabled() || vk_vt_amort_enabled() || vk_cvrs_mode() >= 3) && strcmp(name, "vkCmdBindPipeline") == 0) {
        g_vkd_vkCmdBindPipeline = (VkFn3)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_opt_CmdBindPipeline_tramp, (const void *)vk_fast_CmdBindPipeline);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdBindPipeline);
    } else if (vk_hooks_active() && strcmp(name, "vkAllocateCommandBuffers") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_AllocateCommandBuffers, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCreateRenderPass") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CreateRenderPass, host_fn);
    } else if (vk_hooks_active() && (strcmp(name, "vkCreateRenderPass2") == 0 || strcmp(name, "vkCreateRenderPass2KHR") == 0)) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CreateRenderPass2, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCreateFramebuffer") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CreateFramebuffer, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdBeginRenderPass") == 0) {
        g_vkd_vkCmdBeginRenderPass = (VkFn3)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdBeginRenderPass_tramp, (const void *)vk_fast_CmdBeginRenderPass);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdBeginRenderPass);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdEndRenderPass") == 0) {
        g_vkd_vkCmdEndRenderPass = (VkFn1)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdEndRenderPass_tramp, (const void *)vk_fast_CmdEndRenderPass);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdEndRenderPass);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdBeginRenderPass2") == 0) {
        g_vkd_vkCmdBeginRenderPass2 = (PFN_vkCmdBeginRenderPass2)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdBeginRenderPass2_tramp, (const void *)vk_fast_CmdBeginRenderPass2);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdBeginRenderPass2);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdBeginRenderPass2KHR") == 0) {
        g_vkd_vkCmdBeginRenderPass2KHR = (PFN_vkCmdBeginRenderPass2)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdBeginRenderPass2KHR_tramp, (const void *)vk_fast_CmdBeginRenderPass2KHR);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdBeginRenderPass2KHR);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdEndRenderPass2") == 0) {
        g_vkd_vkCmdEndRenderPass2 = (PFN_vkCmdEndRenderPass2)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdEndRenderPass2_tramp, (const void *)vk_fast_CmdEndRenderPass2);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdEndRenderPass2);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdEndRenderPass2KHR") == 0) {
        g_vkd_vkCmdEndRenderPass2KHR = (PFN_vkCmdEndRenderPass2)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdEndRenderPass2KHR_tramp, (const void *)vk_fast_CmdEndRenderPass2KHR);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdEndRenderPass2KHR);
    } else if (vk_prof_enabled() && (strcmp(name, "vkCmdBeginRendering") == 0 || strcmp(name, "vkCmdBeginRenderingKHR") == 0)) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdBeginRendering, host_fn);
    } else if (vk_prof_enabled() && (strcmp(name, "vkCmdEndRendering") == 0 || strcmp(name, "vkCmdEndRenderingKHR") == 0)) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdEndRendering, host_fn);
    } else if ((vk_prof_enabled() || vk_half_fog_enabled() || vk_cp_opt_active() || vk_vt_amort_enabled() || vk_cvrs_mode() >= 3) && strcmp(name, "vkCmdDispatch") == 0) {
        g_vkd_vkCmdDispatch = (VkFn4)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdDispatch_tramp, (const void *)vk_fast_CmdDispatch);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdDispatch);
    } else if ((vk_prof_enabled() || vk_cp_opt_active() || vk_cvrs_mode() >= 3) && strcmp(name, "vkCmdDispatchIndirect") == 0) {
        g_vkd_vkCmdDispatchIndirect = (VkFn3)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdDispatchIndirect_tramp, (const void *)vk_fast_CmdDispatchIndirect);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdDispatchIndirect);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdDraw") == 0) {
        g_vkd_vkCmdDraw = (VkFn5)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdDraw_tramp, (const void *)vk_fast_CmdDraw);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdDraw);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdDrawIndexed") == 0) {
        g_vkd_vkCmdDrawIndexed = (VkFn6)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdDrawIndexed_tramp, (const void *)vk_fast_CmdDrawIndexed);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdDrawIndexed);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdDrawIndirect") == 0) {
        g_vkd_vkCmdDrawIndirect = (VkFn5)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdDrawIndirect_tramp, (const void *)vk_fast_CmdDrawIndirect);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdDrawIndirect);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdDrawIndexedIndirect") == 0) {
        g_vkd_vkCmdDrawIndexedIndirect = (VkFn5)host_fn;
        va = bg3_register_fast_trampoline(tname, vk_prof_CmdDrawIndexedIndirect_tramp, (const void *)vk_fast_CmdDrawIndexedIndirect);
        w64_jit_register_fast_sysv(va, (const void *)vk_fast_CmdDrawIndexedIndirect);
    } else if (vk_prof_enabled() && strcmp(name, "vkCmdPipelineBarrier") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdPipelineBarrier, host_fn);
    } else TRY_REG_VK_DIR(1, vkEndCommandBuffer)
    TRY_REG_VK_DIR(1, vkCmdEndRenderPass)
    TRY_REG_VK_DIR(1, vkCmdEndRendering)
    TRY_REG_VK_DIR(1, vkCmdEndRenderingKHR)
    TRY_REG_VK_DIR(2, vkBeginCommandBuffer)
    TRY_REG_VK_DIR(2, vkResetCommandBuffer)
    TRY_REG_VK_DIR(2, vkCmdBeginRendering)
    TRY_REG_VK_DIR(2, vkCmdBeginRenderingKHR)
    TRY_REG_VK_DIR(2, vkCmdNextSubpass)
    TRY_REG_VK_DIR(2, vkCmdPipelineBarrier2)
    TRY_REG_VK_DIR(2, vkCmdPipelineBarrier2KHR)
    TRY_REG_VK_DIR(2, vkGetFenceStatus)
    TRY_REG_VK_DIR(3, vkCmdBindPipeline)
    TRY_REG_VK_DIR(3, vkCmdBeginRenderPass)
    TRY_REG_VK_DIR(3, vkCmdDispatchIndirect)
    TRY_REG_VK_DIR(3, vkCmdExecuteCommands)
    TRY_REG_VK_DIR(3, vkCmdEndQuery)
    TRY_REG_VK_DIR(3, vkResetFences)
    TRY_REG_VK_DIR(3, vkCmdSetStencilReference)
    TRY_REG_VK_DIR(3, vkCmdSetStencilCompareMask)
    TRY_REG_VK_DIR(3, vkCmdSetStencilWriteMask)
    TRY_REG_VK_DIR(4, vkCmdBindIndexBuffer)
    TRY_REG_VK_DIR(4, vkCmdSetViewport)
    TRY_REG_VK_DIR(4, vkCmdSetScissor)
    TRY_REG_VK_DIR(4, vkCmdDispatch)
    TRY_REG_VK_DIR(4, vkCmdBeginQuery)
    TRY_REG_VK_DIR(4, vkCmdResetQueryPool)
    TRY_REG_VK_DIR(4, vkCmdWriteTimestamp)
    TRY_REG_VK_DIR(4, vkQueueSubmit)
    TRY_REG_VK_DIR(4, vkQueueSubmit2)
    TRY_REG_VK_DIR(4, vkQueueSubmit2KHR)
    TRY_REG_VK_DIR(5, vkCmdDraw)
    TRY_REG_VK_DIR(5, vkCmdDrawIndirect)
    TRY_REG_VK_DIR(5, vkCmdDrawIndexedIndirect)
    TRY_REG_VK_DIR(5, vkCmdBindVertexBuffers)
    TRY_REG_VK_DIR(5, vkCmdCopyBuffer)
    TRY_REG_VK_DIR(5, vkCmdFillBuffer)
    TRY_REG_VK_DIR(5, vkCmdUpdateBuffer)
    TRY_REG_VK_DIR(5, vkUpdateDescriptorSets)
    TRY_REG_VK_DIR(5, vkWaitForFences)
    TRY_REG_VK_DIR(6, vkCmdDrawIndexed)
    TRY_REG_VK_DIR(6, vkCmdPushConstants)
    TRY_REG_VK_DIR(6, vkCmdCopyBufferToImage)
    TRY_REG_VK_DIR(6, vkCmdCopyImageToBuffer)
    TRY_REG_VK_DIR(8, vkCmdBindDescriptorSets)
    TRY_REG_VK_DIR(10, vkCmdPipelineBarrier)
    if (strncmp(name, "vkCreate", 8) == 0 || strncmp(name, "vkAllocate", 10) == 0) {
        VkCheckedCtx *cc = (VkCheckedCtx *)calloc(1, sizeof(VkCheckedCtx));
        cc->fn = (VkGenericFn)host_fn;
        snprintf(cc->name, sizeof(cc->name), "%s", name);
        va = bg3_register_trampoline_ctx(tname, vk_checked_tramp, cc);
    } else {
        va = bg3_register_trampoline_ctx(tname, vk_generic_tramp, host_fn);
    }

    pthread_mutex_lock(&g_vk_lock);
    if (g_vk_sym_count < MAX_VK_SYMS) {
        snprintf(g_vk_syms[g_vk_sym_count].name, sizeof(g_vk_syms[g_vk_sym_count].name), "%s", name);
        g_vk_syms[g_vk_sym_count].host_fn = host_fn;
        g_vk_syms[g_vk_sym_count].tramp_va = va;
        g_vk_sym_count++;
    }
    pthread_mutex_unlock(&g_vk_lock);
    return va;
}

static int32_t shim_vkGetInstanceProcAddr(SeCpu *c) {
    VkInstance inst = (VkInstance)(uintptr_t)SYSV_ARG0(c);
    const char *name = (const char *)(uintptr_t)SYSV_ARG1(c);
    if (!name || !g_vk_gipa) return sysv_ret(c, 0);
    if (strcmp(name, "vkGetInstanceProcAddr") == 0) {
        return sysv_ret(c, bg3_vk_dlsym("vkGetInstanceProcAddr"));
    }
    if (strcmp(name, "vkGetDeviceProcAddr") == 0) {
        return sysv_ret(c, bg3_vk_dlsym("vkGetDeviceProcAddr"));
    }
    void *fn = (void *)g_vk_gipa(inst, name);
    uint64_t va = wrap_vk_symbol(name, fn);
    return sysv_ret(c, va);
}

static int32_t shim_vkGetDeviceProcAddr(SeCpu *c) {
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    const char *name = (const char *)(uintptr_t)SYSV_ARG1(c);
    if (!name || !g_vk_gdpa) return sysv_ret(c, 0);
    if (strcmp(name, "vkGetDeviceProcAddr") == 0) {
        return sysv_ret(c, bg3_vk_dlsym("vkGetDeviceProcAddr"));
    }
    void *fn = (void *)g_vk_gdpa(dev, name);
    uint64_t va = wrap_vk_symbol(name, fn);
    return sysv_ret(c, va);
}

static uint64_t g_va_gipa = 0;
static uint64_t g_va_gdpa = 0;

#ifdef __ANDROID__
extern void *bg3_vk_open_driver(void **outGipa, void **outGdpa);
#endif

void *bg3_vk_dlopen(void) {
    if (!g_vk_lib) {
#ifdef __ANDROID__
        void *gipa = NULL, *gdpa = NULL;
        g_vk_lib = bg3_vk_open_driver(&gipa, &gdpa);
        g_vk_gipa = (PFN_vkGetInstanceProcAddr)gipa;
        g_vk_gdpa = (PFN_vkGetDeviceProcAddr)gdpa;
        if (g_vk_lib) {
            LOGI("Loaded host Vulkan library=%p gipa=%p gdpa=%p", g_vk_lib, (void *)g_vk_gipa, (void *)g_vk_gdpa);
        } else {
            LOGE("bg3_vk_open_driver failed");
        }
#else
        g_vk_lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!g_vk_lib) g_vk_lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (g_vk_lib) {
            g_vk_gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_vk_lib, "vkGetInstanceProcAddr");
            g_vk_gdpa = (PFN_vkGetDeviceProcAddr)dlsym(g_vk_lib, "vkGetDeviceProcAddr");
            LOGI("Loaded host Vulkan library=%p gipa=%p gdpa=%p", g_vk_lib, (void *)g_vk_gipa, (void *)g_vk_gdpa);
        } else {
            LOGE("dlopen(libvulkan) failed: %s", dlerror());
        }
#endif
    }
    return g_vk_lib ? (void *)0x564B0001ULL : NULL;
}

uint64_t bg3_vk_dlsym(const char *name) {
    if (!name) return 0;
    if (!g_vk_lib) bg3_vk_dlopen();
    if (strcmp(name, "vkGetInstanceProcAddr") == 0) return g_va_gipa;
    if (strcmp(name, "vkGetDeviceProcAddr") == 0) return g_va_gdpa;
    void *fn = g_vk_gipa ? (void *)g_vk_gipa(g_vk_instance, name) : NULL;
    if (!fn && g_vk_lib) fn = dlsym(g_vk_lib, name);
    return wrap_vk_symbol(name, fn);
}

void bg3_register_vk_shims(void) {
    g_va_gipa = bg3_register_trampoline("vkGetInstanceProcAddr", shim_vkGetInstanceProcAddr);
    g_va_gdpa = bg3_register_trampoline("vkGetDeviceProcAddr", shim_vkGetDeviceProcAddr);
}
