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
    uint8_t skip_draws;
    uint8_t in_zpre_rp;
    uint8_t skip_gpipe;
    uint8_t is_vt_cpipe;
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
} ProfShaderInfo;

typedef struct ProfRec {
    uint32_t slot;
    uint32_t draws;
    uint32_t kind; /* 1=RP, 2=DRP, 3=DISP, 4=DISPI */
    uint32_t a, b, c;
    char desc[64];
} ProfRec;

static int g_prof_on = -1;
static int g_vrs_mode = -1;     /* BG3_VRS: 0=off, 1=2x1, 2=2x2 (Android default=2 when supported) */
static int g_shad_mode = -1;    /* BG3_SHAD: 0=off, 1=staggered 2/4, 2=aggressive 3/3 (Android default=2) */
static int g_skip_vel = -1;     /* BG3_SKIP_VEL: 0=off (default=0 for FSR2/TAA safety), 1=skip 1080p velocity draws */
static int g_ubwc_opt = -1;     /* BG3_UBWC: 0=off, 1=G-Buffer UBWC + RO-depth DONT_CARE (Android default=1) */
static int g_vt_amort = -1;     /* BG3_VT_AMORT: 0=off, 1=amortize heavy VT feedback compute 1/3 frames (Android default=1) */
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
#ifdef __ANDROID__
        g_half_fog = (e && e[0]) ? atoi(e) : 1;
#else
        g_half_fog = (e && e[0] == '1') ? 1 : 0;
#endif
    }
    return g_half_fog;
}

static inline int vk_no_zpre_enabled(void) {
    if (g_no_zpre < 0) {
        const char *e = getenv("BG3_NO_ZPRE");
#ifdef __ANDROID__
        g_no_zpre = (e && e[0]) ? atoi(e) : 1;
#else
        g_no_zpre = (e && e[0] == '1') ? 1 : 0;
#endif
    }
    return g_no_zpre;
}

static inline int vk_vt_amort_enabled(void) {
    if (g_vt_amort < 0) {
        const char *e = getenv("BG3_VT_AMORT");
#ifdef __ANDROID__
        g_vt_amort = (e && e[0]) ? atoi(e) : 1;
#else
        g_vt_amort = (e && e[0] == '1') ? 1 : 0;
#endif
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
#ifdef __ANDROID__
        g_vrs_mode = (e && e[0]) ? atoi(e) : 2;
#else
        g_vrs_mode = (e && e[0]) ? atoi(e) : 0;
#endif
    }
    return g_vrs_mode;
}

static inline int vk_shad_mode(void) {
    if (g_shad_mode < 0) {
        const char *e = getenv("BG3_SHAD");
#ifdef __ANDROID__
        g_shad_mode = (e && e[0]) ? atoi(e) : 2;
#else
        g_shad_mode = (e && e[0]) ? atoi(e) : 0;
#endif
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
           vk_skip_vel_enabled() || vk_no_zpre_enabled() || vk_ubwc_enabled();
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

static int32_t vk_opt_CreateShaderModule(SeCpu *c, void *ctx) {
    PFN_vkCreateShaderModule fn = (PFN_vkCreateShaderModule)ctx;
    VkDevice dev = (VkDevice)(uintptr_t)SYSV_ARG0(c);
    const VkShaderModuleCreateInfo *in = (const VkShaderModuleCreateInfo *)(uintptr_t)SYSV_ARG1(c);
    const VkAllocationCallbacks *al = (const VkAllocationCallbacks *)(uintptr_t)SYSV_ARG2(c);
    VkShaderModule *out = (VkShaderModule *)(uintptr_t)SYSV_ARG3(c);
    VkResult r = fn(dev, in, al, out);
    if (r != VK_SUCCESS || !in || !in->pCode || in->codeSize < 20 || (in->codeSize & 3) != 0 || !out || !*out) {
        return sysv_ret(c, (uint64_t)(int64_t)r);
    }

    const uint32_t *words = in->pCode;
    uint32_t nwords = (uint32_t)(in->codeSize >> 2);
    if (words[0] != 0x07230203u) {
        return sysv_ret(c, (uint64_t)(int64_t)r);
    }
    ProfShaderInfo si;
    memset(&si, 0, sizeof(si));
    si.exec_model = 0xffffffffu;
    si.bytes = (uint32_t)in->codeSize;
    int in_fn = 0;
    int has_discard = 0;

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

    if (si.exec_model == 5 && (vk_prof_enabled() || vk_vt_amort_enabled())) {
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
    LOGI("VKPROF === FRAME GPU BREAKDOWN: sum=%.2fms valid=%u/%u rp=%llu drp=%llu draw=%llu drawIdx=%llu drawInd=%llu disp=%llu dispi=%llu bar=%llu ===",
         total_ms, valid, nrec,
         (unsigned long long)__atomic_exchange_n(&g_pf_rp, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_drp, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_draw, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_drawidx, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_drawind, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_disp, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_dispi, 0, __ATOMIC_RELAXED),
         (unsigned long long)__atomic_exchange_n(&g_pf_bar, 0, __ATOMIC_RELAXED));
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
    if (vk_ubwc_enabled() && ci && ci->attachmentCount > 0 && ci->attachmentCount <= 16 && ci->pAttachments && ci->pSubpasses) {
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
                    atts_mod[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                    atts_mod[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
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
    if (vk_ubwc_enabled() && ci && ci->attachmentCount > 0 && ci->attachmentCount <= 16 && ci->pAttachments && ci->pSubpasses) {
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
                    atts_mod[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                    atts_mod[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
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
                    if (no_zpre && !has_discard && cull != VK_CULL_MODE_NONE && zpre_skip_flags) {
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
                    if (no_zpre && !has_discard && cull != VK_CULL_MODE_NONE &&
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

static int32_t vk_opt_CmdBindPipeline(SeCpu *c, void *ctx) {
    PFN_vkCmdBindPipeline fn = (PFN_vkCmdBindPipeline)ctx;
    VkCommandBuffer cb = (VkCommandBuffer)(uintptr_t)SYSV_ARG0(c);
    VkPipelineBindPoint bp = (VkPipelineBindPoint)SYSV_ARG1(c);
    VkPipeline pipe = (VkPipeline)(uintptr_t)SYSV_ARG2(c);
    if (bp == VK_PIPELINE_BIND_POINT_COMPUTE && (vk_prof_enabled() || vk_cp_opt_active() || vk_vt_amort_enabled())) {
        ProfCBInfo *cbi = prof_find_cb((uint64_t)(uintptr_t)cb, 0);
        if (cbi) {
            if (vk_prof_enabled() || vk_cp_opt_active()) {
                cbi->cur_cpipe = prof_get_cpipe_id((uint64_t)(uintptr_t)pipe);
            }
            if (vk_vt_amort_enabled()) {
                cbi->is_vt_cpipe = (uint8_t)zpre_set_has(g_vt_amort_pipes, (uint64_t)(uintptr_t)pipe);
            }
        }
    } else if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS && vk_no_zpre_enabled()) {
        ProfCBInfo *cbi = prof_find_cb((uint64_t)(uintptr_t)cb, 0);
        if (cbi) cbi->skip_gpipe = (uint8_t)zpre_set_has(g_zpre_skip_pipes, (uint64_t)(uintptr_t)pipe);
    }
    fn(cb, bp, pipe);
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

    /* 1. Temporal Shadow Cascade & Point-Light Amortization */
    int sm = vk_shad_mode();
    if (sm > 0 && fidx >= 12 && att_cnt == 1) {
        if ((w == 1024 || w == 2048) && h == w && f0 == VK_FORMAT_D16_UNORM) {
            if (rpi->load_ops[0] == VK_ATTACHMENT_LOAD_OP_CLEAR && rpi->load_rp != 0) {
                uint32_t k = __atomic_fetch_add(&g_frame_shad_cs_idx, 1, __ATOMIC_RELAXED);
                int skip = 0;
                if (sm == 1) {
                    if (k == 1 && (fidx & 1ULL) != 0) skip = 1;
                    else if (k == 2 && (fidx & 3ULL) != 1) skip = 1;
                    else if (k >= 3 && (fidx & 3ULL) != 3) skip = 1;
                } else {
                    if (k == 1 && (fidx % 3ULL) != 0) skip = 1;
                    else if (k == 2 && (fidx % 3ULL) != 1) skip = 1;
                    else if (k >= 3 && (fidx % 3ULL) != 2) skip = 1;
                }
                if (skip) {
                    *bi_mod = *bi;
                    bi_mod->renderPass = (VkRenderPass)(uintptr_t)rpi->load_rp;
                    *bi_use = bi_mod;
                    if (cbi) cbi->skip_draws = 1;
                    return;
                }
            } else if (rpi->load_ops[0] == VK_ATTACHMENT_LOAD_OP_LOAD) {
                uint32_t k = __atomic_fetch_add(&g_frame_shad_ls_idx, 1, __ATOMIC_RELAXED);
                int skip = (sm >= 2) ? (((fidx + k) % 3ULL) != 0) : (((fidx + k) & 1ULL) != 0);
                if (skip) {
                    if (cbi) cbi->skip_draws = 1;
                    return;
                }
            }
        } else if (w <= 512 && h == w && f0 == VK_FORMAT_D32_SFLOAT &&
                   rpi->load_ops[0] == VK_ATTACHMENT_LOAD_OP_CLEAR && rpi->load_rp != 0) {
            /* Point-light shadow maps (128x128 / 256x256 / 512x512 D32_SFLOAT): stagger updates */
            uint32_t k = __atomic_fetch_add(&g_frame_shad_pt_idx, 1, __ATOMIC_RELAXED);
            int skip = (sm >= 2) ? (((fidx + k) % 3ULL) != 0) : (((fidx + k) & 1ULL) != 0);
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

    /* 2b. Skip opaque Depth Prepass draws on Adreno LRZ (keep alpha-test/double-sided foliage!) */
    if (vk_no_zpre_enabled() && fidx >= 12 && w >= 1280 && h >= 720 &&
        att_cnt == 1 && f0 == VK_FORMAT_D24_UNORM_S8_UINT &&
        rpi->load_ops[0] == VK_ATTACHMENT_LOAD_OP_LOAD) {
        if (cbi) cbi->in_zpre_rp = 1;
        return;
    }

    /* 3. Selective Hardware VRS on heavy 1080p color passes (keep Depth & UI at 1x1!) */
    int vrs = vk_vrs_mode();
    if (vrs > 0 && g_vrs_cmd && w >= 1280 && h >= 720) {
        uint32_t vh = (vrs >= 2) ? 2 : 1;
        if (att_cnt >= 4 && df == VK_FORMAT_D24_UNORM_S8_UINT) {
            /* G-Buffer pass (6 attachments, 674 draws): huge ALU/bandwidth win, edges stay 1080p */
            out_vrs->width = 2; out_vrs->height = vh;
        } else if (att_cnt == 2 && f0 == VK_FORMAT_R16G16_SFLOAT && df == VK_FORMAT_D24_UNORM_S8_UINT) {
            /* Velocity pass */
            out_vrs->width = 2; out_vrs->height = 2;
        } else if (f0 == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            /* Transparents / particles / HDR post passes */
            out_vrs->width = 2; out_vrs->height = vh;
        } else if (vrs >= 2 && att_cnt == 1 && f0 == VK_FORMAT_R8_UNORM) {
            /* Screen-space shadow/AO mask */
            out_vrs->width = 2; out_vrs->height = 2;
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

static int32_t vk_prof_CmdBeginRenderPass(SeCpu *c, void *ctx) {
    PFN_vkCmdBeginRenderPass fn = (PFN_vkCmdBeginRenderPass)ctx;
    VkCommandBuffer cb = (VkCommandBuffer)(uintptr_t)SYSV_ARG0(c);
    const VkRenderPassBeginInfo *bi = (const VkRenderPassBeginInfo *)(uintptr_t)SYSV_ARG1(c);
    VkSubpassContents sc = (VkSubpassContents)SYSV_ARG2(c);
    ProfCBInfo *cbi = prof_find_cb((uint64_t)(uintptr_t)cb, 1);
    ProfRPInfo rpi;
    memset(&rpi, 0, sizeof(rpi));
    int has_rp = bi ? prof_lookup_rp((uint64_t)(uintptr_t)bi->renderPass, &rpi) : 0;

    VkRenderPassBeginInfo bi_mod;
    const VkRenderPassBeginInfo *bi_use = bi;
    VkExtent2D vrs_size = {1, 1};
    vk_opt_apply_rp_policies(cb, bi, &bi_mod, &bi_use, cbi, has_rp, &rpi, &vrs_size);

    if (__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1) {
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
    fn(cb, bi_use, sc);
    if (g_vrs_cmd && sc == VK_SUBPASS_CONTENTS_INLINE) {
        VkFragmentShadingRateCombinerOpKHR ops[2] = {
            VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
            VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR
        };
        g_vrs_cmd(cb, &vrs_size, ops);
    }
    return sysv_ret_void(c);
}

static int32_t vk_prof_CmdEndRenderPass(SeCpu *c, void *ctx) {
    PFN_vkCmdEndRenderPass fn = (PFN_vkCmdEndRenderPass)ctx;
    VkCommandBuffer cb = (VkCommandBuffer)(uintptr_t)SYSV_ARG0(c);
    fn(cb);
    ProfCBInfo *cbi = prof_find_cb((uint64_t)(uintptr_t)cb, 0);
    if (cbi) {
        cbi->skip_draws = 0;
        cbi->in_zpre_rp = 0;
        if (cbi->open_rec >= 0 && g_prof_cmd_ts && g_prof_pool) {
            int rec = cbi->open_rec;
            cbi->open_rec = -1;
            g_prof_recs[rec].draws = cbi->cur_draws;
            g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_prof_pool, g_prof_recs[rec].slot + 1);
        }
    }
    return sysv_ret_void(c);
}

static int32_t vk_prof_CmdBeginRenderPass2(SeCpu *c, void *ctx) {
    PFN_vkCmdBeginRenderPass2 fn = (PFN_vkCmdBeginRenderPass2)ctx;
    VkCommandBuffer cb = (VkCommandBuffer)(uintptr_t)SYSV_ARG0(c);
    const VkRenderPassBeginInfo *bi = (const VkRenderPassBeginInfo *)(uintptr_t)SYSV_ARG1(c);
    const VkSubpassBeginInfo *sbi = (const VkSubpassBeginInfo *)(uintptr_t)SYSV_ARG2(c);
    ProfCBInfo *cbi = prof_find_cb((uint64_t)(uintptr_t)cb, 1);
    ProfRPInfo rpi;
    memset(&rpi, 0, sizeof(rpi));
    int has_rp = bi ? prof_lookup_rp((uint64_t)(uintptr_t)bi->renderPass, &rpi) : 0;

    VkRenderPassBeginInfo bi_mod;
    const VkRenderPassBeginInfo *bi_use = bi;
    VkExtent2D vrs_size = {1, 1};
    vk_opt_apply_rp_policies(cb, bi, &bi_mod, &bi_use, cbi, has_rp, &rpi, &vrs_size);

    if (__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1) {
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
    return sysv_ret_void(c);
}

static int32_t vk_prof_CmdEndRenderPass2(SeCpu *c, void *ctx) {
    PFN_vkCmdEndRenderPass2 fn = (PFN_vkCmdEndRenderPass2)ctx;
    VkCommandBuffer cb = (VkCommandBuffer)(uintptr_t)SYSV_ARG0(c);
    const VkSubpassEndInfo *sei = (const VkSubpassEndInfo *)(uintptr_t)SYSV_ARG1(c);
    fn(cb, sei);
    ProfCBInfo *cbi = prof_find_cb((uint64_t)(uintptr_t)cb, 0);
    if (cbi) {
        cbi->skip_draws = 0;
        cbi->in_zpre_rp = 0;
        if (cbi->open_rec >= 0 && g_prof_cmd_ts && g_prof_pool) {
            int rec = cbi->open_rec;
            cbi->open_rec = -1;
            g_prof_recs[rec].draws = cbi->cur_draws;
            g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_prof_pool, g_prof_recs[rec].slot + 1);
        }
    }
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

static int32_t vk_prof_CmdDispatch(SeCpu *c, void *ctx) {
    PFN_vkCmdDispatch fn = (PFN_vkCmdDispatch)ctx;
    VkCommandBuffer cb = (VkCommandBuffer)(uintptr_t)SYSV_ARG0(c);
    uint32_t gx = (uint32_t)SYSV_ARG1(c), gy = (uint32_t)SYSV_ARG2(c), gz = (uint32_t)SYSV_ARG3(c);
    ProfCBInfo *cbi = prof_find_cb((uint64_t)(uintptr_t)cb, 0);
    uint64_t fidx = __atomic_load_n(&g_frame_idx, __ATOMIC_RELAXED);
    if (fidx >= 12) {
        if (vk_half_fog_enabled() && ((gx == 20 && gy == 12 && gz == 32) || (gx == 7 && gy == 4 && gz == 12))) {
            if ((fidx & 1ULL) != 0) return sysv_ret_void(c);
        }
        if (vk_vt_amort_enabled() && cbi && cbi->is_vt_cpipe && gx >= 80 && gy >= 45 && gz == 1) {
            if ((fidx % 3ULL) != 0) return sysv_ret_void(c);
        }
        if (cbi && cbi->cur_cpipe && vk_cp_opt_active()) {
            if (vk_cp_in_list(cbi->cur_cpipe, g_skip_cp, g_skip_cp_cnt)) return sysv_ret_void(c);
            if ((fidx & 1ULL) != 0 && vk_cp_in_list(cbi->cur_cpipe, g_half_cp, g_half_cp_cnt)) return sysv_ret_void(c);
        }
    }
    int rec = -1;
    if (__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1) {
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
    fn(cb, gx, gy, gz);
    if (rec >= 0 && g_prof_cmd_ts && g_prof_pool) {
        g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_prof_pool, g_prof_recs[rec].slot + 1);
    }
    return sysv_ret_void(c);
}

static int32_t vk_prof_CmdDispatchIndirect(SeCpu *c, void *ctx) {
    PFN_vkCmdDispatchIndirect fn = (PFN_vkCmdDispatchIndirect)ctx;
    VkCommandBuffer cb = (VkCommandBuffer)(uintptr_t)SYSV_ARG0(c);
    VkBuffer buf = (VkBuffer)(uintptr_t)SYSV_ARG1(c);
    VkDeviceSize off = (VkDeviceSize)SYSV_ARG2(c);
    ProfCBInfo *cbi = prof_find_cb((uint64_t)(uintptr_t)cb, 0);
    uint64_t fidx = __atomic_load_n(&g_frame_idx, __ATOMIC_RELAXED);
    if (fidx >= 12 && cbi && cbi->cur_cpipe && vk_cp_opt_active()) {
        if (vk_cp_in_list(cbi->cur_cpipe, g_skip_cp, g_skip_cp_cnt)) return sysv_ret_void(c);
        if ((fidx & 1ULL) != 0 && vk_cp_in_list(cbi->cur_cpipe, g_half_cp, g_half_cp_cnt)) return sysv_ret_void(c);
    }
    int rec = -1;
    if (__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1) {
        __atomic_fetch_add(&g_pf_dispi, 1, __ATOMIC_RELAXED);
        if (cbi && cbi->level == 0 && cbi->open_rec < 0 && g_prof_cmd_ts && g_prof_pool) {
            char desc[64];
            snprintf(desc, sizeof(desc), "DISPI p=%u", cbi->cur_cpipe);
            uint32_t slot = 0;
            rec = prof_alloc_rec(4, desc, &slot);
            if (rec >= 0) g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_prof_pool, slot);
        }
    }
    fn(cb, buf, off);
    if (rec >= 0 && g_prof_cmd_ts && g_prof_pool) {
        g_prof_cmd_ts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_prof_pool, g_prof_recs[rec].slot + 1);
    }
    return sysv_ret_void(c);
}

static int32_t vk_prof_CmdDraw(SeCpu *c, void *ctx) {
    ProfCBInfo *cbi = prof_find_cb(SYSV_ARG0(c), 0);
    if (cbi && (cbi->skip_draws || (cbi->in_zpre_rp && cbi->skip_gpipe))) return sysv_ret_void(c);
    if (__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1) {
        __atomic_fetch_add(&g_pf_draw, 1, __ATOMIC_RELAXED);
        if (cbi) cbi->cur_draws++;
    }
    return sysv_ret(c, ((VkFn5)ctx)(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c), SYSV_ARG4(c)));
}

static int32_t vk_prof_CmdDrawIndexed(SeCpu *c, void *ctx) {
    ProfCBInfo *cbi = prof_find_cb(SYSV_ARG0(c), 0);
    if (cbi && (cbi->skip_draws || (cbi->in_zpre_rp && cbi->skip_gpipe))) return sysv_ret_void(c);
    if (__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1) {
        __atomic_fetch_add(&g_pf_drawidx, 1, __ATOMIC_RELAXED);
        if (cbi) cbi->cur_draws++;
    }
    return sysv_ret(c, ((VkFn6)ctx)(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c), SYSV_ARG4(c), SYSV_ARG5(c)));
}

static int32_t vk_prof_CmdDrawIndirect(SeCpu *c, void *ctx) {
    ProfCBInfo *cbi = prof_find_cb(SYSV_ARG0(c), 0);
    if (cbi && (cbi->skip_draws || (cbi->in_zpre_rp && cbi->skip_gpipe))) return sysv_ret_void(c);
    return sysv_ret(c, ((VkFn5)ctx)(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c), SYSV_ARG4(c)));
}

static int32_t vk_prof_CmdDrawIndexedIndirect(SeCpu *c, void *ctx) {
    ProfCBInfo *cbi = prof_find_cb(SYSV_ARG0(c), 0);
    if (cbi && (cbi->skip_draws || (cbi->in_zpre_rp && cbi->skip_gpipe))) return sysv_ret_void(c);
    if (__atomic_load_n(&g_prof_state, __ATOMIC_ACQUIRE) == 1) {
        __atomic_fetch_add(&g_pf_drawind, 1, __ATOMIC_RELAXED);
        if (cbi) cbi->cur_draws++;
    }
    return sysv_ret(c, ((VkFn5)ctx)(SYSV_ARG0(c), SYSV_ARG1(c), SYSV_ARG2(c), SYSV_ARG3(c), SYSV_ARG4(c)));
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
    if (r == VK_SUCCESS) {
        g_vk_phys_dev = pd;
        if (vrs_injected && *out_dev) {
            g_vrs_cmd = (PFN_vkCmdSetFragmentShadingRateKHR)g_vk_gdpa(*out_dev, "vkCmdSetFragmentShadingRateKHR");
            LOGI("VKOPT active: vrs=%d cmd=%p shad=%d zpre=%d ubwc=%d fog=%d vt=%d vel=%d",
                 vk_vrs_mode(), (void *)g_vrs_cmd, vk_shad_mode(), vk_no_zpre_enabled(),
                 vk_ubwc_enabled(), vk_half_fog_enabled(), vk_vt_amort_enabled(), vk_skip_vel_enabled());
        } else if (vk_hooks_active() || vk_ubwc_enabled()) {
            LOGI("VKOPT active: vrs=0 shad=%d zpre=%d ubwc=%d fog=%d vt=%d vel=%d",
                 vk_shad_mode(), vk_no_zpre_enabled(), vk_ubwc_enabled(),
                 vk_half_fog_enabled(), vk_vt_amort_enabled(), vk_skip_vel_enabled());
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
                if (pm_env && strcmp(pm_env, "mailbox") == 0 && has_mailbox) {
                    ci.presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
                    if (ci.minImageCount < 3) ci.minImageCount = 3;
                } else if (pm_env && strcmp(pm_env, "immediate") == 0 && has_immediate) {
                    ci.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
                } else if (pm_env && strcmp(pm_env, "fifo") == 0) {
                    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
                }
                LOGI("Swapchain presentModes=[%s] game_req=%d selected=%d", mbuf, (int)req_pm, (int)ci.presentMode);
            }
        }
    }
#endif
    VkResult r = fn(dev, &ci, NULL, out_sc);
    LOGI("vkCreateSwapchainKHR (%ux%u fmt=%d imgs=%u pm=%d) -> %d",
         ci.imageExtent.width, ci.imageExtent.height, (int)ci.imageFormat,
         ci.minImageCount, (int)ci.presentMode, r);
    return sysv_ret(c, (uint64_t)(int64_t)r);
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

/* Cap reported unified device memory to 6 GiB on Android so BG3's VMA / VirtualTexture /
 * streaming pools stay comfortably inside Android lmkd's foreground process ceiling. */
static void clamp_vk_mem_props(VkPhysicalDeviceMemoryProperties *props) {
#ifdef __ANDROID__
    if (!props) return;
    const VkDeviceSize kMaxHeap = 6ULL * 1024 * 1024 * 1024;
    for (uint32_t i = 0; i < props->memoryHeapCount && i < VK_MAX_MEMORY_HEAPS; i++) {
        if (props->memoryHeaps[i].size > kMaxHeap) {
            props->memoryHeaps[i].size = kMaxHeap;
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
        /* Also clamp VkPhysicalDeviceMemoryBudgetPropertiesEXT if chained in pNext. */
        const VkDeviceSize kMaxBudget = 5ULL * 1024 * 1024 * 1024;
        for (VkBaseOutStructure *s = (VkBaseOutStructure *)props2->pNext; s; s = s->pNext) {
            if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
                VkPhysicalDeviceMemoryBudgetPropertiesEXT *b = (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)s;
                for (uint32_t i = 0; i < VK_MAX_MEMORY_HEAPS; i++) {
                    if (b->heapBudget[i] > kMaxBudget) b->heapBudget[i] = kMaxBudget;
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
    VkResult r = fn((VkQueue)(uintptr_t)SYSV_ARG0(c),
                    (const VkPresentInfoKHR *)(uintptr_t)SYSV_ARG1(c));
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
            LOGI("Host 60-FPS kernel-sleep pacer enabled: cap=%d (period=%.2fms)",
                 cap, (double)pace_period_ns / 1e6);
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
            LOGI("PERF fps=%.1f avg=%.1fms p95=%.1fms max=%.1fms pres=%.1fms pace=%.1fms acq=%.1fms wait=%.1fms slp=%.1fms sy=%llu fx=%llu gpu=%d%% frames=%llu",
                 fps, avg_ms, p95_ms, max_ms, pres_ms, pace_ms, acq_ms, wait_ms, slp_ms, y_pf, f_pf, gpu_pct, (unsigned long long)frames);
            win_start_ns = t_end;
            pres_acc_ns = 0;
            pace_acc_ns = 0;
            win_frames = 0;
        }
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
    } else if (strcmp(name, "vkCreateSwapchainKHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_CreateSwapchainKHR, host_fn);
    } else if (strcmp(name, "vkAcquireNextImageKHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_AcquireNextImageKHR, host_fn);
    } else if (strcmp(name, "vkAcquireNextImage2KHR") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_AcquireNextImage2KHR, host_fn);
    } else if (strcmp(name, "vkCreateImage") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_custom_CreateImage, host_fn);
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
    } else if ((vk_prof_enabled() || vk_no_zpre_enabled() || vk_vt_amort_enabled()) && strcmp(name, "vkCreateShaderModule") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_opt_CreateShaderModule, host_fn);
    } else if ((vk_prof_enabled() || vk_vt_amort_enabled()) && strcmp(name, "vkCreateComputePipelines") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_opt_CreateComputePipelines, host_fn);
    } else if ((vk_vrs_mode() > 0 || vk_no_zpre_enabled() || vk_prof_enabled() >= 2) && strcmp(name, "vkCreateGraphicsPipelines") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_opt_CreateGraphicsPipelines, host_fn);
    } else if ((vk_prof_enabled() || vk_cp_opt_active() || vk_no_zpre_enabled() || vk_vt_amort_enabled()) && strcmp(name, "vkCmdBindPipeline") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_opt_CmdBindPipeline, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkAllocateCommandBuffers") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_AllocateCommandBuffers, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCreateRenderPass") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CreateRenderPass, host_fn);
    } else if (vk_hooks_active() && (strcmp(name, "vkCreateRenderPass2") == 0 || strcmp(name, "vkCreateRenderPass2KHR") == 0)) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CreateRenderPass2, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCreateFramebuffer") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CreateFramebuffer, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdBeginRenderPass") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdBeginRenderPass, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdEndRenderPass") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdEndRenderPass, host_fn);
    } else if (vk_hooks_active() && (strcmp(name, "vkCmdBeginRenderPass2") == 0 || strcmp(name, "vkCmdBeginRenderPass2KHR") == 0)) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdBeginRenderPass2, host_fn);
    } else if (vk_hooks_active() && (strcmp(name, "vkCmdEndRenderPass2") == 0 || strcmp(name, "vkCmdEndRenderPass2KHR") == 0)) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdEndRenderPass2, host_fn);
    } else if (vk_prof_enabled() && (strcmp(name, "vkCmdBeginRendering") == 0 || strcmp(name, "vkCmdBeginRenderingKHR") == 0)) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdBeginRendering, host_fn);
    } else if (vk_prof_enabled() && (strcmp(name, "vkCmdEndRendering") == 0 || strcmp(name, "vkCmdEndRenderingKHR") == 0)) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdEndRendering, host_fn);
    } else if ((vk_prof_enabled() || vk_half_fog_enabled() || vk_cp_opt_active() || vk_vt_amort_enabled()) && strcmp(name, "vkCmdDispatch") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdDispatch, host_fn);
    } else if ((vk_prof_enabled() || vk_cp_opt_active()) && strcmp(name, "vkCmdDispatchIndirect") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdDispatchIndirect, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdDraw") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdDraw, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdDrawIndexed") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdDrawIndexed, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdDrawIndirect") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdDrawIndirect, host_fn);
    } else if (vk_hooks_active() && strcmp(name, "vkCmdDrawIndexedIndirect") == 0) {
        va = bg3_register_trampoline_ctx(tname, vk_prof_CmdDrawIndexedIndirect, host_fn);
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
