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

/* Filter problematic Adreno compute/subgroup extensions on Android so BG3 uses standard FP32 paths. */
static int is_blocked_dev_ext(const char *name) {
#ifdef __ANDROID__
    if (!name) return 1;
    if (strcmp(name, "VK_EXT_subgroup_size_control") == 0) return 1;
    if (strcmp(name, "VK_KHR_shader_float16_int8") == 0) return 1;
#else
    (void)name;
#endif
    return 0;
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
    for (uint32_t i = 0; i < in->enabledExtensionCount && ec < 128; i++) {
        const char *e = in->ppEnabledExtensionNames[i];
        int ok = !is_blocked_dev_ext(e) && (sup == NULL);
        if (!is_blocked_dev_ext(e) && sup != NULL) {
            for (uint32_t j = 0; j < sup_n; j++) {
                if (strcmp(sup[j].extensionName, e) == 0) { ok = 1; break; }
            }
        }
        if (ok) {
            exts[ec++] = e;
        } else {
            LOGW("vkCreateDevice: stripping unsupported ext %s", e);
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
    VkResult r = fn(dev, in, alloc, out_img);
    if (r < 0) {
        LOGW("vkCreateImage(%ux%u fmt=%d usage=0x%x flags=0x%x) -> %d",
             in->extent.width, in->extent.height, (int)in->format, in->usage, in->flags, (int)r);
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
