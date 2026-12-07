#define _GNU_SOURCE
#include "bg3_cpu.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if ((int32_t)r < 0 && !((int32_t)r == VK_ERROR_OUT_OF_POOL_MEMORY && strcmp(cc->name, "vkAllocateDescriptorSets") == 0)) {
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
#endif
    VkResult r = fn(dev, &ci, NULL, out_sc);
    LOGI("vkCreateSwapchainKHR (%ux%u fmt=%d imgs=%u pm=%d) -> %d",
         ci.imageExtent.width, ci.imageExtent.height, (int)ci.imageFormat,
         ci.minImageCount, (int)ci.presentMode, r);
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static int32_t vk_custom_AcquireNextImageKHR(SeCpu *c, void *ctx) {
    PFN_vkAcquireNextImageKHR fn = (PFN_vkAcquireNextImageKHR)ctx;
    VkResult r = fn((VkDevice)(uintptr_t)SYSV_ARG0(c),
                    (VkSwapchainKHR)(uintptr_t)SYSV_ARG1(c),
                    SYSV_ARG2(c),
                    (VkSemaphore)(uintptr_t)SYSV_ARG3(c),
                    (VkFence)(uintptr_t)SYSV_ARG4(c),
                    (uint32_t *)(uintptr_t)SYSV_ARG5(c));
    if (r == VK_SUBOPTIMAL_KHR) r = VK_SUCCESS;
    return sysv_ret(c, (uint64_t)(int64_t)r);
}

static int32_t vk_custom_AcquireNextImage2KHR(SeCpu *c, void *ctx) {
    PFN_vkAcquireNextImage2KHR fn = (PFN_vkAcquireNextImage2KHR)ctx;
    VkResult r = fn((VkDevice)(uintptr_t)SYSV_ARG0(c),
                    (const VkAcquireNextImageInfoKHR *)(uintptr_t)SYSV_ARG1(c),
                    (uint32_t *)(uintptr_t)SYSV_ARG2(c));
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

static int32_t vk_custom_QueuePresentKHR(SeCpu *c, void *ctx) {
    PFN_vkQueuePresentKHR fn = (PFN_vkQueuePresentKHR)ctx;
    VkResult r = fn((VkQueue)(uintptr_t)SYSV_ARG0(c),
                    (const VkPresentInfoKHR *)(uintptr_t)SYSV_ARG1(c));
    if (r == VK_SUBOPTIMAL_KHR) r = VK_SUCCESS;
    static uint64_t frames = 0;
    frames++;
    if (frames <= 5 || (frames % 60) == 0) {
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
    } else if (strncmp(name, "vkCreate", 8) == 0 || strncmp(name, "vkAllocate", 10) == 0 ||
               strcmp(name, "vkQueueSubmit") == 0 || strcmp(name, "vkQueueSubmit2") == 0) {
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
