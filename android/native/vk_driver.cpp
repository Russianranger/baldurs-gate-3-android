// Custom Vulkan driver loader via libadrenotools (BSD-2-Clause) with safe dlopen fallback.
// Supports:
//   - BG3_VK_DRIVER=custom (+ BG3_VK_DRIVER_DIR, BG3_VK_DRIVER_LIB, optional BG3_VK_DRIVER_NAME)
//   - BG3_VK_DRIVER=turnip (bundled libvulkan_turnip.so if present)
//   - BG3_VK_DRIVER=system (stock Android libvulkan.so)
//   - BG3_VK_DRIVER=auto   (System Vulkan by default; custom env overrides if explicitly set)
// Any custom driver load or adapter-probe failure falls back safely to System Vulkan.
#include <android/log.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vulkan/vulkan.h>
#ifdef BG3_ADRENOTOOLS
#include <adrenotools/driver.h>
#endif

static char g_vk_summary[384] = "Vulkan driver: System (default, path=libvulkan.so)";

extern "C" const char* bg3_vk_driver_summary(void) {
    return g_vk_summary;
}

static void recordSummary(const char* fmt, const char* a = "", const char* b = "", const char* c = "", const char* d = "") {
    std::snprintf(g_vk_summary, sizeof(g_vk_summary), fmt,
        a ? a : "", b ? b : "", c ? c : "", d ? d : "");
    __android_log_print(ANDROID_LOG_INFO, "BG3VK", "%s", g_vk_summary);
    const char* userDir = std::getenv("BG3_USER_DIR");
    if (userDir && *userDir) {
        std::string p(userDir);
        p += "/vk_driver_last.txt";
        FILE* f = std::fopen(p.c_str(), "w");
        if (f) {
            std::fprintf(f, "%s\n", g_vk_summary);
            std::fclose(f);
        }
        std::string rp(userDir);
        rp += "/runtime.log";
        FILE* rf = std::fopen(rp.c_str(), "a");
        if (rf) {
            std::fprintf(rf, "[vulkan] %s\n", g_vk_summary);
            std::fclose(rf);
        }
    }
}

static bool probeVulkanDriverHasAdapter(void* gipaRaw, std::string* outName = nullptr) {
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(gipaRaw);
    if (!gipa) return false;
    auto createInst = reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!createInst) return false;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (createInst(&ici, nullptr, &inst) != VK_SUCCESS || !inst) return false;
    auto enumDevs = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gipa(inst, "vkEnumeratePhysicalDevices"));
    auto getProps = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(gipa(inst, "vkGetPhysicalDeviceProperties"));
    auto destroyInst = reinterpret_cast<PFN_vkDestroyInstance>(gipa(inst, "vkDestroyInstance"));
    uint32_t count = 0;
    bool ok = enumDevs && enumDevs(inst, &count, nullptr) == VK_SUCCESS && count > 0;
    if (ok && outName && getProps) {
        VkPhysicalDevice dev = VK_NULL_HANDLE;
        uint32_t one = 1;
        if (enumDevs(inst, &one, &dev) == VK_SUCCESS && dev != VK_NULL_HANDLE) {
            VkPhysicalDeviceProperties props{};
            getProps(dev, &props);
            *outName = props.deviceName;
        }
    }
    if (destroyInst) destroyInst(inst, nullptr);
    return ok;
}

static void* openSystemVulkan(void** outGipa, void** outGdpa, std::string* outGpu) {
    void* h = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) return nullptr;
    void* gipa = dlsym(h, "vkGetInstanceProcAddr");
    void* gdpa = dlsym(h, "vkGetDeviceProcAddr");
    if (outGipa) *outGipa = gipa;
    if (outGdpa) *outGdpa = gdpa;
    if (gipa && outGpu) probeVulkanDriverHasAdapter(gipa, outGpu);
    return h;
}

static void* openCustomVulkanLib(const char* tempDir, const std::string& hooks,
                                 const std::string& drvDir, const std::string& drvLib,
                                 const std::string& fullPath, std::string* outLoader) {
    void* h = nullptr;
#ifdef BG3_ADRENOTOOLS
    if (!hooks.empty()) {
        h = adrenotools_open_libvulkan(RTLD_NOW, ADRENOTOOLS_DRIVER_CUSTOM,
            tempDir && *tempDir ? tempDir : nullptr, hooks.c_str(),
            drvDir.c_str(), drvLib.c_str(), nullptr, nullptr);
        if (h) {
            if (outLoader) *outLoader = "libadrenotools";
            return h;
        }
    }
#else
    (void)tempDir;
    (void)hooks;
    (void)drvDir;
    (void)drvLib;
#endif
    h = dlopen(fullPath.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h && outLoader) *outLoader = "dlopen";
    return h;
}

extern "C" void* bg3_vk_open_driver(void** outGipa, void** outGdpa) {
    if (outGipa) *outGipa = nullptr;
    if (outGdpa) *outGdpa = nullptr;

    Dl_info dli{};
    std::string hooks;
    if (dladdr(reinterpret_cast<const void*>(&bg3_vk_open_driver), &dli) && dli.dli_fname) {
        hooks = dli.dli_fname;
        auto slash = hooks.rfind('/');
        if (slash != std::string::npos) hooks.resize(slash + 1);
        else hooks.clear();
    }

    std::string tempDir;
    const char* cacheEnv = std::getenv("BG3_CACHE_DIR");
    const char* userEnv = std::getenv("BG3_USER_DIR");
    if (cacheEnv && *cacheEnv) tempDir = std::string(cacheEnv) + "/vk_tmp";
    else if (userEnv && *userEnv) tempDir = std::string(userEnv) + "/vk_tmp";
    if (!tempDir.empty()) mkdir(tempDir.c_str(), 0777);

    const char* mode = std::getenv("BG3_VK_DRIVER");
    if (!mode || !*mode) mode = "auto";
    const char* extDir = std::getenv("BG3_VK_DRIVER_DIR");
    const char* extLib = std::getenv("BG3_VK_DRIVER_LIB");
    const char* extName = std::getenv("BG3_VK_DRIVER_NAME");

    if (std::strcmp(mode, "system") == 0) {
        std::string gpu;
        void* sys = openSystemVulkan(outGipa, outGdpa, &gpu);
        recordSummary("Vulkan driver: System (selected, gpu='%s', path=libvulkan.so)", gpu.c_str());
        return sys;
    }

    std::string drvDir, drvLib, label;
    bool tryCustom = false;
    if (std::strcmp(mode, "custom") == 0) {
        if (extDir && *extDir && extLib && *extLib) {
            drvDir = extDir;
            drvLib = extLib;
            label = (extName && *extName) ? extName : drvLib;
            tryCustom = true;
        } else {
            std::string gpu;
            void* sys = openSystemVulkan(outGipa, outGdpa, &gpu);
            recordSummary("Vulkan driver: System fallback (custom mode selected but no driver imported, gpu='%s')", gpu.c_str());
            return sys;
        }
    } else if (std::strcmp(mode, "turnip") == 0) {
        std::string bundled = hooks + "libvulkan_turnip.so";
        if (!hooks.empty() && access(bundled.c_str(), R_OK) == 0) {
            drvDir = hooks;
            drvLib = "libvulkan_turnip.so";
            label = "Mesa Turnip (bundled)";
            tryCustom = true;
        } else {
            std::string gpu;
            void* sys = openSystemVulkan(outGipa, outGdpa, &gpu);
            recordSummary("Vulkan driver: System fallback (no bundled Turnip, gpu='%s', path=libvulkan.so)", gpu.c_str());
            return sys;
        }
    } else if (extDir && *extDir && extLib && *extLib) {
        drvDir = extDir;
        drvLib = extLib;
        label = (extName && *extName) ? extName : drvLib;
        tryCustom = true;
    }

    if (tryCustom) {
        if (!drvDir.empty() && drvDir.back() != '/') drvDir += '/';
        std::string fullPath = drvDir + drvLib;
        if (access(fullPath.c_str(), R_OK) != 0) {
            std::string gpu;
            void* sys = openSystemVulkan(outGipa, outGdpa, &gpu);
            recordSummary("Vulkan driver: System fallback (driver file missing: %s, gpu='%s')", fullPath.c_str(), gpu.c_str());
            return sys;
        }
        std::string loader;
        void* h = openCustomVulkanLib(tempDir.c_str(), hooks, drvDir, drvLib, fullPath, &loader);
        if (h) {
            void* gipa = dlsym(h, "vkGetInstanceProcAddr");
            if (!gipa) gipa = dlsym(h, "vk_icdGetInstanceProcAddr");
            void* gdpa = dlsym(h, "vkGetDeviceProcAddr");
            if (!gdpa && gipa) {
                auto fn = reinterpret_cast<PFN_vkGetInstanceProcAddr>(gipa);
                gdpa = reinterpret_cast<void*>(fn(VK_NULL_HANDLE, "vkGetDeviceProcAddr"));
            }
            std::string adapterName;
            if (gipa && probeVulkanDriverHasAdapter(gipa, &adapterName)) {
                if (outGipa) *outGipa = gipa;
                if (outGdpa) *outGdpa = gdpa;
                recordSummary("Vulkan driver: Custom '%s' (adapter='%s', loader=%s, path='%s')",
                    label.c_str(),
                    adapterName.empty() ? drvLib.c_str() : adapterName.c_str(),
                    loader.c_str(),
                    fullPath.c_str());
                return h;
            }
            dlclose(h);
            std::string gpu;
            void* sys = openSystemVulkan(outGipa, outGdpa, &gpu);
            recordSummary("Vulkan driver: System fallback (custom '%s' yielded 0 adapters, path='%s', gpu='%s')",
                label.c_str(), fullPath.c_str(), gpu.c_str());
            return sys;
        } else {
            const char* err = dlerror();
            std::string gpu;
            void* sys = openSystemVulkan(outGipa, outGdpa, &gpu);
            recordSummary("Vulkan driver: System fallback (custom '%s' load failed: %s, path='%s')",
                label.c_str(), err ? err : "unknown", fullPath.c_str());
            return sys;
        }
    }

    std::string gpu;
    void* sys = openSystemVulkan(outGipa, outGdpa, &gpu);
    recordSummary("Vulkan driver: System (auto, gpu='%s', path=libvulkan.so)", gpu.c_str());
    return sys;
}
