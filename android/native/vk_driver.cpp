// Custom Vulkan driver loader via libadrenotools (BSD-2-Clause) with safe dlopen fallback.
// Supports:
//   - BG3_VK_DRIVER=custom (+ BG3_VK_DRIVER_DIR, BG3_VK_DRIVER_LIB, optional BG3_VK_DRIVER_NAME)
//   - BG3_VK_DRIVER=turnip (bundled libvulkan_turnip.so if present)
//   - BG3_VK_DRIVER=system (stock Android libvulkan.so)
//   - BG3_VK_DRIVER=auto   (Auto-select bundled Mesa Turnip on Adreno 6xx and legacy Vulkan <1.3
//                           Adreno 7xx such as Adreno 730 on Qualcomm 512.615; System Vulkan on
//                           Adreno 7xx >=1.3, Adreno 8xx, and Mali/Immortalis/Xclipse)
// Any custom driver load, hook fallback, or adapter-probe failure falls back safely to System Vulkan.
#include <android/log.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cctype>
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

static bool probeVulkanDriverHasAdapter(void* gipaRaw, std::string* outName = nullptr,
                                        uint32_t* outVendorId = nullptr,
                                        uint32_t* outApiVersion = nullptr,
                                        uint32_t* outDriverId = nullptr,
                                        std::string* outDriverName = nullptr) {
    if (outVendorId) *outVendorId = 0;
    if (outApiVersion) *outApiVersion = 0;
    if (outDriverId) *outDriverId = 0;
    if (outDriverName) outDriverName->clear();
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
    auto getProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa(inst, "vkGetPhysicalDeviceProperties2"));
    if (!getProps2) {
        getProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa(inst, "vkGetPhysicalDeviceProperties2KHR"));
    }
    auto destroyInst = reinterpret_cast<PFN_vkDestroyInstance>(gipa(inst, "vkDestroyInstance"));
    uint32_t count = 0;
    bool ok = enumDevs && enumDevs(inst, &count, nullptr) == VK_SUCCESS && count > 0;
    if (ok && getProps && (outName || outVendorId || outApiVersion || outDriverId || outDriverName)) {
        VkPhysicalDevice dev = VK_NULL_HANDLE;
        uint32_t one = 1;
        if (enumDevs(inst, &one, &dev) == VK_SUCCESS && dev != VK_NULL_HANDLE) {
            VkPhysicalDeviceProperties props{};
            getProps(dev, &props);
            if (outName) *outName = props.deviceName;
            if (outVendorId) *outVendorId = props.vendorID;
            if (outApiVersion) *outApiVersion = props.apiVersion;
            if (getProps2 && (outDriverId || outDriverName) &&
                props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
                VkPhysicalDeviceDriverProperties drvProps{};
                drvProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
                VkPhysicalDeviceProperties2 props2{};
                props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                props2.pNext = &drvProps;
                getProps2(dev, &props2);
                if (outDriverId) *outDriverId = static_cast<uint32_t>(drvProps.driverID);
                if (outDriverName && drvProps.driverName[0]) {
                    *outDriverName = drvProps.driverName;
                }
            }
        }
    }
    if (destroyInst) destroyInst(inst, nullptr);
    return ok;
}

static std::string readKgslModel() {
    FILE* fp = std::fopen("/sys/class/kgsl/kgsl-3d0/gpu_model", "r");
    if (!fp) return {};
    char buf[128]{};
    size_t n = std::fread(buf, 1, sizeof(buf) - 1, fp);
    std::fclose(fp);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) --n;
    return std::string(buf, n);
}

static std::string querySystemVulkanGpu(uint32_t* outVendorId, uint32_t* outApiVersion) {
    if (outVendorId) *outVendorId = 0;
    if (outApiVersion) *outApiVersion = 0;
    void* sysVk = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!sysVk) return {};
    void* gipa = dlsym(sysVk, "vkGetInstanceProcAddr");
    std::string name;
    if (gipa) probeVulkanDriverHasAdapter(gipa, &name, outVendorId, outApiVersion);
    dlclose(sysVk);
    return name;
}

static bool isTurnipAutoGpu(const std::string& raw, uint32_t vendorId, uint32_t sysApiVersion) {
    if (vendorId != 0 && vendorId != 0x5143) return false; // 0x5143 = Qualcomm
    std::string lower;
    lower.reserve(raw.size());
    for (char c : raw) lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    size_t pos = lower.find("adreno");
    if (pos == std::string::npos) return false;
    pos += 6;
    while (pos < lower.size() && !std::isdigit(static_cast<unsigned char>(lower[pos]))) ++pos;
    if (pos >= lower.size()) return false;
    if (lower[pos] == '6') return true; // Adreno 6xx: always Auto-Turnip
    /* Adreno 7xx shipping legacy Vulkan < 1.3 (e.g. Samsung Tab S8 / S22 Adreno 730 on Qualcomm
     * 512.615.98 Vulkan 1.1.128) suffers black 8x8 tile corruption on stock Qualcomm driver;
     * bundled Mesa Turnip provides Vulkan 1.4+ and clean rendering. Adreno 7xx >= 1.3 and 8xx
     * (e.g. Odin 3 Adreno 830) stay on System Vulkan. */
    if (lower[pos] == '7' && sysApiVersion > 0 && sysApiVersion < VK_MAKE_API_VERSION(0, 1, 3, 0))
        return true;
    return false;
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
    bool expectTurnip = false;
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
            expectTurnip = true;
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
    } else {
        /* auto mode: SELinux-safe two-stage GPU detection (kgsl + system Vulkan probe) */
        std::string bundled = hooks + "libvulkan_turnip.so";
        if (!hooks.empty() && access(bundled.c_str(), R_OK) == 0) {
            uint32_t vendorId = 0, sysApiVersion = 0;
            std::string detectedGpu = readKgslModel();
            std::string vkGpu = querySystemVulkanGpu(&vendorId, &sysApiVersion);
            if (detectedGpu.empty()) detectedGpu = vkGpu;
            if (isTurnipAutoGpu(detectedGpu, vendorId, sysApiVersion)) {
                drvDir = hooks;
                drvLib = "libvulkan_turnip.so";
                label = "Mesa Turnip (auto)";
                tryCustom = true;
                expectTurnip = true;
            }
        }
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
        bool looksLikeTurnip = expectTurnip;
        if (!looksLikeTurnip) {
            std::string hay = label + " " + drvLib;
            for (char& c : hay) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (hay.find("turnip") != std::string::npos || hay.find("freedreno") != std::string::npos ||
                hay.find("ad07xx") != std::string::npos || hay.find("ad06xx") != std::string::npos) {
                looksLikeTurnip = true;
            }
        }
        if (looksLikeTurnip) {
            /* Prevent Mesa Turnip barrier-cache hazard (VK_ERROR_DEVICE_LOST in Act 1 Nautiloid
             * on Adreno 730/740) without overriding an explicit user/debug TU_DEBUG setting. */
            setenv("TU_DEBUG", "flushall", 0);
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
            std::string drvName;
            uint32_t drvApiVersion = 0;
            uint32_t drvId = 0;
            if (gipa && probeVulkanDriverHasAdapter(gipa, &adapterName, nullptr, &drvApiVersion, &drvId, &drvName)) {
                if (expectTurnip) {
                    std::string lowerAdapter, lowerDrv;
                    lowerAdapter.reserve(adapterName.size());
                    for (char c : adapterName) lowerAdapter.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
                    lowerDrv.reserve(drvName.size());
                    for (char c : drvName) lowerDrv.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
                    /* Note: Mesa Turnip v26+ on Adreno 740 / Snapdragon G3x Gen 2 (FDA32) reports
                     * deviceName='Adreno (TM) 740' without the 'Turnip' prefix, while driverID is
                     * always VK_DRIVER_ID_MESA_TURNIP (18) and driverName is 'turnip'. */
                    bool isTurnip = (drvId == VK_DRIVER_ID_MESA_TURNIP) ||
                                    (lowerDrv.find("turnip") != std::string::npos) ||
                                    (lowerAdapter.find("turnip") != std::string::npos);
                    if (!isTurnip) {
                        dlclose(h);
                        std::string gpu;
                        void* sys = openSystemVulkan(outGipa, outGdpa, &gpu);
                        recordSummary("Vulkan driver: System fallback (Turnip hook fell back to '%s', drv='%s', gpu='%s')",
                            adapterName.empty() ? drvLib.c_str() : adapterName.c_str(),
                            drvName.empty() ? "?" : drvName.c_str(),
                            gpu.c_str());
                        return sys;
                    }
                }
                if (outGipa) *outGipa = gipa;
                if (outGdpa) *outGdpa = gdpa;
                char apiStr[64];
                std::snprintf(apiStr, sizeof(apiStr), "%u.%u.%u, drv=%s/%u",
                    VK_VERSION_MAJOR(drvApiVersion), VK_VERSION_MINOR(drvApiVersion), VK_VERSION_PATCH(drvApiVersion),
                    drvName.empty() ? "?" : drvName.c_str(), drvId);
                recordSummary("Vulkan driver: Custom '%s' (adapter='%s', api=%s, loader=%s)",
                    label.c_str(),
                    adapterName.empty() ? drvLib.c_str() : adapterName.c_str(),
                    apiStr,
                    loader.c_str());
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
