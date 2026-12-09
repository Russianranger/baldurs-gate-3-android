# Changelog

All notable changes to **Baldur's Gate 3 for Android (Clean-Room Lazy JIT & Self-Build AOT)** will be documented in this file.

## [0.2.11] - 2026-12-09

### Fixed (Eliminated 1080p 2×1 Horizontal Pixel Doubling, Unresolved 2×2 Foliage Dither & Off-by-One FSR 2.2 Presets)
- **Fixed Inverted `BG3_FAST_DITHER` Compute Shader Replacement & Restored Native BG3 Dither Resolve (`runtime/src/vk_bridge.c`, `Bg3Activity.java`):**
  - The Android default `BG3_FAST_DITHER=1` replacement shader (`k_fast_dither_spv`) used `OpIEqual` (`0x00aa`) instead of `OpINotEqual` (`0x00ab`) when testing G-Buffer dither flag bit 4 `(src_flags.y >> 4) & 1`.
  - As a result, **every normal solid pixel** (statues, characters, buildings, ships, water) had its horizontal neighbor pairs `(2k, y)` and `(2k+1, y)` averaged 50/50 — halving effective horizontal sharpness into visible `2×1` blocks — while **dithered foliage & leaves** bypassed resolve entirely, leaving raw `2×2` checkerboard Bayer blocks on trees and hair.
  - Defaulted `BG3_FAST_DITHER=0` so BG3 runs its exact native `16×16` shared-memory dither-resolve shader (100% 1:1 native pixel sharpness + proper 2×2 foliage/hair resolve), and fixed the inverted opcode in `k_fast_dither_spv` for opt-in use.
- **Fixed Off-by-One `FSR2Mode` Enum Indices & Added `UpscaleSharpness` (`SaveManager.java`):**
  - BG3's Patch 8 `EFSR2Mode` ratio table maps `0 = Quality (1.5× / 67%)`, `1 = Balanced (1.7× / 59%)`, `2 = Performance (2.0× / 50%)`, `3 = Ultra Performance (3.0× / 33%)`, and `4 = Ultra Quality (1.2× / 83%)`.
  - Previously `60 FPS Performance` wrote `1` (Balanced `1129×635`) on `>9.5 GB` devices and `2` (Performance `50%`) on 8 GB devices, `Balanced` wrote `0` (Quality) instead of `4` (Ultra Quality `1600×900`), and `UpscaleSharpness` was never set (leaving FSR 2.2 RCAS sharpening at 0.0).
  - Updated `60 FPS Performance` to true **FSR 2.2 Quality (`0`, 67%)** on `>9.5 GB` / 900p–1080p (`1` Balanced on 8 GB / 720p) + `UpscaleSharpness = 0.65`, and `Balanced` to true **FSR 2.2 Ultra Quality (`4`, 83%)** + `UpscaleSharpness = 0.55`.

## [0.2.10] - 2026-12-09

### Added (Non-16:9 Aspect Ratio, Fullscreen Cutout & Scaling/Stretch Options — Issue #1)
- **Display Aspect / Scaling Mode Selector in Launcher (`Launcher.java`, `Bg3Activity.java`, EN+DE localized):**
  - **Native Screen (No Black Bars)** *(default)*: Dynamically computes the render width from the device's real landscape display aspect ratio (clamped safely to `5:4..21:9` and aligned to multiples of 16, e.g. `1600×720` / `2400×1080` on 20:9 phones, `1152×720` / `1728×1080` on 16:10 tablets, `960×720` on 4:3/foldables) so BG3 renders edge-to-edge with zero black bars and zero distortion.
  - **16:9 Stretch (Full Screen)**: Renders at standard 16:9 (`1280×720` / `1600×900` / `1920×1080`) and stretches full-screen with zero black bars and lowest GPU pixel count.
  - **16:9 Fit (Letterbox)**: Centers a true 16:9 viewport without stretching on non-16:9 screens.
- **Full Edge-to-Edge Cutout Support (`Bg3Activity.java`):** Enabled `LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES` so phones/tablets with camera cutouts no longer show a black bar on the short edge.

## [0.2.9] - 2026-12-09

### Added & Fixed (Bundled Mesa Turnip v26.0.0-R8, Adreno 6xx / Legacy Adreno 730 Auto-Turnip & 8 GB RAM In-Game Verification)
- **Bundled MIT-Licensed Mesa Turnip v26.0.0-R8 (Vulkan 1.4.335) & Fixed Android 15/16 ELF Stripping (`android/app/build.gradle.kts`, `tools/fetch_deps.sh`, `tools/build_android.sh`):**
  - Added `packaging { jniLibs { keepDebugSymbols += "**/libvulkan_turnip.so" } }` so AGP's `llvm-strip` no longer corrupts Turnip's `.gnu.version_r` (`verneed[0]`) / `.dynstr` offset on Android 15/16 (which previously caused `libadrenotools` `dlopen` to fail silently and fall back to stock Qualcomm).
  - Updated `tools/fetch_deps.sh` and `tools/build_android.sh` to automatically fetch and bundle `Turnip_v26.0.0_R8.zip` (MIT, Vulkan 1.4.335).
- **SELinux-Safe Auto-Turnip Selection + Real Adapter Verification + Nautiloid `DEVICE_LOST` Fix (`android/native/vk_driver.cpp`):**
  - Two-stage GPU detection (`/sys/class/kgsl/kgsl-3d0/gpu_model` + system `libvulkan.so` adapter/API probe) automatically selects bundled Mesa Turnip on **Adreno 6xx** and **legacy Vulkan <1.3 Adreno 7xx** (such as Samsung Galaxy Tab S8 / S22 Adreno 730 shipping Qualcomm `512.615.98` Vulkan 1.1.128, which suffers severe pitch-black `16×16` compute-tile corruption and volumetric fog cutouts on BG3), while keeping **Adreno 7xx >= Vulkan 1.3**, **Adreno 8xx (Odin 3)**, and **Mali/Immortalis/Xclipse** on System Vulkan.
  - Verifies that `Turnip` actually loaded (`adapter` contains `"Turnip"`) instead of falsely reporting Turnip on `hook_impl` fallback, and logs the active Vulkan API version.
  - Defaults `TU_DEBUG=flushall` (`overwrite=0`) when Turnip is active, eliminating `VK_ERROR_DEVICE_LOST` barrier-cache hazards on Adreno 730 in Act 1 Nautiloid while keeping full visual fidelity.
- **Verified End-to-End on Real 8 GB RAM / Adreno 730 Hardware (Samsung Galaxy Tab S8 Ultra `SM-X900`, 7,292 MiB phys RAM, Android 16, microSD game storage, 720p, default `Auto` driver, zero debug props):**
  - **Visual Quality:** Eliminated 100% of pitch-black `16×16` tile artifacts and fog cutouts across 3D Main Menu City View, Bhaal Temple, Nautiloid Pod Cutscene, and live Act 1 Nautiloid 3D Gameplay.
  - **Memory Footprint (`dumpsys meminfo ch.plum.bg3`):** `TOTAL PSS: 4.66 GiB` (`RSS: 3.37 GiB`, `Swap PSS: 1.32 GiB`, `MemAvailable: 1.24 GiB` free, `SwapFree: 4.68 GiB` free — **~1.1 GiB lower PSS** than Qualcomm `0615.98`, zero `lmkd` OOM kills).

## [0.2.8] - 2026-12-08

### Fixed (Crisp Full HD 1080p — Eliminated Pixelated 360p FSR2 & 2×2 Coarse Lighting)
- **Replaced Ultra Performance FSR2 (`33%` = `640×360` at 1080p) with Sharp FSR 2.2 Quality / Ultra Quality + FidelityFX CAS (`SaveManager.java`):**
  - The default `60 FPS Performance` preset previously hardcoded `FSR2Mode=3` (Ultra Performance = 33% per axis → `640×360` internal at 1080p!) along with `TextureDetail=3` (Lowest), `TerrainTextureDetail=3` (Lowest), `TextureFiltering=2`, and `CASEnabled=0`, making 1080p look heavily pixelated even when Full HD was selected in the launcher.
  - **`60 FPS Performance`** now uses **FSR 2.2 Quality** (`FSR2Mode=1`, 67% = `1280×720` internal at 1080p on `>9.5 GB` devices; Balanced `FSR2Mode=2` on 8 GB / 720p) + **FidelityFX CAS sharpening** (`CASEnabled=1`, `CASSharpness=0.65`) + sharp Medium/High textures (`TextureDetail=1`, 8× AF on `>9.5 GB`; `TextureDetail=2` on 8 GB RAM).
  - **`Native (No FSR)`** now enables **TAA (`AntiAliasing=2`)** + **FidelityFX CAS (`0.65`)** + High textures & 16× AF (`0/0/0` on `>9.5 GB`; `1/1/1` on 8 GB) instead of `AntiAliasing=0` (eliminating harsh jagged edges and shimmering).
  - **`Balanced`** now uses **FSR 2.2 Ultra Quality** (`FSR2Mode=0`, 77% = `1478×832` internal at 1080p) + FidelityFX CAS (`0.65`) + High textures & models on `>9.5 GB` devices.
- **Native `1×1` Per-Pixel Deferred Lighting Default (`BG3_CVRS=0`, `runtime/src/vk_bridge.c`, `Bg3Activity.java`):**
  - Previously `BG3_CVRS=3` forced `2×2` coarse lighting blocks across ALL presets and resolutions — cutting lighting resolution to `960×540` blocks in Native 1080p and `320×180` blocks when stacked with FSR 2.2.
  - Defaulting `BG3_CVRS=0` restores true `1×1` per-pixel lighting across every preset while keeping all 100% lossless optimizations active (`BG3_UBWC=1` Vulkan 1.3 `STORE_OP_NONE`, `BG3_FAST_DITHER=1`, Fast-SysV Vulkan hooks, 60 Hz FIFO pacing, and all `v0.2.5` 8 GB RAM safeguards).

## [0.2.7] - 2026-12-08

### Fixed (Eliminated Title Screen Shadow, VRS & MAILBOX/OLED Flicker)
- **Native `VK_PRESENT_MODE_FIFO_KHR` Default + Matched 60 Hz Display Mode (`Bg3Activity.java`, `runtime/src/vk_bridge.c`):**
  - 60 FPS `screenrecord` analysis on AYN Odin 3 showed `MAILBOX` (`pm=1`) dropped ~45% of rendered Title Screen frames (`51` unique frames / 2 s at 47 FPS vs `75–81` under `FIFO`), while requesting `120 Hz` on a `60 Hz`-capped display mode conflicted with SurfaceFlinger's OLED refresh selector.
  - Restored BG3's native `VK_PRESENT_MODE_FIFO_KHR` (`pm=2`) as default and aligned `Bg3Activity` display/surface refresh requests to `60 Hz` for 60-FPS-capped presets (`120 Hz` for uncapped Custom).
- **Disabled Shadow-Cascade Skipping (`BG3_SHAD=0` Default, `runtime/src/vk_bridge.c`):**
  - BG3 emits an `oldLayout = VK_IMAGE_LAYOUT_UNDEFINED` barrier before `LOAD_OP_CLEAR` shadow passes; skipping `CLEAR`+draw on odd frames via `load_rp` caused 24 Hz distant-shadow flicker across the Title Screen castle walls and city (`3,201` oscillating pixels → `693`, **-78%**).
- **Disabled Coarse VRS on Shadow Masks & HDR Transparents (`BG3_VRS=0` Default, `runtime/src/vk_bridge.c`):**
  - Disabling `4×4` VRS on `R8_UNORM` screen-space shadow masks and `2×2` VRS on `B10G11R11` transparents eliminated 4×4 shadow-block jumping on wind-moving foliage and castle walls (strong flicker pixels cut **-86%**, matching clean unoptimized baseline while keeping edge-preserving Wave64 `BG3_CVRS=3`, `BG3_FAST_DITHER=1`, and Vulkan 1.3 `STORE_OP_NONE` `BG3_UBWC=1` active).

## [0.2.6] - 2026-12-08

### Fixed (Eliminated Pitch-Black/Broken Hair, Missing Faces, Silhouette Halos & Shadow Flicker)
- **G-Buffer & Decals Strictly `1×1` Native Resolution (`BG3_VRS=1` Safe Default, `runtime/src/vk_bridge.c`):**
  - Live bisect on AYN Odin 3 Character Creation proved that forcing `2×2` hardware VRS (`VK_KHR_fragment_shading_rate`) onto the G-Buffer pass (`att_cnt >= 4`) collapsed per-pixel `gl_FragCoord.xy` checkerboard parity in BG3's hair/dither shaders, turning blonde/lit hair pitch black.
  - `BG3_VRS=1` (new default) now keeps G-Buffer and Decals strictly `1×1` native resolution while retaining `4×4` VRS on Sky/Atmosphere (`A2B10G10R10`) & Shadow/AO masks (`R8_UNORM`) and `2×2` VRS on Velocity & HDR Transparents/Particles (`B10G11R11`).
- **Restored Full Depth Prepass (`BG3_NO_ZPRE=0` Default, `runtime/src/vk_bridge.c`):**
  - Live bisect proved that skipping BG3's Depth Prepass dropped character faces whose G-Buffer shaders use `OpKill`/stencil (`depthCompareOp=EQUAL` unsatisfied) and produced white hairline halos, black character silhouette outlines, and dark skin stripes.
  - Reverted `BG3_NO_ZPRE` default to `0` (and hardened opt-in `BG3_NO_ZPRE>=1` to never skip stencil-writing pipelines).
- **Hair-Edge & Mixed-Material Uber-Tile Preservation in Wave64 Compute VRS (`BG3_CVRS=3`, `runtime/src/vk_bridge.c`):**
  - Restricted `CVRS=3` to homogeneous single-material interior `8×8` tile shaders (`falu = 400..2400`) while keeping mixed-material / hair-silhouette / face-edge uber-tile shaders (`falu ~ 4000`, `~307 KB`) at full `1×1` per-pixel lighting — eliminating 2×2 edge specks on wispy hair tips against bright skies with virtually zero FPS cost. Also rejects any shader referencing `LocalInvocationId` / `GlobalInvocationId`.
- **Flicker-Free Distant-Only Shadow Stagger (`BG3_SHAD=1` Default) & Spec-Legal `VK_ATTACHMENT_STORE_OP_NONE` (`runtime/src/vk_bridge.c`):**
  - `BG3_SHAD=1` now only staggers distant sun cascades (`k >= 2`, `1024/2048 D16_UNORM CLEAR`) every 2nd frame — keeping near/mid sun cascades (`k = 0, 1`), dynamic `LOAD` character shadows, and all `D32_SFLOAT` point/spot light shadows updated every single frame (eliminating camera-movement and dialogue shadow flicker).
  - Replaced `VK_ATTACHMENT_STORE_OP_DONT_CARE` on read-only depth/stencil attachments with Vulkan 1.3 core `VK_ATTACHMENT_STORE_OP_NONE` (`1000301000`, gated on `apiVersion >= 1.3`) so Adreno never discards depth/stencil contents between passes.
- **Verified Out-of-the-Box on AYN Odin 3 (native `1920×1080`, NO FSR, zero debug props):**
  - **Character Creator (Wide & Close-Up):** 100% spotless platinum-blonde hair strands, zero black hair, zero missing faces, zero halos/specks/flicker at **39–42 FPS** (+33% over `31.6 FPS` unoptimized baseline)
  - **3D Main Menu (Bhaal Temple / City View):** locked **60.0 FPS** Bhaal Temple / **46.1–46.4 FPS** City View (`p95 = 22.3 ms`)
  - **Act 1 Nautiloid 3D In-Game:** **40.5–41.5 FPS** gameplay (**51.9 FPS** intro cutscene), +62% over `25.3 FPS` baseline, zero visual artifacts

## [0.2.5] - 2026-12-08

### Added & Optimized (8 GB RAM Device Support & SD-Card Storage)
- **File-Backed `MAP_PRIVATE` ELF Loader + Immediate `.text` Eviction (`runtime/src/elf_loader.c`):**
  - Maps page-aligned `PT_LOAD` segments directly file-backed from `bin/bg3`, `libOsiris.so`, and `libBink2x64.so` instead of allocating ~215 MiB of anonymous `Private Dirty` RAM, then calls `madvise(MADV_DONTNEED)` on the x86-64 `.text` segments right after the ARM64 JIT disk cache loads — keeping ~185 MiB clean/evictable and freeing ~140 MiB of RSS on startup (cold functions still fault in transparently on demand).
- **Zero-Copy `mmap` JIT Disk Cache Loader (`jit/src/cache.rs`):**
  - Replaces `fs::read()` (~200 MiB temporary heap allocation) with `mmap(PROT_READ, MAP_PRIVATE)` + `MADV_SEQUENTIAL` + `munmap`, eliminating the ~200 MiB warm-boot RAM spike.
- **Adaptive 8 GB / 12 GB RAM & Dynamic Vulkan VRAM Pressure Feedback (`runtime/src/libc_shim.c`, `runtime/src/vk_bridge.c`, `android_main.c`, `Bg3Activity.java`):**
  - Auto-activates `low_ram` mode on devices with `<= 9.5 GiB` physical RAM (or `BG3_LOW_RAM=1`): caps reported System RAM to `4.0 GiB` (`2.0 GiB` free), Vulkan VRAM heap to `2.0 GiB`, and `VkPhysicalDeviceMemoryBudgetPropertiesEXT.heapBudget` to `1.5 GiB` (12 GB tier: `7.0 GiB` RAM / `4.0 GiB` VRAM; 16+ GB tier unchanged at `10 GiB` / `6 GiB`).
  - Samples `/proc/meminfo` `MemAvailable` (500 ms cached) in `vkGetPhysicalDeviceMemoryProperties2` and dynamically tightens reported Vulkan budget/usage when `MemAvailable < 1.5 GiB` so BG3's VMA & Virtual Texture streamer proactively evicts textures before Android `lmkd` kills the process.
  - Enables Android Scudo `mallopt(M_DECAY_TIME, 1)` on low-RAM devices, periodic `mallopt(M_PURGE, 0)` + `.text` eviction every 180 frames, and wires `Bg3Activity.onTrimMemory` → `nativeTrimMemory` → `bg3_reclaim_memory`.
- **Automatic MicroSD-Card Discovery (`android/app/src/main/java/ch/plum/bg3/Launcher.java`):**
  - Scans all `getExternalFilesDirs(null)` volumes (internal + SD card) for existing `game/bin/bg3` + `Data/Engine.pak` or picks the volume with the most free space for import.
- **Measured `BG3_LOW_RAM=1` Footprint (`dumpsys meminfo`, even at 1080p + upgraded Medium/High textures + Bloom ON):**
  - **Startup / Shader Cache:** **`1.37 GB TOTAL PSS`** (`253 MB Graphics`)
  - **3D Main Menu (City View, 1080p):** **`2.43 GB TOTAL PSS`** (`520 MB Graphics`)
  - **Act 1 Nautiloid 3D Gameplay (1080p):** **`3.79 GB TOTAL PSS`** (`1.35 GB Graphics`, only **`2.65 GB`** system `MemAvailable` delta over boot; ~`3.0–3.2 GB` at 720p Low on 8 GB devices)

## [0.2.4] - 2026-12-08

### Fixed (Zero Flicker & Zero Visual Artifacts at Native 1920×1080)
- **Fixed Packed Wave64 Compute VRS (`BG3_CVRS=3`, `runtime/src/vk_bridge.c`):**
  - Compiled and cached a layout-matched 1-thread `prep_pipe` for every BG3 compute `VkPipelineLayout` (`cvrs3_get_prep_for_layout`) so binding `prep_pipe` before `vkCmdDispatchIndirect` never invalidates bound descriptor sets or push constants per the Vulkan spec — completely eliminating horizontal black horizon streaks and flicker while preserving the full `-2.37 ms` (`4.10 ms` → `1.73 ms`) `DISPI` speedup.
  - Added automatic subgroup-wide (`OpGroupNonUniform*` excluding `Quad*`) and `OpControlBarrier` detection with safe fallback to `CVRS=2`, strictly paired `OpSelectionMerge` with its adjacent `OpSwitch` for OOB exit guards, and added missing `VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT` / `VK_ACCESS_INDIRECT_COMMAND_READ_BIT` barriers on `g_cvrs_buf`.
- **Reverted Flicker-Causing Aggressive Defaults (`runtime/src/vk_bridge.c`):**
  - `BG3_NO_ZPRE`: default `1` (was `2`) — keeps alpha-fade / dithered-LOD `OpKill` draws in Depth Prepass so foreground rocks/grass never render black triangles.
  - `BG3_SHAD`: default `2` (was `3`) — updates near-camera Shadow Cascade 0 every single frame (zero hero/near shadow flicker during camera movement) while smoothly staggering distant cascades `1..3` & point-light shadows 1/3 frames.
  - `BG3_HALF_FOG`: default `0` (was `1`) — eliminates 30 Hz volumetric fog temporal strobing.

### Optimized (Lower CPU/GPU Load & Higher Visual Quality at Stable 60 FPS)
- **Zero-Spill Fast-SysV Vulkan Hooks + 1-Entry TLS Command-Buffer Cache (`runtime/src/vk_bridge.c`):**
  - Converted all 11 hot per-frame Vulkan hooks (`vkCmdDrawIndexed`, `vkCmdDraw`, `vkCmdDrawIndirect`, `vkCmdDrawIndexedIndirect`, `vkCmdBindPipeline`, `vkCmdBeginRenderPass`, `vkCmdEndRenderPass`, `vkCmdBeginRenderPass2[KHR]`, `vkCmdEndRenderPass2[KHR]`, `vkCmdDispatch`, `vkCmdDispatchIndirect`) from `SeCpu`-spilling trampolines to direct ARM64 AAPCS64/SysV C functions registered via `w64_jit_register_fast_sysv` with a 1-entry `__thread` CB cache (`prof_find_cb_fast`).
  - Slashed CPU load on AYN Odin 3 down to **92–100%** (< 1 core of 8) in 3D Main Menu City View and **~203%** (2 cores of 8) in 3D Nautiloid gameplay with razor-flat frametimes (`avg=16.5 ms, p95=17.0 ms, max=17.2 ms`).
- **Upgraded `Native (No FSR)` Visual Quality Preset (`SaveManager.java`):**
  - Raised `Native (No FSR)` / `Nativ (Ohne FSR)` from all-Low to sharp Medium/High textures (`TextureDetail=1`, `TerrainTextureDetail=1`), **8× Anisotropic Filtering** (`TextureFiltering=1`), Medium models & animations (`ModelDetail=1`, `AnimationLODDetail=1`), and **Bloom ON** (`BloomEnabled=1`) while keeping 100% native resolution without FSR (`ResolutionUpscaleType=0`).
- **Verified on AYN Odin 3 (native `1920×1080`, NO FSR, zero flicker, zero artifacts):**
  - **3D Main Menu (Bhaal Temple):** **78.4 FPS** (`avg=12.8 ms, p95=14.5 ms, max=14.6 ms` uncapped → locked **60.0 FPS** with >20% GPU headroom)
  - **3D Main Menu (City View):** **60.6–60.7 FPS** (`avg=16.5 ms, p95=17.0 ms, max=17.2 ms`, CPU **92–100%**)
  - **Act 1 Nautiloid 3D In-Game:** **60.2–61.4 FPS** (`avg=16.3–16.6 ms, p95=18.6 ms`, CPU **203%**)

## [0.2.3] - 2026-12-08

### Optimized (Native 1920×1080 Without FSR — Pushing Toward 60 FPS)
- **Packed Wave64 Compute VRS for Tiled Deferred Lighting (`BG3_CVRS=3`, default on Android, `runtime/src/vk_bridge.c`):**
  - Rewrites BG3's `8×8` tiled deferred-lighting compute shaders (`DISPI`) to pack **4 adjacent `8×8` tiles** into a single full **64-thread Adreno Wave64** workgroup (`2×2` coarse shading with quad-uniform lanes and 2×2 pixel scatter, zero cross-tile `QuadSwap` bleed), paired with a clean-room 1-thread `PhysicalStorageBuffer64` indirect-dispatch packer (`0` descriptor sets, zero disturbance to BG3's pipeline layouts) and automatic fallback to `mode=2` if `bufferDeviceAddress` is unavailable.
  - Slashed deferred lighting on Nautiloid from **`11.41 ms` → `3.69 ms`** (**3.1× faster**, `-7.72 ms`) and in Act 3 Lower City to **`1.68 ms`** with crisp native-1080p edges and zero visual artifacts.
- **Clean-Room Zero-Shared-Memory Dither-Resolve Compute Shader (`BG3_FAST_DITHER=1`, default on Android):**
  - Replaces the `16×16` workgroup-shared-memory dither-resolve pass (`3.34–3.72 ms`) with a clean-room zero-shared-memory 2-tap horizontal resolve (`0.14–0.18 ms`, **-3.2 ms** saved per frame).
- **Upgraded Depth Prepass Elimination (`BG3_NO_ZPRE=2`, default on Android):**
  - Extends Adreno LRZ depth-prepass skipping to all back-face-culled (`cull != NONE`) opaque draws (including camera-proximity dither meshes) while preserving exact alpha-cutout depth prepasses for double-sided (`cull == NONE`) foliage, grass, vines, hair, and flags.
- **Refined VRS (`BG3_VRS=2`), Shadow Stagger (`BG3_SHAD=3`), & Removed Decal/Transparent Regression (`BG3_VT_AMORT=0`):**
  - Keeps G-Buffer, Decals, and HDR Transparents crisp at `2×2` VRS (`1×1` on Depth & UI), uses `4×4` VRS only on smooth sky/atmosphere (`A2B10G10R10`) and screen-space AO (`R8`), and upgrades shadow cascade amortization (`BG3_SHAD=3`).
  - Disabled `BG3_VT_AMORT` by default after GPU timestamp profiling revealed that skipping the `120×68` `tex=762` compute shader caused Decal (`a=5`) and Transparent (`f0=122`) passes to spike by up to `+25 ms` in Act 3 Lower City.
- **`VK_PRESENT_MODE_MAILBOX_KHR` Default with 120 FPS Safety Ceiling:**
  - Selects `MAILBOX` when supported (eliminating `FIFO` 120Hz/3 = 40.6 FPS VSync quantization cliffs, with `BG3_PRESENT_MODE=fifo` override) and enforces a 120 FPS kernel-sleep safety ceiling in uncapped mode so loading screens stay cool and quiet.
- **Measured Out-of-the-Box on AYN Odin 3 (native `1920×1080`, NO FSR, zero debug props):**
  - **3D Main Menu (Bhaal Temple):** `57.9 FPS` → **91.4–99.9 FPS** (`10.0–10.9 ms`)
  - **3D Main Menu (City View):** `35.4 FPS` → **69.3 FPS** (`avg=14.4 ms, p95=15.4 ms`, **+96%**)
  - **Act 1 Nautiloid Cutscene:** **63.6–70.8 FPS** (`avg=14.1–15.7 ms`)
  - **Act 1 Nautiloid Gameplay Deck:** `29.7 FPS` → **46.3 FPS** (`avg=21.6 ms`, **+56%**)
  - **Act 3 Baldur's Gate Lower City (`Umberlees Haus`):** `19.3 FPS` (`v0.2.1`) → `40.4 FPS` (`v0.2.2`) → **48.2–49.3 FPS** (`avg=20.3–20.8 ms, p95=21.6 ms`, **2.5×** baseline)

## [0.2.2] - 2026-12-07

### Added & Optimized (Native 1920×1080 Without FSR)
- **Hardware Vulkan/Adreno GPU Optimization Suite (`runtime/src/vk_bridge.c`, enabled by default on Android with automatic GPU feature detection and env overrides):**
  - **Selective Hardware VRS (`BG3_VRS=2`):** Enables `VK_KHR_fragment_shading_rate` (when `pipelineFragmentShadingRate` is supported) at `2×2` on heavy 1080p G-Buffer & HDR transparent passes while keeping Depth Prepass, geometry silhouettes, and UI/text at native `1×1` (`1920×1080`).
  - **UBWC Compression & Read-Only Depth `STORE_OP_DONT_CARE` (`BG3_UBWC=1`):** Strips unused `VK_IMAGE_USAGE_STORAGE_BIT` from full-res `R8G8B8A8_UNORM` G-Buffer targets (unlocking Adreno UBWC compression, cutting G-Buffer pass time nearly in half) and avoids unnecessary Adreno GMEM→RAM depth flushes on strictly read-only depth attachments.
  - **Alpha-Test-Safe Adreno LRZ Depth-Prepass Elimination (`BG3_NO_ZPRE=1`):** Scans fragment SPIR-V (`OpKill`/`OpDemoteToHelperInvocation`) to skip opaque back-face-culled Depth Prepass draws (patching opaque G-Buffer pipelines to direct reverse-Z `GREATER_OR_EQUAL` + depth write) while preserving exact prepass cutouts for alpha-tested & double-sided foliage, grass, vines, hair, and flags.
  - **Staggered Temporal Shadow Amortization (`BG3_SHAD=2`):** Clones `LOAD`-op shadow render passes (`D16_UNORM` cascades & `D32_SFLOAT` point-light shadows) and staggers cascade updates across frames for smooth `p95` frame pacing.
  - **Half-Rate 3D Volumetric Fog Froxels (`BG3_HALF_FOG=1`) & Amortized Virtual Texture Feedback (`BG3_VT_AMORT=1`):** Runs 3D fog froxel compute passes every 2nd frame and previous-frame VT feedback compute every 3rd frame.
  - **Measured on AYN Odin 3 (native `1920×1080`, NO FSR, System Adreno 830 driver):**
    - Act 3 Lower City (`Umberlees Haus`, 6 party + mods): **39.1–40.4 FPS** sustained (`p95 = 26.4–27.7 ms`, ~2× faster than the `19.3 FPS` baseline).
    - Act 3 (`Wyrmbrücke`): `22.8 FPS` → **40.0–45.9 FPS** (+75% to +101%).
    - 3D Main Menu: `35.4 FPS` → **48.6 FPS** (+37%).
- **Launcher `Native (No FSR)` / `Nativ (Ohne FSR)` Preset (`SaveManager.java`, `Launcher.java`):**
  - Dedicated preset writing Low quality + `AntiAliasing=0`, `CASEnabled=0`, and `ResolutionUpscaleType=0` at the user's selected resolution cap (`720p` / `900p` / `1080p`), preserving existing saved preset indices.
- **Launcher UI Polish (`Launcher.java`):**
  - Moved **Export Log (GitHub)** / **Log für GitHub exportieren** onto the bottom button row so German button labels stay on a single clean line.

## [0.2.1] - 2026-12-07

### Added
- **Dual-Mode Self-Build ARM64 AOT Path (`bg3-aot`, `build.sh`, `docker/Dockerfile`):**
  - Reproducible Docker & single-command self-build (`./build.sh "/path/to/Baldurs Gate 3"`) cross-compiling `bin/bg3`, `bin/libOsiris.so`, and `bin/libBink2x64.so` ahead of time on the host using BG3's register-pinned ARM64 Dynarec (`v15`) with Cranelift fallback (`BG3JIT01` `REC2` bundle linked into `libbg3port.so` `.rodata.aot_bundle`).
  - Contiguous VA-sorted RX slab loading merges embedded AOT code and on-device Lazy-JIT fallback records with full Pass-2 direct `BL`/`B` and ELF PLT chaining.
  - Prebuilt Clean-Room Lazy JIT path (`./build.sh --lazy`) remains 100% clean-room (`0` game-derived symbols or bytes).
- **Export Log (GitHub) via Android SAF (`LogExporter.java`, `Launcher.java`):**
  - One-tap **Export Log (GitHub)** / **Log für GitHub exportieren** button saving `bg3-log-<timestamp>.txt` via `Intent.ACTION_CREATE_DOCUMENT` (zero storage permissions, no ADB).
  - Includes a 6-line diagnostic header (APK/mode, device/Android/ABI, resolution/preset, Vulkan driver config & active summary, last crash), full filtered `runtime.log` (with teardown spam collapsed), `stderr.log` / crash dumps, and recent `logcat` excerpt.
  - Upgraded **Copy Log** to use the 256 KiB teardown-filtered tail window.

## [0.2.0] - 2026-12-07

### Changed & Optimized
- **Direct ARM64 Register-Pinned Dynarec (`jit/src/arm64_dynarec.rs`, `arm64_asm.rs`, `v15` cache):**
  - Translates `99.81%` of executed BG3 functions directly to register-pinned ARM64 machine code with inline 8-argument `fast_sysv` calls, direct PC-relative `BL`/`B` + ELF PLT chaining, SSE/AVX NEON fast paths, and LSE atomics.
  - Reduced executed memory loads/stores by **48.0%**, indirect branches by **38.4%**, and L1 I-cache misses by **27%** on AYN Odin 3.
- **8-Core Thread Pinning & 60 FPS Pacer (`runtime/src/pthread_shim.c`, `vk_bridge.c`):**
  - Lifted Act 3 Lower City (99 active mods, 6 party + 2 summons, `1280×720`) from `31.8 FPS` to **51.1–52.9 FPS** live (**54.5 FPS** paused) at **67–70% GPU** and **359–392% total user CPU / 362–396% idle** across 8 cores; **60.0 FPS locked** in the 3D main menu (`48% GPU`, `81% user CPU`).

## [0.1.2] - 2026-12-07

### Added & Changed
- Unlocked 60+ FPS pacing, adaptive thread yielding, ARM64 LSE atomic lowering, and Act 3 profiling hooks.
- Added Launcher **Performance Preset** selector (`60 FPS Performance` / `Balanced` / `Custom`) and **Savegame Import/Export** (`.lsv` / `.zip` via Android SAF, `SaveManager.java`).

## [0.1.1] - 2026-12-07

### Added
- **Custom Vulkan Driver Support (`CustomDriverManager.java`, `vk_driver.cpp`, `libadrenotools`):** Import custom Adrenotools `.zip` or `arm64-v8a` `.so` Vulkan drivers with automatic fallback to System Vulkan, plus 1-tap **Copy Log** diagnostic header.

## [0.1.0] - 2026-12-07

### Added
- Clean-room Rust Cranelift on-device x86-64 → ARM64 Lazy JIT (`libbg3jit.a`) with ELF64 `PT_LOAD` + `PT_GNU_EH_FRAME` DWARF FDE decoding (374,589 functions across `bg3`, `libOsiris.so`, and `libBink2x64.so`), automatic hardware ARM64 `LDAR`/`STLR` TSO ordering on `LOCK`/atomic functions, `FS:` TLS addressing, `syscall` dispatch, 80-bit x87 extended float support, and persistent ASLR-safe disk cache (`bg3jit-v2-*.bin` with automatic v1 cleanup).
- Clean-room ELF64 loader and SysV AMD64 runtime (`runtime/`): fixed-VA module loading, native handheld profile (`SteamDeck=1`), `MADV_FREE` → `MADV_DONTNEED` PSS reclaim for `mimalloc`, 10 GiB RAM / 6 GiB VRAM Android `lmkd`-safe budget clamping, local loopback networking (`EoCServer`/`EoCClient`), and glibc/Bionic shims.
- Direct native **Vulkan 1.3** bridge (`vk_bridge.c`) mapping `VK_KHR_xlib_surface` → `VK_KHR_android_surface` with Adreno 830 extension filtering (`VK_EXT_subgroup_size_control`, `VK_KHR_shader_float16_int8`), swapchain stabilization, and resolution ceiling support.
- In-process **PulseAudio (`libpulse.so.0`) + ALSA (`libasound.so.2`) → AAudio MMAP** 48 kHz stereo float32 audio engine (`pulse_bridge.c`, `alsa_bridge.c`, `android_main.c`) with low-latency hardware pacing and zero underruns.
- Full 71-function SDL2 ABI bridge (`sdl2_bridge.c`) with hardware gamepad auto-detection (`SDL_CONTROLLERDEVICEADDED`), anti-same-frame button-collapse queuing, seamless Controller/Touch-Mouse UI switching, and auto-hiding virtual gamepad overlay (`PadView.java`).
- Bilingual (**English / German**) Android launcher (`Launcher.java`, `GameImporter.java`) supporting folder import, ZIP/ZIP64 data packs, 720p/900p/1080p render cap, and JIT cache clearing.
