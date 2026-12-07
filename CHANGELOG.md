# Changelog

All notable changes to **Baldur's Gate 3 for Android (Clean-Room Lazy JIT & Self-Build AOT)** will be documented in this file.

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
