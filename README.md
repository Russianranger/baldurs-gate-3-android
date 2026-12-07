# Baldur's Gate 3 for Android (Clean-Room Lazy JIT)

An independent, **100% clean-room** on-device x86-64 → ARM64 **Cranelift Lazy JIT** runtime, native **Vulkan 1.3** bridge, **PulseAudio / ALSA → AAudio MMAP** audio engine, and bilingual (**English / German**) Android launcher for running your own Linux / Steam Deck copy of *Baldur's Gate 3* on high-memory Android handhelds and devices.

> **Legal Notice:** This repository contains **zero** copyrighted game binaries, assets, shaders, scripts, or lifted game code. You must supply your own legally acquired Linux / Steam Deck installation of *Baldur's Gate 3* (~148 GB).

---

## Architecture

| Layer | Implementation |
|---|---|
| **On-Device Lazy JIT** (`jit/`) | Rust (`cranelift-codegen` + `iced-x86`), compiles x86-64 ELF64 functions (`bg3`, `libOsiris.so`, `libBink2x64.so`) lazily on first call using `.eh_frame` / `PT_GNU_EH_FRAME` unwind tables (374,589 FDEs), automatic hardware ARM64 `LDAR`/`STLR` TSO ordering on `LOCK`/atomic functions, and persistent ASLR-safe disk cache (`bg3jit-v2-*.bin`). |
| **ELF64 + SysV ABI Runtime** (`runtime/`) | Loads `bg3`, `libOsiris.so`, and `libBink2x64.so` at fixed virtual addresses (`0x140000000`, `0x150000000`, `0x158000000`), resolves 320,407 dynamic relocations, bridges glibc/pthreads/TLS (`FS:` base), translates `MADV_FREE` → `MADV_DONTNEED` for `mimalloc` PSS reclaim, activates BG3's native handheld (`SteamDeck=1`) memory profile, and adapts x86-64 allocator hints to Android's 39-bit VA space. |
| **Graphics** (`runtime/src/vk_bridge.c`) | Direct native **Vulkan 1.3** SysV → ARM64 bridge (`libvulkan.so`), translating `VK_KHR_xlib_surface` → `VK_KHR_android_surface` (`ANativeWindow*`), filtering Adreno 830 subgroup/FP16 quirks (`VK_EXT_subgroup_size_control`, `VK_KHR_shader_float16_int8`), capping reported unified VRAM to 6 GiB, and sanitizing swapchain presentation (`VK_SUBOPTIMAL_KHR`, resolution ceiling cap). |
| **Audio** (`runtime/src/pulse_bridge.c`, `alsa_bridge.c`) | In-process PulseAudio (`libpulse.so.0`) + ALSA (`libasound.so.2`) bridges streaming Wwise 48 kHz stereo float32 audio directly into a lock-free **AAudio MMAP** (`AAUDIO_PERFORMANCE_MODE_LOW_LATENCY`, `nice -16`) ring buffer. |
| **Input & Windowing** (`runtime/src/sdl2_bridge.c`, `android/`) | Full 71-function SDL2 ABI bridge with native hardware gamepad support (`SDL_CONTROLLERDEVICEADDED`, sticks, triggers, D-pad, face/shoulder buttons), touch-to-mouse support, and an automatic translucent virtual pad that hides automatically when a physical controller is detected. |
| **Launcher** (`android/`) | Bilingual **EN / DE** Android launcher with resolution selector (720p / 900p / 1080p), folder / ZIP64 data importer, and one-tap JIT cache management. |

---

## Verified Hardware Performance (AYN Odin 3)

Tested end-to-end on **AYN Odin 3** (Snapdragon 8 Elite / Qualcomm Adreno 830, 24 GB RAM, 1280×720 Vulkan 1.3):

- **Main Menu (Baldur's Gate City & Bhaal Temple):** locked **30.0 FPS**, ~2.7 GB PSS (~530 MB Graphics)
- **Live 3D Nautiloid Gameplay (`TUT_Avernus_C`):** **24–30 FPS**, **4.0–4.6 GB PSS** (~1.3 GB Graphics), **38–39 °C** battery temp
- **Audio:** 48 kHz stereo float32 via in-process PulseAudio → **AAudio MMAP** (`0` underruns across 29,000+ audio blocks)
- **Controls:** Seamless automatic switching between native **Xbox / Steam Deck Controller UI** (radial action wheels, sticks, triggers, buttons) and **Touch-to-Mouse PC Hotbar UI**

| Launcher (EN / DE) | Main Menu (Controller UI) |
|---|---|
| ![Launcher](docs/shot_launcher.png) | ![Main Menu](docs/shot_menu.png) |

| Nautiloid 3D Gameplay (Touch / Hotbar) | Nautiloid 3D Gameplay (Radial Controller UI) |
|---|---|
| ![Nautiloid Gameplay](docs/shot_nautiloid.png) | ![Radial Action Wheel](docs/shot_radial.png) |

---

## Requirements

- **Architecture:** `arm64-v8a`, Android 10+ (API 29+)
- **GPU:** Vulkan 1.3 with full desktop BC1–BC7 texture compression, geometry/tessellation shaders, descriptor indexing, timeline semaphores, buffer device address, and dynamic rendering (e.g., **Qualcomm Adreno 830 / Snapdragon 8 Elite**, tested on **AYN Odin 3**)
- **RAM:** 16 GB+ recommended (tested on 24 GB AYN Odin 3)
- **Storage:** ~150 GB free internal storage for the Linux / Steam Deck game files (`bin/bg3`, `bin/libOsiris.so`, `bin/libBink2x64.so`, and `Data/*.pak`)

---

## Installing Game Data

1. Install the signed APK (`baldurs-gate-3-android-*.apk`).
2. Copy your Linux / Steam Deck *Baldur's Gate 3* installation (`bin/` and `Data/`) using one of:
   - **Choose Folder** in the launcher
   - **Choose Data Pack (ZIP / ZIP64)** in the launcher
   - Direct USB copy to `/sdcard/Android/data/ch.plum.bg3/files/game/`
3. Select your render resolution cap (`720p`, `900p`, or `1080p`) and tap **Play**.

---

## Building from Source

```bash
# 1. Build the Rust Cranelift Lazy JIT static library for arm64-v8a
cd jit
cargo build --release --target aarch64-linux-android

# 2. Build libbg3port.so and the Android APK
cd ..
./tools/build_android.sh
```

Sign release builds by setting `BG3_KEYSTORE`, `BG3_KEYSTORE_PASSWORD`, `BG3_KEY_ALIAS`, and `BG3_KEY_PASSWORD`.

---

## Clean-Room Verification

Run the automated IP, binary, and privacy audit before committing:

```bash
python3 scripts/audit-clean-tree.py
```

See [README.de.md](README.de.md) for the German guide and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for open-source licenses.
