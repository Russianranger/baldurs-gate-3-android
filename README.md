# Baldur's Gate 3 for Android (Clean-Room Lazy JIT & Self-Build AOT)

*[Deutsche Version](README.de.md)*

An independent, **100% clean-room Dual-Mode** Android (`arm64-v8a`) compatibility port (**Prebuilt Clean-Room Lazy JIT** + **Reproducible Self-Build ARM64 Dynarec AOT with Lazy-JIT Fallback**), direct native **Vulkan 1.3** bridge, **PulseAudio / ALSA → AAudio MMAP** audio engine, and bilingual (**English / German**) launcher for running your own Linux / Steam Deck copy of *Baldur's Gate 3* on high-memory Android handhelds and devices.

> **Legal Notice:** This repository and its released Lazy-JIT APK contain **zero** copyrighted game binaries, assets, shaders, scripts, or lifted game code. You must supply your own legally acquired Linux / Steam Deck installation of *Baldur's Gate 3* (~148 GB).

---

## Architecture

| Layer | Implementation |
|---|---|
| **Dual-Mode Dynarec & JIT** (`jit/`) | Rust register-pinned **ARM64 Dynarec (`v15`)** + **Cranelift** fallback (`iced-x86`), 8-argument `fast_sysv` calls, direct hardware `BL`/`B` + ELF PLT chaining, automatic ARM64 `LDAR`/`STLR` TSO ordering + LSE atomics on `LOCK`/atomic functions, `.eh_frame` / `PT_GNU_EH_FRAME` decoding (374,589 FDEs), and persistent ASLR-safe disk cache (`bg3jit-v15-*.bin`). Supports both on-device **Lazy JIT** and host **Self-Build AOT (`bg3-aot`)** with seamless Lazy-JIT fallback. |
| **ELF64 + SysV ABI Runtime** (`runtime/`) | Loads `bg3`, `libOsiris.so`, and `libBink2x64.so` at fixed virtual addresses (`0x140000000`, `0x150000000`, `0x158000000`), resolves 320,407 dynamic relocations, bridges glibc/pthreads/TLS (`FS:` base), 8-core thread pinning & 60 FPS pacer, translates `MADV_FREE` → `MADV_DONTNEED` for `mimalloc` PSS reclaim, activates BG3's native handheld (`SteamDeck=1`) memory profile, and adapts x86-64 allocator hints to Android's 39-bit VA space. |
| **Graphics** (`runtime/src/vk_bridge.c`) | Direct native **Vulkan 1.3** SysV → ARM64 bridge (`libvulkan.so`) with `libadrenotools` custom Vulkan driver import (`.zip`/`.so`), translating `VK_KHR_xlib_surface` → `VK_KHR_android_surface` (`ANativeWindow*`), filtering Adreno 830 subgroup/FP16 quirks, edge-preserving **Wave64 Compute VRS** (`4` tiles/workgroup on homogeneous interior tiles, `1×1` on mixed-material/hair-edge uber-tiles), clean-room zero-shared-memory dither resolve, safe smooth-pass-only hardware VRS (`1×1` G-Buffer/Decals so hair & faces stay spotless), UBWC G-Buffer compression & Vulkan 1.3 `STORE_OP_NONE` on read-only depth, distant-cascade-only shadow amortization (`k >= 2`), `MAILBOX` presentation with 120 FPS safety ceiling, adaptive VRAM budgeting, and swapchain sanitization (`VK_SUBOPTIMAL_KHR`, 720p/900p/1080p cap). |
| **Audio** (`runtime/src/pulse_bridge.c`, `alsa_bridge.c`) | In-process PulseAudio (`libpulse.so.0`) + ALSA (`libasound.so.2`) bridges streaming Wwise 48 kHz stereo float32 audio directly into a lock-free **AAudio MMAP** (`AAUDIO_PERFORMANCE_MODE_LOW_LATENCY`, `nice -16`) ring buffer. |
| **Input & Windowing** (`runtime/src/sdl2_bridge.c`, `android/`) | Full 71-function SDL2 ABI bridge with native hardware gamepad support (`SDL_CONTROLLERDEVICEADDED`, sticks, triggers, D-pad, face/shoulder buttons), touch-to-mouse support, and an automatic translucent virtual pad that hides automatically when a physical controller is detected. |
| **Launcher** (`android/`) | Bilingual **EN / DE** Android launcher with resolution selector (720p / 900p / 1080p), 60 FPS / Native (No FSR) / Balanced / Custom presets, Savegame Import/Export (`.lsv`/`.zip`), Custom Vulkan Driver Import (`.zip`/`.so`), folder / ZIP64 data importer, one-tap JIT cache management, **Copy Log**, and **Export Log (GitHub)** via Android SAF. |

---

## Verified Hardware Performance (AYN Odin 3 · `v0.2.6`)

Tested end-to-end on **AYN Odin 3** (Snapdragon 8 Elite / Qualcomm Adreno 830, 24 GB RAM, System Adreno Vulkan 1.3 driver):

- **Native `1920×1080` WITHOUT FSR (`v0.2.6`, 100% artifact-free hair, faces, lighting & shadows, upgraded `Native (No FSR)` preset with Medium/High textures, 8× AF, Medium models, Bloom ON):**
  - **3D Main Menu (Bhaal Temple):** locked **60.0 FPS** (`pace = 5.0 ms` headroom)
  - **3D Main Menu (City View):** **46.1–46.4 FPS** (`avg = 21.6–21.7 ms`, `p95 = 22.3 ms`, `max = 22.7 ms`)
  - **Character Creator (Close-Up Face & Hair):** **39–42 FPS** (+33% over `31.6 FPS` unoptimized baseline, 100% spotless hair strands & faces)
  - **Act 1 Nautiloid 3D In-Game:** **40.5–41.5 FPS** gameplay (**51.9 FPS** intro cutscene, +62% over `25.3 FPS` baseline, zero flicker)
- **`1280×720` (`60 FPS Performance` preset, `v15` Dynarec):**
  - **3D Main Menu:** locked **60.0 FPS** (`16.7 ms` frame time, `4 ms` active CPU work, **81 % user CPU / 692 % idle**, **48 % GPU**)
  - **Act 3 Baldur's Gate Lower City (heavily modded save, 99 active mods, 6 party + 2 summons):** **51.1–52.9 FPS** live (**54.5 FPS** paused), **67–70 % GPU load** (`wait=0.0 ms`), **359–392 % total user CPU / 362–396 % idle** across 8 cores, **99.81 % Dynarec coverage** over `165,744` compiled functions
- **Audio:** 48 kHz stereo float32 via in-process PulseAudio → **AAudio MMAP** (`0` underruns)
- **Controls:** Seamless automatic switching between native **Xbox / Steam Deck Controller UI** (radial action wheels, sticks, triggers, buttons) and **Touch-to-Mouse PC Hotbar UI**

> **Advanced Vulkan Tuning Overrides (`debug.bg3.env` / env vars):** All `v0.2.6` artifact-free GPU & Fast-SysV CPU optimizations are enabled by default on Android and can be toggled individually: `BG3_CVRS=0|1|2|3` (default `3`, edge-preserving Wave64 4-tile packed Compute VRS on homogeneous tiles, `1×1` on mixed-material/hair uber-tiles), `BG3_FAST_DITHER=0|1` (default `1`), `BG3_VRS=0|1|2|4` (default `1`, safe smooth-pass-only VRS, `1×1` G-Buffer/Decals), `BG3_UBWC=0|1` (default `1`, Vulkan 1.3 `STORE_OP_NONE` on RO-depth), `BG3_NO_ZPRE=0|1|2` (default `0`, full Depth Prepass preserved), `BG3_SHAD=0|1|2|3` (default `1`, distant sun cascades `k>=2` only), `BG3_HALF_FOG=0|1` (default `0`), `BG3_PRESENT_MODE=mailbox|fifo` (default `mailbox` when supported).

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
- **RAM:** 8 GB minimum (adaptive `low_ram` mode auto-activates at `<= 9.5 GB` with `720p` + Low textures, file-backed ELF `.text` eviction, `mmap` JIT cache, and dynamic `MemAvailable` Vulkan VRAM budget feedback; **~2.4 GB PSS** in 3D Menu / **~3.0–3.8 GB PSS** in-game); 16–24 GB recommended for Act 3 + high textures / mods
- **Storage:** ~155 GB free internal or microSD storage (`getExternalFilesDirs` auto-detected) for the Linux / Steam Deck game files (`bin/bg3`, `bin/libOsiris.so`, `bin/libBink2x64.so`, and `Data/*.pak`)

---

## Installing Game Data

1. Install the signed APK (`baldurs-gate-3-android-*.apk`).
2. Copy your Linux / Steam Deck *Baldur's Gate 3* installation (`bin/` and `Data/`) using one of:
   - **Choose Folder** in the launcher
   - **Choose Data Pack (ZIP / ZIP64)** in the launcher
   - Direct USB copy to `/sdcard/Android/data/ch.plum.bg3/files/game/`
3. Select your render resolution cap (`720p`, `900p`, or `1080p`) and preset, then tap **Play**.

---

## Building from Source (Dual-Mode)

Requires Docker (Linux, macOS, or Windows via WSL2 / Git Bash).

### Option A: Clean-Room Lazy JIT APK (zero game files needed at build time)

```sh
./build.sh --lazy
```

Produces `out/baldurs-gate-3-android-<version>.apk` + `out/SHA256SUMS.txt` (`0` game-derived symbols or bytes).

### Option B: Self-Build AOT APK (ARM64 Dynarec `v15` + Lazy-JIT fallback, from your own PC copy)

Pass your Linux / Steam Deck *Baldur's Gate 3* installation folder (containing `bin/bg3`, `bin/libOsiris.so`, `bin/libBink2x64.so`) or `bin/bg3` directly. Your game files are mounted read-only inside Docker and never modified or committed:

```sh
./build.sh "/path/to/Baldurs Gate 3"
# or directly:
./build.sh "/path/to/Baldurs Gate 3/bin/bg3"
```

On Windows (WSL2), pass the `/mnt/c/...` path inside your WSL2 shell (for example `./build.sh "/mnt/c/Games/Baldurs Gate 3 Linux"`).

`tools/build_android.sh` runs `bg3-aot` across all host CPU cores to cross-compile the ELF64 binaries using BG3's register-pinned ARM64 Dynarec (`v15`) with Cranelift fallback (`build/aot/bg3_aot_arm64.bin`), links the AOT bundle into `libbg3port.so` alongside the Lazy-JIT fallback, and produces `out/baldurs-gate-3-android-<version>-aot.apk` + `out/SHA256SUMS.txt`.

Sign release builds by setting `BG3_KEYSTORE`, `BG3_KEYSTORE_PASSWORD`, `BG3_KEY_ALIAS`, and `BG3_KEY_PASSWORD`. Lower RAM? Use `JOBS=4 ./build.sh ...`.

---

## Clean-Room Verification

Run the automated IP, binary, and privacy audit before committing:

```bash
python3 scripts/audit-clean-tree.py
```

See [README.de.md](README.de.md) for the German guide, [CHANGELOG.md](CHANGELOG.md) for release history, and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for open-source licenses.
