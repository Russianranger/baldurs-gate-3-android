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
| **Graphics** (`runtime/src/vk_bridge.c`, `android/native/vk_driver.cpp`) | Direct native **Vulkan 1.3** SysV → ARM64 bridge (`libvulkan.so`) with bundled MIT **Mesa Turnip `v26.0.0-R8`** (Vulkan `1.4.335`) & `libadrenotools` custom driver import (`.zip`/`.so`). Auto-selects Turnip on **Adreno 6xx** and legacy Vulkan `<1.3` **Adreno 7xx** (e.g. Tab S8 Adreno 730, with `TU_DEBUG=flushall` Nautiloid stability fix), while keeping **Adreno 7xx `>=1.3`**, **Adreno 8xx (Odin 3)**, and **Mali/Xclipse** on System Vulkan. Features native `1×1` per-pixel deferred lighting (`BG3_CVRS=0` default, optional Wave64 Compute VRS), clean-room zero-shared-memory dither resolve, UBWC G-Buffer compression & Vulkan 1.3 `STORE_OP_NONE` on read-only depth, native `FIFO` presentation matched to 60 Hz refresh, adaptive `MemAvailable` VRAM budgeting, and non-16:9 swapchain/cutout scaling. |
| **Audio** (`runtime/src/pulse_bridge.c`, `alsa_bridge.c`) | In-process PulseAudio (`libpulse.so.0`) + ALSA (`libasound.so.2`) bridges streaming Wwise 48 kHz stereo float32 audio directly into a lock-free **AAudio MMAP** (`AAUDIO_PERFORMANCE_MODE_LOW_LATENCY`, `nice -16`) ring buffer. |
| **Input & Windowing** (`runtime/src/sdl2_bridge.c`, `android/`) | Full 71-function SDL2 ABI bridge with native hardware gamepad support (`SDL_CONTROLLERDEVICEADDED`, sticks, triggers, D-pad, face/shoulder buttons), touch-to-mouse support, and an automatic translucent virtual pad that hides automatically when a physical controller is detected. |
| **Launcher** (`android/`) | Bilingual **EN / DE** Android launcher with resolution selector (`720p` / `900p` / `1080p`), non-16:9 display aspect modes (**Native Screen (No Black Bars)** / **16:9 Stretch** / **16:9 Fit** + cutout fullscreen), `60 FPS` / `Native (No FSR)` / `Balanced` / `Custom` presets, Savegame Import/Export (`.lsv`/`.zip`), Custom Vulkan Driver Import (`.zip`/`.so`), internal + microSD folder / ZIP64 importer, one-tap JIT cache management, **Copy Log**, and **Export Log (GitHub)** via Android SAF. |

---

## Verified Hardware Performance: High-End vs. 8 GB Entry-Level (`v0.2.10`)

Side-by-side end-to-end hardware comparison showing what to expect on a **high-end 24 GB flagship handheld** versus an **8 GB RAM / older Adreno 730 entry-level device**:

| Metric / Scene | High-End: **AYN Odin 3** | Entry-Level (8 GB): **Samsung Galaxy Tab S8 Ultra (`SM-X900`)** |
|---|---|---|
| **SoC / GPU** | Snapdragon 8 Elite · **Adreno 830** | Snapdragon 8 Gen 1 · **Adreno 730** |
| **RAM & OS** | **24 GB RAM** · Android 15 | **8 GB RAM** (`7,292 MiB` phys.) · Android 16 |
| **Game Storage** | Internal UFS (`~155 GB`) | **microSD card** (`154.9 GB`, auto-detected via `getExternalFilesDirs`) |
| **Active Vulkan Driver (`Auto`)** | System Adreno Vulkan `1.3` | Bundled **Mesa Turnip `v26.0.0-R8`** (Vulkan `1.4.335`, `libadrenotools`, `TU_DEBUG=flushall`) — eliminates Qualcomm `512.615.98` black `16×16` tiles & cuts PSS by `~1.1 GiB` |
| **Display & Render Mode** | `16:9` · `1920×1080` Native (No FSR) or `1280×720` | `16:10` (`2960×1848`) · **`1152×720` Native Screen** (edge-to-edge, zero black bars) + auto `low_ram` mode (`<= 9.5 GB`) |
| **3D Main Menu (Bhaal Temple)** | **60.0 FPS** locked (`1080p` Native, `5.0 ms` headroom) | **16.0–16.6 FPS** (`720p`, `avg 60–62 ms`, `0` glitches) |
| **3D Main Menu (City View)** | **46.1–46.4 FPS** (`1080p` Native) / **60.0 FPS** (`720p`) | **15.5–16.5 FPS** (`720p`, `avg 61–64 ms`, `0` black tiles) |
| **Character Creator (Close-Up)** | **39–42 FPS** (`1080p` Native, spotless hair & faces) | Glitch-free under Turnip (`720p`) |
| **Act 1 Nautiloid (3D Gameplay)** | **40.5–41.5 FPS** gameplay / **51.9 FPS** cutscene (`1080p` Native) | **15–17 FPS** live 3D gameplay (`720p`, `avg 60–66 ms`, `0` black tiles, `0` `DEVICE_LOST`) |
| **Act 3 Baldur's Gate Lower City** *(99 mods, 6 party + 2 summons)* | **51.1–52.9 FPS** live / **54.5 FPS** paused (`720p`, 67–70% GPU) | Not recommended on 8 GB RAM *(16–24 GB recommended for Act 3 & heavy mods)* |
| **Memory Footprint (Act 1 Nautiloid)** | Ample headroom (`~3.8 GiB` PSS w/ `low_ram`, `24 GB` total) | **`TOTAL PSS: 4.67 GiB`** (`RSS: 3.45 GiB`, `Swap PSS: 1.26 GiB`, `Graphics: 1.92 GiB`, **`MemAvailable: 1.29 GiB` free**, `0` `lmkd` kills vs. `5.80 GiB` on stock Qualcomm) |
| **Overall Playability** | **Smooth 40–60 FPS** through Act 3 & heavy mod lists | **Bootable & playable (~15–17 FPS)** in Act 1 with zero visual glitches & stable 8 GB memory margin |

### Detailed Notes

- **High-End — AYN Odin 3 (Snapdragon 8 Elite / Adreno 830, 24 GB RAM):**
  - **Native `1920×1080` WITHOUT FSR (`Native (No FSR)` preset with TAA + CAS, High textures, 16× AF):** `60.0 FPS` locked in Bhaal Temple menu, `46.1–46.4 FPS` City View (`p95 = 22.3 ms`), `39–42 FPS` Character Creator, `40.5–41.5 FPS` Act 1 Nautiloid gameplay (`51.9 FPS` intro cutscene).
  - **`1280×720` (`60 FPS Performance` preset, `v15` Dynarec):** `60.0 FPS` locked in 3D Main Menu (`48 %` GPU, `81 %` user CPU), **`51.1–52.9 FPS`** live in heavily modded Act 3 Baldur's Gate Lower City (99 active mods, 6 party + 2 summons, `67–70 %` GPU, `99.81 %` Dynarec coverage across `165,744` compiled functions).
- **Entry-Level (8 GB) — Samsung Galaxy Tab S8 Ultra (`SM-X900`, Snapdragon 8 Gen 1 / Adreno 730, 8 GB RAM):**
  - Tested **out of the box** (`v0.2.9` / `v0.2.10`, `Vulkan Driver: Auto`, `720p`, `60 FPS Performance`, `Native Screen (No Black Bars)`, zero debug props, 154.9 GB game data on microSD).
  - Samsung's stock Qualcomm `512.615.98` (Vulkan `1.1.128`) driver suffers severe pitch-black `16×16` compute-tile corruption, volumetric fog cutouts, and `5.80 GiB` PSS pressure; **Auto-Turnip** automatically switches to bundled **Mesa Turnip `v26.0.0-R8`** (Vulkan `1.4.335`) + `TU_DEBUG=flushall`, yielding **100% artifact-free** 3D Main Menu, Character Creator, and Act 1 Nautiloid gameplay at **`15–17 FPS`** with **`4.67 GiB TOTAL PSS`** and **`1.29 GiB MemAvailable`** headroom (zero `lmkd` OOM kills).
  - On `16:10` displays (`2960×1848`), `v0.2.10` renders natively at **`1152×720`** edge-to-edge with zero black bars.
- **Audio & Controls (Both Tiers):** 48 kHz stereo float32 via in-process PulseAudio → **AAudio MMAP** (`0` underruns); seamless automatic switching between native **Xbox / Steam Deck Controller UI** and **Touch-to-Mouse PC Hotbar UI**.

> **Advanced Vulkan Tuning Overrides (`debug.bg3.env` / env vars):** Default Android settings (`v0.2.8+`) prioritize sharp, zero-flicker `1×1` rendering: `BG3_CVRS=0|1|2|3` (default `0`, native `1×1` per-pixel deferred lighting; `3` enables edge-preserving Wave64 Compute VRS for extra FPS on 1080p), `BG3_FAST_DITHER=0|1` (default `1`), `BG3_UBWC=0|1` (default `1`, Vulkan 1.3 `STORE_OP_NONE` on RO-depth), `BG3_VRS=0|1|2|4` (default `0`), `BG3_SHAD=0|1|2|3` (default `0`), `BG3_NO_ZPRE=0|1|2` (default `0`), `BG3_HALF_FOG=0|1` (default `0`), `BG3_PRESENT_MODE=fifo|mailbox` (default `fifo`), `BG3_LOW_RAM=0|1` (auto at `<= 9.5 GB`).

### Screenshots — High-End (AYN Odin 3 · Adreno 830 · 24 GB)

| Launcher (EN / DE) | Main Menu (Controller UI) |
|---|---|
| ![Launcher](docs/shot_launcher.png) | ![Main Menu](docs/shot_menu.png) |

| Nautiloid 3D Gameplay (Touch / Hotbar) | Nautiloid 3D Gameplay (Radial Controller UI) |
|---|---|
| ![Nautiloid Gameplay](docs/shot_nautiloid.png) | ![Radial Action Wheel](docs/shot_radial.png) |

### Screenshots — Entry-Level 8 GB (Samsung Galaxy Tab S8 Ultra · Adreno 730 · Auto-Turnip `v26.0.0-R8`)

| 3D Main Menu City View (`15.5–16.5 FPS`, 0 black tiles) | 3D Main Menu Bhaal Temple (`16.0–16.6 FPS`) |
|---|---|
| ![Tab S8 Ultra City View](docs/shot_tabs8_menu.jpg) | ![Tab S8 Ultra Bhaal Temple](docs/shot_tabs8_bhaal.jpg) |

| Act 1 Nautiloid Live 3D Gameplay (`15–17 FPS`, `4.67 GiB` PSS, `1.29 GiB` free) |
|---|
| ![Tab S8 Ultra Nautiloid Gameplay](docs/shot_tabs8_nautiloid.jpg) |

---

## Requirements

- **Architecture:** `arm64-v8a`, Android 10+ (API 29+)
- **GPU:** Vulkan 1.3 with full desktop BC1–BC7 texture compression, geometry/tessellation shaders, descriptor indexing, timeline semaphores, buffer device address, and dynamic rendering (e.g., **Adreno 830 / Snapdragon 8 Elite** on System Vulkan, or **Adreno 730 / Adreno 6xx** via bundled **Auto-Turnip `v26.0.0-R8`** Vulkan `1.4.335`)
- **RAM:** **8 GB minimum** (verified on **Samsung Galaxy Tab S8 Ultra**: auto `low_ram` mode at `<= 9.5 GB` with `720p`, file-backed ELF `.text` eviction, `mmap` JIT cache, and dynamic `MemAvailable` Vulkan VRAM budget — **`4.67 GiB` TOTAL PSS** / **`1.29 GiB` free** in Act 1 Nautiloid); **16–24 GB recommended** for 40–60 FPS, 1080p high textures, and Act 3 / heavy mods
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
