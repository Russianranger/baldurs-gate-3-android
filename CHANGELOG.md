# Changelog

All notable changes to **Baldur's Gate 3 for Android (Clean-Room Lazy JIT)** will be documented in this file.

## [0.1.0] - 2026-12-07

### Added
- Clean-room Rust Cranelift on-device x86-64 → ARM64 Lazy JIT (`libbg3jit.a`) with ELF64 `PT_LOAD` + `PT_GNU_EH_FRAME` DWARF FDE decoding (374,589 functions across `bg3`, `libOsiris.so`, and `libBink2x64.so`), automatic hardware ARM64 `LDAR`/`STLR` TSO ordering on `LOCK`/atomic functions, `FS:` TLS addressing, `syscall` dispatch, 80-bit x87 extended float support, and persistent ASLR-safe disk cache (`bg3jit-v2-*.bin` with automatic v1 cleanup).
- Clean-room ELF64 loader and SysV AMD64 runtime (`runtime/`): fixed-VA module loading, native handheld profile (`SteamDeck=1`), `MADV_FREE` → `MADV_DONTNEED` PSS reclaim for `mimalloc`, 10 GiB RAM / 6 GiB VRAM Android `lmkd`-safe budget clamping, local loopback networking (`EoCServer`/`EoCClient`), and glibc/Bionic shims.
- Direct native **Vulkan 1.3** bridge (`vk_bridge.c`) mapping `VK_KHR_xlib_surface` → `VK_KHR_android_surface` with Adreno 830 extension filtering (`VK_EXT_subgroup_size_control`, `VK_KHR_shader_float16_int8`), swapchain stabilization, and resolution ceiling support.
- In-process **PulseAudio (`libpulse.so.0`) + ALSA (`libasound.so.2`) → AAudio MMAP** 48 kHz stereo float32 audio engine (`pulse_bridge.c`, `alsa_bridge.c`, `android_main.c`) with low-latency hardware pacing and zero underruns.
- Full 71-function SDL2 ABI bridge (`sdl2_bridge.c`) with hardware gamepad auto-detection (`SDL_CONTROLLERDEVICEADDED`), anti-same-frame button-collapse queuing, seamless Controller/Touch-Mouse UI switching, and auto-hiding virtual gamepad overlay (`PadView.java`).
- Bilingual (**English / German**) Android launcher (`Launcher.java`, `GameImporter.java`) supporting folder import, ZIP/ZIP64 data packs, 720p/900p/1080p render cap, and JIT cache clearing.
