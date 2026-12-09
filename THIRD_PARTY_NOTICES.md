# Third-Party Notices

This project is an independent, clean-room on-device runtime and launcher for running your own legally acquired Linux / Steam Deck copy of *Baldur's Gate 3* on Android (`arm64-v8a`, Vulkan 1.3).

No copyrighted game binaries, shaders, scripts, textures, audio, or other game assets are included in this repository or its release APKs.

## Open-Source Components

- **Cranelift (`cranelift-codegen`, `cranelift-frontend`, `cranelift-module`, `cranelift-jit`, `cranelift-object`)** — Apache-2.0 WITH LLVM-exception (Bytecode Alliance).
- **iced-x86** — MIT License (0xd4d).
- **object / gimli / libc** — Apache-2.0 / MIT.
- **Android NDK / AAudio / Vulkan Headers** — Apache-2.0.

## Trademarks

*Baldur's Gate 3* and Larian Studios are trademarks of Larian Studios / Wizards of the Coast LLC. This project is unaffiliated with and not endorsed by Larian Studios or Wizards of the Coast.

- **libadrenotools** (`https://github.com/bylaws/libadrenotools`) — BSD-2-Clause License (optional custom Vulkan driver loader with automatic fallback to System Vulkan).
- **Mesa Turnip (`libvulkan_turnip.so`, v26.0.0-R8)** (`https://gitlab.freedesktop.org/mesa/mesa`, packaged via `https://github.com/K11MCH1/AdrenoToolsDrivers`) — MIT License (bundled Adreno 6xx/7xx Vulkan 1.4 driver, auto-selected on Adreno 6xx and legacy Vulkan <1.3 Adreno 7xx with automatic fallback to System Vulkan).
