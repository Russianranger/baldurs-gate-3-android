# Baldur's Gate 3 für Android (Clean-Room Lazy JIT)

Eine unabhängige, **100 % Clean-Room** On-Device x86-64 → ARM64 **Cranelift Lazy-JIT**-Runtime mit direkter **Vulkan-1.3**-Bridge, **PulseAudio / ALSA → AAudio-MMAP**-Audio-Engine und zweisprachigem (**Deutsch / Englisch**) Android-Launcher, um deine eigene Linux-/Steam-Deck-Kopie von *Baldur's Gate 3* auf leistungsstarken Android-Handhelds zu spielen.

> **Rechtlicher Hinweis:** Dieses Repository enthält **keinerlei** urheberrechtlich geschützte Spieldateien, Assets, Shader, Skripte oder gelifteten Spielcode. Du benötigst deine eigene legal erworbene Linux-/Steam-Deck-Installation von *Baldur's Gate 3* (ca. 148 GB).

---

## Architektur

| Schicht | Umsetzung |
|---|---|
| **On-Device Lazy JIT** (`jit/`) | Rust (`cranelift-codegen` + `iced-x86`), kompiliert x86-64-ELF64-Funktionen (`bg3`, `libOsiris.so`, `libBink2x64.so`) verzögert beim ersten Aufruf über `.eh_frame` / `PT_GNU_EH_FRAME` (374.589 FDEs), automatische Hardware-ARM64-`LDAR`/`STLR`-TSO-Absicherung für `LOCK`/Atomic-Funktionen und persistenter, ASLR-sicherer Disk-Cache (`bg3jit-v2-*.bin`). |
| **ELF64- & SysV-ABI-Runtime** (`runtime/`) | Lädt `bg3`, `libOsiris.so` und `libBink2x64.so` an festen virtuellen Adressen (`0x140000000`, `0x150000000`, `0x158000000`), löst 320.407 dynamische Relocations auf, brückt glibc/pthreads/TLS (`FS:`-Basis), übersetzt `MADV_FREE` → `MADV_DONTNEED` für sofortiges `mimalloc`-PSS-Reclaim, aktiviert BG3s natives Handheld-Profil (`SteamDeck=1`) und passt Allocator-Hints an Androids 39-Bit-VA-Raum an. |
| **Grafik** (`runtime/src/vk_bridge.c`) | Direkte native **Vulkan-1.3**-Bridge (`libvulkan.so`), übersetzt `VK_KHR_xlib_surface` → `VK_KHR_android_surface` (`ANativeWindow*`), filtert fehlerhafte Adreno-830-Subgroup-/FP16-Extensions (`VK_EXT_subgroup_size_control`, `VK_KHR_shader_float16_int8`), begrenzt gemeldeten Unified-VRAM auf 6 GiB und stabilisiert die Swapchain (`VK_SUBOPTIMAL_KHR`, Auflösungs-Limit). |
| **Audio** (`runtime/src/pulse_bridge.c`, `alsa_bridge.c`) | In-Process PulseAudio- (`libpulse.so.0`) und ALSA- (`libasound.so.2`) Bridges, die Wwise-Audio (48 kHz Stereo Float32) direkt in einen lock-freien **AAudio-MMAP**-Ringpuffer (`LOW_LATENCY`, `nice -16`) streamen. |
| **Eingabe & Fenster** (`runtime/src/sdl2_bridge.c`, `android/`) | Vollständige 71-Funktionen-SDL2-Bridge mit nativer Hardware-Gamepad-Unterstützung (`SDL_CONTROLLERDEVICEADDED`, Sticks, Trigger, Steuerkreuz, Tasten), Touch-zu-Maus-Steuerung und automatischem virtuellem Overlay, das sich bei angeschlossenem Hardware-Controller automatisch ausblendet. |
| **Launcher** (`android/`) | Zweisprachiger **DE / EN** Android-Launcher (folgt automatisch der Systemsprache) mit Auflösungs-Auswahl (720p / 900p / 1080p), Ordner-/ZIP64-Importer und JIT-Cache-Verwaltung. |

---

## Verifizierte Hardware-Performance (AYN Odin 3)

End-to-End getestet auf **AYN Odin 3** (Snapdragon 8 Elite / Qualcomm Adreno 830, 24 GB RAM, 1280×720 Vulkan 1.3):

- **Hauptmenü (Baldur's Gate & Bhaal-Tempel):** gelockte **30,0 FPS**, ca. 2,7 GB PSS (~530 MB Grafik)
- **Live-3D-Gameplay auf dem Nautiloiden (`TUT_Avernus_C`):** **24–30 FPS**, **4,0–4,6 GB PSS** (~1,3 GB Grafik), **38–39 °C** Akkutemperatur
- **Audio:** 48 kHz Stereo Float32 über In-Process-PulseAudio → **AAudio MMAP** (`0` Underruns über 29.000+ Audioblöcke)
- **Steuerung:** Nahtloser automatischer Wechsel zwischen nativem **Xbox-/Steam-Deck-Controller-UI** (Kreismenüs, Sticks, Trigger, Tasten) und **Touch-zu-Maus PC-Hotbar-UI**

| Launcher (DE / EN) | Hauptmenü (Controller-UI) |
|---|---|
| ![Launcher](docs/shot_launcher.png) | ![Hauptmenü](docs/shot_menu.png) |

| Nautiloide 3D-Gameplay (Touch / Hotbar) | Nautiloide 3D-Gameplay (Controller-Kreismenü) |
|---|---|
| ![Nautiloide Gameplay](docs/shot_nautiloid.png) | ![Kreismenü](docs/shot_radial.png) |

---

## Voraussetzungen

- **Architektur:** `arm64-v8a`, Android 10+ (API 29+)
- **GPU:** Vulkan 1.3 mit vollständiger Hardware-BC1–BC7-Kompression, Geometry-/Tessellation-Shadern, Descriptor Indexing, Timeline Semaphores, Buffer Device Address und Dynamic Rendering (z. B. **Qualcomm Adreno 830 / Snapdragon 8 Elite**, getestet auf **AYN Odin 3**)
- **RAM:** 16 GB+ empfohlen (getestet auf 24 GB AYN Odin 3)
- **Speicher:** ca. 150 GB freier interner Speicher für die Linux-/Steam-Deck-Spieldaten (`bin/bg3`, `bin/libOsiris.so`, `bin/libBink2x64.so` und `Data/*.pak`)

---

## Installation der Spieldaten

1. Signierte APK (`baldurs-gate-3-android-*.apk`) installieren.
2. Deine Linux-/Steam-Deck-Installation von *Baldur's Gate 3* (`bin/` und `Data/`) übertragen via:
   - **Ordner wählen** im Launcher
   - **Datenpaket wählen (ZIP / ZIP64)** im Launcher
   - Direkt per USB nach `/sdcard/Android/data/ch.plum.bg3/files/game/`
3. Gewünschtes Render-Auflösungslimit (`720p`, `900p` oder `1080p`) wählen und auf **Spielen** tippen.

---

## Selbst bauen

```bash
# 1. Rust Cranelift Lazy JIT für arm64-v8a kompilieren
cd jit
cargo build --release --target aarch64-linux-android

# 2. libbg3port.so und Android-APK bauen
cd ..
./tools/build_android.sh
```

Für signierte Release-Builds `BG3_KEYSTORE`, `BG3_KEYSTORE_PASSWORD`, `BG3_KEY_ALIAS` und `BG3_KEY_PASSWORD` setzen.

---

## Clean-Room-Audit

```bash
python3 scripts/audit-clean-tree.py
```

Siehe [README.md](README.md) für die englische Version und [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) für Lizenzhinweise.
