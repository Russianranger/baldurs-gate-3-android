# Baldur's Gate 3 für Android (Clean-Room Lazy JIT & Self-Build AOT)

*[English Version](README.md)*

Ein unabhängiger, **100 % Clean-Room Dual-Mode**-Android-Port (`arm64-v8a`) (**vorgefertigte Clean-Room-Lazy-JIT-APK** + **reproduzierbarer Self-Build-ARM64-Dynarec-AOT-Pfad mit Lazy-JIT-Fallback**) mit direkter **Vulkan-1.3**-Bridge, **PulseAudio / ALSA → AAudio-MMAP**-Audio-Engine und zweisprachigem (**Deutsch / Englisch**) Launcher, um deine eigene Linux-/Steam-Deck-Kopie von *Baldur's Gate 3* auf leistungsstarken Android-Handhelds zu spielen.

> **Rechtlicher Hinweis:** Dieses Repository und die veröffentlichte Lazy-JIT-APK enthalten **keinerlei** urheberrechtlich geschützte Spieldateien, Assets, Shader, Skripte oder gelifteten Spielcode. Du benötigst deine eigene legal erworbene Linux-/Steam-Deck-Installation von *Baldur's Gate 3* (ca. 148 GB).

---

## Architektur

| Schicht | Umsetzung |
|---|---|
| **Dual-Mode Dynarec & JIT** (`jit/`) | Rust-Register-Pinned **ARM64 Dynarec (`v15`)** + **Cranelift**-Fallback (`iced-x86`), 8-Argument-`fast_sysv`-Aufrufe, direktes Hardware-`BL`/`B`- & ELF-PLT-Chaining, automatische ARM64-`LDAR`/`STLR`-TSO-Absicherung + LSE-Atomics für `LOCK`/Atomic-Funktionen, `.eh_frame` / `PT_GNU_EH_FRAME` (374.589 FDEs) und persistenter, ASLR-sicherer Disk-Cache (`bg3jit-v15-*.bin`). Unterstützt On-Device **Lazy JIT** und Host **Self-Build AOT (`bg3-aot`)** mit nahtlosem Lazy-JIT-Fallback. |
| **ELF64- & SysV-ABI-Runtime** (`runtime/`) | Lädt `bg3`, `libOsiris.so` und `libBink2x64.so` an festen virtuellen Adressen (`0x140000000`, `0x150000000`, `0x158000000`), löst 320.407 dynamische Relocations auf, brückt glibc/pthreads/TLS (`FS:`-Basis), 8-Kern-Pinning & 60-FPS-Pacer, übersetzt `MADV_FREE` → `MADV_DONTNEED` für sofortiges `mimalloc`-PSS-Reclaim, aktiviert BG3s natives Handheld-Profil (`SteamDeck=1`) und passt Allocator-Hints an Androids 39-Bit-VA-Raum an. |
| **Grafik** (`runtime/src/vk_bridge.c`) | Direkte native **Vulkan-1.3**-Bridge (`libvulkan.so`) inkl. `libadrenotools` Custom-Vulkan-Treiber-Import (`.zip`/`.so`), übersetzt `VK_KHR_xlib_surface` → `VK_KHR_android_surface` (`ANativeWindow*`), filtert Adreno-830-Subgroup-/FP16-Quirks, kantenerhaltendes **Wave64-Compute-VRS** (`4` Kacheln/Workgroup auf homogenen Innen-Tiles, `1×1` auf gemischten Haar-/Kanten-Uber-Tiles), Clean-Room-Zero-Shared-Memory-Dither-Resolve, sicheres Smooth-Pass-VRS (`1×1` G-Buffer/Decals für fehlerfreie Haare & Gesichter), UBWC-G-Buffer-Kompression & Vulkan-1.3-`STORE_OP_NONE` für Read-Only-Depth, ferne Sonnenkaskaden-Amortisierung (`k >= 2`), `MAILBOX`-Präsentation mit 120-FPS-Schutzlimit, adaptives VRAM-Budget und Swapchain-Stabilisierung (`VK_SUBOPTIMAL_KHR`, 720p/900p/1080p-Limit). |
| **Audio** (`runtime/src/pulse_bridge.c`, `alsa_bridge.c`) | In-Process PulseAudio- (`libpulse.so.0`) und ALSA- (`libasound.so.2`) Bridges, die Wwise-Audio (48 kHz Stereo Float32) direkt in einen lock-freien **AAudio-MMAP**-Ringpuffer (`LOW_LATENCY`, `nice -16`) streamen. |
| **Eingabe & Fenster** (`runtime/src/sdl2_bridge.c`, `android/`) | Vollständige 71-Funktionen-SDL2-Bridge mit nativer Hardware-Gamepad-Unterstützung (`SDL_CONTROLLERDEVICEADDED`, Sticks, Trigger, Steuerkreuz, Tasten), Touch-zu-Maus-Steuerung und automatischem virtuellem Overlay, das sich bei angeschlossenem Hardware-Controller automatisch ausblendet. |
| **Launcher** (`android/`) | Zweisprachiger **DE / EN** Android-Launcher mit Auflösungs-Auswahl (720p / 900p / 1080p), 60-FPS- / Nativ (Ohne FSR)- / Ausgewogen- / Eigene-Profilen, Savegame-Import/Export (`.lsv`/`.zip`), Custom-Vulkan-Treiber-Import (`.zip`/`.so`), Ordner-/ZIP64-Importer, JIT-Cache-Verwaltung, **Protokoll kopieren** und **Log für GitHub exportieren** via Android SAF. |

---

## Verifizierte Hardware-Performance (AYN Odin 3 · `v0.2.6`)

End-to-End getestet auf **AYN Odin 3** (Snapdragon 8 Elite / Qualcomm Adreno 830, 24 GB RAM, System-Adreno-Vulkan-1.3-Treiber):

- **Natives `1920×1080` OHNE FSR (`v0.2.6`, 100 % artefaktfreie Haare, Gesichter, Beleuchtung & Schatten, Profil `Nativ (Ohne FSR)` mit Medium/High-Texturen, 8× AF, Medium-Modellen, Bloom AN):**
  - **3D-Hauptmenü (Bhaal-Tempel):** gelockte **60,0 FPS** (`pace = 5,0 ms` Reserve)
  - **3D-Hauptmenü (Stadtansicht):** **46,1–46,4 FPS** (`avg = 21,6–21,7 ms`, `p95 = 22,3 ms`, `max = 22,7 ms`)
  - **Charaktererstellung (Gesicht & Haare Nahaufnahme):** **39–42 FPS** (+33 % gegenüber `31,6 FPS` unoptimiert, 100 % makellose Haarsträhnen & Gesichter)
  - **Akt 1 Nautiloide 3D-Gameplay:** **40,5–41,5 FPS** im Gameplay (**51,9 FPS** Intro-Cutscene, +62 % gegenüber `25,3 FPS` Baseline, null Flackern)
- **`1280×720` (Profil `60 FPS Leistung`, `v15`-Dynarec):**
  - **3D-Hauptmenü:** gelockte **60,0 FPS** (`16,7 ms` Framezeit, `4 ms` aktive CPU-Arbeit, **81 % User-CPU / 692 % Idle**, **48 % GPU**)
  - **Akt 3 Baldur's Gate Unterstadt (stark gemoddetes Savegame, 99 aktive Mods, 6 Party + 2 Beschwörungen):** **51,1–52,9 FPS** live (**54,5 FPS** pausiert), **67–70 % GPU-Last** (`wait=0.0 ms`), **359–392 % User-CPU / 362–396 % Idle** über 8 Kerne, **99,81 % Dynarec-Abdeckung** über `165.744` Funktionen
- **Audio:** 48 kHz Stereo Float32 über In-Process-PulseAudio → **AAudio MMAP** (`0` Underruns)
- **Steuerung:** Nahtloser automatischer Wechsel zwischen nativem **Xbox-/Steam-Deck-Controller-UI** (Kreismenüs, Sticks, Trigger, Tasten) und **Touch-zu-Maus PC-Hotbar-UI**

> **Erweiterte Vulkan-Overrides (`debug.bg3.env` / Umgebungsvariablen):** Alle artefaktfreien `v0.2.6`-GPU- & Fast-SysV-CPU-Optimierungen sind unter Android standardmäßig aktiv und lassen sich einzeln steuern: `BG3_CVRS=0|1|2|3` (Standard `3`, kantenerhaltendes Wave64-4-Tile-Compute-VRS auf homogenen Tiles, `1×1` auf gemischten Haar-/Kanten-Uber-Tiles), `BG3_FAST_DITHER=0|1` (Standard `1`), `BG3_VRS=0|1|2|4` (Standard `1`, sicheres Smooth-Pass-VRS, `1×1` G-Buffer/Decals), `BG3_UBWC=0|1` (Standard `1`, Vulkan-1.3-`STORE_OP_NONE` für RO-Depth), `BG3_NO_ZPRE=0|1|2` (Standard `0`, voller Depth-Prepass), `BG3_SHAD=0|1|2|3` (Standard `1`, nur ferne Sonnenkaskaden `k>=2`), `BG3_HALF_FOG=0|1` (Standard `0`), `BG3_PRESENT_MODE=mailbox|fifo` (Standard `mailbox`, wenn unterstützt).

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
- **RAM:** 8 GB Minimum (adaptiver `low_ram`-Modus aktiviert sich automatisch bei `<= 9,5 GB` mit `720p` + Low-Texturen, file-backed ELF-`.text`-Eviction, `mmap`-JIT-Cache und dynamischem `MemAvailable`-Vulkan-VRAM-Budget; **~2,4 GB PSS** im 3D-Menü / **~3,0–3,8 GB PSS** im Spiel); 16–24 GB empfohlen für Akt 3 + hohe Texturen / Mods
- **Speicher:** ca. 155 GB freier interner Speicher oder microSD-Karte (automatisch über `getExternalFilesDirs` erkannt) für die Linux-/Steam-Deck-Spieldaten (`bin/bg3`, `bin/libOsiris.so`, `bin/libBink2x64.so` und `Data/*.pak`)

---

## Installation der Spieldaten

1. Signierte APK (`baldurs-gate-3-android-*.apk`) installieren.
2. Deine Linux-/Steam-Deck-Installation von *Baldur's Gate 3* (`bin/` und `Data/`) übertragen via:
   - **Ordner wählen** im Launcher
   - **Datenpaket wählen (ZIP / ZIP64)** im Launcher
   - Direkt per USB nach `/sdcard/Android/data/ch.plum.bg3/files/game/`
3. Gewünschtes Render-Auflösungslimit (`720p`, `900p` oder `1080p`) und Profil wählen und auf **Spielen** tippen.

---

## Selbst bauen (Dual-Mode)

Benötigt Docker (Linux, macOS oder Windows mit WSL2 / Git Bash).

### Option A: Clean-Room Lazy-JIT-APK (keine Spieldateien beim Build nötig)

```sh
./build.sh --lazy
```

Erzeugt `out/baldurs-gate-3-android-<version>.apk` + `out/SHA256SUMS.txt` (`0` spielabgeleitete Symbole oder Bytes).

### Option B: Self-Build AOT-APK (ARM64 Dynarec `v15` + Lazy-JIT-Fallback, aus deiner eigenen PC-Kopie)

Übergib deinen Linux-/Steam-Deck-Ordner von *Baldur's Gate 3* (mit `bin/bg3`, `bin/libOsiris.so`, `bin/libBink2x64.so`) oder direkt `bin/bg3`. Deine Spieldateien werden im Docker-Container ausschließlich lesend (`:ro`) eingebunden und niemals verändert oder ins Repository übernommen:

```sh
./build.sh "/pfad/zu/Baldurs Gate 3"
# oder direkt:
./build.sh "/pfad/zu/Baldurs Gate 3/bin/bg3"
```

Unter Windows (WSL2) gib den `/mnt/c/...`-Pfad in der WSL2-Shell an (z. B. `./build.sh "/mnt/c/Games/Baldurs Gate 3 Linux"`).

`tools/build_android.sh` führt `bg3-aot` parallel auf allen CPU-Kernen aus, kreuzkompiliert die ELF64-Binaries mit BG3s Register-Pinned ARM64 Dynarec (`v15`) inkl. Cranelift-Fallback (`build/aot/bg3_aot_arm64.bin`), linkt das AOT-Bundle zusammen mit dem Lazy-JIT-Fallback in `libbg3port.so` und erzeugt `out/baldurs-gate-3-android-<version>-aot.apk` sowie `out/SHA256SUMS.txt`.

Für signierte Release-Builds `BG3_KEYSTORE`, `BG3_KEYSTORE_PASSWORD`, `BG3_KEY_ALIAS` und `BG3_KEY_PASSWORD` setzen. Weniger RAM? Nutze `JOBS=4 ./build.sh ...`.

---

## Clean-Room-Audit

```bash
python3 scripts/audit-clean-tree.py
```

Siehe [README.md](README.md) für die englische Version, [CHANGELOG.md](CHANGELOG.md) für die Versionshistorie und [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) für Lizenzhinweise.
