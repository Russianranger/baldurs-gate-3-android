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
| **Grafik** (`runtime/src/vk_bridge.c`, `android/native/vk_driver.cpp`) | Direkte native **Vulkan-1.3**-Bridge (`libvulkan.so`) inkl. gebündeltem MIT-**Mesa Turnip `v26.0.0-R8`** (Vulkan `1.4.335`) & `libadrenotools` Custom-Treiber-Import (`.zip`/`.so`). Aktiviert Turnip automatisch auf **Adreno 6xx** und älteren Vulkan-`<1.3`-**Adreno 7xx** (z. B. Tab S8 Adreno 730 inkl. `TU_DEBUG=flushall` Nautiloid-Stabilitätsfix) und belässt **Adreno 7xx `>=1.3`**, **Adreno 8xx (Odin 3)** sowie **Mali/Xclipse** auf System-Vulkan. Natives `1×1`-Per-Pixel-Deferred-Lighting (`BG3_CVRS=0` Standard, optional Wave64-Compute-VRS), Zero-Shared-Memory-Dither-Resolve, UBWC-G-Buffer-Kompression & Vulkan-1.3-`STORE_OP_NONE` für Read-Only-Depth, native `FIFO`-Präsentation abgestimmt auf 60 Hz, adaptives `MemAvailable`-VRAM-Budget und Non-16:9-Swapchain-/Cutout-Skalierung. |
| **Audio** (`runtime/src/pulse_bridge.c`, `alsa_bridge.c`) | In-Process PulseAudio- (`libpulse.so.0`) und ALSA- (`libasound.so.2`) Bridges, die Wwise-Audio (48 kHz Stereo Float32) direkt in einen lock-freien **AAudio-MMAP**-Ringpuffer (`LOW_LATENCY`, `nice -16`) streamen. |
| **Eingabe & Fenster** (`runtime/src/sdl2_bridge.c`, `android/`) | Vollständige 71-Funktionen-SDL2-Bridge mit nativer Hardware-Gamepad-Unterstützung (`SDL_CONTROLLERDEVICEADDED`, Sticks, Trigger, Steuerkreuz, Tasten), Touch-zu-Maus-Steuerung und automatischem virtuellem Overlay, das sich bei angeschlossenem Hardware-Controller automatisch ausblendet. |
| **Launcher** (`android/`) | Zweisprachiger **DE / EN** Android-Launcher mit Auflösungs-Auswahl (`720p` / `900p` / `1080p`), Non-16:9-Bildformat-Modi (**Natives Display (Ohne Balken)** / **16:9 Strecken** / **16:9 Einpassen** + Cutout-Vollbild), `60 FPS` / `Nativ (Ohne FSR)` / `Ausgewogen` / `Eigene`-Profilen, Savegame-Import/Export (`.lsv`/`.zip`), Custom-Vulkan-Treiber-Import (`.zip`/`.so`), internem + microSD Ordner-/ZIP64-Importer, JIT-Cache-Verwaltung, **Protokoll kopieren** und **Log für GitHub exportieren** via Android SAF. |

---

## Verifizierte Hardware-Performance: High-End vs. 8-GB-Einstiegsklasse (`v0.2.10`)

Direkter End-to-End-Hardware-Vergleich zwischen einem **High-End-24-GB-Flaggschiff-Handheld** und einem **8-GB-RAM-/Adreno-730-Einstiegsgerät**:

| Metrik / Szene | High-End: **AYN Odin 3** | Einstiegsklasse (8 GB): **Samsung Galaxy Tab S8 Ultra (`SM-X900`)** |
|---|---|---|
| **SoC / GPU** | Snapdragon 8 Elite · **Adreno 830** | Snapdragon 8 Gen 1 · **Adreno 730** |
| **RAM & OS** | **24 GB RAM** · Android 15 | **8 GB RAM** (`7.292 MiB` phys.) · Android 16 |
| **Spielspeicher** | Interner UFS (`~155 GB`) | **microSD-Karte** (`154,9 GB`, automatisch via `getExternalFilesDirs` erkannt) |
| **Aktiver Vulkan-Treiber (`Auto`)** | System-Adreno-Vulkan `1.3` | Gebündelter **Mesa Turnip `v26.0.0-R8`** (Vulkan `1.4.335`, `libadrenotools`, `TU_DEBUG=flushall`) — eliminiert Qualcomms `512.615.98` schwarze `16×16`-Kacheln & spart `~1,1 GiB` PSS |
| **Display & Rendermodus** | `16:9` · `1920×1080` Nativ (Ohne FSR) oder `1280×720` | `16:10` (`2960×1848`) · **`1152×720` Natives Display** (randlos ohne schwarze Balken) + automatischer `low_ram`-Modus (`<= 9,5 GB`) |
| **3D-Hauptmenü (Bhaal-Tempel)** | **60,0 FPS** gelockt (`1080p` Nativ, `5,0 ms` Reserve) | **16,0–16,6 FPS** (`720p`, `avg 60–62 ms`, `0` Glitches) |
| **3D-Hauptmenü (Stadtansicht)** | **46,1–46,4 FPS** (`1080p` Nativ) / **60,0 FPS** (`720p`) | **15,5–16,5 FPS** (`720p`, `avg 61–64 ms`, `0` schwarze Kacheln) |
| **Charaktererstellung (Nahaufnahme)** | **39–42 FPS** (`1080p` Nativ, makellose Haare & Gesichter) | Fehlerfrei unter Turnip (`720p`) |
| **Akt 1 Nautiloide (3D-Gameplay)** | **40,5–41,5 FPS** Gameplay / **51,9 FPS** Cutscene (`1080p` Nativ) | **15–17 FPS** Live-3D-Gameplay (`720p`, `avg 60–66 ms`, `0` schwarze Kacheln, `0` `DEVICE_LOST`) |
| **Akt 3 Baldur's Gate Unterstadt** *(99 Mods, 6 Party + 2 Beschwörungen)* | **51,1–52,9 FPS** live / **54,5 FPS** pausiert (`720p`, 67–70 % GPU) | Auf 8 GB RAM nicht empfohlen *(16–24 GB für Akt 3 & große Mod-Listen empfohlen)* |
| **RAM-Bedarf (Akt 1 Nautiloide)** | Großzügige Reserve (`~3,8 GiB` PSS mit `low_ram`, `24 GB` gesamt) | **`TOTAL PSS: 4,67 GiB`** (`RSS: 3,45 GiB`, `Swap PSS: 1,26 GiB`, `Graphics: 1,92 GiB`, **`MemAvailable: 1,29 GiB` frei**, `0` `lmkd`-Kills ggü. `5,80 GiB` auf Stock-Qualcomm) |
| **Spielbarkeit gesamt** | **Flüssige 40–60 FPS** bis Akt 3 & mit vielen Mods | **Startbar & spielbar (~15–17 FPS)** in Akt 1 ohne Grafikfehler & mit stabiler 8-GB-RAM-Reserve |

### Detailergebnisse

- **High-End — AYN Odin 3 (Snapdragon 8 Elite / Adreno 830, 24 GB RAM):**
  - **Natives `1920×1080` OHNE FSR (Profil `Nativ (Ohne FSR)` mit TAA + CAS, hohen Texturen, 16× AF):** gelockte `60,0 FPS` im Bhaal-Tempel-Menü, `46,1–46,4 FPS` Stadtansicht (`p95 = 22,3 ms`), `39–42 FPS` Charaktererstellung, `40,5–41,5 FPS` Akt 1 Nautiloide Gameplay (`51,9 FPS` Intro-Cutscene).
  - **`1280×720` (Profil `60 FPS Leistung`, `v15`-Dynarec):** gelockte `60,0 FPS` im 3D-Hauptmenü (`48 %` GPU, `81 %` User-CPU), **`51,1–52,9 FPS`** live in der stark gemoddeten Akt-3-Unterstadt von Baldur's Gate (99 aktive Mods, 6 Party + 2 Beschwörungen, `67–70 %` GPU, `99,81 %` Dynarec-Abdeckung über `165.744` Funktionen).
- **Einstiegsklasse (8 GB) — Samsung Galaxy Tab S8 Ultra (`SM-X900`, Snapdragon 8 Gen 1 / Adreno 730, 8 GB RAM):**
  - **Out of the Box** getestet (`v0.2.9` / `v0.2.10`, `Vulkan-Treiber: Auto`, `720p`, `60 FPS Leistung`, `Natives Display (Ohne Balken)`, null Debug-Props, 154,9 GB Spieldaten auf microSD).
  - Samsungs Stock-Qualcomm-Treiber `512.615.98` (Vulkan `1.1.128`) zeigt massive schwarze `16×16`-Compute-Kacheln, Nebel-Aussetzer und `5,80 GiB` PSS; **Auto-Turnip** wechselt automatisch auf den gebündelten **Mesa Turnip `v26.0.0-R8`** (Vulkan `1.4.335`) + `TU_DEBUG=flushall` und liefert **100 % fehlerfreie** Grafik in Hauptmenü, Charaktererstellung und Akt-1-Nautiloide-3D-Gameplay bei **`15–17 FPS`**, **`4,67 GiB TOTAL PSS`** und **`1,29 GiB MemAvailable`** Reserve (null `lmkd`-OOM-Kills).
  - Auf `16:10`-Displays (`2960×1848`) rendert `v0.2.10` nativ in **`1152×720`** randlos ohne schwarze Balken.
- **Audio & Steuerung (beide Klassen):** 48 kHz Stereo Float32 über In-Process-PulseAudio → **AAudio MMAP** (`0` Underruns); nahtloser automatischer Wechsel zwischen nativem **Xbox-/Steam-Deck-Controller-UI** und **Touch-zu-Maus PC-Hotbar-UI**.

> **Erweiterte Vulkan-Overrides (`debug.bg3.env` / Umgebungsvariablen):** Die Android-Standardwerte (`v0.2.8+`) priorisieren scharfes, flackerfreies `1×1`-Rendering: `BG3_CVRS=0|1|2|3` (Standard `0`, natives `1×1`-Per-Pixel-Deferred-Lighting; `3` aktiviert kantenerhaltendes Wave64-Compute-VRS für extra FPS in 1080p), `BG3_FAST_DITHER=0|1` (Standard `1`), `BG3_UBWC=0|1` (Standard `1`, Vulkan-1.3-`STORE_OP_NONE` für RO-Depth), `BG3_VRS=0|1|2|4` (Standard `0`), `BG3_SHAD=0|1|2|3` (Standard `0`), `BG3_NO_ZPRE=0|1|2` (Standard `0`), `BG3_HALF_FOG=0|1` (Standard `0`), `BG3_PRESENT_MODE=fifo|mailbox` (Standard `fifo`), `BG3_LOW_RAM=0|1` (automatisch bei `<= 9,5 GB`).

### Screenshots — High-End (AYN Odin 3 · Adreno 830 · 24 GB)

| Launcher (DE / EN) | Hauptmenü (Controller-UI) |
|---|---|
| ![Launcher](docs/shot_launcher.png) | ![Hauptmenü](docs/shot_menu.png) |

| Nautiloide 3D-Gameplay (Touch / Hotbar) | Nautiloide 3D-Gameplay (Controller-Kreismenü) |
|---|---|
| ![Nautiloide Gameplay](docs/shot_nautiloid.png) | ![Kreismenü](docs/shot_radial.png) |

### Screenshots — Einstiegsklasse 8 GB (Samsung Galaxy Tab S8 Ultra · Adreno 730 · Auto-Turnip `v26.0.0-R8`)

| 3D-Hauptmenü Stadtansicht (`15,5–16,5 FPS`, 0 schwarze Kacheln) | 3D-Hauptmenü Bhaal-Tempel (`16,0–16,6 FPS`) |
|---|---|
| ![Tab S8 Ultra Stadtansicht](docs/shot_tabs8_menu.jpg) | ![Tab S8 Ultra Bhaal-Tempel](docs/shot_tabs8_bhaal.jpg) |

| Akt 1 Nautiloide Live-3D-Gameplay (`15–17 FPS`, `4,67 GiB` PSS, `1,29 GiB` frei) |
|---|
| ![Tab S8 Ultra Nautiloide Gameplay](docs/shot_tabs8_nautiloid.jpg) |

---

## Voraussetzungen

- **Architektur:** `arm64-v8a`, Android 10+ (API 29+)
- **GPU:** Vulkan 1.3 mit vollständiger Hardware-BC1–BC7-Kompression, Geometry-/Tessellation-Shadern, Descriptor Indexing, Timeline Semaphores, Buffer Device Address und Dynamic Rendering (z. B. **Adreno 830 / Snapdragon 8 Elite** auf System-Vulkan, oder **Adreno 730 / Adreno 6xx** über den gebündelten **Auto-Turnip `v26.0.0-R8`** Vulkan `1.4.335`)
- **RAM:** **8 GB Minimum** (verifiziert auf **Samsung Galaxy Tab S8 Ultra**: automatischer `low_ram`-Modus bei `<= 9,5 GB` mit `720p`, file-backed ELF-`.text`-Eviction, `mmap`-JIT-Cache und dynamischem `MemAvailable`-Vulkan-VRAM-Budget — **`4,67 GiB` TOTAL PSS** / **`1,29 GiB` frei** in Akt 1 Nautiloide); **16–24 GB empfohlen** für 40–60 FPS, hohe 1080p-Texturen und Akt 3 / viele Mods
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
