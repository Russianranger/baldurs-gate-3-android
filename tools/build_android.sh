#!/bin/sh
# Build Baldur's Gate 3 Android APK (arm64-v8a, 16-KiB aligned):
#   Clean-Room Lazy JIT APK (default, zero game files needed):
#     tools/build_android.sh --lazy                     -> out/baldurs-gate-3-android-<ver>.apk
#   Self-Build AOT APK (ARM64 Dynarec v15 + Lazy-JIT fallback from your own Linux/Steam Deck copy):
#     tools/build_android.sh "/path/to/Baldurs Gate 3"  -> out/baldurs-gate-3-android-<ver>-aot.apk
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SDK=${ANDROID_SDK:-/sdk}
NDK=${NDK:-$SDK/ndk/27.3.13750724}
CMAKE=${CMAKE:-$SDK/cmake/3.31.6/bin/cmake}
NINJA=${NINJA:-$SDK/cmake/3.31.6/bin/ninja}
CLANG="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang"
CLANGXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang++"
STRIP="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
AR="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-ar"
JOBS=${JOBS:-$(nproc)}

LAZY=1
AOT_SRC=""
if [ "${1:-}" != "" ] && [ "${1:-}" != "--lazy" ]; then
  LAZY=0
  AOT_SRC="$1"
  [ -e "$AOT_SRC" ] || { echo "error: game path not found: $AOT_SRC"; exit 1; }
fi

sh "$ROOT/tools/fetch_deps.sh"

echo "== [1/6] Generating clean-room icons"
python3 "$ROOT/tools/make_icon.py"

echo "== [2/6] Building clean-room ARM64 Dynarec / Cranelift library (libbg3jit.a)"
export CC_aarch64_linux_android="$CLANG"
export AR_aarch64_linux_android="$AR"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG"
(cd "$ROOT/jit" && cargo build --release --target aarch64-linux-android --lib)

AOT_OBJ=""
if [ "$LAZY" = "0" ]; then
  echo "== [3/6] AOT cross-compiling ELF64 binaries -> ARM64 Dynarec v15 bundle ($JOBS threads)"
  (cd "$ROOT/jit" && cargo build --release --bin bg3-aot)
  mkdir -p "$ROOT/build/aot"
  AOT_BIN="$ROOT/build/aot/bg3_aot_arm64.bin"
  "$ROOT/jit/target/release/bg3-aot" "$AOT_SRC" "$AOT_BIN" --target aarch64 --jobs "$JOBS"
  AOT_ASM="$ROOT/build/aot/aot_bundle.S"
  cat > "$AOT_ASM" <<EOF
.section .rodata.aot_bundle,"a",@progbits
.balign 16
.globl bg3_aot_bundle_start
.hidden bg3_aot_bundle_start
bg3_aot_bundle_start:
  .incbin "$AOT_BIN"
.globl bg3_aot_bundle_end
.hidden bg3_aot_bundle_end
bg3_aot_bundle_end:
EOF
  AOT_OBJ="$ROOT/build/aot/aot_bundle.o"
  "$CLANG" -fPIC -c "$AOT_ASM" -o "$AOT_OBJ"
else
  echo "== [3/6] Skipping AOT bundle (--lazy clean-room build)"
fi

JNILIBS="$ROOT/android/app/src/main/jniLibs/arm64-v8a"
mkdir -p "$JNILIBS"

ADRENO_FLAGS=""
ADRENO_LIBS=""
if [ -f "$ROOT/third_party/libadrenotools/CMakeLists.txt" ]; then
  echo "== [4/6] Compiling libadrenotools + hook libraries (16-KiB aligned)"
  ABD="$ROOT/build/adrenotools-arm64"
  "$CMAKE" -S "$ROOT/third_party/libadrenotools" -B "$ABD" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-29 \
    -DANDROID_STL=c++_static \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-z,max-page-size=16384"
  "$NINJA" -C "$ABD" -j"$JOBS" adrenotools main_hook file_redirect_hook gsl_alloc_hook hook_impl
  for h in libmain_hook.so libfile_redirect_hook.so libgsl_alloc_hook.so libhook_impl.so; do
    SRC=$(find "$ABD" -name "$h" | head -n1)
    [ -n "$SRC" ] && "$STRIP" --strip-unneeded -o "$JNILIBS/$h" "$SRC"
  done
  ADRENO_FLAGS="-DBG3_ADRENOTOOLS=1 -I$ROOT/third_party/libadrenotools/include"
  ADRENO_LIBS="$ABD/libadrenotools.a $ABD/lib/linkernsbypass/liblinkernsbypass.a -Wl,--exclude-libs,libadrenotools.a:liblinkernsbypass.a"
fi

OBJ_DIR="$ROOT/build/obj-lazy"
[ "$LAZY" = "0" ] && OBJ_DIR="$ROOT/build/obj-aot"
echo "== [5/6] Compiling libbg3port.so (arm64-v8a, 16-KiB aligned, lazy=$LAZY)"
mkdir -p "$OBJ_DIR"
"$CLANGXX" -fPIC -O2 -g -std=c++17 -Wall -Wextra -Wno-unused-parameter \
  $ADRENO_FLAGS \
  -c "$ROOT/android/native/vk_driver.cpp" \
  -o "$OBJ_DIR/vk_driver.o"

C_OBJS=""
for src in \
  "$ROOT/runtime/src/elf_loader.c" \
  "$ROOT/runtime/src/sysv_dispatch.c" \
  "$ROOT/runtime/src/libc_shim.c" \
  "$ROOT/runtime/src/pthread_shim.c" \
  "$ROOT/runtime/src/vk_bridge.c" \
  "$ROOT/runtime/src/sdl2_bridge.c" \
  "$ROOT/runtime/src/alsa_bridge.c" \
  "$ROOT/runtime/src/pulse_bridge.c" \
  "$ROOT/runtime/src/stubs_shim.c" \
  "$ROOT/android/native/android_main.c"; do
  obj="$OBJ_DIR/$(basename "$src" .c).o"
  "$CLANG" -fPIC -O3 -g -Wall -Wextra -Wno-unused-parameter \
    -I"$ROOT/runtime/include" -c "$src" -o "$obj"
  C_OBJS="$C_OBJS $obj"
done

"$CLANGXX" -shared -static-libstdc++ \
  $C_OBJS \
  "$OBJ_DIR/vk_driver.o" \
  $AOT_OBJ \
  $ADRENO_LIBS \
  "$ROOT/jit/target/aarch64-linux-android/release/libbg3jit.a" \
  -landroid -laaudio -llog -lm -ldl \
  -Wl,-z,max-page-size=16384 \
  -o "$OBJ_DIR/libbg3port.unstripped.so"
"$STRIP" --strip-unneeded -o "$JNILIBS/libbg3port.so" "$OBJ_DIR/libbg3port.unstripped.so"

if [ -f "$ROOT/third_party/turnip/libvulkan_turnip.so" ]; then
  cp -f "$ROOT/third_party/turnip/libvulkan_turnip.so" "$JNILIBS/libvulkan_turnip.so"
fi

ls -lh "$JNILIBS"

echo "== [6/6] Building Android APK via Gradle"
export BG3_LAZY_JIT="$LAZY"
cd "$ROOT/android"
printf "sdk.dir=%s\n" "$SDK" > local.properties
rm -rf "$ROOT/android/app/build/outputs/apk" "$ROOT/android/app/build/intermediates/apk"
./gradlew assembleRelease --no-daemon
VER=$(sed -n 's/.*versionName = "\(.*\)".*/\1/p' "$ROOT/android/app/build.gradle.kts")
mkdir -p "$ROOT/out"
if [ "$LAZY" = "1" ]; then
  OUT_APK="$ROOT/out/baldurs-gate-3-android-$VER.apk"
else
  OUT_APK="$ROOT/out/baldurs-gate-3-android-$VER-aot.apk"
fi
cp "$ROOT/android/app/build/outputs/apk/release/"*.apk "$OUT_APK"
if [ -n "${BG3_KEYSTORE:-}" ] && [ -f "$BG3_KEYSTORE" ]; then
  "$SDK/build-tools/35.0.0/apksigner" sign \
    --ks "$BG3_KEYSTORE" \
    --ks-pass "pass:${BG3_KEYSTORE_PASSWORD:-}" \
    --ks-key-alias "${BG3_KEY_ALIAS:-}" \
    --key-pass "pass:${BG3_KEY_PASSWORD:-}" \
    --v1-signing-enabled false \
    --v2-signing-enabled true \
    --v3-signing-enabled true \
    --v4-signing-enabled false \
    "$OUT_APK"
fi
(cd "$ROOT/out" && sha256sum "$(basename "$OUT_APK")" > SHA256SUMS.txt)
ls -lh "$OUT_APK"
cat "$ROOT/out/SHA256SUMS.txt"
