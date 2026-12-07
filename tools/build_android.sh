#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SDK=${ANDROID_SDK:-/sdk}
NDK=${NDK:-$SDK/ndk/27.3.13750724}
CMAKE=${CMAKE:-$SDK/cmake/3.31.6/bin/cmake}
NINJA=${NINJA:-$SDK/cmake/3.31.6/bin/ninja}
CLANG="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang"
CLANGXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang++"
STRIP="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
JOBS=${JOBS:-$(nproc)}

sh "$ROOT/tools/fetch_deps.sh"

echo "== [1/4] Generating clean-room icons"
python3 "$ROOT/tools/make_icon.py"

JNILIBS="$ROOT/android/app/src/main/jniLibs/arm64-v8a"
mkdir -p "$JNILIBS"

ADRENO_FLAGS=""
ADRENO_LIBS=""
if [ -f "$ROOT/third_party/libadrenotools/CMakeLists.txt" ]; then
  echo "== [2/4] Compiling libadrenotools + hook libraries (16-KiB aligned)"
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

echo "== [3/4] Compiling libbg3port.so (arm64-v8a, 16-KiB aligned)"
mkdir -p "$ROOT/build/obj"
"$CLANGXX" -fPIC -O2 -g -std=c++17 -Wall -Wextra -Wno-unused-parameter \
  $ADRENO_FLAGS \
  -c "$ROOT/android/native/vk_driver.cpp" \
  -o "$ROOT/build/obj/vk_driver.o"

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
  obj="$ROOT/build/obj/$(basename "$src" .c).o"
  "$CLANG" -fPIC -O3 -g -Wall -Wextra -Wno-unused-parameter \
    -I"$ROOT/runtime/include" -c "$src" -o "$obj"
  C_OBJS="$C_OBJS $obj"
done

"$CLANGXX" -shared -static-libstdc++ \
  $C_OBJS \
  "$ROOT/build/obj/vk_driver.o" \
  $ADRENO_LIBS \
  "$ROOT/jit/target/aarch64-linux-android/release/libbg3jit.a" \
  -landroid -laaudio -llog -lm -ldl \
  -Wl,-z,max-page-size=16384 \
  -o "$ROOT/build/obj/libbg3port.unstripped.so"
"$STRIP" --strip-unneeded -o "$JNILIBS/libbg3port.so" "$ROOT/build/obj/libbg3port.unstripped.so"

ls -lh "$JNILIBS"

echo "== [4/4] Building Android APK via Gradle"
cd "$ROOT/android"
printf "sdk.dir=%s\n" "$SDK" > local.properties
./gradlew assembleRelease --no-daemon
VER=$(sed -n 's/.*versionName = "\(.*\)".*/\1/p' "$ROOT/android/app/build.gradle.kts")
mkdir -p "$ROOT/out"
OUT_APK="$ROOT/out/baldurs-gate-3-android-$VER.apk"
cp "$ROOT/android/app/build/outputs/apk/release/"*.apk "$OUT_APK"
(cd "$ROOT/out" && sha256sum "$(basename "$OUT_APK")" > SHA256SUMS.txt)
ls -lh "$OUT_APK"
cat "$ROOT/out/SHA256SUMS.txt"
