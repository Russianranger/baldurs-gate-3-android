#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
NDK=${NDK:-/sdk/ndk/27.3.13750724}
CLANG="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang"

echo "== [1/3] Generating clean-room icons"
python3 "$ROOT/tools/make_icon.py"

echo "== [2/3] Compiling libbg3port.so (arm64-v8a)"
mkdir -p "$ROOT/android/app/src/main/jniLibs/arm64-v8a"
"$CLANG" -shared -fPIC -O2 -g -Wall -Wextra -Wno-unused-parameter \
  -I"$ROOT/runtime/include" \
  "$ROOT/runtime/src/elf_loader.c" \
  "$ROOT/runtime/src/sysv_dispatch.c" \
  "$ROOT/runtime/src/libc_shim.c" \
  "$ROOT/runtime/src/pthread_shim.c" \
  "$ROOT/runtime/src/vk_bridge.c" \
  "$ROOT/runtime/src/sdl2_bridge.c" \
  "$ROOT/runtime/src/alsa_bridge.c" \
  "$ROOT/runtime/src/pulse_bridge.c" \
  "$ROOT/runtime/src/stubs_shim.c" \
  "$ROOT/android/native/android_main.c" \
  "$ROOT/jit/target/aarch64-linux-android/release/libbg3jit.a" \
  -landroid -laaudio -llog -lm -ldl \
  -Wl,-z,max-page-size=16384 \
  -o "$ROOT/android/app/src/main/jniLibs/arm64-v8a/libbg3port.so"

ls -lh "$ROOT/android/app/src/main/jniLibs/arm64-v8a/libbg3port.so"

echo "== [3/3] Building Android APK via Gradle"
cd "$ROOT/android"
printf "sdk.dir=%s\n" "${ANDROID_SDK:-/sdk}" > local.properties
./gradlew assembleRelease --no-daemon
mkdir -p "$ROOT/out"
cp "$ROOT/android/app/build/outputs/apk/release/"*.apk "$ROOT/out/baldurs-gate-3-android-0.1.0.apk"
ls -lh "$ROOT/out/baldurs-gate-3-android-0.1.0.apk"
