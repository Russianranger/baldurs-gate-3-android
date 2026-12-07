#!/bin/sh
# Build Baldur's Gate 3 Android APK in Docker (Dual-Mode):
#   Clean-Room Lazy JIT APK (zero game files needed at build time):
#     ./build.sh --lazy
#   Self-Build AOT APK (precompiled ARM64 Dynarec v15 + Lazy-JIT fallback from your own Linux/Steam Deck copy):
#     ./build.sh "/path/to/Baldurs Gate 3"
#     ./build.sh "/path/to/Baldurs Gate 3/bin/bg3"
# Optional env: JOBS=8, FORCE=1, IMAGE=bg3-build,
#               BG3_KEYSTORE, BG3_KEYSTORE_PASSWORD, BG3_KEY_ALIAS, BG3_KEY_PASSWORD
set -e
ROOT=$(cd "$(dirname "$0")" && pwd)
IMAGE=${IMAGE:-bg3-build}

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "== building Docker image $IMAGE (first run only)"
  docker build --platform linux/amd64 -t "$IMAGE" "$ROOT/docker"
fi

if [ -z "${1:-}" ] || [ "${1:-}" = "--lazy" ]; then
  exec docker run --rm --platform linux/amd64 \
    -v "$ROOT":/w \
    -w /w \
    -e JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}" \
    -e FORCE="${FORCE:-}" \
    -e BG3_KEYSTORE="${BG3_KEYSTORE:-}" \
    -e BG3_KEYSTORE_PASSWORD="${BG3_KEYSTORE_PASSWORD:-}" \
    -e BG3_KEY_ALIAS="${BG3_KEY_ALIAS:-}" \
    -e BG3_KEY_PASSWORD="${BG3_KEY_PASSWORD:-}" \
    "$IMAGE" sh tools/build_android.sh --lazy
fi

IN=$1
[ -e "$IN" ] || { echo "error: path does not exist: $IN"; exit 2; }
if [ -d "$IN" ]; then
  MOUNT=$(cd "$IN" && pwd)
  ARG=/game
else
  MOUNT=$(cd "$(dirname "$IN")" && pwd)
  ARG="/game/$(basename "$IN")"
fi

exec docker run --rm --platform linux/amd64 \
  -v "$ROOT":/w \
  -v "$MOUNT":/game:ro \
  -w /w \
  -e JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}" \
  -e FORCE="${FORCE:-}" \
  -e BG3_KEYSTORE="${BG3_KEYSTORE:-}" \
  -e BG3_KEYSTORE_PASSWORD="${BG3_KEYSTORE_PASSWORD:-}" \
  -e BG3_KEY_ALIAS="${BG3_KEY_ALIAS:-}" \
  -e BG3_KEY_PASSWORD="${BG3_KEY_PASSWORD:-}" \
  "$IMAGE" sh tools/build_android.sh "$ARG"
