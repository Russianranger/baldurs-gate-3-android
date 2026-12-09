#!/bin/sh
# Fetch optional third-party open-source dependencies (never committed):
#   - libadrenotools (BSD-2-Clause, custom Vulkan driver loader for Android)
#   - Mesa Turnip v26.0.0-R8 (MIT, Adreno 6xx/7xx Vulkan 1.4 driver)
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TP="$ROOT/third_party"
mkdir -p "$TP"
if [ ! -d "$TP/libadrenotools/.git" ]; then
  git clone -q --depth 1 --recursive https://github.com/bylaws/libadrenotools.git "$TP/libadrenotools"
  echo "libadrenotools (BSD-2-Clause) ready"
fi
if [ ! -f "$TP/turnip/libvulkan_turnip.so" ]; then
  echo "fetch Mesa Turnip v26.0.0-R8 (MIT)"
  mkdir -p "$TP/turnip"
  TMPZIP=$(mktemp /tmp/turnip.XXXXXX.zip)
  if curl -fsSL -o "$TMPZIP" "https://github.com/K11MCH1/AdrenoToolsDrivers/releases/download/v26.0.0-rc08/Turnip_v26.0.0_R8.zip"; then
    python3 -c 'import zipfile, sys; z=zipfile.ZipFile(sys.argv[1]); n=[x for x in z.namelist() if x.endswith(".so")][0]; open(sys.argv[2],"wb").write(z.read(n))' "$TMPZIP" "$TP/turnip/libvulkan_turnip.so"
    echo "Mesa Turnip (MIT) ready"
  else
    echo "warning: could not fetch Turnip ZIP; building without bundled Turnip"
  fi
  rm -f "$TMPZIP"
fi
