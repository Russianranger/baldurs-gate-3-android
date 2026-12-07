#!/bin/sh
# Fetch optional third-party open-source dependencies (never committed):
#   - libadrenotools (BSD-2-Clause, custom Vulkan driver loader for Android)
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TP="$ROOT/third_party"
mkdir -p "$TP"
if [ ! -d "$TP/libadrenotools/.git" ]; then
  git clone -q --depth 1 --recursive https://github.com/bylaws/libadrenotools.git "$TP/libadrenotools"
  echo "libadrenotools (BSD-2-Clause) ready"
fi
