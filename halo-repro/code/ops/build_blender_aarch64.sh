#!/usr/bin/env bash
# B-line v2: build Blender 5.2.0 for aarch64 on NPU-A.
# v2: correct deps target (`make deps`, not bf_deps), set -e so failures stop honestly.
set -euo pipefail
{
date
cd /data/halo/tools/blender-build/blender
echo "== git state =="
git remote -v | head -1
git describe --tags --always 2>/dev/null || true
git submodule status | head -5 || true
echo "== make deps (LONG) =="
make deps -j "$(nproc)"
echo "== make blender =="
make -j "$(nproc)"
echo "== verify =="
BUILD_DIR=$(ls -d ../build_linux* 2>/dev/null | head -1)
"$BUILD_DIR/bin/blender" --version 2>&1 | head -2
echo "BLENDER-BUILD-OK"
date
} >> /data/halo/logs/blender_build.log 2>&1
