#!/usr/bin/env bash
# Desk (no robot) environment for test_primitive_server_ros.py: exports a MOSAIC ref read-only
# (git archive, the mosaic-go2 checkout is not touched) and prints the exports that make its
# Python packages importable and the mosaic_shield share (shield.yaml) resolvable.
# Usage: eval "$(desk_mosaic_env.sh [REF] [DEST])"   default REF cand/1207
set -euo pipefail
REPO=${MOSAIC_REPO:-$HOME/Projects/mosaic/mosaic-go2}
REF=${1:-cand/1207}
DEST=${2:-${TMPDIR:-/tmp}/autolab-mosaic-$(git -C "$REPO" rev-parse --short "$REF")}
if [ ! -d "$DEST/src" ]; then
  mkdir -p "$DEST/src"
  git -C "$REPO" archive "$REF" | tar -x -C "$DEST/src"
fi
PREFIX="$DEST/prefix"
mkdir -p "$PREFIX/share/ament_index/resource_index/packages" "$PREFIX/share/mosaic_shield/config"
touch "$PREFIX/share/ament_index/resource_index/packages/mosaic_shield"
cp "$DEST"/src/mosaic_shield/config/*.yaml "$PREFIX/share/mosaic_shield/config/"
PP=""
for d in "$DEST"/src/*/; do n=$(basename "$d"); [ -d "$d/$n" ] && PP="$PP:${d%/}"; done
echo "export PYTHONPATH=${PP#:}:\${PYTHONPATH:-}"
echo "export AMENT_PREFIX_PATH=$PREFIX:\${AMENT_PREFIX_PATH:-}"
echo "export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=\${AUTOLAB_TEST_DOMAIN_ID:-87}"
