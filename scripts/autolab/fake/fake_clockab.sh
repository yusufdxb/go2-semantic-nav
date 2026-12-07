#!/usr/bin/env bash
# Fake `jetson_lab.sh clockab_run` / `autoclockab`: prints the real end marker.
case "${1:-}" in
  config) echo "autoclockab: safety layer stopped, standalone MOSAIC relay up"; exit 0 ;;
  *) echo "clockab: block 1/6 (ABC) A: ok"; echo "clockab: done (analysis exit ${FAKE_CLOCKAB_EXIT:-0}; $GSN_RUN/clockab/x)"; exit 0 ;;
esac
