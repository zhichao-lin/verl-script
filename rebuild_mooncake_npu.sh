#!/usr/bin/env bash
# Install the already compiled Mooncake NPU wheel without rebuilding.
# VERSION_ONLY=1 skips cmake, the native build, and scripts/build_wheel.sh
# in build_mooncake_npu.sh, then installs the newest wheel in
# Mooncake/mooncake-wheel/dist.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export VERSION_ONLY=1
exec "${SCRIPT_DIR}/build_mooncake_npu.sh"
