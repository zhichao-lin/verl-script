#!/usr/bin/env bash
# Compile the sibling Mooncake checkout for Ascend NPU and install the wheel
# into the current Python environment.
#
# Dependencies come from Mooncake's dependencies.sh and the Ascend dependency
# script. CMake writes Mooncake/build. Ascend Direct, TENT, and the conductor
# extension are on; unit tests, etcd metadata, and store HA stay off. The
# wheel package name is mooncake-transfer-engine-npu.
#
# scripts/build_wheel.sh upgrades numpy and setuptools in the target
# environment. This script records both versions first and installs them
# back afterwards, then installs the wheel with --no-deps.
#
# VERSION_ONLY=1, set by rebuild_mooncake_npu.sh, skips cmake, the native
# build, and scripts/build_wheel.sh, then installs the newest wheel already
# in mooncake-wheel/dist.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
MOONCAKE_SRC=${MOONCAKE_SRC:-"${REPO_ROOT}/Mooncake"}
CANN_SET_ENV=${CANN_SET_ENV:-/usr/local/Ascend/cann/set_env.sh}
PYTHON=${PYTHON:-$(command -v python)}

if [[ ! -x "${PYTHON}" ]]; then
    echo "python not found on PATH: ${PYTHON}" >&2
    exit 1
fi
if [[ ! -f "${CANN_SET_ENV}" ]]; then
    echo "CANN set_env.sh not found: ${CANN_SET_ENV}" >&2
    exit 1
fi
if [[ ! -f "${MOONCAKE_SRC}/scripts/build_wheel.sh" ]]; then
    echo "Mooncake source not found: ${MOONCAKE_SRC}" >&2
    exit 1
fi

# set_env.sh reads ZSH_VERSION, which is unset in bash. Enable nounset after it.
# shellcheck disable=SC1090
source "${CANN_SET_ENV}"
set -euo pipefail

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "ASCEND_HOME_PATH is empty after sourcing ${CANN_SET_ENV}" >&2
    exit 1
fi

cd "${MOONCAKE_SRC}"
bash dependencies.sh -y
bash scripts/ascend/dependencies_ascend_installation.sh

export PYTHON_VERSION="$("${PYTHON}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
python_named="$(command -v "python${PYTHON_VERSION}" || true)"
if [[ -z "${python_named}" || "$(readlink -f "${python_named}")" != "$(readlink -f "${PYTHON}")" ]]; then
    python_shim="$(mktemp -d)"
    ln -s "${PYTHON}" "${python_shim}/python${PYTHON_VERSION}"
    export PATH="${python_shim}:${PATH}"
    trap 'rm -rf "${python_shim}"' EXIT
fi

snapshot_numpy="$("${PYTHON}" -c 'import numpy; print(numpy.__version__)')"
snapshot_setuptools="$("${PYTHON}" -c 'import setuptools; print(setuptools.__version__)')"

echo "CANN: ${ASCEND_HOME_PATH}"
echo "Python: ${PYTHON} (${PYTHON_VERSION})"
echo "Mooncake: ${MOONCAKE_SRC}"
echo "Build dir: ${MOONCAKE_SRC}/build"
echo "Keeping numpy==${snapshot_numpy} setuptools==${snapshot_setuptools}"

VERSION_ONLY=${VERSION_ONLY:-0}

if [[ "${VERSION_ONLY}" == 0 ]]; then
    cmake -S "${MOONCAKE_SRC}" -B "${MOONCAKE_SRC}/build" \
        -DWITH_CONDUCTOR=ON \
        -DUSE_ASCEND_DIRECT=ON \
        -DUSE_TENT=ON \
        -DBUILD_UNIT_TESTS=OFF \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython3_EXECUTABLE="${PYTHON}"
    cmake --build "${MOONCAKE_SRC}/build" -j "$(nproc)"

    export LD_LIBRARY_PATH="/usr/local/lib:${LD_LIBRARY_PATH:-}"
    NPU_BUILD=1 ./scripts/build_wheel.sh
fi

wheel_dir="${MOONCAKE_SRC}/mooncake-wheel/dist"
shopt -s nullglob
wheels=("${wheel_dir}"/*.whl)
shopt -u nullglob
if [[ ${#wheels[@]} -eq 0 ]]; then
    echo "No wheel produced in ${wheel_dir}" >&2
    exit 1
fi
wheel="${wheels[0]}"
for candidate in "${wheels[@]}"; do
    if [[ "${candidate}" -nt "${wheel}" ]]; then
        wheel="${candidate}"
    fi
done

echo "Restoring numpy==${snapshot_numpy} setuptools==${snapshot_setuptools}"
"${PYTHON}" -m pip install --disable-pip-version-check \
    "numpy==${snapshot_numpy}" \
    "setuptools==${snapshot_setuptools}"

echo "Installing ${wheel}"
"${PYTHON}" -m pip install --disable-pip-version-check --force-reinstall --no-deps "${wheel}"

missing="$("${PYTHON}" - <<'PY'
import importlib.util
missing = [name for name in ("aiohttp", "msgpack", "requests") if importlib.util.find_spec(name) is None]
print(" ".join(missing))
PY
)"
if [[ -n "${missing}" ]]; then
    echo "Installing runtime dependencies: ${missing}"
    # shellcheck disable=SC2086
    "${PYTHON}" -m pip install --disable-pip-version-check ${missing}
fi

"${PYTHON}" - <<'PY'
import mooncake
import mooncake.engine
from importlib.metadata import version
print(f"mooncake-transfer-engine-npu {version('mooncake-transfer-engine-npu')}")
print(mooncake.__file__)
print(f"engine {mooncake.engine.__file__}")
PY
"${PYTHON}" -m pip show mooncake-transfer-engine-npu | grep -E '^(Name|Version|Location):'

echo
echo "Installed mooncake-transfer-engine-npu into ${PYTHON}."
echo "Wheel directory: ${wheel_dir}"
