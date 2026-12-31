#!/usr/bin/env bash
set -Eeuo pipefail

python=$1
runtime=/opt/tiger/pd-lmcache
build_only=${2:-}
cd /opt/tiger/merlin-pd
export PYTHONPATH
PYTHONPATH=$("$python" -c 'import os; from pd_lmcache import process_env; print(process_env(os.environ)["PYTHONPATH"])')
export MAX_JOBS=${PD_LMCACHE_BUILD_JOBS:-8}
exec 9>"$runtime/build.lock"
flock 9
if [[ $build_only == --build-only ]]; then
    SOC_VERSION=${3:?Set the 950PR compiler target for the image build}
else
    SOC_VERSION=$("$python" - 3>&1 1>&2 <<'PY'
import os

import acl
import torch_npu  # Register the backend with Torch.
import torch

if torch.npu.device_count() < 16:
    raise RuntimeError("950PR PD LMCache requires all 16 NPUs visible at startup")
if not all("950" in torch.npu.get_device_name(rank).lower() for rank in range(16)):
    raise RuntimeError("LMCache source must be rebuilt on the actual Ascend 950 host")

soc = acl.get_soc_name()
if not soc:
    raise RuntimeError("CANN did not report an Ascend SoC")
with os.fdopen(3, "w") as output:
    print(soc, file=output)
PY
)
fi
if [[ ! $SOC_VERSION =~ ^Ascend950[A-Za-z0-9_-]*$ ]]; then
    printf '[950PR] Unsupported LMCache compiler target: %s\n' "$SOC_VERSION" >&2
    exit 1
fi
toolkit=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
profile="$toolkit/$(uname -m)-linux/data/platform_config/$SOC_VERSION.ini"
if [[ ! -r $profile ]]; then
    printf '[950PR] CANN compiler profile missing: %s\n' "$profile" >&2
    exit 1
fi
export SOC_VERSION
printf '[950PR] LMCache compiler target: %s\n' "$SOC_VERSION"
compiled="$runtime/compiled-$SOC_VERSION"
if [[ ! -f $compiled ]]; then
    printf '[950PR] Building pinned LMCache native code for the 950PR runtime\n'
    (
        cd "$runtime/LMCache"
        BUILD_WITH_ASCEND=1 "$python" -X faulthandler setup.py build_ext --inplace
    )
    (
        cd "$runtime/LMCache-Ascend"
        SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE_ASCEND=0.5.8rc1 \
            "$python" -X faulthandler setup.py build_ext --inplace
    )
    test -s "$runtime/LMCache-Ascend/lmcache_ascend/libcache_kernels.so"
    touch "$compiled"
fi
# The serving processes import their native modules before reporting readiness.
