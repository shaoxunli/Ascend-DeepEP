#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(dirname "$here")
root=$(cd "$src/../../.." && pwd)
mode=${1:-replay}
out=${2:-"$root/build/lb-notify-$mode"}
sdk=${ASCEND_HOME_PATH:?source CANN set_env.sh first}
tik=$sdk/compiler/tikcpp
arch=$(uname -m)-linux
direct=$root/csrc/direct
cc=${BISHENG:-$sdk/tools/bisheng_compiler/bin/bisheng}
[[ -x "$cc" ]] || cc=$(command -v bisheng)
common=(-O2 -std=c++17 -fPIC -DASCEND_DEEPEP_ARCH=3510 -DEP_NUM_TOPK_IDX_BITS=64
        -I"$sdk/include" -I"$sdk/$arch/include" -I"$direct" -I"$src" -I"$here")
device=(-xasc --npu-arch=dav-3510 --cce-auto-infer-kernel-type=false -DUSE_SIMT -DMULTI_INSTANCE
        -DL2_CACHE_HINT -I"$tik" -I"$tik/tikcfw" -I"$tik/tikcfw/impl" -I"$tik/tikcfw/interface")
libs=(-L"$sdk/lib64" -L"$sdk/$arch/lib64" -Wl,--no-as-needed -lruntime -lascendcl -ldl -lstdc++)
files=("$src/kernel.cpp" "$src/statistics.cpp" "$here/routes.cpp" "$here/notify.cpp")
case "$mode" in
    replay)
        common+=(-DLB_NOTIFY_REPLAY)
        device+=(-I"$here/replay")
        files=("$direct/kernels/dispatch/dispatch_layout.cpp" "$direct/kernels/notify/notify_dispatch.cpp"
               "${files[@]}" "$here/seed.cpp")
        ;;
    shmem)
        shm=${SHMEM_ROOT:?point SHMEM_ROOT to a built Ascend SHMEM SDK}
        device+=(-I"$shm/include" -I"$shm/src" -I"$shm/src/device" -I"$shm/src/device_simt")
        libs+=(-L"$shm/lib" -lshmem)
        ;;
    *) echo "usage: bash build.sh [replay|shmem] [output]" >&2; exit 2;;
esac
mkdir -p "$out"
cd "$out"
objects=()
for file in "${files[@]}"; do
    obj=$(basename "$file" .cpp).o
    echo "Compiling $file"
    "$cc" "${common[@]}" "${device[@]}" -c "$file" -o "$obj"
    objects+=("$obj")
done
if [[ $mode == replay ]]; then
    "${CXX:-g++}" "${common[@]}" -c "$here/measure.cpp" -o measure.o
    objects+=(measure.o)
fi
"$cc" -shared --cce-fatobj-link "${objects[@]}" "${libs[@]}" -o "liblb_notify_$mode.so"
