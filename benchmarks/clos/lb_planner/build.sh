#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${1:-"$root/build/clos-lb-planner"}
sdk=${ASCEND_HOME_PATH:?Source the CANN set_env.sh before building}
arch=$(uname -m)-linux
bisheng=${BISHENG:-$sdk/tools/bisheng_compiler/bin/bisheng}
if [[ ! -x "$bisheng" ]]; then bisheng=$(command -v bisheng || true); fi
[[ -x "$bisheng" ]] || { echo "Cannot find bisheng in CANN or PATH" >&2; exit 1; }
mkdir -p "$out"
cd "$out"
tik="$sdk/compiler/tikcpp"
includes=(-I"$sdk/include" -I"$sdk/$arch/include" -I"$tik" -I"$tik/tikcfw"
          -I"$tik/tikcfw/impl" -I"$tik/tikcfw/interface" -I"$root/csrc/direct")
flags=(-O2 -std=c++17 -fPIC)
set -x
"$bisheng" --version
"$bisheng" "${flags[@]}" "${includes[@]}" -xasc --npu-arch=dav-3510 \
    --cce-auto-infer-kernel-type=false -DASCEND_DEEPEP_ARCH=3510 -DUSE_SIMT \
    -c "$here/kernel.cpp" -o kernel.o
"$bisheng" "${flags[@]}" "${includes[@]}" -xasc --npu-arch=dav-3510 \
    --cce-auto-infer-kernel-type=false -DASCEND_DEEPEP_ARCH=3510 -DUSE_SIMT \
    -c "$here/statistics.cpp" -o statistics.o
"${CXX:-g++}" "${flags[@]}" "${includes[@]}" -c "$here/host.cpp" -o host.o
"$bisheng" -shared --cce-fatobj-link kernel.o statistics.o host.o -L"$sdk/lib64" -L"$sdk/$arch/lib64" \
    -Wl,--no-as-needed -lruntime -lascendcl -lhccl -ldl -lstdc++ -o libclos_lb_planner.so
