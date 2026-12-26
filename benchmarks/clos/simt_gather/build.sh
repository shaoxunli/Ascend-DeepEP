#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=$1
sdk=${ASCEND_HOME_PATH:?Please source the CANN set_env.sh first}
arch=$(uname -m)-linux
bisheng=${BISHENG:-$sdk/tools/bisheng_compiler/bin/bisheng}
if [[ ! -x "$bisheng" ]]; then bisheng=$(command -v bisheng || true); fi
[[ -x "$bisheng" ]] || { echo "Bisheng not found in CANN or PATH" >&2; exit 1; }
cd "$out"
tik="$sdk/compiler/tikcpp"
includes=(-I"$sdk/include" -I"$sdk/$arch/include" -I"$tik" -I"$tik/tikcfw"
          -I"$tik/tikcfw/impl" -I"$tik/tikcfw/interface" -I"$root/csrc/direct")
flags=(-O2 -std=c++17 -fPIC)
set -x
"$bisheng" --version
"$bisheng" "${flags[@]}" "${includes[@]}" -xasc --npu-arch=dav-3510 \
    --cce-auto-infer-kernel-type=false -DASCEND_DEEPEP_ARCH=3510 -DCATLASS_ARCH=3510 \
    -DUSE_SIMT -DL2_CACHE_HINT -DDEEPEP_CLOS_DEBUG=0 -c "$here/kernel.cpp" -o kernel.o
"${CXX:-g++}" "${flags[@]}" "${includes[@]}" -c "$here/host.cpp" -o host.o
"$bisheng" -shared --cce-fatobj-link kernel.o host.o -L"$sdk/lib64" -L"$sdk/$arch/lib64" \
    -Wl,--no-as-needed -lruntime -lascendcl -ldl -lstdc++ -o libsimt_gather.so

# Inspect the actual linked image when the optional SDK tools are installed.
if command -v msobjdump >/dev/null && command -v llvm-objdump >/dev/null; then
    mkdir device_elf
    if msobjdump --extract-elf libsimt_gather.so --out-dir device_elf; then
        for obj in device_elf/*.o; do
            [[ -f "$obj" ]] || continue
            llvm-objdump -d -C "$obj" > "$obj.asm" || echo "No disassembly for $obj" >&2
        done
    fi
fi
