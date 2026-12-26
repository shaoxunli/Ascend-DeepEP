#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for env_file in /usr/local/Ascend/{cann,ascend-toolkit}/set_env.sh; do
        if [[ -r "$env_file" ]]; then
            source "$env_file"
            break
        fi
    done
fi
exec "${PYTHON:-python3}" -B "$here/bench.py" "$@"
