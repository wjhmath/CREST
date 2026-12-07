#!/usr/bin/env bash
set -e
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
project="$(cd -- "$root/../../RARECELL" && pwd -P)"
conda_root="$(cd -- "$project/../miniconda3" && pwd -P)"
source "$conda_root/etc/profile.d/conda.sh"
conda activate "$project/rarecell_env"
exec "$project/rarecell_env/bin/python" -B "$root/reproduce.py" "$@"
