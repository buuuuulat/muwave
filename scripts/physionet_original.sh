#!/usr/bin/env bash
# The original 0–4 s protocol. Full teacher training and cross-fitting are independent.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    teachers) stage=full ;;
    prepare|crossfit|students-v1|students-v2) stage=$1 ;;
    *) echo "Usage: $0 prepare [--teachers PATH]|crossfit|teachers|students-v1|students-v2" >&2; exit 2 ;;
esac
shift
exec uv run --locked --extra prep python scripts/physionet_recipe.py 0s4s "$stage" "$@"
