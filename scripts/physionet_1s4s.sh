#!/usr/bin/env bash
# Cropped [1,4) s protocol. The teachers stage prepares the student bundle.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    teachers) stage=crossfit ;;
    students) stage=students-v2 ;;
    full) stage=full ;;
    *) echo "Usage: $0 teachers|students|full" >&2; exit 2 ;;
esac
shift
exec uv run --locked --extra prep python scripts/physionet_recipe.py 1s4s "$stage" "$@"
