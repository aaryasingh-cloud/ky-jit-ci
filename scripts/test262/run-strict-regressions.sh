#!/usr/bin/env bash
# Exercises all nine Round 1 + Round 2 direct regression fixtures in strict JX VM-only mode.
set -euo pipefail
bin="${1:-}"
if [[ -z "$bin" || ! -x "$bin" ]]; then
  echo "Usage: $0 /absolute/path/to/jx-binary" >&2
  exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/regressions" && pwd)"
count=0
for file in "$root"/*.js; do
  echo "RUN $(basename "$file")"
  timeout 45 "$bin" --tier=vm-only "$file"
  count=$((count+1))
done
echo "PASS all $count strict-VM Round 1+2 regression fixtures"
