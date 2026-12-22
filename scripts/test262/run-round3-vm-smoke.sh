#!/usr/bin/env bash
# Round 3 integrated fixes: focused strict VM-only smoke and moving-GC checks.
set -euo pipefail
BIN="${1:?Usage: run-round3-vm-smoke.sh /absolute/path/to/jx}"
if [[ ! -x "$BIN" ]]; then echo "JX executable not found: $BIN" >&2; exit 2; fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/regressions"
count=0
for pair in \
  'round3-ishtmldda-getter.js:PHASE_A_HOST_CALLABLE_OK' \
  'round3-large-argument-list.js:PHASE_A_REFLECT_BUDGET_OK' \
  'round3-cross-realm-construct.js:PHASEB_FOREIGN_CONSTRUCTOR_OK' \
  'round3-moving-gc.js:ROUND3_GC_CROSS_REALM_OK'; do
  file="${pair%%:*}"
  expected="${pair#*:}"
  output="$("$BIN" --tier=vm-only "$HERE/$file" 2>&1)" || {
    printf '%s\n' "$output";echo "FAIL: $file" >&2;exit 1;
  }
  grep -Fq "$expected" <<<"$output" || { echo "Missing expected marker: $expected" >&2; exit 1; }
  grep -Fq 'JX-TIER-ENTER: vm' <<<"$output" || { echo "VM-only execution telemetry missing: $file" >&2; exit 1; }
  ((count+=1))
  echo "PASS: $file"
done
echo "ROUND3_STRICT_VM_FOCUSED_PASS $count/4"
