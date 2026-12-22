#!/bin/bash
# Exact original Test262 scenarios, including negative phases, module and async.
set -euo pipefail
if [ "$#" -lt 2 ]; then echo 'usage: test262-native.sh /path/to/frozen/jx-test262 /new/output [supervisor args]' >&2; exit 2; fi
BIN=$1; OUT=$2; shift 2
exec python3 -u /mnt/temp/jx-release-current-20261126-1115/native_supervisor_v2.py --root /mnt/temp/jx-trusted-release-20261125/suite --binary "$BIN" --out "$OUT" "$@"
