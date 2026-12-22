#!/usr/bin/env bash
# Installs the verified import.defer / import.source dependency scanner
# in an existing eshost harness; preserves the original module.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$root/jx-eshost-dependencies.js"
dest="${1:-/tmp/jx-test262-official/node_modules/eshost/lib/dependencies.js}"
if [[ ! -f "$dest" ]]; then echo "Missing eshost dependencies.js: $dest" >&2; exit 2; fi
node --check "$src"
if cmp -s "$src" "$dest"; then echo "Already current: $dest";exit 0;fi
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
cp -a "$dest" "${dest}.pre-round3-${stamp}"
tmp="$(mktemp --suffix=.js "${dest}.new.XXXXXXXX")"
trap 'rm -f "$tmp"' EXIT
install -m 0644 "$src" "$tmp"
node --check "$tmp"
mv -f "$tmp" "$dest"
echo "Installed verified Test262 import.defer dependency scanner: $dest"
