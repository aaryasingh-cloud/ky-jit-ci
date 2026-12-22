#!/usr/bin/env bash
# Restore the canonical JX Test262 host bridge after npm reinstall.
# Only replaces the selected eshost JX agent, never any other agent or source file.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$script_dir/jx-eshost-agent.js"
dest="${1:-/tmp/jx-test262-official/node_modules/eshost/lib/agents/jx.js}"
if [[ ! -f "$dest" ]]; then
  echo "Refusing to install: no existing JX eshost agent at $dest" >&2
  exit 2
fi
node --check "$src"
if cmp -s "$src" "$dest"; then echo "Already current: $dest"; exit 0; fi
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
cp -a "$dest" "${dest}.pre-kyvelix-${stamp}"
tmp="$(mktemp --suffix=.js "${dest}.new.XXXXXXXX")"
trap 'rm -f "$tmp"' EXIT
install -m 0644 "$src" "$tmp"
node --check "$tmp"
mv -f "$tmp" "$dest"
echo "JX eshost agent installed: $dest (previous version backed up)"
