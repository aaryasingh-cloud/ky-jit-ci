#!/usr/bin/env bash
# Build a strict VM-only JX executable without LLVM or Cranelift linked in.
# Does not change the default dual-path JX+Metal build.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
: "${CARGO_TARGET_DIR:=$ROOT/target-vm-only}"
export CARGO_TARGET_DIR CARGO_INCREMENTAL=0
# F32: profile is opt-in at the crate level, but the VM-only builder defaults
# to the memory-focused ThinLTO + symbols-stripped profile. Set
# JX_VM_PROFILE=release to compare the prior fat-LTO release build unchanged.
PROFILE="${JX_VM_PROFILE:-release-vm-small}"
case "$PROFILE" in
    release|release-vm-small) ;;
    *) printf 'unsupported JX_VM_PROFILE: %s\n' "$PROFILE" >&2; exit 2 ;;
esac
cargo build --locked --profile "$PROFILE" --no-default-features --bin jx "$@"
BIN="$CARGO_TARGET_DIR/$PROFILE/jx"
test -x "$BIN"
if readelf -d "$BIN" | grep -Eq 'NEEDED.*(LLVM|libclang|libcranelift)'; then
  echo 'ERROR: VM-only binary unexpectedly links native compiler libraries' >&2
  exit 3
fi
if ldd "$BIN" | grep -Eq '(libLLVM|libclang|not found)'; then
  echo 'ERROR: VM-only binary has unexpected LLVM or missing dynamic dependencies' >&2
  exit 4
fi
if [[ -n "${JX_VM_VERIFY_JS:-}" ]]; then
  OUT="$("$BIN" --tier=vm-only "$JX_VM_VERIFY_JS" 2>&1)"
  grep -q 'JX-TIER: vm' <<< "$OUT" || { echo 'ERROR: strict VM tier not verified' >&2; exit 5; }
  if [[ -n "${JX_VM_VERIFY_EXPECTED_CHECKSUM:-}" ]]; then
    grep -Fq "BENCH richards checksum=$JX_VM_VERIFY_EXPECTED_CHECKSUM" <<< "$OUT" || {
      echo 'ERROR: JavaScript checksum mismatch' >&2; exit 6;
    }
  fi
fi
printf 'vm-only release: '; sha256sum "$BIN"
printf 'binary bytes: '; stat -c%s "$BIN"
