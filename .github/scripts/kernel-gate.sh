#!/usr/bin/env bash
# Kernel checksum gate — the CI gate for the five pinned kernels.
#
# WHY THIS FILE EXISTS
#   The old CI step ("Kernels must be exact") only *printed* five numbers. A
#   `run:` step succeeds when the process exits 0, so a binary that emitted a
#   WRONG checksum (e.g. after a bad lowering) stayed green. This gate compares
#   every number against the hard-pinned value and fails closed.
#
# PINNED VALUES (AGENTS.md §5 — never changed in this session):
#   fib=832040  mandelbrot=97350000  spectral=0  fannkuch=-29539  nbody=-5902
#
# CONTRACT (fail-closed):
#   * binary missing / not executable        -> exit 1
#   * kernel exits non-zero                  -> exit 1
#   * kernel times out                       -> exit 1
#   * kernel prints no non-empty line        -> exit 1
#   * kernel prints more than one non-empty line (unparsable) -> exit 1
#   * last line is not an exact integer      -> exit 1
#   * integer differs from the pin           -> exit 1, named "expected -> actual"
#   Exit 0 ONLY when all five checksums are present and exact.
#
# USAGE
#   test-gate.sh [BIN] [TIER]     gate mode (defaults: ./target/release/jx, default)
#   test-gate.sh --selftest [BIN]  prove the gate itself: runs gate mode against
#                                  a correct binary, a wrong-answer shim, a silent
#                                  shim and a missing path; asserts rc 0/1/1/1.
#
# ENV
#   JX_ROOT   repo root that contains bench/jx (default: current directory)
#   JX_TIMEOUT per-kernel timeout seconds (default: 600)
#
# This exact file is installed as .github/scripts/kernel-gate.sh in the CI repo
# so that the locally tested logic and the CI logic cannot drift.
set -u
set +e   # we inspect exit codes ourselves; a kernel failure must be a named
         # failure, not an early silent abort.

PINNED_KERNELS=(fib mandelbrot spectral fannkuch nbody)
PINNED_VALUES=(832040 97350000 0 -29539 -5902)

ROOT="${JX_ROOT:-$PWD}"
KERNEL_DIR="$ROOT/bench/jx"
TIMEOUT_SECS="${JX_TIMEOUT:-600}"

err() { printf '::error::%s\n' "$*" ; }

# ---------------------------------------------------------------- gate mode --
run_gate() {
  local bin="${1:-./target/release/jx}"
  local tier="${2:-default}"
  local fail=0 i k exp act rc raw lines errf

  printf 'kernel checksum gate — tier=%s binary=%s\n' "$tier" "$bin"
  printf 'pinned: fib=832040 mandelbrot=97350000 spectral=0 fannkuch=-29539 nbody=-5902\n'

  if [ ! -f "$bin" ]; then
    err "kernel gate ($tier): binary not found: $bin"
    return 1
  fi
  if [ ! -x "$bin" ]; then
    err "kernel gate ($tier): binary is not executable: $bin"
    return 1
  fi
  if [ ! -d "$KERNEL_DIR" ]; then
    err "kernel gate ($tier): kernel directory not found: $KERNEL_DIR"
    return 1
  fi

  errf="$(mktemp)"
  for i in "${!PINNED_KERNELS[@]}"; do
    k="${PINNED_KERNELS[$i]}"
    exp="${PINNED_VALUES[$i]}"

    if [ ! -f "$KERNEL_DIR/$k.js" ]; then
      printf 'kernel %-11s expected=[%s] actual=[MISSING SCRIPT] ... FAIL\n' "$k" "$exp"
      err "kernel gate ($tier): missing kernel script $KERNEL_DIR/$k.js"
      fail=1
      continue
    fi

    : > "$errf"
    raw="$(timeout --kill-after=10s "${TIMEOUT_SECS}s" "$bin" "$KERNEL_DIR/$k.js" 2>"$errf")"
    rc=$?

    # Normalise: drop CR, keep non-empty lines only.
    lines="$(printf '%s\n' "$raw" | tr -d '\r' | awk 'NF')"
    if [ -z "$lines" ]; then
      act=""
    else
      act="$(printf '%s\n' "$lines" | awk 'END{print}')"
    fi

    printf 'kernel %-11s expected=[%s] actual=[%s] exit=%s ... ' "$k" "$exp" "$act" "$rc"

    if [ "$rc" -ne 0 ]; then
      echo "FAIL (exit $rc)"
      [ "$rc" -eq 124 ] && err "kernel gate ($tier): $k timed out after ${TIMEOUT_SECS}s"
      [ "$rc" -ne 124 ] && err "kernel gate ($tier): $k exited $rc"
      [ -s "$errf" ] && { echo "--- stderr ($k) ---"; tail -20 "$errf"; echo "--- end stderr ---"; }
      fail=1
    elif [ -z "$act" ]; then
      echo "FAIL (no output)"
      err "kernel gate ($tier): $k printed no result line"
      fail=1
    elif [ "$(printf '%s\n' "$lines" | wc -l)" -ne 1 ]; then
      echo "FAIL (unparsable: $(printf '%s\n' "$lines" | wc -l) non-empty lines)"
      echo "--- raw output ($k) ---"; printf '%s\n' "$raw"; echo "--- end raw ---"
      err "kernel gate ($tier): $k printed multiple lines, expected exactly one integer"
      fail=1
    elif ! printf '%s' "$act" | grep -Eq '^-?[0-9]+$'; then
      echo "FAIL (unparsable: not an integer)"
      echo "--- raw output ($k) ---"; printf '%s\n' "$raw"; echo "--- end raw ---"
      err "kernel gate ($tier): $k printed '$act', which is not an exact integer"
      fail=1
    elif [ "$act" != "$exp" ]; then
      echo "FAIL (checksum mismatch)"
      err "kernel gate ($tier): $k expected $exp -> actual $act"
      fail=1
    else
      echo "OK"
    fi
  done
  rm -f "$errf"

  if [ "$fail" -ne 0 ]; then
    err "kernel checksum gate FAILED on tier $tier; the five checksums are pinned: fib=832040 mandelbrot=97350000 spectral=0 fannkuch=-29539 nbody=-5902"
    return 1
  fi
  echo "all five kernel checksums exact (tier=$tier)"
  return 0
}

# ------------------------------------------------------------- selftest mode --
run_selftest() {
  local real="${1:-./target/release/jx}"
  local tmp rc bad=0

  if [ ! -x "$real" ]; then
    echo "selftest: need a real jx binary to wrap; got '$real'" >&2
    return 2
  fi
  real="$(cd "$(dirname "$real")" && pwd)/$(basename "$real")"
  tmp="$(mktemp -d)"

  # (a) correct: straight wrapper around the real binary.
  printf '#!/usr/bin/env bash\nexec "%s" "$@"\n' "$real" > "$tmp/good"
  # (b) wrong answer: real engine, but fib's answer tampered 832040 -> 832041.
  cat > "$tmp/wrong" <<EOF
#!/usr/bin/env bash
out="\$("$real" "\$@" 2>/dev/null)"
case "\$*" in
  *fib.js*) printf '%s\n' "\${out/832040/832041}" ;;
  *)        printf '%s\n' "\$out" ;;
esac
EOF
  # (c) silent: exits 0, prints nothing (models a trap that loses the result).
  printf '#!/usr/bin/env bash\nexit 0\n' > "$tmp/silent"
  chmod +x "$tmp/good" "$tmp/wrong" "$tmp/silent"

  expect() { # expect <label> <want-rc> <cmd...>
    local label="$1" want="$2"; shift 2
    "$@" > "$tmp/out.txt" 2>&1
    rc=$?
    if [ "$rc" -eq "$want" ]; then
      printf 'selftest %-22s rc=%s (expected %s) PASS\n' "$label" "$rc" "$want"
    else
      printf 'selftest %-22s rc=%s (expected %s) FAIL\n' "$label" "$rc" "$want"
      sed 's/^/    | /' "$tmp/out.txt"
      bad=1
    fi
  }

  JX_ROOT="$ROOT" expect "correct-binary"      0 bash "$0" "$tmp/good"   selftest-good
  JX_ROOT="$ROOT" expect "wrong-checksum"      1 bash "$0" "$tmp/wrong"  selftest-wrong
  JX_ROOT="$ROOT" expect "missing-output"      1 bash "$0" "$tmp/silent" selftest-silent
  JX_ROOT="$ROOT" expect "missing-binary"      1 bash "$0" "$tmp/does-not-exist" selftest-missing

  # The wrong-answer case must name the diff.
  bash "$0" "$tmp/wrong" selftest-wrong > "$tmp/wrong.txt" 2>&1
  if grep -q 'fib expected 832040 -> actual 832041' "$tmp/wrong.txt"; then
    printf 'selftest %-22s PASS\n' "named-diff"
  else
    printf 'selftest %-22s FAIL\n' "named-diff"
    sed 's/^/    | /' "$tmp/wrong.txt"
    bad=1
  fi

  rm -rf "$tmp"
  if [ "$bad" -ne 0 ]; then
    echo "SELFTEST FAILED"
    return 1
  fi
  echo "SELFTEST PASSED (gate rejects wrong answers, silent output and a missing binary)"
  return 0
}

if [ "${1:-}" = "--selftest" ]; then
  shift
  run_selftest "${1:-./target/release/jx}"
  exit $?
fi

run_gate "${1:-./target/release/jx}" "${2:-default}"
exit $?
