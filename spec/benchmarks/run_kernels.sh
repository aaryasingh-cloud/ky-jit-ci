#!/usr/bin/env bash
# Phase 0 benchmark harness: run the 5 invariant kernels and check checksums.
# Usage: ./run_kernels.sh <path-to-jx-binary> [extra jx args...]
set -u
JX="${1:?usage: run_kernels.sh <jx-binary> [args...]}"
shift || true
DIR="$(cd "$(dirname "$0")/../.." && pwd)"
declare -A WANT=( [fib]=832040 [mandelbrot]=97350000 [spectral]=0 [fannkuch]=-29539 [nbody]=-5902 )
fail=0
for k in fib mandelbrot spectral fannkuch nbody; do
  got="$("$JX" "$DIR/bench/jx/$k.js" "$@" 2>/dev/null | tail -n 1)"
  if [ "$got" = "${WANT[$k]}" ]; then
    printf "PASS %-10s %s\n" "$k" "$got"
  else
    printf "FAIL %-10s got=%s want=%s\n" "$k" "$got" "${WANT[$k]}"
    fail=1
  fi
done
exit "$fail"
