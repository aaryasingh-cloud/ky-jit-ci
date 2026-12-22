// JX-IR benchmark suite — Recursive Fibonacci
//
// Kernel class: call-heavy, deep recursion, no loops in the hot path.
// Exercises call dispatch, argument passing, and stack frame setup.
//
// Naive doubly-recursive fibonacci. The result is the well-known fib(30) and
// the call count is the equally well-known 2*fib(31)-1, so a wrong answer in
// either dimension is immediately visible.
//
// Deterministic: pure function of N.
//
// No C equivalent: this kernel measures call overhead, which is a JX-IR
// tiering concern (inlining, call-site specialization) rather than a
// gcc -O2 codegen concern.

// ---------------------------------------------------------------------------
// Portable helpers (self-contained: no imports, no modules).
// ---------------------------------------------------------------------------

var OUT = (typeof print === "function")
  ? print
  : function (s) { console.log(s); };

var NOW = (typeof performance !== "undefined" && performance.now)
  ? function () { return performance.now(); }
  : function () { return Date.now(); };

// ---------------------------------------------------------------------------
// Kernel parameters.
// ---------------------------------------------------------------------------

var N = 30;
var REPEAT = 20;

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

var callCount = 0;

function fib(n) {
  callCount = callCount + 1;
  if (n < 2) {
    return n;
  }
  return fib(n - 1) + fib(n - 2);
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function main() {
  var r;
  var result = 0;
  var calls = 0;

  for (r = 0; r < REPEAT; r++) {
    callCount = 0;
    result = fib(N);
    calls = callCount;
  }

  OUT("fib: n=" + N + " repeat=" + REPEAT);
  OUT("  fib(" + N + ")   = " + result);
  OUT("  call count = " + calls + " (expected " + (2 * 1346269 - 1) + ")");

  return result;
}

var __t0 = NOW();
var __result = main();
var __t1 = NOW();

OUT("BENCH fib checksum=" + __result);
OUT("BENCH fib time_ms=" + (__t1 - __t0));
