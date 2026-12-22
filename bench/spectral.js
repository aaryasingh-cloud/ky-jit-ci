// JX-IR benchmark suite — Spectral Norm
//
// Kernel class: float + array, power-method iteration.
// AGENTS.md §10: "spectral-norm (float + array)".
// CI gate P1: nbody/spectral <= 1.15x gcc -O2.
//
// Computes the largest singular value of the n x n matrix
//     A(i,j) = 1 / ((i+j)(i+j+1)/2 + i + 1)
// by alternating  v = A u  and  u = A^T v  for a fixed number of iterations,
// then reporting sqrt(dot(u,u) / dot(v,v)).
//
// Deterministic: fixed n, fixed iteration count, fixed initial vector.
//
// The C equivalent (bench/c/spectral.c) performs the identical arithmetic in
// the identical order, so the result bit pattern must match exactly. The
// checksum is emitted as the raw IEEE-754 bit pattern (hex) for that reason.
//
// Note on the inner expression: (i+j)*(i+j+1) is always even, so the integer
// division by 2 in C and the floating division by 2 in JS produce the same
// exact value. Both engines therefore evaluate an identical denominator.

// ---------------------------------------------------------------------------
// Portable helpers (self-contained: no imports, no modules).
// ---------------------------------------------------------------------------

var OUT = (typeof print === "function")
  ? print
  : function (s) { console.log(s); };

var NOW = (typeof performance !== "undefined" && performance.now)
  ? function () { return performance.now(); }
  : function () { return Date.now(); };

var __f64 = new Float64Array(1);
var __u32 = new Uint32Array(__f64.buffer);
function f64bits(x) {
  __f64[0] = x;
  var hi = __u32[1];
  var lo = __u32[0];
  var a = "00000000" + hi.toString(16);
  var b = "00000000" + lo.toString(16);
  return "0x" + a.slice(-8) + b.slice(-8);
}

// ---------------------------------------------------------------------------
// Kernel parameters. MUST stay identical to bench/c/spectral.c.
// ---------------------------------------------------------------------------

var N = 1000;
var ITERATIONS = 10;
// The canonical power method converges to full double precision well before
// 10 iterations, so extra iterations only change the last bits. We therefore
// keep the canonical ITERATIONS = 10 and repeat the whole computation to reach
// a measurable duration. Every repeat is identical, so the reported spectral
// norm (and its bit pattern) is the canonical value.
var REPEAT = 8;

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

// v = A * u
function aTimesU(u, v, n) {
  var i, j;
  for (i = 0; i < n; i++) {
    var sum = 0.0;
    for (j = 0; j < n; j++) {
      sum = sum + u[j] / ((i + j) * (i + j + 1) / 2 + i + 1);
    }
    v[i] = sum;
  }
}

// v = A^T * u
function atTimesU(u, v, n) {
  var i, j;
  for (i = 0; i < n; i++) {
    var sum = 0.0;
    for (j = 0; j < n; j++) {
      sum = sum + u[j] / ((j + i) * (j + i + 1) / 2 + j + 1);
    }
    v[i] = sum;
  }
}

function dot(x, y, n) {
  var s = 0.0;
  var i;
  for (i = 0; i < n; i++) {
    s = s + x[i] * y[i];
  }
  return s;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function spectralNorm() {
  var u = new Array(N);
  var v = new Array(N);
  var i;

  for (i = 0; i < N; i++) {
    u[i] = 1.0;
    v[i] = 1.0;
  }

  for (i = 0; i < ITERATIONS; i++) {
    aTimesU(u, v, N);   // v = A u
    atTimesU(v, u, N);  // u = A^T v
  }

  return Math.sqrt(dot(u, u, N) / dot(v, v, N));
}

function main() {
  var r;
  var result = 0.0;

  for (r = 0; r < REPEAT; r++) {
    result = spectralNorm();
  }

  OUT("spectral: n=" + N + " iterations=" + ITERATIONS + " repeat=" + REPEAT);
  OUT("  spectral norm = " + result.toFixed(9));

  return f64bits(result);
}

var __t0 = NOW();
var __result = main();
var __t1 = NOW();

OUT("BENCH spectral checksum=" + __result);
OUT("BENCH spectral time_ms=" + (__t1 - __t0));
