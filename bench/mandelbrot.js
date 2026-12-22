// JX-IR benchmark suite — ASCII Mandelbrot
//
// Kernel class: numeric, double-precision inner loop.
// AGENTS.md §10: "mandelbrot (numeric, must reach hot_path_pins = 0)".
//
// Output is a FIXED 8x8 ASCII grid (per the benchmark spec), so the printed
// result is small and stable. The compute budget (MAX_ITER x REPEAT) is what
// makes this a measurable kernel.
//
// Deterministic: no randomness anywhere. The escape-time iteration count for
// every sample point is a pure function of the constants below.
//
// The C equivalent (bench/c/mandelbrot.c) performs the identical arithmetic in
// the identical order, so the checksum must match bit-for-bit.

// ---------------------------------------------------------------------------
// Portable helpers (self-contained: no imports, no modules).
// ---------------------------------------------------------------------------

// d8 exposes `print`; node does not.
var OUT = (typeof print === "function")
  ? print
  : function (s) { console.log(s); };

// performance.now() when available (node >= 16, d8), else Date.now().
var NOW = (typeof performance !== "undefined" && performance.now)
  ? function () { return performance.now(); }
  : function () { return Date.now(); };

// ---------------------------------------------------------------------------
// Kernel parameters. These MUST stay identical to bench/c/mandelbrot.c.
// ---------------------------------------------------------------------------

var W = 8;          // output grid width  (columns)
var H = 8;          // output grid height (rows)
var MAX_ITER = 1000; // max escape-time iterations per sample point
var REPEAT = 6000;   // full renders accumulated into the checksum

// Classic Mandelbrot viewport.
var X0 = -2.0, X1 = 0.5;
var Y0 = -1.25, Y1 = 1.25;

// Ten-level ASCII ramp; index 9 is reserved for interior points.
var RAMP = " .:-=+*#%@";

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

// Renders one 8x8 frame into `rows` (array of H strings) and returns the sum
// of all escape-time iteration counts.
function mandelbrot(rows) {
  var total = 0;
  var j, i;

  for (j = 0; j < H; j++) {
    // Row coordinate. Written so JS and C evaluate the identical expression
    // tree: ((double)j * (Y1 - Y0)) / (double)H + Y0
    var ci = Y0 + (j * (Y1 - Y0)) / H;
    var line = "";

    for (i = 0; i < W; i++) {
      var cr = X0 + (i * (X1 - X0)) / W;

      var zr = 0.0, zi = 0.0;
      var k = 0;
      // Escape-time loop. Note: `<= 4.0` (not `< 4.0`) — the classic form.
      while (k < MAX_ITER && (zr * zr + zi * zi) <= 4.0) {
        var tr = zr * zr - zi * zi + cr;
        zi = 2.0 * zr * zi + ci;
        zr = tr;
        k = k + 1;
      }

      total = total + k;
      // Interior points saturate at MAX_ITER -> last ramp character.
      var idx = (k === MAX_ITER) ? 9 : ((k * 9 / MAX_ITER) | 0);
      line = line + RAMP.charAt(idx);
    }

    rows[j] = line;
  }

  return total;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function main() {
  var rows = new Array(H);
  var r;
  var checksum = 0;

  for (r = 0; r < REPEAT; r++) {
    checksum = checksum + mandelbrot(rows);
  }

  // Human-readable output: the 8x8 frame plus the accumulated iteration count.
  OUT("mandelbrot: " + W + "x" + H + " max_iter=" + MAX_ITER + " repeat=" + REPEAT);
  for (r = 0; r < H; r++) {
    OUT("  " + rows[r]);
  }
  OUT("  iteration-sum = " + checksum);

  return checksum;
}

var __t0 = NOW();
var __result = main();
var __t1 = NOW();

// Machine-readable protocol consumed by bench/run.py.
OUT("BENCH mandelbrot checksum=" + __result);
OUT("BENCH mandelbrot time_ms=" + (__t1 - __t0));
