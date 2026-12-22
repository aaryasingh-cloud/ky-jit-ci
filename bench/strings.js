// JX-IR benchmark suite — String building and concatenation
//
// Kernel class: string construction, concatenation (rope formation and
// flattening), indexed character access, substring search, split/join.
//
// Exercises the string lattice types from Readme.md Part 9 (Latin1String,
// UTF16String, RopeString) and the flatten-on-indexed-access rule.
//
// Deterministic: every string is derived from a fixed arithmetic pattern.
//
// No C equivalent: string representation and concatenation strategy are
// engine-specific, so there is no meaningful gcc -O2 baseline. The checksum is
// still fully deterministic and must be identical on every run and every
// engine.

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

var CHUNK_LEN = 64;        // characters in the base pattern chunk
var CONCAT_COUNT = 12000;  // chunks concatenated into the big string
var HASH_PASSES = 3;       // full scans of the big string
var SEARCH_COUNT = 2000;   // indexOf probes
var SPLIT_COUNT = 12;      // split/join round trips
var BUILD_LEN = 200000;    // characters built via fromCharCode

var MODULUS = 2147483647;  // keeps the rolling hash in exact double range

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

// Deterministic 64-character lowercase pattern.
function buildChunk() {
  var s = "";
  var i;
  for (i = 0; i < CHUNK_LEN; i++) {
    s = s + String.fromCharCode(97 + ((i * 7 + 3) % 26));
  }
  return s;
}

// Polynomial rolling hash over a string.
function rollingHash(s, passes) {
  var h = 0;
  var len = s.length;
  var p, i;
  for (p = 0; p < passes; p++) {
    for (i = 0; i < len; i++) {
      h = (h * 31 + s.charCodeAt(i)) % MODULUS;
    }
  }
  return h;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function main() {
  var chunk = buildChunk();

  // --- 1. Concatenation: grow one large string from many small pieces. -----
  var big = "";
  var i;
  for (i = 0; i < CONCAT_COUNT; i++) {
    big = big + chunk;
  }
  var bigLen = big.length;

  // --- 2. Indexed scan: forces the rope to flatten. ------------------------
  var h = rollingHash(big, HASH_PASSES);

  // --- 3. Substring search. ------------------------------------------------
  // Search for a pattern that is present, and one that is absent.
  var needle = chunk.substring(10, 26);
  var absent = "zzzzzzzzzzzzzzzz";
  var found = 0;
  var notFound = 0;
  for (i = 0; i < SEARCH_COUNT; i++) {
    var pos = big.indexOf(needle, i % CHUNK_LEN);
    if (pos >= 0) {
      found = found + 1;
    }
    if (big.indexOf(absent) < 0) {
      notFound = notFound + 1;
    }
  }

  // --- 4. Split / join round trips. ----------------------------------------
  var joined = "";
  var splitTotal = 0;
  for (i = 0; i < SPLIT_COUNT; i++) {
    var parts = big.split(",");
    splitTotal = splitTotal + parts.length;
    joined = parts.join(",");
  }

  // --- 5. Build a string from character codes. -----------------------------
  var built = "";
  for (i = 0; i < BUILD_LEN; i++) {
    built = built + String.fromCharCode(97 + ((i * 13 + 5) % 26));
  }
  var builtHash = rollingHash(built, 1);

  var checksum = (h * 31 + builtHash) % MODULUS;
  checksum = (checksum * 31 + (bigLen % MODULUS)) % MODULUS;
  checksum = (checksum * 31 + (found * 1000003 + notFound)) % MODULUS;
  checksum = (checksum * 31 + (splitTotal + joined.length)) % MODULUS;

  OUT("strings: chunk=" + CHUNK_LEN + " concat=" + CONCAT_COUNT +
      " bigLen=" + bigLen + " buildLen=" + BUILD_LEN);
  OUT("  rolling hash (big)   = " + h);
  OUT("  rolling hash (built) = " + builtHash);
  OUT("  indexOf hits/misses  = " + found + "/" + notFound);
  OUT("  split parts total    = " + splitTotal);
  OUT("  checksum             = " + checksum);

  return checksum;
}

var __t0 = NOW();
var __result = main();
var __t1 = NOW();

OUT("BENCH strings checksum=" + __result);
OUT("BENCH strings time_ms=" + (__t1 - __t0));
