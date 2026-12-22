// JX-IR benchmark suite — Fannkuch Redux
//
// Kernel class: numeric + array indexing + tight inner loops.
// AGENTS.md §10: "fannkuch (numeric + array)".
//
// Fannkuch-redux enumerates every permutation of 0..N-1 in lexicographic
// order, counts the pancake flips needed to bring element 0 to the front, and
// folds a signed checksum. Deterministic: the permutation set and order are
// fixed by N.
//
// The C equivalent (bench/c/fannkuch.c) enumerates the identical permutation
// sequence with the identical flip counting, so the checksum must match.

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
// Kernel parameters. MUST stay identical to bench/c/fannkuch.c.
// ---------------------------------------------------------------------------

var N = 10;  // 10! = 3628800 permutations

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

// Counts the pancake flips that bring perm[0] to 0.
// Each step reverses the prefix perm[0..perm[0]]. Destructive on `perm`.
function countFlips(perm, n) {
  var k = 0;
  while (perm[0] !== 0) {
    var s = perm[0];
    var i = 0;
    var j = s;
    while (i < j) {
      var t = perm[i];
      perm[i] = perm[j];
      perm[j] = t;
      i = i + 1;
      j = j - 1;
    }
    k = k + 1;
  }
  return k;
}

// Advances `perm` to the next lexicographic permutation.
// Returns false once the last permutation has been consumed.
function nextPermutation(perm, n) {
  var i = n - 2;
  while (i >= 0 && perm[i] >= perm[i + 1]) {
    i = i - 1;
  }
  if (i < 0) {
    return false;
  }
  var j = n - 1;
  while (perm[j] <= perm[i]) {
    j = j - 1;
  }
  var t = perm[i];
  perm[i] = perm[j];
  perm[j] = t;

  var lo = i + 1;
  var hi = n - 1;
  while (lo < hi) {
    var t2 = perm[lo];
    perm[lo] = perm[hi];
    perm[hi] = t2;
    lo = lo + 1;
    hi = hi - 1;
  }
  return true;
}

// Returns [checksum, maxflips, permutationCount].
function fannkuch(n) {
  var perm = new Array(n);
  var work = new Array(n);
  var i;
  var checksum = 0;
  var maxflips = 0;
  var count = 0;

  for (i = 0; i < n; i++) {
    perm[i] = i;
  }

  for (;;) {
    for (i = 0; i < n; i++) {
      work[i] = perm[i];
    }

    var k = countFlips(work, n);
    if (k > maxflips) {
      maxflips = k;
    }
    // Signed fold: even flip counts add, odd flip counts subtract.
    if ((k & 1) === 0) {
      checksum = checksum + (k + 1);
    } else {
      checksum = checksum - (k + 1);
    }
    count = count + 1;

    if (!nextPermutation(perm, n)) {
      break;
    }
  }

  return [checksum, maxflips, count];
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function main() {
  var r = fannkuch(N);
  var checksum = r[0];
  var maxflips = r[1];
  var count = r[2];

  OUT("fannkuch: n=" + N + " permutations=" + count);
  OUT("  maxflips  = " + maxflips);
  OUT("  checksum  = " + checksum);

  return checksum;
}

var __t0 = NOW();
var __result = main();
var __t1 = NOW();

OUT("BENCH fannkuch checksum=" + __result);
OUT("BENCH fannkuch time_ms=" + (__t1 - __t0));
