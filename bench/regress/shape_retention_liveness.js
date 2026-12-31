// Shape-retention liveness regression — the 2026-12-27 shipped wrong answer.
//
// `runtime::value`'s shape store may reclaim a descriptor ONLY when nothing can
// still observe it. "No live object carries it" is not enough: `create_shape`
// interns, so the id a property add receives is usually an OLD descriptor that
// the add attaches a few instructions later. A retention pass that ran inside
// that window emptied it, and the object continued its hidden-class chain from
// an EMPTY field list — losing the prefix of its own names. Measured on the
// broken binaries: `{k0..k999}` answered `Object.keys(o).length === 877`, first
// key `k123`, and EVERY one of the 1000 lookups returned the wrong slot, on
// both tiers. The record is order-dependent, not size-dependent: whichever
// object is under construction when the bookkeeping trips is the one truncated.
//
// Expected output (node v22.24.0, and jx after the fix):
//   [min] every n: ownKeys == n, 0 wrong
//   [seqA] ... idem
//   [seqB] ... idem
//
// Run: jx bench/regress/shape_retention_liveness.js
// Knob A/B on a broken binary: JX_SHAPE_RETAIN_BUDGET=0 makes it clean
// (retention off), which is how the causation was proven.
function mk(n) {
  const o = {};
  for (let i = 0; i < n; i++) o["k" + i] = i;
  return o;
}

function check(tag, ns) {
  const out = [];
  for (const n of ns) {
    const o = mk(n);
    const ks = Object.keys(o);
    let wrong = 0;
    for (let i = 0; i < n; i++) if (o["k" + i] !== i) wrong++;
    out.push(n + ":" + ks.length + "/" + wrong);
  }
  print("[" + tag + "] " + out.join(" "));
}

// The minimised reproducer: two objects, the second all-dedup.
check("min", [600, 700]);
// Sequence A: the reported crescendo (the 1000-key object loses its prefix).
check("seqA", [400, 700, 800, 1000]);
// Sequence B: the trip lands on the 800-key object instead, and every later
// object is healthy again — the record a size-threshold theory cannot explain.
check("seqB", [400, 700, 800, 850, 900, 950, 1000, 1100]);
