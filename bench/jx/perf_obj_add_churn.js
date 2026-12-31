// Property-ADD churn: the constructor pattern that the CleanAdd lane targets.
//
//   * `new Pt(i, i+1)`            — 2 adds + 2 reads per object (the headline)
//   * `this.k0..k7 = i` in a loop — 8 adds on one object per call
//   * add then delete then add    — the hardest case for a transition cache
//   * the same fields on a literal — the shape-sharing control (must match)
//
// `jx bench/jx/perf_obj_add_churn.js` prints one checksum per line.
// A/B: `JX_CLEAN_ADD=0 jx …` selects the generic add path.

function Pt(x, y) { this.x = x; this.y = y; }
var s1 = 0;
for (var i = 0; i < 300000; i++) {
  var p = new Pt(i, i + 1);
  s1 += p.x + p.y;
  if (s1 > 1e15) s1 = 0;
}
print("new_pt=" + s1);

function Eight() {
  this.k0 = 0; this.k1 = 1; this.k2 = 2; this.k3 = 3;
  this.k4 = 4; this.k5 = 5; this.k6 = 6; this.k7 = 7;
}
var s2 = 0;
for (var j = 0; j < 100000; j++) {
  var e = new Eight();
  s2 += e.k0 + e.k7;
  if (s2 > 1e15) s2 = 0;
}
print("eight_fields=" + s2);

function Churn(x) { this.a = x; }
var s3 = 0;
for (var k = 0; k < 200000; k++) {
  var c = new Churn(k);
  c.tmp = k;
  s3 += c.a;
  delete c.tmp;
  if (s3 > 1e15) s3 = 0;
}
print("add_delete=" + s3);

var s4 = 0;
for (var m = 0; m < 300000; m++) {
  var lit = { x: m, y: m + 1 };
  s4 += lit.x + lit.y;
  if (s4 > 1e15) s4 = 0;
}
print("literal=" + s4);
