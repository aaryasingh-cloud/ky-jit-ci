// Recursion-heavy: build a binary tree, then recursive walks (sum + depth + count).
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
function Node(v, l, r) { this.v = v; this.l = l; this.r = r; }
function build(d, seed) {
  if (d === 0) { return null; }
  return new Node(seed, build(d - 1, (seed * 2 + 1) % 9973), build(d - 1, (seed * 2 + 3) % 9973));
}
function sum(t) { if (t === null) { return 0; } return t.v + sum(t.l) + sum(t.r); }
function count(t) { if (t === null) { return 0; } return 1 + count(t.l) + count(t.r); }
function depth(t) { if (t === null) { return 0; } var a = depth(t.l), b = depth(t.r); return 1 + (a > b ? a : b); }
var ROUNDS = 40, D = 12;
var acc = 0;
for (var r = 0; r < ROUNDS; r++) {
  var t = build(D, r + 1);
  acc = (acc + sum(t) + count(t) + depth(t)) % 1000003;
}
out(acc);
