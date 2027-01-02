// Generator-heavy: chained producer/consumer pipelines drained with for..of.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
function* src(n) { for (var i = 0; i < n; i++) { yield i; } }
function* mapg(it, f) { for (var v of it) { yield f(v); } }
function* filterg(it, p) { for (var v of it) { yield v; } if (p) { yield -1; } }
function* zipg(a, b) { var ia = a.next(), ib = b.next(); while (!ia.done && !ib.done) { yield (ia.value ^ ib.value); ia = a.next(); ib = b.next(); } }
var ROUNDS = 700, N = 300;
var acc = 0;
for (var r = 0; r < ROUNDS; r++) {
  var p = mapg(filterg(src(N), true), function (v) { return v * 3 + 1; });
  var q = zipg(p, src(N));
  for (var v of q) { acc = (acc + v) % 1000003; }
}
out(acc);
