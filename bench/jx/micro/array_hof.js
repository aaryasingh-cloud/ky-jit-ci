// Array higher-order: map/filter/reduce/sort/flat on large arrays.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
var N = 2000, ROUNDS = 30;
var acc = 0;
for (var r = 0; r < ROUNDS; r++) {
  var a = [];
  for (var i = 0; i < N; i++) { a.push((i * 37 + r * 11) % 1000); }
  var mapped = a.map(function (x) { return x * 2 + 1; });
  var filtered = mapped.filter(function (x) { return (x & 3) !== 0; });
  var sum = filtered.reduce(function (p, c) { return p + c; }, 0);
  var sorted = a.slice().sort(function (x, y) { return x - y; });
  var flat = [a.slice(0, 50), a.slice(50, 100)].flat();
  acc = (acc + sum + sorted[0] + sorted[N - 1] + flat.length) % 1000003;
}
out(acc);
