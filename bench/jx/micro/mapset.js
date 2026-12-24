// Map/Set-heavy: build, lookup, iterate, delete at scale.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
var N = 4000, ROUNDS = 12;
var acc = 0;
for (var r = 0; r < ROUNDS; r++) {
  var m = new Map();
  for (var i = 0; i < N; i++) { m.set("k" + (i % 1000), (i * 7 + r) % 9973); }
  var s = new Set();
  for (var j = 0; j < N; j++) { s.add(j % 512); }
  var sum = 0;
  for (var e of m) { sum += e[1]; }
  for (var v of s) { sum += v; }
  for (var q = 0; q < 200; q++) { m.delete("k" + q); }
  acc = (acc + sum + m.size + s.size) % 1000003;
}
out(acc);
