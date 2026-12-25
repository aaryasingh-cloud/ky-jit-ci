// JSON round-trip on a moderately nested structure.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
var ROUNDS = 1500, N = 40;
var data = { items: [], meta: { v: 1, tag: "bench" } };
for (var i = 0; i < N; i++) { data.items.push({ id: i, name: "item" + i, vals: [i, i + 1, i + 2], ok: (i % 2) === 0 }); }
var acc = 0;
for (var r = 0; r < ROUNDS; r++) {
  var s = JSON.stringify(data);
  var o = JSON.parse(s);
  var sum = 0;
  for (var j = 0; j < o.items.length; j++) { sum += o.items[j].vals[2] + o.items[j].name.length; }
  acc = (acc + s.length + sum + o.meta.v) % 1000003;
}
out(acc);
