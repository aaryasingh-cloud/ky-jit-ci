// try/catch-heavy: throw + catch in a loop, nested try/finally, error message.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
var ROUNDS = 3000;
var acc = 0;
function mayThrow(i) { if ((i & 1) === 0) { throw new Error("bad" + (i % 10)); } return i; }
for (var r = 0; r < ROUNDS; r++) {
  for (var i = 0; i < 20; i++) {
    try {
      acc = (acc + mayThrow(i + r)) % 1000003;
    } catch (e) {
      acc = (acc + e.message.length) % 1000003;
    } finally {
      acc = (acc + 1) % 1000003;
    }
  }
  try { try { throw "s"; } finally { acc = (acc + 2) % 1000003; } } catch (e2) { acc = (acc + 3) % 1000003; }
}
out(acc);
