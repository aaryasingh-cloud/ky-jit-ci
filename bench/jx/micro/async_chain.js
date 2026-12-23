// async/await chains + Promise.all fan-out. Deterministic checksum.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
async function add(a, b) { return a + b; }
async function step(x) { var y = await add(x, 1); return y * 2 % 1000003; }
async function chain(n) { var acc = 1; for (var i = 0; i < n; i++) { acc = await step(acc); } return acc; }
var CHAINS = 1000, DEPTH = 24, FAN = 1500;
var done = 0;
async function main() {
  var total = 0;
  for (var c = 0; c < CHAINS; c++) { total = (total + await chain(DEPTH)) % 1000003; }
  var ps = [];
  for (var i = 0; i < FAN; i++) { ps.push(add(i, i + 1)); }
  var res = await Promise.all(ps);
  var sum = 0;
  for (var j = 0; j < res.length; j++) { sum += res[j]; }
  out(total * 31 + sum);
}
main();
void 0;
