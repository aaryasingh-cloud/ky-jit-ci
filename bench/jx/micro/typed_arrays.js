// Typed-array numeric loops: Float64Array write/read, Int32Array accumulate.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
var N = 1000, ROUNDS = 4;
var f = new Float64Array(N);
var i32 = new Int32Array(N);
var acc = 0;
for (var r = 0; r < ROUNDS; r++) {
  for (var i = 0; i < N; i++) { f[i] = (i * 0.5 + r) % 1000; }
  var sum = 0;
  for (var j = 0; j < N; j++) { sum += f[j] * 0.25; }
  for (var k = 0; k < N; k++) { i32[k] = (k + r) | 0; }
  var isum = 0;
  for (var q = 0; q < N; q++) { isum = (isum + i32[q]) | 0; }
  acc = (acc + (sum | 0) + isum) % 1000003;
}
out(acc);
