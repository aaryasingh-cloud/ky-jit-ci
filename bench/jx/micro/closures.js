// Closure-heavy: many closures created + called; captured env mutation.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
function makeAdder(k) { var n = 0; return function (x) { n = (n + 1) % 1000; return x + k + n; }; }
function makePipeline(k) {
  var a = makeAdder(k), b = makeAdder(k + 1);
  return function (x) { return b(a(x)); };
}
var M = 400, CALLS = 60;
var acc = 0;
for (var m = 0; m < M; m++) {
  var f = makePipeline(m % 23);
  for (var c = 0; c < CALLS; c++) { acc = (acc + f(c)) % 1000003; }
}
var keep = [];
for (var i = 0; i < 2000; i++) { (function (j) { keep.push(function () { return j * 3; }); })(i); }
var s = 0;
for (var j = 0; j < keep.length; j++) { s += keep[j](); }
out(acc + s);
