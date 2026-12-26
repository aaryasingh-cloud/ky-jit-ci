// Object destructuring + spread-heavy (rest, object merge, array spread).
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
var ROUNDS = 8000;
var acc = 0;
var src = { a: 1, b: 2, c: 3, d: 4, e: 5, nested: { p: 6, q: 7 } };
var arr = [1, 2, 3, 4, 5];
for (var r = 0; r < ROUNDS; r++) {
  var { a, b, c, nested: { p } } = src;
  var { d, ...rest } = src;
  var merged = { ...src, a: a + r, extra: r };
  var arr2 = [...arr, r];
  var arr3 = [0, ...arr, ...arr2];
  var restKeys = Object.keys(rest).length;
  acc = (acc + a + b + c + p + d + merged.extra + arr3.length + restKeys) % 1000003;
}
out(acc);
