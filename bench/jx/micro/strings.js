// String-heavy: split/join/replace/indexOf/concat/slice + template literals.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
var ROUNDS = 3000;
var acc = 0;
var base = "alpha,beta,gamma,delta,epsilon,zeta,eta,theta";
for (var r = 0; r < ROUNDS; r++) {
  var parts = base.split(",");
  var joined = parts.join("|");
  var rep = joined.replace("beta", "B" + r);
  var idx = rep.indexOf("gamma");
  var up = rep.slice(0, 20);
  var t = `r=${r};n=${parts.length};i=${idx}`;
  var cat = "";
  for (var k = 0; k < 8; k++) { cat = cat + up.charAt(k % up.length) + k; }
  acc = (acc + rep.length + idx + t.length + cat.length + parts[parts.length - 1].length) % 1000003;
}
out(acc);
