// Regex-heavy: test/match/replace (global) in a loop.
function out(x) { if (typeof print === "function") { print(x); } else { console.log(x); } }
var ROUNDS = 2000;
var acc = 0;
var text = "the quick brown fox jumps over 42 lazy dogs and 7 cats in 2026";
var reWord = /[a-z]+/g, reNum = /\d+/g, reTest = /^the /, reRep = /\s+/g;
for (var r = 0; r < ROUNDS; r++) {
  var words = text.match(reWord);
  var nums = text.match(reNum);
  var hit = reTest.test(text) ? 1 : 0;
  var rep = text.replace(reRep, "_");
  var n = 0;
  var mm = reWord.exec(text);
  while (mm !== null) { n++; mm = reWord.exec(text); if (n > 40) { break; } }
  reWord.lastIndex = 0;
  acc = (acc + words.length + nums.length + hit + rep.length + n) % 1000003;
}
out(acc);
