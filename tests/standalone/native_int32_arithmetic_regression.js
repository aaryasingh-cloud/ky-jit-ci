// Native tier numeric semantics: compare stdout with the ECMAScript oracle.
// Expected: three lines containing -2147483645, then -150525579.
var x = 2147483647;
var y = 2;
for (var i = 0; i < 2; i++) { x = (x + y) | 0; }
print(x);
var values = [2147483647, 2];
for (var j = 0; j < 2; j++) { values[0] = (values[0] + values[1]) | 0; }
print(values[0]);
var totals = [2147483647, 2147483647, 3];
for (var k = 0; k < 2; k++) { totals[0] = (totals[0] + totals[1] + totals[2]) | 0; }
print(totals[0]);
var word = -123456789;
for (var l = 0; l < 2; l++) { word = ((word << 25) | (word >>> 7)) ^ ((word << 14) | (word >>> 18)) ^ (word >>> 3); }
print(word);
