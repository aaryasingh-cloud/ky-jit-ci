function zig(n) {
  let total = 0;
  for (let i = 0; i < n; i++) {
    if (i % 3 === 0) {
      total += i;
    } else if (i % 3 === 1) {
      total -= i;
    } else {
      total += i * 2;
    }
  }
  return total;
}
let answer = 0;
for (let n = 0; n < 300; n++) {
  if ((n & 1) === 0) answer += zig(20);
  else answer -= zig(9);
  if (n % 23 === 0) {
    let packet = {value: n, other: 2};
    packet.value += 7;
    answer += packet.value;
  }
}
function directEval(v) {
  let y = 5;
  return eval("v + y");
}
answer += directEval(7);
try {
  throw new TypeError("branch");
} catch (error) {
  answer += error.message.length;
}
let k = 0;
while (k < 25) {
  if (k === 8) { k++; continue; }
  if (k === 17) break;
  answer += k;
  k++;
}
print(answer);
