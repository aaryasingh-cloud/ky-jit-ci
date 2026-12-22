// P1: template strings - more cases
let a = 1, b = 2;
print(`${a} + ${b} = ${a + b}`);
let tag = (strings, ...values) => strings[0] + values[0] + strings[1];
print(tag`Hello ${"World"}!`);