// P1: destructuring
let [a, b, c] = [1, 2, 3];
print(a, b, c);
let {x, y} = {x: 10, y: 20};
print(x, y);
let [first, ...rest] = [1, 2, 3, 4, 5];
print(first, rest);