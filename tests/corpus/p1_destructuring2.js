// P1: destructuring - more cases
let [a, , c] = [1, 2, 3];
print(a, c);
let {x: newX, y: newY} = {x: 10, y: 20};
print(newX, newY);
let {a: a1 = 1, b: b1 = 2} = {a: 10};
print(a1, b1);