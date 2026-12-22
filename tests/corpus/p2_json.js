// P2: JSON
let obj = {a: 1, b: "hello", c: [1, 2, 3]};
let json = JSON.stringify(obj);
print(json);
let parsed = JSON.parse(json);
print(parsed.a, parsed.b, parsed.c);