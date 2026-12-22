// P2: Symbol - more cases
let s1 = Symbol.for("shared");
let s2 = Symbol.for("shared");
print(s1 === s2);
print(Symbol.keyFor(s1));
let obj = {};
obj[Symbol.iterator] = function*() { yield 1; yield 2; };
for (let x of obj) {
    print(x);
}