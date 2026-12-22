// P2: Symbol
let s1 = Symbol("test");
let s2 = Symbol("test");
print(s1 === s2);
print(typeof s1);
let obj = {[s1]: "value"};
print(obj[s1]);