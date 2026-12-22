// P1: spread - more cases
let arr1 = [1, 2];
let arr2 = [3, 4];
let combined = [...arr1, ...arr2];
print(combined);
let obj1 = {a: 1};
let obj2 = {b: 2};
let merged = {...obj1, ...obj2, c: 3};
print(merged);