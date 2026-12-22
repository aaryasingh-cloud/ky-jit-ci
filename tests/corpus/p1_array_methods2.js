// P1: 16 array methods - more cases
let arr = [1, 2, 3, 4, 5];
print(arr.find(x => x > 3));
print(arr.findIndex(x => x > 3));
print(arr.some(x => x > 3));
print(arr.every(x => x > 0));
print(arr.flat());
print(arr.flatMap(x => [x, x * 10]));
print(arr.fill(0, 1, 3));
print(arr.copyWithin(0, 3));
print(Array.from([1, 2, 3]));
print(Array.of(1, 2, 3));
print([1, 2].entries());
print([1, 2].keys());
print([1, 2].values());
print(arr.toString());
print(arr.toLocaleString());
print(arr[Symbol.iterator]());