// P1: 16 array methods
let arr = [1, 2, 3, 4, 5];
print(arr.length);
print(arr.push(6));
print(arr.pop());
print(arr.shift());
print(arr.unshift(0));
print(arr.slice(1, 3));
print(arr.splice(1, 2));
print(arr.concat([7, 8]));
print(arr.join("-"));
print(arr.indexOf(3));
print(arr.lastIndexOf(3));
print(arr.reverse());
print(arr.sort());
print(arr.filter(x => x > 2));
print(arr.map(x => x * 2));
print(arr.reduce((a, b) => a + b, 0));