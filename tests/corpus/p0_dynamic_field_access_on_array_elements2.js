// P0: dynamic field access on array elements - more cases
let arr = [{x: 1}, {y: 2}, {z: 3}];
arr[0].newField = 100;
print(arr[0].x);
print(arr[0].newField);