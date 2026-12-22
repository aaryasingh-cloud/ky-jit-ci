// P1: delete/in/instanceof - more cases
let arr = [1, 2, 3];
print(1 in arr);
delete arr[1];
print(1 in arr);
print(arr instanceof Array);
print({} instanceof Object);
function F() {}
print(new F() instanceof F);