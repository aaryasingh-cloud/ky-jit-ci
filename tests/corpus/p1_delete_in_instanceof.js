// P1: delete/in/instanceof
let obj = {a: 1, b: 2};
print("a" in obj);
delete obj.a;
print("a" in obj);
print(obj instanceof Object);