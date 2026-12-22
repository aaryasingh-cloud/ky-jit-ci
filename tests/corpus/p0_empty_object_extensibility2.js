// P0: empty object extensibility - more cases
let obj = {};
obj["dynamic"] = "value";
print(obj.dynamic);
obj.newProp = 42;
print(obj.newProp);