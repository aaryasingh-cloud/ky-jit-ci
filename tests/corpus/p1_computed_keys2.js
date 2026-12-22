// P1: computed keys - more cases
let prefix = "prop";
let obj = {
    [prefix + "1"]: "value1",
    [prefix + "2"]: "value2",
    ["computed" + "Key"]: "value3"
};
print(obj.prop1);
print(obj.prop2);
print(obj.computedKey);