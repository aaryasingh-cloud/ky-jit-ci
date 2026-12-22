// P1: getters/setters
let obj = {
    _value: 0,
    get value() {
        return this._value;
    },
    set value(v) {
        this._value = v * 2;
    }
};
obj.value = 5;
print(obj.value);