// P1: getters/setters - more cases
let obj = {
    _x: 0,
    get x() { return this._x; },
    set x(v) { this._x = v * 2; },
    get y() { return this._x + 1; }
};
obj.x = 5;
print(obj.x);
print(obj.y);