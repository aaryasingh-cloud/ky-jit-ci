// P2: Proxy
let target = {a: 1, b: 2};
let handler = {
    get(obj, prop) {
        print("get " + prop);
        return obj[prop];
    },
    set(obj, prop, value) {
        print("set " + prop + " = " + value);
        obj[prop] = value;
        return true;
    }
};
let proxy = new Proxy(target, handler);
print(proxy.a);
proxy.c = 3;
print(proxy.c);