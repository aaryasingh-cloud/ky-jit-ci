// P2: Proxy - more cases
let target = {a: 1};
let handler = {
    has(obj, prop) {
        print("has " + prop);
        return prop in obj;
    },
    deleteProperty(obj, prop) {
        print("delete " + prop);
        return delete obj[prop];
    },
    ownKeys(obj) {
        print("ownKeys");
        return Reflect.ownKeys(obj);
    }
};
let proxy = new Proxy(target, handler);
print("a" in proxy);
print("b" in proxy);
delete proxy.a;
print(Object.keys(proxy));