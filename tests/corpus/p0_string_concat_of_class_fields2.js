// P0: string concat of class fields - more cases
class MyClass {
    constructor() {
        this.a = "hello";
        this.b = "world";
    }
    method() {
        return this.a + " " + this.b;
    }
}
let obj = new MyClass();
print(obj.method());
print(obj.a + obj.b);