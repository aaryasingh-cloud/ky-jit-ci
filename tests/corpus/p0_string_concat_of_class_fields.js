// P0: string concat of class fields
class MyClass {
    constructor() {
        this.a = "hello";
        this.b = "world";
    }
}
let obj = new MyClass();
print(obj.a + " " + obj.b);