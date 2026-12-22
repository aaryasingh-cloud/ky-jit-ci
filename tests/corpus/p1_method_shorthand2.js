// P1: method shorthand - more cases
let obj = {
    method1() { return 1; },
    method2() { return 2; },
    async method3() { return 3; },
    *method4() { yield 4; }
};
print(obj.method1());
print(obj.method2());