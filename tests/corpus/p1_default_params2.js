// P1: default params - more cases
function f(a, b = a * 2, c = b + 1) {
    return a + b + c;
}
print(f(1));
print(f(1, 2));
print(f(1, 2, 3));