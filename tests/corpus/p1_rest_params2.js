// P1: rest params - more cases
function f(first, ...rest) {
    print("first:", first);
    print("rest:", rest);
}
f(1, 2, 3, 4);
f("a");