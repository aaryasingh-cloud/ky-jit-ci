// P1: rest params
function sum(...args) {
    let total = 0;
    for (let x of args) {
        total += x;
    }
    return total;
}
print(sum(1, 2, 3));
print(sum(1, 2, 3, 4, 5));