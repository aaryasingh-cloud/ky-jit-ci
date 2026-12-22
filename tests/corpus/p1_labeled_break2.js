// P1: labeled break - more cases
outer: for (let i = 0; i < 3; i++) {
    inner: for (let j = 0; j < 3; j++) {
        if (j === 1) {
            continue outer;
        }
        print(i, j);
    }
}
print("after labeled continue");