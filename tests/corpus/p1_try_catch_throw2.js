// P1: try/catch/throw - more cases
try {
    throw new Error("test error");
} catch (e) {
    print(e.message);
} finally {
    print("finally");
}

try {
    let x = 1;
    throw x;
} catch (e) {
    print("caught: " + e);
}

try {
    throw "string error";
} catch (e) {
    print("caught string: " + e);
}