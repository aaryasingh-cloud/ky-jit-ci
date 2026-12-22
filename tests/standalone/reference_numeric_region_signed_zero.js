// Run with JX_ENABLE_NUMERIC_REGION=1 JX_TRACE_NUMERIC_REGION=1 to exercise the opt-in tier.
// Preserve the sign of the initial induction value in optimized numeric loops.
// Exercise ascending and descending loops with ordinary dense arrays.
function check(actual, expected, label) {
    if (!Object.is(actual, expected)) throw new Error(label + ": expected " + expected + ", got " + actual);
}
function ascending(a) {
    var first = 0;
    for (var i = -0; i < 64; i++) {
        if (i === 0) first = 1 / i;
        a[i] = i;
    }
    return first;
}
function descending(a) {
    var first = 0;
    for (var i = -0; i > -64; i--) {
        if (i === 0) first = 1 / i;
        a[-i] = i;
    }
    return first;
}
function dense() { var a = []; for (var j = 0; j < 64; j++) a.push(j); return a; }
var a = dense(), b = dense();
check(ascending(a), -Infinity, "ascending induction");
check(a[0], -0, "ascending stored value");
check(a[63], 63, "ascending final value");
check(descending(b), -Infinity, "descending induction");
check(b[0], -0, "descending stored value");
check(b[63], -63, "descending final value");
if (typeof console === "object") console.log("NUMERIC_REGION_SIGNED_ZERO_OK");
else print("NUMERIC_REGION_SIGNED_ZERO_OK");
