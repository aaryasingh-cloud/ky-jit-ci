// The portable subset of SpiderMonkey's assertEq host contract.
// Only SameValue comparison and an optional diagnostic, not shell internals.
function assert(condition) {
    if (!condition) throw new Error('assertion failed');
}
function assertEq(actual, expected, message) {
    if (!Object.is(actual, expected)) throw new Error('assertEq: ' + (message || '') + ' expected ' + String(expected) + ' got ' + String(actual));
    assert(true);
}
function assertThrowsInstanceOf(fn, expected, message) {
    var threw = false;
    try { fn(); } catch (e) {
        threw = true;
        if (!(e instanceof expected)) throw new Error('assertThrowsInstanceOf: wrong exception ' + (message || ''));
    }
    if (!threw) throw new Error('assertThrowsInstanceOf: no exception ' + (message || ''));
    assert(true);
}
