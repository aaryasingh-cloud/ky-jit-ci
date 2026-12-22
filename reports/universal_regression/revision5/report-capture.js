// Capture upstream report storage before the test runs. Never generate a
// success report on behalf of a guest that did not actually make one.
var __jx_sm_verify = (function (get, sink, Err) {
    return function () {
        var cases = get();
        if (!cases.length) throw new Err("no upstream report cases");
        for (var i = 0; i < cases.length; i++) {
            if (cases[i].passed !== true) throw new Err("upstream report failure");
        }
        sink("JX_SM_CASES " + cases.length);
    };
})(getTestCases, print, Error);
