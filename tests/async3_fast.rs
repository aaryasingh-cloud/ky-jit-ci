// Differential / contract tests for the builtin + async paths owned by
// `src/vm/ops_async.rs` (combinator settlement, promise jobs, await resume,
// builtin dispatch, spread arguments, string/array methods).
//
// Every program below is written so that the answer is decided by the VM
// itself and delivered through a settled Promise: the test then checks the
// promise is *fulfilled* carrying "PASS". A pending promise or a rejection
// fails the test, so a broken continuation can never be mistaken for a pass.
//
// These assertions must hold identically for both A/B arms of
// `JX_ASYNC3_COMBINATOR_LEGACY` (default arm = slot-trimmed combinator
// settlement, `=1` = legacy whole-state clone). They therefore pin the
// *semantics* of the change rather than its implementation.

use jx_ir::runtime::value::Value;
use jx_ir::vm::{helpers::heap_get, source::run_source_vm};

/// Run `src` (which must end in `return <promise>;`) and assert the returned
/// promise is fulfilled with the string "PASS".
fn assert_pass(src: &str) {
    let (v, vm) = run_source_vm(src).expect("VM execution");
    let Value::Object(p) = v else {
        panic!("program did not return a Promise object: {v:?}")
    };
    let fields = &heap_get(&vm.heap, p).unwrap().fields;
    assert_eq!(
        fields.first(),
        Some(&Value::String("fulfilled".into())),
        "returned promise was not fulfilled (state {fields:?})"
    );
    assert_eq!(
        fields.get(1),
        Some(&Value::String("PASS".into())),
        "VM-side assertion failed (value {:?})",
        fields.get(1)
    );
}

/// Determinism guard: the same program run twice must produce the same
/// completion value.
fn assert_deterministic(src: &str) {
    let (a, _) = run_source_vm(src).expect("VM execution (1)");
    let (b, _) = run_source_vm(src).expect("VM execution (2)");
    assert_eq!(a, b, "non-deterministic completion value");
}

#[test]
fn promise_all_preserves_input_order_and_values() {
    assert_pass(
        r#"
        var p = Promise.all([
            Promise.resolve(10), 20, Promise.resolve(30)
        ]).then(function (v) {
            return (v.length === 3 && v[0] === 10 && v[1] === 20 && v[2] === 30)
                ? "PASS" : "FAIL:" + v.join(",");
        });
        return p;
        "#,
    );
}

#[test]
fn promise_all_empty_resolves_with_empty_array() {
    assert_pass(
        r#"
        var p = Promise.all([]).then(function (v) {
            return (v.length === 0) ? "PASS" : "FAIL";
        });
        return p;
        "#,
    );
}

#[test]
fn promise_all_rejects_on_first_rejection() {
    assert_pass(
        r#"
        var p = Promise.all([
            Promise.resolve(1), Promise.reject("boom"), Promise.resolve(3)
        ]).then(
            function () { return "FAIL:fulfilled"; },
            function (e) { return (e === "boom") ? "PASS" : "FAIL:" + e; }
        );
        return p;
        "#,
    );
}

#[test]
fn promise_race_takes_the_first_settled() {
    assert_pass(
        r#"
        var p = Promise.race([
            Promise.resolve("first"), Promise.resolve("second")
        ]).then(function (v) { return v === "first" ? "PASS" : "FAIL:" + v; });
        return p;
        "#,
    );
}

#[test]
fn promise_any_takes_the_first_fulfilment() {
    assert_pass(
        r#"
        var p = Promise.any([
            Promise.reject("no"), Promise.resolve("yes")
        ]).then(function (v) { return v === "yes" ? "PASS" : "FAIL:" + v; });
        return p;
        "#,
    );
}

#[test]
fn promise_any_all_rejected_is_an_aggregate_error_with_every_reason() {
    // Exercises the `Promise.any` completion branch of
    // `vm_combinator_countdown` (the branch the slot-trim touches): the
    // AggregateError must still carry all three reasons in input order.
    assert_pass(
        r#"
        var p = Promise.any([
            Promise.reject("a"), Promise.reject("b"), Promise.reject("c")
        ]).then(
            function () { return "FAIL:fulfilled"; },
            function (e) {
                var errs = e && e.errors;
                if (!errs || errs.length !== 3) return "FAIL:no-errors";
                if (errs[0] !== "a" || errs[1] !== "b" || errs[2] !== "c")
                    return "FAIL:order:" + errs.join(",");
                return "PASS";
            }
        );
        return p;
        "#,
    );
}

#[test]
fn promise_all_settled_reports_status_and_payloads() {
    assert_pass(
        r#"
        var p = Promise.allSettled([
            Promise.resolve(7), Promise.reject("bad")
        ]).then(function (v) {
            if (v.length !== 2) return "FAIL:len";
            if (v[0].status !== "fulfilled" || v[0].value !== 7) return "FAIL:0";
            if (v[1].status !== "rejected" || v[1].reason !== "bad") return "FAIL:1";
            return "PASS";
        });
        return p;
        "#,
    );
}

#[test]
fn promise_all_settled_never_rejects() {
    assert_pass(
        r#"
        var p = Promise.allSettled([Promise.reject(1)]).then(
            function (v) { return v.length === 1 ? "PASS" : "FAIL"; },
            function () { return "FAIL:rejected"; }
        );
        return p;
        "#,
    );
}

#[test]
fn then_callbacks_run_in_registration_order() {
    // Microtask ordering must not depend on combinator bookkeeping.
    assert_pass(
        r#"
        var log = "";
        var p = Promise.resolve(0).then(function () {
            log += "a";
            return Promise.resolve(0).then(function () { log += "b"; });
        }).then(function () {
            log += "c";
            return (log === "abc") ? "PASS" : "FAIL:" + log;
        });
        return p;
        "#,
    );
}

#[test]
fn await_resumes_after_the_awaited_promise_settles() {
    assert_pass(
        r#"
        async function step() {
            var a = await Promise.resolve(1);
            var b = await Promise.resolve(a + 1);
            var c = await Promise.all([Promise.resolve(b + 1), b + 2]);
            return (a === 1 && b === 2 && c[0] === 3 && c[1] === 4) ? "PASS" : "FAIL";
        }
        return step().then(function (r) { return r; });
        "#,
    );
}

#[test]
fn async_function_throw_becomes_a_rejected_promise() {
    assert_pass(
        r#"
        async function boom() { throw "explode"; }
        var p = boom().then(
            function () { return "FAIL:fulfilled"; },
            function (e) { return e === "explode" ? "PASS" : "FAIL:" + e; }
        );
        return p;
        "#,
    );
}

#[test]
fn spread_arguments_reach_builtins_exactly() {
    // `Math.max(...arr)` builds a spread argument vector that the builtin
    // dispatcher consumes; the direct call must produce the same answer.
    assert_pass(
        r#"
        var arr = [3, 1, 4, 1, 5, 9, 2, 6];
        var direct = Math.max(arr[0], arr[1], arr[2], arr[3], arr[4], arr[5], arr[6], arr[7]);
        var spread = Math.max(...arr);
        var minSpread = Math.min(...arr);
        var p = Promise.resolve(0).then(function () {
            if (direct !== spread) return "FAIL:max:" + direct + "/" + spread;
            if (spread !== 9) return "FAIL:maxval:" + spread;
            if (minSpread !== 1) return "FAIL:minval:" + minSpread;
            return "PASS";
        });
        return p;
        "#,
    );
}

#[test]
fn string_and_array_methods_keep_their_results() {
    assert_pass(
        r#"
        var s = "The_quick_brown_fox";
        var a = [5, 3, 8, 1];
        var p = Promise.resolve(0).then(function () {
            if (s.split("_").length !== 4) return "FAIL:split";
            if (s.indexOf("brown") !== 10) return "FAIL:indexOf";
            if (s.slice(4, 9) !== "quick") return "FAIL:slice";
            if (s.toUpperCase() !== "THE_QUICK_BROWN_FOX") return "FAIL:upper";
            if (a.slice(1, 3).join(",") !== "3,8") return "FAIL:aslice";
            if (a.indexOf(8) !== 2) return "FAIL:aindex";
            if (a.join("-") !== "5-3-8-1") return "FAIL:join";
            return "PASS";
        });
        return p;
        "#,
    );
}

#[test]
fn builtin_this_binding_is_unchanged_for_method_and_extracted_calls() {
    // The same builtin reached through a receiver and through an extracted
    // value must agree (receiver substitution is what `call_builtin`'s
    // `this`-arg rule decides).
    assert_pass(
        r#"
        var max = Math.max;
        var viaReceiver = Math.max(1, 9, 4);
        var viaValue = max(1, 9, 4);
        var p = Promise.resolve(0).then(function () {
            if (viaReceiver !== 9) return "FAIL:receiver:" + viaReceiver;
            if (viaValue !== 9) return "FAIL:value:" + viaValue;
            return "PASS";
        });
        return p;
        "#,
    );
}

#[test]
fn combinator_settlement_is_deterministic() {
    assert_deterministic(
        r#"
        var p = Promise.all([Promise.resolve(1), Promise.resolve(2)]).then(function (v) {
            return "PASS:" + v.join(",");
        });
        return p;
        "#,
    );
}
