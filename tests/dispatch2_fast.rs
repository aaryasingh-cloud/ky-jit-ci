// JX-VM decoded-epoch lanes, second generation — semantic regression tests for
// the `JX_VM_EPOCH_LANES2` fast paths in `src/vm/interpreter.rs`:
//
//   * `bool_int_truth` — `Bool`/`Int` ToBoolean in the `Jcc`, `Not` and
//     `ToBoolean` arms (the canonical `to_boolean_heap` also probes for a
//     BigInt object, which cannot be one of these two shapes);
//   * `canonical_prop_key` — `Int`/`String` are already canonical property
//     keys, so `to_prop_key` → `primitive_key` is the identity for them
//     (`Symbol` is rewritten and `Utf16String` is rejected, so both decline);
//   * `int_num_binop` — the exact-`Int32` leaf of `num_binop` for `Add`,
//     `Sub`, `Mul`, `Div` and `Mod` (widening, `y == 0`, negative zero);
//   * the inlined hot half of `feedback_note_backedge` (advisory bookkeeping).
//
// Every expectation below was captured from **node v22.24.0** on the same
// source AND reproduced by the pre-change `jx` binary, so a mismatch here
// means THIS change drifted, not that the engine was already wrong.
//
// The lanes are on by default; `JX_VM_EPOCH_LANES2=0` routes all four shapes
// back through the canonical helpers. The in-crate differential
// (`vm::interpreter::dispatch2_lane_tests::both_arms_agree_and_the_lane_fires`)
// runs both arms of the very same binary and asserts they agree, and that the
// lane actually fires; these tests pin the observable answers.

use jx_ir::runtime::value::Value;

fn run(src: &str) -> String {
    match jx_ir::vm::source::run_source(src).expect("vm run failed") {
        Value::String(s) => s.to_string(),
        Value::Utf16String(u) => String::from_utf16_lossy(&u),
        other => format!("{other:?}"),
    }
}

/// `vm::source::run_source` must be deterministic: the same program answered
/// twice (fresh interpreter each time, so the decode cache is cold the second
/// time) may never differ.
fn run_twice(src: &str) -> String {
    let first = run(src);
    let second = run(src);
    assert_eq!(first, second, "non-deterministic result");
    first
}

// ── exact-Int32 arithmetic leaf (`int_num_binop`) ───────────────────────────

#[test]
fn int_arithmetic_edges_match_node() {
    // All five ops, i32 overflow widening, `/` and `%` by zero, and both
    // negative-zero rules (`0 * -1`, `-5 % 3` share the sign of the dividend
    // and must not become `+0`).
    assert_eq!(
        run_twice(
            "function f(){ \
               var r = []; \
               r.push(0 * -1); r.push(1 / (0 * -1)); r.push(5 % 0); \
               r.push(7 % 3); r.push(-7 % 3); \
               r.push(2147483647 + 1); r.push(-2147483648 - 1); \
               r.push(2147483647 * 2); r.push((-5) * 0); r.push(0 * (-5)); \
               r.push(1 / 2); r.push(-1 / 2); \
               return r.join(','); \
             } f();"
        ),
        "0,-Infinity,NaN,1,-1,2147483648,-2147483649,4294967294,0,0,0.5,-0.5"
    );
}

#[test]
fn int_arithmetic_widens_out_of_i32() {
    // A hot loop that walks an `Int` accumulator past `i32::MAX` (through the
    // lane) must widen to `Float` exactly like `num_binop`, and a repeated
    // squaring must not wrap.
    assert_eq!(
        run_twice(
            "function f(){ \
               var s = 2147483000; \
               for (var i = 0; i < 6; i++) { s = s + 1000; } \
               var m = 65536; \
               for (var j = 0; j < 5; j++) { m = m * m; } \
               return s + ':' + m; \
             } f();"
        ),
        "2147489000:1.3407807929942597e+154"
    );
}

// ── Bool/Int ToBoolean lane (`bool_int_truth`) ──────────────────────────────

#[test]
fn int_and_bool_truth_matches_node() {
    // `if`, `!`, ternary, `&&`, `||` and explicit `Boolean(...)` over Int and
    // Bool sources — every site the lane serves.
    assert_eq!(
        run_twice(
            "function f(){ \
               var r = []; \
               for (var i = -2; i <= 2; i++) { r.push(i ? 'T' : 'F'); r.push(!i); if (i) r.push('i'); } \
               r.push(true ? 1 : 0); r.push(false ? 1 : 0); \
               r.push(0 || 'or'); r.push(1 && 'and'); \
               r.push(Boolean(0)); r.push(Boolean(-1)); r.push(!!''); \
               return r.join(','); \
             } f();"
        ),
        "T,false,i,T,false,i,F,true,T,false,i,T,false,i,1,0,or,and,false,true,false"
    );
}

// ── canonical property key lane (`canonical_prop_key`) ──────────────────────

#[test]
fn int_and_string_keys_match_node() {
    // `o[i]` / `a[i]` (Int keys), `o[k]` (String key), `o['1']` and `a['1']`
    // (the Int key the parser folds), a computed `'l'+'ength'`, and a write
    // through an Int key. A hole read must still be `undefined`.
    assert_eq!(
        run_twice(
            "function f(){ \
               var o = { 0: 'z', 1: 'o', x: 'ex' }; \
               var a = [10, 20, 30]; \
               var r = []; \
               for (var i = 0; i < 3; i++) { r.push(o[i]); r.push(a[i]); } \
               var k = 'x', k2 = 'l' + 'ength'; \
               r.push(o[k]); r.push(a[k2]); \
               o[2] = 'two'; r.push(o[2]); \
               r.push(o['1']); r.push(a['1']); \
               return r.join(','); \
             } f();"
        ),
        "z,10,o,20,,30,ex,3,two,o,20"
    );
}

#[test]
fn symbol_and_object_keys_decline_to_the_canonical_path() {
    // `Symbol` keys are rewritten by `to_prop_key` and object keys run
    // `ToPrimitive`, so both must decline the lane and keep their exact
    // observable behaviour.
    assert_eq!(
        run_twice(
            "function f(){ \
               var o = {}; var sym = Symbol('s'); \
               o[sym] = 7; \
               var key = { toString: function () { return 'p'; } }; \
               var o2 = { p: 5 }; \
               return o[sym] + ':' + o2[key]; \
             } f();"
        ),
        "7:5"
    );
}

// ── shapes the lanes must never elide ───────────────────────────────────────

#[test]
fn proxy_get_trap_still_runs_once_per_read() {
    // A `Proxy` is an `Object`, so both the own-load site IC and the key lane
    // decline it: the trap must observe every single read, in order.
    assert_eq!(
        run_twice(
            "function f(){ \
               var log = []; \
               var p = new Proxy({ a: 1, b: 2 }, \
                 { get: function (t, k) { log.push(String(k)); return t[k]; } }); \
               var s = 0; \
               for (var i = 0; i < 3; i++) { s += p.a; s += p['b']; } \
               return s + ':' + log.join(','); \
             } f();"
        ),
        "9:a,b,a,b,a,b"
    );
}

#[test]
fn accessor_reads_are_never_cached_away() {
    // A getter is an observable call: each of the four reads must run it.
    assert_eq!(
        run_twice(
            "function f(){ \
               var n = 0; var o = {}; \
               Object.defineProperty(o, 'p', \
                 { get: function () { n++; return 40 + n; }, configurable: true }); \
               var s = 0; \
               for (var i = 0; i < 4; i++) { s += o.p; } \
               return s + ':' + n; \
             } f();"
        ),
        "170:4"
    );
}

#[test]
fn generators_and_eval_keep_their_own_epochs() {
    // Generators park and eval installs a new module arena mid-run: both must
    // hand control back exactly as before, and the lane results around them
    // must be identical.
    assert_eq!(
        run_twice(
            "function f(){ \
               function* g() { for (var i = 0; i < 4; i++) yield i * 3; } \
               var s = 0; \
               for (var v of g()) { s += v; } \
               for (var i = 0; i < 3; i++) { s += eval('i * 2'); } \
               return s; \
             } f();"
        ),
        "24"
    );
}

#[test]
fn try_catch_finally_in_a_laned_loop_is_unchanged() {
    assert_eq!(
        run_twice(
            "function f(){ \
               var s = ''; \
               for (var i = 0; i < 4; i++) { \
                 try { if (i % 2) throw i; s += 'n' + i; } \
                 catch (e) { s += 'c' + e; } \
                 finally { s += 'f'; } \
               } \
               return s; \
             } f();"
        ),
        "n0fc1fn2fc3f"
    );
}

// ── the tail-call / backedge bookkeeping must stay advisory ────────────────

#[test]
fn long_loops_keep_their_exact_result() {
    // A long-running loop drives both the backedge note (the inlined hot half
    // of `feedback_note_backedge`) and every lane many times; the answer must
    // be exactly the arithmetic one.
    assert_eq!(
        run_twice(
            "function f(){ \
               var s = 0; \
               for (var i = 0; i < 20000; i++) { s = (s + i) % 1000003; } \
               var t = 0; \
               for (var j = 20000; j > 0; j--) { t += j % 7; } \
               return s + ':' + t; \
             } f();"
        ),
        "989403:59998"
    );
}
