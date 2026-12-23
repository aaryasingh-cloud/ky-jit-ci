//! In-process bytecode-bloat tests for the JX-VM lowerer
//! (`src/lower/semantic_to_bytecode.rs`).
//!
//! Three lowering-time redundancies are pinned here. Every one of them is a
//! *dispatch* the VM used to execute for nothing; every semantic expectation
//! is a **node v22** answer, never a snapshot of what `jx` prints today.
//!
//! 1. **Loop-condition `Not`** (`FnBuilder::loop_jcc_flip`). `Jcc` already
//!    applies ToBoolean, so `Not(cond)` + `Jcc(!cond) → exit` is the same test
//!    as `Jcc(cond) → body` with the edges swapped. The flip keeps the
//!    iterating path one dispatch shorter; only the once-per-loop exit pays a
//!    stub `Jmp`.
//! 2. **`ToNumeric` on an update whose operand is already a Number**
//!    (`FnBuilder::provably_numeric_target` + `num_only`). `++`/`--` emit
//!    `ToNumeric` so a string, an object's `valueOf` or a `Symbol`/`BigInt`
//!    TypeError is reproduced exactly. When the binding provably holds a
//!    plain Number that step is the identity and can be dropped — but the
//!    proof is *name-based and invariant over every write*, so any write that
//!    could store a non-Number keeps the step (fail closed).
//! 3. **Dead `Mov`** (`FnBuilder::dead_mov_elim`). A copy into a register no
//!    later instruction reads cannot be observed. In `<main>`/eval bodies
//!    every expression statement copies its completion value into the
//!    completion register; all but the last live one are dead.
//!
//! Everything here runs in process (no binary), so the suite is fast and
//! deterministic. `tests/bytecode_bloat.rs` covers the same lowerer through
//! the real binary when one is available.

use jx_ir::frontend::ast::Program;
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::runtime::value::Value;
use jx_ir::vm::bytecode::BytecodeModule;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::source::run_source;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn parse(src: &str) -> Program {
    jx_ir::frontend::parse(src).unwrap_or_else(|e| panic!("parse {src:?}: {e}"))
}

fn lower(src: &str) -> BytecodeModule {
    BytecodeLowerer::lower_program(&parse(src))
        .unwrap_or_else(|e| panic!("lowering rejected {src:?}: {e}"))
        .module
}

fn count(m: &BytecodeModule, f: impl Fn(&Instr) -> bool) -> usize {
    m.functions
        .iter()
        .flat_map(|fun| fun.blocks.iter())
        .flat_map(|b| b.instrs.iter())
        .filter(|i| f(i))
        .count()
}

fn nots(m: &BytecodeModule) -> usize {
    count(m, |i| matches!(i, Instr::Not { .. }))
}

fn tonumerics(m: &BytecodeModule) -> usize {
    count(m, |i| matches!(i, Instr::ToNumeric { .. }))
}

fn numeric_steps(m: &BytecodeModule) -> usize {
    count(m, |i| matches!(i, Instr::NumericStep { .. }))
}

fn movs(m: &BytecodeModule) -> usize {
    count(m, |i| matches!(i, Instr::Mov { .. }))
}

/// A deterministic rendering of a scalar value (what the script computed).
fn rendered(v: &Value) -> String {
    match v {
        Value::Undefined => "undefined".to_string(),
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) | Value::Number(f) => number_str(*f),
        Value::String(s) => format!("\"{s}\""),
        Value::Utf16String(u) => format!("utf16:{:?}", u.to_vec()),
        other => format!("{other:?}"),
    }
}

fn number_str(f: f64) -> String {
    if f.is_nan() {
        "NaN".to_string()
    } else if f == f64::INFINITY {
        "Infinity".to_string()
    } else if f == f64::NEG_INFINITY {
        "-Infinity".to_string()
    } else if f == 0.0 {
        if f.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        }
    } else {
        format!("{f}")
    }
}

/// Run `src` and render its value, or `err:…` for a thrown error.
fn eval(src: &str) -> String {
    match run_source(src) {
        Ok(v) => rendered(&v),
        Err(e) => format!("err:{e}"),
    }
}

/// Assert the script computes exactly what node v22 computes.
#[track_caller]
fn expect(src: &str, want: &str) {
    let got = eval(src);
    assert_eq!(got, want, "source: {src}");
}

// ---------------------------------------------------------------------------
// 1. loop-condition `Not`
// ---------------------------------------------------------------------------

/// A `while` loop's condition is tested by `Jcc` itself: the `Not` that used
/// to be emitted in front of it is gone, and nothing else replaces it.
#[test]
fn while_condition_emits_no_not() {
    let with_loop = lower(
        "function f(n){ let s=0; let i=0; while (i<n) { s=s+i; i=i+1; } return s; } print(f(3));",
    );
    let no_loop = lower("function f(n){ let s=0; return s; } print(f(3));");
    assert_eq!(
        nots(&with_loop),
        nots(&no_loop),
        "a `while` condition must not cost a `Not` (with_loop {} vs no_loop {})",
        nots(&with_loop),
        nots(&no_loop)
    );
}

/// Same for a C-style `for` loop.
#[test]
fn for_condition_emits_no_not() {
    let with_loop = lower(
        "function f(n){ let s=0; for (let i=0;i<n;i=i+1){ s=s+i; } return s; } print(f(3));",
    );
    let no_loop = lower("function f(n){ let s=0; return s; } print(f(3));");
    assert_eq!(
        nots(&with_loop),
        nots(&no_loop),
        "a `for` condition must not cost a `Not` (with_loop {} vs no_loop {})",
        nots(&with_loop),
        nots(&no_loop)
    );
}

/// A nested pair of loops costs no `Not` either — one per loop has to go.
#[test]
fn nested_loop_conditions_emit_no_not() {
    let with_loops = lower(
        "function f(n){ let s=0; for (let i=0;i<n;i=i+1){ let j=0; while (j<n) { s=s+1; j=j+1; } } return s; } print(f(3));",
    );
    let no_loops = lower("function f(n){ let s=0; return s; } print(f(3));");
    assert_eq!(nots(&with_loops), nots(&no_loops));
}

// ---------------------------------------------------------------------------
// 2. `ToNumeric` on an already-numeric update operand
// ---------------------------------------------------------------------------

/// `for (let i = 0; …; i++)` — the counter is a lexical binding initialised to
/// a Number and never written with anything else, so `i++`'s `ToNumeric` is
/// the identity and is not emitted. The numeric step itself stays.
#[test]
fn for_update_on_a_numeric_counter_skips_tonumeric() {
    let m = lower(
        "function f(n){ let s=0; for (let i=0;i<n;i++){ s=s+i; } return s; } print(f(3));",
    );
    assert_eq!(tonumerics(&m), 0, "numeric counter update must skip ToNumeric");
    assert_eq!(numeric_steps(&m), 1, "the numeric step itself must survive");
}

/// Same for a `while` loop whose counter is bumped in the body.
#[test]
fn while_counter_update_skips_tonumeric() {
    let m = lower("function f(n){ let i=0; while (i<n) { i++; } return i; } print(f(3));");
    assert_eq!(tonumerics(&m), 0);
    assert_eq!(numeric_steps(&m), 1);
}

/// Fail-closed: a `var` counter keeps `ToNumeric`. A `var` binding is not
/// TDZ-guarded and hoists as `undefined`, so the lowering does not claim the
/// fact for it.
#[test]
fn var_counter_keeps_tonumeric() {
    let m = lower("function f(n){ var i=0; while (i<n) { i++; } return i; } print(f(3));");
    assert_eq!(tonumerics(&m), 1, "`var` counters stay fail-closed");
}

/// Fail-closed: a counter initialised with a STRING (a perfectly ordinary
/// `for (let i = "0"; i < 3; i++)`) must keep its coercion.
#[test]
fn string_initialised_counter_keeps_tonumeric() {
    let m = lower("function f(n){ let i='0'; while (i<n) { i++; } return i; } print(f(3));");
    assert_eq!(tonumerics(&m), 1);
}

/// Fail-closed: one non-numeric write anywhere in the body disables the claim
/// for that binding, even though the update itself looks numeric.
#[test]
fn counter_written_with_a_string_keeps_tonumeric() {
    let m = lower(
        "function f(n){ let i=0; while (i<n) { if (i===1) i='x'; i++; } return i; } print(f(3));",
    );
    assert_eq!(tonumerics(&m), 1);
}

/// Fail-closed: a non-arrow closure in the body may write the counter.
#[test]
fn counter_written_by_a_closure_keeps_tonumeric() {
    let m = lower(
        "function f(n){ let i=0; const b = () => { i = '7'; }; for (; i<n; i++) { if (i===0) b(); } return i; } print(f(3));",
    );
    assert_eq!(tonumerics(&m), 1);
}

/// Fail-closed: a parameter is excluded (`arguments[0]` aliasing can rewrite
/// it), so `a++` keeps `ToNumeric`.
#[test]
fn parameter_update_keeps_tonumeric() {
    let m = lower("function f(a){ a++; return a; } print(f(1));");
    assert_eq!(tonumerics(&m), 1);
}

/// Fail-closed: a member target is never claimed.
#[test]
fn member_update_keeps_tonumeric() {
    let m = lower("let o = { n: 0 }; o.n++; print(o.n);");
    assert_eq!(tonumerics(&m), 1);
}

/// Fail-closed: a `for-of` head binding of the same name in the body means the
/// name can hold an arbitrary value, so the update keeps its step.
#[test]
fn for_of_shadow_keeps_tonumeric() {
    let m = lower(
        "function f(n, xs){ let i=0; for (; i<n; i++) { for (let i of xs) { i++; } } return i; } print(f(3, [1]));",
    );
    assert_eq!(tonumerics(&m), 2, "both updates stay fail-closed");
}

// ---------------------------------------------------------------------------
// 3. dead `Mov`
// ---------------------------------------------------------------------------

/// Only the completion copy that is actually read survives: adding dead
/// expression statements must not add `Mov`s.
#[test]
fn dead_completion_copies_are_dropped() {
    let one = lower("let a=1; a;");
    let three = lower("let a=1; a; a; a;");
    assert_eq!(
        movs(&three),
        movs(&one),
        "extra statement completions are dead copies (three {} vs one {})",
        movs(&three),
        movs(&one)
    );
}

/// The completion value itself is still exactly right (node's answer).
#[test]
fn completion_value_is_preserved() {
    expect("1; 2; 3;", "3");
    expect("40 + 2;", "42");
    expect("1; ; 2;", "2");
    expect("let x=0; while (x<3) { x = x + 1; } x", "3");
    expect("for (let i=0;i<3;i++) { 7; }", "7");
    expect("if (0) { 1; } else { 2; }", "2");
    expect("try { 1; } finally { 2; }", "1");
    expect("switch (1) { case 1: 5; break; default: 6; }", "5");
    expect("let s=''; for (let i=0;i<3;i++){ s = s + i; } s", "\"012\"");
}

// ---------------------------------------------------------------------------
// 4. ToNumeric semantics (node v22 answers)
// ---------------------------------------------------------------------------

/// `++`/`--` must still coerce exactly what ECMAScript says, for every operand
/// the elision is NOT allowed to claim, and must produce the exact Number for
/// the ones it is.
#[test]
fn update_coercion_matches_node() {
    // Numbers keep their carrier and their value.
    expect("let i=1; i++; i", "2");
    expect("let i=1; ++i; i", "2");
    expect("let i=1.5; i++; i", "2.5");
    expect("let i=2147483647; i++; i", "2147483648");
    // Postfix yields the OLD value, prefix the new one.
    expect("let i=1; let j=i++; j", "1");
    expect("let i=1; let j=i++; i", "2");
    expect("let i=1; let j=++i; j", "2");
    // `-0` and NaN survive the step.
    expect("let i=-0; let j=i++; 1/j", "-Infinity");
    // Postfix yields the pre-step value with its sign intact (`-0`, which
    // `ToNumeric` must not normalise away).
    expect("let i=-0; let j=i++; j", "-0");
    expect("let i=NaN; i++; i", "NaN");
    // Strings, booleans, null and undefined coerce.
    expect("let i='5'; i++; i", "6");
    expect("let i=''; i++; i", "1");
    expect("let i=null; i++; i", "1");
    expect("let i=undefined; i++; i", "NaN");
    expect("let i=true; i++; i", "2");
    // Objects run `valueOf` / `toString`, in that order.
    expect("let i={valueOf(){return 41;}}; i++; i", "42");
    expect("let i={toString(){return '7';}}; i++; i", "8");
    // A BigInt survives ToNumeric (it is not a Number).
    expect("let i=10n; i++; typeof i", "\"bigint\"");
    expect("let i=10n; i++; String(i)", "\"11\"");
    expect("function f(a){ a++; return String(a); } f(1n)", "\"2\"");
    // A Symbol throws a TypeError.
    expect(
        "let i=Symbol('s'); try { i++; 'no-throw'; } catch (e) { e instanceof TypeError; }",
        "true",
    );
    expect(
        "function f(a){ try { a++; 'no'; } catch (e) { e instanceof TypeError; } } f(Symbol());",
        "true",
    );
}

/// A loop counter whose body writes it non-numerically must still coerce on the
/// next `++` — including the very case the elision is tempted by (a `for` head
/// initialised to `0`).
#[test]
fn counter_that_turns_into_a_string_still_coerces() {
    // node: "" + 0, then i='9' → s="09", then "9"++ → 10 → 10 < 3 false.
    expect(
        "function f(){ let s=''; for (let i=0;i<3;i++){ if (i===1) i='9'; s = s + i; } return s; } f()",
        "\"09\"",
    );
    // node: bump() sets i="7", then "7"++ → 8 → 8 < 2 false.
    expect(
        "function f(){ let i=0; const bump=()=>{ i='7'; }; for (; i<2; i++) { if (i===0) bump(); } return i; } f()",
        "8",
    );
    // BigInt counters stay BigInt.
    expect(
        "function f(){ let s=''; for (let i=0n; i<3n; i++) { s = s + String(i); } return s; } f()",
        "\"012\"",
    );
}

// ---------------------------------------------------------------------------
// 5. loop-condition truthiness (node v22 answers)
// ---------------------------------------------------------------------------

/// The flipped `Jcc` must apply ToBoolean to the raw condition value exactly
/// once per test — same value, same number of evaluations.
#[test]
fn loop_condition_truthiness_matches_node() {
    expect("let n=3, c=0; while (n) { n--; c++; } c", "3");
    expect("let x=NaN, c=0; while (x) { c++; } c", "0");
    expect("let c=0; while (false) { c++; } c", "0");
    expect("let o={}, c=0; while (o) { c++; if (c===2) o=null; } c", "2");
    expect("let c=0; while ('') { c++; } c", "0");
    expect("let c=0; while (0n) { c++; } c", "0");
    expect("let i=0; while(i<3) i++; i", "3");
    // The condition is evaluated once per iteration, in order.
    expect(
        "let n=0; const o={get v(){ n++; return n<3; }}; let c=0; for (let i=0;i<10 && o.v; i++) c++; c",
        "2",
    );
    expect(
        "let n=0; const o={get v(){ n++; return n<3; }}; let c=0; for (let i=0;i<10 && o.v; i++) c++; n",
        "3",
    );
}

// ---------------------------------------------------------------------------
// 6. loop control flow through the new layout
// ---------------------------------------------------------------------------

#[test]
fn loop_control_flow_matches_node() {
    // break / continue in a `while`.
    expect(
        "let s=0; let i=0; while (i<5){ i++; if (i===3) continue; if (i===4) break; s=s+i; } s",
        "3",
    );
    expect(
        "let s=0; let i=0; while (i<5){ i++; if (i===3) continue; if (i===4) break; s=s+i; } i",
        "4",
    );
    // break / continue in a `for` (continue runs the update).
    expect("let t=0; for (let i=0;i<4;i++){ if (i===2) continue; t = t + i; } t", "4");
    // labelled continue out of a nested loop.
    expect(
        "let s=0; outer: for (let i=0;i<3;i++){ for (let j=0;j<3;j++){ if (j===1) continue outer; s++; } } s",
        "3",
    );
    // labelled break out of a nested loop.
    expect(
        "let s=0; outer: for (let i=0;i<3;i++){ for (let j=0;j<3;j++){ if (j===1) break outer; s++; } } s",
        "1",
    );
    // a `for` loop with no body at all.
    expect("let c=0; for (let i=0;i<4;i++) c++; c", "4");
    expect("let i=0; for (;i<4;i++) ; i", "4");
    // do/while keeps its evaluate-then-test order.
    expect("let i=0; do { i++; } while (i<3); i", "3");
    expect("let i=9; do { i++; } while (i<3); i", "10");
    // a loop whose body always breaks on the first iteration.
    expect("let i=0; while (true) { i++; break; } i", "1");
    // nested loops with a shared counter-free condition.
    expect(
        "let c=0; for (let i=0;i<3;i++){ let j=0; while (j<3) { c++; j++; } } c",
        "9",
    );
    // a `try`/`finally` inside a loop body (handler edges survive the flip).
    expect(
        "let c=0; for (let i=0;i<3;i++){ try { if (i===1) throw 1; c++; } catch (e) { c = c + 10; } finally { c = c + 100; } } c",
        "312",
    );
}

// ---------------------------------------------------------------------------
// 7. one combined programme, node-checked end to end
// ---------------------------------------------------------------------------

/// A programme that exercises all three changes at once still computes node's
/// answer.
#[test]
fn combined_programme_matches_node() {
    let src = r#"
        function sum(n) {
            let total = 0;
            for (let i = 0; i < n; i++) {
                if (i % 3 === 0) total = total + i;
                let inner = 0;
                while (inner < 2) { inner++; total = total - 1; }
            }
            return total;
        }
        function count(n) {
            let i = 0;
            while (i < n) { i++; }
            return i;
        }
        let a = sum(10);
        let b = count(7);
        a + ':' + b;
    "#;
    expect(src, "\"-2:7\"");
}
