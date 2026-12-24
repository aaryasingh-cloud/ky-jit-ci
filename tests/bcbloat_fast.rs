//! In-process bytecode-bloat tests for the JX-VM lowerer
//! (`src/lower/semantic_to_bytecode.rs`).
//!
//! Two lowering-time redundancies are pinned here, plus the shape that must
//! NOT change. Every one of them is a *dispatch* the VM used to execute for
//! nothing; every semantic expectation is a **node v22** answer, never a
//! snapshot of what `jx` prints today.
//!
//! 1. **Loop-condition `Not`** (`FnBuilder::loop_jcc_flip`). `Jcc` already
//!    applies ToBoolean, so `Not(cond)` + `Jcc(!cond) → exit` is the same test
//!    as `Jcc(cond) → body` with the edges swapped. The flip keeps the
//!    iterating path one dispatch shorter; only the once-per-loop exit pays a
//!    stub `Jmp`.
//! 2. **Dead `Mov`** (`FnBuilder::dead_mov_elim`). A copy into a register no
//!    later instruction reads cannot be observed. In `<main>`/eval bodies
//!    every expression statement copies its completion value into the
//!    completion register; all but the last live one are dead.
//! 3. **The `ToNumeric` → `NumericStep` → `Mov` adjacency must survive.** The
//!    interpreter runs that triple in ONE dispatch when the operand is a
//!    numeric primitive, so eliding the `ToNumeric` (the identity on a
//!    Number) would *cost* a dispatch. The tests below pin the adjacency, and
//!    the coercion semantics of `++`/`--` for every operand it cannot fuse.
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
// 2. the update fusion must keep its shape
// ---------------------------------------------------------------------------

/// `++`/`--` on a local emits `ToNumeric` immediately followed by
/// `NumericStep` (and its write-back `Mov`) in the same block, because the
/// interpreter executes all three in ONE dispatch when the operand is a
/// numeric primitive. That fusion is the reason an `i++` costs a single
/// dispatch today: eliding the `ToNumeric` (it is the identity on a Number)
/// turns one dispatch back into two, so the lowering must keep emitting it.
#[test]
fn update_keeps_the_tonumeric_numericstep_fusion_shape() {
    let m = lower("function f(n){ let s=0; for (let i=0;i<n;i++){ s=s+i; } return s; } print(f(3));");
    let mut fused = 0;
    let mut tonumeric = 0;
    for f in &m.functions {
        for b in &f.blocks {
            for i in &b.instrs {
                if matches!(i, Instr::ToNumeric { .. }) {
                    tonumeric += 1;
                }
            }
            for w in b.instrs.windows(2) {
                if let (Instr::ToNumeric { dst, .. }, Instr::NumericStep { src, .. }) = (&w[0], &w[1]) {
                    if dst == src {
                        fused += 1;
                    }
                }
            }
        }
    }
    assert_eq!(tonumeric, 1, "the for-update must emit exactly one ToNumeric");
    assert_eq!(fused, 1, "ToNumeric must be immediately followed by its NumericStep");
    assert_eq!(numeric_steps(&m), 1);
}

/// Same shape in a `while` body, and in `<main>` (where the completion
/// register adds one more `Mov` after the write-back).
#[test]
fn while_and_main_updates_keep_the_fusion_shape() {
    let m = lower("function f(n){ let i=0; while (i<n) { i++; } return i; } print(f(3));");
    assert_eq!(tonumerics(&m), 1);
    let main = lower("let i=0; while (i<3) { i++; } print(i);");
    assert_eq!(tonumerics(&main), 1);
    assert_eq!(numeric_steps(&main), 1);
}

/// `i++` used as a VALUE (and `arr[k++]`) must keep the coercion of the
/// postfix value, i.e. the step cannot be rewritten in place.
#[test]
fn postfix_value_updates_keep_their_shape() {
    let m = lower("function f(a){ let k=0; let r = a[k++]; return r; } print(f([7]));");
    assert_eq!(tonumerics(&m), 1);
    assert_eq!(numeric_steps(&m), 1);
}

/// An else-less `if` must not pay a `Not` either: the `Jcc` jumps into the arm
/// and the false edge is a one-instruction exit stub.
#[test]
fn else_less_if_emits_no_not() {
    let with_if = lower("function f(x){ let s=0; if (x > 0) { s = 1; } return s; } print(f(1));");
    let no_if = lower("function f(x){ let s=0; return s; } print(f(1));");
    assert_eq!(
        nots(&with_if),
        nots(&no_if),
        "an else-less `if` must not cost a `Not` (with_if {} vs no_if {})",
        nots(&with_if),
        nots(&no_if)
    );
}

/// The else-less `if` (and the `else if` chain built on it) still takes node's
/// branch, evaluates its condition exactly once, and leaves the completion
/// value alone when it does not run.
#[test]
fn else_less_if_matches_node() {
    expect("let s=0; if (1) { s=1; } s", "1");
    expect("let s=0; if (0) { s=1; } s", "0");
    expect("let s=0; if ('x') { s=1; } s", "1");
    expect("let s=0; if (NaN) { s=1; } s", "0");
    expect(
        "let n=0; const o={get v(){n++; return 1;}}; let s=0; if (o.v) { s=1; } s+':'+n",
        "\"1:1\"",
    );
    // An `if` completes with `undefined` when it runs no branch.
    expect("1; if (0) { 2; }", "undefined");
    expect("if (1) { 3; }", "3");
    expect("let i=0; while (i<10) { i++; if (i===3) break; } i", "3");
    expect("let s=0; for (let i=0;i<5;i++){ if (i===2) continue; s=s+i; } s", "8");
    expect("let h=''; try { if (1) { throw 7; } h='no'; } catch (e) { h=String(e); } h", "\"7\"");
    expect("let r=''; if (1) { let x = 5; r = String(x); } r", "\"5\"");
    expect(
        "let s=''; const t=2; if (t===1) s='a'; else if (t===2) s='b'; else s='c'; s",
        "\"b\"",
    );
}

// ---------------------------------------------------------------------------
// 3. `o["abc"]` — a string-literal computed key is already a key
// ---------------------------------------------------------------------------

/// `ToPropKey` is the identity on a string, so a string-literal computed key
/// must not pay it.
#[test]
fn string_literal_computed_key_skips_tonumerickey() {
    let with_key = lower("function f(o){ let s=0; s = s + o['abc']; return s; } print(f({abc:1}));");
    let no_key = lower("function f(o){ return 0; } print(f({abc:1}));");
    assert_eq!(
        count(&with_key, |i| matches!(i, Instr::ToPropKey { .. })),
        0,
        "a string-literal key needs no ToPropKey"
    );
    assert_eq!(count(&no_key, |i| matches!(i, Instr::ToPropKey { .. })), 0);
}

/// …while a key that is NOT a literal must keep its `ToPropertyKey` coercion
/// (`valueOf`/`toString` runs, a Symbol stays a symbol).
#[test]
fn non_literal_computed_key_keeps_tonumerickey() {
    let m = lower("function f(o,k){ return o[k]; } print(f({abc:1}, 'abc'));");
    assert_eq!(count(&m, |i| matches!(i, Instr::ToPropKey { .. })), 1);
    let obj = lower("function f(o,k){ return o[k]; } print(f({abc:1}, {toString(){return 'abc';}}));");
    assert_eq!(count(&obj, |i| matches!(i, Instr::ToPropKey { .. })), 1);
}

/// Every `o["…"]` form must still behave exactly like node: reads, writes,
/// compound assignment, `delete`, `in`, accessors, proxies (the trap must
/// receive the same STRING key), inheritance, optional chaining, numeric
/// string keys on arrays (which the element path canonicalizes), template
/// literal keys and object keys that coerce through `toString`.
#[test]
fn string_literal_key_semantics_match_node() {
    expect("const o={abc:7}; String(o['abc'])", "\"7\"");
    expect("const o={abc:7}; String(o[`abc`])", "\"7\"");
    expect("const a=[7,8]; a['0']+':'+a.length", "\"7:2\"");
    expect("const a=[7,8]; String(a['length'])", "\"2\"");
    expect("const a=[1,2,3]; a['length']=1; a.length+':'+a.join(',')", "\"1:1\"");
    expect("const o={'#x':5}; String(o['#x'])", "\"5\"");
    expect("const o={}; o['k']=3; String(o.k)", "\"3\"");
    expect("const o={n:1}; o['n']++; o['n']+=4; o.n", "6");
    expect(
        "const o={k:1}; const d=delete o['k']; String(d)+':'+String(o.k)",
        "\"true:undefined\"",
    );
    expect("const o={k:1}; 'k' in o", "true");
    expect(
        "let n=0; const o={ get ['v'](){ n++; return 9; }, set ['v'](x){ n=n+x; } }; o['v']=2; o['v']+':'+n",
        "\"9:3\"",
    );
    expect(
        "const log=[]; const p=new Proxy({abc:1},{get(t,k){ log.push(typeof k+':'+String(k)); return t[k]; }}); const v=p['abc']; v+'|'+log.join(',')",
        "\"1|string:abc\"",
    );
    expect(
        "const log=[]; const p=new Proxy({},{get(t,k){ log.push(typeof k); return 1; }}); p[Symbol.iterator]; log.join(',')",
        "\"symbol\"",
    );
    expect("const o={x:4}; const k={toString(){return 'x';}}; o[k]", "4");
    expect("const b={p:3}; const o=Object.create(b); o['p']", "3");
    expect("const o=null; String(o?.['x'])", "\"undefined\"");
    expect("const o={a:{b:2}}; o['a']['b']", "2");
    expect("const o={'12':'t'}; String(o['12'])", "\"t\"");
    expect("const o={['a']:1, a:2}; o.a", "2");
    expect("const o={}; String(o['nope'])", "\"undefined\"");
}

// ---------------------------------------------------------------------------
// 4. dead `Mov`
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

/// A captured per-iteration counter (CreatePerIterationEnvironment) is still a
/// Number on every read and still steps correctly.
#[test]
fn captured_counter_still_steps() {
    expect(
        "function f(){ let fns=[]; for (let i=0;i<3;i++){ fns.push(()=>i); } return fns[0]()+':'+fns[2](); } f()",
        "\"0:2\"",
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
// 6. `&&` / `||` short-circuit layout (node v22 answers)
// ---------------------------------------------------------------------------

/// The flipped short-circuit layout must return exactly the operand that
/// ECMAScript says, must not evaluate the right side when it short-circuits,
/// and must keep the left-to-right evaluation order of a chain.
#[test]
fn logical_operators_match_node() {
    // The value-selector, in the exact shape that the first flipped layout got
    // wrong: the operator's result is RETURNED from a function, so nothing but
    // the truthiness of the left operand decides which operand is the value.
    expect("function pick(a,b){ return a && b; } String(pick(0,1))", "\"0\"");
    expect("function pick(a,b){ return a && b; } String(pick(1,2))", "\"2\"");
    expect("function pick(a,b){ return a && b; } String(pick(0,'R'))", "\"0\"");
    expect("function pick(a,b){ return a && b; } String(pick('',3))", "\"\"");
    expect("function pick(a,b){ return a && b; } String(pick(NaN,3))", "\"NaN\"");
    expect("function picko(a,b){ return a || b; } String(picko(0,1))", "\"1\"");
    expect("function picko(a,b){ return a || b; } String(picko(1,2))", "\"1\"");
    expect("function picko(a,b){ return a || b; } String(picko(0,'R'))", "\"R\"");
    expect("function picko(a,b){ return a || b; } String(picko('',3))", "\"3\"");
    expect("var z=0; (function(){ return z && 'R'; })()", "0");
    expect("var z=0; (function(){ return z || 'R'; })()", "\"R\"");
    expect("var z=1; (function(){ return z && 'R'; })()", "\"R\"");
    expect("var z=1; (function(){ return z || 'R'; })()", "1");
    // …and the short-circuited operand must not run at all.
    expect(
        "function pick(a,b){ let called=false; const f=()=>{called=true; return b;}; const r = a && f(); return String(r)+':'+called; } pick(0,1)",
        "\"0:false\"",
    );
    expect(
        "function picko(a,b){ let called=false; const f=()=>{called=true; return b;}; const r = a || f(); return String(r)+':'+called; } picko(1,2)",
        "\"1:false\"",
    );
    expect(
        "function pick(a,b){ let called=false; const f=()=>{called=true; return b;}; const r = a && f(); return String(r)+':'+called; } pick(1,2)",
        "\"2:true\"",
    );
    expect(
        "function picko(a,b){ let called=false; const f=()=>{called=true; return b;}; const r = a || f(); return String(r)+':'+called; } picko(0,2)",
        "\"2:true\"",
    );
    expect("0 && 5", "0");
    expect("1 && 5", "5");
    expect("'' || 'x'", "\"x\"");
    expect("'a' || 'x'", "\"a\"");
    expect("NaN || 3", "3");
    expect("1 && 2 && 3", "3");
    expect("1 && 0 && 3", "0");
    expect("0 || 0 || 4", "4");
    expect("(0 && 1) || 'z'", "\"z\"");
    expect("String(0n && 1)", "\"0\"");
    expect("String(0n || 'x')", "\"x\"");
    expect("String('' && 1)", "\"\"");
    expect("String([] && 1)", "\"1\"");
    expect("String({} && 'y')", "\"y\"");
    expect("String(null ?? 7)", "\"7\"");
    expect("String(0 ?? 7)", "\"0\"");
    // The right side must NOT run when the operator short-circuits.
    expect(
        "let called=false; const f=()=>{called=true; return 1;}; const r = 0 && f(); String(r)+':'+called",
        "\"0:false\"",
    );
    expect(
        "let called=false; const f=()=>{called=true; return 1;}; const r = 1 || f(); String(r)+':'+called",
        "\"1:false\"",
    );
    // …and it MUST run (raising) when it does not.
    expect(
        "let hit=''; try { String(0 && (null).x); hit='no-throw'; } catch (e) { hit='THREW'; } hit",
        "\"no-throw\"",
    );
    expect(
        "let hit=''; try { String(1 && (null).x); hit='no-throw'; } catch (e) { hit='THREW'; } hit",
        "\"THREW\"",
    );
    // Left-to-right evaluation of a chain, once per operand.
    expect(
        "let log=[]; const t=(n)=>()=>{log.push(n); return n;}; t(1)() && t(2)(); log.join(',')",
        "\"1,2\"",
    );
    expect(
        "let log=[]; const t=(n)=>()=>{log.push(n); return n;}; t(0)() || t(0)() || t(3)(); log.join(',')",
        "\"0,0,3\"",
    );
    // A short-circuit condition inside a loop head (both changes at once).
    expect("let i=0, s=0; while (i<5 && i!==3) { s=s+i; i++; } s+':'+i", "\"3:3\"");
    expect("let o={a:{b:7}}; String(o.a && o.a.b)", "\"7\"");
}

/// **Differential**: the flipped `&&`/`||` layout must compute exactly the
/// value the original layout computes, for every short-circuit shape — this is
/// the test that pins the wrong-answer regression that shipped once (the last
/// value arm fell into the join, so the other arm's jump overwrote the result:
/// `return a && b` yielded `b`, `return a || b` yielded `a`).
#[test]
fn flipped_logical_layout_computes_the_same_value() {
    let cases: &[(&str, &str)] = &[
        // The exact repros: the operator's value RETURNED from a function.
        ("function pick(a,b){ return a && b; } String(pick(0,1))", "\"0\""),
        ("function pick(a,b){ return a && b; } String(pick(1,2))", "\"2\""),
        ("function pick(a,b){ return a && b; } String(pick(0,'R'))", "\"0\""),
        ("function pick(a,b){ return a && b; } String(pick('',3))", "\"\""),
        ("function picko(a,b){ return a || b; } String(picko(0,1))", "\"1\""),
        ("function picko(a,b){ return a || b; } String(picko(1,2))", "\"1\""),
        ("function picko(a,b){ return a || b; } String(picko(0,'R'))", "\"R\""),
        ("var z=0; (function(){ return z && 'R'; })()", "0"),
        ("var z=0; (function(){ return z || 'R'; })()", "\"R\""),
        // Nesting, chains and mixed operators.
        ("function f(a,b,c){ return a && b && c; } String(f(1,0,3))", "\"0\""),
        ("function f(a,b,c){ return a || b || c; } String(f(0,0,3))", "\"3\""),
        ("function f(a,b,c){ return (a && b) || c; } String(f(1,0,7))", "\"7\""),
        ("function f(a,b){ return (a || b) && 'y'; } String(f(0,1))", "\"y\""),
        ("function f(a,b){ let t = a && b; return t; } String(f(0,'q'))", "\"0\""),
        // Operand-selection details: NaN, BigInt, objects, -0, empty string.
        ("function f(a,b){ return a && b; } String(f(NaN,1))", "\"NaN\""),
        ("function f(a,b){ return a || b; } String(f(NaN,1))", "\"1\""),
        ("function f(a,b){ return a && b; } String(f(0n,1))", "\"0\""),
        ("function f(a,b){ return a || b; } String(f(0n,1))", "\"1\""),
        ("function f(a,b){ return a && b; } String(typeof f({},1))", "\"number\""),
        ("function f(a,b){ return a && b; } String(f([],7))", "\"7\""),
        // The operand's exact value survives (signed zero included).
        ("function f(a,b){ return a && b; } String(1/f(0,1))", "\"Infinity\""),
        ("function f(a,b){ return a && b; } String(1/f(-0,1))", "\"-Infinity\""),
        ("function f(a,b){ return a && b; } String(1/f(1,0))", "\"Infinity\""),
        // Not evaluated when it short-circuits (the fallthrough bug would run it).
        (
            "function f(a,b){ let called=false; const g=()=>{called=true; return b;}; const r = a && g(); return String(r)+':'+called; } f(0,1)",
            "\"0:false\"",
        ),
        (
            "function f(a,b){ let called=false; const g=()=>{called=true; return b;}; const r = a || g(); return String(r)+':'+called; } f(1,2)",
            "\"1:false\"",
        ),
        // Inside loops, conditions and calls.
        ("let s=0; for (let i=0;i<4;i++){ s = s + (i && 1); } s", "3"),
        ("let s=0; for (let i=0;i<4;i++){ if (i && i>1) s = s + i; } s", "5"),
        ("function f(a){ return a && a.v; } String(f({v:3}))", "\"3\""),
        ("function f(a){ return a && a.v; } String(f(null))", "\"null\""),
    ];
    for (src, want) in cases {
        let flip = lower_with_logical(src, true);
        let orig = lower_with_logical(src, false);
        let a = render_result(&flip);
        let b = render_result(&orig);
        assert_eq!(a, b, "flipped layout disagrees with the original for `{src}`");
        assert_eq!(a, *want, "wrong value for `{src}`");
    }
}

/// Lower `src` with the `&&`/`||` layout forced on or off (thread-local
/// override; always restored so a failure cannot leak into another test).
fn lower_with_logical(src: &str, flip: bool) -> BytecodeModule {
    jx_ir::lower::semantic_to_bytecode::set_logical_jcc_flip(Some(flip));
    let m = BytecodeLowerer::lower_program(&parse(src))
        .unwrap_or_else(|e| panic!("lowering rejected {src:?}: {e}"))
        .module;
    jx_ir::lower::semantic_to_bytecode::set_logical_jcc_flip(None);
    m
}

fn render_result(m: &BytecodeModule) -> String {
    let mut vm = jx_ir::vm::interpreter::Interpreter::new();
    match vm.run(m) {
        Ok(v) => rendered(&v),
        Err(e) => format!("err:{e}"),
    }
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
