//! Global-mirror elision (`FnBuilder::mirror_global`) — lowering-time tests.
//!
//! Every top-level `var`/`let`/`const` write used to publish its value into
//! the global env object (`SetPropConst`), so that a nested function reading
//! the global through the env chain sees it. For a binding that provably
//! nothing outside `<main>`'s own registers can reach, that store is dead: it
//! is one VM dispatch per write (the whole cost of a top-level scalar loop —
//! `SetPropConst` was 28.6% of dispatched opcodes in a 5M-iteration
//! `var s=0; for(var i=0;i<n;i++){s+=i;}`), and it changes no observable
//! value.
//!
//! `BytecodeLowerer` now drops the store for a binding that (a) no nested-code
//! position mentions — no function/arrow/method/getter/setter/static-block
//! body, no callback, no class field initializer or computed key — and (b) is
//! not reachable by a dynamic observer (`eval`, `Function`, `with`,
//! `globalThis`, a bare `this`, module import/export). Everything else keeps
//! the store (fail-closed).
//!
//! Two things are pinned here:
//!
//! 1. **The store is gone exactly when it is provably dead.** `mirror_stores`
//!    counts `SetPropConst` in `<main>` for the SAME source lowered both ways
//!    (`set_global_mirror(Some(true/false))`): dead cases must drop stores,
//!    observed cases must keep every one of them.
//! 2. **No answer moves.** Every source below is run through the real
//!    bytecode VM in BOTH arms (elision on and off) and must equal the value
//!    **node v22** computes — including the failure mode the elision risks: a
//!    nested function reading a global that `<main>` wrote (`var s = 1;
//!    function show(){ return s; } s = 5; show()` must be 5, never a stale 1).
//!
//! `tests/globalmirror_cli.rs`-style binary coverage is not needed here: the
//! elision is a pure lowering decision, so the in-process interpreter is the
//! exact consumer. The opcode census and the timed A/B live in
//! `/tmp/opencode/writer-globalmirror/`.

use jx_ir::frontend::ast::Program;
use jx_ir::lower::semantic_to_bytecode::{set_global_mirror, BytecodeLowerer};
use jx_ir::runtime::value::Value;
use jx_ir::vm::bytecode::{BytecodeModule, Constant};
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::source::run_source;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Restores the process default (`None`) when the arm scope ends, so a panicking
/// test cannot leak an arm into the next test on the same thread.
struct Arm;

impl Arm {
    fn set(on: bool) -> Arm {
        set_global_mirror(Some(on));
        Arm
    }
}

impl Drop for Arm {
    fn drop(&mut self) {
        set_global_mirror(None);
    }
}

fn parse(src: &str) -> Program {
    jx_ir::frontend::parse(src).unwrap_or_else(|e| panic!("parse {src:?}: {e}"))
}

fn lower_with(src: &str, on: bool) -> BytecodeModule {
    let _arm = Arm::set(on);
    BytecodeLowerer::lower_program(&parse(src))
        .unwrap_or_else(|e| panic!("lowering rejected {src:?}: {e}"))
        .module
}

/// `SetPropConst` count in `<main>` (the last function the lowerer appends).
fn mirror_stores(m: &BytecodeModule) -> usize {
    main_fn(m)
        .blocks
        .iter()
        .flat_map(|b| b.instrs.iter())
        .filter(|i| matches!(i, Instr::SetPropConst { .. }))
        .count()
}

/// `<main>`'s function record (the lowerer always appends it last).
fn main_fn(m: &BytecodeModule) -> &jx_ir::vm::bytecode::BytecodeFunction {
    let main = m
        .functions
        .last()
        .expect("a lowered module always carries <main>");
    assert!(
        main.name.contains("<main>"),
        "the last lowered function must be <main>, got {:?}",
        main.name
    );
    main
}

/// How many times `<main>` publishes global `name` into the global env object
/// (a `SetPropConst` whose key is the interned constant string `name`). This is
/// exactly the store `mirror_global` emits, counted per binding, so a test can
/// pin one global's elision independently of every other binding in the
/// source.
fn stores_of(m: &BytecodeModule, name: &str) -> usize {
    let main = main_fn(m);
    main.blocks
        .iter()
        .flat_map(|b| b.instrs.iter())
        .filter(|i| match i {
            Instr::SetPropConst { key, .. } => matches!(
                main.constants.get(*key as usize),
                Some(Constant::Str(s)) if s.as_str() == name
            ),
            _ => false,
        })
        .count()
}

/// `(elision on, elision off)` mirror-store counts for one source, whole
/// `<main>`.
fn store_counts(src: &str) -> (usize, usize) {
    (mirror_stores(&lower_with(src, true)), mirror_stores(&lower_with(src, false)))
}

/// `(elision on, elision off)` counts for one binding.
fn name_counts(src: &str, name: &str) -> (usize, usize) {
    (
        stores_of(&lower_with(src, true), name),
        stores_of(&lower_with(src, false), name),
    )
}

/// Render a completion value the way node prints it (`print`/`console.log`).
fn rendered(v: &Value) -> String {
    match v {
        Value::Undefined => "undefined".to_string(),
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) | Value::Number(f) => number_str(*f),
        Value::String(s) => s.to_string(),
        Value::Utf16String(u) => String::from_utf16_lossy(&u.to_vec()),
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
        if f.is_sign_negative() { "-0" } else { "0" }.to_string()
    } else if f.fract() == 0.0 && f.abs() < 1e21 {
        format!("{}", f as i64)
    } else {
        format!("{f}")
    }
}

/// Run `src` in one arm of the elision and render the completion value.
fn eval_with(src: &str, on: bool) -> String {
    let _arm = Arm::set(on);
    match run_source(src) {
        Ok(v) => rendered(&v),
        Err(e) => format!("err:{e}"),
    }
}

/// Assert the script computes exactly what node v22 computes, in BOTH arms
/// (the elision must be answer-preserving, not merely fast).
#[track_caller]
fn expect(src: &str, want: &str) {
    let on = eval_with(src, true);
    let off = eval_with(src, false);
    assert_eq!(on, off, "the two mirror arms disagree (node: {want})\nsource: {src}");
    assert_eq!(on, want, "source: {src}");
}

// ---------------------------------------------------------------------------
// 1. The store is gone for a provably unobserved top-level loop
// ---------------------------------------------------------------------------

/// The headline case: a top-level scalar loop whose globals nothing else
/// mentions. Every write used to cost a global-env `SetPropConst`.
#[test]
fn dead_top_level_scalar_loop_emits_no_mirror_store() {
    let src = "var s = 0; for (var i = 0; i < 1000; i++) { s += i; } s;";
    let (on, off) = store_counts(src);
    assert_eq!(on, 0, "a top-level loop over unobserved globals must not mirror");
    assert!(
        off >= 2,
        "the always-mirror arm must still publish both globals, got {off}"
    );
    expect(src, "499500");
}

/// The same loop with `let`/`const` bindings (TDZ-carrying globals).
#[test]
fn dead_top_level_let_loop_emits_no_mirror_store() {
    let (on, off) = store_counts("let s = 0; for (let i = 0; i < 4; i++) { s += i; } s;");
    assert_eq!(on, 0);
    assert!(off >= 2, "let globals publish too in the old arm, got {off}");
    expect("let s = 0; for (let i = 0; i < 4; i++) { s += i; } s;", "6");
    expect("const k = 2; k * 3;", "6");
}

/// An array loop over top-level bindings, and a `var` first assigned inside a
/// loop body (hoisted to the global scope).
#[test]
fn dead_top_level_array_and_nested_var_loops() {
    let arr = "var a = [1, 2, 3]; var n = 0; for (var i = 0; i < a.length; i++) { n += a[i]; } n;";
    for name in ["a", "n", "i"] {
        let (on, off) = name_counts(arr, name);
        assert_eq!(on, 0, "unobserved `{name}` must not be mirrored");
        assert!(off > 0, "the old arm publishes `{name}`, got {off}");
    }
    expect(arr, "6");

    let nested = "var s = 0; for (var i = 0; i < 3; i++) { var t = i * 2; s += t; } s + \",\" + t;";
    for name in ["s", "i", "t"] {
        let (on, off) = name_counts(nested, name);
        assert_eq!(on, 0, "unobserved `{name}` must not be mirrored");
        assert!(off > 0, "the old arm publishes `{name}`, got {off}");
    }
    expect(nested, "6,4");
}

/// A nested function that declares its OWN `s` cannot see the global `s`, so
/// the global stays unobserved (the analysis is free-name based, not
/// name-based).
#[test]
fn shadowing_nested_local_does_not_keep_the_mirror() {
    let src = "var s = 2; function f(a) { var s = 10; return s + a; } f(1) + s;";
    let (on, off) = store_counts(src);
    assert_eq!(on, 0, "a nested local `s` is not the global binding");
    assert!(off >= 1, "got {off}");
    expect(src, "13");
}

// ---------------------------------------------------------------------------
// 2. Every observable binding keeps every mirror store (fail-closed)
// ---------------------------------------------------------------------------

/// Sources whose top-level bindings ARE reachable from nested code. The named
/// binding must keep every mirror store, and the value must be node's.
#[test]
fn observed_globals_keep_every_mirror_store() {
    // (source, observed binding, node v22.24 completion value)
    let cases: &[(&str, &str, &str)] = &[
        // A nested function reads a global `<main>` later overwrites — the
        // exact failure mode a wrong elision would produce.
        ("var s = 1; function show() { return s; } s = 5; show();", "s", "5"),
        // A nested function WRITES the global (`i` here is unobserved, and is
        // allowed to lose its store).
        (
            "var s = 0; function bump() { s = s + 1; } for (var i = 0; i < 5; i++) bump(); s;",
            "s",
            "5",
        ),
        // A closure returned from a function, mutating the global later.
        ("var s = 7; function mk() { return function () { s++; }; } mk()(); s;", "s", "8"),
        // An IIFE in a loop body.
        ("var s = 0; for (var i = 0; i < 4; i++) { (function () { s += i; })(); } s;", "s", "6"),
        // An arrow callback handed to a builtin.
        ("var t = 0; var add = (x) => { t += x; }; [1, 2, 3].forEach(add); t;", "t", "6"),
        // A function-expression callback.
        (
            "var s = 1; var arr = [1, 2]; arr.map(function (x) { return x + s; }).join(\",\");",
            "s",
            "2,3",
        ),
        // A class field initializer is lowered inside the constructor body:
        // the global is read from a nested-code position, not from <main>.
        ("var s = 5; class A { x = s; } new A().x;", "s", "5"),
        // A static field initializer (class-initialization code).
        ("var s = 6; class C { static y = s + 1; } C.y;", "s", "7"),
        // A class getter.
        ("var s = 2; class B { get v() { return s * 3; } } new B().v;", "s", "6"),
        // An object-literal method and getter.
        ("var s = 4; var o = { m() { return s + 1; } }; o.m();", "s", "5"),
        ("var s = 1; const dec = { get s() { return s * 10; } }; dec.s;", "s", "10"),
        // A function that reads a top-level `let` (TDZ global).
        ("let q = 1; function f() { return q; } f();", "q", "1"),
        // A nested read of a `let` while it is still in its TDZ: the mirror
        // and the sentinel seed are both load-bearing (`r` is a plain
        // unobserved global, so only `q` is pinned here).
        (
            "var r; function f() { return q; } try { r = f(); } catch (e) { r = e instanceof ReferenceError; } let q = 2; r;",
            "q",
            "true",
        ),
        // A recursive function accumulating into the global.
        (
            "var s = 0; function rec(n) { if (n <= 0) { return s; } s = s + n; return rec(n - 1); } rec(4);",
            "s",
            "10",
        ),
        // A `let` global mutated by a closure inside a loop.
        (
            "let a = 1; function bumpA() { a = a + 1; } for (let i = 0; i < 4; i++) { bumpA(); } a;",
            "a",
            "5",
        ),
    ];
    for (src, name, want) in cases {
        let (on, off) = name_counts(src, name);
        assert_eq!(
            on, off,
            "an observed global must keep its mirror store (on {on} vs off {off})\nbinding: {name}\nsource: {src}"
        );
        assert!(on > 0, "expected at least one mirror store for {name}\nsource: {src}");
        expect(src, want);
    }
}

/// Dynamic observers: the name a store must be published under cannot be seen
/// by the lowering, so EVERY global keeps its mirror.
#[test]
fn dynamic_observers_disable_the_elision_entirely() {
    let cases: &[(&str, &str)] = &[
        // direct eval assigning a top-level var
        ("var s = 1; function f() { eval(\"s = 7\"); } f(); s;", "7"),
        // the Function constructor
        ("var s = 3; var f = new Function(\"return s * 2\"); f();", "6"),
        // `with`: the store lands on the with-object, the binding survives
        ("var s = 1; var o = { s: 9 }; with (o) { s = 5; } s + \",\" + o.s;", "1,5"),
        // reflection on the global object
        ("var s = 1; globalThis.s;", "1"),
        // a bare `this` is the global env object in a sloppy script
        ("var s = 1; this.s;", "1"),
    ];
    for (src, want) in cases {
        let (on, off) = store_counts(src);
        assert_eq!(
            on, off,
            "a dynamic observer must keep every mirror store (on {on} vs off {off})\nsource: {src}"
        );
        expect(src, want);
    }
}

// ---------------------------------------------------------------------------
// 3. Arm equality across ordinary shapes (both arms, node-verified answers)
// ---------------------------------------------------------------------------

/// Structured control flow, hoisting, TDZ, shadowing, `for-in`, `try`, and
/// callbacks — the answers must be identical in both arms and equal node's.
#[test]
fn both_arms_compute_node_values() {
    // (source, node v22.24 completion value)
    let cases: &[(&str, &str)] = &[
        ("var s = 0; for (var i = 0; i < 1000; i++) { s += i; } s;", "499500"),
        ("s; var s = 1; s;", "1"),
        ("function f() { return typeof z; } var z = 1; f() + \",\" + z;", "number,1"),
        ("var total = 0; for (let i = 0; i < 3; i++) { total += i; } total;", "3"),
        ("var s = 0; var o = { a: 1, b: 2 }; for (var k in o) { s += o[k]; } s;", "3"),
        ("var s = 0; try { s = 1; throw 0; } catch (e) { s = s + 2; } finally { s = s + 3; } s;", "6"),
        ("var s = 1; { let s = 9; } s;", "1"),
        ("var s = 0; switch (3) { case 3: s = 7; break; default: s = 1; } s;", "7"),
        ("var x = 0; (function () { var x = 5; })(); x;", "0"),
        ("var s = 0; function add1(x) { return x + 1; } for (var i = 0; i < 2000; i++) { s = add1(s); } s;", "2000"),
        ("var s = 0; var o = { v: 0 }; for (var i = 0; i < 5; i++) { o.v = i; s = o.v; } s;", "4"),
        ("var s = 2; function f(a) { var s = 10; return s + a; } f(1) + s;", "13"),
        ("var a = [1, 2, 3]; var n = 0; for (var i = 0; i < a.length; i++) { n += a[i]; } n;", "6"),
        ("var s = 0; for (var i = 0; i < 3; i++) { var t = i * 2; s += t; } s + \",\" + t;", "6,4"),
        ("let s = 0; for (let i = 0; i < 4; i++) { s += i; } s;", "6"),
        ("const k = 2; k * 3;", "6"),
        // `delete` of a declared binding is a constant `false` in sloppy mode:
        // it never touches the global env object, so the binding stays
        // unobserved (`stores_of == 0` in the elision arm) and the answer must
        // still be node's `false`.
        ("var s = 1; delete s;", "false"),
    ];
    for (src, want) in cases {
        expect(src, want);
    }
}

/// The elision must not change *when* a global write is observable either: a
/// nested call in the middle of a top-level loop sees every intermediate
/// value.
#[test]
fn nested_call_sees_every_intermediate_global_write() {
    let src = "var s = 0; function peek() { return s; } var seen = \"\"; \
               for (var i = 1; i <= 3; i++) { s = s + i; seen = seen + peek(); } seen + \",\" + s;";
    expect(src, "136,6");
}

/// The realm object is reachable through the harness aliases too (`$262.global`
/// is the global env object, `fnGlobalObject()` returns it), so referencing one
/// must disable the elision exactly like `globalThis`. (`$262.global.s = 9; s`
/// is a pre-existing divergence in `<main>`'s register refresh — it answers 1
/// where node answers 9 — so only arm-vs-arm equality is pinned here; this test
/// exists to keep the elision fail-closed for that route.)
#[test]
fn harness_realm_aliases_disable_the_elision() {
    for src in [
        "var s = 1; $262.global.s = 9; s;",
        "var s = 1; var g = $262.global; g.s = 2; s;",
    ] {
        let (on, off) = store_counts(src);
        assert_eq!(
            on, off,
            "a `$262.global` reference must keep every mirror store (on {on} vs off {off})\nsource: {src}"
        );
        let a = eval_with(src, true);
        let b = eval_with(src, false);
        assert_eq!(a, b, "the two mirror arms disagree\nsource: {src}");
    }
}

/// A top-level loop with one observed and one unobserved global: only the
/// observed binding keeps its store (the gate is per binding, not per program).
#[test]
fn per_binding_gate_is_not_all_or_nothing() {
    let src = "var hot = 0; var cold = 0; function peek() { return hot; } \
               for (var i = 0; i < 4; i++) { hot = hot + i; cold = cold + 1; } peek() + \",\" + cold;";
    let (hot_on, hot_off) = name_counts(src, "hot");
    let (cold_on, cold_off) = name_counts(src, "cold");
    assert_eq!(
        hot_on, hot_off,
        "`hot` is read by `peek`, so every one of its stores must stay (on {hot_on} vs off {hot_off})"
    );
    assert!(hot_on > 0);
    assert_eq!(cold_on, 0, "`cold` is unobserved, so its stores must be gone");
    assert!(cold_off > 0, "the old arm published `cold`, got {cold_off}");
    expect(src, "6,4");
}

/// `delete` of a declared binding lowers to a constant `false` and never
/// touches the global env object, so it is not an observer — but the answer
/// must still be node's.
#[test]
fn delete_of_a_declared_global_is_not_an_observer() {
    let src = "var s = 1; delete s;";
    let (on, off) = name_counts(src, "s");
    assert_eq!(on, 0, "`delete s` is a constant, not a global-object access");
    assert!(off > 0, "got {off}");
    expect(src, "false");
}
