//! T1 — the template-substitution sentinel is read ONCE per activation.
//!
//! The lowering spells every `` `${x}` `` substitution as
//! `GetEnv "«template.ToString»"` + `Call`. The name is a *compiler* sentinel:
//! `vm_get_env` answers it before any environment walk, so it is the same
//! constant on every execution and a guest cannot shadow it. Reading it once in
//! the function prologue removes one read per substitution *per loop
//! iteration*; the `Call` (the ToString/`toPrimitive` conversion) is untouched.
//!
//! Two kinds of evidence here, and neither is a snapshot of what `jx` prints
//! today — every semantic expectation is a **node v22** answer:
//!
//! 1. **Structural** (`sentinel_reads_*`): count the `GetEnv` instructions
//!    that read the sentinel constant. Three substitutions in a loop body read
//!    it three times with the historical lowering and once with the hoist, and
//!    that one read sits in the function's ENTRY block (so it dominates every
//!    use).
//! 2. **Differential** (`*_is_answer_preserving`): lower and RUN the same
//!    program both ways (`JX_LOWER_TMPL_HOIST` / `set_tmpl_hoist`) and require
//!    the identical value — including the cases a hoist could plausibly break:
//!    a guest `toString`, a guest `Symbol.toPrimitive`, a `with` object whose
//!    key is spelled exactly like the sentinel, evaluation order, a throwing
//!    conversion inside `try`, generators, default parameters, arrow
//!    expression bodies, and nested arrows (the shapes where the hoist is
//!    per-builder or absent).
//!
//! `"a"+v` and plain concat are pinned too: they must contain NO sentinel read
//! at all, in either arm.

use jx_ir::frontend::ast::Program;
use jx_ir::lower::semantic_to_bytecode::{set_tmpl_hoist, BytecodeLowerer};
use jx_ir::runtime::value::Value;
use jx_ir::vm::bytecode::BytecodeModule;
use jx_ir::vm::opcodes::{Instr, Reg};
use jx_ir::vm::source::run_source;

const SENTINEL: &str = "«template.ToString»";

fn parse(src: &str) -> Program {
    jx_ir::frontend::parse(src).unwrap_or_else(|e| panic!("parse {src:?}: {e}"))
}

fn lower(src: &str) -> BytecodeModule {
    BytecodeLowerer::lower_program(&parse(src))
        .unwrap_or_else(|e| panic!("lowering rejected {src:?}: {e}"))
        .module
}

/// Every `GetEnv` that reads the sentinel string, as
/// `(function index, block index, offset)`.
///
/// The instruction's `name` operand is a REGISTER holding the name, so the
/// sentinel is identified by tracking which registers a `Str` of the sentinel
/// constant currently defines (`str_reg` emits one `Str` per block and reuses
/// that register for every read in the block).
fn sentinel_reads(m: &BytecodeModule) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for (fi, fun) in m.functions.iter().enumerate() {
        // Registers that currently hold the sentinel name.
        let mut names: Vec<Reg> = Vec::new();
        for (bi, block) in fun.blocks.iter().enumerate() {
            for (off, instr) in block.instrs.iter().enumerate() {
                // Any definition invalidates what the register held.
                for d in instr.defs() {
                    names.retain(|r| *r != d);
                }
                if let Instr::Str { dst, k } = instr {
                    let is_sentinel = matches!(
                        fun.constants.get(*k as usize),
                        Some(jx_ir::vm::bytecode::Constant::Str(s)) if s == SENTINEL
                    );
                    if is_sentinel {
                        names.push(*dst);
                    }
                }
                if let Instr::GetEnv { name, .. } = instr {
                    if names.contains(name) {
                        out.push((fi, bi, off));
                    }
                }
            }
        }
    }
    out
}

/// Lower and run `src` in one arm; restore the process default afterwards so a
/// failing assertion cannot leak the setting into another test.
fn run_arm(src: &str, hoist: bool) -> Value {
    set_tmpl_hoist(Some(hoist));
    let r = run_source(src);
    set_tmpl_hoist(None);
    r.unwrap_or_else(|e| panic!("run (hoist={hoist}) {src:?}: {e}"))
}

fn lower_arm(src: &str, hoist: bool) -> BytecodeModule {
    set_tmpl_hoist(Some(hoist));
    let m = lower(src);
    set_tmpl_hoist(None);
    m
}

/// The answer must be the same in both arms, and equal to the node v22 answer.
fn answer_preserving(src: &str, expected: Value) {
    let off = run_arm(src, false);
    let on = run_arm(src, true);
    assert_eq!(off, expected, "per-use arm answered wrong for {src:?}");
    assert_eq!(on, expected, "hoisted arm answered wrong for {src:?}");
    assert_eq!(off, on, "the hoist changed the answer for {src:?}");
}

// ---------------------------------------------------------------------------
// 1. Structural: one read per activation, in the entry block
// ---------------------------------------------------------------------------

const LOOP3: &str = r#"
    function f(a, b, c, n) {
        var s = '';
        for (var i = 0; i < n; i++) { s = `${a}${b}${c}`; }
        return s;
    }
    print(f('x', 'y', 'z', 4));
"#;

#[test]
fn three_substitutions_in_a_loop_read_the_sentinel_three_times_without_the_hoist() {
    let m = lower_arm(LOOP3, false);
    assert_eq!(
        sentinel_reads(&m).len(),
        3,
        "the historical lowering reads the sentinel once per substitution \
         (three `Call` parks + three `GetEnv` parks per iteration)"
    );
}

#[test]
fn the_hoist_reads_the_sentinel_once_per_activation_in_the_entry_block() {
    let m = lower_arm(LOOP3, true);
    let reads = sentinel_reads(&m);
    assert_eq!(
        reads.len(),
        1,
        "one prologue read per activation, not one per substitution: {reads:?}"
    );
    let (fi, bi, off) = reads[0];
    assert_eq!(bi, 0, "the hoisted read must be in the ENTRY block so it dominates every use");
    // The read is in the function that owns the loop, before its first loop
    // instruction: the loop's back-edge poll is later in the same stream.
    let fun = &m.functions[fi];
    let mut loop_at: Option<(usize, usize)> = None;
    'scan: for (b, blk) in fun.blocks.iter().enumerate() {
        for (o, instr) in blk.instrs.iter().enumerate() {
            if matches!(instr, Instr::LoopPoll { .. }) {
                loop_at = Some((b, o));
                break 'scan;
            }
        }
    }
    let loop_at = loop_at.expect("the probe has a loop");
    assert!(
        (bi, off) < loop_at,
        "the hoisted read ({bi},{off}) must precede the loop poll {loop_at:?}"
    );
}

#[test]
fn a_substitution_free_template_and_plain_concat_never_read_the_sentinel() {
    for src in [
        // No substitution at all: the parser folds this to one `Str`.
        r#"print(`plain`);"#,
        // Plain concatenation is the `Add` opcode, not a substitution.
        r#"var v = 7; print("a" + v);"#,
        r#"var v = 7; var s = "a"; print(s + v + "b");"#,
    ] {
        for hoist in [false, true] {
            let m = lower_arm(src, hoist);
            assert!(
                sentinel_reads(&m).is_empty(),
                "no substitution, so no sentinel read may be emitted (hoist={hoist}) for {src:?}"
            );
        }
    }
}

#[test]
fn a_body_without_a_substitution_gets_no_hoisted_read() {
    let src = r#"
        function g(a) { var s = ''; for (var i = 0; i < 3; i++) { s = 'k' + a; } return s; }
        print(g(1));
    "#;
    let m = lower_arm(src, true);
    assert!(sentinel_reads(&m).is_empty(), "no substitution → nothing to hoist");
}

// ---------------------------------------------------------------------------
// 2. Differential: the hoist never changes the answer
// ---------------------------------------------------------------------------

#[test]
fn primitive_substitutions_are_answer_preserving() {
    // node v22: `1` `a` `true` `0` `NaN` `Infinity` `1` (bigint) `null` `undefined`
    answer_preserving(
        r#"return `${1}${"a"}${true}${-0}${NaN}${Infinity}${1n}${null}${undefined}`;"#,
        Value::String("1atrue0NaNInfinity1nullundefined".into()),
    );
    // -0 renders "0", and a numeric expression is evaluated first.
    answer_preserving(
        r#"var x = 0; return `${x / -1}${x * 5}${1 / 0}`;"#,
        Value::String("00Infinity".into()),
    );
}

#[test]
fn guest_tostring_is_honoured_in_both_arms() {
    // A guest `toString` must still run — the hoist removes the ENV lookup,
    // never the ToString call.
    answer_preserving(
        r#"
        var calls = 0;
        var o = { toString: function () { calls++; return 'T' + calls; } };
        var s = `${o}-${o}`;
        return s + '|' + calls;
        "#,
        Value::String("T1-T2|2".into()),
    );
    // An inherited `toString`, and an object with no own `toString`.
    answer_preserving(
        r#"
        function P() {}
        P.prototype.toString = function () { return 'P!'; };
        return `${new P()}${({})}`;
        "#,
        Value::String("P![object Object]".into()),
    );
}

#[test]
fn guest_symbol_toprimitive_is_honoured_in_both_arms() {
    answer_preserving(
        r#"
        var hints = [];
        var o = { [Symbol.toPrimitive]: function (h) { hints.push(h); return 17; } };
        var s = `x${o}y${o}`;
        return s + '|' + hints.join(',');
        "#,
        Value::String("x17y17|string,string".into()),
    );
    // `Symbol.toPrimitive` returning an object is a TypeError, exactly as
    // node reports it (the conversion still happens per substitution).
    answer_preserving(
        r#"
        var n = 0;
        var o = { [Symbol.toPrimitive]: function () { n++; return {}; } };
        var threw = false;
        try { `${o}`; } catch (e) { threw = e instanceof TypeError; }
        return threw && n === 1;
        "#,
        Value::Bool(true),
    );
}

#[test]
fn a_guest_cannot_shadow_the_sentinel_through_a_with_object() {
    // The name is compiler-private, but a `with` object can carry ANY property
    // key. `vm_get_env` answers the sentinel BEFORE the with-aware walk, so the
    // planted function must never run — in either arm.
    answer_preserving(
        r#"
        var hits = 0;
        var w = {};
        w["\u00ABtemplate.ToString\u00BB"] = function () { hits++; return 'HACK'; };
        var s;
        with (w) { s = `${7}`; }
        return s + '|' + hits;
        "#,
        Value::String("7|0".into()),
    );
    // Same shape, but the substitution sits in a nested arrow inside the
    // `with`: the arrow's own builder hoists its own read.
    answer_preserving(
        r#"
        var hits = 0;
        var w = {};
        w["\u00ABtemplate.ToString\u00BB"] = function () { hits++; return 'HACK'; };
        var out = '';
        with (w) { out = (function () { return `${8}`; })(); }
        return out + '|' + hits;
        "#,
        Value::String("8|0".into()),
    );
}

#[test]
fn substitution_order_and_side_effects_are_unchanged() {
    // Left-to-right, once each, interleaved with the surrounding expression.
    answer_preserving(
        r#"
        var log = [];
        function f(n) { log.push(n); return n; }
        var s = `${f(1)}-${f(2)}-${f(3)}`;
        return s + '|' + log.join(',');
        "#,
        Value::String("1-2-3|1,2,3".into()),
    );
    // A throwing conversion propagates out of the template (and out of a try).
    answer_preserving(
        r#"
        var o = { toString: function () { throw new RangeError('boom'); } };
        var msg = '';
        try { `a${o}b`; } catch (e) { msg = e.name + ':' + e.message; }
        return msg;
        "#,
        Value::String("RangeError:boom".into()),
    );
}

#[test]
fn nested_and_generator_bodies_are_answer_preserving() {
    // Arrow expression body (lowered outside `lower_fn_body`: the per-use read
    // stays, and the answer is the same).
    answer_preserving(
        r#"
        var f = function (x) { return `${x}`; };
        var g = (x) => `${x}!`;
        return f(3) + '|' + g(4);
        "#,
        Value::String("3|4!".into()),
    );
    // A substitution only inside a nested function inside a loop: the OUTER
    // body has no substitution of its own, so nothing is hoisted there, and
    // the inner builder hoists (or not) independently.
    let src = r#"
        function outer(n) {
            var acc = '';
            for (var i = 0; i < n; i++) { var f = function () { return `${i}`; }; acc = f(); }
            return acc;
        }
        return outer(3);
    "#;
    answer_preserving(src, Value::String("2".into()));
    // Generator body: the sentinel read must not move the park marker's
    // meaning — the first `next()` still produces the value.
    answer_preserving(
        r#"
        function* g(v) { yield `g${v}`; yield `${v}2`; }
        var it = g(5);
        var a = it.next().value, b = it.next().value;
        return a + '|' + b + '|' + it.next().done;
        "#,
        Value::String("g5|52|true".into()),
    );
    // Default parameter containing a substitution (the parameter prologue).
    answer_preserving(
        r#"
        function f(a = `${9}`, b = `b${a}`) { return a + '/' + b; }
        return f();
        "#,
        Value::String("9/b9".into()),
    );
}

#[test]
fn a_hot_loop_still_computes_the_same_string() {
    // The shape the hoist exists for: many substitutions in a loop, a guest
    // `toString` that counts its calls. Both arms must call it exactly once
    // per substitution per iteration.
    let src = r#"
        var calls = 0;
        var o = { toString: function () { calls++; return 'v'; } };
        var s = '';
        for (var i = 0; i < 5; i++) { s = `${o}${o}${o}`; }
        return s + '|' + calls;
    "#;
    answer_preserving(src, Value::String("vvv|15".into()));
    // And with the hoist on, the `<main>` body holds exactly one sentinel read
    // (its prologue), not one per substitution per iteration. This variant
    // prints instead of returning so the same source lowers standalone.
    let printable = src.replace("return s + '|' + calls;", "print(s + '|' + calls);");
    let m = lower_arm(&printable, true);
    assert_eq!(sentinel_reads(&m).len(), 1, "one read for the whole `<main>` body");
    let m = lower_arm(&printable, false);
    assert_eq!(sentinel_reads(&m).len(), 3, "three per-use reads without the hoist");
}
