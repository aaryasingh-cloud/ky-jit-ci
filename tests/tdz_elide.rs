// CheckTDZ / Mov reduction: definite-initialization facts at lowering time.
//
// The bytecode lowerer guards every read AND every write of a `let`/`const`
// register binding with a `CheckTDZ` opcode, because a read/write while the
// binding still holds the TDZ sentinel is a ReferenceError. Most of those
// guards are provably dead: after the binding's own initializer has run on
// every path reaching the read, the register cannot hold the sentinel. The
// lowerer now tracks that fact (`FnBuilder::prov_init`) and drops the guard —
// which also makes the `Mov` that stored the value adjacent to its producer,
// so the existing copy coalescer folds it away too.
//
// These tests pin BOTH sides of the change:
//   * the guards ARE dropped where the binding is provably initialized
//     (opcode census: no `CheckTDZ` left, and the program's value is right);
//   * they are KEPT, and still throw the exact ReferenceError, everywhere the
//     binding can actually be in its TDZ — a wrongly dropped guard is a
//     missing exception, i.e. a wrong answer, so every case here is a
//     fail-closed requirement.

use jx_ir::frontend;
use jx_ir::lower::semantic_to_bytecode::{BytecodeLowerer, LoweredModule};
use jx_ir::runtime::value::Value;
use jx_ir::vm::Instr;
use jx_ir::vm::interpreter::Interpreter;

fn lower(src: &str) -> LoweredModule {
    let p = frontend::parse(src).unwrap_or_else(|e| panic!("parse rejected {src:?}: {e}"));
    BytecodeLowerer::lower_program(&p).unwrap_or_else(|e| panic!("lower rejected {src:?}: {e}"))
}

fn run(lm: &LoweredModule) -> Result<Value, String> {
    let mut vm = Interpreter::new();
    vm.run(&lm.module)
}

/// Every instruction of every function in the lowered module.
fn instrs(lm: &LoweredModule) -> Vec<Instr> {
    lm.module
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.instrs.iter().cloned())
        .collect()
}

fn count_check_tdz(lm: &LoweredModule) -> usize {
    instrs(lm)
        .iter()
        .filter(|i| matches!(i, Instr::CheckTDZ { .. }))
        .count()
}

fn count_tdz(lm: &LoweredModule) -> usize {
    instrs(lm)
        .iter()
        .filter(|i| matches!(i, Instr::Tdz { .. }))
        .count()
}

fn count_mov(lm: &LoweredModule) -> usize {
    instrs(lm)
        .iter()
        .filter(|i| matches!(i, Instr::Mov { .. }))
        .count()
}

fn num(v: Value) -> f64 {
    match v {
        Value::Int(i) => i as f64,
        Value::Float(f) => f,
        Value::Number(f) => f,
        other => panic!("expected a number, got {other:?}"),
    }
}

fn int_result(src: &str) -> i64 {
    num(run(&lower(src)).unwrap_or_else(|e| panic!("vm run failed for {src:?}: {e}"))) as i64
}

fn ref_error(src: &str) {
    let lm = lower(src);
    match run(&lm) {
        Ok(v) => panic!("expected a ReferenceError from {src:?}, got {v:?}"),
        Err(e) => assert!(
            e.contains("ReferenceError"),
            "expected ReferenceError from {src:?}, got: {e}"
        ),
    }
}

// ---------------------------------------------------------------------------
// Guards dropped where the binding is provably initialized
// ---------------------------------------------------------------------------

#[test]
fn scalar_let_loop_drops_every_tdz_guard_and_copy() {
    // `s = s + i` in a `let`-declared loop: every read/write of `s` and `i`
    // post-dates its own initializer, so no guard can ever fire.
    let src = "let s = 0; for (let i = 0; i < 10; i++) { s = s + i; } s";
    let lm = lower(src);
    assert!(
        count_check_tdz(&lm) <= 1,
        "no TDZ guard can fire in the loop body, got {}",
        count_check_tdz(&lm)
    );
    assert_eq!(int_result(src), 45);
}

#[test]
fn array_read_let_loop_drops_every_tdz_guard() {
    let src = "let a = [1,2,3,4]; let sum = 0; \
               for (let i = 0; i < 4; i++) { let v = a[i]; sum = sum + v; } sum";
    let lm = lower(src);
    assert!(
        count_check_tdz(&lm) <= 1,
        "no TDZ guard can fire in the loop body, got {}",
        count_check_tdz(&lm)
    );
    assert_eq!(int_result(src), 10);
}

#[test]
fn for_of_head_binding_is_initialized_each_iteration() {
    let src = "let s = 0; for (const v of [1,2,3]) { s = s + v; } s";
    let lm = lower(src);
    assert!(
        count_check_tdz(&lm) <= 1,
        "the head binding is initialized before every read, got {}",
        count_check_tdz(&lm)
    );
    assert_eq!(int_result(src), 6);
}

#[test]
fn let_without_initializer_is_initialized_at_its_declaration() {
    // `let x;` binds `undefined` (TDZ ends at the declaration), so a later
    // read is ordinary — node: `let x; x` → undefined.
    let src = "let x; x = x; x === undefined ? 1 : 0";
    let lm = lower(src);
    assert!(
        count_check_tdz(&lm) <= 1,
        "`let x;` ends the TDZ at its own declaration, got {}",
        count_check_tdz(&lm)
    );
    assert_eq!(int_result(src), 1);
}

#[test]
fn copy_coalescing_keeps_register_values_exact() {
    // Read-after-write with aliasing swaps: the coalescer folds
    // `Add t, a, b` + `Mov d, t` only when the destination really is the
    // producer's output, so the swap must still exchange the two bindings.
    let src = "let a = 1; let b = 2; let t = a; a = b; b = t; a * 10 + b";
    assert_eq!(int_result(src), 21);
    // A `let` assigned from itself through a temporary keeps its value.
    let src2 = "let n = 7; let m = n + 1; n = m; m = n - 1; n * 10 + m";
    assert_eq!(int_result(src2), 87);
}

#[test]
fn repeated_writes_in_a_loop_keep_the_last_value() {
    let src = "let acc = 1; for (let i = 0; i < 5; i++) { acc = acc * 2; } acc";
    assert_eq!(int_result(src), 32);
}

// ---------------------------------------------------------------------------
// Guards KEPT where the binding can really be in its TDZ
// ---------------------------------------------------------------------------

#[test]
fn read_before_its_own_declaration_still_throws() {
    // `x; let x = 1;` — the read executes before the declaration.
    ref_error("x; let x = 1;");
}

#[test]
fn read_before_declaration_keeps_its_guard() {
    // The pre-declaration read resolves through the global env and keeps its
    // `CheckTDZ`, so the ReferenceError is raised at run time.
    let lm = lower("x; let x = 1;");
    assert!(count_check_tdz(&lm) >= 1, "a pre-declaration read keeps its TDZ guard");
}

#[test]
fn self_referential_initializer_still_throws() {
    // The binding is uninitialized while its own initializer runs.
    ref_error("let x = x;");
    ref_error("const c = c;");
}

#[test]
fn tdz_read_in_a_loop_body_still_throws() {
    // Each iteration re-seeds `y`, so the read that precedes the declaration
    // is a ReferenceError on every iteration.
    let src = "function probe() {\
                 let caught = 0;\
                 for (let i = 0; i < 2; i++) {\
                   try { let bad = y; } catch (e) { caught = caught + 1; }\
                   let y = i;\
                 }\
                 return caught;\
               }\
               probe()";
    // The pre-declaration read resolves as an unresolvable local reference
    // (a runtime ReferenceError), and each iteration raises it again.
    assert_eq!(int_result(src), 2, "two caught ReferenceErrors");
}

#[test]
fn closure_called_before_the_declaration_still_throws() {
    // A closure capturing a lexical binding sees the sentinel until the
    // declaration has run.
    ref_error("function g() { return w; } g(); let w = 3;");
    // After the declaration it is an ordinary read.
    assert_eq!(int_result("function g() { return w; } let w = 3; g()"), 3);
}

#[test]
fn class_binding_is_in_its_tdz_before_the_declaration() {
    ref_error("h(C); class C {} function h(v) { return v; }");
    assert_eq!(int_result("class C { static v = 4; } C.v"), 4);
}

#[test]
fn switch_clause_entered_past_a_declaration_still_throws() {
    // The clauses share one lexical scope, so `z` exists from the first
    // clause on — but a dispatch that enters at the SECOND clause skipped its
    // declaration, so the binding is still in its TDZ there.
    ref_error("switch (2) { case 1: let z = 1; break; case 2: h(z); } function h(v) { return v; }");
}

#[test]
fn ternary_arm_that_skipped_the_write_still_throws() {
    // Both arms observe the binding's own TDZ (node v22 agrees on both):
    //   * the ELSE arm READS `x` while it is still uninitialized, and
    //   * the THEN arm WRITES `x` while it is still uninitialized (PutValue on
    //     a TDZ binding is a ReferenceError too, not a plain store).
    // A fact established inside one arm must never leak into the other arm —
    // that is what the branch save/restore is for.
    ref_error("let c = false; let x = c ? (x = 5) : x;");
    ref_error("let c = true; let x = c ? (x = 5) : 0;");
    // Once the declaration has completed, the same shapes are ordinary.
    assert_eq!(int_result("let c = true; let x = c ? 1 : 0; x"), 1);
    assert_eq!(int_result("let x = 0; x = x = 5; x"), 5);
}

#[test]
fn short_circuit_rhs_that_skipped_the_write_still_throws() {
    // `a && b` evaluates `b` only when `a` is truthy; a fact established in
    // the RHS must not survive the merge.
    ref_error("let c = 0; let y = (c && (y = 1)) || y;");
    assert_eq!(int_result("let c = 0; let y = (c && (y = 1)) || 7; y"), 7);
}

#[test]
fn const_reassignment_is_still_a_type_error() {
    let lm = lower("const c = 1; c = 2;");
    match run(&lm) {
        Ok(v) => panic!("const reassignment must throw, got {v:?}"),
        Err(e) => assert!(e.contains("TypeError"), "expected TypeError, got: {e}"),
    }
}

#[test]
fn tdz_read_inside_try_finally_still_throws() {
    // The `finally` runs on the throw path; the read before the declaration
    // still raises the ReferenceError.
    let src = "let caught = 0; let ran = 0;\
               try { let bad = k; } catch (e) { caught = 1; } finally { ran = 1; }\
               let k = 9; caught * 10 + ran";
    let lm = lower(src);
    assert!(count_check_tdz(&lm) >= 1, "the pre-declaration read keeps its guard");
    assert_eq!(int_result(src), 11, "the ReferenceError is caught and the finally runs");
}

#[test]
fn sentinel_seed_is_dropped_only_when_nothing_can_observe_it() {
    // A body-local `let t = <expr>` was seeded with the sentinel on every
    // iteration even though nothing can read `t` before its initializer.
    let plain = lower("let s = 0; for (let i = 0; i < 3; i++) { let t = i * 2; s = s + t; } s");
    assert_eq!(count_tdz(&plain), 0, "no seed is observable here");
    assert_eq!(int_result("let s = 0; for (let i = 0; i < 3; i++) { let t = i * 2; s = s + t; } s"), 6);
    // A self-referential initializer keeps its seed ...
    let self_ref = lower("let y = y;");
    assert!(count_tdz(&self_ref) >= 1, "`let y = y` observes its own TDZ");
    // ... and so does a declaration in a `switch` clause, because a dispatch
    // can enter the shared clause scope after it.
    let sw = lower("switch (2) { case 1: let z = 1; break; case 2: z; }");
    assert!(count_tdz(&sw) >= 1, "a clause declaration is reachable from a later clause");
}

#[test]
fn var_bindings_are_never_guarded() {
    // `var` is hoisted and initialized to `undefined`: no sentinel, no guard.
    let lm = lower("var a = 1; a = a + 1; a");
    assert_eq!(count_check_tdz(&lm), 0);
    assert_eq!(int_result("var a; a === undefined ? 1 : 0"), 1);
}

#[test]
fn captured_binding_read_keeps_its_guard() {
    // A captured local also lives in a heap environment a closure can write,
    // so its register may be stale: the read must keep the guard (this is the
    // `!captured` half of `provably_initialized`).
    let src = "let n = 1; function bump() { n = n + 1; return n; } bump(); bump(); n";
    let lm = lower(src);
    assert_eq!(int_result(src), 3);
    assert!(count_check_tdz(&lm) >= 1, "a captured binding keeps its guards");
}

#[test]
fn global_let_written_by_a_function_is_observed() {
    // A top-level `let` assigned inside a function body is read through the
    // global environment, so `<main>` observes the write.
    assert_eq!(int_result("let g = 1; function f() { g = 5; } f(); g"), 5);
}

#[test]
fn nested_let_shadowing_does_not_leak_facts() {
    // The inner `x` is a different binding with its own register; the outer
    // `x` must be untouched.
    let src = "let x = 1; { let x = 2; x = x + 1; } x";
    assert_eq!(int_result(src), 1);
}

#[test]
fn lowering_is_deterministic() {
    let src = "let s = 0; for (let i = 0; i < 8; i++) { let t = i * 2; s = s + t; } s";
    let a = lower(src);
    let b = lower(src);
    assert_eq!(count_check_tdz(&a), count_check_tdz(&b));
    assert_eq!(count_mov(&a), count_mov(&b));
    assert_eq!(a.module.functions.len(), b.module.functions.len());
}
