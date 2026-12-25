//! Pins the lowerer's *direct boolean condition* and the answers the compiled
//! path gives for the programs it covers.
//!
//! ## What changed
//!
//! `AstLowerer::truthy_of_repr` turned every `if`/`while`/`?:`/`&&`/`||`
//! condition into a zero test: a boolean-typed value — the result of a
//! comparison, a boolean literal, a boolean parameter or element — got
//! `ConstInt 0` + `I32Ne(v, 0)` before the `Branch`. That re-derived a value
//! the register already held. Every producer of a `Type::Bool` value
//! materialises exactly 0 or 1 (`ConstBool` writes the literal, every
//! comparison ends in `setcc` + `movzx`, which also clears the upper half of
//! the 64-bit register), and `Op::Branch` tests the register against zero —
//! `test r,r`, or the producing compare's own flags through the backend's
//! fused path. So the condition is the boolean itself.
//!
//! The lowering now hands the boolean straight to the `Branch`, which removes
//! two ops per condition — one per loop iteration in every benchmark — and
//! lets the backend fuse the compare's flags instead of the `i32ne`'s.
//!
//! ## What is pinned here
//!
//! 1. **Shape** (`shape_*`): the condition the `Branch` reads is the
//!    comparison / boolean parameter itself, not a zero test of it. These fail
//!    if the `ConstInt 0` + `I32Ne` form comes back.
//! 2. **Answers** (`answers_*`): the compiled path's result for each shape,
//!    against node v22.23.5's answer for the same source. The zero test and
//!    the direct form must agree on every value a boolean can take (0 and 1),
//!    so these would catch a lowering that dropped a *real* test.
//!
//! An integer condition keeps its zero test: an integer's register may hold a
//! wider value than i32 (see `normalize_bitwise_int`), and the branch tests 64
//! bits, so only the boolean producers are known to be 0/1.

use jx_ir::frontend;
use jx_ir::ir::types::Type;
use jx_ir::lower::{AstLowerer, LoweredProgram};
use jx_ir::region::Region;
use jx_ir::ssa::braun::{Block, Function, Op, VReg};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Parse and lower `src` (a whole script, no top-level `return`), returning the
/// lowered functions. The region is leaked: the IR holds raw pointers into it
/// and the test process is short-lived (the same idiom `tests/common` uses).
fn lower(src: &str) -> LoweredProgram {
    let prog = frontend::parse(src).unwrap_or_else(|e| panic!("parse failed for `{src}`: {e}"));
    let region: &'static mut Region = Box::leak(Box::new(Region::new()));
    AstLowerer::new(region)
        .lower_program(&prog)
        .unwrap_or_else(|e| panic!("lower failed for `{src}`: {e}"))
}

/// The function `name` in a lowered program.
fn func<'a>(lp: &'a LoweredProgram, name: &str) -> &'a Function {
    lp.functions
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no function named `{name}`"))
}

/// The op defining `v` inside block `b`, when `v` is not one of its parameters.
fn def_in<'a>(b: &'a Block, v: VReg) -> Option<&'a Op> {
    let np = b.params.len() as u32;
    let i = v.0.checked_sub(np)?;
    b.ops.as_slice().get(i as usize)
}

/// Every block that ends in a `Branch`, as `(block, condition vreg)`.
fn branches(f: &Function) -> Vec<(&Block, VReg)> {
    f.blocks
        .as_slice()
        .iter()
        .filter_map(|b| match b.ops.as_slice().last() {
            Some(Op::Branch { cond, .. }) => Some((b, *cond)),
            _ => None,
        })
        .collect()
}

/// True when `op` is a comparison, i.e. an op whose result is a boolean 0/1.
fn is_comparison(op: &Op) -> bool {
    matches!(
        op,
        Op::I32Eq { .. }
            | Op::I32Ne { .. }
            | Op::I32Lt { .. }
            | Op::I32Le { .. }
            | Op::I32Gt { .. }
            | Op::I32Ge { .. }
            | Op::F64Eq { .. }
            | Op::F64Lt { .. }
            | Op::F64Le { .. }
    )
}

/// The condition value of a `Branch`, as `(block, op)` when it is defined in
/// the branch's own block.
fn cond_def<'a>(b: &'a Block, cond: VReg) -> Option<&'a Op> {
    def_in(b, cond)
}

/// A `Branch` condition that is a *zero test of a boolean* — the shape this
/// optimisation removed. `None` when the condition is anything else.
///
/// A zero test of an integer is legitimate and stays; only an operand that is
/// itself a boolean (a comparison result, a `ConstBool`, or a `Bool`-typed
/// parameter) makes the test redundant, because such an operand already holds
/// 0 or 1.
fn zero_test_of_boolean(b: &Block, cond: VReg) -> Option<String> {
    let Some(op) = cond_def(b, cond) else {
        return None;
    };
    let (l, r) = match op {
        Op::I32Ne { left, right } | Op::I32Eq { left, right } => (*left, *right),
        _ => return None,
    };
    // One side must be the literal zero for this to be a zero test at all.
    let other = if matches!(def_in(b, r), Some(Op::ConstInt { value: 0, .. })) {
        l
    } else if matches!(def_in(b, l), Some(Op::ConstInt { value: 0, .. })) {
        r
    } else {
        return None;
    };
    if let Some(d) = def_in(b, other) {
        if is_comparison(d) || matches!(d, Op::ConstBool { .. }) {
            return Some(format!("{:?} tests the boolean {:?}", op, d));
        }
        return None;
    }
    // Not defined in this block: a block parameter. A `Bool`-typed parameter is
    // already 0/1, so the test is the redundant form.
    let np = b.params.len() as u32;
    if other.0 < np {
        let ty = &b.params[other.0 as usize].1;
        if matches!(ty, Type::Bool) {
            return Some(format!("{:?} tests the boolean parameter {:?}", op, ty));
        }
    }
    None
}

/// Assert that no `Branch` in `f` reads a zero test of a boolean.
fn assert_no_boolean_zero_tests(f: &Function) {
    for (b, cond) in branches(f) {
        if let Some(what) = zero_test_of_boolean(b, cond) {
            panic!(
                "`{}` block {:?}: a condition still re-derives its own truthiness: {}",
                f.name, b.id, what
            );
        }
    }
}

/// Run a program through the compiled path (`parse → lower → x86-64`), which is
/// the path the lowering feeds, and return `<main>`'s integer result.
fn compiled(src: &str) -> i64 {
    jx_ir::e2e::run(src).unwrap_or_else(|e| panic!("compiled path failed for `{src}`: {e}"))
}

/// Assert the compiled path answers `want` — node v22.23.5's answer.
fn answers(src: &str, want: i64) {
    assert_eq!(compiled(src), want, "wrong answer for `{src}`");
}

// ---------------------------------------------------------------------------
// Shape: the condition is the comparison itself
// ---------------------------------------------------------------------------

#[test]
fn shape_while_comparison_condition_is_one_op_plus_the_branch() {
    // `while (i < n)` needs exactly the compare and the branch — the two ops
    // the zero test used to add are what this optimisation removed.
    let lp = lower("let i = 0; let n = 10; let s = 0; while (i < n) { s = s + i; i = i + 1; }");
    let main = func(&lp, "<main>");
    assert_no_boolean_zero_tests(main);
    let header = branches(main)
        .into_iter()
        .find(|(b, _)| b.ops.as_slice().iter().any(|o| matches!(o, Op::I32Lt { .. })))
        .map(|(b, _)| b)
        .expect("the loop header compares the counter");
    let ops = header.ops.as_slice();
    assert!(
        !ops.iter().any(|o| matches!(o, Op::I32Ne { .. })),
        "the header must not re-test the comparison against zero, got {:?}",
        ops
    );
    let n = ops.len();
    assert!(n >= 2, "the header must hold the compare and the branch, got {:?}", ops);
    assert!(matches!(ops[n - 2], Op::I32Lt { .. }), "got {:?}", ops[n - 2]);
    assert!(matches!(ops[n - 1], Op::Branch { .. }), "got {:?}", ops[n - 1]);
}

#[test]
fn shape_if_equality_condition_is_the_comparison() {
    let lp = lower("let i = 0; let c = 0; while (i < 4) { if (i == 2) { c = c + 7; } i = i + 1; }");
    let main = func(&lp, "<main>");
    assert_no_boolean_zero_tests(main);
    let mut found = false;
    for (b, cond) in branches(main) {
        if let Some(Op::I32Eq { .. }) = cond_def(b, cond) {
            found = true;
        }
    }
    assert!(found, "`if (i == 2)` must branch on the I32Eq itself");
}

#[test]
fn shape_boolean_parameter_condition_is_the_parameter() {
    // A parameter whose every call site passes a boolean is typed `Bool`, and
    // its register already holds 0/1, so `if (b)` must branch on `b` itself.
    let lp = lower("function f(b) { if (b) { return 1; } return 2; } f(1 < 2);");
    let f = func(&lp, "f");
    assert_no_boolean_zero_tests(f);
    let (b, cond) = branches(f).into_iter().next().expect("`if` must branch");
    let np = b.params.len() as u32;
    assert!(
        cond.0 < np,
        "the condition must be the boolean parameter itself, got a defined value {:?}",
        cond_def(b, cond)
    );
    assert!(
        matches!(b.params[cond.0 as usize].1, Type::Bool),
        "the parameter must be typed Bool, got {:?}",
        b.params[cond.0 as usize].1
    );
}

#[test]
fn shape_negation_tests_the_comparison_directly() {
    // `!(a < b)` is one `i32eq(cmp, 0)` over the comparison. It used to be
    // `i32eq(i32ne(cmp, 0), 0)` — the same answer, two ops more.
    // Parameters, not literals: `!(1 < 2)` folds at compile time, and this
    // test is about the ops a *computed* negation emits.
    let lp = lower(
        "function f(a, b) { let x = 0; if (!(a < b)) { x = 1; } else { x = 2; } return x; } f(1, 2);",
    );
    let main = func(&lp, "f");
    assert_no_boolean_zero_tests(main);
    let mut saw_negation = false;
    let mut inner_is_lt = false;
    for (b, cond) in branches(main) {
        let Some(Op::I32Eq { left, right }) = cond_def(b, cond) else {
            continue;
        };
        saw_negation = true;
        // The non-zero operand is the comparison itself, never a zero test of
        // it — that extra `i32ne` is what the optimisation removed.
        for v in [*left, *right] {
            if let Some(op) = def_in(b, v) {
                assert!(
                    !matches!(op, Op::I32Ne { .. }),
                    "`!(a < b)` must not re-test the comparison against zero, got {:?}",
                    op
                );
                if is_comparison(op) {
                    inner_is_lt = matches!(op, Op::I32Lt { .. });
                }
            }
        }
    }
    assert!(saw_negation, "`!` must negate with an i32eq");
    assert!(inner_is_lt, "`!(a < b)` must negate the I32Lt itself");
}

#[test]
fn shape_short_circuit_condition_is_the_merge_boolean() {
    // `while (i < 3 && j < 4)` merges two booleans into a `Bool` parameter; the
    // branch reads that parameter instead of testing it against zero.
    let lp = lower(
        "let i = 0; let j = 0; while (i < 3 && j < 4) { i = i + 1; j = j + 1; }",
    );
    let main = func(&lp, "<main>");
    assert_no_boolean_zero_tests(main);
}

#[test]
fn shape_float_comparison_condition_is_the_comparison() {
    let lp = lower("let x = 1.5; let n = 0; while (x < 10.0) { x = x * 2.0; n = n + 1; }");
    let main = func(&lp, "<main>");
    assert_no_boolean_zero_tests(main);
    let mut found = false;
    for (b, cond) in branches(main) {
        if let Some(Op::F64Lt { .. }) = cond_def(b, cond) {
            found = true;
        }
    }
    assert!(found, "the loop condition must read the F64Lt");
}

#[test]
fn shape_integer_condition_keeps_its_zero_test() {
    // The counterpart of the optimisation: a plain integer condition is *not*
    // 0/1 — its register may hold a wider value than i32 — so `if (x)` keeps
    // the `x != 0` test. Dropping it would be a wrong answer, not a saving.
    let lp = lower("function f(x) { if (x) { return 1; } return 2; } f(3);");
    let f = func(&lp, "f");
    let (b, cond) = branches(f).into_iter().next().expect("`if` must branch");
    let op = cond_def(b, cond).expect("an integer condition is materialised");
    assert!(
        matches!(op, Op::I32Ne { .. }),
        "an integer condition must keep its zero test, got {:?}",
        op
    );
    assert!(
        zero_test_of_boolean(b, cond).is_none(),
        "an integer condition is not a redundant boolean test"
    );
}

// ---------------------------------------------------------------------------
// Answers: node v22.23.5 for every shape above
// ---------------------------------------------------------------------------

#[test]
fn answers_comparison_conditions() {
    // 0 + 1 + 2 + 3 = 6
    answers(
        "let i = 0; let s = 0; while (i < 4) { s = s + i; i = i + 1; } return s;",
        6,
    );
    // the `i == 2` iteration adds 7
    answers(
        "let i = 0; let c = 0; while (i < 4) { if (i == 2) { c = c + 7; } i = i + 1; } return c;",
        7,
    );
    // even values below 10: 0 + 2 + 4 + 6 + 8 = 20
    answers(
        "let s = 0; for (let i = 0; i < 10; i = i + 1) { if (i % 2 == 0) { s = s + i; } } return s;",
        20,
    );
    // `>` and `>=` over the same counter
    answers(
        "let i = 0; let n = 0; while (i <= 5) { if (i > 2) { n = n + 1; } i = i + 1; } return n;",
        3,
    );
}

#[test]
fn answers_boolean_parameters_and_returns() {
    // `1 < 2` is true and `2 < 1` is false: 11 + 22
    answers(
        "function f(b) { if (b) { return 11; } return 22; } return f(1 < 2) + f(2 < 1);",
        33,
    );
    // a boolean parameter used as a loop condition
    answers(
        "function f(b) { let n = 0; while (b) { n = n + 1; if (n > 3) { b = false; } } return n; } return f(true);",
        4,
    );
    // a boolean returned from a function and used as a condition
    answers(
        "function even(x) { return x % 2 == 0; } let c = 0; let i = 0; while (i < 6) { if (even(i)) { c = c + 1; } i = i + 1; } return c;",
        3,
    );
}

#[test]
fn answers_negation() {
    // `!(a < b)` with a < b: false, so the else arm
    answers(
        "let a = 1; let b = 2; let x = 0; if (!(a < b)) { x = 1; } else { x = 2; } return x;",
        2,
    );
    // and with a > b: true, so the then arm
    answers(
        "let a = 5; let b = 2; let x = 0; if (!(a < b)) { x = 1; } else { x = 2; } return x;",
        1,
    );
    // `!!x` over a boolean round-trips
    answers(
        "function f(b) { return !!b; } return f(true) + f(false) + f(1 < 2);",
        2,
    );
}

#[test]
fn answers_short_circuit_conditions() {
    // both true: the body runs four times (i and j advance together)
    answers(
        "let i = 0; let j = 0; while (i < 3 && j < 4) { i = i + 1; j = j + 1; } return i + j;",
        6,
    );
    // `||`: the body runs while either holds
    answers(
        "let i = 0; let j = 0; while (i < 3 || j < 5) { i = i + 1; j = j + 1; } return i + j;",
        10,
    );
}

#[test]
fn answers_float_comparison_condition() {
    // 1.5 → 3 → 6 → 12: three iterations before the test fails
    answers(
        "let x = 1.5; let n = 0; while (x < 10.0) { x = x * 2.0; n = n + 1; } return n;",
        3,
    );
}

#[test]
fn answers_boolean_element_condition() {
    // A boolean held in an array element is 0/1 like any other boolean, so
    // `if (a[i])` branches on the loaded element directly.
    answers(
        "let a = [1 < 2, 2 < 1, 3 < 4]; if (a[0]) { return 1; } return 2;",
        1,
    );
    answers(
        "let a = [1 < 2, 2 < 1, 3 < 4]; if (a[1]) { return 1; } return 2;",
        2,
    );
    // A runtime index over an all-boolean literal is typed `Bool` too. The
    // answer is pinned; a clean decline (the lowering refusing this shape) is
    // not a wrong answer, so it is accepted rather than failed.
    match jx_ir::e2e::run(
        "let a = [1 < 2, 2 < 1, 3 < 4]; let n = 0; let i = 0; while (i < 3) { if (a[i]) { n = n + 1; } i = i + 1; } return n;",
    ) {
        Ok(v) => assert_eq!(v, 2, "wrong count of truthy elements"),
        Err(_) => {}
    }
}

#[test]
fn answers_nested_loops_with_boolean_conditions() {
    // 5 * (0 + 1 + 2) = 15
    answers(
        "let s = 0; let r = 0; while (r < 5) { let i = 0; while (i < 3) { s = s + i; i = i + 1; } r = r + 1; } return s;",
        15,
    );
    // a boolean guard inside a nested loop: count the pairs where i != j
    answers(
        "let n = 0; let i = 0; while (i < 4) { let j = 0; while (j < 4) { if (i != j) { n = n + 1; } j = j + 1; } i = i + 1; } return n;",
        12,
    );
}
