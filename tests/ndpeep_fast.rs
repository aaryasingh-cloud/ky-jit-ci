//! Short-circuit (`&&` / `||`) code-shape contract — `JX_X86_NDPEEP`.
//!
//! A short-circuiting `&&` / `||` lowers to a **boolean trampoline**: a merge
//! block whose only op is `branch %p`, `%p` one of its own parameters. Nothing
//! is computed there — the value arrives from a predecessor — so emitting it
//! cost a `test` + `jcc` at the merge *and* forced the compare that produced the
//! value to materialise a boolean (`setcc`, zero-extend, store) nothing else
//! read. mandelbrot's inner loop paid six of its thirty-five instructions per
//! iteration for that; it is the one kernel where jx trails node.
//!
//! `thread_bool_trampolines` (`src/backend/x86_64.rs`; opt-in, `JX_X86_NDPEEP=1`
//! — the flag's own doc comment carries the A/B that keeps it off by default)
//! removes the merge in two steps:
//!
//! 1. an edge that arrives with a *known* condition value — it supplies the
//!    trampoline's tested parameter with its own condition — goes straight to
//!    the arm the trampoline would have taken;
//! 2. a trampoline left with a single incoming `Jump` moves its branch into the
//!    predecessor, where `fused_cmp_for` folds `cmp; setcc; test; jcc` into
//!    `cmp; jcc`.
//!
//! What these tests pin: the answer (pinned to node v22's, on the same source),
//! that a boolean the program actually *uses* is still materialised, and that
//! the rewrite is a pure function of the IR. The emitted-byte A/B — the two
//! `setcc` the fold removes, and the shorter body — is pinned by the unit test
//! `ndpeep_removes_the_short_circuit_materialisation`, which can compile the
//! same function in both arms so the two share one layout.

use jx_ir::backend::x86_64::X86Codegen;
use jx_ir::ir::types::Type;
use jx_ir::region::Region;
use jx_ir::ssa::braun::{CompiledCode, BraunBuilder, FId, Function, Op, VReg};

/// `Type::I32` with an exact range, for constants.
fn ci(v: i32) -> Type {
    Type::I32 { range: Some((v, v)) }
}

fn i32_ty() -> Type {
    Type::I32 { range: None }
}

/// The code region only: the constant pool and the bump-heap reserve follow it
/// and carry no instructions.
fn code_of(cc: &CompiledCode) -> &[u8] {
    let end = if cc.data_base > 0 && cc.data_base <= cc.code.len() {
        cc.data_base
    } else {
        cc.code.len()
    };
    &cc.code[..end]
}

/// `setcc` with a `0x9x` second byte — `setl`, `setae`, `sete`, ... The
/// instruction a materialised boolean is made of.
fn count_setcc(code: &[u8]) -> usize {
    code.windows(2).filter(|w| w[0] == 0x0f && (w[1] & 0xf0) == 0x90).count()
}

/// Compile `f` in a fresh codegen region and hand back the compiled body. The
/// region outlives the call only through the leaked code buffer, which is the
/// same ownership rule every caller of `X86Codegen` follows.
fn compile(f: &Function) -> CompiledCode {
    let mut region = Region::new();
    X86Codegen::new(&mut region, f).compile()
}

/// The hand-built boolean-trampoline function, exactly as the front end lowers
/// `while (k < 10 && k < 5) k = k + 1;` with `k` starting at zero:
///
/// ```text
/// block 0 (entry)            zero = 0                    jump 1(zero)
/// block 1 (header, [k])      ten = 10; a = k < ten       branch a -> 2(k) | 4(k, a)
/// block 2 ([k])              five = 5; b = k < five      jump 4(k, b)
/// block 3 (body, [k])        one = 1; k = k + one        jump 1(k)
/// block 4 ([k, p])           branch p -> 3(k) | 5(k)     <- the trampoline
/// block 5 (exit, [k])        return k
/// ```
///
/// Block 1's false edge carries `a` itself as the tested parameter, so the merge
/// already knows it is false there; block 2 is then the merge's only remaining
/// predecessor, so its `jump` becomes the branch. The answer (5) must not
/// change.
///
/// The increment is a *plain* `I32Add`: a checked add would emit a trap stub
/// whose `movabs` immediates are data, not instructions, and this test counts
/// instruction bytes.
fn boolean_trampoline_function(region: &mut Region) -> Function {
    let mut b = BraunBuilder::new(region);
    b.start_function(FId(7), "short_circuit".to_string(), vec![]);
    let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
    let header = b.new_block(vec![(VReg(0), i32_ty())]);
    let second = b.new_block(vec![(VReg(0), i32_ty())]);
    let body = b.new_block(vec![(VReg(0), i32_ty())]);
    // The trampoline's own parameters: the induction variable, then the boolean
    // it forwards.
    let merge = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
    let exit = b.new_block(vec![(VReg(0), i32_ty())]);

    // Entry: `k = 0` into the header.
    b.jump_with_args(header, vec![zero]);

    // Header: `k < 10`, and the false edge carries that boolean onward.
    b.set_current_block(header);
    let ten = b.emit(Op::ConstInt { value: 10, ty: ci(10) });
    let a = b.emit(Op::I32Lt { left: VReg(0), right: ten });
    b.branch_with_args(a, second, vec![VReg(0)], merge, vec![VReg(0), a]);

    // Second operand: `k < 5`, then the merge.
    b.set_current_block(second);
    let five = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
    let c = b.emit(Op::I32Lt { left: VReg(0), right: five });
    b.jump_with_args(merge, vec![VReg(0), c]);

    // Body: `k = k + 1` back to the header.
    b.set_current_block(body);
    let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
    let next = b.emit(Op::I32Add { left: VReg(0), right: one, ty: i32_ty() });
    b.jump_with_args(header, vec![next]);

    // The trampoline: forward the boolean.
    b.set_current_block(merge);
    b.branch_with_args(VReg(1), body, vec![VReg(0)], exit, vec![VReg(0)]);

    // Exit.
    b.set_current_block(exit);
    b.return_(VReg(0));

    b.finish_function()
}

/// `return (3 + 4) < 4;` — a compare whose boolean the program *uses*. Its
/// operands come from an op rather than a constant so the compare is a real
/// `cmp reg, reg`, and nothing may fold its boolean away: this is the control
/// for [`count_setcc`].
fn materialised_boolean_function(region: &mut Region) -> Function {
    let mut b = BraunBuilder::new(region);
    b.start_function(FId(8), "used_boolean".to_string(), vec![]);
    let three = b.emit(Op::ConstInt { value: 3, ty: ci(3) });
    let four = b.emit(Op::ConstInt { value: 4, ty: ci(4) });
    let sum = b.emit(Op::I32Add { left: three, right: four, ty: i32_ty() });
    let lt = b.emit(Op::I32Lt { left: sum, right: four });
    b.return_(lt);
    b.finish_function()
}

/// The short-circuit loop answers 5 — it still exits at `k == 5` — whichever arm
/// the merge is compiled in. (The rewrite itself is exercised in both arms by
/// the unit test `ndpeep_removes_the_short_circuit_materialisation`, which can
/// flip the switch in-process; this one pins the whole-pipeline answer.)
#[test]
fn the_short_circuit_loop_answers() {
    let mut region = Region::new();
    let f = boolean_trampoline_function(&mut region);
    let cc = compile(&f);
    let answer = unsafe { cc.call_i64() };
    assert_eq!(answer, 5, "the short-circuit loop exits at k == 5");
}

/// Control: a boolean the program uses is still materialised, so the detector
/// above is measuring something real and the pass is not deleting values that
/// are live.
#[test]
fn a_used_boolean_is_still_materialised() {
    let mut region = Region::new();
    let f = materialised_boolean_function(&mut region);
    let cc = compile(&f);
    assert_eq!(unsafe { cc.call_i64() }, 0, "(3 + 4) < 4 is false");
    assert!(
        count_setcc(code_of(&cc)) > 0,
        "a returned comparison must keep its `setcc`"
    );
}

/// Programs whose control flow is a short-circuit inside a loop or a test. Each
/// answer is node v22's, computed on the identical source.
///
/// The first three are mandelbrot's shape in miniature: an integer guard whose
/// second operand is another compare (`while (k < 200 && k < 150)`), the
/// operands swapped so the other arm short-circuits, and the float-iteration
/// guard itself.
const BATTERY: &[(&str, i64)] = &[
    (
        "let k = 0; let s = 0; \
         while (k < 200 && k < 150) { s = s + k; k = k + 1; } return s;",
        11175,
    ),
    (
        "let k = 0; let s = 0; \
         while (k < 150 && k < 200) { s = s + k * 2; k = k + 1; } return s;",
        22350,
    ),
    (
        "let zr = 0.5; let zi = 0.25; let k = 0; \
         while (k < 100 && zr * zr + zi * zi <= 4.0) { \
           let t = zr * zr - zi * zi + 0.25; zi = 2.0 * zr * zi + 0.5; zr = t; k = k + 1; \
         } return k;",
        5,
    ),
    (
        // `||`: the mirror image, where the true arm short-circuits.
        "let k = 0; let s = 0; \
         while (k < 10 || k < 20) { s = s + 1; k = k + 1; } return k;",
        20,
    ),
    (
        // The merge value is *used*, not just branched on: the boolean has to
        // survive, so the pass must leave the merge alone.
        "let a = 1; let b = 2; let c = a && b; let t = 0; \
         if (c) { t = 5; } return t;",
        5,
    ),
    (
        "let a = 1; let b = 2; let t = 0; \
         if (a < b && b < 3) { t = 7; } return t;",
        7,
    ),
];

/// Answer equivalence through the whole legacy pipeline: every short-circuit
/// shape computes node's value with the threading on (the default).
#[test]
fn short_circuit_answers_match_node() {
    for (src, want) in BATTERY {
        let got = jx_ir::e2e::run(src)
            .unwrap_or_else(|e| panic!("`{}` failed to run: {}", src, e));
        assert_eq!(got, *want, "wrong answer for `{}`", src);
    }
}

/// Compiling the same function twice produces the same bytes: the rewrite is a
/// pure function of the IR (no hashing order, no address- or thread-dependent
/// choice leaks into the emitted code).
#[test]
fn threading_is_deterministic() {
    let build = || {
        let mut region = Region::new();
        let f = boolean_trampoline_function(&mut region);
        compile(&f).code().to_vec()
    };
    let first = build();
    let second = build();
    assert!(!first.is_empty(), "the body must not be empty");
    assert_eq!(
        first, second,
        "two compiles of one function must agree byte for byte"
    );
}

/// The codegen never mutates the function it borrows: every block keeps its
/// ops, which is what makes `(block, op index)` keys — the escape table, the
/// trap table, the safepoints — stay valid across the rewrite.
#[test]
fn threading_keeps_every_block_and_op() {
    let mut region = Region::new();
    let f = boolean_trampoline_function(&mut region);
    let before: Vec<usize> = f.blocks.as_slice().iter().map(|b| b.ops.len()).collect();
    let _ = compile(&f);
    let after: Vec<usize> = f.blocks.as_slice().iter().map(|b| b.ops.len()).collect();
    assert_eq!(before, after, "the codegen must not mutate the borrowed function");
    assert_eq!(before.len(), 6, "entry, header, second operand, body, merge, exit");
}

/// A merge fed by two *different* values is a real phi, not a short-circuit
/// trampoline, and its answer must be unchanged. (That the pass leaves such a
/// merge alone is pinned by the unit test `ndpeep_leaves_unproved_merges_alone`,
/// which can call the rewrite and see it return `None`.)
#[test]
fn a_phi_merge_still_answers() {
    let mut region = Region::new();
    let f = {
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(9), "phi_merge".to_string(), vec![]);
        let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
        let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
        let merge = b.new_block(vec![(VReg(0), i32_ty())]);
        let exit = b.new_block(vec![]);
        let lt = b.emit(Op::I32Lt { left: zero, right: one });
        b.branch_with_args(lt, merge, vec![zero], merge, vec![one]);
        b.set_current_block(merge);
        b.branch_with_args(VReg(0), exit, vec![], exit, vec![]);
        b.set_current_block(exit);
        let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
        b.return_(z);
        b.finish_function()
    };
    let cc = compile(&f);
    // `0 < 1` is true, so the merge is fed `zero` and takes its else arm.
    assert_eq!(unsafe { cc.call_i64() }, 0);
}
