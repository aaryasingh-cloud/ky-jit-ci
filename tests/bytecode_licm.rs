//! Loop-invariant `Str`/`Const` hoisting at bytecode lowering
//! (`FnBuilder::hoist_loop_invariant_consts`, called from `finish`).
//!
//! The lowerer re-emitted a compile-time constant (`Str` for a string literal,
//! `Const` for a number/boolean) inside the loop body on every iteration. A
//! constant is immutable and pure, so it is hoisted to the loop preheader (the
//! block sealed with `Jmp head`, which runs exactly once and dominates the
//! loop) — one emission instead of one per iteration.
//!
//! These tests pin two things:
//!   * the structural win — after lowering, the loop head + body + back-edge
//!     blocks contain NO `Str`/`Const` (they were lifted to the preheader);
//!   * soundness — the program still computes exactly the same result for
//!     loops with constant strings / numbers, nested loops, `break`/`continue`,
//!     `try`/`catch`, `do…while`, and closures capturing a per-iteration const.

use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::source::run_source;

fn is_str_or_const(i: &Instr) -> bool {
    matches!(i, Instr::Str { .. } | Instr::Const { .. })
}

/// Lower `src` and return, per function, the loop-region blocks that should
/// contain no constants after hoisting: `[head, poll]` for the first
/// `LoopPoll` (back edge) found. `head` is the `LoopPoll`'s target (the loop
/// head the back edge re-enters); the `poll` block is the back-edge block, the
/// last block of the loop for the `while` shape used here.
fn loop_region_has_consts(src: &str) -> Option<(bool, usize)> {
    let prog = jx_ir::frontend::parse(src).expect("parse must succeed");
    let lowered = BytecodeLowerer::lower_program(&prog).expect("lowering must succeed + verify");
    for f in &lowered.module.functions {
        // Find the first `LoopPoll { target }` (a loop back edge).
        let mut poll_block = None;
        let mut head = None;
        for (b, block) in f.blocks.iter().enumerate() {
            if let Some(Instr::LoopPoll { target }) = block.instrs.last() {
                poll_block = Some(b);
                head = Some(*target as usize);
                break;
            }
        }
        let (poll_block, head) = match (poll_block, head) {
            (Some(p), Some(h)) => (p, h),
            _ => continue,
        };
        // The loop occupies the contiguous blocks [head, poll_block] for the
        // `while` layout [cond][body…][poll][exit].
        let mut any_const = false;
        let mut count = 0usize;
        if head <= poll_block && poll_block < f.blocks.len() {
            for b in head..=poll_block {
                for i in &f.blocks[b].instrs {
                    if is_str_or_const(i) {
                        any_const = true;
                        count += 1;
                    }
                }
            }
        }
        return Some((any_const, count));
    }
    None
}

#[test]
fn while_loop_constants_are_hoisted_out_of_the_loop() {
    // Every constant here (`""`/`0` are pre-loop; `"x"`, `1`, `2` are in the
    // loop) is used in the same basic block that defines it, so ALL loop-body
    // and condition constants are loop-invariant and must be lifted to the
    // preheader. The loop region must then contain no `Str`/`Const`.
    let src = "function f(){ let s = ''; let i = 0; \
               while (i < 2) { s = s + 'x'; i = i + 1; } return s.length; }";
    let (any_const, count) = loop_region_has_consts(src)
        .expect("a LoopPoll (loop back edge) must exist in the lowered module");
    assert!(
        !any_const,
        "loop region still has {count} Str/Const instruction(s) after hoisting"
    );
}

#[test]
fn for_loop_constants_are_hoisted_out_of_the_loop() {
    let src = "function f(){ let t = 0; \
               for (let i = 0; i < 3; i = i + 1) { t = t + 10; } return t; }";
    let (any_const, count) = loop_region_has_consts(src)
        .expect("a LoopPoll (loop back edge) must exist in the lowered module");
    assert!(
        !any_const,
        "for-loop region still has {count} Str/Const instruction(s) after hoisting"
    );
}

// ---------------------------------------------------------------------------
// Behavioural soundness — results are unchanged (node-computed expectations).
// ---------------------------------------------------------------------------

fn int_of(v: Value) -> i64 {
    match v {
        Value::Int(n) => n as i64,
        Value::Number(n) => n as i64,
        Value::Float(n) => n as i64,
        other => panic!("expected an integer-ish value, got {other:?}"),
    }
}

#[test]
fn loop_with_constant_string_length() {
    // 3 iterations, each adds "abc".length == 3 → 9.
    let v = run_source(
        "let t = 0; for (let i = 0; i < 3; i++) { let s = 'abc'; t = t + s.length; } return t;",
    )
    .expect("must run");
    assert_eq!(int_of(v), 9);
}

#[test]
fn nested_loops_with_constants() {
    // 2 × 3 = 6 inner iterations, each adds "x".length(1) + 1 == 2 → 12.
    let v = run_source(
        "let t = 0; \
         for (let i = 0; i < 2; i++) { \
           for (let j = 0; j < 3; j++) { let k = 'x'; t = t + k.length + 1; } \
         } return t;",
    )
    .expect("must run");
    assert_eq!(int_of(v), 12);
}

#[test]
fn break_and_continue_with_constants() {
    // Odd i add "ab".length(2); break once i > 5. i=1,3,5 → +2 each (6), i=7
    // → +2 (8) then break. Even i (0,2,4,6) continue. Total 8.
    let v = run_source(
        "let t = 0; \
         for (let i = 0; i < 10; i++) { \
           let s = 'ab'; \
           if (i % 2 === 0) continue; \
           t = t + s.length; \
           if (i > 5) break; \
         } return t;",
    )
    .expect("must run");
    assert_eq!(int_of(v), 8);
}

#[test]
fn try_catch_inside_loop_with_constants() {
    // i=0: +3 → 3; i=1: throw → catch +100 → 103; i=2: +3 → 106.
    let v = run_source(
        "let t = 0; \
         for (let i = 0; i < 3; i++) { \
           try { let s = 'abc'; if (i === 1) throw 1; t = t + s.length; } \
           catch (e) { t = t + 100; } \
         } return t;",
    )
    .expect("must run");
    assert_eq!(int_of(v), 106);
}

#[test]
fn do_while_with_constants() {
    // 4 iterations, each +"ab".length(2) → 8.
    let v = run_source(
        "let i = 0; let t = 0; do { let s = 'ab'; t = t + s.length; i++; } while (i < 4); return t;",
    )
    .expect("must run");
    assert_eq!(int_of(v), 8);
}

#[test]
fn while_condition_constant() {
    // 5 iterations of +2 → 10 (the `5` and `2` are hoisted; result unchanged).
    let v = run_source("let i = 0; let t = 0; while (i < 5) { t = t + 2; i++; } return t;")
        .expect("must run");
    assert_eq!(int_of(v), 10);
}

#[test]
fn constant_property_key_in_loop() {
    // o["a"] read 3 times with the constant key "a" → 1+1+1 = 3.
    let v = run_source("let o = { a: 1 }; let t = 0; for (let i = 0; i < 3; i++) { t = t + o['a']; } return t;")
        .expect("must run");
    assert_eq!(int_of(v), 3);
}

#[test]
fn closure_capturing_per_iteration_const() {
    // Per-iteration `const s` captured by a closure: each s is "x0"/"x1"/"x2",
    // all length 2 → 6. Proves the hoist does not disturb the per-iteration
    // environment (a captured const is routed through the env, not hoisted).
    let v = run_source(
        "let fns = []; \
         for (let i = 0; i < 3; i++) { const s = 'x' + i; fns.push(() => s.length); } \
         return fns[0]() + fns[1]() + fns[2]();",
    )
    .expect("must run");
    assert_eq!(int_of(v), 6);
}

#[test]
fn labeled_continue_with_constants() {
    // outer loop 0..3; inner loop 0..3; inner `continue outer` when j===1.
    // Each visited (i,j) with j===0 adds 1 ("q".length). Visits: i=0 j=0,
    // i=1 j=0, i=2 j=0 → 3.
    let v = run_source(
        "let t = 0; \
         outer: for (let i = 0; i < 3; i++) { \
           for (let j = 0; j < 3; j++) { \
             let q = 'q'; \
             if (j === 1) continue outer; \
             t = t + q.length; \
           } \
         } return t;",
    )
    .expect("must run");
    assert_eq!(int_of(v), 3);
}
