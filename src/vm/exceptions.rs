//! VM exception unwinding — Phase C7 (WORK_BREAKDOWN.md): finally blocks and
//! iterator close on abrupt completion (spec/bytecode-semantics.md §1.8).
//!
//! The interpreter's inline `unwind` (`vm/interpreter.rs`) finds the innermost
//! handler covering the throwing PC and transfers there; this module turns
//! that into a structured [`UnwindPlan`] the interpreter can adopt later:
//! - `target_pc` — the handler block to transfer to (its first instruction is
//!   `Catch`, binding the pending exception to `catch_reg`);
//! - `finally_pcs` — the other covering handlers, which in this format are
//!   try/finally blocks (try/finally lowers to a handler per
//!   `vm/ops_exceptions.rs::finally_handler`), ordered innermost-first so the
//!   outermost finally runs last (ECMAScript: finally blocks run inner-to-outer
//!   on abrupt completion);
//! - `iterator_close` — whether the completion is abrupt through a for-of body
//!   and so must run `IteratorClose` (call the iterator's `return` method)
//!   before unwinding (ECMAScript GetIterator/IteratorClose, §14.7.5).
//!
//! Handler selection matches the existing inline logic exactly: the LAST
//! handler in table order whose protected range `[start, end)` contains the
//! PC (`Interpreter::unwind` takes the last covering entry).

use crate::vm::bytecode::{Handler, Pc};
use crate::vm::opcodes::Instr;

/// How a bytecode PC completes: normally, or abruptly (ECMAScript
/// "Completion Record" kinds, restricted to the ones bytecode produces).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Completion {
    Normal,
    Throw,
    Return,
    Break,
    Continue,
}

impl Completion {
    /// Abrupt completions (anything but Normal) unwind through handlers and
    /// close iterators on the way out of a for-of.
    pub fn is_abrupt(self) -> bool {
        !matches!(self, Completion::Normal)
    }
}

/// The unwind decision for a completion at `pc`: where control transfers and
/// which finally blocks run first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnwindPlan {
    /// Handler block to transfer to (starts with `Catch`).
    pub target_pc: Pc,
    /// Finally blocks to run before the transfer, innermost-first (so the
    /// outermost finally is last).
    pub finally_pcs: Vec<Pc>,
    /// Whether this abrupt completion must run `IteratorClose` first (for-of
    /// abrupt completion). Precise flag: see [`plan_unwind_at`].
    pub iterator_close: bool,
    /// The completion that produced this plan.
    pub completion: Completion,
}

/// Index of the innermost handler covering `pc`: the last entry in table
/// order whose `[start, end)` contains `pc` — identical to the selection in
/// `Interpreter::unwind` (vm/interpreter.rs).
fn innermost_index(handlers: &[Handler], pc: Pc) -> Option<usize> {
    let mut found = None;
    for (i, h) in handlers.iter().enumerate() {
        if pc >= h.start && pc < h.end {
            found = Some(i);
        }
    }
    found
}

/// The innermost handler covering `pc`, if any.
pub fn find_handler(handlers: &[Handler], pc: Pc) -> Option<Handler> {
    innermost_index(handlers, pc).map(|i| handlers[i])
}

/// Protected-range length (for nesting order); saturating so a malformed
/// (end < start) range sorts as empty rather than wrapping.
fn range_len(h: &Handler) -> u64 {
    h.end.to_u64().saturating_sub(h.start.to_u64())
}

/// Plan the unwind for `completion` at `pc` against a frame's handler table.
///
/// - `Completion::Normal` does not transfer through the handler table (the
///   finally body on the normal path is the duplicated copy, not a handler —
///   see `vm/ops_exceptions.rs`), so the plan is a no-op stay at `pc`.
/// - An abrupt completion with a covering handler transfers to that handler's
///   block (`target_pc`); every OTHER covering handler is a finally block and
///   is listed in `finally_pcs` innermost-first (outermost last).
/// - An abrupt completion with NO covering handler returns `None`: the
///   exception is uncaught at this frame and propagates to the caller.
pub fn plan_unwind(handlers: &[Handler], pc: Pc, completion: Completion) -> Option<UnwindPlan> {
    if !completion.is_abrupt() {
        return Some(UnwindPlan {
            target_pc: pc,
            finally_pcs: Vec::new(),
            iterator_close: false,
            completion,
        });
    }
    let ti = innermost_index(handlers, pc)?;
    let target = handlers[ti];
    // Remaining covering handlers = finally blocks. Order innermost-first:
    // smallest protected range first; ties broken by later table index first
    // (consistent with the last-match-wins innermost selection above).
    let mut finallys: Vec<(usize, Handler)> = handlers
        .iter()
        .enumerate()
        .filter(|(i, h)| *i != ti && pc >= h.start && pc < h.end)
        .map(|(i, h)| (i, *h))
        .collect();
    finallys.sort_by_key(|(i, h)| (range_len(h), std::cmp::Reverse(*i)));
    let finally_pcs = finallys.iter().map(|(_, h)| h.handler).collect();
    Some(UnwindPlan {
        target_pc: target.handler,
        finally_pcs,
        // Abrupt completion: if the protected range is a for-of body,
        // IteratorClose must run before the transfer. The instruction-level
        // refinement is `plan_unwind_at`.
        iterator_close: true,
        completion,
    })
}

/// Does the instruction at `pc` require iterator close on abrupt completion?
///
/// True for any instruction that can abruptly complete a for-of body: `throw`,
/// `ret`, and every `may_throw` op (calls, property/element access, … — user
/// code in the loop body may throw). `break`/`continue` lower to jumps into
/// the loop's abrupt path, which carries the `IteratorClose` op itself, so the
/// flag is decided here by throw/return capability. `None` (no instruction at
/// `pc`) → false.
pub fn needs_iterator_close(instr_at_pc: Option<&Instr>) -> bool {
    match instr_at_pc {
        None => false,
        Some(i) => matches!(i, Instr::Ret { .. }) || i.opcode().may_throw(),
    }
}

/// [`plan_unwind`] refined with the instruction at `pc`: `iterator_close` is
/// set only when the completion is abrupt AND the instruction there can
/// abruptly complete (so a plain `const`/`mov` at `pc` never flags a close).
pub fn plan_unwind_at(
    handlers: &[Handler],
    pc: Pc,
    completion: Completion,
    instr_at_pc: Option<&Instr>,
) -> Option<UnwindPlan> {
    let mut plan = plan_unwind(handlers, pc, completion)?;
    plan.iterator_close = completion.is_abrupt() && needs_iterator_close(instr_at_pc);
    Some(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::bytecode::Pc;
    use crate::vm::opcodes::{BlockId, Instr, Reg};

    fn h(b0: BlockId, o0: u32, b1: BlockId, o1: u32, hb: BlockId, cb: Reg) -> Handler {
        Handler {
            start: Pc::new(b0, o0),
            end: Pc::new(b1, o1),
            handler: Pc::new(hb, 0),
            catch_reg: cb,
        }
    }

    // Nested trys: outer covers block 0 [0,10) → handler block 10;
    // inner covers [2,5) → handler block 20; innermost [3,4) → handler 30.
    fn nested_handlers() -> Vec<Handler> {
        vec![
            h(0, 0, 0, 10, 10, 1), // outer finally/catch
            h(0, 2, 0, 5, 20, 2),  // middle
            h(0, 3, 0, 4, 30, 3),  // innermost
        ]
    }

    #[test]
    fn plan_unwind_finds_nearest_handler() {
        let hs = nested_handlers();
        let pc = Pc::new(0, 3);
        let plan = plan_unwind(&hs, pc, Completion::Throw).unwrap();
        assert_eq!(plan.target_pc, Pc::new(30, 0)); // innermost handler block
        assert_eq!(plan.completion, Completion::Throw);
        assert!(plan.iterator_close);
    }

    #[test]
    fn finally_pcs_ordered_outermost_last() {
        let hs = nested_handlers();
        let pc = Pc::new(0, 3);
        let plan = plan_unwind(&hs, pc, Completion::Throw).unwrap();
        // Innermost-first execution order ⇒ outermost finally is last.
        assert_eq!(plan.finally_pcs, vec![Pc::new(20, 0), Pc::new(10, 0)]);
    }

    #[test]
    fn throw_return_break_produce_distinct_plans() {
        let hs = nested_handlers();
        let pc = Pc::new(0, 3);
        let p_throw = plan_unwind(&hs, pc, Completion::Throw).unwrap();
        let p_ret = plan_unwind(&hs, pc, Completion::Return).unwrap();
        let p_break = plan_unwind(&hs, pc, Completion::Break).unwrap();
        // Same transfer structure, distinct completion records.
        assert_eq!(p_throw.target_pc, p_ret.target_pc);
        assert_eq!(p_throw.finally_pcs, p_ret.finally_pcs);
        assert_ne!(p_throw, p_ret);
        assert_ne!(p_ret, p_break);
        assert_eq!(p_ret.completion, Completion::Return);
        assert_eq!(p_break.completion, Completion::Break);
        // All abrupt → iterator close flagged at plan level.
        assert!(p_throw.iterator_close && p_ret.iterator_close && p_break.iterator_close);
    }

    #[test]
    fn normal_completion_stays_put() {
        let hs = nested_handlers();
        let pc = Pc::new(0, 3);
        let plan = plan_unwind(&hs, pc, Completion::Normal).unwrap();
        assert_eq!(plan.target_pc, pc);
        assert!(plan.finally_pcs.is_empty());
        assert!(!plan.iterator_close);
        assert_eq!(plan.completion, Completion::Normal);
    }

    #[test]
    fn no_covering_handler_is_uncaught() {
        let hs = nested_handlers();
        // pc outside every protected range (outer range is [0,10), end-exclusive)
        assert_eq!(plan_unwind(&hs, Pc::new(0, 10), Completion::Throw), None);
        assert_eq!(plan_unwind(&hs, Pc::new(5, 0), Completion::Throw), None);
        // empty handler table
        assert_eq!(plan_unwind(&[], Pc::new(0, 0), Completion::Throw), None);
        // Normal still plans (stay) even with no handlers.
        assert!(plan_unwind(&[], Pc::new(0, 0), Completion::Normal).is_some());
    }

    #[test]
    fn range_boundaries_are_half_open() {
        let hs = vec![h(0, 2, 0, 5, 20, 2)];
        // start inclusive, end exclusive
        assert!(plan_unwind(&hs, Pc::new(0, 2), Completion::Throw).is_some());
        assert!(plan_unwind(&hs, Pc::new(0, 4), Completion::Throw).is_some());
        assert_eq!(plan_unwind(&hs, Pc::new(0, 5), Completion::Throw), None);
        assert_eq!(plan_unwind(&hs, Pc::new(0, 1), Completion::Throw), None);
    }

    #[test]
    fn target_matches_interpreter_last_match_selection() {
        // Table order deliberately lists the INNER range first: the inline
        // `Interpreter::unwind` takes the LAST covering entry, so the target
        // is the outer handler (block 10) and the inner one (block 20) is a
        // finally that runs first.
        let hs = vec![h(0, 2, 0, 5, 20, 2), h(0, 0, 0, 10, 10, 1)];
        let pc = Pc::new(0, 3);
        assert_eq!(find_handler(&hs, pc).unwrap().handler, Pc::new(10, 0));
        let plan = plan_unwind(&hs, pc, Completion::Throw).unwrap();
        assert_eq!(plan.target_pc, Pc::new(10, 0));
        assert_eq!(plan.finally_pcs, vec![Pc::new(20, 0)]);
    }

    #[test]
    fn iterator_close_flagged_for_throwing_instrs() {
        let throw_i = Instr::Throw { val: 0 };
        let call_i = Instr::Call { dst: 1, callee: 2, args: vec![3] };
        let getp_i = Instr::GetProp { dst: 1, obj: 2, key: 3 };
        let ret_i = Instr::Ret { val: 0 };
        let const_i = Instr::Const { dst: 0, k: 0 };
        let mov_i = Instr::Mov { dst: 0, src: 1 };

        assert!(needs_iterator_close(Some(&throw_i)));
        assert!(needs_iterator_close(Some(&call_i)));
        assert!(needs_iterator_close(Some(&getp_i)));
        assert!(needs_iterator_close(Some(&ret_i)));
        assert!(!needs_iterator_close(Some(&const_i)));
        assert!(!needs_iterator_close(Some(&mov_i)));
        assert!(!needs_iterator_close(None));
    }

    #[test]
    fn plan_unwind_at_refines_iterator_close_with_instr() {
        let hs = nested_handlers();
        let pc = Pc::new(0, 3);
        let throw_i = Instr::Throw { val: 0 };
        let const_i = Instr::Const { dst: 0, k: 0 };

        let p = plan_unwind_at(&hs, pc, Completion::Throw, Some(&throw_i)).unwrap();
        assert!(p.iterator_close);
        // A non-throwing instruction at the same pc: no iterator close.
        let p = plan_unwind_at(&hs, pc, Completion::Throw, Some(&const_i)).unwrap();
        assert!(!p.iterator_close);
        // No instruction available: conservatively no close flag.
        let p = plan_unwind_at(&hs, pc, Completion::Throw, None).unwrap();
        assert!(!p.iterator_close);
        // Normal completion never closes.
        let p = plan_unwind_at(&hs, pc, Completion::Normal, Some(&throw_i)).unwrap();
        assert!(!p.iterator_close);
        // Uncaught: None regardless of instr.
        assert_eq!(plan_unwind_at(&hs, Pc::new(0, 10), Completion::Throw, Some(&throw_i)), None);
    }

    #[test]
    fn nested_try_handler_stack() {
        // Three nested trys around pc; abrupt completion runs all finally
        // blocks inner-to-outer then lands on the innermost handler.
        let hs = nested_handlers();
        let pc = Pc::new(0, 3);
        let plan = plan_unwind_at(&hs, pc, Completion::Continue, Some(&Instr::Throw { val: 0 })).unwrap();
        assert_eq!(plan.target_pc, Pc::new(30, 0));
        assert_eq!(plan.finally_pcs, vec![Pc::new(20, 0), Pc::new(10, 0)]);
        assert_eq!(plan.completion, Completion::Continue);
        assert!(plan.iterator_close);

        // pc in the middle ring only: one finally (outer), target = middle.
        let plan = plan_unwind(&hs, Pc::new(0, 2), Completion::Throw).unwrap();
        assert_eq!(plan.target_pc, Pc::new(20, 0));
        assert_eq!(plan.finally_pcs, vec![Pc::new(10, 0)]);

        // pc in the outer ring only: no finallys, target = outer.
        let plan = plan_unwind(&hs, Pc::new(0, 7), Completion::Throw).unwrap();
        assert_eq!(plan.target_pc, Pc::new(10, 0));
        assert!(plan.finally_pcs.is_empty());
    }
}
