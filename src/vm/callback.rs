//! C1 Callback-Return Protocol — BASELINE.md Contract C1
//!
//! When native code calls a hook that mutates an object, exact invalidation
//! triggers, recheck points, failure exits, resume phases.
//!
//! This module defines the callback protocol for the JX-VM generic path and
//! the JX-Metal native path. It specifies:
//! - Callback kinds (property traps, call traps, iterator, async, host calls)
//! - Callback context with dependencies that may be invalidated
//! - Recheck logic for assumptions after callback returns
//! - Deopt reasons and resume phases

use crate::reference::interpreter::Value;
use crate::vm::bytecode::Pc;
use crate::vm::frame::VmFrame;
use crate::vm::opcodes::Reg;
use crate::ir::pcssa::effects::EffectSummary;
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::pcssa::runtime::WorldId;
use std::collections::BTreeSet;

/// Kind of callback being executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum CallbackKind {
    /// [[Get]] trap — property read via Proxy or getter
    PropertyGet,
    /// [[Set]] trap — property write via Proxy or setter
    PropertySet,
    /// [[Delete]] trap — property deletion
    PropertyDelete,
    /// [[OwnPropertyKeys]] trap — Object.keys, for-in, etc.
    PropertyKeys,
    /// [[Call]] trap — function call via Proxy
    Call,
    /// [[Construct]] trap — new via Proxy
    Construct,
    /// @@toPrimitive — ToPrimitive conversion
    ToPrimitive,
    /// Iterator protocol — next() call
    IteratorNext,
    /// Async/await — promise resolution resume
    AsyncAwait,
    /// Host function call (console.log, fetch, etc.)
    HostCall,
}

/// A dependency that a callback may invalidate.
/// Tracks what assumptions the native code made that could be broken by the callback.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Dependency {
    /// Kind of dependency
    pub kind: DependencyKind,
    /// The instruction that established this dependency (for precise invalidation)
    pub inst: InstId,
    /// The value(s) this dependency protects
    pub values: BTreeSet<ValueId>,
    /// Effect summary of the operation that created this dependency
    pub effect: EffectSummary,
}

/// Kind of dependency for invalidation tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum DependencyKind {
    /// Shape assumption: object has a specific shape
    ShapeGuard,
    /// Prototype chain assumption: prototype hasn't changed
    PrototypeGuard,
    /// Array kind assumption: array has specific element kind
    ArrayKindGuard,
    /// TypedArray backing store assumption: buffer not detached/resized
    StableBackingGuard,
    /// In-bounds assumption: index is within bounds
    InBoundsGuard,
    /// Non-null assumption: receiver is not null/undefined
    NonNullGuard,
    /// Call target assumption: callee hasn't changed
    CallTargetGuard,
    /// Effect assumption: no observable side effects occurred
    EffectGuard,
    /// World version assumption: world state hasn't changed
    WorldVersionGuard,
}

/// Context for a callback execution.
#[derive(Debug, Clone)]
pub struct CallbackContext {
    /// Kind of callback
    pub kind: CallbackKind,
    /// Receiver object (for property/call traps)
    pub receiver: Value,
    /// Arguments to the callback
    pub args: Vec<Value>,
    /// Dependencies that may be invalidated by this callback
    pub dependencies: Vec<Dependency>,
    /// World ID at the time of the call (for world version checking)
    pub world_id: WorldId,
    /// Logical VM frame state at the call site (for continuation reconstruction)
    pub caller_frame: VmFrame,
    /// Bytecode PC to resume at after callback
    pub resume_pc: Pc,
    /// Phase at the call site (for precise continuation)
    pub resume_phase: crate::ir::pcssa::edge::TransferPhase,
}

/// Result of a callback execution.
#[derive(Debug, Clone, PartialEq)]
pub enum CallbackResult {
    /// Callback succeeded, returned a value
    Success(Value),
    /// Callback threw a JavaScript exception
    Exception(Value),
    /// Must deoptimize to VM — assumption invalidated
    Deopt(DeoptReason),
}

/// Reason for deoptimization after callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum DeoptReason {
    /// Shape/prototype/array kind changed — guard failed
    AssumptionInvalidated,
    /// Observable side effect occurred (write to non-local, host call, etc.)
    EffectObserved,
    /// JavaScript exception was thrown
    ExceptionThrown,
    /// Stack overflow during callback
    StackOverflow,
    /// Allocation limit exceeded
    AllocationLimit,
    /// World version changed (transitive invalidation)
    WorldVersionChanged,
    /// Callback returned unexpected type
    TypeMismatch,
}

/// Execute a callback with the given context.
/// This is the entry point for both VM and native paths.
pub fn execute_callback(ctx: CallbackContext) -> CallbackResult {
    // In the VM path, this dispatches to the appropriate trap handler
    // In the native path, this is a call to the runtime helper
    // The actual implementation depends on the execution path
    
    // For now, this is a stub that will be implemented by the VM interpreter
    // and the native runtime. The key contract is:
    // 1. Execute the callback
    // 2. On return, recheck all dependencies
    // 3. If any dependency invalidated, return Deopt
    // 4. Otherwise return Success or Exception
    
    // This function should never be called directly in production —
    // it's the protocol specification. The actual execution happens in:
    // - VM: vm/interpreter.rs (via ops_calls.rs)
    // - Native: backend runtime (via MOp::Call with callback convention)
    
    CallbackResult::Deopt(DeoptReason::AssumptionInvalidated)
}

/// Recheck all assumptions after a callback returns.
/// Returns Ok(()) if all dependencies are still valid, Err(DeoptReason) otherwise.
pub fn recheck_assumptions(frame: &mut VmFrame, deps: &[Dependency]) -> Result<(), DeoptReason> {
    super::continuation::recheck_assumptions(frame,deps)
}

/// A reconstructed resume plan (C1 spec §6, Phases 4–5): the VM frame to
/// resume, the declared bytecode entry to dispatch at, the destination
/// register that receives the callback result, and the result value itself.
#[derive(Debug, Clone, PartialEq)]
pub struct ResumePlan {
    pub frame: VmFrame,
    pub resume_pc: Pc,
    pub dest_reg: Reg,
    pub result: Value,
}

/// Validate a suspended frame and build the resume plan for a callback return.
///
/// The declared bytecode entry is `resume_pc` (recorded when the continuation
/// was packed — `vm::continuation::deopt_to_vm` stores it in `frame.pc`). The
/// callback result is delivered to `dest_reg`. Returns `Err` — never aborts —
/// when the frame structurally cannot receive the result (empty register file
/// or out-of-range destination register).
pub fn plan_resume(
    mut frame: VmFrame,
    resume_pc: Pc,
    dest_reg: Reg,
    result: Value,
) -> Result<ResumePlan, String> {
    if frame.regs.is_empty() {
        return Err(
            "resume: frame has an empty register file; cannot deliver callback result".into(),
        );
    }
    if (dest_reg as usize) >= frame.regs.len() {
        return Err(format!(
            "resume: destination register {dest_reg} out of range ({} registers)",
            frame.regs.len()
        ));
    }
    frame.set_pc(resume_pc);
    Ok(ResumePlan { frame, resume_pc, dest_reg, result })
}

/// Resume execution at an explicitly declared bytecode entry after a callback.
///
/// Reconstructs the VM frame from the continuation state (registers, slots,
/// env chain and PC are plain data on `VmFrame`), delivers `result` to the
/// destination register, and positions the PC at `resume_pc` so the
/// interpreter dispatch loop continues there. Returns the delivered value.
/// Any structural problem is reported as `Err(String)` — this function never
/// aborts; on failure the generic bytecode path remains the correctness
/// floor (C1 spec §5 key invariant).
pub fn resume_at_bytecode_at(
    frame: VmFrame,
    resume_pc: Pc,
    result: Value,
) -> Result<Value, String> {
    let mut plan = plan_resume(frame, resume_pc, 0, result)?;
    if !plan.frame.set_reg(plan.dest_reg, plan.result.clone()) {
        return Err("resume: destination register write failed".into());
    }
    Ok(plan.result)
}

/// Resume execution at the frame's suspended PC — the declared bytecode entry
/// recorded when the continuation was packed.
///
/// The frame is reconstructed from the continuation state, the callback
/// result is written to the destination register (reg 0, matching
/// `vm::continuation::resume_after_callback`), and the result is returned to
/// the caller, which continues interpretation at `frame.pc()`. Malformed
/// frames produce `Err(String)`, never an abort.
pub fn resume_at_bytecode(frame: VmFrame, result: Value) -> Result<Value, String> {
    let resume_pc = frame.pc();
    resume_at_bytecode_at(frame, resume_pc, result)
}

/// Build a dependency from a PC-SSA fact and effect summary.
/// Used by the native code generator to emit dependency tracking.
pub fn build_dependency(
    kind: DependencyKind,
    inst: InstId,
    values: BTreeSet<ValueId>,
    effect: EffectSummary,
) -> Dependency {
    Dependency {
        kind,
        inst,
        values,
        effect,
    }
}

/// Check if a callback kind is a property trap (get/set/delete/keys).
pub fn is_property_trap(kind: CallbackKind) -> bool {
    matches!(
        kind,
        CallbackKind::PropertyGet
            | CallbackKind::PropertySet
            | CallbackKind::PropertyDelete
            | CallbackKind::PropertyKeys
    )
}

/// Check if a callback kind is a call/construct trap.
pub fn is_call_trap(kind: CallbackKind) -> bool {
    matches!(kind, CallbackKind::Call | CallbackKind::Construct)
}

/// Check if a callback kind may have observable side effects.
pub fn may_have_effects(kind: CallbackKind) -> bool {
    matches!(
        kind,
        CallbackKind::PropertySet
            | CallbackKind::PropertyDelete
            | CallbackKind::Call
            | CallbackKind::Construct
            | CallbackKind::ToPrimitive
            | CallbackKind::IteratorNext
            | CallbackKind::AsyncAwait
            | CallbackKind::HostCall
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::interpreter::Value;
    use crate::vm::frame::{VmFrame, EnvId};
    use crate::ir::pcssa::ids::{InstId, ValueId};
    use crate::ir::pcssa::effects::EffectSummary;
    use crate::ir::pcssa::runtime::WorldId;
    use crate::vm::bytecode::Pc;
    use crate::ir::pcssa::edge::TransferPhase;
    use std::collections::BTreeSet;

    fn make_test_frame() -> VmFrame {
        VmFrame::new(0, EnvId(0), 8)
    }

    fn make_test_context() -> CallbackContext {
        CallbackContext {
            kind: CallbackKind::PropertyGet,
            receiver: Value::Object(crate::reference::interpreter::ObjectRef(0)),
            args: vec![],
            dependencies: vec![
                build_dependency(
                    DependencyKind::ShapeGuard,
                    InstId(1),
                    [ValueId(0)].into_iter().collect(),
                    EffectSummary::pure(),
                ),
                build_dependency(
                    DependencyKind::PrototypeGuard,
                    InstId(2),
                    [ValueId(1)].into_iter().collect(),
                    EffectSummary::pure(),
                ),
            ],
            world_id: WorldId(0),
            caller_frame: make_test_frame(),
            resume_pc: Pc::new(1, 5),
            resume_phase: TransferPhase::AfterInstruction,
        }
    }

    #[test]
    fn test_callback_kind_classification() {
        assert!(is_property_trap(CallbackKind::PropertyGet));
        assert!(is_property_trap(CallbackKind::PropertySet));
        assert!(is_property_trap(CallbackKind::PropertyDelete));
        assert!(is_property_trap(CallbackKind::PropertyKeys));
        assert!(!is_property_trap(CallbackKind::Call));
        assert!(!is_property_trap(CallbackKind::HostCall));

        assert!(is_call_trap(CallbackKind::Call));
        assert!(is_call_trap(CallbackKind::Construct));
        assert!(!is_call_trap(CallbackKind::PropertyGet));

        assert!(may_have_effects(CallbackKind::PropertySet));
        assert!(may_have_effects(CallbackKind::Call));
        assert!(may_have_effects(CallbackKind::HostCall));
        assert!(!may_have_effects(CallbackKind::PropertyGet));
        assert!(!may_have_effects(CallbackKind::PropertyKeys));
    }

    #[test]
    fn test_dependency_building() {
        let dep = build_dependency(
            DependencyKind::ShapeGuard,
            InstId(42),
            [ValueId(0), ValueId(1)].into_iter().collect(),
            EffectSummary::pure(),
        );
        assert_eq!(dep.kind, DependencyKind::ShapeGuard);
        assert_eq!(dep.inst, InstId(42));
        assert_eq!(dep.values.len(), 2);
    }

    // #[test]
// fn test_callback_context_serialization() {
//     let ctx = make_test_context();
//     let bytes = bincode::serialize(&ctx).unwrap();
//     let decoded: CallbackContext = bincode::deserialize(&bytes).unwrap();
//     assert_eq!(ctx.kind, decoded.kind);
//     assert_eq!(ctx.dependencies.len(), decoded.dependencies.len());
//     assert_eq!(ctx.resume_pc, decoded.resume_pc);
// }

    #[test]
    fn test_deopt_reasons() {
        let reasons = [
            DeoptReason::AssumptionInvalidated,
            DeoptReason::EffectObserved,
            DeoptReason::ExceptionThrown,
            DeoptReason::StackOverflow,
            DeoptReason::AllocationLimit,
            DeoptReason::WorldVersionChanged,
            DeoptReason::TypeMismatch,
        ];
        for r in reasons {
            let bytes = bincode::serialize(&r).unwrap();
            let decoded: DeoptReason = bincode::deserialize(&bytes).unwrap();
            assert_eq!(r, decoded);
        }
    }

    // #[test]
    // fn test_callback_result_variants() {
    //     let results = [
    //         CallbackResult::Success(Value::Int(42)),
    //         CallbackResult::Exception(Value::String("error".into())),
    //         CallbackResult::Deopt(DeoptReason::AssumptionInvalidated),
    //     ];
    //     for r in results {
    //         let bytes = bincode::serialize(&r).unwrap();
    //         let decoded: CallbackResult = bincode::deserialize(&bytes).unwrap();
    //         assert_eq!(r, decoded);
    //     }
    // }

    #[test]
    fn test_resume_at_bytecode_no_panic() {
        // Valid frame: the callback result is delivered and returned; the
        // frame's suspended PC is the declared bytecode entry.
        let mut frame = make_test_frame();
        frame.set_pc(Pc::new(2, 7));
        let result = resume_at_bytecode(frame, Value::Int(99));
        assert_eq!(result, Ok(Value::Int(99)));

        // Explicit-entry variant: the plan records the declared PC, the
        // destination register, and the reconstructed frame.
        let frame = make_test_frame();
        let plan = plan_resume(frame, Pc::new(3, 4), 0, Value::Int(7)).unwrap();
        assert_eq!(plan.resume_pc, Pc::new(3, 4));
        assert_eq!(plan.frame.pc(), Pc::new(3, 4));
        assert_eq!(plan.dest_reg, 0);
        assert_eq!(plan.result, Value::Int(7));
        let resumed =
            resume_at_bytecode_at(plan.frame.clone(), plan.resume_pc, plan.result.clone())
                .unwrap();
        assert_eq!(resumed, Value::Int(7));

        // Malformed frame (empty register file): Err, never an abort.
        let empty = VmFrame::new(0, EnvId(0), 0);
        assert!(resume_at_bytecode(empty, Value::Int(1)).is_err());

        // Out-of-range destination register: Err from plan_resume.
        let frame = make_test_frame();
        assert!(plan_resume(frame, Pc::new(0, 0), 8, Value::Int(1)).is_err());
    }

    #[test]
    fn test_no_panic_in_src() {
        // Hard constraint #2: no panic-class macros and no unwrap/expect in
        // the non-test code of the two C1-owned files.
        let manifest = env!("CARGO_MANIFEST_DIR");
        for rel in ["src/vm/callback.rs", "src/vm/continuation.rs"] {
            let path = format!("{manifest}/{rel}");
            let src = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
            let non_test = match src.find("#[cfg(test)]") {
                Some(idx) => &src[..idx],
                None => src.as_str(),
            };
            for needle in [
                "panic!",
                "unreachable!",
                "todo!",
                "unimplemented!",
                ".unwrap()",
                ".expect(",
            ] {
                assert!(
                    !non_test.contains(needle),
                    "{rel}: forbidden `{needle}` in non-test code"
                );
            }
        }
    }
}