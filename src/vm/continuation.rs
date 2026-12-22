//! VM Continuation Model — C1 Callback-Return Protocol Extension
//!
//! Extends the continuation model with callback return state handling.
//! Provides precise continuation reconstruction for generic ↔ Metal transfers
//! at callback boundaries.

use crate::reference::interpreter::Value;
use crate::vm::frame::VmFrame;
use crate::vm::callback::{CallbackContext, CallbackResult, DeoptReason, Dependency, DependencyKind};
use crate::vm::bytecode::Pc;
use crate::ir::pcssa::edge::TransferPhase;
use crate::ir::pcssa::ids::ValueId;
use crate::ir::pcssa::effects::EffectSummary;
use std::collections::BTreeMap;

/// State captured at a callback call site for precise resumption.
#[derive(Debug, Clone)]
pub struct CallbackReturnState {
    /// The callback context (kind, receiver, args, dependencies)
    pub context: CallbackContext,
    /// The bytecode PC to resume at after callback returns
    pub resume_pc: Pc,
    /// The transfer phase at the call site
    pub resume_phase: TransferPhase,
    /// Live VM register values at the call site (for reconstruction)
    pub live_regs: BTreeMap<u32, Value>,
    /// Live environment slots at the call site
    pub live_slots: BTreeMap<crate::vm::frame::SlotId, Value>,
    /// Pending exception at the call site (if any)
    pub pending_exception: Option<Value>,
    /// Current lexical environment at the call site
    pub current_env: crate::vm::frame::EnvId,
}

/// Result of resuming after a callback.
#[derive(Debug, Clone, PartialEq)]
pub enum ResumeResult {
    /// Resumed successfully, continue at bytecode PC
    Continue,
    /// Deoptimization required — assumption invalidated
    Deopt(DeoptReason),
    /// Exception thrown during callback
    Exception(Value),
}

/// Resume execution after a callback returns.
/// 
/// This function:
/// 1. Rechecks all declared dependencies
/// 2. If all valid, restores frame state and continues at resume_pc
/// 3. If any invalid, triggers deopt to VM with reason
/// 4. If exception, propagates exception
pub fn resume_after_callback(
    frame: &mut VmFrame,
    callback_result: CallbackResult,
    deps: &[Dependency],
) -> ResumeResult {
    resume_after_callback_into(frame,callback_result,deps,0)
}

/// C1 callback-return protocol with an explicit result destination.
/// Caller records the exact bytecode resume phase separately.
pub fn resume_after_callback_into(
    frame: &mut VmFrame,
    callback_result: CallbackResult,
    deps: &[Dependency],
    destination: crate::vm::opcodes::Reg,
) -> ResumeResult {
    match callback_result {
        CallbackResult::Success(value) => {
            // Recheck point 1 (C1 spec §3): normal return from callback —
            // recheck every dependency the callback may have invalidated.
            match recheck_at_point(RecheckPoint::NormalReturn, frame, deps) {
                Ok(()) => {
                    // All assumptions valid — write result to destination register
                    // The destination register is encoded in the callback context
                    // For now, we assume it's in a known register (e.g., reg 0)
                    // In practice, this comes from the bytecode instruction
                    if validate_resume_frame(frame).is_err()
                        || !frame.set_reg(destination,value)
                    {
                        return ResumeResult::Deopt(DeoptReason::AssumptionInvalidated);
                    }
                    ResumeResult::Continue
                }
                Err(reason) => ResumeResult::Deopt(reason),
            }
        }
        CallbackResult::Exception(exn) => {
            // Recheck point 2 (C1 spec §3): exceptional unwind from callback —
            // same rechecks as normal return plus handler-frame validity. If
            // the frame cannot carry the exception, deopt to the generic path
            // instead of propagating through a corrupt frame.
            match recheck_at_point(RecheckPoint::ExceptionalUnwind, frame, deps) {
                Ok(()) => ResumeResult::Exception(exn),
                Err(reason) => ResumeResult::Deopt(reason),
            }
        }
        CallbackResult::Deopt(reason) => ResumeResult::Deopt(reason),
    }
}

/// Deoptimize from native code to VM at a callback return.
/// 
/// Reconstructs the full VM frame state from the native continuation
/// and transfers control to the VM interpreter.
pub fn deopt_to_vm(
    native_state: NativeCallbackState,
    reason: DeoptReason,
) -> VmFrame {
    // Reconstruct VM frame from native state
    // This is the inverse of the native code's state packing at the call site
    
    let mut frame = native_state.vm_frame;
    
    // Restore PC to the callback return point
    frame.set_pc(native_state.resume_pc);
    
    // Restore register values from native locations
    for (reg_idx, value) in native_state.live_regs {
        if let Some(reg_slot) = frame.regs.get_mut(reg_idx as usize) {
            *reg_slot = value;
        }
    }
    
    // Restore environment slots (bounds-checked — a malformed continuation
    // must never abort the process; out-of-range slots are dropped).
    for (slot_id, value) in native_state.live_slots {
        if let Some(slot) = frame.slots.get_mut(slot_id.0 as usize) {
            *slot = value;
        }
    }
    
    // Restore current environment
    frame.env = native_state.current_env;
    
    // Set pending exception if any
    // (The interpreter will handle it on next dispatch)
    
    frame
}

/// Native callback state — the machine-state view at a callback call site.
/// This is what the native code packs before calling the callback runtime.
#[derive(Debug, Clone, serde::Serialize)]
pub struct NativeCallbackState {
    /// The logical VM frame at the call site
    pub vm_frame: VmFrame,
    /// Bytecode PC to resume at
    pub resume_pc: Pc,
    /// Transfer phase at call site
    pub resume_phase: TransferPhase,
    /// Live register values (machine locations → values)
    pub live_regs: BTreeMap<u32, Value>,
    /// Live stack slot values
    pub live_slots: BTreeMap<crate::vm::frame::SlotId, Value>,
    /// Current lexical environment
    pub current_env: crate::vm::frame::EnvId,
    /// Pending exception (if any)
    pub pending_exception: Option<Value>,
    /// Dependencies to recheck on return
    pub dependencies: Vec<Dependency>,
}

/// Build the native callback state from a VM frame at a call site.
/// Called by the native code generator to emit the state packing.
pub fn build_native_callback_state(
    frame: &VmFrame,
    resume_pc: Pc,
    resume_phase: TransferPhase,
    dependencies: Vec<Dependency>,
) -> NativeCallbackState {
    // Collect live register values
    let mut live_regs = BTreeMap::new();
    for (idx, value) in frame.regs.iter().enumerate() {
        if !matches!(value, Value::Undefined) {
            live_regs.insert(idx as u32, value.clone());
        }
    }
    
    // Collect live environment slots
    let mut live_slots = BTreeMap::new();
    for (idx, value) in frame.slots.iter().enumerate() {
        if !matches!(value, Value::Undefined) {
            live_slots.insert(crate::vm::frame::SlotId(idx as u32), value.clone());
        }
    }
    
    NativeCallbackState {
        vm_frame: frame.clone(),
        resume_pc,
        resume_phase,
        live_regs,
        live_slots,
        current_env: frame.env,
        pending_exception: None, // Would be set if there's a pending exception
        dependencies,
    }
}

/// Checked post-callback native to verified-bytecode handoff.
/// The legacy deopt_to_vm compatibility helper still returns VmFrame, but
/// this path rejects lost machine locations, unrepresentable exception state,
/// or a before-operation phase that might replay an observable callback.
pub fn try_deopt_to_vm(
    native_state: NativeCallbackState,
    reason: DeoptReason,
) -> Result<VmFrame,DeoptReason> {
    if native_state.resume_phase!=TransferPhase::AfterInstruction
        || native_state.pending_exception.is_some()
        || native_state.live_regs.keys().any(|i|(*i as usize)>=native_state.vm_frame.regs.len())
        || native_state.live_slots.keys().any(|i|(i.0 as usize)>=native_state.vm_frame.slots.len())
        || native_state.vm_frame.env_of(native_state.current_env).is_none()
    {
        return Err(DeoptReason::AssumptionInvalidated);
    }
    let frame=deopt_to_vm(native_state,reason);
    validate_resume_frame(&frame).map_err(|_|DeoptReason::AssumptionInvalidated)?;
    Ok(frame)
}

/// Recheck all assumptions after a callback returns (VM version).
/// This is the VM-side implementation of the recheck protocol.
pub fn recheck_assumptions(frame: &mut VmFrame, deps: &[Dependency]) -> Result<(), DeoptReason> {
    for dep in deps {
        match dep.kind {
            DependencyKind::NonNullGuard => {
                // Empty or unavailable register identities never prove safety.
                if dep.values.is_empty() {
                    return Err(DeoptReason::AssumptionInvalidated);
                }
                for id in &dep.values {
                    match frame.regs.get(id.0 as usize) {
                        Some(Value::Null | Value::Undefined) | None =>
                            return Err(DeoptReason::AssumptionInvalidated),
                        Some(_) => (),
                    }
                }
            }
            DependencyKind::EffectGuard => {
                // Establishment-time effect summaries say nothing about the
                // unknown guest callback that already executed.
                return Err(if dep.effect.is_observable() {
                    DeoptReason::EffectObserved
                } else {
                    DeoptReason::AssumptionInvalidated
                });
            }
            DependencyKind::ShapeGuard
            | DependencyKind::PrototypeGuard
            | DependencyKind::ArrayKindGuard
            | DependencyKind::StableBackingGuard
            | DependencyKind::InBoundsGuard
            | DependencyKind::CallTargetGuard
            | DependencyKind::WorldVersionGuard => {
                // The existing native callback state has no expected-shape,
                // prototype, backing, target or world version witness.
                // Deopt rather than pretending these facts are revalidated.
                return Err(DeoptReason::AssumptionInvalidated);
            }
        }
    }
    Ok(())
}

/// The four recheck points of the C1 callback-return protocol
/// (specs/callback_return_protocol.md §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecheckPoint {
    /// Normal return from a callback: the `Call` instruction returned
    /// (user/host code executed).
    NormalReturn,
    /// Exceptional unwind from a callback: `Throw` / catch edge taken.
    ExceptionalUnwind,
    /// Deopt exit from native: `Deopt` / `Guard` trap taken.
    DeoptExit,
    /// OSR entry to native: loop backedge taken with a native variant.
    OsrEntry,
}

/// Structural validity of a frame that is about to be resumed (normal return,
/// exceptional unwind, or deopt target). All checks are total — this never
/// aborts; any inconsistency is reported as `Err`.
pub fn validate_resume_frame(frame: &VmFrame) -> Result<(), String> {
    if frame.regs.is_empty() {
        return Err("frame has an empty register file".into());
    }
    if frame.env_of(frame.env).is_none() {
        return Err(format!("current environment {:?} missing from frame", frame.env));
    }
    // The suspended PC must round-trip through its flat u64 encoding.
    let pc = frame.pc();
    if Pc::from_u64(pc.to_u64()) != pc {
        return Err("bytecode PC does not round-trip through flat encoding".into());
    }
    Ok(())
}

/// Whether a dependency kind is loop-carried and therefore must be rechecked
/// at an OSR entry (C1 spec §3 row 4: induction variable, array backing,
/// shape guards). `EffectGuard` is a callback-return concern, not a
/// loop-carried one, so it is excluded.
pub fn is_loop_carried(kind: DependencyKind) -> bool {
    !matches!(kind, DependencyKind::EffectGuard)
}

/// Recheck dependencies at one of the four C1 recheck points.
pub fn recheck_at_point(
    point: RecheckPoint,
    frame: &mut VmFrame,
    deps: &[Dependency],
) -> Result<(), DeoptReason> {
    match point {
        RecheckPoint::NormalReturn => {
            // All dependencies consumed by the frame that are mutable by the
            // callback's effect summary.
            recheck_assumptions(frame, deps)
        }
        RecheckPoint::ExceptionalUnwind => {
            // Same as normal return, plus exception-object shape and
            // handler-frame validity.
            recheck_assumptions(frame, deps)?;
            validate_resume_frame(frame).map_err(|_| DeoptReason::AssumptionInvalidated)?;
            Ok(())
        }
        RecheckPoint::DeoptExit => {
            // Full continuation reconstruction: the frame must be a valid
            // deopt target (logical state → bytecode PC) before control
            // transfers to the VM.
            validate_resume_frame(frame).map_err(|_| DeoptReason::AssumptionInvalidated)?;
            recheck_assumptions(frame, deps)
        }
        RecheckPoint::OsrEntry => {
            // All loop-carried dependencies at the backedge.
            let carried: Vec<Dependency> = deps
                .iter()
                .filter(|d| is_loop_carried(d.kind))
                .cloned()
                .collect();
            recheck_assumptions(frame, &carried)
        }
    }
}

/// Recheck point 3 as a full operation: reconstruct the VM frame from the
/// native continuation (deopt exit) and verify the reconstruction resumes
/// exactly at the declared bytecode entry with live state restored.
pub fn recheck_deopt_exit(
    native_state: NativeCallbackState,
    reason: DeoptReason,
) -> Result<VmFrame, DeoptReason> {
    let resume_pc=native_state.resume_pc;
    let deps=native_state.dependencies.clone();
    let mut frame=try_deopt_to_vm(native_state,reason)?;
    if frame.pc()!=resume_pc{
        return Err(DeoptReason::AssumptionInvalidated);
    }
    recheck_at_point(RecheckPoint::DeoptExit,&mut frame,&deps)?;
    Ok(frame)
}

/// Recheck point 4: OSR entry to native at a loop backedge. Rechecks all
/// loop-carried dependencies; on failure the caller stays on the bytecode
/// loop (the generic path is the correctness floor — safe fallback).
pub fn osr_entry_to_native(frame: &mut VmFrame, deps: &[Dependency]) -> Result<(), DeoptReason> {
    recheck_at_point(RecheckPoint::OsrEntry, frame, deps)
}

/// Transfer phase for callback return — extends the PC-SSA transfer phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum CallbackReturnPhase {
    /// After the callback instruction, before any rechecks
    AfterCallback,
    /// After all dependency rechecks passed
    AfterRecheck,
    /// Deoptimization path — transferring to VM
    DeoptTransfer,
    /// Exception propagation path
    ExceptionTransfer,
}

impl From<CallbackReturnPhase> for TransferPhase {
    fn from(phase: CallbackReturnPhase) -> Self {
        match phase {
            CallbackReturnPhase::AfterCallback => TransferPhase::AfterInstruction,
            CallbackReturnPhase::AfterRecheck => TransferPhase::AfterInstruction,
            CallbackReturnPhase::DeoptTransfer => TransferPhase::ExceptionalCompletion,
            CallbackReturnPhase::ExceptionTransfer => TransferPhase::ExceptionalCompletion,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::interpreter::Value;
    use crate::vm::frame::{VmFrame, EnvId, SlotId};
    use crate::vm::callback::{CallbackContext, CallbackResult, DeoptReason, Dependency, DependencyKind};
    use crate::vm::bytecode::Pc;
    use crate::ir::pcssa::edge::TransferPhase;
    use crate::ir::pcssa::ids::{InstId, ValueId};
    use crate::ir::pcssa::effects::EffectSummary;
    use crate::ir::pcssa::runtime::WorldId;
    use std::collections::{BTreeMap, BTreeSet};

    fn make_test_frame() -> VmFrame {
        let mut frame = VmFrame::new(0, EnvId(0), 8);
        frame.set_reg(0, Value::Int(42));
        frame.set_reg(1, Value::Object(crate::reference::interpreter::ObjectRef(0)));
        frame.slots.push(Value::String("test".into()));
        frame
    }

    fn make_test_deps() -> Vec<Dependency> {
        vec![
            Dependency {
                kind: DependencyKind::NonNullGuard,
                inst: InstId(1),
                values: [ValueId(0)].into_iter().collect(),
                effect: EffectSummary::pure(),
            },
            Dependency {
                kind: DependencyKind::NonNullGuard,
                inst: InstId(2),
                values: [ValueId(1)].into_iter().collect(),
                effect: EffectSummary::pure(),
            },
        ]
    }

    #[test]
    fn test_native_guards_without_witnesses_deopt() {
        let kinds=[
            DependencyKind::ShapeGuard,DependencyKind::PrototypeGuard,
            DependencyKind::ArrayKindGuard,DependencyKind::StableBackingGuard,
            DependencyKind::InBoundsGuard,DependencyKind::CallTargetGuard,
            DependencyKind::WorldVersionGuard,
        ];
        let mut frame=make_test_frame();
        for kind in kinds {
            let dep=Dependency{kind,inst:InstId(50),
                values:[ValueId(1)].into_iter().collect(),
                effect:EffectSummary::pure()};
            assert_eq!(recheck_assumptions(&mut frame,&[dep.clone()]),
                       Err(DeoptReason::AssumptionInvalidated));
            assert_eq!(crate::vm::callback::recheck_assumptions(&mut frame,&[dep]),
                       Err(DeoptReason::AssumptionInvalidated));
        }
    }

    #[test]
    fn test_nonnull_missing_values_are_not_proofs() {
        let mut frame=make_test_frame();
        for values in [vec![],vec![ValueId(999)],vec![ValueId(0),ValueId(900)]] {
            let dep=Dependency{kind:DependencyKind::NonNullGuard,
                inst:InstId(51),values:values.into_iter().collect(),
                effect:EffectSummary::pure()};
            assert_eq!(recheck_assumptions(&mut frame,&[dep]),
                       Err(DeoptReason::AssumptionInvalidated));
        }
    }

    #[test]
    fn test_native_handoff_rejects_lost_locations_or_exception_phase() {
        let base=build_native_callback_state(&make_test_frame(),
            Pc::new(3,4),TransferPhase::AfterInstruction,make_test_deps());
        let mut bad=base.clone();
        bad.live_regs.insert(900,Value::Int(1));
        assert_eq!(try_deopt_to_vm(bad,DeoptReason::AssumptionInvalidated),
                   Err(DeoptReason::AssumptionInvalidated));
        let mut bad=base.clone();
        bad.live_slots.insert(SlotId(900),Value::Int(1));
        assert_eq!(try_deopt_to_vm(bad,DeoptReason::AssumptionInvalidated),
                   Err(DeoptReason::AssumptionInvalidated));
        let mut bad=base.clone();
        bad.pending_exception=Some(Value::String("x".into()));
        assert_eq!(try_deopt_to_vm(bad,DeoptReason::AssumptionInvalidated),
                   Err(DeoptReason::AssumptionInvalidated));
        let mut bad=base.clone();
        bad.resume_phase=TransferPhase::BeforeInstruction;
        assert_eq!(try_deopt_to_vm(bad,DeoptReason::AssumptionInvalidated),
                   Err(DeoptReason::AssumptionInvalidated));
        assert!(try_deopt_to_vm(base,DeoptReason::AssumptionInvalidated).is_ok());
    }

    #[test]
    fn test_native_register_map_no_u8_index_wrap() {
        let mut frame=VmFrame::new(0,EnvId(0),320);
        frame.set_reg(0,Value::Int(2));
        frame.set_reg(300,Value::Int(42));
        let state=build_native_callback_state(&frame,Pc::new(1,5),
            TransferPhase::AfterInstruction,vec![]);
        assert_eq!(state.live_regs.get(&300),Some(&Value::Int(42)));
        assert!(!state.live_regs.contains_key(&44));
        let restored=try_deopt_to_vm(state,DeoptReason::AssumptionInvalidated).unwrap();
        assert_eq!(restored.reg(300),Some(Value::Int(42)));
    }

    #[test]
    fn test_resume_exact_callback_register_and_reject_bad_destination() {
        let mut frame=make_test_frame();
        let deps=make_test_deps();
        assert_eq!(resume_after_callback_into(&mut frame,
            CallbackResult::Success(Value::Int(77)),&deps,3),
            ResumeResult::Continue);
        assert_eq!(frame.reg(0),Some(Value::Int(42)));
        assert_eq!(frame.reg(3),Some(Value::Int(77)));
        let original=frame.clone();
        assert_eq!(resume_after_callback_into(&mut frame,
            CallbackResult::Success(Value::Int(33)),&deps,100),
            ResumeResult::Deopt(DeoptReason::AssumptionInvalidated));
        assert_eq!(frame,original);
    }

    #[test]
    fn test_deopt_exit_rejects_unwitnessed_shape() {
        let mut deps=make_test_deps();
        deps.push(Dependency{kind:DependencyKind::ShapeGuard,
            inst:InstId(60),values:[ValueId(1)].into_iter().collect(),
            effect:EffectSummary::pure()});
        let state=build_native_callback_state(&make_test_frame(),
            Pc::new(2,10),TransferPhase::AfterInstruction,deps);
        assert_eq!(recheck_deopt_exit(state,DeoptReason::AssumptionInvalidated),
                   Err(DeoptReason::AssumptionInvalidated));
    }

    #[test]
    fn test_resume_after_callback_success() {
        let mut frame = make_test_frame();
        let deps = make_test_deps();
        let result = CallbackResult::Success(Value::Int(100));
        
        let resume_result = resume_after_callback(&mut frame, result, &deps);
        assert_eq!(resume_result, ResumeResult::Continue);
        // Result should be written to reg 0
        assert_eq!(frame.reg(0), Some(Value::Int(100)));
    }

    #[test]
    fn test_resume_after_callback_exception() {
        let mut frame = make_test_frame();
        let deps = make_test_deps();
        let result = CallbackResult::Exception(Value::String("error".into()));
        
        let resume_result = resume_after_callback(&mut frame, result, &deps);
        assert!(matches!(resume_result, ResumeResult::Exception(_)));
    }

    #[test]
    fn test_resume_after_callback_deopt() {
        let mut frame = make_test_frame();
        let deps = make_test_deps();
        let result = CallbackResult::Deopt(DeoptReason::AssumptionInvalidated);
        
        let resume_result = resume_after_callback(&mut frame, result, &deps);
        assert_eq!(resume_result, ResumeResult::Deopt(DeoptReason::AssumptionInvalidated));
    }

    #[test]
    fn test_build_native_callback_state() {
        let frame = make_test_frame();
        let deps = make_test_deps();
        let state = build_native_callback_state(
            &frame,
            Pc::new(1, 5),
            TransferPhase::AfterInstruction,
            deps.clone(),
        );
        
        assert_eq!(state.resume_pc, Pc::new(1, 5));
        assert_eq!(state.dependencies.len(), 2);
        assert!(state.live_regs.contains_key(&0));
        assert!(state.live_regs.contains_key(&1));
        assert!(state.live_slots.contains_key(&SlotId(0)));
    }

    #[test]
    fn test_deopt_to_vm_reconstructs_frame() {
        let frame = make_test_frame();
        let deps = make_test_deps();
        let native_state = build_native_callback_state(
            &frame,
            Pc::new(2, 10),
            TransferPhase::AfterInstruction,
            deps,
        );
        
        let reconstructed = deopt_to_vm(native_state, DeoptReason::AssumptionInvalidated);
        
        assert_eq!(reconstructed.pc(), Pc::new(2, 10));
        assert_eq!(reconstructed.reg(0), Some(Value::Int(42)));
        assert_eq!(reconstructed.reg(1), frame.reg(1));
        assert_eq!(reconstructed.env, frame.env);
    }

    #[test]
    fn test_callback_return_phase_conversion() {
        assert_eq!(
            TransferPhase::from(CallbackReturnPhase::AfterCallback),
            TransferPhase::AfterInstruction
        );
        assert_eq!(
            TransferPhase::from(CallbackReturnPhase::DeoptTransfer),
            TransferPhase::ExceptionalCompletion
        );
    }

    #[test]
    fn test_recheck_non_null_guard() {
        let mut frame = VmFrame::new(0, EnvId(0), 4);
        frame.set_reg(0, Value::Object(crate::reference::interpreter::ObjectRef(0)));
        
        let deps = vec![Dependency {
            kind: DependencyKind::NonNullGuard,
            inst: InstId(1),
            values: [ValueId(0)].into_iter().collect(),
            effect: EffectSummary::pure(),
        }];
        
        // Non-null receiver — should pass
        assert!(recheck_assumptions(&mut frame, &deps).is_ok());
        
        // Null receiver — should fail
        frame.set_reg(0, Value::Null);
        assert!(matches!(
            recheck_assumptions(&mut frame, &deps),
            Err(DeoptReason::AssumptionInvalidated)
        ));
    }

    #[test]
    fn test_recheck_effect_guard_conservative() {
        let mut frame = make_test_frame();
        let deps = vec![Dependency {
            kind: DependencyKind::EffectGuard,
            inst: InstId(1),
            values: BTreeMap::<crate::ir::pcssa::ids::ValueId, ()>::new().into_keys().collect(), // empty
            effect: EffectSummary::conversion(), // observable
        }];
        
        // Conversion is observable — conservative check fails
        assert!(matches!(
            recheck_assumptions(&mut frame, &deps),
            Err(DeoptReason::EffectObserved)
        ));
    }

    #[test]
    fn test_callback_recheck_normal_return() {
        let mut frame = make_test_frame();
        let deps = make_test_deps();
        // Normal return from callback: all deps valid → recheck passes.
        assert!(recheck_at_point(RecheckPoint::NormalReturn, &mut frame, &deps).is_ok());
        // An observable-effect dep fails the normal-return recheck.
        let mut obs = make_test_deps();
        obs.push(Dependency {
            kind: DependencyKind::EffectGuard,
            inst: InstId(9),
            values: BTreeSet::new(),
            effect: EffectSummary::conversion(),
        });
        assert!(matches!(
            recheck_at_point(RecheckPoint::NormalReturn, &mut frame, &obs),
            Err(DeoptReason::EffectObserved)
        ));
        // resume_after_callback on the normal-return edge writes the result
        // to the destination register only when the recheck passes.
        let mut frame = make_test_frame();
        let r = resume_after_callback(&mut frame, CallbackResult::Success(Value::Int(5)), &obs);
        assert!(matches!(r, ResumeResult::Deopt(DeoptReason::EffectObserved)));
    }

    #[test]
    fn test_callback_recheck_exception() {
        let mut frame = make_test_frame();
        let deps = make_test_deps();
        // Exceptional unwind on a valid handler frame → recheck passes and
        // the exception propagates.
        assert!(recheck_at_point(RecheckPoint::ExceptionalUnwind, &mut frame, &deps).is_ok());
        let mut frame = make_test_frame();
        let r = resume_after_callback(&mut frame, CallbackResult::Exception(Value::Int(1)), &deps);
        assert!(matches!(r, ResumeResult::Exception(Value::Int(1))));
        // Exceptional unwind on an invalid handler frame (empty register
        // file) → deopt instead of propagating through a corrupt frame.
        let mut bad = VmFrame::new(0, EnvId(0), 0);
        assert!(matches!(
            recheck_at_point(RecheckPoint::ExceptionalUnwind, &mut bad, &deps),
            Err(DeoptReason::AssumptionInvalidated)
        ));
        let mut bad = VmFrame::new(0, EnvId(0), 0);
        let r = resume_after_callback(&mut bad, CallbackResult::Exception(Value::Int(1)), &deps);
        assert!(matches!(r, ResumeResult::Deopt(DeoptReason::AssumptionInvalidated)));
    }

    #[test]
    fn test_callback_deopt_exit() {
        let frame = make_test_frame();
        let deps = make_test_deps();
        let native_state = build_native_callback_state(
            &frame,
            Pc::new(2, 10),
            TransferPhase::AfterInstruction,
            deps.clone(),
        );
        // Full continuation reconstruction: resumes exactly at the declared
        // bytecode entry with live registers and environment restored.
        let reconstructed =
            recheck_deopt_exit(native_state, DeoptReason::AssumptionInvalidated).unwrap();
        assert_eq!(reconstructed.pc(), Pc::new(2, 10));
        assert_eq!(reconstructed.reg(0), Some(Value::Int(42)));
        assert_eq!(reconstructed.reg(1), frame.reg(1));
        assert_eq!(reconstructed.env, frame.env);
        // DeoptExit recheck point: valid frame passes, invalid frame fails.
        let mut good = make_test_frame();
        assert!(recheck_at_point(RecheckPoint::DeoptExit, &mut good, &deps).is_ok());
        let mut bad = VmFrame::new(0, EnvId(0), 0);
        assert!(matches!(
            recheck_at_point(RecheckPoint::DeoptExit, &mut bad, &deps),
            Err(DeoptReason::AssumptionInvalidated)
        ));
    }

    #[test]
    fn test_osr_entry_recheck_loop_carried() {
        let mut frame = make_test_frame();
        // Locally checkable non-null dependencies pass on a valid frame.
        let deps = make_test_deps();
        assert!(osr_entry_to_native(&mut frame, &deps).is_ok());
        // An EffectGuard dep is not loop-carried: skipped at the OSR entry...
        let mut with_effect = make_test_deps();
        with_effect.push(Dependency {
            kind: DependencyKind::EffectGuard,
            inst: InstId(9),
            values: BTreeSet::new(),
            effect: EffectSummary::conversion(),
        });
        assert!(osr_entry_to_native(&mut frame, &with_effect).is_ok());
        // ...but a failing loop-carried dep (non-null guard on a null
        // receiver) fails the OSR entry recheck.
        let mut null_frame = VmFrame::new(0, EnvId(0), 4);
        null_frame.set_reg(1, Value::Null);
        assert!(matches!(
            osr_entry_to_native(&mut null_frame, &deps),
            Err(DeoptReason::AssumptionInvalidated)
        ));
    }
}