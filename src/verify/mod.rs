// JX-IR Verification Modules
//
// This module contains:
// - Derived-pointer verifier (original verify.rs)
// - Stack map verification (C4 State Reconciliation)
// - Phase 4.4 independent per-family verifiers (BASELINE.md §4.4):
//   `ranges`, `shapes`, `alias`, `escape`, `loop_dep`, `backing` — each
//   re-checks one fact family against the IR itself instead of trusting
//   producer-supplied claims (finding F3: a valid fact is not automatically
//   a valid rewrite; the checker replays the approved rules).

pub mod alias;
pub mod backing;
pub mod escape;
pub mod loop_dep;
pub mod ranges;
pub mod shapes;
// BASELINE C2 / F3: independent re-check of the guard recipes behind
// specialized property accesses (terminal soundness, guard coverage,
// invalidation coverage, prototype-epoch currency).
pub mod property_guards;
// Finding F3/F6: independent verification of a whole-program DPS plan —
// integrity, coverage, per-op direct/helper claims, execution choices and
// per-variant dependency hashes, all re-derived from the planner's inputs.
pub mod dps;
// Finding F3: independent replay of the approved T1 numeric rewrite rules.
// `opt::t1_pass` proposes; this module re-derives the rule match, the
// witnesses on the op's real operands, the effect refinement, and the
// integer semantics — a valid fact is not automatically a valid rewrite.
pub mod t1_numeric;
// BASELINE Phase 7.3 (FINAL.md §7 T3): independent replay of the approved
// call-target rewrite rules — rule match, witnesses on the real operands,
// effect preservation, budget re-derivation, coverage (finding F3).
pub mod t3_calls;
pub mod stackmaps;
// FINAL.md §8 / BASELINE Phase 8: the second and decisive gate over SPP/UDDP
// output. SPP proposes a candidate plus evidence; this module re-derives
// every claim (witnesses, access extents/tails, memory stability, schedules,
// strict-FP, budgets) against the PC-SSA function itself. Any failure
// discards the transform and keeps the scalar/generic path.
pub mod spp;
// Separate independent byte-affine certificate replay gate (P3).
pub mod spp_affine;
pub mod spp_fill_pairs;
// DORADD Phase 1: independent verification of the explicit R/W footprint
// tables (finding F3 — a producer's footprint claim is re-derived here
// before any disjointness admission may lean on it).
pub mod doradd0;
// Contract C: independent verification of a proposed PC-SSA guard hoist.
// The producer (`ir::pcssa::hoist`) proposes moving a loop-invariant guard
// to the loop pre-header; this module re-derives dominance, effect, alias,
// invalidation, footprint, registry and epoch clauses against the function
// itself and fails closed. A hoisted guard still executes once at the
// pre-header — a move, never a discharge.
pub mod hoist;

use crate::ir::pcssa::block::{Phi, Terminator};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::ir::pcssa::value::ValueDefinition;
use std::collections::BTreeMap;

/// Read-only PC-SSA function view consumed by the Phase 4.4 per-family
/// verifiers (`ranges`/`shapes`/`alias`/`escape`/`loop_dep`/`backing`).
///
/// All maps are `BTreeMap`, so every verifier iterates in a deterministic
/// order and reports the first violation deterministically (rule 7).
#[derive(Debug, Clone)]
pub struct PcssaFunction {
    pub entry: BlockId,
    /// block → ordinary (non-φ) instruction IDs, in order.
    pub blocks: BTreeMap<BlockId, Vec<InstId>>,
    /// instruction ID → op.
    pub insts: BTreeMap<InstId, PcOp>,
    /// block → its single terminator.
    pub terminators: BTreeMap<BlockId, Terminator>,
    /// CORRECTION-C registry: every `ValueId` → its single definition kind.
    pub value_defs: BTreeMap<ValueId, ValueDefinition>,
    /// block → φ-nodes (lowered before the block's instructions).
    pub phis: BTreeMap<BlockId, Vec<Phi>>,
}

impl PcssaFunction {
    pub fn new(entry: BlockId) -> Self {
        Self {
            entry,
            blocks: BTreeMap::new(),
            insts: BTreeMap::new(),
            terminators: BTreeMap::new(),
            value_defs: BTreeMap::new(),
            phis: BTreeMap::new(),
        }
    }

    /// The op of `inst`, if present.
    pub fn op(&self, inst: InstId) -> Option<&PcOp> {
        self.insts.get(&inst)
    }

    /// The result `ValueId` of `inst`, via the CORRECTION-C registry.
    pub fn inst_result(&self, inst: InstId) -> Option<ValueId> {
        self.value_defs.iter().find_map(|(&v, d)| match d {
            ValueDefinition::Instruction(i) if *i == inst => Some(v),
            _ => None,
        })
    }

    /// The instruction IDs of `block`, in order (empty slice if unknown).
    pub fn block_insts(&self, block: BlockId) -> &[InstId] {
        self.blocks.get(&block).map(|v| v.as_slice()).unwrap_or(&[])
    }
}

// Re-export the derived-pointer verifier
pub use crate::verify::derived_pointer::*;

// Include the original derived-pointer verifier
mod derived_pointer {
    // JX-IR Derived-Pointer Verifier — Readme Part 10.2 / Part 17 invariant 4 (pass 18.5)
    //
    // A GC that moves heap objects invalidates an *interior* pointer (`&obj.field[i]`)
    // but can always re-derive an object base. So a value that is a derived pointer
    // must not be live across any op that may trigger GC — a `Call`/`TailCall`, which
    // runs arbitrary code and can move the heap. This pass proves no such pointer
    // crosses a MayGC op; `Ok(())` means the function is GC-safe on that axis.
    //
    // Liveness is over-approximated (a standard backward may-analysis) so a pointer
    // used anywhere after a call is seen as crossing it. "Derived" is kept to
    // *concrete* pointer-typed loads (see `is_pointer_ty`): widening it to the
    // "any value" tops would flag ordinary scalar code, and the pass's hard
    // contract is zero false positives on the corpus the compiler already accepts.

    use crate::ir::types::Type;
    use crate::ssa::braun::{BId, Function, Op, VReg};

    /// A derived-pointer violation found by the verifier (test T-V1).
    pub struct Violation {
        /// Block holding the offending MayGC op.
        pub block: BId,
        /// Index of the MayGC op within `block.ops`.
        pub op_index: usize,
        /// The derived pointer held live across the op.
        pub derived: VReg,
        /// Human-readable name of the op crossed ("Call"/"TailCall").
        pub across: String,
    }

    /// Is `ty` a *concrete* heap-pointer type? A load of one of these provably
    /// yields a pointer into the heap, so its result is derived. Scalars
    /// (int/float/bool/null/undefined) are not, and neither are the "any value"
    /// tops `JxValue`/`Top`: the closed-world corpus loads scalars through those
    /// constantly (a generic function's result, an untyped field), so treating them
    /// as pointers would flag ordinary code. We accept that under-approximation —
    /// a `JxValue` that is really a pointer crossing a call is missed — because the
    /// verifier's hard contract is zero false positives on the accepted corpus.
    /// (`is_object` covers the object sub-lattice including `JxValue`; `is_dynamic`
    /// covers the dynamic pointer types.)
    fn is_pointer_ty(ty: &Type) -> bool {
        (ty.is_object() && !matches!(ty, Type::JxValue)) || ty.is_dynamic()
    }

    /// Does this op produce a value that points *into* another object? A `Load`/
    /// `LoadElem` reads through a base pointer; when its result is pointer-typed the
    /// result is treated as derived (it may be interior). A scalar load is not.
    fn derived_result(op: &Op) -> bool {
        match op {
            Op::Load { ty, .. } | Op::LoadElem { ty, .. } => is_pointer_ty(ty),
            _ => false,
        }
    }

    /// Is this op a MayGC point? A call runs arbitrary code, and arbitrary code can
    /// move the heap; an interior pointer held across it cannot be re-derived.
    fn is_maygc(op: &Op) -> bool {
        matches!(op, Op::Call { .. } | Op::TailCall { .. })
    }

    /// Host helpers that only *read*: `jx_str_eq` and `jx_str_cmp` walk two
    /// NUL-terminated byte runs and answer an integer. Neither allocates, so
    /// neither can move the heap, and a derived pointer held across one is
    /// still valid when it returns — a call to one is not a MayGC point.
    fn is_gc_free_helper(fid: u32) -> bool {
        use crate::backend::x86_64::{FID_STR_CMP, FID_STR_EQ};
        fid == FID_STR_EQ || fid == FID_STR_CMP
    }

    /// Does this op call a helper that cannot move the heap? Only a direct call
    /// whose callee is a `FuncAddr` materialised in the same block qualifies:
    /// such a callee is a fixed host-helper address, resolved at compile time.
    /// A callee that arrives as a block parameter (or any other value) may be
    /// arbitrary guest code, so it stays a MayGC point — fail closed.
    fn is_gc_free_call(op: &Op, helper_fid: &[Option<u32>]) -> bool {
        match op {
            Op::Call { callee, .. } => helper_fid
                .get(callee.0 as usize)
                .copied()
                .flatten()
                .is_some_and(is_gc_free_helper),
            _ => false,
        }
    }

    /// Every VReg an op reads. A terminator's edge arguments count as reads: they
    /// are values this block hands to a successor, so they are live up to it. The
    /// extraction is exact — an over-approximated use set would inflate liveness and
    /// manufacture false violations.
    fn op_uses(op: &Op) -> Vec<VReg> {
        let mut v: Vec<VReg> = Vec::new();
        match op {
            Op::I32Add { left, right, .. }
            | Op::I32Sub { left, right, .. }
            | Op::I32Mul { left, right, .. }
            | Op::I32And { left, right }
            | Op::I32Or { left, right }
            | Op::I32Xor { left, right }
            | Op::I32Div { left, right }
            | Op::I32Mod { left, right }
            | Op::CheckedI32Add { left, right, .. }
            | Op::CheckedI32Sub { left, right, .. }
            | Op::CheckedI32Mul { left, right, .. }
            | Op::F64Add { left, right }
            | Op::F64Sub { left, right }
            | Op::F64Mul { left, right }
            | Op::F64Div { left, right }
            | Op::F64Mod { left, right }
            | Op::I32Eq { left, right }
            | Op::I32Ne { left, right }
            | Op::I32Lt { left, right }
            | Op::I32Le { left, right }
            | Op::I32Gt { left, right }
            | Op::I32Ge { left, right }
            | Op::F64Eq { left, right }
            | Op::F64Lt { left, right }
            | Op::F64Le { left, right }
            | Op::GuardBounds { index: left, length: right, .. } => {
                v.push(*left);
                v.push(*right);
            }
            Op::I32ToF64 { value: x }
            | Op::F64ToI32 { value: x }
            | Op::I32Wrap { value: x }
            | Op::I32ShlImm { value: x, .. }
            | Op::I32SarImm { value: x, .. }
            | Op::I32ShrUImm { value: x, .. }
            | Op::GuardType { value: x, .. }
            | Op::GuardShape { value: x, .. }
            | Op::GuardElemKind { value: x, .. }
            | Op::GuardNotNull { value: x, .. }
            | Op::GuardNotUndefined { value: x, .. }
            | Op::Print { value: x }
            | Op::PrintF64 { value: x }
            | Op::PrintStr { value: x }
            | Op::Return { value: x }
            | Op::ArrayLength { array: x }
            | Op::AllocArray { length: x, .. }
            | Op::OsrEntry { frame: x }
            | Op::OsrExit { frame: x }
            | Op::WithScopeGet { name: x }
            | Op::WithScopeEnter { object: x }
            | Op::ProtoMutate { object: x }
            | Op::ProxyOwnKeys { proxy: x }
            | Op::ProxyGetPrototypeOf { proxy: x }
            | Op::ProxyIsExtensible { proxy: x }
            | Op::ProxyPreventExtensions { proxy: x }
            | Op::Load { object: x, .. } => v.push(*x),
            Op::Store { object, value, .. } => {
                v.push(*object);
                v.push(*value);
            }
            Op::LoadElem { object, index, .. } => {
                v.push(*object);
                v.push(*index);
            }
            Op::StoreElem { object, index, value, .. } => {
                v.push(*object);
                v.push(*index);
                v.push(*value);
            }
            Op::Call { callee, args } | Op::TailCall { callee, args } => {
                v.push(*callee);
                v.extend(args.iter().copied());
            }
            Op::Branch { cond, then_args, else_args, .. } => {
                v.push(*cond);
                v.extend(then_args.iter().copied());
                v.extend(else_args.iter().copied());
            }
            Op::Jump { args, .. } => v.extend(args.iter().copied()),
            Op::ProxyCreate { target, handler } => {
                v.push(*target);
                v.push(*handler);
            }
            Op::ProxyGet { proxy, key, receiver } => {
                v.push(*proxy);
                v.push(*key);
                v.push(*receiver);
            }
            Op::ProxySet { proxy, key, value, receiver } => {
                v.push(*proxy);
                v.push(*key);
                v.push(*value);
                v.push(*receiver);
            }
            Op::ProxyHas { proxy, key } | Op::ProxyDelete { proxy, key } => {
                v.push(*proxy);
                v.push(*key);
            }
            Op::ProxyApply { proxy, this_arg, args } => {
                v.push(*proxy);
                v.push(*this_arg);
                v.push(*args);
            }
            Op::ProxyConstruct { proxy, args, new_target } => {
                v.push(*proxy);
                v.push(*args);
                v.push(*new_target);
            }
            Op::ProxySetPrototypeOf { proxy, proto } => {
                v.push(*proxy);
                v.push(*proto);
            }
            Op::WithScopeSet { name, value } => {
                v.push(*name);
                v.push(*value);
            }
            // Constants, FuncAddr, GlobalBase, AllocObject, Deopt, Trap and
            // WithScopeExit read no VReg.
            _ => {}
        }
        v
    }

    /// Verify that no live derived pointer crosses a MayGC op. `Ok(())` = clean.
    ///
    /// VRegs are block-local in this IR (a block's params occupy `0..params.len()`
    /// and its op `j` occupies `params.len()+j`), so every set below is indexed in
    /// the defining block's own space. Liveness is a standard backward dataflow; a
    /// value crosses an edge only as the target block's parameter, so `live_out`
    /// translates a successor's live parameters back through the terminator's
    /// argument list. Iteration is always in index order, so the reported violation
    /// is deterministic.
    pub fn verify(func: &Function) -> Result<(), Violation> {
        let blocks = func.blocks.as_slice();
        let n = blocks.len();

        // Per-block vreg-space size, plus the def / derived / use sets over it.
        let nvreg: Vec<usize> = blocks
            .iter()
            .map(|b| b.params.len() + b.ops.as_slice().len())
            .collect();
        let mut def: Vec<Vec<bool>> = Vec::with_capacity(n);
        let mut derived: Vec<Vec<bool>> = Vec::with_capacity(n);
        let mut use_: Vec<Vec<bool>> = Vec::with_capacity(n);
        // Per block: vreg → the host-helper fid a `FuncAddr` put there, so the
        // MayGC walk can tell a leaf read-only helper call from a guest call.
        let mut helper_fid: Vec<Vec<Option<u32>>> = Vec::with_capacity(n);
        for blk in blocks {
            let sz = blk.params.len() + blk.ops.as_slice().len();
            let mut d = vec![false; sz];
            let mut dv = vec![false; sz];
            let mut u = vec![false; sz];
            let mut hf = vec![None; sz];
            for i in 0..blk.params.len() {
                d[i] = true; // a parameter is defined at block entry
            }
            for (j, op) in blk.ops.as_slice().iter().enumerate() {
                let my = blk.params.len() + j;
                for r in op_uses(op) {
                    let ri = r.0 as usize;
                    if ri < sz && !d[ri] {
                        u[ri] = true; // upward-exposed use
                    }
                }
                d[my] = true; // every op occupies its index (harmless if not a value)
                if derived_result(op) {
                    dv[my] = true;
                }
                if let Op::FuncAddr { fid } = op {
                    hf[my] = Some(fid.0);
                }
            }
            def.push(d);
            derived.push(dv);
            use_.push(u);
            helper_fid.push(hf);
        }

        // Backward liveness fixpoint (greatest fixpoint of the may-equations).
        let mut live_in: Vec<Vec<bool>> = (0..n).map(|b| vec![false; nvreg[b]]).collect();
        let mut live_out: Vec<Vec<bool>> = (0..n).map(|b| vec![false; nvreg[b]]).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for b in 0..n {
                // live_out[b]: a value is live at exit if it is handed to a
                // successor whose matching parameter is live there.
                let mut lo = vec![false; nvreg[b]];
                for op in blocks[b].ops.as_slice() {
                    let edges: [(BId, &[VReg]); 2] = match op {
                        Op::Jump { target, args } => [(*target, args.as_slice()), (BId(0), &[])],
                        Op::Branch { then, then_args, else_, else_args, .. } => {
                            [(*then, then_args.as_slice()), (*else_, else_args.as_slice())]
                        }
                        _ => [(BId(0), &[]), (BId(0), &[])],
                    };
                    for (tgt, args) in edges {
                        let ti = tgt.0 as usize;
                        if ti >= n {
                            continue;
                        }
                        for (k, arg) in args.iter().enumerate() {
                            if let Some((pv, _)) = blocks[ti].params.get(k) {
                                let pi = pv.0 as usize;
                                let ai = arg.0 as usize;
                                if pi < live_in[ti].len() && live_in[ti][pi] && ai < nvreg[b] {
                                    lo[ai] = true;
                                }
                            }
                        }
                    }
                }
                // live_in[b] = use[b] ∪ (live_out[b] − def[b]).
                let mut li = use_[b].clone();
                for v in 0..nvreg[b] {
                    if lo[v] && !def[b][v] {
                        li[v] = true;
                    }
                }
                if li != live_in[b] || lo != live_out[b] {
                    live_in[b] = li;
                    live_out[b] = lo;
                    changed = true;
                }
            }
        }

        // Within-block backward walk: at each op, `live` is the set live *after* it.
        // A MayGC op with a derived pointer in that set is a violation. The check
        // runs before the op's own uses are added, so a pointer used *by* the call
        // (an argument) is not counted as crossing it — only one used afterwards.
        for b in 0..n {
            let blk = &blocks[b];
            let ops = blk.ops.as_slice();
            let mut live = live_out[b].clone();
            let mut found: Option<(usize, VReg)> = None;
            for j in (0..ops.len()).rev() {
                if is_maygc(&ops[j]) && !is_gc_free_call(&ops[j], &helper_fid[b]) {
                    for v in 0..nvreg[b] {
                        if derived[b][v] && live[v] {
                            if found.map_or(true, |(oj, _)| j < oj) {
                                found = Some((j, VReg(v as u32)));
                            }
                            break; // lowest derived vreg for this op
                        }
                    }
                }
                let my = blk.params.len() + j;
                if my < nvreg[b] {
                    live[my] = false; // kill the def
                }
                for r in op_uses(&ops[j]) {
                    let ri = r.0 as usize;
                    if ri < nvreg[b] {
                        live[ri] = true; // gen the uses
                    }
                }
            }
            if let Some((op_index, dptr)) = found {
                let across = match &ops[op_index] {
                    Op::Call { .. } => "Call".to_string(),
                    Op::TailCall { .. } => "TailCall".to_string(),
                    _ => "MayGC".to_string(),
                };
                return Err(Violation {
                    block: blk.id,
                    op_index,
                    derived: dptr,
                    across,
                });
            }
        }

        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::verify;
        use crate::ir::types::{ElemKind, Type};
        use crate::region::Region;
        use crate::ssa::braun::{BraunBuilder, BId, FId, Function, Op, VReg};

        fn i32() -> Type {
            Type::I32 { range: None }
        }
        fn i64() -> Type {
            Type::I64 { range: None }
        }

        /// A scalar field load followed by a call, with the loaded scalar read
        /// afterwards. The scalar is live across the call but is not a pointer, so
        /// the function is clean — this is the shape the whole existing corpus has.
        #[test]
        fn verify_accepts_a_clean_function() {
            let mut region = Region::new();
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(FId(1), "clean".into(), vec![("o".into(), i64())]);
            let s = b.emit(Op::Load { object: VReg(0), offset: 8, ty: i32() });
            let callee = b.emit(Op::ConstInt { value: 0, ty: i64() });
            b.emit(Op::Call { callee, args: vec![] });
            b.return_(s);
            let func = b.finish_function();
            assert!(verify(&func).is_ok());
        }

        /// A pointer-typed `LoadElem` whose result is read after a call: the derived
        /// pointer is live across the MayGC op.
        #[test]
        fn verify_rejects_a_derived_pointer_across_a_call() {
            let mut region = Region::new();
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(
                FId(1),
                "bad".into(),
                vec![
                    ("arr".into(), Type::ArrayObject(ElemKind::PackedObject)),
                    ("i".into(), i32()),
                ],
            );
            let p = b.emit(Op::LoadElem {
                object: VReg(0),
                index: VReg(1),
                offset: 0,
                ty: Type::ShapeObject(1),
            });
            let callee = b.emit(Op::ConstInt { value: 0, ty: i64() });
            b.emit(Op::Call { callee, args: vec![] });
            let _f = b.emit(Op::Load { object: p, offset: 0, ty: i32() });
            b.return_(p);
            let func = b.finish_function();
            let v = verify(&func).unwrap_err();
            assert_eq!(v.block, BId(0));
            assert_eq!(v.op_index, 2); // the Call
            assert_eq!(v.derived, p); // VReg(2), the LoadElem result
        }

        /// T-V1: the clean body passes; injecting exactly one derived-pointer-
        /// crosses-call is caught at that call and nowhere else.
        #[test]
        fn verify_single_fault_injection_is_rejected() {
            // `inject` adds a pointer-typed element load whose result is read after
            // the call — the sole difference between the clean and faulty bodies.
            fn build(region: &mut Region, inject: bool) -> Function {
                let mut b = BraunBuilder::new(region);
                b.start_function(
                    FId(1),
                    "f".into(),
                    vec![
                        ("o".into(), i64()),
                        ("arr".into(), Type::ArrayObject(ElemKind::PackedObject)),
                        ("i".into(), i32()),
                    ],
                );
                let s = b.emit(Op::Load { object: VReg(0), offset: 8, ty: i32() });
                let p = if inject {
                    Some(b.emit(Op::LoadElem {
                        object: VReg(1),
                        index: VReg(2),
                        offset: 0,
                        ty: Type::ShapeObject(1),
                    }))
                } else {
                    None
                };
                let callee = b.emit(Op::ConstInt { value: 0, ty: i64() });
                b.emit(Op::Call { callee, args: vec![] });
                let ret = match p {
                    Some(p) => b.emit(Op::Load { object: p, offset: 0, ty: i32() }),
                    None => s,
                };
                b.return_(ret);
                b.finish_function()
            }

            let mut r1 = Region::new();
            assert!(verify(&build(&mut r1, false)).is_ok(), "clean body passes");

            let mut r2 = Region::new();
            let v = verify(&build(&mut r2, true)).unwrap_err();
            assert_eq!(v.block, BId(0));
            assert_eq!(v.op_index, 3); // the Call, after the injected LoadElem
            assert_eq!(v.derived, VReg(4)); // the injected LoadElem result
        }

        /// A key string loaded out of the `for…in` key array is a derived
        /// pointer that a shape key-lookup chain holds across each `jx_str_eq`
        /// call. That helper only compares bytes, so it cannot move the heap and
        /// the body must verify; the same body with an unresolved callee (a
        /// parameter that may be guest code) is still rejected.
        #[test]
        fn verify_accepts_a_derived_pointer_across_a_str_eq_helper() {
            fn build(region: &mut Region, helper_callee: bool) -> Function {
                let mut b = BraunBuilder::new(region);
                b.start_function(
                    FId(1),
                    "key_chain".into(),
                    vec![
                        ("keys".into(), Type::ArrayObject(ElemKind::PackedObject)),
                        ("i".into(), i32()),
                        ("callee".into(), i64()),
                    ],
                );
                let key = b.emit(Op::LoadElem {
                    object: VReg(0),
                    index: VReg(1),
                    offset: 0,
                    ty: Type::Latin1String,
                });
                let callee = if helper_callee {
                    b.emit(Op::FuncAddr {
                        fid: FId(crate::backend::x86_64::FID_STR_EQ),
                    })
                } else {
                    b.emit(Op::ConstInt { value: 0, ty: i64() })
                };
                let name = b.emit(Op::ConstString { value: "a".into() });
                let _eq = b.emit(Op::Call { callee, args: vec![key, name] });
                b.return_(key);
                b.finish_function()
            }

            let mut r1 = Region::new();
            assert!(verify(&build(&mut r1, true)).is_ok(), "read-only helper is not MayGC");

            let mut r2 = Region::new();
            let v = verify(&build(&mut r2, false)).unwrap_err();
            assert_eq!(v.op_index, 3); // the Call through the unknown callee
            assert_eq!(v.derived, VReg(3)); // the key LoadElem result
        }
    }
}