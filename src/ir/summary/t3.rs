//! T3 interprocedural inputs — call graph, intrinsic identity, inlining
//! profiles, and the callee-effect contract (BASELINE.md Phase 7.3,
//! FINAL.md §7 T3).
//!
//! T3 (call-target specialization) is a *whole-program* package: a direct
//! call, a devirtualization, an inlining or an intrinsic lowering is only
//! proven when the closed-world call graph says no other target can exist.
//! The data structures here are the serde-plain inputs that proof needs:
//!
//! * [`CallGraph`] — every call edge, bound to the world hash it was built
//!   against (F6: content identity, never a process-local pointer). A world
//!   that has since gained code (`eval`, `Function`, dynamic import) is not
//!   closed, and no T3 establishment runs against it.
//! * [`IntrinsicId`] — the closed table of builtin identities whose exact
//!   semantics a raw op reproduces verbatim. A builtin outside the table is
//!   never lowered (invariant 14: no unsupported feature is approximated).
//! * [`T3Profile`] — execution counts that *select* which proven candidates
//!   receive the inlining budget. Invariant 5: a profile is not a proof; it
//!   can never establish a call target or erase a guard.
//! * [`check_callee_contract`] — the consistency rule a callee's
//!   [`FunctionSummary`] effect fields must satisfy before they may license
//!   a call-effect refinement: reentrancy, exception and suspension are part
//!   of the summary, and a summary that hides one of them is rejected (F3).

use crate::ir::facts::grammar::FuncId;
use crate::ir::pcssa::ids::InstId;
use crate::ir::summary::serialize::FunctionSummary;
use crate::ir::summary::world::{MutationKind, WorldState};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Whole-program call graph — the closed-world analysis input of T3.
///
/// `built_against` is the world hash the edges were computed from; a graph is
/// only usable while the current [`WorldState`] still matches it *and* has
/// gained no code since (see [`CallGraph::is_closed`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallGraph {
    /// World content hash the graph was built against (F6).
    pub built_against: [u8; 32],
    /// caller → the callees it may call. `BTreeMap`/`BTreeSet` so the
    /// serialized form — and therefore the artifact hash — is deterministic.
    pub edges: BTreeMap<FuncId, BTreeSet<FuncId>>,
}

impl CallGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one call edge.
    pub fn add_edge(&mut self, caller: FuncId, callee: FuncId) {
        self.edges.entry(caller).or_default().insert(callee);
    }

    /// The callees of `f`, in deterministic id order.
    pub fn callees(&self, f: FuncId) -> impl Iterator<Item = FuncId> + '_ {
        self.edges.get(&f).into_iter().flatten().copied()
    }

    /// Is the graph still a sound basis for whole-program reasoning?
    ///
    /// Closed means: built against this exact world (same content hash) and
    /// the world has gained no code since — `eval`, the `Function`
    /// constructor and dynamic import are classified as [`MutationKind::Code`]
    /// precisely because they can introduce call edges the graph never saw.
    /// A non-closed world rejects every T3 establishment; the generic path
    /// stays the correctness floor.
    pub fn is_closed(&self, state: &WorldState) -> bool {
        state.world_hash == self.built_against && !state.mutations.contains(&MutationKind::Code)
    }
}

/// Exact runtime identity of a lowerable builtin (T3 intrinsic lowering).
///
/// The table is closed and total over its own variants: `from_name` accepts
/// exactly the names `name` returns, and nothing else is ever lowered. Every
/// entry is a pure numeric function whose semantics do not depend on `this`
/// and whose result is exactly the IEEE-754 operation of the same name — so
/// lowering preserves strict-FP semantics (C5) without reassociation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum IntrinsicId {
    /// `Math.sqrt` → `llvm.sqrt.f64` (exactly rounded per IEEE-754).
    MathSqrt,
    /// `Math.abs` → f64 sign-bit clear.
    MathAbs,
    /// `Math.floor` → `llvm.floor.f64`.
    MathFloor,
    /// `Math.ceil` → `llvm.ceil.f64`.
    MathCeil,
    /// `Math.trunc` → `llvm.trunc.f64`.
    MathTrunc,
}

/// The closed intrinsic table, in declaration order.
pub const INTRINSIC_TABLE: &[IntrinsicId] = &[
    IntrinsicId::MathSqrt,
    IntrinsicId::MathAbs,
    IntrinsicId::MathFloor,
    IntrinsicId::MathCeil,
    IntrinsicId::MathTrunc,
];

impl IntrinsicId {
    /// The exact runtime identity name (the `Math.<name>` binding).
    pub fn name(self) -> &'static str {
        match self {
            IntrinsicId::MathSqrt => "Math.sqrt",
            IntrinsicId::MathAbs => "Math.abs",
            IntrinsicId::MathFloor => "Math.floor",
            IntrinsicId::MathCeil => "Math.ceil",
            IntrinsicId::MathTrunc => "Math.trunc",
        }
    }

    /// Look up an identity by name. `None` for anything outside the table —
    /// the caller must treat that as "not lowerable", never as a guess.
    pub fn from_name(name: &str) -> Option<Self> {
        INTRINSIC_TABLE.iter().copied().find(|i| i.name() == name)
    }

    /// Is `id` in the approved table? Total by construction; kept explicit so
    /// the verifier can re-check membership instead of trusting the variant.
    pub fn is_approved(id: IntrinsicId) -> bool {
        INTRINSIC_TABLE.contains(&id)
    }

    /// Arity of the lowered raw op (every table entry is unary today).
    pub fn arity(self) -> usize {
        1
    }

    /// The raw operation family the terminal lowers to — documentation for
    /// the JX-MSSA/LLVM lowering; the planner never emits machine code.
    pub fn raw_op(self) -> &'static str {
        match self {
            IntrinsicId::MathSqrt => "raw.sqrt.f64",
            IntrinsicId::MathAbs => "raw.abs.f64",
            IntrinsicId::MathFloor => "raw.floor.f64",
            IntrinsicId::MathCeil => "raw.ceil.f64",
            IntrinsicId::MathTrunc => "raw.trunc.f64",
        }
    }
}

/// Profile-selected inlining candidates (invariant 5: profiles are not
/// proofs).
///
/// The counts order which *already proven* candidates receive the inlining
/// budget first. A profile entry can never make a call target proven, never
/// erases a guard, and never widens a budget — a hot call site with no
/// witnesses falls back exactly like a cold one.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct T3Profile {
    /// call-site instruction → execution count.
    pub hot_sites: BTreeMap<InstId, u64>,
}

impl T3Profile {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record an execution count for one call site.
    pub fn observe(&mut self, inst: InstId, count: u64) {
        self.hot_sites.insert(inst, count);
    }

    /// The recorded count for `inst` (0 when never observed).
    pub fn count(&self, inst: InstId) -> u64 {
        self.hot_sites.get(&inst).copied().unwrap_or(0)
    }
}

/// Why a callee summary cannot license a call-effect refinement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalleeContractError {
    /// The summary claims the callee may call user code but cannot re-enter.
    /// User code is arbitrary JS: it can re-enter anything (finding F1), so
    /// the summary is internally inconsistent and is rejected rather than
    /// trusted.
    UserCodeWithoutReentry,
    /// The summary claims the callee may suspend (await/yield) without being
    /// able to call user code. Suspension always runs continuations, which
    /// are user code; the claim is inconsistent.
    SuspendWithoutUserCode,
    /// The summary was never bound to a unit (`bytecode_hash` all zero): it
    /// cannot be matched against a package (F6), so it proves nothing.
    UnboundSummary,
}

/// Check that `s`'s effect fields are internally consistent before T3 uses
/// them to refine a call's effects.
///
/// This is the "effect summary must include reentrancy / exception /
/// suspension" rule of FINAL.md §2.3 made executable: the three fields are
/// carried by [`crate::ir::pcssa::effects::EffectSummary`] inside the
/// summary, and a summary that under-declares them would let a direct call
/// drop an effect the callee actually has (F3).
pub fn check_callee_contract(s: &FunctionSummary) -> Result<(), CalleeContractError> {
    if s.bytecode_hash == [0u8; 32] {
        return Err(CalleeContractError::UnboundSummary);
    }
    if s.effects.may_call_user_code && !s.effects.may_reenter {
        return Err(CalleeContractError::UserCodeWithoutReentry);
    }
    if s.effects.may_suspend && !s.effects.may_call_user_code {
        return Err(CalleeContractError::SuspendWithoutUserCode);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::effects::EffectSummary;

    fn fid(n: u32) -> FuncId {
        FuncId(n)
    }

    fn summary(name: &str, hash: u8, effects: EffectSummary) -> FunctionSummary {
        FunctionSummary {
            func_id: fid(1),
            name: name.to_string(),
            param_types: Vec::new(),
            return_type: crate::ir::types::Type::JxValue,
            effects,
            facts: Vec::new(),
            bytecode_hash: [hash; 32],
            summary_hash: [0u8; 32],
        }
    }

    fn pure_world() -> WorldState {
        WorldState {
            version: 1,
            world_hash: [7u8; 32],
            mutations: BTreeSet::new(),
        }
    }

    #[test]
    fn call_graph_is_closed_only_against_its_own_world() {
        let mut g = CallGraph::new();
        g.built_against = [7u8; 32];
        g.add_edge(fid(0), fid(1));
        assert!(g.is_closed(&pure_world()));
        assert_eq!(g.callees(fid(0)).collect::<Vec<_>>(), vec![fid(1)]);

        let other = WorldState {
            world_hash: [9u8; 32],
            ..pure_world()
        };
        assert!(!g.is_closed(&other));

        let mut coded = pure_world();
        coded.mutations.insert(MutationKind::Code);
        assert!(!g.is_closed(&coded));
    }

    #[test]
    fn intrinsic_table_is_closed_and_round_trips() {
        for id in INTRINSIC_TABLE {
            assert!(IntrinsicId::is_approved(*id));
            assert_eq!(IntrinsicId::from_name(id.name()), Some(*id));
            assert_eq!(id.arity(), 1);
        }
        assert_eq!(IntrinsicId::from_name("Math.hypot"), None);
        assert_eq!(IntrinsicId::from_name("Array.prototype.push"), None);
    }

    #[test]
    fn profile_selects_but_never_proves() {
        let mut p = T3Profile::new();
        p.observe(InstId(3), 10);
        p.observe(InstId(4), 2);
        assert_eq!(p.count(InstId(3)), 10);
        assert_eq!(p.count(InstId(9)), 0);
    }

    #[test]
    fn callee_contract_rejects_hidden_reentrancy_and_suspension() {
        let mut lying = EffectSummary::pure();
        lying.may_call_user_code = true; // but may_reenter stays false
        assert_eq!(
            check_callee_contract(&summary("liar", 1, lying)),
            Err(CalleeContractError::UserCodeWithoutReentry)
        );

        let mut suspending = EffectSummary::pure();
        suspending.may_suspend = true; // but may_call_user_code stays false
        assert_eq!(
            check_callee_contract(&summary("liar", 1, suspending)),
            Err(CalleeContractError::SuspendWithoutUserCode)
        );

        let unbound = summary("ghost", 0, EffectSummary::pure());
        assert_eq!(
            check_callee_contract(&unbound),
            Err(CalleeContractError::UnboundSummary)
        );

        let honest = summary("honest", 1, EffectSummary::pure());
        assert_eq!(check_callee_contract(&honest), Ok(()));

        // A callee that may call user code AND declares reentrancy is fine.
        let mut reentrant = EffectSummary::pure();
        reentrant.may_call_user_code = true;
        reentrant.may_reenter = true;
        assert_eq!(check_callee_contract(&summary("cb", 1, reentrant)), Ok(()));
    }
}