//! T3 call-target specialization package — the transform core
//! (BASELINE.md Phase 7.3, FINAL.md §7 T3).
//!
//! The package covers five proof-gated rewrites of `PcOp::Call`:
//!
//! 1. **Direct-call lowering** — a `CallTarget` fact established from the
//!    closed-world call graph plus SSA immutability of the callee value
//!    licenses a direct call with no dynamic dispatch.
//! 2. **Devirtualization** — a monomorphic shape guard on the callee plus a
//!    whole-program shape→code mapping licenses a guarded direct call
//!    (guard failure deopts to the generic helper).
//! 3. **Bounded inlining** — a proven target whose measured cost fits the
//!    code-size + register-pressure budget is inlined; budget exhaustion
//!    keeps the proven direct call, never a guess.
//! 4. **Constant-argument specialization** — arguments proven compile-time
//!    constants (with value-type + range witnesses) license a specialized
//!    clone.
//! 5. **Intrinsic lowering** — a callee proven to be the exact runtime
//!    identity of a table builtin lowers to the raw op of the same name.
//!
//! Disciplines (same as T1, `opt::t1_numeric`):
//!
//! * **No fabricated witnesses.** Everything except the two documented
//!   derivations (constant → exact-type/range, summary → no-reentry/throw/
//!   suspend) must be supplied by the caller. A missing witness is a
//!   fallback to a helper call, never a guess.
//! * **Effect preservation (F3).** A rewrite may only *remove* effects the
//!   callee's [`FunctionSummary`] proves absent; reentrancy, exception and
//!   suspension are part of that summary and are re-checked by
//!   `crate::verify::t3_calls`, which re-derives every rule independently.
//! * **F1 reentrancy scan.** A shape witness established at the callee's
//!   definition is invalid at a call site when any re-entering instruction
//!   executes between the two (`reentrant_between`).

use crate::ir::facts::grammar::{FactId, FuncId};
use crate::ir::facts::validity::DominatorTree;
use crate::ir::pcssa::cfg::Cfg;
use crate::ir::pcssa::effects::{EffectSummary, Location, LocationSet};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::{PcConst, PcOp};
use crate::ir::pcssa::transform::{
    validate_transformation, CorrectnessRoute, IndependentVerifier, Transform, TransformId,
    ValidationError,
};
use crate::ir::summary::serialize::FunctionSummary;
use crate::ir::summary::t3::{
    check_callee_contract, CalleeContractError, CallGraph, IntrinsicId, INTRINSIC_TABLE,
};
use crate::ir::summary::world::WorldState;
use crate::ssa::braun::ShapeId;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Eq+Hash+Ord mirror of [`PcConst`] (`Float(f64)` has no total order, so the
/// payload is carried as its bit pattern — bit-identical constants compare
/// equal, which is exactly what constant-arg specialization needs).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum T3Const {
    Int(i64),
    Float(u64),
    Str(String),
    Bool(bool),
    Null,
    Undefined,
}

impl T3Const {
    /// Mirror a constant-pool payload.
    pub fn from_pc(c: &PcConst) -> Self {
        match c {
            PcConst::Int(i) => T3Const::Int(*i),
            PcConst::Float(f) => T3Const::Float(f.to_bits()),
            PcConst::Str(s) => T3Const::Str(s.clone()),
            PcConst::Bool(b) => T3Const::Bool(*b),
            PcConst::Null => T3Const::Null,
            PcConst::Undefined => T3Const::Undefined,
        }
    }

    /// Recover the constant-pool payload.
    pub fn to_pc(&self) -> PcConst {
        match self {
            T3Const::Int(i) => PcConst::Int(*i),
            T3Const::Float(b) => PcConst::Float(f64::from_bits(*b)),
            T3Const::Str(s) => PcConst::Str(s.clone()),
            T3Const::Bool(b) => PcConst::Bool(*b),
            T3Const::Null => PcConst::Null,
            T3Const::Undefined => PcConst::Undefined,
        }
    }

    /// The interned exact-type kind this constant always has.
    ///
    /// `None` for kinds with no approved specialization recipe in this
    /// landing (string/bool/null/undefined constants are reported as
    /// unsupported, never approximated — §19.1 rule 15).
    pub fn exact_type_kind(&self) -> Option<&'static str> {
        match self {
            T3Const::Int(_) => Some("Number"),
            T3Const::Float(_) => Some("Float64"),
            T3Const::Str(_) | T3Const::Bool(_) | T3Const::Null | T3Const::Undefined => None,
        }
    }

    /// The degenerate integer range of an integer constant.
    pub fn int_range(&self) -> Option<(i64, i64)> {
        match self {
            T3Const::Int(i) => Some((*i, *i)),
            _ => None,
        }
    }
}

/// Ord-comparable newtype over [`ShapeId`] (the id type itself has no `Ord`).
/// Carried inside [`T3Fact`] so the fact set can back a `BTreeMap` — the
/// ordering is by shape id, exactly the deterministic order the pass uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct T3Shape(pub ShapeId);

impl T3Shape {
    pub fn id(self) -> ShapeId {
        self.0
    }
}

impl PartialOrd for T3Shape {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for T3Shape {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0 .0.cmp(&other.0 .0)
    }
}

impl From<ShapeId> for T3Shape {
    fn from(s: ShapeId) -> Self {
        T3Shape(s)
    }
}

/// Witness vocabulary of the T3 package. Producer-side claims; the pass
/// establishes what it can, the caller supplies the rest, and
/// `crate::verify::t3_calls` re-derives every rule independently (F3).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum T3Fact {
    /// Calls through `callee` always target `func` — the closed-world call
    /// graph plus SSA immutability of the callee value. Invalidated by any
    /// re-entering instruction before the call site when it was established
    /// through a shape guard (finding F1, C1).
    CallTarget(ValueId, FuncId),
    /// `callee` is a closure object with exactly `shape` (monomorphic).
    CalleeShape(ValueId, T3Shape),
    /// `callee` is a *constant* function identity: defined by a function
    /// literal / import binding the frontend proved never reassigned.
    ConstantCallee(ValueId, FuncId),
    /// Every closure allocated with `shape` in the closed world has code
    /// `func` — whole-program allocation typing. Never derivable from IC
    /// feedback or profiles (invariant 5).
    ShapeCallTarget(T3Shape, FuncId),
    /// `callee` is the exact runtime identity of builtin `id`, and the
    /// builtin table has not been mutated.
    ExactIntrinsic(ValueId, IntrinsicId),
    /// `value` is the compile-time constant `c`.
    ConstantArg(ValueId, T3Const),
    /// `value` has exactly type `kind` (interned: "Number", "Float64").
    ArgExactType(ValueId, &'static str),
    /// `value` ∈ [lo, hi], inclusive.
    ArgIntRange(ValueId, i64, i64),
    /// The callee's summary proves no re-entering instruction (F1).
    CalleeNoReentry(FuncId),
    /// The callee's summary proves it cannot throw.
    CalleeNoThrow(FuncId),
    /// The callee's summary proves it cannot suspend (no await/yield).
    CalleeNoSuspend(FuncId),
}

/// Which grammar fact family a T3 fact mirrors (A8.3 invalidation table).
/// T3-only families have no grammar variant yet and map to `None`.
pub fn fact_family(f: &T3Fact) -> Option<&'static str> {
    Some(match f {
        T3Fact::CallTarget(..) => "CallTarget",
        T3Fact::CalleeShape(..) => "Shape",
        T3Fact::ArgExactType(..) => "ValueType",
        T3Fact::ArgIntRange(..) => "IntRange",
        T3Fact::ConstantCallee(..) => return None,
        T3Fact::ShapeCallTarget(..) => return None,
        T3Fact::ExactIntrinsic(..) => return None,
        T3Fact::ConstantArg(..) => return None,
        T3Fact::CalleeNoReentry(..) => return None,
        T3Fact::CalleeNoThrow(..) => return None,
        T3Fact::CalleeNoSuspend(..) => return None,
    })
}

/// Measured cost of one inlining, in the two budget currencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InlineCost {
    /// Instructions the callee body adds at the call site.
    pub code_size: u32,
    /// Simultaneously-live values the inlined body needs (register pressure).
    pub registers: u32,
}

/// Bounded-inlining budget (invariant 13: every version has a code-size
/// budget). Exhaustion keeps the proven direct call — never a guess, and
/// never a widened budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InlineBudget {
    /// Total inlined instructions allowed in the function.
    pub max_code_size: u32,
    /// Peak register pressure the inlined bodies may add.
    pub max_register_pressure: u32,
    /// Number of inlined call sites allowed.
    pub max_sites: u32,
}

impl Default for InlineBudget {
    fn default() -> Self {
        // Deliberately modest defaults: the BASELINE admission gates measure
        // native code size, and an unbounded inliner is the classic way to
        // blow it.
        Self {
            max_code_size: 512,
            max_register_pressure: 32,
            max_sites: 8,
        }
    }
}

/// Budget consumed so far, in the same three currencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BudgetUse {
    pub code_size: u32,
    pub registers: u32,
    pub sites: u32,
}

impl InlineBudget {
    /// Would inlining `cost` fit in what remains of the budget?
    pub fn admits(&self, cost: InlineCost, used: BudgetUse) -> bool {
        used.code_size + cost.code_size <= self.max_code_size
            && used.registers + cost.registers <= self.max_register_pressure
            && used.sites + 1 <= self.max_sites
    }

    /// Charge `cost` against the budget. `false` = exhausted; the caller
    /// keeps the proven direct call.
    pub fn charge(&self, used: &mut BudgetUse, cost: InlineCost) -> bool {
        if !self.admits(cost, *used) {
            return false;
        }
        used.code_size += cost.code_size;
        used.registers += cost.registers;
        used.sites += 1;
        true
    }

    /// What remains, per currency (for reports and gates).
    pub fn remaining(&self, used: BudgetUse) -> InlineCost {
        InlineCost {
            code_size: self.max_code_size.saturating_sub(used.code_size),
            registers: self
                .max_register_pressure
                .saturating_sub(used.registers),
        }
    }
}

/// How an inlined target's call target was proven.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineVia {
    /// Constant callee identity (no runtime guard needed).
    ConstantCallee,
    /// Monomorphic shape guard on the callee (guard + deopt).
    ShapeGuard(T3Shape),
}

/// A T3 transform: one approved rewrite of a `PcOp::Call` site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T3Transform {
    /// `Call{callee,args}` → direct call to `target`; no dynamic dispatch.
    DirectCall {
        inst: InstId,
        callee: ValueId,
        args: Vec<ValueId>,
        target: FuncId,
        facts: Vec<T3Fact>,
    },
    /// Guarded direct call: shape guard on the callee, deopt to the generic
    /// helper when the guard fails.
    DevirtualizedCall {
        inst: InstId,
        callee: ValueId,
        args: Vec<ValueId>,
        target: FuncId,
        shape: T3Shape,
        facts: Vec<T3Fact>,
    },
    /// Bounded inlining of `target`'s body at the call site.
    InlineCall {
        inst: InstId,
        callee: ValueId,
        args: Vec<ValueId>,
        target: FuncId,
        via: InlineVia,
        cost: InlineCost,
        facts: Vec<T3Fact>,
    },
    /// Clone of `target` specialized for the proven-constant arguments.
    ConstantArgCall {
        inst: InstId,
        callee: ValueId,
        args: Vec<ValueId>,
        target: FuncId,
        /// Fresh clone identity (F6: a new unit with its own dep hashes).
        clone_id: FuncId,
        const_args: Vec<(ValueId, T3Const)>,
        facts: Vec<T3Fact>,
    },
    /// Call to an exact builtin identity → the raw op of the same name.
    IntrinsicLower {
        inst: InstId,
        callee: ValueId,
        args: Vec<ValueId>,
        intrinsic: IntrinsicId,
        facts: Vec<T3Fact>,
    },
}

impl T3Transform {
    /// The witness facts this transform declares it relies on (the C3
    /// proof-package references the pass records per instruction).
    pub fn facts(&self) -> &[T3Fact] {
        match self {
            T3Transform::DirectCall { facts, .. }
            | T3Transform::DevirtualizedCall { facts, .. }
            | T3Transform::InlineCall { facts, .. }
            | T3Transform::ConstantArgCall { facts, .. }
            | T3Transform::IntrinsicLower { facts, .. } => facts,
        }
    }

    /// The call instruction this transform rewrites.
    pub fn inst(&self) -> InstId {
        match self {
            T3Transform::DirectCall { inst, .. }
            | T3Transform::DevirtualizedCall { inst, .. }
            | T3Transform::InlineCall { inst, .. }
            | T3Transform::ConstantArgCall { inst, .. }
            | T3Transform::IntrinsicLower { inst, .. } => *inst,
        }
    }

    /// The callee operand the rule rewrites (rule-match re-derivation).
    pub fn callee(&self) -> ValueId {
        match self {
            T3Transform::DirectCall { callee, .. }
            | T3Transform::DevirtualizedCall { callee, .. }
            | T3Transform::InlineCall { callee, .. }
            | T3Transform::ConstantArgCall { callee, .. }
            | T3Transform::IntrinsicLower { callee, .. } => *callee,
        }
    }

    /// The argument operands the rule rewrites.
    pub fn args(&self) -> &[ValueId] {
        match self {
            T3Transform::DirectCall { args, .. }
            | T3Transform::DevirtualizedCall { args, .. }
            | T3Transform::InlineCall { args, .. }
            | T3Transform::ConstantArgCall { args, .. }
            | T3Transform::IntrinsicLower { args, .. } => args,
        }
    }

    /// The proven target, for the call-target variants.
    pub fn target(&self) -> Option<FuncId> {
        match self {
            T3Transform::DirectCall { target, .. }
            | T3Transform::DevirtualizedCall { target, .. }
            | T3Transform::InlineCall { target, .. }
            | T3Transform::ConstantArgCall { target, .. } => Some(*target),
            T3Transform::IntrinsicLower { .. } => None,
        }
    }
}

impl Transform for T3Transform {
    fn id(&self) -> TransformId {
        // Deterministic hash of variant + inst (+ target where the variant
        // has one): DefaultHasher uses fixed keys, so the same transform
        // always gets the same id (rule 7).
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        match self {
            T3Transform::DirectCall { inst, target, .. } => {
                0u8.hash(&mut h);
                inst.hash(&mut h);
                target.hash(&mut h);
            }
            T3Transform::DevirtualizedCall { inst, target, .. } => {
                1u8.hash(&mut h);
                inst.hash(&mut h);
                target.hash(&mut h);
            }
            T3Transform::InlineCall { inst, target, .. } => {
                2u8.hash(&mut h);
                inst.hash(&mut h);
                target.hash(&mut h);
            }
            T3Transform::ConstantArgCall { inst, target, clone_id, .. } => {
                3u8.hash(&mut h);
                inst.hash(&mut h);
                target.hash(&mut h);
                clone_id.hash(&mut h);
            }
            T3Transform::IntrinsicLower { inst, intrinsic, .. } => {
                4u8.hash(&mut h);
                inst.hash(&mut h);
                intrinsic.hash(&mut h);
            }
        }
        TransformId((h.finish() & 0xffff_ffff) as u32)
    }

    fn correctness_route(&self) -> CorrectnessRoute {
        CorrectnessRoute::DirectProof
    }
}

/// The generic (unspecialized) effect summary of a call instruction: the
/// worst case every T3 refinement must stay inside.
pub fn generic_call_effects() -> EffectSummary {
    let mut e = EffectSummary::pure();
    e.reads = LocationSet::top();
    e.writes = LocationSet::top();
    e.may_call_user_code = true;
    e.may_call_host = true;
    e.may_reenter = true;
    e.may_throw = true;
    e.may_allocate = true;
    e.may_safepoint = true;
    e.may_suspend = true;
    e.may_access_shared_memory = true;
    e
}

/// Effect refinement licensed by a callee's [`FunctionSummary`]
/// (FINAL.md §2.3): the call's effects become the callee's, plus the two
/// fields a direct call always has —
///
/// * `may_reenter` — user code the callee may run can re-enter anything
///   (finding F1), so reentrancy is implied by user code, never dropped
///   independently of it;
/// * `may_safepoint` — wherever the callee may allocate, a GC may run.
pub fn refined_call_effects(callee: &EffectSummary) -> EffectSummary {
    let mut e = callee.clone();
    e.may_reenter = callee.may_reenter || callee.may_call_user_code;
    e.may_safepoint = callee.may_safepoint || callee.may_allocate;
    e
}

/// Effect refinement for an intrinsic lowering: a raw op on proven-number
/// arguments reads only its operands and can neither throw nor run user
/// code — the conversion effects stayed with the generic path unless the
/// argument witnesses licensed dropping them.
pub fn refined_intrinsic_effects(args: &[ValueId]) -> EffectSummary {
    let mut e = EffectSummary::pure();
    for &a in args {
        e.reads.insert(Location::Scalar(a));
    }
    e
}

/// Does `e` permit arbitrary code to run (which could re-enter anything)?
/// Used by the F1 scan.
pub fn may_run_arbitrary_code(e: &EffectSummary) -> bool {
    e.may_reenter || e.may_call_user_code || e.may_call_host || e.may_suspend
}

/// Sound derivations from a constant argument — the T3 analogue of the T1
/// `TypedArrayKind → ExactType` rule. An integer constant is an exact
/// integer in a degenerate range; a float constant is exactly a float64.
pub fn derive_arg_facts(v: ValueId, c: &T3Const) -> Vec<T3Fact> {
    let mut out = vec![T3Fact::ConstantArg(v, c.clone())];
    if let Some(kind) = c.exact_type_kind() {
        out.push(T3Fact::ArgExactType(v, kind));
    }
    if let Some((lo, hi)) = c.int_range() {
        out.push(T3Fact::ArgIntRange(v, lo, hi));
    }
    out
}

/// The no-reentry / no-throw / no-suspend witnesses a callee summary
/// licenses. Derived, never supplied.
pub fn derive_callee_facts(target: FuncId, s: &FunctionSummary) -> Vec<T3Fact> {
    let mut out = Vec::new();
    if !s.effects.may_reenter && !s.effects.may_call_user_code {
        out.push(T3Fact::CalleeNoReentry(target));
    }
    if !s.effects.may_throw {
        out.push(T3Fact::CalleeNoThrow(target));
    }
    if !s.effects.may_suspend {
        out.push(T3Fact::CalleeNoSuspend(target));
    }
    out
}

/// F1 reentrancy scan: can arbitrary code run between the definition of the
/// callee value (`def`) and its use at `use_`?
///
/// A shape witness established at `def` is invalid at `use_` when any
/// re-entering instruction executes on the way: reentrant code may allocate
/// closures and mutate shapes, so the shape→code mapping is only proven for
/// the world as observed at the definition (C1 callback-return protocol).
/// SSA constant identities are immune — the value cannot change — which is
/// why the constant-callee path does not consult this scan.
///
/// The scan is conservative: an unknown block/instruction mapping answers
/// `true` (reentrant), which rejects the guarded path and keeps the generic
/// one.
pub fn reentrant_between(
    cfg: &Cfg,
    inst_block: &HashMap<InstId, BlockId>,
    effects: &HashMap<InstId, EffectSummary>,
    dom: &DominatorTree,
    def: InstId,
    use_: InstId,
) -> bool {
    let (Some(&bd), Some(&bu)) = (inst_block.get(&def), inst_block.get(&use_)) else {
        return true;
    };
    if bd == bu {
        // Same block: only instructions positioned strictly between.
        let list = &cfg.block(bd).instructions;
        let (Some(dp), Some(up)) = (
            list.iter().position(|&i| i == def),
            list.iter().position(|&i| i == use_),
        ) else {
            return true;
        };
        return list[dp + 1..up]
            .iter()
            .any(|&i| effects.get(&i).is_some_and(may_run_arbitrary_code));
    }
    // SSA guarantees the definition dominates the use; if it does not, the
    // input is malformed and the conservative answer is "reentrant".
    if !dom.dominates(bd, bu) {
        return true;
    }
    // Scan exactly the dominator-tree interval [bd, bu]: every block on some
    // path from the definition to the use. `bd` contributes only the
    // instructions after `def`; `bu` only those before `use_`; a block
    // strictly between contributes all of its instructions.
    let n = cfg.block_count();
    for bi in 0..n {
        let b = BlockId(bi);
        let between = (b == bd || dom.dominates(bd, b)) && (b == bu || dom.dominates(b, bu));
        if !between {
            continue;
        }
        let list = &cfg.block(b).instructions;
        let window: &[InstId] = if b == bd {
            let Some(dp) = list.iter().position(|&i| i == def) else {
                return true;
            };
            &list[dp + 1..]
        } else if b == bu {
            let Some(up) = list.iter().position(|&i| i == use_) else {
                return true;
            };
            &list[..up]
        } else {
            list
        };
        if window
            .iter()
            .any(|&i| effects.get(&i).is_some_and(may_run_arbitrary_code))
        {
            return true;
        }
    }
    false
}

/// Why a T3 candidate failed its producer-side witness check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T3WitnessError {
    /// Required facts absent, deterministically ordered.
    MissingFacts(Vec<T3Fact>),
    /// The callee has no current summary.
    CalleeSummaryMissing(FuncId),
    /// The callee summary is internally inconsistent (F3).
    CalleeContractViolated(FuncId, CalleeContractError),
    /// The inlining cost for the callee was never measured.
    CostUnknown(FuncId),
    /// The declared cost does not match the measured one.
    CostMismatch {
        func: FuncId,
        declared: InlineCost,
        actual: InlineCost,
    },
    /// The budget cannot admit this inlining.
    BudgetExhausted {
        cost: InlineCost,
        remaining: InlineCost,
    },
    /// The constant's kind has no approved specialization recipe.
    UnsupportedConstKind(T3Const),
    /// A builtin-identity witness in a world whose object tables were
    /// mutated (the builtin could have been reassigned).
    IntrinsicWorldMutated,
    /// The rewrite could not be applied (instruction absent from the effect
    /// map, or the callee summary disappeared between check and apply).
    ApplyFailed,
    /// The independent verifier refused the effect map this rewrite
    /// produced. The transform is discarded whole; the generic path stays.
    VerifierRejected,
}

/// Whether `known` contains a fact equal to `want`.
fn has(known: &HashSet<T3Fact>, want: &T3Fact) -> bool {
    known.contains(want)
}

/// Collect the missing entries of `required` from `known`, in the order the
/// caller declared them (deterministic).
fn missing(known: &HashSet<T3Fact>, required: &[T3Fact]) -> Vec<T3Fact> {
    required
        .iter()
        .filter(|f| !has(known, f))
        .cloned()
        .collect()
}

/// The witnesses every call-target variant needs from the callee side:
/// a current, contract-consistent summary.
fn require_summary(
    target: FuncId,
    summaries: &BTreeMap<FuncId, FunctionSummary>,
) -> Result<(), T3WitnessError> {
    let Some(s) = summaries.get(&target) else {
        return Err(T3WitnessError::CalleeSummaryMissing(target));
    };
    check_callee_contract(s).map_err(|e| T3WitnessError::CalleeContractViolated(target, e))
}

/// Producer-side witness check for one T3 candidate.
///
/// `facts` is the working set *valid at this call site* (supplied witnesses,
/// the established `CallTarget`, the derived summary facts, and — when the
/// F1 scan was clean — the shape witnesses). Nothing outside it is trusted.
pub fn check_t3_facts(
    t: &T3Transform,
    facts: &HashSet<T3Fact>,
    summaries: &BTreeMap<FuncId, FunctionSummary>,
    costs: &BTreeMap<FuncId, InlineCost>,
    budget: InlineBudget,
    used: BudgetUse,
    world: &WorldState,
) -> Result<(), T3WitnessError> {
    match t {
        T3Transform::DirectCall {
            callee, target, ..
        } => {
            let req = [
                T3Fact::ConstantCallee(*callee, *target),
                T3Fact::CallTarget(*callee, *target),
            ];
            let miss = missing(facts, &req);
            if !miss.is_empty() {
                return Err(T3WitnessError::MissingFacts(miss));
            }
            require_summary(*target, summaries)
        }
        T3Transform::DevirtualizedCall {
            callee,
            target,
            shape,
            ..
        } => {
            let req = [
                T3Fact::CalleeShape(*callee, *shape),
                T3Fact::ShapeCallTarget(*shape, *target),
                T3Fact::CallTarget(*callee, *target),
            ];
            let miss = missing(facts, &req);
            if !miss.is_empty() {
                return Err(T3WitnessError::MissingFacts(miss));
            }
            require_summary(*target, summaries)
        }
        T3Transform::InlineCall {
            callee,
            target,
            via,
            cost,
            ..
        } => {
            let mut req = vec![T3Fact::CallTarget(*callee, *target)];
            match via {
                InlineVia::ConstantCallee => req.push(T3Fact::ConstantCallee(*callee, *target)),
                InlineVia::ShapeGuard(shape) => {
                    req.push(T3Fact::CalleeShape(*callee, *shape));
                    req.push(T3Fact::ShapeCallTarget(*shape, *target));
                }
            }
            let miss = missing(facts, &req);
            if !miss.is_empty() {
                return Err(T3WitnessError::MissingFacts(miss));
            }
            require_summary(*target, summaries)?;
            let Some(&actual) = costs.get(target) else {
                return Err(T3WitnessError::CostUnknown(*target));
            };
            if actual != *cost {
                return Err(T3WitnessError::CostMismatch {
                    func: *target,
                    declared: *cost,
                    actual,
                });
            }
            if !budget.admits(*cost, used) {
                return Err(T3WitnessError::BudgetExhausted {
                    cost: *cost,
                    remaining: budget.remaining(used),
                });
            }
            Ok(())
        }
        T3Transform::ConstantArgCall {
            callee,
            target,
            const_args,
            ..
        } => {
            let mut req = vec![
                T3Fact::ConstantCallee(*callee, *target),
                T3Fact::CallTarget(*callee, *target),
            ];
            for (v, c) in const_args {
                let Some(kind) = c.exact_type_kind() else {
                    return Err(T3WitnessError::UnsupportedConstKind(c.clone()));
                };
                req.push(T3Fact::ConstantArg(*v, c.clone()));
                req.push(T3Fact::ArgExactType(*v, kind));
                if let Some((lo, hi)) = c.int_range() {
                    req.push(T3Fact::ArgIntRange(*v, lo, hi));
                }
            }
            let miss = missing(facts, &req);
            if !miss.is_empty() {
                return Err(T3WitnessError::MissingFacts(miss));
            }
            require_summary(*target, summaries)
        }
        T3Transform::IntrinsicLower {
            callee,
            args,
            intrinsic,
            ..
        } => {
            if !INTRINSIC_TABLE.contains(intrinsic) {
                // Unreachable while the table is closed over its variants;
                // kept so a future table edit cannot silently widen it.
                return Err(T3WitnessError::MissingFacts(vec![T3Fact::ExactIntrinsic(
                    *callee, *intrinsic,
                )]));
            }
            if world.mutations.contains(&crate::ir::summary::world::MutationKind::Object) {
                return Err(T3WitnessError::IntrinsicWorldMutated);
            }
            let mut req = vec![T3Fact::ExactIntrinsic(*callee, *intrinsic)];
            for a in args {
                // A proven Number (Smi or float64) needs no ToNumber
                // conversion: no user code, no throw.
                req.push(T3Fact::ArgExactType(*a, "Number"));
                req.push(T3Fact::ArgExactType(*a, "Float64"));
            }
            // The two exact-type alternatives are OR-ed: one of them suffices.
            let mut miss = Vec::new();
            if !has(facts, &req[0]) {
                miss.push(req[0].clone());
            }
            for pair in req[1..].chunks(2) {
                if !pair.iter().any(|f| has(facts, f)) {
                    miss.push(pair[0].clone());
                }
            }
            if !miss.is_empty() {
                return Err(T3WitnessError::MissingFacts(miss));
            }
            Ok(())
        }
    }
}

/// Apply one witness-checked T3 transform: replace the call site's effect
/// summary with the refinement its witnesses license. `None` when the
/// instruction is absent from the effect map or the callee summary is
/// missing (the caller falls back to a helper call).
pub fn apply_t3(
    t: &T3Transform,
    before: &HashMap<InstId, EffectSummary>,
    summaries: &BTreeMap<FuncId, FunctionSummary>,
) -> Option<HashMap<InstId, EffectSummary>> {
    let inst = t.inst();
    if !before.contains_key(&inst) {
        return None;
    }
    let mut after = before.clone();
    match t {
        T3Transform::DirectCall { target, .. }
        | T3Transform::DevirtualizedCall { target, .. }
        | T3Transform::InlineCall { target, .. }
        | T3Transform::ConstantArgCall { target, .. } => {
            let s = summaries.get(target)?;
            after.insert(inst, refined_call_effects(&s.effects));
        }
        T3Transform::IntrinsicLower { args, .. } => {
            after.insert(inst, refined_intrinsic_effects(args));
        }
    }
    Some(after)
}

/// Witness-check, apply, and verifier-validate one candidate — the same
/// sequence as [`crate::opt::t1_numeric::run_t1`], structured so the pass
/// can record *why* a candidate fell back.
pub fn run_t3_checked(
    t: &T3Transform,
    facts: &HashSet<T3Fact>,
    summaries: &BTreeMap<FuncId, FunctionSummary>,
    costs: &BTreeMap<FuncId, InlineCost>,
    budget: InlineBudget,
    used: BudgetUse,
    world: &WorldState,
    effects: &HashMap<InstId, EffectSummary>,
    verifier: &mut IndependentVerifier,
) -> Result<HashMap<InstId, EffectSummary>, T3WitnessError> {
    check_t3_facts(t, facts, summaries, costs, budget, used, world)?;
    let after = apply_t3(t, effects, summaries).ok_or(T3WitnessError::ApplyFailed)?;
    validate_transformation(verifier, t, effects, &after, None)
        .map(|()| after)
        .map_err(|_| T3WitnessError::VerifierRejected)
}

/// Record the C3 proof-package references for one applied transform.
/// Shared with the pass driver.
pub fn record_fact_refs(
    report_facts_used: &mut BTreeSet<T3Fact>,
    report_unresolved: &mut BTreeSet<T3Fact>,
    refs_out: &mut Vec<FactId>,
    t: &T3Transform,
    fact_ids: &BTreeMap<T3Fact, FactId>,
) {
    let mut refs: Vec<FactId> = Vec::new();
    for fact in t.facts() {
        report_facts_used.insert(fact.clone());
        match fact_ids.get(fact) {
            Some(id) => refs.push(*id),
            // A witness with no grammar FactId cannot be serialized into
            // the proof package; the artifact must not claim it.
            None => {
                report_unresolved.insert(fact.clone());
            }
        }
    }
    refs.sort_by_key(|id| id.0);
    refs_out.extend(refs);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }
    fn iid(n: u32) -> InstId {
        InstId(n)
    }

    fn summary(target: FuncId, effects: EffectSummary) -> FunctionSummary {
        FunctionSummary {
            func_id: target,
            name: "f".to_string(),
            param_types: Vec::new(),
            return_type: crate::ir::types::Type::JxValue,
            effects,
            facts: Vec::new(),
            bytecode_hash: [3u8; 32],
            summary_hash: [0u8; 32],
        }
    }

    fn pure_summary(target: FuncId) -> FunctionSummary {
        summary(target, EffectSummary::pure())
    }

    fn world() -> WorldState {
        WorldState {
            version: 1,
            world_hash: [5u8; 32],
            mutations: BTreeSet::new(),
        }
    }

    fn facts_of(items: &[T3Fact]) -> HashSet<T3Fact> {
        items.iter().cloned().collect()
    }

    #[test]
    fn refined_call_effects_keeps_reentrancy_implied_by_user_code() {
        let mut callee = EffectSummary::pure();
        callee.may_call_user_code = true;
        let r = refined_call_effects(&callee);
        assert!(r.may_reenter, "user code implies reentrancy (F1)");
        assert!(r.may_throw == false);
    }

    #[test]
    fn refined_call_effects_adds_safepoint_where_the_callee_allocates() {
        let mut callee = EffectSummary::pure();
        callee.may_allocate = true;
        let r = refined_call_effects(&callee);
        assert!(r.may_safepoint);
    }

    #[test]
    fn intrinsic_refinement_is_pure_over_its_operands() {
        let e = refined_intrinsic_effects(&[vid(7)]);
        assert!(!e.may_throw && !e.may_call_user_code && !e.may_reenter);
        assert!(e.reads.contains(&Location::Scalar(vid(7))));
        assert!(e.writes.is_empty());
    }

    #[test]
    fn const_mirror_round_trips_and_bit_compares_floats() {
        for c in [
            PcConst::Int(-3),
            PcConst::Float(1.5),
            PcConst::Str("s".into()),
            PcConst::Bool(true),
            PcConst::Null,
            PcConst::Undefined,
        ] {
            assert_eq!(T3Const::from_pc(&c).to_pc(), c);
        }
        // +0.0 and -0.0 are distinct constants for specialization purposes.
        assert_ne!(
            T3Const::from_pc(&PcConst::Float(0.0)),
            T3Const::from_pc(&PcConst::Float(-0.0))
        );
        assert_eq!(
            T3Const::from_pc(&PcConst::Int(4)).exact_type_kind(),
            Some("Number")
        );
        assert_eq!(T3Const::from_pc(&PcConst::Bool(true)).exact_type_kind(), None);
    }

    #[test]
    fn derive_arg_facts_from_a_constant() {
        let f = derive_arg_facts(vid(2), &T3Const::Int(7));
        assert_eq!(
            f,
            vec![
                T3Fact::ConstantArg(vid(2), T3Const::Int(7)),
                T3Fact::ArgExactType(vid(2), "Number"),
                T3Fact::ArgIntRange(vid(2), 7, 7),
            ]
        );
    }

    #[test]
    fn direct_call_witness_check_requires_both_identity_facts() {
        let t = T3Transform::DirectCall {
            inst: iid(0),
            callee: vid(1),
            args: vec![vid(2)],
            target: FuncId(9),
            facts: Vec::new(),
        };
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(FuncId(9), pure_summary(FuncId(9)))].into_iter().collect();
        let costs = BTreeMap::new();
        let w = world();

        // Constant identity alone is not enough: the CallTarget fact must be
        // established too.
        let only_const = facts_of(&[T3Fact::ConstantCallee(vid(1), FuncId(9))]);
        assert_eq!(
            check_t3_facts(&t, &only_const, &summaries, &costs, InlineBudget::default(), BudgetUse::default(), &w),
            Err(T3WitnessError::MissingFacts(vec![T3Fact::CallTarget(vid(1), FuncId(9))]))
        );

        let both = facts_of(&[
            T3Fact::ConstantCallee(vid(1), FuncId(9)),
            T3Fact::CallTarget(vid(1), FuncId(9)),
        ]);
        assert_eq!(
            check_t3_facts(&t, &both, &summaries, &costs, InlineBudget::default(), BudgetUse::default(), &w),
            Ok(())
        );

        // No summary → the refinement has no source.
        assert_eq!(
            check_t3_facts(&t, &both, &BTreeMap::new(), &costs, InlineBudget::default(), BudgetUse::default(), &w),
            Err(T3WitnessError::CalleeSummaryMissing(FuncId(9)))
        );
    }

    #[test]
    fn devirtualization_requires_the_shape_mapping_not_just_the_shape() {
        let t = T3Transform::DevirtualizedCall {
            inst: iid(0),
            callee: vid(1),
            args: vec![],
            target: FuncId(4),
            shape: T3Shape(ShapeId(2)),
            facts: Vec::new(),
        };
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(FuncId(4), pure_summary(FuncId(4)))].into_iter().collect();
        let costs = BTreeMap::new();
        let w = world();
        let shape_only = facts_of(&[
            T3Fact::CalleeShape(vid(1), T3Shape(ShapeId(2))),
            T3Fact::CallTarget(vid(1), FuncId(4)),
        ]);
        assert_eq!(
            check_t3_facts(&t, &shape_only, &summaries, &costs, InlineBudget::default(), BudgetUse::default(), &w),
            Err(T3WitnessError::MissingFacts(vec![T3Fact::ShapeCallTarget(
                T3Shape(ShapeId(2)),
                FuncId(4)
            )]))
        );
    }

    #[test]
    fn inlining_checks_cost_and_budget() {
        let cost = InlineCost { code_size: 40, registers: 6 };
        let t = T3Transform::InlineCall {
            inst: iid(0),
            callee: vid(1),
            args: vec![],
            target: FuncId(2),
            via: InlineVia::ConstantCallee,
            cost,
            facts: Vec::new(),
        };
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(FuncId(2), pure_summary(FuncId(2)))].into_iter().collect();
        let costs: BTreeMap<FuncId, InlineCost> = [(FuncId(2), cost)].into_iter().collect();
        let w = world();
        let facts = facts_of(&[
            T3Fact::ConstantCallee(vid(1), FuncId(2)),
            T3Fact::CallTarget(vid(1), FuncId(2)),
        ]);
        let budget = InlineBudget::default();
        assert_eq!(
            check_t3_facts(&t, &facts, &summaries, &costs, budget, BudgetUse::default(), &w),
            Ok(())
        );

        // Unknown cost.
        assert_eq!(
            check_t3_facts(&t, &facts, &summaries, &BTreeMap::new(), budget, BudgetUse::default(), &w),
            Err(T3WitnessError::CostUnknown(FuncId(2)))
        );

        // Mismatched cost.
        let wrong: BTreeMap<FuncId, InlineCost> = [(FuncId(2), InlineCost { code_size: 1, registers: 1 })]
            .into_iter()
            .collect();
        assert_eq!(
            check_t3_facts(&t, &facts, &summaries, &wrong, budget, BudgetUse::default(), &w),
            Err(T3WitnessError::CostMismatch {
                func: FuncId(2),
                declared: cost,
                actual: InlineCost { code_size: 1, registers: 1 }
            })
        );

        // Exhausted budget.
        let used = BudgetUse { code_size: budget.max_code_size, registers: 0, sites: 0 };
        assert_eq!(
            check_t3_facts(&t, &facts, &summaries, &costs, budget, used, &w),
            Err(T3WitnessError::BudgetExhausted {
                cost,
                remaining: budget.remaining(used)
            })
        );
    }

    #[test]
    fn constant_arg_specialization_needs_type_and_range_witnesses() {
        let t = T3Transform::ConstantArgCall {
            inst: iid(0),
            callee: vid(1),
            args: vec![vid(2)],
            target: FuncId(3),
            clone_id: FuncId(100),
            const_args: vec![(vid(2), T3Const::Int(5))],
            facts: Vec::new(),
        };
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(FuncId(3), pure_summary(FuncId(3)))].into_iter().collect();
        let costs = BTreeMap::new();
        let w = world();
        let base = facts_of(&[
            T3Fact::ConstantCallee(vid(1), FuncId(3)),
            T3Fact::CallTarget(vid(1), FuncId(3)),
            T3Fact::ConstantArg(vid(2), T3Const::Int(5)),
            T3Fact::ArgExactType(vid(2), "Number"),
            T3Fact::ArgIntRange(vid(2), 5, 5),
        ]);
        assert_eq!(
            check_t3_facts(&t, &base, &summaries, &costs, InlineBudget::default(), BudgetUse::default(), &w),
            Ok(())
        );

        // Range witness absent.
        let no_range = facts_of(&[
            T3Fact::ConstantCallee(vid(1), FuncId(3)),
            T3Fact::CallTarget(vid(1), FuncId(3)),
            T3Fact::ConstantArg(vid(2), T3Const::Int(5)),
            T3Fact::ArgExactType(vid(2), "Number"),
        ]);
        assert_eq!(
            check_t3_facts(&t, &no_range, &summaries, &costs, InlineBudget::default(), BudgetUse::default(), &w),
            Err(T3WitnessError::MissingFacts(vec![T3Fact::ArgIntRange(vid(2), 5, 5)]))
        );

        // Unsupported constant kind is reported, never approximated.
        let str_const = T3Transform::ConstantArgCall {
            inst: t.inst(),
            callee: t.callee(),
            args: t.args().to_vec(),
            target: t.target().expect("target"),
            clone_id: FuncId(100),
            const_args: vec![(vid(2), T3Const::Str("x".into()))],
            facts: Vec::new(),
        };
        assert_eq!(
            check_t3_facts(&str_const, &base, &summaries, &costs, InlineBudget::default(), BudgetUse::default(), &w),
            Err(T3WitnessError::UnsupportedConstKind(T3Const::Str("x".into())))
        );
    }

    #[test]
    fn intrinsic_lowering_needs_exact_identity_and_number_args() {
        let t = T3Transform::IntrinsicLower {
            inst: iid(0),
            callee: vid(1),
            args: vec![vid(2)],
            intrinsic: IntrinsicId::MathSqrt,
            facts: Vec::new(),
        };
        let summaries = BTreeMap::new();
        let costs = BTreeMap::new();
        let w = world();
        let ok = facts_of(&[
            T3Fact::ExactIntrinsic(vid(1), IntrinsicId::MathSqrt),
            T3Fact::ArgExactType(vid(2), "Float64"),
        ]);
        assert_eq!(
            check_t3_facts(&t, &ok, &summaries, &costs, InlineBudget::default(), BudgetUse::default(), &w),
            Ok(())
        );

        // Identity without the argument witness: ToNumber could run user
        // code, so the call effects may not be dropped.
        let no_arg = facts_of(&[T3Fact::ExactIntrinsic(vid(1), IntrinsicId::MathSqrt)]);
        assert!(matches!(
            check_t3_facts(&t, &no_arg, &summaries, &costs, InlineBudget::default(), BudgetUse::default(), &w),
            Err(T3WitnessError::MissingFacts(_))
        ));

        // A mutated object world invalidates builtin identity.
        let mut mutated = world();
        mutated
            .mutations
            .insert(crate::ir::summary::world::MutationKind::Object);
        assert_eq!(
            check_t3_facts(&t, &ok, &summaries, &costs, InlineBudget::default(), BudgetUse::default(), &mutated),
            Err(T3WitnessError::IntrinsicWorldMutated)
        );
    }

    #[test]
    fn apply_refines_from_the_summary_and_refuses_unknown_insts() {
        let mut before = HashMap::new();
        before.insert(iid(0), generic_call_effects());
        let mut callee = EffectSummary::pure();
        callee.may_throw = true;
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(FuncId(8), summary(FuncId(8), callee))].into_iter().collect();

        let t = T3Transform::DirectCall {
            inst: iid(0),
            callee: vid(1),
            args: vec![],
            target: FuncId(8),
            facts: Vec::new(),
        };
        let after = apply_t3(&t, &before, &summaries).expect("apply");
        let e = &after[&iid(0)];
        assert!(e.may_throw, "callee may throw → the call keeps it");
        assert!(!e.may_allocate);
        assert!(!e.may_suspend);
        // Untouched instructions keep their summary.
        assert_eq!(after.len(), before.len());

        // Unknown instruction.
        let bad = T3Transform::DirectCall {
            inst: iid(99),
            callee: t.callee(),
            args: t.args().to_vec(),
            target: t.target().expect("target"),
            facts: Vec::new(),
        };
        assert!(apply_t3(&bad, &before, &summaries).is_none());
    }

    #[test]
    fn budget_charge_is_monotone_and_refuses_overflow() {
        let b = InlineBudget {
            max_code_size: 10,
            max_register_pressure: 4,
            max_sites: 1,
        };
        let mut used = BudgetUse::default();
        assert!(b.charge(&mut used, InlineCost { code_size: 6, registers: 2 }));
        assert!(!b.charge(&mut used, InlineCost { code_size: 6, registers: 2 }));
        assert_eq!(
            used,
            BudgetUse {
                code_size: 6,
                registers: 2,
                sites: 1
            }
        );
    }

    #[test]
    fn reentrancy_scan_finds_a_callback_between_def_and_use() {
        // b0: def(1)=Const ; call(2) [uses 1]
        //     b0 -> b1 (edge 0); b1: cb(3) may_reenter ; b1 -> b2 (edge 1)
        //     b2: call(4) [uses 1]
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let b1 = cfg.add_block();
        let b2 = cfg.add_block();
        cfg.add_edge(b0, b1, crate::ir::pcssa::edge::EdgeKind::Normal, crate::ir::pcssa::edge::EdgeOrigin::BlockExit);
        cfg.add_edge(b1, b2, crate::ir::pcssa::edge::EdgeKind::Normal, crate::ir::pcssa::edge::EdgeOrigin::BlockExit);
        cfg.block_mut(b0).instructions.extend([iid(1), iid(2)]);
        cfg.block_mut(b1).instructions.push(iid(3));
        cfg.block_mut(b2).instructions.push(iid(4));

        let inst_block: HashMap<InstId, BlockId> =
            [(iid(1), b0), (iid(2), b0), (iid(3), b1), (iid(4), b2)]
                .into_iter()
                .collect();
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(iid(1), EffectSummary::pure());
        effects.insert(iid(2), EffectSummary::pure());
        let mut cb = EffectSummary::pure();
        cb.may_call_user_code = true;
        effects.insert(iid(3), cb);
        effects.insert(iid(4), EffectSummary::pure());

        let dom = DominatorTree::from_cfg(&cfg);
        // Same block, nothing reentrant in between.
        assert!(!reentrant_between(&cfg, &inst_block, &effects, &dom, iid(1), iid(2)));
        // The callback in b1 runs before the use in b2 (F1).
        assert!(reentrant_between(&cfg, &inst_block, &effects, &dom, iid(1), iid(4)));
    }
}