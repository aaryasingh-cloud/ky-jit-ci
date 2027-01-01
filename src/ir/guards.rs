// JX-IR Guards: explicit, dischargeable, hoistable
use crate::ssa::braun::{Op, TrapId, BId, VReg, Function, DeoptReason};
use crate::ir::types::Type;

#[derive(Debug, Clone)]
pub struct Guard {
    pub id: TrapId,
    pub kind: GuardKind,
    pub block: BId,
    pub op_index: usize,
    pub discharged: bool,
}

#[derive(Debug, Clone)]
pub enum GuardKind {
    Type { value: VReg, expected: Type },
    Shape { value: VReg, shape: crate::ssa::braun::ShapeId },
    ElemKind { value: VReg, kind: crate::ir::types::ElemKind },
    Bounds { index: VReg, length: VReg },
    NotNull { value: VReg },
    NotUndefined { value: VReg },
    /// `RangeGuard` (Part 3.2): the value must lie in `[lo, hi]`. This is the
    /// overflow sub-gap of an arithmetic node — `a + b` carries
    /// `a+b ∈ I32` as one of its four gaps, and a range proof closes it while
    /// its absence leaves exactly one residual pin.
    Range { value: VReg, lo: i64, hi: i64 },
    /// `NonNaNGuard` (Part 3.2): the value must not be NaN. The `¬NaN
    /// observable` sub-gap of a float node; closed by an `OrderedF64` proof.
    NonNaN { value: VReg },
    /// `NonNegZeroGuard` (Part 3.2): the value must be neither `-0` nor `NaN`.
    /// The `¬(-0 observable)` sub-gap; closed by a `NonNaNNonNegZeroF64`
    /// proof, which is what licenses C `double` semantics verbatim.
    NonNegZero { value: VReg },
}

impl GuardKind {
    /// The invalidation dependencies this guard reads, at the granularity an
    /// invalidation must name (BASELINE C2).
    ///
    /// `None` means the guard reads a dependency it **cannot name** — an
    /// element-kind guard depends on the array's map, which the guard itself
    /// does not carry — so no registry can be shown to cover it and any proof
    /// that needs one fails closed.
    ///
    /// A guard on a *scalar* property (an integer range, NaN-freedom, the
    /// nullishness of a tagged value, an index/length pair) names no
    /// retractable dependency: those properties live in the value or in memory
    /// that only an intervening effect can change, which is the effect leg's
    /// question, not the invalidation vocabulary's.
    pub fn invalidation_keys(&self) -> Option<Vec<InvalidationKey>> {
        let shape_keys = |shape: crate::ssa::braun::ShapeId| {
            vec![
                InvalidationKey::Shape(shape),
                InvalidationKey::PrototypeChain(shape),
            ]
        };
        match self {
            // The object's exact shape, and the chain rooted at it.
            GuardKind::Shape { shape, .. } => Some(shape_keys(*shape)),
            // A type guard on an object type compares the runtime tag, which
            // *is* the shape word; a scalar type compares an immutable tag.
            GuardKind::Type { expected, .. } => match expected {
                Type::ShapeObject(s) => Some(shape_keys(crate::ssa::braun::ShapeId(*s))),
                Type::ShapeUnion(shapes) => Some(
                    shapes
                        .iter()
                        .flat_map(|s| shape_keys(crate::ssa::braun::ShapeId(*s)))
                        .collect(),
                ),
                _ => Some(Vec::new()),
            },
            // The array's element kind is a property of its map, which this
            // guard does not name.
            GuardKind::ElemKind { .. } => None,
            GuardKind::NotNull { .. }
            | GuardKind::NotUndefined { .. }
            | GuardKind::Bounds { .. }
            | GuardKind::Range { .. }
            | GuardKind::NonNaN { .. }
            | GuardKind::NonNegZero { .. } => Some(Vec::new()),
        }
    }
}

#[derive(Debug)]
pub struct GuardDischarge {
    pub guards: Vec<Guard>,
    pub type_info: Vec<(VReg, Type)>,
}

impl GuardDischarge {
    pub fn new() -> Self {
        Self { guards: Vec::new(), type_info: Vec::new() }
    }

    /// Try to discharge a guard using known type information.
    /// Returns true if the guard was proven unnecessary and discharged.
    pub fn try_discharge(&mut self, guard: &mut Guard) -> bool {
        match &guard.kind {
            GuardKind::Type { value, expected } => {
                if let Some((_, proven)) = self.type_info.iter().find(|(v, _)| *v == *value) {
                    if proven.is_subtype(expected) {
                        guard.discharged = true;
                        return true;
                    }
                }
            }
            GuardKind::Shape { value, shape } => {
                if let Some((_, Type::ShapeObject(s))) = self.type_info.iter().find(|(v, _)| *v == *value) {
                    if *s == shape.0 {
                        guard.discharged = true;
                        return true;
                    }
                }
            }
            GuardKind::ElemKind { value, kind } => {
                if let Some((_, Type::ArrayObject(k))) = self.type_info.iter().find(|(v, _)| *v == *value) {
                    if *k == *kind {
                        guard.discharged = true;
                        return true;
                    }
                }
            }
            GuardKind::Bounds { index, length } => {
                // Discharge if we can prove index < length from type ranges
                let index_ty = self.type_info.iter().find(|(v, _)| *v == *index).map(|(_, t)| t);
                let length_ty = self.type_info.iter().find(|(v, _)| *v == *length).map(|(_, t)| t);
                if let (Some(Type::I32 { range: Some((ilo, ihi)) }), Some(Type::I32 { range: Some((llo, lhi)) })) = (index_ty, length_ty) {
                    if ihi < llo {
                        guard.discharged = true;
                        return true;
                    }
                }
                if let (Some(Type::U32 { range: Some((ilo, ihi)) }), Some(Type::U32 { range: Some((llo, lhi)) })) = (index_ty, length_ty) {
                    if ihi < llo {
                        guard.discharged = true;
                        return true;
                    }
                }
            }
            GuardKind::NotNull { value } => {
                // Discharge if the proven type is provably non-null (not Null, Undefined, JxValue, or Top)
                if let Some((_, ty)) = self.type_info.iter().find(|(v, _)| *v == *value) {
                    if Self::is_proven_non_null(ty) {
                        guard.discharged = true;
                        return true;
                    }
                }
            }
            GuardKind::NotUndefined { value } => {
                // Discharge if the proven type is provably not undefined
                if let Some((_, ty)) = self.type_info.iter().find(|(v, _)| *v == *value) {
                    if Self::is_proven_not_undefined(ty) {
                        guard.discharged = true;
                        return true;
                    }
                }
            }
            GuardKind::Range { value, lo, hi } => {
                // Discharge when the proven type carries a *bounded* range that
                // already sits inside [lo, hi]. An unbounded `I32 { range: None }`
                // proves nothing about overflow, so it leaves the pin in place —
                // which is the whole point of partial discharge: a range proof
                // that covers the add but not the multiply still pays for the
                // multiply.
                if let Some((_, ty)) = self.type_info.iter().find(|(v, _)| *v == *value) {
                    let inside = match ty {
                        Type::I32 { range: Some((a, b)) } => {
                            (*a as i64) >= *lo && (*b as i64) <= *hi
                        }
                        Type::U32 { range: Some((a, b)) } => {
                            (*a as i64) >= *lo && (*b as i64) <= *hi
                        }
                        Type::I64 { range: Some((a, b)) } => *a >= *lo && *b <= *hi,
                        _ => false,
                    };
                    if inside {
                        guard.discharged = true;
                        return true;
                    }
                }
            }
            GuardKind::NonNaN { value } => {
                // Discharge when the proven type excludes NaN outright.
                if let Some((_, ty)) = self.type_info.iter().find(|(v, _)| *v == *value) {
                    if matches!(
                        ty,
                        Type::OrderedF64
                            | Type::NonNaNNonNegZeroF64
                            | Type::I32 { .. }
                            | Type::U32 { .. }
                            | Type::I64 { .. }
                            | Type::Bool
                    ) {
                        guard.discharged = true;
                        return true;
                    }
                }
            }
            GuardKind::NonNegZero { value } => {
                // Discharge only on the strongest refinement: `NonNaNNonNegZeroF64`
                // excludes NaN, `-0` and every negative value, which is exactly
                // what licenses verbatim C `double` semantics.
                if let Some((_, ty)) = self.type_info.iter().find(|(v, _)| *v == *value) {
                    if matches!(ty, Type::NonNaNNonNegZeroF64) {
                        guard.discharged = true;
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Check if a type is provably non-null (cannot be Null or Undefined).
    fn is_proven_non_null(ty: &Type) -> bool {
        matches!(ty,
            Type::I32 { .. } | Type::U32 { .. } | Type::I64 { .. }
            | Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64
            | Type::Bool
            | Type::ShapeObject(_) | Type::ShapeUnion(_) | Type::GenericObject
            | Type::ArrayObject(_) | Type::MapObject(_, _) | Type::SetObject(_)
            | Type::WeakMapObject | Type::Latin1String | Type::UTF16String
            | Type::RopeString(_) | Type::ClosureObject(_) | Type::FunctionObject(_)
        ) && !matches!(ty, Type::Null | Type::Undefined | Type::JxValue | Type::Top | Type::Bot)
    }

    /// Check if a type is provably not undefined.
    fn is_proven_not_undefined(ty: &Type) -> bool {
        !matches!(ty, Type::Undefined | Type::JxValue | Type::Top | Type::Bot)
    }

    pub fn record_type(&mut self, vreg: VReg, ty: Type) {
        self.type_info.push((vreg, ty));
    }

    /// Get all type info for a given vreg (most recent first)
    pub fn type_of(&self, vreg: VReg) -> Option<&Type> {
        self.type_info.iter().rev().find(|(v, _)| *v == vreg).map(|(_, t)| t)
    }
}

// ---------------------------------------------------------------------------
// Dominators over the Braun CFG
// ---------------------------------------------------------------------------

/// The position of `bid` within `func.blocks`.
///
/// The Braun builder numbers blocks in creation order, so `BId(i)` is normally
/// `blocks[i]`; a function assembled by any other route is resolved by search
/// rather than assumed, so a mismatched id fails the proof closed instead of
/// silently attributing a definition to the wrong block.
fn block_index(func: &Function, bid: BId) -> Option<usize> {
    let idx = bid.0 as usize;
    if idx < func.blocks.len() && func.blocks[idx].id == bid {
        return Some(idx);
    }
    func.blocks.as_slice().iter().position(|b| b.id == bid)
}

/// Immediate dominators of a Braun CFG, one entry per block index.
///
/// Iterative Cooper-Harvey-Kennedy over reverse post-order — the same
/// algorithm `ir::pcssa::verify_dominance::{compute_dominators, dominates}`
/// runs over the PC-SSA CFG. The legacy Braun CFG carried no dominance code
/// (its `loop_depth` is a nesting *count*, not a dominance relation), and a
/// hoisting proof needs the real thing: only a definition that dominates the
/// guard is guaranteed to be the value the guard reads.
///
/// The entry dominates itself. A block the entry cannot reach has no dominator
/// and therefore dominates nothing, so an unreachable definition fails the
/// proof closed.
pub fn compute_dominators(func: &Function) -> Vec<Option<usize>> {
    let n = func.blocks.as_slice().len();
    let mut idom = vec![None; n];
    let entry = match block_index(func, func.entry) {
        Some(e) => e,
        None => return idom,
    };

    // Post-order over `successors` (iterative, so a deep CFG cannot blow the
    // stack); reverse post-order is the fixpoint's iteration order, which
    // makes both the result and the first reported refusal deterministic.
    let mut post: Vec<usize> = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut stack = vec![(entry, false)];
    while let Some((b, expanded)) = stack.pop() {
        if expanded {
            post.push(b);
            continue;
        }
        if seen[b] {
            continue;
        }
        seen[b] = true;
        stack.push((b, true));
        for succ in func.blocks[b].successors.iter().rev() {
            if let Some(s) = block_index(func, *succ) {
                if !seen[s] {
                    stack.push((s, false));
                }
            }
        }
    }

    let rpo: Vec<usize> = post.into_iter().rev().collect();
    let mut rpo_pos = vec![usize::MAX; n];
    for (pos, &b) in rpo.iter().enumerate() {
        rpo_pos[b] = pos;
    }

    idom[entry] = Some(entry);
    // Cooper-Harvey-Kennedy converges in at most `n` passes (each pass only
    // moves an idom further up the tree). A CFG whose dominators do not settle
    // is malformed, and the answer fails closed: with no dominators at all,
    // nothing is mistaken for a dominating definition.
    let mut changed = true;
    let mut passes = 0;
    while changed {
        changed = false;
        passes += 1;
        if passes > n + 4 {
            return vec![None; n];
        }
        for &b in rpo.iter() {
            if b == entry {
                continue;
            }
            let mut new_idom: Option<usize> = None;
            for p in func.blocks[b].predecessors.iter() {
                let Some(p) = block_index(func, *p) else { continue };
                if !seen[p] || idom[p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => intersect(cur, p, &idom, &rpo_pos, entry),
                });
            }
            if new_idom.is_some() && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

/// The nearest common dominator of two blocks (CHK's intersect).
///
/// Both fingers walk *up* the dominator tree, so the finger deeper in reverse
/// post-order moves first — a dominator always precedes the block it
/// dominates. The entry, whose own idom is itself, is the fixed point every
/// reachable chain reaches. A finger whose idom is missing (only a malformed
/// CFG) steps to the entry: a coarse but sound answer, and one that keeps the
/// walk terminating rather than spinning the compile.
fn intersect(
    mut a: usize,
    mut b: usize,
    idom: &[Option<usize>],
    rpo_pos: &[usize],
    entry: usize,
) -> usize {
    while a != b {
        if rpo_pos[a] > rpo_pos[b] {
            a = idom[a].unwrap_or(entry);
        } else {
            b = idom[b].unwrap_or(entry);
        }
    }
    a
}

/// True when block `a` dominates block `b`; a block dominates itself.
pub fn dominates(idom: &[Option<usize>], a: usize, b: usize) -> bool {
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        match idom.get(cur).copied().flatten() {
            Some(next) if next != cur => cur = next,
            _ => return false,
        }
    }
}

/// Where a VReg — read in the scope of one block — is defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefSite {
    /// The op at `index` of `block`.
    Op { block: usize, index: usize },
    /// The parameter at `index` of `block`: a merge of its predecessors'
    /// arguments, or a function parameter when `block` is the entry.
    Param { block: usize, index: usize },
}

impl DefSite {
    /// The block holding the definition.
    pub fn block(&self) -> usize {
        match *self {
            DefSite::Op { block, .. } | DefSite::Param { block, .. } => block,
        }
    }
}

/// The definition of `vreg` as read in `from`: the closest block on `from`'s
/// dominator chain — `from` included — that defines it.
///
/// Braun VRegs are **block-local** (`Block::add_op` numbers an op's result
/// `params.len() + ops.len()` inside its own block, and `new_block` renumbers
/// a block's parameters from zero), so a VReg number alone does not name a
/// value: the same number is a different value in every block. The definition
/// is therefore resolved *relative to the reading block*, walking up the
/// dominator chain. A VReg no dominating block defines has no definition here,
/// which fails the proof closed instead of guessing a block.
pub fn def_site(
    func: &Function,
    idom: &[Option<usize>],
    from: BId,
    vreg: VReg,
) -> Option<DefSite> {
    let mut cur = block_index(func, from)?;
    loop {
        let block = &func.blocks[cur];
        let idx = vreg.0 as usize;
        if let Some((pv, _)) = block.params.get(idx) {
            if *pv == vreg {
                return Some(DefSite::Param { block: cur, index: idx });
            }
        }
        let oi = idx - block.params.len();
        if oi < block.ops.len() {
            return Some(DefSite::Op { block: cur, index: oi });
        }
        match idom.get(cur).copied().flatten() {
            Some(next) if next != cur => cur = next,
            _ => return None,
        }
    }
}

/// True when an instruction can invalidate a property a guard checks, and so
/// must not be allowed to sit between a hoisted check and the guard's site.
///
/// This is the crate's reorder rule (`ir::pcssa::effects::can_commute`) read
/// from the guard's side: a guard is a pure read of the value it checks, so
/// anything that writes, allocates (the rule refuses to commute across MayGC),
/// calls or otherwise runs unknown code, is observable, or transfers control
/// on failure does not commute with it. Everything else — constants,
/// arithmetic, conversions, comparisons, loads — is pure and is listed
/// explicitly; an op this list does not name is treated as invalidating, so a
/// new opcode fails closed rather than silently commuting.
fn op_may_invalidate(op: &Op) -> bool {
    !matches!(
        op,
        Op::ConstInt { .. }
            | Op::ConstFloat { .. }
            | Op::ConstBool { .. }
            | Op::ConstNull
            | Op::ConstUndefined
            | Op::ConstString { .. }
            | Op::I32Add { .. }
            | Op::I32Sub { .. }
            | Op::I32Mul { .. }
            | Op::I32And { .. }
            | Op::I32Or { .. }
            | Op::I32Xor { .. }
            | Op::I32Wrap { .. }
            | Op::I32ShlImm { .. }
            | Op::I32SarImm { .. }
            | Op::I32ShrUImm { .. }
            | Op::F64Add { .. }
            | Op::F64Sub { .. }
            | Op::F64Mul { .. }
            | Op::F64Div { .. }
            | Op::F64Mod { .. }
            | Op::I32ToF64 { .. }
            | Op::F64ToI32 { .. }
            | Op::I32Eq { .. }
            | Op::I32Ne { .. }
            | Op::I32Lt { .. }
            | Op::I32Le { .. }
            | Op::I32Gt { .. }
            | Op::I32Ge { .. }
            | Op::F64Eq { .. }
            | Op::F64Lt { .. }
            | Op::F64Le { .. }
            | Op::Load { .. }
            | Op::LoadElem { .. }
            | Op::ArrayLength { .. }
            | Op::FuncAddr { .. }
            | Op::GlobalBase
            | Op::Branch { .. }
            | Op::Jump { .. }
            | Op::Return { .. }
    )
}

/// The blocks from which `to` is reachable, `to` included (reverse walk over
/// `predecessors`).
fn reaches(func: &Function, to: usize) -> Vec<bool> {
    let n = func.blocks.as_slice().len();
    let mut out = vec![false; n];
    if to >= n {
        return out;
    }
    out[to] = true;
    let mut stack = vec![to];
    while let Some(b) = stack.pop() {
        for p in func.blocks[b].predecessors.iter() {
            if let Some(p) = block_index(func, *p) {
                if !out[p] {
                    out[p] = true;
                    stack.push(p);
                }
            }
        }
    }
    out
}

/// The blocks reachable from `from`, `from` included (forward walk over
/// `successors`).
fn reachable_from(func: &Function, from: usize) -> Vec<bool> {
    let n = func.blocks.as_slice().len();
    let mut out = vec![false; n];
    if from >= n {
        return out;
    }
    out[from] = true;
    let mut stack = vec![from];
    while let Some(b) = stack.pop() {
        for s in func.blocks[b].successors.iter() {
            if let Some(s) = block_index(func, *s) {
                if !out[s] {
                    out[s] = true;
                    stack.push(s);
                }
            }
        }
    }
    out
}

/// Why a hoist proof refused a guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoistRefusal {
    /// No definition of the operand dominates the guard's block from outside
    /// every loop: the operand is a loop-carried merge, is defined inside the
    /// loop, or is not defined at all.
    NoDominatingDef,
    /// An instruction that can execute between the definition and the guard
    /// does not commute with the guard's read.
    InterveningEffect { block: BId },
    /// The guard reads an invalidation dependency it cannot name, so no
    /// registry can be shown to cover it.
    UnnameableDependency,
    /// No registered trigger covers one of the guard's dependencies.
    UncoveredInvalidation,
    /// No epoch was recorded for a shape the guard depends on, or the shape's
    /// epoch has moved since the guard was validated against it.
    StaleEpoch { shape: crate::ssa::braun::ShapeId },
}

/// The three independent legs of the proof a discharged guard needs.
///
/// `discharged` is what `build_trap_table` keys on to **drop a guard's trap
/// entry**, so it may only be set when every leg holds: a definition that
/// dominates the guard from outside every loop (the value cannot change
/// between iterations), no intervening instruction that could invalidate the
/// property, and an invalidation story the runtime actually tracks. Any leg
/// failing leaves the guard's check — and its trap entry — in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HoistProof {
    /// A dominating, non-loop-carried definition of every operand.
    pub dominance: bool,
    /// Nothing between that definition and the guard can invalidate the
    /// property the guard checks.
    pub effect: bool,
    /// Every dependency the guard names is covered by a registered trigger and
    /// its shape epoch is still the one the guard was validated against.
    pub invalidation: bool,
}

impl HoistProof {
    /// True only when all three legs hold.
    pub fn holds(&self) -> bool {
        self.dominance && self.effect && self.invalidation
    }
}

/// What one hoist pass did, for the measurement that reports it.
///
/// A refused guard is never counted as a closed gap: the discharged count is
/// the number of guards whose checks were *proven* redundant, which is the
/// only number that may be quoted as measurement integrity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HoistReport {
    /// Guards this pass discharged (their check is proven redundant).
    pub discharged: u32,
    /// Guards this pass refused (they keep their check and their trap entry).
    pub retained: u32,
}

pub struct GuardHoister;

impl GuardHoister {
    /// Hoist loop-invariant guards out of loops — **only with a proof**.
    ///
    /// A guard is marked discharged when [`GuardHoister::proof`] holds for it.
    /// Otherwise it is left exactly as it was: its check stays in the loop and
    /// `build_trap_table` keeps its trap entry, because a dropped entry is a
    /// trap with no resume recipe.
    ///
    /// This entry point supplies no invalidation state, so a guard that names
    /// a shape dependency fails the invalidation leg closed. Callers that can
    /// supply the registry and the epochs the guards were validated against
    /// use [`GuardHoister::hoist_with_registry`].
    pub fn hoist(func: &Function, guards: &mut [Guard]) -> HoistReport {
        Self::hoist_with_registry(func, guards, &InvalidationRegistry::new(), &[])
    }

    /// [`GuardHoister::hoist`] with the invalidation state the proof's third
    /// leg needs: the triggers the runtime can deliver, and the epoch each
    /// shape was at when the guard's assumption was taken.
    pub fn hoist_with_registry(
        func: &Function,
        guards: &mut [Guard],
        registry: &InvalidationRegistry,
        epochs: &[GuardEpoch],
    ) -> HoistReport {
        let mut report = HoistReport::default();
        let idom = compute_dominators(func);
        for guard in guards.iter_mut() {
            if guard.discharged {
                continue;
            }
            let Some(bi) = block_index(func, guard.block) else {
                report.retained += 1;
                continue;
            };
            // Only a guard inside a loop has anything to hoist.
            if func.blocks[bi].loop_depth == 0 {
                report.retained += 1;
                continue;
            }
            if Self::proof_with(func, &idom, guard, registry, epochs).holds() {
                guard.discharged = true;
                report.discharged += 1;
            } else {
                report.retained += 1;
            }
        }
        report
    }

    /// The proof for one guard, with no invalidation state (see
    /// [`GuardHoister::hoist`]).
    pub fn proof(func: &Function, guard: &Guard) -> HoistProof {
        Self::proof_with(
            func,
            &compute_dominators(func),
            guard,
            &InvalidationRegistry::new(),
            &[],
        )
    }

    /// The proof for one guard against explicit invalidation state.
    pub fn proof_with(
        func: &Function,
        idom: &[Option<usize>],
        guard: &Guard,
        registry: &InvalidationRegistry,
        epochs: &[GuardEpoch],
    ) -> HoistProof {
        let dominance = Self::dominance_leg(func, idom, guard).is_some();
        HoistProof {
            dominance,
            // The effect leg is only meaningful once a definition is known.
            effect: dominance && Self::effect_leg(func, idom, guard),
            invalidation: Self::invalidation_leg(guard, registry, epochs),
        }
    }

    /// Why the proof refused `guard`, or `None` when it holds.
    pub fn refusal(
        func: &Function,
        guard: &Guard,
        registry: &InvalidationRegistry,
        epochs: &[GuardEpoch],
    ) -> Option<HoistRefusal> {
        let idom = compute_dominators(func);
        if Self::dominance_leg(func, &idom, guard).is_none() {
            return Some(HoistRefusal::NoDominatingDef);
        }
        if !Self::effect_leg(func, &idom, guard) {
            return Some(HoistRefusal::InterveningEffect { block: guard.block });
        }
        Self::invalidation_refusal(guard, registry, epochs)
    }

    /// Leg 1 — dominance. Every operand's definition must dominate the guard's
    /// block and sit outside every loop, so the value the guard reads is the
    /// one that definition produced and cannot change between iterations.
    ///
    /// "Outside every loop" is checked as `loop_depth == 0`: a block no loop
    /// contains executes exactly once per invocation, so its definitions are
    /// fixed for the whole of it. A definition inside the loop — including a
    /// loop header's parameter, which is the merge of the pre-loop value and
    /// every back-edge value — is re-evaluated per iteration and proves
    /// nothing. Returns the definition sites the effect leg must consider.
    fn dominance_leg(
        func: &Function,
        idom: &[Option<usize>],
        guard: &Guard,
    ) -> Option<Vec<DefSite>> {
        let gb = block_index(func, guard.block)?;
        let mut sites: Vec<DefSite> = Vec::new();
        let operand = |value: VReg| -> Option<DefSite> {
            let site = def_site(func, idom, guard.block, value)?;
            let db = site.block();
            if !dominates(idom, db, gb) {
                return None;
            }
            if func.blocks[db].loop_depth != 0 {
                return None;
            }
            Some(site)
        };
        match &guard.kind {
            GuardKind::Type { value, .. }
            | GuardKind::Shape { value, .. }
            | GuardKind::ElemKind { value, .. }
            | GuardKind::NotNull { value }
            | GuardKind::NotUndefined { value }
            | GuardKind::Range { value, .. }
            | GuardKind::NonNaN { value, .. }
            | GuardKind::NonNegZero { value, .. } => {
                sites.push(operand(*value)?);
            }
            GuardKind::Bounds { index, length } => {
                sites.push(operand(*index)?);
                sites.push(operand(*length)?);
            }
        }
        Some(sites)
    }

    /// Leg 2 — effects. No instruction that can execute between a definition
    /// and the guard may invalidate the property the guard checks.
    ///
    /// The intervening instructions are over-approximated as every op of every
    /// block that lies on some path from a definition to the guard — which,
    /// for a guard inside a loop, is the whole loop, back edge included. In
    /// the definition's own block only the ops *after* the definition count
    /// (nothing before it can affect a value that does not exist yet); in the
    /// guard's block the ops after the guard count too, because a block in a
    /// loop runs again.
    fn effect_leg(func: &Function, idom: &[Option<usize>], guard: &Guard) -> bool {
        let Some(sites) = Self::dominance_leg(func, idom, guard) else {
            return false;
        };
        let Some(gb) = block_index(func, guard.block) else {
            return false;
        };
        let guard_in_loop = func.blocks[gb].loop_depth > 0;
        let to_guard = reaches(func, gb);
        for site in &sites {
            let db = site.block();
            let from_def = reachable_from(func, db);
            for bi in 0..func.blocks.as_slice().len() {
                if !from_def[bi] || !to_guard[bi] {
                    continue;
                }
                let block = &func.blocks[bi];
                // Ops before the definition cannot invalidate its result.
                let start = if bi == db {
                    match *site {
                        DefSite::Op { index, .. } => index + 1,
                        DefSite::Param { .. } => 0,
                    }
                } else {
                    0
                };
                // Ops after the guard run again before the guard's next
                // iteration, so they count too — unless the guard's block is
                // not in a loop, in which case they never precede it.
                let end = if bi == gb && !guard_in_loop {
                    guard.op_index.min(block.ops.len())
                } else {
                    block.ops.len()
                };
                for op in block.ops.as_slice().iter().take(end).skip(start) {
                    if op_may_invalidate(op) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Leg 3 — invalidation. Every dependency the guard reads must be one a
    /// registered trigger can retract (BASELINE C2: a specialization nothing
    /// can retract is a stale access waiting to happen), and every shape it
    /// depends on must still be at the epoch the guard was validated against
    /// (the C2 re-check point: the guard is re-evaluated, never assumed).
    fn invalidation_leg(
        guard: &Guard,
        registry: &InvalidationRegistry,
        epochs: &[GuardEpoch],
    ) -> bool {
        Self::invalidation_refusal(guard, registry, epochs).is_none()
    }

    /// The invalidation leg's refusal, or `None` when it holds.
    fn invalidation_refusal(
        guard: &Guard,
        registry: &InvalidationRegistry,
        epochs: &[GuardEpoch],
    ) -> Option<HoistRefusal> {
        // A guard that reads a dependency it cannot name fails closed: no
        // registry can be shown to cover it.
        let keys = match guard.kind.invalidation_keys() {
            Some(keys) => keys,
            None => return Some(HoistRefusal::UnnameableDependency),
        };
        for key in &keys {
            if !registry.covers(key) {
                return Some(HoistRefusal::UncoveredInvalidation);
            }
        }
        for shape in keys.iter().filter_map(InvalidationKey::shape) {
            match epochs.iter().find(|e| e.shape == shape) {
                Some(e) if e.is_current() => {}
                _ => return Some(HoistRefusal::StaleEpoch { shape }),
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Trap sites (pass 16 input)
// ---------------------------------------------------------------------------

/// What kind of failure a trap site represents.
///
/// The distinction is what the deopt bridge turns on: a **guard** is a
/// speculation a tier made about a value, so a failed guard is a *deopt* — the
/// resumer rebuilds the canonical state and resumes at the pre-op T2 point
/// (INVARIANT 7). Everything else is a genuine runtime error of the subset
/// (an overflow, a divide by zero, an exhausted heap or stack), which traps
/// cleanly in every tier and must never be "resumed": resuming one would only
/// re-trap in the tier it recovers into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapFamily {
    /// A `Guard*` op: a speculation about a value's type, shape, element kind,
    /// bounds or nullishness.
    Guard,
    /// A checked arithmetic op that overflowed its proven range.
    Overflow,
    /// An integer divide/modulo by zero.
    DivZero,
    /// The bump-allocation heap is exhausted.
    HeapOverflow,
    /// The native stack is exhausted (unbounded recursion).
    StackOverflow,
}

/// One site the body can trap at: the op that needs the check, the trap id the
/// lowering minted for it, and the family of failure it represents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrapSite {
    pub trap: TrapId,
    pub block: BId,
    /// Index of the op within `block`. INVARIANT 7: the resume point *precedes*
    /// this op.
    pub op_index: usize,
    pub reason: DeoptReason,
    pub family: TrapFamily,
}

/// Every trap site the IR itself carries, in `(block, op)` order.
///
/// These are the sites whose trap id the lowering minted, so a trap table can
/// be populated for each of them without inventing an id: the six `Guard*`
/// ops (the resumable family — a failed guard is a deopt) and the three
/// checked arithmetic ops (an overflow is a runtime error, not a speculation
/// violation). The synthetic traps a backend mints for a divide by zero, an
/// exhausted heap or an exhausted stack are *not* IR sites — their ids belong
/// to the tier that mints them, and they never resume.
pub fn trap_sites(func: &Function) -> Vec<TrapSite> {
    let mut out = Vec::new();
    for block in func.blocks.as_slice() {
        for (oi, op) in block.ops.as_slice().iter().enumerate() {
            let (trap, reason, family) = match op {
                Op::GuardType { trap, .. } => (*trap, DeoptReason::TypeMismatch, TrapFamily::Guard),
                Op::GuardShape { trap, .. } => (*trap, DeoptReason::TypeMismatch, TrapFamily::Guard),
                Op::GuardElemKind { trap, .. } => (*trap, DeoptReason::TypeMismatch, TrapFamily::Guard),
                Op::GuardBounds { trap, .. } => (*trap, DeoptReason::BoundsCheck, TrapFamily::Guard),
                Op::GuardNotNull { trap, .. } => (*trap, DeoptReason::NullCheck, TrapFamily::Guard),
                Op::GuardNotUndefined { trap, .. } => {
                    (*trap, DeoptReason::UndefinedCheck, TrapFamily::Guard)
                }
                Op::CheckedI32Add { trap, .. }
                | Op::CheckedI32Sub { trap, .. }
                | Op::CheckedI32Mul { trap, .. } => (*trap, DeoptReason::Overflow, TrapFamily::Overflow),
                _ => continue,
            };
            out.push(TrapSite { trap, block: block.id, op_index: oi, reason, family });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Frame recipes (Readme.md Part 4.2, INVARIANT 7)
// ---------------------------------------------------------------------------

/// The `KIND` byte of a frame-recipe record. The numeric values are
/// `ssa::braun`'s `RECIPE_KIND_*` constants; they are re-exported here so a
/// consumer of a recipe does not have to reach into the SSA module for them.
pub const KIND_REG: u8 = crate::ssa::braun::RECIPE_KIND_REG;
/// The value lives in a frame spill slot.
pub const KIND_STACK: u8 = crate::ssa::braun::RECIPE_KIND_STACK;
/// The value is a compile-time constant.
pub const KIND_CONST: u8 = crate::ssa::braun::RECIPE_KIND_CONST;
/// The value is remapped onto a canonical slot.
pub const KIND_MAP: u8 = crate::ssa::braun::RECIPE_KIND_MAP;
/// Bytes per record.
pub const RECIPE_RECORD_LEN: usize = crate::ssa::braun::RECIPE_LEN;

/// The `b` byte a `KIND_CONST` record carries when the value has no sound
/// constant to name. Reserved so a malformed recipe can never be mistaken for
/// a well-formed one: the audit rejects it.
pub const RECIPE_UNSOUND: u8 = 0xFF;

/// The base of the register-number space a `KIND_REG` record's `b` byte uses
/// for the XMM file. `0..16` name general-purpose registers; `16 + x` names
/// `xmm(x)`. T1 is the only tier that emits a recipe, so the extension is
/// T1's to define (Readme.md Part 4.2: "the recipe is only interpretable
/// against the tier that built it").
pub const XMM_REG_TAG: u8 = 16;

/// One parsed frame-recipe record: the 3-byte `{KIND, a, b}` unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecipeRecord {
    pub kind: u8,
    /// The local VReg the record describes.
    pub vreg: VReg,
    /// The `KIND`-dependent payload: a register number, a spill-slot index, a
    /// constant index, or a canonical slot.
    pub b: u8,
}

/// Parse a flat recipe byte string into records.
///
/// `None` when the string is not a whole number of 3-byte records — a recipe
/// that does not parse cannot be resumed from, and the caller must leave its
/// guard aborting rather than guess.
pub fn parse_recipe(bytes: &[u8]) -> Option<Vec<RecipeRecord>> {
    if bytes.len() % RECIPE_RECORD_LEN != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / RECIPE_RECORD_LEN);
    for chunk in bytes.chunks_exact(RECIPE_RECORD_LEN) {
        out.push(RecipeRecord { kind: chunk[0], vreg: VReg(chunk[1] as u32), b: chunk[2] });
    }
    Some(out)
}

/// Where the failing frame can read a live value from.
///
/// One variant per sound source; a value with none of these is a value the
/// resumer cannot rebuild, and its guard keeps aborting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueSource {
    /// A general-purpose register, by x86-64 register number.
    Gpr(u8),
    /// An XMM register, by number.
    Xmm(u8),
    /// A frame slot, as a negative `rbp`-relative offset in the failing frame.
    Slot(i32),
    /// A rematerializable constant.
    Const(i64),
    /// The value already sits at its canonical home, so nothing moves. Only a
    /// `KIND_MAP` record whose canonical slot coincides with the failing
    /// frame's slot can claim this.
    InPlace,
}

/// The verdict of auditing one trap entry's frame recipe.
///
/// A recipe is sound when every one of its records names a value the failing
/// frame can actually supply *and* the canonical frame can actually place.
/// Anything else is a guard that keeps aborting: a wrong resume is a wrong
/// answer, which is strictly worse than a clean trap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipeAudit {
    /// The parsed records, in recipe order.
    pub records: Vec<RecipeRecord>,
    /// Where each record's value can be read from, parallel to `records`.
    /// `None` marks the record unsound.
    pub sources: Vec<Option<ValueSource>>,
}

impl RecipeAudit {
    /// True when every record is sound, so the entry can be resumed from.
    pub fn is_sound(&self) -> bool {
        !self.records.is_empty() && self.sources.iter().all(|s| s.is_some())
    }

    /// The records that are not sound, for the report that names which guards
    /// still abort and why.
    pub fn unsound(&self) -> Vec<RecipeRecord> {
        self.records
            .iter()
            .zip(self.sources.iter())
            .filter(|(_, s)| s.is_none())
            .map(|(r, _)| *r)
            .collect()
    }
}

/// Audit one trap entry's frame recipe.
///
/// * `home_of` answers where a live value sits in the failing frame, from the
///   allocation that built the recipe. A `KIND_REG`/`KIND_STACK` record is
///   sound only when the allocation *agrees* with the register or slot the
///   record names — the audit verifies the recipe against the frame rather
///   than trusting it.
/// * `const_of` answers the constant a value rematerializes from, when it has
///   no register or slot home.
/// * `canonical_slot_of` answers the canonical slot the rebuilt frame assigns
///   a value, which is what makes a `KIND_MAP` record's "already in place"
///   claim checkable.
///
/// A recipe that does not parse, or that carries a record none of the three
/// can answer, audits unsound: the guard keeps aborting.
pub fn audit_recipe(
    bytes: &[u8],
    home_of: impl Fn(VReg) -> Option<ValueSource>,
    const_of: impl Fn(VReg) -> Option<i64>,
    canonical_slot_of: impl Fn(VReg) -> Option<i32>,
) -> RecipeAudit {
    let records = match parse_recipe(bytes) {
        Some(r) => r,
        None => {
            return RecipeAudit { records: Vec::new(), sources: Vec::new() };
        }
    };
    let mut sources = Vec::with_capacity(records.len());
    for r in &records {
        let src = match r.kind {
            KIND_REG => {
                // `b` in `0..16` names a GPR; `16 + x` names `xmm(x)`.
                let want = if r.b < XMM_REG_TAG {
                    if r.b < 16 {
                        Some(ValueSource::Gpr(r.b))
                    } else {
                        None
                    }
                } else if r.b - XMM_REG_TAG < 16 {
                    Some(ValueSource::Xmm(r.b - XMM_REG_TAG))
                } else {
                    None
                };
                match want {
                    Some(w) if home_of(r.vreg) == Some(w) => Some(w),
                    _ => None,
                }
            }
            KIND_STACK => {
                // `b` is a spill-slot index; the failing frame's slot `i` sits
                // at `-(8 * (i + 1))`, the same formula every tier's frame
                // layout uses.
                let want = ValueSource::Slot(-(8 * (r.b as i32 + 1)));
                if home_of(r.vreg) == Some(want) {
                    Some(want)
                } else {
                    None
                }
            }
            KIND_CONST => {
                if r.b == RECIPE_UNSOUND {
                    None
                } else {
                    const_of(r.vreg).map(ValueSource::Const)
                }
            }
            KIND_MAP => {
                // A remap names a destination, not a source. It is sound only
                // when the failing frame's slot `b` *is* the canonical home of
                // `a`, in which case the value is already in place and nothing
                // moves. Under any other layout the record would have the
                // resumer invent a value, so it audits unsound.
                let failing = -(8 * (r.b as i32 + 1));
                match canonical_slot_of(r.vreg) {
                    Some(off) if off == failing => Some(ValueSource::InPlace),
                    _ => None,
                }
            }
            // Any other `KIND` byte — including the reserved unsound marker a
            // builder emits for a value it cannot describe — is not a record
            // this format defines.
            _ => None,
        };
        sources.push(src);
    }
    RecipeAudit { records, sources }
}

// ---------------------------------------------------------------------------
// Property-guard invalidation (BASELINE C2, finding F3)
// ---------------------------------------------------------------------------

/// A runtime event that can retract a specialized property access.
///
/// This is the *trigger* half of the C2 invalidation contract: the enumerated
/// set of things the engine can observe happening to an object. A guard
/// recipe is only sound if every dependency it reads is covered by at least
/// one of these (see [`InvalidationRegistry::uncovered`]) — a specialized
/// access nothing can retract is a stale access waiting to happen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InvalidationTrigger {
    /// `Object.setPrototypeOf` / `__proto__ =` mutated the prototype of an
    /// object whose header carries `shape`.
    ProtoMutation { shape: crate::ssa::braun::ShapeId },
    /// A field was added to (or removed from) an object of `shape`, i.e. the
    /// object transitioned to a different shape.
    ShapeTransition { shape: crate::ssa::braun::ShapeId },
    /// `delete obj[k]` removed an own property from an object of `shape`.
    PropertyDelete { shape: crate::ssa::braun::ShapeId },
    /// `Object.defineProperty` / `Object.preventExtensions` reconfigured a
    /// descriptor on an object of `shape` (writable/enumerable/configurable,
    /// or data↔accessor).
    DescriptorChange { shape: crate::ssa::braun::ShapeId },
    /// The world policy or realm changed: every specialization is retracted.
    WorldChange,
}

/// What one guard recipe depends on, at the granularity an invalidation must
/// name. Derived from the recipe's guards (see
/// `ic::guard_recipes::PropertyGuardRecipe::invalidation_keys`); kept here,
/// beside the trigger vocabulary, so the two halves of the contract live
/// together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InvalidationKey {
    /// The receiver's exact shape.
    Shape(crate::ssa::braun::ShapeId),
    /// The prototype chain rooted at `shape`.
    PrototypeChain(crate::ssa::braun::ShapeId),
    /// The own-property descriptor at static key `key` on `shape`.
    Descriptor {
        shape: crate::ssa::braun::ShapeId,
        key: u32,
    },
    /// The absence of unknown calls in the specialized region.
    NoUnknownCall,
}

impl InvalidationKey {
    /// The shape this key depends on, when it depends on one.
    pub fn shape(&self) -> Option<crate::ssa::braun::ShapeId> {
        match *self {
            InvalidationKey::Shape(s)
            | InvalidationKey::PrototypeChain(s)
            | InvalidationKey::Descriptor { shape: s, .. } => Some(s),
            InvalidationKey::NoUnknownCall => None,
        }
    }
}

/// The set of invalidation triggers the runtime can actually deliver.
///
/// A registry that has not registered a trigger answers `false` for every key
/// only that trigger could cover, which makes an under-registered runtime
/// fail *closed*: the verifier rejects the recipe instead of admitting an
/// access nothing would ever retract.
#[derive(Debug, Clone, Default)]
pub struct InvalidationRegistry {
    triggers: Vec<InvalidationTrigger>,
}

impl InvalidationRegistry {
    pub fn new() -> Self {
        Self { triggers: Vec::new() }
    }

    /// A registry holding every trigger the engine implements today.
    pub fn full() -> Self {
        let mut r = Self::new();
        r.register(InvalidationTrigger::WorldChange);
        r
    }

    /// Register one deliverable trigger. Idempotent.
    pub fn register(&mut self, trigger: InvalidationTrigger) {
        if !self.triggers.contains(&trigger) {
            self.triggers.push(trigger);
        }
    }

    /// True when `trigger` was registered.
    pub fn is_registered(&self, trigger: &InvalidationTrigger) -> bool {
        self.triggers.contains(trigger)
    }

    pub fn triggers(&self) -> &[InvalidationTrigger] {
        &self.triggers
    }

    /// True when some registered trigger covers `key`.
    ///
    /// `WorldChange` covers everything (a global invalidation retracts every
    /// specialization); the per-shape triggers cover exactly their own shape.
    pub fn covers(&self, key: &InvalidationKey) -> bool {
        if self.is_registered(&InvalidationTrigger::WorldChange) {
            return true;
        }
        match *key {
            InvalidationKey::Shape(s) => {
                self.is_registered(&InvalidationTrigger::ShapeTransition { shape: s })
            }
            InvalidationKey::PrototypeChain(s) => {
                self.is_registered(&InvalidationTrigger::ProtoMutation { shape: s })
            }
            InvalidationKey::Descriptor { shape, .. } => {
                self.is_registered(&InvalidationTrigger::PropertyDelete { shape })
                    || self.is_registered(&InvalidationTrigger::DescriptorChange { shape })
            }
            InvalidationKey::NoUnknownCall => false,
        }
    }

    /// The keys in `keys` no registered trigger covers, in input order
    /// (duplicates preserved so a caller can report deterministically).
    pub fn uncovered(&self, keys: &[InvalidationKey]) -> Vec<InvalidationKey> {
        keys.iter()
            .filter(|k| !self.covers(k))
            .copied()
            .collect()
    }
}

/// Deterministic hash of an ordered prototype chain (root last), the value a
/// `PrototypeDeps` guard compares at runtime.
///
/// FNV-1a over the shape ids: cheap, order-sensitive, and stable across
/// processes so a cached artifact's guard names the same chain the runtime
/// built. A chain and its reverse hash differently, which is the point — the
/// guard is about the *exact* chain, not its shape set.
pub fn proto_chain_hash(chain: &[crate::ssa::braun::ShapeId]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for s in chain {
        for byte in s.0.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The prototype epoch a guard was validated against, for one shape.
///
/// A recipe learned at epoch `e` is valid only while the shape's global epoch
/// is still `e` (`dynamic::proto_invalid::global_epoch`). This is the
/// re-check point of the C2 retry rule: the guard is re-evaluated, never
/// assumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuardEpoch {
    pub shape: crate::ssa::braun::ShapeId,
    pub epoch: u32,
}

impl GuardEpoch {
    pub fn new(shape: crate::ssa::braun::ShapeId, epoch: u32) -> Self {
        Self { shape, epoch }
    }

    /// The epoch the runtime currently holds for this shape.
    pub fn current(shape: crate::ssa::braun::ShapeId) -> Self {
        Self {
            shape,
            epoch: crate::dynamic::proto_invalid::global_epoch(shape),
        }
    }

    /// True when the shape's epoch has not moved since this guard was taken.
    pub fn is_current(&self) -> bool {
        crate::dynamic::proto_invalid::global_epoch(self.shape) == self.epoch
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::braun::*;
    use crate::ir::types::Type;
    use crate::region::Region;

    fn make_func_with_blocks() -> Function {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![("x".into(), Type::I32 { range: None })]);

        // Block 0: entry, defines x (param) and some ops
        let _a = builder.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1,1)) }});
        let _b = builder.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: Type::I32 { range: None }});

        // Block 1: loop body
        let loop_block = builder.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        let exit_block = builder.new_block(vec![]);
        builder.branch(VReg(0), loop_block, exit_block);

        builder.set_current_block(loop_block);
        let _c = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0,0)) }});
        let cmp = builder.emit(Op::I32Lt { left: VReg(0), right: VReg(1) });
        builder.branch(cmp, loop_block, exit_block);

        // Block 2: exit
        builder.set_current_block(exit_block);
        builder.return_(VReg(0));

        builder.finish_function()
    }

    #[test]
    fn test_try_discharge_type() {
        let mut discharge = GuardDischarge::new();
        discharge.record_type(VReg(0), Type::I32 { range: Some((10, 20)) });

        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::Type { value: VReg(0), expected: Type::I32 { range: Some((0, 100)) } },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(discharge.try_discharge(&mut guard));
        assert!(guard.discharged);
    }

    #[test]
    fn test_try_discharge_type_fail() {
        let mut discharge = GuardDischarge::new();
        discharge.record_type(VReg(0), Type::I32 { range: Some((10, 20)) });

        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::Type { value: VReg(0), expected: Type::I32 { range: Some((0, 5)) } },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(!discharge.try_discharge(&mut guard));
        assert!(!guard.discharged);
    }

    #[test]
    fn test_try_discharge_shape() {
        let mut discharge = GuardDischarge::new();
        discharge.record_type(VReg(0), Type::ShapeObject(5));

        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::Shape { value: VReg(0), shape: ShapeId(5) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(discharge.try_discharge(&mut guard));
        assert!(guard.discharged);
    }

    #[test]
    fn test_try_discharge_elem_kind() {
        let mut discharge = GuardDischarge::new();
        discharge.record_type(VReg(0), Type::ArrayObject(crate::ir::types::ElemKind::PackedSmi));

        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::ElemKind { value: VReg(0), kind: crate::ir::types::ElemKind::PackedSmi },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(discharge.try_discharge(&mut guard));
        assert!(guard.discharged);
    }

    #[test]
    fn test_try_discharge_bounds() {
        let mut discharge = GuardDischarge::new();
        discharge.record_type(VReg(0), Type::I32 { range: Some((0, 5)) });
        discharge.record_type(VReg(1), Type::I32 { range: Some((10, 100)) });

        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::Bounds { index: VReg(0), length: VReg(1) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(discharge.try_discharge(&mut guard));
        assert!(guard.discharged);
    }

    #[test]
    fn test_try_discharge_bounds_fail() {
        let mut discharge = GuardDischarge::new();
        discharge.record_type(VReg(0), Type::I32 { range: Some((0, 50)) });
        discharge.record_type(VReg(1), Type::I32 { range: Some((10, 100)) });

        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::Bounds { index: VReg(0), length: VReg(1) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(!discharge.try_discharge(&mut guard));
        assert!(!guard.discharged);
    }

    #[test]
    fn test_try_discharge_not_null() {
        let mut discharge = GuardDischarge::new();
        discharge.record_type(VReg(0), Type::ShapeObject(5));

        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::NotNull { value: VReg(0) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(discharge.try_discharge(&mut guard));
        assert!(guard.discharged);
    }

    #[test]
    fn test_try_discharge_not_null_fail() {
        let mut discharge = GuardDischarge::new();
        discharge.record_type(VReg(0), Type::JxValue);

        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::NotNull { value: VReg(0) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(!discharge.try_discharge(&mut guard));
        assert!(!guard.discharged);
    }

    #[test]
    fn test_try_discharge_not_undefined() {
        let mut discharge = GuardDischarge::new();
        discharge.record_type(VReg(0), Type::I32 { range: None });

        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::NotUndefined { value: VReg(0) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(discharge.try_discharge(&mut guard));
        assert!(guard.discharged);
    }

    #[test]
    fn test_try_discharge_not_undefined_fail() {
        let mut discharge = GuardDischarge::new();
        discharge.record_type(VReg(0), Type::Undefined);

        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::NotUndefined { value: VReg(0) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(!discharge.try_discharge(&mut guard));
        assert!(!guard.discharged);
    }

    #[test]
    fn test_try_discharge_range() {
        let mut discharge = GuardDischarge::new();
        // A bounded range inside [lo, hi] proves the value fits.
        discharge.record_type(VReg(0), Type::I32 { range: Some((10, 20)) });
        let mut guard = Guard {
            id: TrapId(1),
            kind: GuardKind::Range { value: VReg(0), lo: 0, hi: 100 },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(discharge.try_discharge(&mut guard));
        assert!(guard.discharged);

        // A range that reaches outside [lo, hi] does not.
        let mut d2 = GuardDischarge::new();
        d2.record_type(VReg(0), Type::I32 { range: Some((10, 200)) });
        let mut g2 = Guard {
            id: TrapId(2),
            kind: GuardKind::Range { value: VReg(0), lo: 0, hi: 100 },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(!d2.try_discharge(&mut g2));
        assert!(!g2.discharged);

        // An *unbounded* range proves nothing about overflow, which is exactly
        // why an unproved add keeps its residual pin.
        let mut d3 = GuardDischarge::new();
        d3.record_type(VReg(0), Type::I32 { range: None });
        let mut g3 = Guard {
            id: TrapId(3),
            kind: GuardKind::Range { value: VReg(0), lo: i32::MIN as i64, hi: i32::MAX as i64 },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(!d3.try_discharge(&mut g3));
    }

    #[test]
    fn test_try_discharge_non_nan_and_non_neg_zero() {
        // `OrderedF64` excludes NaN but admits `-0`, so only the NaN gap closes.
        let mut d = GuardDischarge::new();
        d.record_type(VReg(0), Type::OrderedF64);
        let mut nan = Guard {
            id: TrapId(1),
            kind: GuardKind::NonNaN { value: VReg(0) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(d.try_discharge(&mut nan));
        let mut nnz = Guard {
            id: TrapId(2),
            kind: GuardKind::NonNegZero { value: VReg(0) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(!d.try_discharge(&mut nnz));

        // `NonNaNNonNegZeroF64` closes both.
        let mut d2 = GuardDischarge::new();
        d2.record_type(VReg(0), Type::NonNaNNonNegZeroF64);
        let mut nan2 = Guard {
            id: TrapId(3),
            kind: GuardKind::NonNaN { value: VReg(0) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        let mut nnz2 = Guard {
            id: TrapId(4),
            kind: GuardKind::NonNegZero { value: VReg(0) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(d2.try_discharge(&mut nan2));
        assert!(d2.try_discharge(&mut nnz2));

        // A plain `F64` closes neither.
        let mut d3 = GuardDischarge::new();
        d3.record_type(VReg(0), Type::F64);
        let mut nan3 = Guard {
            id: TrapId(5),
            kind: GuardKind::NonNaN { value: VReg(0) },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(!d3.try_discharge(&mut nan3));
    }

#[test]
    fn test_def_site_param() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![("x".into(), Type::I32 { range: None })]);
        builder.return_(VReg(0));
        let func = builder.finish_function();

        // VReg(0) read in the entry block is the entry block's parameter.
        let idom = compute_dominators(&func);
        let site = def_site(&func, &idom, BId(0), VReg(0));
        assert_eq!(site, Some(DefSite::Param { block: 0, index: 0 }));
    }

    #[test]
    fn test_def_site_op() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);
        let _const = builder.emit(Op::ConstInt { value: 42, ty: Type::I32 { range: None }});
        builder.return_(VReg(0));
        let func = builder.finish_function();

        // VReg(0) is defined by the first op of block 0 (no parameters).
        let idom = compute_dominators(&func);
        let site = def_site(&func, &idom, BId(0), VReg(0));
        assert_eq!(site, Some(DefSite::Op { block: 0, index: 0 }));
    }

    #[test]
    fn test_def_site_unknown() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);
        builder.return_(VReg(0));
        let func = builder.finish_function();

        // VReg(999) is not defined by the reading block or any dominator.
        let idom = compute_dominators(&func);
        assert_eq!(def_site(&func, &idom, BId(0), VReg(999)), None);
    }

    /// A loop whose body adds one to the induction variable, the body's view of
    /// which is an unproven `JxValue`.
    fn carried_loop(region: &mut Region) -> (Function, BId) {
        let mut builder = BraunBuilder::new(region);
        builder.start_function(FId(1), "test".into(), vec![("n".into(), Type::I32 { range: None })]);
        let zero = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) } });
        let header = builder.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        let body = builder.new_block(vec![(VReg(0), Type::JxValue)]);
        let exit = builder.new_block(vec![]);
        builder.jump_with_args(header, vec![zero]);
        builder.set_current_block(header);
        let cond = builder.emit(Op::I32Lt { left: VReg(0), right: VReg(1) });
        builder.branch_with_args(cond, body, vec![], exit, vec![]);
        builder.set_current_block(body);
        let one = builder.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        let sum = builder.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
        builder.jump_with_args(header, vec![sum]);
        builder.set_current_block(exit);
        builder.return_(VReg(0));
        (builder.finish_function(), body)
    }

    #[test]
    fn test_def_site_resolves_against_the_reading_block_not_the_first_match() {
        // The bug this replaced: the old `def_block` scanned every block for a
        // parameter numbered `vreg` and returned the *first* one, so a loop
        // body's parameter 0 was attributed to the entry block's parameter 0 —
        // a different value that happens to share the number.
        let mut region = Region::new();
        let (func, body) = carried_loop(&mut region);

        let idom = compute_dominators(&func);
        // Read in the body, VReg(0) is the body's own parameter — the
        // loop-carried merge — not the entry block's parameter `n`.
        assert_eq!(
            def_site(&func, &idom, body, VReg(0)),
            Some(DefSite::Param { block: body.0 as usize, index: 0 })
        );
    }

    #[test]
    fn test_dominators_on_a_diamond() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![("p".into(), Type::I32 { range: None })]);
        let cond = builder.emit(Op::I32Eq { left: VReg(0), right: VReg(0) });
        let then_b = builder.new_block(vec![]);
        let else_b = builder.new_block(vec![]);
        let join = builder.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        builder.branch_with_args(cond, then_b, vec![], else_b, vec![]);
        builder.set_current_block(then_b);
        let t = builder.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        builder.jump_with_args(join, vec![t]);
        builder.set_current_block(else_b);
        let e = builder.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) } });
        builder.jump_with_args(join, vec![e]);
        builder.set_current_block(join);
        builder.return_(VReg(0));
        let func = builder.finish_function();

        let idom = compute_dominators(&func);
        let (entry, then_i, else_i, join_i) =
            (0, then_b.0 as usize, else_b.0 as usize, join.0 as usize);
        // The entry dominates everything, and every block dominates itself.
        assert!(dominates(&idom, entry, then_i));
        assert!(dominates(&idom, entry, join_i));
        assert!(dominates(&idom, join_i, join_i));
        // The two arms are siblings: neither dominates the other.
        assert!(!dominates(&idom, then_i, else_i));
        assert!(!dominates(&idom, else_i, then_i));
        // The join is reachable through either arm, so neither arm dominates
        // it — only their common dominator, the entry, does.
        assert!(!dominates(&idom, then_i, join_i));
        assert!(!dominates(&idom, else_i, join_i));
        assert_eq!(idom[join_i], Some(entry), "the join's immediate dominator is the entry");
        assert_eq!(idom[then_i], Some(entry));
        assert_eq!(idom[else_i], Some(entry));
    }

    #[test]
    fn test_a_loop_carried_parameter_is_not_a_dominating_definition() {
        // Regression: the hoister used to call a loop-carried block parameter
        // loop-invariant because its number matched the entry block's
        // parameter. The definition of a value read in the body is resolved
        // against the body, and it sits *inside* the loop.
        let mut region = Region::new();
        let (func, body) = carried_loop(&mut region);

        assert_eq!(func.blocks[body.0 as usize].loop_depth, 1);
        let guard = Guard {
            id: TrapId(1),
            kind: GuardKind::Type { value: VReg(0), expected: Type::I32 { range: None } },
            block: body,
            op_index: 2,
            discharged: false,
        };
        let proof = GuardHoister::proof(&func, &guard);
        assert!(!proof.dominance, "the carried value has no dominating definition");
        assert!(!proof.holds());
        assert_eq!(
            GuardHoister::refusal(&func, &guard, &InvalidationRegistry::new(), &[]),
            Some(HoistRefusal::NoDominatingDef)
        );

        // And the hoister leaves it alone.
        let mut guards = vec![guard];
        let report = GuardHoister::hoist(&func, &mut guards);
        assert!(!guards[0].discharged);
        assert_eq!(report.discharged, 0);
        assert_eq!(report.retained, 1);
    }

    // -----------------------------------------------------------------------
    // Trap sites and frame recipes
    // -----------------------------------------------------------------------

    /// `fn f(p) { guard_not_null p; guard_bounds p, p; return p; }`
    fn guard_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(&mut *region);
        b.start_function(FId(1), "g".into(), vec![("p".into(), Type::JxValue)]);
        b.emit(Op::GuardNotNull { value: VReg(0), trap: TrapId(7) });
        b.emit(Op::GuardBounds { index: VReg(0), length: VReg(0), trap: TrapId(9) });
        b.return_(VReg(0));
        b.finish_function()
    }

    #[test]
    fn test_trap_sites_enumerates_every_ir_guard_in_order() {
        let mut region = Region::new();
        let f = guard_function(&mut region);
        let sites = trap_sites(&f);
        assert_eq!(sites.len(), 2, "two IR guards, no synthetic sites");
        assert_eq!(sites[0].trap, TrapId(7));
        assert_eq!(sites[0].op_index, 0);
        assert_eq!(sites[0].family, TrapFamily::Guard);
        assert_eq!(sites[0].reason, DeoptReason::NullCheck);
        assert_eq!(sites[1].trap, TrapId(9));
        assert_eq!(sites[1].op_index, 1);
        assert_eq!(sites[1].family, TrapFamily::Guard);
        assert_eq!(sites[1].reason, DeoptReason::BoundsCheck);
    }

    #[test]
    fn test_trap_sites_separates_a_checked_overflow_from_a_guard() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "g".into(), vec![("p".into(), Type::I32 { range: None })]);
        b.emit(Op::GuardNotNull { value: VReg(0), trap: TrapId(3) });
        b.emit(Op::CheckedI32Add {
            left: VReg(0),
            right: VReg(0),
            trap: TrapId(4),
        });
        b.return_(VReg(0));
        let f = b.finish_function();

        let sites = trap_sites(&f);
        assert_eq!(sites.len(), 2);
        assert_eq!(sites[0].family, TrapFamily::Guard, "a guard is a deopt");
        assert_eq!(sites[1].family, TrapFamily::Overflow, "an overflow is not");
        assert_eq!(sites[1].reason, DeoptReason::Overflow);
    }

    #[test]
    fn test_parse_recipe_reads_three_byte_records() {
        let bytes = [
            KIND_REG, 3, 5, //
            KIND_STACK, 4, 2, //
            KIND_CONST, 6, 0, //
            KIND_MAP, 7, 1,
        ];
        let records = parse_recipe(&bytes).expect("well-formed");
        assert_eq!(records.len(), 4);
        assert_eq!(records[0], RecipeRecord { kind: KIND_REG, vreg: VReg(3), b: 5 });
        assert_eq!(records[1].kind, KIND_STACK);
        assert_eq!(records[2].kind, KIND_CONST);
        assert_eq!(records[3].kind, KIND_MAP);
        // A truncated tail is not a recipe at all.
        assert!(parse_recipe(&bytes[..5]).is_none());
        assert!(parse_recipe(&[]).is_some(), "an empty recipe is trivially well-formed");
    }

    #[test]
    fn test_audit_a_sound_recipe_names_every_source() {
        // VReg 3 in rcx, VReg 4 in frame slot 2, VReg 6 the constant 42.
        let bytes = [KIND_REG, 3, 1, KIND_STACK, 4, 2, KIND_CONST, 6, 0];
        let audit = audit_recipe(
            &bytes,
            |v| match v.0 {
                3 => Some(ValueSource::Gpr(1)),
                4 => Some(ValueSource::Slot(-24)),
                _ => None,
            },
            |v| if v == VReg(6) { Some(42) } else { None },
            |_| None,
        );
        assert!(audit.is_sound());
        assert_eq!(audit.sources[0], Some(ValueSource::Gpr(1)));
        assert_eq!(audit.sources[1], Some(ValueSource::Slot(-24)));
        assert_eq!(audit.sources[2], Some(ValueSource::Const(42)));
    }

    #[test]
    fn test_audit_rejects_a_record_the_allocation_contradicts() {
        // The record says "VReg 3 is in rcx" but the frame has it in rdx: the
        // recipe and the allocation disagree, so the guard keeps aborting
        // rather than resume from a value the resumer would misread.
        let bytes = [KIND_REG, 3, 1];
        let audit = audit_recipe(
            &bytes,
            |_| Some(ValueSource::Gpr(2)),
            |_| None,
            |_| None,
        );
        assert!(!audit.is_sound());

        // The same for a slot: the record names slot 2, the frame has slot 3.
        let bytes = [KIND_STACK, 3, 2];
        let audit = audit_recipe(
            &bytes,
            |_| Some(ValueSource::Slot(-32)),
            |_| None,
            |_| None,
        );
        assert!(!audit.is_sound());
    }

    #[test]
    fn test_audit_rejects_a_record_the_frame_cannot_supply() {
        // A `KIND_CONST` record whose value is not a constant: the resumer
        // would have to invent it, so the guard keeps aborting.
        let bytes = [KIND_CONST, 6, 0];
        let audit = audit_recipe(&bytes, |_| None, |_| None, |_| None);
        assert!(!audit.is_sound());
        assert_eq!(audit.unsound().len(), 1);

        // The reserved unsound marker is rejected outright.
        let marked = [KIND_CONST, 6, RECIPE_UNSOUND];
        assert!(!audit_recipe(&marked, |_| None, |_| Some(1), |_| None).is_sound());

        // A `KIND_REG` record whose register number is out of range.
        let bad_reg = [KIND_REG, 3, 40];
        assert!(!audit_recipe(&bad_reg, |_| Some(ValueSource::Gpr(1)), |_| None, |_| None).is_sound());

        // A recipe that does not parse audits unsound with no records.
        let truncated = [KIND_REG, 3];
        let audit = audit_recipe(&truncated, |_| None, |_| None, |_| None);
        assert!(!audit.is_sound());
        assert!(audit.records.is_empty());
    }

    #[test]
    fn test_audit_an_xmm_register_record() {
        // `b` in `16..32` names `xmm(b - 16)`: a float's bits live in the XMM
        // file, and the recipe says so without a new `KIND`.
        let bytes = [KIND_REG, 3, XMM_REG_TAG + 4];
        let audit = audit_recipe(
            &bytes,
            |_| Some(ValueSource::Xmm(4)),
            |_| None,
            |_| None,
        );
        assert!(audit.is_sound());
        assert_eq!(audit.sources[0], Some(ValueSource::Xmm(4)));
    }

    #[test]
    fn test_audit_a_map_record_is_sound_only_when_already_in_place() {
        // `KIND_MAP {a, b}` names a destination, not a source. It is sound only
        // when the failing frame's slot `b` *is* the canonical home of `a`.
        let bytes = [KIND_MAP, 3, 2]; // failing-frame slot 2 sits at -24.
        let in_place = audit_recipe(
            &bytes,
            |_| None,
            |_| None,
            |v| if v == VReg(3) { Some(-24) } else { None },
        );
        assert!(in_place.is_sound());
        assert_eq!(in_place.sources[0], Some(ValueSource::InPlace));

        // Any other canonical layout would have the resumer invent a value.
        let elsewhere = audit_recipe(
            &bytes,
            |_| None,
            |_| None,
            |v| if v == VReg(3) { Some(-16) } else { None },
        );
        assert!(!elsewhere.is_sound());
    }

#[test]
    fn test_proof_refuses_an_unknown_value() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);
        builder.return_(VReg(0));
        let func = builder.finish_function();

        // A value no dominating block defines has no definition, so the
        // dominance leg fails and the guard keeps its check.
        let guard = Guard {
            id: TrapId(1),
            kind: GuardKind::Type { value: VReg(999), expected: Type::I32 { range: None } },
            block: BId(0),
            op_index: 0,
            discharged: false,
        };
        assert!(!GuardHoister::proof(&func, &guard).holds());
    }

    #[test]
    fn test_guard_hoister_hoist() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![("x".into(), Type::I32 { range: None })]);
        builder.return_(VReg(0));
        let func = builder.finish_function();

        let mut guards = vec![
            Guard {
                id: TrapId(1),
                kind: GuardKind::Type { value: VReg(0), expected: Type::I32 { range: None } },
                block: BId(0),
                op_index: 0,
                discharged: false,
            },
        ];
        let report = GuardHoister::hoist(&func, &mut guards);
        // Guard on entry block param in entry block (loop_depth 0, not in a loop) → not hoisted
        assert!(!guards[0].discharged);
        assert_eq!(report.discharged, 0);
        assert_eq!(report.retained, 1);
    }

    /// A loop whose body is pure arithmetic, with the induction variable carried
    /// in the header's parameters:
    ///
    /// Block 0 (entry): param `n`; four constants; `jump header(c1, n)`
    /// Block 1 (header): params `i`, `n`; `cond = i < n`; `branch body / exit`
    /// Block 2 (body): `sum = i + i`; `jump header(sum, n)`
    /// Block 3 (exit): `return i`
    ///
    /// The body takes no parameters, so `VReg(4)` — the entry's fourth
    /// constant — is defined by neither the body nor the header: read in the
    /// body it resolves to the entry block's definition, which dominates the
    /// body and the body's only predecessor and sits in no loop. (Braun VRegs
    /// are block-local, so a value that crosses a block boundary arrives as a
    /// block parameter; a guard on such a parameter is a guard on a
    /// loop-carried merge, which the dominance leg refuses. The entry's
    /// definition is the one shape a Braun-SSA hoist proof admits.)
    fn pure_loop(region: &mut Region) -> (Function, BId) {
        let mut builder = BraunBuilder::new(region);
        builder.start_function(FId(1), "pure".into(), vec![("n".into(), Type::I32 { range: None })]);
        let c1 = builder.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        let _c2 = builder.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) } });
        let _c3 = builder.emit(Op::ConstInt { value: 3, ty: Type::I32 { range: Some((3, 3)) } });
        let _c4 = builder.emit(Op::ConstInt { value: 4, ty: Type::I32 { range: Some((4, 4)) } });
        let header = builder.new_block(vec![
            (VReg(0), Type::I32 { range: None }),
            (VReg(1), Type::I32 { range: None }),
        ]);
        let body = builder.new_block(vec![]);
        let exit = builder.new_block(vec![]);
        builder.jump_with_args(header, vec![c1, VReg(0)]);
        builder.set_current_block(header);
        let cond = builder.emit(Op::I32Lt { left: VReg(0), right: VReg(1) });
        builder.branch_with_args(cond, body, vec![], exit, vec![]);
        builder.set_current_block(body);
        let sum = builder.emit(Op::I32Add { left: VReg(0), right: VReg(0), ty: Type::I32 { range: None } });
        builder.jump_with_args(header, vec![sum, VReg(1)]);
        builder.set_current_block(exit);
        builder.return_(VReg(0));
        (builder.finish_function(), body)
    }

    /// The operand `pure_loop`'s guards are about: `VReg(4)`, defined by the
    /// entry block's fourth constant.
    const PURE_OPERAND: VReg = VReg(4);

    #[test]
    fn test_hoist_discharges_a_dominating_pure_guard() {
        let mut region = Region::new();
        let (func, body) = pure_loop(&mut region);

        let guard = Guard {
            id: TrapId(0),
            kind: GuardKind::Type { value: PURE_OPERAND, expected: Type::I32 { range: None } },
            block: body,
            op_index: 0,
            discharged: false,
        };
        let proof = GuardHoister::proof(&func, &guard);
        assert!(proof.dominance, "the entry's definition dominates the body");
        assert!(proof.effect, "only pure instructions intervene");
        assert!(proof.invalidation, "a scalar type names no retractable dependency");
        assert!(proof.holds());

        let mut guards = vec![guard];
        let report = GuardHoister::hoist(&func, &mut guards);
        assert!(guards[0].discharged);
        assert_eq!(report.discharged, 1);
        assert_eq!(report.retained, 0);
    }

    #[test]
    fn test_hoist_refuses_a_guard_an_intervening_store_could_invalidate() {
        // Same loop as the pure case, but the body stores through the value
        // the guard is about: the store can change the property between the
        // hoisted check and the guard's site, so the crate's reorder rule
        // refuses and the guard keeps its check.
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "impure".into(), vec![("n".into(), Type::I32 { range: None })]);
        let c1 = builder.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        let _c2 = builder.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) } });
        let _c3 = builder.emit(Op::ConstInt { value: 3, ty: Type::I32 { range: Some((3, 3)) } });
        let _c4 = builder.emit(Op::ConstInt { value: 4, ty: Type::I32 { range: Some((4, 4)) } });
        let header = builder.new_block(vec![
            (VReg(0), Type::I32 { range: None }),
            (VReg(1), Type::I32 { range: None }),
        ]);
        let body = builder.new_block(vec![]);
        let exit = builder.new_block(vec![]);
        builder.jump_with_args(header, vec![c1, VReg(0)]);
        builder.set_current_block(header);
        let cond = builder.emit(Op::I32Lt { left: VReg(0), right: VReg(1) });
        builder.branch_with_args(cond, body, vec![], exit, vec![]);
        builder.set_current_block(body);
        let _st = builder.emit(Op::Store { object: VReg(0), offset: 0, value: VReg(0), ty: Type::I32 { range: None } });
        let sum = builder.emit(Op::I32Add { left: VReg(0), right: VReg(0), ty: Type::I32 { range: None } });
        builder.jump_with_args(header, vec![sum, VReg(1)]);
        builder.set_current_block(exit);
        builder.return_(VReg(0));
        let func = builder.finish_function();

        let guard = Guard {
            id: TrapId(0),
            kind: GuardKind::Type { value: PURE_OPERAND, expected: Type::I32 { range: None } },
            block: body,
            op_index: 1,
            discharged: false,
        };
        let proof = GuardHoister::proof(&func, &guard);
        assert!(proof.dominance, "the definition still dominates");
        assert!(!proof.effect, "the store does not commute with the guard's read");
        assert!(!proof.holds());
        assert_eq!(
            GuardHoister::refusal(&func, &guard, &InvalidationRegistry::new(), &[]),
            Some(HoistRefusal::InterveningEffect { block: body })
        );

        let mut guards = vec![guard];
        GuardHoister::hoist(&func, &mut guards);
        assert!(!guards[0].discharged, "the guard keeps its check and its trap entry");
    }

    #[test]
    fn test_hoist_refuses_a_shape_guard_no_registry_covers() {
        // A guard that names a shape dependency needs the invalidation leg: a
        // registered trigger that can retract it, and the shape's epoch still
        // current. With neither, the proof fails closed even though dominance
        // and effects hold.
        let mut region = Region::new();
        let (func, body) = pure_loop(&mut region);

        let shape = ShapeId(7);
        let guard = Guard {
            id: TrapId(0),
            kind: GuardKind::Shape { value: PURE_OPERAND, shape },
            block: body,
            op_index: 0,
            discharged: false,
        };

        // No registry, no epochs: uncovered, so refused.
        let proof = GuardHoister::proof(&func, &guard);
        assert!(proof.dominance && proof.effect, "the first two legs hold");
        assert!(!proof.invalidation);
        assert!(!proof.holds());

        // A registry that covers this shape, with the epoch the guard was
        // validated against still current: the third leg holds too.
        let mut registry = InvalidationRegistry::new();
        registry.register(InvalidationTrigger::ShapeTransition { shape });
        registry.register(InvalidationTrigger::ProtoMutation { shape });
        let live = GuardEpoch::current(shape);
        assert!(GuardHoister::proof_with(&func, &compute_dominators(&func), &guard, &registry, &[live]).holds());

        // The same registry, but the shape's epoch moved since the guard was
        // taken: the C2 re-check point fails, so the guard stays.
        let stale = GuardEpoch::new(shape, live.epoch.wrapping_add(1));
        let stale_proof =
            GuardHoister::proof_with(&func, &compute_dominators(&func), &guard, &registry, &[stale]);
        assert!(!stale_proof.invalidation);
        assert!(!stale_proof.holds());
        assert_eq!(
            GuardHoister::refusal(&func, &guard, &registry, &[stale]),
            Some(HoistRefusal::StaleEpoch { shape })
        );

        // A registry covering a *different* shape covers nothing here.
        let mut other = InvalidationRegistry::new();
        other.register(InvalidationTrigger::ShapeTransition { shape: ShapeId(8) });
        assert!(!GuardHoister::proof_with(&func, &compute_dominators(&func), &guard, &other, &[live]).holds());

        // And the hoister with the covering registry and the live epoch
        // discharges it; with the stale epoch it does not.
        let mut guards = vec![guard.clone()];
        let report = GuardHoister::hoist_with_registry(&func, &mut guards, &registry, &[live]);
        assert!(guards[0].discharged);
        assert_eq!(report.discharged, 1);

        let mut guards = vec![guard];
        GuardHoister::hoist_with_registry(&func, &mut guards, &registry, &[stale]);
        assert!(!guards[0].discharged);
    }

    #[test]
    fn test_hoist_refuses_an_element_kind_guard_it_cannot_name() {
        // An element-kind guard depends on the array's map, which the guard
        // does not carry: no registry can be shown to cover the dependency,
        // so the invalidation leg fails closed.
        let mut region = Region::new();
        let (func, body) = pure_loop(&mut region);

        let guard = Guard {
            id: TrapId(0),
            kind: GuardKind::ElemKind {
                value: PURE_OPERAND,
                kind: crate::ir::types::ElemKind::PackedSmi,
            },
            block: body,
            op_index: 0,
            discharged: false,
        };
        assert_eq!(guard.kind.invalidation_keys(), None);
        assert!(!GuardHoister::proof(&func, &guard).holds());
        assert_eq!(
            GuardHoister::refusal(&func, &guard, &InvalidationRegistry::full(), &[]),
            Some(HoistRefusal::UnnameableDependency)
        );

        let mut guards = vec![guard];
        GuardHoister::hoist(&func, &mut guards);
        assert!(!guards[0].discharged);
    }

    #[test]
    fn test_invalidation_keys_name_what_each_guard_depends_on() {
        let shape = ShapeId(3);
        // A shape guard names the shape and its prototype chain.
        assert_eq!(
            GuardKind::Shape { value: VReg(0), shape }.invalidation_keys(),
            Some(vec![
                InvalidationKey::Shape(shape),
                InvalidationKey::PrototypeChain(shape),
            ])
        );
        // A type guard on an object type names the same; a scalar type names
        // nothing, because a scalar's tag cannot be retracted.
        assert_eq!(
            GuardKind::Type { value: VReg(0), expected: Type::ShapeObject(3) }.invalidation_keys(),
            Some(vec![
                InvalidationKey::Shape(shape),
                InvalidationKey::PrototypeChain(shape),
            ])
        );
        assert_eq!(
            GuardKind::Type { value: VReg(0), expected: Type::I32 { range: None } }
                .invalidation_keys(),
            Some(Vec::new())
        );
        // An element-kind guard names a dependency it cannot name.
        assert_eq!(
            GuardKind::ElemKind { value: VReg(0), kind: crate::ir::types::ElemKind::PackedSmi }
                .invalidation_keys(),
            None
        );
        // And the keys carry the shape an epoch must be checked against.
        assert_eq!(InvalidationKey::Shape(shape).shape(), Some(shape));
        assert_eq!(InvalidationKey::PrototypeChain(shape).shape(), Some(shape));
        assert_eq!(
            InvalidationKey::Descriptor { shape, key: 0 }.shape(),
            Some(shape)
        );
        assert_eq!(InvalidationKey::NoUnknownCall.shape(), None);
    }


    // --- property-guard invalidation vocabulary (C2) ---

    #[test]
    fn proto_chain_hash_is_order_sensitive_and_stable() {
        let a = ShapeId(1);
        let b = ShapeId(2);
        let c = ShapeId(3);
        assert_eq!(proto_chain_hash(&[a, b]), proto_chain_hash(&[a, b]));
        assert_ne!(proto_chain_hash(&[a, b]), proto_chain_hash(&[b, a]));
        assert_ne!(proto_chain_hash(&[a, b]), proto_chain_hash(&[a, b, c]));
        assert_ne!(proto_chain_hash(&[a]), proto_chain_hash(&[b]));
        // An empty chain still hashes to the FNV offset basis: no special case
        // for the caller to remember, and no panic.
        assert_eq!(proto_chain_hash(&[]), 0xcbf2_9ce4_8422_2325);
    }

    #[test]
    fn empty_registry_covers_nothing_so_recipes_fail_closed() {
        let r = InvalidationRegistry::new();
        let keys = [
            InvalidationKey::Shape(ShapeId(1)),
            InvalidationKey::PrototypeChain(ShapeId(1)),
            InvalidationKey::Descriptor { shape: ShapeId(1), key: 0 },
            InvalidationKey::NoUnknownCall,
        ];
        assert_eq!(r.uncovered(&keys), keys.to_vec());
        for k in &keys {
            assert!(!r.covers(k));
        }
    }

    #[test]
    fn a_registered_trigger_covers_only_its_own_key() {
        let mut r = InvalidationRegistry::new();
        r.register(InvalidationTrigger::ProtoMutation { shape: ShapeId(1) });
        assert!(r.covers(&InvalidationKey::PrototypeChain(ShapeId(1))));
        // A different shape is NOT covered: invalidation is per-shape, so a
        // proto mutation on shape 2 says nothing about shape 1's chain.
        assert!(!r.covers(&InvalidationKey::PrototypeChain(ShapeId(2))));
        assert!(!r.covers(&InvalidationKey::Shape(ShapeId(1))));
        assert!(!r.covers(&InvalidationKey::NoUnknownCall));

        r.register(InvalidationTrigger::PropertyDelete { shape: ShapeId(1) });
        r.register(InvalidationTrigger::DescriptorChange { shape: ShapeId(1) });
        assert!(r.covers(&InvalidationKey::Descriptor { shape: ShapeId(1), key: 7 }));
        assert!(!r.covers(&InvalidationKey::Descriptor { shape: ShapeId(2), key: 7 }));
    }

    #[test]
    fn world_change_covers_every_key() {
        let mut r = InvalidationRegistry::new();
        r.register(InvalidationTrigger::WorldChange);
        let keys = [
            InvalidationKey::Shape(ShapeId(9)),
            InvalidationKey::PrototypeChain(ShapeId(9)),
            InvalidationKey::Descriptor { shape: ShapeId(9), key: 3 },
            InvalidationKey::NoUnknownCall,
        ];
        assert!(r.uncovered(&keys).is_empty());
    }

    #[test]
    fn registration_is_idempotent_and_reports_its_triggers() {
        let mut r = InvalidationRegistry::full();
        let t = InvalidationTrigger::ShapeTransition { shape: ShapeId(4) };
        r.register(t);
        r.register(t);
        assert_eq!(r.triggers().iter().filter(|x| **x == t).count(), 1);
        assert!(r.is_registered(&t));
        assert!(!r.is_registered(&InvalidationTrigger::ShapeTransition { shape: ShapeId(5) }));
    }

    #[test]
    fn guard_epoch_reads_the_live_proto_epoch() {
        // No prototype mutation has happened for this shape, so the epoch the
        // runtime holds is the current one and a guard taken now is current.
        let s = ShapeId(4242);
        let g = GuardEpoch::current(s);
        assert!(g.is_current());
        assert_eq!(g, GuardEpoch::new(s, g.epoch));
    }
}
