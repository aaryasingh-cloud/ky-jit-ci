//! T5 — loop interchange / fusion / tiling *eligibility* over PC-SSA
//! (BASELINE Phase 7.5, FINAL.md §7 T5).
//!
//! The pass is the **producer** side of the T5 loop package. It never
//! reorders anything by itself: it analyses a rectangular counted loop nest,
//! derives the affine access relations of every memory access, classifies
//! every RAW/WAR/WAW dependence (memory *and* loop-carried value), and then
//! decides — per candidate transform — whether the reordering is legal. The
//! decision is emitted as a [`DependenceWitness`] that an independent
//! checker can replay from the raw IR alone. The independent replay lives in
//! `tests/verify/t5.rs`.
//!
//! # What is proved, and what is not (finding F3)
//!
//! A dependence witness proves *one* thing: the candidate transform does not
//! change the relative order of any two instruction instances whose relative
//! order is observable. That is exactly the precondition for
//! interchange/fusion/tiling to preserve semantics. It is **not** a proof
//! that the transform is profitable, and it is not a proof about anything
//! else — in particular it says nothing about the *values* the reordered
//! instructions compute, which is why floating-point reordering carries its
//! own separate gate (see [`FpReassocGate`]).
//!
//! # Soundness disciplines
//!
//! * **Rectangular counted nests only.** Every level must be a counted loop
//!   (`init`, constant `step`, constant `bound`, single latch, guard on the
//!   induction variable). A `while` loop whose exit depends on a computed
//!   value (mandelbrot's inner `k` loop) has no rectangular iteration space,
//!   so no affine relation can be stated for it and the nest is declined.
//! * **Affine or nothing.** An index is modelled only when it is an affine
//!   function of the enclosing induction variables plus loop-invariant
//!   values. A non-affine index (a loaded value, a non-constant stride)
//!   declines the access; an access that cannot be modelled declines the
//!   whole transform that would reorder it.
//! * **No dependence violation.** Every dependence's direction vector is
//!   re-checked against the *permuted* iteration order. A single backwards
//!   carried level rejects the transform.
//! * **No observable reordering.** A transform may not flip the global order
//!   of two instruction instances when either may throw / call user code /
//!   suspend / touch shared memory and the other is not pure. Exception
//!   order is observable semantics.
//! * **No FP reassociation without the relaxed profile.** Reordering two
//!   floating-point instances that are connected through a loop-carried FP
//!   value or a common FP consumer requires [`Fact::FPReassoc`]. Integer
//!   reductions are unaffected (exact integer arithmetic is associative), so
//!   they need no such witness.
//! * **Total coverage.** Every discovered nest ends up in `applied` or in
//!   `declined`, with a specific reason ([`T5Decline`]). A nest is never
//!   silently dropped.
//!
//! # Budget
//!
//! [`T5Config::max_transforms`] bounds how many transforms one pass run may
//! emit. Past it, remaining nests are declined with
//! [`T5Decline::BudgetExhausted`] and keep their original loop.

use crate::ir::facts::grammar::{Fact, FactId};
use crate::ir::pcssa::cfg::Cfg;
use crate::ir::pcssa::effects::{EffectSummary, Location};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::ir::pcssa::transform::{
    validate_transformation, CorrectnessRoute, IndependentVerifier, Transform, TransformId,
    ValidationError,
};
use crate::ir::pcssa::verify_dominance::{compute_dominators, dominates};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

// ===========================================================================
// Affine access relations
// ===========================================================================

/// One term of an affine index expression: `coeff * iv` (+ constant).
///
/// An index expression is a sum of terms plus a constant. `iv` names the
/// induction variable of an enclosing loop level (1-based); `inv` names a
/// loop-invariant value (a `Param`, a `Const`, or a value defined outside
/// every loop of the nest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AffineTerm {
    /// Induction-variable level (1-based), or `None` for an invariant value.
    pub level: Option<u32>,
    /// The value the coefficient multiplies: the IV value for `Some(level)`,
    /// the invariant `ValueId` for `None`.
    pub value: ValueId,
    /// Coefficient. `0` terms are never stored.
    pub coeff: i64,
}

/// An affine index expression `const + Σ coeff_i * value_i`.
///
/// [`AffineIndex::TOP`] is the "not affine" element: any expression the
/// symbolic evaluator cannot model exactly becomes `TOP`, and a `TOP` index
/// declines every access that uses it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AffineIndex {
    pub terms: Vec<AffineTerm>,
    pub constant: i64,
    /// `true` = not affine (unknown). Never participates in a proof.
    pub top: bool,
}

impl AffineIndex {
    /// The not-affine element.
    pub const TOP: Self = Self { terms: Vec::new(), constant: 0, top: true };

    /// A pure constant.
    pub fn constant(c: i64) -> Self {
        Self { terms: Vec::new(), constant: c, top: false }
    }

    /// The affine expression `1 * value` at `level` (`None` = invariant).
    pub fn var(level: Option<u32>, value: ValueId) -> Self {
        Self {
            terms: vec![AffineTerm { level, value, coeff: 1 }],
            constant: 0,
            top: false,
        }
    }

    /// Is this the not-affine element?
    pub fn is_top(&self) -> bool {
        self.top
    }

    /// Number of non-constant terms.
    pub fn arity(&self) -> usize {
        self.terms.len()
    }

    /// Sum of two affine expressions (saturating; overflow → `TOP`).
    pub fn add(&self, other: &Self) -> Self {
        if self.top || other.top {
            return Self::TOP;
        }
        let mut out = self.clone();
        out.constant = match out.constant.checked_add(other.constant) {
            Some(c) => c,
            None => return Self::TOP,
        };
        for t in &other.terms {
            match out.terms.iter_mut().find(|e| e.level == t.level && e.value == t.value) {
                Some(e) => {
                    e.coeff = match e.coeff.checked_add(t.coeff) {
                        Some(c) => c,
                        None => return Self::TOP,
                    };
                    if e.coeff == 0 {
                        // keep the slot but zero it: `add` never removes a term
                        // so that `sub` of an identical expression stays exact.
                    }
                }
                None => out.terms.push(*t),
            }
        }
        out
    }

    /// Difference of two affine expressions (saturating; overflow → `TOP`).
    pub fn sub(&self, other: &Self) -> Self {
        if self.top || other.top {
            return Self::TOP;
        }
        let mut neg = other.clone();
        for t in &mut neg.terms {
            t.coeff = match t.coeff.checked_neg() {
                Some(c) => c,
                None => return Self::TOP,
            };
        }
        neg.constant = match neg.constant.checked_neg() {
            Some(c) => c,
            None => return Self::TOP,
        };
        self.add(&neg)
    }

    /// Product by a constant (saturating; overflow → `TOP`).
    pub fn scale(&self, k: i64) -> Self {
        if self.top || k == 0 {
            return if self.top { Self::TOP } else { Self::constant(0) };
        }
        let mut out = self.clone();
        out.constant = match out.constant.checked_mul(k) {
            Some(c) => c,
            None => return Self::TOP,
        };
        for t in &mut out.terms {
            t.coeff = match t.coeff.checked_mul(k) {
                Some(c) => c,
                None => return Self::TOP,
            };
        }
        out
    }

    /// Evaluate at a concrete iteration vector (level → value). `None` when
    /// the expression mentions a level the vector does not cover, or when it
    /// is `TOP`.
    pub fn eval(&self, iter: &HashMap<u32, i64>) -> Option<i64> {
        if self.top {
            return None;
        }
        let mut acc: i128 = self.constant as i128;
        for t in &self.terms {
            let v = match t.level {
                Some(l) => *iter.get(&l)? as i128,
                None => t.value.0 as i128,
            };
            acc += t.coeff as i128 * v;
        }
        if acc < i64::MIN as i128 || acc > i64::MAX as i128 {
            return None;
        }
        Some(acc as i64)
    }

    /// Does this expression mention induction level `level`?
    pub fn mentions_level(&self, level: u32) -> bool {
        self.terms.iter().any(|t| t.level == Some(level))
    }

    /// The coefficient of induction level `level` (`0` when absent).
    pub fn coeff_of_level(&self, level: u32) -> i64 {
        self.terms
            .iter()
            .filter(|t| t.level == Some(level))
            .map(|t| t.coeff)
            .sum()
    }
}

// ===========================================================================
// Memory accesses
// ===========================================================================

/// Which PC-SSA op family an access came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AccessKind {
    /// `PcOp::LoadElem` / `StoreElem` — ordinary array element.
    ArrayElem,
    /// `PcOp::TypedArrayLoad` / `TypedArrayStore`.
    TypedArray,
    /// `PcOp::Load` / `Store` — raw memory at a fixed offset.
    Raw,
}

/// One memory access inside the nest, with its affine address relation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NestAccess {
    /// The instruction performing the access.
    pub inst: InstId,
    /// The block the instruction lives in.
    pub block: BlockId,
    /// Access family.
    pub kind: AccessKind,
    /// The base object/buffer value (the aliasing key).
    pub base: ValueId,
    /// The index value, when the op has one (`Load`/`Store` have a fixed
    /// offset instead — their relation is the constant offset).
    pub index: Option<ValueId>,
    /// Affine relation of the index (or of `base + offset` for raw accesses).
    pub relation: AffineIndex,
    /// Does this access write?
    pub is_write: bool,
    /// Does the op's effect summary say it may throw?
    pub may_throw: bool,
    /// Does the op's effect summary say it is observable?
    pub is_observable: bool,
}

impl NestAccess {
    /// The address this access touches at iteration vector `iter`.
    pub fn address(&self, iter: &HashMap<u32, i64>) -> Option<i64> {
        self.relation.eval(iter)
    }
}

// ===========================================================================
// Dependences
// ===========================================================================

/// Dependence class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DepKind {
    /// `a` writes, `b` reads the same location (read-after-write).
    Raw,
    /// `a` reads, `b` writes the same location (write-after-read).
    War,
    /// Both write the same location (write-after-write).
    Waw,
}

impl DepKind {
    /// The loop-carried value/accumulator case: both touch the same carried
    /// scalar. Reported as `Raw` when the later one reads what the earlier
    /// one wrote, which is what a reduction is.
    pub fn label(self) -> &'static str {
        match self {
            DepKind::Raw => "RAW",
            DepKind::War => "WAR",
            DepKind::Waw => "WAW",
        }
    }
}

/// Where a dependence came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DepSource {
    /// Two memory accesses on a may-alias base.
    Memory,
    /// A loop-carried scalar (a header φ read and written in the loop).
    CarriedValue,
}

/// One dependence: access/instruction `from` (earlier in program order)
/// must execute before `to`, and the iteration vectors that make them touch
/// the same location are `pairs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dependence {
    /// Earlier instruction in program order.
    pub from: InstId,
    /// Later instruction in program order.
    pub to: InstId,
    /// The later access/instruction (for reporting).
    pub to_block: BlockId,
    /// RAW / WAR / WAW.
    pub kind: DepKind,
    /// Memory or loop-carried value.
    pub source: DepSource,
    /// The shared base (memory) or carried value (loop-carried).
    pub subject: ValueId,
    /// Every solution `(iter_from, iter_to)` of the address equation inside
    /// the iteration space, with `iter_from ≺ iter_to` in program order.
    /// Empty means "no solution" — the pair is independent.
    pub pairs: Vec<(HashMap<u32, i64>, HashMap<u32, i64>)>,
}

impl Dependence {
    /// Is this dependence carried by loop `level`? A dependence is carried at
    /// `level` when some solution has `iter_from[level] != iter_to[level]`.
    pub fn carried_at(&self, level: u32) -> bool {
        self.pairs
            .iter()
            .any(|(a, b)| a.get(&level).copied().unwrap_or(0) != b.get(&level).copied().unwrap_or(0))
    }

    /// The signed distance at `level`: `iter_to[level] - iter_from[level]`
    /// for the first solution that differs there. `None` when the dependence
    /// is not carried at `level`.
    pub fn distance_at(&self, level: u32) -> Option<i64> {
        for (a, b) in &self.pairs {
            let x = a.get(&level).copied().unwrap_or(0);
            let y = b.get(&level).copied().unwrap_or(0);
            if x != y {
                return Some(y - x);
            }
        }
        None
    }

    /// The outermost level at which this dependence is carried, i.e. the
    /// first level (smallest) where some solution differs. `None` when the
    /// dependence is loop-independent (every solution has identical
    /// iteration vectors).
    pub fn outermost_carried_level(&self) -> Option<u32> {
        let max_level = self
            .pairs
            .iter()
            .flat_map(|(a, b)| a.keys().chain(b.keys()))
            .copied()
            .max()
            .unwrap_or(0);
        for level in 1..=max_level {
            if self.carried_at(level) {
                return Some(level);
            }
        }
        None
    }
}
// ===========================================================================
// Loop nest model
// ===========================================================================

/// One level of a rectangular counted nest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NestLevel {
    /// 1-based level index (1 = outermost).
    pub level: u32,
    /// Loop header block.
    pub header: BlockId,
    /// Loop latch (back-edge source) block.
    pub latch: BlockId,
    /// The induction variable's φ value at the header.
    pub iv: ValueId,
    /// Entry (init) value of the IV.
    pub init: i64,
    /// Per-iteration step.
    pub step: i64,
    /// Exclusive bound in the induction direction: upper for positive steps,
    /// lower for negative steps.
    pub bound: i64,
    /// Blocks that belong to this level (header, latch, and every body block
    /// whose innermost enclosing loop is this one).
    pub blocks: BTreeSet<BlockId>,
    /// The comparison opcode the guard normalises to, as a tag.
    pub guard: &'static str,
}

impl NestLevel {
    /// Number of iterations (0 when the loop never runs).
    pub fn trips(&self) -> u64 {
        if self.step == 0 {
            return 0;
        }
        if self.step > 0 {
            if self.bound <= self.init {
                return 0;
            }
            let span = i128::from(self.bound) - i128::from(self.init);
            let d = (span + self.step as i128 - 1) / self.step as i128;
            d.max(0) as u64
        } else {
            if self.bound >= self.init {
                return 0;
            }
            let span = i128::from(self.init) - i128::from(self.bound);
            let down = -i128::from(self.step);
            let d = (span + down - 1) / down;
            d.max(0) as u64
        }
    }

    /// Is `v` inside `[init, init + trips*step)`?
    pub fn contains(&self, v: i64) -> bool {
        if self.step > 0 {
            v >= self.init && v < self.bound
        } else {
            v <= self.init && v > self.bound
        }
    }
}

/// A rectangular counted loop nest: levels 1..n, each a counted loop whose
/// body directly contains the next level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopNest {
    /// Levels, outermost first.
    pub levels: Vec<NestLevel>,
    /// Every block of the nest (union of the level block sets).
    pub blocks: BTreeSet<BlockId>,
}

impl LoopNest {
    /// Nest depth.
    pub fn depth(&self) -> u32 {
        self.levels.len() as u32
    }

    /// The level whose header is `b`, if any.
    pub fn level_of_header(&self, b: BlockId) -> Option<u32> {
        self.levels.iter().find(|l| l.header == b).map(|l| l.level)
    }

    /// The innermost nest level that contains block `b`.
    pub fn level_of_block(&self, b: BlockId) -> Option<u32> {
        self.levels
            .iter()
            .filter(|l| l.blocks.contains(&b))
            .map(|l| l.level)
            .max()
    }

    /// Total iteration count, saturated at u128::MAX if not representable.
    pub fn total_iterations(&self) -> u128 {
        if self.levels.iter().any(|l| l.trips() == 0) { return 0; }
        self.levels.iter().fold(1u128, |n, l| n.saturating_mul(u128::from(l.trips())))
    }

    /// The IV value of `level`.
    pub fn iv_of(&self, level: u32) -> Option<ValueId> {
        self.levels.iter().find(|l| l.level == level).map(|l| l.iv)
    }

    /// Is `v` the induction variable of some level?
    pub fn iv_level(&self, v: ValueId) -> Option<u32> {
        self.levels.iter().find(|l| l.iv == v).map(|l| l.level)
    }

    /// Iterate every iteration vector of the nest in lexicographic
    /// (program) order. `None` when the nest is too large to enumerate
    /// (the caller must then decline rather than guess).
    pub fn iter_vectors(&self) -> Option<Vec<HashMap<u32, i64>>> {
        const CAP: u128 = 1 << 16;
        let total = self.total_iterations();
        if total == 0 {
            return Some(Vec::new());
        }
        if total > CAP {
            return None;
        }
        let mut out: Vec<HashMap<u32, i64>> = vec![HashMap::new()];
        for lvl in &self.levels {
            let trips = usize::try_from(lvl.trips()).ok()?;
            let capacity = out.len().checked_mul(trips)?;
            if capacity as u128 > CAP { return None; }
            let mut next = Vec::with_capacity(capacity);
            for base in &out {
                for k in 0..trips {
                    let v = i128::from(lvl.init)
                        + (k as i128) * i128::from(lvl.step);
                    let mut m = base.clone();
                    m.insert(lvl.level, i64::try_from(v).ok()?);
                    next.push(m);
                }
            }
            out = next;
        }
        Some(out)
    }
}

/// A discovered (possibly imperfect) loop: header + latch + the guard shape.
#[derive(Debug, Clone)]
struct RawLoop {
    header: BlockId,
    latch: BlockId,
    iv: ValueId,
    init: i64,
    step: i64,
    bound: i64,
    guard: &'static str,
}

/// Natural-loop discovery + counted-loop recognition over a PC-SSA `Cfg`.
///
/// Returns the loops whose header dominates its latch (a back edge), with
/// the induction variable recognised as "header φ, back-edge operand is
/// `iv + const`, every other predecessor supplies the same constant init,
/// and the header's conditional branch compares the IV against a constant".
struct LoopFinder<'a> {
    cfg: &'a Cfg,
    insts: &'a HashMap<InstId, PcOp>,
    inst_block: &'a HashMap<InstId, BlockId>,
    value_inst: &'a HashMap<ValueId, InstId>,
    idom: HashMap<BlockId, BlockId>,
    /// header → the raw loop, when it is a recognised counted loop.
    loops: BTreeMap<BlockId, RawLoop>,
}

impl<'a> LoopFinder<'a> {
    fn new(
        cfg: &'a Cfg,
        insts: &'a HashMap<InstId, PcOp>,
        inst_block: &'a HashMap<InstId, BlockId>,
        value_inst: &'a HashMap<ValueId, InstId>,
    ) -> Self {
        Self {
            cfg,
            insts,
            inst_block,
            value_inst,
            idom: compute_dominators(cfg),
            loops: BTreeMap::new(),
        }
    }

    /// The op defining `v`, if it is an ordinary instruction.
    fn op_of(&self, v: ValueId) -> Option<&PcOp> {
        let inst = *self.value_inst.get(&v)?;
        self.insts.get(&inst)
    }

    /// The block an instruction lives in.
    fn block_of_inst(&self, inst: InstId) -> Option<BlockId> {
        self.inst_block.get(&inst).copied()
    }

    /// Live predecessors of `b` (blocks), in edge order.
    fn preds(&self, b: BlockId) -> Vec<BlockId> {
        self.cfg
            .predecessors(b)
            .filter_map(|e| self.cfg.edge(e))
            .map(|e| e.source)
            .collect()
    }

    /// Live successors of `b` (blocks), in edge order.
    fn succs(&self, b: BlockId) -> Vec<BlockId> {
        self.cfg
            .successors(b)
            .filter_map(|e| self.cfg.edge(e))
            .map(|e| e.target)
            .collect()
    }

    /// True only when a path reaches this back-edge latch without crossing
    /// the loop header again. All visited blocks must be dominated by the
    /// header; an exit edge or an irreducible entry cannot prove an iteration.
    fn reaches_latch_without_header(
        &self,
        start: BlockId,
        header: BlockId,
        latch: BlockId,
    ) -> bool {
        let mut seen = BTreeSet::new();
        let mut pending = vec![start];
        while let Some(block) = pending.pop() {
            if block == header || !seen.insert(block) {
                continue;
            }
            if !dominates(&self.idom, header, block) {
                continue;
            }
            if block == latch {
                return true;
            }
            pending.extend(self.succs(block));
        }
        false
    }

    /// Conservative exact-trip-count premise: once the header takes its
    /// true edge, every reachable path must eventually enter the unique
    /// latch before encountering another header or exiting this loop.
    ///
    /// This does not prove termination of a nested cycle. It proves that
    /// no break, exception-exit edge, early return or uncounted continue can
    /// silently shorten an iteration. Nested loops receive their own T5
    /// checks and the independent verifier still owns execution legality.
    fn body_paths_close_at_latch(
        &self,
        start: BlockId,
        header: BlockId,
        latch: BlockId,
    ) -> bool {
        let mut visited = BTreeSet::new();
        let mut pending = vec![start];
        while let Some(block) = pending.pop() {
            if block == header || !dominates(&self.idom, header, block) {
                return false;
            }
            if !visited.insert(block) || block == latch {
                continue;
            }
            let next = self.succs(block);
            if next.is_empty() {
                return false;
            }
            pending.extend(next);
        }
        visited.contains(&latch)
    }

    /// φ operands of the header φ that defines `iv`, keyed by predecessor
    /// block. Returns `None` when `iv` is not defined by a header φ.
    fn phi_operands(&self, header: BlockId, iv: ValueId) -> Option<HashMap<BlockId, ValueId>> {
        let inst = *self.value_inst.get(&iv)?;
        if self.block_of_inst(inst) != Some(header) {
            return None;
        }
        let PcOp::Phi { operands } = self.insts.get(&inst)? else {
            return None;
        };
        // PC-SSA φ operands are positional over the header's live
        // predecessors in edge order (pc_ssa.md §1.3).
        let preds = self.preds(header);
        if operands.len() != preds.len() {
            return None;
        }
        let mut out = HashMap::new();
        for (p, op) in preds.iter().zip(operands.iter()) {
            out.insert(*p, *op);
        }
        Some(out)
    }

    /// A constant operand value (a `Const` instruction or a literal).
    fn const_of(&self, v: ValueId) -> Option<i64> {
        match self.op_of(v)? {
            PcOp::Const { val } => const_value(val),
            _ => None,
        }
    }

    /// Recognise every counted loop in the CFG.
    fn discover(&mut self) {
        let n = self.cfg.block_count();
        for raw in 0..n {
            let header = BlockId(raw);
            // A back edge is (latch → header) where header dominates latch.
            for latch in self.preds(header) {
                if latch == header {
                    continue;
                }
                if !dominates(&self.idom, header, latch) {
                    continue;
                }
                if let Some(found) = self.recognise(header, latch) {
                    self.loops.insert(header, found);
                }
                break;
            }
        }
    }

    /// Try to recognise `header` (with latch `latch`) as a counted loop.
    fn recognise(&self, header: BlockId, latch: BlockId) -> Option<RawLoop> {
        // The counted loop's only back edge is the unconditional latch
        // jump. A conditional latch could break or continue for reasons
        // independent of the header guard, invalidating its trip count.
        if !matches!(
            self.cfg.block(latch).terminator.as_ref(),
            Some(crate::ir::pcssa::block::Terminator::Jump { target }) if *target == header
        ) || self.succs(latch) != [header] {
            return None;
        }
        // The header must hold a φ whose back-edge operand is `iv + step`.
        let mut insts = self.cfg.block(header).instructions.clone();
        // φ operands are lowered before the block's ordinary instructions.
        let mut phi_vals: Vec<ValueId> = Vec::new();
        for &inst in &insts {
            if let Some(PcOp::Phi { .. }) = self.insts.get(&inst) {
                if let Some((v, _)) = self.value_inst.iter().find(|(_, i)| **i == inst) {
                    phi_vals.push(*v);
                }
            }
        }
        insts.clear();
        for iv in phi_vals {
            let Some(ops) = self.phi_operands(header, iv) else {
                continue;
            };
            let Some(back) = ops.get(&latch).copied() else {
                continue;
            };
            // back = iv + step  (or iv - step)
            let (op, a, b) = match self.op_of(back)? {
                PcOp::Add { a, b } => (1i64, *a, *b),
                PcOp::Sub { a, b } => (-1i64, *a, *b),
                _ => continue,
            };
            if a != iv {
                continue;
            }
            let step = self.const_of(b)?.checked_mul(op)?;
            if step == 0 {
                // A zero-step back edge cannot establish a finite iteration.
                continue;
            }
            // Every non-latch predecessor supplies the same constant init.
            let mut init: Option<i64> = None;
            for (p, v) in &ops {
                if *p == latch {
                    continue;
                }
                let c = self.const_of(*v)?;
                match init {
                    None => init = Some(c),
                    Some(prev) if prev == c => {}
                    _ => return None,
                }
            }
            let init = init?;
            // The header's terminator must branch on a comparison of the IV
            // against a constant bound.
            let term = self.cfg.block(header).terminator.as_ref()?;
            let (cond, then_b, else_b) = match term {
                crate::ir::pcssa::block::Terminator::CondBranch { cond, then, r#else } => {
                    (*cond, *then, *r#else)
                }
                _ => return None,
            };
            let (cmp, x, y) = match self.op_of(cond)? {
                PcOp::Lt { a, b } => ("Lt", *a, *b),
                PcOp::Le { a, b } => ("Le", *a, *b),
                PcOp::Gt { a, b } => ("Gt", *a, *b),
                PcOp::Ge { a, b } => ("Ge", *a, *b),
                _ => return None,
            };
            // Inclusive guards need a one-step conversion to an exclusive
            // bound; reversed operands must also invert their comparison.
            // Refuse i64 boundary overflow instead of fabricating a trip.
            let (bound, guard) = if x == iv {
                normalized_guard_bound(self.const_of(y)?, cmp, true)?
            } else if y == iv {
                normalized_guard_bound(self.const_of(x)?, cmp, false)?
            } else {
                return None;
            };
            // A counted guard is true on the *body* edge, and false on
            // the exit edge. Merely selecting "the successor that is not the
            // latch" is wrong when the body itself is the latch (a common
            // one-block loop): it selects the exit and falsely inventories
            // post-loop effects as iteration effects.
            let succs = self.succs(header);
            if succs.len() != 2
                || then_b == else_b
                || !succs.contains(&then_b)
                || !succs.contains(&else_b)
                || !self.reaches_latch_without_header(then_b, header, latch)
                || !self.body_paths_close_at_latch(then_b, header, latch)
                || self.reaches_latch_without_header(else_b, header, latch)
            {
                return None;
            }
            // The step must agree with the guard direction.
            let forward = matches!(guard, "Lt" | "Le");
            if forward != (step > 0) {
                return None;
            }
            return Some(RawLoop {
                header,
                latch,
                iv,
                init,
                step,
                bound,
                guard,
            });
        }
        None
    }
}

/// Convert a source guard into the exclusive induction-variable bound.
///
/// The output tag records the direction (Lt/Le ascending, Gt/Ge descending).
/// `x > iv` is an ascending `iv < x`, NOT a descending guard. Likewise
/// descending `iv > x` has the exclusive bound x, not x+1.
fn normalized_guard_bound(
    c: i64, cmp: &str, iv_on_left: bool,
) -> Option<(i64, &'static str)> {
    match (iv_on_left, cmp) {
        (true,  "Lt") => Some((c, "Lt")),
        (true,  "Le") => Some((c.checked_add(1)?, "Le")),
        (true,  "Gt") => Some((c, "Gt")),
        (true,  "Ge") => Some((c.checked_sub(1)?, "Ge")),
        (false, "Gt") => Some((c, "Lt")),
        (false, "Ge") => Some((c.checked_add(1)?, "Le")),
        (false, "Lt") => Some((c, "Gt")),
        (false, "Le") => Some((c.checked_sub(1)?, "Ge")),
        _ => None,
    }
}

/// Read the integer payload of a `PcConst`.
fn const_value(val: &crate::ir::pcssa::ops::PcConst) -> Option<i64> {
    use crate::ir::pcssa::ops::PcConst;
    match val {
        PcConst::Int(i) => Some(*i),
        PcConst::Float(f) => {
            // A float-to-i64 `as` conversion saturates for out-of-range
            // values, inventing a loop bound that was never present in JS.
            // Only admit exact, safe JS integers. Preserve -0 as an
            // observable numeric value instead of silently treating it as 0.
            const MAX_SAFE: f64 = 9_007_199_254_740_991.0;
            if f.is_finite()
                && f.fract() == 0.0
                && f.abs() <= MAX_SAFE
                && !(*f == 0.0 && f.is_sign_negative())
            {
                Some(*f as i64)
            } else {
                None
            }
        }
        _ => None,
    }
}

// ===========================================================================
// Nest assembly
// ===========================================================================

/// Every block strictly inside `raw`'s loop: reachable from the loop entry
/// without passing the latch, plus the latch itself. The header is excluded.
///
/// The walk is bounded by dominance: a block the header does not dominate is
/// not part of this loop. That bound is what keeps a *nested* nest's extent
/// from escaping — the inner loop's exit leads to the enclosing latch, and
/// from there to the enclosing header and the rest of the outer body, none of
/// which the inner header dominates.
fn loop_extent(finder: &LoopFinder, raw: &RawLoop) -> BTreeSet<BlockId> {
    // A block is part of a loop iteration only if it is dominated by the
    // header AND can reach the latch without crossing the header. Build that
    // backward slice first; this excludes post-loop effects, including an
    // exit block dominated by the header.
    let mut can_reach_latch = BTreeSet::new();
    let mut pending = vec![raw.latch];
    while let Some(block) = pending.pop() {
        if block == raw.header || !can_reach_latch.insert(block) {
            continue;
        }
        if !dominates(&finder.idom, raw.header, block) {
            can_reach_latch.remove(&block);
            continue;
        }
        pending.extend(finder.preds(block));
    }

    // The guard's true successor is the loop body (already established in
    // `recognise`); it is NOT necessarily the successor distinct from latch.
    let Some(crate::ir::pcssa::block::Terminator::CondBranch { then, .. }) =
        finder.cfg.block(raw.header).terminator.as_ref()
    else {
        return BTreeSet::new();
    };
    let mut out = BTreeSet::new();
    let mut stack = vec![*then];
    while let Some(block) = stack.pop() {
        if !can_reach_latch.contains(&block) || !out.insert(block) {
            continue;
        }
        if block != raw.latch {
            stack.extend(finder.succs(block));
        }
    }
    out
}

/// Assemble the maximal rectangular counted nest rooted at `header`.
///
/// The nest grows inward: level `k`'s body must directly contain level
/// `k+1`'s header, and every block of level `k+1` must be dominated by
/// level `k`'s header and post-dominated by level `k`'s latch. A level whose
/// body contains a *second* nested loop that is not the next level (a
/// non-rectangular nest) is declined: [`T5Decline::NotRectangular`].
fn assemble_nest(finder: &LoopFinder, header: BlockId) -> Result<LoopNest, T5Decline> {
    let mut levels: Vec<NestLevel> = Vec::new();
    let mut cur = header;
    loop {
        let raw = match finder.loops.get(&cur) {
            Some(r) => r.clone(),
            None => {
                if levels.is_empty() {
                    return Err(T5Decline::NotCountedLoop { header });
                }
                break;
            }
        };
        // Blocks of this level: every block reachable from the loop entry
        // without passing the latch, minus the blocks of the directly nested
        // recognised loops (those belong to the next level).
        let extent = loop_extent(finder, &raw);
        let mut body: BTreeSet<BlockId> = extent.clone();
        body.insert(raw.header);
        body.insert(raw.latch);
        // Directly nested loop headers inside this extent.
        let mut inner_headers: Vec<BlockId> = finder
            .loops
            .keys()
            .copied()
            .filter(|&h| h != raw.header && extent.contains(&h))
            .collect();
        inner_headers.sort_by_key(|h| h.0);
        // Keep only the outermost of those (a header dominated by another
        // candidate is nested inside it, not directly inside this level).
        let direct: Vec<BlockId> = inner_headers
            .iter()
            .copied()
            .filter(|&h| {
                !inner_headers
                    .iter()
                    .any(|&o| o != h && dominates(&finder.idom, o, h))
            })
            .collect();
        for h in direct {
            if let Some(inner) = finder.loops.get(&h) {
                for b in loop_extent(finder, inner) {
                    body.remove(&b);
                }
                body.remove(&h);
            }
        }
        let level_no = levels.len() as u32 + 1;
        levels.push(NestLevel {
            level: level_no,
            header: raw.header,
            latch: raw.latch,
            iv: raw.iv,
            init: raw.init,
            step: raw.step,
            bound: raw.bound,
            blocks: body,
            guard: raw.guard,
        });
        // The next level's header must be the unique loop header reachable
        // from this level's body (rectangularity). A header that is already a
        // level of this nest is an enclosing level's back edge, not a deeper
        // level: skipping it is what keeps the walk finite.
        let mut inner: BTreeSet<BlockId> = BTreeSet::new();
        for &b in &levels[level_no as usize - 1].blocks {
            for s in finder.succs(b) {
                if finder.loops.contains_key(&s) && !levels.iter().any(|l| l.header == s) {
                    inner.insert(s);
                }
            }
        }
        match inner.len() {
            0 => break,
            1 => cur = inner.into_iter().next().unwrap(),
            _ => return Err(T5Decline::NotRectangular { header }),
        }
    }
    let mut blocks: BTreeSet<BlockId> = BTreeSet::new();
    for l in &levels {
        blocks.extend(l.blocks.iter().copied());
    }
    Ok(LoopNest { levels, blocks })
}

/// Every nest in the function, outermost first, deterministically ordered by
/// header block id. Overlapping nests are reported once per header.
pub fn discover_nests(f: &T5Function) -> Vec<(BlockId, Result<LoopNest, T5Decline>)> {
    let finder = LoopFinder::new(f.cfg, f.insts, f.inst_block, f.value_inst);
    let mut finder = finder;
    finder.discover();
    // The body of every recognised loop. "Inside another loop" must mean
    // inside its *body*, not merely dominated by its header: a sibling loop
    // whose pre-header the previous loop's header dominates (the shape two
    // back-to-back loops have) is not nested inside it, and dropping it
    // would silently skip a whole nest — a coverage hole, not a decline.
    let mut bodies: Vec<(BlockId, BTreeSet<BlockId>)> = finder
        .loops
        .iter()
        .map(|(h, raw)| (*h, loop_extent(&finder, raw)))
        .collect();
    bodies.sort_by_key(|(h, _)| h.0);
    let mut out = Vec::new();
    for (&header, _) in &finder.loops {
        let inside_other = bodies
            .iter()
            .any(|(h, body)| *h != header && body.contains(&header));
        if inside_other {
            continue;
        }
        out.push((header, assemble_nest(&finder, header)));
    }
    out.sort_by_key(|(h, _)| h.0);
    out
}

// ===========================================================================
// Symbolic evaluation of index expressions
// ===========================================================================

/// Symbolically evaluate `v` as an affine function of the nest's induction
/// variables and loop-invariant values.
///
/// The evaluator walks the SSA value DAG inside the nest. Anything it cannot
/// model exactly (a load, a call, a non-constant operand, an overflowing
/// arithmetic) yields [`AffineIndex::TOP`], which declines the access.
fn eval_affine(
    v: ValueId,
    nest: &LoopNest,
    f: &T5Function,
    depth: u32,
) -> AffineIndex {
    const MAX_DEPTH: u32 = 64;
    if depth > MAX_DEPTH {
        return AffineIndex::TOP;
    }
    // An induction variable of the nest is the affine expression `1 * iv`.
    if let Some(level) = nest.iv_level(v) {
        return AffineIndex::var(Some(level), v);
    }
    let Some(inst) = f.value_inst.get(&v).copied() else {
        // A function parameter or an entry definition: loop-invariant.
        return AffineIndex::var(None, v);
    };
    // A value defined outside every loop of the nest is loop-invariant.
    let Some(block) = f.inst_block.get(&inst).copied() else {
        return AffineIndex::TOP;
    };
    if !nest.blocks.contains(&block) {
        return AffineIndex::var(None, v);
    }
    match f.insts.get(&inst) {
        Some(PcOp::Const { val }) => match const_value(val) {
            Some(c) => AffineIndex::constant(c),
            None => AffineIndex::TOP,
        },
        Some(PcOp::Add { a, b }) => eval_affine(*a, nest, f, depth + 1).add(&eval_affine(*b, nest, f, depth + 1)),
        Some(PcOp::Sub { a, b }) => eval_affine(*a, nest, f, depth + 1).sub(&eval_affine(*b, nest, f, depth + 1)),
        Some(PcOp::Mul { a, b }) | Some(PcOp::CheckedMul { a, b }) => {
            let x = eval_affine(*a, nest, f, depth + 1);
            let y = eval_affine(*b, nest, f, depth + 1);
            // Only a constant times an affine expression is affine.
            if x.is_top() || y.is_top() {
                return AffineIndex::TOP;
            }
            let x_const = x.arity() == 0;
            let y_const = y.arity() == 0;
            if x_const && !y.is_top() {
                y.scale(x.constant)
            } else if y_const && !x.is_top() {
                x.scale(y.constant)
            } else {
                AffineIndex::TOP
            }
        }
        Some(PcOp::Phi { .. }) => AffineIndex::TOP,
        _ => AffineIndex::TOP,
    }
}

/// Collect every memory access inside `nest`, in deterministic program order
/// (blocks by id, instructions in block order).
pub fn collect_accesses(nest: &LoopNest, f: &T5Function) -> Vec<NestAccess> {
    let mut out = Vec::new();
    let mut blocks: Vec<BlockId> = nest.blocks.iter().copied().collect();
    blocks.sort_by_key(|b| b.0);
    for b in blocks {
        for &inst in &f.cfg.block(b).instructions {
            let Some(op) = f.insts.get(&inst) else { continue };
            let eff = f.effects.get(&inst);
            let may_throw = eff.map(|e| e.may_throw).unwrap_or(true);
            let is_observable = eff.map(|e| e.is_observable()).unwrap_or(true);
            let access = match op {
                PcOp::LoadElem { arr, idx } => Some((
                    AccessKind::ArrayElem,
                    *arr,
                    Some(*idx),
                    false,
                    0,
                )),
                PcOp::StoreElem { arr, idx, .. } => Some((
                    AccessKind::ArrayElem,
                    *arr,
                    Some(*idx),
                    true,
                    0,
                )),
                PcOp::TypedArrayLoad { arr, idx } => Some((
                    AccessKind::TypedArray,
                    *arr,
                    Some(*idx),
                    false,
                    0,
                )),
                PcOp::TypedArrayStore { arr, idx, .. } => Some((
                    AccessKind::TypedArray,
                    *arr,
                    Some(*idx),
                    true,
                    0,
                )),
                PcOp::Load { addr, offset } => {
                    Some((AccessKind::Raw, *addr, None, false, *offset))
                }
                PcOp::Store { addr, offset, .. } => {
                    Some((AccessKind::Raw, *addr, None, true, *offset))
                }
                _ => None,
            };
            let Some((kind, base, index, is_write, offset)) = access else {
                continue;
            };
            // A raw access has no index value: its address is the static
            // offset, which is exact, so two raw accesses on one base collide
            // only when their offsets are equal.
            let relation = match index {
                Some(i) => eval_affine(i, nest, f, 0),
                None => AffineIndex::constant(offset),
            };
            out.push(NestAccess {
                inst,
                block: b,
                kind,
                base,
                index,
                relation,
                is_write,
                may_throw,
                is_observable,
            });
        }
    }
    out
}

// ===========================================================================
// The pass input
// ===========================================================================

/// The T5 pass input — the same `T*-Function` shape the T1/T2/T3 passes
/// consume (`cfg`, `insts`, `inst_block`, `value_inst`, `effects`), plus the
/// witness facts the caller supplies for this function.
#[derive(Clone)]
pub struct T5Function<'a> {
    pub cfg: &'a Cfg,
    pub insts: &'a HashMap<InstId, PcOp>,
    pub inst_block: &'a HashMap<InstId, BlockId>,
    pub value_inst: &'a HashMap<ValueId, InstId>,
    pub effects: &'a HashMap<InstId, EffectSummary>,
    /// Witness facts supplied for this function (alias facts, FP profile).
    pub supplied: &'a HashSet<Fact>,
    /// Fact → id, for the C3 proof-package references.
    pub fact_ids: &'a HashMap<Fact, FactId>,
}

/// Why a candidate nest/transform was not applied. Always specific.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T5Decline {
    /// The header is not a recognised counted loop.
    NotCountedLoop { header: BlockId },
    /// The nest is not rectangular (a level's body contains more than one
    /// directly nested loop, or a nested loop is not the next level).
    NotRectangular { header: BlockId },
    /// The iteration space is too large to enumerate exactly.
    IterationSpaceTooLarge { header: BlockId, iterations: u128 },
    /// An index expression is not affine in the induction variables.
    NonAffineAccess { inst: InstId },
    /// The nest contains a write the access model does not cover (a property
    /// store, say): reordering it cannot be proven, so the nest is declined.
    UnmodelledWrite { inst: InstId },
    /// Two accesses on the same base have invariant parts that do not
    /// cancel, so the address equation cannot be solved.
    UnmodellableAlias { a: InstId, b: InstId },
    /// Two accesses on different bases with no `NoAlias` witness.
    UnprovenNonAlias { a: InstId, b: InstId },
    /// A loop-carried value flows across more than one nest level in a way
    /// the provenance model cannot express.
    CarriedValueTooComplex { value: ValueId },
    /// A memory access lives in a block that is not inside the innermost
    /// level, so the order model cannot say *when* in the enclosing
    /// iteration it runs (a latch runs at the end, a pre-header block at the
    /// start). Reordering it is not provable, so the nest is declined.
    AccessOutsideInnermost { inst: InstId },
    /// A loop-carried value is defined or read outside the innermost level.
    /// Same reason as [`T5Decline::AccessOutsideInnermost`]: the phase of an
    /// outer-level instruction inside its own iteration is not modelled.
    CarriedValueOutsideInnermost { value: ValueId, inst: InstId },
    /// The innermost level's block ids are not consistent with its control
    /// flow (some non-back edge goes to a lower id), so "program order" is
    /// not a well-defined tie-break for two instances of one iteration.
    BlockOrderUndefined { block: BlockId },
    /// Fusion: a value defined inside the first loop is read inside the
    /// second, so interleaving changes which instance's value is visible.
    FusionValueFlow { value: ValueId },
    /// The transform would flip the relative order of a conflicting pair.
    OrderViolation { kind: &'static str, from: InstId, to: InstId },
    /// A floating-point reordering without the relaxed profile.
    FpReassocWithoutProfile { from: InstId, to: InstId },
    /// The witness check failed; carries every missing fact.
    MissingFacts(Vec<Fact>),
    /// The pass budget is exhausted.
    BudgetExhausted { header: BlockId },
    /// The `IndependentVerifier` refused the effect refinement.
    VerifierRejected(ValidationError),
}

impl T5Decline {
    /// A stable label for reports and tests.
    pub fn label(&self) -> &'static str {
        match self {
            T5Decline::NotCountedLoop { .. } => "not-counted-loop",
            T5Decline::NotRectangular { .. } => "not-rectangular",
            T5Decline::IterationSpaceTooLarge { .. } => "iteration-space-too-large",
            T5Decline::NonAffineAccess { .. } => "non-affine-access",
            T5Decline::UnmodelledWrite { .. } => "unmodelled-write",
            T5Decline::UnmodellableAlias { .. } => "unmodellable-alias",
            T5Decline::UnprovenNonAlias { .. } => "unproven-non-alias",
            T5Decline::CarriedValueTooComplex { .. } => "carried-value-too-complex",
            T5Decline::AccessOutsideInnermost { .. } => "access-outside-innermost",
            T5Decline::CarriedValueOutsideInnermost { .. } => "carried-value-outside-innermost",
            T5Decline::BlockOrderUndefined { .. } => "block-order-undefined",
            T5Decline::FusionValueFlow { .. } => "fusion-value-flow",
            T5Decline::OrderViolation { .. } => "order-violation",
            T5Decline::FpReassocWithoutProfile { .. } => "fp-reassoc-without-profile",
            T5Decline::MissingFacts(_) => "missing-facts",
            T5Decline::BudgetExhausted { .. } => "budget-exhausted",
            T5Decline::VerifierRejected(_) => "verifier-rejected",
        }
    }
}

// ===========================================================================
// Iteration order
// ===========================================================================

/// One instruction instance: the instruction, the block it lives in, and
/// the iteration vector it executes at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instance {
    pub inst: InstId,
    pub block: BlockId,
    pub iter: HashMap<u32, i64>,
}

/// The execution order of a nest.
///
/// Every transform is a re-keying of this order, and the legality criterion
/// is stated purely in terms of it: a transform is legal iff it never flips
/// the relative order of two instances whose relative order is observable.
/// Ties (same key) fall back to program order — block id, then instruction
/// id — which no transform changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T5Order {
    /// Lexicographic over the given level sequence (identity or interchange).
    Levels(Vec<u32>),
    /// Tile indices of the band `from..=to` first, then every level.
    Tiled {
        from: u32,
        to: u32,
        tile: i64,
        inits: BTreeMap<u32, i64>,
        steps: BTreeMap<u32, i64>,
    },
    /// Fusion, before: the loop tag (0 = `first`, 1 = `second`) then every
    /// level — the two loops run one after the other.
    Split {
        first: BlockId,
        second: BlockId,
        /// Blocks of the first loop (for the tag).
        first_blocks: BTreeSet<BlockId>,
        /// Blocks of the second loop (for the tag).
        second_blocks: BTreeSet<BlockId>,
    },
    /// Fusion, after: every level, then the loop tag — one iteration of each
    /// loop per level vector.
    Fused {
        first: BlockId,
        second: BlockId,
        first_blocks: BTreeSet<BlockId>,
        second_blocks: BTreeSet<BlockId>,
    },
}

/// Which of the two fused loops an instance belongs to.
///
/// The tag is *block membership*, not block identity: an access lives in the
/// loop body, not in the header, so comparing the instruction's block against
/// the header would tag every real access as "neither loop".
fn fusion_tag(
    i: &Instance,
    first: BlockId,
    second: BlockId,
    first_blocks: &BTreeSet<BlockId>,
    second_blocks: &BTreeSet<BlockId>,
) -> Option<u8> {
    if first_blocks.contains(&i.block) {
        Some(0)
    } else if second_blocks.contains(&i.block) {
        Some(1)
    } else {
        let _ = (first, second);
        None
    }
}

impl T5Order {
    /// The nest's own order: levels 1..=n.
    pub fn identity(depth: u32) -> Self {
        T5Order::Levels((1..=depth).collect())
    }

    /// The key of one iteration vector under this order. `None` when the
    /// vector does not cover a level the order mentions.
    fn key(&self, iter: &HashMap<u32, i64>) -> Option<Vec<i64>> {
        match self {
            T5Order::Levels(levels) => {
                let mut k = Vec::with_capacity(levels.len());
                for &l in levels {
                    k.push(*iter.get(&l)?);
                }
                Some(k)
            }
            T5Order::Tiled { from, to, tile, inits, steps } => {
                if *tile == 0 {
                    return None;
                }
                let mut k = Vec::new();
                for l in *from..=*to {
                    let v = *iter.get(&l)?;
                    let init = *inits.get(&l)?;
                    let step = *steps.get(&l)?;
                    // Floor division, so negative strides tile correctly.
                    let span = v - init;
                    let q = span / step;
                    let q = if span % step != 0 && (span < 0) != (step < 0) { q - 1 } else { q };
                    k.push(q / *tile);
                }
                let depth = iter.keys().copied().max().unwrap_or(0);
                for l in 1..=depth {
                    k.push(*iter.get(&l)?);
                }
                Some(k)
            }
            T5Order::Fused { .. } | T5Order::Split { .. } => {
                let depth = iter.keys().copied().max().unwrap_or(0);
                let mut k = Vec::with_capacity(depth as usize);
                for l in 1..=depth {
                    k.push(*iter.get(&l)?);
                }
                Some(k)
            }
        }
    }

    /// Compare two instances under this order. Ties break to program order.
    pub fn cmp_inst(&self, a: &Instance, b: &Instance) -> Option<std::cmp::Ordering> {
        match self {
            // Split (fusion before): the tag dominates, then the levels.
            T5Order::Split {
                first,
                second,
                first_blocks,
                second_blocks,
            } => {
                let ta = fusion_tag(a, *first, *second, first_blocks, second_blocks)?;
                let tb = fusion_tag(b, *first, *second, first_blocks, second_blocks)?;
                match ta.cmp(&tb) {
                    std::cmp::Ordering::Equal => {}
                    other => return Some(other),
                }
            }
            // Fused (fusion after): the levels dominate, then the tag.
            T5Order::Fused {
                first,
                second,
                first_blocks,
                second_blocks,
            } => {
                let ka = self.key(&a.iter)?;
                let kb = self.key(&b.iter)?;
                match ka.cmp(&kb) {
                    std::cmp::Ordering::Equal => {}
                    other => return Some(other),
                }
                let ta = fusion_tag(a, *first, *second, first_blocks, second_blocks)?;
                let tb = fusion_tag(b, *first, *second, first_blocks, second_blocks)?;
                match ta.cmp(&tb) {
                    std::cmp::Ordering::Equal => {}
                    other => return Some(other),
                }
                return Some((a.block.0, a.inst.0).cmp(&(b.block.0, b.inst.0)));
            }
            _ => {}
        }
        let ka = self.key(&a.iter)?;
        let kb = self.key(&b.iter)?;
        match ka.cmp(&kb) {
            std::cmp::Ordering::Equal => {}
            other => return Some(other),
        }
        // Same key: program order (block id, then instruction id).
        Some((a.block.0, a.inst.0).cmp(&(b.block.0, b.inst.0)))
    }
}

/// Build the order a transform induces over a nest.
pub fn transform_order(kind: &T5LoopKind, nest: &LoopNest) -> T5Order {
    let depth = nest.depth();
    match kind {
        T5LoopKind::Interchange { outer, inner } => {
            let mut levels: Vec<u32> = (1..=depth).collect();
            let o = *outer as usize;
            let i = *inner as usize;
            if o >= 1 && i == o + 1 && i <= levels.len() {
                levels.swap(o - 1, i - 1);
            }
            T5Order::Levels(levels)
        }
        T5LoopKind::Tiling { from, to, tile } => {
            let mut inits = BTreeMap::new();
            let mut steps = BTreeMap::new();
            for l in nest.levels.iter() {
                inits.insert(l.level, l.init);
                steps.insert(l.level, l.step);
            }
            T5Order::Tiled {
                from: *from,
                to: *to,
                tile: *tile,
                inits,
                steps,
            }
        }
        // The fused order tags an instance by the loop it belongs to, so it
        // needs both loops' block sets — which the sibling nest carries.
        T5LoopKind::Fusion { first, second } => T5Order::Fused {
            first: *first,
            second: *second,
            first_blocks: nest.blocks.clone(),
            second_blocks: BTreeSet::new(),
        },
    }
}

/// The order the nest executes in *before* a transform: the identity for
/// interchange/tiling, the split order for fusion.
pub fn before_order(kind: &T5LoopKind, nest: &LoopNest) -> T5Order {
    match kind {
        T5LoopKind::Fusion { first, second } => T5Order::Split {
            first: *first,
            second: *second,
            first_blocks: nest.blocks.clone(),
            second_blocks: BTreeSet::new(),
        },
        _ => T5Order::identity(nest.depth()),
    }
}

// ===========================================================================
// Transform kinds and witnesses
// ===========================================================================

/// Which T5 loop transform a candidate is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum T5LoopKind {
    /// Swap two adjacent levels (`inner` must be `outer + 1`).
    Interchange { outer: u32, inner: u32 },
    /// Merge two adjacent sibling loops with identical iteration spaces.
    /// `first`/`second` are the two loop headers, `first` preceding `second`
    /// in program order.
    Fusion { first: BlockId, second: BlockId },
    /// Tile the band of levels `from..=to` with tile size `tile`.
    Tiling { from: u32, to: u32, tile: i64 },
}

impl T5LoopKind {
    /// A stable tag for the transform id hash and for reports.
    pub fn tag(self) -> u8 {
        match self {
            T5LoopKind::Interchange { .. } => 0,
            T5LoopKind::Fusion { .. } => 1,
            T5LoopKind::Tiling { .. } => 2,
        }
    }

    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            T5LoopKind::Interchange { .. } => "interchange",
            T5LoopKind::Fusion { .. } => "fusion",
            T5LoopKind::Tiling { .. } => "tiling",
        }
    }
}

/// The replayable dependence witness for one candidate transform.
///
/// Everything an independent checker needs to re-derive the decision from the
/// raw IR is here: the nest shape, the affine relations, the dependence
/// solution pairs, the transform's induced order, and the FP profile. The
/// checker never reads the pass's conclusion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependenceWitness {
    /// The nest the transform applies to (levels, init/step/bound).
    pub nest: LoopNest,
    /// The sibling nest a fusion merges in — `None` for every other
    /// transform. Its accesses are the tail of `accesses`, so a re-derivation
    /// that only looked at `nest` would see a different subject set and
    /// reject a sound fusion as stale.
    pub sibling: Option<LoopNest>,
    /// Every memory access in the nest with its affine relation.
    pub accesses: Vec<NestAccess>,
    /// Every dependence, memory and loop-carried.
    pub dependences: Vec<Dependence>,
    /// The transform kind.
    pub kind: T5LoopKind,
    /// The order the transform induces.
    pub order: T5Order,
    /// The nest's own order (the "before" side of the comparison).
    pub before: T5Order,
    /// Relaxed-FP profile in effect (licenses FP reordering).
    pub relaxed_fp: bool,
    /// `NoAlias` facts the decision relied on, as `(a, b)` value pairs.
    pub alias_facts: Vec<(ValueId, ValueId)>,
    /// Total conflicting pairs checked (for the report).
    pub pairs_checked: u64,
}

impl DependenceWitness {
    /// Re-derive the affine relations from the raw IR and compare. Used by
    /// the pass itself (self-check before emission) and by the independent
    /// replay in `tests/verify/t5.rs`.
    pub fn rederive_relations(&self, f: &T5Function) -> Result<(), T5Decline> {
        let mut fresh = collect_accesses(&self.nest, f);
        if let Some(sib) = &self.sibling {
            fresh.extend(collect_accesses(sib, f));
        }
        if fresh.len() != self.accesses.len() {
            let inst = fresh
                .first()
                .map(|a| a.inst)
                .unwrap_or_else(|| self.accesses[0].inst);
            return Err(T5Decline::NonAffineAccess { inst });
        }
        for (a, b) in fresh.iter().zip(self.accesses.iter()) {
            if a.inst != b.inst || a.relation != b.relation || a.base != b.base {
                return Err(T5Decline::NonAffineAccess { inst: a.inst });
            }
        }
        Ok(())
    }

    /// The legality criterion, stated exactly:
    ///
    /// for every conflicting pair of instances `(X@i, Y@j)`, the instance
    /// that comes first under `before` must not come later under `order`.
    /// A single flip rejects the transform.
    ///
    /// Returns the number of cross-iteration pairs actually checked.
    pub fn check_order(&self) -> Result<u64, T5Decline> {
        let mut checked: u64 = 0;
        for dep in &self.dependences {
            let from_block = self
                .accesses
                .iter()
                .find(|a| a.inst == dep.from)
                .map(|a| a.block)
                .unwrap_or(dep.to_block);
            for (i, j) in &dep.pairs {
                if i == j {
                    // Same iteration vector: program order decides, and no
                    // transform changes program order inside an iteration.
                    continue;
                }
                let x = Instance {
                    inst: dep.from,
                    block: from_block,
                    iter: i.clone(),
                };
                let y = Instance {
                    inst: dep.to,
                    block: dep.to_block,
                    iter: j.clone(),
                };
                let before = self
                    .before
                    .cmp_inst(&x, &y)
                    .ok_or_else(|| T5Decline::OrderViolation {
                        kind: self.kind.name(),
                        from: dep.from,
                        to: dep.to,
                    })?;
                let after = self
                    .order
                    .cmp_inst(&x, &y)
                    .ok_or_else(|| T5Decline::OrderViolation {
                        kind: self.kind.name(),
                        from: dep.from,
                        to: dep.to,
                    })?;
                checked += 1;
                // The earlier instance must stay earlier (or tie).
                let flipped = match before {
                    std::cmp::Ordering::Less => after == std::cmp::Ordering::Greater,
                    std::cmp::Ordering::Greater => after == std::cmp::Ordering::Less,
                    std::cmp::Ordering::Equal => false,
                };
                if flipped {
                    return Err(T5Decline::OrderViolation {
                        kind: self.kind.name(),
                        from: dep.from,
                        to: dep.to,
                    });
                }
            }
        }
        Ok(checked)
    }

    /// Which dependences carry a floating-point subject that the transform
    /// reorders. Each such dependence needs `Fact::FPReassoc` on the
    /// instruction that computes the carried value, unless the subject is
    /// proven `Fact::ExactInteger` (exact integer arithmetic is associative,
    /// so reordering it is not a reassociation).
    ///
    /// The test is "does the transform change the order at all", not "does
    /// some pairwise order flip". A reduction `s += a[i][j]` carried by the
    /// inner loop keeps every pairwise order under an interchange
    /// (`Add@(i,j-1)` still precedes `Add@(i,j)`) while the *sequence* of
    /// additions becomes `(0,0),(1,0),(2,0),…` instead of
    /// `(0,0),(0,1),(0,2),…` — a different floating-point sum. Pairwise
    /// order preservation is therefore necessary but not sufficient, and the
    /// gate must fire for the whole reordering.
    pub fn fp_gated_dependences(&self, f: &T5Function) -> Vec<(InstId, ValueId)> {
        let mut out: Vec<(InstId, ValueId)> = Vec::new();
        // No reordering, no reassociation.
        if self.order == self.before {
            return out;
        }
        for dep in &self.dependences {
            if dep.source != DepSource::CarriedValue {
                continue;
            }
            if f.supplied.contains(&Fact::ExactInteger(dep.subject)) {
                continue;
            }
            if self.relaxed_fp {
                continue;
            }
            out.push((dep.from, dep.subject));
        }
        out.sort();
        out.dedup();
        out
    }
}

// ===========================================================================
// Dependence analysis
// ===========================================================================

/// Provenance of a value inside a nest: which instruction defines it, and by
/// which per-level iteration offset the defining instance is shifted relative
/// to the reading instance.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Prov {
    inst: InstId,
    /// Per-level offset: the definer runs at `reader_iter + shift[level]`.
    shift: BTreeMap<u32, i64>,
    /// Defined outside the nest: runs once, never loop-carried.
    outside: bool,
}

/// The full dependence analysis result for one nest.
#[derive(Debug, Clone)]
pub struct NestAnalysis {
    pub nest: LoopNest,
    pub accesses: Vec<NestAccess>,
    pub dependences: Vec<Dependence>,
    /// Iteration vectors in program (identity) order.
    pub iterations: Vec<HashMap<u32, i64>>,
}

/// Solve every memory dependence between `accesses` over `iterations`.
///
/// Same base ⇒ the affine address equation decides exactly. Different base
/// ⇒ a supplied `Fact::NoAlias` witness is required, else the pair is
/// unproven and the whole transform is declined (never guessed).
pub fn memory_dependences(
    accesses: &[NestAccess],
    iterations: &[HashMap<u32, i64>],
    f: &T5Function,
) -> Result<Vec<Dependence>, T5Decline> {
    let mut dependences = Vec::new();
    // Group accesses by base.
    let mut by_base: BTreeMap<ValueId, Vec<usize>> = BTreeMap::new();
    for (idx, a) in accesses.iter().enumerate() {
        by_base.entry(a.base).or_default().push(idx);
    }
    let mut proven: HashSet<(ValueId, ValueId)> = HashSet::new();
    for fact in f.supplied {
        if let Fact::NoAlias(a, b) = fact {
            proven.insert((*a, *b));
            proven.insert((*b, *a));
        }
    }
    // Cross-base pairs: unproven non-alias rejects the whole transform.
    let bases: Vec<ValueId> = by_base.keys().copied().collect();
    for (i, x) in bases.iter().enumerate() {
        for y in &bases[i + 1..] {
            if !proven.contains(&(*x, *y)) {
                let a = by_base[x][0];
                let b = by_base[y][0];
                return Err(T5Decline::UnprovenNonAlias {
                    a: accesses[a].inst,
                    b: accesses[b].inst,
                });
            }
        }
    }
    // Same-base pairs: solve the address equation exactly.
    for (_base, idxs) in &by_base {
        for (pos, &x) in idxs.iter().enumerate() {
            for &y in &idxs[pos + 1..] {
                let ax = &accesses[x];
                let ay = &accesses[y];
                if !invariants_cancel(&ax.relation, &ay.relation) {
                    return Err(T5Decline::UnmodellableAlias { a: ax.inst, b: ay.inst });
                }
                let pairs = solve_address_equation(ax, ay, iterations);
                if pairs.is_empty() {
                    continue;
                }
                let kind = match (ax.is_write, ay.is_write) {
                    (true, false) => DepKind::Raw,
                    (false, true) => DepKind::War,
                    (true, true) => DepKind::Waw,
                    (false, false) => continue, // read-read: no dependence
                };
                dependences.push(Dependence {
                    from: ax.inst,
                    to: ay.inst,
                    to_block: ay.block,
                    kind,
                    source: DepSource::Memory,
                    subject: ax.base,
                    pairs,
                });
            }
        }
    }
    Ok(dependences)
}

/// The blocks of the innermost level — the only place the order model is
/// exact.
fn innermost_blocks(nest: &LoopNest) -> &BTreeSet<BlockId> {
    &nest.levels[nest.levels.len() - 1].blocks
}

/// Every access must sit inside the innermost level.
///
/// The legality criterion compares two instances by their iteration vectors
/// and, on a tie, by program order. That is exact only for instructions that
/// run exactly once per full iteration vector. An access in an outer-level
/// block (a latch, say) runs once per *outer* iteration, at a phase of that
/// iteration the model does not track — so its relative order against an
/// innermost access is not derivable from the vectors, and the nest must be
/// declined rather than guessed.
fn check_access_placement(nest: &LoopNest, accesses: &[NestAccess]) -> Result<(), T5Decline> {
    let inner = innermost_blocks(nest);
    for a in accesses {
        if !inner.contains(&a.block) {
            return Err(T5Decline::AccessOutsideInnermost { inst: a.inst });
        }
    }
    Ok(())
}

/// Program order must be well defined inside the innermost level.
///
/// The tie-break for two instances of one iteration vector is
/// `(block id, instruction id)`. That is the real execution order only when
/// block ids are consistent with the level's control flow: every edge that is
/// not the back edge to the header must go to a higher id. A lowered nest
/// satisfies this; a hand-built or re-ordered one may not, and then the
/// tie-break would be a guess.
fn check_block_order(nest: &LoopNest, f: &T5Function) -> Result<(), T5Decline> {
    let level = &nest.levels[nest.levels.len() - 1];
    // The innermost level's block set contains the enclosing levels' latches
    // (they are inside the outer loop's extent), so a back edge of an outer
    // level leaves this set too. Every level header is such a target.
    let headers: BTreeSet<BlockId> = nest.levels.iter().map(|l| l.header).collect();
    for &b in &level.blocks {
        for e in f.cfg.successors(b) {
            let Some(edge) = f.cfg.edge(e) else { continue };
            if headers.contains(&edge.target) {
                continue; // a back edge of some level of this nest
            }
            if edge.target.0 <= b.0 {
                return Err(T5Decline::BlockOrderUndefined { block: b });
            }
        }
    }
    Ok(())
}

/// Analyse one nest: collect accesses, solve the address equations, and
/// derive the loop-carried value dependences.
///
/// Returns `Err` for anything the model cannot express exactly — the caller
/// turns that into a specific [`T5Decline`].
pub fn analyse_nest(nest: &LoopNest, f: &T5Function) -> Result<NestAnalysis, T5Decline> {
    let iterations = match nest.iter_vectors() {
        Some(v) => v,
        None => {
            return Err(T5Decline::IterationSpaceTooLarge {
                header: nest.levels[0].header,
                iterations: nest.total_iterations(),
            })
        }
    };
    let accesses = collect_accesses(nest, f);
    for a in &accesses {
        if a.relation.is_top() {
            return Err(T5Decline::NonAffineAccess { inst: a.inst });
        }
    }
    check_access_placement(nest, &accesses)?;
    check_block_order(nest, f)?;
    // An effect the access model does not cover exactly would be invisible
    // to the dependence analysis; declining is the only sound answer.
    for inst in uncovered_effects(nest, f) {
        return Err(T5Decline::UnmodelledWrite { inst });
    }
    let mut dependences = memory_dependences(&accesses, &iterations, f)?;
    // ---- loop-carried value dependences -------------------------------
    let carried = carried_value_dependences(nest, f, &iterations)?;
    dependences.extend(carried);
    // Deterministic order: by (from, to, kind, source).
    dependences.sort_by(|a, b| {
        (a.from.0, a.to.0, a.kind, a.source, a.subject.0).cmp(&(
            b.from.0,
            b.to.0,
            b.kind,
            b.source,
            b.subject.0,
        ))
    });
    Ok(NestAnalysis {
        nest: nest.clone(),
        accesses,
        dependences,
        iterations,
    })
}

/// Do the invariant (loop-invariant) parts of two relations cancel?
///
/// Two accesses on the same base conflict only when their *invariant* offset
/// terms are identical, so that subtracting the relations removes every
/// runtime value and leaves a pure function of the iteration vectors.
fn invariants_cancel(a: &AffineIndex, b: &AffineIndex) -> bool {
    let mut ma: BTreeMap<ValueId, i64> = BTreeMap::new();
    let mut mb: BTreeMap<ValueId, i64> = BTreeMap::new();
    for t in &a.terms {
        if t.level.is_none() && t.coeff != 0 {
            *ma.entry(t.value).or_insert(0) += t.coeff;
        }
    }
    for t in &b.terms {
        if t.level.is_none() && t.coeff != 0 {
            *mb.entry(t.value).or_insert(0) += t.coeff;
        }
    }
    ma.retain(|_, c| *c != 0);
    mb.retain(|_, c| *c != 0);
    ma == mb
}

/// Solve `addr_a(i) == addr_b(j)` over the iteration space, returning every
/// solution pair with `i ≺ j` in program order.
///
/// The relations are invariant-free (checked by the caller), so each address
/// is an integer function of the iteration vector. A hash map from address
/// to the instances that touch it finds every collision in one pass.
fn solve_address_equation(
    a: &NestAccess,
    b: &NestAccess,
    iterations: &[HashMap<u32, i64>],
) -> Vec<(HashMap<u32, i64>, HashMap<u32, i64>)> {
    let mut buckets: HashMap<i64, Vec<usize>> = HashMap::new();
    for (n, iter) in iterations.iter().enumerate() {
        if let Some(addr) = a.address(iter) {
            buckets.entry(addr).or_default().push(n);
        }
    }
    let mut out: Vec<(HashMap<u32, i64>, HashMap<u32, i64>)> = Vec::new();
    for (n, iter) in iterations.iter().enumerate() {
        let Some(addr) = b.address(iter) else { continue };
        let Some(hits) = buckets.get(&addr) else { continue };
        for &m in hits {
            // `a` is the earlier instruction in program order, so record the
            // pair as (a@i, b@j) whenever a's instance precedes b's.
            if m == n {
                // Same iteration vector: program order decides, and it is
                // unchanged by every transform. Not a cross-iteration pair.
                continue;
            }
            let (i, j) = (iterations[m].clone(), iter.clone());
            out.push((i, j));
        }
    }
    out.sort_by_key(|(a, b)| (iter_key(a), iter_key(b)));
    out
}

/// A canonical, totally ordered key for an iteration vector (level, value)
/// pairs in level order — `HashMap` itself is not `Ord`.
fn iter_key(it: &HashMap<u32, i64>) -> Vec<(u32, i64)> {
    let mut v: Vec<(u32, i64)> = it.iter().map(|(l, x)| (*l, *x)).collect();
    v.sort();
    v
}

/// Derive the loop-carried value dependences through the φ chains.
///
/// A value `v` read by instruction `Y` at iteration `j` was defined by `X` at
/// iteration `j + shift`; when `shift ≠ 0` that is a loop-carried RAW
/// dependence carried at the outermost level where `shift` is non-zero.
fn carried_value_dependences(
    nest: &LoopNest,
    f: &T5Function,
    iterations: &[HashMap<u32, i64>],
) -> Result<Vec<Dependence>, T5Decline> {
    // ---- readers: value → instructions that read it (φ's included) ----
    let mut readers: HashMap<ValueId, Vec<InstId>> = HashMap::new();
    for (&inst, op) in f.insts.iter() {
        let Some(block) = f.inst_block.get(&inst).copied() else { continue };
        if !nest.blocks.contains(&block) {
            continue;
        }
        for v in op_operands(op) {
            readers.entry(v).or_default().push(inst);
        }
    }
    // ---- provenance, memoised, with a depth cap ------------------------
    let mut memo: HashMap<ValueId, Vec<Prov>> = HashMap::new();
    let mut in_progress: HashSet<ValueId> = HashSet::new();
    let mut out: Vec<Dependence> = Vec::new();
    // Deterministic value order.
    let mut values: Vec<ValueId> = f.value_inst.keys().copied().collect();
    values.sort_by_key(|v| v.0);
    for v in values {
        // An induction variable is not a carried *value*: at iteration vector
        // `it` its value is `init + step * it[level]`, a pure function of the
        // vector. No loop transform can change which instance sees which
        // value, so the IV creates no ordering constraint and modelling it as
        // one would only produce spurious declines.
        if nest.iv_level(v).is_some() {
            continue;
        }
        let Some(inst) = f.value_inst.get(&v).copied() else { continue };
        let Some(block) = f.inst_block.get(&inst).copied() else { continue };
        if !nest.blocks.contains(&block) {
            continue;
        }
        let provs = provenance(v, nest, f, &mut memo, &mut in_progress, 0)?;
        let Some(rs) = readers.get(&v) else { continue };
        let inner = innermost_blocks(nest);
        for &reader in rs {
            for p in &provs {
                if p.outside || p.shift.is_empty() {
                    // Same iteration, or loop-invariant: no transform can
                    // change which instance sees which value, so there is no
                    // ordering constraint and no placement requirement.
                    continue;
                }
                // A carried value: both the definer and the reader must run
                // exactly once per full iteration vector, else the order
                // model cannot place them relative to each other.
                let reader_block = f.inst_block.get(&reader).copied();
                if !reader_block.is_some_and(|b| inner.contains(&b)) {
                    return Err(T5Decline::CarriedValueOutsideInnermost { value: v, inst: reader });
                }
                let def_block = f.inst_block.get(&p.inst).copied();
                if !def_block.is_some_and(|b| inner.contains(&b)) {
                    return Err(T5Decline::CarriedValueOutsideInnermost {
                        value: v,
                        inst: p.inst,
                    });
                }
                let pairs = carried_pairs(&p.shift, iterations);
                if pairs.is_empty() {
                    continue;
                }
                out.push(Dependence {
                    from: p.inst,
                    to: reader,
                    to_block: f.inst_block.get(&reader).copied().unwrap_or(BlockId(0)),
                    kind: DepKind::Raw,
                    source: DepSource::CarriedValue,
                    subject: v,
                    pairs,
                });
            }
        }
    }
    Ok(out)
}

/// The solution pairs of a carried dependence with per-level `shift`:
/// `(definer@i, reader@i - shift)` for every `i` where both are inside the
/// iteration space, recorded earlier→later.
fn carried_pairs(
    shift: &BTreeMap<u32, i64>,
    iterations: &[HashMap<u32, i64>],
) -> Vec<(HashMap<u32, i64>, HashMap<u32, i64>)> {
    let mut out = Vec::new();
    for reader_iter in iterations {
        let mut definer_iter = reader_iter.clone();
        let mut ok = true;
        for (level, off) in shift {
            let cur = match definer_iter.get(level) {
                Some(c) => *c,
                None => {
                    ok = false;
                    break;
                }
            };
            definer_iter.insert(*level, cur - *off);
        }
        if !ok {
            continue;
        }
        // Both instances must be inside the iteration space.
        if !iterations.iter().any(|it| *it == definer_iter) {
            continue;
        }
        out.push((definer_iter, reader_iter.clone()));
    }
    out.sort_by_key(|(a, b)| (iter_key(a), iter_key(b)));
    out
}

/// Provenance of `v`: every `(definer, shift)` the φ chains produce.
fn provenance(
    v: ValueId,
    nest: &LoopNest,
    f: &T5Function,
    memo: &mut HashMap<ValueId, Vec<Prov>>,
    in_progress: &mut HashSet<ValueId>,
    depth: u32,
) -> Result<Vec<Prov>, T5Decline> {
    const MAX_DEPTH: u32 = 32;
    if depth > MAX_DEPTH {
        return Err(T5Decline::CarriedValueTooComplex { value: v });
    }
    if let Some(hit) = memo.get(&v) {
        return Ok(hit.clone());
    }
    if !in_progress.insert(v) {
        return Err(T5Decline::CarriedValueTooComplex { value: v });
    }
    let result = (|| {
        let Some(inst) = f.value_inst.get(&v).copied() else {
            // A parameter or entry value: loop-invariant.
            return Ok(vec![Prov { inst: InstId(0), shift: BTreeMap::new(), outside: true }]);
        };
        let Some(block) = f.inst_block.get(&inst).copied() else {
            return Ok(vec![Prov { inst, shift: BTreeMap::new(), outside: true }]);
        };
        if !nest.blocks.contains(&block) {
            return Ok(vec![Prov { inst, shift: BTreeMap::new(), outside: true }]);
        }
        match f.insts.get(&inst) {
            Some(PcOp::Phi { operands }) => {
                let level = match nest.level_of_header(block) {
                    Some(l) => l,
                    None => return Err(T5Decline::CarriedValueTooComplex { value: v }),
                };
                let lvl = nest.levels.iter().find(|l| l.level == level).cloned().unwrap();
                let preds = header_preds(f, block);
                if preds.len() != operands.len() || preds.len() != 2 {
                    return Err(T5Decline::CarriedValueTooComplex { value: v });
                }
                let mut out: Vec<Prov> = Vec::new();
                for (pred, operand) in preds.iter().zip(operands.iter()) {
                    let inner = provenance(*operand, nest, f, memo, in_progress, depth + 1)?;
                    for p in inner {
                        if p.outside {
                            out.push(p);
                            continue;
                        }
                        let mut shift = p.shift.clone();
                        if *pred == lvl.latch {
                            // The back edge delays the value by one iteration
                            // at this level.
                            *shift.entry(level).or_insert(0) -= lvl.step;
                        }
                        out.push(Prov { inst: p.inst, shift, outside: false });
                    }
                }
                Ok(out)
            }
            _ => Ok(vec![Prov { inst, shift: BTreeMap::new(), outside: false }]),
        }
    })();
    in_progress.remove(&v);
    let result = result?;
    memo.insert(v, result.clone());
    Ok(result)
}

/// The header's live predecessor blocks, in edge order.
fn header_preds(f: &T5Function, header: BlockId) -> Vec<BlockId> {
    f.cfg
        .predecessors(header)
        .filter_map(|e| f.cfg.edge(e))
        .map(|e| e.source)
        .collect()
}

/// Every value an op reads (φ operands included).
///
/// Completeness matters: a read the pass forgets is a loop-carried dependence
/// it misses, which is exactly how a reordering becomes unsound.
fn op_operands(op: &PcOp) -> Vec<ValueId> {
    match op {
        PcOp::Phi { operands } => operands.clone(),
        PcOp::Add { a, b }
        | PcOp::Sub { a, b }
        | PcOp::Mul { a, b }
        | PcOp::Div { a, b }
        | PcOp::Mod { a, b }
        | PcOp::CheckedAdd { a, b }
        | PcOp::CheckedMul { a, b }
        | PcOp::Eq { a, b }
        | PcOp::Ne { a, b }
        | PcOp::Lt { a, b }
        | PcOp::Le { a, b }
        | PcOp::Gt { a, b }
        | PcOp::Ge { a, b } => vec![*a, *b],
        PcOp::Neg { a } => vec![*a],
        PcOp::LoadElem { arr, idx } => vec![*arr, *idx],
        PcOp::StoreElem { arr, idx, val } => vec![*arr, *idx, *val],
        PcOp::TypedArrayLoad { arr, idx } => vec![*arr, *idx],
        PcOp::TypedArrayStore { arr, idx, val } => vec![*arr, *idx, *val],
        PcOp::Load { addr, .. } => vec![*addr],
        PcOp::Store { addr, val, .. } => vec![*addr, *val],
        PcOp::Alloc { size } => vec![*size],
        PcOp::AllocArray { len } => vec![*len],
        PcOp::ArrayLength { arr } => vec![*arr],
        PcOp::Branch { cond, .. } => vec![*cond],
        PcOp::Return { val } => val.iter().copied().collect(),
        PcOp::Throw { val } => vec![*val],
        PcOp::Call { callee, args } => {
            let mut v = vec![*callee];
            v.extend(args.iter().copied());
            v
        }
        PcOp::GetProp { obj, key } => vec![*obj, *key],
        PcOp::SetProp { obj, key, val } => vec![*obj, *key, *val],
        PcOp::Const { .. }
        | PcOp::Param { .. }
        | PcOp::TypedArrayKind { .. }
        | PcOp::Jump { .. }
        | PcOp::Other => Vec::new(),
    }
}

/// The base a modelled access touches, when `op` is one of the six access
/// ops the address equation covers exactly.
fn modelled_base(op: &PcOp) -> Option<ValueId> {
    match op {
        PcOp::LoadElem { arr, .. }
        | PcOp::StoreElem { arr, .. }
        | PcOp::TypedArrayLoad { arr, .. }
        | PcOp::TypedArrayStore { arr, .. } => Some(*arr),
        PcOp::Load { addr, .. } | PcOp::Store { addr, .. } => Some(*addr),
        _ => None,
    }
}

/// Instructions inside `nest` whose effects the access model does not cover
/// exactly. Any such instruction declines the nest.
///
/// The model covers exactly one effect shape: a read or write of element (or
/// raw) memory on a base the address equation can name. Everything else is
/// outside it - a property store (which can run a setter), a call, an
/// allocation, a safepoint, an atomic, an access that may throw - and
/// reordering it is not provable, so the nest keeps its original order
/// instead of being guessed at.
///
/// The rule is the crate's own reorder rule (`effects::can_commute`): no
/// unmodelled read or write, no GC, nothing observable, nothing that may
/// throw, no atomics. A missing effect summary counts as uncovered - the
/// pass fails closed.
fn uncovered_effects(nest: &LoopNest, f: &T5Function) -> Vec<InstId> {
    let mut out: Vec<InstId> = Vec::new();
    let mut blocks: Vec<BlockId> = nest.blocks.iter().copied().collect();
    blocks.sort_by_key(|b| b.0);
    // No GC, nothing observable, nothing that may throw, no atomics: the
    // half of the rule both cases share.
    let calm = |e: &EffectSummary| {
        !e.may_throw
            && !e.is_observable()
            && !e.may_gc()
            && !e.may_allocate
            && !e.may_suspend
            && e.atomic_ordering.is_none()
    };
    for b in blocks {
        for &inst in &f.cfg.block(b).instructions {
            let Some(op) = f.insts.get(&inst) else { continue };
            let e = f.effects.get(&inst);
            let ok = match modelled_base(op) {
                // A modelled access: its effects must be exactly the memory
                // of its own base, nothing more.
                Some(base) => e.is_some_and(|e| {
                    calm(e)
                        && !e.reads.is_top()
                        && !e.writes.is_top()
                        && e.reads.iter().all(|l| {
                            matches!(l, Location::Elements(v) | Location::Scalar(v) if *v == base)
                        })
                        && e.writes.iter().all(|l| {
                            matches!(l, Location::Elements(v) | Location::Scalar(v) if *v == base)
                        })
                }),
                // Anything else must be effect-free.
                None => e.is_some_and(|e| calm(e) && e.reads.is_empty() && e.writes.is_empty()),
            };
            if !ok {
                out.push(inst);
            }
        }
    }
    out
}

// ===========================================================================
// Transforms
// ===========================================================================

/// A T5 transform that passed the witness gate and the independent verifier.
///
/// The transform carries its whole [`DependenceWitness`], so the decision can
/// be replayed (and re-derived) without the pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T5Transform {
    Interchange {
        witness: DependenceWitness,
        facts: Vec<Fact>,
    },
    Fusion {
        witness: DependenceWitness,
        facts: Vec<Fact>,
    },
    Tiling {
        witness: DependenceWitness,
        facts: Vec<Fact>,
    },
}

impl T5Transform {
    /// The witness the decision rests on.
    pub fn witness(&self) -> &DependenceWitness {
        match self {
            T5Transform::Interchange { witness, .. }
            | T5Transform::Fusion { witness, .. }
            | T5Transform::Tiling { witness, .. } => witness,
        }
    }

    /// The witness facts this transform declares it relies on.
    pub fn facts(&self) -> &[Fact] {
        match self {
            T5Transform::Interchange { facts, .. }
            | T5Transform::Fusion { facts, .. }
            | T5Transform::Tiling { facts, .. } => facts,
        }
    }

    /// The instruction this transform is keyed on: the first access of the
    /// nest, or the first dependence's earlier instruction when the nest has
    /// no memory access at all.
    pub fn inst(&self) -> InstId {
        let w = self.witness();
        w.accesses
            .first()
            .map(|a| a.inst)
            .or_else(|| w.dependences.first().map(|d| d.from))
            .unwrap_or(InstId(0))
    }

    /// The nest header the transform applies to.
    pub fn header(&self) -> BlockId {
        self.witness().nest.levels[0].header
    }
}

impl Transform for T5Transform {
    fn id(&self) -> TransformId {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let w = self.witness();
        match self {
            T5Transform::Interchange { .. } => 0u8,
            T5Transform::Fusion { .. } => 1u8,
            T5Transform::Tiling { .. } => 2u8,
        }
        .hash(&mut h);
        w.nest.levels[0].header.0.hash(&mut h);
        w.kind.tag().hash(&mut h);
        match w.kind {
            T5LoopKind::Interchange { outer, inner } => {
                outer.hash(&mut h);
                inner.hash(&mut h);
            }
            T5LoopKind::Fusion { first, second } => {
                first.0.hash(&mut h);
                second.0.hash(&mut h);
            }
            T5LoopKind::Tiling { from, to, tile } => {
                from.hash(&mut h);
                to.hash(&mut h);
                tile.hash(&mut h);
            }
        }
        TransformId((h.finish() & 0xffff_ffff) as u32)
    }

    fn correctness_route(&self) -> CorrectnessRoute {
        // The transform is licensed by a dependence witness that an
        // independent checker replays from the raw IR (BASELINE F3: the
        // proof is about order preservation, not about profitability).
        CorrectnessRoute::DirectProof
    }

    // A reordering removes no effects: every instruction keeps the effects
    // it had. Claiming otherwise would be a producer claim the verifier must
    // not trust (A8.4), so nothing is claimed.
    fn claimed_removed_effects(&self) -> Vec<InstId> {
        Vec::new()
    }
}

// ===========================================================================
// The witness gate
// ===========================================================================

/// Pass configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct T5Config {
    /// How many transforms one pass run may emit.
    pub max_transforms: usize,
    /// Relaxed-FP profile: licenses FP reordering (`Fact::FPReassoc`).
    pub relaxed_fp: bool,
}

impl Default for T5Config {
    fn default() -> Self {
        Self {
            max_transforms: 8,
            relaxed_fp: false,
        }
    }
}

/// The witness gate: everything that must hold before a transform may be
/// emitted. Every rejection names the missing witness, never "not optimized".
///
/// 1. the affine relations re-derive from the raw IR (no stale subject),
/// 2. the order criterion holds for every conflicting pair,
/// 3. every FP-gated dependence carries `Fact::FPReassoc` (or its subject is
///    proven `Fact::ExactInteger`, or the relaxed profile is on),
/// 4. every `NoAlias` fact the decision relied on is actually supplied.
pub fn check_t5_facts(w: &DependenceWitness, f: &T5Function) -> Result<Vec<Fact>, T5Decline> {
    // (1) stale-subject check.
    w.rederive_relations(f)?;
    // (2) order preservation.
    w.check_order()?;
    // (3) FP gate.
    let mut needed: Vec<Fact> = Vec::new();
    for (inst, _subject) in w.fp_gated_dependences(f) {
        let fact = Fact::FPReassoc(inst);
        if !f.supplied.contains(&fact) {
            return Err(T5Decline::MissingFacts(vec![fact]));
        }
        needed.push(fact);
    }
    // (4) alias facts the decision relied on.
    for (a, b) in &w.alias_facts {
        let fact = Fact::NoAlias(*a, *b);
        if !f.supplied.contains(&fact) {
            return Err(T5Decline::MissingFacts(vec![fact]));
        }
        needed.push(fact);
    }
    let mut seen: HashSet<Fact> = HashSet::new();
    needed.retain(|f| seen.insert(f.clone()));
    Ok(needed)
}

/// The result of running the T5 pass over one function.
#[derive(Debug, Clone, Default)]
pub struct T5PassReport {
    /// Transforms that passed the witness gate and verifier validation.
    pub applied: Vec<T5Transform>,
    /// Candidate nests that fell back to their original loop, with the
    /// specific reason.
    pub declined: Vec<(BlockId, T5Decline)>,
    /// Nests subsumed by an applied fusion: their iterations run inside the
    /// fused loop, so they are neither transformed nor declined on their own.
    pub fused_away: BTreeSet<BlockId>,
    /// The witnesses behind the applied transforms (for the replay).
    pub witnesses: Vec<DependenceWitness>,
    /// C3 proof-package fact references per keyed instruction.
    pub fact_refs: BTreeMap<InstId, Vec<FactId>>,
    /// Witnesses the applied transforms actually relied on.
    pub facts_used: HashSet<Fact>,
    /// Witnesses relied on but absent from `fact_ids` — they cannot be
    /// serialized into a proof package, so the artifact must not claim them.
    pub unresolved_facts: HashSet<Fact>,
    /// Effect map after every applied transform (a reordering changes none).
    pub effects_after: HashMap<InstId, EffectSummary>,
}

impl T5PassReport {
    /// True when every discovered nest is accounted for: applied or declined
    /// with a reason. A `false` result means the pass silently dropped a
    /// nest — a bug.
    pub fn covers_every_nest(&self, nests: &[(BlockId, Result<LoopNest, T5Decline>)]) -> bool {
        let mut covered: BTreeSet<BlockId> = BTreeSet::new();
        covered.extend(self.applied.iter().map(|t| t.header()));
        covered.extend(self.declined.iter().map(|(h, _)| *h));
        covered.extend(self.fused_away.iter().copied());
        nests.iter().all(|(h, _)| covered.contains(h))
    }
}

// ===========================================================================
// The pass driver
// ===========================================================================

/// Run the T5 pass over one function.
///
/// Every discovered nest ends up in `applied` or in `declined` with a
/// specific reason — the total-coverage invariant
/// ([`T5PassReport::covers_every_nest`]).
pub fn run_t5_pass(
    f: &T5Function,
    cfg: &T5Config,
    verifier: &mut IndependentVerifier,
) -> T5PassReport {
    let mut report = T5PassReport::default();
    report.effects_after = f.effects.clone();
    let nests = discover_nests(f);
    for (header, nest) in &nests {
        // A sibling already fused into an earlier transform runs inside that
        // fused loop: analysing it again would double-count its iterations.
        if report.fused_away.contains(header) {
            continue;
        }
        if report.applied.len() >= cfg.max_transforms {
            report.declined.push((
                *header,
                T5Decline::BudgetExhausted { header: *header },
            ));
            continue;
        }
        let nest = match nest {
            Ok(n) => n.clone(),
            Err(d) => {
                report.declined.push((*header, d.clone()));
                continue;
            }
        };
        let analysis = match analyse_nest(&nest, f) {
            Ok(a) => a,
            Err(d) => {
                report.declined.push((*header, d));
                continue;
            }
        };
        let base_analysis = analysis.clone();
        let mut emitted = false;
        for kind in candidate_kinds(&nest, f) {
            if report.applied.len() >= cfg.max_transforms {
                report.declined.push((
                    *header,
                    T5Decline::BudgetExhausted { header: *header },
                ));
                emitted = true;
                break;
            }
            // Fusion analyses the two sibling loops as one execution; every
            // other transform analyses this nest alone.
            let analysis = match kind {
                T5LoopKind::Fusion { second, .. } => {
                    let finder = LoopFinder::new(f.cfg, f.insts, f.inst_block, f.value_inst);
                    let mut finder = finder;
                    finder.discover();
                    match assemble_nest(&finder, second) {
                        Ok(sib) => match analyse_fusion(&nest, &sib, f) {
                            Ok(a) => a,
                            Err(d) => {
                                report.declined.push((*header, d));
                                continue;
                            }
                        },
                        Err(d) => {
                            report.declined.push((*header, d));
                            continue;
                        }
                    }
                }
                _ => base_analysis.clone(),
            };
            let witness = match build_witness(&analysis, kind, f, cfg) {
                Ok(w) => w,
                Err(d) => {
                    report.declined.push((*header, d));
                    continue;
                }
            };
            let facts = match check_t5_facts(&witness, f) {
                Ok(facts) => facts,
                Err(d) => {
                    report.declined.push((*header, d));
                    continue;
                }
            };
            let transform = match kind {
                T5LoopKind::Interchange { .. } => T5Transform::Interchange {
                    witness: witness.clone(),
                    facts: facts.clone(),
                },
                T5LoopKind::Fusion { .. } => T5Transform::Fusion {
                    witness: witness.clone(),
                    facts: facts.clone(),
                },
                T5LoopKind::Tiling { .. } => T5Transform::Tiling {
                    witness: witness.clone(),
                    facts: facts.clone(),
                },
            };
            // Independent verifier: a reordering must not gain effects.
            match validate_transformation(
                verifier,
                &transform,
                f.effects,
                &report.effects_after,
                None,
            ) {
                Ok(()) => {}
                Err(e) => {
                    report
                        .declined
                        .push((*header, T5Decline::VerifierRejected(e)));
                    continue;
                }
            }
            let key = transform.inst();
            let mut ids: Vec<FactId> = Vec::new();
            for fact in &facts {
                report.facts_used.insert(fact.clone());
                match f.fact_ids.get(fact) {
                    Some(id) => ids.push(*id),
                    None => {
                        report.unresolved_facts.insert(fact.clone());
                    }
                }
            }
            report.fact_refs.insert(key, ids);
            report.witnesses.push(witness);
            report.applied.push(transform);
            emitted = true;
            // A fusion subsumes the sibling nest: its iterations now run
            // inside the fused loop, so it is neither transformed nor
            // declined on its own. Drop any decline an earlier pass over the
            // sibling recorded for it.
            if let T5LoopKind::Fusion { second, .. } = kind {
                report.fused_away.insert(second);
                report.declined.retain(|(h, _)| *h != second);
            }
        }
        if !emitted {
            // No candidate was even constructible: record the nest as
            // declined with the analysis' own reason so coverage holds.
            if !report.declined.iter().any(|(h, _)| h == header) {
                report.declined.push((
                    *header,
                    T5Decline::MissingFacts(Vec::new()),
                ));
            }
        }
    }
    report
}

/// The candidate transforms for one nest, in deterministic order.
fn candidate_kinds(nest: &LoopNest, f: &T5Function) -> Vec<T5LoopKind> {
    let mut out: Vec<T5LoopKind> = Vec::new();
    let depth = nest.depth();
    // Interchange: every adjacent level pair.
    for l in 1..depth {
        out.push(T5LoopKind::Interchange { outer: l, inner: l + 1 });
    }
    // Tiling: the whole band, for tile sizes that actually change the order.
    if depth >= 2 {
        let max_trips = nest
            .levels
            .iter()
            .map(|l| l.trips())
            .max()
            .unwrap_or(0);
        for tile in [2i64, 4] {
            if (tile as u64) < max_trips {
                out.push(T5LoopKind::Tiling { from: 1, to: depth, tile });
            }
        }
    }
    // Fusion: sibling loops after this nest.
    out.extend(fusion_candidates(nest, f));
    out
}

/// Find the sibling loop that immediately follows `nest` in the CFG, when
/// both have the same depth and identical per-level bounds.
fn fusion_candidates(nest: &LoopNest, f: &T5Function) -> Vec<T5LoopKind> {
    let finder = LoopFinder::new(f.cfg, f.insts, f.inst_block, f.value_inst);
    let mut finder = finder;
    finder.discover();
    let exit = loop_exit(&finder, &nest.levels[0]);
    let Some(exit) = exit else { return Vec::new() };
    // The sibling's preheader must be the exit block.
    let Some((sib_header, sib)) = finder.loops.iter().find(|(h, _)| {
        f.cfg
            .predecessors(**h)
            .filter_map(|e| f.cfg.edge(e))
            .any(|e| e.source == exit)
    }) else {
        return Vec::new();
    };
    let _ = sib;
    // Per-level bounds must match, else the iteration spaces differ.
    let sib_nest = match assemble_nest(&finder, *sib_header) {
        Ok(n) => n,
        Err(_) => return Vec::new(),
    };
    if sib_nest.levels.len() != nest.levels.len() {
        return Vec::new();
    }
    for (a, b) in nest.levels.iter().zip(sib_nest.levels.iter()) {
        if a.init != b.init || a.step != b.step || a.bound != b.bound {
            return Vec::new();
        }
    }
    vec![T5LoopKind::Fusion {
        first: nest.levels[0].header,
        second: *sib_header,
    }]
}

/// The block a loop exits to (the non-latch successor of the latch, or of
/// the header when the body is empty).
fn loop_exit(finder: &LoopFinder, level: &NestLevel) -> Option<BlockId> {
    for b in std::iter::once(level.latch).chain(level.blocks.iter().copied()) {
        for s in finder.succs(b) {
            if !level.blocks.contains(&s) && s != level.header {
                return Some(s);
            }
        }
    }
    None
}

/// Analyse a fusion candidate: the two sibling loops as one execution.
///
/// The iteration space is shared (the candidate check already proved the
/// per-level bounds match), so a store in the first loop and a load in the
/// second are compared by the same address equation as two accesses inside
/// one loop. Loop-carried values are derived per loop, and any value that
/// flows from the first loop's body into the second declines the transform.
pub fn analyse_fusion(
    first: &LoopNest,
    second: &LoopNest,
    f: &T5Function,
) -> Result<NestAnalysis, T5Decline> {
    let iterations = match first.iter_vectors() {
        Some(v) => v,
        None => {
            return Err(T5Decline::IterationSpaceTooLarge {
                header: first.levels[0].header,
                iterations: first.total_iterations(),
            })
        }
    };
    // The two loops must have the same shape, else the fused body would run
    // a different number of times than either original loop.
    if second.levels.len() != first.levels.len() {
        return Err(T5Decline::NotRectangular {
            header: second.levels[0].header,
        });
    }
    for (a, b) in first.levels.iter().zip(second.levels.iter()) {
        if a.init != b.init || a.step != b.step || a.bound != b.bound {
            return Err(T5Decline::NotRectangular {
                header: second.levels[0].header,
            });
        }
    }
    let mut accesses = collect_accesses(first, f);
    accesses.extend(collect_accesses(second, f));
    for a in &accesses {
        if a.relation.is_top() {
            return Err(T5Decline::NonAffineAccess { inst: a.inst });
        }
    }
    // Each loop's own accesses must sit in that loop's innermost level.
    let split = collect_accesses(first, f).len();
    check_access_placement(first, &accesses[..split])?;
    check_access_placement(second, &accesses[split..])?;
    check_block_order(first, f)?;
    check_block_order(second, f)?;
    for inst in uncovered_effects(first, f) {
        return Err(T5Decline::UnmodelledWrite { inst });
    }
    for inst in uncovered_effects(second, f) {
        return Err(T5Decline::UnmodelledWrite { inst });
    }
    let mut dependences = memory_dependences(&accesses, &iterations, f)?;
    dependences.extend(carried_value_dependences(first, f, &iterations)?);
    dependences.extend(carried_value_dependences(second, f, &iterations)?);
    // Cross-loop value flow: the first loop's body must not define anything
    // the second loop reads.
    for v in cross_loop_values(first, second, f) {
        return Err(T5Decline::FusionValueFlow { value: v });
    }
    sort_dependences(&mut dependences);
    Ok(NestAnalysis {
        nest: first.clone(),
        accesses,
        dependences,
        iterations,
    })
}

/// Values defined inside `first`'s blocks and read inside `second`'s blocks.
fn cross_loop_values(first: &LoopNest, second: &LoopNest, f: &T5Function) -> Vec<ValueId> {
    let mut out: BTreeSet<ValueId> = BTreeSet::new();
    for (&inst, op) in f.insts.iter() {
        let Some(block) = f.inst_block.get(&inst).copied() else {
            continue;
        };
        if !second.blocks.contains(&block) {
            continue;
        }
        for v in op_operands(op) {
            let Some(def) = f.value_inst.get(&v).copied() else {
                continue;
            };
            let Some(db) = f.inst_block.get(&def).copied() else {
                continue;
            };
            if first.blocks.contains(&db) {
                out.insert(v);
            }
        }
    }
    out.into_iter().collect()
}

/// Deterministic dependence order: by (from, to, kind, source, subject).
fn sort_dependences(deps: &mut [Dependence]) {
    deps.sort_by(|a, b| {
        (a.from.0, a.to.0, a.kind, a.source, a.subject.0).cmp(&(
            b.from.0,
            b.to.0,
            b.kind,
            b.source,
            b.subject.0,
        ))
    });
}

/// The `NoAlias` witnesses the decision relied on: every proven pair among
/// the distinct bases the nest actually touches.
fn relied_on_alias_facts(accesses: &[NestAccess], f: &T5Function) -> Vec<(ValueId, ValueId)> {
    let mut bases: BTreeSet<ValueId> = BTreeSet::new();
    for a in accesses {
        bases.insert(a.base);
    }
    let bases: Vec<ValueId> = bases.into_iter().collect();
    let mut out: Vec<(ValueId, ValueId)> = Vec::new();
    for (i, x) in bases.iter().enumerate() {
        for y in &bases[i + 1..] {
            let has = |a: ValueId, b: ValueId| {
                f.supplied.contains(&Fact::NoAlias(a, b)) || f.supplied.contains(&Fact::NoAlias(b, a))
            };
            if has(*x, *y) {
                out.push((*x, *y));
            }
        }
    }
    out
}

/// Re-derive the sibling nest at `header` from the raw IR.
///
/// The fusion order and the witness's re-derivation both need it, and both
/// the pass and the independent replay must derive it the same way — from
/// the raw IR alone.
fn assemble_sibling(header: BlockId, f: &T5Function) -> Option<LoopNest> {
    let finder = LoopFinder::new(f.cfg, f.insts, f.inst_block, f.value_inst);
    let mut finder = finder;
    finder.discover();
    assemble_nest(&finder, header).ok()
}

/// Fill in the sibling block set of a fusion order.
fn with_sibling(
    order: T5Order,
    first: BlockId,
    second: BlockId,
    sib: &BTreeSet<BlockId>,
) -> T5Order {
    match order {
        T5Order::Split { first_blocks, .. } => T5Order::Split {
            first,
            second,
            first_blocks,
            second_blocks: sib.clone(),
        },
        T5Order::Fused { first_blocks, .. } => T5Order::Fused {
            first,
            second,
            first_blocks,
            second_blocks: sib.clone(),
        },
        other => other,
    }
}

/// Build the replayable witness for one candidate transform.
///
/// The witness is built from the analysis, never from the pass's conclusion:
/// an independent checker re-derives the relations and re-runs the order
/// criterion from the raw IR alone.
pub fn build_witness(
    analysis: &NestAnalysis,
    kind: T5LoopKind,
    f: &T5Function,
    cfg: &T5Config,
) -> Result<DependenceWitness, T5Decline> {
    let nest = &analysis.nest;
    let order = transform_order(&kind, nest);
    let before = before_order(&kind, nest);
    // A fusion order tags an instance by the loop it belongs to, so it needs
    // the *sibling's* block set as well. Re-derived here (not passed in) so
    // the independent replay builds the identical order — and stored in the
    // witness so its re-derivation sees the same subject set.
    let (order, before, sibling) = match kind {
        T5LoopKind::Fusion { first, second } => {
            let sib = assemble_sibling(second, f);
            let sib_blocks = sib
                .as_ref()
                .map(|n| n.blocks.clone())
                .unwrap_or_default();
            (
                with_sibling(order, first, second, &sib_blocks),
                with_sibling(before, first, second, &sib_blocks),
                sib,
            )
        }
        _ => (order, before, None),
    };
    let alias_facts = relied_on_alias_facts(&analysis.accesses, f);
    let mut pairs_checked: u64 = 0;
    for dep in &analysis.dependences {
        for (i, j) in &dep.pairs {
            if i != j {
                pairs_checked += 1;
            }
        }
    }
    Ok(DependenceWitness {
        nest: nest.clone(),
        sibling,
        accesses: analysis.accesses.clone(),
        dependences: analysis.dependences.clone(),
        kind,
        order,
        before,
        relaxed_fp: cfg.relaxed_fp,
        alias_facts,
        pairs_checked,
    })
}


#[cfg(test)]
mod iteration_arithmetic_tests {
    use super::*;

    fn level(level: u32, init: i64, step: i64, bound: i64) -> NestLevel {
        NestLevel {
            level, init, step, bound, header: BlockId(level),
            latch: BlockId(level), iv: ValueId(level),
            blocks: BTreeSet::new(), guard: "test",
        }
    }

    #[test]
    fn extreme_trip_counts() {
        assert_eq!(level(1, i64::MIN, 1, i64::MAX).trips(), u64::MAX);
        assert_eq!(level(1, i64::MAX, -1, i64::MIN).trips(), u64::MAX);
        assert_eq!(level(1, i64::MAX, i64::MIN, i64::MIN).trips(), 2);
    }

    #[test]
    fn enumeration_does_not_increment_past_last_value() {
        let nest = LoopNest {
            levels: vec![level(1, i64::MAX - 1, 2, i64::MAX)],
            blocks: BTreeSet::new(),
        };
        assert_eq!(nest.iter_vectors().unwrap()[0][&1], i64::MAX - 1);
        let nest = LoopNest {
            levels: vec![level(1, i64::MIN + 1, -2, i64::MIN)],
            blocks: BTreeSet::new(),
        };
        assert_eq!(nest.iter_vectors().unwrap()[0][&1], i64::MIN + 1);
    }

    #[test]
    fn huge_and_empty_products_decline_or_short_circuit() {
        let mut nest = LoopNest {
            levels: (1..=3).map(|i| level(i, i64::MIN, 1, i64::MAX)).collect(),
            blocks: BTreeSet::new(),
        };
        assert_eq!(nest.total_iterations(), u128::MAX);
        assert!(nest.iter_vectors().is_none());
        nest.levels.push(level(4, 0, 1, 0));
        assert_eq!(nest.total_iterations(), 0);
        assert!(nest.iter_vectors().unwrap().is_empty());
    }
}


#[cfg(test)]
mod t5_exclusive_bound_tests {
    use super::{const_value, normalized_guard_bound as bound, NestLevel};
    use crate::ir::pcssa::ops::PcConst;
    use crate::ir::pcssa::ids::{BlockId, ValueId};
    use std::collections::BTreeSet;

    #[test]
    fn float_bounds_require_exact_safe_integers_without_negative_zero() {
        assert_eq!(const_value(&PcConst::Float(42.0)), Some(42));
        assert_eq!(const_value(&PcConst::Float(-42.0)), Some(-42));
        assert_eq!(
            const_value(&PcConst::Float(9_007_199_254_740_991.0)),
            Some(9_007_199_254_740_991)
        );
        for value in [
            1e30, -1e30, 9_007_199_254_740_992.0,
            -9_007_199_254_740_992.0, f64::NAN,
            f64::INFINITY, f64::NEG_INFINITY, 0.5, -0.0,
        ] {
            assert_eq!(const_value(&PcConst::Float(value)), None);
        }
        assert_eq!(const_value(&PcConst::Int(i64::MAX)), Some(i64::MAX));
    }

    #[test]
    fn ascending_guard_and_swapped_operands_have_equal_bounds() {
        assert_eq!(bound(8, "Lt", true), Some((8, "Lt")));
        assert_eq!(bound(7, "Le", true), Some((8, "Le")));
        assert_eq!(bound(8, "Gt", false), Some((8, "Lt")));
        assert_eq!(bound(7, "Ge", false), Some((8, "Le")));
    }

    #[test]
    fn descending_guard_and_swapped_operands_have_equal_bounds() {
        assert_eq!(bound(0, "Gt", true), Some((0, "Gt")));
        assert_eq!(bound(1, "Ge", true), Some((0, "Ge")));
        assert_eq!(bound(0, "Lt", false), Some((0, "Gt")));
        assert_eq!(bound(1, "Le", false), Some((0, "Ge")));
    }

    #[test]
    fn extreme_inclusive_guards_fail_closed() {
        assert_eq!(bound(i64::MAX, "Le", true), None);
        assert_eq!(bound(i64::MAX, "Ge", false), None);
        assert_eq!(bound(i64::MIN, "Ge", true), None);
        assert_eq!(bound(i64::MIN, "Le", false), None);
    }

    /// Exhaustively compare normalized trip counts to executing the source
    /// relation over a bounded integer domain. This catches off-by-one errors
    /// in negative strides and operand reversals without trusting the same
    /// normalization arithmetic as its own oracle.
    #[test]
    fn normalized_trip_counts_match_direct_comparison_oracle() {
        for c in -4i64..=4 {
            for init in -4i64..=4 {
                for step in [-3i64, -2, -1, 1, 2, 3] {
                    for cmp in ["Lt", "Le", "Gt", "Ge"] {
                        for iv_on_left in [true, false] {
                            let (exclusive, direction) =
                                bound(c, cmp, iv_on_left).unwrap();
                            let ascending = matches!(direction, "Lt" | "Le");
                            if ascending != (step > 0) {
                                continue; // The recognizer must decline this loop.
                            }
                            let cond = |iv: i64| {
                                let (x, y) = if iv_on_left {
                                    (iv, c)
                                } else {
                                    (c, iv)
                                };
                                match cmp {
                                    "Lt" => x < y,
                                    "Le" => x <= y,
                                    "Gt" => x > y,
                                    "Ge" => x >= y,
                                    _ => unreachable!(),
                                }
                            };
                            let mut v = init;
                            let mut actual = 0u64;
                            while cond(v) {
                                actual += 1;
                                assert!(actual <= 32, "unexpected nontermination");
                                v += step;
                            }
                            let level = NestLevel {
                                level: 1,
                                header: BlockId(1),
                                latch: BlockId(2),
                                iv: ValueId(1),
                                init,
                                step,
                                bound: exclusive,
                                blocks: BTreeSet::new(),
                                guard: direction,
                            };
                            assert_eq!(
                                level.trips(), actual,
                                "cmp={cmp} iv_left={iv_on_left} init={init} step={step} c={c}"
                            );
                        }
                    }
                }
            }
        }
    }
}
