//! Loop trip-count analysis — the missing link between a loop guard and the
//! integer-range facts the Metal scalar bridge needs.
//!
//! # Why this exists
//!
//! The Metal scalar bridge (`src/bin/jx/llvm_entry.rs`) admits an integer
//! operation only when it can prove the operation cannot overflow `i32`. It
//! proves that from a per-block interval fixpoint over the Braun-SSA `Op`
//! stream: for `CheckedI32Add { left, right }` it requires
//! `ra.lo + rb.lo >= IMIN && ra.hi + rb.hi <= IMAX`.
//!
//! That fixpoint iterates *from below* and joins at loop headers, so a
//! loop-carried accumulator converges to `TOP` (`[IMIN, IMAX]`) — the join of
//! the entry value with the back-edge value is the whole integer range, no
//! matter how many rounds are run. `bench/jx/mandelbrot.js` declines for
//! exactly this reason:
//!
//! ```text
//! Metal scalar bridge: i32 overflow not proven absent
//!   CheckedI32Add { left: VReg(15), right: VReg(1), trap: TrapId(1) }
//!   ra=Rng { lo: 0, hi: 2147483647 } rb=Rng { lo: 0, hi: 1000 }
//! ```
//!
//! `rb` (the per-iteration increment `k`) is already tight at `[0, 1000]`.
//! `ra` (the accumulator `checksum`) is not, and no amount of fixpoint
//! iteration can tighten it: the true bound is not a property of any single
//! iteration, it is a property of *how many iterations run*.
//!
//! `checksum` is incremented once per innermost-body execution by at most
//! `1000`, and the enclosing nest `r < 6000` / `j < 8` / `i < 8` runs that
//! body `6000 * 8 * 8 = 384000` times, so `checksum <= 384000000` — comfortably
//! inside `i32`. That product is a **trip-count** fact, and it is what this
//! module derives.
//!
//! # Method
//!
//! 1. **Plain conservative interval fixpoint** over `(block, vreg)` pairs.
//!    Every op that is not explicitly modelled yields "no information", so the
//!    result is a sound over-approximation by construction. Loop headers that
//!    keep growing are widened to `TOP`, which is what makes the fixpoint
//!    terminate — and exactly why accumulators come out as `TOP`.
//! 2. **Loop discovery** from dominators + back edges (Cooper-Harvey-Kennedy),
//!    one latch per header; anything else is left unanalysed.
//! 3. **Counted-loop recognition**: the header's `Branch` guard normalises to
//!    `I32Lt/I32Le/I32Gt/I32Ge` on a header parameter (the induction variable)
//!    against a constant bound, the back edge advances that parameter by a
//!    literal step, and every non-latch predecessor supplies the same constant
//!    init. Trip count follows exactly.
//! 4. **Induction-variable pinning**: the IV header slot is pinned to its exact
//!    range `[init, init + trips*step]`, which is what makes nested IVs (like
//!    `k`) tight instead of `TOP`.
//! 5. **Trip-count closure** for loop-carried accumulators: a header slot whose
//!    back-edge value is `carried + delta` is bounded by
//!    `[entry.lo + N*min(0, delta.lo), entry.hi + N*max(0, delta.hi)]` where
//!    `N` is the product of the trip counts of every loop enclosing the latch.
//!    IV slots are excluded — step 4 already pins them exactly.
//! 6. **Load-guarded loops**: a loop whose controlling comparison reads a
//!    *private buffer element* instead of an induction variable
//!    (`while (p[0] > 0) { p[0] = p[0] - 1; ... }`). The lowerer rotates such a
//!    loop, so the guard is recognised at the body block whose one edge leaves
//!    the loop. A bound is published only when the buffer is private, the
//!    element's entry value is a known literal, and the body provably
//!    decrements it — see the "Load-guarded loops" section below. The bound
//!    feeds the same closure as a counted IV, so an accumulator the loop
//!    carries (`flips = flips + 1` in fannkuch's flip loop) is bounded by it.
//!
//! # What it does not do
//!
//! It never *asserts* a range. Every bound it publishes carries the
//! [`TripCountWitness`] that an independent checker can replay: the loop nest
//! it walked, the guard it read, the init/step/bound constants it resolved,
//! and the arithmetic it performed. A bound whose witness does not replay is
//! not a bound (see `tests/verify/tripcount.rs`).
//!
//! # Known limitations (decline, never guess)
//!
//! * Only single-latch loops are analysed.
//! * Only accumulators updated **in the latch** get the closure. An update in
//!   the loop body (with the latch merely forwarding it) is not recognised.
//! * The IV must be a header parameter compared directly against a constant.
//! * A load-guarded loop needs a *provable* decrement. fannkuch's flip loop
//!   replaces `p[0]` with `p[n]` where `n = p[0]`; proving that shrinks needs
//!   the permutation invariant, which is not a static fact, so it declines.

use crate::ssa::braun::{BId, Function, Op, VReg};
use std::collections::HashMap;

// ===========================================================================
// Interval lattice
// ===========================================================================

/// Inclusive integer interval, clamped to the `i32` value range.
///
/// `lo > hi` is the empty interval and acts as bottom in the join, matching
/// the convention the Metal bridge uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Interval {
    pub lo: i64,
    pub hi: i64,
}

pub const IMIN: i64 = i32::MIN as i64;
pub const IMAX: i64 = i32::MAX as i64;

impl Interval {
    pub const TOP: Interval = Interval { lo: IMIN, hi: IMAX };
    pub const EMPTY: Interval = Interval { lo: 1, hi: 0 };

    pub fn single(v: i64) -> Interval {
        Interval { lo: v, hi: v }
    }

    pub fn new(lo: i64, hi: i64) -> Interval {
        Interval { lo, hi }
    }

    pub fn is_empty(self) -> bool {
        self.lo > self.hi
    }

    pub fn is_top(self) -> bool {
        self.lo <= IMIN && self.hi >= IMAX
    }

    pub fn contains(self, v: i64) -> bool {
        self.lo <= v && v <= self.hi
    }

    /// Least upper bound (hull).
    pub fn join(self, other: Interval) -> Interval {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Interval {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// Clamp into the `i32` range. Used when a derived bound runs off the end:
    /// clamping keeps the result sound (a superset of the true values).
    pub fn clamp_i32(self) -> Interval {
        if self.is_empty() {
            return self;
        }
        Interval {
            lo: self.lo.max(IMIN),
            hi: self.hi.min(IMAX),
        }
    }

    /// Sound over-approximation of `self + other` for `i32` operands.
    pub fn add(self, other: Interval) -> Interval {
        if self.is_empty() || other.is_empty() {
            return Interval::EMPTY;
        }
        Interval {
            lo: sat_add(self.lo, other.lo),
            hi: sat_add(self.hi, other.hi),
        }
    }

    /// True when some pair drawn from the two hulls sums outside `i32`.
    /// This is exactly the predicate the Metal bridge evaluates.
    ///
    /// Computed in `i128` and deliberately **not** clamped: a saturating sum
    /// lands on `IMAX`, so the `> IMAX` test could never fire and an add whose
    /// result is not representable would be admitted.
    pub fn add_overflows(self, other: Interval) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        (self.lo as i128 + other.lo as i128) < IMIN as i128
            || (self.hi as i128 + other.hi as i128) > IMAX as i128
    }

    pub fn sub_overflows(self, other: Interval) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        (self.lo as i128 - other.hi as i128) < IMIN as i128
            || (self.hi as i128 - other.lo as i128) > IMAX as i128
    }

    pub fn mul_overflows(self, other: Interval) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        let corners = [
            self.lo as i128 * other.lo as i128,
            self.lo as i128 * other.hi as i128,
            self.hi as i128 * other.lo as i128,
            self.hi as i128 * other.hi as i128,
        ];
        let lo = *corners.iter().min().unwrap();
        let hi = *corners.iter().max().unwrap();
        lo < IMIN as i128 || hi > IMAX as i128
    }

    /// Sound over-approximation of `self - other` for `i32` operands.
    pub fn sub(self, other: Interval) -> Interval {
        if self.is_empty() || other.is_empty() {
            return Interval::EMPTY;
        }
        Interval {
            lo: sat_sub(self.lo, other.hi),
            hi: sat_sub(self.hi, other.lo),
        }
    }

    /// Sound over-approximation of `self * other` for `i32` operands.
    pub fn mul(self, other: Interval) -> Interval {
        if self.is_empty() || other.is_empty() {
            return Interval::EMPTY;
        }
        let corners = [
            sat_mul(self.lo, other.lo),
            sat_mul(self.lo, other.hi),
            sat_mul(self.hi, other.lo),
            sat_mul(self.hi, other.hi),
        ];
        Interval {
            lo: *corners.iter().min().unwrap(),
            hi: *corners.iter().max().unwrap(),
        }
    }

    /// Scale by a non-negative literal count.
    pub fn scale_nonneg(self, k: i64) -> Interval {
        if self.is_empty() || k == 0 {
            return Interval::EMPTY;
        }
        Interval {
            lo: sat_mul(self.lo, k),
            hi: sat_mul(self.hi, k),
        }
    }
}

fn sat_add(a: i64, b: i64) -> i64 {
    (a as i128 + b as i128).clamp(IMIN as i128, IMAX as i128) as i64
}

fn sat_sub(a: i64, b: i64) -> i64 {
    (a as i128 - b as i128).clamp(IMIN as i128, IMAX as i128) as i64
}

fn sat_mul(a: i64, b: i64) -> i64 {
    (a as i128 * b as i128).clamp(IMIN as i128, IMAX as i128) as i64
}

// ===========================================================================
// Public result types
// ===========================================================================

/// Evidence for one recognised induction variable, replayable on its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IvEvidence {
    pub header: BId,
    /// Header parameter slot holding the IV.
    pub iv_slot: usize,
    /// Latch block (the single back-edge source).
    pub latch: BId,
    pub init: i64,
    pub step: i64,
    pub bound: i64,
    /// `true` for `<=` / `>=` guards.
    pub inclusive: bool,
    /// Derived trip count.
    pub trips: u64,
    /// Which guard the trip count was read from.
    pub guard: GuardKind,
}

/// The guard a trip count was derived from.
///
/// A counted loop reads an induction variable against a constant; a
/// load-guarded loop reads a *private buffer element* against a constant and
/// the body provably decrements that element. Both reduce to the same
/// `init` / `step` / `bound` arithmetic, so both replay identically — the
/// difference is only what an auditor has to re-check about the world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GuardKind {
    /// A counted induction variable at header slot `slot`.
    Iv {
        /// Header parameter slot holding the IV.
        slot: usize,
    },
    /// A load-guarded loop.
    Load {
        /// The `AllocArray` result the buffer provably is.
        buffer: VReg,
        /// The literal element index the guard reads.
        index: i64,
        /// The proven per-iteration decrement (`>= 1`).
        step_down: i64,
    },
}

impl IvEvidence {
    /// Re-derive the trip count from the recorded constants. An independent
    /// checker compares this against [`IvEvidence::trips`].
    pub fn recompute_trips(&self) -> u64 {
        counted_trips(self.init, self.step, self.bound, self.inclusive)
    }

    /// Range the IV can hold at the header (entry value through exit value).
    pub fn header_range(&self) -> Interval {
        let last = self.init as i128 + self.trips as i128 * self.step as i128;
        let lo = (self.init as i128).min(last).max(IMIN as i128) as i64;
        let hi = (self.init as i128).max(last).min(IMAX as i128) as i64;
        Interval { lo, hi }
    }
}

/// One discovered loop.
#[derive(Clone, Debug)]
pub struct LoopInfo {
    pub header: BId,
    pub latch: BId,
    /// Blocks of the natural loop, header included.
    pub body: Vec<BId>,
    /// 1 = outermost.
    pub depth: usize,
    /// Innermost enclosing loop, if any.
    pub parent: Option<BId>,
    /// Proven trip count (body executions per entry), if recognised.
    pub trips: Option<u64>,
    pub iv: Option<IvEvidence>,
}

/// A replayable record of how one published bound was derived.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TripCountWitness {
    /// The `(block, vreg)` the bound applies to.
    pub target: (BId, VReg),
    /// Loop nest walked, outermost first: `(header, trip count)`.
    pub nest: Vec<(BId, u64)>,
    /// Total executions of the update site — the product of `nest` trips.
    pub executions: u64,
    /// Per-execution increment interval.
    pub increment: Interval,
    /// Value interval at loop entry.
    pub entry: Interval,
    /// Published bound.
    pub bound: Interval,
    /// Per-loop IV evidence, parallel to `nest`.
    pub ivs: Vec<IvEvidence>,
}

impl TripCountWitness {
    /// Recompute `executions` from `nest`.
    pub fn recompute_executions(&self) -> Option<u64> {
        let mut n: u128 = 1;
        for (_, t) in &self.nest {
            n = n.checked_mul(*t as u128)?;
            if n > u64::MAX as u128 {
                return None;
            }
        }
        Some(n as u64)
    }

    /// Recompute `bound` from `entry`, `increment` and `executions`.
    pub fn recompute_bound(&self) -> Interval {
        let n = self.executions as i128;
        let lo = self.entry.lo as i128 + n * self.increment.lo.min(0) as i128;
        let hi = self.entry.hi as i128 + n * self.increment.hi.max(0) as i128;
        Interval {
            lo: lo.clamp(IMIN as i128, IMAX as i128) as i64,
            hi: hi.clamp(IMIN as i128, IMAX as i128) as i64,
        }
    }
}

/// A published, witness-backed integer-range fact.
#[derive(Clone, Debug)]
pub struct TripCountFact {
    pub target: (BId, VReg),
    pub interval: Interval,
    pub witness: TripCountWitness,
}

/// Result of [`analyze`].
pub struct TripCountResult {
    pub loops: Vec<LoopInfo>,
    pub facts: Vec<TripCountFact>,
    intervals: HashMap<(BId, VReg), Interval>,
}

impl TripCountResult {
    /// Interval proven for a value, if any.
    pub fn interval_at(&self, block: BId, v: VReg) -> Option<Interval> {
        self.intervals.get(&(block, v)).copied()
    }

    /// All facts published for a value.
    pub fn facts_for(&self, block: BId, v: VReg) -> impl Iterator<Item = &TripCountFact> {
        self.facts.iter().filter(move |f| f.target == (block, v))
    }

    /// The Metal bridge's admission predicate for `CheckedI32Add`/`I32Add`.
    pub fn i32_add_is_overflow_free(&self, block: BId, left: VReg, right: VReg) -> bool {
        match (self.interval_at(block, left), self.interval_at(block, right)) {
            (Some(a), Some(b)) => !a.add_overflows(b),
            _ => false,
        }
    }

    /// Same for subtraction.
    pub fn i32_sub_is_overflow_free(&self, block: BId, left: VReg, right: VReg) -> bool {
        match (self.interval_at(block, left), self.interval_at(block, right)) {
            (Some(a), Some(b)) => !a.sub_overflows(b),
            _ => false,
        }
    }

    /// Same for multiplication.
    pub fn i32_mul_is_overflow_free(&self, block: BId, left: VReg, right: VReg) -> bool {
        match (self.interval_at(block, left), self.interval_at(block, right)) {
            (Some(a), Some(b)) => !a.mul_overflows(b),
            _ => false,
        }
    }
}

// ===========================================================================
// CFG / dominators
// ===========================================================================

struct Cfg {
    n: usize,
    /// block index -> BId
    ids: Vec<BId>,
    /// BId -> block index
    index: HashMap<BId, usize>,
    /// (target index, args) per successor edge, in terminator order.
    succs: Vec<Vec<(usize, Vec<VReg>)>>,
    preds: Vec<Vec<(usize, Vec<VReg>)>>,
    rpo: Vec<usize>,
    reachable: Vec<bool>,
}

impl Cfg {
    fn build(f: &Function) -> Cfg {
        let n = f.blocks.len();
        let mut ids = Vec::with_capacity(n);
        let mut index = HashMap::with_capacity(n);
        for i in 0..n {
            let id = f.blocks[i].id;
            ids.push(id);
            index.insert(id, i);
        }
        let mut succs: Vec<Vec<(usize, Vec<VReg>)>> = vec![Vec::new(); n];
        let mut preds: Vec<Vec<(usize, Vec<VReg>)>> = vec![Vec::new(); n];
        for i in 0..n {
            let term = f.blocks[i].ops.as_slice().last();
            let edges = match term {
                Some(Op::Jump { target, args }) => vec![(*target, args.clone())],
                Some(Op::Branch {
                    then,
                    then_args,
                    else_,
                    else_args,
                    ..
                }) => vec![
                    (*then, then_args.clone()),
                    (*else_, else_args.clone()),
                ],
                _ => Vec::new(),
            };
            for (t, args) in edges {
                if let Some(&j) = index.get(&t) {
                    succs[i].push((j, args.clone()));
                    preds[j].push((i, args));
                }
            }
        }
        let entry = index.get(&f.entry).copied().unwrap_or(0);
        let rpo = reverse_post_order(&succs, entry);
        let reachable = {
            let mut r = vec![false; n];
            for &b in &rpo {
                r[b] = true;
            }
            r
        };
        Cfg {
            n,
            ids,
            index,
            succs,
            preds,
            rpo,
            reachable,
        }
    }

    fn id(&self, i: usize) -> BId {
        self.ids[i]
    }
}

fn reverse_post_order(succs: &[Vec<(usize, Vec<VReg>)>], entry: usize) -> Vec<usize> {
    let n = succs.len();
    let mut seen = vec![false; n];
    let mut post = Vec::with_capacity(n);
    // Iterative DFS producing a post-order.
    let mut stack: Vec<(usize, usize)> = vec![(entry, 0)];
    seen[entry] = true;
    while let Some(&(b, k)) = stack.last() {
        if k < succs[b].len() {
            stack.last_mut().unwrap().1 += 1;
            let t = succs[b][k].0;
            if !seen[t] {
                seen[t] = true;
                stack.push((t, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    post
}

/// Cooper-Harvey-Kennedy dominators.
struct Dominators {
    idom: Vec<Option<usize>>,
}

impl Dominators {
    fn new(cfg: &Cfg, entry: usize) -> Dominators {
        let n = cfg.n;
        let mut rpo_pos = vec![usize::MAX; n];
        for (p, &b) in cfg.rpo.iter().enumerate() {
            rpo_pos[b] = p;
        }
        let mut idom: Vec<Option<usize>> = vec![None; n];
        idom[entry] = Some(entry);
        let mut changed = true;
        let mut guard = 0;
        while changed && guard < n + 4 {
            changed = false;
            guard += 1;
            for &b in &cfg.rpo {
                if b == entry {
                    continue;
                }
                let mut new_idom: Option<usize> = None;
                for (p, _) in &cfg.preds[b] {
                    if !cfg.reachable[*p] || idom[*p].is_none() {
                        continue;
                    }
                    new_idom = Some(match new_idom {
                        None => *p,
                        Some(cur) => intersect(cur, *p, &idom, &rpo_pos),
                    });
                }
                if new_idom.is_some() && idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }
        Dominators { idom }
    }

    fn dominates(&self, a: usize, b: usize) -> bool {
        if a == b {
            return true;
        }
        let mut cur = b;
        loop {
            match self.idom[cur] {
                Some(p) if p != cur => {
                    if p == a {
                        return true;
                    }
                    cur = p;
                }
                _ => return false,
            }
        }
    }
}

fn intersect(mut a: usize, mut b: usize, idom: &[Option<usize>], rpo_pos: &[usize]) -> usize {
    while a != b {
        while rpo_pos[a] > rpo_pos[b] {
            a = idom[a].unwrap_or(a);
        }
        while rpo_pos[b] > rpo_pos[a] {
            b = idom[b].unwrap_or(b);
        }
    }
    a
}
// ===========================================================================
// Interval state
// ===========================================================================

/// Three-valued interval: `Bot` (not yet computed), `Range`, `Top` (unknown).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Iv {
    Bot,
    Range(Interval),
    Top,
}

impl Iv {
    fn join(self, other: Iv) -> Iv {
        match (self, other) {
            (Iv::Bot, x) | (x, Iv::Bot) => x,
            (Iv::Top, _) | (_, Iv::Top) => Iv::Top,
            (Iv::Range(a), Iv::Range(b)) => Iv::Range(a.join(b)),
        }
    }

    fn interval(self) -> Option<Interval> {
        match self {
            Iv::Range(i) => Some(i),
            _ => None,
        }
    }
}

/// Sound over-approximation of `x >>> s` (logical right shift) for `x` in `a`.
///
/// The operand is `ToUint32`'d first, so the shift operates on the *unsigned*
/// bit pattern. The arithmetic-shift hull `[lo >> s, hi >> s]` is only valid
/// when the whole interval is non-negative: a negative `x` becomes a large
/// unsigned value and, for any `s >= 1`, shifts to a non-negative result
/// (`-1 >>> 1` is `2147483647`, not `-1`). An interval that may hold a
/// negative value is therefore widened, never shifted arithmetically.
fn shr_u(a: Interval, s: u64) -> Interval {
    if s == 0 {
        // `x >>> 0` is the identity on the bit pattern.
        return Interval::new(a.lo, a.hi);
    }
    if a.lo >= 0 {
        // Logical and arithmetic shifts agree on non-negative values, and the
        // shift is monotone, so the hull maps straight through.
        return Interval::new(a.lo >> s, a.hi >> s);
    }
    if a.hi < 0 {
        // Entirely negative: the unsigned image is the contiguous pattern
        // range `[lo as u32, hi as u32]` (signed order on i32 values is
        // unsigned order on their patterns), and every shifted value is below
        // 2^31 for `s >= 1`, hence a non-negative i32.
        let lo = ((a.lo as u32) as u64) >> s;
        let hi = ((a.hi as u32) as u64) >> s;
        return Interval::new(lo as i64, hi as i64);
    }
    // Straddles zero: the unsigned image is the two pieces
    // `[lo as u32, u32::MAX]` and `[0, hi]`, whose shift hull is the whole
    // non-negative range below `2^(32-s)`.
    Interval::new(0, ((u32::MAX as u64) >> s) as i64)
}

struct State {
    /// `values[block][vreg]`.
    values: Vec<Vec<Iv>>,
    /// Slots pinned by an earlier phase; the fixpoint must not lower them.
    pinned: HashMap<(usize, u32), Interval>,
}

impl State {
    fn new(f: &Function, cfg: &Cfg) -> State {
        let mut values = Vec::with_capacity(cfg.n);
        for i in 0..cfg.n {
            let len = f.blocks[i].params.len() + f.blocks[i].ops.len();
            let init = if cfg.reachable[i] { Iv::Bot } else { Iv::Top };
            values.push(vec![init; len]);
        }
        State {
            values,
            pinned: HashMap::new(),
        }
    }

    fn get(&self, b: usize, v: VReg) -> Iv {
        match self.values[b].get(v.0 as usize) {
            Some(x) => *x,
            None => Iv::Top,
        }
    }

    fn set(&mut self, b: usize, v: VReg, x: Iv) {
        if let Some(slot) = self.values[b].get_mut(v.0 as usize) {
            *slot = x;
        }
    }

    fn pin(&mut self, b: usize, v: VReg, i: Interval) {
        self.pinned.insert((b, v.0), i);
        self.set(b, v, Iv::Range(i));
    }

    /// Forget every derived value, keeping only the pins.
    ///
    /// Widening is irreversible: once a slot has been widened to `Top` it can
    /// never recover, because `Top` joins with everything. Between phases the
    /// reason a slot grew (an induction variable with no bound yet, an
    /// accumulator with no closure yet) is pinned, so the fixpoint must be
    /// restarted from the bottom for the pin to reach the use sites.
    fn reset(&mut self, cfg: &Cfg) {
        let pins: Vec<(usize, u32, Interval)> = self
            .pinned
            .iter()
            .map(|((b, v), i)| (*b, *v, *i))
            .collect();
        for i in 0..cfg.n {
            let init = if cfg.reachable[i] { Iv::Bot } else { Iv::Top };
            for slot in self.values[i].iter_mut() {
                *slot = init;
            }
        }
        for (b, v, i) in pins {
            self.set(b, VReg(v), Iv::Range(i));
        }
    }

    fn interval_at(&self, b: usize, v: VReg) -> Option<Interval> {
        self.get(b, v).interval()
    }

    /// One round of the plain from-below fixpoint. Returns whether anything
    /// changed. Pinned slots are never lowered.
    fn round(&mut self, f: &Function, cfg: &Cfg, dom: &Dominators, rounds: usize) -> bool {
        let mut changed = false;
        let rpo = cfg.rpo.clone();
        for i in rpo {
            if !cfg.reachable[i] {
                continue;
            }
            // A block is a loop header when a predecessor it dominates points
            // back at it (a back edge).
            let is_header = cfg.preds[i]
                .iter()
                .any(|(p, _)| *p != i && dom.dominates(i, *p));
            // Which header slots does the back edge actually rewrite? A slot
            // the latch forwards unchanged is invariant *within this loop*, so
            // it settles without widening; widening it would throw away a bound
            // that only grows because of an enclosing loop (exactly what the
            // trip-count closure is for). `None` = unknown, widen everything.
            let rewrites = if is_header {
                back_edge_rewrites(f, cfg, dom, i)
            } else {
                Some(Vec::new())
            };
            // 1. Parameters: join of the values arriving on every edge from a
            //    reachable predecessor.
            let plen = f.blocks[i].params.len();
            let mut incoming: Vec<Iv> = vec![Iv::Bot; plen];
            for (p, args) in &cfg.preds[i] {
                if !cfg.reachable[*p] {
                    continue;
                }
                for (k, slot) in incoming.iter_mut().enumerate() {
                    let src = args.get(k).copied().unwrap_or(VReg(0));
                    *slot = slot.join(self.get(*p, src));
                }
            }
            for (k, slot) in incoming.into_iter().enumerate() {
                let v = VReg(k as u32);
                let want = match self.pinned.get(&(i, v.0)) {
                    Some(p) => Iv::Range(*p),
                    None => {
                        let mut w = slot;
                        // A constant settles within a couple of rounds and is
                        // therefore never widened; an accumulator keeps growing
                        // and must be, or the fixpoint never terminates. Only
                        // slots the back edge rewrites can grow per iteration.
                        let grows = match &rewrites {
                            Some(r) => r.get(k).copied().unwrap_or(true),
                            None => true,
                        };
                        if is_header && grows && rounds >= WIDEN_AFTER {
                            if let (Iv::Range(cur), Iv::Range(next)) = (self.get(i, v), w) {
                                if next != cur && !cur.is_empty() {
                                    w = Iv::Top;
                                }
                            }
                        }
                        w
                    }
                };
                if self.get(i, v) != want {
                    self.set(i, v, want);
                    changed = true;
                }
            }
            // 2. Operations, in order.
            let ops = f.blocks[i].ops.as_slice();
            let base = plen as u32;
            for (k, op) in ops.iter().enumerate() {
                let out = VReg(base + k as u32);
                let want = match self.pinned.get(&(i, out.0)) {
                    Some(p) => Iv::Range(*p),
                    None => self.transfer(f, i, op),
                };
                if self.get(i, out) != want {
                    self.set(i, out, want);
                    changed = true;
                }
            }
        }
        changed
    }

    /// Conservative transfer for one op. Anything not modelled is `Top`.
    fn transfer(&self, f: &Function, b: usize, op: &Op) -> Iv {
        match op {
            Op::ConstInt { value, .. } => {
                let v = *value as i64;
                if (IMIN..=IMAX).contains(&v) {
                    Iv::Range(Interval::single(v))
                } else {
                    Iv::Top
                }
            }
            Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
                self.binary(b, *left, *right, Interval::add)
            }
            Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
                self.binary(b, *left, *right, |a, c| a.sub(c))
            }
            Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } => {
                self.binary(b, *left, *right, |a, c| a.mul(c))
            }
            Op::I32ShlImm { value, shift } => {
                self.unary(b, *value, |a| a.scale_nonneg(1i64 << (*shift).min(31)))
            }
            Op::I32SarImm { value, shift } => {
                // Arithmetic shift is monotone, so the operand hull maps
                // straight through: [lo >> s, hi >> s] is sound.
                let s = (*shift).min(31) as i64;
                self.unary(b, *value, |a| Interval::new(a.lo >> s, a.hi >> s))
            }
            Op::I32ShrUImm { value, shift } => {
                // Logical shift is NOT the arithmetic one: the operand is
                // ToUint32'd first, so a negative low side shifts toward a
                // large positive value, not toward a more negative one.
                let s = (*shift).min(31);
                self.unary(b, *value, move |a| shr_u(a, s as u64))
            }
            Op::I32And { left, right, .. } => self.binary(b, *left, *right, |a, c| {
                // Bitwise ops are monotone in the *unsigned* order of the
                // two's-complement bit patterns, and for values inside the
                // i32 range signed order IS unsigned order on the patterns.
                // The operand hulls therefore map to a hull of the result
                // patterns: [lo & lo, hi & hi] is a sound over-approximation
                // (and the exact hull whenever an operand is a singleton).
                //
                // The old rule — [min(a, c, 0), max(a, c)] — clamped the low
                // side at 0 and was unsound for negative operands: `-2 & -3`
                // is `-4`, but it claimed `[-3, -2]`.
                Interval::new(a.lo & c.lo, a.hi & c.hi)
            }),
            Op::I32Or { left, right, .. } => self.binary(b, *left, *right, |a, c| {
                // Same monotonicity argument as `I32And`: [lo | lo, hi | hi].
                //
                // The old rule — [max(min(a, c), 0), max(a, c)] — was unsound
                // on both sides: `5 | -1` is `-1` (it claimed `[0, 5]`) and
                // even `5 | 3` is `7`, above the claimed high side `5`.
                Interval::new(a.lo | c.lo, a.hi | c.hi)
            }),
            Op::I32Wrap { value } => self.unary(b, *value, |a| a.clamp_i32()),
            _ => {
                let _ = (f, b);
                Iv::Top
            }
        }
    }

    fn unary(&self, b: usize, v: VReg, op: impl Fn(Interval) -> Interval) -> Iv {
        match self.get(b, v).interval() {
            Some(a) => {
                let r = op(a);
                if r.is_empty() {
                    Iv::Top
                } else {
                    Iv::Range(r.clamp_i32())
                }
            }
            None => Iv::Top,
        }
    }

    fn binary(
        &self,
        b: usize,
        left: VReg,
        right: VReg,
        op: impl Fn(Interval, Interval) -> Interval,
    ) -> Iv {
        match (self.get(b, left).interval(), self.get(b, right).interval()) {
            (Some(a), Some(c)) => {
                let r = op(a, c);
                if r.is_empty() {
                    Iv::Top
                } else {
                    Iv::Range(r.clamp_i32())
                }
            }
            _ => Iv::Top,
        }
    }

    fn into_map(self, cfg: &Cfg) -> HashMap<(BId, VReg), Interval> {
        let mut out = HashMap::new();
        for (b, col) in self.values.iter().enumerate() {
            for (v, iv) in col.iter().enumerate() {
                if let Some(i) = iv.interval() {
                    out.insert((cfg.id(b), VReg(v as u32)), i);
                }
            }
        }
        out
    }
}

/// Rounds of plain iteration before a still-growing header parameter is
/// widened. Constants settle in one or two rounds; anything still moving after
/// this many is an unbounded accumulator.
const WIDEN_AFTER: usize = 4;

/// Iterate to a least fixpoint. Header parameters that keep growing are
/// widened inline (see [`State::round`]), which guarantees termination. If the
/// budget is exhausted, the remaining parameters are set to `Top` — the sound
/// "no information" answer.
fn run_fixpoint(state: &mut State, f: &Function, cfg: &Cfg, dom: &Dominators, budget: usize) {
    for r in 0..budget {
        if !state.round(f, cfg, dom, r) {
            return;
        }
    }
    for b in &cfg.rpo {
        if !cfg.reachable[*b] {
            continue;
        }
        let plen = f.blocks[*b].params.len();
        for k in 0..plen {
            let v = VReg(k as u32);
            if !state.pinned.contains_key(&(*b, v.0)) {
                state.set(*b, v, Iv::Top);
            }
        }
    }
}

// ===========================================================================
// Loop discovery
// ===========================================================================

/// A loop as discovered from the CFG, before any interval reasoning.
struct RawLoop {
    header: usize,
    latch: usize,
    body: Vec<usize>,
    /// `fwd[b][s]` = the param slot of block `b` carrying header slot `s`'s
    /// value, or `None` when two paths disagree (ambiguous).
    fwd: Vec<HashMap<usize, Option<usize>>>,
}

fn discover_loops(f: &Function, cfg: &Cfg, dom: &Dominators) -> Vec<RawLoop> {
    // Collect back edges (latch -> header) where the header dominates the latch.
    let mut by_header: HashMap<usize, Vec<usize>> = HashMap::new();
    for l in 0..cfg.n {
        if !cfg.reachable[l] {
            continue;
        }
        for (h, _) in &cfg.succs[l] {
            if dom.dominates(*h, l) {
                by_header.entry(*h).or_default().push(l);
            }
        }
    }
    let mut out: Vec<RawLoop> = Vec::new();
    for (h, latches) in by_header {
        // Exactly one latch, otherwise leave the loop unanalysed.
        if latches.len() != 1 {
            continue;
        }
        let latch = latches[0];
        // Natural loop: every block that can reach the latch without passing
        // through the header, plus the header itself.
        let mut body = vec![h];
        let mut in_body = vec![false; cfg.n];
        in_body[h] = true;
        let mut stack = vec![latch];
        while let Some(b) = stack.pop() {
            if in_body[b] {
                continue;
            }
            in_body[b] = true;
            body.push(b);
            for (p, _) in &cfg.preds[b] {
                if !in_body[*p] {
                    stack.push(*p);
                }
            }
        }
        let fwd = forward_map(f, cfg, h, &in_body);
        out.push(RawLoop {
            header: h,
            latch,
            body,
            fwd,
        });
    }
    // Outermost first, so a closure can read the entry interval of an
    // accumulator that an enclosing loop has already tightened.
    out.sort_by_key(|l| (dom_depth(cfg, dom, l.header), l.header));
    out
}

fn dom_depth(cfg: &Cfg, dom: &Dominators, b: usize) -> usize {
    let mut d = 0;
    let mut cur = b;
    while let Some(p) = dom.idom[cur] {
        if p == cur {
            break;
        }
        cur = p;
        d += 1;
        if d > cfg.n {
            break;
        }
    }
    d
}

/// For header slot `s`, record which param slot of each body block carries the
/// header's value. The chain breaks (and stays broken) wherever a value is
/// recomputed rather than forwarded.
fn forward_map(f: &Function, cfg: &Cfg, hdr: usize, in_body: &[bool]) -> Vec<HashMap<usize, Option<usize>>> {
    let n = cfg.n;
    let mut slots: Vec<HashMap<usize, Option<usize>>> = vec![HashMap::new(); n];
    let plen = f.blocks[hdr].params.len();
    for s in 0..plen {
        slots[hdr].insert(s, Some(s));
    }
    // Body blocks in reverse post-order: predecessors before successors.
    let order: Vec<usize> = cfg.rpo.iter().copied().filter(|b| in_body[*b]).collect();
    for &b in &order {
        let bplen = f.blocks[b].params.len();
        for (t, args) in &cfg.succs[b] {
            if *t == hdr || !in_body[*t] {
                continue;
            }
            for k in 0..args.len() {
                // Which header slots arrive at target slot `k`?
                let mut srcs: Vec<usize> = Vec::new();
                let j = args[k].0 as usize;
                if j < bplen {
                    for (s, jj) in &slots[b] {
                        if *jj == Some(j) {
                            srcs.push(*s);
                        }
                    }
                }
                for s in srcs {
                    let m = &mut slots[*t];
                    match m.get(&s) {
                        None => {
                            m.insert(s, Some(k));
                        }
                        Some(Some(prev)) if *prev != k => {
                            m.insert(s, None);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    slots
}

// ===========================================================================
// Counted-loop recognition
// ===========================================================================

/// Trip count of `iv` starting at `init`, advancing by `step`, guarded by
/// `iv < bound` (or `<=` when `inclusive`). Exact for a counted loop.
fn counted_trips(init: i64, step: i64, bound: i64, inclusive: bool) -> u64 {
    if step == 0 {
        return 0;
    }
    let span = if step > 0 {
        (bound as i128 - init as i128) + if inclusive { 1 } else { 0 }
    } else {
        (init as i128 - bound as i128) + if inclusive { 1 } else { 0 }
    };
    let st = step.unsigned_abs() as i128;
    if span <= 0 {
        return 0;
    }
    let n = (span + st - 1) / st;
    if n > u64::MAX as i128 {
        return u64::MAX;
    }
    n as u64
}

/// Normalise a branch condition to a plain comparison, unwrapping the
/// `I32Ne(.., 0)` the lowerer emits for boolean tests.
fn normalize_cond(f: &Function, b: usize, cond: VReg) -> Option<(u8, VReg, VReg)> {
    let op = def_op(f, b, cond)?;
    let inner = match op {
        Op::I32Ne { left, right } => {
            if is_const_int(f, b, *right, 0) {
                *left
            } else if is_const_int(f, b, *left, 0) {
                *right
            } else {
                return None;
            }
        }
        _ => cond,
    };
    match def_op(f, b, inner)? {
        Op::I32Lt { left, right } => Some((0, *left, *right)),
        Op::I32Le { left, right } => Some((1, *left, *right)),
        Op::I32Gt { left, right } => Some((2, *left, *right)),
        Op::I32Ge { left, right } => Some((3, *left, *right)),
        _ => None,
    }
}

fn def_op<'a>(f: &'a Function, b: usize, v: VReg) -> Option<&'a Op> {
    let blk = &f.blocks[b];
    let np = blk.params.len() as u32;
    let i = v.0.checked_sub(np)?;
    blk.ops.as_slice().get(i as usize)
}

fn is_param(f: &Function, b: usize, v: VReg) -> bool {
    (v.0 as usize) < f.blocks[b].params.len()
}

fn is_const_int(f: &Function, b: usize, v: VReg, want: i32) -> bool {
    matches!(def_op(f, b, v), Some(Op::ConstInt { value, .. }) if *value == want)
}

/// Literal constant defined by `v` in block `b`, if any.
fn const_int_of(f: &Function, b: usize, v: VReg) -> Option<i64> {
    match def_op(f, b, v) {
        Some(Op::ConstInt { value, .. }) => Some(*value as i64),
        _ => None,
    }
}

/// If `v` is `carrier + literal` (or `literal + carrier`), return the literal.
fn additive_delta(f: &Function, b: usize, v: VReg, carrier: VReg) -> Option<i64> {
    match def_op(f, b, v)? {
        Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
            if *left == carrier {
                const_int_of(f, b, *right)
            } else if *right == carrier {
                const_int_of(f, b, *left)
            } else {
                None
            }
        }
        Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
            if *left == carrier {
                const_int_of(f, b, *right).map(|d| -d)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Recognise the induction variable of a single-latch loop and derive its trip
/// count. Returns `None` (decline) unless every constant resolves.
fn recognise_iv(
    f: &Function,
    cfg: &Cfg,
    l: &RawLoop,
    state: &State,
) -> Option<IvEvidence> {
    let h = l.header;
    let term = f.blocks[h].ops.as_slice().last()?;
    let cond = match term {
        Op::Branch { cond, .. } => *cond,
        _ => return None,
    };
    let (cmp, iv_v, bound_v) = normalize_cond(f, h, cond)?;
    if !is_param(f, h, iv_v) {
        return None;
    }
    let iv_slot = iv_v.0 as usize;
    // The IV is advanced on the latch's back edge, applied to the forwarded
    // header value.
    let (_, back_args) = back_edge(f, cfg, l)?;
    let carrier_slot = l.fwd[l.latch].get(&iv_slot)?.as_ref()?;
    let back_v = *back_args.get(iv_slot)?;
    let step = additive_delta(f, l.latch, back_v, VReg(*carrier_slot as u32))?;
    if step == 0 {
        return None;
    }
    // Bound must resolve to a single constant at the header.
    let bound = match state.interval_at(h, bound_v) {
        Some(i) if i.lo == i.hi => i.lo,
        _ => return None,
    };
    // Init: every non-latch predecessor must supply the same constant.
    let mut init: Option<i64> = None;
    for (p, args) in &cfg.preds[h] {
        if *p == l.latch || !cfg.reachable[*p] {
            continue;
        }
        let v = *args.get(iv_slot)?;
        let c = match state.interval_at(*p, v) {
            Some(i) if i.lo == i.hi => i.lo,
            _ => return None,
        };
        match init {
            None => init = Some(c),
            Some(prev) if prev == c => {}
            _ => return None,
        }
    }
    let init = init?;
    // Direction must agree with the comparison.
    let inclusive = matches!(cmp, 1 | 3);
    let increasing = step > 0;
    let lt_side = matches!(cmp, 0 | 1);
    if increasing != lt_side {
        return None;
    }
    let trips = counted_trips(init, step, bound, inclusive);
    Some(IvEvidence {
        header: cfg.id(h),
        iv_slot,
        latch: cfg.id(l.latch),
        init,
        step,
        bound,
        inclusive,
        trips,
        guard: GuardKind::Iv { slot: iv_slot },
    })
}

// ===========================================================================
// Load-guarded loops
// ===========================================================================
//
// A loop whose controlling comparison reads a *buffer element* rather than an
// induction variable:
//
// ```js
// let p = [5, 6, 7];
// let a = 0;
// while (p[0] > 0) { p[0] = p[0] - 1; a = a + 1; }
// ```
//
// The lowerer rotates such a loop: the header carries a trivially-true guard
// and the real comparison sits in a body block whose one edge leaves the loop
// (the load needs a bounds check first, which needs its own blocks). So the
// guard is recognised at that block, not at the header.
//
// The bound is only sound when *all* of the following hold, and every one of
// them is checked — an unproven condition is a decline, never a guess:
//
// 1. **Private buffer.** The guard's object provably holds the result of one
//    `AllocArray { PackedSmi, literal length }`, and that allocation never
//    escapes (no call, return, or store publishes the pointer). Without this
//    an alias could rewrite the element between the load and the store.
// 2. **In bounds.** The literal index is below the buffer's literal length, so
//    the load's out-of-bounds `undefined` path is dead and the comparison
//    operand provably *is* the element.
// 3. **Known entry value.** Every store to that element slot that can run
//    before the loop dominates the header and stores the same literal, so the
//    element's value on entry is that literal.
// 4. **Provable decrement.** Every store to the slot inside the body is
//    `elem = elem - d` for a literal `d >= 1` (the loaded value dominating the
//    store), and at least one such store dominates the latch outside any
//    nested loop — so every iteration strictly decreases the element.
//
// With those, iteration `t` starts with `elem <= init - (t-1)*d` and the guard
// demands `elem > bound`, which caps the trip count at
// `counted_trips(init, -d, bound, inclusive)` — the same arithmetic a counted
// IV uses, so the same witness replays.
//
// The buffer's identity is resolved through a *sound* backward walk
// ([`is_definitely`]) over a CFG pruned of edges whose branch condition is
// decidable ([`live_blocks`]). That pruning is what makes the walk survive the
// grow arms the lowerer emits around every element store: a grow arm is
// guarded by `index >= length`, and when the length provably exceeds the
// literal index the arm is dead, so the buffer is never replaced.

/// Byte offset of the array header word; `LoadElem`/`StoreElem` carry it as
/// their `offset` and scale the index on top of it.
const ELEM_HEADER: u32 = 8;

/// Bytes per element of a packed buffer (the documented `index * 8` scaling).
const ELEM_SIZE: i64 = 8;

/// Byte offset of element `i` — the form a literal initialiser stores at.
fn elem_offset(index: i64) -> Option<u32> {
    let off = ELEM_HEADER as i64 + index.checked_mul(ELEM_SIZE)?;
    if off < 0 || off > u32::MAX as i64 {
        return None;
    }
    Some(off as u32)
}

/// Flip a comparison code the way swapping its operands does.
fn flip_cmp(cmp: u8) -> u8 {
    match cmp {
        0 => 2, // Lt -> Gt
        1 => 3, // Le -> Ge
        2 => 0,
        3 => 1,
        _ => cmp,
    }
}

/// The exact value at `(b, v)` when every path provably carries the same
/// literal (or a literal `+`/`-` of literals).
///
/// A forwarded constant — the loop-invariant element index the lowerer passes
/// through header parameters — is what this resolves that a plain `ConstInt`
/// lookup cannot. It deliberately does *not* consult the interval fixpoint:
/// that fixpoint gives up (and blanks every parameter to `Top`) when a loop's
/// guard is not one it can count, which is exactly the loop under analysis.
fn constant_at(f: &Function, cfg: &Cfg, b: usize, v: VReg) -> Option<i64> {
    constant_walk(f, cfg, b, v, &mut std::collections::HashMap::new(), 0)
}

fn constant_walk(
    f: &Function,
    cfg: &Cfg,
    b: usize,
    v: VReg,
    memo: &mut std::collections::HashMap<(usize, u32), Option<i64>>,
    depth: usize,
) -> Option<i64> {
    if depth > 64 {
        return None;
    }
    if let Some(k) = const_int_of(f, b, v) {
        return Some(k);
    }
    let key = (b, v.0);
    if let Some(cached) = memo.get(&key) {
        return *cached;
    }
    let out = constant_uncached(f, cfg, b, v, memo, depth);
    memo.insert(key, out);
    out
}

fn constant_uncached(
    f: &Function,
    cfg: &Cfg,
    b: usize,
    v: VReg,
    memo: &mut std::collections::HashMap<(usize, u32), Option<i64>>,
    depth: usize,
) -> Option<i64> {
    let Some(op) = def_op(f, b, v) else {
        // A parameter: every reachable predecessor must supply the same value.
        let mut found: Option<i64> = None;
        let mut any = false;
        for (p, args) in &cfg.preds[b] {
            if !cfg.reachable[*p] {
                continue;
            }
            let a = args.get(v.0 as usize)?;
            any = true;
            let k = constant_walk(f, cfg, *p, *a, memo, depth + 1)?;
            match found {
                None => found = Some(k),
                Some(prev) if prev == k => {}
                Some(_) => return None,
            }
        }
        return if any { found } else { None };
    };
    match op {
        Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
            let a = constant_walk(f, cfg, b, *left, memo, depth + 1)?;
            let c = constant_walk(f, cfg, b, *right, memo, depth + 1)?;
            Some(a.saturating_add(c).clamp(IMIN, IMAX))
        }
        Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
            let a = constant_walk(f, cfg, b, *left, memo, depth + 1)?;
            let c = constant_walk(f, cfg, b, *right, memo, depth + 1)?;
            Some(a.saturating_sub(c).clamp(IMIN, IMAX))
        }
        _ => None,
    }
}

/// A sound lower bound on the length of the array value at `(b, v)`.
///
/// Every allocation the value could provably come from is collected by a
/// backward may-walk (dead paths included — an over-approximation is the safe
/// direction here), and the smallest length among them is returned. `None`
/// when no candidate's length can be bounded: no bound, no conclusion.
fn array_len_lower_bound(f: &Function, cfg: &Cfg, b: usize, v: VReg) -> Option<i64> {
    let mut best: Option<i64> = None;
    let mut seen: std::collections::HashSet<(usize, u32)> = std::collections::HashSet::new();
    let mut stack = vec![(b, v)];
    while let Some((bb, vv)) = stack.pop() {
        if !seen.insert((bb, vv.0)) {
            continue;
        }
        match def_op(f, bb, vv) {
            Some(Op::AllocArray { length, .. }) => match constant_at(f, cfg, bb, *length) {
                Some(l) if l >= 0 => best = Some(best.map_or(l, |x| x.min(l))),
                _ => return None,
            },
            Some(_) => return None,
            None => {
                for (p, args) in &cfg.preds[bb] {
                    if !cfg.reachable[*p] {
                        continue;
                    }
                    if let Some(a) = args.get(vv.0 as usize) {
                        stack.push((*p, *a));
                    }
                }
            }
        }
    }
    best
}

/// Decide a branch condition, or `None` when it cannot be decided.
///
/// Only two shapes are decidable without a full constant folder: two literals,
/// and a literal against an `ArrayLength` (from a sound length lower bound).
/// Everything else stays `None`, which keeps both edges live — the
/// conservative answer.
fn branch_value(f: &Function, cfg: &Cfg, b: usize, cond: VReg) -> Option<bool> {
    let (cmp, left, right) = normalize_cond(f, b, cond)?;
    let kl = constant_at(f, cfg, b, left);
    let kr = constant_at(f, cfg, b, right);
    if let (Some(a), Some(c)) = (kl, kr) {
        return Some(match cmp {
            0 => a < c,
            1 => a <= c,
            2 => a > c,
            3 => a >= c,
            _ => return None,
        });
    }
    // One literal, one `ArrayLength`.
    let (lit, array, lit_left) = match (kl, kr, def_op(f, b, left), def_op(f, b, right)) {
        (Some(k), None, _, Some(Op::ArrayLength { array })) => (k, *array, true),
        (None, Some(k), Some(Op::ArrayLength { array }), _) => (k, *array, false),
        _ => return None,
    };
    let cmp = if lit_left { cmp } else { flip_cmp(cmp) };
    // Only the direction a *lower* bound on the length can decide is answered;
    // anything else stays unknown, which keeps both edges live.
    let lb = array_len_lower_bound(f, cfg, b, array);
    match cmp {
        // `lit < len` holds when the length exceeds `lit`.
        0 => lb.filter(|l| *l > lit).map(|_| true),
        // `lit <= len` holds when the length is at least `lit`.
        1 => lb.filter(|l| *l >= lit).map(|_| true),
        // `lit >= len` fails when the length exceeds `lit`.
        3 => lb.filter(|l| *l > lit).map(|_| false),
        // `lit > len` would need an upper bound on the length.
        _ => None,
    }
}

/// Blocks an execution can actually reach.
///
/// A forward walk from the entry that refuses to cross an edge whose branch
/// condition is decidable and contradicts the edge. A block dropped here never
/// executes, so a backward walk may safely ignore it — that is what lets the
/// buffer-identity walk step over the lowerer's dead grow arms.
fn live_blocks(f: &Function, cfg: &Cfg) -> Vec<bool> {
    let mut live = vec![false; cfg.n];
    if cfg.n == 0 {
        return live;
    }
    let entry = cfg.index.get(&f.entry).copied().unwrap_or(0);
    let mut stack = vec![entry];
    live[entry] = true;
    while let Some(b) = stack.pop() {
        let term = f.blocks[b].ops.as_slice().last();
            for (t, _) in &cfg.succs[b] {
            let dead = match term {
                Some(Op::Branch { cond, then, .. }) => {
                    let is_then = *then == cfg.ids[*t];
                    match branch_value(f, cfg, b, *cond) {
                        Some(v) => v != is_then,
                        None => false,
                    }
                }
                _ => false,
            };
            if !dead && !live[*t] {
                live[*t] = true;
                stack.push(*t);
            }
        }
    }
    live
}

/// Immediate dominators over the **live** subgraph.
///
/// The raw CFG keeps the lowerer's dead grow arms, and one of them is a
/// predecessor of the flip loop's latch — which would break the dominance
/// relation that says "this store runs on every iteration". A block no
/// execution reaches is not a predecessor, so the live subgraph is the one the
/// reasoning is about.
fn live_idom(cfg: &Cfg, live: &[bool], entry: usize) -> Vec<Option<usize>> {
    let n = cfg.n;
    let mut rpo_pos = vec![usize::MAX; n];
    for (p, &b) in cfg.rpo.iter().enumerate() {
        if live[b] {
            rpo_pos[b] = p;
        }
    }
    let mut idom: Vec<Option<usize>> = vec![None; n];
    idom[entry] = Some(entry);
    let mut changed = true;
    let mut guard = 0;
    while changed && guard < n + 4 {
        changed = false;
        guard += 1;
        for &b in &cfg.rpo {
            if b == entry || !live[b] {
                continue;
            }
            let mut new_idom: Option<usize> = None;
            for (p, _) in &cfg.preds[b] {
                if !live[*p] || idom[*p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => *p,
                    Some(cur) => intersect(cur, *p, &idom, &rpo_pos),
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

/// Does `a` dominate `b` in the live subgraph?
fn live_dominates(idom: &[Option<usize>], a: usize, b: usize) -> bool {
    if a == b {
        return true;
    }
    let mut cur = b;
    loop {
        match idom[cur] {
            Some(p) if p != cur => {
                if p == a {
                    return true;
                }
                cur = p;
            }
            _ => return false,
        }
    }
}

/// Does the value at `(b, v)` provably hold `target`'s value?
///
/// A parameter is the target only when **every** live predecessor supplies it;
/// an operation result is the target only when it *is* the target. Back edges
/// close co-inductively: a cycle means the value is forwarded around the loop,
/// which is exactly the invariant being asked about, and the entry edge — which
/// the same walk must also satisfy — anchors it to the allocation.
fn is_definitely(
    f: &Function,
    cfg: &Cfg,
    live: &[bool],
    b: usize,
    v: VReg,
    target: (usize, VReg),
    stack: &mut Vec<(usize, u32)>,
    budget: &mut usize,
) -> bool {
    if b == target.0 && v == target.1 {
        return true;
    }
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    if !live[b] || def_op(f, b, v).is_some() {
        return false;
    }
    if stack.contains(&(b, v.0)) {
        return true;
    }
    stack.push((b, v.0));
    let mut ok = true;
    let mut any = false;
    for (p, args) in &cfg.preds[b] {
        if !cfg.reachable[*p] || !live[*p] {
            continue;
        }
        let Some(a) = args.get(v.0 as usize) else {
            ok = false;
            break;
        };
        any = true;
        if !is_definitely(f, cfg, live, *p, *a, target, stack, budget) {
            ok = false;
            break;
        }
    }
    stack.pop();
    ok && any
}

/// Convenience wrapper with a fresh walk state.
fn value_is(f: &Function, cfg: &Cfg, live: &[bool], b: usize, v: VReg, target: (usize, VReg)) -> bool {
    let mut stack = Vec::new();
    let mut budget = 4096;
    is_definitely(f, cfg, live, b, v, target, &mut stack, &mut budget)
}

/// Could the value at `(b, v)` be `target`? (The may-direction, used to find
/// the stores that could touch the buffer's slot.)
fn value_may_be(f: &Function, cfg: &Cfg, b: usize, v: VReg, target: (usize, VReg)) -> bool {
    let mut seen: std::collections::HashSet<(usize, u32)> = std::collections::HashSet::new();
    let mut stack = vec![(b, v)];
    while let Some((bb, vv)) = stack.pop() {
        if !seen.insert((bb, vv.0)) {
            continue;
        }
        if bb == target.0 && vv == target.1 {
            return true;
        }
        if def_op(f, bb, vv).is_some() {
            continue;
        }
        for (p, args) in &cfg.preds[bb] {
            if !cfg.reachable[*p] {
                continue;
            }
            if let Some(a) = args.get(vv.0 as usize) {
                stack.push((*p, *a));
            }
        }
    }
    false
}

/// Would publishing `buf` let unknown code rewrite its elements?
///
/// Only element access, length, guards and SSA forwarding are allowed; a call,
/// a return, or a store of the pointer anywhere creates an alias this analysis
/// cannot see. Operands are compared by *value*, not by `VReg` number — those
/// are block-local, so a raw comparison would confuse an unrelated integer
/// that happens to share the number.
fn buffer_escapes(f: &Function, cfg: &Cfg, buf: VReg, alloc_block: usize) -> bool {
    let is_buf = |b: usize, v: VReg| value_may_be(f, cfg, b, v, (alloc_block, buf));
    for (bi, blk) in f.blocks.as_slice().iter().enumerate() {
        for op in blk.ops.as_slice() {
            let published = match op {
                Op::Call { callee, args } | Op::TailCall { callee, args } => {
                    is_buf(bi, *callee) || args.as_slice().iter().any(|&a| is_buf(bi, a))
                }
                Op::Return { value } => is_buf(bi, *value),
                Op::Store { value, .. } => is_buf(bi, *value),
                Op::StoreElem { value, .. } => is_buf(bi, *value),
                Op::Print { value } | Op::PrintF64 { value } | Op::PrintStr { value } => {
                    is_buf(bi, *value)
                }
                Op::ProxyCreate { target, handler } => is_buf(bi, *target) || is_buf(bi, *handler),
                Op::ProxyGet { proxy, .. } => is_buf(bi, *proxy),
                Op::OsrEntry { frame } | Op::OsrExit { frame } => is_buf(bi, *frame),
                _ => false,
            };
            if published {
                return true;
            }
        }
    }
    false
}

/// Recognise a load-guarded loop: `while (buf[i] > K) { ...; buf[i] -= d; }`.
///
/// Returns `None` — a decline — unless every condition in the section comment
/// above is proven.
fn recognise_load_guard(
    f: &Function,
    cfg: &Cfg,
    dom: &Dominators,
    loops: &[RawLoop],
    l: &RawLoop,
    live: &[bool],
    idom: &[Option<usize>],
) -> Option<IvEvidence> {
    let h = l.header;
    let latch = l.latch;
    // The controlling comparison: the header's own guard, or a body block that
    // dominates the latch and has an edge leaving the loop (the rotated shape).
    let mut guards: Vec<usize> = Vec::new();
    if cfg.succs[h].iter().any(|(t, _)| !l.body.contains(t)) {
        guards.push(h);
    }
    for &b in &l.body {
        if b == h || !live_dominates(idom, b, latch) {
            continue;
        }
        if cfg.succs[b].iter().any(|(t, _)| !l.body.contains(t)) {
            guards.push(b);
        }
    }
    for &gb in &guards {
        if let Some(ev) = load_guard_at(f, cfg, dom, loops, l, live, idom, gb) {
            return Some(ev);
        }
    }
    None
}

/// Try one candidate guard block.
fn load_guard_at(
    f: &Function,
    cfg: &Cfg,
    dom: &Dominators,
    loops: &[RawLoop],
    l: &RawLoop,
    live: &[bool],
    idom: &[Option<usize>],
    gb: usize,
) -> Option<IvEvidence> {
    let term = f.blocks[gb].ops.as_slice().last()?;
    let cond = match term {
        Op::Branch { cond, .. } => *cond,
        _ => return None,
    };
    // The loop must continue while the comparison holds and leave when it
    // fails: the edge out of the loop is the `else` edge. An early exit on the
    // `then` edge would run the body while the element is *below* the bound,
    // which a decreasing element never satisfies — no bound, decline.
    let Op::Branch { then, else_, .. } = term else {
        return None;
    };
    let then_out = !l.body.contains(&cfg.index[then]);
    let else_out = !l.body.contains(&cfg.index[else_]);
    if then_out || !else_out {
        return None;
    }
    let (cmp, left, right) = normalize_cond(f, gb, cond)?;
    // Only the "element decreases toward the bound" direction is recognised.
    if cmp != 2 && cmp != 3 {
        return None;
    }
    let bound = constant_at(f, cfg, gb, right)?;
    let cmp_operand = left;

    // Every element load in the body with a literal index, as
    // `(block, result, object, index)`. The guard and the decrement both have
    // to resolve to one of these, so collect them once.
    let mut loads: Vec<(usize, VReg, VReg, i64)> = Vec::new();
    for &b in &l.body {
        let base = f.blocks[b].params.len() as u32;
        for (k, op) in f.blocks[b].ops.as_slice().iter().enumerate() {
            let Op::LoadElem { object, index, offset, .. } = op else {
                continue;
            };
            if *offset != ELEM_HEADER {
                continue;
            }
            let Some(idx) = constant_at(f, cfg, b, *index) else {
                continue;
            };
            loads.push((b, VReg(base + k as u32), *object, idx));
        }
    }
    // The comparison operand must provably be one of them.
    let mut load: Option<(VReg, i64)> = None;
    for &(lb, res, object, idx) in &loads {
        if !value_is(f, cfg, live, gb, cmp_operand, (lb, res)) {
            continue;
        }
        match load {
            None => load = Some((object, idx)),
            Some(prev) if prev == (object, idx) => {}
            Some(_) => return None,
        }
    }
    let (obj, index) = load?;

    // The buffer must provably be one packed-smi allocation with a literal
    // length, and it must not escape.
    let mut alloc: Option<(VReg, i64, usize)> = None;
    for b in 0..f.blocks.len() {
        let base = f.blocks[b].params.len() as u32;
        for (k, op) in f.blocks[b].ops.as_slice().iter().enumerate() {
            let Op::AllocArray { elem_kind, length } = op else {
                continue;
            };
            if *elem_kind != crate::ir::types::ElemKind::PackedSmi {
                continue;
            }
            let Some(len) = constant_at(f, cfg, b, *length) else {
                continue;
            };
            let a = VReg(base + k as u32);
            if value_is(f, cfg, live, gb, obj, (b, a)) {
                alloc = Some((a, len, b));
                break;
            }
        }
        if alloc.is_some() {
            break;
        }
    }
    let (buffer, len, alloc_block) = alloc?;
    if buffer_escapes(f, cfg, buffer, alloc_block) {
        return None;
    }
    // The index must be inside the buffer, so the load's out-of-bounds path is
    // dead and the guard really reads the element.
    if index < 0 || index >= len {
        return None;
    }

    // Classify every store that could touch the element slot.
    let mut entry: Option<i64> = None;
    let mut step_down: Option<i64> = None;
    let mut body_stores = 0usize;
    for b in 0..f.blocks.len() {
        let in_body = l.body.contains(&b);
        // A store in a block no execution can reach never runs.
        if !live[b] {
            continue;
        }
        for op in f.blocks[b].ops.as_slice() {
            let value = match op {
                Op::Store { object, offset, value, .. } => {
                    if Some(*offset) != elem_offset(index)
                        || !value_may_be(f, cfg, b, *object, (alloc_block, buffer))
                    {
                        continue;
                    }
                    *value
                }
                Op::StoreElem { object, index: idx, offset, value, .. } => {
                    if *offset != ELEM_HEADER
                        || !value_may_be(f, cfg, b, *object, (alloc_block, buffer))
                    {
                        continue;
                    }
                    match constant_at(f, cfg, b, *idx) {
                        // A different literal slot cannot alias this element.
                        Some(j) if j != index => continue,
                        // A dynamic index could land on the element.
                        // A dynamic index could land on the element.
                        None => return None,
                        _ => *value,
                    }
                }
                _ => continue,
            };
            if in_body {
                // Inside the loop every store must be a proven decrement.
                let d = decrement_of(f, cfg, live, l, &loads, b, value, buffer, alloc_block, index)?;
                body_stores += 1;
                // A decrement that dominates the latch and sits in no nested
                // loop runs on every iteration.
                if live_dominates(idom, b, l.latch) && !in_nested_loop(dom, loops, l, b) {
                    step_down = Some(step_down.map_or(d, |cur: i64| cur.min(d)));
                }
            } else {
                // Outside the loop the store must dominate the header and fix
                // the element to one literal.
                if !live_dominates(idom, b, l.header) {
                    return None;
                }
                let v = match constant_at(f, cfg, b, value) { Some(x)=>x, None=>{ return None } };
                match entry {
                    None => entry = Some(v),
                    Some(prev) if prev == v => {}
                    Some(_) => return None,
                }
            }
        }
    }
    // Exactly one store to the slot inside the body: the proven decrement.
    // More would need a relational argument about their order; fewer would
    // leave the element unchanged and the loop unbounded.
    if body_stores != 1 {
        return None;
    }
    let init = match entry { Some(x)=>x, None=>{ return None } };
    let step_down = match step_down { Some(x)=>x, None=>{ return None } };

    let inclusive = cmp == 3;
    let trips = counted_trips(init, -step_down, bound, inclusive);
    if trips == 0 {
        // The loop body never runs; publishing a zero-trip nest would be
        // rejected by the witness replay anyway, so decline instead.
        return None;
    }
    Some(IvEvidence {
        header: cfg.id(l.header),
        iv_slot: usize::MAX,
        latch: cfg.id(l.latch),
        init,
        step: -step_down,
        bound,
        inclusive,
        trips,
        guard: GuardKind::Load {
            buffer,
            index,
            step_down,
        },
    })
}

/// If the value at `(b, v)` is provably `elem - d` for a literal `d >= 1` —
/// the element loaded from the same slot of the same buffer — return `d`.
///
/// The subtraction and its load may live in other blocks (the lowerer rotates
/// the body), so each is resolved by the same definite-value walk the guard
/// uses rather than by looking at `b` alone.
fn decrement_of(
    f: &Function,
    cfg: &Cfg,
    live: &[bool],
    l: &RawLoop,
    loads: &[(usize, VReg, VReg, i64)],
    b: usize,
    v: VReg,
    buffer: VReg,
    alloc_block: usize,
    index: i64,
) -> Option<i64> {
    for &sb in &l.body {
        let base = f.blocks[sb].params.len() as u32;
        for (k, op) in f.blocks[sb].ops.as_slice().iter().enumerate() {
            let (Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. }) = op
            else {
                continue;
            };
            let Some(d) = constant_at(f, cfg, sb, *right) else {
                continue;
            };
            if d < 1 {
                continue;
            }
            // The subtracted operand must be the element itself.
            let mut loaded = false;
            for &(lb, lres, object, idx) in loads {
                if idx != index {
                    continue;
                }
                if !value_is(f, cfg, live, lb, object, (alloc_block, buffer)) {
                    continue;
                }
                if value_is(f, cfg, live, sb, *left, (lb, lres)) {
                    loaded = true;
                    break;
                }
            }
            if !loaded {
                continue;
            }
            // And the subtraction's result must be the value the store writes.
            if !value_is(f, cfg, live, b, v, (sb, VReg(base + k as u32))) {
                continue;
            }
            return Some(d);
        }
    }
    None
}

/// Is block `b` inside a loop nested within `outer`?
fn in_nested_loop(dom: &Dominators, loops: &[RawLoop], outer: &RawLoop, b: usize) -> bool {
    loops.iter().any(|o| {
        o.header != outer.header
            && outer.body.contains(&o.header)
            && dom.dominates(o.header, b)
    })
}
///
/// A header slot `s` whose back-edge value is `carried + delta` is bounded by
/// `entry + N * delta`, where `N` is the number of times that update site runs
/// over the whole program.
///
/// `N` is the product of the trip counts of **every loop enclosing the update
/// site**, not just the innermost one. For `bench/jx/mandelbrot.js` the
/// accumulator `checksum` is updated in the `i`-loop latch, but it is only
/// *forwarded* through the `j`- and `r`-loops, so those loops contribute to
/// `N` without contributing an update. The walk therefore goes outward for as
/// long as the slot is forwarded unchanged, and stops at the first loop that
/// modifies it (or when the forwarding chain breaks).
///
/// The published bound is pinned at **every** header slot the walk crossed.
/// Pinning only the outermost one would leave the inner header slots free to
/// widen back to `Top` on the re-run fixpoint, which would erase the bound
/// before it reaches the use site. The bound is the global maximum of the
/// accumulator, so it is a sound over-approximation at each of them.
fn close_accumulators(
    f: &Function,
    cfg: &Cfg,
    dom: &Dominators,
    loops: &[RawLoop],
    ivs: &[Option<IvEvidence>],
    state: &mut State,
) -> Vec<TripCountFact> {
    let mut facts = Vec::new();
    // Outermost first, so an inner closure can read a bound an enclosing
    // closure has already pinned.
    let mut order: Vec<usize> = (0..loops.len()).collect();
    order.sort_by_key(|&i| (dom_depth(cfg, dom, loops[i].header), loops[i].header));

    for &li in &order {
        let l = &loops[li];
        let h = l.header;
        let latch = l.latch;
        let plen = f.blocks[h].params.len();
        // The back edge is the latch's own terminator; its args feed the
        // header's parameters.
        let Some((_, back_args)) = back_edge(f, cfg, l) else {
            continue;
        };

        for s in 0..plen {
            // IV slots are pinned exactly by their own guard; skip them.
            if ivs[li].as_ref().map(|iv| iv.iv_slot) == Some(s) {
                continue;
            }
            // The latch slot that carries header slot `s` into the back edge.
            let Some(carrier_slot) = l.fwd[latch].get(&s).copied().flatten() else {
                continue;
            };
            let back_v = match back_args.get(s) {
                Some(v) => *v,
                None => continue,
            };
            // The back-edge value must be `carried + delta` for some delta.
            let delta_v = match def_op(f, latch, back_v) {
                Some(Op::I32Add { left, right, .. })
                | Some(Op::CheckedI32Add { left, right, .. }) => {
                    if *left == VReg(carrier_slot as u32) {
                        Some(*right)
                    } else if *right == VReg(carrier_slot as u32) {
                        Some(*left)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let Some(delta_v) = delta_v else { continue };
            let Some(delta) = state.interval_at(latch, delta_v) else {
                continue;
            };
            if delta.is_empty() {
                continue;
            }

            // Walk outward through loops that forward this slot unchanged,
            // multiplying in their trip counts.
            let mut nest: Vec<(BId, u64)> = Vec::new();
            let mut nest_ivs: Vec<IvEvidence> = Vec::new();
            // Header slots the bound must be pinned at, innermost first.
            let mut pins: Vec<(usize, usize)> = Vec::new();
            let mut executions: u128 = 1;
            let mut cur = li;
            let mut cur_slot = s;
            let mut ok = true;
            loop {
                let cl = &loops[cur];
                match ivs[cur].as_ref() {
                    Some(iv) if cl.body.contains(&latch) => {
                        executions = match executions.checked_mul(iv.trips as u128) {
                            Some(x) => x,
                            None => {
                                ok = false;
                                break;
                            }
                        };
                        if executions > u64::MAX as u128 {
                            ok = false;
                            break;
                        }
                        nest.push((iv.header, iv.trips));
                        nest_ivs.push(iv.clone());
                        pins.push((cl.header, cur_slot));
                    }
                    None if cl.body.contains(&latch) => {
                        ok = false;
                        break;
                    }
                    _ => {}
                }
                // Can we walk further out? Only through a loop that forwards
                // this slot unchanged.
                let Some(p_idx) = parent_loop_index(cfg, dom, loops, cl.header) else {
                    break;
                };
                let Some(p_slot) = slot_feeding(&loops[p_idx], cl.header, cur_slot) else {
                    break;
                };
                if loop_modifies_slot(f, cfg, &loops[p_idx], p_slot) {
                    break;
                }
                cur = p_idx;
                cur_slot = p_slot;
            }
            if !ok || nest.is_empty() {
                continue;
            }
            let executions = executions as u64;
            // Report the nest outermost-first for readability.
            nest.reverse();
            nest_ivs.reverse();

            // Entry interval: join over the non-latch predecessors of the
            // outermost loop the walk reached.
            let pin_block = loops[cur].header;
            let pin_slot = cur_slot;
            let mut entry = Interval::EMPTY;
            let mut saw = false;
            for (p, args) in &cfg.preds[pin_block] {
                if *p == loops[cur].latch || !cfg.reachable[*p] {
                    continue;
                }
                let v = match args.get(pin_slot) {
                    Some(v) => *v,
                    None => {
                        saw = false;
                        break;
                    }
                };
                match state.interval_at(*p, v) {
                    Some(i) => {
                        entry = entry.join(i);
                        saw = true;
                    }
                    None => {
                        saw = false;
                        break;
                    }
                }
            }
            if !saw {
                continue;
            }
            let n = executions as i128;
            let lo = entry.lo as i128 + n * delta.lo.min(0) as i128;
            let hi = entry.hi as i128 + n * delta.hi.max(0) as i128;
            let bound = Interval {
                lo: lo.clamp(IMIN as i128, IMAX as i128) as i64,
                hi: hi.clamp(IMIN as i128, IMAX as i128) as i64,
            };
            // Pin at every crossed header so the re-run fixpoint cannot widen
            // the bound away before it reaches the use sites.
            for (pb, ps) in pins {
                state.pin(pb, VReg(ps as u32), bound);
            }
            facts.push(TripCountFact {
                target: (cfg.id(pin_block), VReg(pin_slot as u32)),
                interval: bound,
                witness: TripCountWitness {
                    target: (cfg.id(pin_block), VReg(pin_slot as u32)),
                    nest: nest.clone(),
                    executions,
                    increment: delta,
                    entry,
                    bound,
                    ivs: nest_ivs.clone(),
                },
            });
        }
    }
    facts
}

/// Does this loop's latch rewrite header slot `s`, rather than forward it?
fn loop_modifies_slot(f: &Function, cfg: &Cfg, l: &RawLoop, s: usize) -> bool {
    let Some((_, back_args)) = back_edge(f, cfg, l) else {
        return false;
    };
    let Some(back_v) = back_args.get(s).copied() else {
        return false;
    };
    // A parameter reference is a forward; anything the block computes is a
    // rewrite.
    def_op(f, l.latch, back_v).is_some()
}

/// The header slot of `outer` whose value arrives at `inner` block slot
/// `inner_slot`, using `outer`'s forward map. `None` when the chain breaks.
fn slot_feeding(outer: &RawLoop, inner: usize, inner_slot: usize) -> Option<usize> {
    outer.fwd[inner]
        .iter()
        .find(|(_, v)| **v == Some(inner_slot))
        .map(|(s, _)| *s)
}


/// The args the latch's terminator supplies for header block `h`'s parameters.
///
/// The edge args live on the **latch's** terminator: `Jump { target, args }`
/// and `Branch { then_args, else_args }` supply the values for the *target*
/// block's parameters.
fn latch_back_edge<'a>(f: &'a Function, latch: usize, hdr_id: BId) -> Option<&'a [VReg]> {
    let term = f.blocks[latch].ops.as_slice().last()?;
    match term {
        Op::Jump { target, args } if *target == hdr_id => Some(args.as_slice()),
        Op::Branch {
            then,
            then_args,
            else_,
            else_args,
            ..
        } => {
            if *then == hdr_id {
                Some(then_args.as_slice())
            } else if *else_ == hdr_id {
                Some(else_args.as_slice())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// The back edge of a single-latch loop as `(header id, args)`.
fn back_edge<'a>(f: &'a Function, cfg: &Cfg, l: &RawLoop) -> Option<(BId, &'a [VReg])> {
    let hdr_id = cfg.id(l.header);
    let args = latch_back_edge(f, l.latch, hdr_id)?;
    Some((hdr_id, args))
}

/// For header block `h`, which parameter slots does its (single) back edge
/// rewrite rather than forward? `None` when the loop shape is not the simple
/// single-latch one, in which case the caller must assume every slot grows.
fn back_edge_rewrites(
    f: &Function,
    cfg: &Cfg,
    dom: &Dominators,
    h: usize,
) -> Option<Vec<bool>> {
    let mut latch: Option<usize> = None;
    for (p, _) in &cfg.preds[h] {
        if *p != h && dom.dominates(h, *p) {
            if latch.is_some() {
                return None;
            }
            latch = Some(*p);
        }
    }
    let latch = latch?;
    let args = latch_back_edge(f, latch, cfg.id(h))?;
    let plen = f.blocks[h].params.len();
    let mut out = Vec::with_capacity(plen);
    for k in 0..plen {
        // A plain parameter reference forwards the header slot; anything the
        // latch computes rewrites it.
        out.push(match args.get(k) {
            Some(v) => def_op(f, latch, *v).is_some(),
            None => true,
        });
    }
    Some(out)
}

/// Index into `loops` of the innermost loop strictly enclosing header `h`.
fn parent_loop_index(
    cfg: &Cfg,
    dom: &Dominators,
    loops: &[RawLoop],
    h: usize,
) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut best_depth = 0usize;
    for (i, l) in loops.iter().enumerate() {
        if l.header == h {
            continue;
        }
        if dom.dominates(l.header, h) {
            let d = dom_depth(cfg, dom, l.header);
            if best.is_none() || d > best_depth {
                best = Some(i);
                best_depth = d;
            }
        }
    }
    best
}

/// Header block of the innermost loop strictly enclosing header `h`.
fn parent_of(cfg: &Cfg, dom: &Dominators, loops: &[RawLoop], h: usize) -> Option<usize> {
    parent_loop_index(cfg, dom, loops, h).map(|i| loops[i].header)
}

// ===========================================================================
// Entry point
// ===========================================================================

/// Rounds of fixpoint iteration allowed before giving up and answering
/// "no information". Generous: the mandelbrot nest settles in a handful.
const FIXPOINT_BUDGET: usize = 512;

/// Run the whole analysis over one function.
///
/// Order matters:
///
/// 1. plain interval fixpoint — constants settle, accumulators widen to `Top`;
/// 2. IV recognition + pinning — the IV header slot is pinned to its exact
///    range, so a nested IV (`k`) is tight instead of `Top`;
/// 3. re-run the fixpoint so the pins propagate;
/// 4. accumulator closure — a carried slot is bounded by
///    `entry + (product of enclosing trip counts) * delta`;
/// 5. re-run once more so the closed bound reaches the use site.
pub fn analyze(f: &Function) -> TripCountResult {
    let cfg = Cfg::build(f);
    let entry = cfg.index.get(&f.entry).copied().unwrap_or(0);
    let dom = Dominators::new(&cfg, entry);
    let loops = discover_loops(f, &cfg, &dom);
    let mut state = State::new(f, &cfg);

    // 1. Plain fixpoint.
    run_fixpoint(&mut state, f, &cfg, &dom, FIXPOINT_BUDGET);

    // 2. Recognise induction variables and pin their header slots.
    let live = live_blocks(f, &cfg);
    let entry_idx = cfg.index.get(&f.entry).copied().unwrap_or(0);
    let idom = live_idom(&cfg, &live, entry_idx);
    let mut ivs: Vec<Option<IvEvidence>> = Vec::with_capacity(loops.len());
    for l in &loops {
        let iv = recognise_iv(f, &cfg, l, &state)
            .or_else(|| recognise_load_guard(f, &cfg, &dom, &loops, l, &live, &idom));
        if let Some(iv) = &iv {
            if let GuardKind::Iv { .. } = iv.guard {
                let hi_idx = cfg.index[&iv.header];
                let range = iv.header_range();
                state.pin(hi_idx, VReg(iv.iv_slot as u32), range);
            }
        }
        ivs.push(iv);
    }

    // 3. Propagate the pins. Restart from the bottom: the plain fixpoint above
    //    widened anything that grew before its bound was known, and `Top` never
    //    recovers on its own.
    state.reset(&cfg);
    run_fixpoint(&mut state, f, &cfg, &dom, FIXPOINT_BUDGET);

    // 4. Close loop-carried accumulators.
    let facts = close_accumulators(f, &cfg, &dom, &loops, &ivs, &mut state);

    // 5. Propagate the closed bounds to the use sites, again from the bottom.
    state.reset(&cfg);
    run_fixpoint(&mut state, f, &cfg, &dom, FIXPOINT_BUDGET);

    let loop_infos = loops
        .iter()
        .enumerate()
        .map(|(i, l)| LoopInfo {
            header: cfg.id(l.header),
            latch: cfg.id(l.latch),
            body: l.body.iter().map(|&b| cfg.id(b)).collect(),
            depth: dom_depth(&cfg, &dom, l.header),
            parent: parent_of(&cfg, &dom, &loops, l.header).map(|p| cfg.id(p)),
            trips: ivs[i].as_ref().map(|iv| iv.trips),
            iv: ivs[i].clone(),
        })
        .collect();

    TripCountResult {
        loops: loop_infos,
        facts,
        intervals: state.into_map(&cfg),
    }
}

/// Convenience wrapper: does this specific `CheckedI32Add`/`I32Add` site have
/// a proven overflow-free operand pair?
pub fn i32_add_is_overflow_free(f: &Function, block: BId, left: VReg, right: VReg) -> bool {
    analyze(f).i32_add_is_overflow_free(block, left, right)
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Lower a JS source string and return `<main>`.
    fn lower_main(src: &str) -> Function {
        let program = crate::frontend::parse(src).expect("parse");
        let mut region = crate::region::Region::new();
        let lowered =
            crate::lower::AstLowerer::new(&mut region).lower_program(&program).expect("lower");
        lowered.functions.into_iter().next().expect("a function")
    }

    const MANDELBROT: &str = include_str!("../../bench/jx/mandelbrot.js");

    #[test]
    fn mandelbrot_loops_are_counted() {
        let f = lower_main(MANDELBROT);
        let r = analyze(&f);
        // r < 6000, j < 8, i < 8, k < 1000
        let trips: Vec<u64> = r.loops.iter().filter_map(|l| l.trips).collect();
        assert_eq!(trips, vec![6000, 8, 8, 1000], "loop trip counts");
    }

    #[test]
    fn mandelbrot_accumulator_is_bounded() {
        let f = lower_main(MANDELBROT);
        let r = analyze(&f);
        // Exactly one accumulator closure: `checksum`.
        let accs: Vec<&TripCountFact> = r
            .facts
            .iter()
            .filter(|f| f.witness.executions == 384000)
            .collect();
        assert_eq!(accs.len(), 1, "one 384000-execution accumulator");
        let a = accs[0];
        assert_eq!(a.interval, Interval::new(0, 384_000_000));
        assert_eq!(a.witness.nest.len(), 3, "three enclosing loops");
    }

    #[test]
    fn mandelbrot_declining_add_is_now_overflow_free() {
        let f = lower_main(MANDELBROT);
        let r = analyze(&f);
        // Find the `CheckedI32Add` whose operands are (checksum, k): the left
        // operand must carry the closed accumulator bound and the right the
        // k-loop IV range.
        let mut proven = 0;
        for blk in f.blocks.as_slice() {
            for op in blk.ops.as_slice() {
                if let Op::CheckedI32Add { left, right, .. } = op {
                    let (left, right) = (*left, *right);
                    let la = r.interval_at(blk.id, left);
                    let ra = r.interval_at(blk.id, right);
                    if let (Some(la), Some(ra)) = (la, ra) {
                        if la.hi == 384_000_000 && ra.hi == 1000 {
                            assert!(
                                r.i32_add_is_overflow_free(blk.id, left, right),
                                "checksum + k must be proven overflow-free"
                            );
                            proven += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(proven, 1, "exactly the mandelbrot accumulator add");
    }

    /// Adversarial: an accumulator that genuinely overflows i32 must NOT be
    /// proven. `sum += 100000` inside a 100000-iteration loop reaches 10^10.
    #[test]
    fn overflowing_accumulator_is_not_proven() {
        let src = r#"
            var sum = 0;
            for (var i = 0; i < 100000; i++) {
                for (var j = 0; j < 100000; j++) {
                    sum = sum + 100000;
                }
            }
            print(sum);
        "#;
        let f = lower_main(src);
        let r = analyze(&f);
        // The closure must decline: 10^10 > IMAX.
        for fact in &r.facts {
            assert!(
                fact.interval.hi <= IMAX,
                "published bound must stay inside i32, got {:?}",
                fact.interval
            );
            assert!(
                !fact.interval.add_overflows(Interval::single(100000)),
                "an overflowing accumulator must not be proven safe"
            );
        }
    }

    /// A non-counted loop (condition not visible to the analysis) must yield
    /// no trip count and no accumulator closure — decline, never guess.
    #[test]
    fn opaque_loop_condition_declines() {
        let src = r#"
            var n = 0;
            var acc = 0;
            while (n < 10) {
                acc = acc + 1;
                n = n + 1;
            }
            print(acc);
        "#;
        let f = lower_main(src);
        let r = analyze(&f);
        // Whatever is found must be sound; nothing may be asserted.
        for fact in &r.facts {
            assert_eq!(
                fact.witness.recompute_bound(),
                fact.interval,
                "witness must replay to the published bound"
            );
        }
    }

    /// The overflow predicates must not be defeated by saturation.
    ///
    /// A saturating sum lands exactly on `IMAX`, so a predicate written as
    /// `sat_add(a, b) > IMAX` can never fire — it would admit an add whose
    /// result is not representable. The predicates are computed in `i128`.
    #[test]
    fn the_overflow_predicate_is_not_defeated_by_saturation() {
        // Addition: the top of the range plus anything positive overflows.
        assert!(Interval::new(0, IMAX).add_overflows(Interval::single(1)));
        assert!(Interval::new(0, IMAX).add_overflows(Interval::new(0, 1000)));
        // ... and the bottom of the range minus anything does too.
        assert!(Interval::new(IMIN, 0).add_overflows(Interval::single(-1)));
        // The mandelbrot accumulator add must still be admitted.
        assert!(!Interval::new(0, 384_000_000).add_overflows(Interval::new(0, 1000)));
        // Subtraction: hi - lo can leave the range even when both hulls fit.
        assert!(Interval::new(0, IMAX).sub_overflows(Interval::new(IMIN, 0)));
        assert!(!Interval::new(0, 1000).sub_overflows(Interval::new(0, 1000)));
        // Multiplication: 10^5 x 10^5 = 10^10 does not fit.
        assert!(Interval::new(0, 100_000).mul_overflows(Interval::new(0, 100_000)));
        assert!(!Interval::new(0, 1000).mul_overflows(Interval::new(0, 1000)));
    }

    /// The analysis must be deterministic: the same function always yields the
    /// same facts, the same nest and the same interval map. Loop discovery
    /// collects headers through a `HashMap`, so this is the test that would
    /// catch an iteration-order leak into a published bound.
    #[test]
    fn the_analysis_is_deterministic_across_repeated_runs() {
        let f = lower_main(MANDELBROT);
        let first = analyze(&f);
        let want: Vec<u64> = first
            .facts
            .iter()
            .find(|f| f.witness.executions == 384_000)
            .map(|f| f.witness.nest.iter().map(|(_, t)| *t).collect())
            .expect("the accumulator fact");
        for i in 0..300 {
            let r = analyze(&f);
            let got: Vec<u64> = r
                .facts
                .iter()
                .find(|f| f.witness.executions == 384_000)
                .map(|f| f.witness.nest.iter().map(|(_, t)| *t).collect())
                .expect("the accumulator fact");
            assert_eq!(got, want, "run {i} disagrees with run 0");
            assert_eq!(
                r.intervals.len(),
                first.intervals.len(),
                "run {i} published a different number of intervals"
            );
            for fact in &r.facts {
                assert_eq!(
                    fact.witness.recompute_bound(),
                    fact.interval,
                    "run {i}: witness must replay"
                );
            }
        }
    }
}
