//! Relational range analysis — a fact producer over Braun SSA (AGENTS.md Phase 4,
//! finding F3). It publishes a witness-carrying [`RelationalBound`] fact —
//! `|product| <= abs_bound` — proven through a *relation chain* that plain
//! interval analysis cannot see, and it fails closed on anything unproven.
//!
//! Motivation (nbody's last Metal blocker, `bench/jx/nbody.js`):
//! `dx * mag` where `mag = (mass[i]*mass[j]) / d2` and
//! `d2 = ((dx*dx + dy*dy + dz*dz) / 1000) | 0 + 1`. Interval analysis bounds
//! `dx` and `mag` independently and reports `dx*mag` in `±1.75e11` (overflows
//! i32). But `mag` is anti-correlated with `dx` through `d2`, so the true
//! product is far smaller. This producer tracks that correlation.
//!
//! Two relation kinds, both replayable from the raw IR:
//!
//! 1. **Reciprocal** `x * (k/x)`: `product = I32Mul(a, b)` with
//!    `b = I32Div(Const(k), a)` and `a` provably `!= 0`. Then
//!    `|a*b| <= |k| + max(|a_lo|, |a_hi|)`. Squares `x^2 * (1/x^2)` are this
//!    shape with `a = x^2`.
//! 2. **Square-dominance** (nbody): `product = I32Mul(dx, mag)` with
//!    `mag = I32Div(num, denom)`, `num >= 0`,
//!    `denom = I32Add(I32Div(sum, Const(C)), Const(K))`, `C >= 1`, `K >= 1`,
//!    and `sum` structurally dominating `dx^2` (its add-tree contains
//!    `I32Mul(dx, dx)` and every other leaf is non-negative). Then
//!    `|dx*mag| <= ceil_sqrt(C * num_hi^2)`.
//!
//! Soundness of (2): `denom*C = trunc(sum/C)*C + K*C >= (sum-(C-1)) + K*C
//! >= dx^2 + 1 > dx^2` (using `sum >= dx^2 >= 0` and `K >= 1`), so
//! `dx^2 < C*denom`; and `mag <= num/denom <= num_hi/denom` with `denom >= 1`,
//! hence `|dx*mag| = |dx|*mag <= sqrt(C*denom) * num_hi/denom
//! = sqrt(C)*num_hi/sqrt(denom) <= sqrt(C)*num_hi`, and
//! `ceil_sqrt(C*num_hi^2) = ceil(num_hi*sqrt(C)) >= num_hi*sqrt(C) > |dx*mag|`.
//! Every product is computed in `i128` with checked ops; any overflow, a zero
//! divisor, a negative numerator, `K < 1`, or a relation that crosses a block
//! parameter (phi) it cannot re-establish on every edge yields **no fact**.

use crate::ssa::braun::{Block, Function, Op, BId, VReg};
use std::collections::{HashMap, HashSet};

/// Inclusive integer interval over the `i32` value range (all Braun integer
/// ops produce `i32`). `lo > hi` is the empty interval (bottom in the join).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RelInterval {
    pub lo: i64,
    pub hi: i64,
}

pub const IMIN: i64 = i32::MIN as i64;
pub const IMAX: i64 = i32::MAX as i64;

impl RelInterval {
    pub const TOP: RelInterval = RelInterval { lo: IMIN, hi: IMAX };
    pub const EMPTY: RelInterval = RelInterval { lo: 1, hi: 0 };

    pub fn single(v: i64) -> Self {
        RelInterval { lo: v, hi: v }
    }
    pub fn new(lo: i64, hi: i64) -> Self {
        RelInterval { lo, hi }
    }
    pub fn is_empty(self) -> bool {
        self.lo > self.hi
    }
    pub fn contains(self, v: i64) -> bool {
        self.lo <= v && v <= self.hi
    }
    /// True when no value in the interval is zero (a divisor is well-defined).
    pub fn excludes_zero(self) -> bool {
        !self.is_empty() && (self.lo > 0 || self.hi < 0)
    }
    /// True when every value is `>= 0`.
    pub fn is_nonneg(self) -> bool {
        !self.is_empty() && self.lo >= 0
    }
    pub fn join(self, o: RelInterval) -> RelInterval {
        if self.is_empty() {
            return o;
        }
        if o.is_empty() {
            return self;
        }
        RelInterval {
            lo: self.lo.min(o.lo),
            hi: self.hi.max(o.hi),
        }
    }
    /// Largest magnitude the interval can hold.
    pub fn abs_max(self) -> i64 {
        if self.is_empty() {
            return 0;
        }
        self.lo.unsigned_abs().max(self.hi.unsigned_abs()) as i64
    }

    fn clamp_i128(v: i128) -> i64 {
        v.clamp(IMIN as i128, IMAX as i128) as i64
    }
    fn arith(self, o: RelInterval, f: impl Fn(i128, i128) -> i128) -> RelInterval {
        if self.is_empty() || o.is_empty() {
            return RelInterval::EMPTY;
        }
        RelInterval {
            lo: Self::clamp_i128(f(self.lo as i128, o.lo as i128)),
            hi: Self::clamp_i128(f(self.hi as i128, o.hi as i128)),
        }
    }
    pub fn add(self, o: RelInterval) -> RelInterval {
        self.arith(o, |a, b| a + b)
    }
    pub fn sub(self, o: RelInterval) -> RelInterval {
        if self.is_empty() || o.is_empty() {
            return RelInterval::EMPTY;
        }
        RelInterval {
            lo: Self::clamp_i128(self.lo as i128 - o.hi as i128),
            hi: Self::clamp_i128(self.hi as i128 - o.lo as i128),
        }
    }
    pub fn mul(self, o: RelInterval) -> RelInterval {
        if self.is_empty() || o.is_empty() {
            return RelInterval::EMPTY;
        }
        let c = [
            self.lo as i128 * o.lo as i128,
            self.lo as i128 * o.hi as i128,
            self.hi as i128 * o.lo as i128,
            self.hi as i128 * o.hi as i128,
        ];
        RelInterval {
            lo: Self::clamp_i128(*c.iter().min().unwrap()),
            hi: Self::clamp_i128(*c.iter().max().unwrap()),
        }
    }
    /// Sound over-approximation of `self / o` (truncation toward zero) when `o`
    /// excludes zero; `TOP` when `o` may be zero (the quotient is undefined).
    pub fn div(self, o: RelInterval) -> RelInterval {
        if self.is_empty() || o.is_empty() {
            return RelInterval::EMPTY;
        }
        if !o.excludes_zero() {
            return RelInterval::TOP;
        }
        let td = |x: i64, y: i64| Self::clamp_i128(x as i128 / y as i128);
        let c = [td(self.lo, o.lo), td(self.lo, o.hi), td(self.hi, o.lo), td(self.hi, o.hi)];
        RelInterval {
            lo: *c.iter().min().unwrap(),
            hi: *c.iter().max().unwrap(),
        }
    }
    /// `x >>> s` (logical). Only exact for a non-negative interval; a value
    /// that may be negative is ToUint32'd first and widens to `TOP`.
    pub fn shr_u(self, s: u64) -> RelInterval {
        if s == 0 || self.is_empty() {
            return self;
        }
        if self.lo >= 0 {
            return RelInterval::new(self.lo >> s, self.hi >> s);
        }
        RelInterval::TOP
    }
    /// `x >> s` (arithmetic, monotone).
    pub fn sar(self, s: u64) -> RelInterval {
        if self.is_empty() {
            return self;
        }
        RelInterval::new(self.lo >> s, self.hi >> s)
    }
    /// `x << s`, clamped to the `i32` range.
    pub fn shl(self, s: u64) -> RelInterval {
        if self.is_empty() {
            return self;
        }
        RelInterval {
            lo: Self::clamp_i128((self.lo as i128) << s),
            hi: Self::clamp_i128((self.hi as i128) << s),
        }
    }
    /// `self * self` — a square is always `>= 0`, which the naive corner
    /// product of a zero-straddling interval would lose (`[-a,a]*[-a,a]`
    /// yields `[-a^2, a^2]`). This is what lets `x^2` count as a non-negative
    /// summand in the dominance relation.
    pub fn square(self) -> RelInterval {
        if self.is_empty() {
            return RelInterval::EMPTY;
        }
        let lo2 = Self::clamp_i128(self.lo as i128 * self.lo as i128);
        let hi2 = Self::clamp_i128(self.hi as i128 * self.hi as i128);
        let lo = if self.lo <= 0 && self.hi >= 0 { 0 } else { lo2.min(hi2) };
        RelInterval::new(lo, lo2.max(hi2))
    }
}

/// `floor(sqrt(n))` for `n >= 0` (Newton's method, deterministic).
pub fn isqrt_i128(n: i128) -> i128 {
    if n <= 0 {
        return 0;
    }
    let mut x = n;
    let mut y = (x + 1) / 2;
    while y < x {
        x = y;
        y = (x + n / x) / 2;
    }
    x
}

/// Smallest integer `>= sqrt(n)` for `n >= 1`; `None` for `n < 1`.
pub fn ceil_sqrt_i128(n: i128) -> Option<i128> {
    if n < 1 {
        return None;
    }
    let r = isqrt_i128(n);
    Some(if r * r == n { r } else { r + 1 })
}

// ===========================================================================
// The published fact and its replayable witness
// ===========================================================================

/// The relation a [`RelationalBound`] rests on. Every field is a replayable
/// input; the independent verifier re-derives the bound from these against the
/// raw IR and never trusts the recorded `abs_bound`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RelationKind {
    /// `product = divisor * quotient`, `quotient = I32Div(Const(numer), divisor)`,
    /// `divisor` provably non-zero. `|product| <= |numer| + divisor.abs_max()`.
    Reciprocal {
        numer: i64,
        divisor: VReg,
        quotient: VReg,
        divisor_lo: i64,
        divisor_hi: i64,
    },
    /// nbody shape: `product = square_src * mag`,
    /// `mag = I32Div(numer, denom)`, `numer >= 0`,
    /// `denom = I32Add(I32Div(sum, Const(scale)), Const(offset))`, `scale >= 1`,
    /// `offset >= 1`, `sum` structurally dominates `square_src^2`.
    /// `|product| <= ceil_sqrt(scale * numer_hi^2)`.
    SquareDominance {
        numer: VReg,
        numer_lo: i64,
        numer_hi: i64,
        denom: VReg,
        sum: VReg,
        scale: i64,
        offset: i64,
        square_src: VReg,
        mag: VReg,
    },
}

/// A replayable record of how one relational bound was derived.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationWitness {
    pub block: BId,
    /// The `I32Mul` whose result is bounded.
    pub product: VReg,
    /// The `I32Mul` operands, in emitted order.
    pub left: VReg,
    pub right: VReg,
    /// The published bound: `|product| <= abs_bound`.
    pub abs_bound: i128,
    pub kind: RelationKind,
}

impl RelationWitness {
    /// Re-derive the bound from the recorded relation inputs, in checked
    /// `i128`. `None` on any overflow or on a violated precondition
    /// (`scale < 1`); the verifier treats `None` as a rejection.
    pub fn recompute_bound(&self) -> Option<i128> {
        match &self.kind {
            RelationKind::Reciprocal { numer, divisor_lo, divisor_hi, .. } => {
                let amax = RelInterval::new(*divisor_lo, *divisor_hi).abs_max() as i128;
                (*numer as i128).checked_abs()?.checked_add(amax)
            }
            RelationKind::SquareDominance { numer_hi, scale, .. } => {
                let c = *scale as i128;
                let nhi = *numer_hi as i128;
                if c < 1 || nhi < 0 {
                    return None;
                }
                // `scale * numer_hi^2` deliberately overflows i64 for large
                // inputs; the i128 product is what makes the bound computable.
                let sq = c.checked_mul(nhi)?.checked_mul(nhi)?;
                ceil_sqrt_i128(sq)
            }
        }
    }
}

/// A published, witness-backed relational range fact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationalBound {
    pub block: BId,
    pub product: VReg,
    pub abs_bound: i128,
    pub witness: RelationWitness,
}

// ===========================================================================
// IR navigation helpers (pure, shared with the independent verifier)
// ===========================================================================

/// The block with this id, or `None` if the id is out of range.
pub fn block_of(f: &Function, id: BId) -> Option<&Block> {
    let b = f.blocks.as_slice().get(id.0 as usize)?;
    if b.id == id {
        Some(b)
    } else {
        None
    }
}

/// The op that defines `vreg` in `block`, or `None` when `vreg` is a block
/// parameter (a merge) rather than an op result. A relation is never carried
/// through a parameter by the producer — that is the fail-closed phi rule.
pub fn defining_op(f: &Function, block: BId, vreg: VReg) -> Option<&Op> {
    let b = block_of(f, block)?;
    let plen = b.params.len();
    if (vreg.0 as usize) < plen {
        return None;
    }
    b.ops.as_slice().get(vreg.0 as usize - plen)
}

/// The argument a predecessor edge supplies for parameter `param_idx` of
/// `target`, resolved from the predecessor's terminator.
fn predecessor_arg(f: &Function, pred: BId, target: BId, param_idx: usize) -> Option<VReg> {
    let pb = block_of(f, pred)?;
    let term = pb.ops.as_slice().last()?;
    let args = match term {
        Op::Branch { then, then_args, else_, else_args, .. } => {
            if *then == target {
                then_args
            } else if *else_ == target {
                else_args
            } else {
                return None;
            }
        }
        Op::Jump { target: t, args } => {
            if *t == target {
                args
            } else {
                return None;
            }
        }
        _ => return None,
    };
    args.get(param_idx).copied()
}

// ===========================================================================
// The producer
// ===========================================================================

/// Walks a Braun `Function`, evaluates integer intervals by tracing def-chains
/// (through block-parameter merges, with cycle detection), detects the two
/// relation shapes, and publishes a [`RelationalBound`] for every product it
/// can prove. `seeds` supplies intervals for leaves the def-chain cannot derive
/// (array element loads); anything not seeded and not derivable is `TOP`.
pub struct RelationalAnalyzer<'a> {
    f: &'a Function,
    seeds: HashMap<(BId, VReg), RelInterval>,
}

impl<'a> RelationalAnalyzer<'a> {
    pub fn new(f: &'a Function) -> Self {
        Self { f, seeds: HashMap::new() }
    }
    pub fn with_seeds(f: &'a Function, seeds: HashMap<(BId, VReg), RelInterval>) -> Self {
        Self { f, seeds }
    }

    /// Sound interval for `vreg` live in `block`.
    pub fn interval_of(&self, block: BId, vreg: VReg) -> RelInterval {
        let mut visited = HashSet::new();
        self.interval_rec(block, vreg, &mut visited)
    }

    fn interval_rec(&self, block: BId, vreg: VReg, visited: &mut HashSet<(BId, VReg)>) -> RelInterval {
        if let Some(iv) = self.seeds.get(&(block, vreg)) {
            return *iv;
        }
        if !visited.insert((block, vreg)) {
            return RelInterval::TOP; // back-edge cycle: conservatively unknown
        }
        let out = self.compute_interval(block, vreg, visited);
        visited.remove(&(block, vreg));
        out
    }

    fn compute_interval(&self, block: BId, vreg: VReg, visited: &mut HashSet<(BId, VReg)>) -> RelInterval {
        let Some(b) = block_of(self.f, block) else {
            return RelInterval::TOP;
        };
        let plen = b.params.len();
        if (vreg.0 as usize) < plen {
            // Block parameter: hull over the values each predecessor supplies.
            let preds: Vec<BId> = b.predecessors.clone();
            let mut acc = RelInterval::EMPTY;
            let mut any = false;
            for pred in preds {
                if let Some(arg) = predecessor_arg(self.f, pred, block, vreg.0 as usize) {
                    acc = acc.join(self.interval_rec(pred, arg, visited));
                    any = true;
                }
            }
            return if any { acc } else { RelInterval::TOP };
        }
        let Some(op) = b.ops.as_slice().get(vreg.0 as usize - plen) else {
            return RelInterval::TOP;
        };
        self.eval_op(block, op, visited)
    }

    fn eval_op(&self, block: BId, op: &Op, visited: &mut HashSet<(BId, VReg)>) -> RelInterval {
        match op {
            Op::ConstInt { value, .. } => RelInterval::single(*value as i64),
            Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
                let l = self.interval_rec(block, *left, visited);
                let r = self.interval_rec(block, *right, visited);
                l.add(r)
            }
            Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
                let l = self.interval_rec(block, *left, visited);
                let r = self.interval_rec(block, *right, visited);
                l.sub(r)
            }
            Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } => {
                let l = self.interval_rec(block, *left, visited);
                if left == right {
                    l.square()
                } else {
                    let r = self.interval_rec(block, *right, visited);
                    l.mul(r)
                }
            }
            Op::I32Div { left, right } => {
                let l = self.interval_rec(block, *left, visited);
                let r = self.interval_rec(block, *right, visited);
                l.div(r)
            }
            Op::I32Wrap { value } => self.interval_rec(block, *value, visited),
            Op::I32ShrUImm { value, shift } => self.interval_rec(block, *value, visited).shr_u(*shift as u64),
            Op::I32SarImm { value, shift } => self.interval_rec(block, *value, visited).sar(*shift as u64),
            Op::I32ShlImm { value, shift } => self.interval_rec(block, *value, visited).shl(*shift as u64),
            _ => RelInterval::TOP,
        }
    }

    /// Analyze the whole function and publish every provable relational bound.
    pub fn analyze(&self) -> Vec<RelationalBound> {
        let mut out = Vec::new();
        for blk in self.f.blocks.as_slice() {
            let plen = blk.params.len();
            for (i, op) in blk.ops.as_slice().iter().enumerate() {
                if let Op::I32Mul { left, right, .. } = op {
                    let product = VReg((plen + i) as u32);
                    if let Some(fact) = self.try_product(blk.id, product, *left, *right) {
                        out.push(fact);
                    }
                }
            }
        }
        out
    }

    fn try_product(&self, block: BId, product: VReg, a: VReg, b: VReg) -> Option<RelationalBound> {
        // Reciprocal: one operand is `Const(k) / other`.
        if let Some(f) = self.try_reciprocal(block, product, a, b) {
            return Some(f);
        }
        if let Some(f) = self.try_reciprocal(block, product, b, a) {
            return Some(f);
        }
        // Square-dominance: one operand is `num / denom`, the other is the
        // value whose square `denom` dominates.
        if let Some(f) = self.try_square_dominance(block, product, b, a) {
            return Some(f);
        }
        if let Some(f) = self.try_square_dominance(block, product, a, b) {
            return Some(f);
        }
        None
    }

    fn mk(&self, block: BId, product: VReg, left: VReg, right: VReg, kind: RelationKind, bound: i128) -> RelationalBound {
        RelationalBound {
            block,
            product,
            abs_bound: bound,
            witness: RelationWitness { block, product, left, right, abs_bound: bound, kind },
        }
    }

    /// `quotient = I32Div(Const(numer), divisor)` with `divisor != 0`.
    fn try_reciprocal(&self, block: BId, product: VReg, divisor: VReg, quotient: VReg) -> Option<RelationalBound> {
        let op = defining_op(self.f, block, quotient)?;
        let (numer_v, denom_v) = match op {
            Op::I32Div { left, right } => (*left, *right),
            _ => return None,
        };
        if denom_v != divisor {
            return None;
        }
        let numer = self.const_int(block, numer_v)?;
        let iv = self.interval_of(block, divisor);
        if !iv.excludes_zero() {
            return None; // divisor may be zero: quotient undefined
        }
        let amax = iv.abs_max() as i128;
        let bound = (numer as i128).checked_abs()?.checked_add(amax)?;
        let kind = RelationKind::Reciprocal {
            numer,
            divisor,
            quotient,
            divisor_lo: iv.lo,
            divisor_hi: iv.hi,
        };
        Some(self.mk(block, product, divisor, quotient, kind, bound))
    }

    /// `mag = I32Div(num, denom)`, `denom` dominates `dx^2`, `num >= 0`.
    fn try_square_dominance(&self, block: BId, product: VReg, mag: VReg, dx: VReg) -> Option<RelationalBound> {
        let op = defining_op(self.f, block, mag)?;
        let (num_v, denom_v) = match op {
            Op::I32Div { left, right } => (*left, *right),
            _ => return None,
        };
        let (scale, offset, sum) = self.denom_dominates_square(block, denom_v, dx)?;
        let num_iv = self.interval_of(block, num_v);
        if !num_iv.is_nonneg() {
            return None; // numerator may be negative: mag's sign is unknown
        }
        let c = scale as i128;
        let nhi = num_iv.hi as i128;
        if c < 1 {
            return None;
        }
        let sq = c.checked_mul(nhi)?.checked_mul(nhi)?;
        let bound = ceil_sqrt_i128(sq)?;
        let kind = RelationKind::SquareDominance {
            numer: num_v,
            numer_lo: num_iv.lo,
            numer_hi: num_iv.hi,
            denom: denom_v,
            sum,
            scale,
            offset,
            square_src: dx,
            mag,
        };
        Some(self.mk(block, product, dx, mag, kind, bound))
    }

    /// `denom = I32Add(I32Div(sum, Const(scale)), Const(offset))` with
    /// `scale >= 1`, `offset >= 1`, and `sum` dominating `dx^2`. Returns
    /// `(scale, offset, sum)`.
    fn denom_dominates_square(&self, block: BId, denom: VReg, dx: VReg) -> Option<(i64, i64, VReg)> {
        let op = defining_op(self.f, block, denom)?;
        let (a, b) = match op {
            Op::I32Add { left, right, .. } => (*left, *right),
            _ => return None,
        };
        // One operand is the scaled square-sum, the other is `Const(offset)`.
        for (base, k_v) in [(a, b), (b, a)] {
            let Some(offset) = self.const_int(block, k_v) else { continue };
            if offset < 1 {
                continue;
            }
            let Some(base_op) = defining_op(self.f, block, base) else {
                continue;
            };
            let (sum_v, c_v) = match base_op {
                Op::I32Div { left, right } => (*left, *right),
                _ => continue,
            };
            let Some(scale) = self.const_int(block, c_v) else { continue };
            if scale < 1 {
                continue;
            }
            if self.dominates_square(block, sum_v, dx) {
                return Some((scale, offset, sum_v));
            }
        }
        None
    }

    /// True when `sum`'s add-tree contains `I32Mul(dx, dx)` and every other
    /// leaf is non-negative — i.e. `sum >= dx^2 >= 0`. A leaf that is itself a
    /// square `I32Mul(x, x)` is non-negative by arithmetic and needs no
    /// interval; any other leaf must carry a proven non-negative interval.
    fn dominates_square(&self, block: BId, sum: VReg, dx: VReg) -> bool {
        let mut leaves = Vec::new();
        self.collect_add_leaves(block, sum, &mut leaves, &mut HashSet::new());
        let mut found = false;
        for leaf in leaves {
            if let Some(Op::I32Mul { left, right, .. }) = defining_op(self.f, block, leaf) {
                if *left == dx && *right == dx {
                    found = true;
                    continue;
                }
                if *left == *right {
                    continue; // any square is >= 0
                }
            }
            if !self.interval_of(block, leaf).is_nonneg() {
                return false;
            }
        }
        found
    }

    fn collect_add_leaves(&self, block: BId, v: VReg, out: &mut Vec<VReg>, seen: &mut HashSet<VReg>) {
        if !seen.insert(v) {
            out.push(v);
            return;
        }
        if let Some(Op::I32Add { left, right, .. }) = defining_op(self.f, block, v) {
            self.collect_add_leaves(block, *left, out, seen);
            self.collect_add_leaves(block, *right, out, seen);
        } else {
            out.push(v);
        }
    }

    fn const_int(&self, block: BId, v: VReg) -> Option<i64> {
        match defining_op(self.f, block, v)? {
            Op::ConstInt { value, .. } => Some(*value as i64),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ceil_sqrt_is_the_smallest_integer_above_the_root() {
        assert_eq!(ceil_sqrt_i128(0), None);
        assert_eq!(ceil_sqrt_i128(1), Some(1));
        assert_eq!(ceil_sqrt_i128(2), Some(2));
        assert_eq!(ceil_sqrt_i128(3), Some(2));
        assert_eq!(ceil_sqrt_i128(4), Some(2)); // perfect square
        assert_eq!(ceil_sqrt_i128(1023), Some(32));
        assert_eq!(ceil_sqrt_i128(1024), Some(32)); // 32^2
        assert_eq!(ceil_sqrt_i128(1025), Some(33));
        assert_eq!(ceil_sqrt_i128(1000), Some(32));
    }

    #[test]
    fn square_interval_is_always_non_negative() {
        // A zero-straddling interval squared must be [0, max], never include a
        // negative corner — this is what lets x^2 count as non-negative.
        assert_eq!(RelInterval::new(-3, 5).square(), RelInterval::new(0, 25));
        assert_eq!(RelInterval::new(2, 5).square(), RelInterval::new(4, 25));
        assert_eq!(RelInterval::new(-5, -2).square(), RelInterval::new(4, 25));
        assert!(RelInterval::new(-100000, 100000).square().is_nonneg());
    }

    #[test]
    fn interval_predicates() {
        assert!(RelInterval::new(1, 5).excludes_zero());
        assert!(RelInterval::new(-5, -1).excludes_zero());
        assert!(!RelInterval::new(-1, 1).excludes_zero());
        assert!(!RelInterval::new(0, 5).excludes_zero());
        assert!(RelInterval::new(0, 5).is_nonneg());
        assert!(!RelInterval::new(-1, 5).is_nonneg());
        assert_eq!(RelInterval::new(-10, 5).abs_max(), 10);
        // `new(lo, hi)`: the interval is `[-8, -3]` (lo first). Writing the
        // bounds the other way round builds an EMPTY interval (`lo > hi`), for
        // which `abs_max` answers 0 fail-closed — pin both spellings so the
        // argument order cannot be misread again.
        assert!(!RelInterval::new(-8, -3).is_empty());
        assert_eq!(RelInterval::new(-8, -3).abs_max(), 8);
        assert!(RelInterval::new(-3, -8).is_empty());
        assert_eq!(RelInterval::new(-3, -8).abs_max(), 0);
    }

    #[test]
    fn division_by_a_nonzero_interval_is_bounded() {
        // 10..20 / 2..4 -> corners {5,2,10,5} -> [2,10].
        assert_eq!(RelInterval::new(10, 20).div(RelInterval::new(2, 4)), RelInterval::new(2, 10));
        // A divisor that may be zero yields TOP (undefined quotient).
        assert_eq!(RelInterval::new(10, 20).div(RelInterval::new(-2, 3)), RelInterval::TOP);
    }

    #[test]
    fn recompute_reciprocal_bound() {
        let w = RelationWitness {
            block: BId(0),
            product: VReg(0),
            left: VReg(0),
            right: VReg(1),
            abs_bound: 1100,
            kind: RelationKind::Reciprocal {
                numer: 1000,
                divisor: VReg(0),
                quotient: VReg(1),
                divisor_lo: 2,
                divisor_hi: 100,
            },
        };
        assert_eq!(w.recompute_bound(), Some(1100));
    }

    #[test]
    fn recompute_square_dominance_bound_matches_the_formula() {
        let num_hi: i128 = 25_000_000;
        let expected = ceil_sqrt_i128(1000 * num_hi * num_hi).unwrap();
        let w = RelationWitness {
            block: BId(0),
            product: VReg(0),
            left: VReg(0),
            right: VReg(1),
            abs_bound: expected,
            kind: RelationKind::SquareDominance {
                numer: VReg(0),
                numer_lo: 1_000_000,
                numer_hi: num_hi as i64,
                denom: VReg(1),
                sum: VReg(2),
                scale: 1000,
                offset: 1,
                square_src: VReg(0),
                mag: VReg(1),
            },
        };
        assert_eq!(w.recompute_bound(), Some(expected));
    }

    #[test]
    fn recompute_fails_closed_on_overflow_and_bad_scale() {
        // scale * numer_hi^2 overflows even i128.
        let overflow = RelationWitness {
            block: BId(0),
            product: VReg(0),
            left: VReg(0),
            right: VReg(1),
            abs_bound: 0,
            kind: RelationKind::SquareDominance {
                numer: VReg(0),
                numer_lo: 0,
                numer_hi: i64::MAX,
                denom: VReg(1),
                sum: VReg(2),
                scale: i64::MAX,
                offset: 1,
                square_src: VReg(0),
                mag: VReg(1),
            },
        };
        assert_eq!(overflow.recompute_bound(), None);
        // scale < 1 is a violated precondition.
        let mut bad_scale = RelationWitness {
            abs_bound: 0,
            ..overflow.clone()
        };
        if let RelationKind::SquareDominance { scale, numer_hi, .. } = &mut bad_scale.kind {
            *scale = 0;
            *numer_hi = 10;
        }
        assert_eq!(bad_scale.recompute_bound(), None);
    }
}