//! Bounds-check elimination via ConstantRange (Readme Part 6.1).
//!
//! A `GuardBounds { index, length, trap }` fires when `index < 0` or
//! `index >= length`. When the index's proven ConstantRange `[lo, hi]` sits
//! strictly inside the length's proven lower bound `L` — `lo >= 0` and
//! `hi < L` — the guard can never fire, so it is discharged. This is the
//! `i = 0; i < n; i++` proof: `n: I32[0, 2^31-1]` gives `i: I32[0, n-1]`, and
//! every `BoundsGuard` on the hot path dies — moving the pinned-set metric
//! toward C speed (Readme 0.2).
//!
//! The analysis is pure: it never mutates the IR. It returns the set of
//! `TrapId`s whose guard is provably redundant; a separate wiring step drops
//! the discharged `GuardBounds` ops. Over-conservatism is correct — a wrong
//! discharge is an out-of-bounds access, i.e. a wrong answer — so any missing
//! fact keeps the guard.

use std::collections::HashSet;

use crate::ir::types::Type;
use crate::ssa::braun::{BId, Block, Function, Op, TrapId, VReg};

/// Which `GuardBounds` ops are provably redundant (index always in
/// `[0, length)`). Returns the set of `TrapId`s whose guard can be discharged.
///
/// The index's range is read from its static type (block-local). The length's
/// lower bound is resolved **cross-block**: an `ArrayLength` of an array that
/// is a block parameter is traced back through the CFG edges to the
/// `AllocArray(ConstInt n)` that defined it, so a guard in a loop body sees the
/// constant length of an array allocated in the preheader. Any fact that
/// cannot be resolved keeps the guard — over-conservatism is correct.
pub fn redundant_bounds_guards(func: &Function) -> HashSet<TrapId> {
    let index = block_index(func);
    if std::env::var_os("JX_BCE_DEBUG").is_some() {
        for (bi, b) in func.blocks.as_slice().iter().enumerate() {
            eprintln!(
                "BLK {:?} idx={} lh={:?} depth={} params={} preds={:?}",
                b.id, bi, b.loop_header, b.loop_depth, b.params.len(), b.predecessors
            );
        }
    }
    let mut out = HashSet::new();
    for (bi, block) in func.blocks.as_slice().iter().enumerate() {
        for op in block.ops.as_slice() {
            if let Op::GuardBounds { index: idx, length, trap } = op {
                if guard_is_redundant(func, &index, bi, block, *idx, *length) {
                    out.insert(*trap);
                }
            }
        }
    }
    out
}

/// A guard is redundant on either of two proofs, both of which require the
/// index to be non-negative (`lo >= 0`), because the emitter traps on the
/// *unsigned* `index >= length`:
///
/// * **Path 1 (ConstantRange):** the index's proven range `[lo, hi]` fits
///   strictly inside the length's proven lower bound `L`: `lo >= 0` and
///   `hi < L` (valid indices are `0..L-1`).
/// * **Path 2 (domination):** the guard duplicates a dominating grow-test's
///   bound check, so on this arm `index < ArrayLength(array)` already holds;
///   a non-negative index makes the unsigned trap agree with that signed test.
///   This path needs only `lo >= 0`, not the upper bound.
fn guard_is_redundant(
    func: &Function,
    index: &[(BId, usize)],
    bi: usize,
    block: &Block,
    idx: VReg,
    length: VReg,
) -> bool {
    // The index's proven range `[lo, hi]`: its static type, or — when the index
    // *is* the loop's induction variable — the counted loop's IV range.
    let range = index_range(block, idx).or_else(|| {
        let header = index_of(index, func.blocks.as_slice()[bi].loop_header?)?;
        let (lo, hi) = loop_iv_range(func, index, header)?;
        // The guard's index must *be* that IV, traced across the loop's edges.
        let iv = loop_iv_vreg(func, header)?;
        traces_to(func, index, bi, idx, header, iv, &mut Vec::new()).then_some((lo, hi))
    });
    // A negative index is never provably safe: the emitter traps on the
    // *unsigned* `index >= length`, so a discharge needs `lo >= 0`. Both paths
    // below require it, so an unproven or negative low end keeps the guard.
    let Some((lo, _)) = range else { return false };
    if lo < 0 {
        return false;
    }
    // Path 1 — ConstantRange: the index's range sits strictly inside the
    // array's proven length lower bound.
    if let Some(bound) = length_lower_bound(func, index, bi, length, &mut Vec::new()) {
        if let Some((_, hi)) = range {
            if hi < bound {
                return true;
            }
        }
    }
    // Path 2 — the guard duplicates a dominating grow-test's bound check. On
    // the store arm the dominating test already proved `idx < ArrayLength(arr)`
    // (a *signed* `I32Ge`); the `lo >= 0` proven above is what makes the
    // *unsigned* `GuardBounds` trap agree with it.
    dominated_by_grow_test(func, index, bi, block, idx, length)
}

/// Whether the guard is the store arm of a dominating grow-test, and so is
/// already implied. The array-store lowering emits, for `a[i] = v` whose growth
/// is not statically decidable, a test `i >= ArrayLength(a)` that branches to a
/// grow arm or a store arm; the store arm then re-reads the length and emits
/// this very `GuardBounds`. On the store arm the test was false, so
/// `i < ArrayLength(a)` already holds and the guard can never fire.
///
/// Sound with a non-negative index: the grow-test is a *signed* `I32Ge`, while
/// `GuardBounds` traps on the *unsigned* `index >= length`; the two agree only
/// when `index >= 0`, which the caller has proven. The guard's index and array
/// must be the pass-through of the test's operands across the single edge, so
/// the re-read length equals the tested length — a pass-through block parameter
/// names the same object, and no store between the two reads changes an array's
/// header count word (only a rebind does, and a pass-through parameter is not
/// rebound across one edge).
fn dominated_by_grow_test(
    func: &Function,
    index: &[(BId, usize)],
    bi: usize,
    block: &Block,
    idx: VReg,
    length: VReg,
) -> bool {
    // The guard's length is an `ArrayLength` of some array, computed here.
    let Some(Op::ArrayLength { array: arr_g }) = op_at(block, length) else { return false };
    // A single predecessor, so the guard is dominated by its bound test.
    if block.predecessors.len() != 1 {
        return false;
    }
    let Some(pj) = index_of(index, block.predecessors[0]) else { return false };
    let pblock = &func.blocks.as_slice()[pj];
    // The predecessor branches, and this block is reached only on the arm where
    // the condition is false.
    let Some(Op::Branch { cond, then, else_, .. }) = pblock.ops.as_slice().last() else { return false };
    if *else_ != block.id || *then == block.id {
        return false;
    }
    // The condition is `index >= ArrayLength(array)`.
    let Some(Op::I32Ge { left: idx_p, right: len_p }) = op_at(pblock, *cond) else { return false };
    let Some(Op::ArrayLength { array: arr_p }) = op_at(pblock, *len_p) else { return false };
    // The guard's index and array are the pass-through of the test's operands.
    let Some(args) = edge_args(func, pj, block.id) else { return false };
    passes_through(block, &args, idx, *idx_p) && passes_through(block, &args, *arr_g, *arr_p)
}

/// Whether `v` in block `b` is the value `w` (a VReg in `b`'s predecessor)
/// handed to it on the incoming edge: `v` is the parameter at some position and
/// the edge supplies `w` there. The pass-through test that lets a guard
/// recognise the operands of the bound test that dominates it.
fn passes_through(b: &Block, args: &[VReg], v: VReg, w: VReg) -> bool {
    let np = b.params.len() as u32;
    v.0 < np && args.get(v.0 as usize) == Some(&w)
}

/// The comparison a loop-header branch condition reduces to. The lowerer
/// boolean-izes a `while`/`for` test as `(cmp) != 0`, so the branch condition
/// is an `I32Ne` against a literal zero rather than the comparison itself;
/// unwrap it to the inner comparison. A condition that is not such a
/// boolean-ization is returned as-is.
fn cond_comparison<'b>(header: &'b Block, cond: VReg) -> Option<&'b Op> {
    let op = op_at(header, cond)?;
    if let Op::I32Ne { left, right } = op {
        if is_const_zero(header, *right) {
            return op_at(header, *left);
        }
        if is_const_zero(header, *left) {
            return op_at(header, *right);
        }
    }
    Some(op)
}

/// Whether `v` in `block` is the integer literal `0`.
fn is_const_zero(block: &Block, v: VReg) -> bool {
    matches!(op_at(block, v), Some(Op::ConstInt { value: 0, .. }))
}

/// The induction variable of the loop headed by `header_idx`: the parameter
/// the header's branch condition compares against the loop bound.
fn loop_iv_vreg(func: &Function, header_idx: usize) -> Option<VReg> {
    let header = &func.blocks.as_slice()[header_idx];
    let Op::Branch { cond, .. } = header.ops.as_slice().last()? else { return None };
    let np = header.params.len() as u32;
    let (l, r) = match cond_comparison(header, *cond)? {
        Op::I32Lt { left, right } | Op::I32Le { left, right } => (*left, *right),
        Op::I32Gt { left, right } | Op::I32Ge { left, right } => (*right, *left),
        _ => return None,
    };
    // The IV is whichever operand is a header parameter.
    if l.0 < np {
        Some(l)
    } else if r.0 < np {
        Some(r)
    } else {
        None
    }
}

/// The proven inclusive range `[init, hi]` of the loop's induction variable,
/// when the loop is a counted loop whose init and bound both resolve to
/// constants. `hi` is `bound-1` for a `<` condition, `bound` for `<=`.
fn loop_iv_range(func: &Function, index: &[(BId, usize)], header_idx: usize) -> Option<(i64, i64)> {
    let header = &func.blocks.as_slice()[header_idx];
    let Op::Branch { cond, .. } = header.ops.as_slice().last()? else { return None };
    let np = header.params.len() as u32;
    let (iv, bound_v, inclusive) = match cond_comparison(header, *cond)? {
        Op::I32Lt { left, right } => (*left, *right, false),
        Op::I32Le { left, right } => (*left, *right, true),
        Op::I32Gt { left, right } => (*right, *left, false),
        Op::I32Ge { left, right } => (*right, *left, true),
        _ => return None,
    };
    if iv.0 >= np {
        return None; // the compared value is not a parameter
    }
    let iv_pos = iv.0 as usize;
    // Monotonicity — the soundness fact the lower bound rests on. `[init, hi]`
    // claims `iv >= init` holds through the whole loop, which is true only when
    // every back edge hands the IV back as `iv + c` with `c >= 0`. A body that
    // *resets* the IV — a merge of several values, a rebound constant, a
    // decrement — breaks it: the IV leaves `[init, hi]` while the guard this
    // range discharges is gone, an out-of-bounds write (the `i = -100` mid-loop
    // SIGSEGV). Refuse any back edge that is not a plain non-negative increment
    // of the header's IV; over-conservatism keeps the guard.
    for &pred in &header.predecessors {
        let pj = index_of(index, pred)?;
        if func.blocks.as_slice()[pj].loop_header != Some(header.id) {
            continue; // the entry edge; the init is read from it below
        }
        let args = edge_args(func, pj, header.id)?;
        let back = *args.get(iv_pos)?;
        if !is_iv_increment(func, index, pj, back, iv, header_idx) {
            return None;
        }
    }
    let bound = resolve_loop_invariant(func, index, header_idx, bound_v)?;
    // The init is the value the *entry* edge (a predecessor outside the loop)
    // supplies for the IV's parameter slot.
    let mut init: Option<i64> = None;
    for &pred in &header.predecessors {
        let pj = index_of(index, pred)?;
        if func.blocks.as_slice()[pj].loop_header == Some(header.id) {
            continue; // a back edge, not the entry
        }
        let args = edge_args(func, pj, header.id)?;
        let v = *args.get(iv_pos)?;
        let n = resolve_const(func, index, pj, v, &mut Vec::new())?;
        match init {
            None => init = Some(n),
            Some(a) if a == n => {}
            _ => return None,
        }
    }
    let init = init?;
    let hi = if inclusive { bound } else { bound - 1 };
    (init <= hi).then_some((init, hi))
}

/// Whether `v` in the latch block `latch_idx` is the header's induction
/// variable `iv` incremented by a non-negative constant — `iv + c`, `c >= 0`
/// (a plain or checked add). This is the monotonicity fact `loop_iv_range`'s
/// lower bound rests on: the IV never decreases across an iteration. The left
/// operand must *be* the header's IV, traced across the loop's edges (block
/// params are numbered per block, so the IV may sit at a different index in the
/// latch than in the header). Anything else — a merge of several values, a
/// rebound constant, a decrement, a value threaded through the body — is
/// refused, which keeps the guard.
fn is_iv_increment(
    func: &Function,
    index: &[(BId, usize)],
    latch_idx: usize,
    v: VReg,
    iv: VReg,
    header_idx: usize,
) -> bool {
    let latch = &func.blocks.as_slice()[latch_idx];
    match op_at(latch, v) {
        Some(Op::I32Add { left, right, .. }) | Some(Op::CheckedI32Add { left, right, .. }) => {
            let non_neg_step =
                matches!(op_at(latch, *right), Some(Op::ConstInt { value, .. }) if *value >= 0);
            non_neg_step
                && traces_to(func, index, latch_idx, *left, header_idx, iv, &mut Vec::new())
        }
        _ => false,
    }
}

/// The init (lower bound) of the loop's induction variable: the value the
/// *entry* edge supplies for the IV's parameter slot, resolved to a constant.
///
/// This is the lower bound of the counted loop `i = init; i < bound; i++`,
/// read **off the entry edge only** — no back-edge traversal, so no cycling
/// and no nested-loop pass-through is needed. A counted loop increments its
/// IV, so `i >= init` holds throughout the loop: the same monotonicity
/// `loop_iv_range` relies on for its lower bound. `None` when the loop is not
/// a counted loop, or the init does not resolve to one agreed constant.
/// Resolve a value named in the loop header to the constant it holds, when it
/// is loop-invariant. A header *parameter* is read off the entry edge and
/// accepted only when every back edge hands back the very same value (traced
/// through the body) — the pass-through that makes it invariant; a parameter
/// the loop rebinds is refused. A header *op* is resolved directly (it is
/// defined in the header, so it is not a carried value). This is the back-edge
/// loop-invariance proof for a scalar: the plain `resolve_const` would follow
/// the back edge and cycle, so a counted loop whose bound is a carried
/// parameter (not a literal) could never prove its IV range.
fn resolve_loop_invariant(
    func: &Function,
    index: &[(BId, usize)],
    header_idx: usize,
    vreg: VReg,
) -> Option<i64> {
    let header = &func.blocks.as_slice()[header_idx];
    let np = header.params.len() as u32;
    if vreg.0 >= np {
        // An op defined in the header: resolve it directly.
        return resolve_const(func, index, header_idx, vreg, &mut Vec::new());
    }
    let pos = vreg.0 as usize;
    // Every back edge must pass the header parameter through unchanged, and
    // there must be at least one entry edge to read the constant from.
    let mut has_entry = false;
    for &pred in &header.predecessors {
        let pj = index_of(index, pred)?;
        let args = edge_args(func, pj, header.id)?;
        let w = *args.get(pos)?;
        if func.blocks.as_slice()[pj].loop_header == Some(header.id) {
            if !traces_to(func, index, pj, w, header_idx, vreg, &mut Vec::new()) {
                return None; // the parameter is rebound inside the loop
            }
        } else {
            has_entry = true;
        }
    }
    if !has_entry {
        return None;
    }
    // Read the constant off the entry edge(s); they must agree.
    let mut agreed: Option<i64> = None;
    for &pred in &header.predecessors {
        let pj = index_of(index, pred)?;
        if func.blocks.as_slice()[pj].loop_header == Some(header.id) {
            continue; // a back edge, not the entry
        }
        let args = edge_args(func, pj, header.id)?;
        let w = *args.get(pos)?;
        let n = resolve_const(func, index, pj, w, &mut Vec::new())?;
        match agreed {
            None => agreed = Some(n),
            Some(a) if a == n => {}
            _ => return None,
        }
    }
    agreed
}

/// Whether `vreg` in block `bi` traces back to `target` (a VReg in the loop
/// header) across the loop's edges — i.e. the guard's index *is* the induction
/// variable. `visited` breaks the back-edge cycle.
fn traces_to(
    func: &Function,
    index: &[(BId, usize)],
    bi: usize,
    vreg: VReg,
    header_idx: usize,
    target: VReg,
    visited: &mut Vec<usize>,
) -> bool {
    let block = &func.blocks.as_slice()[bi];
    let np = block.params.len() as u32;
    if std::env::var_os("JX_BCE_DEBUG").is_some() {
        eprintln!("TT enter blk={:?} v=%{} hdr={:?} target=%{} np={}", block.id, vreg.0, func.blocks.as_slice()[header_idx].id, target.0, np);
    }
    if vreg.0 < np {
        // A parameter: it is the IV iff it arrives from the header carrying the
        // header's IV, on every incoming edge that stays in the loop.
        if bi == header_idx {
            return vreg == target;
        }
        if visited.contains(&bi) {
            if std::env::var_os("JX_BCE_DEBUG").is_some() {
                eprintln!("TT blk={:?} v=%{} VISITED-CYCLE", block.id, vreg.0);
            }
            return false;
        }
        visited.push(bi);
        let pos = vreg.0 as usize;
        let mut saw = false;
        for &pred in &block.predecessors {
            let Some(pj) = index_of(index, pred) else { return false };
            // Only follow edges that stay within (or enter) the loop; an edge
            // from outside the loop is the entry, which the init check covers.
            if func.blocks.as_slice()[pj].loop_header != Some(func.blocks.as_slice()[header_idx].id)
                && pj != header_idx
            {
                if std::env::var_os("JX_BCE_DEBUG").is_some() {
                    eprintln!("TT blk={:?} v=%{} SKIP pred={:?} (pred.lh={:?})", block.id, vreg.0, pred, func.blocks.as_slice()[pj].loop_header);
                }
                continue;
            }
            let Some(args) = edge_args(func, pj, block.id) else { return false };
            let Some(&w) = args.get(pos) else { return false };
            saw = true;
            if !traces_to(func, index, pj, w, header_idx, target, visited) {
                return false;
            }
        }
        saw
    } else {
        // An op result: it is the IV only if it is literally the header's IV
        // (which is a parameter, so this is false) — a computed value is not
        // the bare IV.
        false
    }
}

/// Resolve a VReg to the constant it always holds, tracing through block
/// parameters across edges. `None` when it is not a compile-time constant.
fn resolve_const(
    func: &Function,
    index: &[(BId, usize)],
    bi: usize,
    vreg: VReg,
    visited: &mut Vec<usize>,
) -> Option<i64> {
    if visited.contains(&bi) {
        return None;
    }
    visited.push(bi);
    let block = &func.blocks.as_slice()[bi];
    if let Some(op) = op_at(block, vreg) {
        return match op {
            Op::ConstInt { value, .. } => Some(i64::from(*value)),
            Op::I32Add { left, right, .. } | Op::I32Sub { left, right, .. } => {
                let l = resolve_const(func, index, bi, *left, &mut visited.clone())?;
                let r = resolve_const(func, index, bi, *right, &mut visited.clone())?;
                Some(if matches!(op, Op::I32Add { .. }) { l + r } else { l - r })
            }
            _ => None,
        };
    }
    let np = block.params.len() as u32;
    if vreg.0 >= np {
        return None;
    }
    let pos = vreg.0 as usize;
    let mut agreed: Option<i64> = None;
    for &pred in &block.predecessors {
        let pj = index_of(index, pred)?;
        let args = edge_args(func, pj, block.id)?;
        let w = *args.get(pos)?;
        let n = resolve_const(func, index, pj, w, &mut visited.clone())?;
        match agreed {
            None => agreed = Some(n),
            Some(a) if a == n => {}
            _ => return None,
        }
    }
    agreed
}

/// The proven inclusive range `[lo, hi]` of an index operand, widened to i64.
/// `None` when the index's type proves no range or is not an integer.
fn index_range(block: &Block, index: VReg) -> Option<(i64, i64)> {
    match type_of(block, index)? {
        Type::I32 { range: Some((lo, hi)) } => Some((i64::from(lo), i64::from(hi))),
        Type::U32 { range: Some((lo, hi)) } => Some((i64::from(lo), i64::from(hi))),
        _ => None,
    }
}

/// The proven lower bound `L` on a length operand: the array it names holds at
/// least `L` elements. `None` when the length is not provably bounded.
fn length_lower_bound(
    func: &Function,
    index: &[(BId, usize)],
    bi: usize,
    length: VReg,
    visited: &mut Vec<usize>,
) -> Option<i64> {
    let block = &func.blocks.as_slice()[bi];
    // (a) the length's own integer type carries a lower bound `[L, _]`.
    match type_of(block, length) {
        Some(Type::I32 { range: Some((lo, _)) }) => return Some(i64::from(lo)),
        Some(Type::U32 { range: Some((lo, _)) }) => return Some(i64::from(lo)),
        _ => {}
    }
    // (b) the length is `ArrayLength(a)`; resolve `a` to a constant element
    // count, tracing through block parameters when `a` is one.
    let Op::ArrayLength { array } = op_at(block, length)? else { return None };
    array_const_len(func, index, bi, *array, visited)
}

/// The constant element count of the array named by `vreg`, resolved
/// cross-block. `vreg` is an `AllocArray(ConstInt n)` (in this block or,
/// through the incoming edges, in a predecessor) → `n`. `None` when the array
/// is not a statically-sized allocation. `visited` breaks the back-edge cycle.
fn array_const_len(
    func: &Function,
    index: &[(BId, usize)],
    bi: usize,
    vreg: VReg,
    visited: &mut Vec<usize>,
) -> Option<i64> {
    if visited.contains(&bi) {
        return None;
    }
    visited.push(bi);
    let block = &func.blocks.as_slice()[bi];
    if let Some(op) = op_at(block, vreg) {
        // `vreg` is an op in this block: it must be the allocation itself.
        let Op::AllocArray { length: len_v, .. } = op else { return None };
        let Op::ConstInt { value, .. } = op_at(block, *len_v)? else { return None };
        return Some(i64::from(*value));
    }
    // `vreg` is a block parameter: every incoming edge must supply the same
    // array, and that array must resolve to a constant length. Requiring all
    // edges to agree is what keeps this sound at a merge.
    let np = block.params.len() as u32;
    if vreg.0 >= np {
        return None;
    }
    let pos = vreg.0 as usize;
    let mut agreed: Option<i64> = None;
    for &pred in &block.predecessors {
        let pj = index_of(index, pred)?;
        let args = edge_args(func, pj, block.id)?;
        let w = *args.get(pos)?;
        let n = array_const_len(func, index, pj, w, visited)?;
        match agreed {
            None => agreed = Some(n),
            Some(a) if a == n => {}
            _ => return None,
        }
    }
    agreed
}

/// Map each block id to its index, for O(1) edge lookups.
fn block_index(func: &Function) -> Vec<(BId, usize)> {
    func.blocks
        .as_slice()
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect()
}

/// The index of the block with `id`.
fn index_of(index: &[(BId, usize)], id: BId) -> Option<usize> {
    index.iter().find(|&&(b, _)| b == id).map(|&(_, i)| i)
}

/// The VRegs the terminator of block `bi` supplies to the edge into `target`.
fn edge_args(func: &Function, bi: usize, target: BId) -> Option<Vec<VReg>> {
    match func.blocks.as_slice()[bi].ops.as_slice().last()? {
        Op::Jump { target: t, args } if *t == target => Some(args.clone()),
        Op::Branch { then, then_args, else_, else_args, .. } => {
            if *then == target {
                Some(then_args.clone())
            } else if *else_ == target {
                Some(else_args.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// The op a VReg names in `block`, or `None` when it is a block param or out
/// of scope.
fn op_at<'b>(block: &'b Block, v: VReg) -> Option<&'b Op> {
    let np = block.params.len() as u32;
    if v.0 < np {
        return None;
    }
    block.ops.as_slice().get((v.0 - np) as usize)
}

/// The proven `Type` of a VReg in this block: a block param's declared type, or
/// the defining op's result type. `None` when the VReg is out of scope or its
/// op's type this analysis does not track.
fn type_of(block: &Block, v: VReg) -> Option<Type> {
    if let Some((_, ty)) = block.params.get(v.0 as usize) {
        return Some(ty.clone());
    }
    result_ty(op_at(block, v)?)
}

/// The result `Type` of a value-defining op, or `None` for ops that define no
/// value (or whose type this analysis does not track). Only the integer- and
/// load-producing ops the range proof needs; anything else is `None`, which
/// keeps the guard — the conservative answer.
fn result_ty(op: &Op) -> Option<Type> {
    Some(match op {
        Op::ConstInt { ty, .. } | Op::ConstFloat { ty, .. } => ty.clone(),
        Op::I32Add { ty, .. } | Op::I32Sub { ty, .. } | Op::I32Mul { ty, .. } => ty.clone(),
        Op::Load { ty, .. } | Op::LoadElem { ty, .. } => ty.clone(),
        Op::F64ToI32 { .. } => Type::I32 { range: None },
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::ElemKind;
    use crate::region::Region;
    use crate::ssa::braun::{BraunBuilder, FId};

    /// Build a one-block function holding a single `GuardBounds { index,
    /// length, trap: 0 }` for analysis. `index_ty` types the index param
    /// (`VReg(0)`). When `static_len` is `Some(n)` the length is
    /// `ArrayLength(AllocArray(ConstInt n))` — a provably-bounded array; when
    /// `None` the length is a second param typed plain `I32` (unprovable).
    fn guarded(region: &mut Region, index_ty: Type, static_len: Option<i32>) -> Function {
        let mut b = BraunBuilder::new(region);
        match static_len {
            Some(n) => {
                b.start_function(FId(1), "f".into(), vec![("i".into(), index_ty)]);
                let c = b.emit(Op::ConstInt { value: n, ty: Type::I32 { range: None } });
                let arr = b.emit(Op::AllocArray { elem_kind: ElemKind::PackedSmi, length: c });
                let len = b.emit(Op::ArrayLength { array: arr });
                b.emit(Op::GuardBounds { index: VReg(0), length: len, trap: TrapId(0) });
                b.return_(VReg(0));
            }
            None => {
                b.start_function(
                    FId(1),
                    "f".into(),
                    vec![("i".into(), index_ty), ("n".into(), Type::I32 { range: None })],
                );
                b.emit(Op::GuardBounds { index: VReg(0), length: VReg(1), trap: TrapId(0) });
                b.return_(VReg(0));
            }
        }
        b.finish_function()
    }

    #[test]
    fn a_constant_index_into_a_known_array_is_redundant() {
        // index I32[0,9] into a length-10 array: 0 >= 0 and 9 < 10 → discharged.
        let mut region = Region::new();
        let f = guarded(&mut region, Type::I32 { range: Some((0, 9)) }, Some(10));
        assert!(redundant_bounds_guards(&f).contains(&TrapId(0)));
    }

    #[test]
    fn an_unproven_index_keeps_its_guard() {
        // A plain I32 index proves no range, so the guard is kept.
        let mut region = Region::new();
        let f = guarded(&mut region, Type::I32 { range: None }, Some(10));
        assert!(redundant_bounds_guards(&f).is_empty());
    }

    #[test]
    fn an_index_that_can_exceed_the_length_keeps_its_guard() {
        // index I32[0,20] can reach 20 >= the length 10, so the guard is kept.
        let mut region = Region::new();
        let f = guarded(&mut region, Type::I32 { range: Some((0, 20)) }, Some(10));
        assert!(redundant_bounds_guards(&f).is_empty());
    }

    #[test]
    fn an_unknown_length_keeps_its_guard() {
        // The length is not provably bounded, so the guard is kept.
        let mut region = Region::new();
        let f = guarded(&mut region, Type::I32 { range: Some((0, 9)) }, None);
        assert!(redundant_bounds_guards(&f).is_empty());
    }

    /// A loop-shaped function: the entry allocates a length-10 array and jumps
    /// to a body block that carries `(i, arr)` as parameters; the body guards
    /// `i` against `ArrayLength(arr)`. The array is a *parameter* in the body,
    /// so discharging the guard requires tracing it back across the edge to
    /// the entry's `AllocArray` — the cross-block resolution.
    fn cross_block(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "f".into(), vec![("i".into(), Type::I32 { range: Some((0, 9)) })]);
        let c = b.emit(Op::ConstInt { value: 10, ty: Type::I32 { range: None } });
        let arr = b.emit(Op::AllocArray { elem_kind: ElemKind::PackedSmi, length: c });
        let entry = b.entry_bid();
        let body = b.new_block(vec![
            (VReg(0), Type::I32 { range: Some((0, 9)) }),
            (VReg(1), Type::ArrayObject(ElemKind::PackedSmi)),
        ]);
        b.set_current_block(body);
        let len = b.emit(Op::ArrayLength { array: VReg(1) });
        b.emit(Op::GuardBounds { index: VReg(0), length: len, trap: TrapId(0) });
        b.return_(VReg(0));
        b.set_current_block(entry);
        b.jump_with_args(body, vec![VReg(0), arr]);
        b.finish_function()
    }

    #[test]
    fn a_guard_in_a_successor_sees_the_arrays_length_across_the_edge() {
        // index I32[0,9] into a length-10 array that is a *parameter* of the
        // guarding block: the cross-block trace resolves it to the entry's
        // AllocArray, so 9 < 10 discharges the guard.
        let mut region = Region::new();
        let f = cross_block(&mut region);
        assert!(redundant_bounds_guards(&f).contains(&TrapId(0)));
    }

    #[test]
    fn a_merge_with_two_different_arrays_is_not_resolved() {
        // When the two incoming edges supply arrays of *different* lengths the
        // trace refuses (it cannot name one bound), so the guard is kept — the
        // soundness case: discharging here would allow an out-of-bounds access
        // on the shorter array.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("i".into(), Type::I32 { range: Some((0, 9)) })]);
        let c10 = b.emit(Op::ConstInt { value: 10, ty: Type::I32 { range: None } });
        let a10 = b.emit(Op::AllocArray { elem_kind: ElemKind::PackedSmi, length: c10 });
        let c5 = b.emit(Op::ConstInt { value: 5, ty: Type::I32 { range: None } });
        let a5 = b.emit(Op::AllocArray { elem_kind: ElemKind::PackedSmi, length: c5 });
        let cond = b.emit(Op::ConstBool { value: true });
        let entry = b.entry_bid();
        // The body both arms reach: guard `i` against `ArrayLength(arr)`.
        let body = b.new_block(vec![
            (VReg(0), Type::I32 { range: Some((0, 9)) }),
            (VReg(1), Type::ArrayObject(ElemKind::PackedSmi)),
        ]);
        b.set_current_block(body);
        let len = b.emit(Op::ArrayLength { array: VReg(1) });
        b.emit(Op::GuardBounds { index: VReg(0), length: len, trap: TrapId(0) });
        b.return_(VReg(0));
        // Two arms, each forwarding its carried array to the shared body.
        let e10 = b.new_block(vec![
            (VReg(0), Type::I32 { range: Some((0, 9)) }),
            (VReg(1), Type::ArrayObject(ElemKind::PackedSmi)),
        ]);
        b.set_current_block(e10);
        b.jump_with_args(body, vec![VReg(0), VReg(1)]);
        let e5 = b.new_block(vec![
            (VReg(0), Type::I32 { range: Some((0, 9)) }),
            (VReg(1), Type::ArrayObject(ElemKind::PackedSmi)),
        ]);
        b.set_current_block(e5);
        b.jump_with_args(body, vec![VReg(0), VReg(1)]);
        // entry branches to e10 (with the length-10 array) or e5 (length-5).
        b.set_current_block(entry);
        b.branch_with_args(cond, e10, vec![VReg(0), a10], e5, vec![VReg(0), a5]);
        let f = b.finish_function();
        assert!(redundant_bounds_guards(&f).is_empty(), "a merge of two lengths is not provably bounded");
    }

    /// A counted loop `for (i = 0; i < 8; i = i + 1)` whose body allocates a
    /// length-10 array and guards `i` against its length. The index is the
    /// induction variable (no range in its param type), so discharging the
    /// guard requires the loop's counted structure: `i ∈ [0, 7]`, and `7 < 10`.
    fn counted_loop(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "f".into(), vec![]);
        let zero = b.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) } });
        let entry = b.entry_bid();
        // header: params (i). cond = i < 8.
        let header = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        b.set_current_block(header);
        let eight = b.emit(Op::ConstInt { value: 8, ty: Type::I32 { range: Some((8, 8)) } });
        let cond = b.emit(Op::I32Lt { left: VReg(0), right: eight });
        // body: params (i). allocate a length-10 array, guard i < its length.
        let body = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        b.set_current_block(body);
        let ten = b.emit(Op::ConstInt { value: 10, ty: Type::I32 { range: None } });
        let arr = b.emit(Op::AllocArray { elem_kind: ElemKind::PackedSmi, length: ten });
        let len = b.emit(Op::ArrayLength { array: arr });
        b.emit(Op::GuardBounds { index: VReg(0), length: len, trap: TrapId(0) });
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: None } });
        let iv2 = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
        b.jump_with_args(header, vec![iv2]); // back edge
        // exit: params (i). return i.
        let exit = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        b.set_current_block(exit);
        b.return_(VReg(0));
        // header branches cond ? body(i) : exit(i).
        b.set_current_block(header);
        b.branch_with_args(cond, body, vec![VReg(0)], exit, vec![VReg(0)]);
        // entry jumps to header(0).
        b.set_current_block(entry);
        b.jump_with_args(header, vec![zero]);
        b.finish_function()
    }

    #[test]
    fn a_counted_loops_iv_range_discharges_the_guard() {
        // i ∈ [0,7] (from `i=0; i<8; i++`) into a length-10 array: 7 < 10, so
        // the guard is redundant even though `i`'s param type proves no range.
        let mut region = Region::new();
        let f = counted_loop(&mut region);
        assert!(redundant_bounds_guards(&f).contains(&TrapId(0)));
    }

    #[test]
    fn a_counted_loop_whose_iv_can_reach_the_length_keeps_its_guard() {
        // Same loop, but the array is length 6: i ∈ [0,7] can reach 7 >= 6, so
        // the guard is kept — the soundness case for the IV-range proof.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let zero = b.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) } });
        let entry = b.entry_bid();
        let header = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        b.set_current_block(header);
        let eight = b.emit(Op::ConstInt { value: 8, ty: Type::I32 { range: Some((8, 8)) } });
        let cond = b.emit(Op::I32Lt { left: VReg(0), right: eight });
        let body = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        b.set_current_block(body);
        let six = b.emit(Op::ConstInt { value: 6, ty: Type::I32 { range: None } });
        let arr = b.emit(Op::AllocArray { elem_kind: ElemKind::PackedSmi, length: six });
        let len = b.emit(Op::ArrayLength { array: arr });
        b.emit(Op::GuardBounds { index: VReg(0), length: len, trap: TrapId(0) });
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: None } });
        let iv2 = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
        b.jump_with_args(header, vec![iv2]);
        let exit = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        b.set_current_block(exit);
        b.return_(VReg(0));
        b.set_current_block(header);
        b.branch_with_args(cond, body, vec![VReg(0)], exit, vec![VReg(0)]);
        b.set_current_block(entry);
        b.jump_with_args(header, vec![zero]);
        let f = b.finish_function();
        assert!(redundant_bounds_guards(&f).is_empty());
    }

    /// A counted loop `for (i = 0; i < 8; i = i + 1)` whose body *resets* the
    /// induction variable through a merge — one arm keeps `i + 1`, the other
    /// rebinds `i` to `-100` — so the value handed back on the back edge is a
    /// merge parameter, not a monotonic increment of the header's IV. The body
    /// guards `i` against a length-10 array.
    fn iv_reset_loop(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "f".into(), vec![]);
        let zero = b.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) } });
        let entry = b.entry_bid();
        // header: params (i). cond = i < 8.
        let header = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        b.set_current_block(header);
        let eight = b.emit(Op::ConstInt { value: 8, ty: Type::I32 { range: Some((8, 8)) } });
        let cond = b.emit(Op::I32Lt { left: VReg(0), right: eight });
        // body: params (i). allocate a length-10 array, guard i < its length.
        let body = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        b.set_current_block(body);
        let ten = b.emit(Op::ConstInt { value: 10, ty: Type::I32 { range: None } });
        let arr = b.emit(Op::AllocArray { elem_kind: ElemKind::PackedSmi, length: ten });
        let len = b.emit(Op::ArrayLength { array: arr });
        b.emit(Op::GuardBounds { index: VReg(0), length: len, trap: TrapId(0) });
        // The body computes two candidate next-IVs and merges them: `i + 1` on
        // one arm, a rebound `-100` on the other.
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: None } });
        let inc = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
        let reset = b.emit(Op::ConstInt { value: -100, ty: Type::I32 { range: None } });
        let flag = b.emit(Op::ConstBool { value: true });
        let arm_a = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        let arm_b = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        let latch = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        b.branch_with_args(flag, arm_a, vec![inc], arm_b, vec![reset]);
        b.set_current_block(arm_a);
        b.jump_with_args(latch, vec![VReg(0)]);
        b.set_current_block(arm_b);
        b.jump_with_args(latch, vec![VReg(0)]);
        // The latch hands the *merged* IV back to the header — the reset.
        b.set_current_block(latch);
        b.jump_with_args(header, vec![VReg(0)]);
        // exit: params (i). return i.
        let exit = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        b.set_current_block(exit);
        b.return_(VReg(0));
        // header branches cond ? body(i) : exit(i).
        b.set_current_block(header);
        b.branch_with_args(cond, body, vec![VReg(0)], exit, vec![VReg(0)]);
        // entry jumps to header(0).
        b.set_current_block(entry);
        b.jump_with_args(header, vec![zero]);
        b.finish_function()
    }

    #[test]
    fn a_loop_that_resets_its_iv_keeps_its_guard() {
        // The IV is rebound mid-body (a merge of `i + 1` and `-100`), so
        // `iv >= init` does not hold: discharging the guard would let `a[-100]`
        // write out of bounds — a SIGSEGV. The monotonicity check refuses the
        // IV range, so the guard stays — the soundness case for the lower bound
        // `loop_iv_range` proves. (Without the check the range `[0, 7]` clears
        // the length-10 array and the guard is wrongly discharged.)
        let mut region = Region::new();
        let f = iv_reset_loop(&mut region);
        assert!(redundant_bounds_guards(&f).is_empty());
    }
}
