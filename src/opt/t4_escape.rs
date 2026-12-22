//! T4 escape analysis and scalar replacement over PC-SSA — BASELINE Phase 7.4
//! (FINAL.md §7 T4).
//!
//! The pass is the *producer* side of the T4 escape / allocation / SROA
//! package. It walks an admitted PC-SSA function, wraps the landed escape
//! fixed point ([`crate::opt::escape::pcssa`]) read-only, adds the
//! flow-sensitive field-state and alias bookkeeping that fixed point cannot
//! express, and classifies every allocation site into exactly one of two
//! outcomes:
//!
//! | Outcome | When | What is emitted |
//! |---------|------|-----------------|
//! | **Promoted** | the allocation provably dies with the frame *and* every field read is forwardable | the `Alloc`, its field `Store`s and its field `Load`s are deleted; each load is replaced by the SSA value its reaching store wrote (or by `undefined` when no store reaches it) |
//! | **Kept** | anything else — escape, capture, identity observation, unreadable size, too many fields, a use that is not a field access, an unforwardable read, budget exhausted, or a rejected rewrite | nothing: the allocation and every access to it stay exactly as they were |
//!
//! # Soundness disciplines
//!
//! * **The verifier is never weakened.** [`crate::verify::escape::verify_promotion`]
//!   forbids (a) introducing an allocation, (b) deleting an allocation with any
//!   escape path, and (c) a use that is undefined or not dominated. This pass
//!   therefore emits exactly one kind of deletion — a *full* scalar
//!   replacement of a provably non-escaping allocation — and treats every
//!   other outcome as a decline. Partial escape (sinking an `Alloc` into the
//!   escaping region) is impossible under that checker and is not attempted.
//! * **`StoredInto` uses are never whitelisted.** Storing `o2` into `o1` and
//!   deleting only `o2`'s `Alloc` is a use-after-free, so a value that is ever
//!   a `Store`/`StoreElem`/`TypedArrayStore` *value* operand is never promoted.
//! * **Nested SROA is realized by iteration, not by group promotion.** The
//!   outer object is promoted first — which deletes the store that held the
//!   inner pointer — and the function is then re-analysed, so the inner
//!   object's escape path disappears and it becomes promotable on its own.
//!   Every step is independently verified.
//! * **Facts are only claimed where they are valid.** The escape families
//!   (`NoEscape`/`NoCapture`/`IdentityPreserved`) come from the landed fixed
//!   point. They have no `FactRef` in the DPS plan vocabulary
//!   ([`crate::opt::escape::pcssa::to_fact_ref`] returns `None` by design), so
//!   this pass reports them as *unresolved* rather than approximating an id.
//! * **Two landed block reasons are re-derived, not honoured.** The landed
//!   SROA plan blocks a read of a field that is never written *anywhere* in
//!   the function, and a read it cannot forward. Both are answered through a
//!   points-to set, which the fixed point unions with whatever a container
//!   holds; T4's field state is keyed by the allocation's result value and is
//!   path-sensitive, so it answers both questions more precisely — "no store
//!   reaches this read on any path" is strictly stronger than "no store
//!   exists", and "every path agrees on the store that reaches this read" is
//!   strictly stronger than "the pointer names one allocation". Substituting
//!   `undefined` under the stronger condition is sound and is the landed
//!   module's own materialization semantics for an unwritten field. See
//!   [`LANDED_READ_BEFORE_WRITTEN`] and [`LANDED_UNFORWARDABLE`]. Every other
//!   landed block reason is honoured as-is, and the independent checker still
//!   has to accept the rewrite.
//! * **Materialization is checked, not assumed.** For every surviving
//!   allocation this pass derives the reassembly map at each observable edge
//!   (BASELINE §4.4: "every return, store, capture, identity and exception
//!   path") and reports a *gap* wherever the field state at that edge is not
//!   fully determined. A map derived for an allocation that was embedded in
//!   another object is marked `Provisional`: an aliasing write through that
//!   container is outside this analysis's model, so a future partial-escape
//!   rewrite must re-validate it before consuming it.
//! * **Total coverage.** Every discovered site ends up in `applied` or in
//!   `declined`; a site is never silently dropped
//!   ([`T4PassReport::covers_every_site`]).

use crate::ir::facts::grammar::{Fact, FactId};
use crate::ir::pcssa::block::Terminator;
use crate::ir::pcssa::effects::{EffectSummary, LocationSet};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::{PcConst, PcOp};
use crate::ir::pcssa::runtime::{FieldId, MaterializationMap, VirtualObjId};
use crate::ir::pcssa::transform::{
    validate_transformation, CorrectnessRoute, IndependentVerifier, Transform, TransformId,
};
use crate::ir::pcssa::value::ValueDefinition;
use crate::opt::escape::pcssa::{
    self, EscapeEdge, PcAllocKind, PcEscapeResult, PcSroaPlan, UseKind, SROA_MAX_FIELDS,
};
use crate::verify::PcssaFunction;
use crate::verify::escape as vescape;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Code-size budget: the most promotions one pass run may install. Past it
/// the remaining sites stay allocated, deterministically in instruction order.
pub const T4_MAX_PROMOTIONS: usize = 32;

/// Iteration bound. Nested SROA needs one round per nesting level; the bound
/// is a backstop, never a target.
pub const T4_MAX_ROUNDS: usize = 16;

/// Fixed-point bound for the field-state dataflow. The lattice has height
/// `2 * keys * fields`, so this is far above what any real function needs;
/// hitting it means the analysis proved nothing and every site is kept.
pub const T4_MAX_SWEEPS: usize = 32;

/// The landed plan's reason for blocking a read of a field that is never
/// written *anywhere* in the function.
///
/// This is the one landed block reason T4 re-derives rather than honours, and
/// the reason it may do so is that the landed rule is a whole-function
/// property while T4's is path-sensitive: "no store reaches this read on any
/// path" is strictly stronger than "no store exists". Substituting
/// `undefined` under the stronger condition is sound, and it is the landed
/// module's own materialization semantics for an unwritten field
/// (`opt/escape.rs::materialization_map`: "an unwritten field reads
/// `undefined`; the map says so by omitting it, and the consumer materializes
/// `undefined`"). The independent checker still has to accept the rewrite, so
/// the refinement is verified rather than assumed.
///
/// Every other landed block reason names a structural condition this pass
/// does not re-derive (escape, identity, capture, an observable edge, an
/// unreadable size, too many fields, a dynamic-offset access, an offset
/// outside the object), and each of those is honoured as-is.
const LANDED_READ_BEFORE_WRITTEN: &str = "a field is read before it is written";

/// The landed plan's reason for blocking a read it cannot forward.
///
/// This is the second landed block reason T4 re-derives, and the reason it
/// may do so is that the landed rule is answered through a *points-to* set
/// while T4's is answered through a per-value field state. The landed fixed
/// point unions a container's points-to set with whatever it holds
/// (`opt/escape.rs::store_into`), so an object that stores a pointer into a
/// field ends up "pointing at" two allocations and every read through it
/// stops being forwardable — which is what otherwise stops a nested object
/// from ever being promoted, in either round.
///
/// T4's flow is keyed by the allocation's *result value* instead, so it keeps
/// asking the precise question: does every path agree on the store that
/// reaches this read? That question is answered by [`T4Flow::load_slot`], and
/// the answer is only ever used when the pointer is used *exclusively* as the
/// `addr` of a `Load`/`Store` — which [`non_field_use`] proves by scanning
/// every use in the function, φ operands and terminators included. Under that
/// condition no other value can hold the pointer, so the reads T4 re-derives
/// are all the reads there are, and a read whose state is not a single value
/// (or a provably absent store) is declined rather than forwarded.
const LANDED_UNFORWARDABLE: &str = "a field read is not forwardable";

/// The field slot a byte offset names inside an `n`-field object: the 8-byte
/// header holds the shape id, the flags and the count, and field `i` sits at
/// byte offset `8 + 8*i`.
fn slot_of_offset(offset: i64) -> Option<usize> {
    if offset < 8 || offset % 8 != 0 {
        return None;
    }
    Some(((offset - 8) / 8) as usize)
}

// ---------------------------------------------------------------------------
// The pass input
// ---------------------------------------------------------------------------

/// One admitted PC-SSA function, in the shape the pass consumes.
///
/// The pass owns no CFG of its own: [`PcssaFunction`] already carries the
/// block/instruction/terminator/φ image the escape fixed point and the
/// independent verifier both read, so all three see one function image.
#[derive(Clone, Copy)]
pub struct T4Function<'a> {
    /// The function to analyse and rewrite.
    pub func: &'a PcssaFunction,
    /// Generic (pre-transform) effects per instruction. Instructions the
    /// caller did not summarise are filled in conservatively — never
    /// optimistically — by [`complete_effects`].
    pub effects: &'a HashMap<InstId, EffectSummary>,
    /// C3 proof-package `FactId`s for facts established outside this pass.
    /// Escape facts the landed analysis witnesses but this map cannot name
    /// are reported as unresolved.
    pub fact_ids: &'a HashMap<Fact, FactId>,
    /// Code-size budget, in installed promotions.
    pub max_promotions: usize,
    /// Iteration bound for nested SROA.
    pub max_rounds: usize,
}

// ---------------------------------------------------------------------------
// Sites
// ---------------------------------------------------------------------------

/// What an allocation site allocates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum T4SiteKind {
    /// `Alloc { size }` — an ordinary object.
    Object,
    /// `AllocArray { len }` — never scalar-replaced by this pass.
    Array,
}

/// One allocation site: the instruction, the value it defines, and its kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct T4Site {
    pub inst: InstId,
    pub result: ValueId,
    pub kind: T4SiteKind,
}

/// Every allocation site in `func`, in deterministic order (instruction id).
pub fn discover_t4_sites(func: &PcssaFunction) -> Vec<T4Site> {
    let results = inst_results(func);
    let mut sites = Vec::new();
    for (&inst, op) in &func.insts {
        let Some(&result) = results.get(&inst) else {
            continue;
        };
        let kind = match op {
            PcOp::Alloc { .. } => T4SiteKind::Object,
            PcOp::AllocArray { .. } => T4SiteKind::Array,
            _ => continue,
        };
        sites.push(T4Site {
            inst,
            result,
            kind,
        });
    }
    sites
}

// ---------------------------------------------------------------------------
// The flow-sensitive field state
// ---------------------------------------------------------------------------

/// What this analysis knows about one field of one tracked allocation.
///
/// The lattice is the *available-expression* one, and the ordering matters:
/// `Unknown` is the **bottom** ("no store is known to reach here"), so a
/// merge that disagrees falls back to it rather than to a guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldState {
    /// No store is known to reach this point on every path.
    Unknown,
    /// No store reaches this point on *any* path: the field reads
    /// `undefined`.
    Unwritten,
    /// Exactly one store reaches this point on every path, and it wrote this
    /// value.
    Value(ValueId),
}

impl FieldState {
    /// The meet (greatest lower bound) of two field states.
    fn meet(self, other: FieldState) -> FieldState {
        if self == other {
            self
        } else {
            // Disagreement — including `Unwritten` against `Value(_)` — is
            // "not known", never a guess.
            FieldState::Unknown
        }
    }
}

/// The flow-sensitive field state of a whole function.
///
/// Keyed by the allocation's *result value*, never by a points-to set: the
/// landed fixed point unions a container's points-to set with what it holds,
/// which is exactly what stops a nested object from ever looking like a
/// single allocation. Keeping the two apart is what makes iteration work.
struct T4Flow {
    /// Allocation result → its inline field count. The fixed domain of the
    /// dataflow: only objects whose size this analysis can read.
    domain: HashMap<ValueId, u32>,
    /// Allocation results that were stored into another object. An aliasing
    /// write through that container is outside this analysis's model, so
    /// these are killed by any op that may run user code.
    embedded: BTreeSet<ValueId>,
    /// Block → the state on exit from it.
    out_state: HashMap<BlockId, HashMap<ValueId, Vec<FieldState>>>,
    /// Load instruction → the state of the slot it reads, immediately
    /// before it.
    load_slot: HashMap<InstId, FieldState>,
    /// Edge instruction → the state immediately before it. Terminator edges
    /// use the block's exit state instead (see [`T4Flow::state_at_edge`]).
    edge_state: HashMap<InstId, HashMap<ValueId, Vec<FieldState>>>,
    /// Whether the fixed point converged inside [`T4_MAX_SWEEPS`].
    converged: bool,
    /// How many sweeps it took.
    sweeps: usize,
}

impl T4Flow {
    /// The state that reaches the observable edge `e`.
    fn state_at_edge(
        &self,
        e: &EscapeEdge,
    ) -> Option<&HashMap<ValueId, Vec<FieldState>>> {
        // A terminator has no instruction id; the landed analysis reports the
        // sentinel, and the state that reaches it is the block's exit state.
        if e.inst() == InstId(u32::MAX) {
            self.out_state.get(&e.block())
        } else {
            self.edge_state.get(&e.inst())
        }
    }

    /// The field count of a tracked allocation, when it is tracked.
    fn field_count(&self, v: ValueId) -> Option<u32> {
        self.domain.get(&v).copied()
    }
}

/// Instruction → the value it defines (`ValueDefinition::Instruction` only).
fn inst_results(func: &PcssaFunction) -> HashMap<InstId, ValueId> {
    func.value_defs
        .iter()
        .filter_map(|(&v, d)| match d {
            ValueDefinition::Instruction(i) => Some((*i, v)),
            _ => None,
        })
        .collect()
}

/// Reverse post-order over the blocks reachable from the entry.
fn t4_rpo(func: &PcssaFunction) -> Vec<BlockId> {
    let mut visited: BTreeSet<BlockId> = BTreeSet::new();
    let mut post: Vec<BlockId> = Vec::new();
    let mut work: Vec<(BlockId, usize)> = vec![(func.entry, 0)];
    visited.insert(func.entry);
    while let Some(&(node, child)) = work.last() {
        let succs: Vec<BlockId> = func
            .terminators
            .get(&node)
            .map(|t| pcssa::successors(t))
            .unwrap_or_default();
        if child < succs.len() {
            if let Some(top) = work.last_mut() {
                top.1 += 1;
            }
            let s = succs[child];
            if visited.insert(s) {
                work.push((s, 0));
            }
        } else {
            post.push(node);
            work.pop();
        }
    }
    post.reverse();
    post
}

/// Reachable predecessors of every reachable block.
fn t4_preds(func: &PcssaFunction, rpo: &[BlockId]) -> HashMap<BlockId, Vec<BlockId>> {
    let reachable: BTreeSet<BlockId> = rpo.iter().copied().collect();
    let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for &b in rpo {
        preds.entry(b).or_default();
    }
    for &b in rpo {
        let succs: Vec<BlockId> = func
            .terminators
            .get(&b)
            .map(|t| pcssa::successors(t))
            .unwrap_or_default();
        for s in succs {
            // An unreachable predecessor carries no path from the entry, so
            // ignoring it is sound.
            if reachable.contains(&s) {
                preds.entry(s).or_default().push(b);
            }
        }
    }
    preds
}

/// Meet a predecessor's exit state into the accumulator.
///
/// A key the accumulator does not carry is `Unknown` on that path, and
/// `Unknown` meets anything to `Unknown` — so a field written on only some
/// paths is never forwardable.
fn meet_into(
    acc: &mut HashMap<ValueId, Vec<FieldState>>,
    first: bool,
    src: &HashMap<ValueId, Vec<FieldState>>,
) {
    if first {
        *acc = src.clone();
        return;
    }
    let keys: Vec<ValueId> = acc.keys().copied().collect();
    for k in keys {
        let Some(cur) = acc.get(&k) else {
            continue;
        };
        let other = match src.get(&k) {
            Some(v) => v.clone(),
            // Absent on this path: the meet is `Unknown`.
            None => vec![FieldState::Unknown; cur.len()],
        };
        let merged: Vec<FieldState> = cur
            .iter()
            .zip(other.iter())
            .map(|(a, b)| a.meet(*b))
            .collect();
        acc.insert(k, merged);
    }
}

/// Apply one instruction's effect on the tracked field state.
///
/// Every arm is either the identity or a *kill*: an arm that would have to
/// guess leaves the state alone only when guessing is impossible, and kills
/// otherwise. That is what makes the composed transfer monotone and the
/// iteration convergent.
fn transfer_inst(
    state: &mut HashMap<ValueId, Vec<FieldState>>,
    op: &PcOp,
    result: Option<ValueId>,
    domain: &HashMap<ValueId, u32>,
    embedded: &BTreeSet<ValueId>,
) {
    /// Kill every field of `v`: nothing about it may be forwarded from here.
    fn kill(state: &mut HashMap<ValueId, Vec<FieldState>>, v: ValueId) {
        state.remove(&v);
    }
    /// Kill every embedded allocation: user code may reach it through the
    /// container it was stored into.
    fn kill_embedded(state: &mut HashMap<ValueId, Vec<FieldState>>, embedded: &BTreeSet<ValueId>) {
        for e in embedded {
            kill(state, *e);
        }
    }
    /// Kill every tracked value the op names as an operand.
    fn kill_operands(
        state: &mut HashMap<ValueId, Vec<FieldState>>,
        vals: &[ValueId],
        embedded: &BTreeSet<ValueId>,
    ) {
        for v in vals {
            kill(state, *v);
        }
        kill_embedded(state, embedded);
    }
    match op {
        // A fresh object starts with every field unwritten.
        PcOp::Alloc { .. } => {
            if let Some(v) = result {
                if let Some(&n) = domain.get(&v) {
                    state.insert(v, vec![FieldState::Unwritten; n as usize]);
                }
            }
        }
        PcOp::Store { addr, offset, val } => {
            if domain.contains_key(addr) {
                match slot_of_offset(*offset) {
                    Some(slot) if (slot as u32) < domain[addr] => {
                        if let Some(fields) = state.get_mut(addr) {
                            fields[slot] = FieldState::Value(*val);
                        }
                    }
                    // A store outside the fields this analysis read means the
                    // object is bigger than we thought: nothing may forward.
                    _ => kill(state, *addr),
                }
            } else if !embedded.is_empty() {
                // A store through a pointer this analysis does not track may
                // alias an embedded object.
                kill_embedded(state, embedded);
            }
        }
        // Writes this analysis does not model precisely.
        PcOp::StoreElem { arr, .. }
        | PcOp::TypedArrayStore { arr, .. }
        | PcOp::SetProp { obj: arr, .. } => {
            kill(state, *arr);
            kill_embedded(state, embedded);
        }
        // Ops that may run user code: a getter, a setter, a proxy trap, a
        // `ToPrimitive`/`valueOf`, an unmodeled op, or a call. Anything they
        // name as an operand is killed, and so is every embedded allocation.
        PcOp::Call { callee, args } => {
            let mut vals = Vec::with_capacity(args.len() + 1);
            vals.push(*callee);
            vals.extend(args.iter().copied());
            kill_operands(state, &vals, embedded);
        }
        PcOp::GetProp { obj, key } => kill_operands(state, &[*obj, *key], embedded),
        PcOp::LoadElem { arr, idx } | PcOp::TypedArrayLoad { arr, idx } => {
            kill_operands(state, &[*arr, *idx], embedded);
        }
        PcOp::TypedArrayKind { arr, .. } | PcOp::ArrayLength { arr } => {
            kill_operands(state, &[*arr], embedded);
        }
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
        | PcOp::Ge { a, b } => kill_operands(state, &[*a, *b], embedded),
        PcOp::Neg { a } => kill_operands(state, &[*a], embedded),
        PcOp::Other => kill_embedded(state, embedded),
        // Pure or pointer-moving ops: no field of a tracked object changes.
        PcOp::Const { .. }
        | PcOp::Param { .. }
        | PcOp::Load { .. }
        | PcOp::AllocArray { .. }
        | PcOp::Phi { .. }
        | PcOp::Branch { .. }
        | PcOp::Jump { .. }
        | PcOp::Return { .. }
        | PcOp::Throw { .. } => {}
    }
}

/// The state of the slot `Load { addr, offset }` reads, or `None` when the
/// address is not a tracked allocation or the offset is outside it.
fn slot_state(
    state: &HashMap<ValueId, Vec<FieldState>>,
    domain: &HashMap<ValueId, u32>,
    addr: ValueId,
    offset: i64,
) -> Option<FieldState> {
    let n = *domain.get(&addr)?;
    let slot = slot_of_offset(offset)?;
    if slot >= n as usize {
        return None;
    }
    Some(
        state
            .get(&addr)
            .and_then(|f| f.get(slot))
            .copied()
            .unwrap_or(FieldState::Unknown),
    )
}

/// Whether two block states carry the same keys and the same field states.
fn states_eq(a: &HashMap<ValueId, Vec<FieldState>>, b: &HashMap<ValueId, Vec<FieldState>>) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().all(|(k, v)| b.get(k) == Some(v))
}

/// Run the flow-sensitive field-state dataflow over `func`.
///
/// The iteration starts from the bottom (nothing known) and grows, so it
/// converges on the least fixed point. A field carries `Value(v)` at a point
/// only when *every* path from the entry to that point reaches a store of
/// `v` with no intervening kill — which is exactly the condition under which
/// a load may be replaced by `v`.
fn t4_flow(func: &PcssaFunction, res: &PcEscapeResult) -> T4Flow {
    // ---- The fixed domain: objects whose size this analysis can read. ----
    let mut domain: HashMap<ValueId, u32> = HashMap::new();
    for a in res.allocs() {
        if let PcAllocKind::Object {
            field_count: Some(n),
        } = a.kind
        {
            if (n as usize) <= SROA_MAX_FIELDS {
                domain.insert(a.result, n);
            }
        }
    }
    // ---- Allocations embedded in another object. ----
    let mut embedded: BTreeSet<ValueId> = BTreeSet::new();
    for (i, a) in res.allocs().iter().enumerate() {
        let stored = res
            .edges_of(i as u32)
            .iter()
            .any(|e| matches!(e, EscapeEdge::Store { .. }));
        if stored {
            embedded.insert(a.result);
        }
    }

    let rpo = t4_rpo(func);
    let preds = t4_preds(func, &rpo);
    let results = inst_results(func);

    // ---- The fixed point. ----
    let mut out_state: HashMap<BlockId, HashMap<ValueId, Vec<FieldState>>> = HashMap::new();
    let mut sweeps = 0usize;
    let mut converged = false;
    while sweeps < T4_MAX_SWEEPS {
        sweeps += 1;
        let mut changed = false;
        for &b in &rpo {
            let mut in_s: HashMap<ValueId, Vec<FieldState>> = HashMap::new();
            let ps = preds.get(&b).cloned().unwrap_or_default();
            let mut first = true;
            for &p in &ps {
                if let Some(o) = out_state.get(&p) {
                    meet_into(&mut in_s, first, o);
                    first = false;
                }
            }
            let mut s = in_s;
            for &inst in func.blocks.get(&b).into_iter().flatten() {
                let Some(op) = func.insts.get(&inst) else {
                    continue;
                };
                transfer_inst(
                    &mut s,
                    op,
                    results.get(&inst).copied(),
                    &domain,
                    &embedded,
                );
            }
            let same = match out_state.get(&b) {
                Some(prev) => states_eq(prev, &s),
                None => s.is_empty(),
            };
            if !same {
                changed = true;
            }
            out_state.insert(b, s);
        }
        if !changed {
            converged = true;
            break;
        }
    }

    // ---- One exact forward pass over the converged states, recording what
    //      the rewrite and the materialization maps need. ----
    let mut edge_insts: BTreeSet<InstId> = BTreeSet::new();
    for (i, _) in res.allocs().iter().enumerate() {
        for e in res.edges_of(i as u32) {
            if e.inst() != InstId(u32::MAX) {
                edge_insts.insert(e.inst());
            }
        }
    }
    let mut load_slot: HashMap<InstId, FieldState> = HashMap::new();
    let mut edge_state: HashMap<InstId, HashMap<ValueId, Vec<FieldState>>> = HashMap::new();
    let mut block_out: HashMap<BlockId, HashMap<ValueId, Vec<FieldState>>> = HashMap::new();
    for &b in &rpo {
        let mut s: HashMap<ValueId, Vec<FieldState>> = HashMap::new();
        let ps = preds.get(&b).cloned().unwrap_or_default();
        let mut first = true;
        for &p in &ps {
            if let Some(o) = block_out.get(&p) {
                meet_into(&mut s, first, o);
                first = false;
            }
        }
        for &inst in func.blocks.get(&b).into_iter().flatten() {
            let Some(op) = func.insts.get(&inst) else {
                continue;
            };
            if edge_insts.contains(&inst) {
                edge_state.insert(inst, s.clone());
            }
            if let PcOp::Load { addr, offset } = op {
                if let Some(st) = slot_state(&s, &domain, *addr, *offset) {
                    load_slot.insert(inst, st);
                }
            }
            transfer_inst(
                &mut s,
                op,
                results.get(&inst).copied(),
                &domain,
                &embedded,
            );
        }
        block_out.insert(b, s);
    }

    T4Flow {
        domain,
        embedded,
        out_state: block_out,
        load_slot,
        edge_state,
        converged,
        sweeps,
    }
}

// ---------------------------------------------------------------------------
// The plan
// ---------------------------------------------------------------------------

/// Why a site was not promoted. Every variant is a *soundness* or *budget*
/// outcome — never a missed opportunity the pass guessed at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T4DeclineReason {
    /// The allocation leaves the frame, with the BASELINE §4.4 path.
    Escapes(&'static str),
    /// Its identity is observed (`===`, a relational comparison, arithmetic).
    IdentityObserved,
    /// It is handed to a call or an unmodeled op.
    Captured,
    /// The landed SROA plan is blocked, with its reason.
    PlanBlocked(&'static str),
    /// The size is not a readable constant (an array, a computed size).
    UnreadableFieldCount,
    /// More than `SROA_MAX_FIELDS` inline fields.
    TooManyFields,
    /// A use that is not a field access, with its kind.
    NonFieldUse(&'static str),
    /// A field offset outside the object this analysis read.
    OutOfRangeSlot,
    /// A load whose reaching store is not unique.
    UnforwardableLoad,
    /// The field-state dataflow did not converge, so it proved nothing.
    AnalysisDidNotConverge,
    /// The code-size budget was exhausted.
    BudgetExceeded,
    /// The rewrite could not be built: an internal inconsistency.
    ApplyFailed,
    /// The independent verifier refused the rewrite, with the reason.
    VerifierRejected(&'static str),
    /// The site was promotable but never attempted.
    NotAttempted,
}

impl T4DeclineReason {
    /// A stable, allocation-free label for diagnostics and the report.
    pub fn label(&self) -> &'static str {
        match self {
            T4DeclineReason::Escapes(_) => "escapes",
            T4DeclineReason::IdentityObserved => "identity observed",
            T4DeclineReason::Captured => "captured by a call",
            T4DeclineReason::PlanBlocked(_) => "sroa plan blocked",
            T4DeclineReason::UnreadableFieldCount => "unreadable field count",
            T4DeclineReason::TooManyFields => "too many fields",
            T4DeclineReason::NonFieldUse(_) => "non-field use",
            T4DeclineReason::OutOfRangeSlot => "field offset out of range",
            T4DeclineReason::UnforwardableLoad => "unforwardable load",
            T4DeclineReason::AnalysisDidNotConverge => "analysis did not converge",
            T4DeclineReason::BudgetExceeded => "budget exhausted",
            T4DeclineReason::ApplyFailed => "rewrite could not be built",
            T4DeclineReason::VerifierRejected(_) => "verifier rejected",
            T4DeclineReason::NotAttempted => "not attempted",
        }
    }
}

/// One site the pass did not promote, with the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T4Declined {
    pub inst: InstId,
    pub alloc: ValueId,
    pub reason: T4DeclineReason,
}

/// The decision for one site.
#[derive(Debug, Clone, PartialEq, Eq)]
enum T4Plan {
    /// Delete the allocation and forward its fields.
    Promote { field_count: u32 },
    /// Keep it, for this reason.
    Decline(T4DeclineReason),
}

/// A stable label for how a value is used.
fn use_kind_label(kind: &UseKind) -> &'static str {
    match kind {
        UseKind::Return => "return",
        UseKind::Throw => "throw",
        UseKind::CallArg => "call argument",
        UseKind::Callee => "call target",
        UseKind::Identity => "identity observation",
        UseKind::StoredInto { .. } => "stored into another object",
        UseKind::Field { .. } => "field access",
        UseKind::Elem => "element access",
        UseKind::Length => "length read",
        UseKind::EdgeArg => "phi operand or branch condition",
    }
}

/// Every use in the function: instructions, terminators and φ operands.
fn all_uses(func: &PcssaFunction) -> Vec<(ValueId, UseKind)> {
    let mut out: Vec<(ValueId, UseKind)> = Vec::new();
    for op in func.insts.values() {
        out.extend(pcssa::uses_of(op));
    }
    for t in func.terminators.values() {
        out.extend(pcssa::terminator_uses(t));
    }
    for p in func.phis.values().flatten() {
        for v in p.operands.values() {
            out.push((*v, UseKind::EdgeArg));
        }
    }
    out
}

/// The label of the first use of `v` that is not a field access, if any.
fn non_field_use(func: &PcssaFunction, v: ValueId) -> Option<&'static str> {
    for (u, kind) in all_uses(func) {
        if u == v && !matches!(kind, UseKind::Field { .. }) {
            return Some(use_kind_label(&kind));
        }
    }
    None
}

/// Decide what to do with one allocation site.
///
/// Every condition is a *proof*, not a heuristic. The landed fixed point
/// supplies the escape lattice, the capture and identity verdicts and the
/// SROA plan; this pass adds the two things that fixed point cannot express:
/// that every use of the pointer is a field access, and that every field
/// read is forwardable.
fn t4_plan(func: &PcssaFunction, res: &PcEscapeResult, flow: &T4Flow, site: &T4Site) -> T4Plan {
    let Some(alloc) = res.alloc_of(site.result) else {
        return T4Plan::Decline(T4DeclineReason::ApplyFailed);
    };
    // A fixed point that did not converge proves nothing.
    if !flow.converged || !res.converged() {
        return T4Plan::Decline(T4DeclineReason::AnalysisDidNotConverge);
    }
    if !alloc.escape.is_no_escape() {
        let path = res
            .edges_of(res.alloc_index_of(site.result).unwrap_or(u32::MAX))
            .first()
            .map(|e| e.path())
            .unwrap_or("unknown");
        return T4Plan::Decline(T4DeclineReason::Escapes(path));
    }
    if alloc.identity_used {
        return T4Plan::Decline(T4DeclineReason::IdentityObserved);
    }
    if alloc.captured {
        return T4Plan::Decline(T4DeclineReason::Captured);
    }
    // The layout must be readable, and small enough to live in registers.
    let n = match alloc.kind {
        PcAllocKind::Object {
            field_count: Some(n),
        } => n,
        PcAllocKind::Object { field_count: None } | PcAllocKind::Array { .. } => {
            return T4Plan::Decline(T4DeclineReason::UnreadableFieldCount)
        }
    };
    if n as usize > SROA_MAX_FIELDS {
        return T4Plan::Decline(T4DeclineReason::TooManyFields);
    }
    match &alloc.sroa {
        PcSroaPlan::Object { fields } => {
            if fields.len() != n as usize || fields.len() > SROA_MAX_FIELDS {
                return T4Plan::Decline(T4DeclineReason::PlanBlocked(
                    "plan does not match the layout",
                ));
            }
        }
        PcSroaPlan::Blocked(reason) => {
            // The two forwardability rules the landed plan states coarsely
            // are re-derived path-sensitively below; everything else is a
            // structural condition this pass does not re-derive.
            if *reason != LANDED_READ_BEFORE_WRITTEN && *reason != LANDED_UNFORWARDABLE {
                return T4Plan::Decline(T4DeclineReason::PlanBlocked(reason));
            }
        }
    }
    // Every use of the pointer must be a field access this rewrite covers.
    if let Some(label) = non_field_use(func, site.result) {
        return T4Plan::Decline(T4DeclineReason::NonFieldUse(label));
    }
    // Every field access must name a slot inside the object this analysis
    // read, and every field read must be forwardable.
    let results = inst_results(func);
    for insts in func.blocks.values() {
        for &inst in insts {
            let Some(op) = func.insts.get(&inst) else {
                continue;
            };
            match op {
                PcOp::Load { addr, .. } if *addr == site.result => {
                    if results.get(&inst).is_none() {
                        return T4Plan::Decline(T4DeclineReason::ApplyFailed);
                    }
                    // The state recorded immediately before the load: a value
                    // only when every path agrees on the store that reaches
                    // it, `Unwritten` only when no store reaches it at all.
                    match flow.load_slot.get(&inst).copied() {
                        Some(FieldState::Value(_)) | Some(FieldState::Unwritten) => {}
                        Some(FieldState::Unknown) => {
                            return T4Plan::Decline(T4DeclineReason::UnforwardableLoad)
                        }
                        // No entry: the offset is outside the object, or the
                        // address is not a tracked allocation.
                        None => return T4Plan::Decline(T4DeclineReason::OutOfRangeSlot),
                    }
                }
                PcOp::Store { addr, offset, .. } if *addr == site.result => {
                    if slot_of_offset(*offset).map_or(true, |s| s >= n as usize) {
                        return T4Plan::Decline(T4DeclineReason::OutOfRangeSlot);
                    }
                }
                _ => {}
            }
        }
    }
    T4Plan::Promote { field_count: n }
}

// ---------------------------------------------------------------------------
// The rewrite
// ---------------------------------------------------------------------------

/// One built rewrite, not yet installed.
struct T4Rewrite {
    func: PcssaFunction,
    effects: HashMap<InstId, EffectSummary>,
    removed: Vec<InstId>,
    loads_forwarded: usize,
    stores_removed: usize,
}

/// Substitute into one instruction's operands.
fn rewrite_op(op: &mut PcOp, subst: &HashMap<ValueId, ValueId>) {
    fn rw(v: &mut ValueId, subst: &HashMap<ValueId, ValueId>) {
        if let Some(&to) = subst.get(v) {
            *v = to;
        }
    }
    match op {
        PcOp::Const { .. } | PcOp::Param { .. } | PcOp::Other | PcOp::Jump { .. } => {}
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
        | PcOp::Ge { a, b } => {
            rw(a, subst);
            rw(b, subst);
        }
        PcOp::Neg { a } => rw(a, subst),
        PcOp::Load { addr, .. } => rw(addr, subst),
        PcOp::Store { addr, val, .. } => {
            rw(addr, subst);
            rw(val, subst);
        }
        PcOp::Alloc { size } => rw(size, subst),
        PcOp::AllocArray { len } => rw(len, subst),
        PcOp::ArrayLength { arr } => rw(arr, subst),
        PcOp::LoadElem { arr, idx } => {
            rw(arr, subst);
            rw(idx, subst);
        }
        PcOp::StoreElem { arr, idx, val } => {
            rw(arr, subst);
            rw(idx, subst);
            rw(val, subst);
        }
        PcOp::TypedArrayKind { arr, .. } => rw(arr, subst),
        PcOp::TypedArrayLoad { arr, idx } => {
            rw(arr, subst);
            rw(idx, subst);
        }
        PcOp::TypedArrayStore { arr, idx, val } => {
            rw(arr, subst);
            rw(idx, subst);
            rw(val, subst);
        }
        PcOp::Phi { operands } => {
            for v in operands.iter_mut() {
                rw(v, subst);
            }
        }
        PcOp::Branch { cond, .. } => rw(cond, subst),
        PcOp::Return { val } => {
            if let Some(v) = val {
                rw(v, subst);
            }
        }
        PcOp::Throw { val } => rw(val, subst),
        PcOp::Call { callee, args } => {
            rw(callee, subst);
            for v in args.iter_mut() {
                rw(v, subst);
            }
        }
        PcOp::GetProp { obj, key } => {
            rw(obj, subst);
            rw(key, subst);
        }
        PcOp::SetProp { obj, key, val } => {
            rw(obj, subst);
            rw(key, subst);
            rw(val, subst);
        }
    }
}

/// Substitute into one terminator's operands.
fn rewrite_term(term: &mut Terminator, subst: &HashMap<ValueId, ValueId>) {
    fn rw(v: &mut ValueId, subst: &HashMap<ValueId, ValueId>) {
        if let Some(&to) = subst.get(v) {
            *v = to;
        }
    }
    match term {
        Terminator::Jump { .. }
        | Terminator::Unreachable
        | Terminator::TryEnter { .. } => {}
        Terminator::CondBranch { cond, .. } => rw(cond, subst),
        Terminator::Switch { disc, .. } => rw(disc, subst),
        Terminator::Return { value } => {
            if let Some(v) = value {
                rw(v, subst);
            }
        }
        Terminator::Throw { value } => rw(value, subst),
    }
}

/// Build the scalar replacement of one allocation.
///
/// `None` — meaning *keep the allocation* — on every condition this pass
/// cannot prove: an out-of-range field offset, a load whose reaching store is
/// not unique, a use of the pointer that is not a field access covered by the
/// rewrite, or a use sitting outside any block list.
fn apply_t4(
    func: &PcssaFunction,
    res: &PcEscapeResult,
    flow: &T4Flow,
    site: &T4Site,
    effects: &HashMap<InstId, EffectSummary>,
) -> Option<T4Rewrite> {
    let alloc = res.alloc_of(site.result)?;
    let n = flow.field_count(site.result)?;
    let results = inst_results(func);

    // ---- Decide the rewrite in one ordered scan. ----
    let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
    let mut drop: BTreeSet<InstId> = BTreeSet::new();
    // Loads whose field is definitely unwritten: a `Const(undefined)` is
    // inserted immediately before each of them.
    let mut anchors_pending: Vec<(BlockId, InstId)> = Vec::new();
    let mut loads_forwarded = 0usize;
    let mut stores_removed = 0usize;

    for (&b, insts) in &func.blocks {
        for &inst in insts {
            let Some(op) = func.insts.get(&inst) else {
                continue;
            };
            match op {
                PcOp::Load { addr, offset } if *addr == site.result => {
                    let slot = slot_of_offset(*offset)?;
                    if slot >= n as usize {
                        return None;
                    }
                    let r = *results.get(&inst)?;
                    match flow.load_slot.get(&inst).copied()? {
                        // The reaching store's value replaces the read.
                        FieldState::Value(v) => {
                            subst.insert(r, v);
                        }
                        // No store reaches the read: the field is
                        // `undefined`, and that is a constant, not a guess.
                        FieldState::Unwritten => anchors_pending.push((b, inst)),
                        FieldState::Unknown => return None,
                    }
                    drop.insert(inst);
                    loads_forwarded += 1;
                }
                PcOp::Store { addr, offset, .. } if *addr == site.result => {
                    let slot = slot_of_offset(*offset)?;
                    if slot >= n as usize {
                        return None;
                    }
                    drop.insert(inst);
                    stores_removed += 1;
                }
                PcOp::Alloc { .. } => {
                    if results.get(&inst) == Some(&site.result) {
                        drop.insert(inst);
                    }
                }
                _ => {}
            }
        }
    }
    if !drop.contains(&alloc.inst) {
        return None;
    }

    // ---- Every use of the pointer must be a field access this rewrite
    //      covers. Anything else — a call, a comparison, a return, a φ, a
    //      store into another object — observes the object, so nothing is
    //      promoted. ----
    for (&inst, op) in &func.insts {
        for (v, kind) in pcssa::uses_of(op) {
            if v != site.result {
                continue;
            }
            if !matches!(kind, UseKind::Field { .. }) || !drop.contains(&inst) {
                return None;
            }
        }
    }
    for t in func.terminators.values() {
        for (v, _) in pcssa::terminator_uses(t) {
            if v == site.result {
                return None;
            }
        }
    }
    for p in func.phis.values().flatten() {
        for v in p.operands.values() {
            if *v == site.result {
                return None;
            }
        }
    }

    // ---- Fresh ids for the `undefined` constants, above every existing id
    //      so nothing is shadowed. ----
    let mut next_inst = func.insts.keys().map(|i| i.0).max().map_or(0, |m| m + 1);
    let mut next_val = func
        .value_defs
        .keys()
        .map(|v| v.0)
        .max()
        .map_or(0, |m| m + 1);
    // Anchor load → the `Const(undefined)` that replaces it.
    let mut anchors: BTreeMap<InstId, (InstId, ValueId)> = BTreeMap::new();
    for (_, anchor) in anchors_pending {
        let ni = InstId(next_inst);
        let nv = ValueId(next_val);
        next_inst += 1;
        next_val += 1;
        subst.insert(*results.get(&anchor)?, nv);
        anchors.insert(anchor, (ni, nv));
    }

    // ---- Apply. Block lists are rebuilt rather than edited in place: the
    //      `Const(undefined)` takes the position of the load it replaces,
    //      which the edit-in-place form cannot express once the load is
    //      already gone. ----
    let mut out = func.clone();
    for insts in out.blocks.values_mut() {
        let mut fresh: Vec<InstId> = Vec::with_capacity(insts.len() + anchors.len());
        for &i in insts.iter() {
            if let Some(&(ni, _)) = anchors.get(&i) {
                fresh.push(ni);
            }
            if !drop.contains(&i) {
                fresh.push(i);
            }
        }
        *insts = fresh;
    }
    for i in &drop {
        out.insts.remove(i);
    }
    for (&_, &(ni, nv)) in &anchors {
        out.insts.insert(
            ni,
            PcOp::Const {
                val: PcConst::Undefined,
            },
        );
        out.value_defs.insert(nv, ValueDefinition::Instruction(ni));
    }
    out.value_defs
        .retain(|_, d| !matches!(d, ValueDefinition::Instruction(i) if drop.contains(i)));
    for op in out.insts.values_mut() {
        rewrite_op(op, &subst);
    }
    for term in out.terminators.values_mut() {
        rewrite_term(term, &subst);
    }
    for phi in out.phis.values_mut().flatten() {
        for v in phi.operands.values_mut() {
            if let Some(&to) = subst.get(v) {
                *v = to;
            }
        }
    }

    let mut after = effects.clone();
    for i in &drop {
        after.remove(i);
    }
    for (&_, &(ni, _)) in &anchors {
        after.insert(ni, EffectSummary::pure());
    }

    Some(T4Rewrite {
        func: out,
        effects: after,
        removed: drop.iter().copied().collect(),
        loads_forwarded,
        stores_removed,
    })
}

// ---------------------------------------------------------------------------
// The transform
// ---------------------------------------------------------------------------

/// One installed scalar replacement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T4Transform {
    inst: InstId,
    alloc: ValueId,
    field_count: u32,
    removed: Vec<InstId>,
    loads_forwarded: usize,
    stores_removed: usize,
}

impl T4Transform {
    fn new(site: &T4Site, field_count: u32, rw: &T4Rewrite) -> Self {
        T4Transform {
            inst: site.inst,
            alloc: site.result,
            field_count,
            removed: rw.removed.clone(),
            loads_forwarded: rw.loads_forwarded,
            stores_removed: rw.stores_removed,
        }
    }

    /// The `Alloc` instruction this rewrite deleted.
    pub fn inst(&self) -> InstId {
        self.inst
    }

    /// The allocation result value that no longer exists.
    pub fn alloc(&self) -> ValueId {
        self.alloc
    }

    /// How many inline fields the deleted object had.
    pub fn field_count(&self) -> u32 {
        self.field_count
    }

    /// How many field loads were replaced by forwarded values.
    pub fn loads_forwarded(&self) -> usize {
        self.loads_forwarded
    }

    /// How many field stores were deleted.
    pub fn stores_removed(&self) -> usize {
        self.stores_removed
    }
}

impl Transform for T4Transform {
    fn id(&self) -> TransformId {
        // The allocation's instruction id is unique per site, so it is
        // already a deterministic, collision-free transform identity.
        TransformId(self.inst.0)
    }

    fn correctness_route(&self) -> CorrectnessRoute {
        // The rewrite stands on the independent escape re-derivation
        // (`verify::escape::verify_promotion`) plus the effect refinement
        // check. Nothing here validates itself.
        CorrectnessRoute::SoundIndependentValidation
    }

    fn claimed_removed_effects(&self) -> Vec<InstId> {
        // A producer claim, never trusted: the verifier derives its own kill
        // sets from instruction semantics (A8.4).
        self.removed.clone()
    }
}

// ---------------------------------------------------------------------------
// Materialization at every observable edge
// ---------------------------------------------------------------------------

/// The reassembly map for one allocation at one observable edge.
///
/// BASELINE §4.4 requires a checked reassembly artifact at *every* return,
/// store, capture, identity and exception path. This pass derives one from its
/// own flow-sensitive field state, which is strictly more precise than the
/// landed fixed point's points-to-keyed state (a container's points-to set is
/// never polluted with what it holds, so a nested object still resolves to
/// exactly one allocation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T4Materialization {
    /// The allocation the map reassembles.
    pub alloc: ValueId,
    /// Its `Alloc` instruction.
    pub inst: InstId,
    /// The observable edge. `InstId(u32::MAX)` names a terminator edge: a
    /// terminator carries no instruction id, and the state that reaches it is
    /// the block's exit state.
    pub edge_inst: InstId,
    /// The block the edge sits in.
    pub block: BlockId,
    /// The BASELINE §4.4 path name.
    pub path: &'static str,
    /// The reassembly map, or `None` when the field state at this edge is not
    /// fully determined. A partial map is never emitted: silently dropping a
    /// field is how a reassembly loses a value.
    pub map: Option<MaterializationMap>,
    /// Whether the allocation was embedded in another object at analysis
    /// time. An aliasing write through that container is outside this
    /// analysis's model, so a future partial-escape rewrite must re-validate
    /// the map before consuming it.
    pub provisional: bool,
    /// Why no map could be derived, when none could.
    pub gap: Option<&'static str>,
}

/// Derive the reassembly map for every surviving allocation at every
/// observable edge.
///
/// A promoted allocation has no edges — that is exactly what makes it
/// promotable — so it contributes nothing, and the empty result for a fully
/// local object is the correct answer rather than a gap.
fn derive_materializations(
    res: &PcEscapeResult,
    flow: &T4Flow,
    promoted: &BTreeSet<InstId>,
) -> Vec<T4Materialization> {
    let mut out: Vec<T4Materialization> = Vec::new();
    for (idx, alloc) in res.allocs().iter().enumerate() {
        if promoted.contains(&alloc.inst) {
            continue;
        }
        let provisional = flow.embedded.contains(&alloc.result);
        for e in res.edges_of(idx as u32) {
            let mut m = T4Materialization {
                alloc: alloc.result,
                inst: alloc.inst,
                edge_inst: e.inst(),
                block: e.block(),
                path: e.path(),
                map: None,
                provisional,
                gap: None,
            };
            // The layout must be readable before any field can be named.
            let Some(n) = flow.field_count(alloc.result) else {
                m.gap = Some("unreadable field count");
                out.push(m);
                continue;
            };
            // The state that reaches the edge. A terminator edge has no
            // instruction, so the block's exit state stands in for it.
            let Some(state) = flow.state_at_edge(&e) else {
                m.gap = Some("no state recorded at the edge");
                out.push(m);
                continue;
            };
            let mut entries: Vec<(FieldId, ValueId)> = Vec::new();
            let mut gap: Option<&'static str> = None;
            let fields = state.get(&alloc.result);
            for slot in 0..n as usize {
                match fields.and_then(|f| f.get(slot)).copied() {
                    // The reaching store's value is what the field holds.
                    Some(FieldState::Value(v)) => entries.push((FieldId(slot as u32), v)),
                    // Unwritten: the consumer materializes `undefined`, so
                    // the map says so by omitting the field.
                    Some(FieldState::Unwritten) => {}
                    // Unknown, or the object is not tracked at all: the
                    // reassembly would have to guess.
                    Some(FieldState::Unknown) | None => {
                        gap = Some("field state unknown at the edge");
                        break;
                    }
                }
            }
            match gap {
                Some(g) => m.gap = Some(g),
                None => {
                    let mut virtual_objects: BTreeMap<VirtualObjId, Vec<(FieldId, ValueId)>> =
                        BTreeMap::new();
                    virtual_objects.insert(VirtualObjId(idx as u32), entries);
                    m.map = Some(MaterializationMap {
                        boundary: e.inst(),
                        virtual_objects,
                    });
                }
            }
            out.push(m);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Facts
// ---------------------------------------------------------------------------

/// Record the escape facts a rewrite relied on, and the `FactId` each one
/// serializes under.
///
/// A fact with no `FactId` cannot be written into a C3 proof package, so it
/// lands in `unresolved_facts` and the artifact must not claim it. The escape
/// families have no `FactRef` in the DPS plan vocabulary
/// ([`pcssa::to_fact_ref`] returns `None` by design), so this pass reports
/// them rather than approximating an id.
fn record_fact_refs(
    report: &mut T4PassReport,
    t: &T4Transform,
    res: &PcEscapeResult,
    ids: &HashMap<Fact, FactId>,
) {
    let mut refs: Vec<FactId> = Vec::new();
    for fact in pcssa::facts_for(res, t.alloc()) {
        report.facts_used.insert(fact.clone());
        match ids.get(&fact) {
            Some(id) => refs.push(*id),
            None => {
                report.unresolved_facts.insert(fact);
            }
        }
    }
    refs.sort_by_key(|id| id.0);
    refs.dedup();
    report.stats.fact_refs += refs.len() as u32;
    report.fact_refs.insert(t.inst(), refs);
}

// ---------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------

/// Counters for the admission gates (BASELINE §5): measured benefit, measured
/// cost, and how often the pass declined.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct T4Stats {
    /// Allocation sites discovered.
    pub sites: u32,
    /// Sites whose allocation was deleted.
    pub promoted: u32,
    /// Sites kept allocated.
    pub kept: u32,
    /// Field loads replaced by forwarded values.
    pub loads_forwarded: u32,
    /// Field stores deleted.
    pub stores_removed: u32,
    /// Instructions deleted in total (allocations, stores, loads).
    pub insts_removed: u32,
    /// Rewrite rounds the driver ran.
    pub rounds: u32,
    /// Field-state sweeps the last analysis took.
    pub sweeps: u32,
    /// Sites the code-size budget stopped.
    pub budget_exhausted: u32,
    /// Rewrites the independent verifier refused.
    pub verifier_rejected: u32,
    /// Reassembly maps derived at observable edges.
    pub materializations: u32,
    /// Edges where no complete map could be derived.
    pub materialization_gaps: u32,
    /// Maps derived for an allocation embedded in another object.
    pub provisional_maps: u32,
    /// `FactId`s recorded for the applied rewrites.
    pub fact_refs: u32,
}

/// What one run of the T4 package did.
#[derive(Debug, Clone)]
pub struct T4PassReport {
    /// Installed scalar replacements, in the order they were installed.
    pub applied: Vec<T4Transform>,
    /// Sites left allocated, each with its reason.
    pub declined: Vec<T4Declined>,
    /// C3 proof-package `FactId`s per promoted allocation site.
    pub fact_refs: BTreeMap<InstId, Vec<FactId>>,
    /// Grammar facts the rewrites relied on.
    pub facts_used: HashSet<Fact>,
    /// Relied-on facts with no `FactId` — the artifact must not claim them.
    pub unresolved_facts: HashSet<Fact>,
    /// Reassembly maps for every surviving allocation, at every edge.
    pub materializations: Vec<T4Materialization>,
    /// The rewritten function.
    pub func_after: PcssaFunction,
    /// Effect map after every applied rewrite.
    pub effects_after: HashMap<InstId, EffectSummary>,
    /// Counters for the admission gates.
    pub stats: T4Stats,
}

impl T4PassReport {
    /// An empty report for a function with no sites.
    fn empty(func: &PcssaFunction) -> Self {
        T4PassReport {
            applied: Vec::new(),
            declined: Vec::new(),
            fact_refs: BTreeMap::new(),
            facts_used: HashSet::new(),
            unresolved_facts: HashSet::new(),
            materializations: Vec::new(),
            func_after: func.clone(),
            effects_after: HashMap::new(),
            stats: T4Stats::default(),
        }
    }

    /// True when every discovered site is accounted for exactly once:
    /// promoted or declined. A `false` result means the pass silently dropped
    /// a site — a bug, and one the independent replay re-derives.
    pub fn covers_every_site(&self, sites: &[T4Site]) -> bool {
        let mut seen: BTreeSet<InstId> = BTreeSet::new();
        for t in &self.applied {
            if !seen.insert(t.inst()) {
                return false; // double-handled
            }
        }
        for d in &self.declined {
            if !seen.insert(d.inst) {
                return false; // double-handled
            }
        }
        seen.len() == sites.len() && sites.iter().all(|s| seen.contains(&s.inst))
    }

    /// The installed rewrite for `inst`, if any.
    pub fn transform_for(&self, inst: InstId) -> Option<&T4Transform> {
        self.applied.iter().find(|t| t.inst() == inst)
    }
}

/// A stable label for a verifier refusal, so a decline reason never has to
/// allocate.
fn verifier_reject_label(e: &vescape::PromotionError) -> &'static str {
    match e {
        vescape::PromotionError::NewAllocation { .. } => "new allocation",
        vescape::PromotionError::UndefinedUse { .. } => "undefined use",
        vescape::PromotionError::UseNotDominated { .. } => "use not dominated",
        vescape::PromotionError::DeletedEscapingAllocation { .. } => {
            "deleted allocation still escapes"
        }
        vescape::PromotionError::NothingPromoted => "nothing promoted",
    }
}

// ---------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------

/// Fill in the effect summaries the caller did not supply.
///
/// An instruction with no recorded summary is *unknown*, and unknown is
/// treated as "may do anything" — never as "does nothing". The refinement
/// check only rejects an effect a rewrite *gains*, so a conservative `top`
/// entry can never license anything; it can only make the check stricter.
/// Leaving the hole empty instead would let an unsummarised instruction pass
/// unchecked, which is the optimistic direction.
fn complete_effects(
    func: &PcssaFunction,
    effects: &HashMap<InstId, EffectSummary>,
) -> HashMap<InstId, EffectSummary> {
    let mut out = effects.clone();
    for &inst in func.insts.keys() {
        out.entry(inst).or_insert_with(unknown_effects);
    }
    out
}

/// The "may do anything" summary: every flag set, both location sets `top`.
fn unknown_effects() -> EffectSummary {
    EffectSummary {
        reads: LocationSet::top(),
        writes: LocationSet::top(),
        may_call_user_code: true,
        may_call_host: true,
        may_reenter: true,
        may_throw: true,
        may_allocate: true,
        may_safepoint: true,
        may_suspend: true,
        may_access_shared_memory: true,
        atomic_ordering: None,
        // DORADD Phase 1a: no footprint computed for the "may do anything"
        // summary — the fail-closed unknown default.
        footprint: crate::ir::pcssa::effects::Footprint::unknown(),
    }
}

/// Run the T4 escape / SROA package over one admitted PC-SSA function.
///
/// The driver is an iteration, not a single scan, because nested SROA is
/// realized by re-analysis rather than by group promotion: promoting the
/// outer object deletes the store that held the inner pointer, and the inner
/// object then has no escape path left and becomes promotable on its own.
/// Every step is independently verified before it is installed, and a step
/// that fails any check leaves the function exactly as it was.
///
/// Deterministic: sites are visited in instruction-id order, so the report's
/// vectors and the rewritten function are reproducible.
pub fn run_t4_pass(f: &T4Function, verifier: &mut IndependentVerifier) -> T4PassReport {
    let sites = discover_t4_sites(f.func);
    let mut report = T4PassReport::empty(f.func);
    report.stats.sites = sites.len() as u32;

    let mut current_func = f.func.clone();
    // Unsummarised instructions enter at `top`, never at `pure`: an unknown
    // effect must not be able to license a rewrite.
    let mut current_effects = complete_effects(f.func, f.effects);
    let mut promoted: BTreeSet<InstId> = BTreeSet::new();
    let mut declined: BTreeMap<InstId, T4DeclineReason> = BTreeMap::new();

    // ---- The iteration. One promotion per round, then re-analyse, so the
    //      next decision always sees the function as it now stands. ----
    let mut rounds = 0usize;
    loop {
        rounds += 1;
        if rounds > f.max_rounds {
            break;
        }
        let res = pcssa::analyze(&current_func);
        let flow = t4_flow(&current_func, &res);
        report.stats.sweeps = flow.sweeps as u32;

        let mut installed = false;
        for site in &sites {
            if promoted.contains(&site.inst) || declined.contains_key(&site.inst) {
                continue;
            }
            // Code-size budget: past it the site stays allocated,
            // deterministically in instruction order.
            if promoted.len() >= f.max_promotions {
                report.stats.budget_exhausted += 1;
                declined.insert(site.inst, T4DeclineReason::BudgetExceeded);
                continue;
            }
            let T4Plan::Promote { field_count } = t4_plan(&current_func, &res, &flow, site) else {
                // The plan itself declined; the reason is recorded below in
                // the final classification pass, which re-derives it from the
                // same analysis.
                continue;
            };
            let Some(rw) = apply_t4(&current_func, &res, &flow, site, &current_effects) else {
                declined.insert(site.inst, T4DeclineReason::ApplyFailed);
                continue;
            };
            let t = T4Transform::new(site, field_count, &rw);
            // 1. The effect refinement check: an instruction present in both
            //    maps may not gain effects.
            if let Err(_e) =
                validate_transformation(verifier, &t, &current_effects, &rw.effects, None)
            {
                report.stats.verifier_rejected += 1;
                declined.insert(
                    site.inst,
                    T4DeclineReason::VerifierRejected("effect refinement"),
                );
                continue;
            }
            // 2. The independent escape re-derivation: no new allocation, no
            //    use that is undefined or undominated, and every deleted
            //    allocation re-proven non-escaping.
            match vescape::verify_promotion(&current_func, &rw.func) {
                Ok(_) => {
                    current_func = rw.func;
                    current_effects = rw.effects;
                    promoted.insert(site.inst);
                    report.stats.promoted += 1;
                    report.stats.loads_forwarded += t.loads_forwarded() as u32;
                    report.stats.stores_removed += t.stores_removed() as u32;
                    report.stats.insts_removed += t.removed.len() as u32;
                    // The facts this rewrite relied on, recorded from the
                    // analysis that *licensed* it. Recording them from the
                    // final analysis instead would find nothing: the
                    // allocation is gone from the function by then, so
                    // `facts_for` would return an empty list and the report
                    // would claim no proof at all.
                    record_fact_refs(&mut report, &t, &res, f.fact_ids);
                    report.applied.push(t);
                    installed = true;
                    // Re-analyse before the next decision: the function the
                    // next site is judged against is the one just installed.
                    break;
                }
                Err(e) => {
                    report.stats.verifier_rejected += 1;
                    declined.insert(
                        site.inst,
                        T4DeclineReason::VerifierRejected(verifier_reject_label(&e)),
                    );
                }
            }
        }
        if !installed {
            break;
        }
    }
    report.stats.rounds = rounds.min(f.max_rounds) as u32;

    // ---- The final analysis: it classifies every site the iteration left
    //      undecided, and it derives the reassembly maps. ----
    let res = pcssa::analyze(&current_func);
    let flow = t4_flow(&current_func, &res);
    report.stats.sweeps = flow.sweeps as u32;

    for site in &sites {
        if promoted.contains(&site.inst) || declined.contains_key(&site.inst) {
            continue;
        }
        let reason = match t4_plan(&current_func, &res, &flow, site) {
            // Promotable, but the iteration ran out of rounds or budget
            // before reaching it. Keeping the allocation is always sound.
            T4Plan::Promote { .. } => {
                if promoted.len() >= f.max_promotions {
                    report.stats.budget_exhausted += 1;
                    T4DeclineReason::BudgetExceeded
                } else {
                    T4DeclineReason::NotAttempted
                }
            }
            T4Plan::Decline(reason) => reason,
        };
        declined.insert(site.inst, reason);
    }
    for site in &sites {
        if promoted.contains(&site.inst) {
            continue;
        }
        let reason = declined
            .get(&site.inst)
            .cloned()
            .unwrap_or(T4DeclineReason::NotAttempted);
        report.stats.kept += 1;
        report.declined.push(T4Declined {
            inst: site.inst,
            alloc: site.result,
            reason,
        });
    }

    // ---- Facts, then the reassembly maps. ----
    //
    // The fact refs were recorded per rewrite, from the analysis that
    // licensed it (see the loop above). Re-deriving them here from the final
    // analysis would silently drop them, because a promoted allocation no
    // longer exists in `current_func`.
    let maps = derive_materializations(&res, &flow, &promoted);
    for m in &maps {
        if m.map.is_some() {
            report.stats.materializations += 1;
            if m.provisional {
                report.stats.provisional_maps += 1;
            }
        } else {
            report.stats.materialization_gaps += 1;
        }
    }
    report.materializations = maps;

    report.func_after = current_func;
    report.effects_after = current_effects;
    report
}