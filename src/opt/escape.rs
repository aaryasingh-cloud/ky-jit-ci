//! Escape analysis — Readme Part 6.1, pass 4 (`F = Lift ∘ Transfer ∘ Meet`).
//!
//! Every `AllocObject` / `AllocArray` in a function is classified as one of
//! three escape states. The answer decides whether the backend may replace the
//! heap allocation with a stack `alloca`, and then break the object apart into
//! registers (SROA). That is the "near-zero GC" enabler: an object that never
//! leaves its frame is never a GC root, so fewer heap objects means smaller GC
//! pauses (Readme Part 10).
//!
//! # The lattice `E`
//!
//! ```text
//!          HeapEscape   ⊤   reaches the heap: stored into a global, returned,
//!              ▲              captured by a closure, stored into another heap
//!              │              object, or handed to a call that may retain it
//!          ArgEscape        passed to a call; the callee may retain it, so this
//!              ▲              frame may not stack-allocate it
//!              │
//!          NoEscape    ⊥   provably dies with the frame
//! ```
//!
//! The order is `NoEscape ⊑ ArgEscape ⊑ HeapEscape`, so `join` is `max`, `meet`
//! is `min`, and the lattice has height 2 (three elements). `NoEscape` is the
//! only state that licenses a stack allocation, so every rule below *raises* a
//! state and never lowers one: this is a "may escape" analysis, and it is sound
//! exactly when no allocation is left at `NoEscape` by accident. A wrong
//! `NoEscape` is a use-after-return — a SIGSEGV — so the default for anything
//! unproven is `HeapEscape`.
//!
//! # The dataflow
//!
//! VRegs are block-local: a block's parameters occupy `0..np` and its ops
//! `np..np+len`, so an operand named by an op in block `B` always denotes a
//! value local to `B`. That makes the transfer function purely local and makes
//! the only cross-block fact the *edge argument*, which is what the meet
//! consumes.
//!
//! The state at a program point is, per value, `(escape, pts)`:
//!
//! * `escape` — the lattice element above.
//! * `pts` — the set of allocations this value may point to. `pts` is what
//!   routes an escape fact to the right allocation when a pointer crosses a
//!   block boundary under a *different* VReg number, and it is what makes the
//!   analysis transitive: storing `inner` into `outer` adds `inner` to
//!   `outer`'s `pts`, so a later sink on `outer` raises `inner` too.
//!
//! The fixed-point operator is `F = Lift ∘ Transfer ∘ Meet`:
//!
//! * **Meet** — `IN[B] = ⊔_{P ∈ preds(B)} OUT[P]`, joined through each edge's
//!   arguments. Because the property is "may escape", the meet is the lattice
//!   *join*: a fact holding on one incoming path is enough. The entry block's
//!   parameters are function parameters, whose provenance belongs to the
//!   caller, so they enter at `HeapEscape`.
//! * **Transfer** — one ordered walk of `B`'s ops applying the rules below.
//!   Every rule is monotone in the incoming state.
//! * **Lift** — the function-wide answer for allocation `A` is
//!   `⊔_B (state of A at OUT[B])`, the least upper bound of what every program
//!   point believes.
//!
//! # Why one traversal reaches the fixed point
//!
//! Blocks are visited in reverse post-order, which is a topological order for
//! every acyclic path, so a single sweep carries each fact from its definition
//! to every use that follows it. Only a back edge can be visited before its
//! source, and a back edge can only *raise* a state, so each sweep after the
//! first is bounded by the lattice height (2) per loop nest. Measured on this
//! tree's functions the count is 2 sweeps for loop-free code — the first
//! computes the answer, the second confirms it — and 2–3 for code with loops.
//! The iteration is a genuine fixed point (it stops only when a whole sweep
//! changes nothing) and it is guarded: if it has not converged after
//! `MAX_SWEEPS` sweeps the answer degrades to "every allocation is
//! `HeapEscape`", which is always sound.
//!
//! # SROA
//!
//! `NoEscape` licenses an `alloca`; SROA goes further and removes the object
//! entirely by giving each field its own register. That is only sound when
//! every access to the object is at a statically-known offset inside it, so
//! `SroaPlan` records either the per-field register plan or the first reason
//! the object cannot be decomposed. The plan is computed for every allocation,
//! including the ones it blocks, so the wiring step can report why.
//!
//! [`promote`] is the rewrite that acts on the plan: for every `NoEscape`
//! allocation with an unblocked plan it deletes the `AllocObject`/`AllocArray`
//! op and gives each slot its own VReg, rewriting every use (see the "SROA
//! promotion" section below). The backend then consumes the already-promoted
//! IR; the alloca path stays as the fallback for the allocations the plan
//! blocked.

use std::collections::HashMap;

use crate::ir::types::{ElemKind, Type};
use crate::region::{ArenaVec, Region};
use crate::ssa::braun::{Block, BId, FId, Function, Op, ShapeId, VReg};

/// How many fields an object may have and still be broken into registers.
/// A tuning knob: each promoted field costs one register for the object's
/// whole live range, so the threshold is deliberately small.
pub const SROA_MAX_FIELDS: usize = 4;

/// How many elements an array may have and still be broken into registers.
pub const SROA_MAX_ELEMS: usize = 8;

/// SROA tuning configuration. Allows adjusting field/element limits without
/// recompiling, via environment variables `JX_SROA_MAX_FIELDS` and
/// `JX_SROA_MAX_ELEMS`. Defaults match the compile-time constants above.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SroaConfig {
    pub max_fields: usize,
    pub max_elems: usize,
}

impl Default for SroaConfig {
    fn default() -> Self {
        Self {
            max_fields: std::env::var("JX_SROA_MAX_FIELDS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(SROA_MAX_FIELDS),
            max_elems: std::env::var("JX_SROA_MAX_ELEMS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(SROA_MAX_ELEMS),
        }
    }
}

impl SroaConfig {
    /// Create a config with explicit values (for testing).
    pub fn new(max_fields: usize, max_elems: usize) -> Self {
        Self { max_fields, max_elems }
    }
}

/// A defensive cap on the number of fixed-point sweeps. The monotone quantity
/// the iteration raises — `Σ (escape rank + |pts|)` over every value — bounds
/// the productive sweeps at `ops × (2 + allocations)`, which is far above this
/// for any real function. Hitting the cap is therefore not a normal outcome;
/// it degrades to the all-`HeapEscape` answer rather than looping.
const MAX_SWEEPS: usize = 64;

/// The escape lattice `E` (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EscapeState {
    /// The allocation provably dies with its frame: stack-allocate it.
    NoEscape = 0,
    /// The allocation is passed to a call. The callee may retain it, so this
    /// frame may not stack-allocate it, but it does not follow that the object
    /// reaches the heap.
    ArgEscape = 1,
    /// The allocation reaches the heap (or somewhere this analysis cannot see).
    HeapEscape = 2,
}

impl EscapeState {
    /// The lattice join. Because the order is by declaration, this is `max`.
    pub fn join(self, other: EscapeState) -> EscapeState {
        if self >= other {
            self
        } else {
            other
        }
    }

    /// Whether this state licenses replacing the allocation with an `alloca`.
    pub fn is_stack_allocatable(self) -> bool {
        matches!(self, EscapeState::NoEscape)
    }
}

impl std::fmt::Display for EscapeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            EscapeState::NoEscape => "NoEscape",
            EscapeState::ArgEscape => "ArgEscape",
            EscapeState::HeapEscape => "HeapEscape",
        };
        f.write_str(s)
    }
}

/// What an allocation site allocates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllocKind {
    /// `AllocObject { shape, field_count }` — `field_count` inline fields,
    /// field `i` at byte offset `8 + 8*i` (the 8-byte header holds the shape
    /// id, the flags and the count).
    Object {
        shape: ShapeId,
        field_count: u32,
    },
    /// `AllocArray { elem_kind, length }` — `length` elements at byte offset
    /// `8 + 8*i`. `length` is `Some(n)` only when the length operand is a
    /// `ConstInt` in the same block, which is what a stack allocation and SROA
    /// both need.
    Array {
        elem_kind: ElemKind,
        length: Option<i64>,
    },
}

/// One field of an object promoted to its own register.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SroaField {
    /// Byte offset inside the object: `8 + 8*i`.
    pub offset: u32,
    /// The type the field is loaded with, or `JxValue` when it is never read.
    pub ty: Type,
    /// Whether any `Store` writes this field.
    pub ever_stored: bool,
    /// Whether any `Load` reads this field.
    pub ever_loaded: bool,
}

/// The SROA verdict for one allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SroaPlan {
    /// The object can be deleted: each field lives in its own register.
    Object { fields: Vec<SroaField> },
    /// The array can be deleted: each element lives in its own register.
    Array { length: usize, elem_ty: Type },
    /// It cannot, and this is the first reason why.
    Blocked(&'static str),
}

/// One allocation site and its verdicts.
#[derive(Debug, Clone)]
pub struct AllocInfo {
    /// The VReg the `AllocObject`/`AllocArray` defines, in its own block.
    pub vreg: VReg,
    /// The block the allocation site lives in.
    pub block: BId,
    /// What it allocates.
    pub kind: AllocKind,
    /// The escape state the fixed point converged on.
    pub escape: EscapeState,
    /// Whether the object can be broken into registers, and how.
    pub sroa: SroaPlan,
}

impl AllocInfo {
    /// The number of inline fields (objects) or `None` (arrays).
    pub fn field_count(&self) -> Option<u32> {
        match self.kind {
            AllocKind::Object { field_count, .. } => Some(field_count),
            AllocKind::Array { .. } => None,
        }
    }
}

/// Which callees may let a pointer argument escape.
///
/// The default — no entry for a callee — is "may retain", which is what makes
/// an argument `ArgEscape`. An entry saying the callee does *not* retain any
/// pointer argument lets such an argument stay wherever it was, which is the
/// interprocedural refinement this pass deliberately leaves to its caller:
/// building the summary is a separate analysis, and a wrong entry here is a
/// use-after-return.
#[derive(Debug, Clone, Default)]
pub struct CalleeSummary {
    retains: HashMap<FId, bool>,
}

impl CalleeSummary {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record whether callee `fid` may let a pointer argument escape.
    pub fn set_retains(&mut self, fid: FId, retains: bool) {
        self.retains.insert(fid, retains);
    }

    /// Whether `fid` may retain a pointer argument. Unknown callees retain.
    fn retains_args(&self, fid: FId) -> bool {
        self.retains.get(&fid).copied().unwrap_or(true)
    }
}

/// The result of [`analyze`].
pub struct EscapeResult {
    /// Every allocation site, in discovery order (reverse post-order over
    /// blocks, then op order inside a block) — deterministic.
    allocs: Vec<AllocInfo>,
    /// `(block, vreg)` of an allocation site → its index in `allocs`.
    site: HashMap<(BId, VReg), u32>,
    /// Block id → index in `func.blocks`.
    index: HashMap<BId, usize>,
    /// Each block's `OUT` state, indexed by block index and then by VReg.
    outs: Vec<Vec<ValueState>>,
    /// How many sweeps the fixed point took.
    sweeps: usize,
    /// Whether it converged inside `MAX_SWEEPS`. `false` means every
    /// allocation was forced to `HeapEscape`.
    converged: bool,
}

impl EscapeResult {
    /// Every allocation site and its verdicts.
    pub fn allocs(&self) -> &[AllocInfo] {
        &self.allocs
    }

    /// The allocation defined at `(block, vreg)`, if there is one.
    pub fn alloc_at(&self, block: BId, vreg: VReg) -> Option<&AllocInfo> {
        let i = *self.site.get(&(block, vreg))?;
        self.allocs.get(i as usize)
    }

    /// The index (into [`EscapeResult::allocs`]) of the allocation defined at
    /// `(block, vreg)`, if there is one. `promote` keys its candidate set on
    /// this index.
    pub fn alloc_index_at(&self, block: BId, vreg: VReg) -> Option<u32> {
        self.site.get(&(block, vreg)).copied()
    }

    /// The escape state of the value `vreg` at the end of `block`.
    pub fn escape_of(&self, block: BId, vreg: VReg) -> EscapeState {
        self.state(block, vreg)
            .map(|v| v.escape)
            .unwrap_or(EscapeState::HeapEscape)
    }

    /// The allocations the value `vreg` may point to at the end of `block`,
    /// as indices into [`EscapeResult::allocs`].
    pub fn points_to(&self, block: BId, vreg: VReg) -> &[u32] {
        self.state(block, vreg).map(|v| v.pts.as_slice()).unwrap_or(&[])
    }

    /// How many fixed-point sweeps ran.
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// Whether the fixed point converged inside `MAX_SWEEPS`.
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// How many allocations are stack-allocatable.
    pub fn no_escape_count(&self) -> usize {
        self.count(EscapeState::NoEscape)
    }

    /// How many allocations are `ArgEscape`.
    pub fn arg_escape_count(&self) -> usize {
        self.count(EscapeState::ArgEscape)
    }

    /// How many allocations reach the heap.
    pub fn heap_escape_count(&self) -> usize {
        self.count(EscapeState::HeapEscape)
    }

    fn count(&self, want: EscapeState) -> usize {
        self.allocs.iter().filter(|a| a.escape == want).count()
    }

    fn state(&self, block: BId, vreg: VReg) -> Option<&ValueState> {
        let bi = *self.index.get(&block)?;
        self.outs.get(bi)?.get(vreg.0 as usize)
    }
}

/// Classify every allocation in `func`. Pure analysis: the IR is not mutated.
///
/// Deterministic — blocks are visited in a reverse post-order computed from the
/// CFG, and every set operation is a sorted union — and total: it never panics
/// and never fails, because an unanalysable situation resolves to
/// `HeapEscape`.
pub fn analyze(func: &Function) -> EscapeResult {
    analyze_with(func, &CalleeSummary::new(), SroaConfig::default())
}

/// [`analyze`], with a callee summary that can refine `ArgEscape` to
/// `NoEscape` for callees proven not to retain pointer arguments.
pub fn analyze_with(func: &Function, summary: &CalleeSummary, sroa_config: SroaConfig) -> EscapeResult {
    let index = block_index(func);
    let rpo = rpo_order(func, &index);
    let entry_idx = index.get(&func.entry).copied().unwrap_or(0);

    let mut allocs: Vec<AllocInfo> = Vec::new();
    let mut site: HashMap<(BId, VReg), u32> = HashMap::new();
    let mut glob: Vec<EscapeState> = Vec::new();
    let mut outs: Vec<Vec<ValueState>> = vec![Vec::new(); func.blocks.len()];

    let mut sweeps = 0usize;
    let mut converged = false;
    while sweeps < MAX_SWEEPS {
        sweeps += 1;
        let mut changed = false;
        for &bi in &rpo {
            let inn = meet(func, &index, bi, entry_idx, &outs);
            let (out, glob_changed) =
                transfer(func, bi, inn, &mut glob, &mut allocs, &mut site, summary);
            if outs[bi] != out {
                outs[bi] = out;
                changed = true;
            }
            if glob_changed {
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }

    // Soundness net: a fixed point that did not converge inside the cap is not
    // an answer, so every allocation is forced to the top of the lattice.
    if !converged {
        for a in allocs.iter_mut() {
            a.escape = EscapeState::HeapEscape;
        }
    } else {
        for (i, a) in allocs.iter_mut().enumerate() {
            a.escape = glob.get(i).copied().unwrap_or(EscapeState::HeapEscape);
        }
    }

    // SROA is a classification over the converged states, not a second
    // dataflow: one scan of the ops, asking of each use whether it is a
    // statically-known field access. Constant indices are read through a
    // per-function constant map, so an index the lowering carried across a
    // bounds-check block as a parameter still counts.
    let cmap = const_map(func);
    for i in 0..allocs.len() {
        let plan = sroa_plan(func, &outs, &cmap, i as u32, &allocs[i], sroa_config);
        allocs[i].sroa = plan;
    }

    EscapeResult {
        allocs,
        site,
        index,
        outs,
        sweeps,
        converged,
    }
}

// ---------------------------------------------------------------------------
// The meet
// ---------------------------------------------------------------------------

/// `IN[B] = ⊔_{P ∈ preds(B)} OUT[P]`, joined through each edge's arguments.
///
/// A predecessor whose `OUT` has not been computed yet (a back edge on the
/// first sweep) contributes nothing; the next sweep picks its facts up. The
/// entry block's parameters are the function's parameters, which arrive from
/// the caller and so enter at `HeapEscape`.
fn meet(
    func: &Function,
    index: &HashMap<BId, usize>,
    bi: usize,
    entry_idx: usize,
    outs: &[Vec<ValueState>],
) -> Vec<ValueState> {
    let blocks = func.blocks.as_slice();
    let block = match blocks.get(bi) {
        Some(b) => b,
        None => return Vec::new(),
    };
    let np = block.params.len();
    let mut inn: Vec<ValueState> = vec![ValueState::bottom(); np];
    if bi == entry_idx {
        for v in inn.iter_mut() {
            v.escape = EscapeState::HeapEscape;
        }
    }
    // Walk only this block's predecessors (maintained by the builder), not
    // every block in the function: the all-blocks scan made each sweep
    // O(blocks²) with an allocation per edge, which dominated compile time
    // on loop-heavy functions. `for_each_edge` visits exactly the edges
    // `edges_of` would have collected for those predecessors.
    for &pred in &block.predecessors {
        let Some(&pi) = index.get(&pred) else { continue };
        let out = match outs.get(pi) {
            Some(o) => o,
            None => continue,
        };
        for_each_edge(&blocks[pi], |target, args| {
            if target != block.id {
                return;
            }
            for (i, a) in args.iter().enumerate() {
                if i >= np {
                    break;
                }
                if let Some(sv) = out.get(a.0 as usize) {
                    inn[i].escape = inn[i].escape.join(sv.escape);
                    union_into(&mut inn[i].pts, &sv.pts);
                }
            }
        });
    }
    inn
}

/// The `(target, args)` pairs a block's terminators carry.
fn edges_of(block: &Block) -> Vec<(BId, &[VReg])> {
    let mut out = Vec::new();
    for op in block.ops.as_slice() {
        match op {
            Op::Branch {
                then,
                then_args,
                else_,
                else_args,
                ..
            } => {
                out.push((*then, then_args.as_slice()));
                out.push((*else_, else_args.as_slice()));
            }
            Op::Jump { target, args } => out.push((*target, args.as_slice())),
            _ => {}
        }
    }
    out
}

/// Call `f` once per `(target, args)` edge `block`'s terminator carries —
/// exactly the pairs [`edges_of`] collects, but without allocating a `Vec`
/// per call. The hot analyses (`meet`, `const_map`, `rebuild`) walk every
/// predecessor edge once per sweep, so the allocating version made the
/// fixed point O(blocks²) with a heap allocation per edge per sweep.
fn for_each_edge(block: &Block, mut f: impl FnMut(BId, &[VReg])) {
    for op in block.ops.as_slice() {
        match op {
            Op::Branch {
                then,
                then_args,
                else_,
                else_args,
                ..
            } => {
                f(*then, then_args.as_slice());
                f(*else_, else_args.as_slice());
            }
            Op::Jump { target, args } => f(*target, args.as_slice()),
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// The transfer function
// ---------------------------------------------------------------------------

/// One ordered walk of block `bi`'s ops. Returns the block's `OUT` state and
/// whether any *global* allocation state was raised (which is what forces
/// another sweep).
fn transfer(
    func: &Function,
    bi: usize,
    inn: Vec<ValueState>,
    glob: &mut Vec<EscapeState>,
    allocs: &mut Vec<AllocInfo>,
    site: &mut HashMap<(BId, VReg), u32>,
    summary: &CalleeSummary,
) -> (Vec<ValueState>, bool) {
    let blocks = func.blocks.as_slice();
    let block = match blocks.get(bi) {
        Some(b) => b,
        None => return (Vec::new(), false),
    };
    let np = block.params.len();
    let mut out = inn;
    out.resize(np + block.ops.len(), ValueState::bottom());
    let mut glob_changed = false;

    for (i, op) in block.ops.as_slice().iter().enumerate() {
        let r = VReg(np as u32 + i as u32);
        match op {
            // ---- A fresh allocation starts at the bottom of the lattice. ----
            Op::AllocObject { shape, field_count } => {
                let a = register(
                    site,
                    allocs,
                    glob,
                    block.id,
                    r,
                    AllocKind::Object {
                        shape: *shape,
                        field_count: *field_count,
                    },
                );
                set(&mut out, r, EscapeState::NoEscape, vec![a]);
            }
            Op::AllocArray { elem_kind, length } => {
                let a = register(
                    site,
                    allocs,
                    glob,
                    block.id,
                    r,
                    AllocKind::Array {
                        elem_kind: *elem_kind,
                        length: const_int_in(block, *length),
                    },
                );
                set(&mut out, r, EscapeState::NoEscape, vec![a]);
            }

            // ---- Sinks: the value leaves this frame. ----
            Op::Return { value } => {
                if sink(&mut out, glob, *value, EscapeState::HeapEscape) {
                    glob_changed = true;
                }
            }
            Op::Call { callee, args } | Op::TailCall { callee, args } => {
                // A callee we cannot prove innocent may retain the argument,
                // which is exactly `ArgEscape`.
                let retains = match callee_fid(block, *callee) {
                    Some(fid) => summary.retains_args(fid),
                    None => true,
                };
                if retains {
                    for a in args {
                        if sink(&mut out, glob, *a, EscapeState::ArgEscape) {
                            glob_changed = true;
                        }
                    }
                }
                // The call's result comes from the callee: opaque.
                set(&mut out, r, EscapeState::HeapEscape, Vec::new());
            }

            // ---- A store makes the container point at the value's targets,
            //      and hands them the container's escape state. ----
            Op::Store {
                object,
                value,
                offset,
                ..
            }
            | Op::StoreElem {
                object,
                value,
                offset,
                ..
            } => {
                let vpts = out
                    .get(value.0 as usize)
                    .map(|v| v.pts.clone())
                    .unwrap_or_default();
                if let Some(o) = out.get_mut(object.0 as usize) {
                    union_into(&mut o.pts, &vpts);
                }
                // The container's escape state, or `HeapEscape` when the
                // container is not a value this analysis can see through (an
                // unknown pointer, or a scalar used where an object belongs).
                let container = match out.get(object.0 as usize) {
                    Some(v) if !v.pts.is_empty() => v.escape,
                    Some(v) if v.escape != EscapeState::NoEscape => v.escape,
                    _ => EscapeState::HeapEscape,
                };
                for &a in &vpts {
                    if raise(glob, a as usize, container) {
                        glob_changed = true;
                    }
                }
                // A store into a *global* slot is a store into the heap. The
                // `GlobalBase` result is already `HeapEscape`, so the rule
                // above covers it; nothing else is needed here.
                let _ = offset;
            }
            // A store through a dynamic scope or a proxy is a store into an
            // object this analysis cannot see.
            Op::WithScopeSet { value, .. } | Op::ProxySet { value, .. } => {
                if sink(&mut out, glob, *value, EscapeState::HeapEscape) {
                    glob_changed = true;
                }
            }

            // ---- Opaque results: a pointer this analysis cannot trace. ----
            Op::Load { .. } | Op::LoadElem { .. } | Op::GlobalBase | Op::FuncAddr { .. }
            | Op::ProxyCreate { .. } | Op::ProxyGet { .. } | Op::ProxyHas { .. }
            | Op::ProxyDelete { .. } | Op::ProxyOwnKeys { .. }
            | Op::ProxyGetPrototypeOf { .. } | Op::ProxySetPrototypeOf { .. }
            | Op::ProxyIsExtensible { .. } | Op::ProxyPreventExtensions { .. }
            | Op::ProxyApply { .. } | Op::ProxyConstruct { .. }
            | Op::WithScopeGet { .. } => {
                set(&mut out, r, EscapeState::HeapEscape, Vec::new());
            }

            // ---- Scalars: not pointers to any allocation. ----
            Op::ConstInt { .. } | Op::ConstFloat { .. } | Op::ConstBool { .. }
            | Op::ConstNull | Op::ConstUndefined | Op::ConstString { .. }
            | Op::I32Add { .. } | Op::I32Sub { .. } | Op::I32Mul { .. }
            | Op::I32Div { .. } | Op::I32Mod { .. } | Op::CheckedI32Add { .. }
            | Op::CheckedI32Sub { .. } | Op::CheckedI32Mul { .. } | Op::F64Add { .. }
            | Op::F64Sub { .. } | Op::F64Mul { .. } | Op::F64Div { .. }
            | Op::F64Mod { .. }
            | Op::I32ToF64 { .. } | Op::F64ToI32 { .. } | Op::I32Eq { .. }
            | Op::I32Ne { .. } | Op::I32Lt { .. } | Op::I32Le { .. } | Op::I32Gt { .. }
            | Op::I32Ge { .. } | Op::F64Eq { .. } | Op::F64Lt { .. } | Op::F64Le { .. }
            | Op::ArrayLength { .. } => {
                set(&mut out, r, EscapeState::NoEscape, Vec::new());
            }

            // ---- Everything else either defines no value anyone reads (a
            //      terminator, a guard, a trap) or is an op added later; the
            //      `HeapEscape` default `set` leaves behind is the safe answer
            //      for a value nobody has classified. ----
            _ => set(&mut out, r, EscapeState::HeapEscape, Vec::new()),
        }
    }
    (out, glob_changed)
}

/// Raise allocation `a` to at least `level`. Returns whether it changed.
fn raise(glob: &mut [EscapeState], a: usize, level: EscapeState) -> bool {
    match glob.get_mut(a) {
        Some(slot) => {
            let joined = slot.join(level);
            if joined != *slot {
                *slot = joined;
                true
            } else {
                false
            }
        }
        None => false,
    }
}

/// Raise the value `v` and every allocation it may point to to at least
/// `level`. Returns whether any global state changed.
fn sink(out: &mut [ValueState], glob: &mut [EscapeState], v: VReg, level: EscapeState) -> bool {
    let mut changed = false;
    if let Some(vs) = out.get_mut(v.0 as usize) {
        vs.escape = vs.escape.join(level);
        for &a in &vs.pts {
            if raise(glob, a as usize, level) {
                changed = true;
            }
        }
    }
    changed
}

fn set(out: &mut [ValueState], r: VReg, escape: EscapeState, pts: Vec<u32>) {
    if let Some(v) = out.get_mut(r.0 as usize) {
        v.escape = escape;
        v.pts = pts;
    }
}

/// Register an allocation site the first time the transfer sees it, and return
/// its index. Later sweeps find it in `site` and reuse the index, so the
/// numbering is a function of the IR alone.
fn register(
    site: &mut HashMap<(BId, VReg), u32>,
    allocs: &mut Vec<AllocInfo>,
    glob: &mut Vec<EscapeState>,
    block: BId,
    vreg: VReg,
    kind: AllocKind,
) -> u32 {
    if let Some(&i) = site.get(&(block, vreg)) {
        return i;
    }
    let i = allocs.len() as u32;
    allocs.push(AllocInfo {
        vreg,
        block,
        kind,
        escape: EscapeState::NoEscape,
        sroa: SroaPlan::Blocked("not analysed"),
    });
    glob.push(EscapeState::NoEscape);
    site.insert((block, vreg), i);
    i
}

/// Whether `v` is the `GlobalBase` result of this block — the pointer to the
/// program's shared global-variable area, which is the heap as far as this
/// analysis is concerned.
fn is_global_base(block: &Block, v: VReg) -> bool {
    let np = block.params.len() as u32;
    if v.0 < np {
        return false;
    }
    matches!(
        block.ops.as_slice().get((v.0 - np) as usize),
        Some(Op::GlobalBase)
    )
}

/// The `FId` a `Call`'s callee operand names, when it is a direct
/// `FuncAddr` in the same block. Anything else — a block parameter holding a
/// closure, a value read from memory — is unknown.
fn callee_fid(block: &Block, v: VReg) -> Option<FId> {
    let np = block.params.len() as u32;
    if v.0 < np {
        return None;
    }
    match block.ops.as_slice().get((v.0 - np) as usize) {
        Some(Op::FuncAddr { fid }) => Some(*fid),
        _ => None,
    }
}

/// The integer a VReg is a constant of, when it is a `ConstInt` defined in the
/// same block. A block parameter or a computed value is not a constant.
fn const_int_in(block: &Block, v: VReg) -> Option<i64> {
    let np = block.params.len() as u32;
    if v.0 < np {
        return None;
    }
    match block.ops.as_slice().get((v.0 - np) as usize) {
        Some(Op::ConstInt { value, .. }) => Some(*value as i64),
        _ => None,
    }
}

/// Join of two three-valued constant facts: `None` is "unknown", `Some(None)`
/// is "known non-constant", `Some(Some(c))` is the constant `c`.
fn join_const(a: Option<Option<i64>>, b: Option<Option<i64>>) -> Option<Option<i64>> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(None), _) | (_, Some(None)) => Some(None),
        (Some(Some(c)), Some(Some(d))) if c == d => Some(Some(c)),
        (Some(Some(_)), Some(Some(_))) => Some(None),
    }
}

/// Per-block compile-time constants: `map[bi][v.0]` is `Some(c)` when `v` is
/// provably the constant `c` inside block `bi` — a `ConstInt` op, or a block
/// parameter that every predecessor feeds with the same constant. The lowering
/// carries a constant element index across a bounds-check block as a
/// parameter, so recognising it needs this propagation, not just a same-block
/// `ConstInt` lookup. Monotone (values only move up the lattice), so the
/// fixed point converges; anything still unknown after the cap is reported as
/// non-constant, which is always the sound answer.
fn const_map(func: &Function) -> Vec<Vec<Option<i64>>> {
    let blocks = func.blocks.as_slice();
    let n = blocks.len();
    let mut index: HashMap<BId, usize> = HashMap::with_capacity(n);
    for (i, b) in blocks.iter().enumerate() {
        index.insert(b.id, i);
    }
    let mut map: Vec<Vec<Option<Option<i64>>>> = Vec::with_capacity(n);
    for b in blocks {
        let np = b.params.len();
        // Ops default to "known non-constant" — only a `ConstInt` is a
        // constant — while parameters start "unknown" and are resolved by
        // the sweep below. Mixing the two up would let a computed value be
        // absorbed as unknown and a loop index read as its entry constant.
        let mut m = vec![Some(None); np + b.ops.len()];
        for pos in 0..np {
            m[pos] = None;
        }
        for (oi, op) in b.ops.as_slice().iter().enumerate() {
            if let Op::ConstInt { value, .. } = op {
                m[np + oi] = Some(Some(*value as i64));
            }
        }
        map.push(m);
    }
    let rpo = rpo_order(func, &index);
    for _ in 0..8 {
        let mut changed = false;
        for &bi in &rpo {
            let b = &blocks[bi];
            let np = b.params.len();
            for pos in 0..np {
                let mut acc: Option<Option<i64>> = None;
                let mut any = false;
                // Only this block's predecessors can feed it: iterating them
                // (instead of scanning every block) keeps each sweep O(edges)
                // rather than O(blocks²) with an allocation per edge.
                for &pred in &b.predecessors {
                    let Some(&pi) = index.get(&pred) else { continue };
                    for_each_edge(&blocks[pi], |target, args| {
                        if target != b.id {
                            return;
                        }
                        any = true;
                        // Keep the three-valued fact: flattening here would
                        // turn "known non-constant" into "unknown", and a
                        // loop-carried index (const on the entry edge, a
                        // computed value on the back edge) would then be read
                        // as the entry constant.
                        let av = match args.get(pos) {
                            // One flatten: an out-of-range reference is
                            // "unknown", an in-range one keeps its three-valued
                            // fact.
                            Some(&a) => map[pi].get(a.0 as usize).copied().flatten(),
                            None => Some(None),
                        };
                        acc = join_const(acc, av);
                    });
                }
                let new = if any { acc } else { None };
                if map[bi][pos] != new {
                    map[bi][pos] = new;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    map.into_iter()
        .map(|m| m.into_iter().map(|x| x.flatten()).collect())
        .collect()
}

/// The constant `v` is inside block `bi`, per a [`const_map`].
fn cmap_get(map: &[Vec<Option<i64>>], bi: usize, v: VReg) -> Option<i64> {
    map.get(bi)?.get(v.0 as usize).copied().flatten()
}

// ---------------------------------------------------------------------------
// SROA
// ---------------------------------------------------------------------------

/// How one operand of one op uses a value.
#[derive(Debug, Clone, Copy)]
enum UseKind {
    /// The `object` operand of a `Load`/`Store` at a constant offset.
    Field { offset: u32, store: bool },
    /// The `object` operand of a `LoadElem`/`StoreElem`.
    Elem,
    /// The `array` operand of an `ArrayLength`.
    Length,
    /// The `value` operand of a `Store`/`StoreElem`: this allocation is itself
    /// stored into another object.
    StoredInto,
    /// An edge argument: the value crosses into another block, whose own uses
    /// are classified there.
    EdgeArg,
    /// `GuardShape`: deletable when the value can only be this allocation and
    /// the guard names its shape — the guard then always passes, because a
    /// promoted object has no header left to disagree with.
    GuardShape(ShapeId),
    /// `GuardElemKind`: same, for an array's element kind.
    GuardElemKind(ElemKind),
    /// `GuardNotNull`/`GuardNotUndefined`: a promoted allocation is a real
    /// object, so the guard always passes.
    GuardNotNullish,
    /// Anything else.
    Opaque(&'static str),
}

/// The SROA verdict for allocation `alloc_idx`.
///
/// The scan is over the *converged* states, so `pts` already reflects every
/// path a pointer to this allocation can take. Any use that is not a
/// statically-known field access blocks the promotion, because a promoted
/// object has no header and no address to take.
fn sroa_plan(
    func: &Function,
    outs: &[Vec<ValueState>],
    cmap: &[Vec<Option<i64>>],
    alloc_idx: u32,
    alloc: &AllocInfo,
    sroa_config: SroaConfig,
) -> SroaPlan {
    let blocks = func.blocks.as_slice();
    let mut fields: Vec<SroaField> = match alloc.kind {
        AllocKind::Object { field_count, .. } => (0..field_count)
            .map(|i| SroaField {
                offset: 8 + 8 * i,
                ty: Type::JxValue,
                ever_stored: false,
                ever_loaded: false,
            })
            .collect(),
        AllocKind::Array { .. } => Vec::new(),
    };
    // The constant element indices an array is accessed at, and the type they
    // are loaded with.
    let mut elem_indices: Vec<i64> = Vec::new();
    let mut elem_ty: Option<Type> = None;

    for (bi, block) in blocks.iter().enumerate() {
        let out = match outs.get(bi) {
            Some(o) => o,
            None => continue,
        };
        for op in block.ops.as_slice() {
            for (v, kind) in uses_of(op) {
                let points_here = match out.get(v.0 as usize) {
                    Some(vs) => vs.pts.contains(&alloc_idx),
                    None => false,
                };
                if !points_here {
                    continue;
                }
                match kind {
                    UseKind::Field { offset, store } => {
                        // A store whose container is the globals area is a
                        // store into the heap, whatever offset it names.
                        if is_global_base(block, v) {
                            return SroaPlan::Blocked("stored into a global");
                        }
                        // Fields start after the 8-byte header and are 8 bytes
                        // each, so the offset names the slot directly.
                        if offset < 8 || offset % 8 != 0 {
                            return SroaPlan::Blocked("accessed at the object header");
                        }
                        let slot = ((offset - 8) / 8) as usize;
                        match alloc.kind {
                            // An array literal stores its elements with plain
                            // `Store`s at constant offsets, so for an array the
                            // offset names an element exactly as a constant
                            // index does.
                            AllocKind::Array { .. } => {
                                let i = slot as i64;
                                if !elem_indices.contains(&i) {
                                    elem_indices.push(i);
                                }
                                if let Op::Store { ty, .. } | Op::Load { ty, .. } = op {
                                    if elem_ty.is_none() {
                                        elem_ty = Some(ty.clone());
                                    }
                                }
                            }
                            AllocKind::Object { .. } => {
                                let Some(f) = fields.get_mut(slot) else {
                                    return SroaPlan::Blocked("field offset outside the object");
                                };
                                if store {
                                    f.ever_stored = true;
                                    if let Op::Store { ty, .. } | Op::StoreElem { ty, .. } = op {
                                        if !f.ever_loaded {
                                            f.ty = ty.clone();
                                        }
                                    }
                                } else {
                                    f.ever_loaded = true;
                                    if let Op::Load { ty, .. } | Op::LoadElem { ty, .. } = op {
                                        f.ty = ty.clone();
                                    }
                                }
                            }
                        }
                    }
                    UseKind::Elem => {
                        // The element's index must be a compile-time constant
                        // for the element to get a register of its own.
                        let (index, offset, ty) = match op {
                            Op::LoadElem { index, offset, ty, .. }
                            | Op::StoreElem { index, offset, ty, .. } => {
                                (*index, *offset, Some(ty.clone()))
                            }
                            _ => continue,
                        };
                        if offset != 8 {
                            return SroaPlan::Blocked("element base offset is not the header size");
                        }
                        match cmap_get(cmap, bi, index) {
                            Some(i) if i >= 0 => {
                                if !elem_indices.contains(&i) {
                                    elem_indices.push(i);
                                }
                                if let Some(t) = ty {
                                    if elem_ty.is_none() {
                                        elem_ty = Some(t);
                                    }
                                }
                            }
                            _ => return SroaPlan::Blocked("variable element index"),
                        }
                    }
                    UseKind::Length => match alloc.kind {
                        // An array whose length is a compile-time constant can
                        // answer `ArrayLength` with that constant once promoted.
                        AllocKind::Array { length: Some(_), .. } => {}
                        _ => return SroaPlan::Blocked("array length is read"),
                    },
                    UseKind::GuardShape(gshape) => {
                        // Deletable only when this allocation is the value's
                        // one possible target and the guard names its shape.
                        let pts = out.get(v.0 as usize).map(|vs| vs.pts.as_slice()).unwrap_or(&[]);
                        if pts != [alloc_idx] {
                            return SroaPlan::Blocked("shape-guarded merge");
                        }
                        match alloc.kind {
                            AllocKind::Object { shape, .. } if shape == gshape => {}
                            _ => return SroaPlan::Blocked("shape guard does not match the allocation"),
                        }
                    }
                    UseKind::GuardElemKind(gkind) => {
                        let pts = out.get(v.0 as usize).map(|vs| vs.pts.as_slice()).unwrap_or(&[]);
                        if pts != [alloc_idx] {
                            return SroaPlan::Blocked("element-kind-guarded merge");
                        }
                        match alloc.kind {
                            AllocKind::Array { elem_kind, .. } if elem_kind == gkind => {}
                            _ => {
                                return SroaPlan::Blocked(
                                    "element-kind guard does not match the allocation",
                                )
                            }
                        }
                    }
                    UseKind::GuardNotNullish => {
                        // Whether every allocation the value may point to is
                        // promoted is a cross-allocation question `promote`'s
                        // pruning answers; here there is nothing to block on.
                    }
                    UseKind::StoredInto => {
                        return SroaPlan::Blocked("stored into another object")
                    }
                    UseKind::EdgeArg => {}
                    UseKind::Opaque(why) => return SroaPlan::Blocked(why),
                }
            }
        }
    }

    match alloc.kind {
        AllocKind::Object { field_count, .. } => {
            if field_count as usize > sroa_config.max_fields {
                return SroaPlan::Blocked("too many fields");
            }
            SroaPlan::Object { fields }
        }
        AllocKind::Array { length, .. } => {
            let Some(n) = length else {
                return SroaPlan::Blocked("array length is not a compile-time constant");
            };
            if n < 0 || n as usize > sroa_config.max_elems {
                return SroaPlan::Blocked("too many elements");
            }
            // Every element the array is accessed at must be inside it.
            if elem_indices.iter().any(|&i| i >= n) {
                return SroaPlan::Blocked("element index outside the array");
            }
            SroaPlan::Array {
                length: n as usize,
                elem_ty: elem_ty.unwrap_or(Type::JxValue),
            }
        }
    }
}

/// The `(operand, role)` pairs of one op. Ops that cannot name a pointer to an
/// allocation fall through to [`operand_vregs`], which is exhaustive, so a new
/// `Op` variant can never silently lose its uses.
fn uses_of(op: &Op) -> Vec<(VReg, UseKind)> {
    match op {
        Op::Load { object, offset, .. } => {
            vec![(*object, UseKind::Field { offset: *offset, store: false })]
        }
        Op::Store {
            object,
            value,
            offset,
            ..
        } => vec![
            (*object, UseKind::Field { offset: *offset, store: true }),
            (*value, UseKind::StoredInto),
        ],
        Op::LoadElem { object, .. } => vec![(*object, UseKind::Elem)],
        Op::StoreElem { object, value, .. } => {
            vec![(*object, UseKind::Elem), (*value, UseKind::StoredInto)]
        }
        Op::ArrayLength { array } => vec![(*array, UseKind::Length)],
        Op::Return { value } => vec![(*value, UseKind::Opaque("returned"))],
        Op::Call { callee, args } | Op::TailCall { callee, args } => {
            let mut v = vec![(*callee, UseKind::Opaque("called"))];
            v.extend(args.iter().map(|a| (*a, UseKind::Opaque("passed to a call"))));
            v
        }
        Op::Print { value } | Op::PrintF64 { value } | Op::PrintStr { value } => {
            vec![(*value, UseKind::Opaque("printed"))]
        }
        Op::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            let mut v = vec![(*cond, UseKind::Opaque("used as a condition"))];
            v.extend(then_args.iter().map(|a| (*a, UseKind::EdgeArg)));
            v.extend(else_args.iter().map(|a| (*a, UseKind::EdgeArg)));
            v
        }
        Op::Jump { args, .. } => args.iter().map(|a| (*a, UseKind::EdgeArg)).collect(),
        Op::GuardShape { value, shape, .. } => vec![(*value, UseKind::GuardShape(*shape))],
        Op::GuardElemKind { value, kind, .. } => vec![(*value, UseKind::GuardElemKind(*kind))],
        Op::GuardNotNull { value, .. } | Op::GuardNotUndefined { value, .. } => {
            vec![(*value, UseKind::GuardNotNullish)]
        }
        Op::GuardType { value, .. } => vec![(*value, UseKind::Opaque("guarded"))],
        Op::WithScopeEnter { object } => vec![(*object, UseKind::Opaque("entered as a scope"))],
        Op::WithScopeSet { value, .. } | Op::ProxySet { value, .. } => {
            vec![(*value, UseKind::Opaque("stored through a dynamic path"))]
        }
        other => operand_vregs(other)
            .into_iter()
            .map(|v| (v, UseKind::Opaque("opaque use")))
            .collect(),
    }
}

/// Every VReg an op reads. Exhaustive on purpose: a new `Op` variant must be
/// classified here or the compiler rejects the file, which is what keeps the
/// SROA scan from silently missing a use.
fn operand_vregs(op: &Op) -> Vec<VReg> {
    match op {
        Op::ConstInt { .. }
        | Op::ConstFloat { .. }
        | Op::ConstBool { .. }
        | Op::ConstNull
        | Op::ConstUndefined
        | Op::ConstString { .. }
        | Op::GlobalBase
        | Op::AllocObject { .. }
        | Op::FuncAddr { .. }
        | Op::WithScopeExit
        | Op::Trap { .. }
        | Op::Deopt { .. } => Vec::new(),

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
        | Op::F64Le { left, right } => vec![*left, *right],

        Op::I32ToF64 { value }
        | Op::F64ToI32 { value }
        | Op::I32Wrap { value }
        | Op::I32ShlImm { value, .. }
        | Op::I32SarImm { value, .. }
        | Op::I32ShrUImm { value, .. }
        | Op::ArrayLength { array: value } => vec![*value],

        Op::GuardType { value, .. }
        | Op::GuardShape { value, .. }
        | Op::GuardElemKind { value, .. }
        | Op::GuardNotNull { value, .. }
        | Op::GuardNotUndefined { value, .. }
        | Op::Load { object: value, .. }
        | Op::Print { value }
        | Op::PrintF64 { value }
        | Op::PrintStr { value }
        | Op::Return { value }
        | Op::OsrEntry { frame: value }
        | Op::OsrExit { frame: value }
        | Op::WithScopeEnter { object: value }
        | Op::WithScopeGet { name: value }
        | Op::ProtoMutate { object: value }
        | Op::ProxyCreate { target: value, .. }
        | Op::ProxyGet { proxy: value, .. }
        | Op::ProxyHas { proxy: value, .. }
        | Op::ProxyDelete { proxy: value, .. }
        | Op::ProxyOwnKeys { proxy: value }
        | Op::ProxyGetPrototypeOf { proxy: value }
        | Op::ProxyIsExtensible { proxy: value }
        | Op::ProxyPreventExtensions { proxy: value }
        | Op::ProxyApply { proxy: value, .. }
        | Op::ProxyConstruct { proxy: value, .. }
        | Op::AllocArray { length: value, .. } => vec![*value],

        Op::Store {
            object,
            offset: _,
            value,
            ..
        }
        | Op::WithScopeSet {
            name: object,
            value,
        } => vec![*object, *value],

        Op::LoadElem {
            object,
            index,
            offset: _,
            ..
        } => vec![*object, *index],

        Op::StoreElem {
            object,
            index,
            offset: _,
            value,
            ..
        } => vec![*object, *index, *value],

        Op::GuardBounds { index, length, .. } => vec![*index, *length],

        Op::Jump { args, .. } => args.clone(),

        Op::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            let mut v = vec![*cond];
            v.extend_from_slice(then_args);
            v.extend_from_slice(else_args);
            v
        }

        Op::Call { callee, args } | Op::TailCall { callee, args } => {
            let mut v = vec![*callee];
            v.extend_from_slice(args);
            v
        }

        Op::ProxySet {
            proxy,
            key,
            value,
            receiver,
        } => vec![*proxy, *key, *value, *receiver],

        Op::ProxySetPrototypeOf { proto, .. } => vec![*proto],
    }
}

// ---------------------------------------------------------------------------
// SROA promotion — the IR rewrite that deletes the object
// ---------------------------------------------------------------------------
//
// `analyze` only classifies; `promote` rewrites. For every allocation the
// fixed point proved `NoEscape` and whose `SroaPlan` is unblocked, the object
// VReg is replaced by one VReg per slot (field or element):
//
//   * the `AllocObject`/`AllocArray` op is replaced by one constant op per
//     slot, initialised to zero — the same value the bump heap's zeroed
//     reserve hands back for a slot that is never written;
//   * a `Load`/`LoadElem` of a slot is deleted and its result VReg is aliased
//     to the slot's current VReg;
//   * a `Store`/`StoreElem` into a slot is deleted and the slot's current VReg
//     becomes the stored value;
//   * an `ArrayLength` becomes the constant length;
//   * an object crossing a block edge as an argument becomes `n` arguments and
//     the target's parameter list grows by `n - 1`, because a promoted object
//     has no address left to pass.
//
// A slot's "current VReg" is tracked per block while that block is rebuilt: it
// starts as the block's (expanded) parameters, or as the initialising
// constants when the allocation is defined in the block, and every store
// updates it — exactly the role the object's memory played. Soundness rests on
// the plan (any use that is not a statically-known slot access, an edge
// argument, or a length read blocks the promotion) plus two checks the plan
// cannot make: every value that may point at a promoted allocation must point
// *only* at promoted allocations of one signature (a merge of a promoted and
// an unpromoted object cannot be decomposed), and a block parameter that
// receives a promoted allocation from one predecessor must receive one from
// every predecessor. Anything doubtful keeps the alloca.

/// The promotion signature of one allocation: how many registers it becomes
/// and the type each register carries.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SroaSig {
    n: usize,
    slot_tys: Vec<Type>,
}

/// Rewrite `func` so that every promotable allocation is gone: its fields live
/// in registers. Returns a fresh `Function` (allocated in `func`'s own region);
/// when nothing can be promoted — or the rewrite would not re-validate — the
/// result is a faithful copy, so the caller can always install it.
///
/// Pure IR rewrite: deterministic, total, and never panics. A wrong promotion
/// is a wrong answer, so every doubt falls back to the copy (the alloca path
/// in the backend then serves the allocation).
pub fn promote(func: &Function, result: &EscapeResult) -> Function {
    // The new blocks are allocated in the same region the function's own
    // blocks live in (the region outlives the function by construction).
    let region: &mut Region = unsafe { &mut *func.blocks.region_ptr() };

    // Constant indices the lowering carried across blocks as parameters.
    let cmap = const_map(func);

    // Soundness net: a fixed point that did not converge proves nothing.
    if !result.converged() {
        return rebuild(func, result, &cmap, &HashMap::new(), region);
    }
    // OSR re-establishes `rbp` mid-function; the backend refuses those
    // functions on the alloca path too, so leave them alone here.
    let has_osr = func.blocks.as_slice().iter().any(|b| {
        b.ops
            .as_slice()
            .iter()
            .any(|o| matches!(o, Op::OsrEntry { .. } | Op::OsrExit { .. }))
    });
    if has_osr {
        return rebuild(func, result, &cmap, &HashMap::new(), region);
    }

    // Candidate set: `NoEscape` + an unblocked plan + per-slot types that are
    // representable in a register (no 4-byte access, no mixed float/integer
    // representation of one slot).
    let mut cand: HashMap<u32, SroaSig> = HashMap::new();
    for (i, a) in result.allocs().iter().enumerate() {
        if a.escape != EscapeState::NoEscape {
            continue;
        }
        let (n, defaults): (usize, Vec<Type>) = match &a.sroa {
            SroaPlan::Object { fields } => {
                let n = fields.len();
                if Some(n as u32) != a.field_count() {
                    continue;
                }
                (n, fields.iter().map(|f| f.ty.clone()).collect())
            }
            SroaPlan::Array { length, elem_ty } => {
                (*length, vec![elem_ty.clone(); *length])
            }
            SroaPlan::Blocked(_) => continue,
        };
        match slot_types(func, result, &cmap, i as u32, n, &defaults) {
            Some(slot_tys) => {
                cand.insert(i as u32, SroaSig { n, slot_tys });
            }
            None => continue,
        }
    }
    if cand.is_empty() {
        return rebuild(func, result, &cmap, &cand, region);
    }

    // Fixpoint: drop every candidate that some use makes unrewritable, until
    // the set is stable. Each pass only shrinks the set, so this terminates.
    loop {
        let before = cand.len();
        prune(func, result, &mut cand);
        if cand.len() == before || cand.is_empty() {
            break;
        }
    }

    let out = rebuild(func, result, &cmap, &cand, region);
    // The whole function must re-validate; if it does not, keep the copy.
    if validate_function(&out) {
        out
    } else {
        rebuild(func, result, &cmap, &HashMap::new(), region)
    }
}

/// Per-slot register types of a candidate allocation, or `None` when some
/// access makes promotion unsound: a 4-byte (`U32`) access would read only
/// half a slot on the heap path, and a slot whose loads and stores disagree
/// on floatness would change register file.
fn slot_types(
    func: &Function,
    result: &EscapeResult,
    cmap: &[Vec<Option<i64>>],
    alloc_idx: u32,
    n: usize,
    defaults: &[Type],
) -> Option<Vec<Type>> {
    let blocks = func.blocks.as_slice();
    let mut loads: Vec<Vec<Type>> = vec![Vec::new(); n];
    let mut store_tys: Vec<Vec<Type>> = vec![Vec::new(); n];
    let mut store_vals: Vec<Vec<Type>> = vec![Vec::new(); n];
    for (bi, block) in blocks.iter().enumerate() {
        for op in block.ops.as_slice() {
            for (v, kind) in uses_of(op) {
                if !result.points_to(block.id, v).contains(&alloc_idx) {
                    continue;
                }
                match kind {
                    UseKind::Field { offset, store } => {
                        if offset < 8 || offset % 8 != 0 {
                            return None;
                        }
                        let slot = ((offset - 8) / 8) as usize;
                        if slot >= n {
                            return None;
                        }
                        if store {
                            if let Op::Store { ty, value, .. } = op {
                                if matches!(ty, Type::U32 { .. }) {
                                    return None;
                                }
                                store_tys[slot].push(ty.clone());
                                store_vals[slot].push(vreg_type(func, bi, *value)?);
                            }
                        } else if let Op::Load { ty, .. } = op {
                            if matches!(ty, Type::U32 { .. }) {
                                return None;
                            }
                            loads[slot].push(ty.clone());
                        }
                    }
                    UseKind::Elem => {
                        let (index, store, ty, value) = match op {
                            Op::LoadElem { index, ty, .. } => (*index, false, ty.clone(), None),
                            Op::StoreElem { index, ty, value, .. } => {
                                (*index, true, ty.clone(), Some(*value))
                            }
                            _ => continue,
                        };
                        if matches!(ty, Type::U32 { .. }) {
                            return None;
                        }
                        let i = cmap_get(cmap, bi, index)?;
                        if i < 0 || i as usize >= n {
                            return None;
                        }
                        let slot = i as usize;
                        if store {
                            store_tys[slot].push(ty);
                            store_vals[slot].push(vreg_type(func, bi, value.unwrap())?);
                        } else {
                            loads[slot].push(ty);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut out = Vec::with_capacity(n);
    for slot in 0..n {
        let lf: Vec<bool> = loads[slot].iter().map(is_f64_ty).collect();
        let sf: Vec<bool> = store_vals[slot].iter().map(is_f64_ty).collect();
        if lf.windows(2).any(|w| w[0] != w[1]) || sf.windows(2).any(|w| w[0] != w[1]) {
            return None;
        }
        if let (Some(&a), Some(&b)) = (lf.first(), sf.first()) {
            if a != b {
                return None;
            }
        }
        let ty = loads[slot]
            .first()
            .or_else(|| store_vals[slot].first())
            .cloned()
            .or_else(|| defaults.get(slot).cloned())
            .unwrap_or(Type::JxValue);
        out.push(ty);
    }
    Some(out)
}

/// Whether `ty` lives in the xmm register file.
fn is_f64_ty(ty: &Type) -> bool {
    matches!(ty, Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64)
}

/// The static type of `v` inside block `bi`: a parameter's, or the defining
/// op's result type.
fn vreg_type(func: &Function, bi: usize, v: VReg) -> Option<Type> {
    let b = func.blocks.as_slice().get(bi)?;
    let np = b.params.len();
    let idx = v.0 as usize;
    if idx < np {
        Some(b.params[idx].1.clone())
    } else {
        b.ops
            .as_slice()
            .get(idx - np)
            .and_then(crate::backend::x86_64::op_result_type)
    }
}

/// The candidate allocations `v` may point to at the end of `block`.
fn cand_hits(result: &EscapeResult, block: BId, v: VReg, cand: &HashMap<u32, SroaSig>) -> Vec<u32> {
    result
        .points_to(block, v)
        .iter()
        .copied()
        .filter(|a| cand.contains_key(a))
        .collect()
}

/// One pruning pass over the candidate set: remove every candidate that some
/// use makes unrewritable.
fn prune(func: &Function, result: &EscapeResult, cand: &mut HashMap<u32, SroaSig>) {
    let blocks = func.blocks.as_slice();

    // Rule 1 — per use: a value that may point at a candidate must point only
    // at candidates, and all of them must share one signature (a merge of two
    // differently-shaped promoted objects cannot become one parameter list).
    for block in blocks {
        for op in block.ops.as_slice() {
            for (v, kind) in uses_of(op) {
                let pts = result.points_to(block.id, v);
                let hit: Vec<u32> = pts
                    .iter()
                    .copied()
                    .filter(|a| cand.contains_key(a))
                    .collect();
                if hit.is_empty() {
                    continue;
                }
                match kind {
                    UseKind::Field { .. }
                    | UseKind::Elem
                    | UseKind::Length
                    | UseKind::EdgeArg
                    | UseKind::GuardShape(_)
                    | UseKind::GuardElemKind(_)
                    | UseKind::GuardNotNullish => {
                        let all_cand = pts.iter().all(|a| cand.contains_key(a));
                        let sigs: Vec<&SroaSig> =
                            pts.iter().filter_map(|a| cand.get(a)).collect();
                        let same =
                            sigs.len() == pts.len() && sigs.windows(2).all(|w| w[0] == w[1]);
                        if !all_cand || !same {
                            for a in hit {
                                cand.remove(&a);
                            }
                        }
                    }
                    UseKind::StoredInto | UseKind::Opaque(_) => {
                        for a in hit {
                            cand.remove(&a);
                        }
                    }
                }
            }
        }
    }

    // Rule 2 — per block-parameter position: if any predecessor hands a
    // candidate to this position, every predecessor must hand a candidate of
    // the same signature (otherwise the edge arguments cannot expand
    // uniformly).
    let mut pred_index: HashMap<BId, usize> = HashMap::with_capacity(blocks.len());
    for (i, b) in blocks.iter().enumerate() {
        pred_index.insert(b.id, i);
    }
    for t in blocks {
        for pos in 0..t.params.len() {
            let mut group: Vec<u32> = Vec::new();
            let mut any = false;
            let mut all_ok = true;
            // Only `t`'s predecessors can hand it an argument: iterating them
            // keeps this O(edges) instead of O(blocks²) per parameter position.
            for &pred in &t.predecessors {
                let Some(&pi) = pred_index.get(&pred) else { continue };
                for_each_edge(&blocks[pi], |target, args| {
                    if target != t.id {
                        return;
                    }
                    match args.get(pos) {
                        Some(&arg) => {
                            let pts = result.points_to(pred, arg);
                            let hit: Vec<u32> = pts
                                .iter()
                                .copied()
                                .filter(|a| cand.contains_key(a))
                                .collect();
                            if !hit.is_empty() {
                                any = true;
                                for a in hit {
                                    if !group.contains(&a) {
                                        group.push(a);
                                    }
                                }
                            }
                            if pts.is_empty() || pts.iter().any(|a| !cand.contains_key(a)) {
                                all_ok = false;
                            }
                        }
                        None => all_ok = false,
                    }
                });
            }
            if !any {
                continue;
            }
            let sigs: Vec<&SroaSig> = group.iter().filter_map(|a| cand.get(a)).collect();
            let same = all_ok && sigs.len() == group.len() && sigs.windows(2).all(|w| w[0] == w[1]);
            if !same {
                for a in group {
                    cand.remove(&a);
                }
            }
        }
    }
}

/// Rebuild `func` with the allocations in `cand` promoted to registers. With
/// an empty `cand` this is a faithful copy.
fn rebuild(
    func: &Function,
    result: &EscapeResult,
    cmap: &[Vec<Option<i64>>],
    cand: &HashMap<u32, SroaSig>,
    region: &mut Region,
) -> Function {
    let blocks = func.blocks.as_slice();
    let n = blocks.len();
    let mut index: HashMap<BId, usize> = HashMap::with_capacity(n);
    for (i, b) in blocks.iter().enumerate() {
        index.insert(b.id, i);
    }

    // --- parameter pass: decide each block's new parameter list ---
    // For every old parameter position, the set of candidate allocations that
    // can arrive there (through any predecessor's edge argument). Non-empty
    // means the position expands to `sig.n` parameters.
    struct BPlan {
        new_params: Vec<(VReg, Type)>,
        /// Per old parameter position: `Some((start, n, group))` when expanded.
        expand: Vec<Option<(usize, usize, Vec<u32>)>>,
    }
    let mut plans: Vec<BPlan> = Vec::with_capacity(n);
    for t in blocks {
        let mut new_params: Vec<(VReg, Type)> = Vec::new();
        let mut expand: Vec<Option<(usize, usize, Vec<u32>)>> = Vec::with_capacity(t.params.len());
        for pos in 0..t.params.len() {
            let mut group: Vec<u32> = Vec::new();
            // Only `t`'s predecessors can hand it an argument: iterating them
            // keeps this O(edges) instead of O(blocks²) per parameter position.
            for &pred in &t.predecessors {
                let Some(&pi) = index.get(&pred) else { continue };
                for_each_edge(&blocks[pi], |target, args| {
                    if target != t.id {
                        return;
                    }
                    if let Some(&arg) = args.get(pos) {
                        for a in result.points_to(pred, arg) {
                            if cand.contains_key(a) && !group.contains(a) {
                                group.push(*a);
                            }
                        }
                    }
                });
            }
            if group.is_empty() {
                let v = VReg(new_params.len() as u32);
                new_params.push((v, t.params[pos].1.clone()));
                expand.push(None);
            } else {
                let sig = &cand[&group[0]];
                let start = new_params.len();
                for k in 0..sig.n {
                    let v = VReg(new_params.len() as u32);
                    new_params.push((v, sig.slot_tys[k].clone()));
                }
                expand.push(Some((start, sig.n, group)));
            }
        }
        plans.push(BPlan { new_params, expand });
    }

    // --- op pass: rebuild every block ---
    let mut out_blocks: ArenaVec<Block> = ArenaVec::new(region);
    for (bi, b) in blocks.iter().enumerate() {
        let plan = &plans[bi];
        let np_old = b.params.len();
        let ops_old = b.ops.as_slice();
        let nops_old = ops_old.len();
        let new_np = plan.new_params.len();

        let mut nb = Block::new(b.id, region);
        nb.params = plan.new_params.clone();
        nb.loop_depth = b.loop_depth;
        nb.loop_header = b.loop_header;
        nb.rpo = b.rpo;
        nb.successors = b.successors.clone();
        nb.predecessors = b.predecessors.clone();

        // old VReg -> new VReg substitution for this block.
        let mut subst: Vec<VReg> = vec![VReg(0); np_old + nops_old];
        // alloc index -> the slot VRegs currently holding its fields.
        let mut field_map: HashMap<u32, Vec<VReg>> = HashMap::new();

        let mut new_pos = 0usize;
        for pos in 0..np_old {
            match &plan.expand[pos] {
                Some((start, cnt, group)) => {
                    subst[pos] = VReg(*start as u32);
                    let vregs: Vec<VReg> =
                        (*start..*start + *cnt).map(|k| VReg(k as u32)).collect();
                    for a in group {
                        field_map.insert(*a, vregs.clone());
                    }
                    new_pos = *start + *cnt;
                }
                None => {
                    subst[pos] = VReg(new_pos as u32);
                    new_pos += 1;
                }
            }
        }
        debug_assert_eq!(new_pos, new_np);

        for (oi, op) in ops_old.iter().enumerate() {
            let old_res = VReg((np_old + oi) as u32);
            let mut handled = false;

            // 1. A promoted allocation site becomes one constant per slot.
            if let Some(ai) = result.alloc_index_at(b.id, old_res) {
                if let Some(sig) = cand.get(&ai) {
                    let mut vregs = Vec::with_capacity(sig.n);
                    for k in 0..sig.n {
                        let ty = sig.slot_tys[k].clone();
                        let init = if is_f64_ty(&ty) {
                            Op::ConstFloat { value: 0.0, ty }
                        } else {
                            Op::ConstInt { value: 0, ty }
                        };
                        nb.ops.push(init);
                        vregs.push(VReg((new_np + nb.ops.len() - 1) as u32));
                    }
                    field_map.insert(ai, vregs.clone());
                    subst[old_res.0 as usize] = vregs[0];
                    handled = true;
                }
            }

            // 2. Slot accesses on a promoted allocation.
            if !handled {
                match op {
                    Op::Load { object, offset, .. } => {
                        let hits = cand_hits(result, b.id, *object, cand);
                        if !hits.is_empty() {
                            let slot = slot_of_offset(*offset);
                            if let Some(fm) = field_map.get(&hits[0]) {
                                if let Some(&fv) = fm.get(slot) {
                                    subst[old_res.0 as usize] = fv;
                                    handled = true;
                                }
                            }
                        }
                    }
                    Op::Store { object, offset, value, .. } => {
                        let hits = cand_hits(result, b.id, *object, cand);
                        if !hits.is_empty() {
                            let slot = slot_of_offset(*offset);
                            let nv = subst[value.0 as usize];
                            let mut ok = false;
                            for a in &hits {
                                if let Some(fm) = field_map.get_mut(a) {
                                    if slot < fm.len() {
                                        fm[slot] = nv;
                                        ok = true;
                                    }
                                }
                            }
                            if ok {
                                subst[old_res.0 as usize] = VReg(0);
                                handled = true;
                            }
                        }
                    }
                    Op::LoadElem { object, index, .. } => {
                        let hits = cand_hits(result, b.id, *object, cand);
                        if !hits.is_empty() {
                            if let Some(i) = cmap_get(cmap, bi, *index) {
                                let slot = i as usize;
                                if let Some(fm) = field_map.get(&hits[0]) {
                                    if let Some(&fv) = fm.get(slot) {
                                        subst[old_res.0 as usize] = fv;
                                        handled = true;
                                    }
                                }
                            }
                        }
                    }
                    Op::StoreElem { object, index, value, .. } => {
                        let hits = cand_hits(result, b.id, *object, cand);
                        if !hits.is_empty() {
                            if let Some(i) = cmap_get(cmap, bi, *index) {
                                let slot = i as usize;
                                let nv = subst[value.0 as usize];
                                let mut ok = false;
                                for a in &hits {
                                    if let Some(fm) = field_map.get_mut(a) {
                                        if slot < fm.len() {
                                            fm[slot] = nv;
                                            ok = true;
                                        }
                                    }
                                }
                                if ok {
                                    subst[old_res.0 as usize] = VReg(0);
                                    handled = true;
                                }
                            }
                        }
                    }
                    Op::ArrayLength { array } => {
                        let hits = cand_hits(result, b.id, *array, cand);
                        if !hits.is_empty() {
                            let len = cand[&hits[0]].n;
                            nb.ops.push(Op::ConstInt {
                                value: len as i32,
                                ty: Type::U32 { range: None },
                            });
                            subst[old_res.0 as usize] =
                                VReg((new_np + nb.ops.len() - 1) as u32);
                            handled = true;
                        }
                    }
                    // A guard on a promoted allocation is statically true (the
                    // plan proved the value can only be that allocation, and
                    // the guard names its shape/kind; a not-nullish guard passes
                    // for any real object), so the op is deleted.
                    Op::GuardShape { value, .. }
                    | Op::GuardElemKind { value, .. }
                    | Op::GuardNotNull { value, .. }
                    | Op::GuardNotUndefined { value, .. } => {
                        let hits = cand_hits(result, b.id, *value, cand);
                        if !hits.is_empty() {
                            subst[old_res.0 as usize] = VReg(0);
                            handled = true;
                        }
                    }
                    _ => {}
                }
            }

            // 3. Terminators: remap the condition and expand edge arguments.
            if !handled {
                match op {
                    Op::Jump { target, args } => {
                        let mut new_args: Vec<VReg> = Vec::with_capacity(args.len());
                        for a in args {
                            let hits = cand_hits(result, b.id, *a, cand);
                            if !hits.is_empty() {
                                if let Some(fm) = field_map.get(&hits[0]) {
                                    new_args.extend_from_slice(fm);
                                    continue;
                                }
                            }
                            new_args.push(subst[a.0 as usize]);
                        }
                        nb.ops.push(Op::Jump {
                            target: *target,
                            args: new_args,
                        });
                        subst[old_res.0 as usize] = VReg(0);
                        handled = true;
                    }
                    Op::Branch {
                        cond,
                        then,
                        then_args,
                        else_,
                        else_args,
                    } => {
                        let expand_args = |args: &[VReg]| -> Vec<VReg> {
                            let mut out = Vec::with_capacity(args.len());
                            for a in args {
                                let hits = cand_hits(result, b.id, *a, cand);
                                if !hits.is_empty() {
                                    if let Some(fm) = field_map.get(&hits[0]) {
                                        out.extend_from_slice(fm);
                                        continue;
                                    }
                                }
                                out.push(subst[a.0 as usize]);
                            }
                            out
                        };
                        nb.ops.push(Op::Branch {
                            cond: subst[cond.0 as usize],
                            then: *then,
                            then_args: expand_args(then_args),
                            else_: *else_,
                            else_args: expand_args(else_args),
                        });
                        subst[old_res.0 as usize] = VReg(0);
                        handled = true;
                    }
                    _ => {}
                }
            }

            // 4. Everything else: keep, with operands substituted.
            if !handled {
                let mut op2 = op.clone();
                map_op_vregs_mut(&mut op2, &mut |v| subst[v.0 as usize]);
                nb.ops.push(op2);
                subst[old_res.0 as usize] = VReg((new_np + nb.ops.len() - 1) as u32);
            }
        }

        out_blocks.push(nb);
    }

    Function {
        id: func.id,
        name: func.name.clone(),
        params: func.params.clone(),
        blocks: out_blocks,
        entry: func.entry,
        effects: func.effects.clone(),
        // The lowering leaves these empty and the backend recomputes stack
        // maps from the IR it compiles, so a rewrite drops them (the same
        // contract `sink_pure_redundancy` uses).
        safepoints: Vec::new(),
        body_t1: None,
        body_t2: None,
        body_t3: None,
        dispatch: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
        trap_counts: Vec::new(),
        fn_trap_total: std::sync::atomic::AtomicU32::new(0),
        osr_counters: Vec::new(),
    }
}

/// The slot a field offset names: fields start after the 8-byte header and are
/// 8 bytes each. `usize::MAX` for an offset that names no slot.
fn slot_of_offset(offset: u32) -> usize {
    if offset < 8 || offset % 8 != 0 {
        usize::MAX
    } else {
        ((offset - 8) / 8) as usize
    }
}

/// Structural re-validation of a rebuilt function: every operand reference is
/// in range, every edge supplies exactly its target's parameter count, and the
/// successor lists match the terminators. `promote` only installs a rewrite
/// that passes this.
fn validate_function(f: &Function) -> bool {
    let blocks = f.blocks.as_slice();
    let mut index: HashMap<BId, usize> = HashMap::with_capacity(blocks.len());
    for (i, b) in blocks.iter().enumerate() {
        index.insert(b.id, i);
    }
    for b in blocks {
        let np = b.params.len();
        let nops = b.ops.len();
        for (i, (v, _)) in b.params.iter().enumerate() {
            if v.0 as usize != i {
                return false;
            }
        }
        for op in b.ops.as_slice() {
            for v in operand_vregs(op) {
                if (v.0 as usize) >= np + nops {
                    return false;
                }
            }
        }
        let mut succ: Vec<BId> = Vec::new();
        for (target, args) in edges_of(b) {
            let Some(&ti) = index.get(&target) else {
                return false;
            };
            if args.len() != blocks[ti].params.len() {
                return false;
            }
            succ.push(target);
        }
        succ.sort_unstable_by_key(|b| b.0);
        succ.dedup();
        let mut s2 = b.successors.clone();
        s2.sort_unstable_by_key(|b| b.0);
        s2.dedup();
        if succ != s2 {
            return false;
        }
    }
    true
}

/// Map every VReg operand of `op` through `f`. Exhaustive on purpose, mirroring
/// the backend's own operand visitor (including the proxy ops' extra
/// operands), so a kept op can never keep a stale reference.
fn map_op_vregs_mut(op: &mut Op, f: &mut dyn FnMut(VReg) -> VReg) {
    match op {
        Op::ConstInt { .. }
        | Op::ConstFloat { .. }
        | Op::ConstBool { .. }
        | Op::ConstNull
        | Op::ConstUndefined
        | Op::ConstString { .. }
        | Op::GlobalBase
        | Op::AllocObject { .. }
        | Op::FuncAddr { .. }
        | Op::WithScopeExit
        | Op::Trap { .. }
        | Op::Deopt { .. } => {}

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
        | Op::F64Le { left, right } => {
            *left = f(*left);
            *right = f(*right);
        }

        Op::I32ToF64 { value }
        | Op::F64ToI32 { value }
        | Op::I32Wrap { value }
        | Op::I32ShlImm { value, .. }
        | Op::I32SarImm { value, .. }
        | Op::I32ShrUImm { value, .. }
        | Op::ArrayLength { array: value } => {
            *value = f(*value);
        }

        Op::GuardType { value, .. }
        | Op::GuardShape { value, .. }
        | Op::GuardElemKind { value, .. }
        | Op::GuardNotNull { value, .. }
        | Op::GuardNotUndefined { value, .. }
        | Op::Load { object: value, .. }
        | Op::Print { value }
        | Op::PrintF64 { value }
        | Op::PrintStr { value }
        | Op::Return { value }
        | Op::OsrEntry { frame: value }
        | Op::OsrExit { frame: value }
        | Op::WithScopeEnter { object: value }
        | Op::WithScopeGet { name: value }
        | Op::ProtoMutate { object: value }
        | Op::ProxyCreate { target: value, .. }
        | Op::ProxyGet { proxy: value, .. }
        | Op::ProxyHas { proxy: value, .. }
        | Op::ProxyDelete { proxy: value, .. }
        | Op::ProxyOwnKeys { proxy: value }
        | Op::ProxyGetPrototypeOf { proxy: value }
        | Op::ProxyIsExtensible { proxy: value }
        | Op::ProxyPreventExtensions { proxy: value }
        | Op::AllocArray { length: value, .. } => {
            *value = f(*value);
        }

        Op::Store { object, value, .. } | Op::WithScopeSet { name: object, value } => {
            *object = f(*object);
            *value = f(*value);
        }

        Op::LoadElem { object, index, .. } => {
            *object = f(*object);
            *index = f(*index);
        }

        Op::StoreElem {
            object,
            index,
            value,
            ..
        } => {
            *object = f(*object);
            *index = f(*index);
            *value = f(*value);
        }

        Op::GuardBounds { index, length, .. } => {
            *index = f(*index);
            *length = f(*length);
        }

        Op::Jump { args, .. } => {
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }

        Op::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            *cond = f(*cond);
            for a in then_args.iter_mut().chain(else_args.iter_mut()) {
                *a = f(*a);
            }
        }

        Op::Call { callee, args } | Op::TailCall { callee, args } => {
            *callee = f(*callee);
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }

        Op::ProxySet {
            proxy,
            key,
            value,
            receiver,
        } => {
            *proxy = f(*proxy);
            *key = f(*key);
            *value = f(*value);
            *receiver = f(*receiver);
        }

        Op::ProxySetPrototypeOf { proxy, proto } => {
            *proxy = f(*proxy);
            *proto = f(*proto);
        }

        Op::ProxyApply {
            proxy,
            this_arg,
            args,
        } => {
            *proxy = f(*proxy);
            *this_arg = f(*this_arg);
            *args = f(*args);
        }

        Op::ProxyConstruct {
            proxy,
            args,
            new_target,
        } => {
            *proxy = f(*proxy);
            *args = f(*args);
            *new_target = f(*new_target);
        }
    }
}

// ---------------------------------------------------------------------------
// CFG helpers
// ---------------------------------------------------------------------------

/// Block id → index in `func.blocks`.
fn block_index(func: &Function) -> HashMap<BId, usize> {
    func.blocks
        .as_slice()
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect()
}

/// A deterministic reverse post-order over the reachable blocks, with the
/// unreachable ones appended in id order.
///
/// Computed from the CFG rather than read from `Block::rpo`, which the backend
/// also declines to trust: `compute_rpo_and_loops` numbers only the blocks its
/// walk reaches, and a block unreachable from the entry can be numbered ahead
/// of it.
fn rpo_order(func: &Function, index: &HashMap<BId, usize>) -> Vec<usize> {
    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let entry = index.get(&func.entry).copied().unwrap_or(0);
    let mut visited = vec![false; n];
    let mut post: Vec<usize> = Vec::with_capacity(n);
    let mut work: Vec<(usize, usize)> = vec![(entry, 0)];
    visited[entry] = true;
    while let Some(&(node, child)) = work.last() {
        let succs = &func.blocks.as_slice()[node].successors;
        if child < succs.len() {
            if let Some(top) = work.last_mut() {
                top.1 += 1;
            }
            if let Some(&si) = index.get(&succs[child]) {
                if !visited[si] {
                    visited[si] = true;
                    work.push((si, 0));
                }
            }
        } else {
            post.push(node);
            work.pop();
        }
    }
    let mut rpo: Vec<usize> = post.into_iter().rev().collect();
    for (i, seen) in visited.iter().enumerate() {
        if !seen {
            rpo.push(i);
        }
    }
    rpo
}

// ---------------------------------------------------------------------------
// The state
// ---------------------------------------------------------------------------

/// The escape state of one value at one program point.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ValueState {
    escape: EscapeState,
    /// The allocations this value may point to, as indices into `allocs`,
    /// kept sorted and deduplicated so the meet is deterministic.
    pts: Vec<u32>,
}

impl ValueState {
    fn bottom() -> Self {
        Self {
            escape: EscapeState::NoEscape,
            pts: Vec::new(),
        }
    }
}

fn union_into(dst: &mut Vec<u32>, src: &[u32]) {
    if src.is_empty() {
        return;
    }
    dst.extend_from_slice(src);
    dst.sort_unstable();
    dst.dedup();
}

/// Helper to create an I32 type for tests.
pub(crate) fn test_i32() -> Type {
    Type::I32 { range: None }
}

/// Helper to create a ConstInt Op for tests.
pub(crate) fn test_int(v: i32) -> Op {
    Op::ConstInt { value: v, ty: test_i32() }
}

// ===========================================================================
// PC-SSA view: escape analysis + scalar replacement of aggregates (T4)
// ===========================================================================
//
// AGENTS.md Phase 7.4 (`src/opt/t4_escape.rs` / `t4_sroa.rs`), landed inside
// `opt/escape.rs` because that file owns the escape-lattice discipline this
// pass inherits. The Braun-SSA analysis above is the *reference* dataflow;
// this section ports it to the PC-SSA view and extends it with the two things
// the native path needs and Braun SSA cannot express:
//
//   1. **Path-sensitive virtual-object state.** A `Load` from a non-escaping
//      object is forwarded to the value the reaching `Store` put there, so a
//      pointer that round-trips through a field is still traced (the Braun
//      view treats every `Load` as an opaque result).
//   2. **Materialization maps at every observable edge.** When an object is
//      promoted to registers but must become a real object again — at a
//      return, a store into another object, a call argument, a throw, or an
//      identity comparison — the map records which field values rebuild it
//      (`ir/pcssa/runtime.rs::MaterializationMap`).
//
// # Soundness discipline (unchanged from the Braun view)
//
// The lattice is `NoEscape ⊑ ArgEscape ⊑ HeapEscape` and every rule only ever
// *raises* a state, so this stays a "may escape" analysis: a wrong `NoEscape`
// is a use-after-return, which is a SIGSEGV. Anything unproven is
// `HeapEscape`, and anything not promotable keeps its allocation — the generic
// path is always available (BASELINE freeze rule 5: a defined fallback).
//
// # What this pass does NOT do
//
// It never rewrites the IR in place and it is not wired into the compiler
// pipeline: [`promote`] returns a *fresh* `PcssaFunction` that the caller must
// install, and the caller re-checks it with `verify/escape.rs` first. A
// promotion that does not re-validate falls back to the untouched copy.

pub mod pcssa {
    use crate::ir::facts::grammar::Fact;
    use crate::ir::pcssa::block::{Phi, Terminator};
    use crate::ir::pcssa::effects::Location;
    use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
    use crate::ir::pcssa::ops::PcOp;
    use crate::ir::pcssa::runtime::{FieldId, MaterializationMap, VirtualObjId};
    use crate::ir::summary::dps::FactRef;
    use crate::ir::types::Type;
    use crate::verify::PcssaFunction;
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::fmt;

    /// How many inline fields an object may have and still be broken into
    /// registers. Same knob, same rationale as the Braun view: each promoted
    /// field costs one register for the object's whole live range.
    pub const SROA_MAX_FIELDS: usize = 4;

    /// Defensive cap on fixed-point sweeps. Hitting it degrades to the
    /// all-`HeapEscape` answer rather than looping.
    const MAX_SWEEPS: usize = 64;

    // -----------------------------------------------------------------------
    // The lattice
    // -----------------------------------------------------------------------

    /// The escape lattice `E` in the PC-SSA view (identical order to the
    /// Braun view, so the two answers are directly comparable).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum PcEscape {
        /// Provably dies with the frame: scalar-replace it.
        NoEscape = 0,
        /// Handed to a call; the callee may retain it.
        ArgEscape = 1,
        /// Reaches the heap, or somewhere this analysis cannot see.
        HeapEscape = 2,
    }

    impl PcEscape {
        /// The lattice join (`max` by declaration order).
        pub fn join(self, other: PcEscape) -> PcEscape {
            if self >= other {
                self
            } else {
                other
            }
        }

        /// Whether this state licenses scalar replacement.
        pub fn is_no_escape(self) -> bool {
            matches!(self, PcEscape::NoEscape)
        }
    }

    impl fmt::Display for PcEscape {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let s = match self {
                PcEscape::NoEscape => "NoEscape",
                PcEscape::ArgEscape => "ArgEscape",
                PcEscape::HeapEscape => "HeapEscape",
            };
            f.write_str(s)
        }
    }

    // -----------------------------------------------------------------------
    // Allocation sites and their verdicts
    // -----------------------------------------------------------------------

    /// What a PC-SSA allocation site allocates.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum PcAllocKind {
        /// `Alloc { size }` — an ordinary object. `field_count` is `Some(n)`
        /// only when `size` is a `Const` in the same block naming
        /// `8 + 8*n` bytes (the 8-byte header holds the shape id, the flags
        /// and the count; field `i` sits at byte offset `8 + 8*i`). An
        /// allocation whose size this analysis cannot read is still escape-
        /// classified, but it can never be scalar-replaced.
        Object { field_count: Option<u32> },
        /// `AllocArray { len }` — `length` elements at byte offset `8 + 8*i`.
        /// `length` is `Some(n)` only when `len` is a `Const` in the same
        /// block, which is what a stack allocation needs.
        Array { length: Option<i64> },
    }

    /// One field of a promoted object.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct PcField {
        /// Field index (`offset = 8 + 8 * index`).
        pub index: u32,
        /// The type the field is carried in. PC-SSA `Load`/`Store` carry no
        /// type, so a promoted field is a tagged `JxValue`: unboxing is T1's
        /// job, and the JXValue boundary is where it happens
        /// (`spec/jxvalue-abi.md`).
        pub ty: Type,
        /// Whether any `Store` writes this field.
        pub ever_stored: bool,
        /// Whether any `Load` reads this field.
        pub ever_loaded: bool,
    }

    /// The SROA verdict for one allocation.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum PcSroaPlan {
        /// The object can be deleted: each field lives in its own SSA value.
        Object { fields: Vec<PcField> },
        /// It cannot, and this is the first reason why.
        Blocked(&'static str),
    }

    /// One allocation site and its verdicts.
    #[derive(Debug, Clone)]
    pub struct PcAlloc {
        /// The `Alloc` instruction.
        pub inst: InstId,
        /// The value the `Alloc` defines.
        pub result: ValueId,
        /// The block the allocation site lives in.
        pub block: BlockId,
        /// What it allocates.
        pub kind: PcAllocKind,
        /// The escape state the fixed point converged on.
        pub escape: PcEscape,
        /// Whether the value is handed to a call or an unmodeled op (a
        /// closure capture lowers to one of those in PC-SSA).
        pub captured: bool,
        /// Whether the value's identity is observed (`===`, `!==`, a
        /// relational comparison, or arithmetic — all of which run
        /// user-visible `ToPrimitive`/`valueOf` on an object).
        pub identity_used: bool,
        /// Whether the object can be broken into registers, and how.
        pub sroa: PcSroaPlan,
    }

    impl PcAlloc {
        /// The number of inline fields, when the allocation's size is a
        /// readable constant (`None` for arrays and for unreadable sizes).
        pub fn field_count(&self) -> Option<u32> {
            match self.kind {
                PcAllocKind::Object { field_count } => field_count,
                PcAllocKind::Array { .. } => None,
            }
        }

        /// Whether [`promote`] may delete this allocation. Every condition is
        /// a *proof*, not a heuristic: non-escaping, a readable size with at
        /// most `SROA_MAX_FIELDS` fields, no identity observation, no
        /// capture, and an unblocked plan.
        pub fn is_promotable(&self) -> bool {
            self.escape.is_no_escape()
                && !self.identity_used
                && !self.captured
                && matches!(&self.sroa, PcSroaPlan::Object { fields }
                    if self.field_count() == Some(fields.len() as u32)
                        && fields.len() <= SROA_MAX_FIELDS)
        }
    }

    /// An edge that would expose an allocation outside the frame. These are
    /// the points a materialization map is recorded for (BASELINE §4.4:
    /// "every return, store, capture, identity and exception path").
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum EscapeEdge {
        /// The allocation is returned to the caller.
        Return { inst: InstId, block: BlockId },
        /// The allocation is stored into `loc` of another object.
        Store {
            inst: InstId,
            block: BlockId,
            loc: Location,
        },
        /// The allocation is passed to a call.
        Capture { inst: InstId, block: BlockId },
        /// The allocation is thrown.
        Throw { inst: InstId, block: BlockId },
        /// The allocation's identity is observed.
        Identity { inst: InstId, block: BlockId },
    }

    impl EscapeEdge {
        /// The instruction the edge sits at.
        pub fn inst(&self) -> InstId {
            match self {
                EscapeEdge::Return { inst, .. }
                | EscapeEdge::Store { inst, .. }
                | EscapeEdge::Capture { inst, .. }
                | EscapeEdge::Throw { inst, .. }
                | EscapeEdge::Identity { inst, .. } => *inst,
            }
        }

        /// The block the edge sits in.
        pub fn block(&self) -> BlockId {
            match self {
                EscapeEdge::Return { block, .. }
                | EscapeEdge::Store { block, .. }
                | EscapeEdge::Capture { block, .. }
                | EscapeEdge::Throw { block, .. }
                | EscapeEdge::Identity { block, .. } => *block,
            }
        }

        /// The BASELINE §4.4 path name, for diagnostics.
        pub fn path(&self) -> &'static str {
            match self {
                EscapeEdge::Return { .. } => "return",
                EscapeEdge::Store { .. } => "store",
                EscapeEdge::Capture { .. } => "capture",
                EscapeEdge::Throw { .. } => "throw",
                EscapeEdge::Identity { .. } => "identity",
            }
        }
    }

    /// Path-sensitive virtual-object state: allocation index → field index →
    /// the value the *reaching* store put there (`None` = uninitialized on
    /// this path, or two stores that do not agree).
    pub type VObj = HashMap<u32, Vec<Option<ValueId>>>;

    /// The result of [`analyze`].
    pub struct PcEscapeResult {
        /// Every allocation site, in `InstId` order — deterministic.
        allocs: Vec<PcAlloc>,
        /// Allocation result value → index in `allocs`.
        by_result: HashMap<ValueId, u32>,
        /// Value → its own escape state (raised by its uses).
        escape: HashMap<ValueId, PcEscape>,
        /// Value → the allocations it may point to.
        pts: HashMap<ValueId, BTreeSet<u32>>,
        /// Load instruction → the value its field read forwards to. Only
        /// present when the read is unambiguous (exactly one allocation in the
        /// pointer's `pts`, and exactly one reaching store).
        /// Instruction → the virtual-object state immediately *before* it.
        /// Recorded only at instructions on an observable edge, so a
        /// materialization map names the values that actually reach the edge
        /// rather than whatever the block happens to exit with.
        vobj_at: HashMap<InstId, VObj>,
        /// Load instruction → the value its field read forwards to. Only
        /// present when the read is unambiguous (exactly one allocation in
        /// the pointer's `pts`, and exactly one reaching store).
        forward: HashMap<InstId, ValueId>,
        /// Allocation index → the edges that expose it.
        edges: HashMap<u32, Vec<EscapeEdge>>,
        /// How many sweeps the fixed point took.
        sweeps: usize,
        /// Whether it converged inside `MAX_SWEEPS`.
        converged: bool,
    }

    impl PcEscapeResult {
        /// Every allocation site and its verdicts.
        pub fn allocs(&self) -> &[PcAlloc] {
            &self.allocs
        }

        /// The allocation whose result value is `v`, if there is one.
        pub fn alloc_of(&self, v: ValueId) -> Option<&PcAlloc> {
            let i = *self.by_result.get(&v)?;
            self.allocs.get(i as usize)
        }

        /// The allocation index whose result value is `v`.
        pub fn alloc_index_of(&self, v: ValueId) -> Option<u32> {
            self.by_result.get(&v).copied()
        }

        /// The escape state of value `v`. Unknown values are `HeapEscape`.
        pub fn escape_of(&self, v: ValueId) -> PcEscape {
            self.escape.get(&v).copied().unwrap_or(PcEscape::HeapEscape)
        }

        /// The allocations value `v` may point to, as indices into
        /// [`PcEscapeResult::allocs`]. An unclassified value points at
        /// nothing this analysis tracked.
        pub fn points_to(&self, v: ValueId) -> BTreeSet<u32> {
            self.pts.get(&v).cloned().unwrap_or_default()
        }

        fn points_to_sets(&self) -> &HashMap<ValueId, BTreeSet<u32>> {
            &self.pts
        }

        /// The value a `Load` forwards to, when the read is unambiguous.
        pub fn forwarded(&self, inst: InstId) -> Option<ValueId> {
            self.forward.get(&inst).copied()
        }

        /// The virtual-object state immediately before `inst`, when the
        /// analysis recorded one (only at observable edges).
        ///
        /// Block-exit states are deliberately not retained: they are an
        /// intermediate of the fixed point, and keeping them would invite a
        /// consumer to read a state that is only valid at a block boundary.
        pub fn vobj_at(&self, inst: InstId) -> Option<&VObj> {
            self.vobj_at.get(&inst)
        }

        /// The materialization map for allocation `idx` at instruction `inst`.
        pub fn materialization_map(&self, idx: u32, inst: InstId) -> Option<MaterializationMap> {
            materialization_map(self, idx, inst)
        }

        /// Every materialization map this analysis derived.
        pub fn materializations(&self) -> Vec<MaterializationMap> {
            materializations(self)
        }

        /// The edges that expose allocation `idx`.
        pub fn edges_of(&self, idx: u32) -> &[EscapeEdge] {
            self.edges.get(&idx).map(|v| v.as_slice()).unwrap_or(&[])
        }

        /// How many fixed-point sweeps ran.
        pub fn sweeps(&self) -> usize {
            self.sweeps
        }

        /// Whether the fixed point converged inside `MAX_SWEEPS`. `false`
        /// means every allocation was forced to `HeapEscape`.
        pub fn converged(&self) -> bool {
            self.converged
        }

        /// How many allocations are scalar-replaceable.
        pub fn promotable_count(&self) -> usize {
            self.allocs.iter().filter(|a| a.is_promotable()).count()
        }

        fn count(&self, want: PcEscape) -> usize {
            self.allocs.iter().filter(|a| a.escape == want).count()
        }

        /// How many allocations are `NoEscape`.
        pub fn no_escape_count(&self) -> usize {
            self.count(PcEscape::NoEscape)
        }

        /// How many allocations are `ArgEscape`.
        pub fn arg_escape_count(&self) -> usize {
            self.count(PcEscape::ArgEscape)
        }

        /// How many allocations reach the heap.
        pub fn heap_escape_count(&self) -> usize {
            self.count(PcEscape::HeapEscape)
        }
    }

    // -----------------------------------------------------------------------
    // Positional maps
    // -----------------------------------------------------------------------

    /// Instruction → the value it defines (the inverse of the CORRECTION-C
    /// registry, built once so `inst_result` is not a linear scan per query).
    fn inst_results(func: &PcssaFunction) -> HashMap<InstId, ValueId> {
        let mut out = HashMap::new();
        for (&v, d) in &func.value_defs {
            if let crate::ir::pcssa::value::ValueDefinition::Instruction(i) = d {
                out.insert(*i, v);
            }
        }
        out
    }

    /// Instruction → the block that contains it.
    fn inst_blocks(func: &PcssaFunction) -> HashMap<InstId, BlockId> {
        let mut out = HashMap::new();
        for (&b, insts) in &func.blocks {
            for &i in insts {
                out.insert(i, b);
            }
        }
        out
    }

    /// Block → its predecessors, derived from the terminators. The PC-SSA
    /// view carries no edge list in `PcssaFunction` (edges live in `Cfg`), so
    /// the successor relation is read off each terminator — which is exactly
    /// what the Braun view's `block.predecessors` recorded.
    fn predecessors(func: &PcssaFunction) -> HashMap<BlockId, Vec<BlockId>> {
        let mut out: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
        for b in func.blocks.keys() {
            out.entry(*b).or_default();
        }
        for (&b, term) in &func.terminators {
            for succ in successors(term) {
                out.entry(succ).or_default().push(b);
            }
        }
        for preds in out.values_mut() {
            preds.sort();
            preds.dedup();
        }
        out
    }

    /// The successor blocks of a terminator.
    pub fn successors(term: &Terminator) -> Vec<BlockId> {
        match term {
            Terminator::Jump { target } => vec![*target],
            Terminator::CondBranch {
                then, r#else, ..
            } => vec![*then, *r#else],
            Terminator::Switch {
                cases, default, ..
            } => {
                let mut v: Vec<BlockId> = cases.iter().map(|(_, b)| *b).collect();
                v.push(*default);
                v
            }
            Terminator::TryEnter {
                body,
                catch,
                finally,
            } => {
                let mut v = vec![*body, *catch];
                if let Some(f) = finally {
                    v.push(*f);
                }
                v
            }
            Terminator::Return { .. } | Terminator::Throw { .. } | Terminator::Unreachable => {
                Vec::new()
            }
        }
    }

    /// A reverse post-order over the blocks, computed from the terminators.
    /// Deterministic: successors are visited in declaration order. Blocks the
    /// entry cannot reach are appended in `BlockId` order, so every block is
    /// visited exactly once.
    fn rpo_order(func: &PcssaFunction) -> Vec<BlockId> {
        let mut seen: BTreeSet<BlockId> = BTreeSet::new();
        let mut post: Vec<BlockId> = Vec::new();
        // Iterative DFS from the entry, so a deep CFG cannot blow the stack.
        let mut stack: Vec<(BlockId, usize)> = vec![(func.entry, 0)];
        seen.insert(func.entry);
        while let Some((b, i)) = stack.pop() {
            let succs = match func.terminators.get(&b) {
                Some(t) => successors(t),
                None => Vec::new(),
            };
            if i < succs.len() {
                stack.push((b, i + 1));
                let s = succs[i];
                if seen.insert(s) {
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
            }
        }
        let mut order: Vec<BlockId> = post.into_iter().rev().collect();
        for b in func.blocks.keys() {
            if !seen.contains(b) {
                order.push(*b);
            }
        }
        order
    }

    /// The `Const::Int` value of `v`, when `v` is defined by a `Const` inside
    /// `block`. PC-SSA values are function-global, so the block restriction is
    /// what keeps a constant carried across a block boundary from being read
    /// as if it were local.
    fn const_int_in(func: &PcssaFunction, block: BlockId, v: ValueId) -> Option<i64> {
        let insts = func.blocks.get(&block)?;
        let results = inst_results(func);
        for &i in insts {
            if results.get(&i) != Some(&v) {
                continue;
            }
            if let Some(PcOp::Const {
                val: crate::ir::pcssa::ops::PcConst::Int(n),
            }) = func.insts.get(&i)
            {
                return Some(*n);
            }
            return None;
        }
        None
    }

    /// The number of inline fields an `Alloc { size }` names, read off the
    /// `size` operand: `8 + 8*n` bytes for `n` fields.
    fn alloc_field_count(func: &PcssaFunction, block: BlockId, size: ValueId) -> Option<u32> {
        let bytes = const_int_in(func, block, size)?;
        if bytes < 8 || (bytes - 8) % 8 != 0 {
            return None;
        }
        Some(((bytes - 8) / 8) as u32)
    }

    // -----------------------------------------------------------------------
    // The analysis
    // -----------------------------------------------------------------------

    /// Classify every allocation in `func`. Pure analysis: the IR is not
    /// mutated. Deterministic and total — it never panics and never fails,
    /// because an unanalysable situation resolves to `HeapEscape`.
    pub fn analyze(func: &PcssaFunction) -> PcEscapeResult {
        let results = inst_results(func);
        let iblock = inst_blocks(func);
        let preds = predecessors(func);
        let rpo = rpo_order(func);

        // ---- Allocation sites, in InstId order (deterministic). ----
        let mut allocs: Vec<PcAlloc> = Vec::new();
        let mut by_result: HashMap<ValueId, u32> = HashMap::new();
        for (&inst, op) in &func.insts {
            let Some(&result) = results.get(&inst) else {
                continue;
            };
            let block = iblock.get(&inst).copied().unwrap_or(func.entry);
            let kind = match op {
                PcOp::Alloc { size } => PcAllocKind::Object {
                    field_count: alloc_field_count(func, block, *size),
                },
                PcOp::AllocArray { len } => PcAllocKind::Array {
                    length: const_int_in(func, block, *len),
                },
                _ => continue,
            };
            by_result.insert(result, allocs.len() as u32);
            allocs.push(PcAlloc {
                inst,
                result,
                block,
                kind,
                escape: PcEscape::NoEscape,
                captured: false,
                identity_used: false,
                sroa: PcSroaPlan::Blocked("not classified yet"),
            });
        }

        // ---- The fixed point: `F = Lift ∘ Transfer ∘ Meet`. ----
        let mut escape: HashMap<ValueId, PcEscape> = HashMap::new();
        let mut pts: HashMap<ValueId, BTreeSet<u32>> = HashMap::new();
        let mut glob: Vec<PcEscape> = vec![PcEscape::NoEscape; allocs.len()];
        let mut vobj_out: HashMap<BlockId, VObj> = HashMap::new();
        let mut forward: HashMap<InstId, ValueId> = HashMap::new();
        let mut sweeps = 0usize;
        let mut converged = false;

        while sweeps < MAX_SWEEPS {
            sweeps += 1;
            let mut changed = false;
            forward.clear();
            for &b in &rpo {
                // Meet: φ operands join their incoming edges' facts. The
                // PC-SSA view keys operands by `EdgeId` and carries no edge
                // list here, so the join is over *all* operands — a sound
                // over-approximation for a may-escape analysis.
                for phi in func.phis.get(&b).into_iter().flatten() {
                    let (e, p) = meet_phi(phi, &escape, &pts);
                    if raise_value(&mut escape, phi.result, e) {
                        changed = true;
                    }
                    if union_pts(&mut pts, phi.result, &p) {
                        changed = true;
                    }
                }
                // Meet: the virtual-object state is the field-wise join of
                // the predecessors' exit states.
                let vin = meet_vobj(&preds, b, &vobj_out);
                let vout = transfer(
                    func,
                    b,
                    vin,
                    &results,
                    &by_result,
                    &mut escape,
                    &mut pts,
                    &mut glob,
                    &mut forward,
                );
                if vobj_out.get(&b) != Some(&vout) {
                    vobj_out.insert(b, vout);
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }

        // ---- Lift + the soundness net. ----
        // A fixed point that did not converge proves nothing, so every
        // allocation is forced to the top of the lattice.
        if !converged {
            for a in allocs.iter_mut() {
                a.escape = PcEscape::HeapEscape;
            }
        } else {
            for (i, a) in allocs.iter_mut().enumerate() {
                a.escape = glob.get(i).copied().unwrap_or(PcEscape::HeapEscape);
            }
        }

        // ---- Classification pass: the observable edges, capture, identity,
        // and the SROA plan. None of these feed the fixed point (they are
        // consequences of it), so one ordered scan over the converged states
        // suffices — and recording them here rather than inside `transfer`
        // keeps them duplicate-free across sweeps.
        let mut edges: HashMap<u32, Vec<EscapeEdge>> = HashMap::new();
        let mut captured: BTreeSet<ValueId> = BTreeSet::new();
        let mut identity: BTreeSet<ValueId> = BTreeSet::new();
        for (&b, insts) in &func.blocks {
            for &inst in insts {
                let Some(op) = func.insts.get(&inst) else {
                    continue;
                };
                for (v, kind) in uses_of(op) {
                    let Some(&idx) = by_result.get(&v) else {
                        continue;
                    };
                    match kind {
                        UseKind::Return => {
                            edges.entry(idx).or_default().push(EscapeEdge::Return {
                                inst,
                                block: b,
                            });
                        }
                        UseKind::Throw => {
                            edges.entry(idx).or_default().push(EscapeEdge::Throw {
                                inst,
                                block: b,
                            });
                        }
                        UseKind::Identity => {
                            edges.entry(idx).or_default().push(EscapeEdge::Identity {
                                inst,
                                block: b,
                            });
                            identity.insert(v);
                        }
                        UseKind::CallArg | UseKind::Callee => {
                            edges
                                .entry(idx)
                                .or_default()
                                .push(EscapeEdge::Capture { inst, block: b });
                            captured.insert(v);
                        }
                        UseKind::StoredInto { loc } => {
                            edges
                                .entry(idx)
                                .or_default()
                                .push(EscapeEdge::Store { inst, block: b, loc });
                        }
                        // Field/element/length/φ uses are the ones SROA is
                        // built from; `sroa_plan` classifies them.
                        UseKind::Field { .. }
                        | UseKind::Elem
                        | UseKind::Length
                        | UseKind::EdgeArg => {}
                    }
                }
            }
            // A terminator that returns or throws an allocation.
            if let Some(term) = func.terminators.get(&b) {
                let edge = match term {
                    Terminator::Return { value: Some(v) } => by_result.get(v).map(|&idx| {
                        (idx, EscapeEdge::Return {
                            inst: InstId(u32::MAX),
                            block: b,
                        })
                    }),
                    Terminator::Throw { value: v } => by_result.get(v).map(|&idx| {
                        (idx, EscapeEdge::Throw {
                            inst: InstId(u32::MAX),
                            block: b,
                        })
                    }),
                    _ => None,
                };
                if let Some((idx, e)) = edge {
                    edges.entry(idx).or_default().push(e);
                }
            }
        }

        // ---- The final walk: record the virtual-object state at every
        //      observable edge, so a materialization map names the values
        //      that actually reach the edge. The fixed point has converged,
        //      so one forward pass in RPO is exact.
        let mut vobj_at: HashMap<InstId, VObj> = HashMap::new();
        {
            let edge_insts: BTreeSet<InstId> = edges
                .values()
                .flatten()
                .map(|e| e.inst())
                .filter(|i| *i != InstId(u32::MAX))
                .collect();
            if !edge_insts.is_empty() {
                let mut cur: HashMap<BlockId, VObj> = HashMap::new();
                for &b in &rpo {
                    let vin = meet_vobj(&preds, b, &cur);
                    let mut v = vin;
                    for &inst in func.blocks.get(&b).into_iter().flatten() {
                        if edge_insts.contains(&inst) {
                            vobj_at.insert(inst, v.clone());
                        }
                        let Some(op) = func.insts.get(&inst) else {
                            continue;
                        };
                        // A store defines no value but still writes through
                        // its container — the field it writes is exactly what
                        // a materialization map at a later edge has to carry.
                        if let Some(&r) = results.get(&inst) {
                            step_vobj(func, b, op, r, &mut v, &pts, &by_result);
                        } else {
                            step_vobj(func, b, op, ValueId(u32::MAX), &mut v, &pts, &by_result);
                        }
                    }
                    cur.insert(b, v);
                }
            }
        }

        for i in 0..allocs.len() {
            let (captured_v, identity_v) = {
                let a = &allocs[i];
                (captured.contains(&a.result), identity.contains(&a.result))
            };
            let plan = sroa_plan(
                func, &results, &pts, &forward, &edges, i as u32, &allocs[i],
            );
            let a = &mut allocs[i];
            a.captured = captured_v;
            a.identity_used = identity_v;
            a.sroa = plan;
        }

        PcEscapeResult {
            allocs,
            by_result,
            escape,
            pts,
            vobj_at,
            forward,
            edges,
            sweeps,
            converged,
        }
    }

    /// Raise value `v` to at least `level`. Returns whether it changed.
    fn raise_value(escape: &mut HashMap<ValueId, PcEscape>, v: ValueId, level: PcEscape) -> bool {
        let cur = escape.get(&v).copied().unwrap_or(PcEscape::NoEscape);
        let joined = cur.join(level);
        if joined != cur {
            escape.insert(v, joined);
            true
        } else {
            false
        }
    }

    /// Add `src`'s points-to set to `v`'s. Returns whether it changed.
    fn union_pts(
        pts: &mut HashMap<ValueId, BTreeSet<u32>>,
        v: ValueId,
        src: &BTreeSet<u32>,
    ) -> bool {
        if src.is_empty() {
            return false;
        }
        let dst = pts.entry(v).or_default();
        let before = dst.len();
        for &a in src {
            dst.insert(a);
        }
        dst.len() != before
    }

    /// The meet of a φ: the join of its operands' escape states and the union
    /// of their points-to sets.
    fn meet_phi(
        phi: &Phi,
        escape: &HashMap<ValueId, PcEscape>,
        pts: &HashMap<ValueId, BTreeSet<u32>>,
    ) -> (PcEscape, BTreeSet<u32>) {
        let mut e = PcEscape::NoEscape;
        let mut p: BTreeSet<u32> = BTreeSet::new();
        for (_, v) in &phi.operands {
            e = e.join(escape.get(v).copied().unwrap_or(PcEscape::HeapEscape));
            if let Some(s) = pts.get(v) {
                p.extend(s.iter().copied());
            }
        }
        (e, p)
    }

    /// The virtual-object meet at `b`: the field-wise join of the
    /// predecessors' exit states. A field two predecessors disagree on (or
    /// that one of them does not have) is `None` — unknown on this path.
    fn meet_vobj(
        preds: &HashMap<BlockId, Vec<BlockId>>,
        b: BlockId,
        vobj_out: &HashMap<BlockId, VObj>,
    ) -> VObj {
        let mut out: VObj = HashMap::new();
        let Some(ps) = preds.get(&b) else {
            return out;
        };
        // How many predecessors have contributed a state for each allocation.
        // The first contributor's state *is* the state; seeding with an
        // all-`None` vector instead would make a single-predecessor join
        // disagree with itself and throw away every stored field, which is
        // what made a load in a successor block look unforwardable.
        let mut contributed: HashMap<u32, usize> = HashMap::new();
        for p in ps {
            // A predecessor with no computed exit state yet (a back edge on
            // the first sweep) contributes nothing; the next sweep picks its
            // facts up.
            let Some(src) = vobj_out.get(p) else { continue };
            for (&idx, fields) in src {
                let n = contributed.entry(idx).or_insert(0);
                if *n == 0 {
                    out.insert(idx, fields.clone());
                } else {
                    let dst = out.entry(idx).or_default();
                    if dst.len() != fields.len() {
                        // A field-count change across the join: nothing is
                        // known about the longer object's tail.
                        let m = fields.len().max(dst.len());
                        *dst = vec![None; m];
                    } else {
                        for (d, s) in dst.iter_mut().zip(fields.iter()) {
                            *d = match (*d, *s) {
                                (Some(a), Some(x)) if a == x => Some(a),
                                _ => None,
                            };
                        }
                    }
                }
                *n += 1;
            }
        }
        out
    }// -----------------------------------------------------------------------
    // Use classification
    // -----------------------------------------------------------------------

    /// How an instruction uses one of its operand values. The classification
    /// is what turns "this value is an allocation" into "this allocation
    /// escapes, and here is the path it takes" (BASELINE §4.4).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum UseKind {
        /// Returned to the caller.
        Return,
        /// Thrown.
        Throw,
        /// Passed to a call.
        CallArg,
        /// The call target itself.
        Callee,
        /// Its identity is observed (`===`, `!==`, a relational comparison)
        /// or user code may run on it (arithmetic).
        Identity,
        /// Stored into another object's field/elements.
        StoredInto { loc: Location },
        /// Read from a statically-known field offset.
        Field { slot: u32 },
        /// Read from or written to a dynamic element index.
        Elem,
        /// Its length is read.
        Length,
        /// A φ operand or a branch condition: pointer movement only.
        EdgeArg,
    }

    /// Every operand of `op`, with how it is used. Total: an op with no
    /// operands yields an empty list, and an op this analysis does not model
    /// yields its operands as [`UseKind::Identity`] — the conservative
    /// classification, because an unmodeled op may do anything.
    pub fn uses_of(op: &PcOp) -> Vec<(ValueId, UseKind)> {
        let mut out: Vec<(ValueId, UseKind)> = Vec::new();
        match op {
            PcOp::Const { .. } | PcOp::Param { .. } | PcOp::Other => {}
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
                // JS arithmetic and comparison run `ToPrimitive` on object
                // operands, which is arbitrary user code.
                out.push((*a, UseKind::Identity));
                out.push((*b, UseKind::Identity));
            }
            PcOp::Neg { a } => out.push((*a, UseKind::Identity)),
            PcOp::Load { addr, offset } => {
                out.push((*addr, UseKind::Field { slot: 0 }));
                let _ = offset;
            }
            PcOp::Store {
                addr,
                offset,
                val,
            } => {
                out.push((*addr, UseKind::Field { slot: 0 }));
                let loc = match slot_of_offset(*offset) {
                    Some(slot) => Location::Field(*addr, slot as u32),
                    None => Location::Top,
                };
                out.push((*val, UseKind::StoredInto { loc }));
            }
            PcOp::Alloc { size } => out.push((*size, UseKind::EdgeArg)),
            PcOp::AllocArray { len } => out.push((*len, UseKind::EdgeArg)),
            PcOp::ArrayLength { arr } => out.push((*arr, UseKind::Length)),
            PcOp::LoadElem { arr, idx } => {
                out.push((*arr, UseKind::Elem));
                out.push((*idx, UseKind::EdgeArg));
            }
            PcOp::StoreElem { arr, idx, val } => {
                out.push((*arr, UseKind::Elem));
                out.push((*idx, UseKind::EdgeArg));
                out.push((*val, UseKind::StoredInto {
                    loc: Location::Elements(*arr),
                }));
            }
            PcOp::TypedArrayKind { arr, .. } => out.push((*arr, UseKind::Length)),
            PcOp::TypedArrayLoad { arr, idx } => {
                out.push((*arr, UseKind::Length));
                out.push((*idx, UseKind::EdgeArg));
            }
            PcOp::TypedArrayStore { arr, idx, val } => {
                out.push((*arr, UseKind::Length));
                out.push((*idx, UseKind::EdgeArg));
                out.push((*val, UseKind::StoredInto {
                    loc: Location::Elements(*arr),
                }));
            }
            PcOp::Phi { operands } => {
                for v in operands {
                    out.push((*v, UseKind::EdgeArg));
                }
            }
            PcOp::Branch { cond, .. } => out.push((*cond, UseKind::EdgeArg)),
            PcOp::Jump { .. } => {}
            PcOp::Return { val } => {
                if let Some(v) = val {
                    out.push((*v, UseKind::Return));
                }
            }
            PcOp::Throw { val } => out.push((*val, UseKind::Throw)),
            PcOp::Call { callee, args } => {
                out.push((*callee, UseKind::Callee));
                for a in args {
                    out.push((*a, UseKind::CallArg));
                }
            }
            PcOp::GetProp { obj, key } => {
                // A property read can run a getter or walk a proxy.
                out.push((*obj, UseKind::Identity));
                out.push((*key, UseKind::EdgeArg));
            }
            PcOp::SetProp { obj, key, val } => {
                out.push((*obj, UseKind::Identity));
                out.push((*key, UseKind::EdgeArg));
                out.push((*val, UseKind::StoredInto {
                    loc: Location::AllFields(*obj),
                }));
            }
        }
        out
    }

    // -----------------------------------------------------------------------
    // The transfer function
    // -----------------------------------------------------------------------

    /// One ordered walk of block `b`'s instructions, starting from the
    /// virtual-object state `vin`. Returns the block's exit state. Every rule
    /// is monotone in the incoming state, so the iteration reaches a fixed
    /// point.
    ///
    /// PC-SSA values are function-global (unlike Braun's block-local
    /// `VReg`s), so the transfer function's only cross-block obligation is
    /// the φ meet, already applied by the caller.
    #[allow(clippy::too_many_arguments)]
    fn transfer(
        func: &PcssaFunction,
        b: BlockId,
        mut vobj: VObj,
        results: &HashMap<InstId, ValueId>,
        by_result: &HashMap<ValueId, u32>,
        escape: &mut HashMap<ValueId, PcEscape>,
        pts: &mut HashMap<ValueId, BTreeSet<u32>>,
        glob: &mut Vec<PcEscape>,
        forward: &mut HashMap<InstId, ValueId>,
    ) -> VObj {
        // A block that carries only φ-nodes and a terminator has no entry in
        // `blocks` at all, but its terminator is still an observable edge:
        // returning a φ that merges two allocations escapes both of them.
        // Bailing out here would drop that, so the empty case falls through
        // to the terminator handling below instead of returning early.
        let empty: Vec<InstId> = Vec::new();
        let insts = func.blocks.get(&b).unwrap_or(&empty);
        for &inst in insts {
            let Some(op) = func.insts.get(&inst) else {
                continue;
            };
            let r = match results.get(&inst) {
                Some(&v) => v,
                // An op that defines nothing — a store, a branch, a
                // terminator-shaped op sitting in the block list — still has
                // effects on its operands, and a store still writes through
                // its container. Skipping it here would silently drop the
                // field value that makes a later load forwardable.
                None => {
                    apply_operands(op, escape, pts, glob);
                    apply_store(op, &mut vobj, by_result, escape, pts, glob);
                    continue;
                }
            };
            match op {
                // ---- A fresh allocation starts at the bottom. ----
                //
                // The allocation's index comes from the pre-computed
                // `by_result` map, never from `glob.len()`: `transfer` runs
                // once per sweep, so growing the lattice here would hand every
                // sweep a different index and the fixed point would never
                // converge. `glob` is seeded once by `analyze`.
                PcOp::Alloc { size } => {
                    let n = alloc_field_count(func, b, *size).unwrap_or(0);
                    let idx = by_result.get(&r).copied().unwrap_or(u32::MAX);
                    escape.insert(r, PcEscape::NoEscape);
                    pts.insert(r, BTreeSet::from([idx]));
                    vobj.insert(idx, vec![None; n as usize]);
                }
                PcOp::AllocArray { .. } => {
                    let idx = by_result.get(&r).copied().unwrap_or(u32::MAX);
                    escape.insert(r, PcEscape::NoEscape);
                    pts.insert(r, BTreeSet::from([idx]));
                    // Arrays are not scalar-replaced by this pass, so their
                    // virtual object carries no fields.
                    vobj.insert(idx, Vec::new());
                }

                // ---- A parameter's provenance belongs to the caller. ----
                PcOp::Param { .. } => {
                    raise_value(escape, r, PcEscape::HeapEscape);
                }
                PcOp::Const { .. } => {
                    escape.entry(r).or_insert(PcEscape::NoEscape);
                }

                // ---- Sinks: the value leaves this frame. ----
                PcOp::Return { val: Some(v) } => {
                    sink(escape, pts, glob, *v, PcEscape::HeapEscape);
                }
                PcOp::Return { val: None } | PcOp::Jump { .. } => {}
                PcOp::Throw { val } => {
                    sink(escape, pts, glob, *val, PcEscape::HeapEscape);
                }
                PcOp::Call { callee, args } => {
                    // The callee is read; a callee we cannot prove innocent
                    // may retain the argument, which is exactly `ArgEscape`.
                    sink(escape, pts, glob, *callee, PcEscape::HeapEscape);
                    for a in args {
                        sink(escape, pts, glob, *a, PcEscape::ArgEscape);
                    }
                    // The call's result comes from the callee: opaque.
                    raise_value(escape, r, PcEscape::HeapEscape);
                }

                // ---- A store makes the container point at the value's
                //      targets and hands them the container's escape state.
                //      It also updates the virtual object, which is what
                //      makes a later load forwardable. ----
                PcOp::Store { .. }
                | PcOp::StoreElem { .. }
                | PcOp::TypedArrayStore { .. }
                | PcOp::SetProp { .. } => {
                    apply_store(op, &mut vobj, by_result, escape, pts, glob);
                }

                // ---- A load forwards through the virtual object. ----
                PcOp::Load { addr, offset } => {
                    if let Some(v) = vobj_forward(&vobj, pts, *addr, *offset) {
                        forward.insert(inst, v);
                    }
                    let p = load_pts(&vobj, pts, *addr, *offset);
                    union_pts(pts, r, &p);
                }
                PcOp::LoadElem { arr: obj, .. }
                | PcOp::TypedArrayLoad { arr: obj, .. } => {
                    // A dynamic offset cannot be forwarded; the result may
                    // point at whatever the container points at.
                    let p = pts.get(obj).cloned().unwrap_or_default();
                    union_pts(pts, r, &p);
                }
                PcOp::GetProp { obj, .. } => {
                    // A property read can run a getter or walk a proxy trap,
                    // which is user code this analysis cannot see through: the
                    // receiver leaves this frame's control. (F3: the fact that
                    // the shape is known does not make the read effect-free.)
                    sink(escape, pts, glob, *obj, PcEscape::HeapEscape);
                    let p = pts.get(obj).cloned().unwrap_or_default();
                    union_pts(pts, r, &p);
                }

                // ---- The op-form φ. It is a merge, so it inherits both the
                //      escape state and the points-to set of every operand:
                //      dropping either would let a pointer that round-trips
                //      through a φ lose its provenance. ----
                PcOp::Phi { operands } => {
                    let mut e = PcEscape::NoEscape;
                    let mut p: BTreeSet<u32> = BTreeSet::new();
                    for v in operands {
                        e = e.join(escape.get(v).copied().unwrap_or(PcEscape::HeapEscape));
                        if let Some(s) = pts.get(v) {
                            p.extend(s.iter().copied());
                        }
                    }
                    raise_value(escape, r, e);
                    union_pts(pts, r, &p);
                }

                // ---- Scalars: not pointers to any allocation. ----
                PcOp::ArrayLength { .. }
                | PcOp::TypedArrayKind { .. }
                | PcOp::Branch { .. }
                | PcOp::Other => {
                    escape.entry(r).or_insert(PcEscape::NoEscape);
                }

                // ---- Ops that may run user code on their operands. ----
                PcOp::Add { .. }
                | PcOp::Sub { .. }
                | PcOp::Mul { .. }
                | PcOp::Div { .. }
                | PcOp::Mod { .. }
                | PcOp::Neg { .. }
                | PcOp::CheckedAdd { .. }
                | PcOp::CheckedMul { .. }
                | PcOp::Eq { .. }
                | PcOp::Ne { .. }
                | PcOp::Lt { .. }
                | PcOp::Le { .. }
                | PcOp::Gt { .. }
                | PcOp::Ge { .. } => {
                    // JS arithmetic and comparison run `ToPrimitive` on
                    // object operands, which is arbitrary user code: the
                    // operand leaves this frame's control.
                    for (v, _) in uses_of(op) {
                        sink(escape, pts, glob, v, PcEscape::HeapEscape);
                    }
                    escape.entry(r).or_insert(PcEscape::NoEscape);
                }
            }
        }

        // ---- The terminator. A block's exit is an observable edge in its
        //      own right: a returned or thrown value leaves the frame, and a
        //      branch condition is compared, which runs `ToPrimitive` on an
        //      object operand. Skipping this would let an allocation that is
        //      returned look local.
        if let Some(term) = func.terminators.get(&b) {
            match term {
                Terminator::Return { value: Some(v) } => {
                    sink(escape, pts, glob, *v, PcEscape::HeapEscape);
                }
                Terminator::Throw { value: v } => {
                    sink(escape, pts, glob, *v, PcEscape::HeapEscape);
                }
                Terminator::CondBranch { cond, .. } => {
                    sink(escape, pts, glob, *cond, PcEscape::HeapEscape);
                }
                Terminator::Switch { disc, .. } => {
                    sink(escape, pts, glob, *disc, PcEscape::HeapEscape);
                }
                Terminator::Return { value: None }
                | Terminator::Jump { .. }
                | Terminator::TryEnter { .. }
                | Terminator::Unreachable => {}
            }
        }
        vobj
    }

    /// The container-side effect of a store, shared by the two paths a store can
/// take through `transfer`: one where the op defines a value, and one where
/// it does not (a `Store` never does, so it always takes the second).
    ///
    /// A store at a statically-known offset records the field value in the
    /// virtual object — that record is the whole reason a later load can be
    /// forwarded. A store at a dynamic offset cannot, and invalidates every
    /// field of the containers it may touch.
    fn apply_store(
        op: &PcOp,
        vobj: &mut VObj,
        by_result: &HashMap<ValueId, u32>,
        escape: &mut HashMap<ValueId, PcEscape>,
        pts: &mut HashMap<ValueId, BTreeSet<u32>>,
        glob: &mut Vec<PcEscape>,
    ) {
        match op {
            PcOp::Store {
                addr,
                offset,
                val,
            } => store_into(vobj, by_result, *addr, *offset, *val, pts, glob),
            PcOp::StoreElem { arr, val, .. }
            | PcOp::TypedArrayStore { arr, val, .. }
            | PcOp::SetProp {
                obj: arr,
                val,
                ..
            } => store_dynamic(by_result, *arr, *val, escape, pts, glob),
            _ => {}
        }
    }

    /// Apply an op's operand effects without a result value of its own (a
    /// terminator-shaped op sitting in a block's instruction list).
    fn apply_operands(
        op: &PcOp,
        escape: &mut HashMap<ValueId, PcEscape>,
        pts: &mut HashMap<ValueId, BTreeSet<u32>>,
        glob: &mut Vec<PcEscape>,
    ) {
        for (v, kind) in uses_of(op) {
            match kind {
                UseKind::Return | UseKind::Throw | UseKind::Identity | UseKind::Callee => {
                    sink(escape, pts, glob, v, PcEscape::HeapEscape);
                }
                UseKind::CallArg => {
                    sink(escape, pts, glob, v, PcEscape::ArgEscape);
                }
                UseKind::StoredInto { .. } | UseKind::Field { .. } | UseKind::Elem => {
                    // A store's container/val effects are applied by the
                    // store rules; here only the value side matters, and a
                    // store into a non-escaping container keeps the value in
                    // the frame. `store_into`/`store_dynamic` handle the
                    // container's state, so nothing to raise here.
                    let _ = v;
                }
                UseKind::Length | UseKind::EdgeArg => {}
            }
        }
    }

    /// Raise `v` and every allocation it may point to to at least `level`.
    /// Returns whether any state changed.
    fn sink(
        escape: &mut HashMap<ValueId, PcEscape>,
        pts: &HashMap<ValueId, BTreeSet<u32>>,
        glob: &mut Vec<PcEscape>,
        v: ValueId,
        level: PcEscape,
    ) -> bool {
        let mut changed = raise_value(escape, v, level);
        if let Some(set) = pts.get(&v) {
            for &a in set {
                if let Some(slot) = glob.get_mut(a as usize) {
                    let joined = slot.join(level);
                    if joined != *slot {
                        *slot = joined;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// The field slot a constant byte offset names, when it is a valid
    /// 8-aligned offset past the 8-byte header.
    fn slot_of_offset(offset: i64) -> Option<usize> {
        if offset < 8 || offset % 8 != 0 {
            return None;
        }
        Some(((offset - 8) / 8) as usize)
    }

    /// A store at a statically-known offset: route the value's targets into
    /// the container's points-to set, raise them to the container's escape
    /// state, and record the field value in the virtual object.
    #[allow(clippy::too_many_arguments)]
    fn store_into(
        vobj: &mut VObj,
        by_result: &HashMap<ValueId, u32>,
        addr: ValueId,
        offset: i64,
        val: ValueId,
        pts: &mut HashMap<ValueId, BTreeSet<u32>>,
        glob: &mut Vec<PcEscape>,
    ) {
        // The value's targets become the container's targets.
        let vpts = pts.get(&val).cloned().unwrap_or_default();
        let mut targets = vpts;
        if let Some(&i) = by_result.get(&val) {
            targets.insert(i);
        }
        union_pts(pts, addr, &targets);

        // The container's escape state — but only when the container is
        // itself an allocation this analysis tracks. Anything else (a
        // parameter, a constant, a value from a call) is a pointer the
        // analysis cannot see through, so the store is a store into the
        // heap whatever offset it names. Testing `pts` here instead would be
        // circular: the union above just put the value's targets into it.
        let container = match by_result.get(&addr) {
            Some(&i) => glob.get(i as usize).copied().unwrap_or(PcEscape::HeapEscape),
            None => PcEscape::HeapEscape,
        };
        for &a in &targets {
            if let Some(slot) = glob.get_mut(a as usize) {
                let joined = slot.join(container);
                if joined != *slot {
                    *slot = joined;
                }
            }
        }

        // Virtual-object update: only when the pointer names exactly one
        // tracked allocation and the offset names one of its fields.
        if let Some(slot) = slot_of_offset(offset) {
            if let Some(&idx) = pts.get(&addr).and_then(|s| s.iter().next()) {
                if pts.get(&addr).map(|s| s.len()) == Some(1) {
                    if let Some(fields) = vobj.get_mut(&idx) {
                        if slot < fields.len() {
                            fields[slot] = Some(val);
                        }
                    }
                }
            }
        }
    }

    /// A store at a dynamic offset: the container points at the value's
    /// targets and hands them its escape state, but no field is forwarded.
    fn store_dynamic(
        by_result: &HashMap<ValueId, u32>,
        arr: ValueId,
        val: ValueId,
        escape: &mut HashMap<ValueId, PcEscape>,
        pts: &mut HashMap<ValueId, BTreeSet<u32>>,
        glob: &mut Vec<PcEscape>,
    ) {
        let vpts = pts.get(&val).cloned().unwrap_or_default();
        let mut targets = vpts;
        if let Some(&i) = by_result.get(&val) {
            targets.insert(i);
        }
        union_pts(pts, arr, &targets);
        let container = match pts.get(&arr) {
            Some(s) if !s.is_empty() => escape.get(&arr).copied().unwrap_or(PcEscape::HeapEscape),
            _ => PcEscape::HeapEscape,
        };
        for &a in &targets {
            if let Some(slot) = glob.get_mut(a as usize) {
                let joined = slot.join(container);
                if joined != *slot {
                    *slot = joined;
                }
            }
        }
    }

    /// The value a load at `offset` through `addr` forwards to, when the read
    /// is unambiguous: exactly one tracked allocation in the pointer's
    /// points-to set, and exactly one reaching store for that field.
    fn vobj_forward(
        vobj: &VObj,
        pts: &HashMap<ValueId, BTreeSet<u32>>,
        addr: ValueId,
        offset: i64,
    ) -> Option<ValueId> {
        let slot = slot_of_offset(offset)?;
        let s = pts.get(&addr)?;
        if s.len() != 1 {
            return None;
        }
        let idx = *s.iter().next()?;
        let fields = vobj.get(&idx)?;
        match fields.get(slot) {
            Some(Some(v)) => Some(*v),
            _ => None,
        }
    }

    /// The points-to set of a load at `offset` through `addr`.
    fn load_pts(
        vobj: &VObj,
        pts: &HashMap<ValueId, BTreeSet<u32>>,
        addr: ValueId,
        offset: i64,
    ) -> BTreeSet<u32> {
        let base = pts.get(&addr).cloned().unwrap_or_default();
        let Some(slot) = slot_of_offset(offset) else {
            return base;
        };
        let mut out: BTreeSet<u32> = BTreeSet::new();
        for &idx in &base {
            match vobj.get(&idx) {
                // The allocation is not live in this state: fall back to the
                // container's targets, which is sound.
                None => out.extend(base.iter().copied()),
                Some(fields) => match fields.get(slot) {
                    // The offset is past the fields this analysis knows: same
                    // sound fallback.
                    None => out.extend(base.iter().copied()),
                    // The field holds a known value: the load may point at
                    // whatever that value points at.
                    Some(Some(v)) => {
                        if let Some(p) = pts.get(v) {
                            out.extend(p.iter().copied());
                        }
                    }
                    // The field is unwritten on this path, so it reads
                    // `undefined` — a fresh value that points at nothing.
                    // Falling back to the container's targets here would be
                    // sound but needlessly pessimistic: it would make every
                    // read-before-write object look like it escapes.
                    Some(None) => {}
                },
            }
        }
        out
    }// -----------------------------------------------------------------------
    // The SROA plan
    // -----------------------------------------------------------------------

    /// Decide whether allocation `idx` can be broken into registers, and how.
    /// Every `Blocked` reason is a *proof failure*, not a heuristic: the
    /// caller keeps the allocation and the generic path stays available.
    fn sroa_plan(
        func: &PcssaFunction,
        results: &HashMap<InstId, ValueId>,
        pts: &HashMap<ValueId, BTreeSet<u32>>,
        forward: &HashMap<InstId, ValueId>,
        edges: &HashMap<u32, Vec<EscapeEdge>>,
        idx: u32,
        alloc: &PcAlloc,
    ) -> PcSroaPlan {
        // A non-escaping verdict is the whole premise. Anything the fixed
        // point could not prove keeps its allocation.
        if !alloc.escape.is_no_escape() {
            return PcSroaPlan::Blocked(escape_block_reason(alloc.escape));
        }
        // Identity observation (`===`, a relational comparison, arithmetic)
        // means the object must exist as an object at that point.
        if alloc.identity_used {
            return PcSroaPlan::Blocked("identity observed");
        }
        // A capture (a call argument, a closure, an unmodeled op) hands the
        // pointer somewhere this analysis cannot follow.
        if alloc.captured {
            return PcSroaPlan::Blocked("captured");
        }
        // Any observable edge needs a real object at that point.
        if !edges.get(&idx).map(|e| e.is_empty()).unwrap_or(true) {
            return PcSroaPlan::Blocked("reaches an observable edge");
        }
        let Some(n) = alloc.field_count() else {
            return PcSroaPlan::Blocked(match alloc.kind {
                PcAllocKind::Array { .. } => "arrays are not scalar-replaced",
                PcAllocKind::Object { .. } => "size is not a readable constant",
            });
        };
        if n as usize > SROA_MAX_FIELDS {
            return PcSroaPlan::Blocked("too many fields");
        }

        let mut fields: Vec<PcField> = (0..n)
            .map(|i| PcField {
                index: i,
                ty: Type::JxValue,
                ever_stored: false,
                ever_loaded: false,
            })
            .collect();
        let mut unforwardable = false;

        for insts in func.blocks.values() {
            for &inst in insts {
                let Some(op) = func.insts.get(&inst) else {
                    continue;
                };
                let r = results.get(&inst).copied();
                match op {
                    PcOp::Store { addr, offset, .. } => {
                        if !may_point_at(pts, idx, *addr) {
                            continue;
                        }
                        let Some(slot) = slot_of_offset(*offset) else {
                            return PcSroaPlan::Blocked("accessed at the object header");
                        };
                        let Some(f) = fields.get_mut(slot) else {
                            return PcSroaPlan::Blocked("field offset outside the object");
                        };
                        f.ever_stored = true;
                    }
                    PcOp::Load { addr, offset } => {
                        if !may_point_at(pts, idx, *addr) {
                            continue;
                        }
                        let Some(slot) = slot_of_offset(*offset) else {
                            return PcSroaPlan::Blocked("accessed at the object header");
                        };
                        let Some(f) = fields.get_mut(slot) else {
                            return PcSroaPlan::Blocked("field offset outside the object");
                        };
                        f.ever_loaded = true;
                        // A load this analysis cannot forward to a single
                        // reaching store cannot be replaced by a register.
                        // Recorded rather than returned so that the more
                        // specific "read before written" diagnosis wins.
                        if forward.get(&inst).is_none() {
                            unforwardable = true;
                        }
                    }
                    // A dynamic access through the object's pointer means the
                    // field layout is not what the offsets claim.
                    PcOp::LoadElem { arr, .. }
                    | PcOp::StoreElem { arr, .. }
                    | PcOp::GetProp { obj: arr, .. }
                    | PcOp::SetProp { obj: arr, .. }
                    | PcOp::ArrayLength { arr }
                    | PcOp::TypedArrayLoad { arr, .. }
                    | PcOp::TypedArrayStore { arr, .. }
                    | PcOp::TypedArrayKind { arr, .. } => {
                        if may_point_at(pts, idx, *arr) {
                            return PcSroaPlan::Blocked("accessed through a dynamic offset");
                        }
                    }
                    _ => {
                        let _ = r;
                    }
                }
            }
        }

        // A field that is read but never written reads `undefined`. Promoting
        // it means substituting a constant, which is sound, but only when the
        // read is forwardable — and an uninitialized field is not. Keep the
        // allocation instead of guessing.
        if fields.iter().any(|f| f.ever_loaded && !f.ever_stored) {
            return PcSroaPlan::Blocked("a field is read before it is written");
        }
        if unforwardable {
            return PcSroaPlan::Blocked("a field read is not forwardable");
        }
        PcSroaPlan::Object { fields }
    }

    /// The reason a non-`NoEscape` state blocks promotion.
    fn escape_block_reason(e: PcEscape) -> &'static str {
        match e {
            PcEscape::NoEscape => "not classified",
            PcEscape::ArgEscape => "passed to a call",
            PcEscape::HeapEscape => "escapes",
        }
    }

    /// Whether `v` *may* name allocation `idx`. The points-to sets are a
    /// may-analysis, so "may" is the sound answer: an access that could touch
    /// this allocation is treated as touching it.
    fn may_point_at(pts: &HashMap<ValueId, BTreeSet<u32>>, idx: u32, v: ValueId) -> bool {
        pts.get(&v).map(|s| s.contains(&idx)).unwrap_or(false)
    }

    // -----------------------------------------------------------------------
    // Materialization maps
    // -----------------------------------------------------------------------

    /// The field values of allocation `idx` reaching instruction `inst`, as a
    /// [`MaterializationMap`]. `None` when the allocation is not tracked at
    /// that point (it is not live there, or the state is unknown).
    ///
    /// A materialization map is the *reassembly recipe* for an object that
    /// has been broken into registers but must become a real object again —
    /// at a return, a store into another object, a call argument, a throw, or
    /// an identity comparison (BASELINE §4.4: "every return, store, capture,
    /// identity and exception path"). The independent verifier in
    /// `verify/escape.rs` re-derives each map from the IR rather than
    /// trusting this one.
    pub fn materialization_map(
        res: &PcEscapeResult,
        idx: u32,
        inst: InstId,
    ) -> Option<MaterializationMap> {
        let alloc = res.allocs.get(idx as usize)?;
        let n = alloc.field_count()? as usize;
        let vobj = res.vobj_at(inst)?;
        let fields = vobj.get(&idx)?;
        if fields.len() != n {
            return None;
        }
        let mut entries: Vec<(FieldId, ValueId)> = Vec::new();
        for (i, f) in fields.iter().enumerate() {
            // An unwritten field reads `undefined`; the map says so by
            // omitting it, and the consumer materializes `undefined`.
            if let Some(v) = f {
                entries.push((FieldId(i as u32), *v));
            }
        }
        let mut virtual_objects: BTreeMap<VirtualObjId, Vec<(FieldId, ValueId)>> = BTreeMap::new();
        virtual_objects.insert(VirtualObjId(idx), entries);
        Some(MaterializationMap {
            boundary: inst,
            virtual_objects,
        })
    }

    /// Every materialization map the analysis derived, in a deterministic
    /// order: allocation index, then instruction.
    ///
    /// An allocation with no observable edge needs no map — that is exactly
    /// what makes it promotable — so the empty result for a fully local
    /// object is the correct answer, not a gap.
    pub fn materializations(res: &PcEscapeResult) -> Vec<MaterializationMap> {
        let mut out: Vec<MaterializationMap> = Vec::new();
        for idx in 0..res.allocs.len() as u32 {
            for e in res.edges_of(idx) {
                if let Some(m) = materialization_map(res, idx, e.inst()) {
                    out.push(m);
                }
            }
        }
        out
    }

    // -----------------------------------------------------------------------
    // Facts
    // -----------------------------------------------------------------------

    /// The proof facts this analysis can witness for value `v`, in grammar
    /// order. Only facts the fixed point actually proved are returned: an
    /// allocation the analysis could not classify yields nothing, and the
    /// caller must treat that as "not proven", never as a guess.
    ///
    /// `NoCapture` and `IdentityPreserved` are only claimed alongside
    /// `NoEscape`, because they are the two properties that make scalar
    /// replacement legal *in addition to* non-escape: nothing may retain the
    /// pointer, and nothing may observe which object it is.
    pub fn facts_for(res: &PcEscapeResult, v: ValueId) -> Vec<Fact> {
        let mut out: Vec<Fact> = Vec::new();
        let Some(alloc) = res.alloc_of(v) else {
            return out;
        };
        if !alloc.escape.is_no_escape() {
            return out;
        }
        out.push(Fact::NoEscape(v));
        if !alloc.captured {
            out.push(Fact::NoCapture(v));
        }
        if !alloc.identity_used {
            out.push(Fact::IdentityPreserved(v));
        }
        out
    }

    /// Every fact the analysis witnesses, in a deterministic order.
    pub fn all_facts(res: &PcEscapeResult) -> Vec<Fact> {
        let mut out: Vec<Fact> = Vec::new();
        for a in &res.allocs {
            out.extend(facts_for(res, a.result));
        }
        out
    }

    /// Project an escape fact onto the DPS plan's `FactRef`. `None` when the
    /// plan format cannot name this fact — reported, never approximated.
    ///
    /// The plan vocabulary (`ir/summary/dps.rs::FactRef`) currently carries
    /// the T1 numeric families only; escape families have no variant there
    /// yet, so every escape fact projects to `None`. This mirrors
    /// `ic/guard_recipes.rs`, and it is deliberate: silently dropping a fact
    /// a consumer cannot read is how a proof gets lost.
    pub fn to_fact_ref(f: &Fact) -> Option<FactRef> {
        match f {
            Fact::NoEscape(_) | Fact::NoCapture(_) | Fact::IdentityPreserved(_) => None,
            _ => None,
        }
    }

    /// The escape facts for value `v` that the DPS plan format can name.
    pub fn fact_refs_for(res: &PcEscapeResult, v: ValueId) -> Vec<FactRef> {
        facts_for(res, v).iter().filter_map(to_fact_ref).collect()
    }/// One virtual-object step with no lattice side effects: the same field
    /// bookkeeping `transfer` performs, replayed over the converged
    /// points-to sets so the state at an edge instruction is exact.
    fn step_vobj(
        func: &PcssaFunction,
        b: BlockId,
        op: &PcOp,
        r: ValueId,
        vobj: &mut VObj,
        pts: &HashMap<ValueId, BTreeSet<u32>>,
        by_result: &HashMap<ValueId, u32>,
    ) {
        match op {
            PcOp::Alloc { size } => {
                let n = alloc_field_count(func, b, *size).unwrap_or(0);
                let idx = by_result.get(&r).copied().unwrap_or(u32::MAX);
                vobj.insert(idx, vec![None; n as usize]);
            }
            PcOp::AllocArray { .. } => {
                let idx = by_result.get(&r).copied().unwrap_or(u32::MAX);
                vobj.insert(idx, Vec::new());
            }
            PcOp::Store {
                addr,
                offset,
                val,
            } => {
                if let Some(slot) = slot_of_offset(*offset) {
                    if pts.get(addr).map(|s| s.len()) == Some(1) {
                        if let Some(&idx) = pts.get(addr).and_then(|s| s.iter().next()) {
                            if let Some(fields) = vobj.get_mut(&idx) {
                                if slot < fields.len() {
                                    fields[slot] = Some(*val);
                                }
                            }
                        }
                    }
                }
            }
            // A dynamic store invalidates every field of the containers it
            // may touch: nothing is known afterwards.
            PcOp::StoreElem { arr, .. }
            | PcOp::TypedArrayStore { arr, .. }
            | PcOp::SetProp { obj: arr, .. } => {
                if let Some(s) = pts.get(arr) {
                    for &idx in s {
                        if let Some(fields) = vobj.get_mut(&idx) {
                            for f in fields.iter_mut() {
                                *f = None;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // -----------------------------------------------------------------------
    // Promotion
    // -----------------------------------------------------------------------

    /// Rewrite `func` so every promotable allocation disappears: its `Alloc`
    /// is deleted, each field `Load` is replaced by the value the reaching
    /// `Store` put there, and each field `Store` is deleted.
    ///
    /// This is the only function in the module that changes the IR, and it
    /// never changes it unsoundly: it returns a *faithful copy* of `func`
    /// whenever any part of the rewrite is not provably value-preserving.
    /// The caller is expected to re-check the result with
    /// `verify/escape.rs` before installing it, and to fall back to the
    /// untouched copy when that check fails.
    ///
    /// What "provably value-preserving" means here, concretely:
    ///
    /// * the allocation is `NoEscape`, uncaptured, identity-unobserved and
    ///   has no observable edge — so no code outside the field accesses can
    ///   tell the object existed;
    /// * every field `Load` forwards to exactly one reaching `Store`, so the
    ///   substituted value is the value the load would have read;
    /// * every field `Store` targets a field inside the object, so deleting
    ///   it deletes nothing observable;
    /// * the allocation's pointer is used by nothing except those field
    ///   accesses.
    pub fn promote(func: &PcssaFunction, res: &PcEscapeResult) -> PcssaFunction {
        // ---- Which allocations may be deleted. ----
        let mut promoted: BTreeSet<u32> = BTreeSet::new();
        for (i, a) in res.allocs.iter().enumerate() {
            if a.is_promotable() {
                promoted.insert(i as u32);
            }
        }
        if promoted.is_empty() {
            return func.clone();
        }

        let results = inst_results(func);
        let pts = res.points_to_sets();

        /// The single allocation a pointer names, when that allocation is one
        /// this rewrite may delete. `None` for anything else.
        fn deletable_target(
            pts: &HashMap<ValueId, BTreeSet<u32>>,
            promoted: &BTreeSet<u32>,
            addr: ValueId,
        ) -> Option<u32> {
            let s = pts.get(&addr)?;
            if s.len() != 1 {
                return None;
            }
            let idx = *s.iter().next()?;
            promoted.contains(&idx).then_some(idx)
        }

        /// The field slot an offset names inside an `n`-field object.
        fn field_slot(offset: i64, n: u32) -> Option<usize> {
            let slot = slot_of_offset(offset)?;
            (slot < n as usize).then_some(slot)
        }

        // ---- Decide the rewrite, or refuse it wholesale. ----
        let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
        let mut drop: BTreeSet<InstId> = BTreeSet::new();
        for insts in func.blocks.values() {
            for &inst in insts {
                let Some(op) = func.insts.get(&inst) else {
                    continue;
                };
                let r = results.get(&inst).copied();
                match op {
                    PcOp::Load { addr, offset } => {
                        let Some(idx) = deletable_target(pts, &promoted, *addr) else {
                            continue;
                        };
                        let n = match res.allocs.get(idx as usize).and_then(|a| a.field_count()) {
                            Some(n) => n,
                            None => return func.clone(),
                        };
                        if field_slot(*offset, n).is_none() {
                            return func.clone();
                        }
                        let Some(r) = r else {
                            return func.clone();
                        };
                        // An unforwardable read cannot be replaced by a
                        // register: refuse rather than guess.
                        let Some(v) = res.forwarded(inst) else {
                            return func.clone();
                        };
                        subst.insert(r, v);
                        drop.insert(inst);
                    }
                    PcOp::Store { addr, offset, .. } => {
                        let Some(idx) = deletable_target(pts, &promoted, *addr) else {
                            continue;
                        };
                        let n = match res.allocs.get(idx as usize).and_then(|a| a.field_count()) {
                            Some(n) => n,
                            None => return func.clone(),
                        };
                        if field_slot(*offset, n).is_none() {
                            return func.clone();
                        }
                        drop.insert(inst);
                    }
                    PcOp::Alloc { .. } | PcOp::AllocArray { .. } => {
                        if let Some(idx) = r.and_then(|v| res.alloc_index_of(v)) {
                            if promoted.contains(&idx) {
                                drop.insert(inst);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // ---- The pointer of a promoted allocation must be used by nothing
        //      but the field accesses above. Anything else — a call, a
        //      comparison, a return, a φ, a store into another object —
        //      would observe the object, so nothing is promoted.
        for (i, alloc) in res.allocs.iter().enumerate() {
            if !promoted.contains(&(i as u32)) {
                continue;
            }
            let mut uses: Vec<(ValueId, UseKind)> = Vec::new();
            for op in func.insts.values() {
                uses.extend(uses_of(op));
            }
            for t in func.terminators.values() {
                uses.extend(terminator_uses(t));
            }
            for p in func.phis.values().flatten() {
                for v in p.operands.values() {
                    uses.push((*v, UseKind::EdgeArg));
                }
            }
            for (v, kind) in uses {
                if v != alloc.result {
                    continue;
                }
                // Field accesses are exactly the ones being rewritten.
                if !matches!(kind, UseKind::Field { .. } | UseKind::Elem) {
                    return func.clone();
                }
            }
        }

        // ---- Apply the rewrite. ----
        let mut out = func.clone();
        for insts in out.blocks.values_mut() {
            insts.retain(|i| !drop.contains(i));
        }
        for i in &drop {
            out.insts.remove(i);
        }
        out.value_defs.retain(|_, d| {
            !matches!(d, crate::ir::pcssa::value::ValueDefinition::Instruction(i) if drop.contains(i))
        });
        for op in out.insts.values_mut() {
            rewrite_operands(op, &subst);
        }
        for term in out.terminators.values_mut() {
            rewrite_terminator(term, &subst);
        }
        for phi in out.phis.values_mut().flatten() {
            for v in phi.operands.values_mut() {
                if let Some(&to) = subst.get(v) {
                    *v = to;
                }
            }
        }
        out
    }

    /// The values a terminator consumes.
    pub fn terminator_uses(term: &Terminator) -> Vec<(ValueId, UseKind)> {
        let mut out: Vec<(ValueId, UseKind)> = Vec::new();
        match term {
            Terminator::CondBranch { cond, .. } => out.push((*cond, UseKind::EdgeArg)),
            Terminator::Switch { disc, .. } => out.push((*disc, UseKind::EdgeArg)),
            Terminator::Return { value: Some(v) } => out.push((*v, UseKind::Return)),
            Terminator::Throw { value: v } => out.push((*v, UseKind::Throw)),
            Terminator::Jump { .. }
            | Terminator::TryEnter { .. }
            | Terminator::Unreachable
            | Terminator::Return { value: None } => {}
        }
        out
    }

    /// Rewrite every operand of `op` through `subst`, following chains.
    fn rewrite_operands(op: &mut PcOp, subst: &HashMap<ValueId, ValueId>) {
        fn resolve(v: &mut ValueId, subst: &HashMap<ValueId, ValueId>) {
            let mut cur = *v;
            let mut guard = 0usize;
            while let Some(&next) = subst.get(&cur) {
                if next == cur || guard > subst.len() + 1 {
                    break;
                }
                cur = next;
                guard += 1;
            }
            *v = cur;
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
                resolve(a, subst);
                resolve(b, subst);
            }
            PcOp::Neg { a } | PcOp::Alloc { size: a } | PcOp::AllocArray { len: a } => {
                resolve(a, subst)
            }
            PcOp::Load { addr, .. } => resolve(addr, subst),
            PcOp::Store { addr, val, .. } => {
                resolve(addr, subst);
                resolve(val, subst);
            }
            PcOp::ArrayLength { arr } | PcOp::TypedArrayKind { arr, .. } => resolve(arr, subst),
            PcOp::LoadElem { arr, idx } | PcOp::TypedArrayLoad { arr, idx } => {
                resolve(arr, subst);
                resolve(idx, subst);
            }
            PcOp::StoreElem { arr, idx, val } | PcOp::TypedArrayStore { arr, idx, val } => {
                resolve(arr, subst);
                resolve(idx, subst);
                resolve(val, subst);
            }
            PcOp::Phi { operands } => {
                for v in operands.iter_mut() {
                    resolve(v, subst);
                }
            }
            PcOp::Branch { cond, .. } => resolve(cond, subst),
            PcOp::Return { val } => {
                if let Some(v) = val {
                    resolve(v, subst);
                }
            }
            PcOp::Throw { val } => resolve(val, subst),
            PcOp::Call { callee, args } => {
                resolve(callee, subst);
                for a in args.iter_mut() {
                    resolve(a, subst);
                }
            }
            PcOp::GetProp { obj, key } => {
                resolve(obj, subst);
                resolve(key, subst);
            }
            PcOp::SetProp { obj, key, val } => {
                resolve(obj, subst);
                resolve(key, subst);
                resolve(val, subst);
            }
        }
    }

    /// Rewrite every value a terminator consumes.
    fn rewrite_terminator(term: &mut Terminator, subst: &HashMap<ValueId, ValueId>) {
        fn resolve(v: &mut ValueId, subst: &HashMap<ValueId, ValueId>) {
            if let Some(&to) = subst.get(v) {
                *v = to;
            }
        }
        match term {
            Terminator::CondBranch { cond, .. } => resolve(cond, subst),
            Terminator::Switch { disc, .. } => resolve(disc, subst),
            Terminator::Return { value } => {
                if let Some(v) = value {
                    resolve(v, subst);
                }
            }
            Terminator::Throw { value: v } => resolve(v, subst),
            Terminator::Jump { .. } | Terminator::TryEnter { .. } | Terminator::Unreachable => {}
        }
    }

    // -----------------------------------------------------------------------
    // Witness and adversarial tests
    //
    // Every "not promoted" case below is an adversarial one: it is a shape a
    // real program produces, and the only acceptable answer is that the
    // allocation survives. A pass that promotes any of them is unsound, not
    // merely conservative.
    // -----------------------------------------------------------------------

    #[cfg(test)]
    mod pcssa_tests {
        use super::*;
        use crate::ir::pcssa::block::PhiState;
        use crate::ir::pcssa::ids::{EdgeId, InternalDefId, PhiId};
        use crate::ir::pcssa::ops::PcConst;
        use crate::ir::pcssa::value::ValueDefinition;

        /// A one-block function builder. Instructions are appended in order
        /// and each is given the next `InstId`; `defs` pairs a result value
        /// with the instruction that defines it.
        struct B {
            f: PcssaFunction,
            next_inst: u32,
            next_val: u32,
        }

        impl B {
            fn new() -> Self {
                B {
                    f: PcssaFunction::new(BlockId(0)),
                    next_inst: 0,
                    next_val: 0,
                }
            }

            /// Append an op that defines no value (a store, a branch).
            fn op(&mut self, op: PcOp) -> InstId {
                let i = InstId(self.next_inst);
                self.next_inst += 1;
                self.f.insts.insert(i, op);
                self.f.blocks.entry(BlockId(0)).or_default().push(i);
                i
            }

            /// Append an op that defines the next fresh value.
            fn def(&mut self, op: PcOp) -> (InstId, ValueId) {
                let i = InstId(self.next_inst);
                self.next_inst += 1;
                let v = ValueId(self.next_val);
                self.next_val += 1;
                self.f.insts.insert(i, op);
                self.f.blocks.entry(BlockId(0)).or_default().push(i);
                self.f.value_defs.insert(v, ValueDefinition::Instruction(i));
                (i, v)
            }

            fn const_int(&mut self, n: i64) -> ValueId {
                self.def(PcOp::Const { val: PcConst::Int(n) }).1
            }

            /// `Alloc { size }` where `size` is a readable `8 + 8*fields`
            /// constant, which is the only shape that can be promoted.
            fn alloc(&mut self, fields: u32) -> ValueId {
                let size = self.const_int((8 + 8 * fields as i64) as i64);
                self.def(PcOp::Alloc { size }).1
            }

            fn ret(&mut self, v: ValueId) {
                self.f.terminators.insert(BlockId(0), Terminator::Return { value: Some(v) });
            }

            fn ret_none(&mut self) {
                self.f.terminators.insert(BlockId(0), Terminator::Return { value: None });
            }

            // -- multi-block ------------------------------------------------
            // The single-block helpers above hardcode `BlockId(0)`; these
            // place work in an arbitrary block so the CFG-driven parts of the
            // analysis (RPO, predecessor meet, block-exit virtual objects) are
            // actually exercised. Without them every test would be a
            // straight-line function and a bug that only shows up across a
            // block boundary would pass unnoticed.

            /// Append a result-less op to `block`.
            fn op_in(&mut self, block: BlockId, op: PcOp) -> InstId {
                let i = InstId(self.next_inst);
                self.next_inst += 1;
                self.f.insts.insert(i, op);
                self.f.blocks.entry(block).or_default().push(i);
                i
            }

            /// Append an op defining the next fresh value, in `block`.
            fn def_in(&mut self, block: BlockId, op: PcOp) -> ValueId {
                let i = InstId(self.next_inst);
                self.next_inst += 1;
                let v = ValueId(self.next_val);
                self.next_val += 1;
                self.f.insts.insert(i, op);
                self.f.blocks.entry(block).or_default().push(i);
                self.f.value_defs.insert(v, ValueDefinition::Instruction(i));
                v
            }

            fn const_in(&mut self, block: BlockId, n: i64) -> ValueId {
                self.def_in(block, PcOp::Const { val: PcConst::Int(n) })
            }

            fn alloc_in(&mut self, block: BlockId, fields: u32) -> ValueId {
                let size = self.const_in(block, 8 + 8 * fields as i64);
                self.def_in(block, PcOp::Alloc { size })
            }

            /// Set `block`'s terminator. The terminator *is* the edge list in
            /// PC-SSA, so this is also what links the blocks.
            fn term(&mut self, block: BlockId, t: Terminator) {
                self.f.terminators.insert(block, t);
            }

            /// A φ in `block` merging `operands`, keyed by edge.
            fn phi(
                &mut self,
                block: BlockId,
                id: PhiId,
                operands: Vec<(EdgeId, ValueId)>,
            ) -> ValueId {
                let result = ValueId(self.next_val);
                self.next_val += 1;
                let mut p = Phi::new(id, result, block);
                for (e, v) in operands {
                    p.operands.insert(e, v);
                }
                p.state = PhiState::NonTrivial;
                self.f.phis.entry(block).or_default().push(p);
                // A φ result is an IR-internal definition, exactly as
                // `PcssaBuilder::register_phi_result` records it.
                self.f.value_defs.insert(
                    result,
                    ValueDefinition::InternalDefinition(InternalDefId(id.0)),
                );
                result
            }

            fn build(self) -> PcssaFunction {
                self.f
            }
        }

        /// The canonical promotable object: two fields, one written, one read,
        /// nothing else touches the pointer.
        fn local_two_field() -> PcssaFunction {
            let mut b = B::new();
            let obj = b.alloc(2);
            let v = b.const_int(7);
            b.op(PcOp::Store { addr: obj, offset: 8, val: v });
            let (_, loaded) = b.def(PcOp::Load { addr: obj, offset: 8 });
            b.ret(loaded);
            b.build()
        }

        /// The witness case: a non-escaping object is classified `NoEscape`,
        /// given an `Object` plan, and the rewrite deletes the allocation.
        #[test]
        fn a_local_object_is_promoted() {
            let f = local_two_field();
            let r = analyze(&f);
            assert!(r.converged());
            let a = r.alloc_of(ValueId(1)).expect("the allocation is tracked");
            assert_eq!(a.escape, PcEscape::NoEscape);
            assert!(!a.captured);
            assert!(!a.identity_used);
            assert!(a.is_promotable(), "plan: {:?}", a.sroa);
            assert_eq!(r.promotable_count(), 1);
            assert_eq!(r.edges_of(0).len(), 0, "no observable edge at all");

            let p = promote(&f, &r);
            assert_eq!(allocations_of(&p), 0, "the allocation is gone");
            assert_eq!(p.insts.len(), f.insts.len() - 3, "alloc, store and load go");
            // The load's result is replaced by the stored value, so the
            // function still returns 7.
            assert!(matches!(
                p.terminators.get(&BlockId(0)),
                Some(Terminator::Return { value: Some(v) }) if *v == ValueId(2)
            ));
        }

        /// Adversarial: the object is returned. It must keep its allocation.
        #[test]
        fn returning_the_object_blocks_promotion() {
            let mut b = B::new();
            let obj = b.alloc(2);
            b.ret(obj);
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::HeapEscape);
            assert!(!a.is_promotable());
            assert_eq!(r.edges_of(0).len(), 1);
            assert_eq!(r.edges_of(0)[0].path(), "return");

            let p = promote(&f, &r);
            assert_eq!(p.insts.len(), f.insts.len(), "nothing is removed");
        }

        /// Adversarial: the object is stored into another object's field. The
        /// other object outlives this frame, so this one does too.
        #[test]
        fn storing_the_object_into_another_object_blocks_promotion() {
            let mut b = B::new();
            let other = b.const_int(1);
            let obj = b.alloc(2);
            b.op(PcOp::Store { addr: other, offset: 8, val: obj });
            b.ret_none();
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::HeapEscape);
            assert!(!a.is_promotable());
            assert_eq!(r.edges_of(0)[0].path(), "store");
        }

        /// Adversarial: the object is handed to a call. The callee may retain
        /// it, which is exactly `ArgEscape`.
        #[test]
        fn passing_the_object_to_a_call_blocks_promotion() {
            let mut b = B::new();
            let callee = b.const_int(1);
            let obj = b.alloc(2);
            b.op(PcOp::Call { callee, args: vec![obj] });
            b.ret_none();
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::ArgEscape);
            assert!(a.captured);
            assert!(!a.is_promotable());
            assert_eq!(r.edges_of(0)[0].path(), "capture");
        }

        /// Adversarial: the object is thrown. The handler is outside this
        /// frame.
        #[test]
        fn throwing_the_object_blocks_promotion() {
            let mut b = B::new();
            let obj = b.alloc(2);
            b.op(PcOp::Throw { val: obj });
            b.ret_none();
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::HeapEscape);
            assert!(!a.is_promotable());
            assert_eq!(r.edges_of(0)[0].path(), "throw");
        }

        /// Adversarial: the object's identity is observed by `===`. The
        /// comparison's answer depends on *which* object it is, so the object
        /// has to exist at that point.
        #[test]
        fn observing_the_objects_identity_blocks_promotion() {
            let mut b = B::new();
            let obj = b.alloc(2);
            let other = b.const_int(1);
            let (_, eq) = b.def(PcOp::Eq { a: obj, b: other });
            b.ret(eq);
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert!(a.identity_used);
            assert_eq!(a.escape, PcEscape::HeapEscape);
            assert!(!a.is_promotable());
            assert_eq!(r.edges_of(0)[0].path(), "identity");
        }

        /// Adversarial: a property access on the object can run a getter, a
        /// setter or a proxy trap, which is user code this analysis cannot
        /// see through.
        #[test]
        fn a_property_access_on_the_object_blocks_promotion() {
            let mut b = B::new();
            let obj = b.alloc(2);
            let key = b.const_int(1);
            let (_, _) = b.def(PcOp::GetProp { obj, key });
            b.ret_none();
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::HeapEscape);
            assert!(!a.is_promotable());
        }

        /// Partial escape: the object is *also* stored into another object, so
        /// it cannot be deleted — but the field values reaching that store are
        /// exactly what a materialization map has to carry.
        #[test]
        fn a_partially_escaping_object_is_materialized_at_the_edge() {
            let mut b = B::new();
            let other = b.const_int(1);
            let obj = b.alloc(2);
            let v = b.const_int(7);
            b.op(PcOp::Store { addr: obj, offset: 8, val: v });
            // The observable edge: the object itself is stored away.
            b.op(PcOp::Store { addr: other, offset: 8, val: obj });
            b.ret_none();
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::HeapEscape);
            assert!(!a.is_promotable(), "a partial escape still needs a real object");

            // One map, at the store that exposes it, carrying the field value
            // the reaching store put there.
            let edges = r.edges_of(0);
            assert_eq!(edges.len(), 1);
            let m = r
                .materialization_map(0, edges[0].inst())
                .expect("a map at the exposing store");
            assert_eq!(m.boundary, edges[0].inst());
            let entries = &m.virtual_objects[&VirtualObjId(0)];
            assert_eq!(entries, &vec![(FieldId(0), v)]);
            assert_eq!(r.materializations().len(), 1);

            // And the rewrite leaves the function alone.
            let p = promote(&f, &r);
            assert_eq!(p.insts.len(), f.insts.len());
        }

        /// An object too large to carry in registers keeps its allocation,
        /// even though it never escapes.
        #[test]
        fn an_object_with_too_many_fields_is_not_scalar_replaced() {
            let mut b = B::new();
            let obj = b.alloc(SROA_MAX_FIELDS as u32 + 1);
            let v = b.const_int(7);
            b.op(PcOp::Store { addr: obj, offset: 8, val: v });
            let (_, loaded) = b.def(PcOp::Load { addr: obj, offset: 8 });
            b.ret(loaded);
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::NoEscape, "escape is still proven");
            assert!(!a.is_promotable(), "but it does not fit in registers");
            assert_eq!(a.sroa, PcSroaPlan::Blocked("too many fields"));
        }

        /// An allocation whose size is not a readable constant is never
        /// scalar-replaced, however local it is.
        #[test]
        fn an_unreadable_size_is_not_scalar_replaced() {
            let mut b = B::new();
            // `size` is a parameter, not a same-block constant.
            let (_, size) = b.def(PcOp::Param { idx: 0 });
            let obj = b.def(PcOp::Alloc { size }).1;
            let v = b.const_int(7);
            b.op(PcOp::Store { addr: obj, offset: 8, val: v });
            let (_, _loaded) = b.def(PcOp::Load { addr: obj, offset: 8 });
            // Returning nothing keeps the escape verdict clean, so this
            // isolates the size check from the escape check.
            b.ret_none();
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::NoEscape);
            assert_eq!(a.kind, PcAllocKind::Object { field_count: None });
            assert_eq!(a.field_count(), None);
            assert!(!a.is_promotable());
            assert_eq!(a.sroa, PcSroaPlan::Blocked("size is not a readable constant"));
        }

        /// A field read before it is written reads `undefined`; substituting a
        /// register for that is a guess, so the allocation stays.
        #[test]
        fn a_field_read_before_it_is_written_is_not_scalar_replaced() {
            let mut b = B::new();
            let obj = b.alloc(2);
            let (_, loaded) = b.def(PcOp::Load { addr: obj, offset: 16 });
            b.ret(loaded);
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::NoEscape);
            assert!(!a.is_promotable());
            assert_eq!(a.sroa, PcSroaPlan::Blocked("a field is read before it is written"));
        }

        /// A dynamic access through the pointer means the offsets no longer
        /// name the fields the analysis thinks they do.
        #[test]
        fn a_dynamic_access_through_the_pointer_blocks_promotion() {
            let mut b = B::new();
            let obj = b.alloc(2);
            let idx = b.const_int(0);
            let (_, _) = b.def(PcOp::LoadElem { arr: obj, idx });
            b.ret_none();
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert!(!a.is_promotable());
            assert_eq!(a.sroa, PcSroaPlan::Blocked("accessed through a dynamic offset"));
        }

        /// An access at the object header (offset < 8) is not a field this
        /// analysis may forward.
        #[test]
        fn an_access_at_the_object_header_blocks_promotion() {
            let mut b = B::new();
            let obj = b.alloc(2);
            let v = b.const_int(7);
            b.op(PcOp::Store { addr: obj, offset: 0, val: v });
            b.ret_none();
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert!(!a.is_promotable());
            assert_eq!(a.sroa, PcSroaPlan::Blocked("accessed at the object header"));
        }

        /// Facts are only claimed for allocations the fixed point actually
        /// proved, and `NoCapture`/`IdentityPreserved` never appear without
        /// `NoEscape`.
        #[test]
        fn facts_are_only_claimed_for_proven_allocations() {
            let good = local_two_field();
            let rg = analyze(&good);
            let facts = facts_for(&rg, ValueId(1));
            assert_eq!(
                facts,
                vec![
                    Fact::NoEscape(ValueId(1)),
                    Fact::NoCapture(ValueId(1)),
                    Fact::IdentityPreserved(ValueId(1)),
                ]
            );
            assert_eq!(all_facts(&rg), facts);
            // The DPS plan format has no escape family yet, so nothing
            // projects — reported, never approximated.
            assert!(fact_refs_for(&rg, ValueId(1)).is_empty());

            let mut b = B::new();
            let obj = b.alloc(2);
            b.ret(obj);
            let bad = b.build();
            let rb = analyze(&bad);
            assert!(facts_for(&rb, obj).is_empty(), "an escaping object witnesses nothing");
            // A value that is not an allocation at all.
            assert!(facts_for(&rb, ValueId(99)).is_empty());
        }

        /// The rewrite is deterministic and idempotent: running it twice
        /// changes nothing the second time.
        #[test]
        fn promotion_is_deterministic_and_idempotent() {
            let f = local_two_field();
            let r = analyze(&f);
            let p1 = promote(&f, &r);
            let p2 = promote(&f, &r);
            assert_eq!(shape(&p1), shape(&p2));

            // Promoting an already-promoted function is a no-op, and it is
            // reported as such rather than silently succeeding.
            let r2 = analyze(&p1);
            assert_eq!(r2.promotable_count(), 0);
            assert_eq!(promote(&p1, &r2).insts.len(), p1.insts.len());
        }

        /// A rewrite that cannot be proven value-preserving returns a faithful
        /// copy of the input — never a partially-applied edit.
        #[test]
        fn an_unprovable_rewrite_returns_the_input_unchanged() {
            // The object never escapes, but a field is read through a
            // dynamic offset, so no field can be forwarded.
            let mut b = B::new();
            let obj = b.alloc(2);
            let v = b.const_int(7);
            b.op(PcOp::Store { addr: obj, offset: 8, val: v });
            let idx = b.const_int(0);
            let (_, _) = b.def(PcOp::LoadElem { arr: obj, idx });
            b.ret_none();
            let f = b.build();

            let r = analyze(&f);
            let p = promote(&f, &r);
            assert_eq!(shape(&p), shape(&f), "the copy is faithful");
            assert_eq!(p.insts.len(), f.insts.len());
        }

        /// A structural fingerprint of a function, for comparing copies.
        fn shape(f: &PcssaFunction) -> Vec<String> {
            let mut out: Vec<String> = Vec::new();
            for (&b, insts) in &f.blocks {
                out.push(format!("block {:?}: {:?}", b, insts));
                for &i in insts {
                    out.push(format!("  {:?} {:?}", i, f.insts.get(&i)));
                }
            }
            for (&b, t) in &f.terminators {
                out.push(format!("term {:?}: {:?}", b, t));
            }
            out
        }

        /// How many allocations a function performs.
        fn allocations_of(f: &PcssaFunction) -> usize {
            f.insts
                .values()
                .filter(|op| matches!(op, PcOp::Alloc { .. } | PcOp::AllocArray { .. }))
                .count()
        }

        // -------------------------------------------------------------------
        // Multi-block CFG
        //
        // Every case above is a straight-line function, which means the
        // block-exit virtual-object state, the predecessor meet and the RPO
        // walk are all exercised by exactly one block. These four put the
        // same rules across a real edge: two of them must still promote (so
        // the multi-block machinery is not just giving up and marking
        // everything `HeapEscape`), and two must refuse.
        // -------------------------------------------------------------------

        /// The object is allocated in the entry block and read in a
        /// successor. The store's virtual-object state has to survive the
        /// block boundary for the load to forward.
        #[test]
        fn an_object_used_in_a_successor_block_is_promoted() {
            let mut b = B::new();
            let obj = b.alloc_in(BlockId(0), 2);
            let stored = b.const_in(BlockId(0), 7);
            b.op_in(BlockId(0), PcOp::Store { addr: obj, offset: 8, val: stored });
            b.term(BlockId(0), Terminator::Jump { target: BlockId(1) });
            let loaded = b.def_in(BlockId(1), PcOp::Load { addr: obj, offset: 8 });
            b.term(BlockId(1), Terminator::Return { value: Some(loaded) });
            let f = b.build();

            let r = analyze(&f);
            assert!(r.converged());
            let a = r.alloc_of(obj).expect("the allocation is tracked");
            assert_eq!(a.escape, PcEscape::NoEscape, "plan: {:?}", a.sroa);
            assert!(a.is_promotable(), "plan: {:?}", a.sroa);

            let p = promote(&f, &r);
            assert_eq!(allocations_of(&p), 0, "the allocation is gone");
            // The load forwarded across the edge, so the return still names
            // the stored constant rather than a dangling pointer.
            assert!(matches!(
                p.terminators.get(&BlockId(1)),
                Some(Terminator::Return { value: Some(v) }) if *v == stored
            ));
        }

        /// Adversarial: the store that captures the object sits in a
        /// successor block. A single-block walk would never see it.
        #[test]
        fn an_object_stored_in_a_successor_block_is_not_promoted() {
            let mut b = B::new();
            let obj = b.alloc_in(BlockId(0), 2);
            let v = b.const_in(BlockId(0), 7);
            b.op_in(BlockId(0), PcOp::Store { addr: obj, offset: 8, val: v });
            b.term(BlockId(0), Terminator::Jump { target: BlockId(1) });
            let other = b.const_in(BlockId(1), 1);
            b.op_in(BlockId(1), PcOp::Store { addr: other, offset: 8, val: obj });
            b.term(BlockId(1), Terminator::Return { value: None });
            let f = b.build();

            let r = analyze(&f);
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::HeapEscape, "plan: {:?}", a.sroa);
            assert!(!a.is_promotable());
            assert!(
                r.edges_of(0).iter().any(|e| e.path() == "store"),
                "edges: {:?}",
                r.edges_of(0)
            );

            let p = promote(&f, &r);
            assert_eq!(allocations_of(&p), 1, "the allocation survives");
        }

        /// Adversarial: two allocations merge in a φ that is returned. Each
        /// one escapes through the φ, and the φ itself points at both — so
        /// neither may be promoted and the φ must not be forwarded.
        #[test]
        fn allocations_merged_in_a_returned_phi_are_not_promoted() {
            let mut b = B::new();
            let cond = b.const_in(BlockId(0), 1);
            b.term(
                BlockId(0),
                Terminator::CondBranch {
                    cond,
                    then: BlockId(1),
                    r#else: BlockId(2),
                },
            );
            let o1 = b.alloc_in(BlockId(1), 2);
            b.term(BlockId(1), Terminator::Jump { target: BlockId(3) });
            let o2 = b.alloc_in(BlockId(2), 2);
            b.term(BlockId(2), Terminator::Jump { target: BlockId(3) });
            let merged = b.phi(
                BlockId(3),
                PhiId(0),
                vec![(EdgeId(0), o1), (EdgeId(1), o2)],
            );
            b.term(BlockId(3), Terminator::Return { value: Some(merged) });
            let f = b.build();

            let r = analyze(&f);
            assert!(r.converged());
            for obj in [o1, o2] {
                let a = r.alloc_of(obj).unwrap();
                assert_eq!(a.escape, PcEscape::HeapEscape, "plan: {:?}", a.sroa);
                assert!(!a.is_promotable());
            }
            assert_eq!(r.promotable_count(), 0);

            let p = promote(&f, &r);
            assert_eq!(allocations_of(&p), 2, "both allocations survive");
            // The φ still names the two allocations; nothing was rewritten.
            let phis = p.phis.get(&BlockId(3)).expect("the φ survives");
            assert_eq!(phis.len(), 1);
            assert_eq!(phis[0].operands.len(), 2);
        }

        /// Adversarial: a loop. The object is allocated in the header and
        /// stored into an outer object inside the body, so it escapes on
        /// every iteration. The back edge means the analysis has to see the
        /// store from the header's own predecessor state.
        #[test]
        fn an_object_stored_inside_a_loop_is_not_promoted() {
            let mut b = B::new();
            // entry: allocate, then enter the loop.
            let obj = b.alloc_in(BlockId(0), 2);
            let v = b.const_in(BlockId(0), 7);
            b.op_in(BlockId(0), PcOp::Store { addr: obj, offset: 8, val: v });
            b.term(BlockId(0), Terminator::Jump { target: BlockId(1) });
            // header: branch back to the body or out.
            let i = b.const_in(BlockId(1), 0);
            b.term(
                BlockId(1),
                Terminator::CondBranch {
                    cond: i,
                    then: BlockId(2),
                    r#else: BlockId(3),
                },
            );
            // body: store the object into an outer container, then loop.
            let outer = b.const_in(BlockId(2), 1);
            b.op_in(BlockId(2), PcOp::Store { addr: outer, offset: 8, val: obj });
            b.term(BlockId(2), Terminator::Jump { target: BlockId(1) });
            // exit.
            b.term(BlockId(3), Terminator::Return { value: None });
            let f = b.build();

            let r = analyze(&f);
            assert!(r.converged(), "the fixed point must converge on a loop");
            let a = r.alloc_of(obj).unwrap();
            assert_eq!(a.escape, PcEscape::HeapEscape, "plan: {:?}", a.sroa);
            assert!(!a.is_promotable());

            let p = promote(&f, &r);
            assert_eq!(allocations_of(&p), 1, "the allocation survives");
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::Region;
    use crate::ssa::braun::{BraunBuilder, TrapId};

    // Re-export test helpers for use within this test module
    use super::{test_i32 as i32, test_int as int};

    /// A two-field object literal: `{a: 1, b: 2}`.
    fn obj2(b: &mut BraunBuilder) -> VReg {
        b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 2,
        })
    }

    // -----------------------------------------------------------------------
    // The three escape states
    // -----------------------------------------------------------------------

    #[test]
    fn an_object_that_never_escapes_is_no_escape() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let one = b.emit(int(1));
        let two = b.emit(int(2));
        let obj = obj2(&mut b);
        b.emit(Op::Store {
            object: obj,
            offset: 8,
            value: one,
            ty: i32(),
        });
        b.emit(Op::Store {
            object: obj,
            offset: 16,
            value: two,
            ty: i32(),
        });
        let x = b.emit(Op::Load {
            object: obj,
            offset: 8,
            ty: i32(),
        });
        b.return_(x);
        let f = b.finish_function();

        let r = analyze(&f);
        let a = r.alloc_at(f.entry, obj).expect("the allocation");
        assert_eq!(a.escape, EscapeState::NoEscape);
        assert_eq!(r.no_escape_count(), 1);
        assert_eq!(r.heap_escape_count(), 0);
        // Straight-line code: the first sweep computes the answer and the
        // second only confirms it.
        assert_eq!(r.sweeps(), 2);
        assert!(r.converged());
    }

    #[test]
    fn an_array_that_never_escapes_is_no_escape() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let n = b.emit(int(4));
        let arr = b.emit(Op::AllocArray {
            elem_kind: ElemKind::PackedSmi,
            length: n,
        });
        let zero = b.emit(int(0));
        let v = b.emit(int(7));
        b.emit(Op::StoreElem {
            object: arr,
            index: zero,
            offset: 8,
            value: v,
            ty: i32(),
        });
        let x = b.emit(Op::LoadElem {
            object: arr,
            index: zero,
            offset: 8,
            ty: i32(),
        });
        b.return_(x);
        let f = b.finish_function();

        let r = analyze(&f);
        let a = r.alloc_at(f.entry, arr).expect("the allocation");
        assert_eq!(a.escape, EscapeState::NoEscape);
        // A constant length and constant indices: the array decomposes too.
        assert_eq!(
            a.sroa,
            SroaPlan::Array {
                length: 4,
                elem_ty: i32()
            }
        );
    }

    #[test]
    fn an_object_stored_in_a_global_is_heap_escape() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let obj = obj2(&mut b);
        let base = b.emit(Op::GlobalBase);
        b.emit(Op::Store {
            object: base,
            offset: 0,
            value: obj,
            ty: Type::JxValue,
        });
        b.return_(obj);
        let f = b.finish_function();

        let r = analyze(&f);
        assert_eq!(
            r.alloc_at(f.entry, obj).unwrap().escape,
            EscapeState::HeapEscape
        );
        assert_eq!(r.heap_escape_count(), 1);
    }

    #[test]
    fn a_returned_object_is_heap_escape() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let obj = obj2(&mut b);
        b.return_(obj);
        let f = b.finish_function();

        let r = analyze(&f);
        assert_eq!(
            r.alloc_at(f.entry, obj).unwrap().escape,
            EscapeState::HeapEscape
        );
    }

    #[test]
    fn an_object_captured_by_a_closure_is_heap_escape() {
        // `function outer() { let l = {a:1}; return function() { return l; }; }`
        // lowers to an environment cell holding `l`, a closure cell holding
        // the code pointer and the environment, and a `Return` of the cell.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "outer".into(), vec![]);
        let one = b.emit(int(1));
        let captured = obj2(&mut b);
        b.emit(Op::Store {
            object: captured,
            offset: 8,
            value: one,
            ty: i32(),
        });
        let env = b.emit(Op::AllocObject {
            shape: ShapeId(9),
            field_count: 1,
        });
        b.emit(Op::Store {
            object: env,
            offset: 8,
            value: captured,
            ty: Type::JxValue,
        });
        let code = b.emit(Op::FuncAddr { fid: FId(2) });
        let cell = b.emit(Op::AllocObject {
            shape: ShapeId(9),
            field_count: 2,
        });
        b.emit(Op::Store {
            object: cell,
            offset: 8,
            value: code,
            ty: Type::I64 { range: None },
        });
        b.emit(Op::Store {
            object: cell,
            offset: 16,
            value: env,
            ty: Type::JxValue,
        });
        b.return_(cell);
        let f = b.finish_function();

        let r = analyze(&f);
        // The cell is returned, the environment is stored in the cell, and the
        // captured object is stored in the environment: the `pts` chains route
        // the return's `HeapEscape` all the way down.
        for v in [captured, env, cell] {
            assert_eq!(
                r.alloc_at(f.entry, v).unwrap().escape,
                EscapeState::HeapEscape,
                "vreg {:?}",
                v
            );
        }
    }

    #[test]
    fn an_object_passed_to_a_call_is_arg_escape() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let obj = obj2(&mut b);
        let code = b.emit(Op::FuncAddr { fid: FId(2) });
        b.emit(Op::Call {
            callee: code,
            args: vec![obj],
        });
        b.return_(obj);
        let f = b.finish_function();

        // `analyze` carries no callee summary, so the callee is assumed to
        // retain: the argument is `ArgEscape`, and the return then lifts it to
        // `HeapEscape`.
        let r = analyze(&f);
        assert_eq!(
            r.alloc_at(f.entry, obj).unwrap().escape,
            EscapeState::HeapEscape
        );

        // Drop the return and the argument stays at `ArgEscape`.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let obj = obj2(&mut b);
        let code = b.emit(Op::FuncAddr { fid: FId(2) });
        b.emit(Op::Call {
            callee: code,
            args: vec![obj],
        });
        let zero = b.emit(int(0));
        b.return_(zero);
        let f = b.finish_function();
        let r = analyze(&f);
        assert_eq!(
            r.alloc_at(f.entry, obj).unwrap().escape,
            EscapeState::ArgEscape
        );
        assert_eq!(r.arg_escape_count(), 1);
    }

    #[test]
    fn a_callee_that_does_not_retain_refines_arg_escape_to_no_escape() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let obj = obj2(&mut b);
        let code = b.emit(Op::FuncAddr { fid: FId(2) });
        b.emit(Op::Call {
            callee: code,
            args: vec![obj],
        });
        let zero = b.emit(int(0));
        b.return_(zero);
        let f = b.finish_function();

        let mut summary = CalleeSummary::new();
        summary.set_retains(FId(2), false);
        let r = analyze_with(&f, &summary, SroaConfig::default());
        assert_eq!(
            r.alloc_at(f.entry, obj).unwrap().escape,
            EscapeState::NoEscape
        );
    }

    // -----------------------------------------------------------------------
    // Soundness: the transitive and the opaque cases
    // -----------------------------------------------------------------------

    #[test]
    fn an_object_stored_into_an_escaping_object_escapes_too() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let inner = b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 1,
        });
        let outer = b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 1,
        });
        b.emit(Op::Store {
            object: outer,
            offset: 8,
            value: inner,
            ty: Type::JxValue,
        });
        b.return_(outer);
        let f = b.finish_function();

        let r = analyze(&f);
        // `outer` is returned, and `inner` is reachable from it.
        assert_eq!(
            r.alloc_at(f.entry, inner).unwrap().escape,
            EscapeState::HeapEscape
        );
        assert_eq!(
            r.alloc_at(f.entry, outer).unwrap().escape,
            EscapeState::HeapEscape
        );
    }

    #[test]
    fn an_object_stored_into_a_parameter_is_heap_escape() {
        // `function f(p) { p.x = {a:1}; }` — `p` arrives from the caller, so
        // anything stored into it leaves this frame.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(
            FId(1),
            "f".into(),
            vec![("p".into(), Type::ShapeObject(1))],
        );
        let obj = obj2(&mut b);
        b.emit(Op::Store {
            object: VReg(0),
            offset: 8,
            value: obj,
            ty: Type::JxValue,
        });
        let zero = b.emit(int(0));
        b.return_(zero);
        let f = b.finish_function();

        let r = analyze(&f);
        assert_eq!(
            r.alloc_at(f.entry, obj).unwrap().escape,
            EscapeState::HeapEscape
        );
    }

    #[test]
    fn a_pointer_loaded_from_an_escaping_object_is_opaque() {
        // Storing an allocation into a value read out of memory is storing it
        // into something this analysis cannot see through, so the allocation
        // must not be left at `NoEscape`.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(
            FId(1),
            "f".into(),
            vec![("p".into(), Type::ShapeObject(1))],
        );
        let obj = obj2(&mut b);
        let slot = b.emit(Op::Load {
            object: VReg(0),
            offset: 8,
            ty: Type::JxValue,
        });
        b.emit(Op::Store {
            object: slot,
            offset: 8,
            value: obj,
            ty: Type::JxValue,
        });
        let zero = b.emit(int(0));
        b.return_(zero);
        let f = b.finish_function();

        let r = analyze(&f);
        assert_eq!(
            r.alloc_at(f.entry, obj).unwrap().escape,
            EscapeState::HeapEscape
        );
    }

    #[test]
    fn an_object_whose_container_escapes_later_is_heap_escape() {
        // The store into `outer` happens while `outer` is still `NoEscape`;
        // the return afterwards is what lifts `inner`. The fixed point has to
        // re-run the block for the `pts` chain to carry it.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let outer = b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 1,
        });
        let inner = b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 1,
        });
        b.emit(Op::Store {
            object: outer,
            offset: 8,
            value: inner,
            ty: Type::JxValue,
        });
        b.emit(Op::Store {
            object: outer,
            offset: 8,
            value: inner,
            ty: Type::JxValue,
        });
        let base = b.emit(Op::GlobalBase);
        b.emit(Op::Store {
            object: base,
            offset: 0,
            value: outer,
            ty: Type::JxValue,
        });
        let zero = b.emit(int(0));
        b.return_(zero);
        let f = b.finish_function();

        let r = analyze(&f);
        assert_eq!(
            r.alloc_at(f.entry, inner).unwrap().escape,
            EscapeState::HeapEscape
        );
    }

    // -----------------------------------------------------------------------
    // SROA
    // -----------------------------------------------------------------------

    #[test]
    fn sroa_promotes_a_small_two_field_object() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let one = b.emit(int(1));
        let two = b.emit(int(2));
        let obj = obj2(&mut b);
        b.emit(Op::Store {
            object: obj,
            offset: 8,
            value: one,
            ty: i32(),
        });
        b.emit(Op::Store {
            object: obj,
            offset: 16,
            value: two,
            ty: i32(),
        });
        let a = b.emit(Op::Load {
            object: obj,
            offset: 8,
            ty: i32(),
        });
        let c = b.emit(Op::Load {
            object: obj,
            offset: 16,
            ty: i32(),
        });
        let s = b.emit(Op::I32Add { left: a, right: c, ty: i32() });
        b.return_(s);
        let f = b.finish_function();

        let r = analyze(&f);
        let info = r.alloc_at(f.entry, obj).unwrap();
        assert_eq!(info.escape, EscapeState::NoEscape);
        let SroaPlan::Object { fields } = &info.sroa else {
            panic!("expected an object plan, got {:?}", info.sroa);
        };
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].offset, 8);
        assert_eq!(fields[1].offset, 16);
        assert!(fields[0].ever_stored && fields[0].ever_loaded);
        assert!(fields[1].ever_stored && fields[1].ever_loaded);
    }

    #[test]
    fn sroa_is_blocked_for_an_escaping_object() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let obj = obj2(&mut b);
        b.return_(obj);
        let f = b.finish_function();

        let r = analyze(&f);
        let info = r.alloc_at(f.entry, obj).unwrap();
        assert_eq!(info.escape, EscapeState::HeapEscape);
        assert_eq!(info.sroa, SroaPlan::Blocked("returned"));
    }

    #[test]
    fn sroa_is_blocked_for_an_indexed_access() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let n = b.emit(int(4));
        let arr = b.emit(Op::AllocArray {
            elem_kind: ElemKind::PackedSmi,
            length: n,
        });
        let i = b.emit(int(0));
        // A variable index: the element cannot get a register of its own.
        let idx = b.emit(Op::I32Add { left: i, right: i, ty: i32() });
        let x = b.emit(Op::LoadElem {
            object: arr,
            index: idx,
            offset: 8,
            ty: i32(),
        });
        b.return_(x);
        let f = b.finish_function();

        let r = analyze(&f);
        let info = r.alloc_at(f.entry, arr).unwrap();
        assert_eq!(info.escape, EscapeState::NoEscape);
        assert_eq!(info.sroa, SroaPlan::Blocked("variable element index"));
    }

    #[test]
    fn sroa_is_blocked_when_the_object_is_stored_into_another() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let inner = obj2(&mut b);
        let outer = b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 1,
        });
        b.emit(Op::Store {
            object: outer,
            offset: 8,
            value: inner,
            ty: Type::JxValue,
        });
        let zero = b.emit(int(0));
        b.return_(zero);
        let f = b.finish_function();

        let r = analyze(&f);
        // Neither escapes, so both are stack-allocatable — but `inner` now
        // lives inside `outer`, and promoting it needs the recursive case.
        assert_eq!(
            r.alloc_at(f.entry, inner).unwrap().escape,
            EscapeState::NoEscape
        );
        assert_eq!(
            r.alloc_at(f.entry, inner).unwrap().sroa,
            SroaPlan::Blocked("stored into another object")
        );
        assert!(matches!(
            r.alloc_at(f.entry, outer).unwrap().sroa,
            SroaPlan::Object { .. }
        ));
    }

    #[test]
    fn sroa_is_blocked_for_a_printed_object() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let obj = obj2(&mut b);
        b.emit(Op::Print { value: obj });
        let zero = b.emit(int(0));
        b.return_(zero);
        let f = b.finish_function();

        let r = analyze(&f);
        let info = r.alloc_at(f.entry, obj).unwrap();
        assert_eq!(info.escape, EscapeState::NoEscape);
        assert_eq!(info.sroa, SroaPlan::Blocked("printed"));
    }

    #[test]
    fn sroa_is_blocked_for_too_many_fields() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let obj = b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 6,
        });
        let zero = b.emit(int(0));
        b.return_(zero);
        let f = b.finish_function();

        let r = analyze(&f);
        let info = r.alloc_at(f.entry, obj).unwrap();
        assert_eq!(info.escape, EscapeState::NoEscape);
        assert_eq!(info.sroa, SroaPlan::Blocked("too many fields"));
    }

    // -----------------------------------------------------------------------
    // Loops
    // -----------------------------------------------------------------------

    /// `for (let i = 0; i < n; i = i + 1) { o.a = 1; }` with `o` allocated in
    /// the preheader and carried through the header as a block parameter.
    fn loop_carried(region: &mut Region) -> (Function, BId, VReg) {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "f".into(), vec![("n".into(), i32())]);
        // entry: o = {a: 0}; goto header(o, 0, n)
        let zero = b.emit(int(0));
        let obj = obj2(&mut b);
        b.emit(Op::Store {
            object: obj,
            offset: 8,
            value: zero,
            ty: i32(),
        });
        let header = b.new_block(vec![
            (VReg(0), Type::JxValue),
            (VReg(1), i32()),
            (VReg(2), i32()),
        ]);
        let body = b.new_block(vec![
            (VReg(0), Type::JxValue),
            (VReg(1), i32()),
            (VReg(2), i32()),
        ]);
        let exit = b.new_block(vec![
            (VReg(0), Type::JxValue),
            (VReg(1), i32()),
            (VReg(2), i32()),
        ]);
        b.jump_with_args(header, vec![obj, zero, VReg(0)]);
        // header: if (i < n) body(o, i, n) else exit(o, i, n)
        b.set_current_block(header);
        let cond = b.emit(Op::I32Lt {
            left: VReg(1),
            right: VReg(2),
        });
        b.branch_with_args(
            cond,
            body,
            vec![VReg(0), VReg(1), VReg(2)],
            exit,
            vec![VReg(0), VReg(1), VReg(2)],
        );
        // body: o.a = 1; i = i + 1; goto header(o, i, n)
        b.set_current_block(body);
        let one = b.emit(int(1));
        b.emit(Op::Store {
            object: VReg(0),
            offset: 8,
            value: one,
            ty: i32(),
        });
        let inc = b.emit(Op::I32Add {
            left: VReg(1),
            right: one,
            ty: i32(),
        });
        b.jump_with_args(header, vec![VReg(0), inc, VReg(2)]);
        // exit: return o.a
        b.set_current_block(exit);
        let x = b.emit(Op::Load {
            object: VReg(0),
            offset: 8,
            ty: i32(),
        });
        b.return_(x);
        let f = b.finish_function();
        (f, header, obj)
    }

    #[test]
    fn a_loop_carried_object_is_no_escape() {
        let mut region = Region::new();
        let (f, _header, obj) = loop_carried(&mut region);

        let r = analyze(&f);
        let a = r.alloc_at(f.entry, obj).expect("the allocation");
        assert_eq!(a.escape, EscapeState::NoEscape);
        // The object crosses two block boundaries under three different VReg
        // numbers; `pts` is what keeps them the same allocation.
        assert_eq!(r.points_to(f.entry, obj), &[0]);
        // The back edge costs one extra sweep at most.
        assert!(r.sweeps() <= 3, "sweeps = {}", r.sweeps());
        assert!(r.converged());
        // Every access is a constant-offset field access, so it still
        // decomposes.
        assert!(matches!(a.sroa, SroaPlan::Object { .. }));
    }

    #[test]
    fn a_loop_carried_object_that_is_returned_from_the_loop_escapes() {
        let mut region = Region::new();
        let (mut f, _header, obj) = loop_carried(&mut region);
        // Re-point the exit block's `Return` at the carried object instead of
        // the field it loads, so the loop hands the object to the caller.
        let exit_idx = f
            .blocks
            .as_slice()
            .iter()
            .position(|b| b.id != f.entry && b.params.len() == 3 && b.ops.len() == 2)
            .expect("the exit block");
        let last = f.blocks.as_slice()[exit_idx].ops.len() - 1;
        f.blocks.as_mut_slice()[exit_idx].ops.as_mut_slice()[last] = Op::Return { value: VReg(0) };

        let r = analyze(&f);
        assert_eq!(
            r.alloc_at(f.entry, obj).unwrap().escape,
            EscapeState::HeapEscape
        );
    }

    // -----------------------------------------------------------------------
    // The lift, and the whole shape of the answer
    // -----------------------------------------------------------------------

    #[test]
    fn a_sample_function_is_classified_allocation_by_allocation() {
        // A function with one allocation of each outcome, so the three counts
        // and the lift are all exercised at once:
        //
        //   function sample(n) {
        //     let keep = {a: 1, b: 2};   // NoEscape  — dies with the frame
        //     let drop = {a: 3};         // HeapEscape — returned
        //     let hand = {a: 4};         // ArgEscape — passed to a call
        //     let gone = {a: 5};         // HeapEscape — stored in a global
        //     keep.a = drop.a; hand.a = gone.a;
        //     return drop;
        //   }
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "sample".into(), vec![("n".into(), i32())]);
        let one = b.emit(int(1));
        let two = b.emit(int(2));
        let three = b.emit(int(3));
        let four = b.emit(int(4));
        let five = b.emit(int(5));

        let keep = b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 2,
        });
        b.emit(Op::Store {
            object: keep,
            offset: 8,
            value: one,
            ty: i32(),
        });
        b.emit(Op::Store {
            object: keep,
            offset: 16,
            value: two,
            ty: i32(),
        });

        let drop = b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 1,
        });
        b.emit(Op::Store {
            object: drop,
            offset: 8,
            value: three,
            ty: i32(),
        });

        let hand = b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 1,
        });
        b.emit(Op::Store {
            object: hand,
            offset: 8,
            value: four,
            ty: i32(),
        });

        let gone = b.emit(Op::AllocObject {
            shape: ShapeId(1),
            field_count: 1,
        });
        b.emit(Op::Store {
            object: gone,
            offset: 8,
            value: five,
            ty: i32(),
        });

        // keep.a = drop.a — a scalar read out of an escaping object, stored
        // into a non-escaping one. `keep` stays `NoEscape`.
        let d = b.emit(Op::Load {
            object: drop,
            offset: 8,
            ty: i32(),
        });
        b.emit(Op::Store {
            object: keep,
            offset: 8,
            value: d,
            ty: i32(),
        });
        // hand.a = gone.a
        let g = b.emit(Op::Load {
            object: gone,
            offset: 8,
            ty: i32(),
        });
        b.emit(Op::Store {
            object: hand,
            offset: 8,
            value: g,
            ty: i32(),
        });

        let code = b.emit(Op::FuncAddr { fid: FId(2) });
        b.emit(Op::Call {
            callee: code,
            args: vec![hand],
        });
        let base = b.emit(Op::GlobalBase);
        b.emit(Op::Store {
            object: base,
            offset: 0,
            value: gone,
            ty: Type::JxValue,
        });
        b.return_(drop);
        let f = b.finish_function();

        let r = analyze(&f);
        assert_eq!(r.allocs().len(), 4);
        assert_eq!(
            r.alloc_at(f.entry, keep).unwrap().escape,
            EscapeState::NoEscape
        );
        assert_eq!(
            r.alloc_at(f.entry, drop).unwrap().escape,
            EscapeState::HeapEscape
        );
        assert_eq!(
            r.alloc_at(f.entry, hand).unwrap().escape,
            EscapeState::ArgEscape
        );
        assert_eq!(
            r.alloc_at(f.entry, gone).unwrap().escape,
            EscapeState::HeapEscape
        );
        assert_eq!(r.no_escape_count(), 1);
        assert_eq!(r.arg_escape_count(), 1);
        assert_eq!(r.heap_escape_count(), 2);
        assert!(r.converged());
    }

    #[test]
    fn the_lattice_is_ordered_and_joins_to_the_max() {
        assert!(EscapeState::NoEscape < EscapeState::ArgEscape);
        assert!(EscapeState::ArgEscape < EscapeState::HeapEscape);
        assert_eq!(
            EscapeState::NoEscape.join(EscapeState::HeapEscape),
            EscapeState::HeapEscape
        );
        assert_eq!(
            EscapeState::HeapEscape.join(EscapeState::NoEscape),
            EscapeState::HeapEscape
        );
        assert_eq!(
            EscapeState::ArgEscape.join(EscapeState::ArgEscape),
            EscapeState::ArgEscape
        );
        assert!(EscapeState::NoEscape.is_stack_allocatable());
        assert!(!EscapeState::ArgEscape.is_stack_allocatable());
    }

    #[test]
    fn a_function_with_no_allocations_has_an_empty_answer() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("n".into(), i32())]);
        let x = b.emit(Op::I32Add {
            left: VReg(0),
            right: VReg(0),
            ty: i32(),
        });
        b.return_(x);
        let f = b.finish_function();

        let r = analyze(&f);
        assert!(r.allocs().is_empty());
        assert!(r.converged());
        assert_eq!(r.sweeps(), 2);
    }

    #[test]
    fn an_unreachable_block_is_still_classified_deterministically() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let zero = b.emit(int(0));
        b.return_(zero);
        // A dead block that returns an object: unreachable, but the analysis
        // still visits it and must not panic or reorder anything.
        let dead = b.new_block(vec![]);
        b.set_current_block(dead);
        let obj = obj2(&mut b);
        b.return_(obj);
        let f = b.finish_function();

        let r = analyze(&f);
        assert_eq!(r.allocs().len(), 1);
        assert_eq!(
            r.alloc_at(dead, obj).unwrap().escape,
            EscapeState::HeapEscape
        );
        // Running it twice gives byte-identical answers.
        let r2 = analyze(&f);
        assert_eq!(r.allocs().len(), r2.allocs().len());
        assert_eq!(r.sweeps(), r2.sweeps());
    }

    // -----------------------------------------------------------------------
    // SROA promotion: the IR rewrite
    // -----------------------------------------------------------------------

    fn all_ops(f: &Function) -> Vec<Op> {
        f.blocks
            .as_slice()
            .iter()
            .flat_map(|b| b.ops.as_slice().iter().cloned())
            .collect()
    }

    /// The op defining `v` in block `bi` of `f`.
    fn def_of(f: &Function, bi: usize, v: VReg) -> Op {
        let b = &f.blocks.as_slice()[bi];
        let np = b.params.len();
        b.ops.as_slice()[v.0 as usize - np].clone()
    }

    #[test]
    fn promote_deletes_a_two_field_no_escape_object() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let one = b.emit(int(1));
        let two = b.emit(int(2));
        let obj = obj2(&mut b);
        b.emit(Op::Store {
            object: obj,
            offset: 8,
            value: one,
            ty: i32(),
        });
        b.emit(Op::Store {
            object: obj,
            offset: 16,
            value: two,
            ty: i32(),
        });
        let a = b.emit(Op::Load {
            object: obj,
            offset: 8,
            ty: i32(),
        });
        let c = b.emit(Op::Load {
            object: obj,
            offset: 16,
            ty: i32(),
        });
        let s = b.emit(Op::I32Add {
            left: a,
            right: c,
            ty: i32(),
        });
        b.return_(s);
        let f = b.finish_function();

        let r = analyze(&f);
        assert!(matches!(
            r.alloc_at(f.entry, obj).unwrap().sroa,
            SroaPlan::Object { .. }
        ));
        let p = promote(&f, &r);

        // The allocation and every access to it are gone.
        let ops = all_ops(&p);
        assert!(
            ops.iter()
                .all(|o| !matches!(o, Op::AllocObject { .. } | Op::Load { .. } | Op::Store { .. })),
            "the object and its accesses are gone: {:?}",
            ops
        );
        // The two loads aliased to the stored values, so the returned add reads
        // the two constants directly.
        let ret = ops
            .iter()
            .find_map(|o| match o {
                Op::Return { value } => Some(*value),
                _ => None,
            })
            .expect("a return");
        let add = match def_of(&p, 0, ret) {
            Op::I32Add { left, right, .. } => (left, right),
            other => panic!("expected the add, got {:?}", other),
        };
        assert!(matches!(
            def_of(&p, 0, add.0),
            Op::ConstInt { value: 1, .. }
        ));
        assert!(matches!(
            def_of(&p, 0, add.1),
            Op::ConstInt { value: 2, .. }
        ));
        // Re-analysis sees no allocation at all.
        assert_eq!(analyze(&p).allocs().len(), 0);
    }

    #[test]
    fn promote_keeps_an_escaping_object_on_its_alloc() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let obj = obj2(&mut b);
        b.return_(obj);
        let f = b.finish_function();

        let r = analyze(&f);
        let p = promote(&f, &r);
        // Nothing promoted: the rewrite is a faithful copy, alloc included.
        assert!(all_ops(&p)
            .iter()
            .any(|o| matches!(o, Op::AllocObject { .. })));
        assert_eq!(all_ops(&p).len(), all_ops(&f).len());
        assert_eq!(analyze(&p).allocs().len(), 1);
    }

    #[test]
    fn promote_without_candidates_returns_a_faithful_copy() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("n".into(), i32())]);
        let x = b.emit(Op::I32Add {
            left: VReg(0),
            right: VReg(0),
            ty: i32(),
        });
        b.return_(x);
        let f = b.finish_function();

        let r = analyze(&f);
        let p = promote(&f, &r);
        assert_eq!(all_ops(&p).len(), all_ops(&f).len());
        for (pb, fb) in p.blocks.as_slice().iter().zip(f.blocks.as_slice().iter()) {
            assert_eq!(pb.params.len(), fb.params.len());
            assert_eq!(pb.ops.len(), fb.ops.len());
        }
    }

    #[test]
    fn promote_expands_a_loop_carried_object_into_block_params() {
        let mut region = Region::new();
        let (f, header, obj) = loop_carried(&mut region);
        let r = analyze(&f);
        assert!(matches!(
            r.alloc_at(f.entry, obj).unwrap().sroa,
            SroaPlan::Object { .. }
        ));
        let p = promote(&f, &r);

        // No object, field access, or store survives anywhere.
        let ops = all_ops(&p);
        assert!(
            ops.iter().all(|o| !matches!(
                o,
                Op::AllocObject { .. } | Op::Load { .. } | Op::Store { .. }
            )),
            "the loop-carried object is fully promoted: {:?}",
            ops
        );
        // The header's one object parameter became two field parameters.
        let hidx = p
            .blocks
            .as_slice()
            .iter()
            .position(|b| b.id == header)
            .unwrap();
        assert_eq!(p.blocks.as_slice()[hidx].params.len(), 4);
        // Every edge into the header supplies the expanded argument list.
        for b in p.blocks.as_slice() {
            for op in b.ops.as_slice() {
                match op {
                    Op::Jump { target, args } => {
                        let ti = p
                            .blocks
                            .as_slice()
                            .iter()
                            .position(|x| x.id == *target)
                            .unwrap();
                        assert_eq!(args.len(), p.blocks.as_slice()[ti].params.len());
                    }
                    Op::Branch {
                        then,
                        then_args,
                        else_,
                        else_args,
                        ..
                    } => {
                        for (t, a) in [(*then, then_args), (*else_, else_args)] {
                            let ti = p
                                .blocks
                                .as_slice()
                                .iter()
                                .position(|x| x.id == t)
                                .unwrap();
                            assert_eq!(a.len(), p.blocks.as_slice()[ti].params.len());
                        }
                    }
                    _ => {}
                }
            }
        }
        // The exit returns the field directly (a parameter), not a load.
        let exit_ops = all_ops(&p);
        let ret = exit_ops
            .iter()
            .find_map(|o| match o {
                Op::Return { value } => Some(*value),
                _ => None,
            })
            .unwrap();
        assert!(ret.0 < 4, "the return reads a block parameter: {:?}", ret);
        assert_eq!(analyze(&p).allocs().len(), 0);
    }

    #[test]
    fn promote_turns_array_length_into_a_constant_and_elements_into_registers() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let n = b.emit(int(4));
        let arr = b.emit(Op::AllocArray {
            elem_kind: ElemKind::PackedSmi,
            length: n,
        });
        let zero = b.emit(int(0));
        let seven = b.emit(int(7));
        b.emit(Op::StoreElem {
            object: arr,
            index: zero,
            offset: 8,
            value: seven,
            ty: i32(),
        });
        let x = b.emit(Op::LoadElem {
            object: arr,
            index: zero,
            offset: 8,
            ty: i32(),
        });
        let len = b.emit(Op::ArrayLength { array: arr });
        let s = b.emit(Op::I32Add {
            left: x,
            right: len,
            ty: i32(),
        });
        b.return_(s);
        let f = b.finish_function();

        let r = analyze(&f);
        assert!(matches!(
            r.alloc_at(f.entry, arr).unwrap().sroa,
            SroaPlan::Array { length: 4, .. }
        ));
        let p = promote(&f, &r);

        let ops = all_ops(&p);
        assert!(
            ops.iter().all(|o| !matches!(
                o,
                Op::AllocArray { .. }
                    | Op::LoadElem { .. }
                    | Op::StoreElem { .. }
                    | Op::ArrayLength { .. }
            )),
            "the array is fully promoted: {:?}",
            ops
        );
        // The length read became the constant 4.
        assert!(ops.iter().any(|o| matches!(
            o,
            Op::ConstInt {
                value: 4,
                ty: Type::U32 { .. }
            }
        )));
        // The element load aliased to the stored 7, so the add reads 7 + 4.
        let ret = ops
            .iter()
            .find_map(|o| match o {
                Op::Return { value } => Some(*value),
                _ => None,
            })
            .unwrap();
        let add = match def_of(&p, 0, ret) {
            Op::I32Add { left, right, .. } => (left, right),
            other => panic!("expected the add, got {:?}", other),
        };
        let lv = def_of(&p, 0, add.0);
        let rv = def_of(&p, 0, add.1);
        assert!(matches!(lv, Op::ConstInt { value: 7, .. }));
        assert!(matches!(
            rv,
            Op::ConstInt {
                value: 4,
                ty: Type::U32 { .. }
            }
        ));
        assert_eq!(analyze(&p).allocs().len(), 0);
    }

    #[test]
    fn promote_refuses_a_merge_of_a_promoted_and_an_unpromoted_object() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(
            FId(1),
            "f".into(),
            vec![("p".into(), Type::ShapeObject(1))],
        );
        let zero = b.emit(int(0));
        let one = b.emit(int(1));
        let obj = obj2(&mut b);
        b.emit(Op::Store {
            object: obj,
            offset: 8,
            value: one,
            ty: i32(),
        });
        let merge = b.new_block(vec![(VReg(0), Type::JxValue)]);
        let cond = b.emit(Op::I32Eq {
            left: zero,
            right: zero,
        });
        // One edge hands the merge the fresh object, the other the caller's
        // parameter: the parameter cannot expand uniformly.
        b.branch_with_args(cond, merge, vec![obj], merge, vec![VReg(0)]);
        b.set_current_block(merge);
        let x = b.emit(Op::Load {
            object: VReg(0),
            offset: 8,
            ty: i32(),
        });
        b.return_(x);
        let f = b.finish_function();

        let r = analyze(&f);
        // The plan alone is unblocked — every use is a field access or an edge
        // argument — so this exercises the cross-allocation pruning, not the
        // per-allocation plan.
        assert!(matches!(
            r.alloc_at(f.entry, obj).unwrap().sroa,
            SroaPlan::Object { .. }
        ));
        let p = promote(&f, &r);
        assert!(
            all_ops(&p)
                .iter()
                .any(|o| matches!(o, Op::AllocObject { .. })),
            "the mixed-merge object keeps its alloc"
        );
    }

    #[test]
    fn promote_deletes_a_statically_true_shape_guard() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let one = b.emit(int(1));
        let obj = obj2(&mut b);
        b.emit(Op::GuardShape {
            value: obj,
            shape: ShapeId(1),
            trap: TrapId(1),
        });
        b.emit(Op::Store {
            object: obj,
            offset: 8,
            value: one,
            ty: i32(),
        });
        b.emit(Op::GuardShape {
            value: obj,
            shape: ShapeId(1),
            trap: TrapId(2),
        });
        let x = b.emit(Op::Load {
            object: obj,
            offset: 8,
            ty: i32(),
        });
        b.return_(x);
        let f = b.finish_function();

        let r = analyze(&f);
        assert!(matches!(
            r.alloc_at(f.entry, obj).unwrap().sroa,
            SroaPlan::Object { .. }
        ));
        let p = promote(&f, &r);
        let ops = all_ops(&p);
        assert!(ops
            .iter()
            .all(|o| !matches!(o, Op::AllocObject { .. } | Op::GuardShape { .. } | Op::Load { .. } | Op::Store { .. })));
        // The load aliased to the stored 1, so the return reads the constant.
        let ret = ops
            .iter()
            .find_map(|o| match o {
                Op::Return { value } => Some(*value),
                _ => None,
            })
            .unwrap();
        assert!(matches!(
            def_of(&p, 0, ret),
            Op::ConstInt { value: 1, .. }
        ));
    }

    #[test]
    fn promote_keeps_a_shape_guard_that_can_fail() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![]);
        let obj = obj2(&mut b);
        // The guard names a different shape than the allocation's, so it is
        // not statically true and the object cannot be decomposed.
        b.emit(Op::GuardShape {
            value: obj,
            shape: ShapeId(2),
            trap: TrapId(1),
        });
        let zero = b.emit(int(0));
        b.return_(zero);
        let f = b.finish_function();

        let r = analyze(&f);
        assert_eq!(
            r.alloc_at(f.entry, obj).unwrap().sroa,
            SroaPlan::Blocked("shape guard does not match the allocation")
        );
        let p = promote(&f, &r);
        assert!(all_ops(&p)
            .iter()
            .any(|o| matches!(o, Op::AllocObject { .. })));
        assert!(all_ops(&p)
            .iter()
            .any(|o| matches!(o, Op::GuardShape { .. })));
    }

    #[test]
    fn promote_is_deterministic() {
        let mut region = Region::new();
        let (f, _header, _obj) = loop_carried(&mut region);
        let r = analyze(&f);
        let p1 = promote(&f, &r);
        let p2 = promote(&f, &r);
        assert_eq!(all_ops(&p1).len(), all_ops(&p2).len());
        for (b1, b2) in p1.blocks.as_slice().iter().zip(p2.blocks.as_slice().iter()) {
            assert_eq!(b1.params.len(), b2.params.len());
            assert_eq!(b1.ops.len(), b2.ops.len());
            for (o1, o2) in b1.ops.as_slice().iter().zip(b2.ops.as_slice().iter()) {
                assert_eq!(format!("{:?}", o1), format!("{:?}", o2));
            }
        }
    }
}
