//! Task 3 — the SPP bridge: wire the SPP/UDDP engine into JX-IR.
//!
//! When the compiler sees a lowered JS loop, this module decides whether the
//! loop is in SPP's accepted affine subset, builds the artifact IR for it,
//! runs UDDP's decider in-process to produce certificates, feeds them to
//! SPP's Layer 1 classification, and reports the verdict. Anything outside
//! the subset maps to nothing — the scalar fallback.
//!
//! # The pipeline
//!
//! ```text
//!   lowered SSA loop  ──►  m0::ir::Loop  ──►  m0::decide (in-process)
//!        (recognised)        (artifact IR)        │ certificates
//!                                                   ▼
//!   backend decision  ◄──  LoopKind + sound kinds  ◄──  spp::layer1
//! ```
//!
//! # What maps, and what refuses
//!
//! A JS `for` loop maps when — and only when — every clause of the SPP freeze
//! contract's accepted subset holds (see
//! `/home/azureuser/build/data/m-ky/docs/spp_freeze_contract.md` §3):
//!
//! * **IV**: one induction variable, a constant lower bound of zero, a
//!   constant positive step, and an upper bound that is either a constant or
//!   the length of an array whose length is itself a compile-time constant.
//!   `<` and `<=` only — m0's `CmpOp` vocabulary has no `==`/`!=`, and a
//!   descending loop has a negative step, which `Loop::validate` refuses.
//! * **Body**: array reads and writes whose indices are affine in the IV
//!   (`a[i]`, `a[i+c]`, `a[i*k+c]`), on bases that are loop-invariant and
//!   whose element count is a compile-time constant. Nothing else — no calls,
//!   no allocation, no `print`, no field stores, no `return`, no `break`.
//! * **Soundness of the base naming**: a base is named for what it *is*. A
//!   distinct `AllocArray` site is a fresh object by construction, so two of
//!   them are different arrays and get different names. A base that is only a
//!   loop-invariant *value* — a parameter, a global, a field — may alias any
//!   other such value, so on the constant-bound path it is not a base at all:
//!   its element count is not a compile-time constant, the in-bounds proof
//!   cannot be made, and the loop maps to nothing. The runtime-bounded path
//!   below takes such a base anyway, names it per header slot, and pays for
//!   the naming with a `Disjoint` clause per pair (see [`GuardClause`]).
//!
//! Everything else maps to `None` and the backend emits exactly the scalar
//! code it always did — the freeze contract's fallback guarantee.
//!
//! # Depth-2 nests, and flattening them
//!
//! A recognised two-level nest gets a plan of its own. When the nest is one
//! contiguous run over row-major memory — the inner loop sweeps a whole row,
//! every access is `W*i + j + off` with the same row stride `W` — the plan is
//! the *flattened* one: its iteration space is `[0, H*W)` and the body the
//! backend analyses is a synthesized flat loop, which is what lets the
//! depth-1 vectorizer take a nest at all. See [`FlatPlan`]. A nest that is not
//! one keeps the threaded-scalar plan, and a gather is never guessed at.
//!
//! # Runtime-bounded maps, and the guard that licenses them
//!
//! The subset above asks for a bound the compiler can see: a constant, or the
//! length of an array whose length is itself a constant. That is what a
//! *literal* array gives you, and it is not what a hot numeric loop looks
//! like — a kernel takes its data as a parameter and its trip count from
//! `a.length` or from a count the caller computed, and neither is a
//! compile-time constant. Every such loop used to map to nothing.
//!
//! A runtime-bounded loop maps when the shape is otherwise the same affine
//! map, and the plan carries two things the constant-bound path never needed:
//!
//! * **A runtime bound** ([`RuntimeBound`]): where the call site reads the
//!   real upper bound from — the element count of a base array, or the value
//!   the preheader already carries for that header slot.
//! * **A guard** ([`GuardClause`]): the facts that must hold at run time for
//!   the parallel body to be the same computation as the scalar loop. Every
//!   access needs `bound + adj + off <= len(base)` — without it a vector
//!   batch would read or write past the end, where the scalar loop would have
//!   produced `undefined` or grown the array. Two bases named differently
//!   need `base_a != base_b` as well, because two parameter slots may hold
//!   the same array and the artifact IR's base names claim otherwise.
//!
//! The guard is checked at the call site, *before* the parallel call, and a
//! failed clause transfers to the loop's own blocks — the scalar code,
//! emitted exactly as it always was. That is the freeze contract's fallback
//! guarantee applied to a speculation the compiler cannot settle statically:
//! the guard is a real branch with a real scalar arm, never an assumption.
//!
//! # Several bases, and what each one costs
//!
//! Nothing above is about one array. A map may touch as many bases as the
//! vectorizer's register plan holds (four today), and the guard is built per
//! base rather than per loop:
//!
//! * **One `InBounds` clause per base**, at the strongest slack any access on
//!   that base uses — `adj + off` for the largest `off`. A base every access
//!   touches at `i` gets a slack of zero; a base one access reaches at `i+2`
//!   gets two, and that one clause covers the rest. A base whose element count
//!   *is* a compile-time constant (a local array literal) compares against the
//!   immediate; every other base reads its header word at run time.
//! * **One `Disjoint` clause per pair of value bases.** A fresh `AllocArray`
//!   cannot be the same object as any value that existed before the call, so
//!   an allocation is never paired with anything. Two *slots* can hold the
//!   same array, and the artifact IR names them differently, so the naming is
//!   only honest once the call site has proved they are not.
//!
//! The clauses are a conjunction, so a base that is too short, or two slots
//! that alias, take the scalar arm — and the scalar arm is the loop's own
//! blocks, which for such a plan are emitted rather than skipped.
//!
//! The artifact IR a runtime-bounded loop is classified over carries a
//! symbolic upper bound ([`RT_BOUND_SYMBOLIC`]) rather than the real one,
//! because no compile-time number describes it. The symbolic bound is an
//! over-approximation of every space the program can run, and every `Safe`
//! conclusion the pairwise arithmetic draws is either independent of the trip
//! count or drawn from a range test a larger space only makes more likely to
//! report `Carried` — so it can turn a real `Doall` into a refused loop,
//! never the reverse.
//!
//! # Loop-invariant runtime scalars, and the same proof applied to them
//!
//! The invariance proof above is about *bases*: a header parameter the back
//! edge feeds unchanged is a value the loop never writes, which is what lets
//! the call site read it out of the preheader's arguments and hand the very
//! same word to every chunk. Nothing in that proof is specific to an array
//! pointer. A scalar operand — the `k` in `a[i] = a[i]*k + 1` — is a header
//! parameter too, so it crosses the back edge unchanged for exactly the same
//! reason, and the vectorizer broadcasts the word the call site already
//! threads rather than folding a constant that does not exist.
//!
//! The proof is reused rather than re-derived: the vectorizer asks for the
//! header slot a value arrives through, requires every live predecessor to
//! agree on it, and refuses the induction variable's slot by name. A value
//! that is *not* a header parameter — one the loop defines, or one the access
//! walk refuses first — never reaches the broadcast, and a scalar whose static
//! type is not the lanes' class is refused rather than reinterpreted. The
//! integer overflow test is the one place the two differ, and it is where the
//! soundness has to be re-earned: a constant multiplier's safe input range is
//! `int_mul_bounds`, a compile-time fact, while a runtime multiplier's is
//! derived from its own value and is deliberately a *subset* of the truly safe
//! range, so a lane the bounds cannot admit is re-run by the scalar path
//! instead of trusted.

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};

use m0::ir::{Access, AccessKind, CmpOp, IV, IndexKind, Loop, OffsetValue};

use crate::ssa::braun::{BId, Function, Op, VReg};

// ---------------------------------------------------------------------------
// The verdict
// ---------------------------------------------------------------------------

/// What SPP said about one recognised loop, and what the backend may do with
/// it. `Doall` is the only verdict that licenses the threaded emission path;
/// every other verdict (and every unrecognised loop) emits scalar.
#[derive(Debug, Clone)]
pub struct LoopVerdict {
    /// SPP Layer 1's classification of the loop.
    pub kind: spp::layer1::LoopKind,
    /// The transform kinds SPP's catalog offers for this loop *given* the
    /// classification. `Parallel` (and the SIMD-parallel forms) appear here
    /// only for a `Doall` classification — that filter is SPP's own
    /// `kind_sound_for`, reused rather than reimplemented.
    pub sound_kinds: Vec<spp::layer2::emit::TransformKind>,
    /// How many UDDP certificates the in-process decider produced. Zero for a
    /// verdict the pre-filter proved without waking the decider.
    pub certs: usize,
    /// Where the verdict came from: `"uddp"` (the full Presburger pipeline),
    /// or `"prefilter:…"` naming the cheap proof that decided the loop (see
    /// the pre-filter section below). Observability for the fast path — a
    /// test can assert which path a shape took.
    pub basis: String,
    /// The artifact IR the verdict was computed over. Kept so a caller (or a
    /// test) can re-run the analysis or print the loop.
    pub m0_loop: Loop,
}

impl LoopVerdict {
    /// Does this verdict license the threaded emission path?
    pub fn is_doall(&self) -> bool {
        matches!(self.kind, spp::layer1::LoopKind::Doall)
    }

    /// Does SPP's catalog offer a *parallel* kind for this loop? This is the
    /// second, independent gate: a `Doall` classification whose lowered form
    /// the emitter refuses still gets no parallel kind.
    pub fn offers_parallel(&self) -> bool {
        use spp::layer2::emit::TransformKind::*;
        self.sound_kinds
            .iter()
            .any(|k| matches!(k, Parallel | TiledParallel | SimdParallel | Full))
    }
}

// ---------------------------------------------------------------------------
// The emission plan
// ---------------------------------------------------------------------------

/// Everything the backend needs to emit one certified-Doall loop as a call to
/// `jxrt_parallel_for`. Built by [`plan_for`] from a recognised loop; a loop
/// that is recognised but not certified `Doall` gets no plan.
#[derive(Debug, Clone)]
pub struct ParallelPlan {
    /// 1 for a single loop, 2 for a two-level nest. A depth-2 plan
    /// parallelises the **outer** IV and runs the inner loop scalar inside
    /// each outer-iteration invocation of the out-of-line body, so every
    /// field below — the chunking, the parameter block, the bound rewrite —
    /// describes the *outer* level exactly as a depth-1 plan's does.
    pub depth: usize,
    /// The inner loop of a depth-2 nest. `None` for a depth-1 plan.
    ///
    /// Descriptive, not load-bearing: the synthesized body for a depth-2 plan
    /// is the *outer* loop's blocks with the outer comparison rewritten to the
    /// chunk's bound, so the inner loop runs to its own constant bounds once
    /// per outer iteration and never sees a chunk bound. What the descriptor
    /// buys is a self-describing plan — a reader (and the vectorizer's gate)
    /// can see which level is parallelised and which is not — plus the inner
    /// IV's iteration space for a test to pin.
    pub inner: Option<InnerPlan>,
    /// The loop header block: the block whose entry edge the parallel call
    /// replaces.
    pub header: BId,
    /// The block that jumps into the header (the loop's preheader). Its
    /// terminator is where the call is emitted.
    pub preheader: BId,
    /// The block the loop exits to. The call transfers here.
    pub exit: BId,
    /// Index of the IV among the header's parameters.
    pub iv_slot: usize,
    /// The iteration space: `iv ∈ {lo, lo+step, …}` while `iv < hi`.
    pub lo: i64,
    pub hi: i64,
    /// The value the body function's comparison tests against — `hi` for a
    /// `<` loop, `hi - 1` for a `<=` one.
    pub bound_value: i64,
    pub step: i64,
    /// The IV's value once the loop has finished — what the exit block's IV
    /// parameter must be fed with.
    pub final_iv: i64,
    /// Header parameter slots (excluding the IV's) that are loop-invariant.
    /// The body function loads them from the parameter block, in this order.
    pub invariant_slots: Vec<usize>,
    /// Op index, within the header block, of the comparison whose bound
    /// operand the body function replaces with a load of `hi`.
    pub bound_op_idx: usize,
    /// When the bound is an op *in the header* that nothing but the
    /// comparison reads, this is that op's index. Descriptive only: the
    /// synthesized body no longer rewrites the bound's *definition* (the
    /// chunk's upper bound arrives as an argument, so the comparison's operand
    /// is substituted directly and the defining op is simply left dead), but
    /// the shape is still what tells a reader where the bound came from.
    pub bound_def_idx: Option<usize>,
    /// Which operand of that comparison is the bound (0 = left, 1 = right).
    pub bound_operand: usize,
    /// The blocks that make up the loop, in the function's block order. The
    /// backend skips them: the parallel call replaces them. For a depth-2 plan
    /// this is the whole nest — the outer header, the inner loop and the outer
    /// update — because the out-of-line body is the outer loop and the inner
    /// loop is what one outer iteration runs.
    ///
    /// A plan with a runtime guard ([`ParallelPlan::rt_bound`]) is the
    /// exception: those blocks are *emitted*, because a failed guard clause
    /// transfers into them and they are the scalar fallback.
    pub loop_blocks: Vec<BId>,
    /// The verdict that licensed this plan.
    pub verdict: LoopVerdict,
    /// The runtime bound, when the loop's upper one is not a compile-time
    /// constant. `None` for a constant-bound plan, whose `hi` is the real
    /// exclusive upper and whose emission is exactly what it always was.
    ///
    /// When this is `Some`, `hi` is the symbolic bound the artifact IR was
    /// classified over (see [`RT_BOUND_SYMBOLIC`]) — never emitted — and
    /// `final_iv` is likewise not the IV's real final value, which the call
    /// site computes from the bound it reads.
    pub rt_bound: Option<RuntimeBound>,
    /// The guard the runtime bound needs, tested at the call site before the
    /// parallel call. Empty for a constant-bound plan.
    pub guards: Vec<GuardClause>,
    /// The flattened form of a depth-2 nest the vectorizer takes, or `None`.
    ///
    /// When this is `Some`, the plan's `lo`/`hi`/`step` describe the
    /// **flattened** iteration space `[0, H*W)` rather than the outer IV's,
    /// and the out-of-line body is the vector loop over that space. Every
    /// other field — `header`, `preheader`, `exit`, `iv_slot`,
    /// `invariant_slots`, `bound_*`, `loop_blocks` — still describes the
    /// *original* function, because that is what the backend's call site, its
    /// block-skipping and its exit-block rewrite are written against. The
    /// fallback path (a nest the vectorizer refuses) reads exactly those and
    /// never looks at this.
    pub flat: Option<FlatPlan>,
}

/// The flattened view of a depth-2 nest: the same nest, expressed as the 1-D
/// map it is equivalent to.
///
/// A perfect nest whose inner loop sweeps a whole row — `j` from zero, every
/// access `W*i + j + off` with the same row stride `W` — visits the elements
/// of row-major memory in one contiguous run, so the whole nest is the flat
/// map `for (k = 0; k < H*W; k = k + 1) { a[k + off] = … }` over the same
/// bases. Flattening it is what lets the depth-1 vectorizer, which is written
/// against a single unit-stride induction variable, take a nest at all: the
/// alternative is a second, hand-written vector loop for the inner level,
/// emitted straight to machine code with no SSA form to hang it on.
///
/// The flattened body is the inner loop's own blocks, entered directly, with
/// the outer IV pinned to the value it has on entry — zero, which is exactly
/// what makes `W*i + j` come out as `j`. Nothing else changes: every guard,
/// every bounds check and every out-of-bounds arm the lowering emitted is
/// still there, so the vector loop's shape check sees the same body the
/// scalar nest runs.
#[derive(Debug, Clone)]
pub struct FlatPlan {
    /// The synthesized flat body. It is **never executed**: the vectorizer
    /// walks it to recognize the map, and the emitter reads the shape it
    /// produced. It exists so the depth-1 machinery has a function whose
    /// blocks it can analyse, rather than a second analysis written against
    /// two induction variables.
    pub func: &'static Function,
    /// The flat body's loop header — the nest's own inner header.
    pub header: BId,
    /// The flat body's entry block, which stands in for the loop's preheader:
    /// it is the one predecessor of the header that is outside the loop.
    pub preheader: BId,
    /// The flat body's exit block — the nest's own inner exit, under its
    /// original id.
    pub exit: BId,
    /// The inner IV's slot in the flat body's header.
    pub iv_slot: usize,
    /// The flat iteration space, which is the plan's own.
    pub lo: i64,
    pub hi: i64,
    pub step: i64,
    /// The value the flat body's comparison names over the whole flat space:
    /// `hi` for a strict `<` with the IV on the left, `hi - 1` otherwise.
    /// `synthesize_body` derives the chunk's bound from exactly this pair, so
    /// it has to be the flat space's rather than the inner loop's.
    pub bound_value: i64,
    /// The inner header's comparison, in the terms the bound rewrite needs.
    pub bound_op_idx: usize,
    pub bound_operand: usize,
    /// Every non-IV slot of the flat body's header, in slot order — the
    /// parameter block's layout, which is the order `emit_parallel_call`
    /// writes it in and the order a shape's base index counts.
    pub invariant_slots: Vec<usize>,
    /// The original function's outer-header slot each `invariant_slots` entry
    /// is read from. The two lists are parallel: the parameter block is built
    /// in `invariant_slots` order, and each of its words is the value the
    /// original outer header carried in the matching `orig_slots` slot.
    pub orig_slots: Vec<usize>,
    /// The flat body's loop blocks — the inner loop's own live region.
    pub loop_blocks: Vec<BId>,
}

/// The inner level of a depth-2 nest, as its plan describes it.
///
/// A depth-2 plan splits the *outer* IV across the threads; every invocation
/// of the out-of-line body then runs the full inner loop from `lo` to `hi`
/// with the step the source spelled. The inner bounds are therefore never
/// chunk bounds, which is why this is a descriptor rather than a second set
/// of chunking parameters.
///
/// For a *flattened* nest (see [`FlatPlan`]) the descriptor still describes
/// the inner loop as the source spelled it — the plan's own `lo`/`hi`/`step`
/// are the flattened space's — so a reader can see both levels.
#[derive(Debug, Clone)]
pub struct InnerPlan {
    /// The inner loop's header block.
    pub header: BId,
    /// The block that jumps into the inner header — inside the outer loop.
    pub preheader: BId,
    /// The block the inner loop exits to.
    pub exit: BId,
    /// Index of the inner IV among the inner header's parameters.
    pub iv_slot: usize,
    /// The inner iteration space: `iv ∈ {lo, lo+step, …}` while `iv < hi`.
    pub lo: i64,
    pub hi: i64,
    /// The value the inner comparison names — `hi` for `<`, `hi - 1` for `<=`.
    pub bound_value: i64,
    pub step: i64,
    /// The inner IV's value once the inner loop has finished.
    pub final_iv: i64,
    /// The inner comparison's operator, as the source spelled it.
    pub bound_op: CmpOp,
    /// The inner loop's own live blocks — a subset of
    /// [`ParallelPlan::loop_blocks`].
    pub loop_blocks: Vec<BId>,
}

// ---------------------------------------------------------------------------
// The runtime-bounded expansion
// ---------------------------------------------------------------------------

/// The upper bound a runtime-bounded loop's artifact IR carries.
///
/// The real bound is a value the program computes, so no compile-time number
/// describes it. What the artifact IR needs is a bound the *dependence*
/// analysis can reason about soundly, and the sound choice is an
/// over-approximation: a space at least as large as any the program can run.
/// Every `Safe` conclusion the pairwise arithmetic draws is either
/// independent of the trip count or drawn from a range test that a larger
/// space only makes more likely to report `Carried` (see [`pair_depth1`]), so
/// a large bound can turn a real `Doall` into a correctly-refused loop, never
/// the reverse. The value is never emitted: the call site reads the real
/// bound at run time (see [`RuntimeBound`]).
const RT_BOUND_SYMBOLIC: i64 = 1 << 40;

/// Where a runtime loop bound comes from, in the terms the call site needs.
///
/// Both variants name a *header slot*: the value the preheader feeds that
/// slot with is what the block being replaced can still read, because the
/// bridge has already proved every non-IV header parameter crosses the back
/// edge unchanged.
#[derive(Debug, Clone)]
pub enum BoundSrc {
    /// The bound is the element count of the array in header slot `slot` —
    /// the `i < a.length` form.
    ArrayLen { slot: usize },
    /// The bound is the value the preheader feeds header slot `slot` with —
    /// the `i < n` form, for any loop-invariant `n`.
    Value { slot: usize },
}

/// A recognised loop whose upper bound is not a compile-time constant.
#[derive(Debug, Clone)]
pub struct RuntimeBound {
    pub src: BoundSrc,
    /// `hi_exclusive = bound + adj`: `0` for `<`, `1` for `<=`.
    pub adj: i64,
}

/// One clause of the runtime guard that licenses the parallel emission.
///
/// A clause is a fact the call site tests before the parallel call; a failed
/// clause transfers to the loop's own blocks, which are the scalar code.
#[derive(Debug, Clone)]
pub enum GuardClause {
    /// `bound + slack <= len(base)` — every access on this base stays inside
    /// it over the whole iteration space. `slack` is `adj + off` for the
    /// largest `off` any access on the base uses, so one clause covers them
    /// all. `const_len` is the base's compile-time element count when it has
    /// one (a local array literal); `None` reads the header word at run time.
    InBounds {
        base_slot: usize,
        slack: i64,
        const_len: Option<i64>,
    },
    /// `base_a != base_b` — two bases the artifact IR names differently are
    /// distinct objects, so the base-name alias reading is a fact rather than
    /// a guess. Only two *slot* bases need this: a fresh `AllocArray` cannot
    /// be the same object as any value that existed before the call.
    Disjoint { slot_a: usize, slot_b: usize },
}

/// The base of one access, in the terms the artifact IR and the guard need.
///
/// The naming is the soundness-critical part: a distinct name is a claim that
/// two bases are different objects, and only a distinct `AllocArray` site
/// makes that claim a fact. A base that is merely a loop-invariant *value* —
/// a parameter, a global, a field — may alias any other such value, so it is
/// named per slot and the guard carries the `Disjoint` clauses that make the
/// naming honest.
#[derive(Debug, Clone)]
enum BaseFact {
    /// A distinct `AllocArray` site: a fresh object by construction.
    Alloc {
        loc: (usize, usize),
        len: Option<i64>,
        /// The header slot carrying its pointer, when the walk finds one.
        slot: Option<usize>,
    },
    /// A loop-invariant value the header carries in `slot`.
    Slot { slot: usize },
}

impl BaseFact {
    /// The artifact-IR name. Two `Alloc` facts at different sites are
    /// different objects; two `Slot` facts at different slots are only
    /// *assumed* to be, which is what the `Disjoint` clauses pay for.
    fn name(&self) -> String {
        match self {
            BaseFact::Alloc { loc, .. } => format!("alloc{}_{}", loc.0, loc.1),
            BaseFact::Slot { slot } => format!("param{}", slot),
        }
    }

    /// The header slot the call site reads this base's pointer from. A
    /// runtime-bounded plan needs it for every base — an `Alloc` base's
    /// pointer is threaded through the header like any other invariant.
    fn slot(&self) -> Option<usize> {
        match self {
            BaseFact::Alloc { slot, .. } => *slot,
            BaseFact::Slot { slot } => Some(*slot),
        }
    }

    /// Is this base a *value* rather than a fresh object — so that two of them
    /// may be the same array, and the guard has to say they are not?
    fn is_value(&self) -> bool {
        matches!(self, BaseFact::Slot { .. })
    }
}

/// Place one access's base: a distinct `AllocArray` site when the resolver
/// finds one, otherwise the header slot that carries the value.
///
/// The two passes over the accesses (raw, then live) call this with their own
/// resolver and live set, which is what keeps the base naming identical
/// between them — the cross-check downstream compares names.
fn place_base(
    func: &Function,
    index: &HashMap<BId, usize>,
    live: &HashSet<(usize, usize)>,
    backs: &HashSet<(usize, usize)>,
    resolver: &Resolver,
    h: usize,
    n_params: usize,
    iv_slot: usize,
    b: usize,
    object: VReg,
) -> Option<BaseFact> {
    let mut seen = HashSet::new();
    let slot_of = |object: VReg| -> Option<usize> {
        let mut seen = HashSet::new();
        let s = header_slot_of(func, index, live, backs, h, n_params, b, object, &mut seen)?;
        (s != iv_slot).then_some(s)
    };
    if let Some(loc) = resolver.of(b, object, &mut seen) {
        return Some(BaseFact::Alloc {
            len: const_array_len(func, loc),
            loc,
            slot: slot_of(object),
        });
    }
    Some(BaseFact::Slot {
        slot: slot_of(object)?,
    })
}

/// The guard context a liveness proof runs under.
///
/// `None` for a constant-bound loop, where the compile-time in-bounds proof
/// decides which edges are dead. `Some` for a runtime-bounded one, where the
/// proof is the runtime guard: an edge whose branch is a bounds test the
/// guard settles is dead, because the parallel body only runs once the guard
/// has passed.
struct GuardCtx {
    /// `adj + off` per base slot — the strongest clause the guard carries for
    /// that base.
    slack_of: HashMap<usize, i64>,
    adj: i64,
}

impl GuardCtx {
    /// Does the guard settle a bounds test of `iv + off` against the length
    /// of the base in `slot`? It does when the base's clause is at least as
    /// strong as this index's own requirement.
    fn settles(&self, slot: usize, coeff: i64, off: i64) -> bool {
        coeff == 1 && self.slack_of.get(&slot) == Some(&(self.adj + off))
    }
}

// ---------------------------------------------------------------------------
// SSA indexing helpers
// ---------------------------------------------------------------------------

/// A value's identity: the block that defines it and the local VReg.
type Val = (usize, VReg);

/// The defining op of `v` in block `bidx`, when `v` is not a block parameter.
fn def_op(func: &Function, bidx: usize, v: VReg) -> Option<(usize, usize)> {
    let b = &func.blocks[bidx];
    let np = b.params.len() as u32;
    if v.0 < np {
        return None;
    }
    let oi = (v.0 - np) as usize;
    if oi < b.ops.len() {
        Some((bidx, oi))
    } else {
        None
    }
}

/// The edges leaving block `bidx`, as `(target_block_idx, args)`.
fn out_edges(func: &Function, bidx: usize, index: &HashMap<BId, usize>) -> Vec<(usize, Vec<VReg>)> {
    match func.blocks[bidx].ops.as_slice().last() {
        Some(Op::Jump { target, args }) => index
            .get(target)
            .map(|&t| vec![(t, args.clone())])
            .unwrap_or_default(),
        Some(Op::Branch {
            then,
            then_args,
            else_,
            else_args,
            ..
        }) => {
            let mut v = Vec::new();
            if let Some(&t) = index.get(then) {
                v.push((t, then_args.clone()));
            }
            if let Some(&t) = index.get(else_) {
                v.push((t, else_args.clone()));
            }
            v
        }
        _ => Vec::new(),
    }
}

/// The edges entering block `bidx`, as `(pred_block_idx, args)`.
///
/// Scans each block's terminator directly: the old implementation called
/// `out_edges` per block, which allocates a fresh edge list and clones the
/// argument vector for every block on every query — and this function sits
/// inside the affine resolvers' per-value walks, so that was quadratic
/// allocation churn. Matching the terminator in place clones an argument
/// vector only for the (at most two) edges that actually enter `bidx`.
fn in_edges(func: &Function, bidx: usize, _index: &HashMap<BId, usize>) -> Vec<(usize, Vec<VReg>)> {
    let target = func.blocks[bidx].id;
    let mut v = Vec::new();
    for p in 0..func.blocks.len() {
        match func.blocks[p].ops.as_slice().last() {
            Some(Op::Jump { target: t, args }) if *t == target => v.push((p, args.clone())),
            Some(Op::Branch {
                then,
                then_args,
                else_,
                else_args,
                ..
            }) => {
                if *then == target {
                    v.push((p, then_args.clone()));
                }
                if *else_ == target {
                    v.push((p, else_args.clone()));
                }
            }
            _ => {}
        }
    }
    v
}

/// The integer constant a `ConstInt` op carries.
fn const_int(op: &Op) -> Option<i64> {
    match op {
        Op::ConstInt { value, .. } => Some(*value as i64),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Loop recognition
// ---------------------------------------------------------------------------

/// A recognised `for` loop, in the terms the artifact IR and the emission
/// plan need.
struct LoopShape {
    header: usize,
    preheader: usize,
    update: usize,
    exit: usize,
    iv_slot: usize,
    /// The iteration space, exclusive upper: `iv ∈ {lo, lo+step, …} < hi`.
    lo: i64,
    hi: i64,
    /// The bound the loop's own comparison names: `hi` for `<`, `hi - 1` for
    /// `<=`. The body function's comparison is the loop's, so this — not the
    /// exclusive upper — is what its bound operand must be fed with.
    bound_value: i64,
    step: i64,
    /// The bound operator as the JS source spelled it.
    bound_op: CmpOp,
    /// Live blocks of the loop (the header, the body, the update block).
    region: HashSet<usize>,
    /// Live intra-loop edges, as `(from, to)` block-index pairs.
    live_edges: HashSet<(usize, usize)>,
    /// Op index in the header of the comparison against the upper bound.
    bound_op_idx: usize,
    /// See [`ParallelPlan::bound_def_idx`].
    bound_def_idx: Option<usize>,
    /// Which operand of that comparison is the bound (0 = left, 1 = right).
    bound_operand: usize,
    /// The accesses, in program order.
    accesses: Vec<AccessFact>,
    /// The runtime bound, when the loop's upper one is not a compile-time
    /// constant. `None` for every loop the constant-bound path accepts.
    rt: Option<RuntimeBound>,
    /// The guard the runtime bound needs. Empty for a constant-bound loop,
    /// whose in-bounds proof is the compile-time one.
    guards: Vec<GuardClause>,
}

/// One memory access the loop body performs.
#[derive(Debug, Clone)]
struct AccessFact {
    is_write: bool,
    /// `index = coeff * iv + offset`.
    coeff: i64,
    offset: i64,
    /// The base's name in the artifact IR.
    base: String,
    /// The base's element count, when it is a compile-time constant.
    base_len: Option<i64>,
    /// The base, in the terms the guard needs. `None` for an access the raw
    /// pass could not place — those are skipped there and refused in the
    /// second pass.
    base_fact: Option<BaseFact>,
}

/// The affine form `coeff * iv + offset` of the value `v` referenced in block
/// `bidx`, or `None` when it is not affine in the IV.
struct Affine<'a> {
    func: &'a Function,
    index: &'a HashMap<BId, usize>,
    /// Every value that denotes the IV, as a must-analysis fixpoint over the
    /// loop's live edges (see [`iv_values`]). The IV is not one value: the
    /// lowerer threads it through every block of the loop as a parameter, and
    /// the back edge feeds the header `iv + step`.
    iv_vals: &'a HashSet<Val>,
    live: &'a HashSet<(usize, usize)>,
    /// The loop's live blocks.
    region: &'a HashSet<usize>,
    /// Every back edge in the function, as `(source, header)`. A loop
    /// header's parameters are read through its *entry* edges only: the back
    /// edge carries the same value (the caller has verified it is passed
    /// unchanged for the loop it is recognising, and for any other loop the
    /// value is that loop's own business), and following it would close a
    /// cycle around the whole loop.
    back_edges: &'a HashSet<(usize, usize)>,
}

impl<'a> Affine<'a> {
    fn of(&self, bidx: usize, v: VReg, seen: &mut HashSet<Val>) -> Option<(i64, i64)> {
        self.of_depth(bidx, v, seen, 0)
    }

    fn of_depth(&self, bidx: usize, v: VReg, seen: &mut HashSet<Val>, depth: u32) -> Option<(i64, i64)> {
        // `seen` is the recursion *stack*, not a visited set: two predecessors
        // routinely resolve through the same value (a diamond), and a global
        // visited set would make the second one fail. It is removed on the way
        // out, so only a genuine cycle is cut.
        if depth > 64 || !seen.insert((bidx, v)) {
            return None;
        }
        let out = self.of_inner(bidx, v, seen, depth);
        seen.remove(&(bidx, v));
        out
    }

    fn of_inner(&self, bidx: usize, v: VReg, seen: &mut HashSet<Val>, depth: u32) -> Option<(i64, i64)> {
        if self.iv_vals.contains(&(bidx, v)) {
            return Some((1, 0));
        }
        if let Some((b, oi)) = def_op(self.func, bidx, v) {
            return self.of_op(b, &self.func.blocks[b].ops.as_slice()[oi], seen, depth);
        }
        // A block parameter: every live predecessor must agree.
        let mut acc: Option<(i64, i64)> = None;
        for (p, args) in in_edges(self.func, bidx, self.index) {
            if !self.live.contains(&(p, bidx)) {
                continue;
            }
            if self.back_edges.contains(&(p, bidx)) {
                continue;
            }
            let k = v.0 as usize;
            if k >= args.len() {
                return None;
            }
            let a = args[k];
            // A value that enters the loop from outside must be a
            // *compile-time* constant. A loop-invariant runtime value — the
            // outer induction variable of an enclosing loop is the case that
            // matters — is not one: folding it to a constant would describe a
            // different loop than the one that runs, and the verdict would be
            // about that other loop. So an index that reaches outside the
            // loop for anything but a constant is outside the subset.
            let got = if self.region.contains(&p) {
                self.of_depth(p, a, seen, depth + 1)?
            } else {
                (0, const_within(self.func, p, a)?)
            };
            acc = Some(match acc {
                None => got,
                Some(x) => {
                    if x != got {
                        return None;
                    }
                    x
                }
            });
        }
        acc
    }

    fn of_op(&self, bidx: usize, op: &Op, seen: &mut HashSet<Val>, depth: u32) -> Option<(i64, i64)> {
        match op {
            Op::ConstInt { value, .. } => Some((0, *value as i64)),
            Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
                let a = self.of_depth(bidx, *left, seen, depth + 1)?;
                let b = self.of_depth(bidx, *right, seen, depth + 1)?;
                Some((a.0 + b.0, a.1 + b.1))
            }
            Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
                let a = self.of_depth(bidx, *left, seen, depth + 1)?;
                let b = self.of_depth(bidx, *right, seen, depth + 1)?;
                Some((a.0 - b.0, a.1 - b.1))
            }
            Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } => {
                let a = self.of_depth(bidx, *left, seen, depth + 1)?;
                let b = self.of_depth(bidx, *right, seen, depth + 1)?;
                // At most one side may depend on the IV.
                if a.0 != 0 && b.0 != 0 {
                    return None;
                }
                if a.0 == 0 {
                    Some((a.1 * b.0, a.1 * b.1))
                } else {
                    Some((b.1 * a.0, b.1 * a.1))
                }
            }
            _ => None,
        }
    }
}

/// Resolve the value `v` in block `bidx` to the op that defines it, following
/// live edges only. `None` when the value is not uniquely defined, or is
/// defined inside the loop.
struct Resolver<'a> {
    func: &'a Function,
    index: &'a HashMap<BId, usize>,
    region: &'a HashSet<usize>,
    live: &'a HashSet<(usize, usize)>,
    /// Every back edge in the function, as `(source, header)`. See
    /// [`Affine::back_edges`].
    back_edges: &'a HashSet<(usize, usize)>,
}

impl<'a> Resolver<'a> {
    fn of(&self, bidx: usize, v: VReg, seen: &mut HashSet<Val>) -> Option<(usize, usize)> {
        self.of_depth(bidx, v, seen, 0)
    }

    fn of_depth(&self, bidx: usize, v: VReg, seen: &mut HashSet<Val>, depth: u32) -> Option<(usize, usize)> {
        if depth > 64 || !seen.insert((bidx, v)) {
            return None;
        }
        let out = self.of_inner(bidx, v, seen, depth);
        seen.remove(&(bidx, v));
        out
    }

    fn of_inner(&self, bidx: usize, v: VReg, seen: &mut HashSet<Val>, depth: u32) -> Option<(usize, usize)> {
        if let Some(loc) = def_op(self.func, bidx, v) {
            // Defined inside the loop: not loop-invariant.
            return if self.region.contains(&loc.0) {
                None
            } else {
                Some(loc)
            };
        }
        let mut acc: Option<(usize, usize)> = None;
        for (p, args) in in_edges(self.func, bidx, self.index) {
            if !self.live.contains(&(p, bidx)) {
                continue;
            }
            if self.back_edges.contains(&(p, bidx)) {
                continue;
            }
            let k = v.0 as usize;
            if k >= args.len() {
                return None;
            }
            let got = self.of_depth(p, args[k], seen, depth + 1)?;
            acc = Some(match acc {
                None => got,
                Some(a) => {
                    if a != got {
                        return None;
                    }
                    a
                }
            });
        }
        acc
    }
}

/// The compile-time constant the value `v` in block `b` denotes, following
/// ops *within that block only*. A block parameter is not a constant — it is
/// a value that arrived from somewhere else, and this routine's whole job is
/// to refuse exactly that.
fn const_within(func: &Function, b: usize, v: VReg) -> Option<i64> {
    let (lb, oi) = def_op(func, b, v)?;
    if lb != b {
        return None;
    }
    let ops = func.blocks[b].ops.as_slice();
    match &ops[oi] {
        Op::ConstInt { value, .. } => Some(*value as i64),
        Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
            Some(const_within(func, b, *left)? + const_within(func, b, *right)?)
        }
        Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
            Some(const_within(func, b, *left)? - const_within(func, b, *right)?)
        }
        Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } => {
            Some(const_within(func, b, *left)? * const_within(func, b, *right)?)
        }
        _ => None,
    }
}

/// The element count of the array defined at `loc`, when it is a compile-time
/// constant: an `AllocArray` whose length operand is a `ConstInt` in the same
/// block.
fn const_array_len(func: &Function, loc: (usize, usize)) -> Option<i64> {
    let (b, oi) = loc;
    let ops = func.blocks[b].ops.as_slice();
    let Op::AllocArray { length, .. } = &ops[oi] else {
        return None;
    };
    let np = func.blocks[b].params.len() as u32;
    let li = length.0.checked_sub(np)? as usize;
    const_int(&ops[li])
}

/// A stable, sound name for a base array.
///
/// Two bases get different names only when each is a *distinct* `AllocArray`
/// site — a fresh object by construction, so they cannot alias. Every other
/// base (a parameter, a field, a global, a value defined inside the loop)
/// shares the one name `"$alias"`, so SPP's base-name alias pass treats them
/// as possibly the same array and the classification stays conservative.
fn base_name(loc: Option<(usize, usize)>) -> String {
    match loc {
        Some((b, oi)) => format!("alloc{}_{}", b, oi),
        None => "$alias".to_string(),
    }
}

/// The header parameter slot that carries `v` in block `b`, following live
/// edges only. `None` when the value is not one of the header's parameters —
/// a value defined inside the loop, or one the walk cannot pin to a single
/// slot.
///
/// This is what a runtime-bounded plan needs in place of the `Resolver`: the
/// call site reads a base's pointer (and, for an `ArrayLength` bound, its
/// element count) out of the *preheader's arguments*, which are indexed by
/// header slot. A base that is only a loop-invariant value — a parameter, a
/// global, a field — never resolves to a defining op outside the loop, so the
/// constant-bound path refuses it; the slot walk is what lets the guarded
/// path take it instead.
fn header_slot_of(
    func: &Function,
    index: &HashMap<BId, usize>,
    live: &HashSet<(usize, usize)>,
    backs: &HashSet<(usize, usize)>,
    header: usize,
    n_params: usize,
    b: usize,
    v: VReg,
    seen: &mut HashSet<Val>,
) -> Option<usize> {
    if !seen.insert((b, v)) {
        return None;
    }
    let out = if b == header {
        // The header's own parameters are the slots. The IV is not a base.
        ((v.0 as usize) < n_params).then_some(v.0 as usize)
    } else if (v.0 as usize) >= func.blocks[b].params.len() {
        None
    } else {
        let k = v.0 as usize;
        let mut acc: Option<usize> = None;
        for (p, args) in in_edges(func, b, index) {
            if !live.contains(&(p, b)) || backs.contains(&(p, b)) {
                continue;
            }
            if k >= args.len() {
                return None;
            }
            match (
                acc,
                header_slot_of(func, index, live, backs, header, n_params, p, args[k], seen),
            ) {
                (None, s) => acc = s,
                (Some(x), Some(s)) if x == s => {}
                _ => return None,
            }
        }
        acc
    };
    seen.remove(&(b, v));
    out
}

/// Is `op` one the threaded path cannot carry? A parallel body must not
/// allocate, call, print, store through a field, return, or trap: every one of
/// those either has an effect the chunk cannot confine or leaves the loop by a
/// route the body function cannot reproduce.
fn op_forbidden_in_parallel_body(op: &Op) -> bool {
    matches!(
        op,
        Op::AllocObject { .. }
            | Op::AllocArray { .. }
            | Op::Call { .. }
            | Op::TailCall { .. }
            | Op::Print { .. }
            | Op::PrintF64 { .. }
            | Op::PrintStr { .. }
            | Op::Return { .. }
            | Op::Trap { .. }
            | Op::Deopt { .. }
            | Op::FuncAddr { .. }
            | Op::GlobalBase
            | Op::Store { .. }
            | Op::ProxyCreate { .. }
            | Op::ProxyGet { .. }
            | Op::ProxySet { .. }
            | Op::ProxyHas { .. }
            | Op::ProxyDelete { .. }
            | Op::ProxyOwnKeys { .. }
            | Op::ProxyGetPrototypeOf { .. }
            | Op::ProxySetPrototypeOf { .. }
            | Op::ProxyIsExtensible { .. }
            | Op::ProxyPreventExtensions { .. }
            | Op::ProxyApply { .. }
            | Op::ProxyConstruct { .. }
            | Op::WithScopeEnter { .. }
            | Op::WithScopeExit
            | Op::WithScopeGet { .. }
            | Op::WithScopeSet { .. }
            | Op::ProtoMutate { .. }
            | Op::OsrEntry { .. }
            | Op::OsrExit { .. }
    )
}

/// The comparison a loop condition boils down to, after the lowering's
/// truthiness normalisation (`cmp` then `!= 0`). Returns the op's index
/// within its block and the op itself.
fn strip_truthiness<'a>(
    func: &'a Function,
    bidx: usize,
    v: VReg,
) -> Option<(usize, &'a Op)> {
    let mut cur = v;
    for _ in 0..8 {
        let (b, oi) = def_op(func, bidx, cur)?;
        let op = &func.blocks[b].ops.as_slice()[oi];
        match op {
            Op::I32Ne { left, right } | Op::I32Eq { left, right } => {
                let l = def_op(func, b, *left)
                    .and_then(|(_, i)| const_int(&func.blocks[b].ops.as_slice()[i]));
                let r = def_op(func, b, *right)
                    .and_then(|(_, i)| const_int(&func.blocks[b].ops.as_slice()[i]));
                if l == Some(0) {
                    cur = *right;
                    continue;
                }
                if r == Some(0) {
                    cur = *left;
                    continue;
                }
                return None;
            }
            _ => return Some((oi, op)),
        }
    }
    None
}

/// Every value that denotes the loop's IV, as a must-analysis fixpoint over
/// the loop's live edges.
///
/// The IV is not a single SSA value: the lowerer threads it through every
/// block of the loop as a parameter, and the back edge feeds the header
/// `iv + step`. A block parameter `k` of block `b` denotes the IV when *every*
/// live predecessor feeds it either a value that already denotes the IV or an
/// `iv + const`. The header's own IV slot is the seed — its entry edge feeds
/// the constant lower bound, which is not "the IV" in this sense, but the
/// parameter it names is the IV by construction (it is the one the back edge
/// increments).
fn iv_values(
    func: &Function,
    index: &HashMap<BId, usize>,
    header: usize,
    iv_slot: usize,
    live: &HashSet<(usize, usize)>,
) -> HashSet<Val> {
    let n = func.blocks.len();
    let mut must: HashSet<Val> = HashSet::new();
    must.insert((header, VReg(iv_slot as u32)));

    // The live predecessor edges, precomputed once. The fixpoint below used
    // to re-scan every block pair per round — a hash probe per (p, b) plus an
    // `out_edges` allocation per surviving predecessor — which is quadratic
    // churn on the very function shapes fannkuch exercises. With the edges in
    // hand, each round touches only real edges.
    let mut live_preds: Vec<Vec<(usize, Vec<VReg>)>> = vec![Vec::new(); n];
    for p in 0..n {
        for (t, args) in out_edges(func, p, index) {
            if live.contains(&(p, t)) {
                live_preds[t].push((p, args));
            }
        }
    }

    let mut grew = true;
    while grew {
        grew = false;
        for b in 0..n {
            let np = func.blocks[b].params.len();
            for k in 0..np {
                if must.contains(&(b, VReg(k as u32))) {
                    continue;
                }
                let mut preds = 0usize;
                let mut all = true;
                for (p, args) in &live_preds[b] {
                    if k >= args.len() {
                        all = false;
                        break;
                    }
                    preds += 1;
                    // Only a value that *is* the IV counts. `iv + const` does
                    // not: `a[i+1]`'s index is `i+1`, and calling it "the IV"
                    // would fold the `+1` away and describe a different
                    // access than the one that runs.
                    if !must.contains(&(*p, args[k])) {
                        all = false;
                        break;
                    }
                }
                if all && preds > 0 {
                    must.insert((b, VReg(k as u32)));
                    grew = true;
                }
            }
        }
    }
    must
}

/// The dominator sets of the reachable blocks: `dom[b]` is the set of blocks
/// that dominate `b` (including `b` itself).
///
/// Computed by the standard iterative data-flow equations over the subgraph
/// reachable from the entry. Unreachable blocks get an empty set — they have
/// no dominators, and no edge into one is a back edge.
fn dominators(func: &Function, index: &HashMap<BId, usize>) -> Vec<HashSet<usize>> {
    let n = func.blocks.len();
    let entry = index.get(&func.entry).copied().unwrap_or(0);
    let mut dom: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    // Reachability first: the equations are only sound on the reachable
    // subgraph, and an unreachable block must not widen anyone's set.
    let reach = reachable(func, index, entry, &[]);
    let order: Vec<usize> = {
        let mut v: Vec<usize> = reach.iter().copied().collect();
        v.sort_unstable();
        v
    };
    let all: HashSet<usize> = order.iter().copied().collect();
    dom[entry] = HashSet::new();
    dom[entry].insert(entry);
    for &b in order.iter() {
        if b != entry {
            dom[b] = all.clone();
        }
    }
    // The reachable predecessor lists, precomputed once. The fixpoint below
    // used to re-scan every block pair per round (an `out_edges` allocation
    // per candidate predecessor) — quadratic churn the round count then
    // multiplied. With the lists in hand each round touches real edges only.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for p in 0..n {
        if !reach.contains(&p) {
            continue;
        }
        for (t, _) in out_edges(func, p, index) {
            preds[t].push(p);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order {
            if b == entry {
                continue;
            }
            let mut new_set: Option<HashSet<usize>> = None;
            for &p in &preds[b] {
                new_set = Some(match new_set {
                    None => dom[p].clone(),
                    Some(acc) => acc.intersection(&dom[p]).copied().collect(),
                });
            }
            let mut new_set = match new_set {
                Some(s) => s,
                None => continue,
            };
            new_set.insert(b);
            if new_set != dom[b] {
                dom[b] = new_set;
                changed = true;
            }
        }
    }
    dom
}

/// Every back edge in the function, as `(source_block, header_block)`.
///
/// An edge `p → b` is a back edge when `b` dominates `p` — the textbook
/// definition, and the one that matters here: it identifies exactly the edges
/// that close a cycle around a loop. Resolving a value through a back edge
/// would walk the loop forever, so both resolvers skip them: a loop header's
/// parameters are read through its entry edges, which is sound because the
/// back edge carries the same value (the caller verifies that for the loop it
/// is recognising, and for any other loop the value is that loop's own
/// business).
fn back_edges(
    func: &Function,
    index: &HashMap<BId, usize>,
    dom: &[HashSet<usize>],
) -> HashSet<(usize, usize)> {
    let n = func.blocks.len();
    let mut out: HashSet<(usize, usize)> = HashSet::new();
    for p in 0..n {
        for (t, _) in out_edges(func, p, index) {
            if dom[p].contains(&t) {
                out.insert((p, t));
            }
        }
    }
    out
}

/// Recognise every `for` loop in `func` that is in the accepted subset.
///
/// Takes the function's CFG analysis (block index, back edges, loop headers,
/// dominator sets) from the caller — `analyse_function` computes it once per
/// function and shares it with the depth-2 arm, where it used to be computed
/// again (and `back_edges` used to re-run `dominators` internally, so the
/// old call pattern paid for the dominator fixpoint four times per function).
fn recognise(
    func: &Function,
    index: &HashMap<BId, usize>,
    backs: &HashSet<(usize, usize)>,
    headers: &HashSet<usize>,
    dom: &[HashSet<usize>],
) -> Vec<LoopShape> {
    let n = func.blocks.len();
    let mut out = Vec::new();
    for h in 0..n {
        if let Some(shape) = recognise_one(func, index, backs, headers, dom, h) {
            out.push(shape);
        }
    }
    out
}

/// Try to recognise the loop whose header is block `h`.
fn recognise_one(
    func: &Function,
    index: &HashMap<BId, usize>,
    backs: &HashSet<(usize, usize)>,
    headers: &HashSet<usize>,
    dom: &[HashSet<usize>],
    h: usize,
) -> Option<LoopShape> {
    let header = &func.blocks[h];
    if header.params.is_empty() {
        return None;
    }
    // The terminator must be a two-way branch out of the loop.
    let Some(Op::Branch {
        cond,
        then,
        else_,
        else_args,
        ..
    }) = header.ops.as_slice().last()
    else {
        return None;
    };
    let then_idx = *index.get(then)?;
    let exit = *index.get(else_)?;
    let _ = then_idx;

    // A loop nested inside another one is outside the subset. The inner loop's
    // induction variable is a value the outer loop carries, so an index like
    // `b[i*2 + j]` is affine in *two* variables; describing it as affine in one
    // of them would analyse a different loop than the one that runs. The
    // follow-on is to express the nest as one depth-2 artifact loop, which the
    // IR already supports — until then, the nest falls back to scalar.
    if headers.iter().any(|&h2| h2 != h && dom[h].contains(&h2)) {
        return None;
    }

    // The header's predecessors: exactly two, the preheader (outside the
    // loop) and the update block (the back edge).
    let mut preds: Vec<(usize, Vec<VReg>)> = Vec::new();
    for p in 0..func.blocks.len() {
        for (t, args) in out_edges(func, p, index) {
            if t == h {
                preds.push((p, args));
            }
        }
    }
    if preds.len() != 2 {
        return None;
    }
    let reachable_from_header = reachable(func, index, h, &[exit]);
    let mut preheader = None;
    let mut update = None;
    for (p, _) in &preds {
        if reachable_from_header.contains(p) {
            if update.is_some() {
        return None;
            }
            update = Some(*p);
        } else if preheader.is_some() {
        return None;
        } else {
            preheader = Some(*p);
        }
    }
    let preheader = preheader?;
    let update = update?;
    if preheader == update {
        return None;
    }

    let pre_args = preds.iter().find(|(p, _)| *p == preheader)?.1.clone();
    let back_args = preds.iter().find(|(p, _)| *p == update)?.1.clone();
    if pre_args.len() != header.params.len() || back_args.len() != header.params.len() {
        return None;
    }

    // The exit must take the header's own parameters, in order — otherwise the
    // exit's value for a slot is not the entry value and the parallel call
    // cannot reproduce it.
    if else_args.len() != header.params.len() {
        return None;
    }
    for (k, a) in else_args.iter().enumerate() {
        if a.0 != k as u32 {
        return None;
        }
    }

    // The IV: the header parameter the back edge redefines as `iv + step`
    // with a constant positive step.
    let mut iv_slot = None;
    let mut step = 0i64;
    {
        let np = func.blocks[update].params.len() as u32;
        let ops = func.blocks[update].ops.as_slice();
        for k in 0..header.params.len() {
            let bv = back_args[k];
            if bv.0 < np {
                continue;
            }
            let oi = (bv.0 - np) as usize;
            if oi >= ops.len() {
                continue;
            }
            let s = match &ops[oi] {
                Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
                    if *left == VReg(k as u32) {
                        def_op(func, update, *right).and_then(|(_, i)| const_int(&ops[i]))
                    } else if *right == VReg(k as u32) {
                        def_op(func, update, *left).and_then(|(_, i)| const_int(&ops[i]))
                    } else {
                        None
                    }
                }
                Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
                    if *left == VReg(k as u32) {
                        def_op(func, update, *right)
                            .and_then(|(_, i)| const_int(&ops[i]))
                            .map(|s| -s)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(s) = s {
                if s <= 0 {
        return None;
                }
                if iv_slot.is_some() {
        return None;
                }
                iv_slot = Some(k);
                step = s;
            }
        }
    }
    let iv_slot = iv_slot?;

    // Every other carried value must cross the back edge unchanged, or the
    // loop writes something the parallel body cannot reproduce.
    for k in 0..header.params.len() {
        if k == iv_slot {
            continue;
        }
        if back_args[k] != VReg(k as u32) {
        return None;
        }
    }

    // ---- the loop region, and which of its edges are live ---------------
    // First pass over *all* edges: the liveness proof needs the accesses, and
    // the accesses need a resolver, so the raw region is computed first.
    let raw_region = reachable(func, index, h, &[exit]);
    if !raw_region.contains(&update) {
        return None;
    }
    let raw_live: HashSet<(usize, usize)> = {
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for &b in &raw_region {
            for (t, _) in out_edges(func, b, index) {
                if raw_region.contains(&t) {
                    edges.push((b, t));
                }
            }
        }
        // The entry edge into the header is live too: it is how every
        // loop-invariant value enters the loop, and the resolver follows it to
        // reach the definition outside.
        edges.push((preheader, h));
        edges.into_iter().collect()
    };
    let iv_vals = iv_values(func, index, h, iv_slot, &raw_live);

    let raw_resolver = Resolver {
        func,
        index,
        region: &raw_region,
        live: &raw_live,
        back_edges: backs,
    };
    let raw_affine = Affine {
        func,
        index,
        iv_vals: &iv_vals,
        live: &raw_live,
        region: &raw_region,
        back_edges: backs,
    };

    // The lower bound: the constant the preheader feeds the IV with. Any
    // constant is accepted here — the iteration space is handed to the runtime
    // helper whole, so a non-zero lower bound costs nothing. SPP's own generic
    // emitter refuses one (freeze contract §3.1), so the catalog offers no
    // parallel kind for such a loop and it stays scalar; the verdict is still
    // computed, which is what makes a carried loop report `Sequential`.
    let lo = def_op(func, preheader, pre_args[iv_slot])
        .and_then(|(b, oi)| const_int(&func.blocks[b].ops.as_slice()[oi]))?;

    // The upper bound: the comparison in the header.
    let (bound_op_idx, cmp) = strip_truthiness(func, h, *cond)?;
    let (cleft, cright, bound_op) = match cmp {
        Op::I32Lt { left, right } => (*left, *right, CmpOp::Lt),
        Op::I32Le { left, right } => (*left, *right, CmpOp::Le),
        _ => return None,
    };
    let empty_live: HashSet<(usize, usize)> = HashSet::new();
    let empty_region: HashSet<usize> = HashSet::new();
    let probe = Affine {
        func,
        index,
        iv_vals: &iv_vals,
        live: &empty_live,
        region: &empty_region,
        back_edges: backs,
    };
    let mut s1 = HashSet::new();
    let mut s2 = HashSet::new();
    let left_is_iv = matches!(probe.of(h, cleft, &mut s1), Some((1, 0)));
    let right_is_iv = matches!(probe.of(h, cright, &mut s2), Some((1, 0)));
    let (bound_operand, bound_v) = match (left_is_iv, right_is_iv) {
        (true, false) => (1usize, cright),
        (false, true) => (0usize, cleft),
        _ => return None,
    };

    // A runtime bound needs the IV on the left of the comparison: `n < i` is a
    // loop that counts down from zero, and the guard below is written for
    // `i < n` / `i <= n` only. It also needs the unit stride from zero the
    // vectorizer is written against, so a stepped or offset runtime bound
    // stays scalar rather than being described as something it is not.
    let rt_shaped = bound_operand == 1 && lo == 0 && step == 1;
    let mut rt_bound: Option<RuntimeBound> = None;

    // The bound must be a constant, or an `ArrayLength` of an array whose
    // length is a compile-time constant — or, for the runtime-bounded
    // expansion, a value the call site can read at run time. The three cases
    // are told apart here, before anything downstream depends on which one it
    // is: a constant keeps the compile-time in-bounds proof, and a runtime
    // bound replaces it with a guard.
    let n_params = header.params.len();
    let adj: i64 = match bound_op {
        CmpOp::Lt => 0,
        CmpOp::Le => 1,
        _ => return None,
    };
    // A header parameter slot the value `v` names, when it names one. The IV
    // is never a base or a bound's array.
    let param_slot = |v: VReg| -> Option<usize> {
        let k = v.0 as usize;
        (k < n_params && k != iv_slot).then_some(k)
    };
    let bound_loc = def_op(func, h, bound_v);
    let hi = match bound_loc {
        Some((b, oi)) => {
            let op = &func.blocks[b].ops.as_slice()[oi];
            match op {
                Op::ConstInt { value, .. } => *value as i64,
                // `i < a.length`: prefer a compile-time-constant length. When
                // the array's element count is itself a constant the loop keeps
                // the constant-bound path — the static in-bounds proof, no guard
                // — which is the shape the subset always accepted, even when the
                // array is a carried header parameter. Only a length that is
                // *not* a compile-time constant falls to the runtime-bounded
                // expansion, whose guard reads the real count at run time.
                Op::ArrayLength { array } => {
                    let mut seen = HashSet::new();
                    let const_len = raw_resolver
                        .of(h, *array, &mut seen)
                        .and_then(|arr_loc| const_array_len(func, arr_loc));
                    match const_len {
                        Some(n) => n,
                        None => match param_slot(*array) {
                            Some(slot) if rt_shaped => {
                                rt_bound = Some(RuntimeBound {
                                    src: BoundSrc::ArrayLen { slot },
                                    adj,
                                });
                                RT_BOUND_SYMBOLIC
                            }
                            _ => return None,
                        },
                    }
                }
                _ => return None,
            }
        }
        None => {
            // The bound is a header parameter: trace it to the value the
            // preheader feeds it with.
            let k = bound_v.0 as usize;
            if k >= n_params {
        return None;
            }
            let ev = pre_args[k];
            match def_op(func, preheader, ev) {
                Some((b, oi)) => {
                    let op = &func.blocks[b].ops.as_slice()[oi];
                    match op {
                        Op::ConstInt { value, .. } => *value as i64,
                        // `let n = a.length; for (i = 0; i < n; …)`: the
                        // preheader has already computed the length, so the
                        // value it hands the header is the bound.
                        Op::ArrayLength { .. } if rt_shaped => {
                            rt_bound = Some(RuntimeBound {
                                src: BoundSrc::Value { slot: k },
                                adj,
                            });
                            RT_BOUND_SYMBOLIC
                        }
                        _ => return None,
                    }
                }
                // No defining op in the preheader: the bound is a value the
                // preheader merely carries — a function parameter, a field
                // load, anything that is not a compile-time constant. It is
                // loop-invariant (the back edge passes it unchanged) and it is
                // readable at the call site, so the loop is a runtime-bounded
                // one rather than an unmappable one.
                None if rt_shaped => {
                    rt_bound = Some(RuntimeBound {
                        src: BoundSrc::Value { slot: k },
                        adj,
                    });
                    RT_BOUND_SYMBOLIC
                }
                None => return None,
            }
        }
    };
    // When the bound is an op in the header and the comparison is its only
    // reader, the body function replaces that op outright — the load takes the
    // same slot, so no VReg moves. Anything else (a header parameter, or an op
    // something else also reads) takes the insertion path.
    let bound_def_idx = match bound_loc {
        Some((b, oi)) if b == h && oi < bound_op_idx => {
            // The comparison itself is the reader we already know about; any
            // *other* reader rules the replacement out.
            let others = func.blocks[h]
                .ops
                .as_slice()
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != oi && i != bound_op_idx)
                .filter(|(_, op)| op_reads(op, bound_v))
                .count();
            if others == 0 {
                Some(oi)
            } else {
                None
            }
        }
        _ => None,
    };

    // m0's `Loop::validate` wants `lower < upper`; `Le`'s exclusive upper is
    // `bound + 1`. The comparison itself keeps naming `bound`, which is what
    // the body function has to feed it.
    let bound_value = hi;
    let hi_exclusive = match bound_op {
        CmpOp::Lt => hi,
        CmpOp::Le => hi.checked_add(1)?,
        _ => return None,
    };
    if hi_exclusive <= lo {
        return None;
    }

    // Collect the accesses over the raw region. An access whose base does not
    // resolve to a loop-invariant array, or whose index is not affine in the
    // IV, is skipped here: it may live on an edge the liveness proof is about
    // to kill — the array-growth arm is exactly that shape. The second pass,
    // over the live region, refuses instead of skipping.
    let mut raw_accesses: Vec<AccessFact> = Vec::new();
    let mut raw_order: Vec<usize> = raw_region.iter().copied().collect();
    raw_order.sort_unstable();
    for b in &raw_order {
        for op in func.blocks[*b].ops.as_slice() {
            let (object, index_v, elem_off, is_write) = match op {
                Op::LoadElem { object, index, offset, .. } => (*object, *index, *offset, false),
                Op::StoreElem { object, index, offset, .. } => (*object, *index, *offset, true),
                _ => continue,
            };
            // The lowering folds a constant part of the subscript into the
            // access's static byte offset (`a[i+1]` is `index = i`,
            // `offset = 16`), so the element index is `index + (offset-8)/8`.
            let elem_off = match elem_off.checked_sub(8) {
                Some(d) if d >= 0 && d % 8 == 0 => d / 8,
                _ => {
                    continue;
                }
            };
            let mut seen = HashSet::new();
            let aff = raw_affine.of(*b, index_v, &mut seen).map(|(c, o)| (c, o + elem_off as i64));
            let Some((coeff, offset)) = aff else {
                continue;
            };
            // Only an access whose base resolves to a loop-invariant array
            // takes part in the in-bounds proof. An access on a base defined
            // *inside* the loop — the array-growth arm's fresh array is
            // exactly that — lives on an edge this proof is about to kill, so
            // it must not be able to defeat it. The second pass, over the live
            // region, refuses such an access outright.
            //
            // A base that is only a loop-invariant *value* — a parameter, a
            // global, a field — has no defining op to resolve to, so it is
            // placed by header slot instead. That is what a runtime-bounded
            // plan reads at the call site; a constant-bound one never gets
            // that far, because its in-bounds proof needs a length.
            let Some(base_fact) = place_base(
                func,
                index,
                &raw_live,
                backs,
                &raw_resolver,
                h,
                n_params,
                iv_slot,
                *b,
                object,
            ) else {
                continue;
            };
            raw_accesses.push(AccessFact {
                is_write,
                coeff,
                offset,
                base: base_fact.name(),
                base_len: match base_fact {
                    BaseFact::Alloc { len, .. } => len,
                    BaseFact::Slot { .. } => None,
                },
                base_fact: Some(base_fact),
            });
        }
    }
    if raw_accesses.is_empty() {
        return None;
    }

    // ---- the liveness proof ---------------------------------------------
    // Every access's index must lie inside `[0, len)` for the array it names.
    // When it does, the out-of-bounds arm and the array-growth arm never run,
    // and the edges into them are dead.
    // Only a *write* has to be provably in bounds: that is what makes the
    // array-growth arm dead, and a growth rebinds the base the chunk cannot
    // reproduce. A read that runs off the end takes the `undefined` arm in
    // both versions, so it is left alone.
    //
    // A runtime-bounded loop has no compile-time proof to make — its bound is
    // not a number — so the guard below stands in for it. The guard is built
    // from the raw accesses (a superset of the live ones, so its clauses are
    // at least as strong as any live access needs) and every live access is
    // re-checked against it once the region is known.
    let guarded = rt_bound.is_some();
    let guard_ctx: Option<GuardCtx> = if guarded {
        let mut slack_of: HashMap<usize, i64> = HashMap::new();
        for a in &raw_accesses {
            let Some(slot) = a.base_fact.as_ref().and_then(|f| f.slot()) else {
                continue;
            };
            if a.coeff != 1 || a.offset < 0 {
                continue;
            }
            let e = slack_of.entry(slot).or_insert(i64::MIN);
            *e = (*e).max(adj + a.offset);
        }
        Some(GuardCtx { slack_of, adj })
    } else {
        None
    };
    let in_bounds = if guarded {
        true
    } else {
        raw_accesses.iter().filter(|a| a.is_write).all(|a| {
            let Some(len) = a.base_len else {
                return false;
            };
            let (ilo, ihi) = index_range(a.coeff, a.offset, lo, hi_exclusive, step);
            ilo >= 0 && ihi < len
        })
    };

    let mut live: HashSet<(usize, usize)> = HashSet::new();
    if in_bounds {
        for &b in &raw_region {
            for (t, _) in out_edges(func, b, index) {
                if !raw_region.contains(&t) {
                    continue;
                }
                if edge_dead(
                    func,
                    index,
                    b,
                    t,
                    &raw_affine,
                    &raw_resolver,
                    lo,
                    hi_exclusive,
                    step,
                    guard_ctx.as_ref(),
                    h,
                    n_params,
                ) {
                    continue;
                }
                live.insert((b, t));
            }
        }
        // The entry edge into the header stays live: it is how every
        // loop-invariant value enters the loop.
        live.insert((preheader, h));
    } else {
        live = raw_live.clone();
    }

    let region: HashSet<usize> = if in_bounds {
        let mut seen: HashSet<usize> = HashSet::new();
        let mut work = vec![h];
        seen.insert(h);
        while let Some(b) = work.pop() {
            for (t, _) in out_edges(func, b, index) {
                if live.contains(&(b, t)) && seen.insert(t) {
                    work.push(t);
                }
            }
        }
        seen
    } else {
        raw_region.clone()
    };
    if !region.contains(&update) {
        return None;
    }
    // Nor may the loop *contain* another one. A nest's inner induction variable
    // is a value the outer loop carries, so an index like `b[i*2 + j]` is
    // affine in two variables; describing it as affine in either one alone
    // analyses a different loop than the one that runs, and the verdict would
    // be about that other loop. The follow-on is to express the nest as one
    // depth-2 artifact loop, which the IR already supports — until then the
    // whole nest falls back to scalar.
    if region.iter().any(|&b| b != h && headers.contains(&b)) {
        return None;
    }

    // A live block must not carry an effect the chunk cannot confine.
    for &b in &region {
        for op in func.blocks[b].ops.as_slice() {
            if op_forbidden_in_parallel_body(op) {
        return None;
            }
        }
    }
    // No live edge may leave the loop except the header's exit branch: that
    // would be a `break`, whose remaining-iteration semantics a chunk cannot
    // reproduce.
    for &b in &region {
        for (t, _) in out_edges(func, b, index) {
            if t == exit {
                if b != h {
        return None;
                }
                continue;
            }
            if !region.contains(&t) && !live.contains(&(b, t)) {
                // A dead edge: fine.
                continue;
            }
            if !region.contains(&t) {
        return None;
            }
        }
    }

    // ---- the accesses, over the live region ------------------------------
    let live_resolver = Resolver {
        func,
        index,
        region: &region,
        live: &live,
        back_edges: backs,
    };
    let live_affine = Affine {
        func,
        index,
        iv_vals: &iv_vals,
        live: &live,
        region: &region,
        back_edges: backs,
    };
    let mut accesses: Vec<AccessFact> = Vec::new();
    let mut order: Vec<usize> = region.iter().copied().collect();
    order.sort_unstable();
    for b in &order {
        for op in func.blocks[*b].ops.as_slice() {
            let (object, index_v, elem_off, is_write) = match op {
                Op::LoadElem { object, index, offset, .. } => (*object, *index, *offset, false),
                Op::StoreElem { object, index, offset, .. } => (*object, *index, *offset, true),
                _ => continue,
            };
            let elem_off = match elem_off.checked_sub(8) {
                Some(d) if d >= 0 && d % 8 == 0 => d / 8,
                _ => return None,
            };
            // Over the live region nothing may be skipped: an unaffine index
            // or an unresolvable base is outside the accepted subset. A base
            // that is only a loop-invariant value is placed by header slot,
            // exactly as the first pass places it.
            let mut seen = HashSet::new();
            let (coeff, offset) = live_affine
                .of(*b, index_v, &mut seen)
                .map(|(c, o)| (c, o + elem_off as i64))?;
            let Some(base_fact) = place_base(
                func,
                index,
                &live,
                backs,
                &live_resolver,
                h,
                n_params,
                iv_slot,
                *b,
                object,
            ) else {
                return None;
            };
            accesses.push(AccessFact {
                is_write,
                coeff,
                offset,
                base: base_fact.name(),
                base_len: match base_fact {
                    BaseFact::Alloc { len, .. } => len,
                    BaseFact::Slot { .. } => None,
                },
                base_fact: Some(base_fact),
            });
        }
    }
    if accesses.is_empty() {
        return None;
    }
    // The first pass — over every edge, before the liveness proof kills any —
    // is what decides which edges die, so it has to have described every
    // access the second one finds. It may describe more (an access on a block
    // the proof is about to kill), which is harmless: `in_bounds` is a
    // conjunction, so an extra access can only make it stricter. What is not
    // harmless is an access the first pass described *differently* — that
    // means it resolved to a different loop than the one that runs — so every
    // live access must appear in the first pass's list verbatim.
    for a in &accesses {
        let found = raw_accesses.iter().any(|r| {
            r.is_write == a.is_write && r.coeff == a.coeff && r.offset == a.offset && r.base == a.base
        });
        if !found {
            return None;
        }
    }

    // Every live access must be provably in bounds: an out-of-bounds read
    // yields `undefined` in both versions, but a growth rebinds the base and
    // the rebind is lost across the chunk boundary.
    if !in_bounds {
        return None;
    }
    // A write whose index does not depend on the IV names the *same* location
    // on every iteration. UDDP decides access *pairs*, and an access is never
    // paired with itself, so nothing in the artifact IR would notice — and the
    // chunks would race for that one slot. Such a loop is outside the subset.
    if accesses.iter().any(|a| a.is_write && a.coeff == 0) {
        return None;
    }

    // ---- the guard a runtime bound needs ---------------------------------
    // Two things have to hold for the parallel body to be the same
    // computation as the scalar loop, and both are tested at the call site:
    //
    // * every access stays inside its base — `bound + adj + off <= len`. The
    //   low end is a compile-time fact (`lo == 0` and `off >= 0`), so only the
    //   high end needs a test. One clause per base, at the strongest slack any
    //   access on it uses, covers them all.
    // * two bases the artifact IR names differently really are different
    //   objects. A fresh `AllocArray` cannot be the same object as any value
    //   that existed before the call, so only two *value* bases need this.
    let mut guards: Vec<GuardClause> = Vec::new();
    if let (Some(rt), Some(g)) = (rt_bound.as_ref(), guard_ctx.as_ref()) {
        // Every live access must be one the guard actually covers: a stride
        // other than one, or a negative offset, has no clause and the loop
        // stays scalar.
        for a in &accesses {
            let Some(slot) = a.base_fact.as_ref().and_then(|f| f.slot()) else {
                return None;
            };
            if !g.settles(slot, a.coeff, a.offset) {
                return None;
            }
        }
        // One `InBounds` clause per base, at the strongest slack.
        let mut by_slot: HashMap<usize, (i64, Option<i64>)> = HashMap::new();
        for a in &accesses {
            let Some(fact) = a.base_fact.as_ref() else {
                return None;
            };
            let Some(slot) = fact.slot() else {
                return None;
            };
            let len = match fact {
                BaseFact::Alloc { len, .. } => *len,
                BaseFact::Slot { .. } => None,
            };
            let e = by_slot.entry(slot).or_insert((i64::MIN, len));
            e.0 = e.0.max(adj + a.offset);
        }
        let mut slots: Vec<usize> = by_slot.keys().copied().collect();
        slots.sort_unstable();
        for slot in slots {
            let (slack, len) = by_slot[&slot];
            guards.push(GuardClause::InBounds {
                base_slot: slot,
                slack,
                const_len: len,
            });
        }
        // `Disjoint` for every pair of value bases.
        let mut value_slots: Vec<usize> = accesses
            .iter()
            .filter_map(|a| match a.base_fact.as_ref() {
                Some(f) if f.is_value() => f.slot(),
                _ => None,
            })
            .collect::<HashSet<usize>>()
            .into_iter()
            .collect();
        value_slots.sort_unstable();
        for i in 0..value_slots.len() {
            for j in i + 1..value_slots.len() {
                guards.push(GuardClause::Disjoint {
                    slot_a: value_slots[i],
                    slot_b: value_slots[j],
                });
            }
        }
        let _ = rt;
    }

    Some(LoopShape {
        header: h,
        preheader,
        update,
        exit,
        iv_slot,
        lo,
        hi: hi_exclusive,
        bound_value,
        step,
        bound_op,
        region,
        live_edges: live,
        bound_op_idx,
        bound_def_idx,
        bound_operand,
        accesses,
        rt: rt_bound,
        guards,
    })
}

// ---------------------------------------------------------------------------
// Depth-2 nest recognition
// ---------------------------------------------------------------------------
//
// A simple two-level `for` nest — `for (i) for (j) { a[i*N+j] = …; }` — where
// both levels are affine and every access is a 2-D element map over a
// loop-invariant base. The artifact IR already carries depth-2 (an `Access`
// with one index coefficient per IV, `Loop.depth == 2`), and UDDP + SPP's
// Layer 1 both consume it, so the recognizer's only new job is to build that
// loop and run the *same* verdict pipeline.
//
// A certified-Doall nest gets a real threaded emission plan: the *outer* IV is
// chunked across the threads and each outer-iteration invocation of the
// out-of-line body runs the full inner loop scalar. That is sound because the
// verdict is over the whole 2-D iteration space — no `(i1, j1)` depends on any
// `(i2, j2)`, so splitting on `i` alone changes nothing but the order — and it
// needs no new machinery in the body synthesizer: the body is the *outer*
// loop's blocks with the outer comparison rewritten to the chunk's bound, so
// the inner loop runs to its own constant bounds once per outer iteration.
// Everything outside the subset — a carried nest, an imperfect nest, a
// mixed-dimension access, a bilinear index, a third level — still maps to
// nothing and is emitted exactly as scalar.

/// A recognised two-level nest, in the terms the artifact IR needs.
struct LoopShape2 {
    o_header: usize,
    o_preheader: usize,
    o_update: usize,
    o_exit: usize,
    o_iv_slot: usize,
    o_lo: i64,
    /// The outer comparison's bound — the artifact IR's outer IV `upper`.
    o_bound_value: i64,
    /// The outer exclusive upper (for the index range).
    o_hi: i64,
    o_step: i64,
    o_bound_op: CmpOp,
    /// The outer header's comparison, in the terms the emission plan needs.
    o_bound_op_idx: usize,
    o_bound_def_idx: Option<usize>,
    o_bound_operand: usize,
    /// The outer loop's raw region: the whole nest, outer-only blocks included.
    /// This is what a depth-2 plan's `loop_blocks` names, because the
    /// out-of-line body is the outer loop and one outer iteration is the inner
    /// loop.
    o_region: HashSet<usize>,
    i_header: usize,
    i_preheader: usize,
    i_exit: usize,
    i_iv_slot: usize,
    i_lo: i64,
    /// The inner comparison's bound — the artifact IR's inner IV `upper`.
    i_bound_value: i64,
    /// The inner exclusive upper (for the index range).
    i_hi: i64,
    i_step: i64,
    i_bound_op: CmpOp,
    /// The inner header's comparison, in the terms a descriptor needs.
    i_bound_op_idx: usize,
    i_bound_def_idx: Option<usize>,
    i_bound_operand: usize,
    /// The inner loop's own live region — a subset of `o_region`.
    i_region: HashSet<usize>,
    accesses: Vec<AccessFact2>,
}

/// One 2-D memory access: `index = ci*i + cj*j + offset`.
#[derive(Debug, Clone)]
struct AccessFact2 {
    is_write: bool,
    ci: i64,
    cj: i64,
    offset: i64,
    base: String,
    base_len: Option<i64>,
}

/// The affine form `ci*i + cj*j + offset` of a value, or `None` when it is not
/// affine in the two IVs.
///
/// A generalisation of [`Affine`] to two induction variables. `i_vals` and
/// `j_vals` are the two IVs' must-analysis fixpoints (see [`iv_values`]); the
/// arithmetic ops combine the two coefficient pairs componentwise, and a
/// product that depends on both IVs is refused (a bilinear index is not an
/// element map). A block parameter that is neither IV and enters the loop from
/// outside must be a compile-time constant — the outer IV is caught by
/// `i_vals` first, so this path is constants only.
struct Affine2<'a> {
    func: &'a Function,
    index: &'a HashMap<BId, usize>,
    i_vals: &'a HashSet<Val>,
    j_vals: &'a HashSet<Val>,
    live: &'a HashSet<(usize, usize)>,
    region: &'a HashSet<usize>,
    back_edges: &'a HashSet<(usize, usize)>,
}

impl<'a> Affine2<'a> {
    fn of(&self, bidx: usize, v: VReg, seen: &mut HashSet<Val>) -> Option<(i64, i64, i64)> {
        self.of_depth(bidx, v, seen, 0)
    }

    fn of_depth(
        &self,
        bidx: usize,
        v: VReg,
        seen: &mut HashSet<Val>,
        depth: u32,
    ) -> Option<(i64, i64, i64)> {
        if depth > 64 || !seen.insert((bidx, v)) {
            return None;
        }
        let out = self.of_inner(bidx, v, seen, depth);
        seen.remove(&(bidx, v));
        out
    }

    fn of_inner(
        &self,
        bidx: usize,
        v: VReg,
        seen: &mut HashSet<Val>,
        depth: u32,
    ) -> Option<(i64, i64, i64)> {
        if self.i_vals.contains(&(bidx, v)) {
            return Some((1, 0, 0));
        }
        if self.j_vals.contains(&(bidx, v)) {
            return Some((0, 1, 0));
        }
        if let Some((b, oi)) = def_op(self.func, bidx, v) {
            return self.of_op(b, &self.func.blocks[b].ops.as_slice()[oi], seen, depth);
        }
        let mut acc: Option<(i64, i64, i64)> = None;
        for (p, args) in in_edges(self.func, bidx, self.index) {
            if !self.live.contains(&(p, bidx)) {
                continue;
            }
            if self.back_edges.contains(&(p, bidx)) {
                continue;
            }
            let k = v.0 as usize;
            if k >= args.len() {
                return None;
            }
            let a = args[k];
            let got = if self.region.contains(&p) {
                self.of_depth(p, a, seen, depth + 1)?
            } else {
                (0, 0, const_within(self.func, p, a)?)
            };
            acc = Some(match acc {
                None => got,
                Some(x) => {
                    if x != got {
                        return None;
                    }
                    x
                }
            });
        }
        acc
    }

    fn of_op(
        &self,
        bidx: usize,
        op: &Op,
        seen: &mut HashSet<Val>,
        depth: u32,
    ) -> Option<(i64, i64, i64)> {
        match op {
            Op::ConstInt { value, .. } => Some((0, 0, *value as i64)),
            Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
                let a = self.of_depth(bidx, *left, seen, depth + 1)?;
                let b = self.of_depth(bidx, *right, seen, depth + 1)?;
                Some((a.0 + b.0, a.1 + b.1, a.2 + b.2))
            }
            Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
                let a = self.of_depth(bidx, *left, seen, depth + 1)?;
                let b = self.of_depth(bidx, *right, seen, depth + 1)?;
                Some((a.0 - b.0, a.1 - b.1, a.2 - b.2))
            }
            Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } => {
                let a = self.of_depth(bidx, *left, seen, depth + 1)?;
                let b = self.of_depth(bidx, *right, seen, depth + 1)?;
                // At most one side may depend on any IV.
                if (a.0 != 0 || a.1 != 0) && (b.0 != 0 || b.1 != 0) {
                    return None;
                }
                if a.0 == 0 && a.1 == 0 {
                    Some((a.2 * b.0, a.2 * b.1, a.2 * b.2))
                } else {
                    Some((b.2 * a.0, b.2 * a.1, b.2 * a.2))
                }
            }
            _ => None,
        }
    }
}

/// The range `ci*i + cj*j + offset` takes over the two IV boxes. The function
/// is separable in `i` and `j`, so its extremes are the independent per-IV
/// extremes summed.
#[allow(clippy::too_many_arguments)]
fn index_range2(
    ci: i64,
    cj: i64,
    offset: i64,
    lo_i: i64,
    hi_i: i64,
    step_i: i64,
    lo_j: i64,
    hi_j: i64,
    step_j: i64,
) -> (i64, i64) {
    let last_i = if hi_i > lo_i {
        lo_i + ((hi_i - lo_i - 1) / step_i) * step_i
    } else {
        lo_i
    };
    let last_j = if hi_j > lo_j {
        lo_j + ((hi_j - lo_j - 1) / step_j) * step_j
    } else {
        lo_j
    };
    let (i_lo, i_hi) = if ci >= 0 {
        (ci * lo_i, ci * last_i)
    } else {
        (ci * last_i, ci * lo_i)
    };
    let (j_lo, j_hi) = if cj >= 0 {
        (cj * lo_j, cj * last_j)
    } else {
        (cj * last_j, cj * lo_j)
    };
    (i_lo + j_lo + offset, i_hi + j_hi + offset)
}

/// Is the edge `b → t` dead, given the in-bounds proof? The depth-2 form of
/// [`edge_dead`]: the branch condition is a bounds test between a 2-D affine
/// index and an `ArrayLength`, settled by the index's range over both IV
/// boxes.
#[allow(clippy::too_many_arguments)]
fn edge_dead2(
    func: &Function,
    index: &HashMap<BId, usize>,
    b: usize,
    t: usize,
    affine: &Affine2,
    resolver: &Resolver,
    lo_i: i64,
    hi_i: i64,
    step_i: i64,
    lo_j: i64,
    hi_j: i64,
    step_j: i64,
) -> bool {
    let Some(Op::Branch {
        cond,
        then,
        else_,
        ..
    }) = func.blocks[b].ops.as_slice().last()
    else {
        return false;
    };
    let is_then = index.get(then) == Some(&t);
    let is_else = index.get(else_) == Some(&t);
    if !is_then && !is_else {
        return false;
    }
    let Some((_, cmp)) = strip_truthiness(func, b, *cond) else {
        return false;
    };
    let (l, r, op) = match cmp {
        Op::I32Lt { left, right } => (*left, *right, 0u8),
        Op::I32Le { left, right } => (*left, *right, 1),
        Op::I32Gt { left, right } => (*left, *right, 2),
        Op::I32Ge { left, right } => (*left, *right, 3),
        _ => return false,
    };
    let mut s1 = HashSet::new();
    let mut s2 = HashSet::new();
    let la = affine.of(b, l, &mut s1);
    let ra = affine.of(b, r, &mut s2);
    let (ci, cj, off, len) = match (la, ra) {
        (Some((ci, cj, off)), None) => match array_len_of_operand(func, b, r, resolver) {
            Some(len) => (ci, cj, off, len),
            None => return false,
        },
        (None, Some((ci, cj, off))) => match array_len_of_operand(func, b, l, resolver) {
            Some(len) => (ci, cj, off, len),
            None => return false,
        },
        _ => return false,
    };
    let (ilo, ihi) = index_range2(ci, cj, off, lo_i, hi_i, step_i, lo_j, hi_j, step_j);
    let (always_true, always_false) = match op {
        0 => (ihi < len, ilo >= len),
        1 => (ihi <= len, ilo > len),
        2 => (ilo > len, ihi <= len),
        _ => (ilo >= len, ihi < len),
    };
    if is_then {
        always_false
    } else {
        always_true
    }
}

/// A single loop's skeleton: its IV, bounds, and the three structural blocks.
/// The depth-1 body of [`recognise_one`] with the nest-refusal, the access
/// collection and the liveness proof lifted out — a depth-2 recognizer needs
/// the skeleton of *both* levels before it can analyse the nest as a whole.
struct Skeleton {
    /// The header block itself.
    header: usize,
    preheader: usize,
    update: usize,
    exit: usize,
    iv_slot: usize,
    step: i64,
    lo: i64,
    /// The comparison bound the loop's own test names (`hi` for `<`, the
    /// inclusive bound for `<=`) — the artifact IR's IV `upper`.
    bound_value: i64,
    /// The exclusive upper: `bound_value` for `<`, `bound_value + 1` for `<=`.
    hi: i64,
    bound_op: CmpOp,
    /// Op index in the header of the comparison against the upper bound, and
    /// which of its operands is the bound. See [`ParallelPlan::bound_op_idx`]
    /// and [`ParallelPlan::bound_operand`].
    bound_op_idx: usize,
    bound_def_idx: Option<usize>,
    bound_operand: usize,
    /// The raw region (reachable from the header, not through the exit).
    region: HashSet<usize>,
    /// The raw live edges: every intra-region edge plus the entry edge.
    live: HashSet<(usize, usize)>,
    /// Every value that denotes this loop's IV.
    iv_vals: HashSet<Val>,
}

/// Recognise the loop whose header is block `h`, returning its skeleton.
/// `None` when `h` is not a simple counted `for` loop in the accepted shape.
fn loop_skeleton(
    func: &Function,
    index: &HashMap<BId, usize>,
    backs: &HashSet<(usize, usize)>,
    h: usize,
) -> Option<Skeleton> {
    let header = &func.blocks[h];
    if header.params.is_empty() {
        return None;
    }
    let Some(Op::Branch {
        cond,
        then,
        else_,
        else_args,
        ..
    }) = header.ops.as_slice().last()
    else {
        return None;
    };
    let exit = *index.get(else_)?;
    let _ = index.get(then)?;

    // Exactly two predecessors: the preheader (outside) and the update (the
    // back edge).
    let mut preds: Vec<(usize, Vec<VReg>)> = Vec::new();
    for p in 0..func.blocks.len() {
        for (t, args) in out_edges(func, p, index) {
            if t == h {
                preds.push((p, args));
            }
        }
    }
    if preds.len() != 2 {
        return None;
    }
    let reachable_from_header = reachable(func, index, h, &[exit]);
    let mut preheader = None;
    let mut update = None;
    for (p, _) in &preds {
        if reachable_from_header.contains(p) {
            if update.is_some() {
                return None;
            }
            update = Some(*p);
        } else if preheader.is_some() {
            return None;
        } else {
            preheader = Some(*p);
        }
    }
    let preheader = preheader?;
    let update = update?;
    if preheader == update {
        return None;
    }
    let pre_args = preds.iter().find(|(p, _)| *p == preheader)?.1.clone();
    let back_args = preds.iter().find(|(p, _)| *p == update)?.1.clone();
    if pre_args.len() != header.params.len() || back_args.len() != header.params.len() {
        return None;
    }
    // The exit must take the header's own parameters, in order.
    if else_args.len() != header.params.len() {
        return None;
    }
    for (k, a) in else_args.iter().enumerate() {
        if a.0 != k as u32 {
            return None;
        }
    }

    // The IV: the header parameter the back edge redefines as `iv + step`
    // with a constant positive step.
    let mut iv_slot = None;
    let mut step = 0i64;
    {
        let np = func.blocks[update].params.len() as u32;
        let ops = func.blocks[update].ops.as_slice();
        for k in 0..header.params.len() {
            let bv = back_args[k];
            if bv.0 < np {
                continue;
            }
            let oi = (bv.0 - np) as usize;
            if oi >= ops.len() {
                continue;
            }
            let s = match &ops[oi] {
                Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
                    if *left == VReg(k as u32) {
                        def_op(func, update, *right).and_then(|(_, i)| const_int(&ops[i]))
                    } else if *right == VReg(k as u32) {
                        def_op(func, update, *left).and_then(|(_, i)| const_int(&ops[i]))
                    } else {
                        None
                    }
                }
                Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
                    if *left == VReg(k as u32) {
                        def_op(func, update, *right)
                            .and_then(|(_, i)| const_int(&ops[i]))
                            .map(|s| -s)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(s) = s {
                if s <= 0 {
                    return None;
                }
                if iv_slot.is_some() {
                    return None;
                }
                iv_slot = Some(k);
                step = s;
            }
        }
    }
    let iv_slot = iv_slot?;
    // Every other carried value crosses the back edge unchanged.
    for k in 0..header.params.len() {
        if k == iv_slot {
            continue;
        }
        if back_args[k] != VReg(k as u32) {
            return None;
        }
    }

    let raw_region = reachable(func, index, h, &[exit]);
    if !raw_region.contains(&update) {
        return None;
    }
    let raw_live: HashSet<(usize, usize)> = {
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for &b in &raw_region {
            for (t, _) in out_edges(func, b, index) {
                if raw_region.contains(&t) {
                    edges.push((b, t));
                }
            }
        }
        edges.push((preheader, h));
        edges.into_iter().collect()
    };
    let iv_vals = iv_values(func, index, h, iv_slot, &raw_live);

    let lo = def_op(func, preheader, pre_args[iv_slot])
        .and_then(|(b, oi)| const_int(&func.blocks[b].ops.as_slice()[oi]))?;

    // The upper bound: the header's comparison. One operand is the IV, the
    // other a constant or an `ArrayLength` of a constant-length array.
    let (bound_op_idx, cmp) = strip_truthiness(func, h, *cond)?;
    let (cleft, cright, bound_op) = match cmp {
        Op::I32Lt { left, right } => (*left, *right, CmpOp::Lt),
        Op::I32Le { left, right } => (*left, *right, CmpOp::Le),
        _ => return None,
    };
    let empty_live: HashSet<(usize, usize)> = HashSet::new();
    let empty_region: HashSet<usize> = HashSet::new();
    let probe = Affine {
        func,
        index,
        iv_vals: &iv_vals,
        live: &empty_live,
        region: &empty_region,
        back_edges: backs,
    };
    let mut s1 = HashSet::new();
    let mut s2 = HashSet::new();
    let left_is_iv = matches!(probe.of(h, cleft, &mut s1), Some((1, 0)));
    let right_is_iv = matches!(probe.of(h, cright, &mut s2), Some((1, 0)));
    let (bound_operand, bound_v) = match (left_is_iv, right_is_iv) {
        (true, false) => (1usize, cright),
        (false, true) => (0usize, cleft),
        _ => return None,
    };
    let bound_loc = def_op(func, h, bound_v);
    let bound_value = match bound_loc {
        Some((b, oi)) => {
            let op = &func.blocks[b].ops.as_slice()[oi];
            match op {
                Op::ConstInt { value, .. } => *value as i64,
                Op::ArrayLength { array } => {
                    let mut seen = HashSet::new();
                    let arr_loc = Resolver {
                        func,
                        index,
                        region: &raw_region,
                        live: &raw_live,
                        back_edges: backs,
                    }
                    .of(h, *array, &mut seen)?;
                    const_array_len(func, arr_loc)?
                }
                _ => return None,
            }
        }
        None => {
            let k = bound_v.0 as usize;
            if k >= header.params.len() {
                return None;
            }
            let ev = pre_args[k];
            match def_op(func, preheader, ev) {
                Some((b, oi)) => {
                    let op = &func.blocks[b].ops.as_slice()[oi];
                    match op {
                        Op::ConstInt { value, .. } => *value as i64,
                        Op::ArrayLength { array } => {
                            let mut seen = HashSet::new();
                            let arr_loc = Resolver {
                                func,
                                index,
                                region: &raw_region,
                                live: &raw_live,
                                back_edges: backs,
                            }
                            .of(b, *array, &mut seen)?;
                            const_array_len(func, arr_loc)?
                        }
                        _ => return None,
                    }
                }
                None => return None,
            }
        }
    };
    let hi = match bound_op {
        CmpOp::Lt => bound_value,
        CmpOp::Le => bound_value.checked_add(1)?,
        _ => return None,
    };
    if hi <= lo {
        return None;
    }
    // When the bound is an op in the header and the comparison is its only
    // reader, the body function replaces that op outright. Anything else (a
    // header parameter, or an op something else also reads) takes the
    // insertion path. See [`ParallelPlan::bound_def_idx`].
    let bound_def_idx = match bound_loc {
        Some((b, oi)) if b == h && oi < bound_op_idx => {
            let others = func.blocks[h]
                .ops
                .as_slice()
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != oi && i != bound_op_idx)
                .filter(|(_, op)| op_reads(op, bound_v))
                .count();
            if others == 0 {
                Some(oi)
            } else {
                None
            }
        }
        _ => None,
    };

    Some(Skeleton {
        header: h,
        preheader,
        update,
        exit,
        iv_slot,
        step,
        lo,
        bound_value,
        hi,
        bound_op,
        bound_op_idx,
        bound_def_idx,
        bound_operand,
        region: raw_region,
        live: raw_live,
        iv_vals,
    })
}

/// Recognise every simple two-level nest in `func`.
fn recognise_nest(
    func: &Function,
    index: &HashMap<BId, usize>,
    backs: &HashSet<(usize, usize)>,
    headers: &HashSet<usize>,
    dom: &[HashSet<usize>],
) -> Vec<LoopShape2> {
    let mut out = Vec::new();
    for &h_o in headers {
        if let Some(shape) = recognise_one_nest(func, index, backs, headers, dom, h_o) {
            out.push(shape);
        }
    }
    out
}

/// Try to recognise the two-level nest whose outer header is block `h_o`.
fn recognise_one_nest(
    func: &Function,
    index: &HashMap<BId, usize>,
    backs: &HashSet<(usize, usize)>,
    headers: &HashSet<usize>,
    dom: &[HashSet<usize>],
    h_o: usize,
) -> Option<LoopShape2> {
    let outer = loop_skeleton(func, index, backs, h_o)?;

    // The inner loop. Every loop header the outer header dominates *and that
    // sits inside the outer loop's own region* is a candidate, and the
    // *direct* inner loop is the one not nested inside another candidate —
    // the array-growth arm's copy loop, for instance, is a header the outer
    // loop dominates and it does sit inside the region, yet it sits inside
    // the real inner loop. A live third level is refused later, over the
    // liveness-proved region (the growth copy loop is dead there, so it does
    // not count).
    //
    // The region clause is what separates a nested loop from one that merely
    // *follows* the nest: a loop after the nest is still dominated by the
    // outer header — dominance is not containment — and counting it as a
    // candidate would leave two "direct" inner loops and refuse the nest
    // outright. A nest followed by an ordinary loop is a perfectly normal
    // program, and it used to map to nothing for that reason alone.
    let inner_headers: Vec<usize> = headers
        .iter()
        .copied()
        .filter(|&h| h != h_o && dom[h].contains(&h_o) && outer.region.contains(&h))
        .collect();
    let direct: Vec<usize> = inner_headers
        .iter()
        .copied()
        .filter(|&h| !inner_headers.iter().any(|&h2| h2 != h && dom[h].contains(&h2)))
        .collect();
    if direct.len() != 1 {
        return None;
    }
    let h_i = direct[0];
    let inner = loop_skeleton(func, index, backs, h_i)?;

    // A perfect nest: the outer body is the inner loop and nothing else. Every
    // access and every forbidden op in the outer region must live inside the
    // inner region — anything in the outer-only blocks is an imperfect nest.
    for &b in &outer.region {
        if inner.region.contains(&b) {
            continue;
        }
        for op in func.blocks[b].ops.as_slice() {
            if op_forbidden_in_parallel_body(op) {
                return None;
            }
            if matches!(op, Op::LoadElem { .. } | Op::StoreElem { .. }) {
                return None;
            }
        }
    }

    // The two IVs' value sets. `iv_values` is a must-analysis over a loop's own
    // back edge, and the outer IV threads through the inner loop *unchanged* —
    // a cycle the outer fixpoint does not close on its own. So the outer IV's
    // inner-loop image is seeded at the inner header's slot (the one whose
    // entry value the outer fixpoint already names as the outer IV) and
    // re-propagated over the inner edges.
    let i_vals_outer = &outer.iv_vals;
    let j_vals = &inner.iv_vals;
    let inner_entry = out_edges(func, inner.preheader, index)
        .into_iter()
        .find(|(t, _)| *t == h_i)
        .map(|(_, a)| a)?;
    let mut i_slot_i = None;
    for k in 0..func.blocks[h_i].params.len() {
        if k >= inner_entry.len() {
            break;
        }
        if i_vals_outer.contains(&(inner.preheader, inner_entry[k])) {
            i_slot_i = Some(k);
            break;
        }
    }
    let i_slot_i = i_slot_i?;
    let i_vals_inner = iv_values(func, index, h_i, i_slot_i, &inner.live);
    let mut i_vals: HashSet<Val> = i_vals_outer.clone();
    i_vals.extend(i_vals_inner);

    // ---- the accesses, over the inner region -----------------------------
    // Bases are resolved over the *outer* region: a 2-D access's base is
    // defined outside the whole nest (in the entry block), so the inner loop's
    // own live edges — which stop at the inner preheader — cannot reach it.
    // The outer region spans the nest and its entry edge, so a base traces
    // back to its `AllocArray`; a base defined *inside* the nest (the growth
    // arm's fresh array) still resolves to nothing and is skipped.
    let base_resolver = Resolver {
        func,
        index,
        region: &outer.region,
        live: &outer.live,
        back_edges: backs,
    };
    let inner_affine = Affine2 {
        func,
        index,
        i_vals: &i_vals,
        j_vals,
        live: &inner.live,
        region: &inner.region,
        back_edges: backs,
    };

    // First pass over the raw region: an access whose base does not resolve to
    // a loop-invariant array, or whose index is not affine in the two IVs, is
    // skipped — it may live on an edge the liveness proof is about to kill (the
    // array-growth arm is exactly that shape).
    let mut raw_accesses: Vec<AccessFact2> = Vec::new();
    let mut raw_order: Vec<usize> = inner.region.iter().copied().collect();
    raw_order.sort_unstable();
    for b in &raw_order {
        for op in func.blocks[*b].ops.as_slice() {
            let (object, index_v, elem_off, is_write) = match op {
                Op::LoadElem { object, index, offset, .. } => (*object, *index, *offset, false),
                Op::StoreElem { object, index, offset, .. } => (*object, *index, *offset, true),
                _ => continue,
            };
            let elem_off = match elem_off.checked_sub(8) {
                Some(d) if d >= 0 && d % 8 == 0 => d / 8,
                _ => continue,
            };
            let mut seen = HashSet::new();
            let aff = inner_affine
                .of(*b, index_v, &mut seen)
                .map(|(ci, cj, o)| (ci, cj, o + elem_off as i64));
            let Some((ci, cj, offset)) = aff else {
                continue;
            };
            let mut seen = HashSet::new();
            let Some(base_loc) = base_resolver.of(*b, object, &mut seen) else {
                continue;
            };
            raw_accesses.push(AccessFact2 {
                is_write,
                ci,
                cj,
                offset,
                base: base_name(Some(base_loc)),
                base_len: const_array_len(func, base_loc),
            });
        }
    }
    if raw_accesses.is_empty() {
        return None;
    }

    // ---- the liveness proof ----------------------------------------------
    // Only a *write* has to be provably in bounds: that is what makes the
    // array-growth arm dead, and a growth rebinds a base a chunk could not
    // reproduce. A read that runs off the end takes the `undefined` arm in both
    // versions, so it is left alone.
    let in_bounds = raw_accesses.iter().filter(|a| a.is_write).all(|a| {
        let Some(len) = a.base_len else {
            return false;
        };
        let (ilo, ihi) = index_range2(
            a.ci, a.cj, a.offset, outer.lo, outer.hi, outer.step, inner.lo, inner.hi, inner.step,
        );
        ilo >= 0 && ihi < len
    });

    let mut live: HashSet<(usize, usize)> = HashSet::new();
    if in_bounds {
        for &b in &inner.region {
            for (t, _) in out_edges(func, b, index) {
                if !inner.region.contains(&t) {
                    continue;
                }
                if edge_dead2(
                    func, index, b, t, &inner_affine, &base_resolver, outer.lo, outer.hi,
                    outer.step, inner.lo, inner.hi, inner.step,
                ) {
                    continue;
                }
                live.insert((b, t));
            }
        }
        live.insert((inner.preheader, h_i));
    } else {
        live = inner.live.clone();
    }

    let region: HashSet<usize> = if in_bounds {
        let mut seen: HashSet<usize> = HashSet::new();
        let mut work = vec![h_i];
        seen.insert(h_i);
        while let Some(b) = work.pop() {
            for (t, _) in out_edges(func, b, index) {
                if live.contains(&(b, t)) && seen.insert(t) {
                    work.push(t);
                }
            }
        }
        seen
    } else {
        inner.region.clone()
    };
    if !region.contains(&inner.update) {
        return None;
    }
    // The live region may not contain another loop header: the growth arm's
    // copy loop is a nested loop, and it is dead exactly when the in-bounds
    // proof holds. If it survives, the write was out of bounds and the nest is
    // outside the subset.
    if region.iter().any(|&b| b != h_i && headers.contains(&b)) {
        return None;
    }

    // A live block must not carry an effect the chunk cannot confine.
    for &b in &region {
        for op in func.blocks[b].ops.as_slice() {
            if op_forbidden_in_parallel_body(op) {
                return None;
            }
        }
    }
    // No live edge may leave the inner loop except the inner header's exit.
    for &b in &region {
        for (t, _) in out_edges(func, b, index) {
            if t == inner.exit {
                if b != h_i {
                    return None;
                }
                continue;
            }
            if !region.contains(&t) && !live.contains(&(b, t)) {
                continue;
            }
            if !region.contains(&t) {
                return None;
            }
        }
    }

    // ---- the accesses, over the live region ------------------------------
    let live_resolver = Resolver {
        func,
        index,
        region: &outer.region,
        live: &outer.live,
        back_edges: backs,
    };
    let live_affine = Affine2 {
        func,
        index,
        i_vals: &i_vals,
        j_vals,
        live: &live,
        region: &region,
        back_edges: backs,
    };
    let mut accesses: Vec<AccessFact2> = Vec::new();
    let mut order: Vec<usize> = region.iter().copied().collect();
    order.sort_unstable();
    for b in &order {
        for op in func.blocks[*b].ops.as_slice() {
            let (object, index_v, elem_off, is_write) = match op {
                Op::LoadElem { object, index, offset, .. } => (*object, *index, *offset, false),
                Op::StoreElem { object, index, offset, .. } => (*object, *index, *offset, true),
                _ => continue,
            };
            let elem_off = match elem_off.checked_sub(8) {
                Some(d) if d >= 0 && d % 8 == 0 => d / 8,
                _ => return None,
            };
            let mut seen = HashSet::new();
            let (ci, cj, offset) = live_affine
                .of(*b, index_v, &mut seen)
                .map(|(ci, cj, o)| (ci, cj, o + elem_off as i64))?;
            let mut seen = HashSet::new();
            let base_loc = live_resolver.of(*b, object, &mut seen)?;
            accesses.push(AccessFact2 {
                is_write,
                ci,
                cj,
                offset,
                base: base_name(Some(base_loc)),
                base_len: const_array_len(func, base_loc),
            });
        }
    }
    if accesses.is_empty() {
        return None;
    }
    // Every live access must appear in the first pass verbatim: a difference
    // means it resolved to a different loop than the one that runs.
    for a in &accesses {
        let found = raw_accesses.iter().any(|r| {
            r.is_write == a.is_write
                && r.ci == a.ci
                && r.cj == a.cj
                && r.offset == a.offset
                && r.base == a.base
        });
        if !found {
            return None;
        }
    }
    if !in_bounds {
        return None;
    }
    // Every access is a 2-D element map: it must depend on both IVs. An access
    // that depends on neither names one location on every iteration (UDDP
    // decides access *pairs*, so nothing would notice); an access that depends
    // on only one is a mixed-dimension access. Both are outside the subset.
    if accesses.iter().any(|a| a.ci == 0 || a.cj == 0) {
        return None;
    }

    // A write whose 2-D form is not injective over the iteration box names
    // the same element from two different iterations — a WAW the artifact IR
    // cannot see: UDDP decides access *pairs*, and an access is never paired
    // with itself (the same blind spot the `ci == 0 || cj == 0` refusal just
    // above closes for the degenerate forms, and the depth-1 recognizer
    // closes for constant-index writes). Such a nest is outside the subset.
    // Found live by the pre-filter differential test: `a[i+j]` over a 2x2
    // box writes `a[1]` from both `(0,1)` and `(1,0)`, and UDDP — pairing
    // only the `a`-write against the `b`-read — called that nest `Doall`.
    {
        let h = trip_count(outer.lo, outer.hi, outer.step);
        let w = trip_count(inner.lo, inner.hi, inner.step);
        for a in &accesses {
            if a.is_write && !form2_injective(a.ci, a.cj, outer.step, h, inner.step, w) {
                return None;
            }
        }
    }

    Some(LoopShape2 {
        o_header: outer.header,
        o_preheader: outer.preheader,
        o_update: outer.update,
        o_exit: outer.exit,
        o_iv_slot: outer.iv_slot,
        o_lo: outer.lo,
        o_bound_value: outer.bound_value,
        o_hi: outer.hi,
        o_step: outer.step,
        o_bound_op: outer.bound_op,
        o_bound_op_idx: outer.bound_op_idx,
        o_bound_def_idx: outer.bound_def_idx,
        o_bound_operand: outer.bound_operand,
        o_region: outer.region,
        i_header: inner.header,
        i_preheader: inner.preheader,
        i_exit: inner.exit,
        i_iv_slot: inner.iv_slot,
        i_lo: inner.lo,
        i_bound_value: inner.bound_value,
        i_hi: inner.hi,
        i_step: inner.step,
        i_bound_op: inner.bound_op,
        i_bound_op_idx: inner.bound_op_idx,
        i_bound_def_idx: inner.bound_def_idx,
        i_bound_operand: inner.bound_operand,
        i_region: region,
        accesses,
    })
}

/// Does `op` read the VReg `v`?
fn op_reads(op: &Op, v: VReg) -> bool {
    let mut hit = false;
    let mut visit = |x: VReg| {
        if x == v {
            hit = true;
        }
    };
    match op {
        Op::I32Add { left, right, .. }
        | Op::I32Sub { left, right, .. }
        | Op::I32Mul { left, right, .. }
        | Op::I32Div { left, right }
        | Op::I32Mod { left, right }
        | Op::CheckedI32Add { left, right, .. }
        | Op::CheckedI32Sub { left, right, .. }
        | Op::CheckedI32Mul { left, right, .. }
        | Op::F64Add { left, right }
        | Op::F64Sub { left, right }
        | Op::F64Mul { left, right }
        | Op::F64Div { left, right }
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
            visit(*left);
            visit(*right);
        }
        Op::I32ToF64 { value }
        | Op::F64ToI32 { value }
        | Op::GuardType { value, .. }
        | Op::GuardShape { value, .. }
        | Op::GuardElemKind { value, .. }
        | Op::GuardNotNull { value, .. }
        | Op::GuardNotUndefined { value, .. }
        | Op::Print { value }
        | Op::PrintF64 { value }
        | Op::PrintStr { value }
        | Op::AllocArray { length: value, .. }
        | Op::ArrayLength { array: value }
        | Op::Return { value }
        | Op::OsrEntry { frame: value }
        | Op::OsrExit { frame: value }
        | Op::WithScopeGet { name: value }
        | Op::ProxyOwnKeys { proxy: value }
        | Op::ProxyIsExtensible { proxy: value } => visit(*value),
        Op::Load { object, .. } | Op::ProtoMutate { object } | Op::WithScopeEnter { object } => {
            visit(*object)
        }
        Op::Store { object, value, .. } => {
            visit(*object);
            visit(*value);
        }
        Op::LoadElem { object, index, .. } => {
            visit(*object);
            visit(*index);
        }
        Op::StoreElem {
            object,
            index,
            value,
            ..
        } => {
            visit(*object);
            visit(*index);
            visit(*value);
        }
        Op::Branch { cond, then_args, else_args, .. } => {
            visit(*cond);
            for a in then_args {
                visit(*a);
            }
            for a in else_args {
                visit(*a);
            }
        }
        Op::Jump { args, .. } => {
            for a in args {
                visit(*a);
            }
        }
        Op::Call { callee, args } | Op::TailCall { callee, args } => {
            visit(*callee);
            for a in args {
                visit(*a);
            }
        }
        Op::ProxyCreate { target, handler } => {
            visit(*target);
            visit(*handler);
        }
        Op::ProxyGet { proxy, key, receiver } => {
            visit(*proxy);
            visit(*key);
            visit(*receiver);
        }
        Op::ProxySet {
            proxy,
            key,
            value,
            receiver,
        } => {
            visit(*proxy);
            visit(*key);
            visit(*value);
            visit(*receiver);
        }
        Op::ProxyHas { proxy, key } | Op::ProxyDelete { proxy, key } => {
            visit(*proxy);
            visit(*key);
        }
        Op::ProxySetPrototypeOf { proxy, proto } => {
            visit(*proxy);
            visit(*proto);
        }
        Op::ProxyApply {
            proxy,
            this_arg,
            args,
        } => {
            visit(*proxy);
            visit(*this_arg);
            visit(*args);
        }
        Op::ProxyConstruct {
            proxy,
            args,
            new_target,
        } => {
            visit(*proxy);
            visit(*args);
            visit(*new_target);
        }
        Op::WithScopeSet { name, value } => {
            visit(*name);
            visit(*value);
        }
        _ => {}
    }
    hit
}

/// The IV's value once the loop has run to completion.
fn final_iv_value(lo: i64, hi: i64, step: i64) -> i64 {
    if hi <= lo {
        return lo;
    }
    let trips = (hi - lo + step - 1) / step;
    lo + trips * step
}

/// The range `coeff * iv + offset` takes over `iv ∈ {lo, lo+step, …} < hi`.
fn index_range(coeff: i64, offset: i64, lo: i64, hi: i64, step: i64) -> (i64, i64) {
    if hi <= lo {
        return (offset, offset);
    }
    let last = lo + ((hi - lo - 1) / step) * step;
    let a = coeff * lo + offset;
    let b = coeff * last + offset;
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Blocks reachable from `from`, not traversing any block in `blocked`.
fn reachable(
    func: &Function,
    index: &HashMap<BId, usize>,
    from: usize,
    blocked: &[usize],
) -> HashSet<usize> {
    let mut seen: HashSet<usize> = HashSet::new();
    let mut work = vec![from];
    seen.insert(from);
    while let Some(b) = work.pop() {
        for (t, _) in out_edges(func, b, index) {
            if blocked.contains(&t) {
                continue;
            }
            if seen.insert(t) {
                work.push(t);
            }
        }
    }
    seen
}

/// Is the edge `b → t` dead, given the in-bounds proof? An edge is dead when
/// its branch condition is a bounds test the proofs settle: `index < len` is
/// always true (so the out-of-bounds arm never runs) and `index >= len` is
/// always false (so the array-growth arm never runs).
fn edge_dead(
    func: &Function,
    index: &HashMap<BId, usize>,
    b: usize,
    t: usize,
    affine: &Affine,
    resolver: &Resolver,
    lo: i64,
    hi: i64,
    step: i64,
    guard: Option<&GuardCtx>,
    header: usize,
    n_params: usize,
) -> bool {
    let Some(Op::Branch {
        cond,
        then,
        else_,
        ..
    }) = func.blocks[b].ops.as_slice().last()
    else {
        return false;
    };
    let is_then = index.get(then) == Some(&t);
    let is_else = index.get(else_) == Some(&t);
    if !is_then && !is_else {
        return false;
    }
    let Some((_, cmp)) = strip_truthiness(func, b, *cond) else {
        return false;
    };
    let (l, r, op) = match cmp {
        Op::I32Lt { left, right } => (*left, *right, 0u8),
        Op::I32Le { left, right } => (*left, *right, 1),
        Op::I32Gt { left, right } => (*left, *right, 2),
        Op::I32Ge { left, right } => (*left, *right, 3),
        _ => return false,
    };
    // One side must be an affine index in the IV, the other an `ArrayLength`.
    let mut s1 = HashSet::new();
    let mut s2 = HashSet::new();
    let la = affine.of(b, l, &mut s1);
    let ra = affine.of(b, r, &mut s2);
    let (coeff, offset, len_v) = match (la, ra) {
        (Some((c, o)), None) => (c, o, r),
        (None, Some((c, o))) => (c, o, l),
        (Some((c1, o1)), Some((c2, o2))) => {
            // Both sides are affine — a constant is affine with a zero
            // coefficient — so the pair is told apart by which side depends on
            // the IV.
            if c1 != 0 && c2 == 0 {
                (c1, o1, r)
            } else if c2 != 0 && c1 == 0 {
                (c2, o2, l)
            } else {
                return false;
            }
        }
        _ => return false,
    };
    // A runtime-bounded loop settles the test with its guard: the guard proves
    // `bound + adj + off <= len(base)` for this very index, so `idx < len`
    // holds on every iteration and `idx >= len` on none. Only the guard's own
    // bases are covered — anything else keeps the compile-time proof below,
    // which for a symbolic bound declines to decide.
    if let Some(g) = guard {
        let settled = (|| {
            let (lb, oi) = def_op(func, b, len_v)?;
            let Op::ArrayLength { array } = &func.blocks[lb].ops.as_slice()[oi] else {
                return None;
            };
            let mut seen = HashSet::new();
            let slot = header_slot_of(
                func,
                index,
                affine.live,
                affine.back_edges,
                header,
                n_params,
                lb,
                *array,
                &mut seen,
            )?;
            g.settles(slot, coeff, offset).then_some(())
        })()
        .is_some();
        if settled {
            // `idx < len` always, so `<`/`<=` are always true and `>`/`>=`
            // always false.
            let (always_true, always_false) = match op {
                0 | 1 => (true, false),
                _ => (false, true),
            };
            return if is_then { always_false } else { always_true };
        }
        // Not a test the guard settles: fall through to the compile-time
        // proof, which stays sound against the symbolic bound because every
        // conclusion it draws from the upper end of the range only grows more
        // conservative as the range does, and the lower end does not depend on
        // it at all.
    }
    let len = match array_len_of_operand(func, b, len_v, resolver) {
        Some(len) => len,
        None => return false,
    };
    let (ilo, ihi) = index_range(coeff, offset, lo, hi, step);
    // `op` semantics on `idx` vs `len`:
    //   0 `idx <  len` — always true iff ihi <  len; always false iff ilo >= len
    //   1 `idx <= len` — always true iff ihi <= len; always false iff ilo >  len
    //   2 `idx >  len` — always true iff ilo >  len; always false iff ihi <= len
    //   3 `idx >= len` — always true iff ilo >= len; always false iff ihi <  len
    let (always_true, always_false) = match op {
        0 => (ihi < len, ilo >= len),
        1 => (ihi <= len, ilo > len),
        2 => (ilo > len, ihi <= len),
        _ => (ilo >= len, ihi < len),
    };
    if is_then {
        always_false
    } else {
        always_true
    }
}

/// The element count of the array an `ArrayLength` operand names.
fn array_len_of_operand(
    func: &Function,
    b: usize,
    v: VReg,
    resolver: &Resolver,
) -> Option<i64> {
    let (lb, oi) = def_op(func, b, v)?;
    let Op::ArrayLength { array } = &func.blocks[lb].ops.as_slice()[oi] else {
        return None;
    };
    let mut seen = HashSet::new();
    let arr_loc = resolver.of(lb, *array, &mut seen)?;
    const_array_len(func, arr_loc)
}

// ---------------------------------------------------------------------------
// The artifact IR
// ---------------------------------------------------------------------------

/// Build the `m0::ir::Loop` for a recognised loop. `None` when the loop is
/// outside the accepted subset.
fn build_m0_loop(shape: &LoopShape) -> Option<Loop> {
    let iv = IV::with_bound_op("i", shape.lo, shape.bound_value, shape.step, shape.bound_op);
    let mut body: Vec<Access> = Vec::with_capacity(shape.accesses.len());
    for a in &shape.accesses {
        body.push(Access {
            kind: if a.is_write {
                AccessKind::Write
            } else {
                AccessKind::Read
            },
            base: a.base.clone(),
            // The base's element count when the recognizer established it as a
            // compile-time constant (`const_array_len`). `None` stays `None` —
            // "unknown" — which is what the prover now correctly refuses to
            // prove an `InBounds` claim against, rather than falling back to a
            // convention-derived extent.
            array_length: a.base_len,
            index: vec![a.coeff],
            elem_size: 8,
            offset: OffsetValue::Const(a.offset),
            expr: None,
            indirect: None,
            guard: None,
            range: None,
            index_kind: IndexKind::Affine,
        });
    }
    let loop_ = Loop {
        depth: 1,
        ivs: vec![iv],
        body,
        recursion: None,
        chase: None,
        assertions: vec![],
        scalars: vec![],
        stmts: None,
        atomics: vec![],
    };
    loop_.validate().ok()?;
    Some(loop_)
}

/// Build the depth-2 `m0::ir::Loop` for a recognised nest: two IVs (the outer
/// `i`, the inner `j`) and one access per element map, each carrying one index
/// coefficient per IV (`index = [ci, cj]`). `None` when the loop is outside the
/// accepted subset (m0's own `validate` refuses a malformed depth-2 loop).
fn build_m0_loop2(shape: &LoopShape2) -> Option<Loop> {
    let iv_i = IV::with_bound_op(
        "i",
        shape.o_lo,
        shape.o_bound_value,
        shape.o_step,
        shape.o_bound_op,
    );
    let iv_j = IV::with_bound_op(
        "j",
        shape.i_lo,
        shape.i_bound_value,
        shape.i_step,
        shape.i_bound_op,
    );
    let mut body: Vec<Access> = Vec::with_capacity(shape.accesses.len());
    for a in &shape.accesses {
        body.push(Access {
            kind: if a.is_write {
                AccessKind::Write
            } else {
                AccessKind::Read
            },
            base: a.base.clone(),
            // As in `build_m0_loop`: the base's compile-time-constant element
            // count, or `None` when the recognizer could not establish one.
            array_length: a.base_len,
            index: vec![a.ci, a.cj],
            elem_size: 8,
            offset: OffsetValue::Const(a.offset),
            expr: None,
            indirect: None,
            guard: None,
            range: None,
            index_kind: IndexKind::Affine,
        });
    }
    let loop_ = Loop {
        depth: 2,
        ivs: vec![iv_i, iv_j],
        body,
        recursion: None,
        chase: None,
        assertions: vec![],
        scalars: vec![],
        stmts: None,
        atomics: vec![],
    };
    loop_.validate().ok()?;
    Some(loop_)
}

// ---------------------------------------------------------------------------
// The verdict pipeline
// ---------------------------------------------------------------------------

/// Run UDDP's decider in-process over `loop_`, exactly the way the
/// `m0-decide` binary does: one `decide_with_env` per ordered access pair,
/// collecting every certificate the decider offers, plus the loop-level
/// evidence claims.
fn certify(loop_: &Loop) -> Vec<m0::certificate::Certificate> {
    let n = loop_.body.len();
    let mut certs = Vec::new();
    let env: Vec<(String, i64)> = Vec::new();
    for p in 0..n {
        for q in 0..n {
            if p == q {
                continue;
            }
            let (_d, c) = m0::decide::decide_with_env(loop_, p, q, &env);
            if let Some(c) = c {
                certs.push(c);
            }
        }
    }
    certs.extend(m0::decide::decide_evidence(loop_));
    certs
}

/// The catalog's offer for a loop *given* a classification — the shared tail
/// of both verdict paths. Pure function of the artifact IR and the kind: no
/// Presburger arithmetic, no decider call.
fn catalog_for(loop_: &Loop, kind: &spp::layer1::LoopKind) -> Vec<spp::layer2::emit::TransformKind> {
    match spp::layer2::emit::loop_ir_from_m0_with_kind(loop_, kind.clone()) {
        Ok(ir) => {
            let hw = spp::layer3::HardwareModel::detect_cached();
            spp::layer2::emit::catalog_candidates(&ir, &hw)
                .into_iter()
                .map(|(kind, _, _, _)| kind)
                .collect::<Vec<_>>()
        }
        Err(_) => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// The cheap pre-filter and the verdict cache
// ---------------------------------------------------------------------------
//
// `certify` runs m0's Presburger pipeline over every access pair of every
// recognised loop — measured at ~336ms on fannkuch's loops, which is pure loss
// for a loop that can never parallelize. The pre-filter decides the OBVIOUS
// shapes in microseconds, locally, and wakes the decider only for the rest:
//
// * **FAST-SEQUENTIAL** — the pre-filter PROVES a carried dependence: some
//   same-base pair (or a lone write) provably touches the same element from
//   two different iterations. The proof is arithmetic over the affine forms
//   the recognizer already extracted, never a guess; when the arithmetic is
//   not decidable locally the shape goes to UDDP.
// * **FAST-DOALL** — the pre-filter PROVES independence: every same-base
//   pair (and every lone write) is iteration-disjoint — the index map is
//   injective over the iteration space, or the colliding distance provably
//   exceeds the trip count. Bases with different names are distinct fresh
//   `AllocArray` sites (see `base_name`) and cannot alias, so only same-name
//   pairs need the arithmetic.
// * **NEEDS_UDDP** — everything else, verbatim today's path.
//
// Soundness rule (non-negotiable): the pre-filter may only ever certify what
// it can PROVE. A wrong `Sequential` would forfeit a real speedup (safe); a
// wrong `Doall` would emit racy code (catastrophic) — so the `Doall` fast
// path requires a positive proof of iteration-disjointness, and any shape the
//   arithmetic cannot decide wakes the decider. `Sequential` is also allowed
// to be conservative where UDDP might classify a resolvable (anti-)dependence
// as `Dopar`/`Forall`: those kinds license no plan either, so the emitted
// code is identical scalar either way.
//
// `JX_SPP_NO_PREFILTER=1` disables the fast paths (differential testing: the
// test suites assert the pre-filter never disagrees with UDDP in the
// dangerous direction).

/// What the pre-filter decided about one recognised shape.
enum FastVerdict {
    /// A proven carried dependence — the reason names the proof.
    Sequential(&'static str),
    /// Proven iteration-disjoint — the reason names the proof.
    Doall(&'static str),
    /// The shape is not decidable locally; wake the decider.
    NeedsUddp,
}

/// Is the pre-filter on? `JX_SPP_NO_PREFILTER` disables it (differential
/// testing only; the default is on).
fn prefilter_enabled() -> bool {
    std::env::var_os("JX_SPP_NO_PREFILTER").is_none()
}

/// How many times `iv` takes a value in `[lo, hi)` stepping by `step`:
/// `ceil((hi - lo) / step)`, zero for an empty space. `step` is positive by
/// the recognition contract.
fn trip_count(lo: i64, hi: i64, step: i64) -> i64 {
    if step <= 0 || hi <= lo {
        return 0;
    }
    (hi - lo + step - 1) / step
}

/// The outcome of the pairwise collision arithmetic for one same-base pair:
/// `Carried` (a proof the pair collides across iterations), `Safe` (a proof it
/// cannot), or `Unknown` (not decidable locally — UDDP's business).
enum Pair {
    Carried(&'static str),
    Safe,
    Unknown,
}

/// Do the two depth-1 affine forms `(c1*iv + o1)` and `(c2*iv + o2)` name the
/// same element from two DIFFERENT iterations of the space
/// `{lo, lo+step, …}` (trip count `trips`)? All arithmetic in i128 — the
/// crate forbids panics and the products can overflow i64 for large trips.
///
/// The math: a cross-iteration collision needs `c1*iv1 + o1 == c2*iv2 + o2`
/// with `iv1 != iv2` both in the progression.
/// * `c1 == c2 == c`: `c*(iv1-iv2) == o2-o1`. The difference of two
///   progression points is a nonzero multiple of `step` no larger than
///   `step*(trips-1)` — so the collision exists iff `o2-o1` divides by `c`
///   into a nonzero multiple of `step` within that spread.
/// * exactly one of `c1, c2` is zero (a constant index against an affine
///   one): the affine side hits the constant index at `iv = (oc-oa)/ca` —
///   carried iff that is a progression point in range (the constant side
///   touches the element EVERY iteration, so any hit collides with some other
///   iteration).
/// * `c1 != c2`, both nonzero: a two-variable Diophantine question — UDDP's.
fn pair_depth1(
    (c1, o1): (i64, i64),
    (c2, o2): (i64, i64),
    lo: i64,
    step: i64,
    trips: i64,
) -> Pair {
    let (c1, o1, c2, o2, lo, step) = (
        c1 as i128,
        o1 as i128,
        c2 as i128,
        o2 as i128,
        lo as i128,
        step as i128,
    );
    if c1 == c2 {
        let d = o2 - o1;
        if d == 0 {
            // Same form. A constant index is the same element every
            // iteration (carried); an IV-dependent one is injective over the
            // progression (each element touched by exactly one iteration).
            if c1 == 0 {
                Pair::Carried("constant index, same element every iteration")
            } else {
                Pair::Safe
            }
        } else if c1 == 0 {
            Pair::Safe // two different constant indices
        } else {
            if d % c1 != 0 {
                return Pair::Safe; // never lands on the same element
            }
            let delta = d / c1; // iv1 - iv2
            if delta % step != 0 {
                return Pair::Safe; // not a progression difference
            }
            if delta != 0 && delta.abs() <= step * (trips as i128 - 1) {
                Pair::Carried("offset distance within the trip count")
            } else {
                Pair::Safe // the windows cannot overlap
            }
        }
    } else if c1 == 0 || c2 == 0 {
        // `(oc, ca, oa)` = the constant index, and the affine side's form.
        let (oc, ca, oa) = if c1 == 0 { (o1, c2, o2) } else { (o2, c1, o1) };
        if (oc - oa) % ca != 0 {
            return Pair::Safe; // the affine side never names the constant
        }
        let iv = (oc - oa) / ca;
        if (iv - lo) % step != 0 {
            return Pair::Safe; // not a progression point
        }
        let k = (iv - lo) / step;
        if k >= 0 && k < trips as i128 {
            Pair::Carried("a constant index the affine side also names")
        } else {
            Pair::Safe
        }
    } else {
        Pair::Unknown
    }
}

/// Is the 2-D affine form `ci*i + cj*j + off` injective over the iteration
/// box `{o_lo + o_step*a : a < h} × {i_lo + i_step*b : b < w}`?
///
/// Two box points collide iff a nonzero difference `(da, db)` with
/// `ci*o_step*da + cj*i_step*db == 0` fits the box's difference ranges. The
/// solution lattice of that equation is generated by
/// `±(cj*i_step/g, -ci*o_step/g)` (g = gcd of the two products), and the
/// primitive generator is the smallest solution, so a collision exists in the
/// box iff `|cj*i_step/g| <= h-1` and `|ci*o_step/g| <= w-1`. A form with both
/// products zero is constant — injective only in the degenerate one-point
/// box; the recognizers refuse those long before this is consulted.
fn form2_injective(ci: i64, cj: i64, o_step: i64, h: i64, i_step: i64, w: i64) -> bool {
    let cm = (ci as i128) * (o_step as i128);
    let cn = (cj as i128) * (i_step as i128);
    let g = gcd_u128(cm.unsigned_abs(), cn.unsigned_abs()) as i128;
    if g == 0 {
        return h <= 1 && w <= 1;
    }
    !((cn / g).abs() <= (h as i128 - 1) && (cm / g).abs() <= (w as i128 - 1))
}

/// Do the two depth-2 affine forms `(ci1*i + cj1*j + of1)` and
/// `(ci2*i + cj2*j + of2)` name the same element from two different points of
/// the box `{o_lo + o_step*a : a < h} × {i_lo + i_step*b : b < w}`?
///
/// The IV *values* live on progressions, so the box-difference lattice is
/// generated by `(ci*o_step, cj*i_step)`. Same-form pairs are injective (Safe)
/// or provably self-colliding (Carried) by [`form2_injective`]; different
/// offsets on the same direction and const-vs-affine pairs are 2-D
/// Diophantine questions — UDDP's.
fn pair_depth2(
    (ci1, cj1, of1): (i64, i64, i64),
    (ci2, cj2, of2): (i64, i64, i64),
    o_lo: i64,
    o_step: i64,
    h: i64,
    i_lo: i64,
    i_step: i64,
    w: i64,
) -> Pair {
    let (ci1, cj1, of1, ci2, cj2, of2) = (
        ci1 as i128,
        cj1 as i128,
        of1 as i128,
        ci2 as i128,
        cj2 as i128,
        of2 as i128,
    );
    if ci1 == ci2 && cj1 == cj2 {
        if of1 == of2 {
            if ci1 == 0 && cj1 == 0 {
                return Pair::Carried("constant index, same element every iteration");
            }
            if form2_injective(
                ci1 as i64,
                cj1 as i64,
                o_step,
                h,
                i_step,
                w,
            ) {
                Pair::Safe
            } else {
                Pair::Carried("the 2-D element map is not injective over the box")
            }
        } else if ci1 == 0 && cj1 == 0 {
            Pair::Safe // two different constant indices
        } else {
            Pair::Unknown // same direction, different offsets: UDDP's
        }
    } else if (ci1 == 0 && cj1 == 0) || (ci2 == 0 && cj2 == 0) {
        Pair::Unknown // a constant against a 2-D affine form: UDDP's
    } else {
        Pair::Unknown
    }
}

fn gcd_u128(a: u128, b: u128) -> u128 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// The pre-filter's verdict for a recognised depth-1 shape.
fn prefilter_depth1(shape: &LoopShape) -> FastVerdict {
    let trips = trip_count(shape.lo, shape.hi, shape.step);
    if trips <= 1 {
        return FastVerdict::Doall("at most one iteration — no cross-iteration pair exists");
    }
    // A lone write whose form is not injective over the iteration space
    // collides with itself (WAW). The recognizer refuses constant-index
    // writes (coeff == 0), so a surviving write has coeff != 0 and is
    // injective — the check below is the defensive statement of that.
    for a in &shape.accesses {
        if a.is_write && a.coeff == 0 {
            return FastVerdict::Sequential("a write to a constant index (self-collision)");
        }
    }
    let mut unknown = false;
    for p in 0..shape.accesses.len() {
        for q in p + 1..shape.accesses.len() {
            let a = &shape.accesses[p];
            let b = &shape.accesses[q];
            if a.base != b.base || (!a.is_write && !b.is_write) {
                continue;
            }
            match pair_depth1(
                (a.coeff, a.offset),
                (b.coeff, b.offset),
                shape.lo,
                shape.step,
                trips,
            ) {
                Pair::Carried(why) => return FastVerdict::Sequential(why),
                Pair::Unknown => unknown = true,
                Pair::Safe => {}
            }
        }
    }
    if unknown {
        FastVerdict::NeedsUddp
    } else {
        FastVerdict::Doall("every same-base pair is provably iteration-disjoint")
    }
}

/// The pre-filter's verdict for a recognised depth-2 nest.
fn prefilter_depth2(shape: &LoopShape2) -> FastVerdict {
    let h = trip_count(shape.o_lo, shape.o_hi, shape.o_step);
    let w = trip_count(shape.i_lo, shape.i_hi, shape.i_step);
    if h * w <= 1 {
        return FastVerdict::Doall("at most one nest iteration — no cross-iteration pair exists");
    }
    // A lone write self-collides unless its 2-D form is injective over the
    // box. The depth-2 recognizer does NOT refuse constant-index writes, so
    // this is load-bearing here (unlike depth-1).
    for a in &shape.accesses {
        if !a.is_write {
            continue;
        }
        if let Pair::Carried(why) = pair_depth2(
            (a.ci, a.cj, a.offset),
            (a.ci, a.cj, a.offset),
            shape.o_lo,
            shape.o_step,
            h,
            shape.i_lo,
            shape.i_step,
            w,
        ) {
            return FastVerdict::Sequential(why);
        }
    }
    let mut unknown = false;
    for p in 0..shape.accesses.len() {
        for q in p + 1..shape.accesses.len() {
            let a = &shape.accesses[p];
            let b = &shape.accesses[q];
            if a.base != b.base || (!a.is_write && !b.is_write) {
                continue;
            }
            match pair_depth2(
                (a.ci, a.cj, a.offset),
                (b.ci, b.cj, b.offset),
                shape.o_lo,
                shape.o_step,
                h,
                shape.i_lo,
                shape.i_step,
                w,
            ) {
                Pair::Carried(why) => return FastVerdict::Sequential(why),
                Pair::Unknown => unknown = true,
                Pair::Safe => {}
            }
        }
    }
    if unknown {
        FastVerdict::NeedsUddp
    } else {
        FastVerdict::Doall("every same-base pair is provably iteration-disjoint")
    }
}

/// Build the verdict for a shape the pre-filter decided, WITHOUT waking the
/// decider: the classification is the pre-filter's proof, the catalog offer
/// is the same pure function of (loop, kind) the UDDP path uses, and the
/// certificate count is honestly zero.
fn fast_verdict(loop_: &Loop, kind: spp::layer1::LoopKind, why: &'static str) -> LoopVerdict {
    let basis = match kind {
        spp::layer1::LoopKind::Doall => format!("prefilter:doall:{why}"),
        _ => format!("prefilter:sequential:{why}"),
    };
    LoopVerdict {
        sound_kinds: catalog_for(loop_, &kind),
        kind,
        certs: 0,
        basis,
        m0_loop: loop_.clone(),
    }
}

// The verdict cache: the same structural signature never pays for UDDP twice.
//
// The key is m0's own `Loop::hash` — SHA256 over the artifact IR's canonical
// JSON, the same identity the certificate system uses to bind a certificate
// to its loop. `verdict_for` is a pure function of the loop, so a hash hit is
// the same verdict by construction; the `m0_loop` (cheap to rebuild) is
// carried per site, the decision (kind, sound_kinds, certs) is cached.
//
// `JX_SPP_CACHE_HITS=1` prints one line per event to stderr — the evidence
// the tests (and the fannkuch measurement) use.

struct CachedVerdict {
    kind: spp::layer1::LoopKind,
    sound_kinds: Vec<spp::layer2::emit::TransformKind>,
    certs: usize,
}

static VERDICT_CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<String, CachedVerdict>>> =
    std::sync::OnceLock::new();

fn cache_events_enabled() -> bool {
    std::env::var_os("JX_SPP_CACHE_HITS").is_some()
}

/// The full verdict pipeline for one recognised loop: artifact IR → UDDP
/// certificates → SPP Layer 1 classification → the catalog's sound kinds —
/// with the verdict cache in front of the expensive part.
fn verdict_for(loop_: &Loop) -> LoopVerdict {
    let key = loop_.hash();
    let cache = VERDICT_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(v) = guard.get(&key) {
            if cache_events_enabled() {
                eprintln!("[spp] verdict cache hit {}", &key[..8.min(key.len())]);
            }
            return LoopVerdict {
                kind: v.kind.clone(),
                sound_kinds: v.sound_kinds.clone(),
                certs: v.certs,
                basis: "uddp".to_string(),
                m0_loop: loop_.clone(),
            };
        }
    }
    if cache_events_enabled() {
        eprintln!("[spp] verdict cache miss {}", &key[..8.min(key.len())]);
    }

    let config = spp::layer1::Layer1Config::default();
    let certs = certify(loop_);
    let analysis = spp::layer1::spp_layer1_analyze_with_certs(loop_, &certs, &config);
    let sound_kinds = catalog_for(loop_, &analysis.loop_kind);
    let verdict = LoopVerdict {
        kind: analysis.loop_kind,
        sound_kinds: sound_kinds.clone(),
        certs: certs.len(),
        basis: "uddp".to_string(),
        m0_loop: loop_.clone(),
    };
    if let Ok(mut guard) = cache.lock() {
        guard.insert(
            key,
            CachedVerdict {
                kind: verdict.kind.clone(),
                sound_kinds,
                certs: verdict.certs,
            },
        );
    }
    verdict
}

// ---------------------------------------------------------------------------
// The public entry points
// ---------------------------------------------------------------------------

/// Is the bridge enabled? The test-only escape hatch that makes the fallback
/// guarantee checkable: with `JX_SPP_OFF` set, no loop is recognised and the
/// backend emits exactly the code it always did.
pub fn bridge_enabled() -> bool {
    std::env::var_os("JX_SPP_OFF").is_none()
}

/// One recognised loop with its verdict and — when the verdict licenses it —
/// its emission plan.
pub struct AnalysedLoop {
    pub shape: LoopShapeReport,
    pub verdict: LoopVerdict,
    pub plan: Option<ParallelPlan>,
}

/// A reportable summary of a recognised loop: what the bridge saw.
#[derive(Debug, Clone)]
pub struct LoopShapeReport {
    pub lo: i64,
    pub hi: i64,
    pub step: i64,
    pub bound_op: CmpOp,
    pub accesses: Vec<String>,
    /// 1 for a single loop, 2 for a two-level nest. For a nest, `lo`/`hi`/
    /// `step`/`bound_op` describe the *outer* IV and each access string carries
    /// both coefficients (`base[ci*i+cj*j+off]`).
    pub depth: usize,
}

/// Analyse `func` and return one entry per recognised loop.
pub fn analyse_function(func: &Function) -> Vec<AnalysedLoop> {
    if !bridge_enabled() {
        return Vec::new();
    }
    // The function's CFG analysis, computed ONCE and shared by the depth-1
    // and depth-2 arms (and, through `plan_for2`, by the plan synthesis): the
    // dominator fixpoint is the single most expensive graph pass here, and
    // the old call pattern paid for it several times per function.
    let n = func.blocks.len();
    let mut index: HashMap<BId, usize> = HashMap::with_capacity(n);
    for (i, b) in func.blocks.as_slice().iter().enumerate() {
        index.insert(b.id, i);
    }
    let dom = dominators(func, &index);
    let backs = back_edges(func, &index, &dom);
    let headers: HashSet<usize> = backs.iter().map(|&(_, b)| b).collect();
    let mut out = Vec::new();
    for shape in recognise(func, &index, &backs, &headers, &dom) {
        let Some(loop_) = build_m0_loop(&shape) else {
            continue;
        };
        let verdict = if prefilter_enabled() {
            match prefilter_depth1(&shape) {
                FastVerdict::Sequential(why) => {
                    fast_verdict(&loop_, spp::layer1::LoopKind::Sequential, why)
                }
                FastVerdict::Doall(why) => fast_verdict(&loop_, spp::layer1::LoopKind::Doall, why),
                FastVerdict::NeedsUddp => verdict_for(&loop_),
            }
        } else {
            verdict_for(&loop_)
        };
        let plan = if verdict.is_doall() && verdict.offers_parallel() {
            Some(plan_for(func, &shape, verdict.clone()))
        } else {
            None
        };
        out.push(AnalysedLoop {
            shape: LoopShapeReport {
                lo: shape.lo,
                hi: shape.hi,
                step: shape.step,
                bound_op: shape.bound_op,
                accesses: shape
                    .accesses
                    .iter()
                    .map(|a| {
                        format!(
                            "{}[{}*i{:+}]",
                            a.base,
                            a.coeff,
                            a.offset
                        )
                    })
                    .collect(),
                depth: 1,
            },
            verdict,
            plan,
        });
    }
    // Depth-2 nests. The verdict flows through the same pipeline, and a
    // certified-Doall nest gets a real plan: the outer IV is chunked across
    // the threads and each outer-iteration invocation of the out-of-line body
    // runs the full inner loop scalar. A Sequential nest — a carried
    // dependence between two `(i, j)` pairs — still gets no plan, exactly as a
    // depth-1 Sequential loop does not. The CFG analysis is the one computed
    // above — shared, not recomputed.
    for shape in recognise_nest(func, &index, &backs, &headers, &dom) {
        let Some(loop_) = build_m0_loop2(&shape) else {
            continue;
        };
        let verdict = if prefilter_enabled() {
            match prefilter_depth2(&shape) {
                FastVerdict::Sequential(why) => {
                    fast_verdict(&loop_, spp::layer1::LoopKind::Sequential, why)
                }
                FastVerdict::Doall(why) => fast_verdict(&loop_, spp::layer1::LoopKind::Doall, why),
                FastVerdict::NeedsUddp => verdict_for(&loop_),
            }
        } else {
            verdict_for(&loop_)
        };
        let plan = if verdict.is_doall() && verdict.offers_parallel() {
            Some(plan_for2(func, &shape, verdict.clone(), &index, &backs))
        } else {
            None
        };
        out.push(AnalysedLoop {
            shape: LoopShapeReport {
                lo: shape.o_lo,
                hi: shape.o_hi,
                step: shape.o_step,
                bound_op: shape.o_bound_op,
                accesses: shape
                    .accesses
                    .iter()
                    .map(|a| {
                        format!(
                            "{}[{}*i+{}*j{:+}]",
                            a.base,
                            a.ci,
                            a.cj,
                            a.offset
                        )
                    })
                    .collect(),
                depth: 2,
            },
            verdict,
            plan,
        });
    }
    out
}
/// The plans for every certified-Doall loop in `func`, in block order.
pub fn plans_for(func: &Function) -> Vec<ParallelPlan> {
    analyse_function(func)
        .into_iter()
        .filter_map(|a| a.plan)
        .collect()
}

/// Build the emission plan for a recognised, certified-Doall loop.
fn plan_for(func: &Function, shape: &LoopShape, verdict: LoopVerdict) -> ParallelPlan {
    let bid = |b: usize| func.blocks[b].id;
    let mut loop_blocks: Vec<BId> = shape.region.iter().map(|&b| bid(b)).collect();
    loop_blocks.sort_by_key(|b| b.0);
    let n_params = func.blocks[shape.header].params.len();
    let invariant_slots: Vec<usize> = (0..n_params).filter(|&k| k != shape.iv_slot).collect();
    ParallelPlan {
        depth: 1,
        inner: None,
        header: bid(shape.header),
        preheader: bid(shape.preheader),
        exit: bid(shape.exit),
        iv_slot: shape.iv_slot,
        lo: shape.lo,
        hi: shape.hi,
        bound_value: shape.bound_value,
        step: shape.step,
        final_iv: final_iv_value(shape.lo, shape.hi, shape.step),
        invariant_slots,
        bound_op_idx: shape.bound_op_idx,
        bound_def_idx: shape.bound_def_idx,
        bound_operand: shape.bound_operand,
        loop_blocks,
        verdict,
        flat: None,
        rt_bound: shape.rt.clone(),
        guards: shape.guards.clone(),
    }
}

/// Build the emission plan for a recognised, certified-Doall two-level nest.
///
/// The plan parallelises the **outer** IV: `lo`/`hi`/`step`/`bound_*` and the
/// chunking, the parameter block and the bound rewrite are all the outer
/// level's, exactly as a depth-1 plan's are. `loop_blocks` is the whole nest,
/// because the out-of-line body is the outer loop — one invocation of it runs
/// the outer iteration space it was handed, and each of those iterations runs
/// the full inner loop to the inner loop's own constant bounds.
///
/// Nothing here re-derives the inner loop's chunking, and nothing needs to:
/// the inner IV is reset to its lower bound by the inner preheader on every
/// outer iteration, so the inner loop's blocks are correct verbatim inside the
/// clone. The inner descriptor is carried so the plan says which level it
/// parallelises, and so a test can pin the inner iteration space.
///
/// A nest that is one contiguous row-major run — see [`flat_plan_for`] — is
/// planned as the flat 1-D map it is equivalent to instead: the plan's
/// `lo`/`hi`/`step` become the flattened space and the vectorizer takes it
/// through the depth-1 path. A nest that is not keeps exactly the plan above,
/// and the out-of-line body is the threaded-scalar clone it always was.
fn plan_for2(
    func: &Function,
    shape: &LoopShape2,
    verdict: LoopVerdict,
    index: &HashMap<BId, usize>,
    backs: &HashSet<(usize, usize)>,
) -> ParallelPlan {
    let bid = |b: usize| func.blocks[b].id;
    let mut loop_blocks: Vec<BId> = shape.o_region.iter().map(|&b| bid(b)).collect();
    loop_blocks.sort_by_key(|b| b.0);
    let mut inner_blocks: Vec<BId> = shape.i_region.iter().map(|&b| bid(b)).collect();
    inner_blocks.sort_by_key(|b| b.0);
    let n_params = func.blocks[shape.o_header].params.len();
    let invariant_slots: Vec<usize> = (0..n_params).filter(|&k| k != shape.o_iv_slot).collect();
    let inner = InnerPlan {
        header: bid(shape.i_header),
        preheader: bid(shape.i_preheader),
        exit: bid(shape.i_exit),
        iv_slot: shape.i_iv_slot,
        lo: shape.i_lo,
        hi: shape.i_hi,
        bound_value: shape.i_bound_value,
        step: shape.i_step,
        final_iv: final_iv_value(shape.i_lo, shape.i_hi, shape.i_step),
        bound_op: shape.i_bound_op,
        loop_blocks: inner_blocks,
    };
    // The flattened iteration space, when the nest is one. `lo`/`hi`/`step`
    // are what the runtime helper is handed and what the workload gate reads,
    // so they describe the *whole* nest's work either way; only a flattened
    // plan's space is the flat one.
    let flat = flat_plan_for(func, shape, index, backs);
    let (lo, hi, step) = match &flat {
        Some((total, _)) => (0, *total, 1),
        None => (shape.o_lo, shape.o_hi, shape.o_step),
    };
    ParallelPlan {
        depth: 2,
        inner: Some(inner),
        header: bid(shape.o_header),
        preheader: bid(shape.o_preheader),
        exit: bid(shape.o_exit),
        iv_slot: shape.o_iv_slot,
        lo,
        hi,
        bound_value: shape.o_bound_value,
        step,
        final_iv: final_iv_value(shape.o_lo, shape.o_hi, shape.o_step),
        invariant_slots,
        bound_op_idx: shape.o_bound_op_idx,
        bound_def_idx: shape.o_bound_def_idx,
        bound_operand: shape.o_bound_operand,
        loop_blocks,
        verdict,
        flat: flat.map(|(_, f)| f),
        rt_bound: None,
        guards: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Flattening a depth-2 nest into the 1-D map it is equivalent to
// ---------------------------------------------------------------------------

/// Is `shape` a nest whose whole iteration space is one contiguous run over
/// row-major memory, and if so how many elements that run has?
///
/// The conditions, and why each one is needed:
///
/// * **Both levels step one, from zero.** A step other than one on either
///   level leaves gaps in the element run, and a lower bound other than zero
///   starts it somewhere other than element zero — the flat space is
///   `[0, H*W)` and nothing else, because that is the space the vector loop's
///   offset arithmetic (`base + 8*chunk_lo + disp`) is written against.
/// * **Every access is `W*i + j + off` with the same `W`.** `W` is the inner
///   trip count, so one outer iteration sweeps exactly `[W*i, W*i + W)` and
///   the next picks up at `W*(i+1)`: no gap, no overlap. A different stride
///   per access, or a `cj` other than one, is a gather the vector loop has no
///   instruction for — it keeps the threaded-scalar path instead.
/// * **`H*W` fits.** Checked, and a refusal on overflow: the flat space is an
///   `i64` the runtime helper and the offset register both carry.
///
/// Everything else about the nest — the verdict, the guards, the bounds
/// checks — is already settled by the time this runs, so nothing here
/// re-derives any of it.
fn flat_total_for(shape: &LoopShape2) -> Option<i64> {
    if shape.o_step != 1 || shape.i_step != 1 {
        return None;
    }
    if shape.o_lo != 0 || shape.i_lo != 0 {
        return None;
    }
    let w = shape.i_hi;
    let h = shape.o_hi;
    if w < 0 || h < 0 {
        return None;
    }
    // Every access must be unit-stride in the inner IV with the row stride as
    // its outer coefficient. A `cj` of two is a strided inner loop; a `ci`
    // that is not `W` is a row stride the flat run does not have.
    if shape.accesses.iter().any(|a| a.cj != 1 || a.ci != w) {
        return None;
    }
    h.checked_mul(w)
}

/// The defining op of the value `v` referenced in block `bidx`, following the
/// edges that lead *out* of a loop rather than around it.
///
/// A block parameter is followed through its predecessors, back edges
/// excluded — following one would close a cycle on the IV — and every
/// predecessor must agree, exactly as [`Resolver`] requires. `None` when the
/// value is defined inside the loop, when the predecessors disagree, or when
/// the walk does not terminate within `64` steps.
fn entry_op_loc(
    func: &Function,
    index: &HashMap<BId, usize>,
    backs: &HashSet<(usize, usize)>,
    bidx: usize,
    v: VReg,
) -> Option<(usize, usize)> {
    fn go(
        func: &Function,
        index: &HashMap<BId, usize>,
        backs: &HashSet<(usize, usize)>,
        bidx: usize,
        v: VReg,
        seen: &mut HashSet<(usize, VReg)>,
        depth: u32,
    ) -> Option<(usize, usize)> {
        if depth > 64 || !seen.insert((bidx, v)) {
            return None;
        }
        let out = if let Some(loc) = def_op(func, bidx, v) {
            Some(loc)
        } else {
            let np = func.blocks[bidx].params.len() as u32;
            if v.0 >= np {
                return None;
            }
            let k = v.0 as usize;
            let mut acc: Option<(usize, usize)> = None;
            for (p, args) in in_edges(func, bidx, index) {
                if backs.contains(&(p, bidx)) {
                    continue;
                }
                if k >= args.len() {
                    return None;
                }
                let got = go(func, index, backs, p, args[k], seen, depth + 1)?;
                acc = Some(match acc {
                    None => got,
                    Some(a) if a == got => a,
                    Some(_) => return None,
                });
            }
            acc
        };
        seen.remove(&(bidx, v));
        out
    }
    let mut seen = HashSet::new();
    go(func, index, backs, bidx, v, &mut seen, 0)
}

/// The slot of `header`'s parameters that the value `v` in block `bidx`
/// arrives through, or `None` when it does not arrive from there.
///
/// The mirror of [`entry_op_loc`]: where that one follows a value out to the
/// op that defines it, this one follows it out to the *slot* it occupies in a
/// given header. A block parameter is followed through its predecessors, back
/// edges excluded and every predecessor required to agree; a value defined
/// anywhere else names no slot and answers `None`.
fn entry_slot_at(
    func: &Function,
    index: &HashMap<BId, usize>,
    backs: &HashSet<(usize, usize)>,
    bidx: usize,
    v: VReg,
    header: usize,
) -> Option<usize> {
    fn go(
        func: &Function,
        index: &HashMap<BId, usize>,
        backs: &HashSet<(usize, usize)>,
        bidx: usize,
        v: VReg,
        header: usize,
        seen: &mut HashSet<(usize, VReg)>,
        depth: u32,
    ) -> Option<usize> {
        if depth > 64 || !seen.insert((bidx, v)) {
            return None;
        }
        let np = func.blocks[bidx].params.len() as u32;
        let out = if bidx == header && v.0 < np {
            Some(v.0 as usize)
        } else if v.0 >= np {
            None
        } else {
            let k = v.0 as usize;
            let mut acc: Option<usize> = None;
            for (p, args) in in_edges(func, bidx, index) {
                if backs.contains(&(p, bidx)) {
                    continue;
                }
                if k >= args.len() {
                    return None;
                }
                let got = go(func, index, backs, p, args[k], header, seen, depth + 1)?;
                acc = Some(match acc {
                    None => got,
                    Some(a) if a == got => a,
                    Some(_) => return None,
                });
            }
            acc
        };
        seen.remove(&(bidx, v));
        out
    }
    let mut seen = HashSet::new();
    go(func, index, backs, bidx, v, header, &mut seen, 0)
}

/// Build the flattened body of a flattenable nest, or `None` when the nest is
/// not one (see [`flat_total_for`]) or when its inner loop's entry values are
/// not something a standalone body can name.
///
/// The body is the inner loop's own live region, cloned verbatim, entered
/// from a fresh entry block that feeds the inner header exactly what the
/// inner preheader used to feed it — with the outer IV's slot fed the
/// constant it has on entry, which is zero. That single substitution is the
/// whole flattening: the index `W*i + j` becomes `0*W + j`, which is `j`, and
/// `j` is the flat induction variable.
///
/// The entry block also carries a clone of each base array's `AllocArray` (and
/// of each constant a header slot names), because the vectorizer resolves a
/// base by walking it back to its allocation. Those clones are never executed
/// — this body is analysed, not run — but they have to be *there* for the
/// resolution to succeed.
fn flat_plan_for(
    func: &Function,
    shape: &LoopShape2,
    index: &HashMap<BId, usize>,
    backs: &HashSet<(usize, usize)>,
) -> Option<(i64, FlatPlan)> {
    let total = flat_total_for(shape)?;
    let hdr = shape.i_header;
    let n_slots = func.blocks[hdr].params.len();
    if shape.i_iv_slot >= n_slots {
        return None;
    }
    // The values the two preheaders feed their headers, in slot order.
    let inner_entry = out_edges(func, shape.i_preheader, &index)
        .into_iter()
        .find(|(t, _)| *t == hdr)
        .map(|(_, a)| a)?;
    let outer_entry = out_edges(func, shape.o_preheader, &index)
        .into_iter()
        .find(|(t, _)| *t == shape.o_header)
        .map(|(_, a)| a)?;
    if inner_entry.len() != n_slots || outer_entry.len() != func.blocks[shape.o_header].params.len() {
        return None;
    }

    // ---- the header's slots, and where each one comes from ---------------
    // Every slot but the IV's must name something a standalone body can carry:
    // a compile-time constant, or the allocation of a base array. Anything
    // else — a value defined inside the nest, a field load, a parameter — is
    // not reproducible here, and guessing at it would put the wrong value in a
    // lane. Refusing costs the vectorization, never the answer.
    //
    // Each slot is also matched to the outer header's slot carrying the same
    // value: that is what lets `emit_parallel_call` read it out of the
    // original function's arguments, which is the only place it exists.
    let mut slots: Vec<(usize, usize, (usize, usize))> = Vec::with_capacity(n_slots);
    for k in 0..n_slots {
        if k == shape.i_iv_slot {
            continue;
        }
        let outer_slot = entry_slot_at(func, &index, &backs, hdr, VReg(k as u32), shape.o_header)?;
        let loc = entry_op_loc(func, &index, &backs, hdr, VReg(k as u32))?;
        match &func.blocks[loc.0].ops.as_slice()[loc.1] {
            Op::ConstInt { .. } | Op::ConstFloat { .. } | Op::AllocArray { .. } => {}
            _ => return None,
        }
        slots.push((k, outer_slot, loc));
    }
    // No two slots may name the same value: the parameter block holds one word
    // per slot, and a duplicate would shift every later base's index.
    for i in 0..slots.len() {
        for j in i + 1..slots.len() {
            if slots[i].2 == slots[j].2 {
                return None;
            }
        }
    }
    // The outer IV's slot in the inner header — the one whose value the entry
    // block pins. It has to be there: the row stride reads it.
    let iv_slot = slots
        .iter()
        .find(|&&(_, o, _)| o == shape.o_iv_slot)
        .map(|&(k, _, _)| k)?;

    // ---- the clone's block ids -------------------------------------------
    // The inner loop's blocks keep their own VReg numbering — they are cloned
    // verbatim, and a block's VRegs are its own — but they get fresh block
    // ids, so the flat body is a whole function rather than a view onto this
    // one. The inner loop's exit block is cloned too, under its original id:
    // the vectorizer asks the header for its successors and expects to find
    // the loop's way out among them, even though that edge is not one it
    // follows.
    let region: &'static mut crate::region::Region = Box::leak(Box::new(crate::region::Region::new()));
    let entry_id = BId(0x7000_0000);
    let exit_id = func.blocks[shape.i_exit].id;
    let mut order: Vec<usize> = shape.i_region.iter().copied().collect();
    order.sort_unstable();
    let mut new_id: HashMap<usize, BId> = HashMap::with_capacity(order.len());
    for (k, &bi) in order.iter().enumerate() {
        new_id.insert(bi, BId(0x7000_0010 + k as u32));
    }
    let header_clone = new_id[&hdr];

    // ---- the entry block -------------------------------------------------
    // No parameters, so its ops are numbered from zero and a slot's VReg is
    // simply its index among them. That is what lets the vectorizer resolve a
    // base straight to an `AllocArray` here.
    let mut entry = crate::ssa::braun::Block::new(entry_id, region);
    entry.params = Vec::new();
    let mut slot_vreg: Vec<VReg> = Vec::with_capacity(slots.len());
    for (_, _, loc) in &slots {
        let op = func.blocks[loc.0].ops.as_slice()[loc.1].clone();
        let v = match op {
            Op::AllocArray { length, elem_kind } => {
                // The length operand is a `ConstInt` in the same block; clone
                // it alongside, or the clone's operand would dangle.
                let (lb, loi) = def_op(func, loc.0, length)?;
                if lb != loc.0 {
                    return None;
                }
                let Op::ConstInt { value, ty } = &func.blocks[lb].ops.as_slice()[loi] else {
                    return None;
                };
                let lv = entry.add_op(Op::ConstInt { value: *value, ty: ty.clone() });
                entry.add_op(Op::AllocArray {
                    length: lv,
                    elem_kind,
                })
            }
            other => entry.add_op(other),
        };
        slot_vreg.push(v);
    }
    let mut header_args: Vec<VReg> = Vec::with_capacity(n_slots);
    for k in 0..n_slots {
        if k == shape.i_iv_slot {
            // Never read: `is_iv` answers for the header's own IV slot without
            // walking an edge, and nothing else resolves this argument.
            header_args.push(VReg(0));
        } else {
            let i = slots.iter().position(|(s, _, _)| *s == k)?;
            header_args.push(slot_vreg[i]);
        }
    }
    entry.ops.push(Op::Jump {
        target: header_clone,
        args: header_args,
    });
    entry.successors = vec![header_clone];

    // ---- the inner loop's own blocks -------------------------------------
    let mut blocks: Vec<crate::ssa::braun::Block> = Vec::with_capacity(order.len() + 2);
    blocks.push(entry);
    for &bi in &order {
        let src = &func.blocks[bi];
        let mut nb = crate::ssa::braun::Block::new(new_id[&bi], region);
        nb.params = src.params.clone();
        for op in src.ops.as_slice() {
            nb.ops.push(op.clone());
        }
        // Every value a block names must be one of its own parameters or ops:
        // the flat body is a whole function, and a VReg that resolved to
        // nothing here would silently resolve to some *other* block's op
        // instead — the numbering is per block, so the same number means
        // something different in each one.
        let limit = (nb.params.len() + nb.ops.len()) as u32;
        let well_formed = std::cell::Cell::new(true);
        for op in nb.ops.as_mut_slice() {
            shift_op_vregs(op, &|v: VReg| {
                if v.0 >= limit {
                    well_formed.set(false);
                }
                v
            });
        }
        if !well_formed.get() {
            return None;
        }
        // The terminator: intra-region targets move to the clone's ids. A
        // target outside the region — the inner loop's exit, the array-growth
        // arm's continuation — is left as it is; the vectorizer only ever
        // follows intra-region edges, so an unknown target is simply not an
        // edge, and the fallback path never sees this body at all.
        if let Some(term) = nb.ops.as_mut_slice().last_mut() {
            let mut succ: Vec<BId> = Vec::new();
            match term {
                Op::Jump { target, .. } => {
                    if let Some(&t) = index.get(target) {
                        if let Some(&id) = new_id.get(&t) {
                            *target = id;
                            succ.push(id);
                        }
                    }
                }
                Op::Branch {
                    then,
                    then_args,
                    else_,
                    else_args,
                    ..
                } => {
                    for (tgt, _args) in [(then, then_args), (else_, else_args)] {
                        if let Some(&t) = index.get(tgt) {
                            if let Some(&id) = new_id.get(&t) {
                                *tgt = id;
                                succ.push(id);
                            }
                        }
                    }
                }
                _ => {}
            }
            nb.successors = succ;
        }
        nb.loop_depth = 0;
        nb.loop_header = None;
        blocks.push(nb);
    }
    // The inner loop's exit, under its original id. Nothing in the flat body
    // reaches it and nothing analyses past it; it exists so the header's
    // successor set still names the loop's way out.
    let mut exit_stub = crate::ssa::braun::Block::new(exit_id, region);
    exit_stub.add_op(Op::ConstInt {
        value: 0,
        ty: crate::ir::types::Type::I32 { range: Some((0, 0)) },
    });
    exit_stub.ops.push(Op::Return { value: VReg(0) });
    blocks.push(exit_stub);

    // ---- the outer IV must not reach a stored value ----------------------
    // Pinning it is the whole flattening, and it is sound exactly as long as
    // nothing reads it except the row stride. A body that does — `a[i*W+j] =
    // b[i*W+j] + i` — would store `b[k] + 0` in every lane, which is the wrong
    // answer the depth-1 vectorizer's own IV refusal exists to prevent. The
    // indices are exempt: they are `k + off` by construction, and every bounds
    // check in the region tests one of them.
    if flat_body_reads_the_outer_iv(&blocks, header_clone, iv_slot) {
        return None;
    }

    // ---- the parameter block's slots -------------------------------------
    // Every non-IV slot of the flat header, in slot order, and the original
    // outer-header slot each one is read from. The two lists are parallel and
    // are what lines the flat body's view of a value up with the parameter
    // block `emit_parallel_call` builds.
    let invariant_slots: Vec<usize> = slots.iter().map(|(k, _, _)| *k).collect();
    let orig_slots: Vec<usize> = slots.iter().map(|(_, o, _)| *o).collect();
    let mut loop_blocks: Vec<BId> = order.iter().map(|&bi| new_id[&bi]).collect();
    loop_blocks.sort_by_key(|b| b.0);

    let mut arena = crate::ArenaVec::new(region);
    for b in blocks {
        arena.push(b);
    }
    let body = Function {
        id: crate::ssa::braun::FId(0),
        name: format!("<flat:{}>", func.blocks[hdr].id.0),
        params: Vec::new(),
        blocks: arena,
        entry: entry_id,
        effects: crate::ssa::braun::FunctionEffects::default(),
        safepoints: Vec::new(),
        body_t1: None,
        body_t2: None,
        body_t3: None,
        dispatch: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
        trap_counts: Vec::new(),
        fn_trap_total: std::sync::atomic::AtomicU32::new(0),
        osr_counters: Vec::new(),
    };
    // The value the flat body's comparison names over the whole flat space:
    // `total` for a strict `<` with the IV on the left, `total - 1` otherwise.
    // `synthesize_body` derives the chunk's bound from exactly this pair, so
    // it has to be the flat space's rather than the inner loop's.
    let strict = shape.i_bound_value == shape.i_hi && shape.i_bound_operand == 1;
    Some((
        total,
        FlatPlan {
            func: Box::leak(Box::new(body)),
            header: header_clone,
            preheader: entry_id,
            exit: exit_id,
            iv_slot: shape.i_iv_slot,
            lo: 0,
            hi: total,
            step: 1,
            bound_value: if strict { total } else { total - 1 },
            bound_op_idx: shape.i_bound_op_idx,
            bound_operand: shape.i_bound_operand,
            invariant_slots,
            orig_slots,
            loop_blocks,
        },
    ))
}

/// Does the flat body's stored-value set read the outer IV?
///
/// The outer IV is the flat header's slot `iv_slot`. This walks *forward* from
/// it — every value that transitively depends on it, through the loop's own
/// blocks and its intra-region edges — and then asks whether any `StoreElem`'s
/// value is one of them. A load's index is not: a load's result does not
/// depend on the index it was read at, which is exactly why the row stride's
/// own reads are fine.
fn flat_body_reads_the_outer_iv(
    blocks: &[crate::ssa::braun::Block],
    header: BId,
    iv_slot: usize,
) -> bool {
    // Every block by id, and the region the header reaches over the clone's
    // own successor lists. The exit stub is not in it: the header's exit edge
    // is the one target the clone leaves unremapped, so it is not a successor.
    let mut by_id: HashMap<BId, usize> = HashMap::with_capacity(blocks.len());
    for (k, b) in blocks.iter().enumerate() {
        by_id.insert(b.id, k);
    }
    let mut region: HashSet<BId> = HashSet::new();
    let mut work = vec![header];
    region.insert(header);
    while let Some(id) = work.pop() {
        for s in &blocks[by_id[&id]].successors {
            if region.insert(*s) {
                work.push(*s);
            }
        }
    }

    // The value set that depends on the outer IV, as (block, vreg) pairs.
    let mut dep: HashSet<(BId, VReg)> = HashSet::new();
    dep.insert((header, VReg(iv_slot as u32)));
    loop {
        let mut added = false;
        for b in blocks.iter() {
            if !region.contains(&b.id) {
                continue;
            }
            let np = b.params.len() as u32;
            // An edge carries a dependent value into the target's parameter.
            for s in &b.successors {
                let target = &blocks[by_id[s]];
                let args: Vec<VReg> = match b.ops.as_slice().last() {
                    Some(Op::Jump { args, .. }) => args.clone(),
                    Some(Op::Branch {
                        then,
                        then_args,
                        else_,
                        else_args,
                        ..
                    }) => {
                        if *then == *s {
                            then_args.clone()
                        } else {
                            else_args.clone()
                        }
                    }
                    _ => Vec::new(),
                };
                for (j, a) in args.iter().enumerate() {
                    if j < target.params.len()
                        && dep.contains(&(b.id, *a))
                        && dep.insert((target.id, VReg(j as u32)))
                    {
                        added = true;
                    }
                }
            }
            // An op that reads a dependent value produces a dependent value. A
            // terminator produces nothing, so it propagates nothing.
            for (oi, op) in b.ops.as_slice().iter().enumerate() {
                if matches!(
                    op,
                    Op::Jump { .. } | Op::Branch { .. } | Op::Return { .. }
                ) {
                    continue;
                }
                let result = VReg(np + oi as u32);
                if result_depends_on(op)
                    .iter()
                    .any(|w| dep.contains(&(b.id, *w)))
                    && dep.insert((b.id, result))
                {
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }
    // A store whose value is dependent is the miscompile.
    blocks
        .iter()
        .filter(|b| region.contains(&b.id))
        .any(|b| {
            b.ops.as_slice().iter().any(|op| match op {
                Op::StoreElem { value, .. } => dep.contains(&(b.id, *value)),
                _ => false,
            })
        })
}

/// Every VReg `op` names, as a flat list — the operand set
/// [`shift_op_vregs`] walks, collected rather than rewritten.
fn op_vregs(op: &Op) -> Vec<VReg> {
    let out = std::cell::RefCell::new(Vec::new());
    let mut o = op.clone();
    shift_op_vregs(&mut o, &|v: VReg| {
        out.borrow_mut().push(v);
        v
    });
    out.into_inner()
}

/// The operands whose dependency flows into `op`'s *result*.
///
/// A load is the one that matters: the element it reads does not depend on the
/// index it was read at, only on the array it was read from. Treating the
/// index as an input would make every loaded value depend on the induction
/// variable, which would refuse every map there is. A store and a bounds guard
/// produce no value at all, so they propagate nothing either.
fn result_depends_on(op: &Op) -> Vec<VReg> {
    match op {
        Op::LoadElem { object, .. } => vec![*object],
        Op::StoreElem { .. }
        | Op::GuardBounds { .. }
        | Op::Jump { .. }
        | Op::Branch { .. }
        | Op::Return { .. } => Vec::new(),
        _ => op_vregs(op),
    }
}

// ---------------------------------------------------------------------------
// Probe: what does the bridge see? (development aid, kept as a test)
// ---------------------------------------------------------------------------

/// Debug: why did recognition of block `h` fail? Returns the first reason.
#[cfg(any(test, feature = "dbg"))]
pub fn recognise_reason(func: &Function, h: usize) -> Option<String> {
    let n = func.blocks.len();
    let mut index: HashMap<BId, usize> = HashMap::with_capacity(n);
    for (i, b) in func.blocks.as_slice().iter().enumerate() {
        index.insert(b.id, i);
    }
    let header = &func.blocks[h];
    if header.params.is_empty() {
        return Some("header has no params".into());
    }
    let Some(Op::Branch { cond, then, else_, else_args, .. }) = header.ops.as_slice().last() else {
        return Some("header terminator is not a Branch".into());
    };
    let then_idx = *index.get(then)?;
    let exit = *index.get(else_)?;
    let mut preds: Vec<(usize, Vec<VReg>)> = Vec::new();
    for p in 0..func.blocks.len() {
        for (t, args) in out_edges(func, p, &index_placeholder()) {
            let _ = t;
            let _ = args;
        }
    }
    let _ = (then_idx, exit, cond, else_args, preds);
    Some("unused".into())
}

fn index_placeholder() -> HashMap<BId, usize> { HashMap::new() }


/// Renumber every VReg an op names.
///
/// The clone of the loop prepends one parameter — the `param` pointer — to
/// every block, so a block's parameters occupy `0..=np` and its ops start at
/// `np + 1`. Every original VReg therefore moves up by exactly one, uniformly,
/// which is what makes the clone mechanical: one renumbering, no exceptions.
fn shift_op_vregs(op: &mut Op, f: &impl Fn(VReg) -> VReg) {
    // One arm per variant that names a VReg, and no arm that a later arm also
    // matches: a `match` runs the first arm that fits, so an arm binding only
    // some of a variant's VReg fields would silently leave the rest untouched.
    match op {
        Op::I32Add { left, right, .. }
        | Op::I32Sub { left, right, .. }
        | Op::I32Mul { left, right, .. }
        | Op::I32Div { left, right }
        | Op::I32Mod { left, right }
        | Op::CheckedI32Add { left, right, .. }
        | Op::CheckedI32Sub { left, right, .. }
        | Op::CheckedI32Mul { left, right, .. }
        | Op::F64Add { left, right }
        | Op::F64Sub { left, right }
        | Op::F64Mul { left, right }
        | Op::F64Div { left, right }
        | Op::I32Eq { left, right }
        | Op::I32Ne { left, right }
        | Op::I32Lt { left, right }
        | Op::I32Le { left, right }
        | Op::I32Gt { left, right }
        | Op::I32Ge { left, right }
        | Op::F64Eq { left, right }
        | Op::F64Lt { left, right }
        | Op::F64Le { left, right }
        | Op::GuardBounds {
            index: left,
            length: right,
            ..
        } => {
            *left = f(*left);
            *right = f(*right);
        }
        Op::I32ToF64 { value }
        | Op::F64ToI32 { value }
        | Op::GuardType { value, .. }
        | Op::GuardShape { value, .. }
        | Op::GuardElemKind { value, .. }
        | Op::GuardNotNull { value, .. }
        | Op::GuardNotUndefined { value, .. }
        | Op::Print { value }
        | Op::PrintF64 { value }
        | Op::PrintStr { value }
        | Op::AllocArray { length: value, .. }
        | Op::ArrayLength { array: value }
        | Op::Return { value }
        | Op::OsrEntry { frame: value }
        | Op::OsrExit { frame: value }
        | Op::WithScopeGet { name: value }
        | Op::ProxyOwnKeys { proxy: value }
        | Op::ProxyIsExtensible { proxy: value } => {
            *value = f(*value);
        }
        Op::Load { object, .. } | Op::ProtoMutate { object } | Op::WithScopeEnter { object } => {
            *object = f(*object);
        }
        Op::Store { object, value, .. } => {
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
        Op::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            *cond = f(*cond);
            for a in then_args.iter_mut() {
                *a = f(*a);
            }
            for a in else_args.iter_mut() {
                *a = f(*a);
            }
        }
        Op::Jump { args, .. } => {
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }
        Op::Call { callee, args } | Op::TailCall { callee, args } => {
            *callee = f(*callee);
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }
        Op::ProxyCreate { target, handler } => {
            *target = f(*target);
            *handler = f(*handler);
        }
        Op::ProxyGet { proxy, key, receiver } => {
            *proxy = f(*proxy);
            *key = f(*key);
            *receiver = f(*receiver);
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
        Op::ProxyHas { proxy, key } | Op::ProxyDelete { proxy, key } => {
            *proxy = f(*proxy);
            *key = f(*key);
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
        Op::WithScopeSet { name, value } => {
            *name = f(*name);
            *value = f(*value);
        }
        _ => {}
    }
}

/// Synthesize the out-of-line body function for a plan.
///
/// The result is a function that runs the loop's *own* blocks over the chunk
/// it is handed:
///
/// ```text
///   body(chunk_lo, chunk_hi, param):        # rdi / rsi / rdx
///     entry:  inv_k = param[8k]             # the loop-invariant values
///             bound  = chunk_hi, or chunk_hi - 1 for an inclusive compare
///             jump header(param, bound, chunk_lo, inv_0, …)
///     header: <the loop's own compare, its bound operand now the `bound`
///              parameter>
///     …body…, update: <unchanged, back edge included>
///     exit:   return 0
/// ```
///
/// Every block of the loop is cloned with two extra parameters prepended — the
/// `param` pointer and the chunk's comparison bound — and every intra-loop
/// edge gains two arguments carrying them. Prepending rather than appending is
/// what keeps the clone mechanical: every original VReg moves up by exactly
/// two, so no reference has to be rewritten by hand. The header's comparison
/// reads the loop's upper bound; in the clone that operand becomes the chunk's
/// bound, so the same compare decides when *this chunk* is done. The entry edge
/// feeds the IV with `chunk_lo` instead of the loop's constant lower bound,
/// which is the other thing that makes the clone run the chunk rather than the
/// whole iteration space.
///
/// The parameter block carries *only* loop-invariant data — `[inv_0][inv_1]…`
/// — because the runtime helper hands every chunk the same block. Anything a
/// chunk needs for itself arrives in an argument register, exactly as the
/// vectorized body's does.
///
/// The clone is the loop, so every guard, every bounds check and every
/// out-of-bounds arm the lowering emitted is still there and still runs. That
/// is what makes the threaded path correct by construction rather than by a
/// second lowering: the only difference between the two versions is which
/// iterations each one executes.
pub fn synthesize_body(func: &Function, plan: &ParallelPlan, region: &mut crate::region::Region) -> Function {
    use crate::ir::types::Type;
    use crate::ssa::braun::{Block, FId};

    // The body's view of the plan: the flat body for a flattened nest, the
    // function the plan names for everything else. A flattened nest's clone is
    // the flat loop — the inner loop entered directly, with the outer IV pinned
    // — because that is the loop the plan's iteration space describes.
    let (func, header, exit, iv_slot, inv_slots, bound_op_idx, bound_operand, blocks) =
        match plan.flat.as_ref() {
            Some(f) => (
                f.func,
                f.header,
                f.exit,
                f.iv_slot,
                &f.invariant_slots,
                f.bound_op_idx,
                f.bound_operand,
                &f.loop_blocks,
            ),
            None => (
                func,
                plan.header,
                plan.exit,
                plan.iv_slot,
                &plan.invariant_slots,
                plan.bound_op_idx,
                plan.bound_operand,
                &plan.loop_blocks,
            ),
        };

    let n = func.blocks.len();
    let mut index: HashMap<BId, usize> = HashMap::with_capacity(n);
    for (i, b) in func.blocks.as_slice().iter().enumerate() {
        index.insert(b.id, i);
    }
    let header_idx = index[&header];
    let exit_idx = index[&exit];
    let n_params = func.blocks[header_idx].params.len();
    let n_inv = inv_slots.len();
    debug_assert_eq!(n_inv + 1, n_params);

    // The loop's blocks, in the function's order, and their fresh ids. The ids
    // sit well clear of the real blocks and of the backend's synthetic
    // label/trap blocks (`0x8000_0000` / `0x9000_0000`).
    let mut loop_idx: Vec<usize> = blocks
        .iter()
        .filter_map(|b| index.get(b).copied())
        .collect();
    loop_idx.sort_unstable();
    let entry_id = BId(0x7000_0000);
    let exit_clone_id = BId(0x7000_0001);
    let dead_id = BId(0x7000_0002);
    let mut new_id: HashMap<usize, BId> = HashMap::new();
    for (k, &bi) in loop_idx.iter().enumerate() {
        new_id.insert(bi, BId(0x7000_0010 + k as u32));
    }
    let header_clone = new_id[&header_idx];
    let in_loop = |bi: usize| new_id.contains_key(&bi);
    // Every original VReg moves up by two: the clone prepends the `param`
    // pointer and the chunk's upper bound to every block's parameters, so a
    // block's parameters occupy `0..np+2` and its ops start at `np + 2`.
    let shift = |v: VReg| VReg(v.0 + 2);

    // ---- the entry block -------------------------------------------------
    // params: [chunk_lo, chunk_hi, param] — the sysv64 argument registers.
    let mut entry = Block::new(entry_id, region);
    entry.params = vec![
        (VReg(0), Type::I32 { range: None }),
        (VReg(1), Type::I32 { range: None }),
        (VReg(2), Type::JxValue),
    ];
    for j in 0..n_inv {
        entry.add_op(Op::Load {
            object: VReg(2),
            offset: (8 * j) as u32,
            ty: Type::JxValue,
        });
    }
    // ---- the chunk's bound, in the comparison's own terms ----------------
    // The helper hands the body the chunk's *exclusive* upper bound, but the
    // loop's own comparison does not name an exclusive bound: `i < n` names
    // `n`, and `i <= n` names `n` as well while meaning `n + 1` exclusively.
    // So the value substituted for the comparison's bound operand is derived
    // here rather than passed through:
    //
    //   `iv < B`   →  B = chunk_hi            (the IV is the left operand)
    //   `iv <= B`  →  B = chunk_hi - 1
    //   `B < iv`   →  B = chunk_hi - 1
    //   `B <= iv`  →  B = chunk_hi - 1
    //
    // which is `chunk_hi` exactly when the comparison is a strict `<` with the
    // IV on the left, and `chunk_hi - 1` otherwise. Substituting the raw
    // exclusive upper into an inclusive comparison would run the chunk one
    // iteration past its last element — `i <= 11` over a 12-element array
    // would touch element 12.
    //
    // `bound_value == hi` holds exactly for a `<` comparison (a `<=` one names
    // `hi - 1`), and `bound_operand == 1` means the bound is the comparison's
    // right operand, so the IV is its left one. Together they pick out the one
    // case that needs no shift.
    let bound_shift: i64 = if plan.flat.is_some() {
        // The flat body's comparison names the flat space's own bound, which
        // `FlatPlan::bound_value` already carries in the comparison's terms.
        if plan.flat.as_ref().unwrap().bound_value == plan.hi && bound_operand == 1 {
            0
        } else {
            1
        }
    } else if plan.bound_value == plan.hi && plan.bound_operand == 1 {
        0
    } else {
        1
    };
    // The invariant loads occupy VReg(3)..VReg(3+n_inv), so the next two ops
    // take the two VRegs after them.
    let chunk_bound = if bound_shift == 0 {
        VReg(1)
    } else {
        let one = VReg(3 + n_inv as u32);
        entry.add_op(Op::ConstInt {
            value: 1,
            ty: Type::I32 { range: Some((1, 1)) },
        });
        entry.add_op(Op::I32Sub {
            left: VReg(1),
            right: one,
            ty: Type::I32 { range: None },
        });
        VReg(4 + n_inv as u32)
    };
    // The header's parameters are [IV, inv_0, …] in slot order with `param` and
    // the chunk's comparison bound prepended; the entry edge feeds them with
    // `chunk_lo` in the IV's slot and the loaded invariants in theirs.
    let mut entry_args: Vec<VReg> = Vec::with_capacity(n_params + 2);
    entry_args.push(VReg(2)); // param
    entry_args.push(chunk_bound);
    for k in 0..n_params {
        if k == iv_slot {
            entry_args.push(VReg(0));
        } else {
            let j = inv_slots.iter().position(|&s| s == k).unwrap_or(0);
            entry_args.push(VReg(3 + j as u32));
        }
    }
    entry.ops.push(Op::Jump {
        target: header_clone,
        args: entry_args,
    });
    entry.successors = vec![header_clone];

    // ---- the cloned loop blocks ------------------------------------------
    let mut blocks: Vec<Block> = Vec::with_capacity(loop_idx.len() + 3);
    blocks.push(entry);

    for &bi in &loop_idx {
        let src = &func.blocks[bi];
        let np = src.params.len();
        let mut nb = Block::new(new_id[&bi], region);
        nb.params = Vec::with_capacity(np + 2);
        nb.params.push((VReg(0), Type::JxValue)); // param
        nb.params.push((VReg(1), Type::I32 { range: None })); // the chunk's bound
        for (v, ty) in src.params.iter() {
            nb.params.push((shift(*v), ty.clone()));
        }
        for op in src.ops.as_slice() {
            let mut o = op.clone();
            shift_op_vregs(&mut o, &shift);
            nb.ops.push(o);
        }
        // The terminator: remap the targets and carry `param` and the chunk's
        // bound along every edge that stays inside the loop.
        let mut succ: Vec<BId> = Vec::new();
        if let Some(term) = nb.ops.as_mut_slice().last_mut() {
            let carried = [VReg(0), VReg(1)];
            match term {
                Op::Jump { target, args } => {
                    let ti = index.get(target).copied();
                    match ti {
                        Some(t) if in_loop(t) => {
                            *target = new_id[&t];
                            args.splice(0..0, carried);
                            succ.push(new_id[&t]);
                        }
                        Some(t) if t == exit_idx => {
                            // Only the header's exit edge reaches here (a
                            // `break` anywhere else is refused), and the exit
                            // clone takes no arguments.
                            *target = exit_clone_id;
                            args.clear();
                            succ.push(exit_clone_id);
                        }
                        _ => {
                            // An edge the liveness proof killed — the
                            // array-growth arm is the one that matters. It is
                            // never taken, so it is pointed at a block that
                            // traps: if the proof were ever wrong, the failure
                            // is loud rather than a silently wrong answer.
                            *target = dead_id;
                            args.clear();
                            succ.push(dead_id);
                        }
                    }
                }
                Op::Branch {
                    then,
                    then_args,
                    else_,
                    else_args,
                    ..
                } => {
                    let ti = index.get(then).copied();
                    let ei = index.get(else_).copied();
                    match ti {
                        Some(t) if in_loop(t) => {
                            *then = new_id[&t];
                            then_args.splice(0..0, carried);
                            succ.push(new_id[&t]);
                        }
                        Some(t) if t == exit_idx => {
                            *then = exit_clone_id;
                            then_args.clear();
                            succ.push(exit_clone_id);
                        }
                        _ => {
                            *then = dead_id;
                            then_args.clear();
                            succ.push(dead_id);
                        }
                    }
                    match ei {
                        Some(t) if in_loop(t) => {
                            *else_ = new_id[&t];
                            else_args.splice(0..0, carried);
                            succ.push(new_id[&t]);
                        }
                        Some(t) if t == exit_idx => {
                            *else_ = exit_clone_id;
                            else_args.clear();
                            succ.push(exit_clone_id);
                        }
                        _ => {
                            *else_ = dead_id;
                            else_args.clear();
                            succ.push(dead_id);
                        }
                    }
                }
                _ => {}
            }
        }
        nb.successors = succ;
        nb.loop_depth = 0;
        nb.loop_header = None;
        blocks.push(nb);
    }

    // ---- the bound rewrite ------------------------------------------------
    // The header's comparison reads the loop's upper bound. In the clone that
    // operand becomes the chunk's comparison bound — parameter 1, which the
    // entry edge and every intra-loop edge carry — so the same compare decides
    // when *this chunk* is done.
    //
    // Nothing is inserted and nothing is renumbered: the bound is already a
    // value in scope, so the rewrite is a single operand substitution. The op
    // that used to define the bound (a `ConstInt` or an `ArrayLength`) is left
    // in place and becomes dead — it is pure, its operands stay live, and
    // removing it would renumber every op after it.
    {
        let hb = blocks
            .iter_mut()
            .find(|b| b.id == header_clone)
            .expect("the header clone exists");
        let nops = hb.ops.len();
        if bound_op_idx < nops {
            let cmp = &mut hb.ops.as_mut_slice()[bound_op_idx];
            match cmp {
                Op::I32Lt { left, right }
                | Op::I32Le { left, right }
                | Op::I32Gt { left, right }
                | Op::I32Ge { left, right }
                | Op::I32Eq { left, right }
                | Op::I32Ne { left, right } => {
                    if bound_operand == 0 {
                        *left = VReg(1);
                    } else {
                        *right = VReg(1);
                    }
                }
                _ => {}
            }
        }
    }

    // ---- the exit, and the trap for a killed edge -------------------------
    let mut exit_clone = Block::new(exit_clone_id, region);
    exit_clone.add_op(Op::ConstInt {
        value: 0,
        ty: Type::I32 { range: Some((0, 0)) },
    });
    exit_clone.ops.push(Op::Return { value: VReg(0) });
    blocks.push(exit_clone);

    // A killed edge lands here. It is never taken — that is what the
    // in-bounds proof established — so this block exists to make a violated
    // proof fail the way every other failed guard does: a recorded trap id
    // and a clean unwind, never a signal.
    let mut dead = Block::new(dead_id, region);
    dead.add_op(Op::ConstInt {
        value: 0,
        ty: Type::I32 { range: Some((0, 0)) },
    });
    dead.add_op(Op::ConstInt {
        value: 0,
        ty: Type::I32 { range: Some((0, 0)) },
    });
    dead.ops.push(Op::GuardBounds {
        index: VReg(0),
        length: VReg(1),
        trap: crate::ssa::braun::TrapId(0x7000_0003),
    });
    blocks.push(dead);

    let mut arena = crate::ArenaVec::new(region);
    for b in blocks {
        arena.push(b);
    }

    Function {
        id: FId(0),
        name: format!("{}#spp{}", func.name, plan.header.0),
        params: Vec::new(),
        blocks: arena,
        entry: entry_id,
        effects: crate::ssa::braun::FunctionEffects::default(),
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

#[cfg(test)]
mod probe {
    use super::*;
    use crate::frontend;
    use crate::lower::AstLowerer;
    use crate::region::Region;

    /// Serializes the tests that flip `JX_SPP_NO_PREFILTER` (and so re-run
    /// the verdict pipeline both ways): the variable is read per call, so two
    /// of them must not overlap.
    static PREFILTER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// TEMP probe: how many plans does a source produce?
    #[test]
    fn temp_count_plans() {
        let src = "let a=[0.5,1.5,2.5,3.5]; \
                   for (let i=0;i<4;i=i+1) { a[i]=a[i]*0.5+0.25; } \
                   for (let i=0;i<4;i=i+1) { a[i]=a[i]*0.5+0.25; } \
                   for (let i=0;i<4;i=i+1) { a[i]=a[i]*0.5+0.25; } \
                   print(a[3]);";
        let cases = [
            ("lenbound-param", "function f(a) { for (let i=0;i<a.length;i=i+1) { a[i]=a[i]*2+1; } return a[3]; } let a=[1,2,3,4]; print(f(a));"),
            ("nbound-param", "function f(a,n) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*2+1; } return a[3]; } let a=[1,2,3,4]; print(f(a,4));"),
            ("two-base", "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i]*2+1; } return b[3]; } let a=[1,2,3,4]; let b=[0,0,0,0]; print(f(a,b,4));"),
            ("local-arr", "function f(n) { let a=[1,2,3,4]; for (let i=0;i<n;i=i+1) { a[i]=a[i]*2+1; } return a[3]; } print(f(4));"),
            ("const-still", "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { a[i]=a[i]*2+1; } print(a[3]);"),
            ("oob-read", "function f(a,n) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*2+1; } return a[3]; } let a=[1,2,3,4]; print(f(a,9));"),
        ];
        for (label, src) in cases {
            let (_r, funcs) = lowered(src);
            for f in &funcs {
                for a in analyse_function(f) {
                    eprintln!(
                        "TEMP {}: lo={} hi={} kind={:?} plan={} rt={} guards={:?} acc={:?}",
                        label,
                        a.shape.lo,
                        a.shape.hi,
                        a.verdict.kind,
                        a.plan.is_some(),
                        a.plan.as_ref().map(|p| p.rt_bound.is_some()).unwrap_or(false),
                        a.plan.as_ref().map(|p| p.guards.len()).unwrap_or(0),
                        a.shape.accesses,
                    );
                }
            }
        }
    }

    /// One recognised loop's classification, for the differential test.
    fn first_kind(src: &str) -> (spp::layer1::LoopKind, String, usize) {
        let (_r, funcs) = lowered(src);
        let mut out = Vec::new();
        for f in &funcs {
            for a in analyse_function(f) {
                out.push((a.verdict.kind.clone(), a.verdict.basis.clone(), a.verdict.certs));
            }
        }
        assert!(!out.is_empty(), "no loop recognised in `{}`", src);
        out.remove(0)
    }

    /// The pre-filter never disagrees with UDDP in either dangerous
    /// direction: a fast `Doall` must be a UDDP `Doall` (a wrong Doall would
    /// emit racy code), and a fast `Sequential` must not be a UDDP `Doall`
    /// (that would mean the "carried" proof was wrong and a real speedup was
    /// forfeited). Every fast shape's basis names the pre-filter; the
    /// ambiguous shape's basis names UDDP and carries certificates.
    #[test]
    fn the_prefilter_never_disagrees_with_uddp() {
        let _serial = PREFILTER_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());

        // (label, source, expect a fast path on the pre-filter run)
        let cases: &[(&str, &str, bool)] = &[
            (
                "distinct-bases copy",
                "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);",
                true,
            ),
            (
                "odometer",
                "let a=[1,2,3,4,5]; for (let i=1;i<5;i=i+1) { a[i]=a[i-1]+1; } print(a[4]);",
                true,
            ),
            (
                "overlapping windows",
                "let a=[0,1,2,3,4,5,6,7]; for (let i=0;i<4;i=i+1) { a[i]=a[i+2]+1; } print(a[3]);",
                true,
            ),
            (
                "disjoint windows",
                "let a=[0,1,2,3,4,5,6,7,8,9,10,11]; for (let i=0;i<6;i=i+1) { a[i]=a[i+6]; } print(a[5]);",
                true,
            ),
            (
                "ambiguous coefficients",
                "let a=[0,1,2,3,4,5,6,7,8,9]; for (let i=0;i<5;i=i+1) { a[i]=a[2*i]+1; } print(a[4]);",
                false,
            ),
            (
                "depth-2 row-major map",
                "let a=[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]; \
                 for (let i=0;i<4;i=i+1) { for (let j=0;j<4;j=j+1) { a[i*4+j]=b[i*4+j]; } } print(a[15]);",
                true,
            ),
        ];

        for (label, src, fast) in cases {
            // Pre-filter on: the fast shapes are decided locally.
            std::env::remove_var("JX_SPP_NO_PREFILTER");
            let (kind_fast, basis_fast, certs_fast) = first_kind(src);
            if *fast {
                assert!(
                    basis_fast.starts_with("prefilter:"),
                    "{}: expected a pre-filter basis, got `{}`",
                    label,
                    basis_fast
                );
                assert_eq!(certs_fast, 0, "{}: a fast verdict carries no certificates", label);
            } else {
                assert_eq!(basis_fast, "uddp", "{}: expected UDDP", label);
                assert!(certs_fast > 0, "{}: UDDP produced no certificates", label);
            }

            // Pre-filter off: the same shape through the full pipeline.
            std::env::set_var("JX_SPP_NO_PREFILTER", "1");
            let (kind_uddp, _basis_uddp, _certs_uddp) = first_kind(src);
            std::env::remove_var("JX_SPP_NO_PREFILTER");

            use spp::layer1::LoopKind::*;
            assert!(
                !matches!(kind_fast, Doall) || matches!(kind_uddp, Doall),
                "{}: the pre-filter said Doall but UDDP said {:?} — a wrong Doall is unsound",
                label,
                kind_uddp
            );
            assert!(
                !matches!(kind_fast, Sequential) || !matches!(kind_uddp, Doall),
                "{}: the pre-filter said Sequential but UDDP said Doall — the carried proof is wrong",
                label
            );
        }

        // The shape that exposed the artifact IR's self-pair blind spot:
        // `a[i+j]` over a 2x2 box writes `a[1]` from both `(0,1)` and `(1,0)`
        // — a WAW no access-pair analysis can see (an access is never paired
        // with itself). The depth-2 recognizer must refuse the nest outright,
        // exactly as it refuses mixed-dimension and constant-index accesses.
        let noninjective = "let a=[0,0,0,0]; let b=[1,2,3,4]; \
             for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { a[i+j]=b[i+j]; } } print(a[2]);";
        let (_r, funcs) = lowered(noninjective);
        assert!(
            funcs.iter().all(|f| analyse_function(f).is_empty()),
            "a nest with a non-injective write form must map to nothing"
        );
    }

    fn lowered(src: &str) -> (Region, Vec<Function>) {
        let program = frontend::parse(src).expect("parse");
        let mut region = Region::new();
        let lowered = AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        (region, lowered.functions)
    }

    /// A short, stable name for an op — enough to read the shape of the
    /// synthesized body.
    fn fmt_op(op: &Op) -> String {
        use Op::*;
        match op {
            ConstInt { value, .. } => format!("const {}", value),
            I32Add { left, right, .. } => format!("i32add %{}, %{}", left.0, right.0),
            I32Mul { left, right, .. } => format!("i32mul %{}, %{}", left.0, right.0),
            CheckedI32Add { left, right, trap } => {
                format!("cadd %{}, %{} t{}", left.0, right.0, trap.0)
            }
            CheckedI32Mul { left, right, trap } => {
                format!("cmul %{}, %{} t{}", left.0, right.0, trap.0)
            }
            I32Lt { left, right } => format!("i32lt %{}, %{}", left.0, right.0),
            I32Ge { left, right } => format!("i32ge %{}, %{}", left.0, right.0),
            I32Ne { left, right } => format!("i32ne %{}, %{}", left.0, right.0),
            LoadElem { object, index, offset, .. } => {
                format!("loadelem %{}[%{}]+{}", object.0, index.0, offset)
            }
            StoreElem { object, index, offset, value, .. } => {
                format!("storeelem %{}[%{}]+{} = %{}", object.0, index.0, offset, value.0)
            }
            Load { object, offset, .. } => format!("load %{}+{}", object.0, offset),
            ArrayLength { array } => format!("arraylen %{}", array.0),
            AllocArray { length, .. } => format!("allocarray len=%{}", length.0),
            GuardBounds { index, length, trap } => {
                format!("gbounds %{} < %{} t{}", index.0, length.0, trap.0)
            }
            Branch { cond, then, then_args, else_, else_args, .. } => format!(
                "branch %{} then {}({:?}) else {}({:?})",
                cond.0,
                then.0,
                then_args.iter().map(|v| v.0).collect::<Vec<_>>(),
                else_.0,
                else_args.iter().map(|v| v.0).collect::<Vec<_>>()
            ),
            Jump { target, args } => format!(
                "jump {}({:?})",
                target.0,
                args.iter().map(|v| v.0).collect::<Vec<_>>()
            ),
            Return { value } => format!("return %{}", value.0),
            other => format!("{:?}", other)
                .split_whitespace()
                .next()
                .unwrap_or("?")
                .to_string(),
        }
    }

    /// The shape of every recognised loop, for the report and for the
    /// shape-by-shape assertions in `tests/spp_bridge.rs`.
    #[test]
    fn probe_shapes() {
        let cases = [
            ("copy", "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);"),
            ("map", "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*2+1; } print(b[3]);"),
            ("self", "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { a[i]=a[i]*2; } print(a[3]);"),
            ("carried", "let a=[1,2,3,4]; for (let i=1;i<4;i=i+1) { a[i]=a[i-1]+1; } print(a[3]);"),
            ("reduce", "let a=[1,2,3,4]; let s=0; for (let i=0;i<4;i=i+1) { s=s+a[i]; } print(s);"),
            ("offset", "let a=[1,2,3,4,5,6]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i+1]; } print(b[3]);"),
            ("stride", "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i*2]; } print(b[3]);"),
            ("le", "let a=[1,2,3,4,5]; let b=[0,0,0,0,0]; for (let i=0;i<=4;i=i+1) { b[i]=a[i]; } print(b[4]);"),
            ("varbound", "let n=4; let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<n;i=i+1) { b[i]=a[i]; } print(b[3]);"),
            ("lenbound", "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } print(b[3]);"),
            ("param", "function f(a,b) { for (let i=0;i<4;i=i+1) { b[i]=a[i]; } return b[3]; } let a=[1,2,3,4]; let b=[0,0,0,0]; print(f(a,b));"),
            ("call", "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=g(a[i]); } print(b[3]); function g(x){return x*2;}"),
            ("printbody", "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { print(a[i]); }"),
            ("breakbody", "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { if (a[i]==2) { break; } b[i]=a[i]; } print(b[3]);"),
            ("grow", "let a=[]; for (let i=0;i<4;i=i+1) { a.push(i*2); } print(a[3]);"),
            ("nested", "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { b[i*2+j]=a[i*2+j]; } } print(b[3]);"),
            ("constwrite", "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[0]=a[i]; } print(b[0]);"),
        ];
        for (name, src) in cases {
            let (_r, funcs) = lowered(src);
            for f in &funcs {
                for a in analyse_function(f) {
                    eprintln!(
                        "{}: lo={} hi={} step={} op={:?} accesses={:?} kind={:?} certs={} parallel_kinds={} plan={}",
                        name,
                        a.shape.lo,
                        a.shape.hi,
                        a.shape.step,
                        a.shape.bound_op,
                        a.shape.accesses,
                        a.verdict.kind,
                        a.verdict.certs,
                        a.verdict.sound_kinds.len(),
                        a.plan.is_some(),
                    );
                }
            }
        }
    }

    /// The synthesized body function is the loop: same blocks, same guards,
    /// two extra parameters carrying the chunk's bounds, and the loop's own
    /// comparison now reading the chunk's upper bound.
    #[test]
    fn the_body_function_is_the_loop() {
        let src = "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; \
                   for (let i=0;i<8;i=i+1) { b[i]=a[i]*2+1; } print(b[7]);";
        let (_r, funcs) = lowered(src);
        let analysed = analyse_function(&funcs[0]);
        assert_eq!(analysed.len(), 1);
        let plan = analysed[0].plan.as_ref().expect("the map loop gets a plan");

        let mut region = Region::new();
        let body = synthesize_body(&funcs[0], plan, &mut region);

        // The entry block takes the three sysv64 arguments and loads the
        // invariants out of a block that holds nothing else.
        let entry = &body.blocks[0];
        assert_eq!(entry.params.len(), 3, "chunk_lo, chunk_hi, param");
        assert!(matches!(entry.ops[0], Op::Load { offset: 0, .. }));
        assert!(matches!(entry.ops[1], Op::Load { offset: 8, .. }));
        // Its terminator feeds the header `param`, the chunk's bound,
        // `chunk_lo`, then the invariants — the header's own parameters with
        // the two chunk values prepended.
        let Op::Jump { args, target } = entry.ops.as_slice().last().unwrap() else {
            panic!("the entry block must jump to the header");
        };
        assert_eq!(args.len(), plan.invariant_slots.len() + 3);
        assert_eq!(args[0].0, 2, "the parameter pointer comes first");
        assert_eq!(args[1].0, 1, "then the chunk's bound");
        assert_eq!(args[2].0, 0, "then the chunk's lower bound");

        // The header clone is the block the entry jumps to. Its comparison
        // reads the chunk's bound — parameter 1, not a load out of the shared
        // block. (2026-10-24: the ABI change. The bound used to be a load of
        // `param[8]`, which the runtime helper fills once with the *whole*
        // range's bound and shares between every chunk it spawns, so a
        // threaded clone ran each chunk over `[chunk_lo, whole_bound)`.)
        let header = body
            .blocks
            .as_slice()
            .iter()
            .find(|b| b.id == *target)
            .expect("the entry block jumps at the header clone");
        assert_eq!(
            header.params.len(),
            plan.invariant_slots.len() + 3,
            "param, the chunk's bound, then the loop's own parameters"
        );
        let Op::I32Lt { left, right } = &header.ops.as_slice()[plan.bound_op_idx] else {
            panic!("the header's comparison is an i32lt");
        };
        assert!(
            *left == VReg(1) || *right == VReg(1),
            "the comparison does not read the chunk's bound argument"
        );
        // And no op in the clone loads the bound out of the parameter block:
        // the block carries loop-invariant data only.
        for b in body.blocks.as_slice() {
            for (oi, op) in b.ops.as_slice().iter().enumerate() {
                if let Op::Load { offset, .. } = op {
                    let is_invariant = (*offset as usize) < 8 * plan.invariant_slots.len();
                    assert!(
                        is_invariant,
                        "block {} op {} loads param[{}], which is past the \
                         invariant data — the chunk's bounds must arrive as \
                         arguments",
                        b.id.0,
                        oi,
                        offset
                    );
                }
            }
        }

        // Every block of the loop is there, plus the entry, the exit and the
        // trap for a killed edge.
        assert_eq!(body.blocks.len(), plan.loop_blocks.len() + 3);
        // And the exit is a plain return.
        let last = &body.blocks[body.blocks.len() - 2];
        assert!(matches!(last.ops.as_slice().last(), Some(Op::Return { .. })));
    }

    /// An inclusive bound names `bound_value`, not the exclusive upper — so the
    /// clone must derive `chunk_hi - 1` for it.
    ///
    /// `i <= 11` over a 12-element array names `11` and means `[0, 12)`. The
    /// runtime helper hands the body the chunk's *exclusive* upper, so feeding
    /// that straight into the `i32le` would run the chunk one iteration past
    /// its last element and touch element 12 — which the lowering's own bounds
    /// guard catches, as a trap rather than a wrong answer. The entry block
    /// therefore subtracts one, and the comparison keeps its `i32le`.
    #[test]
    fn an_inclusive_bound_is_derived_not_substituted() {
        let src = "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; \
                   for (let i=0;i<=7;i=i+1) { b[i]=a[i]*2+1; } print(b[7]);";
        let (_r, funcs) = lowered(src);
        let analysed = analyse_function(&funcs[0]);
        assert_eq!(analysed.len(), 1);
        let plan = analysed[0].plan.as_ref().expect("the map loop gets a plan");
        assert_eq!(plan.bound_value, 7, "the comparison names 7, not 8");
        assert_eq!(plan.hi, 8, "the iteration space is [0, 8)");

        let mut region = Region::new();
        let body = synthesize_body(&funcs[0], plan, &mut region);
        let entry = &body.blocks[0];
        // The entry block derives the bound: a `1` and a subtraction off
        // `chunk_hi`, after the invariant loads.
        let n_inv = plan.invariant_slots.len();
        assert!(
            matches!(entry.ops[n_inv], Op::ConstInt { value: 1, .. }),
            "the entry block materialises the one it subtracts"
        );
        let Op::I32Sub { left, .. } = &entry.ops[n_inv + 1] else {
            panic!("the entry block subtracts one from chunk_hi");
        };
        assert_eq!(left.0, 1, "the subtraction reads chunk_hi");
        // And the header's comparison is still an `i32le` reading that derived
        // value, not the raw exclusive upper.
        let Op::Jump { args, target } = entry.ops.as_slice().last().unwrap() else {
            panic!("the entry block must jump to the header");
        };
        assert_eq!(args[1].0, 4 + n_inv as u32, "the derived bound is threaded");
        let header = body
            .blocks
            .as_slice()
            .iter()
            .find(|b| b.id == *target)
            .expect("the entry block jumps at the header clone");
        let Op::I32Le { left, right } = &header.ops.as_slice()[plan.bound_op_idx] else {
            panic!("the header's comparison is an i32le");
        };
        assert!(
            *left == VReg(1) || *right == VReg(1),
            "the comparison does not read the chunk's derived bound"
        );
    }

    /// A killed edge — the array-growth arm — lands on a block that traps
    /// rather than on a block that does not exist.
    #[test]
    fn a_killed_edge_lands_on_a_trap() {
        let src = "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);";
        let (_r, funcs) = lowered(src);
        let analysed = analyse_function(&funcs[0]);
        let plan = analysed[0].plan.as_ref().expect("the copy loop gets a plan");
        let mut region = Region::new();
        let body = synthesize_body(&funcs[0], plan, &mut region);
        // No block may name a target that is not one of the body's blocks.
        let ids: std::collections::HashSet<u32> =
            body.blocks.as_slice().iter().map(|b| b.id.0).collect();
        for b in body.blocks.as_slice() {
            for s in &b.successors {
                assert!(ids.contains(&s.0), "block {} names unknown target {}", b.id.0, s.0);
            }
        }
    }


}
