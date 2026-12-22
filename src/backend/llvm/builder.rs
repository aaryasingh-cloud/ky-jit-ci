//! JX-MSSA → LLVM IR Builder
//!
//! Lowers JX-MSSA machine ops to LLVM IR. Each MOp maps to a sequence of
//! LLVM instructions. The builder maintains a value map from MValueId to
//! LLVM values and a block map from MBlockId to LLVM basic blocks.

use crate::backend::mssa::{
    MssaFunction, MOp, MType, RegClass, MValueId, MInstId, MBlockId, MInst, SpillSlot,
    Safepoint, ContinuationLink, UnwindInfo, Relocation, MachineLoc, LocKind,
    FuncId, ConstImm, CmpOp, FCmpOp, BinOp,
};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use inkwell::{
    context::Context,
    module::{Module, Linkage},
    builder::Builder,
    basic_block::BasicBlock,
    values::*,
    types::*,
    AddressSpace,
    targets::{TargetMachine, Target, InitializationConfig, RelocMode, CodeModel},
};
use std::collections::{HashMap, BTreeMap, HashSet};

/// Reserved trap id: a generic runtime helper returned `JX_RT_THROWN` and the
/// compiling unit carries no exceptional edge for it. Compiler-issued trap ids
/// are small, so this can never collide with a real one. Trapping deopts to
/// the generic path, which re-executes the operation with full semantics —
/// a defined fallback, never a wrong answer.
///
/// Public so a test can assert the *exact* id a declined helper traps with,
/// rather than accepting "some trap happened".
pub const HELPER_THROWN_TRAP_ID: u64 = u64::MAX;

/// LLVM module wrapper with target machine for code emission.
pub struct LlvmModule<'ctx> {
    pub module: Module<'ctx>,
    pub target_machine: TargetMachine,
}

/// C4: final machine map at one safepoint — every live logical value paired
/// with the LLVM (machine) value that holds it at that point.
#[derive(Debug, Clone)]
pub struct SafepointMachineMap<'ctx> {
    pub safepoint: MInstId,
    pub block: MBlockId,
    pub entries: Vec<(MValueId, BasicValueEnum<'ctx>)>,
}

/// One runtime-helper buffer the lowering hoisted out of a loop body into
/// the entry block.
///
/// An `alloca` in a loop body executes once per iteration, so the frame
/// grows without bound; moving it to the entry block makes one storage
/// instance serve every iteration. That is only sound when no iteration can
/// tell the difference, and [`LlvmBuilder::verify_hoisted_allocas`] re-proves
/// every property the move rests on against the emitted IR. This record is
/// what that proof checks: the buffer, plus the block the call site sits in —
/// the block whose iteration owns every use of the buffer.
struct HoistedBuffer<'ctx> {
    /// The `alloca` instruction, now sitting in the entry block.
    alloca: InstructionValue<'ctx>,
    /// The block the helper call sits in — the block the buffer would have
    /// been allocated in had it not been hoisted.
    origin: BasicBlock<'ctx>,
    /// The declared runtime helper the buffer is handed to. The one place
    /// the pointer legitimately leaves this frame is that call, under the
    /// caller-owned-scratch ABI; pinning the callee is what lets the proof
    /// reject any other recipient.
    callee: FunctionValue<'ctx>,
}

/// A literal buffer folded into one static read-only image.
///
/// The Metal scalar bridge admits a packed-double array literal as a private
/// stack buffer: `Alloc { count }` followed by one constant `Store` per
/// element, then element reads through `Gep` + `Load`. For a long literal
/// that is `count` store instructions in the entry block, which costs real
/// compile time and object size for no information — every element is known
/// here. The fold replaces the whole run with a single module-level constant
/// global and points the buffer's uses at it.
#[derive(Debug, Clone)]
struct LiteralFold {
    /// Element machine type of the image.
    elem_ty: MType,
    /// Number of elements (the image length).
    count: u32,
    /// The constant elements, in order, exactly as the folded stores wrote
    /// them. Kept as [`ConstImm`] so the image is built from the same
    /// bit-exact constants the stores held (NaN payloads included).
    elems: Vec<ConstImm>,
    /// Instruction ids of the constant stores consumed by the fold.
    stores: Vec<MInstId>,
    /// Later numeric stores require writable per-invocation backing.
    fresh_copy: bool,
}

/// Exact outcome of the buffer non-escape analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiteralUseKind {
    ReadOnly,
    PrivateMutable,
}

/// Minimum element count for a literal buffer to be folded into a static
/// image. Below this the per-element stores are cheaper than the image's
/// relocation and load traffic, so the pattern is left alone.
const LITERAL_FOLD_MIN_ELEMS: u32 = 16;

/// Largest byte count a single `alloca` may request.
///
/// The bound that actually protects the stack is the *frame* total
/// ([`MAX_NATIVE_FRAME_ALLOCA_BYTES`]); this per-allocation cap is the first
/// line and rejects one absurd request before any accounting runs. It is the
/// byte form of the existing `MAX_STACK_BUF_ELEMS = 8192` precedent
/// (`src/bin/jx/llvm_entry.rs`) at that precedent's widest element type
/// (`f64`), so no buffer the producer could already ask for is newly refused
/// here.
pub const MAX_NATIVE_ALLOCA_BYTES: u64 = 64 * 1024;

/// Hard cap on the total `alloca` bytes one native frame may carry.
///
/// Every `alloca` this backend emits is counted — entry-block buffers, the
/// runtime-helper argument block and its variadic tail, the VM-transfer spill
/// array, and any non-entry buffer — so the cap bounds the frame as a whole
/// rather than one site. Four per-allocation caps: a function carrying more
/// than that is pathological, and native code must never grow the stack by an
/// amount the caller cannot predict. A frame that would exceed it declines;
/// the generic path is always available.
pub const MAX_NATIVE_FRAME_ALLOCA_BYTES: u64 = 256 * 1024;

/// Alignment every `alloca` this backend emits carries.
///
/// The buffers hold machine words (`i64` words/tags, `f64`/`i64` elements) or
/// the 136-byte helper block, so 8 is the natural alignment of the widest
/// element and over-aligning a narrower one costs nothing but a few bytes of
/// padding. It is set explicitly rather than inherited, because the default
/// alignment LLVM picks for an `[N x i8]` string buffer is 1 and a later
/// `i64` access through it would then be under-aligned.
const NATIVE_ALLOCA_ALIGNMENT: u32 = 8;

/// Reserved synthetic root id for a runtime-helper call's argument block.
///
/// No PC-SSA value owns the block — the lowering allocates it — so the
/// safepoint's machine map records it under an id no value can take. The top
/// of the id space is reserved for exactly this.
const HELPER_BLOCK_ROOT: MValueId = MValueId(u32::MAX);

/// Reserved synthetic root id for a variadic runtime-helper call's tail
/// buffer.
///
/// Same reasoning as [`HELPER_BLOCK_ROOT`], one below it: the buffer is a
/// second frame allocation the collector must be able to find, and it is not
/// a PC-SSA value either.
const HELPER_TAIL_ROOT: MValueId = MValueId(u32::MAX - 1);

pub struct LlvmBuilder<'ctx> {
    context: &'ctx Context,
    module: Module<'ctx>,
    builder: Builder<'ctx>,
    value_map: HashMap<MValueId, BasicValueEnum<'ctx>>,
    block_map: HashMap<MBlockId, BasicBlock<'ctx>>,
    /// Tail block per MSSA block: the LLVM sub-block that holds the block's
    /// terminator — its real predecessor to successors — after any
    /// helper-call or guard split. Initialised to the mapped block; a split
    /// repoints it to the continuation block. Φ incoming operands and
    /// terminator placement must name this, not `block_map`, or the emitted
    /// IR fails verification ("PHI node entries do not match predecessors",
    /// "Instruction does not dominate all uses").
    tail_block: HashMap<MBlockId, BasicBlock<'ctx>>,
    func_type: Option<FunctionType<'ctx>>,
    current_func: Option<FunctionValue<'ctx>>,
    spill_slots: HashMap<MValueId, SpillSlot>,
    frame_base: Option<PointerValue<'ctx>>,
    frame_size: u32,
    /// Total bytes of `alloca` storage accounted into the frame currently
    /// being lowered.
    ///
    /// [`Self::compute_frame_layout`] runs before any instruction is lowered,
    /// so it cannot see the buffers; this is filled in afterwards by
    /// [`Self::account_frame_allocas`] and folded into [`Self::frame_size`].
    /// It is what makes a non-entry alloca a *frame* allocation rather than an
    /// unbounded stack growth: the sum is bounded by
    /// [`MAX_NATIVE_FRAME_ALLOCA_BYTES`] and published for the packager and
    /// the tests through [`Self::native_frame_alloca_bytes`].
    frame_alloca_bytes: u64,
    next_spill_offset: i32,
    /// Φ nodes created in pass 1, awaiting their incoming operands (pass 3).
    pending_phis: Vec<(MInstId, PhiValue<'ctx>)>,
    /// C4: machine maps captured at each safepoint, in order.
    pub safepoint_maps: Vec<SafepointMachineMap<'ctx>>,
    /// Number of leading entries of [`Self::safepoint_maps`] that belong to the
    /// ENTRY function of a multi-function image. Companions append their own
    /// maps after these; the entry-facing consumers
    /// ([`Self::verify_machine_map_coverage`], [`Self::native_stack_maps`])
    /// only ever see the first `entry_safepoint_count`, so a companion's
    /// safepoint can never fail the entry's coverage check with
    /// "safepoint not in function".
    entry_safepoint_count: usize,
    /// Entry-block id of the function currently being lowered. A
    /// `MOp::DirectCall { func: 0 }` names the entry function, so the builder
    /// resolves key `0` against this id.
    entry_key: u32,
    /// Literal-buffer folds planned for the function currently being lowered:
    /// alloc value → the static image that replaces it.
    literal_folds: HashMap<MValueId, LiteralFold>,
    /// Store instructions consumed by a literal fold; skipped when lowering.
    folded_stores: HashSet<MInstId>,
    /// Monotonic counter for folded-image global names. A multi-function
    /// image lowers several bodies through one module, and two folded images
    /// sharing a name would silently merge into one global.
    fold_global_seq: u32,
    /// Minimum element count for a literal buffer to fold into a static
    /// image. Below it, per-element stores are cheaper than the image's
    /// relocation and load traffic. Defaults to
    /// [`LITERAL_FOLD_MIN_ELEMS`]; raising it to `usize::MAX` disables the
    /// fold, which is how the M4 measurement harness records the "before"
    /// column (compile time and object size without the fold) against the
    /// same MSSA input.
    pub literal_fold_min_elems: usize,
    /// C4 exit state records for the exits this function transfers to the VM.
    ///
    /// Keyed by the MSSA instruction that leaves native code. An exit with no
    /// entry keeps its generic runtime trap, which is always correct — it just
    /// is not a transfer. The records are supplied by the producer
    /// ([`crate::backend::metal_dispatch`]) before lowering, because only the
    /// producer knows which bytecode module and heap the image is compiled
    /// against; the builder cannot invent that identity.
    transfer_records: HashMap<MInstId, crate::backend::llvm::gc::TransferRecord>,
    /// Guarded-overflow folds planned for the function currently being lowered.
    ///
    /// The Metal scalar bridge admits an `i32` add/sub/mul it cannot prove
    /// overflow-free by emitting the exact `i64` result, a branchless in-range
    /// test over it, and a `Guard` whose failure is a native exit. That recipe
    /// is `llvm.sadd.with.overflow.i32` (and its `ssub`/`smul` twins) spelled
    /// out longhand — the `i64` sum, `sum + 2^31`, two logical shifts by 63
    /// and a multiply. Recognising the shape lets the target emit one
    /// flag-setting intrinsic instead of six instructions, which is the form
    /// the C2 guard recipe asks for.
    overflow_folds: Vec<OverflowFold>,
    /// Instructions consumed by an overflow fold; skipped when lowering.
    folded_overflow: HashSet<MInstId>,
    /// The `ok` word each overflow fold's intrinsic produced, keyed by the
    /// `sum` instruction it belongs to. The guard that consumes the recipe
    /// reads its condition from here rather than from the (now removed)
    /// longhand multiply.
    overflow_ok: HashMap<MInstId, BasicValueEnum<'ctx>>,
    /// MSSA blocks of the function currently being lowered that sit on a
    /// cycle (can reach themselves over the MSSA CFG).
    ///
    /// An `alloca` emitted in one of them executes once per iteration and
    /// grows the frame without bound, which is what
    /// [`Self::ensure_bounded_native_stack`] declines. The runtime-helper
    /// lowering instead *hoists* its buffers out of such a block into the
    /// entry block when [`Self::verify_hoisted_allocas`] can prove the move
    /// sound; this set is the emission-time half of that decision.
    cyclic_mssa_blocks: HashSet<MBlockId>,
    /// Whether any MSSA edge targets the entry block of the function
    /// currently being lowered.
    ///
    /// A re-entered entry cannot host a hoisted buffer: even the 8-byte
    /// `frame_base` alloca would grow once per iteration there, so the hoist
    /// declines and the guard's entry rule decides.
    entry_reentered: bool,
    /// The entry LLVM block of the function currently being lowered — where
    /// a hoisted runtime-helper buffer is placed.
    entry_llvm_block: Option<BasicBlock<'ctx>>,
    /// Runtime-helper buffers hoisted out of a loop body into the entry
    /// block, recorded for the post-emission proof
    /// ([`Self::verify_hoisted_allocas`]). Empty for a function with no
    /// helper call inside a cycle, which is the common case.
    hoisted_buffers: Vec<HoistedBuffer<'ctx>>,
    /// C4 transfer-availability index for the function currently being lowered.
    ///
    /// Built once per function, and only when the image carries transfer
    /// records at all: a function with no exit to transfer pays nothing. It
    /// answers the one question the producer's exit state map cannot — whether
    /// a value the record names has a machine value *at the exit block* this
    /// backend emitted. See [`TransferAvailability`].
    transfer_avail: Option<TransferAvailability>,
}

/// Per-function index deciding whether a recorded exit value can be spilled
/// at the exit block the LLVM lowering actually emitted.
///
/// The producer builds an exit state map from MSSA-level liveness at the exit
/// instruction. That liveness is correct for the MSSA program, but the backend
/// does not lower a guard's fail edge as an MSSA edge: it splits the block, so
/// the fail path leaves from a fresh block whose only predecessor is the
/// pre-split prefix. A value the record names that is defined in a block not
/// dominating that prefix — a loop-carried value live on the *pass* path, say —
/// has no machine value on the fail path. Naming it anyway emits IR the
/// verifier rejects ("Instruction does not dominate all uses"), or, when its
/// defining block has not been lowered yet, no machine value at all.
///
/// The index answers availability from the MSSA CFG, which is fully known
/// before lowering: a value is available at an exit in block `K` at index
/// `idx` iff its defining block dominates `K`, or it is defined in `K` itself
/// before `idx`. Dominance is computed over an MSSA CFG whose edge set is a
/// *superset* of the lowered LLVM CFG's inter-block edges (exceptional edges
/// included, and every block split only subdivides an existing edge), so
/// "dominates at MSSA level" implies the emitted LLVM value dominates the exit
/// block — accepting here can never emit a use the verifier would reject.
struct TransferAvailability {
    /// Immediate dominator per MSSA block; the entry maps to itself and an
    /// unreachable block has no entry.
    idom: HashMap<MBlockId, MBlockId>,
    /// Every instruction's `(block, index in block)`.
    inst_loc: HashMap<MInstId, (MBlockId, u32)>,
    /// Every value's defining `(block, index in block)`. A value's id is its
    /// defining instruction's id, the builder's own convention.
    value_def: HashMap<MValueId, (MBlockId, u32)>,
    /// Function parameters: available in every block of the function.
    params: HashSet<MValueId>,
    /// The dominator fixpoint hit its iteration bound. Every non-parameter
    /// value then reads as unavailable: a half-converged map could answer
    /// "dominates" for a block that does not, which would emit exactly the
    /// invalid IR this index exists to prevent.
    degenerate: bool,
}

impl TransferAvailability {
    /// Build the index for one MSSA function.
    fn build(mssa: &MssaFunction) -> Self {
        let mut inst_loc: HashMap<MInstId, (MBlockId, u32)> = HashMap::new();
        let mut value_def: HashMap<MValueId, (MBlockId, u32)> = HashMap::new();
        for (&block, insts) in &mssa.blocks {
            for (idx, &inst_id) in insts.iter().enumerate() {
                inst_loc.insert(inst_id, (block, idx as u32));
                value_def.insert(MValueId(inst_id.0), (block, idx as u32));
            }
        }
        let params: HashSet<MValueId> = mssa.params.iter().map(|(v, _)| *v).collect();

        // MSSA CFG edges. A superset of the lowered LLVM inter-block edges on
        // purpose: `TryEnter` names its exceptional targets here, while the
        // LLVM lowering branches only to the body, and a block split only
        // subdivides an edge that is already counted. More edges means fewer
        // MSSA dominators, so an availability answer of "yes" is always backed
        // by real LLVM dominance.
        let mut succs: HashMap<MBlockId, Vec<MBlockId>> = HashMap::new();
        let mut preds: HashMap<MBlockId, Vec<MBlockId>> = HashMap::new();
        for (&block, insts) in &mssa.blocks {
            let mut edges: Vec<MBlockId> = Vec::new();
            if let Some(&last) = insts.last() {
                match mssa.insts.get(&last).map(|i| &i.op) {
                    Some(MOp::Jump { target }) => edges.push(*target),
                    Some(MOp::Br { then, els, .. }) => {
                        edges.push(*then);
                        edges.push(*els);
                    }
                    Some(MOp::Switch { cases, default, .. }) => {
                        edges.push(*default);
                        edges.extend(cases.iter().map(|(_, b)| *b));
                    }
                    Some(MOp::TryEnter { body, catch, finally }) => {
                        edges.push(*body);
                        edges.push(*catch);
                        if let Some(f) = finally {
                            edges.push(*f);
                        }
                    }
                    _ => {}
                }
            }
            for &t in &edges {
                preds.entry(t).or_default().push(block);
            }
            succs.insert(block, edges);
        }

        // Reverse postorder from the entry (iterative DFS).
        let mut rpo: Vec<MBlockId> = Vec::new();
        let mut seen: HashSet<MBlockId> = HashSet::new();
        let mut stack: Vec<(MBlockId, bool)> = vec![(mssa.entry, false)];
        while let Some((b, done)) = stack.pop() {
            if done {
                rpo.push(b);
                continue;
            }
            if !seen.insert(b) {
                continue;
            }
            stack.push((b, true));
            for &s in succs.get(&b).into_iter().flatten() {
                if !seen.contains(&s) {
                    stack.push((s, false));
                }
            }
        }
        rpo.reverse();
        let rpo_num: HashMap<MBlockId, u32> =
            rpo.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();

        // Iterative immediate-dominator computation (Cooper-Harvey-Kennedy).
        // The fixpoint is reached in at most one pass per block; the bound is
        // a termination guarantee, and a function that somehow exceeds it is
        // marked degenerate so every non-parameter value reads as unavailable
        // (fail-closed) rather than trusting a half-converged map.
        let mut idom: HashMap<MBlockId, MBlockId> = HashMap::new();
        idom.insert(mssa.entry, mssa.entry);
        let mut degenerate = false;
        for _ in 0..rpo.len() + 2 {
            if !Self::idom_pass(&mut idom, &rpo, &preds, &rpo_num, mssa.entry) {
                break;
            }
        }
        // One extra probe: any remaining change means the bound was hit.
        if Self::idom_pass(&mut idom, &rpo, &preds, &rpo_num, mssa.entry) {
            degenerate = true;
        }

        TransferAvailability { idom, inst_loc, value_def, params, degenerate }
    }

    /// One CHK pass over the block set, applying updates in place. Returns
    /// whether any immediate dominator changed.
    fn idom_pass(
        idom: &mut HashMap<MBlockId, MBlockId>,
        rpo: &[MBlockId],
        preds: &HashMap<MBlockId, Vec<MBlockId>>,
        rpo_num: &HashMap<MBlockId, u32>,
        entry: MBlockId,
    ) -> bool {
        let mut changed = false;
        for &b in rpo {
            if b == entry {
                continue;
            }
            let mut new_idom: Option<MBlockId> = None;
            for &p in preds.get(&b).into_iter().flatten() {
                if !idom.contains_key(&p) {
                    continue; // predecessor not processed yet
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => Self::intersect(idom, rpo_num, p, cur),
                });
            }
            if let Some(ni) = new_idom {
                if idom.get(&b) != Some(&ni) {
                    idom.insert(b, ni);
                    changed = true;
                }
            }
        }
        changed
    }

    /// Climb both blocks towards the entry until they meet — the CHK
    /// intersect step, using the reverse-postorder numbers as the finger.
    fn intersect(
        idom: &HashMap<MBlockId, MBlockId>,
        rpo_num: &HashMap<MBlockId, u32>,
        mut a: MBlockId,
        mut b: MBlockId,
    ) -> MBlockId {
        let num = |b: MBlockId| rpo_num.get(&b).copied().unwrap_or(u32::MAX);
        while a != b {
            while num(a) > num(b) {
                a = idom[&a];
            }
            while num(b) > num(a) {
                b = idom[&b];
            }
        }
        a
    }

    /// Does MSSA block `d` dominate MSSA block `b`?
    fn dominates(&self, d: MBlockId, b: MBlockId) -> bool {
        if d == b {
            return true;
        }
        let mut cur = b;
        while let Some(&up) = self.idom.get(&cur) {
            if up == cur {
                return false; // reached the entry without meeting `d`
            }
            if up == d {
                return true;
            }
            cur = up;
        }
        false
    }

    /// Does `value` have a machine value at the exit instruction
    /// `exit` — that is, at the LLVM exit block the split created?
    ///
    /// A parameter is available everywhere. Any other value must be defined
    /// by an instruction this index has seen: in a block dominating the
    /// exit's block, or in that same block before the exit instruction. A
    /// value with no known definition (a synthetic id, or one belonging to
    /// another function's body) is never available — declining is the
    /// fail-closed answer, and the generic runtime trap is always correct.
    fn value_available_at(&self, value: MValueId, exit: MInstId) -> bool {
        if self.params.contains(&value) {
            return true;
        }
        if self.degenerate {
            return false;
        }
        let Some(&(def_block, def_idx)) = self.value_def.get(&value) else {
            return false;
        };
        let Some(&(exit_block, exit_idx)) = self.inst_loc.get(&exit) else {
            return false;
        };
        if def_block == exit_block {
            // Same MSSA block: available only when defined before the exit.
            // A block split puts everything after the split point in the
            // continuation, which does not dominate the fail path.
            def_idx < exit_idx
        } else {
            self.dominates(def_block, exit_block)
        }
    }
}

/// One recognised guarded-overflow recipe.
///
/// Every field is read back out of the MSSA the planner matched, so a fold is
/// only ever planned over a shape the bridge actually emitted: the exact
/// `i64` result, the branchless in-range test, and the guard that consumes it.
#[derive(Clone, Copy)]
struct OverflowFold {
    /// The `i64` add/sub/mul whose result the guard protects.
    sum: MInstId,
    /// Its two operands, as the intrinsic takes them.
    a: MValueId,
    b: MValueId,
    /// `0` = add, `1` = sub, `2` = mul — which intrinsic to name.
    kind: u8,
    /// The guard that consumes the in-range test.
    guard: MInstId,
}

/// The `i64` constant an instruction defines, when it defines one.
fn const_int_of(mssa: &MssaFunction, v: MValueId) -> Option<i64> {
    let inst = mssa.insts.get(&MInstId(v.0))?;
    match &inst.op {
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(n) } => Some(*n),
        _ => None,
    }
}

/// The instruction that defines `v`, when `v` names an instruction result.
fn def_inst_of(mssa: &MssaFunction, v: MValueId) -> Option<&MInst> {
    mssa.insts.get(&MInstId(v.0))
}

/// Plan the guarded-overflow folds of `mssa`.
///
/// The recognition is structural and total: a fold is planned only when the
/// guard's condition is the exact longhand in-range test the bridge emits,
/// every intermediate is defined in the guard's own block before it, and no
/// intermediate is read by anything outside the recipe. Anything else — a
/// guard on a comparison, a hand-written test, a shared intermediate — plans
/// no fold and keeps the longhand lowering, which is already correct.
///
/// An exit that **transfers** is never folded. Its C4 state map is built from
/// the machine function's own liveness, and the recipe's intermediates are
/// live at the guard — the guard reads `ok`, which reads them all — so they
/// travel in the record the receiver reconciles. Removing them would leave
/// the record naming values the frame no longer holds. An exit that keeps its
/// generic runtime trap carries no state map, so there the fold is free.
fn plan_overflow_folds(
    mssa: &MssaFunction,
    transfer_records: &HashMap<MInstId, crate::backend::llvm::gc::TransferRecord>,
) -> Vec<OverflowFold> {
    let mut folds: Vec<OverflowFold> = Vec::new();
    for (&gid, ginst) in &mssa.insts {
        if transfer_records.contains_key(&gid) {
            continue;
        }
        let MOp::Guard { cond, .. } = ginst.op else { continue };
        // `ok = nlo * nhi`
        let ok = def_inst_of(mssa, cond);
        let Some(ok) = ok else { continue };
        if !matches!(ok.op, MOp::Mul { ty: MType::I64, .. }) || ok.block != ginst.block {
            continue;
        }
        let (MOp::Mul { a: nlo, b: nhi, .. }) = ok.op else { continue };
        // `nlo = 1 - lo`, `lo = u >>>u 63`
        let nlo = def_inst_of(mssa, nlo);
        let Some(nlo) = nlo else { continue };
        if !matches!(nlo.op, MOp::Sub { ty: MType::I64, .. }) || nlo.block != ginst.block {
            continue;
        }
        let (MOp::Sub { a: one, b: lo, .. }) = nlo.op else { continue };
        if const_int_of(mssa, one) != Some(1) {
            continue;
        }
        let lo = def_inst_of(mssa, lo);
        let Some(lo) = lo else { continue };
        if !matches!(lo.op, MOp::ShrU { ty: MType::I64, .. }) || lo.block != ginst.block {
            continue;
        }
        let (MOp::ShrU { a: u, b: c63a, .. }) = lo.op else { continue };
        if const_int_of(mssa, c63a) != Some(63) {
            continue;
        }
        // `u = sum + 2^31`
        let u = def_inst_of(mssa, u);
        let Some(u) = u else { continue };
        if !matches!(u.op, MOp::Add { ty: MType::I64, .. }) || u.block != ginst.block {
            continue;
        }
        let (MOp::Add { a: sum, b: c2_31, .. }) = u.op else { continue };
        if const_int_of(mssa, c2_31) != Some(1i64 << 31) {
            continue;
        }
        // `nhi = hi >>>u 63`, `hi = u - 2^32`
        let nhi = def_inst_of(mssa, nhi);
        let Some(nhi) = nhi else { continue };
        if !matches!(nhi.op, MOp::ShrU { ty: MType::I64, .. }) || nhi.block != ginst.block {
            continue;
        }
        let (MOp::ShrU { a: hi, b: c63b, .. }) = nhi.op else { continue };
        if const_int_of(mssa, c63b) != Some(63) {
            continue;
        }
        let hi = def_inst_of(mssa, hi);
        let Some(hi) = hi else { continue };
        if !matches!(hi.op, MOp::Sub { ty: MType::I64, .. }) || hi.block != ginst.block {
            continue;
        }
        let (MOp::Sub { a: u2, b: c2_32, .. }) = hi.op else { continue };
        // `hi` must subtract from the very same `u` the low half read, or the
        // two shifts are not testing one value.
        if u2 != MValueId(u.id.0) || const_int_of(mssa, c2_32) != Some(1i64 << 32) {
            continue;
        }
        // `sum = a + b` (or sub / mul) — the value the guard protects.
        let sum = def_inst_of(mssa, sum);
        let Some(sum) = sum else { continue };
        if sum.block != ginst.block {
            continue;
        }
        let (a, b, kind) = match sum.op {
            MOp::Add { a, b, .. } => (a, b, 0u8),
            MOp::Sub { a, b, .. } => (a, b, 1u8),
            MOp::Mul { a, b, .. } => (a, b, 2u8),
            _ => continue,
        };
        // Ordering: the recipe is emitted as one contiguous run ending at the
        // guard, and the guard is last. A guard whose recipe is interleaved
        // with unrelated work is not the shape this fold replaces.
        let order: Vec<MInstId> = mssa
            .blocks
            .get(&ginst.block)
            .map(|ids| ids.clone())
            .unwrap_or_default();
        let want = [sum.id, u.id, lo.id, nlo.id, hi.id, nhi.id, ok.id, gid];
        let mut pos = 0usize;
        let mut contiguous = true;
        for &w in &want {
            match order[pos..].iter().position(|&x| x == w) {
                Some(off) => pos += off + 1,
                None => {
                    contiguous = false;
                    break;
                }
            }
        }
        if !contiguous {
            continue;
        }
        // Nothing outside the recipe may read an intermediate: the fold removes
        // them, so a second reader would lose its definition. `u` is read
        // twice *inside* the recipe — once by each half of the sign-bit test —
        // so the count is over readers the recipe does not already own.
        let intermediates = [u.id, lo.id, nlo.id, hi.id, nhi.id, ok.id];
        let recipe: HashSet<MInstId> = [sum.id, u.id, lo.id, nlo.id, hi.id, nhi.id, ok.id, gid]
            .into_iter()
            .collect();
        let mut outside_reader = false;
        for (&id, _) in &mssa.insts {
            if recipe.contains(&id) {
                continue;
            }
            if mssa
                .uses(id)
                .into_iter()
                .any(|v| intermediates.contains(&MInstId(v.0)))
            {
                outside_reader = true;
                break;
            }
        }
        if outside_reader {
            continue;
        }
        folds.push(OverflowFold { sum: sum.id, a, b, kind, guard: gid });
    }
    folds
}

/// Prove the fully initialized buffer never escapes. Later local numeric
/// writes require a fresh copy; all unknown aliases/effects decline.
///
/// The original MSSA initialization stores remain in the effect graph.
/// This backend substitutes a memcpy at Alloc, before all uses, for the
/// contiguous fully-covered and otherwise side-effect-free store run.
fn classify_literal_buffer_uses(
    mssa: &MssaFunction,
    base: MValueId,
    folded: &HashSet<MInstId>,
    elem_ty: MType,
    count: u32,
) -> Option<LiteralUseKind> {
    let mut uses_of: HashMap<MValueId, Vec<(MInstId, usize)>> = HashMap::new();
    for (&id, _) in &mssa.insts {
        for (idx, u) in mssa.uses(id).into_iter().enumerate() {
            uses_of.entry(u).or_default().push((id, idx));
        }
    }
    // First collect pointer values that could be derived from this exact
    // allocation. SSA loop headers feed their pointer through Phi cycles:
    // rejecting every Phi would miss the very s2/s4 array loops this
    // optimization targets. Follow only Gep and pointer-typed Phi uses.
    let mut derived: HashSet<MValueId> = HashSet::from([base]);
    let mut work = vec![base];
    while let Some(v) = work.pop() {
        for &(iid, idx) in uses_of.get(&v).into_iter().flatten() {
            let inst = mssa.insts.get(&iid)?;
            let propagates = match (&inst.op, idx) {
                (MOp::Gep { ty, .. }, 0) => *ty == elem_ty,
                (MOp::Phi { .. }, _) => inst.ty == MType::Ptr,
                _ => false,
            };
            if propagates && derived.insert(MValueId(iid.0)) {
                work.push(MValueId(iid.0));
            }
        }
    }
    // Reachability alone does NOT prove a Phi is owned by this allocation.
    // A Phi can merge an unrelated buffer or a foreign pointer. Iteratively
    // remove every Phi whose operands are not all in the proven candidate
    // set, and every Gep depending on a removed pointer. This also handles
    // loop-carried Phi SCCs: all cycles must ultimately originate at base.
    let mut changed = true;
    while changed {
        changed = false;
        let old: Vec<MValueId> = derived.iter().copied()
            .filter(|v| *v != base).collect();
        for v in old {
            let Some(inst) = mssa.insts.get(&MInstId(v.0)) else {
                derived.remove(&v);
                changed = true;
                continue;
            };
            let valid = match &inst.op {
                MOp::Gep { ty, base: parent, .. } =>
                    *ty == elem_ty && derived.contains(parent),
                MOp::Phi { operands, .. } =>
                    inst.ty == MType::Ptr
                    && !operands.is_empty()
                    && operands.values().all(|(_, incoming)| derived.contains(incoming)),
                _ => false,
            };
            if !valid {
                derived.remove(&v);
                changed = true;
            }
        }
    }

    let mut mutable = false;
    for &v in &derived {
        for &(iid, idx) in uses_of.get(&v).into_iter().flatten() {
            let inst = mssa.insts.get(&iid)?;
            match (&inst.op, idx) {
                (MOp::Store { .. }, 0) if folded.contains(&iid) => {}
                (MOp::Gep { ty, .. }, 0)
                    if *ty == elem_ty && derived.contains(&MValueId(iid.0)) => {}
                (MOp::Phi { .. }, _) if derived.contains(&MValueId(iid.0)) => {}
                (MOp::Load { offset, .. }, 0)
                    if v != base || (*offset >= 0 && (*offset as u64) < count as u64) => {}
                (MOp::VecLoad { .. }, 0) => {}
                (MOp::Store { ty, offset, .. }, 0)
                    if *ty == elem_ty
                        && (if v == base {
                            *offset >= 0 && (*offset as u64) < count as u64
                        } else {
                            *offset == 0
                        }) => { mutable = true; }
                // Every other use of an allocation-derived pointer declines,
                // including all mixed-ownership Phi inputs removed above.
                _ => return None,
            }
        }
    }
    Some(if mutable { LiteralUseKind::PrivateMutable } else { LiteralUseKind::ReadOnly })
}

impl<'ctx> LlvmBuilder<'ctx> {
    /// Create a new LLVM builder for the given context and module name.
    pub fn new(context: &'ctx Context, name: &str) -> Self {
        let module = context.create_module(name);
        let builder = context.create_builder();
        LlvmBuilder {
            context,
            module,
            builder,
            value_map: HashMap::new(),
            block_map: HashMap::new(),
            tail_block: HashMap::new(),
            func_type: None,
            current_func: None,
            spill_slots: HashMap::new(),
            frame_base: None,
            frame_size: 0,
            frame_alloca_bytes: 0,
            next_spill_offset: 0,
            pending_phis: Vec::new(),
            safepoint_maps: Vec::new(),
            entry_safepoint_count: 0,
            entry_key: 0,
            literal_folds: HashMap::new(),
            folded_stores: HashSet::new(),
            fold_global_seq: 0,
            literal_fold_min_elems: LITERAL_FOLD_MIN_ELEMS as usize,
            transfer_records: HashMap::new(),
            transfer_avail: None,
            overflow_folds: Vec::new(),
            folded_overflow: HashSet::new(),
            overflow_ok: HashMap::new(),
            cyclic_mssa_blocks: HashSet::new(),
            entry_reentered: false,
            entry_llvm_block: None,
            hoisted_buffers: Vec::new(),
        }
    }

    /// Install the C4 exit state records this function transfers to the VM.
    ///
    /// Called before [`Self::build_function`]: the records decide whether an
    /// exit lowers to a real `jx_deopt_transfer` call or keeps its generic
    /// runtime trap, and that decision is made while the instruction is being
    /// lowered. Records for instructions this function does not contain are
    /// ignored — they belong to a different body in the same image.
    pub fn set_transfer_records(
        &mut self,
        records: HashMap<MInstId, crate::backend::llvm::gc::TransferRecord>,
    ) {
        self.transfer_records = records;
    }


    /// Build an entire MSSA function into LLVM IR.
    ///
    /// Single-function fast path: the module holds exactly one function named
    /// `jx_func_<entry block id>`. If the MSSA function carries companions
    /// (multi-function AOT image) they are laid out in the same module, so a
    /// cross-function direct call resolves internally instead of becoming an
    /// unresolved external.
    pub fn build_function(&mut self, mssa: &MssaFunction) -> Result<FunctionValue<'ctx>, String> {
        self.build_image(mssa, &mssa.companions)
    }

    /// Build a multi-function native image: the entry function plus every
    /// companion, all in one LLVM module.
    ///
    /// Every function is DECLARED before any body is lowered, so a direct call
    /// from the entry to a companion — or between companions — resolves to an
    /// in-module symbol even when the callee's body has not been built yet.
    /// A companion that fails to build fails the whole image: the caller
    /// (`compile_via_llvm`) then declines the unit and the JX-VM runs it, which
    /// is the defined fallback rather than a wrong answer.
    pub fn build_image(
        &mut self,
        mssa: &MssaFunction,
        companions: &[(u32, MssaFunction)],
    ) -> Result<FunctionValue<'ctx>, String> {
        // Set up target machine for data layout
        Target::initialize_all(&InitializationConfig::default());
        // LLVM 20+ made the "all targets" init a no-op; the native-target
        // init is what actually registers the host target.
        Target::initialize_native(&InitializationConfig::default()).map_err(|e| e)?;
        let target_triple = TargetMachine::get_default_triple();
        let target = Target::from_triple(&target_triple).map_err(|e| e.to_string())?;
        let target_machine = target
            .create_target_machine(
                &target_triple,
                "generic",
                "",
                inkwell::OptimizationLevel::Default,
                RelocMode::Default,
                CodeModel::Default,
            )
            .ok_or("Failed to create target machine")?;

        self.module.set_data_layout(&target_machine.get_target_data().get_data_layout());
        self.module.set_triple(&target_triple);

        // Symbol plan. The entry keeps `jx_func_<entry block id>` (the driver
        // derives the dispatch symbol from `mfunc.entry.0`); companions are
        // named `jx_func_<func_id>`. A collision would silently merge two
        // bodies into one symbol, so it is a clean decline, not a warning.
        let entry_name = format!("jx_func_{}", mssa.entry.0);
        for (fid, _) in companions {
            if *fid == mssa.entry.0 {
                return Err(format!(
                    "native image: companion func_id {fid} collides with the entry symbol {entry_name}"
                ));
            }
            let name = format!("jx_func_{fid}");
            if self.module.get_function(&name).is_some() {
                return Err(format!("native image: duplicate function symbol {name}"));
            }
        }

        // Declare every function first so direct calls resolve before the
        // callee body exists.
        let entry_ty = self.lower_function_type(mssa);
        let entry_fn = self.module.add_function(&entry_name, entry_ty, None);
        let mut companion_fns = Vec::with_capacity(companions.len());
        for (fid, cmf) in companions {
            let name = format!("jx_func_{fid}");
            let ty = self.lower_function_type(cmf);
            companion_fns.push(self.module.add_function(&name, ty, None));
        }

        // Bodies: entry first, then companions. `entry_key` must be published
        // before the entry body is lowered (a `DirectCall { func: 0 }` inside
        // it names the entry function). Safepoint maps accumulated so far
        // belong to the entry; the count is frozen before any companion body
        // appends its own.
        self.entry_key = mssa.entry.0;
        self.build_function_named(mssa, entry_fn)?;
        self.entry_safepoint_count = self.safepoint_maps.len();
        for ((fid, cmf), f) in companions.iter().zip(companion_fns.into_iter()) {
            let name = format!("jx_func_{fid}");
            self.build_function_named(cmf, f)
                .map_err(|e| format!("native image companion {name}: {e}"))?;
        }
        Ok(entry_fn)
    }

    /// MSSA blocks of `mssa` that can reach themselves over the MSSA CFG.
    ///
    /// Tarjan's algorithm, iterative so a pathologically deep CFG cannot
    /// overflow the compiler's own stack — the same shape as
    /// [`Self::blocks_on_a_cycle`], run over the MSSA graph because the hoist
    /// decision has to be made *while* the LLVM function is still being
    /// emitted. The MSSA edge set is a superset of the lowered LLVM CFG's
    /// inter-block edges (`TryEnter` names exceptional targets the LLVM
    /// lowering does not branch to, and a block split only subdivides an
    /// edge), so a block reported cyclic here is cyclic in the emitted IR
    /// too: the answer never under-approximates, it only occasionally hoists
    /// a buffer the LLVM CFG would not have needed moved.
    ///
    /// A block whose terminator this function does not recognise is reported
    /// cyclic: an edge the analysis cannot see is an edge it cannot rule out,
    /// and a missing cycle would mean an unhoisted buffer in a loop body.
    fn mssa_blocks_on_a_cycle(mssa: &MssaFunction) -> HashSet<MBlockId> {
        let ids: Vec<MBlockId> = mssa.blocks.keys().copied().collect();
        let index_of: HashMap<MBlockId, usize> =
            ids.iter().enumerate().map(|(i, &b)| (b, i)).collect();
        let mut succ: Vec<Vec<usize>> = Vec::with_capacity(ids.len());
        let mut unknown: Vec<bool> = Vec::with_capacity(ids.len());
        for &b in &ids {
            let mut edges: Vec<MBlockId> = Vec::new();
            let mut recognised = true;
            match mssa.blocks.get(&b).and_then(|insts| insts.last())
                .and_then(|&last| mssa.insts.get(&last))
                .map(|i| &i.op)
            {
                Some(MOp::Jump { target }) => edges.push(*target),
                Some(MOp::Br { then, els, .. }) => {
                    edges.push(*then);
                    edges.push(*els);
                }
                Some(MOp::Switch { cases, default, .. }) => {
                    edges.push(*default);
                    edges.extend(cases.iter().map(|(_, t)| *t));
                }
                Some(MOp::TryEnter { body, catch, finally }) => {
                    edges.push(*body);
                    edges.push(*catch);
                    if let Some(f) = finally {
                        edges.push(*f);
                    }
                }
                Some(MOp::Ret { .. }) | Some(MOp::Throw { .. }) => {}
                _ => recognised = false,
            }
            unknown.push(!recognised);
            succ.push(
                edges.into_iter()
                    .filter_map(|t| index_of.get(&t).copied())
                    .collect(),
            );
        }

        // Iterative Tarjan, mirroring `blocks_on_a_cycle`'s bookkeeping.
        let n = ids.len();
        let mut indices = vec![usize::MAX; n];
        let mut lowlink = vec![usize::MAX; n];
        let mut on_stack = vec![false; n];
        let mut scc_stack: Vec<usize> = Vec::new();
        let mut next_index = 0usize;
        let mut cyclic: HashSet<MBlockId> = HashSet::new();
        let mut call: Vec<(usize, usize)> = Vec::new();

        for root in 0..n {
            if indices[root] != usize::MAX { continue; }
            // An unrecognised terminator is its own one-block "cycle": no
            // buffer in it may be hoisted, which is the safe answer.
            if unknown[root] {
                cyclic.insert(ids[root]);
                continue;
            }
            indices[root] = next_index;
            lowlink[root] = next_index;
            next_index += 1;
            scc_stack.push(root);
            on_stack[root] = true;
            call.push((root, 0));
            while let Some(&mut (v, ref mut cursor)) = call.last_mut() {
                if *cursor < succ[v].len() {
                    let w = succ[v][*cursor];
                    *cursor += 1;
                    if indices[w] == usize::MAX {
                        indices[w] = next_index;
                        lowlink[w] = next_index;
                        next_index += 1;
                        scc_stack.push(w);
                        on_stack[w] = true;
                        call.push((w, 0));
                    } else if on_stack[w] {
                        lowlink[v] = lowlink[v].min(indices[w]);
                    }
                    continue;
                }
                call.pop();
                if let Some(&(parent, _)) = call.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
                if lowlink[v] == indices[v] {
                    // Pop the SCC rooted at v. A single-block SCC is cyclic
                    // only when it has a self-edge.
                    let mut members = Vec::new();
                    while let Some(w) = scc_stack.pop() {
                        on_stack[w] = false;
                        members.push(w);
                        if w == v { break; }
                    }
                    let self_edge = members.len() == 1
                        && succ[members[0]].contains(&members[0]);
                    if members.len() > 1 || self_edge {
                        cyclic.extend(members.into_iter().map(|m| ids[m]));
                    }
                }
            }
        }
        cyclic
    }

    /// Whether any MSSA edge targets the entry block of `mssa`.
    ///
    /// A re-entered entry is the one place even the frame-base alloca grows
    /// per iteration, so neither the guard nor the hoist may treat it as a
    /// once-per-invocation home. Shared by
    /// [`Self::ensure_bounded_native_stack`] (which declines the function)
    /// and the hoist decision (which declines the move).
    fn mssa_entry_reentered(mssa: &MssaFunction) -> bool {
        mssa.insts.values().any(|inst| match &inst.op {
            MOp::Jump { target } => *target == mssa.entry,
            MOp::Br { then, els, .. } => *then == mssa.entry || *els == mssa.entry,
            MOp::Switch { cases, default, .. } =>
                *default == mssa.entry || cases.iter().any(|(_, target)| *target == mssa.entry),
            MOp::TryEnter { body, catch, finally } =>
                *body == mssa.entry || *catch == mssa.entry || *finally == Some(mssa.entry),
            _ => false,
        })
    }

    /// Position the builder at the top of the entry block, before every
    /// instruction already in it.
    ///
    /// `position_at_end` is the wrong home for a hoisted buffer: by the time
    /// a loop-body helper call is lowered, the entry block may already end
    /// with the terminator its own helper-call split created, and an alloca
    /// appended after a terminator is invalid IR. The top of the block is
    /// always a legal home — an alloca is static storage, so its position
    /// inside the block means nothing beyond dominating its uses, and the
    /// entry block dominates every block in the function.
    fn position_at_entry_top(&mut self) {
        let Some(entry) = self.entry_llvm_block else { return };
        match entry.get_first_instruction() {
            Some(first) => self.builder.position_before(&first),
            None => self.builder.position_at_end(entry),
        }
    }

    /// Whether a runtime-helper buffer of `bytes` emitted for a call in
    /// `mssa_block` may be hoisted to the entry block.
    ///
    /// The emission-time half of the hoist decision. It answers the three
    /// questions the lowering can answer before the IR exists — the call site
    /// is on a cycle, the entry is a once-per-invocation home, and the
    /// request fits the per-allocation cap — and leaves the per-iteration
    /// liveness, escape and re-initialisation proofs to
    /// [`Self::verify_hoisted_allocas`], which reads the emitted IR. A `false`
    /// here leaves the buffer in the call's block, where the guard's cycle
    /// rule declines it exactly as it did before.
    fn helper_buffer_hoistable(&self, mssa_block: MBlockId, bytes: u64) -> bool {
        self.entry_llvm_block.is_some()
            && !self.entry_reentered
            && self.cyclic_mssa_blocks.contains(&mssa_block)
            && bytes <= MAX_NATIVE_ALLOCA_BYTES
    }

    /// Admit only stack allocations whose total frame cost is bounded.
    ///
    /// LLVM `alloca` inside a loop persists until function return, not until
    /// the next iteration. Repeating a private 8 KiB array literal 1,000 times
    /// consumes ~8 MiB and faults on Linux's 8 MiB main stack. That is the
    /// hazard this guard exists for, and it is a property of *repetition*, not
    /// of block position: an alloca in a block that cannot execute twice costs
    /// its size exactly once per invocation.
    ///
    /// So the rule is now the property itself, checked rather than assumed:
    ///
    /// * **Entry block** — an alloca is fine unless a CFG edge jumps back to
    ///   the entry, in which case even the 8-byte `frame_base` alloca grows
    ///   without bound. Unchanged.
    /// * **Non-entry block** — admitted when the block is *acyclic* (it cannot
    ///   reach itself, proven by an SCC over the emitted LLVM CFG), its
    ///   requested size is a compile-time constant no larger than
    ///   [`MAX_NATIVE_ALLOCA_BYTES`], and the function's whole alloca total
    ///   stays inside [`MAX_NATIVE_FRAME_ALLOCA_BYTES`].
    /// * **Anything else declines** — a variable-size alloca, a size over the
    ///   per-allocation cap, a frame over the total cap, or an alloca in a
    ///   block on a cycle. Declining is always safe: the caller falls back to
    ///   the unchanged VM before any guest side effect.
    ///
    /// The one exception to "an alloca in a cyclic block declines" is the
    /// runtime-helper buffer the lowering *hoists* out of the loop body into
    /// the entry block before this guard runs: `lower_helper_call` moves it
    /// when the call site is on a cycle, and
    /// [`Self::verify_hoisted_allocas`] then re-proves against the emitted IR
    /// that the move is unobservable — per-iteration liveness, no escape, and
    /// a full re-initialisation before every call. A hoisted buffer is an
    /// entry-block alloca as far as this guard is concerned, and the caps
    /// above still bound it exactly as before: hoisting changes *where* a
    /// buffer lives, never how many bytes the frame carries.
    ///
    /// No other alloca is ever moved. Different iterations of a general
    /// buffer could retain aliases and need distinct storage, so `MOp::Alloc`
    /// buffers, folded-literal fresh copies and the VM-transfer spill array
    /// keep the cycle rule unchanged. Every alloca this backend emits is
    /// covered — because the guard reads the emitted LLVM function rather
    /// than a list of sites.
    ///
    /// Alignment is re-checked here and set at each creation site
    /// ([`NATIVE_ALLOCA_ALIGNMENT`]): a buffer that holds `i64` words must not
    /// inherit the 1-byte default LLVM picks for an `[N x i8]` array.
    fn ensure_bounded_native_stack(
        mssa: &MssaFunction,
        func: FunctionValue<'ctx>,
        frame_alloca_bytes: u64,
    ) -> Result<(), String> {
        let entry=func.get_first_basic_block().ok_or("JX-METAL-STACK-DECLINED: empty LLVM function")?;
        let entry_reentered=Self::mssa_entry_reentered(mssa);
        // Blocks that can reach themselves. Computed once over the whole
        // function: an alloca in any of them can execute more than once per
        // invocation, which is exactly the unbounded case.
        let repeating = Self::blocks_on_a_cycle(func);
        for bb in func.get_basic_blocks() {
            let mut allocas = bb.get_instructions().filter(|inst|
                inst.get_opcode()==InstructionOpcode::Alloca).peekable();
            if allocas.peek().is_none() { continue; }
            let in_entry=bb==entry;
            let name=bb.get_name().to_string_lossy();
            if in_entry && entry_reentered {
                return Err(format!(
                    "JX-METAL-STACK-DECLINED: native stack alloca in re-entered entry block '{name}'                      may grow across loop iterations; fall back to JX-VM before guest effects"
                ));
            }
            if !in_entry && repeating.contains(&bb) {
                return Err(format!(
                    "JX-METAL-STACK-DECLINED: native stack alloca in non-entry block '{name}'                      may grow across loop iterations; fall back to JX-VM before guest effects"
                ));
            }
            for inst in allocas {
                // A size the compiler cannot name is a size it cannot bound.
                let Some(bytes) = Self::alloca_bytes(inst) else {
                    return Err(format!(
                        "JX-METAL-STACK-DECLINED: native stack alloca in block '{name}' has no \
                         compile-time size; fall back to JX-VM before guest effects"
                    ));
                };
                if bytes > MAX_NATIVE_ALLOCA_BYTES {
                    return Err(format!(
                        "JX-METAL-STACK-DECLINED: native stack alloca in block '{name}' requests \
                         {bytes} bytes, over the {MAX_NATIVE_ALLOCA_BYTES}-byte per-allocation cap; \
                         fall back to JX-VM before guest effects"
                    ));
                }
                let align = inst.get_alignment().unwrap_or(0);
                if align < NATIVE_ALLOCA_ALIGNMENT || !align.is_power_of_two() {
                    return Err(format!(
                        "JX-METAL-STACK-DECLINED: native stack alloca in block '{name}' is \
                         {align}-byte aligned, under the {NATIVE_ALLOCA_ALIGNMENT}-byte minimum; \
                         fall back to JX-VM before guest effects"
                    ));
                }
            }
        }
        if frame_alloca_bytes > MAX_NATIVE_FRAME_ALLOCA_BYTES {
            return Err(format!(
                "JX-METAL-STACK-DECLINED: native frame carries {frame_alloca_bytes} bytes of stack \
                 allocation, over the {MAX_NATIVE_FRAME_ALLOCA_BYTES}-byte frame cap; fall back to \
                 JX-VM before guest effects"
            ));
        }
        Ok(())
    }

    /// Re-prove every property the entry-block hoist of a runtime-helper
    /// buffer rests on, against the emitted IR.
    ///
    /// Hoisting moves a buffer out of a loop body into the entry block, so
    /// one storage instance serves every iteration instead of a fresh one per
    /// iteration. That is sound exactly when no iteration can tell the
    /// difference, and this function is what establishes it — the emission
    /// time decision (`helper_buffer_hoistable`) can only see the MSSA CFG,
    /// so the claims that actually carry the soundness argument are checked
    /// here, on the function that was really built:
    ///
    /// 1. **Placement and caps.** The buffer is in the entry block of a
    ///    function whose entry no edge re-enters, its size is a compile-time
    ///    constant under [`MAX_NATIVE_ALLOCA_BYTES`], and it carries the
    ///    frame's standard alignment. The frame total is bounded by
    ///    [`Self::ensure_bounded_native_stack`], which runs first and counts
    ///    every alloca wherever it sits — hoisting moves a buffer, it never
    ///    adds bytes.
    /// 2. **Per-iteration liveness.** Every use of the buffer pointer sits in
    ///    a block dominated by the call site's block. A use dominated by the
    ///    call site executes only after an execution of that block, so it
    ///    always runs in the same iteration that would have allocated the
    ///    buffer; the buffer is dead at the back edge and no use can observe
    ///    a different iteration's storage.
    /// 3. **No escape.** The pointer is never stored to memory, never
    ///    returned, and reaches a call only as the scratch argument of the
    ///    declared runtime helper this very call site names. A `ptrtoint` of
    ///    it may only be stored back into a hoisted buffer. Anything else —
    ///    a bitcast, a comparison, an indirect recipient — declines.
    /// 4. **Re-initialisation.** Before the call, stores cover every field
    ///    (struct buffer) or every index (array buffer) of the allocated
    ///    type, and every load from the buffer is dominated by the call. So
    ///    each iteration writes the whole buffer before the helper reads it
    ///    and before any compiled-code read of the results, and a hoisted
    ///    instance never exposes a previous iteration's contents.
    ///
    /// A buffer that fails any of these declines the whole function: the
    /// caller falls back to the unchanged VM before any guest side effect.
    /// Note this is the same standard LLVM itself applies when it stack-colors
    /// a loop-body alloca into one slot — the difference is that here it is
    /// proven rather than assumed.
    fn verify_hoisted_allocas(&self, func: FunctionValue<'ctx>) -> Result<(), String> {
        if self.hoisted_buffers.is_empty() {
            return Ok(());
        }
        let entry = func
            .get_first_basic_block()
            .ok_or("JX-METAL-STACK-DECLINED: empty LLVM function")?;
        let dom = Self::llvm_block_dominators(func)?;
        for h in &self.hoisted_buffers {
            let name = h
                .alloca
                .get_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "helper buffer".to_string());

            // ---- 1. placement and caps -----------------------------------
            if h.alloca.get_parent() != Some(entry) {
                return Err(format!(
                    "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is not in the \
                     entry block; fall back to JX-VM before guest effects"
                ));
            }
            let Some(bytes) = Self::alloca_bytes(h.alloca) else {
                return Err(format!(
                    "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' has no \
                     compile-time size; fall back to JX-VM before guest effects"
                ));
            };
            if bytes > MAX_NATIVE_ALLOCA_BYTES {
                return Err(format!(
                    "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' requests {bytes} \
                     bytes, over the {MAX_NATIVE_ALLOCA_BYTES}-byte per-allocation cap; \
                     fall back to JX-VM before guest effects"
                ));
            }
            let align = h.alloca.get_alignment().unwrap_or(0);
            if align < NATIVE_ALLOCA_ALIGNMENT || !align.is_power_of_two() {
                return Err(format!(
                    "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is {align}-byte \
                     aligned, under the {NATIVE_ALLOCA_ALIGNMENT}-byte minimum; fall back to \
                     JX-VM before guest effects"
                ));
            }

            // ---- the use list every later check reads ---------------------
            let mut uses: Vec<InstructionValue<'ctx>> = Vec::new();
            let mut cursor = h.alloca.get_first_use();
            while let Some(u) = cursor {
                let Some(inst) = Self::any_value_as_instruction(u.get_user()) else {
                    return Err(format!(
                        "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is used by \
                         something that is not an instruction; fall back to JX-VM before \
                         guest effects"
                    ));
                };
                uses.push(inst);
                cursor = u.get_next_use();
            }

            // ---- 2. per-iteration liveness --------------------------------
            for u in &uses {
                let Some(ub) = u.get_parent() else {
                    return Err(format!(
                        "JX-METAL-STACK-DECLINED: a use of hoisted helper buffer '{name}' has \
                         no block; fall back to JX-VM before guest effects"
                    ));
                };
                if !Self::llvm_block_dominates(&dom, h.origin, ub) {
                    return Err(format!(
                        "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' has a use \
                         outside the iteration that owns it; fall back to JX-VM before guest \
                         effects"
                    ));
                }
            }

            // ---- 3. no escape, and the one call that owns the buffer ------
            //
            // Two passes, because a use list is not program order: the call
            // that owns the buffer has to be identified before the loads and
            // stores are measured against it.
            let mut call: Option<InstructionValue<'ctx>> = None;
            for u in &uses {
                if u.get_opcode() != InstructionOpcode::Call {
                    continue;
                }
                let site = CallSiteValue::try_from(*u).map_err(|_| {
                    format!(
                        "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' \
                         reaches a call site this backend cannot read; fall back to \
                         JX-VM before guest effects"
                    )
                })?;
                if site.get_called_fn_value() != Some(h.callee) {
                    return Err(format!(
                        "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is \
                         passed to a call other than its runtime helper; fall back to \
                         JX-VM before guest effects"
                    ));
                }
                if h.callee.count_basic_blocks() != 0 {
                    return Err(format!(
                        "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is \
                         passed to a defined function rather than a declared runtime \
                         helper; fall back to JX-VM before guest effects"
                    ));
                }
                call = Some(*u);
            }
            for u in &uses {
                match u.get_opcode() {
                    InstructionOpcode::GetElementPtr => {}
                    InstructionOpcode::Call => {}
                    InstructionOpcode::PtrToInt => {
                        // The address as an integer may only be written back
                        // into a hoisted buffer (the variadic tail header is
                        // the one place this lowering does it). Anywhere else
                        // the frame's address would outlive the iteration.
                        let mut inner = u.get_first_use();
                        while let Some(iu) = inner {
                            let ok = match Self::any_value_as_instruction(iu.get_user()) {
                                Some(user) if user.get_opcode() == InstructionOpcode::Store => {
                                    user.get_operand(1)
                                        .and_then(|op| op.value())
                                        .map(|p| {
                                            self.hoisted_buffers.iter().any(|other| {
                                                Self::derives_from_buffer(p, other.alloca)
                                            })
                                        })
                                        .unwrap_or(false)
                                }
                                _ => false,
                            };
                            if !ok {
                                return Err(format!(
                                    "JX-METAL-STACK-DECLINED: the address of hoisted helper \
                                     buffer '{name}' escapes as an integer; fall back to \
                                     JX-VM before guest effects"
                                ));
                            }
                            inner = iu.get_next_use();
                        }
                    }
                    InstructionOpcode::Load => {
                        // A read must follow the helper's write in the same
                        // iteration, never a previous one's contents.
                        let Some(call) = call else {
                            return Err(format!(
                                "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is \
                                 read with no owning helper call; fall back to JX-VM before \
                                 guest effects"
                            ));
                        };
                        if !Self::llvm_inst_dominated_by(&dom, *u, call) {
                            return Err(format!(
                                "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is \
                                 read before the helper call that fills it; fall back to JX-VM \
                                 before guest effects"
                            ));
                        }
                    }
                    InstructionOpcode::Store => {
                        // The pointer itself must never be stored to memory.
                        if u.get_operand(0)
                            .and_then(|op| op.value())
                            .map(|v| v.as_value_ref() == h.alloca.as_value_ref())
                            .unwrap_or(false)
                        {
                            return Err(format!(
                                "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is \
                                 stored to memory, so its address escapes the iteration; fall \
                                 back to JX-VM before guest effects"
                            ));
                        }
                        // A write must precede the call, in the call's own
                        // block: the helper is the only writer after it.
                        let Some(call) = call else {
                            return Err(format!(
                                "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is \
                                 written with no owning helper call; fall back to JX-VM before \
                                 guest effects"
                            ));
                        };
                        if u.get_parent() != Some(h.origin)
                            || !Self::inst_precedes_in_block(*u, call)
                        {
                            return Err(format!(
                                "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is \
                                 written after the helper call or outside its block; fall back \
                                 to JX-VM before guest effects"
                            ));
                        }
                    }
                    _ => {
                        return Err(format!(
                            "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' has a use \
                             this proof does not cover; fall back to JX-VM before guest effects"
                        ));
                    }
                }
            }

            // ---- 4. re-initialisation ------------------------------------
            let Some(call) = call else {
                return Err(format!(
                    "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' has no owning \
                     helper call; fall back to JX-VM before guest effects"
                ));
            };
            Self::verify_buffer_covered_before(h.alloca, h.origin, call, &name)?;
        }
        Ok(())
    }

    /// Prove that, before `call`, the stores in `origin` cover every field
    /// (struct buffer) or every index (array buffer) of the allocated type.
    ///
    /// Coverage is what makes a shared instance unobservable: each iteration
    /// writes the whole buffer before the helper reads it, so no read can
    /// ever see a previous iteration's contents — which is also exactly what
    /// LLVM's own stack colouring assumes when it reuses one slot for a
    /// loop-body alloca. A store through the buffer pointer itself covers
    /// everything at once; otherwise a struct needs one whole-field store per
    /// field and an array one store per index.
    fn verify_buffer_covered_before(
        alloca: InstructionValue<'ctx>,
        origin: BasicBlock<'ctx>,
        call: InstructionValue<'ctx>,
        name: &str,
    ) -> Result<(), String> {
        let ty = alloca.get_allocated_type().map_err(|e| e.to_string())?;
        // The index paths written before the call, as GEP index chains from
        // the buffer. An empty path is a store through the buffer itself.
        let mut written: Vec<Vec<u32>> = Vec::new();
        for inst in origin.get_instructions() {
            if inst == call {
                break;
            }
            if inst.get_opcode() != InstructionOpcode::Store {
                continue;
            }
            let Some(ptr) = inst.get_operand(1).and_then(|op| op.value()) else {
                continue;
            };
            if let Some(path) = Self::gep_path_from(ptr, alloca) {
                written.push(path);
            }
        }
        let whole = written.iter().any(|p| p.is_empty());
        let covered = |path: &[u32]| whole || written.iter().any(|w| w.as_slice() == path);
        match ty {
            BasicTypeEnum::StructType(st) => {
                for i in 0..st.count_fields() {
                    if !covered(&[0, i]) {
                        return Err(format!(
                            "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' field {i} \
                             is not written before the call, so a shared instance could expose \
                             a previous iteration; fall back to JX-VM before guest effects"
                        ));
                    }
                }
            }
            BasicTypeEnum::ArrayType(at) => {
                for j in 0..at.len() {
                    if !covered(&[j]) {
                        return Err(format!(
                            "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' index {j} \
                             is not written before the call, so a shared instance could expose \
                             a previous iteration; fall back to JX-VM before guest effects"
                        ));
                    }
                }
            }
            _ => {
                if !whole {
                    return Err(format!(
                        "JX-METAL-STACK-DECLINED: hoisted helper buffer '{name}' is not written \
                         before the call, so a shared instance could expose a previous \
                         iteration; fall back to JX-VM before guest effects"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Dominator sets per block of `func`, over the emitted CFG.
    ///
    /// The classic iterative dataflow — `dom(entry) = {entry}`, every other
    /// reachable block starts as the whole reachable set and shrinks to
    /// `{b} ∪ ⋂ dom(p)` — computed only over blocks reachable from the
    /// entry. A block the terminator scan cannot read is an error rather
    /// than a missing edge: an edge the analysis cannot see is an edge it
    /// cannot rule out, and a dominance answer computed without it could
    /// admit a use the hoist cannot justify. Unreachable blocks get no
    /// entry, so they dominate nothing and a use in one declines.
    fn llvm_block_dominators(
        func: FunctionValue<'ctx>,
    ) -> Result<HashMap<BasicBlock<'ctx>, HashSet<BasicBlock<'ctx>>>, String> {
        let entry = func
            .get_first_basic_block()
            .ok_or("JX-METAL-STACK-DECLINED: empty LLVM function")?;
        let blocks: Vec<BasicBlock<'ctx>> = func.get_basic_blocks();
        let index_of: HashMap<BasicBlock<'ctx>, usize> =
            blocks.iter().enumerate().map(|(i, &b)| (b, i)).collect();
        let mut succ: Vec<Vec<usize>> = Vec::with_capacity(blocks.len());
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
        for (i, &b) in blocks.iter().enumerate() {
            let Some(out) = Self::block_successors(b) else {
                return Err(format!(
                    "JX-METAL-STACK-DECLINED: block '{}' has a terminator the dominance \
                     analysis cannot read; fall back to JX-VM before guest effects",
                    b.get_name().to_string_lossy()
                ));
            };
            let mut s: Vec<usize> = Vec::new();
            for t in out {
                if let Some(&j) = index_of.get(&t) {
                    s.push(j);
                    preds[j].push(i);
                }
            }
            succ.push(s);
        }

        // Reverse postorder from the entry (iterative DFS). Blocks outside
        // it are unreachable and get no dominator set.
        let mut rpo: Vec<usize> = Vec::new();
        let mut seen = vec![false; blocks.len()];
        let mut stack: Vec<(usize, bool)> = vec![(index_of[&entry], false)];
        while let Some((v, done)) = stack.pop() {
            if done {
                rpo.push(v);
                continue;
            }
            if seen[v] {
                continue;
            }
            seen[v] = true;
            stack.push((v, true));
            for &w in &succ[v] {
                if !seen[w] {
                    stack.push((w, false));
                }
            }
        }
        rpo.reverse();

        let reachable: HashSet<BasicBlock<'ctx>> = rpo.iter().map(|&i| blocks[i]).collect();
        let mut dom: HashMap<BasicBlock<'ctx>, HashSet<BasicBlock<'ctx>>> = HashMap::new();
        dom.insert(entry, HashSet::from([entry]));
        for &i in &rpo {
            if blocks[i] != entry {
                dom.insert(blocks[i], reachable.clone());
            }
        }
        // One pass per reachable block is the classic convergence bound; a
        // function that somehow exceeds it is marked degenerate by declining.
        for _ in 0..rpo.len() + 1 {
            let mut changed = false;
            for &i in &rpo {
                let b = blocks[i];
                if b == entry {
                    continue;
                }
                let mut new_set: Option<HashSet<BasicBlock<'ctx>>> = None;
                for &p in &preds[i] {
                    let Some(dp) = dom.get(&blocks[p]) else { continue };
                    new_set = Some(match new_set {
                        None => dp.clone(),
                        Some(cur) => cur.intersection(dp).copied().collect(),
                    });
                }
                let Some(mut new_set) = new_set else { continue };
                new_set.insert(b);
                if dom.get(&b) != Some(&new_set) {
                    dom.insert(b, new_set);
                    changed = true;
                }
            }
            if !changed {
                return Ok(dom);
            }
        }
        Err("JX-METAL-STACK-DECLINED: dominance analysis did not converge; fall back to \
             JX-VM before guest effects"
            .to_string())
    }

    /// Whether block `a` dominates block `b` under a dominator-set map.
    ///
    /// A block with no entry — unreachable from the entry — is dominated by
    /// nothing, so a use in one declines the hoist.
    fn llvm_block_dominates(
        dom: &HashMap<BasicBlock<'ctx>, HashSet<BasicBlock<'ctx>>>,
        a: BasicBlock<'ctx>,
        b: BasicBlock<'ctx>,
    ) -> bool {
        dom.get(&b).map(|set| set.contains(&a)).unwrap_or(false)
    }

    /// Whether instruction `by` dominates instruction `u`.
    fn llvm_inst_dominated_by(
        dom: &HashMap<BasicBlock<'ctx>, HashSet<BasicBlock<'ctx>>>,
        u: InstructionValue<'ctx>,
        by: InstructionValue<'ctx>,
    ) -> bool {
        match (u.get_parent(), by.get_parent()) {
            (Some(ub), Some(bb)) => {
                if ub != bb {
                    Self::llvm_block_dominates(dom, bb, ub)
                } else {
                    Self::inst_precedes_in_block(by, u)
                }
            }
            _ => false,
        }
    }

    /// Whether `a` precedes `b` in their shared block (an instruction
    /// dominates itself).
    fn inst_precedes_in_block(a: InstructionValue<'ctx>, b: InstructionValue<'ctx>) -> bool {
        let mut cur = Some(a);
        while let Some(c) = cur {
            if c == b {
                return true;
            }
            cur = c.get_next_instruction();
        }
        false
    }

    /// Whether `v` is the buffer itself or a `getelementptr` chain rooted at
    /// it — the shape every access this lowering emits takes.
    fn derives_from_buffer(v: BasicValueEnum<'ctx>, root: InstructionValue<'ctx>) -> bool {
        Self::gep_path_from(v, root).is_some()
    }

    /// The GEP index chain from `root` to `v`: empty when `v` *is* the root,
    /// `None` when `v` is not derived from it.
    fn gep_path_from(v: BasicValueEnum<'ctx>, root: InstructionValue<'ctx>) -> Option<Vec<u32>> {
        if v.as_value_ref() == root.as_value_ref() {
            return Some(Vec::new());
        }
        let inst = Self::basic_value_as_instruction(v)?;
        if inst.get_opcode() != InstructionOpcode::GetElementPtr {
            return None;
        }
        let base = inst.get_operand(0).and_then(|op| op.value())?;
        let mut path = Self::gep_path_from(base, root)?;
        path.extend(inst.get_indices());
        Some(path)
    }

    /// The instruction an `AnyValueEnum` is, when it is one at all.
    ///
    /// A use's user arrives as an `AnyValueEnum`, whose constructor
    /// classifies by *type*: a pointer-typed instruction — a
    /// `getelementptr`, a `load`, a `ptrtoint` — arrives as a
    /// `PointerValue`, not an `InstructionValue`. Matching only that variant
    /// would misread every buffer access as a non-instruction user, so each
    /// variant's own `as_instruction` asks LLVM directly.
    fn any_value_as_instruction(v: AnyValueEnum<'ctx>) -> Option<InstructionValue<'ctx>> {
        match v {
            AnyValueEnum::InstructionValue(i) => Some(i),
            AnyValueEnum::PointerValue(p) => p.as_instruction(),
            AnyValueEnum::IntValue(i) => i.as_instruction(),
            AnyValueEnum::FloatValue(f) => f.as_instruction(),
            AnyValueEnum::PhiValue(p) => Some(p.as_instruction()),
            AnyValueEnum::ArrayValue(a) => a.as_instruction(),
            AnyValueEnum::StructValue(s) => s.as_instruction(),
            AnyValueEnum::VectorValue(v) => v.as_instruction(),
            AnyValueEnum::ScalableVectorValue(v) => v.as_instruction(),
            AnyValueEnum::FunctionValue(_) | AnyValueEnum::MetadataValue(_) => None,
        }
    }

    /// The instruction a basic value is, when it is one at all.
    ///
    /// `BasicValueEnum` has no instruction variant — a `getelementptr` result
    /// arrives as a `PointerValue` — so the conversion goes through each
    /// variant's own `as_instruction`. A constant, a parameter or a function
    /// is not an instruction and reads as `None`.
    fn basic_value_as_instruction(v: BasicValueEnum<'ctx>) -> Option<InstructionValue<'ctx>> {
        match v {
            BasicValueEnum::PointerValue(p) => p.as_instruction(),
            BasicValueEnum::IntValue(i) => i.as_instruction(),
            BasicValueEnum::FloatValue(f) => f.as_instruction(),
            BasicValueEnum::ArrayValue(a) => a.as_instruction(),
            BasicValueEnum::StructValue(s) => s.as_instruction(),
            BasicValueEnum::VectorValue(v) => v.as_instruction(),
            BasicValueEnum::ScalableVectorValue(v) => v.as_instruction(),
        }
    }

    /// Give one freshly built `alloca` the frame's standard alignment.
    ///
    /// `build_alloca` hands back a pointer, so the instruction is recovered
    /// through `as_instruction` before the alignment can be set. Every buffer
    /// this backend emits holds machine words, so
    /// [`NATIVE_ALLOCA_ALIGNMENT`] is right for all of them and over-aligning a
    /// narrower element costs at most a few bytes of padding.
    fn align_alloca(alloca: PointerValue<'ctx>) -> Result<(), String> {
        let inst = alloca
            .as_instruction()
            .ok_or("alloca is not an instruction")?;
        inst.set_alignment(NATIVE_ALLOCA_ALIGNMENT)
            .map_err(|e| e.to_string())
    }

    /// Byte size of one `alloca` instruction, or `None` when it is not a
    /// compile-time constant.
    ///
    /// Read off the allocated type (`LLVMGetAllocatedType` → `size_of`), so it
    /// covers every alloca the lowering emits without the guard needing to know
    /// which site produced it. A `None` means either an unsized type or a
    /// non-constant array length; both are unbounded from the guard's point of
    /// view and must decline.
    /// Byte size of one `alloca` instruction, or `None` when it is not a
    /// compile-time constant.
    ///
    /// Read off the allocated type (`LLVMGetAllocatedType`), so it covers every
    /// alloca the lowering emits without the guard needing to know which site
    /// produced it. A `None` means either an unsized type or a non-constant
    /// array length; both are unbounded from the guard's point of view and must
    /// decline.
    ///
    /// The size is computed structurally rather than through
    /// `BasicType::size_of`, because `LLVMSizeOf` yields a constant *expression*
    /// in LLVM 21 and `IntValue::get_zero_extended_constant` refuses anything
    /// that is not a plain constant int. The structural walk is also exact for
    /// the shapes this backend emits, and it is total: a scalable vector or an
    /// unrecognised kind returns `None` and the guard declines.
    fn alloca_bytes(inst: InstructionValue<'ctx>) -> Option<u64> {
        Self::type_bytes(inst.get_allocated_type().ok()?)
    }

    /// Byte size of a basic LLVM type, or `None` when it is not a fixed
    /// compile-time size.
    fn type_bytes(ty: BasicTypeEnum<'ctx>) -> Option<u64> {
        match ty {
            BasicTypeEnum::IntType(t) => Some(t.get_bit_width() as u64 / 8),
            BasicTypeEnum::FloatType(t) => Some(t.get_bit_width() as u64 / 8),
            BasicTypeEnum::PointerType(_) => Some(8),
            BasicTypeEnum::ArrayType(t) => {
                let elem = Self::type_bytes(t.get_element_type())?;
                (t.len() as u64).checked_mul(elem)
            }
            BasicTypeEnum::VectorType(t) => {
                let elem = Self::type_bytes(t.get_element_type())?;
                (t.get_size() as u64).checked_mul(elem)
            }
            BasicTypeEnum::StructType(t) => {
                // Every struct this backend allocates is the helper argument
                // block: 8-byte fields only, so the field sum is the size with
                // no padding to model. A struct with any other field would
                // still be summed conservatively here, and the per-allocation
                // and frame caps bound the result regardless.
                let mut total: u64 = 0;
                for f in t.get_field_types() {
                    total = total.checked_add(Self::type_bytes(f)?)?;
                }
                Some(total)
            }
            // A scalable vector's length is a runtime property: unbounded.
            BasicTypeEnum::ScalableVectorType(_) => None,
        }
    }

    /// Blocks of `func` that can reach themselves over the CFG.
    ///
    /// Tarjan's strongly-connected-components algorithm, iterative so a
    /// pathologically deep CFG cannot overflow the compiler's own stack. A
    /// block is in the answer exactly when it sits on a cycle — a nontrivial
    /// SCC, or a self-edge — and that is precisely the set of blocks whose
    /// allocas can execute more than once per invocation.
    ///
    /// A block whose terminator this function does not recognise is reported
    /// as cyclic: an edge the analysis cannot see is an edge it cannot rule
    /// out, and the guard must decline rather than admit on a guess.
    fn blocks_on_a_cycle(func: FunctionValue<'ctx>) -> HashSet<BasicBlock<'ctx>> {
        let blocks: Vec<BasicBlock<'ctx>> = func.get_basic_blocks();
        let index_of: HashMap<BasicBlock<'ctx>, usize> =
            blocks.iter().enumerate().map(|(i, &b)| (b, i)).collect();
        let mut succ: Vec<Vec<usize>> = Vec::with_capacity(blocks.len());
        let mut unknown: Vec<bool> = Vec::with_capacity(blocks.len());
        for b in &blocks {
            match Self::block_successors(*b) {
                Some(out) => {
                    unknown.push(false);
                    succ.push(
                        out.into_iter()
                            .filter_map(|s| index_of.get(&s).copied())
                            .collect(),
                    );
                }
                None => {
                    // Unrecognised terminator: no edge is known, so treat the
                    // block as if it could reach itself. The guard declines
                    // any alloca in it.
                    unknown.push(true);
                    succ.push(Vec::new());
                }
            }
        }

        // Iterative Tarjan. `call` is the explicit work stack: each frame is
        // (node, next successor to visit); `on_stack`/`indices`/`lowlink` are
        // the classic bookkeeping.
        let n = blocks.len();
        let mut indices = vec![usize::MAX; n];
        let mut lowlink = vec![usize::MAX; n];
        let mut on_stack = vec![false; n];
        let mut scc_stack: Vec<usize> = Vec::new();
        let mut next_index = 0usize;
        let mut cyclic: HashSet<BasicBlock<'ctx>> = HashSet::new();
        let mut call: Vec<(usize, usize)> = Vec::new();

        for root in 0..n {
            if indices[root] != usize::MAX { continue; }
            // An unrecognised terminator is its own one-block "cycle": the
            // guard declines any alloca in it, which is the safe answer.
            if unknown[root] {
                cyclic.insert(blocks[root]);
                continue;
            }
            indices[root] = next_index;
            lowlink[root] = next_index;
            next_index += 1;
            scc_stack.push(root);
            on_stack[root] = true;
            call.push((root, 0));
            while let Some(&mut (v, ref mut cursor)) = call.last_mut() {
                if *cursor < succ[v].len() {
                    let w = succ[v][*cursor];
                    *cursor += 1;
                    if indices[w] == usize::MAX {
                        indices[w] = next_index;
                        lowlink[w] = next_index;
                        next_index += 1;
                        scc_stack.push(w);
                        on_stack[w] = true;
                        call.push((w, 0));
                    } else if on_stack[w] {
                        lowlink[v] = lowlink[v].min(indices[w]);
                    }
                } else {
                    call.pop();
                    if lowlink[v] == indices[v] {
                        // Root of an SCC: pop it and decide whether it is a
                        // cycle. A single-node SCC is a cycle only when it has
                        // a self-edge.
                        let mut members = Vec::new();
                        while let Some(w) = scc_stack.pop() {
                            on_stack[w] = false;
                            members.push(w);
                            if w == v { break; }
                        }
                        let is_cycle = members.len() > 1
                            || succ[v].iter().any(|&w| w == v);
                        if is_cycle {
                            cyclic.extend(members.into_iter().map(|i| blocks[i]));
                        }
                    }
                    if let Some(&mut (parent, _)) = call.last_mut() {
                        lowlink[parent] = lowlink[parent].min(lowlink[v]);
                    }
                }
            }
        }
        cyclic
    }

    /// Successors of one LLVM block, or `None` when its terminator is not one
    /// this analysis understands.
    ///
    /// In LLVM a terminator's block operands *are* its successors, for every
    /// terminator this lowering emits — `br`, `switch`, `ret`, `unreachable`
    /// (and the `call` + `unreachable` pair a trap or deopt lowers to). The
    /// opcode is still checked so a future terminator shape (an `invoke`, an
    /// `indirectbr`) fails closed instead of silently losing an edge: a missing
    /// edge would make a looping block look acyclic and admit an unbounded
    /// alloca.
    fn block_successors(bb: BasicBlock<'ctx>) -> Option<Vec<BasicBlock<'ctx>>> {
        let term = bb.get_terminator()?;
        match term.get_opcode() {
            InstructionOpcode::Br
            | InstructionOpcode::Switch
            | InstructionOpcode::Return
            | InstructionOpcode::Unreachable => Some(
                term.get_operands()
                    .into_iter()
                    .flatten()
                    .filter_map(|op| op.block())
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Fold the emitted alloca storage into the frame size.
    ///
    /// [`Self::compute_frame_layout`] sizes the frame from spill slots before
    /// anything is lowered, so the buffers are invisible to it. This runs after
    /// lowering, adds their total to [`Self::frame_size`], and returns it. The
    /// total is what [`Self::ensure_bounded_native_stack`] bounds and what the
    /// packager and the tests read through
    /// [`Self::native_frame_alloca_bytes`].
    fn account_frame_allocas(&mut self, func: FunctionValue<'ctx>) -> u64 {
        let mut total: u64 = 0;
        for bb in func.get_basic_blocks() {
            for inst in bb.get_instructions() {
                if inst.get_opcode() != InstructionOpcode::Alloca { continue; }
                if let Some(bytes) = Self::alloca_bytes(inst) {
                    total = total.saturating_add(bytes);
                }
            }
        }
        self.frame_alloca_bytes = total;
        // The frame keeps its 16-byte alignment: the alloca total is rounded
        // up into it rather than appended raw.
        self.frame_size = self.frame_size.saturating_add(
            ((total + 15) & !15) as u32
        );
        total
    }

    /// Total `alloca` bytes accounted into the frame most recently lowered.
    ///
    /// Zero for a function that allocates nothing on the stack. Published so
    /// the packager and the tests can assert the frame accounting rather than
    /// infer it from the emitted IR.
    pub fn native_frame_alloca_bytes(&self) -> u64 {
        self.frame_alloca_bytes
    }

    /// Build one function body into an already-declared LLVM function.
    ///
    /// Every piece of per-function state is reset first: a multi-function
    /// image lowers several bodies through one builder, and a stale value map
    /// or block map would silently cross-link two functions' values.
    fn build_function_named(
        &mut self,
        mssa: &MssaFunction,
        func: FunctionValue<'ctx>,
    ) -> Result<(), String> {
        self.value_map.clear();
        self.block_map.clear();
        self.tail_block.clear();
        self.spill_slots.clear();
        self.pending_phis.clear();
        self.frame_base = None;
        self.frame_size = 0;
        self.frame_alloca_bytes = 0;
        self.next_spill_offset = 0;
        self.func_type = Some(self.lower_function_type(mssa));
        self.current_func = Some(func);

        // Literal-buffer folds are planned before anything is lowered:
        // `lower_alloc` has to know whether to emit an alloca or a reference
        // to the static image, and a folded store must be skipped rather than
        // emitted. Per-function state, so a multi-function image re-plans for
        // each body and never inherits the previous body's folds.
        self.literal_folds = Self::plan_literal_folds(mssa, self.literal_fold_min_elems);
        self.folded_stores.clear();
        for fold in self.literal_folds.values() {
            self.folded_stores.extend(fold.stores.iter().copied());
        }
        // Guarded-overflow folds are planned from the same machine form the
        // literal folds read, so both see the function that is about to be
        // lowered and neither inherits a previous body's plan. An exit that
        // transfers is excluded: its state map carries the recipe.
        self.overflow_folds = plan_overflow_folds(mssa, &self.transfer_records);
        self.folded_overflow.clear();
        self.overflow_ok.clear();
        self.transfer_avail = None;
        // The loop-body hoist decision, computed once per body from the MSSA
        // CFG (a superset of the lowered LLVM CFG's inter-block edges, so a
        // block it calls cyclic really is one). A previous body's answer
        // must never leak into this one.
        self.cyclic_mssa_blocks = Self::mssa_blocks_on_a_cycle(mssa);
        self.entry_reentered = Self::mssa_entry_reentered(mssa);
        self.hoisted_buffers.clear();
        for f in &self.overflow_folds {
            if let Some(ids) = mssa.blocks.get(&mssa.insts[&f.guard].block) {
                let start = ids.iter().position(|&i| i == f.sum);
                if let Some(start) = start {
                    let end = ids.iter().position(|&i| i == f.guard).unwrap_or(start);
                    for &i in &ids[start..=end] {
                        if i != f.sum && i != f.guard {
                            self.folded_overflow.insert(i);
                        }
                    }
                }
            }
        }

        // Calculate frame layout from spill slots
        self.compute_frame_layout(mssa);

        // Map MSSA blocks to LLVM blocks first, then position the builder at
        // the entry block so the frame alloca lands in a block that receives
        // a terminator (a block without one fails module verification).
        self.create_blocks(mssa)?;
        let entry_block = *self.block_map.get(&mssa.entry).ok_or("Missing entry block")?;
        self.entry_llvm_block = Some(entry_block);
        self.builder.position_at_end(entry_block);

        // Allocate frame base pointer (alloca for stack frame)
        let frame_ptr_type = self.context.ptr_type(AddressSpace::default());
        let frame_alloca = self
            .builder
            .build_alloca(frame_ptr_type, "frame_base")
            .map_err(|e| e.to_string())?;
        Self::align_alloca(frame_alloca)?;
        self.frame_base = Some(frame_alloca);

        // Allocate spill slots
        self.allocate_spill_slots(mssa)?;

        // Lower parameters
        self.lower_parameters(mssa, func)?;

        // C4 transfer availability: the index that decides whether a value a
        // transfer record names can be spilled at the exit block this lowering
        // emits. Built only when the image carries transfer records at all —
        // a function with no exit to transfer pays nothing for it.
        self.transfer_avail = if self.transfer_records.is_empty() {
            None
        } else {
            Some(TransferAvailability::build(mssa))
        };

        // Lower instructions in each block
        self.lower_instructions(mssa)?;

        // Lower terminators
        self.lower_terminators(mssa)?;

        // Fold the emitted stack buffers into the frame size, then admit the
        // frame: every alloca is counted, every non-entry one must sit in an
        // acyclic block, and the totals must stay inside the caps. A decline
        // here leaves the function unbuilt and the caller runs the VM.
        let frame_alloca_bytes = self.account_frame_allocas(func);
        Self::ensure_bounded_native_stack(mssa, func, frame_alloca_bytes)?;
        // The loop-body hoist is only half a decision: the emission-time
        // checks see the MSSA CFG, and this re-proves the soundness claims
        // against the IR that was actually built. A buffer that fails any
        // of them declines the function, exactly like the stack guard.
        self.verify_hoisted_allocas(func)?;

        // Verify function
        if func.verify(true) {
            Ok(())
        } else {
            Err("Function verification failed".to_string())
        }
    }

    /// Compute frame layout from spill slots.
    fn compute_frame_layout(&mut self, mssa: &MssaFunction) {
        let mut offset = 0i32;
        for slot in &mssa.spill_slots {
            // Align offset
            let align = slot.alignment as i32;
            offset = (offset + align - 1) & !(align - 1);
            self.next_spill_offset = offset;
            offset += slot.size as i32;
        }
        // Add callee-saved area (16 bytes for 2 GPRs)
        self.frame_size = ((offset + 15) & !15) as u32 + 16;
    }

    /// Allocate spill slots in the stack frame.
    fn allocate_spill_slots(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        let frame_ptr = self.frame_base.ok_or("No frame base")?;
        let i64_type = self.context.i64_type();

        for slot in &mssa.spill_slots {
            let offset = self.next_spill_offset;
            let _slot_ptr = unsafe {
                self.builder.build_gep(
                    i64_type,
                    frame_ptr,
                    &[self.context.i32_type().const_int(offset as u64, false)],
                    &format!("spill_{}", slot.slot_id),
                ).map_err(|e| e.to_string())?
            };
            // Store the spill slot pointer for later use
        }
        Ok(())
    }

    /// Create LLVM basic blocks for all MSSA blocks.
    fn create_blocks(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        let func = self.current_func.ok_or("No current function")?;

        for &block_id in mssa.blocks.keys() {
            let block_name = format!("block_{}", block_id.0);
            let llvm_block = self.context.append_basic_block(func, &block_name);
            self.block_map.insert(block_id, llvm_block);
            // Until a split repoints it, a block's tail is the block itself.
            self.tail_block.insert(block_id, llvm_block);
        }
        Ok(())
    }

    /// Lower function type from MSSA function signature.
    fn lower_function_type(&self, mssa: &MssaFunction) -> FunctionType<'ctx> {
        let param_types: Vec<BasicMetadataTypeEnum<'ctx>> = mssa
            .params
            .iter()
            .map(|(_, ty)| self.lower_mtype(*ty).into())
            .collect();

        if mssa.ret_ty == MType::Void {
            return self.context.void_type().fn_type(&param_types, false);
        }
        let ret_type = self.lower_mtype(mssa.ret_ty);
        match ret_type {
            BasicTypeEnum::IntType(t) => t.fn_type(&param_types, false),
            BasicTypeEnum::FloatType(t) => t.fn_type(&param_types, false),
            BasicTypeEnum::PointerType(t) => t.fn_type(&param_types, false),
            BasicTypeEnum::VectorType(t) => t.fn_type(&param_types, false),
            _ => self.context.void_type().fn_type(&param_types, false),
        }
    }

    /// Lower MSSA parameters to LLVM function arguments.
    fn lower_parameters(&mut self, mssa: &MssaFunction, func: FunctionValue<'ctx>) -> Result<(), String> {
        for (i, (mval_id, mtype)) in mssa.params.iter().enumerate() {
            let param = func.get_nth_param(i as u32).ok_or("Missing parameter")?;
            self.value_map.insert(*mval_id, param);
        }
        Ok(())
    }

    /// Lower all instructions in all blocks. Φ-nodes are created FIRST in
    /// their block (so their results are usable by the block's ordinary
    /// instructions), but their `incoming` operands are only added in a
    /// final pass, once every value in the function is mapped.
    fn lower_instructions(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        // Pass 1: create every φ node at the start of its (still empty) block.
        for (&block_id, inst_ids) in &mssa.blocks {
            let llvm_block = self.block_map.get(&block_id).copied().ok_or("Missing block")?;
            self.builder.position_at_end(llvm_block);
            for &inst_id in inst_ids {
                let inst = mssa.insts.get(&inst_id).ok_or("Missing instruction")?;
                if let MOp::Phi { .. } = &inst.op {
                    let phi_type = self.lower_mtype(inst.ty);
                    let phi = self
                        .builder
                        .build_phi(phi_type, &format!("phi_{}", inst_id.0))
                        .map_err(|e| e.to_string())?;
                    // `BasicValueEnum` has no PhiValue variant in this inkwell
                    // version; a phi is a basic value at the LLVM level.
                    let phi_enum = unsafe { BasicValueEnum::new(phi.as_value_ref()) };
                    self.value_map.insert(MValueId(inst_id.0), phi_enum);
                    self.pending_phis.push((inst_id, phi));
                }
            }
        }
        // Pass 2: ordinary instructions and terminators.
        for (&block_id, inst_ids) in &mssa.blocks {
            let llvm_block = self.block_map.get(&block_id).copied().ok_or("Missing block")?;
            self.builder.position_at_end(llvm_block);
            for &inst_id in inst_ids {
                let inst = mssa.insts.get(&inst_id).ok_or("Missing instruction")?;
                self.lower_mop(&inst.op, inst_id, inst.block)?;
            }
        }
        // Pass 3: fill in φ incoming operands (values + source blocks).
        self.lower_phi_incoming(mssa)?;
        Ok(())
    }

    /// Final pass: add each φ's incoming (value, source block) pairs.
    fn lower_phi_incoming(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        let pending = std::mem::take(&mut self.pending_phis);
        for (inst_id, phi) in pending {
            let inst = mssa.insts.get(&inst_id).ok_or("Missing phi")?;
            if let MOp::Phi { operands, .. } = &inst.op {
                let mut incoming: Vec<(&dyn BasicValue<'ctx>, BasicBlock<'ctx>)> = Vec::new();
                for (_, (src_block, val_id)) in operands {
                    // The real predecessor along this edge is the source
                    // block's TAIL (the sub-block holding its terminator after
                    // any helper-call/guard split), not the pre-split
                    // `block_map` entry. Naming the pre-split block both
                    // mismatches the φ's predecessors and can name a block
                    // that does not dominate the incoming value.
                    let src_llvm = self
                        .tail_block
                        .get(src_block)
                        .copied()
                        .or_else(|| self.block_map.get(src_block).copied());
                    if let (Some(val), Some(src_llvm)) = (self.value_map.get(val_id), src_llvm) {
                        incoming.push((val as &dyn BasicValue<'ctx>, src_llvm));
                    }
                }
                phi.add_incoming(&incoming);
            }
        }
        Ok(())
    }

    /// Lower a stack allocation: `alloca [count x ty]`, result is a pointer to
    /// element 0.
    ///
    /// The alloca lands in the entry block (the only block an `MOp::Alloc` is
    /// ever admitted into, and the first block `lower_instructions` visits), so
    /// the frame stays static. No object header is emitted: the buffer is
    /// private to this function, nothing outside it can observe a layout, and
    /// its length is the compile-time constant `count` — which is exactly why
    /// the collector can neither move nor scan it (M3 GC-pin contract).
    ///
    /// A buffer whose every element is a compile-time constant, and whose only
    /// other uses are element reads, is folded into one static image instead
    /// (see [`Self::plan_literal_folds`]): the same values, one global, no
    /// per-element stores.
    fn lower_alloc(&mut self, ty: MType, count: u32, inst_id: MInstId) -> Result<(), String> {
        if let Some(fold) = self.literal_folds.get(&MValueId(inst_id.0)).cloned() {
            return self.lower_folded_alloc(&fold, inst_id);
        }
        let elem_ty = self.lower_mtype(ty);
        let arr_ty = elem_ty.array_type(count);
        let alloca = self
            .builder
            .build_alloca(arr_ty, "jx_stack_buf")
            .map_err(|e| e.to_string())?;
        Self::align_alloca(alloca)?;
        self.value_map.insert(MValueId(inst_id.0), alloca.as_basic_value_enum());
        Ok(())
    }

    /// Lower a folded literal buffer: emit `[count x elem]` as an internal
    /// constant global and bind the buffer value to its element-0 pointer.
    ///
    /// The element-0 pointer (not the array pointer) is what the rest of the
    /// lowering expects: `lower_gep`/`lower_load`/`lower_store` all GEP in
    /// units of the element type from the buffer value, so pointing it at
    /// element 0 of the image keeps every consumer unchanged. The image is
    /// `constant` + `internal`, so it lands in rodata and is never written —
    /// which is exactly the guarantee the fold's use check established.
    fn lower_folded_alloc(&mut self, fold: &LiteralFold, inst_id: MInstId) -> Result<(), String> {
        let elem_ty = self.lower_mtype(fold.elem_ty);
        let arr_ty = elem_ty.array_type(fold.count);
        // Bit-exact by construction: each element constant is rebuilt from the
        // same `ConstImm` the folded store held, so a NaN payload survives.
        let mut elems: Vec<BasicValueEnum<'ctx>> = Vec::with_capacity(fold.count as usize);
        for imm in &fold.elems {
            elems.push(self.lower_const(fold.elem_ty, *imm)?);
        }
        let image = unsafe { ArrayValue::new_const_array(&arr_ty, &elems) };
        let name = format!("jx_lit_img_{}", self.fold_global_seq);
        self.fold_global_seq += 1;
        let global = self.module.add_global(arr_ty, None, &name);
        global.set_initializer(&image);
        global.set_constant(true);
        global.set_linkage(Linkage::Internal);
        global.set_alignment(Self::literal_fold_alignment(fold.elem_ty));
        global.set_unnamed_addr(true);

        // `[0, 0]`: dereference the array, then take element 0.
        let zero = self.context.i64_type().const_zero();
        let base = unsafe {
            self.builder
                .build_gep(arr_ty, global.as_pointer_value(), &[zero, zero], "jx_lit_base")
                .map_err(|e| e.to_string())?
        };
        if fold.fresh_copy {
            // A new private alloca for each invocation; never write to rodata.
            let private = self.builder.build_alloca(arr_ty, "jx_lit_fresh")
                .map_err(|e| e.to_string())?;
            Self::align_alloca(private)?;
            let align = Self::literal_fold_alignment(fold.elem_ty);
            let size = (fold.count as u64)
                .checked_mul(align as u64)
                .ok_or("literal memcpy size overflow")?;
            // LLVM's memcpy is an explicit memory-writing effect, replacing
            // precisely the contiguous initialization stores in MSSA.
            self.builder.build_memcpy(
                private, align, base, align,
                self.context.i64_type().const_int(size, false),
            ).map_err(|e| e.to_string())?;
            self.value_map.insert(MValueId(inst_id.0), private.as_basic_value_enum());
        } else {
            self.value_map.insert(MValueId(inst_id.0), base.as_basic_value_enum());
        }
        Ok(())
    }

    /// Plan literal-buffer folds for one MSSA function.
    ///
    /// Pure analysis — no LLVM values are created here, so a decline costs
    /// nothing and the caller can plan before any lowering happens. A buffer
    /// folds only when **all** of the following hold:
    ///
    /// 1. it is allocated in the entry block with at least `min_elems`
    ///    elements (`min_elems` is [`LITERAL_FOLD_MIN_ELEMS`] unless the
    ///    caller overrode the builder's threshold);
    /// 2. the instructions immediately following it are, in order,
    ///    `Const`/`Store` pairs covering offsets `0..count` with constants of
    ///    the buffer's element type (the exact shape the scalar bridge emits
    ///    for an array literal);
    /// 3. every other use of the buffer in the whole function is an element
    ///    read — a `Gep`/`Load`/`VecLoad` whose result is itself only read.
    ///
    /// Anything else (a hole, a non-constant element, an extra store, a value
    /// that escapes into a call, a deopt, a φ, an address-taken use) declines
    /// the fold and the per-element stores are emitted as before. The check
    /// is what makes the shared image unobservable: nothing can write it, and
    /// nothing outside the function can reach it.
    fn plan_literal_folds(mssa: &MssaFunction, min_elems: usize) -> HashMap<MValueId, LiteralFold> {
        let mut folds: HashMap<MValueId, LiteralFold> = HashMap::new();
        let Some(entry_insts) = mssa.blocks.get(&mssa.entry) else {
            return folds;
        };
        // Constant producers can be hoisted thousands of instructions ahead
        // of the literal. Index positions once; a linear search per element
        // would turn the 4096-element compile into quadratic work.
        let entry_pos: HashMap<MInstId, usize> = entry_insts.iter()
            .copied().enumerate().map(|(pos, id)| (id, pos)).collect();
        for (pos, &alloc_id) in entry_insts.iter().enumerate() {
            let Some(alloc_inst) = mssa.insts.get(&alloc_id) else {
                continue;
            };
            let MOp::Alloc { ty, count } = alloc_inst.op else {
                continue;
            };
            if count < min_elems as u32 {
                continue;
            }
            let alloc_val = MValueId(alloc_id.0);

            // (2) A contiguous, side-effect-free initializer sequence.
            // The frontend can either place Const immediately before each
            // Store, or hoist all numeric constants ABOVE the allocation.
            // Both are valid: an immediate constant has no observable effect.
            // We require every store's value to resolve to a prior immutable
            // entry-block Const, the same element type, exact offset k, and
            // the same private allocation. Any unexpected instruction aborts.
            let mut elems: Vec<ConstImm> = Vec::with_capacity(count as usize);
            let mut stores: Vec<MInstId> = Vec::with_capacity(count as usize);
            let mut p = pos + 1;
            let mut matched = true;
            for k in 0..count {
                // Handle the original immediate Const+Store pattern, but
                // only when the next store actually consumes that Const.
                // Unrelated instructions cannot be silently skipped.
                if let (Some(&cid), Some(&sid)) =
                    (entry_insts.get(p), entry_insts.get(p + 1))
                {
                    if matches!(
                        (mssa.insts.get(&cid).map(|i| &i.op),
                         mssa.insts.get(&sid).map(|i| &i.op)),
                        (Some(MOp::Const { .. }), Some(MOp::Store { val, .. }))
                            if *val == MValueId(cid.0)
                    ) {
                        p += 1;
                    }
                }
                let Some(&sid) = entry_insts.get(p) else {
                    matched = false;
                    break;
                };
                let Some(sinst) = mssa.insts.get(&sid) else {
                    matched = false;
                    break;
                };
                let MOp::Store { ty: sty, addr, offset, val } = sinst.op else {
                    matched = false;
                    break;
                };
                if sty != ty || addr != alloc_val || offset != k as i64 {
                    matched = false;
                    break;
                }
                let const_id = MInstId(val.0);
                let Some(cinst) = mssa.insts.get(&const_id) else {
                    matched = false;
                    break;
                };
                let MOp::Const { ty: cty, imm } = cinst.op else {
                    matched = false;
                    break;
                };
                // A constant in some future or foreign block cannot be
                // substituted here, even if its SSA value looks numeric:
                // require that the source executes earlier in this block.
                if cty != ty || Self::literal_const_of(ty, imm).is_none()
                    || cinst.block != mssa.entry
                    || !entry_pos.get(&const_id).is_some_and(|&defined| defined < p)
                {
                    matched = false;
                    break;
                }
                elems.push(imm);
                stores.push(sid);
                p += 1;
            }
            if !matched {
                continue;
            }

            // (3) no pointer escape: local writes use fresh backing.
            let folded: HashSet<MInstId> = stores.iter().copied().collect();
            let Some(use_kind) =
                classify_literal_buffer_uses(mssa, alloc_val, &folded, ty, count)
            else {
                continue;
            };
            folds.insert(
                alloc_val,
                LiteralFold {
                    elem_ty: ty,
                    count,
                    elems,
                    stores,
                    fresh_copy: use_kind == LiteralUseKind::PrivateMutable,
                },
            );
        }
        folds
    }

    /// Whether `(ty, imm)` is a literal that can live in a static image.
    ///
    /// `Undef` declines: an undef element has no fixed bit pattern, so an
    /// image would have to invent one and the program would observe a value
    /// the stores never wrote.
    fn literal_const_of(ty: MType, imm: ConstImm) -> Option<ConstImm> {
        match (ty, imm) {
            (MType::F64, ConstImm::Float(_)) => Some(imm),
            (MType::I64, ConstImm::Int(_)) | (MType::I32, ConstImm::Int(_)) => Some(imm),
            _ => None,
        }
    }

    /// Alignment of a folded image global, from its element type.
    fn literal_fold_alignment(ty: MType) -> u32 {
        match ty {
            MType::F64 | MType::I64 => 8,
            MType::I32 => 4,
            _ => 1,
        }
    }

    /// Lower GEP: `base + index` in units of `ty`.
    fn lower_gep(&mut self, ty: MType, base: MValueId, index: MValueId, inst_id: MInstId) -> Result<(), String> {
        let base_ptr = self.get_ptr_value(base)?;
        let idx = self.get_int_value(index)?;
        let gep = unsafe {
            self.builder
                .build_gep(self.lower_mtype(ty), base_ptr, &[idx], "gep")
                .map_err(|e| e.to_string())?
        };
        self.value_map.insert(MValueId(inst_id.0), gep.as_basic_value_enum());
        Ok(())
    }

    /// Lower terminators for all blocks.
    fn lower_terminators(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        for (&block_id, inst_ids) in &mssa.blocks {
            // Position at the block's tail (post-split continuation), so a
            // defensive terminator lands where the block's real instructions
            // live rather than in a pre-split prefix that already terminated.
            let llvm_block = self
                .tail_block
                .get(&block_id)
                .copied()
                .or_else(|| self.block_map.get(&block_id).copied())
                .ok_or("Missing block")?;
            self.builder.position_at_end(llvm_block);

            // Check if the last instruction is a terminator
            if let Some(&last_inst_id) = inst_ids.last() {
                let inst = mssa.insts.get(&last_inst_id);
                if let Some(inst) = inst {
                    // `Trap` and `Deopt` are terminators too: both lower to a
                    // call followed by `unreachable`, so appending another
                    // `unreachable` here would put a terminator in the middle
                    // of the block and fail module verification. `Guard` is
                    // NOT one — it traps on its fail edge and continues on its
                    // pass edge, so its block still needs a real terminator.
                    if matches!(inst.op, MOp::Ret { .. } | MOp::Jump { .. } | MOp::Br { .. }
                        | MOp::Switch { .. } | MOp::Throw { .. } | MOp::TryEnter { .. }
                        | MOp::Unreachable | MOp::Trap { .. } | MOp::Deopt { .. }) {
                        // Terminator already lowered in lower_mop
                        continue;
                    }
                }
            }

            // If no terminator, add unreachable
            self.builder.build_unreachable().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Lower a guarded-overflow fold to the LLVM overflow intrinsic.
    ///
    /// `llvm.sadd.with.overflow.i32` (and `ssub`/`smul`) returns
    /// `{i32 result, i1 overflow}`. The scalar ABI carries an `i32` as a
    /// sign-extended `i64`, so the operands truncate to `i32`, the wrapped
    /// result sign-extends back, and the overflow flag is the exact negation
    /// of the longhand in-range test the fold replaced: the `i64` sum of two
    /// sign-extended `i32`s is inside `i32` precisely when the `i32` add does
    /// not overflow.
    ///
    /// The `ok` word this leaves behind is an `i64` that is `1` when the add
    /// is exact and `0` when it is not — the same contract the longhand
    /// recipe's `nlo * nhi` had — so `lower_guard` truncates it to `i1`
    /// exactly as it truncated the recipe's own condition.
    fn lower_overflow_intrinsic(&mut self, fold: OverflowFold, inst_id: MInstId) -> Result<(), String> {
        let ctx = self.context;
        let i32_ty = ctx.i32_type();
        let i64_ty = ctx.i64_type();
        let a = *self
            .value_map
            .get(&fold.a)
            .ok_or_else(|| format!("overflow operand {} has no machine value", fold.a.0))?;
        let b = *self
            .value_map
            .get(&fold.b)
            .ok_or_else(|| format!("overflow operand {} has no machine value", fold.b.0))?;
        let BasicValueEnum::IntValue(a) = a else {
            return Err("overflow operand is not an integer".into());
        };
        let BasicValueEnum::IntValue(b) = b else {
            return Err("overflow operand is not an integer".into());
        };
        if a.get_type().get_bit_width() != 64 || b.get_type().get_bit_width() != 64 {
            return Err("overflow operand is not the scalar i64 ABI".into());
        }
        let a32 = self
            .builder
            .build_int_truncate(a, i32_ty, "ovf.a")
            .map_err(|e| e.to_string())?;
        let b32 = self
            .builder
            .build_int_truncate(b, i32_ty, "ovf.b")
            .map_err(|e| e.to_string())?;
        let name = match fold.kind {
            0 => "llvm.sadd.with.overflow.i32",
            1 => "llvm.ssub.with.overflow.i32",
            _ => "llvm.smul.with.overflow.i32",
        };
        let fty = ctx.struct_type(&[i32_ty.into(), ctx.bool_type().into()], false)
            .fn_type(&[i32_ty.into(), i32_ty.into()], false);
        let intrinsic = match self.module.get_function(name) {
            Some(f) => f,
            None => self.module.add_function(name, fty, None),
        };
        let call = self
            .builder
            .build_call(intrinsic, &[a32.into(), b32.into()], "ovf")
            .map_err(|e| e.to_string())?;
        let struct_val = match call.try_as_basic_value() {
            inkwell::values::ValueKind::Basic(v) => v.into_struct_value(),
            _ => return Err("the overflow intrinsic returned no struct".into()),
        };
        let wrapped = self
            .builder
            .build_extract_value(struct_val, 0, "ovf.wrapped")
            .map_err(|e| e.to_string())?
            .into_int_value();
        let flag = self
            .builder
            .build_extract_value(struct_val, 1, "ovf.flag")
            .map_err(|e| e.to_string())?
            .into_int_value();
        let exact = self
            .builder
            .build_not(flag, "ovf.exact")
            .map_err(|e| e.to_string())?;
        let ok = self
            .builder
            .build_int_z_extend(exact, i64_ty, "ovf.ok")
            .map_err(|e| e.to_string())?;
        let sum = self
            .builder
            .build_int_s_extend(wrapped, i64_ty, "ovf.sum")
            .map_err(|e| e.to_string())?;
        self.value_map.insert(MValueId(inst_id.0), sum.into());
        self.overflow_ok.insert(inst_id, ok.into());
        Ok(())
    }

    /// Lower a single MOp to LLVM IR.
    pub fn lower_mop(&mut self, op: &MOp, inst_id: MInstId, mssa_block: MBlockId) -> Result<(), String> {
        // A guarded-overflow fold removes the longhand in-range test: its
        // intermediates are gone, and the sum itself becomes the intrinsic.
        if self.folded_overflow.contains(&inst_id) {
            return Ok(());
        }
        if let Some(fold) = self.overflow_folds.iter().find(|f| f.sum == inst_id).copied() {
            return self.lower_overflow_intrinsic(fold, inst_id);
        }
        match op {
            MOp::Const { ty, imm } => {
                let val = self.lower_const(*ty, *imm)?;
                self.value_map.insert(MValueId(inst_id.0), val);
            }
            MOp::Add { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |b, x, y| b.build_int_add(x, y, "add"))?,
            MOp::Sub { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |b, x, y| b.build_int_sub(x, y, "sub"))?,
            MOp::Mul { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |b, x, y| b.build_int_mul(x, y, "mul"))?,
            MOp::Div { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |b, x, y| b.build_int_signed_div(x, y, "div"))?,
            MOp::FAdd { ty, a, b } => self.lower_binop_float(*ty, *a, *b, inst_id, |b, x, y| b.build_float_add(x, y, "fadd"))?,
            MOp::FSub { ty, a, b } => self.lower_binop_float(*ty, *a, *b, inst_id, |b, x, y| b.build_float_sub(x, y, "fsub"))?,
            MOp::FMul { ty, a, b } => self.lower_binop_float(*ty, *a, *b, inst_id, |b, x, y| b.build_float_mul(x, y, "fmul"))?,
            MOp::FDiv { ty, a, b } => self.lower_binop_float(*ty, *a, *b, inst_id, |b, x, y| b.build_float_div(x, y, "fdiv"))?,
            MOp::And { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |b, x, y| b.build_and(x, y, "and"))?,
            MOp::Or { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |b, x, y| b.build_or(x, y, "or"))?,
            MOp::Xor { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |b, x, y| b.build_xor(x, y, "xor"))?,
            MOp::Shl { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |b, x, y| b.build_left_shift(x, y, "shl"))?,
            MOp::Sar { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |b, x, y| b.build_right_shift(x, y, true, "sar"))?,
            MOp::ShrU { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |b, x, y| b.build_right_shift(x, y, false, "shru"))?,
            MOp::ICmp { op, ty, a, b } => self.lower_icmp(*op, *ty, *a, *b, inst_id)?,
            MOp::FCmp { op, a, b } => self.lower_fcmp(*op, *a, *b, inst_id)?,
            MOp::Load { ty, addr, offset } => self.lower_load(*ty, *addr, *offset, inst_id)?,
            MOp::Store { ty, addr, offset, val } => {
                // A store folded into a static literal image is not lowered:
                // the image already holds the value. Anything else is emitted
                // exactly as before.
                if self.folded_stores.contains(&inst_id) {
                    return Ok(());
                }
                self.lower_store(*ty, *addr, *offset, *val)?
            }
            MOp::Call { target, args, ret } => self.lower_call(*target, args, *ret, inst_id)?,
            MOp::DirectCall { func, args, ret } => self.lower_direct_call(*func, args, *ret, inst_id)?,
            MOp::HelperCall { helper, args, ret } => self.lower_helper_call(*helper, args, *ret, inst_id, mssa_block)?,
            MOp::Br { cond, then, els } => self.lower_br(*cond, *then, *els)?,
            MOp::Jump { target } => self.lower_jump(*target)?,
            MOp::Ret { val } => self.lower_ret(*val)?,
            MOp::Switch { disc, cases, default } => self.lower_switch(*disc, cases, *default)?,
            MOp::Throw { val } => self.lower_throw(*val, inst_id)?,
            MOp::TryEnter { body, catch, finally } => self.lower_try_enter(*body, *catch, *finally)?,
            MOp::Unreachable => { self.builder.build_unreachable().unwrap(); }
            MOp::Trap { trap_id } => {
                if !self.lower_vm_transfer(inst_id)? {
                    self.lower_trap(*trap_id)?;
                }
            }
            MOp::Deopt { continuation, values: _ } => {
                if !self.lower_vm_transfer(inst_id)? {
                    self.lower_deopt(*continuation)?;
                }
            }
            MOp::Guard { cond, trap } => self.lower_guard(*cond, *trap, inst_id, mssa_block)?,
            MOp::AddrOf { obj } => self.lower_addr_of(*obj, inst_id)?,
            MOp::GlobalBase { name } => self.lower_global_base(*name, inst_id)?,
            MOp::Phi { .. } => {
                // Created in pass 1 of `lower_instructions`; nothing to do here.
            }
            MOp::Gep { ty, base, index } => self.lower_gep(*ty, *base, *index, inst_id)?,
            MOp::Alloc { ty, count } => self.lower_alloc(*ty, *count, inst_id)?,
            MOp::Safepoint { id } => self.lower_safepoint(*id, inst_id, mssa_block)?,
            MOp::Box { val, ty: _ } => self.lower_box(*val, inst_id)?,
            MOp::Unbox { val, src: _ } => self.lower_unbox(*val, inst_id)?,
            MOp::Convert { from, to, val, js_to_int32 } => self.lower_convert(*from, *to, *val, *js_to_int32, inst_id)?,
            MOp::VecLoad { ty, addr, offset } => self.lower_vec_load(*ty, *addr, *offset, inst_id)?,
            MOp::VecStore { ty, addr, offset, val } => self.lower_vec_store(*ty, *addr, *offset, *val)?,
            MOp::VecBinOp { op, ty: _, a, b } => self.lower_vec_binop(*op, *a, *b, inst_id)?,
        }
        Ok(())
    }

    /// Lower MType to LLVM type.
    pub fn lower_mtype(&self, mtype: MType) -> BasicTypeEnum<'ctx> {
        match mtype {
            MType::I8 => self.context.i8_type().as_basic_type_enum(),
            MType::I16 => self.context.i16_type().as_basic_type_enum(),
            MType::I32 => self.context.i32_type().as_basic_type_enum(),
            MType::I64 => self.context.i64_type().as_basic_type_enum(),
            MType::F32 => self.context.f32_type().as_basic_type_enum(),
            MType::F64 => self.context.f64_type().as_basic_type_enum(),
            MType::Ptr => self.context.ptr_type(AddressSpace::default()).as_basic_type_enum(),
            MType::V128 => self.context.i32_type().vec_type(4).as_basic_type_enum(),
            MType::V256 => self.context.i32_type().vec_type(8).as_basic_type_enum(),
            MType::V512 => self.context.i32_type().vec_type(16).as_basic_type_enum(),
            // `Void` has no `BasicTypeEnum` representation; callers that need
            // a real type special-case it (see `lower_function_type`). The i8
            // placeholder is only reachable for Void-typed loads/stores,
            // which the MSSA verifier rejects.
            MType::Void => self.context.i8_type().as_basic_type_enum(),
        }
    }

    /// Get register class name for debug.
    pub fn lower_regclass(&self, rc: RegClass) -> String {
        match rc {
            RegClass::Gpr => "GPR".to_string(),
            RegClass::Fpr => "FPR".to_string(),
            RegClass::Vec => "VEC".to_string(),
            RegClass::Stack => "STACK".to_string(),
        }
    }

    /// Lower constant to LLVM value.
    fn lower_const(&mut self, ty: MType, imm: ConstImm) -> Result<BasicValueEnum<'ctx>, String> {
        match (ty, imm) {
            (MType::I8, ConstImm::Int(v)) => Ok(self.context.i8_type().const_int(v as u64, true).as_basic_value_enum()),
            (MType::I16, ConstImm::Int(v)) => Ok(self.context.i16_type().const_int(v as u64, true).as_basic_value_enum()),
            (MType::I32, ConstImm::Int(v)) => Ok(self.context.i32_type().const_int(v as u64, true).as_basic_value_enum()),
            (MType::I64, ConstImm::Int(v)) => Ok(self.context.i64_type().const_int(v as u64, true).as_basic_value_enum()),
            (MType::F32, ConstImm::Float(bits)) => Ok(self.context.f32_type().const_float(f32::from_bits(bits as u32) as f64).as_basic_value_enum()),
            (MType::F64, ConstImm::Float(bits)) => Ok(self.context.f64_type().const_float(f64::from_bits(bits)).as_basic_value_enum()),
            // Opaque pointers: a non-null pointer constant is an int-to-ptr.
            (MType::Ptr, ConstImm::Int(v)) => {
                let int_val = self.context.i64_type().const_int(v as u64, false);
                let ptr = self.builder
                    .build_int_to_ptr(int_val, self.context.ptr_type(AddressSpace::default()), "inttoptr")
                    .map_err(|e| e.to_string())?;
                Ok(ptr.as_basic_value_enum())
            }
            (MType::Ptr, ConstImm::Null) => Ok(self.context.ptr_type(AddressSpace::default()).const_null().as_basic_value_enum()),
            (MType::Ptr, ConstImm::Undef) => Ok(self.context.ptr_type(AddressSpace::default()).get_undef().as_basic_value_enum()),
            (MType::I8, ConstImm::Bool(v)) => Ok(self.context.i8_type().const_int(v as u64, false).as_basic_value_enum()),
            (MType::I32, ConstImm::Bool(v)) => Ok(self.context.i32_type().const_int(v as u64, false).as_basic_value_enum()),
            _ => Err(format!("Unsupported constant: {:?} {:?}", ty, imm)),
        }
    }

    /// Lower binary integer operation.
    fn lower_binop_int<F>(&mut self, _ty: MType, a: MValueId, b: MValueId, inst_id: MInstId, f: F) -> Result<(), String>
    where F: FnOnce(&Builder<'ctx>, IntValue<'ctx>, IntValue<'ctx>) -> Result<IntValue<'ctx>, inkwell::builder::BuilderError> {
        let a_val = self.get_int_value(a)?;
        let b_val = self.get_int_value(b)?;
        let result = f(&self.builder, a_val, b_val).map_err(|e| e.to_string())?;
        self.value_map.insert(MValueId(inst_id.0), result.as_basic_value_enum());
        Ok(())
    }

    /// Lower binary float operation.
    fn lower_binop_float<F>(&mut self, _ty: MType, a: MValueId, b: MValueId, inst_id: MInstId, f: F) -> Result<(), String>
    where F: FnOnce(&Builder<'ctx>, FloatValue<'ctx>, FloatValue<'ctx>) -> Result<FloatValue<'ctx>, inkwell::builder::BuilderError> {
        let a_val = self.get_float_value(a)?;
        let b_val = self.get_float_value(b)?;
        let result = f(&self.builder, a_val, b_val).map_err(|e| e.to_string())?;
        self.value_map.insert(MValueId(inst_id.0), result.as_basic_value_enum());
        Ok(())
    }

    /// Lower integer comparison.
    fn lower_icmp(&mut self, op: CmpOp, _ty: MType, a: MValueId, b: MValueId, inst_id: MInstId) -> Result<(), String> {
        let a_val = self.get_int_value(a)?;
        let b_val = self.get_int_value(b)?;
        let pred = match op {
            CmpOp::Eq => inkwell::IntPredicate::EQ,
            CmpOp::Ne => inkwell::IntPredicate::NE,
            CmpOp::Lt => inkwell::IntPredicate::SLT,
            CmpOp::Le => inkwell::IntPredicate::SLE,
            CmpOp::Gt => inkwell::IntPredicate::SGT,
            CmpOp::Ge => inkwell::IntPredicate::SGE,
            CmpOp::LtU => inkwell::IntPredicate::ULT,
            CmpOp::LeU => inkwell::IntPredicate::ULE,
            CmpOp::GtU => inkwell::IntPredicate::UGT,
            CmpOp::GeU => inkwell::IntPredicate::UGE,
        };
        let cmp = self.builder.build_int_compare(pred, a_val, b_val, "icmp").map_err(|e| e.to_string())?;
        // MSSA comparison results are I8; LLVM compares produce i1 — zext.
        let result = self.builder.build_int_z_extend(cmp, self.context.i8_type(), "icmp8").map_err(|e| e.to_string())?;
        self.value_map.insert(MValueId(inst_id.0), result.as_basic_value_enum());
        Ok(())
    }

    /// Lower float comparison.
    fn lower_fcmp(&mut self, op: FCmpOp, a: MValueId, b: MValueId, inst_id: MInstId) -> Result<(), String> {
        let a_val = self.get_float_value(a)?;
        let b_val = self.get_float_value(b)?;
        let pred = match op {
            FCmpOp::Oeq => inkwell::FloatPredicate::OEQ,
            FCmpOp::One => inkwell::FloatPredicate::ONE,
            FCmpOp::Olt => inkwell::FloatPredicate::OLT,
            FCmpOp::Ole => inkwell::FloatPredicate::OLE,
            FCmpOp::Ogt => inkwell::FloatPredicate::OGT,
            FCmpOp::Oge => inkwell::FloatPredicate::OGE,
            FCmpOp::Ueq => inkwell::FloatPredicate::UEQ,
            FCmpOp::Une => inkwell::FloatPredicate::UNE,
            FCmpOp::Ult => inkwell::FloatPredicate::ULT,
            FCmpOp::Ule => inkwell::FloatPredicate::ULE,
            FCmpOp::Ugt => inkwell::FloatPredicate::UGT,
            FCmpOp::Uge => inkwell::FloatPredicate::UGE,
            FCmpOp::Ord => inkwell::FloatPredicate::ORD,
            FCmpOp::Uno => inkwell::FloatPredicate::UNO,
        };
        let cmp = self.builder.build_float_compare(pred, a_val, b_val, "fcmp").map_err(|e| e.to_string())?;
        let result = self.builder.build_int_z_extend(cmp, self.context.i8_type(), "fcmp8").map_err(|e| e.to_string())?;
        self.value_map.insert(MValueId(inst_id.0), result.as_basic_value_enum());
        Ok(())
    }

    /// Lower load instruction.
    fn lower_load(&mut self, ty: MType, addr: MValueId, offset: i64, inst_id: MInstId) -> Result<(), String> {
        let addr_val = self.get_ptr_value(addr)?;
        let gep = if offset != 0 {
            let offset_val = self.context.i64_type().const_int(offset as u64, false);
            unsafe { self.builder.build_gep(self.lower_mtype(ty), addr_val, &[offset_val], "load_gep").unwrap() }
        } else {
            addr_val
        };
        let loaded = self.builder.build_load(self.lower_mtype(ty), gep, "load").map_err(|e| e.to_string())?;
        self.value_map.insert(MValueId(inst_id.0), loaded);
        Ok(())
    }

    /// Lower store instruction.
    fn lower_store(&mut self, ty: MType, addr: MValueId, offset: i64, val: MValueId) -> Result<(), String> {
        let addr_val = self.get_ptr_value(addr)?;
        let val_val = self.value_map.get(&val).ok_or("Missing value for store")?;
        let gep = if offset != 0 {
            let offset_val = self.context.i64_type().const_int(offset as u64, false);
            unsafe { self.builder.build_gep(self.lower_mtype(ty), addr_val, &[offset_val], "store_gep").unwrap() }
        } else {
            addr_val
        };
        self.builder.build_store(gep, *val_val).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Lower call instruction.
    fn lower_call(&mut self, target: MValueId, args: &[MValueId], ret: MType, inst_id: MInstId) -> Result<(), String> {
        let target_val = self.value_map.get(&target).ok_or("Missing call target")?;
        let arg_vals: Vec<BasicMetadataValueEnum<'ctx>> = args.iter()
            .map(|a| self.value_map.get(a).ok_or_else(|| "Missing call arg".to_string()).map(|v| (*v).into()))
            .collect::<Result<Vec<_>, String>>()?;

        // LLVM 15+: indirect calls go through `build_indirect_call` with an
        // explicit function type (the `CallableValue` API is gone).
        if !target_val.is_pointer_value() {
            return Err("Call target is not a pointer".to_string());
        }
        let target_ptr = target_val.into_pointer_value();
        let param_types: Vec<BasicMetadataTypeEnum<'ctx>> = args.iter()
            .map(|a| self.value_map.get(a).ok_or_else(|| "Missing call arg".to_string()).map(|v| v.get_type().into()))
            .collect::<Result<Vec<_>, String>>()?;
        let fn_type = if ret == MType::Void {
            self.context.void_type().fn_type(&param_types, false)
        } else {
            self.lower_mtype(ret).fn_type(&param_types, false)
        };
        let call_site = self.builder.build_indirect_call(
            fn_type,
            target_ptr,
            &arg_vals,
            "call",
        ).map_err(|e| e.to_string())?;

        if ret != MType::Void {
            let result = match call_site.try_as_basic_value() {
                ValueKind::Basic(v) => v,
                _ => return Err("Call returned void".to_string()),
            };
            self.value_map.insert(MValueId(inst_id.0), result);
        }
        Ok(())
    }

    /// The in-module symbol a `MOp::DirectCall` names.
    ///
    /// Key `0` is the ENTRY function — the driver derives its dispatch symbol
    /// from the entry block id — and `k` is companion `k`. Both live in the
    /// same module (declared up front by [`Self::build_image`]), so a direct
    /// call never becomes an unresolved external.
    fn function_symbol(&self, func: u32) -> String {
        let key = if func == 0 { self.entry_key } else { func };
        format!("jx_func_{key}")
    }

    /// Coerce `v` to `target`, inserting the conversion the two types imply.
    ///
    /// Cross-class conversions (integer ↔ float) are REFUSED: the ABI must
    /// match at admission, and inventing a conversion here would change the
    /// value's meaning rather than its representation. A refusal declines the
    /// unit, which falls back to the JX-VM.
    fn coerce_to(
        &self,
        v: BasicValueEnum<'ctx>,
        target: BasicTypeEnum<'ctx>,
        what: &str,
    ) -> Result<BasicValueEnum<'ctx>, String> {
        let src = v.get_type();
        if src == target {
            return Ok(v);
        }
        match (src, target) {
            (BasicTypeEnum::IntType(s), BasicTypeEnum::IntType(t)) => {
                let iv = v.into_int_value();
                if s.get_bit_width() < t.get_bit_width() {
                    self.builder
                        .build_int_s_extend(iv, t, "abi.sext")
                        .map(|e| e.as_basic_value_enum())
                        .map_err(|e| e.to_string())
                } else {
                    self.builder
                        .build_int_truncate(iv, t, "abi.trunc")
                        .map(|e| e.as_basic_value_enum())
                        .map_err(|e| e.to_string())
                }
            }
            (BasicTypeEnum::FloatType(s), BasicTypeEnum::FloatType(t)) => {
                let fv = v.into_float_value();
                if s.get_bit_width() < t.get_bit_width() {
                    self.builder
                        .build_float_ext(fv, t, "abi.fpext")
                        .map(|e| e.as_basic_value_enum())
                        .map_err(|e| e.to_string())
                } else {
                    self.builder
                        .build_float_trunc(fv, t, "abi.fptrunc")
                        .map(|e| e.as_basic_value_enum())
                        .map_err(|e| e.to_string())
                }
            }
            (BasicTypeEnum::PointerType(_), BasicTypeEnum::IntType(t)) => self
                .builder
                .build_ptr_to_int(v.into_pointer_value(), t, "abi.ptrtoint")
                .map(|e| e.as_basic_value_enum())
                .map_err(|e| e.to_string()),
            (BasicTypeEnum::IntType(_), BasicTypeEnum::PointerType(_)) => self
                .builder
                .build_int_to_ptr(v.into_int_value(), target.into_pointer_type(), "abi.inttoptr")
                .map(|e| e.as_basic_value_enum())
                .map_err(|e| e.to_string()),
            // Opaque pointers are all one type; anything else (vectors,
            // structs) has no defined ABI coercion here.
            (BasicTypeEnum::PointerType(_), BasicTypeEnum::PointerType(_)) => Ok(v),
            _ => Err(format!("{what}: cannot coerce {src:?} to {target:?}")),
        }
    }

    /// Reinterpret an i64 machine word as the MSSA type a helper returns.
    fn word_to_mtype(
        &self,
        word: IntValue<'ctx>,
        ty: MType,
        what: &str,
    ) -> Result<BasicValueEnum<'ctx>, String> {
        let ctx = self.context;
        match ty {
            MType::I64 => Ok(word.as_basic_value_enum()),
            MType::I8 | MType::I16 | MType::I32 => self
                .builder
                .build_int_truncate(word, self.lower_mtype(ty).into_int_type(), "abi.trunc")
                .map(|e| e.as_basic_value_enum())
                .map_err(|e| e.to_string()),
            MType::F64 => self
                .builder
                .build_cast(InstructionOpcode::BitCast, word.as_basic_value_enum(), ctx.f64_type(), "abi.bitcast")
                .map_err(|e| e.to_string()),
            MType::F32 => {
                let narrow = self
                    .builder
                    .build_int_truncate(word, ctx.i32_type(), "abi.trunc")
                    .map_err(|e| e.to_string())?;
                self.builder
                    .build_cast(InstructionOpcode::BitCast, narrow.as_basic_value_enum(), ctx.f32_type(), "abi.bitcast")
                    .map_err(|e| e.to_string())
            }
            MType::Ptr => self
                .builder
                .build_int_to_ptr(word, ctx.ptr_type(AddressSpace::default()), "abi.inttoptr")
                .map(|e| e.as_basic_value_enum())
                .map_err(|e| e.to_string()),
            MType::V128 | MType::V256 | MType::V512 => {
                Err(format!("{what}: vector result has no machine-word form"))
            }
            MType::Void => Err(format!("{what}: void result has no machine-word form")),
        }
    }

    /// Lower a direct call to another function of the SAME native image.
    ///
    /// The callee is resolved by symbol inside the module, so no function
    /// pointer is materialised and no relocation is needed. Arguments are
    /// coerced to the callee's declared parameter types; a mismatch that
    /// cannot be represented declines the unit.
    fn lower_direct_call(
        &mut self,
        func: u32,
        args: &[MValueId],
        ret: MType,
        inst_id: MInstId,
    ) -> Result<(), String> {
        let name = self.function_symbol(func);
        let callee = self
            .module
            .get_function(&name)
            .ok_or_else(|| format!("direct call target {name} is not part of the native image"))?;
        let n_params = callee.count_params();
        if n_params as usize != args.len() {
            return Err(format!(
                "direct call to {name}: {} arguments for {n_params} parameters",
                args.len()
            ));
        }
        let mut arg_vals: Vec<BasicMetadataValueEnum<'ctx>> = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
            let v = *self
                .value_map
                .get(a)
                .ok_or_else(|| format!("Missing direct-call argument {a:?}"))?;
            let pty = callee
                .get_nth_param(i as u32)
                .ok_or("missing direct-call parameter")?
                .get_type();
            let coerced = self.coerce_to(v, pty, &format!("direct call to {name}"))?;
            arg_vals.push(coerced.into());
        }
        let site = self
            .builder
            .build_call(callee, &arg_vals, "direct_call")
            .map_err(|e| e.to_string())?;
        if ret != MType::Void {
            let result = match site.try_as_basic_value() {
                ValueKind::Basic(v) => v,
                _ => return Err(format!("direct call to {name} returned void")),
            };
            // The callee's declared return type is authoritative; adapt it to
            // the type the caller's SSA expects.
            let want = self.lower_mtype(ret);
            let result = if result.get_type() == want {
                result
            } else {
                self.coerce_to(result, want, &format!("direct call to {name} result"))?
            };
            self.value_map.insert(MValueId(inst_id.0), result);
        }
        Ok(())
    }

    /// Lower a generic runtime-helper call (C6 §3–§5).
    ///
    /// Shape: alloca a `RuntimeHelperArgs`-shaped block, store the argument
    /// words and `argc`, `call i64 @jx_rt_<name>(ptr block)`, then dispatch on
    /// the status — `JX_RT_OK` (0) yields `block.ret`, `JX_RT_THROWN` (-1)
    /// yields `block.thrown`, and any reserved code traps (deopt to the
    /// generic path) rather than guessing. The call site is recorded as a GC
    /// safepoint whose machine map covers the live values plus the block
    /// itself (C6 §4: the block is a typed root set).
    ///
    /// The shims behind these symbols are not written yet (C6 §8 item 1), so
    /// today every helper call is an unresolved external and the unit declines
    /// to the JX-VM before any of this code runs — which is why the block's
    /// slots are machine words: the canonical tagged-`Value` payload is
    /// process-internal and owned by the shim, not by the emitter.
    fn lower_helper_call(
        &mut self,
        helper: u32,
        args: &[MValueId],
        ret: MType,
        inst_id: MInstId,
        mssa_block: MBlockId,
    ) -> Result<(), String> {
        use crate::backend::metal_dispatch::{
            helper_arg_kinds, helper_wire_arity, runtime_helper_from_dispatch_id,
            runtime_helper_symbol, HelperArgKind, JX_RT_OK, JX_RT_THROWN,
            RUNTIME_HELPER_MAX_ARGS, WIRE_OBJECT,
        };
        // Buffers this call site hoisted out of a loop body, recorded with
        // the callee once the call exists (below). The proof
        // (`verify_hoisted_allocas`) needs all three: the buffer, the block
        // whose iteration owns it, and the one helper allowed to receive it.
        let mut hoisted: Vec<(InstructionValue<'ctx>, BasicBlock<'ctx>)> = Vec::new();
        let id = runtime_helper_from_dispatch_id(helper)
            .ok_or_else(|| format!("runtime helper dispatch id {helper:#x} has no table row"))?;
        let symbol = runtime_helper_symbol(id)
            .ok_or_else(|| format!("runtime helper {id:?} has no extern \"C\" symbol"))?;
        // The wire encoding of every slot must be pinned before a single
        // store is emitted. A helper with no specified encoding declines
        // here rather than guessing a tag that only surfaces as a wrong
        // value once someone writes the shim.
        //
        // `helper_wire_arity` is the authority on shape: how many leading
        // slots are fixed, and whether the call site may append a tail. A
        // non-variadic helper keeps the exact-arity check it always had — a
        // wider call to it is a caller bug, not a convention. A variadic one
        // accepts any width at or above its fixed slots, because the tail is
        // carried by the argc/args-pointer header rather than by block slots.
        let (fixed, variadic) = helper_wire_arity(id).ok_or_else(|| {
            format!(
                "runtime helper {symbol}: no native wire encoding is specified for its arguments; \
                 falling back to JX-VM bytecode"
            )
        })?;
        let kinds = helper_arg_kinds(id).ok_or_else(|| {
            format!(
                "runtime helper {symbol}: no native wire encoding is specified for its arguments; \
                 falling back to JX-VM bytecode"
            )
        })?;
        if kinds.len() != fixed {
            // An internal invariant, not a caller error: the two declarations
            // are written next to each other and are checked against each
            // other by `metal_dispatch`'s own tests.
            return Err(format!(
                "runtime helper {symbol}: wire arity declares {fixed} fixed slots but pins {}",
                kinds.len()
            ));
        }
        if args.len() < fixed {
            return Err(format!(
                "runtime helper {symbol}: wire encoding specifies {fixed} fixed argument slots, got {}",
                args.len()
            ));
        }
        if !variadic && args.len() != fixed {
            return Err(format!(
                "runtime helper {symbol}: wire encoding specifies {fixed} argument slots, got {}",
                args.len()
            ));
        }
        // A variadic helper's block carries the fixed slots plus a two-slot
        // tail header (argc, args pointer). The tail itself is unbounded — a
        // JS call is not bounded by the block — so it lives in a separate
        // buffer and only the header must fit.
        if variadic && fixed + 2 > RUNTIME_HELPER_MAX_ARGS {
            return Err(format!(
                "runtime helper {symbol}: {fixed} fixed slots plus the 2-slot tail header exceed \
                 the {RUNTIME_HELPER_MAX_ARGS}-slot block"
            ));
        }
        // The tail: every slot past the fixed ones, all tagged JS values.
        let tail = &args[fixed..];
        let tail_len = tail.len();
        // Slots the block actually carries. For a variadic helper the tail
        // header is always present — a zero-argument call encodes `argc = 0`
        // and a null pointer, which is a well-formed empty tail rather than
        // an absent one.
        let block_slots = if variadic { fixed + 2 } else { fixed };

        let ctx = self.context;
        let word = ctx.i64_type();
        // `{ [6 x i64] words, [6 x i64] tags, i64 argc, i64 ret, i64 ret_tag,
        //    i64 thrown, i64 thrown_tag }` — the machine-word projection of
        //    `RuntimeHelperArgs` (136 bytes, 8-byte aligned, `#[repr(C)]`).
        let block_ty = ctx.struct_type(
            &[
                word.array_type(RUNTIME_HELPER_MAX_ARGS as u32).as_basic_type_enum(),
                word.array_type(RUNTIME_HELPER_MAX_ARGS as u32).as_basic_type_enum(),
                word.as_basic_type_enum(),
                word.as_basic_type_enum(),
                word.as_basic_type_enum(),
                word.as_basic_type_enum(),
                word.as_basic_type_enum(),
            ],
            false,
        );
        // A call site inside a loop body would allocate this block once per
        // iteration, and the frame would grow without bound. When the hoist
        // decision admits it, the block is emitted in the entry block instead:
        // one storage instance serves every iteration, and
        // `verify_hoisted_allocas` re-proves against the emitted IR that no
        // iteration can tell the difference. `helper_buffer_hoistable` is
        // fail-closed — a cyclic call site it cannot clear keeps the block
        // here, where the stack guard declines it exactly as before.
        let block_bytes = Self::type_bytes(block_ty.as_basic_type_enum()).unwrap_or(u64::MAX);
        let hoist_block = self.helper_buffer_hoistable(mssa_block, block_bytes);
        let origin = self
            .builder
            .get_insert_block()
            .ok_or("JX-METAL-STACK-DECLINED: no insert block to hoist a helper buffer from")?;
        if hoist_block {
            self.position_at_entry_top();
        }
        let block = self
            .builder
            .build_alloca(block_ty, "rt_block")
            .map_err(|e| e.to_string())?;
        Self::align_alloca(block)?;
        if hoist_block {
            self.builder.position_at_end(origin);
            if let Some(inst) = block.as_instruction() {
                hoisted.push((inst, origin));
            }
        }
        let words_ptr = self
            .builder
            .build_struct_gep(block_ty, block, 0, "rt_words")
            .map_err(|e| e.to_string())?;
        let tags_ptr = self
            .builder
            .build_struct_gep(block_ty, block, 1, "rt_tags")
            .map_err(|e| e.to_string())?;
        let argc_ptr = self
            .builder
            .build_struct_gep(block_ty, block, 2, "rt_argc")
            .map_err(|e| e.to_string())?;
        let ret_ptr = self
            .builder
            .build_struct_gep(block_ty, block, 3, "rt_ret")
            .map_err(|e| e.to_string())?;
        let ret_tag_ptr = self
            .builder
            .build_struct_gep(block_ty, block, 4, "rt_ret_tag")
            .map_err(|e| e.to_string())?;
        let thrown_ptr = self
            .builder
            .build_struct_gep(block_ty, block, 5, "rt_thrown")
            .map_err(|e| e.to_string())?;
        let thrown_tag_ptr = self
            .builder
            .build_struct_gep(block_ty, block, 6, "rt_thrown_tag")
            .map_err(|e| e.to_string())?;

        // Zero the whole block first. The block is a typed root set that a
        // safepoint's stack map covers, so an uninitialised tag is not merely
        // untidy — it is a root the collector would have to guess about.
        // `WIRE_UNDEFINED` is 0, so a raw slot's tag is exactly "no tag"
        // without a separate store.
        let zero_array = word.array_type(RUNTIME_HELPER_MAX_ARGS as u32).const_zero();
        for base in [words_ptr, tags_ptr] {
            self.builder
                .build_store(base, zero_array)
                .map_err(|e| e.to_string())?;
        }
        for p in [argc_ptr, ret_ptr, ret_tag_ptr, thrown_ptr, thrown_tag_ptr] {
            self.builder
                .build_store(p, word.const_zero())
                .map_err(|e| e.to_string())?;
        }

        // Store each FIXED argument: its machine word, and its tag when the slot
        // is tagged. A raw slot's tag stays `WIRE_UNDEFINED`, which the shim
        // never reads.
        for (i, (a, kind)) in args.iter().zip(kinds.iter()).enumerate() {
            let v = *self
                .value_map
                .get(a)
                .ok_or_else(|| format!("Missing runtime-helper argument {a:?}"))?;
            let w = self.coerce_to(v, word.as_basic_type_enum(), &format!("runtime helper {symbol}"))?;
            let slot = unsafe {
                self.builder
                    .build_gep(word, words_ptr, &[word.const_int(i as u64, false)], "rt_arg")
                    .map_err(|e| e.to_string())?
            };
            self.builder
                .build_store(slot, w)
                .map_err(|e| e.to_string())?;
            if *kind == HelperArgKind::Tagged {
                // The tag comes from the argument's own machine type. For the
                // one family this is pinned for, a tagged slot is a scalar
                // value: an integer word or a double. Anything else declines
                // rather than being encoded under a tag it does not have.
                let tag = Self::wire_tag_for_value(v).ok_or_else(|| {
                    format!(
                        "runtime helper {symbol}: argument {i} is a tagged JS value but its \
                         machine type has no wire tag; falling back to JX-VM bytecode"
                    )
                })?;
                let tslot = unsafe {
                    self.builder
                        .build_gep(word, tags_ptr, &[word.const_int(i as u64, false)], "rt_arg_tag")
                        .map_err(|e| e.to_string())?
                };
                self.builder
                    .build_store(tslot, word.const_int(tag, false))
                    .map_err(|e| e.to_string())?;
            }
        }

        // The variadic tail, in its own buffer.
        //
        // One flat `2 * tail_len` word allocation: `[words[0..n], tags[0..n]]`.
        // A single pointer is what the wire carries, so the layout has to be
        // derivable from the pointer alone — two separate allocas would leave
        // the tag array at an address the shim cannot compute. The buffer is
        // an alloca in this frame: it dies with the frame, the shim never
        // stores it, and a safepoint's stack map covers it (below) so a
        // moving collection can find every tagged word in it.
        //
        // An empty tail stores a null pointer rather than a zero-length
        // alloca's address: the shim's header check is
        // `argc > 0 ⇒ args_ptr != 0`, and a dangling non-null pointer would
        // make an empty tail look like a malformed one.
        let mut tail_buffer: Option<PointerValue<'ctx>> = None;
        if variadic && tail_len > 0 {
            // The tail buffer is a second loop-body allocation at a call
            // site inside a cycle, so it takes the same hoist decision as the
            // block above — with its own size against the per-allocation cap.
            // A tail too large to hoist keeps its alloca here, where the
            // stack guard declines the whole unit: the generic path is the
            // answer, not a partial hoist.
        let tail_bytes = (tail_len as u64).saturating_mul(2 * 8);
        let hoist_tail = self.helper_buffer_hoistable(mssa_block, tail_bytes);
        let tail_origin = self
            .builder
            .get_insert_block()
            .ok_or("JX-METAL-STACK-DECLINED: no insert block to hoist a helper tail buffer from")?;
        if hoist_tail {
            self.position_at_entry_top();
        }
        let buf = self
            .builder
            .build_array_alloca(
                word,
                word.const_int((2 * tail_len) as u64, false),
                "rt_tail_args",
            )
            .map_err(|e| e.to_string())?;
        Self::align_alloca(buf)?;
        if hoist_tail {
            self.builder.position_at_end(tail_origin);
            if let Some(inst) = buf.as_instruction() {
                hoisted.push((inst, tail_origin));
            }
        }
            for (i, a) in tail.iter().enumerate() {
                let v = *self
                    .value_map
                    .get(a)
                    .ok_or_else(|| format!("Missing runtime-helper argument {a:?}"))?;
                let w = self.coerce_to(v, word.as_basic_type_enum(), &format!("runtime helper {symbol}"))?;
                let tag = Self::wire_tag_for_value(v).ok_or_else(|| {
                    format!(
                        "runtime helper {symbol}: tail argument {i} is a tagged JS value but its \
                         machine type has no wire tag; falling back to JX-VM bytecode"
                    )
                })?;
                let wslot = unsafe {
                    self.builder
                        .build_gep(word, buf, &[word.const_int(i as u64, false)], "rt_tail_word")
                        .map_err(|e| e.to_string())?
                };
                self.builder.build_store(wslot, w).map_err(|e| e.to_string())?;
                let tslot = unsafe {
                    self.builder
                        .build_gep(
                            word,
                            buf,
                            &[word.const_int((tail_len + i) as u64, false)],
                            "rt_tail_tag",
                        )
                        .map_err(|e| e.to_string())?
                };
                self.builder
                    .build_store(tslot, word.const_int(tag, false))
                    .map_err(|e| e.to_string())?;
            }
            tail_buffer = Some(buf);
        }

        // The tail header, in the two slots after the fixed ones. Both are
        // raw machine words: the shim reads them with `arg_word`, which
        // ignores the tag.
        if variadic {
            let argc_slot = unsafe {
                self.builder
                    .build_gep(
                        word,
                        words_ptr,
                        &[word.const_int(fixed as u64, false)],
                        "rt_tail_argc",
                    )
                    .map_err(|e| e.to_string())?
            };
            self.builder
                .build_store(argc_slot, word.const_int(tail_len as u64, false))
                .map_err(|e| e.to_string())?;
            let ptr_slot = unsafe {
                self.builder
                    .build_gep(
                        word,
                        words_ptr,
                        &[word.const_int((fixed + 1) as u64, false)],
                        "rt_tail_ptr",
                    )
                    .map_err(|e| e.to_string())?
            };
            let ptr_word = match tail_buffer {
                Some(buf) => self
                    .builder
                    .build_ptr_to_int(buf, word, "rt_tail_addr")
                    .map_err(|e| e.to_string())?,
                None => word.const_zero(),
            };
            self.builder
                .build_store(ptr_slot, ptr_word)
                .map_err(|e| e.to_string())?;
        }

        self.builder
            .build_store(argc_ptr, word.const_int(block_slots as u64, false))
            .map_err(|e| e.to_string())?;

        // `i64 jx_rt_<name>(ptr)` — declared, never defined here.
        let fn_ty = ctx.i64_type().fn_type(&[ctx.ptr_type(AddressSpace::default()).into()], false);
        let callee = self.get_or_create_runtime_function(symbol, fn_ty);
        // The call exists now, so the hoisted buffers can name their one
        // legitimate recipient. A declaration with no body is the runtime
        // helper; anything else would be a call this frame cannot reason
        // about, and the proof below rejects it.
        for (alloca, origin) in hoisted {
            self.hoisted_buffers.push(HoistedBuffer { alloca, origin, callee });
        }
        let status = match self
            .builder
            .build_call(callee, &[block.into()], "rt_status")
            .map_err(|e| e.to_string())?
            .try_as_basic_value()
        {
            ValueKind::Basic(v) => v.into_int_value(),
            _ => return Err("runtime helper returned no status".to_string()),
        };

        // C4/C6 §4: the call site is a safepoint. Its machine map covers the
        // live values plus the argument block, which is itself a typed root
        // set. The block root is recorded under a reserved synthetic id: no
        // PC-SSA value owns it, and the artifact stack map has no slot for a
        // whole-block root yet.
        //
        // A variadic helper's tail buffer is a second such root. It holds
        // tagged JS words in this frame, so a collection that moves them must
        // be able to find them; recording the buffer's base address under its
        // own reserved id is what makes the frame's root set complete. The
        // ids are reserved rather than derived so no PC-SSA value can collide
        // with them.
        let mut entries: Vec<(MValueId, BasicValueEnum<'ctx>)> =
            self.value_map.iter().map(|(k, v)| (*k, *v)).collect();
        entries.push((HELPER_BLOCK_ROOT, block.as_basic_value_enum()));
        if let Some(buf) = tail_buffer {
            entries.push((HELPER_TAIL_ROOT, buf.as_basic_value_enum()));
        }
        self.safepoint_maps.push(SafepointMachineMap {
            safepoint: inst_id,
            block: mssa_block,
            entries,
        });

        // Dispatch on the status: OK, THROWN, or FALLBACK. Both non-OK
        // statuses leave this unit — it carries no exceptional edge for a
        // helper throw and no deopt frame for a fallback yet — so both trap
        // to the generic path rather than inventing a value.
        //
        // The success condition also refuses a result tagged as a bare object
        // index. Compiled Metal code's only object currency is a root handle
        // (`WIRE_ROOT`), which is a machine word; an `ObjectRef` index is not
        // stable across a moving collection, so handing one to compiled code
        // would be a latent use-after-move. Loading the tag before the branch
        // is safe: the block is zero-initialised, so a non-OK status reads 0
        // and the combined condition is false either way.
        let func = self.current_func.ok_or("No current function")?;
        let ok_block = ctx.append_basic_block(func, "rt_ok");
        let exit_block = ctx.append_basic_block(func, "rt_exit");
        let ret_tag = self
            .builder
            .build_load(word, ret_tag_ptr, "rt_ret_tag")
            .map_err(|e| e.to_string())?
            .into_int_value();
        let is_object_result = self
            .builder
            .build_int_compare(
                inkwell::IntPredicate::EQ,
                ret_tag,
                word.const_int(WIRE_OBJECT, false),
                "rt_ret_is_object",
            )
            .map_err(|e| e.to_string())?;
        let is_ok = self
            .builder
            .build_int_compare(
                inkwell::IntPredicate::EQ,
                status,
                word.const_int(JX_RT_OK as u64, true),
                "rt_is_ok",
            )
            .map_err(|e| e.to_string())?;
        let not_object = self
            .builder
            .build_not(is_object_result, "rt_ret_not_object")
            .map_err(|e| e.to_string())?;
        let take_ok = self
            .builder
            .build_and(is_ok, not_object, "rt_take_ok")
            .map_err(|e| e.to_string())?;
        self.builder
            .build_conditional_branch(take_ok, ok_block, exit_block)
            .map_err(|e| e.to_string())?;

        // Exit path FIRST: this unit carries no exceptional edge for a
        // helper throw and no deopt frame for a fallback, so it traps (deopt
        // to the generic path) instead of inventing a value. The exceptional
        // edge lands with the shim (C6 §5); the fallback edge lands with the
        // continuation producer's transfer stub.
        //
        // The two non-OK statuses are not the same event, so the exit splits
        // on the status before anything is lowered. A helper that THREW
        // completed exceptionally: the thrown word is a real JS value sitting
        // in the block the safepoint map already covers, and the continuation
        // resumes in the exceptional-completion phase. A helper that FELL
        // BACK did not complete at all: there is no thrown value and no phase
        // to name, only a request to re-run the unit generically. Labelling
        // either as the other would hand the VM a continuation that does not
        // describe what happened.
        self.builder.position_at_end(exit_block);
        let is_thrown = self
            .builder
            .build_int_compare(
                inkwell::IntPredicate::EQ,
                status,
                word.const_int(JX_RT_THROWN as u64, true),
                "rt_is_thrown",
            )
            .map_err(|e| e.to_string())?;
        let thrown_block = ctx.append_basic_block(func, "rt_thrown");
        let fallback_block = ctx.append_basic_block(func, "rt_fallback");
        self.builder
            .build_conditional_branch(is_thrown, thrown_block, fallback_block)
            .map_err(|e| e.to_string())?;

        // Exceptional edge. The producer's record names the MSSA values live
        // at this call — the receiver, the key, the accumulator — and the
        // phase it carries is the exceptional one. When it exists the
        // transfer hands the VM that state; when it does not, the generic
        // trap stays, which is the always-correct fallback.
        self.builder.position_at_end(thrown_block);
        if !self.lower_vm_transfer(inst_id)? {
            self.lower_trap(HELPER_THROWN_TRAP_ID)?;
        }

        // Fallback edge. Nothing completed, so there is nothing to carry and
        // no phase to name: the unit traps to the generic path exactly as it
        // always has.
        self.builder.position_at_end(fallback_block);
        self.lower_trap(HELPER_THROWN_TRAP_ID)?;

        // Success path LAST, so the builder is left positioned here and the
        // instructions that follow the call in the same MSSA block continue
        // down the ok path. Positioning the ok path first would strand them
        // after the exit block's `unreachable`, which is invalid IR.
        self.builder.position_at_end(ok_block);
        // The ok block is now this MSSA block's tail: its terminator and any
        // following same-block instructions land here, so it — not the
        // pre-split `block_map` entry — is the real predecessor of this
        // block's successors.
        self.tail_block.insert(mssa_block, ok_block);
        if ret != MType::Void {
            // A root handle is a machine word (an index into the active
            // scope's table), so it lowers exactly like any other i64; the
            // tag check above is what keeps it from being confused with a
            // scalar or with a bare object index.
            let w = self
                .builder
                .build_load(word, ret_ptr, "rt_ret_word")
                .map_err(|e| e.to_string())?
                .into_int_value();
            let v = self.word_to_mtype(w, ret, &format!("runtime helper {symbol} result"))?;
            self.value_map.insert(MValueId(inst_id.0), v);
        }
        Ok(())
    }

    /// The wire tag a tagged helper argument carries, derived from the
    /// machine type of the value being passed.
    ///
    /// Only the two types the scalar native path produces are encodable: an
    /// integer word is [`WIRE_INT32`] (the wire decodes it as a sign-extended
    /// `i32`, and a word outside `i32` range fails to decode — fail-closed),
    /// and a double is [`WIRE_F64`]. Pointers and vectors have no tag: a
    /// helper that needs them stays on the JX-VM path.
    fn wire_tag_for_value(v: BasicValueEnum<'ctx>) -> Option<u64> {
        use crate::backend::metal_dispatch::{WIRE_F64, WIRE_INT32};
        match v.get_type() {
            BasicTypeEnum::IntType(t) if t.get_bit_width() == 64 => Some(WIRE_INT32),
            BasicTypeEnum::FloatType(_) => Some(WIRE_F64),
            _ => None,
        }
    }

    /// Convert an MSSA branch/guard condition into the `i1` a conditional
    /// branch consumes, applying `ToBoolean` semantics for the machine types
    /// that carry a JS value directly.
    ///
    /// The bytecode `Jcc`/guard contract is "branch if `ToBoolean(cond)`"
    /// (`vm/opcodes.rs`), and the bytecode→PC-SSA lowering passes the
    /// condition through untyped (`lower/bytecode_to_pcssa.rs`), so the
    /// machine type here is whatever produced it:
    ///
    /// * `i1` — already a predicate; used unchanged.
    /// * `i8`/`i16`/`i32`/`i64` — a boolean-valued word (an `ICmp` result or a
    ///   0/1 flag), the shape every admitted scalar comparison lowers to.
    ///   Truncated to `i1`, exactly as before.
    /// * `f64`/`f32` — a JS *number*. `ToBoolean(number)` is false exactly for
    ///   `+0`, `-0` and `NaN`, which is `fcmp one <v>, 0.0` ("ordered and not
    ///   equal"): NaN is unordered so it fails, `-0.0 == 0.0` so both zeroes
    ///   fail, and every other value passes. No user code runs, so this needs
    ///   no helper and has no side effect — the numeric half of the truthiness
    ///   table (`runtime/coercion.rs::to_boolean`) lowered inline.
    /// * `ptr` — a *boxed* JS value (the bytecode boundary type). Its
    ///   `ToBoolean` is not derivable from the machine word alone: the
    ///   truthiness table dispatches on the value's tag, and a boundary
    ///   pointer carries no tag the emitter can read soundly. The sole
    ///   authority for that decision is the `jx_rt_to_boolean` runtime helper,
    ///   which is not pinned yet (no wire encoding, no shim — see
    ///   `metal_dispatch::helper_wire_arity`). Probing a tag word here would
    ///   read an unestablished representation and could branch on garbage, so
    ///   the unit declines to JX-VM bytecode instead: the VM re-runs the branch
    ///   with full `ToBoolean` semantics, side effects (an object's `valueOf`,
    ///   were one ever reachable) included. Declining is the sound choice;
    ///   guessing a tag is not.
    /// * vectors — no scalar boolean form; declined.
    fn lower_cond_to_bool(&mut self, cond: MValueId) -> Result<IntValue<'ctx>, String> {
        let v = *self
            .value_map
            .get(&cond)
            .ok_or_else(|| format!("Missing branch condition: {cond:?}"))?;
        let ctx = self.context;
        match v {
            BasicValueEnum::IntValue(i) => {
                if i.get_type().get_bit_width() == 1 {
                    Ok(i)
                } else {
                    self.builder
                        .build_int_truncate(i, ctx.bool_type(), "cond")
                        .map_err(|e| e.to_string())
                }
            }
            BasicValueEnum::FloatValue(f) => {
                // `ToBoolean(number)`: false for +0, -0 and NaN; true otherwise.
                let wide = if f.get_type() == ctx.f64_type() {
                    f
                } else {
                    self.builder
                        .build_float_ext(f, ctx.f64_type(), "cond.fpext")
                        .map_err(|e| e.to_string())?
                };
                let zero = ctx.f64_type().const_float(0.0);
                self.builder
                    .build_float_compare(
                        inkwell::FloatPredicate::ONE,
                        wide,
                        zero,
                        "cond.tobool",
                    )
                    .map_err(|e| e.to_string())
            }
            BasicValueEnum::PointerValue(_) => Err(format!(
                "branch condition {cond:?} is a boxed JS value: ToBoolean needs the \
                 jx_rt_to_boolean runtime helper, which has no pinned wire encoding yet; \
                 falling back to JX-VM bytecode"
            )),
            _ => Err(format!(
                "branch condition {cond:?} has no scalar boolean form; falling back to JX-VM bytecode"
            )),
        }
    }

    /// Lower conditional branch.
    fn lower_br(&mut self, cond: MValueId, then: MBlockId, els: MBlockId) -> Result<(), String> {
        let cond_val = self.lower_cond_to_bool(cond)?;
        let then_block = self.block_map.get(&then).ok_or("Missing then block")?;
        let else_block = self.block_map.get(&els).ok_or("Missing else block")?;
        self.builder.build_conditional_branch(cond_val, *then_block, *else_block).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Lower unconditional jump.
    fn lower_jump(&mut self, target: MBlockId) -> Result<(), String> {
        let target_block = self.block_map.get(&target).ok_or("Missing target block")?;
        self.builder.build_unconditional_branch(*target_block).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Lower return.
    fn lower_ret(&mut self, val: Option<MValueId>) -> Result<(), String> {
        match val {
            Some(v) => {
                let ret_val = self.value_map.get(&v).ok_or("Missing return value")?;
                self.builder.build_return(Some(ret_val)).map_err(|e| e.to_string())?;
            }
            None => {
                self.builder.build_return(None).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Lower switch.
    fn lower_switch(&mut self, disc: MValueId, cases: &[(i64, MBlockId)], default: MBlockId) -> Result<(), String> {
        let disc_val = self.get_int_value(disc)?;
        let default_block = *self.block_map.get(&default).ok_or("Missing default block")?;
        let mut llvm_cases = Vec::with_capacity(cases.len());
        for (value, block) in cases {
            let case_val = self.context.i64_type().const_int(*value as u64, true);
            let target_block = *self.block_map.get(block).ok_or("Missing case block")?;
            llvm_cases.push((case_val, target_block));
        }
        self.builder
            .build_switch(disc_val, default_block, &llvm_cases)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Lower throw.
    ///
    /// A throw is an exceptional exit, and the thrown value is an MSSA value,
    /// so the producer's exit state map names it among the values live at
    /// this instruction. When a record exists the continuation — the thrown
    /// value included — is handed to the JX-VM under the
    /// exceptional-completion phase and the native frame returns the
    /// receiver's verdict rather than abandoning control. Without one the
    /// generic runtime trap stays: `jx_throw` reports the throw to whatever
    /// runtime is installed and the frame ends, which is always correct.
    ///
    /// The callee's parameter type is the thrown value's own machine type.
    /// Declaring a fixed one instead would emit a call whose argument no
    /// callee reads whenever the value is not that type — malformed IR that
    /// the verifier rejects and that a linker would happily ship. Two throws
    /// of different machine types in one unit cannot share a declaration, so
    /// that conflict is an error and the unit falls back to bytecode rather
    /// than being emitted wrong.
    fn lower_throw(&mut self, val: MValueId, inst_id: MInstId) -> Result<(), String> {
        if self.lower_vm_transfer(inst_id)? {
            return Ok(());
        }
        let val_val = *self.value_map.get(&val).ok_or("Missing throw value")?;
        let ctx = self.context;
        let fn_ty = ctx
            .void_type()
            .fn_type(&[val_val.get_type().into()], false);
        let throw_fn = match self.module.get_function("jx_throw") {
            Some(existing) => {
                if existing.get_type() != fn_ty {
                    return Err(
                        "jx_throw is already declared with a signature this throw cannot use; \
                         falling back to JX-VM bytecode"
                            .to_string(),
                    );
                }
                existing
            }
            None => self
                .module
                .add_function("jx_throw", fn_ty, None),
        };
        self.builder.build_call(throw_fn, &[val_val.into()], "throw").map_err(|e| e.to_string())?;
        self.builder.build_unreachable().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Lower try-enter.
    fn lower_try_enter(&mut self, body: MBlockId, catch: MBlockId, finally: Option<MBlockId>) -> Result<(), String> {
        let body_block = self.block_map.get(&body).ok_or("Missing body block")?;
        self.builder.build_unconditional_branch(*body_block).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Lower trap.
    /// Lower an exit that hands its continuation to the JX-VM.
    ///
    /// Returns `true` when the transfer was emitted. `false` means this exit
    /// has no admissible record, and the caller must keep the generic runtime
    /// trap — the always-correct fallback.
    ///
    /// The record the producer built names *logical* locations. This backend
    /// emits its own frame, so before the call it reconciles the map to the
    /// locations it actually produced: one spill array in the entry block, one
    /// 8-byte slot per live value, and a frame pointer that is one past the end
    /// of that array so every slot sits at a negative, 8-aligned offset from
    /// it. That is the C4 state reconciliation — the packager must never hand
    /// the receiver a location the emitted code did not write.
    ///
    /// Each spilled word also carries its payload tag: an integer word stays an
    /// integer word, and a pointer word becomes a root handle the receiver
    /// resolves and pins. The tag is stamped from the machine value this
    /// backend produced, which is the only party that knows what the word is.
    fn lower_vm_transfer(&mut self, inst_id: MInstId) -> Result<bool, String> {
        let Some(mut record) = self.transfer_records.get(&inst_id).cloned() else {
            return Ok(false);
        };

        // Distinct live values, in the record's own order, so the producer and
        // the receiver agree on which slot is which.
        let mut order: Vec<MValueId> = Vec::new();
        for v in &record.values {
            if !order.iter().any(|o| o.0 == v.value_id) {
                order.push(MValueId(v.value_id));
            }
        }
        let n = order.len();
        if n == 0 {
            // Nothing to hand over: the generic trap stays.
            return Ok(false);
        }

        // C4 availability: every value the record names must have a machine
        // value HERE — in a block that dominates this exit. The producer's
        // liveness is MSSA-level, so a loop-carried value that is live on the
        // pass path can be named by a record whose exit leaves on the fail
        // path, where that value has no machine value at all. Spilling it
        // anyway emits IR the verifier rejects ("Instruction does not
        // dominate all uses"), or fails outright when its defining block has
        // not been lowered yet. An exit that cannot hand over its full
        // recorded state keeps the generic runtime trap — the always-correct
        // fallback — and never emits a record referencing a missing value.
        let Some(avail) = self.transfer_avail.as_ref() else {
            return Ok(false);
        };
        for value in &order {
            if !self.value_map.contains_key(value)
                || !avail.value_available_at(*value, inst_id)
            {
                return Ok(false);
            }
        }
        // The GC-ref rows are reconciled against the same spilled slots, so a
        // ref naming a value the record's value rows never carried would leave
        // the reconciliation below with no slot to point at.
        for r in &record.gc_refs {
            if !order.iter().any(|o| o.0 == r.value_id) {
                return Ok(false);
            }
        }

        let ctx = self.context;
        let i64_ty = ctx.i64_type();
        let func = self.current_func.ok_or("No current function")?;
        let entry = func
            .get_first_basic_block()
            .ok_or("the function has no entry block")?;
        // The spill array belongs in the entry block so it is one stable frame
        // slot regardless of which block the exit sits in. It goes *before*
        // the entry's terminator: an alloca appended after a branch is
        // unreachable code, and the verifier rejects the whole function.
        let resume = self.builder.get_insert_block();
        match entry.get_terminator() {
            Some(term) => self.builder.position_before(&term),
            None => self.builder.position_at_end(entry),
        }
        let spill = self
            .builder
            .build_alloca(i64_ty.array_type(n as u32), "jx_transfer_spill")
            .map_err(|e| e.to_string())?;
        Self::align_alloca(spill)?;
        // One past the end of the array: slot `i` is then at `-8*(n-i)` from
        // the pointer the receiver is handed, which is exactly the negative,
        // 8-aligned, in-frame form the continuation vocabulary expresses.
        let frame_end = unsafe {
            self.builder
                .build_gep(
                    i64_ty,
                    spill,
                    &[i64_ty.const_int(n as u64, false)],
                    "jx_transfer_frame",
                )
                .map_err(|e| e.to_string())?
        };
        if let Some(block) = resume {
            self.builder.position_at_end(block);
        }

        // The payload tag each spilled word carries, keyed by value id. It is
        // derived here, from the machine value this backend actually produced,
        // because the producer's record names logical state and cannot know
        // which words are root handles.
        let mut tags: HashMap<u32, u32> = HashMap::new();
        for (i, value) in order.iter().enumerate() {
            let raw = *self
                .value_map
                .get(value)
                .ok_or_else(|| format!("transfer value {} has no machine value", value.0))?;
            let (word, tag) = self.transfer_word(raw)?;
            tags.insert(value.0, tag);
            let slot = unsafe {
                self.builder
                    .build_gep(
                        i64_ty,
                        spill,
                        &[i64_ty.const_int(i as u64, false)],
                        "jx_transfer_slot",
                    )
                    .map_err(|e| e.to_string())?
            };
            self.builder
                .build_store(slot, word)
                .map_err(|e| e.to_string())?;
        }

        // Reconcile the record to the frame just emitted.
        record.frame_size = ((n * 8 + 15) & !15) as u32;
        let slot_offset = |i: usize| -> i32 { -8 * (n - i) as i32 };
        let slot_of = |value_id: u32| -> usize {
            order
                .iter()
                .position(|o| o.0 == value_id)
                .expect("every recorded value was spilled")
        };
        // The tag travels with the location it describes: the receiver reads
        // the tag first and the word second, so a spilled pointer is a root
        // handle and a spilled integer is an integer word — never a guess.
        let tag_of = |value_id: u32| -> u32 {
            *tags
                .get(&value_id)
                .expect("every recorded value was spilled and tagged")
        };
        for v in record.values.iter_mut() {
            v.kind = crate::backend::llvm::gc::LOC_KIND_STACK;
            v.reg_or_const = 0;
            v.offset = slot_offset(slot_of(v.value_id));
            v.reserved = tag_of(v.value_id);
        }
        for r in record.gc_refs.iter_mut() {
            r.kind = crate::backend::llvm::gc::LOC_KIND_STACK;
            r.reg_or_const = 0;
            r.offset = slot_offset(slot_of(r.value_id));
            r.reserved = tag_of(r.value_id);
        }

        let gc = crate::backend::llvm::gc::LlvmGc::new(ctx);
        match gc.emit_transfer_stub(&self.module, &self.builder, &record, frame_end)? {
            crate::backend::llvm::gc::TransferStubOutcome::Emitted { verdict, .. } => {
                self.build_transfer_return(verdict)?;
                Ok(true)
            }
            crate::backend::llvm::gc::TransferStubOutcome::Declined { .. } => Ok(false),
        }
    }

    /// Terminate a transferred exit with the native function's own return.
    ///
    /// The receiver's verdict rides back in that return value when the function
    /// returns an integer, because the caller is the party that has to act on
    /// it. For any other return type the value is a zero of that type: after a
    /// transfer the native frame has no JS result to give — the VM produced
    /// it — and what matters is that the frame *returns*, so the owner of the
    /// JX-VM regains control with a defined continuation instead of an
    /// `unreachable`.
    fn build_transfer_return(
        &mut self,
        verdict: inkwell::values::IntValue<'ctx>,
    ) -> Result<(), String> {
        let ret_ty = self
            .func_type
            .ok_or("No function type")?
            .get_return_type();
        let value: Option<inkwell::values::BasicValueEnum<'ctx>> = match ret_ty {
            None => None,
            Some(inkwell::types::BasicTypeEnum::IntType(t)) => {
                if t.get_bit_width() == 32 {
                    Some(verdict.into())
                } else {
                    Some(
                        self.builder
                            .build_int_z_extend(verdict, t, "transfer_verdict")
                            .map_err(|e| e.to_string())?
                            .into(),
                    )
                }
            }
            Some(other) => Some(self.zero_value(other)?),
        };
        self.builder
            .build_return(value.as_ref().map(|v| v as &dyn inkwell::values::BasicValue<'_>))
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// The all-zero value of `ty`.
    fn zero_value(
        &self,
        ty: inkwell::types::BasicTypeEnum<'ctx>,
    ) -> Result<inkwell::values::BasicValueEnum<'ctx>, String> {
        Ok(match ty {
            inkwell::types::BasicTypeEnum::IntType(t) => t.const_int(0, false).into(),
            inkwell::types::BasicTypeEnum::FloatType(t) => t.const_float(0.0).into(),
            inkwell::types::BasicTypeEnum::PointerType(t) => t.const_null().into(),
            inkwell::types::BasicTypeEnum::VectorType(t) => t.const_zero().into(),
            inkwell::types::BasicTypeEnum::ArrayType(t) => t.const_zero().into(),
            inkwell::types::BasicTypeEnum::StructType(t) => t.const_zero().into(),
            other => {
                return Err(format!("no zero value exists for machine type {other:?}"))
            }
        })
    }

    /// Reinterpret a machine value as the 64-bit word a transfer slot holds,
    /// together with the payload tag that says what the word is.
    ///
    /// An integer machine value transfers as an integer word
    /// ([`PAYLOAD_TAG_I64`](crate::backend::mssa::continuation::PAYLOAD_TAG_I64));
    /// a pointer machine value transfers as a root handle
    /// ([`PAYLOAD_TAG_PTR_ROOT`](crate::backend::mssa::continuation::PAYLOAD_TAG_PTR_ROOT)),
    /// because the word is the object reference the receiver resolves and pins
    /// in the receiving heap. The tag is derived from the value itself, so the
    /// two can never disagree.
    ///
    /// Anything else — a float bit pattern, a vector — has no honest wire form:
    /// the exit keeps its generic runtime trap rather than handing the receiver
    /// a word it would have to guess about.
    fn transfer_word(
        &self,
        value: inkwell::values::BasicValueEnum<'ctx>,
    ) -> Result<(inkwell::values::IntValue<'ctx>, u32), String> {
        use crate::backend::mssa::continuation::{PAYLOAD_TAG_I64, PAYLOAD_TAG_PTR_ROOT};
        let ctx = self.context;
        match value {
            inkwell::values::BasicValueEnum::IntValue(v) => {
                let width = v.get_type().get_bit_width();
                let word = if width == 64 {
                    v
                } else if width < 64 {
                    self.builder
                        .build_int_z_extend(v, ctx.i64_type(), "transfer_word")
                        .map_err(|e| e.to_string())?
                } else {
                    self.builder
                        .build_int_truncate(v, ctx.i64_type(), "transfer_word")
                        .map_err(|e| e.to_string())?
                };
                Ok((word, PAYLOAD_TAG_I64))
            }
            inkwell::values::BasicValueEnum::PointerValue(v) => {
                // The pointer is never dereferenced here: the slot holds the
                // word, and the receiver resolves it as an object reference in
                // the heap it owns. A moving collection cannot invalidate it,
                // because the receiver pins it before anything can move.
                let word = self
                    .builder
                    .build_ptr_to_int(v, ctx.i64_type(), "transfer_root")
                    .map_err(|e| e.to_string())?;
                Ok((word, PAYLOAD_TAG_PTR_ROOT))
            }
            other => Err(format!(
                "a transferred value must be an integer or pointer machine value, got {:?}",
                other.get_type()
            )),
        }
    }

    fn lower_trap(&mut self, trap_id: u64) -> Result<(), String> {
        let ctx = self.context;
        let trap_fn = self.get_or_create_runtime_function("jx_trap", ctx.void_type().fn_type(&[ctx.i64_type().into()], false));
        let trap_id_val = ctx.i64_type().const_int(trap_id, false);
        self.builder.build_call(trap_fn, &[trap_id_val.into()], "trap").map_err(|e| e.to_string())?;
        self.builder.build_unreachable().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Lower deopt.
    fn lower_deopt(&mut self, continuation: u64) -> Result<(), String> {
        let ctx = self.context;
        let deopt_fn = self.get_or_create_runtime_function("jx_deopt", ctx.void_type().fn_type(&[ctx.i64_type().into()], false));
        let cont_val = ctx.i64_type().const_int(continuation, false);
        self.builder.build_call(deopt_fn, &[cont_val.into()], "deopt").map_err(|e| e.to_string())?;
        self.builder.build_unreachable().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Lower guard.
    fn lower_guard(&mut self, cond: MValueId, trap: u64, inst_id: MInstId, mssa_block: MBlockId) -> Result<(), String> {
        // A guarded-overflow fold replaced the longhand in-range test with the
        // overflow intrinsic, so the condition is the intrinsic's own `ok`
        // word rather than the value `cond` names.
        let folded = self
            .overflow_folds
            .iter()
            .find(|f| f.guard == inst_id)
            .and_then(|f| self.overflow_ok.get(&f.sum).copied());
        let cond_val = match folded {
            Some(v) => match v {
                BasicValueEnum::IntValue(i) => {
                    if i.get_type().get_bit_width() == 1 {
                        i
                    } else {
                        self.builder
                            .build_int_truncate(i, self.context.bool_type(), "guard.cond")
                            .map_err(|e| e.to_string())?
                    }
                }
                _ => return Err("an overflow fold's condition is not an integer".into()),
            },
            None => self.lower_cond_to_bool(cond)?,
        };
        let func = self.current_func.ok_or("No current function")?;
        let then_block = self.context.append_basic_block(func, "guard_pass");
        let else_block = self.context.append_basic_block(func, "guard_fail");

        self.builder.build_conditional_branch(cond_val, then_block, else_block).map_err(|e| e.to_string())?;

        // Fail path: hand the continuation to the VM when this exit carries an
        // admissible record, and fall back to the generic runtime trap when it
        // does not. The trap is the always-correct path; the transfer is the
        // one that preserves the state the guard was protecting.
        self.builder.position_at_end(else_block);
        if !self.lower_vm_transfer(inst_id)? {
            self.lower_trap(trap)?;
        }

        // Pass path: continue
        self.builder.position_at_end(then_block);
        // The pass block is now this MSSA block's tail (see `lower_helper_call`).
        self.tail_block.insert(mssa_block, then_block);
        Ok(())
    }

    /// Lower address-of.
    fn lower_addr_of(&mut self, obj: MValueId, inst_id: MInstId) -> Result<(), String> {
        let obj_val = self.value_map.get(&obj).ok_or("Missing addr_of object")?;
        self.value_map.insert(MValueId(inst_id.0), *obj_val);
        Ok(())
    }

    /// Lower global base.
    fn lower_global_base(&mut self, name: u32, inst_id: MInstId) -> Result<(), String> {
        let global_name = format!("global_{}", name);
        let global = self.module.get_global(&global_name).ok_or("Missing global")?;
        let addr = global.as_pointer_value();
        self.value_map.insert(MValueId(inst_id.0), addr.as_basic_value_enum());
        Ok(())
    }

    /// Lower safepoint. Also captures the C4 final machine map: a snapshot
    /// of every logical value → LLVM value live at this point.
    fn lower_safepoint(&mut self, id: u64, inst_id: MInstId, block: MBlockId) -> Result<(), String> {
        let ctx = self.context;
        let safepoint_fn = self.get_or_create_runtime_function("jx_safepoint", ctx.void_type().fn_type(&[ctx.i64_type().into()], false));
        let id_val = ctx.i64_type().const_int(id, false);
        self.builder.build_call(safepoint_fn, &[id_val.into()], "safepoint").map_err(|e| e.to_string())?;

        let entries: Vec<(MValueId, BasicValueEnum<'ctx>)> =
            self.value_map.iter().map(|(k, v)| (*k, *v)).collect();
        self.safepoint_maps.push(SafepointMachineMap { safepoint: inst_id, block, entries });
        Ok(())
    }

    /// C4 coverage verification: every value live at any safepoint must have
    /// an entry in that safepoint's machine map. Liveness here is computed
    /// over the MSSA function: a value is live at safepoint `s` if it is
    /// defined strictly before `s` (in block/instruction order, params
    /// included) and used by some instruction after `s`.
    pub fn verify_machine_map_coverage(&self, mssa: &MssaFunction) -> Result<(), String> {
        // Flatten the function into (block, index, inst_id) order.
        let mut order: Vec<(MBlockId, usize, MInstId)> = Vec::new();
        for (&b, ids) in &mssa.blocks {
            for (i, &id) in ids.iter().enumerate() {
                order.push((b, i, id));
            }
        }
        let pos = |id: MInstId| order.iter().position(|&(_, _, i)| i == id);

        // Only the ENTRY function's maps: companions append their own after
        // `entry_safepoint_count`, and their safepoints are not in this
        // function's instruction order.
        for map in self.safepoint_maps.iter().take(self.entry_safepoint_count) {
            let Some(sp_pos) = pos(map.safepoint) else {
                return Err(format!("safepoint {:?} not in function", map.safepoint));
            };
            let covered: std::collections::HashSet<MValueId> =
                map.entries.iter().map(|(v, _)| *v).collect();
            // Values that EXIST at this safepoint: parameters plus every
            // definition STRICTLY BEFORE it. A value defined after the
            // safepoint cannot be live at it, so its later uses are not this
            // map's obligation — checking them would reject every function
            // that computes anything across a safepoint, which is the normal
            // case. The safepoint instruction's OWN definition is excluded for
            // the same reason: a runtime-helper call's result comes into
            // existence when the call returns, so it is not live at the call
            // site and the map captured there correctly omits it.
            let mut defined: std::collections::HashSet<MValueId> =
                mssa.params.iter().map(|(v, _)| *v).collect();
            for &(_, _, id) in &order[..sp_pos] {
                defined.extend(mssa.defs(id));
            }
            // Uses after the safepoint, restricted to values that exist at it.
            for &(_, _, id) in &order[sp_pos + 1..] {
                for u in mssa.uses(id) {
                    if defined.contains(&u) && !covered.contains(&u) {
                        return Err(format!(
                            "C4 coverage violation: value {:?} live at safepoint {:?} has no machine location",
                            u, map.safepoint
                        ));
                    }
                }
            }
            // Params are live at every safepoint.
            for (p, _) in &mssa.params {
                if !covered.contains(p) {
                    return Err(format!(
                        "C4 coverage violation: param {:?} live at safepoint {:?} has no machine location",
                        p, map.safepoint
                    ));
                }
            }
        }
        Ok(())
    }

    /// Convert the captured machine maps into artifact stack maps (the
    /// packager-facing form: safepoint pc + live GC refs in machine slots).
    pub fn native_stack_maps(&self, mssa: &MssaFunction) -> Vec<crate::artifact::format::StackMap> {
        use crate::artifact::format::{GcRefLocation, StackMap};
        use crate::vm::bytecode::Pc;
        let mut out = Vec::new();
        // Entry-function maps only (see `entry_safepoint_count`).
        for map in self.safepoint_maps.iter().take(self.entry_safepoint_count) {
            let offset = mssa.blocks.get(&map.block)
                .and_then(|ids| ids.iter().position(|&i| i == map.safepoint))
                .unwrap_or(0) as u32;
            let pc = Pc::new(map.block.0, offset);
            // GC refs: live values whose MSSA safepoint record marks them.
            let sp_rec = mssa.safepoints.iter().find(|s| s.inst_id.0 as u64 == map.safepoint.0 as u64);
            let mut live_gc_refs = Vec::new();
            if let Some(rec) = sp_rec {
                for (vid, _) in &rec.live_values {
                    if rec.live_gc_refs.contains(vid) {
                        if let Some((mv, _)) = map.entries.iter().find(|(m, _)| m.0 == vid.0) {
                            live_gc_refs.push(GcRefLocation::Register(mv.0));
                        }
                    }
                }
            }
            out.push(StackMap { pc, live_gc_refs });
        }
        out
    }

    /// Lower box (PC-SSA value → machine value).
    fn lower_box(&mut self, val: ValueId, inst_id: MInstId) -> Result<(), String> {
        let val_id = MValueId(val.0);
        if let Some(v) = self.value_map.get(&val_id) {
            self.value_map.insert(MValueId(inst_id.0), *v);
        } else {
            let undef = self.context.ptr_type(AddressSpace::default()).get_undef();
            self.value_map.insert(MValueId(inst_id.0), undef.as_basic_value_enum());
        }
        Ok(())
    }

    /// Lower unbox (machine value → PC-SSA value).
    fn lower_unbox(&mut self, val: MValueId, inst_id: MInstId) -> Result<(), String> {
        if let Some(v) = self.value_map.get(&val) {
            self.value_map.insert(MValueId(inst_id.0), *v);
        } else {
            let undef = self.context.ptr_type(AddressSpace::default()).get_undef();
            self.value_map.insert(MValueId(inst_id.0), undef.as_basic_value_enum());
        }
        Ok(())
    }

    /// Lower type conversion.
    fn lower_convert(&mut self, from: MType, to: MType, val: MValueId, js_to_int32: bool, inst_id: MInstId) -> Result<(), String> {
        let from_type = self.lower_mtype(from);
        let to_type = self.lower_mtype(to);

        let result = match (from, to) {
            (MType::F64, MType::I32) if js_to_int32 => {
                let f64_val = self.get_float_value(val)?;
                self.lower_js_to_int32(f64_val)?.as_basic_value_enum()
            }
            (MType::F64, MType::I32) => {
                let f64_val = self.get_float_value(val)?;
                self.builder.build_float_to_signed_int(f64_val, self.context.i32_type(), "fptosi").map_err(|e| e.to_string())?.as_basic_value_enum()
            }
            (MType::I32, MType::F64) => {
                let i32_val = self.get_int_value(val)?;
                self.builder.build_signed_int_to_float(i32_val, self.context.f64_type(), "sitofp").map_err(|e| e.to_string())?.as_basic_value_enum()
            }
            (MType::I64, MType::F64) => {
                let i64_val = self.get_int_value(val)?;
                self.builder.build_signed_int_to_float(i64_val, self.context.f64_type(), "sitofp").map_err(|e| e.to_string())?.as_basic_value_enum()
            }
            (MType::F32, MType::F64) => {
                let f32_val = self.get_float_value(val)?;
                self.builder.build_float_ext(f32_val, self.context.f64_type(), "fpext").map_err(|e| e.to_string())?.as_basic_value_enum()
            }
            (MType::F64, MType::F32) => {
                let f64_val = self.get_float_value(val)?;
                self.builder.build_float_trunc(f64_val, self.context.f32_type(), "fptrunc").map_err(|e| e.to_string())?.as_basic_value_enum()
            }
            (MType::I32, MType::I64) => {
                let i32_val = self.get_int_value(val)?;
                self.builder.build_int_s_extend(i32_val, self.context.i64_type(), "sext").map_err(|e| e.to_string())?.as_basic_value_enum()
            }
            (MType::I64, MType::I32) => {
                let i64_val = self.get_int_value(val)?;
                self.builder.build_int_truncate(i64_val, self.context.i32_type(), "trunc").map_err(|e| e.to_string())?.as_basic_value_enum()
            }
            // An `I8` is a boolean word: every producer the MSSA admits
            // (`ICmp`, `FCmp`, `Const{Bool}`, `lower_cond_to_bool`) yields
            // exactly 0 or 1, so widening it is a zero-extend — the same
            // value at a wider width, never a reinterpretation. This is the
            // `d + (d == 0)` division zero-guard shape the scalar bridge
            // lowers: the `I8` comparison result feeds an integer add. A
            // bitcast would be ill-formed here (i8 and i64/i32 differ in
            // width), so these arms replace the fallback rather than
            // refine it. Cross-class targets (I8 -> F64) stay refused.
            (MType::I8, MType::I64) => {
                let i8_val = self.get_int_value(val)?;
                self.builder.build_int_z_extend(i8_val, self.context.i64_type(), "zext").map_err(|e| e.to_string())?.as_basic_value_enum()
            }
            (MType::I8, MType::I32) => {
                let i8_val = self.get_int_value(val)?;
                self.builder.build_int_z_extend(i8_val, self.context.i32_type(), "zext").map_err(|e| e.to_string())?.as_basic_value_enum()
            }
            // A boolean own-data slot holds one full 8-byte word, so the slot
            // read widens it back to the `I8` boolean representation the rest
            // of the MSSA uses. The truncation drops the upper bits *of a word
            // proven to be 0 or 1*, so it changes nothing — but the fallback
            // below is a bitcast, which is ill-formed between two different
            // widths and would fail LLVM's verifier outright. The arm is the
            // mirror of the two above, and both backends need it.
            (MType::I64, MType::I8) => {
                let i64_val = self.get_int_value(val)?;
                self.builder.build_int_truncate(i64_val, self.context.i8_type(), "trunc").map_err(|e| e.to_string())?.as_basic_value_enum()
            }
            _ => {
                let val_enum = *self.value_map.get(&val).ok_or("Missing convert value")?;
                self.builder.build_cast(InstructionOpcode::BitCast, val_enum, to_type, "cast").map_err(|e| e.to_string())?
            }
        };

        self.value_map.insert(MValueId(inst_id.0), result);
        Ok(())
    }

    /// ECMAScript ToInt32: truncate toward zero, then reduce modulo 2^32.
    /// Decode the IEEE-754 representation instead of using fptosi, whose
    /// out-of-range and NaN inputs are poison. All shift counts are masked
    /// even on unselected paths; no floating-point mode or libm dependency.
    fn lower_js_to_int32(&self, value: FloatValue<'ctx>) -> Result<IntValue<'ctx>, String> {
        let i64_ty = self.context.i64_type();
        let i32_ty = self.context.i32_type();
        let c = |n| i64_ty.const_int(n, false);
        let b = &self.builder;
        let bits = b.build_cast(InstructionOpcode::BitCast, value, i64_ty, "js.bits").map_err(|e| e.to_string())?.into_int_value();
        let exponent = b.build_right_shift(bits, c(52), false, "js.exp.bits").map_err(|e| e.to_string())?;
        let exponent = b.build_and(exponent, c(2047), "js.exp").map_err(|e| e.to_string())?;
        let mantissa = b.build_and(bits, c((1u64 << 52) - 1), "js.frac").map_err(|e| e.to_string())?;
        let mantissa = b.build_or(mantissa, c(1u64 << 52), "js.sig").map_err(|e| e.to_string())?;
        let right_count = b.build_int_sub(c(1075), exponent, "js.rshift").map_err(|e| e.to_string())?;
        let right_count = b.build_and(right_count, c(63), "js.rshift.safe").map_err(|e| e.to_string())?;
        let left_count = b.build_int_sub(exponent, c(1075), "js.lshift").map_err(|e| e.to_string())?;
        let left_count = b.build_and(left_count, c(63), "js.lshift.safe").map_err(|e| e.to_string())?;
        let lo = b.build_right_shift(mantissa, right_count, false, "js.truncate").map_err(|e| e.to_string())?;
        let hi = b.build_left_shift(mantissa, left_count, "js.scale").map_err(|e| e.to_string())?;
        let use_right = b.build_int_compare(inkwell::IntPredicate::ULT, exponent, c(1075), "js.use.right").map_err(|e| e.to_string())?;
        let mag = b.build_select(use_right, lo, hi, "js.mag").map_err(|e| e.to_string())?.into_int_value();
        let low = b.build_int_truncate(mag, i32_ty, "js.mod32").map_err(|e| e.to_string())?;
        let negative = b.build_int_compare(inkwell::IntPredicate::SLT, bits, c(0), "js.negative").map_err(|e| e.to_string())?;
        let neg = b.build_int_sub(i32_ty.const_zero(), low, "js.neg").map_err(|e| e.to_string())?;
        let signed = b.build_select(negative, neg, low, "js.signed").map_err(|e| e.to_string())?.into_int_value();
        // Magnitudes below 1 truncate to zero. At exponent >= 84 every
        // representable finite value is divisible by 2^32; NaN/Inf also
        // occupy this excluded exponent interval.
        let ge_one = b.build_int_compare(inkwell::IntPredicate::UGE, exponent, c(1023), "js.ge.one").map_err(|e| e.to_string())?;
        let lt_limit = b.build_int_compare(inkwell::IntPredicate::ULT, exponent, c(1107), "js.lt.limit").map_err(|e| e.to_string())?;
        let valid = b.build_and(ge_one, lt_limit, "js.valid").map_err(|e| e.to_string())?;
        Ok(b.build_select(valid, signed, i32_ty.const_zero(), "js.to.int32").map_err(|e| e.to_string())?.into_int_value())
    }

    /// Lower vector load.
    fn lower_vec_load(&mut self, ty: MType, addr: MValueId, offset: i64, inst_id: MInstId) -> Result<(), String> {
        self.lower_load(ty, addr, offset, inst_id)
    }

    /// Lower vector store.
    fn lower_vec_store(&mut self, ty: MType, addr: MValueId, offset: i64, val: MValueId) -> Result<(), String> {
        self.lower_store(ty, addr, offset, val)
    }

    /// Lower vector binary operation.
    fn lower_vec_binop(&mut self, op: BinOp, a: MValueId, b: MValueId, inst_id: MInstId) -> Result<(), String> {
        let a_val = self.get_vector_value(a)?;
        let b_val = self.get_vector_value(b)?;
        let result = match op {
            BinOp::Add => self.builder.build_int_add(a_val, b_val, "vadd").map_err(|e| e.to_string())?,
            BinOp::Sub => self.builder.build_int_sub(a_val, b_val, "vsub").map_err(|e| e.to_string())?,
            BinOp::Mul => self.builder.build_int_mul(a_val, b_val, "vmul").map_err(|e| e.to_string())?,
            BinOp::And => self.builder.build_and(a_val, b_val, "vand").map_err(|e| e.to_string())?,
            BinOp::Or => self.builder.build_or(a_val, b_val, "vor").map_err(|e| e.to_string())?,
            BinOp::Xor => self.builder.build_xor(a_val, b_val, "vxor").map_err(|e| e.to_string())?,
            BinOp::Shl => self.builder.build_left_shift(a_val, b_val, "vshl").map_err(|e| e.to_string())?,
            BinOp::Shr => self.builder.build_right_shift(a_val, b_val, false, "vshr").map_err(|e| e.to_string())?,
        };
        self.value_map.insert(MValueId(inst_id.0), result.as_basic_value_enum());
        Ok(())
    }

    /// Emit safepoint with stack map.
    pub fn emit_safepoint(&mut self, safepoint: &Safepoint) -> Result<(), String> {
        // The MSSA Safepoint record carries a PC-SSA InstId; the machine map
        // is keyed by the MInstId of the Safepoint op, so look it up by id.
        let id = safepoint.inst_id.0 as u64;
        self.lower_safepoint(id, MInstId(safepoint.inst_id.0), MBlockId(0))
    }

    /// Emit stack map for a safepoint.
    pub fn emit_stack_map(&mut self, _safepoint: &Safepoint) -> Result<(), String> {
        Ok(())
    }

    /// Get the LLVM module.
    pub fn module(&self) -> &Module<'ctx> {
        &self.module
    }

    // Helper methods to get typed values from the value map. In this inkwell
    // version `into_*` panics on a variant mismatch, so check `is_*` first.
    fn get_int_value(&self, id: MValueId) -> Result<IntValue<'ctx>, String> {
        let v = self.value_map.get(&id).ok_or_else(|| format!("Missing int value: {:?}", id))?;
        if v.is_int_value() { Ok(v.into_int_value()) } else { Err(format!("Wrong type for int value: {:?}", id)) }
    }

    fn get_float_value(&self, id: MValueId) -> Result<FloatValue<'ctx>, String> {
        let v = self.value_map.get(&id).ok_or_else(|| format!("Missing float value: {:?}", id))?;
        if v.is_float_value() { Ok(v.into_float_value()) } else { Err(format!("Wrong type for float value: {:?}", id)) }
    }

    fn get_ptr_value(&self, id: MValueId) -> Result<PointerValue<'ctx>, String> {
        let v = self.value_map.get(&id).ok_or_else(|| format!("Missing pointer value: {:?}", id))?;
        if v.is_pointer_value() { Ok(v.into_pointer_value()) } else { Err(format!("Wrong type for pointer value: {:?}", id)) }
    }

    fn get_vector_value(&self, id: MValueId) -> Result<VectorValue<'ctx>, String> {
        let v = self.value_map.get(&id).ok_or_else(|| format!("Missing vector value: {:?}", id))?;
        if v.is_vector_value() { Ok(v.into_vector_value()) } else { Err(format!("Wrong type for vector value: {:?}", id)) }
    }

    /// Get or create a runtime function declaration.
    fn get_or_create_runtime_function(&mut self, name: &str, fn_type: FunctionType<'ctx>) -> FunctionValue<'ctx> {
        if let Some(f) = self.module.get_function(name) {
            f
        } else {
            self.module.add_function(name, fn_type, None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mssa::{MssaFunction, MOp, MType, MValueId, MInstId, MBlockId, SpillSlot, Safepoint, MachineLoc, LocKind, ConstImm, CmpOp, FCmpOp, BinOp, ShiftOp};
    use crate::ir::pcssa::ids::EdgeId;
    use std::collections::BTreeMap;

    #[test]
    fn test_builder_const() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_const");

        let mut mssa = MssaFunction::new(MType::I64);
        let entry = mssa.entry;
        let const_id = mssa.add_inst(entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
        let ret_id = mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(const_id.0)) }, MType::Void);

        let func = builder.build_function(&mssa).unwrap();
        assert_eq!(func.get_name().to_str().unwrap(), "jx_func_0");
    }

    #[test]
    fn test_builder_arith() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_arith");

        let mut mssa = MssaFunction::new(MType::I64);
        let entry = mssa.entry;
        mssa.params.push((MValueId(100), MType::I64));
        mssa.params.push((MValueId(101), MType::I64));

        let a = mssa.add_inst(entry, MOp::Add { ty: MType::I64, a: MValueId(100), b: MValueId(101) }, MType::I64);
        let ret_id = mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(a.0)) }, MType::Void);

        let func = builder.build_function(&mssa).unwrap();
        assert!(func.verify(true));
    }

    #[test]
    fn test_builder_float_arith() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_float_arith");

        let mut mssa = MssaFunction::new(MType::F64);
        let entry = mssa.entry;
        mssa.params.push((MValueId(100), MType::F64));
        mssa.params.push((MValueId(101), MType::F64));

        let a = mssa.add_inst(entry, MOp::FAdd { ty: MType::F64, a: MValueId(100), b: MValueId(101) }, MType::F64);
        let ret_id = mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(a.0)) }, MType::Void);

        let func = builder.build_function(&mssa).unwrap();
        assert!(func.verify(true));
    }

    #[test]
    fn test_builder_load_store() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_load_store");

        let mut mssa = MssaFunction::new(MType::Void);
        let entry = mssa.entry;
        mssa.params.push((MValueId(100), MType::Ptr));

        let load = mssa.add_inst(entry, MOp::Load { ty: MType::I64, addr: MValueId(100), offset: 8 }, MType::I64);
        let store = mssa.add_inst(entry, MOp::Store { ty: MType::I64, addr: MValueId(100), offset: 8, val: MValueId(load.0) }, MType::Void);
        let ret = mssa.add_inst(entry, MOp::Ret { val: None }, MType::Void);

        let func = builder.build_function(&mssa).unwrap();
        assert!(func.verify(true));
    }

    #[test]
    fn test_builder_call() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_call");

        let mut mssa = MssaFunction::new(MType::I64);
        let entry = mssa.entry;
        mssa.params.push((MValueId(100), MType::Ptr));
        mssa.params.push((MValueId(101), MType::I64));

        let call = mssa.add_inst(entry, MOp::Call { target: MValueId(100), args: vec![MValueId(101)], ret: MType::I64 }, MType::I64);
        let ret = mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);

        let func = builder.build_function(&mssa).unwrap();
        assert!(func.verify(true));
    }

    #[test]
    fn test_builder_guard() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_guard");

        let mut mssa = MssaFunction::new(MType::Void);
        let entry = mssa.entry;
        mssa.params.push((MValueId(100), MType::I8));

        let guard = mssa.add_inst(entry, MOp::Guard { cond: MValueId(100), trap: 42 }, MType::Void);
        let ret = mssa.add_inst(entry, MOp::Ret { val: None }, MType::Void);

        let func = builder.build_function(&mssa).unwrap();
        assert!(func.verify(true));
    }

    #[test]
    fn test_builder_icmp() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_icmp");

        let mut mssa = MssaFunction::new(MType::I8);
        let entry = mssa.entry;
        mssa.params.push((MValueId(100), MType::I64));
        mssa.params.push((MValueId(101), MType::I64));

        let cmp = mssa.add_inst(entry, MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(100), b: MValueId(101) }, MType::I8);
        let ret = mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(cmp.0)) }, MType::Void);

        let func = builder.build_function(&mssa).unwrap();
        assert!(func.verify(true));
    }

    #[test]
    fn test_builder_fcmp() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_fcmp");

        let mut mssa = MssaFunction::new(MType::I8);
        let entry = mssa.entry;
        mssa.params.push((MValueId(100), MType::F64));
        mssa.params.push((MValueId(101), MType::F64));

        let cmp = mssa.add_inst(entry, MOp::FCmp { op: FCmpOp::Olt, a: MValueId(100), b: MValueId(101) }, MType::I8);
        let ret = mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(cmp.0)) }, MType::Void);

        let func = builder.build_function(&mssa).unwrap();
        assert!(func.verify(true));
    }

    // -----------------------------------------------------------------------
    // Multi-function images (M3): one module, several bodies, in-module calls
    // -----------------------------------------------------------------------

    /// A direct call to a companion must resolve to an in-module symbol, and
    /// the companion's body must actually be built (not just declared).
    #[test]
    fn test_builder_direct_call_resolves_in_module() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_direct_call");

        // Entry: `jx_func_0(i64) -> i64`, calls companion 7.
        let mut entry = MssaFunction::new(MType::I64);
        entry.params.push((MValueId(100), MType::I64));
        let call = entry.add_inst(
            entry.entry,
            MOp::DirectCall { func: 7, args: vec![MValueId(100)], ret: MType::I64 },
            MType::I64,
        );
        entry.add_inst(entry.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);

        // Companion 7: identity over the same ABI.
        let mut companion = MssaFunction::new(MType::I64);
        companion.params.push((MValueId(200), MType::I64));
        companion.add_inst(companion.entry, MOp::Ret { val: Some(MValueId(200)) }, MType::Void);

        let func = builder.build_image(&entry, &[(7, companion)]).unwrap();
        assert_eq!(func.get_name().to_str().unwrap(), "jx_func_0");
        assert!(func.verify(true));

        let callee = builder
            .module
            .get_function("jx_func_7")
            .expect("companion symbol must exist");
        assert!(
            callee.count_basic_blocks() > 0,
            "the companion body must be built, not only declared"
        );
        let text = func.print_to_string().to_str().unwrap().to_string();
        assert!(
            text.contains("call i64 @jx_func_7("),
            "entry must call the companion directly:\n{text}"
        );
    }

    /// `DirectCall { func: 0 }` names the entry function itself (self- and
    /// mutual recursion through the entry), not a companion with id 0.
    #[test]
    fn test_builder_direct_call_key_zero_is_the_entry() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_direct_call_entry");

        let mut entry = MssaFunction::new(MType::I64);
        entry.params.push((MValueId(100), MType::I64));
        let call = entry.add_inst(
            entry.entry,
            MOp::DirectCall { func: 0, args: vec![MValueId(100)], ret: MType::I64 },
            MType::I64,
        );
        entry.add_inst(entry.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);

        let func = builder.build_image(&entry, &[]).unwrap();
        assert!(func.verify(true));
        let text = func.print_to_string().to_str().unwrap().to_string();
        assert!(
            text.contains("call i64 @jx_func_0("),
            "key 0 must resolve to the entry symbol:\n{text}"
        );
    }

    /// A companion whose func_id collides with the entry symbol is a clean
    /// decline: two bodies must never merge into one symbol.
    #[test]
    fn test_builder_rejects_a_companion_that_collides_with_the_entry() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_collision");

        let mut entry = MssaFunction::new(MType::I64);
        entry.add_inst(entry.entry, MOp::Ret { val: None }, MType::Void);
        let mut companion = MssaFunction::new(MType::Void);
        companion.add_inst(companion.entry, MOp::Ret { val: None }, MType::Void);

        // The entry block id is 0, so func_id 0 collides with `jx_func_0`.
        let err = builder.build_image(&entry, &[(0, companion)]).unwrap_err();
        assert!(err.contains("collides"), "unexpected error: {err}");
    }

    // -----------------------------------------------------------------------
    // Generic runtime-helper calls (C6 §3–§5)
    // -----------------------------------------------------------------------

    /// A helper call must emit exactly the ABI the spec pins: an alloca'd
    /// `RuntimeHelperArgs` block, a call to the declared `jx_rt_*` symbol, a
    /// status dispatch on `JX_RT_OK`, and a GC safepoint at the call site.
    ///
    /// `CallFunction` is the variadic row, so this two-argument call is a
    /// ZERO-TAIL call: the fixed slots ride in the block and the tail header
    /// (`argc = 0`, null pointer) rides in the two slots after them. No tail
    /// buffer is allocated for an empty tail — a null pointer is the
    /// well-formed encoding of "no arguments", and a dangling one would look
    /// malformed to the shim's header check.
    #[test]
    fn test_builder_helper_call_emits_the_spec_abi() {
        use crate::backend::metal_dispatch::{runtime_helper_dispatch_id, RuntimeHelper};

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_helper_call");

        let mut entry = MssaFunction::new(MType::I64);
        entry.params.push((MValueId(100), MType::I64)); // callee word
        entry.params.push((MValueId(101), MType::I64)); // argument word
        let helper = runtime_helper_dispatch_id(RuntimeHelper::CallFunction);
        let call = entry.add_inst(
            entry.entry,
            MOp::HelperCall { helper, args: vec![MValueId(100), MValueId(101)], ret: MType::I64 },
            MType::I64,
        );
        entry.add_inst(entry.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);

        let func = builder.build_image(&entry, &[]).unwrap();
        let text = func.print_to_string().to_str().unwrap().to_string();
        assert!(func.verify(true), "verification failed:\n{text}");
        // Declarations live at module scope, so the module text is what
        // shows them.
        let module = builder.module.print_to_string().to_str().unwrap().to_string();

        // Declared, never defined here — the shim lives in the shared runtime.
        assert!(module.contains("declare i64 @jx_rt_call(ptr)"), "missing declaration:\n{module}");
        // The call site passes the argument block by pointer.
        assert!(text.contains("call i64 @jx_rt_call(ptr"), "missing call site:\n{text}");
        // Status dispatch against JX_RT_OK (0).
        assert!(text.contains("rt_is_ok"), "missing status dispatch:\n{text}");
        // The thrown path traps rather than inventing a value.
        assert!(text.contains("rt_thrown"), "missing thrown path:\n{text}");
        // An empty tail allocates nothing.
        assert!(!text.contains("rt_tail_args"), "an empty tail must not allocate a buffer:\n{text}");

        // The call site is a safepoint whose root set includes the block.
        assert_eq!(builder.safepoint_maps.len(), 1, "one safepoint per call site");
        let map = &builder.safepoint_maps[0];
        assert_eq!(map.safepoint, call);
        assert_eq!(map.block, entry.entry);
        assert!(
            map.entries.iter().any(|(id, _)| *id == HELPER_BLOCK_ROOT),
            "the argument block must be a precise root"
        );
        assert!(
            !map.entries.iter().any(|(id, _)| *id == HELPER_TAIL_ROOT),
            "an empty tail has no buffer to root"
        );
    }

    /// A variadic helper's tail rides in its own buffer, addressed by the
    /// two-slot header the block carries after the fixed slots.
    ///
    /// The tail length is a property of the call site, so the buffer is
    /// sized from it and the block's slot count stays fixed — which is what
    /// lets a call with more arguments than the block has slots be encoded
    /// at all.
    #[test]
    fn test_builder_helper_call_emits_the_variadic_tail_buffer() {
        use crate::backend::metal_dispatch::{runtime_helper_dispatch_id, RuntimeHelper};

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_helper_tail");

        // Two fixed slots (callee, `this`) plus four tail arguments. Six
        // arguments in total is more than the block's slot count minus the
        // header, so the tail cannot ride inline.
        let mut entry = MssaFunction::new(MType::I64);
        for i in 0..6u32 {
            entry.params.push((MValueId(100 + i), MType::I64));
        }
        let args: Vec<MValueId> = (0..6u32).map(|i| MValueId(100 + i)).collect();
        let helper = runtime_helper_dispatch_id(RuntimeHelper::CallFunction);
        let call = entry.add_inst(
            entry.entry,
            MOp::HelperCall { helper, args, ret: MType::I64 },
            MType::I64,
        );
        entry.add_inst(entry.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);

        let func = builder.build_image(&entry, &[]).unwrap();
        let text = func.print_to_string().to_str().unwrap().to_string();
        assert!(func.verify(true), "verification failed:\n{text}");
        // One flat buffer of `2 * 4` words: four argument words then four
        // tags, so the shim can find the tags from the pointer alone.
        assert!(
            text.contains("alloca i64, i64 8"),
            "the tail buffer must be sized from the call site's arity:\n{text}"
        );
        assert!(text.contains("rt_tail_args"), "missing tail buffer:\n{text}");
        assert!(text.contains("rt_tail_argc"), "missing tail argc slot:\n{text}");
        assert!(text.contains("rt_tail_ptr"), "missing tail pointer slot:\n{text}");

        // The buffer holds tagged words, so the safepoint's root set covers
        // it alongside the block.
        let map = &builder.safepoint_maps[0];
        assert!(
            map.entries.iter().any(|(id, _)| *id == HELPER_BLOCK_ROOT),
            "the argument block must be a precise root"
        );
        assert!(
            map.entries.iter().any(|(id, _)| *id == HELPER_TAIL_ROOT),
            "the tail buffer must be a precise root"
        );
    }

    /// A helper id outside the reserved range has no table row: the unit must
    /// decline rather than emit a call to a guessed symbol.
    #[test]
    fn test_builder_rejects_an_unknown_helper_id() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_bad_helper");

        let mut entry = MssaFunction::new(MType::I64);
        let call = entry.add_inst(
            entry.entry,
            MOp::HelperCall { helper: 0x8000_0fff, args: vec![], ret: MType::I64 },
            MType::I64,
        );
        entry.add_inst(entry.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);

        let err = builder.build_image(&entry, &[]).unwrap_err();
        assert!(err.contains("no table row"), "unexpected error: {err}");
    }

    /// A NON-variadic helper still refuses a wider call: its encoding is a
    /// fixed slice, so an extra slot has no pinned tag and no place to go.
    ///
    /// The variadic row is the one exception, and it is tested above — the
    /// point of the split is that widening one row does not widen the rest.
    #[test]
    fn test_builder_rejects_a_wider_call_to_a_fixed_helper() {
        use crate::backend::metal_dispatch::{runtime_helper_dispatch_id, RuntimeHelper};

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_helper_fixed_arity");

        let mut entry = MssaFunction::new(MType::I64);
        for i in 0..3u32 {
            entry.params.push((MValueId(100 + i), MType::I64));
        }
        let args: Vec<MValueId> = (0..3u32).map(|i| MValueId(100 + i)).collect();
        // `AllocObject` pins two raw slots and is not variadic.
        let helper = runtime_helper_dispatch_id(RuntimeHelper::AllocObject);
        let call = entry.add_inst(
            entry.entry,
            MOp::HelperCall { helper, args, ret: MType::I64 },
            MType::I64,
        );
        entry.add_inst(entry.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);

        let err = builder.build_image(&entry, &[]).unwrap_err();
        assert!(
            err.contains("wire encoding specifies 2 argument slots, got 3"),
            "unexpected error: {err}"
        );
    }

    /// A call with fewer slots than the helper's fixed encoding is a caller
    /// arity error, for variadic and fixed rows alike.
    #[test]
    fn test_builder_rejects_a_short_call_to_a_variadic_helper() {
        use crate::backend::metal_dispatch::{runtime_helper_dispatch_id, RuntimeHelper};

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_helper_short");

        let mut entry = MssaFunction::new(MType::I64);
        entry.params.push((MValueId(100), MType::I64));
        let helper = runtime_helper_dispatch_id(RuntimeHelper::CallFunction);
        let call = entry.add_inst(
            entry.entry,
            MOp::HelperCall { helper, args: vec![MValueId(100)], ret: MType::I64 },
            MType::I64,
        );
        entry.add_inst(entry.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);

        let err = builder.build_image(&entry, &[]).unwrap_err();
        assert!(
            err.contains("2 fixed argument slots, got 1"),
            "unexpected error: {err}"
        );
    }

    /// Companion safepoints must not leak into the entry function's machine
    /// maps: the entry-facing consumers see only the leading
    /// `entry_safepoint_count` entries.
    #[test]
    fn test_builder_scopes_safepoint_maps_to_the_entry_function() {
        use crate::backend::metal_dispatch::{runtime_helper_dispatch_id, RuntimeHelper};

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_safepoint_scope");

        // Entry: one helper call site. `CallFunction` pins two fixed slots
        // (callee root handle, tagged `this`), so the call carries two
        // arguments and an empty tail — the zero-argument call is encoded by
        // the header (`argc = 0`, null pointer), not refused.
        let mut entry = MssaFunction::new(MType::I64);
        entry.params.push((MValueId(100), MType::I64)); // callee word
        entry.params.push((MValueId(101), MType::I64)); // argument word
        let helper = runtime_helper_dispatch_id(RuntimeHelper::CallFunction);
        let call = entry.add_inst(
            entry.entry,
            MOp::HelperCall { helper, args: vec![MValueId(100), MValueId(101)], ret: MType::I64 },
            MType::I64,
        );
        entry.add_inst(entry.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);

        // Companion: its own helper call site.
        let mut companion = MssaFunction::new(MType::I64);
        companion.params.push((MValueId(100), MType::I64)); // callee word
        companion.params.push((MValueId(101), MType::I64)); // argument word
        let ccall = companion.add_inst(
            companion.entry,
            MOp::HelperCall { helper, args: vec![MValueId(100), MValueId(101)], ret: MType::I64 },
            MType::I64,
        );
        companion.add_inst(companion.entry, MOp::Ret { val: Some(MValueId(ccall.0)) }, MType::Void);

        builder.build_image(&entry, &[(7, companion)]).unwrap();
        assert_eq!(builder.safepoint_maps.len(), 2, "both call sites are safepoints");
        let entry_maps = builder.native_stack_maps(&entry);
        assert_eq!(entry_maps.len(), 1, "the entry sees only its own safepoint");
    }

    // -----------------------------------------------------------------------
    // Code-size admission gate (BASELINE §5: "Native code size")
    // -----------------------------------------------------------------------

    /// A representative multi-function image must stay inside a code-size
    /// budget. The gate exists because a companion is a whole extra body in
    /// the module: an accidental per-call-site duplication (re-lowering a
    /// callee once per call, say) would show up here as a size blow-up long
    /// before it showed up as a wrong answer.
    ///
    /// The budget is deliberately loose — it bounds a regression, it does
    /// not pin today's number. The actual size is printed so a future
    /// tightening has a measured starting point.
    #[test]
    fn a_multi_function_image_stays_inside_a_code_size_budget() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "test_code_size");

        // Entry: two params, a direct call to companion 7, an add, a return.
        let mut entry = MssaFunction::new(MType::F64);
        entry.params.push((MValueId(100), MType::F64));
        entry.params.push((MValueId(101), MType::F64));
        let call = entry.add_inst(
            entry.entry,
            MOp::DirectCall { func: 7, args: vec![MValueId(100)], ret: MType::F64 },
            MType::F64,
        );
        let sum = entry.add_inst(
            entry.entry,
            MOp::FAdd { ty: MType::F64, a: MValueId(call.0), b: MValueId(101) },
            MType::F64,
        );
        entry.add_inst(entry.entry, MOp::Ret { val: Some(MValueId(sum.0)) }, MType::Void);

        // Nine companions, each a one-block body with a little arithmetic.
        let mut companions = Vec::new();
        for fid in 2..=10u32 {
            let mut c = MssaFunction::new(MType::F64);
            c.params.push((MValueId(200), MType::F64));
            let m = c.add_inst(
                c.entry,
                MOp::FAdd { ty: MType::F64, a: MValueId(200), b: MValueId(200) },
                MType::F64,
            );
            c.add_inst(c.entry, MOp::Ret { val: Some(MValueId(m.0)) }, MType::Void);
            companions.push((fid, c));
        }

        let func = builder.build_image(&entry, &companions).unwrap();
        assert!(func.verify(true));
        let text = builder.module.print_to_string().to_str().unwrap().to_string();

        // Ten bodies (entry + nine companions), each defined exactly once.
        assert_eq!(builder.module.get_functions().count(), 10, "one body per function");
        for fid in 2..=10u32 {
            assert!(
                builder.module.get_function(&format!("jx_func_{fid}")).is_some(),
                "companion {fid} must be defined"
            );
        }

        assert!(
            text.len() < 64 * 1024,
            "a ten-function image is {} bytes of IR — a companion is being duplicated",
            text.len()
        );
    }

    // -----------------------------------------------------------------------
    // Literal-buffer fold (M4): a run of constant element stores becomes one
    // static image instead of `count` store instructions.
    // -----------------------------------------------------------------------

    /// A packed-double buffer literal: `Alloc`, one `Const`/`Store` pair per
    /// element, then a read of element `read_index` through `Gep` + `Load` —
    /// the exact shape the Metal scalar bridge emits for an array literal.
    fn literal_buffer_mssa(elems: &[f64], read_index: u32) -> MssaFunction {
        let mut f = MssaFunction::new(MType::F64);
        let entry = f.entry;
        let alloc = f.add_inst(
            entry,
            MOp::Alloc { ty: MType::F64, count: elems.len() as u32 },
            MType::Ptr,
        );
        for (k, &e) in elems.iter().enumerate() {
            let c = f.add_inst(
                entry,
                MOp::Const { ty: MType::F64, imm: ConstImm::Float(e.to_bits()) },
                MType::F64,
            );
            f.add_inst(
                entry,
                MOp::Store { ty: MType::F64, addr: MValueId(alloc.0), offset: k as i64, val: MValueId(c.0) },
                MType::Void,
            );
        }
        let idx = f.add_inst(
            entry,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(read_index as i64) },
            MType::I64,
        );
        let gep = f.add_inst(
            entry,
            MOp::Gep { ty: MType::F64, base: MValueId(alloc.0), index: MValueId(idx.0) },
            MType::Ptr,
        );
        let load = f.add_inst(
            entry,
            MOp::Load { ty: MType::F64, addr: MValueId(gep.0), offset: 0 },
            MType::F64,
        );
        f.add_inst(entry, MOp::Ret { val: Some(MValueId(load.0)) }, MType::Void);
        f
    }

    /// The `MValueId` of the single `MOp::Alloc` in `f`.
    fn alloc_of(f: &MssaFunction) -> MValueId {
        MValueId(
            f.insts
                .values()
                .find(|i| matches!(i.op, MOp::Alloc { .. }))
                .expect("an alloc")
                .id
                .0,
        )
    }

    /// Number of `store` instructions in the module's first function.
    fn store_count(builder: &LlvmBuilder<'_>) -> usize {
        let func = builder.module.get_first_function().expect("entry function");
        func.get_basic_blocks()
            .iter()
            .flat_map(|bb| bb.get_instructions())
            .filter(|i| i.get_opcode() == InstructionOpcode::Store)
            .count()
    }

    /// A payload NaN: decimal printing cannot represent it, so the image is
    /// only correct if the exact bits survive.
    fn payload_nan() -> f64 {
        f64::from_bits(0x7ff8_0000_0000_1234)
    }

    #[test]
    fn literal_fold_replaces_the_store_run_with_one_image() {
        let mut elems: Vec<f64> = (0..32).map(|i| i as f64 * 1.5 - 4.0).collect();
        elems[7] = payload_nan();
        elems[9] = -0.0;
        let mssa = literal_buffer_mssa(&elems, 7);

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_fold");
        let func = builder.build_function(&mssa).expect("IR build");
        assert!(func.verify(true), "folded image must produce valid IR");

        // One image, no per-element stores.
        assert_eq!(store_count(&builder), 0, "the folded store run must not be lowered");
        let image = builder
            .module
            .get_global("jx_lit_img_0")
            .expect("the folded buffer must become a module global");
        assert!(image.is_constant(), "the image is read-only");
        assert_eq!(image.get_linkage(), Linkage::Internal, "the image is private to the module");
        assert_eq!(image.get_alignment(), 8, "f64 image alignment");
        let arr = image.get_value_type().into_array_type();
        assert_eq!(arr.len(), 32, "one image element per folded store");
        assert_eq!(
            arr.get_element_type(),
            BasicTypeEnum::FloatType(context.f64_type()),
            "the image keeps the buffer's element type"
        );

        // The read still goes through a GEP + load off the image.
        let text = func.print_to_string().to_str().unwrap().to_string();
        assert!(text.contains("getelementptr"), "the element read must survive the fold:\n{text}");
        assert!(text.contains("load double"), "the element read must survive the fold:\n{text}");
        // Bit-exactness is visible in the module: LLVM prints a payload NaN as
        // its hex bit pattern, so a lossy image could not contain this text.
        let module = builder.module.print_to_string().to_str().unwrap().to_string();
        assert!(
            module.contains("0x7FF8000000001234"),
            "the NaN payload must survive into the image:\n{module}"
        );
        assert!(
            module.contains("-0.000000e+00"),
            "signed zero must survive into the image:\n{module}"
        );
    }

    #[test]
    fn literal_fold_declines_when_coverage_is_incomplete() {
        // A hole: element 5 is never written. The buffer would read stack
        // garbage, so the fold must decline rather than invent a zero.
        let mut f = MssaFunction::new(MType::Void);
        let entry = f.entry;
        let alloc = f.add_inst(entry, MOp::Alloc { ty: MType::F64, count: 32 }, MType::Ptr);
        for k in 0..32u32 {
            if k == 5 {
                continue;
            }
            let c = f.add_inst(
                entry,
                MOp::Const { ty: MType::F64, imm: ConstImm::Float((k as f64).to_bits()) },
                MType::F64,
            );
            f.add_inst(
                entry,
                MOp::Store { ty: MType::F64, addr: MValueId(alloc.0), offset: k as i64, val: MValueId(c.0) },
                MType::Void,
            );
        }
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_hole");
        let func = builder.build_function(&f).expect("IR build");
        assert!(func.verify(true));
        assert!(
            builder.module.get_global("jx_lit_img_0").is_none(),
            "a hole must decline the fold"
        );
        assert_eq!(store_count(&builder), 31, "the stores must be emitted as before");
    }

    #[test]
    fn literal_fold_declines_on_a_nonconstant_element() {
        let elems: Vec<f64> = (0..32).map(|i| i as f64).collect();
        let mut f = MssaFunction::new(MType::Void);
        let entry = f.entry;
        f.params.push((MValueId(500), MType::F64));
        let alloc = f.add_inst(entry, MOp::Alloc { ty: MType::F64, count: 32 }, MType::Ptr);
        for (k, &e) in elems.iter().enumerate() {
            // Element 11 is the parameter, not a literal.
            let v = if k == 11 {
                MValueId(500)
            } else {
                MValueId(
                    f.add_inst(
                        entry,
                        MOp::Const { ty: MType::F64, imm: ConstImm::Float(e.to_bits()) },
                        MType::F64,
                    )
                    .0,
                )
            };
            f.add_inst(
                entry,
                MOp::Store { ty: MType::F64, addr: MValueId(alloc.0), offset: k as i64, val: v },
                MType::Void,
            );
        }
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_dynamic");
        let func = builder.build_function(&f).expect("IR build");
        assert!(func.verify(true));
        assert!(
            builder.module.get_global("jx_lit_img_0").is_none(),
            "a computed element must decline the fold"
        );
        assert_eq!(store_count(&builder), 32, "the stores must be emitted as before");
    }

    #[test]
    fn literal_fold_declines_when_the_buffer_escapes() {
        let elems: Vec<f64> = (0..32).map(|i| i as f64).collect();
        let mut f = MssaFunction::new(MType::Void);
        let entry = f.entry;
        let alloc = f.add_inst(entry, MOp::Alloc { ty: MType::F64, count: 32 }, MType::Ptr);
        for (k, &e) in elems.iter().enumerate() {
            let c = f.add_inst(
                entry,
                MOp::Const { ty: MType::F64, imm: ConstImm::Float(e.to_bits()) },
                MType::F64,
            );
            f.add_inst(
                entry,
                MOp::Store { ty: MType::F64, addr: MValueId(alloc.0), offset: k as i64, val: MValueId(c.0) },
                MType::Void,
            );
        }
        // The buffer's address is taken: the image is shared and immutable, so an
        // escaping buffer must decline the fold.
        f.add_inst(entry, MOp::AddrOf { obj: MValueId(alloc.0) }, MType::Ptr);
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_escape");
        let func = builder.build_function(&f).expect("IR build");
        assert!(func.verify(true));
        assert!(
            builder.module.get_global("jx_lit_img_0").is_none(),
            "an escaping buffer must decline the fold"
        );
        assert_eq!(store_count(&builder), 32, "the stores must be emitted as before");
    }

    #[test]
    fn literal_fold_preserves_an_extra_store_with_fresh_backing() {
        // Full coverage plus one more store of a computed value: the buffer is
        // written after the literal run, so it is not a literal any more.
        let elems: Vec<f64> = (0..32).map(|i| i as f64).collect();
        let mut f = MssaFunction::new(MType::Void);
        let entry = f.entry;
        f.params.push((MValueId(600), MType::F64));
        let alloc = f.add_inst(entry, MOp::Alloc { ty: MType::F64, count: 32 }, MType::Ptr);
        for (k, &e) in elems.iter().enumerate() {
            let c = f.add_inst(
                entry,
                MOp::Const { ty: MType::F64, imm: ConstImm::Float(e.to_bits()) },
                MType::F64,
            );
            f.add_inst(
                entry,
                MOp::Store { ty: MType::F64, addr: MValueId(alloc.0), offset: k as i64, val: MValueId(c.0) },
                MType::Void,
            );
        }
        f.add_inst(
            entry,
            MOp::Store { ty: MType::F64, addr: MValueId(alloc.0), offset: 3, val: MValueId(600) },
            MType::Void,
        );
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_extra");
        let func = builder.build_function(&f).expect("IR build");
        assert!(func.verify(true));
        assert!(
            builder.module.get_global("jx_lit_img_0").is_some(),
            "private local mutation may safely use rodata plus fresh copy"
        );
        assert_eq!(store_count(&builder), 1, "only the genuine post-init mutation survives");
        let module_ir = builder.module.print_to_string().to_string();
        assert!(module_ir.contains("llvm.memcpy"),
            "the constructor's 32 stores must become one explicit memory-writing copy");
        assert!(module_ir.contains("jx_lit_fresh"),
            "mutable backing must be allocated per call");
    }

    /// A mutable literal must not turn into an illicit shared rodata pointer.
    /// The two calls use the same generated machine function but each must
    /// start from the original initialized image, even after an own write.
    #[test]
    fn literal_fold_fresh_copy_survives_repeated_native_mutations() {
        let mut f = MssaFunction::new(MType::F64);
        let entry = f.entry;
        f.params.push((MValueId(100000), MType::F64));
        let alloc = f.add_inst(entry, MOp::Alloc { ty: MType::F64, count: 32 }, MType::Ptr);
        for k in 0..32u32 {
            let c = f.add_inst(
                entry,
                MOp::Const {
                    ty: MType::F64,
                    imm: ConstImm::Float((k as f64).to_bits()),
                },
                MType::F64,
            );
            f.add_inst(entry, MOp::Store {
                ty: MType::F64,
                addr: MValueId(alloc.0),
                offset: k as i64,
                val: MValueId(c.0),
            }, MType::Void);
        }
        let before = f.add_inst(entry, MOp::Load {
            ty: MType::F64, addr: MValueId(alloc.0), offset: 3,
        }, MType::F64);
        f.add_inst(entry, MOp::Store {
            ty: MType::F64, addr: MValueId(alloc.0),
            offset: 3, val: MValueId(100000),
        }, MType::Void);
        let after = f.add_inst(entry, MOp::Load {
            ty: MType::F64, addr: MValueId(alloc.0), offset: 3,
        }, MType::F64);
        let sum = f.add_inst(entry, MOp::FAdd {
            ty: MType::F64,
            a: MValueId(before.0),
            b: MValueId(after.0),
        }, MType::F64);
        f.add_inst(entry, MOp::Ret { val: Some(MValueId(sum.0)) }, MType::Void);

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_cow");
        let function = builder.build_function(&f).expect("IR");
        assert!(function.verify(true), "private writable initialization must verify");
        assert_eq!(store_count(&builder), 1);
        let ir = builder.module.print_to_string().to_string();
        assert!(ir.contains("llvm.memcpy") && ir.contains("jx_lit_fresh"));
        let engine = builder.module.create_jit_execution_engine(
            inkwell::OptimizationLevel::Default,
        ).expect("JIT");
        let entry_addr = engine.get_function_address("jx_func_0").expect("native entry");
        let native: unsafe extern "C" fn(f64) -> f64 = unsafe {
            std::mem::transmute(entry_addr)
        };
        // If the fold reuses mutable rodata, the second call returns 40+70
        // instead of 3+70. If the extra store vanished, both return 6.
        assert_eq!(unsafe { native(40.0) }, 43.0);
        assert_eq!(unsafe { native(70.0) }, 73.0);
        assert_eq!(unsafe { native(-8.0) }, -5.0);
    }

    #[test]
    fn literal_fold_declines_on_out_of_range_mutation() {
        let mut f = MssaFunction::new(MType::Void);
        let entry = f.entry;
        let alloc = f.add_inst(entry, MOp::Alloc { ty: MType::F64, count: 16 }, MType::Ptr);
        for k in 0..16u32 {
            let c = f.add_inst(entry, MOp::Const {
                ty: MType::F64, imm: ConstImm::Float((k as f64).to_bits()),
            }, MType::F64);
            f.add_inst(entry, MOp::Store {
                ty: MType::F64, addr: MValueId(alloc.0),
                offset: k as i64, val: MValueId(c.0),
            }, MType::Void);
        }
        f.params.push((MValueId(200000), MType::F64));
        f.add_inst(entry, MOp::Store {
            ty: MType::F64, addr: MValueId(alloc.0),
            offset: 16, val: MValueId(200000),
        }, MType::Void);
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_oob");
        builder.build_function(&f).expect("IR");
        assert!(builder.module.get_global("jx_lit_img_0").is_none());
        assert_eq!(store_count(&builder), 17);
    }

    /// A pointer Phi on a loop back-edge may be folded when every incoming
    /// pointer belongs to the same private allocation, including cycles.
    /// A single native invocation allocating two identical JS-like numeric
    /// buffers must not alias their writable copies. This is the native
    /// backing-store analogue of f() !== f() at the JavaScript object level.
    #[test]
    fn literal_fold_two_fresh_buffers_do_not_share_mutations() {
        let mut f = MssaFunction::new(MType::F64);
        let entry = f.entry;
        let mut allocations = Vec::new();
        for _ in 0..2 {
            let alloc = f.add_inst(entry,
                MOp::Alloc { ty: MType::F64, count: 32 }, MType::Ptr);
            for k in 0..32 {
                let c = f.add_inst(entry, MOp::Const {
                    ty: MType::F64, imm: ConstImm::Float((k as f64).to_bits()),
                }, MType::F64);
                f.add_inst(entry, MOp::Store {
                    ty: MType::F64, addr: MValueId(alloc.0), offset: k,
                    val: MValueId(c.0),
                }, MType::Void);
            }
            allocations.push(MValueId(alloc.0));
        }
        let poison = f.add_inst(entry, MOp::Const {
            ty: MType::F64, imm: ConstImm::Float(99.0f64.to_bits()),
        }, MType::F64);
        f.add_inst(entry, MOp::Store {
            ty: MType::F64, addr: allocations[0], offset: 0,
            val: MValueId(poison.0),
        }, MType::Void);
        // Both allocations have later private mutations, so both must copy
        // their own backing from the same read-only initialization values.
        let change_b = f.add_inst(entry, MOp::Const {
            ty: MType::F64, imm: ConstImm::Float(8.0f64.to_bits()),
        }, MType::F64);
        f.add_inst(entry, MOp::Store {
            ty: MType::F64, addr: allocations[1], offset: 1,
            val: MValueId(change_b.0),
        }, MType::Void);
        let b0 = f.add_inst(entry, MOp::Load {
            ty: MType::F64, addr: allocations[1], offset: 0,
        }, MType::F64);
        f.add_inst(entry, MOp::Ret { val: Some(MValueId(b0.0)) }, MType::Void);

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_two_private_buffers");
        let function = builder.build_function(&f).expect("LLVM IR");
        assert!(function.verify(true));
        let text = builder.module.print_to_string().to_string();
        assert_eq!(text.matches("call void @llvm.memcpy").count(), 2,
            "each local allocation needs its own initialized copy");
        assert_eq!(store_count(&builder), 2,
            "only the two real mutations survive");
        let engine = builder.module.create_jit_execution_engine(
            inkwell::OptimizationLevel::Default,
        ).expect("JIT");
        let ptr = engine.get_function_address("jx_func_0").expect("entry");
        let native: unsafe extern "C" fn() -> f64 = unsafe {
            std::mem::transmute(ptr)
        };
        assert_eq!(unsafe { native() }, 0.0);
        assert_eq!(unsafe { native() }, 0.0);
    }

    /// Real s2/s4 emit all literal Consts ahead of the buffer Alloc,
    /// followed by thousands of contiguous element Stores. The fold must
    /// recognize that form and preserve the later local mutation.
    #[test]
    fn literal_fold_hoisted_constants_are_copied_into_fresh_backing() {
        let mut f = MssaFunction::new(MType::F64);
        let entry = f.entry;
        let values: Vec<MValueId> = (0..32).map(|k| {
            let c = f.add_inst(entry, MOp::Const {
                ty: MType::F64,
                imm: ConstImm::Float((k as f64).to_bits()),
            }, MType::F64);
            MValueId(c.0)
        }).collect();
        let alloc = f.add_inst(entry, MOp::Alloc {
            ty: MType::F64, count: 32,
        }, MType::Ptr);
        for (k, &val) in values.iter().enumerate() {
            f.add_inst(entry, MOp::Store {
                ty: MType::F64, addr: MValueId(alloc.0),
                offset: k as i64, val,
            }, MType::Void);
        }
        let overwrite = f.add_inst(entry, MOp::Const {
            ty: MType::F64, imm: ConstImm::Float(77.0f64.to_bits()),
        }, MType::F64);
        f.add_inst(entry, MOp::Store {
            ty: MType::F64, addr: MValueId(alloc.0), offset: 3,
            val: MValueId(overwrite.0),
        }, MType::Void);
        let loaded = f.add_inst(entry, MOp::Load {
            ty: MType::F64, addr: MValueId(alloc.0), offset: 4,
        }, MType::F64);
        f.add_inst(entry, MOp::Ret {
            val: Some(MValueId(loaded.0)),
        }, MType::Void);
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_hoisted_consts");
        let function = builder.build_function(&f).expect("LLVM IR");
        assert!(function.verify(true));
        let ir = builder.module.print_to_string().to_string();
        assert!(ir.contains("llvm.memcpy"),
            "hoisted 32-element literal must become rodata plus private memcpy");
        assert_eq!(store_count(&builder), 1,
            "the post-initialization real mutation must remain");
        let engine = builder.module.create_jit_execution_engine(
            inkwell::OptimizationLevel::Default,
        ).expect("JIT");
        let ptr = engine.get_function_address("jx_func_0").expect("native");
        let native: unsafe extern "C" fn() -> f64 = unsafe {
            std::mem::transmute(ptr)
        };
        assert_eq!(unsafe { native() }, 4.0);
        assert_eq!(unsafe { native() }, 4.0);
    }

    #[test]
    fn literal_fold_phi_cycle_proves_one_owned_buffer() {
        let elems: Vec<f64> = (0..32).map(|i| i as f64).collect();
        let mut f = literal_buffer_mssa(&elems, 3);
        let entry = f.entry;
        let base = alloc_of(&f);
        let folded: HashSet<MInstId> = f.insts.iter().filter_map(|(&id, ins)| {
            matches!(ins.op, MOp::Store { addr, .. } if addr == base).then_some(id)
        }).collect();
        // A loop header: initial pointer comes from Alloc and every backedge
        // forwards the exact same Phi. The raw provenance graph is tested
        // independently of constructing CFG edges for a native entry.
        let phi_id = MInstId(8000);
        let phi_value = MValueId(phi_id.0);
        let mut inputs = BTreeMap::new();
        inputs.insert(crate::ir::pcssa::EdgeId(100), (entry, base));
        inputs.insert(crate::ir::pcssa::EdgeId(101), (entry, phi_value));
        f.add_inst_at(entry, phi_id, MOp::Phi {
            block: entry, operands: inputs,
        }, MType::Ptr);
        assert_eq!(
            classify_literal_buffer_uses(&f, base, &folded, MType::F64, 32),
            Some(LiteralUseKind::ReadOnly),
            "loop-carried Phi with only one allocation root must be admitted",
        );
    }

    /// A Phi with any incoming pointer not owned by this exact buffer must
    /// decline, even when one branch originated from the literal.
    #[test]
    fn literal_fold_phi_rejects_foreign_buffer_and_propagates_rejection() {
        let elems: Vec<f64> = (0..32).map(|i| i as f64).collect();
        let mut f = literal_buffer_mssa(&elems, 3);
        let entry = f.entry;
        let base = alloc_of(&f);
        let folded: HashSet<MInstId> = f.insts.iter().filter_map(|(&id, ins)| {
            matches!(ins.op, MOp::Store { addr, .. } if addr == base).then_some(id)
        }).collect();
        let foreign = f.add_inst(entry,
            MOp::Alloc { ty: MType::F64, count: 32 }, MType::Ptr);
        let phi_id = MInstId(9000);
        let mut inputs = BTreeMap::new();
        inputs.insert(crate::ir::pcssa::EdgeId(200), (entry, base));
        inputs.insert(crate::ir::pcssa::EdgeId(201), (entry, MValueId(foreign.0)));
        f.add_inst_at(entry, phi_id, MOp::Phi {
            block: entry, operands: inputs,
        }, MType::Ptr);
        assert_eq!(
            classify_literal_buffer_uses(&f, base, &folded, MType::F64, 32),
            None,
            "a foreign pointer in a Phi must decline the whole fold",
        );
    }

    #[test]
    fn literal_fold_declines_below_the_threshold() {
        let elems: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let mssa = literal_buffer_mssa(&elems, 0);

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_small");
        let func = builder.build_function(&mssa).expect("IR build");
        assert!(func.verify(true));
        assert!(
            builder.module.get_global("jx_lit_img_0").is_none(),
            "a short literal is cheaper as stores"
        );
        assert_eq!(store_count(&builder), 8, "the stores must be emitted as before");
    }

    #[test]
    fn literal_fold_declines_when_the_run_is_not_contiguous() {
        // The same constants, but the run is interrupted: the pattern scan
        // stops at the first non-const/store pair.
        let elems: Vec<f64> = (0..32).map(|i| i as f64).collect();
        let mut f = MssaFunction::new(MType::Void);
        let entry = f.entry;
        let alloc = f.add_inst(entry, MOp::Alloc { ty: MType::F64, count: 32 }, MType::Ptr);
        for (k, &e) in elems.iter().enumerate() {
            let c = f.add_inst(
                entry,
                MOp::Const { ty: MType::F64, imm: ConstImm::Float(e.to_bits()) },
                MType::F64,
            );
            if k == 4 {
                // An unrelated instruction between the const and its store.
                f.add_inst(entry, MOp::Safepoint { id: 1 }, MType::Void);
            }
            f.add_inst(
                entry,
                MOp::Store { ty: MType::F64, addr: MValueId(alloc.0), offset: k as i64, val: MValueId(c.0) },
                MType::Void,
            );
        }
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_split");
        let func = builder.build_function(&f).expect("IR build");
        assert!(func.verify(true));
        assert!(
            builder.module.get_global("jx_lit_img_0").is_none(),
            "an interrupted run must decline the fold"
        );
        assert_eq!(store_count(&builder), 32, "the stores must be emitted as before");
    }

    #[test]
    fn literal_fold_names_images_uniquely_across_functions() {
        // One module, two bodies, each with its own literal buffer: the images
        // must not merge into a single global.
        let elems: Vec<f64> = (0..24).map(|i| i as f64).collect();
        let entry = literal_buffer_mssa(&elems, 0);
        let companion = literal_buffer_mssa(&elems, 1);

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_two");
        let func = builder.build_image(&entry, &[(9, companion)]).expect("IR build");
        assert!(func.verify(true));
        assert_eq!(store_count(&builder), 0, "both bodies fold");
        assert!(builder.module.get_global("jx_lit_img_0").is_some(), "entry image");
        assert!(builder.module.get_global("jx_lit_img_1").is_some(), "companion image");
    }
    #[test]
    fn stack_guard_allows_entry_only_alloca_without_reentry() {
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_safe_entry");
        let mut f=MssaFunction::new(MType::Void);
        let e=f.entry;
        f.add_inst(e,MOp::Alloc {ty:MType::F64,count:32},MType::Ptr);
        f.add_inst(e,MOp::Ret {val:None},MType::Void);
        let compiled=builder.build_function(&f).expect("entry-only stack alloca");
        assert!(compiled.verify(true));
    }

    #[test]
    fn stack_guard_refuses_nonentry_loop_alloca_before_native_effects() {
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_loop_refusal");
        let mut f=MssaFunction::new(MType::Void);
        let e=f.entry;
        let loop_body=f.add_block();
        f.add_inst(e,MOp::Jump {target:loop_body},MType::Void);
        f.add_inst(loop_body,MOp::Alloc {ty:MType::F64,count:1024},MType::Ptr);
        f.add_inst(loop_body,MOp::Jump {target:loop_body},MType::Void);
        let reason=builder.build_function(&f).expect_err("repeated alloca must refuse");
        assert!(reason.contains("JX-METAL-STACK-DECLINED"),"{reason}");
        assert!(reason.contains("non-entry"),"{reason}");
    }

    #[test]
    fn stack_guard_refuses_reentered_entry_even_if_alloca_is_small() {
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_entry_reentry_refusal");
        let mut f=MssaFunction::new(MType::Void);
        let e=f.entry;
        // Even the 8-byte frame_base alloca grows without bound if a
        // backend CFG jumps back to its actual entry. Reject all such CFGs.
        f.add_inst(e,MOp::Jump {target:e},MType::Void);
        let reason=builder.build_function(&f).expect_err("entry loop must refuse");
        assert!(reason.contains("JX-METAL-STACK-DECLINED"),"{reason}");
        assert!(reason.contains("re-entered entry"),"{reason}");
    }

    #[test]
    fn stack_guard_admits_a_bounded_nonentry_alloca_in_an_acyclic_block() {
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_branch_admit");
        let mut f=MssaFunction::new(MType::Void);
        let e=f.entry;
        let after=f.add_block();
        f.add_inst(e,MOp::Jump {target:after},MType::Void);
        // 16 x i64 = 128 bytes, in a block nothing jumps back to. The alloca
        // executes at most once per invocation, so the frame cost is exactly
        // its size — which is what the entry-only rule refused to see.
        let alloc=f.add_inst(after,MOp::Alloc {ty:MType::I64,count:16},MType::Ptr);
        let c=f.add_inst(after,MOp::Const{ty:MType::I64,imm:ConstImm::Int(7)},MType::I64);
        f.add_inst(after,MOp::Store{ty:MType::I64,addr:MValueId(alloc.0),offset:3,val:MValueId(c.0)},MType::Void);
        f.add_inst(after,MOp::Ret {val:None},MType::Void);
        let compiled=builder.build_function(&f).expect("acyclic non-entry alloca must be admitted");
        assert!(compiled.verify(true));
        // Frame accounting: the buffer is counted into the frame, not ignored.
        // 8 for `frame_base` plus 16 x i64.
        assert_eq!(builder.native_frame_alloca_bytes(),8+128,"frame base plus 16 x i64 counted into the frame");
        // Alignment is explicit, not inherited from an `[N x i64]` default.
        let mut alignments:Vec<u32>=Vec::new();
        for bb in compiled.get_basic_blocks() {
            for inst in bb.get_instructions() {
                if inst.get_opcode()==InstructionOpcode::Alloca {
                    alignments.push(inst.get_alignment().expect("alloca alignment"));
                }
            }
        }
        assert_eq!(alignments,vec![NATIVE_ALLOCA_ALIGNMENT;alignments.len()],
            "every alloca carries the frame's standard alignment");
    }

    #[test]
    fn stack_guard_admits_the_helper_argument_block_off_entry() {
        // The object family's real shape: `AllocObject` is a runtime helper, so
        // `lower_helper_call` emits its 136-byte argument block in whatever
        // block the call sits in. When that block is acyclic the block is
        // admitted — this is the case that used to cost the whole family.
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_helper_off_entry");
        let mut f=MssaFunction::new(MType::I64);
        let e=f.entry;
        let body=f.add_block();
        f.add_inst(e,MOp::Jump{target:body},MType::Void);
        let shape=f.add_inst(body,MOp::Const{ty:MType::I64,imm:ConstImm::Int(1)},MType::I64);
        let count=f.add_inst(body,MOp::Const{ty:MType::I64,imm:ConstImm::Int(2)},MType::I64);
        let helper=crate::backend::metal_dispatch::RuntimeHelper::AllocObject;
        let call=f.add_inst(body,MOp::HelperCall{
            helper: crate::backend::metal_dispatch::runtime_helper_dispatch_id(helper),
            args:vec![MValueId(shape.0),MValueId(count.0)],
            ret:MType::I64,
        },MType::I64);
        f.add_inst(body,MOp::Ret{val:Some(MValueId(call.0))},MType::Void);
        let compiled=builder.build_function(&f).expect("helper block in an acyclic block must be admitted");
        assert!(compiled.verify(true));
        // frame_base (8) + rt_block (136).
        assert_eq!(builder.native_frame_alloca_bytes(),8+136,"frame base plus the helper argument block");
    }

    #[test]
    fn stack_guard_refuses_an_oversized_nonentry_alloca() {
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_oversized");
        let mut f=MssaFunction::new(MType::Void);
        let e=f.entry;
        let after=f.add_block();
        f.add_inst(e,MOp::Jump{target:after},MType::Void);
        // 16384 x f64 = 128 KiB, over the 64 KiB per-allocation cap, in a block
        // nothing jumps back to. Acyclicity does not rescue an absurd request.
        f.add_inst(after,MOp::Alloc{ty:MType::F64,count:16384},MType::Ptr);
        f.add_inst(after,MOp::Ret{val:None},MType::Void);
        let reason=builder.build_function(&f).expect_err("oversized alloca must refuse");
        assert!(reason.contains("JX-METAL-STACK-DECLINED"),"{reason}");
        assert!(reason.contains("per-allocation cap"),"{reason}");
    }

    #[test]
    fn stack_guard_refuses_a_frame_over_the_total_cap() {
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_frame_cap");
        let mut f=MssaFunction::new(MType::Void);
        let e=f.entry;
        // Five acyclic blocks, each carrying a 64 KiB (8192 x f64) buffer — each one
        // alone is exactly at the per-allocation cap, and the 320 KiB total is
        // over the 256 KiB frame cap.
        let mut prev=e;
        for _ in 0..5 {
            let b=f.add_block();
            f.add_inst(prev,MOp::Jump{target:b},MType::Void);
            f.add_inst(b,MOp::Alloc{ty:MType::F64,count:8192},MType::Ptr);
            prev=b;
        }
        f.add_inst(prev,MOp::Ret{val:None},MType::Void);
        let reason=builder.build_function(&f).expect_err("frame over the cap must refuse");
        assert!(reason.contains("JX-METAL-STACK-DECLINED"),"{reason}");
        assert!(reason.contains("frame cap"),"{reason}");
    }

    #[test]
    fn stack_guard_records_a_nonentry_alloca_in_the_safepoint_machine_map() {
        // A buffer live across a safepoint must appear in that safepoint's
        // machine map: the map is the frame's root set, and an alloca the
        // collector cannot find is an alloca it cannot keep still.
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_alloca_stackmap");
        let mut f=MssaFunction::new(MType::Void);
        let e=f.entry;
        let body=f.add_block();
        f.add_inst(e,MOp::Jump{target:body},MType::Void);
        let alloc=f.add_inst(body,MOp::Alloc{ty:MType::I64,count:8},MType::Ptr);
        let sp=f.add_inst(body,MOp::Safepoint{id:7},MType::Void);
        // A use strictly after the safepoint, so the buffer is live at it.
        let c=f.add_inst(body,MOp::Const{ty:MType::I64,imm:ConstImm::Int(1)},MType::I64);
        f.add_inst(body,MOp::Store{ty:MType::I64,addr:MValueId(alloc.0),offset:0,val:MValueId(c.0)},MType::Void);
        f.add_inst(body,MOp::Ret{val:None},MType::Void);
        let _=sp;
        let compiled=builder.build_function(&f).expect("acyclic non-entry alloca with a safepoint");
        assert!(compiled.verify(true));
        assert_eq!(builder.safepoint_maps.len(),1,"one safepoint");
        let map=&builder.safepoint_maps[0];
        assert!(map.entries.iter().any(|(v,_)| *v==MValueId(alloc.0)),
            "the non-entry alloca is in the safepoint's machine map");
        builder.verify_machine_map_coverage(&f).expect("C4 coverage holds");
    }

    #[test]
    fn stack_guard_nonentry_readonly_loop_literal_declines_conservatively() {
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_folded_loop");
        let mut f=MssaFunction::new(MType::F64);
        let entry=f.entry;
        let body=f.add_block();
        f.add_inst(entry,MOp::Jump {target:body},MType::Void);
        let alloc=f.add_inst(body,MOp::Alloc {ty:MType::F64,count:32},MType::Ptr);
        for k in 0..32 {
            let c=f.add_inst(body,MOp::Const {
                ty:MType::F64,imm:ConstImm::Float((k as f64+0.25).to_bits()),
            },MType::F64);
            f.add_inst(body,MOp::Store {
                ty:MType::F64,addr:MValueId(alloc.0),offset:k as i64,val:MValueId(c.0)
            },MType::Void);
        }
        let load=f.add_inst(body,MOp::Load {
            ty:MType::F64,addr:MValueId(alloc.0),offset:7,
        },MType::F64);
        // A real back edge: `body` jumps to itself, so the alloca can execute
        // once per iteration and the frame grows without bound. The exit
        // returns a constant, because `load` is defined in a block that does
        // not dominate it.
        let cond=f.add_inst(body,MOp::Const {
            ty:MType::I8,imm:ConstImm::Int(0),
        },MType::I8);
        let after=f.add_block();
        f.add_inst(body,MOp::Br {cond:MValueId(cond.0),then:body,els:after},MType::Void);
        let zero=f.add_inst(after,MOp::Const {
            ty:MType::F64,imm:ConstImm::Float(0f64.to_bits()),
        },MType::F64);
        f.add_inst(after,MOp::Ret {val:Some(MValueId(zero.0))},MType::Void);
        let _=load;
        let why=builder.build_function(&f).expect_err("off-entry loop literal must decline under entry-only fold policy");
        assert!(why.contains("JX-METAL-STACK-DECLINED"),"{why}");
        assert!(why.contains("non-entry"),"{why}");
    }

    #[test]
    fn stack_guard_mutable_loop_literal_must_decline_instead_of_folding() {
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_mutable_loop");
        let mut f=MssaFunction::new(MType::Void);
        let entry=f.entry;
        let body=f.add_block();
        f.add_inst(entry,MOp::Jump {target:body},MType::Void);
        let alloc=f.add_inst(body,MOp::Alloc {ty:MType::F64,count:32},MType::Ptr);
        for k in 0..32 {
            let c=f.add_inst(body,MOp::Const {
                ty:MType::F64,imm:ConstImm::Float((k as f64).to_bits()),
            },MType::F64);
            f.add_inst(body,MOp::Store {
                ty:MType::F64,addr:MValueId(alloc.0),offset:k as i64,val:MValueId(c.0)
            },MType::Void);
        }
        let change=f.add_inst(body,MOp::Const{
            ty:MType::F64,imm:ConstImm::Float(999.0f64.to_bits())
        },MType::F64);
        f.add_inst(body,MOp::Store{
            ty:MType::F64,addr:MValueId(alloc.0),offset:0,val:MValueId(change.0)
        },MType::Void);
        // A real back edge, so the mutable buffer is re-initialised once per
        // iteration and the frame grows without bound.
        let cond=f.add_inst(body,MOp::Const {
            ty:MType::I8,imm:ConstImm::Int(0),
        },MType::I8);
        let after=f.add_block();
        f.add_inst(body,MOp::Br {cond:MValueId(cond.0),then:body,els:after},MType::Void);
        f.add_inst(after,MOp::Ret {val:None},MType::Void);
        let reason=builder.build_function(&f).expect_err("mutable loop buffer must decline");
        assert!(reason.contains("JX-METAL-STACK-DECLINED"),"{reason}");
        assert!(reason.contains("non-entry"),"{reason}");
    }

    #[test]
    fn stack_guard_still_refuses_a_helper_call_inside_a_loop_body() {
        // The shape `tests/llvm_exceptions.rs` builds: a runtime-helper call in
        // a loop body. `lower_helper_call` emits its 136-byte argument block in
        // the calling block, and that block is on a cycle
        // (block_2 → rt_ok → block_1 → block_2), so the alloca executes once
        // per iteration and the frame grows without bound. Acyclicity is the
        // admission property, and this block does not have it — so it declines,
        // exactly as the entry-only rule declined it.
        let context=Context::create();
        let mut builder=LlvmBuilder::new(&context,"jx_stack_helper_in_loop");
        let mut f=MssaFunction::new(MType::I64);
        let b0=f.entry;
        let b1=f.add_block();
        let b2=f.add_block();
        let b3=f.add_block();
        let shape=f.add_inst(b0,MOp::Const{ty:MType::I64,imm:ConstImm::Int(1)},MType::I64);
        let count=f.add_inst(b0,MOp::Const{ty:MType::I64,imm:ConstImm::Int(2)},MType::I64);
        let owner=f.add_inst(b0,MOp::HelperCall{
            helper: crate::backend::metal_dispatch::runtime_helper_dispatch_id(
                crate::backend::metal_dispatch::RuntimeHelper::AllocObject),
            args:vec![MValueId(shape.0),MValueId(count.0)],
            ret:MType::I64,
        },MType::I64);
        f.add_inst(b0,MOp::Jump{target:b1},MType::Void);
        // Loop header: φ over the induction variable, then branch.
        let mut ops=std::collections::BTreeMap::new();
        ops.insert(crate::ir::pcssa::ids::EdgeId(0),(b0,MValueId(shape.0)));
        let phi=f.add_inst(b1,MOp::Phi{block:b1,operands:ops},MType::I64);
        let three=f.add_inst(b1,MOp::Const{ty:MType::I64,imm:ConstImm::Int(3)},MType::I64);
        let cmp=f.add_inst(b1,MOp::ICmp{op:CmpOp::Lt,ty:MType::I64,a:MValueId(phi.0),b:MValueId(three.0)},MType::I8);
        f.add_inst(b1,MOp::Br{cond:MValueId(cmp.0),then:b2,els:b3},MType::Void);
        // The throwing call, inside the loop body.
        let idx0=f.add_inst(b2,MOp::Const{ty:MType::I64,imm:ConstImm::Int(0)},MType::I64);
        let val42=f.add_inst(b2,MOp::Const{ty:MType::I64,imm:ConstImm::Int(42)},MType::I64);
        f.add_inst(b2,MOp::HelperCall{
            helper: crate::backend::metal_dispatch::runtime_helper_dispatch_id(
                crate::backend::metal_dispatch::RuntimeHelper::StoreRootScalar),
            args:vec![MValueId(owner.0),MValueId(idx0.0),MValueId(val42.0)],
            ret:MType::I64,
        },MType::I64);
        let one=f.add_inst(b2,MOp::Const{ty:MType::I64,imm:ConstImm::Int(1)},MType::I64);
        let nxt=f.add_inst(b2,MOp::Add{ty:MType::I64,a:MValueId(phi.0),b:MValueId(one.0)},MType::I64);
        f.add_inst(b2,MOp::Jump{target:b1},MType::Void);
        // The exit is acyclic, so its own helper block is admitted — the
        // decline comes from the loop body alone.
        let read=f.add_inst(b3,MOp::HelperCall{
            helper: crate::backend::metal_dispatch::runtime_helper_dispatch_id(
                crate::backend::metal_dispatch::RuntimeHelper::ReadRootSlot),
            args:vec![MValueId(owner.0),MValueId(idx0.0)],
            ret:MType::I64,
        },MType::I64);
        f.add_inst(b3,MOp::Ret{val:Some(MValueId(read.0))},MType::Void);
        if let MOp::Phi{operands,..}=&mut f.insts.get_mut(&MInstId(phi.0)).unwrap().op {
            operands.insert(crate::ir::pcssa::ids::EdgeId(1),(b2,MValueId(nxt.0)));
        }
        let reason=builder.build_function(&f).expect_err("a loop-body helper alloca must still decline");
        assert!(reason.contains("JX-METAL-STACK-DECLINED"),"{reason}");
        assert!(reason.contains("non-entry"),"{reason}");
    }

    // -----------------------------------------------------------------------
    // C4 transfer availability: a recorded value must have a machine value AT
    // the exit block, or the exit keeps its generic runtime trap
    // -----------------------------------------------------------------------

    use crate::backend::llvm::gc::{JxTransferValue, TransferRecord, LOC_KIND_REGISTER};
    use crate::backend::mssa::continuation::NativeExitIdentity;

    /// A transfer record naming `values` (and optionally separate GC-ref rows),
    /// with the identity the receiver would accept.
    fn record_naming(values: &[u32], gc_refs: &[u32]) -> TransferRecord {
        let wire = |ids: &[u32]| -> Vec<JxTransferValue> {
            ids.iter()
                .map(|&v| JxTransferValue {
                    value_id: v,
                    kind: LOC_KIND_REGISTER,
                    reg_or_const: 0,
                    offset: 0,
                    reserved: 0,
                })
                .collect()
        };
        TransferRecord {
            bytecode_pc: 128,
            phase: 0,
            frame_size: 64,
            state_id: 42,
            exit_tag: 42,
            identity: Some(NativeExitIdentity {
                bytecode_version: 3,
                bytecode_hash: [0x5a; 32],
                heap_owner: 0x0bad_f00d,
                relocation_epoch: 7,
                function_id: 11,
            }),
            values: wire(values),
            gc_refs: wire(gc_refs),
        }
    }

    /// The do-while shape at MSSA level: the guard sits in the loop header, so
    /// the lowering splits the header and the back edge leaves from the pass
    /// block. The latch's values are live on the pass path but NOT on the fail
    /// path — a record naming them used to emit `store` of a φ defined in the
    /// latch into the fail block, which the verifier rejects with
    /// "Instruction does not dominate all uses".
    ///
    /// Returns the function plus the guard's instruction id and the ids of the
    /// header's own φ and the latch's two adds.
    fn dowhile_loop_mssa() -> (MssaFunction, MInstId, MValueId, MValueId, MValueId) {
        let mut f = MssaFunction::new(MType::I64);
        f.params.push((MValueId(100), MType::I64));
        let b0 = f.entry;
        let b1 = f.add_block();
        let b2 = f.add_block();

        let i0 = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
        let s0 = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
        let ten = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(10) }, MType::I64);
        let one = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
        f.add_inst(b0, MOp::Jump { target: b1 }, MType::Void);

        let mut ops_i = BTreeMap::new();
        ops_i.insert(EdgeId(0), (b0, MValueId(i0.0)));
        let phi_i = f.add_inst(b1, MOp::Phi { block: b1, operands: ops_i }, MType::I64);
        let mut ops_s = BTreeMap::new();
        ops_s.insert(EdgeId(0), (b0, MValueId(s0.0)));
        let phi_s = f.add_inst(b1, MOp::Phi { block: b1, operands: ops_s }, MType::I64);
        let cond = f.add_inst(
            b1,
            MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(phi_i.0), b: MValueId(ten.0) },
            MType::I8,
        );
        let guard = f.add_inst(b1, MOp::Guard { cond: MValueId(cond.0), trap: 7 }, MType::Void);
        f.add_inst(b1, MOp::Jump { target: b2 }, MType::Void);

        let i2 = f.add_inst(b2, MOp::Add { ty: MType::I64, a: MValueId(phi_i.0), b: MValueId(one.0) }, MType::I64);
        let s2 = f.add_inst(b2, MOp::Add { ty: MType::I64, a: MValueId(phi_s.0), b: MValueId(phi_i.0) }, MType::I64);
        f.add_inst(b2, MOp::Jump { target: b1 }, MType::Void);

        if let MOp::Phi { operands, .. } = &mut f.insts.get_mut(&MInstId(phi_i.0)).unwrap().op {
            operands.insert(EdgeId(1), (b2, MValueId(i2.0)));
        }
        if let MOp::Phi { operands, .. } = &mut f.insts.get_mut(&MInstId(phi_s.0)).unwrap().op {
            operands.insert(EdgeId(1), (b2, MValueId(s2.0)));
        }
        (f, guard, MValueId(phi_i.0), MValueId(i2.0), MValueId(s2.0))
    }

    /// A record naming the latch's loop-carried values is declined: those
    /// values have no machine value on the guard's fail path, so the exit
    /// keeps its generic runtime trap instead of emitting a store the
    /// verifier would reject. The function still builds and verifies.
    #[test]
    fn a_recorded_value_that_does_not_dominate_the_exit_declines_the_transfer() {
        let (f, guard, phi_i, i2, s2) = dowhile_loop_mssa();
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_transfer_loop_declined");
        // The record names the header's own φ (available at the exit) AND both
        // latch values (not) — the mixed case the corpus shapes hit.
        let mut records = HashMap::new();
        records.insert(guard, record_naming(&[phi_i.0, i2.0, s2.0], &[]));
        builder.set_transfer_records(records);

        let func = builder.build_function(&f).expect("the declined exit must still build");
        assert!(func.verify(true));
        let text = func.print_to_string().to_str().unwrap().to_string();
        assert!(
            !text.contains("jx_deopt_transfer"),
            "a value with no machine value at the exit must not be spilled:\n{text}"
        );
        assert!(
            text.contains("guard_fail"),
            "the fail path must remain, trapping generically:\n{text}"
        );
    }

    /// A record whose every value dominates the exit — the header's own φ and
    /// the values defined before the guard in the same block — still
    /// transfers: the availability check must not over-decline.
    #[test]
    fn a_record_whose_values_all_dominate_the_exit_still_transfers() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_transfer_admitted");
        let mut f = MssaFunction::new(MType::I64);
        let b0 = f.entry;
        f.params.push((MValueId(100), MType::I64));
        let a = f.add_inst(b0, MOp::Add { ty: MType::I64, a: MValueId(100), b: MValueId(100) }, MType::I64);
        let cond = f.add_inst(
            b0,
            MOp::ICmp { op: CmpOp::Gt, ty: MType::I64, a: MValueId(a.0), b: MValueId(100) },
            MType::I8,
        );
        let guard = f.add_inst(b0, MOp::Guard { cond: MValueId(cond.0), trap: 7 }, MType::Void);
        f.add_inst(b0, MOp::Ret { val: Some(MValueId(a.0)) }, MType::Void);

        let mut records = HashMap::new();
        records.insert(guard, record_naming(&[100, a.0], &[]));
        builder.set_transfer_records(records);

        let func = builder.build_function(&f).expect("an admissible exit must build");
        assert!(func.verify(true));
        let text = func.print_to_string().to_str().unwrap().to_string();
        assert!(
            text.contains("call i32 @jx_deopt_transfer("),
            "every recorded value dominates the exit, so the transfer must be emitted:\n{text}"
        );
    }

    /// A forged record naming a value no instruction defines — and that is
    /// not a parameter — is declined rather than trusted: the exit keeps its
    /// generic trap and the build neither panics nor emits invalid IR.
    #[test]
    fn a_forged_record_naming_an_undefined_value_is_declined() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_transfer_forged");
        let mut f = MssaFunction::new(MType::I64);
        let b0 = f.entry;
        f.params.push((MValueId(100), MType::I64));
        let cond = f.add_inst(
            b0,
            MOp::ICmp { op: CmpOp::Gt, ty: MType::I64, a: MValueId(100), b: MValueId(100) },
            MType::I8,
        );
        let guard = f.add_inst(b0, MOp::Guard { cond: MValueId(cond.0), trap: 7 }, MType::Void);
        f.add_inst(b0, MOp::Ret { val: Some(MValueId(100)) }, MType::Void);

        let mut records = HashMap::new();
        records.insert(guard, record_naming(&[100, 999], &[]));
        builder.set_transfer_records(records);

        let func = builder.build_function(&f).expect("a forged record must decline, not fail");
        assert!(func.verify(true));
        let text = func.print_to_string().to_str().unwrap().to_string();
        assert!(
            !text.contains("jx_deopt_transfer"),
            "a value with no definition must never be spilled:\n{text}"
        );
    }

    /// A GC-ref row naming a value the record's value rows never carried is
    /// declined: the reconciliation below would have no spilled slot to point
    /// it at, and the answer is the generic trap rather than a panic.
    #[test]
    fn a_gc_ref_row_without_a_value_row_is_declined() {
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_transfer_orphan_ref");
        let mut f = MssaFunction::new(MType::I64);
        let b0 = f.entry;
        f.params.push((MValueId(100), MType::I64));
        let cond = f.add_inst(
            b0,
            MOp::ICmp { op: CmpOp::Gt, ty: MType::I64, a: MValueId(100), b: MValueId(100) },
            MType::I8,
        );
        let guard = f.add_inst(b0, MOp::Guard { cond: MValueId(cond.0), trap: 7 }, MType::Void);
        f.add_inst(b0, MOp::Ret { val: Some(MValueId(100)) }, MType::Void);

        let mut records = HashMap::new();
        records.insert(guard, record_naming(&[100], &[999]));
        builder.set_transfer_records(records);

        let func = builder.build_function(&f).expect("an orphan GC-ref row must decline, not panic");
        assert!(func.verify(true));
        let text = func.print_to_string().to_str().unwrap().to_string();
        assert!(
            !text.contains("jx_deopt_transfer"),
            "a GC-ref row without a value row must never be emitted:\n{text}"
        );
    }

    /// The availability index itself: a value defined in the exit's own block
    /// BEFORE the exit is available; one defined after it is not, because the
    /// split puts it in the continuation that does not dominate the fail path.
    #[test]
    fn transfer_availability_reads_same_block_order() {
        let (f, guard, _phi_i, i2, _s2) = dowhile_loop_mssa();
        let avail = TransferAvailability::build(&f);
        let guard_block = f
            .insts
            .values()
            .find(|i| matches!(i.op, MOp::Guard { .. }))
            .map(|i| i.block)
            .unwrap();
        let latch_block = f
            .blocks
            .keys()
            .copied()
            .find(|&b| b != f.entry && b != guard_block)
            .unwrap();
        assert!(avail.dominates(f.entry, guard_block), "the entry dominates the header");
        assert!(!avail.dominates(latch_block, guard_block), "the latch does not dominate the header");
        assert!(avail.dominates(guard_block, latch_block), "the header dominates the latch");
        // A value defined in the latch is unavailable at the header's guard.
        assert!(!avail.value_available_at(i2, guard));
        // A parameter is available everywhere.
        assert!(avail.value_available_at(MValueId(100), guard));
        // An unknown id is never available.
        assert!(!avail.value_available_at(MValueId(999), guard));
    }
}
