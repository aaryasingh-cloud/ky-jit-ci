//! JX-MSSA → Cranelift IR builder.
//!
//! Lowers JX-MSSA machine ops to Cranelift IR. This is the second native
//! backend behind the same [`crate::backend::mssa::MssaFunction`] contract the
//! LLVM backend consumes: identical input, identical JX ABI, identical
//! admission and verification (which happen upstream, in the shared pipeline,
//! before a backend is chosen).
//!
//! # Lowering decisions mirrored from the LLVM backend
//!
//! Every semantic decision here is the LLVM backend's decision, re-expressed
//! in Cranelift's IR. Where Cranelift has no equivalent instruction the
//! deviation is called out at the use site:
//!
//! * Comparison results are `I8` — Cranelift's `icmp`/`fcmp` produce `i8`
//!   natively, so the LLVM backend's `zext i1 → i8` is implicit.
//! * `coerce_to` refuses cross-class integer↔float conversions: the ABI must
//!   match at admission, and inventing a conversion would change a value's
//!   meaning rather than its representation. A refusal declines the unit.
//! * Helper calls build the same 136-byte `RuntimeHelperArgs`-shaped block,
//!   zero it, store word+tag per argument, `call i64 jx_rt_<name>(ptr)`, and
//!   dispatch on the status — `JX_RT_OK` with a non-object tag takes the ok
//!   path, anything else traps (deopt to the generic path). Admission reads
//!   `metal_dispatch::helper_wire_arity`, the same authority the LLVM
//!   lowering reads, so a variadic helper's tail is admitted here exactly as
//!   it is there: fixed slots in the block, an argc/args-pointer header after
//!   them, and the tail itself in a separate stack slot that the safepoint's
//!   machine map roots under a second reserved synthetic id.
//! * `Trap`/`Deopt`/`Throw`/`Unreachable` call the same externs and then end
//!   the block with a `trap` terminator (Cranelift has no `unreachable`).
//! * `Safepoint` records the same C4 machine map, keyed by the same synthetic
//!   block root for the helper argument block.
//!
//! # Structural differences Cranelift forces
//!
//! * **Φ nodes are block parameters.** Cranelift has no `phi` instruction, so
//!   pass 1 appends a block parameter per `MOp::Phi` (before any instruction
//!   exists, which `append_block_param` requires) and pass 2 fills each
//!   terminator's block arguments by matching the successor's phis against the
//!   incoming edge.
//! * **No `alloca`.** `MOp::Alloc` and the helper argument block become sized
//!   stack slots (`create_sized_stack_slot`) addressed with `stack_addr`.
//! * **No `gep`.** Pointer arithmetic is `iadd`/`imul_imm`; fixed offsets fold
//!   into the load/store's `Offset32` operand.
//! * **`br_table` cannot pass block arguments.** A `Switch` whose successors
//!   carry phis is lowered as a comparison chain instead (see
//!   [`FnLower::lower_switch`]).

use crate::backend::cranelift::debug::{encode_source_loc, SourceLineMap, SourceLocation};
use crate::backend::mssa::{
    BinOp, ConstImm, CmpOp, FCmpOp, MBlockId, MInst, MInstId, MOp, MssaFunction, MType, MValueId,
    Safepoint,
};
use crate::ir::pcssa::ids::{EdgeId, ValueId};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::{Ieee32, Ieee64};
use std::collections::{HashMap, HashSet};
// `InstBuilder` is the generated trait that carries one method per opcode
// (`iconst`, `icmp`, `brif`, `call`, …). Without it in scope the methods exist
// but are unreachable, so every `fb.ins().<op>()` fails to resolve.
use cranelift_codegen::ir::InstBuilder;
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, BlockCall, ExtFuncData, ExternalName, FuncRef, Function, Inst,
    JumpTableData, MemFlags, Signature, StackSlotData, StackSlotKind, TrapCode, UserExternalName,
    UserFuncName, Value,
};
use cranelift_codegen::isa::TargetIsa;
use cranelift_codegen::verifier::verify_function;
use cranelift_frontend::{FuncInstBuilder, FunctionBuilder, FunctionBuilderContext};

// The native→VM transfer vocabulary is the LLVM backend's wire contract
// (`backend::llvm::gc`), shared by both backends: one record layout, one
// receiver, one set of decline reasons. Cranelift consumes it rather than
// declaring a second, incompatible form — a record this backend invented
// would be a record the receiver refuses.
#[cfg(feature = "llvm-backend")]
use crate::backend::llvm::gc::{
    TransferRecord, JxTransferRecord, JxTransferValue, LOC_KIND_STACK, TRANSFER_STUB_SYMBOL,
    TRANSFER_WIRE_VERSION,
};

/// The record and location layouts this backend materialises by hand.
///
/// [`FnLower::materialise_record`] and [`FnLower::materialise_locations`] write
/// fixed byte offsets rather than going through a typed struct, so these
/// assertions are what keeps those offsets honest: a field added to the wire
/// form fails the build here instead of silently shifting every offset the
/// receiver reads.
#[cfg(feature = "llvm-backend")]
const _: () = {
    assert!(std::mem::size_of::<JxTransferRecord>() == 112);
    assert!(std::mem::size_of::<JxTransferValue>() == 24);
};

/// Reserved trap id: a generic runtime helper returned `JX_RT_THROWN` and the
/// compiling unit carries no exceptional edge for it. Compiler-issued trap ids
/// are small, so this can never collide with a real one. Trapping deopts to
/// the generic path, which re-executes the operation with full semantics — a
/// defined fallback, never a wrong answer.
pub const HELPER_THROWN_TRAP_ID: u64 = u64::MAX;

/// Reserved synthetic root id for a runtime-helper call's argument block.
///
/// No PC-SSA value owns the block — the lowering allocates it — so the
/// safepoint's machine map records it under an id no value can take. The top
/// of the id space is reserved for exactly this, matching the LLVM backend's
/// constant of the same name so both backends project the same root set.
pub const HELPER_BLOCK_ROOT: MValueId = MValueId(u32::MAX);

/// Reserved synthetic root id for a variadic runtime-helper call's tail
/// buffer.
///
/// Same reasoning as [`HELPER_BLOCK_ROOT`], one below it: the buffer is a
/// second frame allocation the collector must be able to find, and it is not
/// a PC-SSA value either.
pub const HELPER_TAIL_ROOT: MValueId = MValueId(u32::MAX - 1);

/// Cranelift trap code used where the LLVM backend emits `unreachable`: a
/// block with no terminator, and the tail of a throw/trap/deopt sequence.
/// User codes 1..=250 are free; 0 and 251..=255 are reserved by Cranelift.
const UNREACHABLE_TRAP_CODE: u8 = 1;

/// A user trap code, never panicking: `TrapCode::user` rejects 0 and the
/// reserved high range, and every call site passes a constant inside 1..=250.
fn user_trap(code: u8) -> TrapCode {
    TrapCode::user(code).unwrap_or(TrapCode::HEAP_OUT_OF_BOUNDS)
}

/// C4: final machine map at one safepoint — every live logical value paired
/// with the Cranelift (machine) value that holds it at that point.
///
/// The Cranelift analogue of the LLVM backend's `SafepointMachineMap`: same
/// logical content, machine values are `cranelift_codegen::ir::Value` instead
/// of `BasicValueEnum`.
#[derive(Debug, Clone)]
pub struct SafepointMachineMap {
    /// The `MOp::Safepoint` instruction the map was captured at.
    pub safepoint: MInstId,
    /// The MSSA block that instruction belongs to.
    pub block: MBlockId,
    /// Every logical value → machine value live at the safepoint.
    pub entries: Vec<(MValueId, Value)>,
}

/// MType → Cranelift type.
///
/// `Ptr` lowers to `I64`: Cranelift has no reference types, and its verifier's
/// `verify_is_address` only checks pointer *width*, so a plain integer value
/// is a legal address. Vector widths mirror the LLVM backend (`<4 x i32>`,
/// `<8 x i32>`, `<16 x i32>`).
pub fn mtype_to_type(ty: MType) -> types::Type {
    match ty {
        MType::I8 => types::I8,
        MType::I16 => types::I16,
        MType::I32 => types::I32,
        MType::I64 => types::I64,
        MType::F32 => types::F32,
        MType::F64 => types::F64,
        MType::Ptr => types::I64,
        MType::V128 => types::I32X4,
        MType::V256 => types::I32X8,
        MType::V512 => types::I32X16,
        // `Void` has no Cranelift representation; callers that need a real
        // type special-case it (see `lower_signature`). The i8 placeholder is
        // only reachable for Void-typed loads/stores, which the MSSA verifier
        // rejects.
        MType::Void => types::I8,
    }
}

/// Element size in bytes, for `Gep` scaling and stack-slot sizing.
fn mtype_size_bytes(ty: MType) -> u32 {
    ty.size_bits() / 8
}

/// Natural alignment of `ty` as a shift, for stack-slot sizing.
fn mtype_align_shift(ty: MType) -> u8 {
    let bytes = mtype_size_bytes(ty).max(1);
    bytes.trailing_zeros().min(6) as u8
}

/// Convert an MSSA `Load`/`Store` **element index** to a byte offset.
///
/// The MSSA producer emits element indices (the LLVM backend scales them by
/// `sizeof(ty)` inside its `build_gep`); Cranelift's `Offset32` operand and
/// `iadd_imm` are byte counts, so the same scaling happens here. An index
/// that does not fit a byte offset is a malformed image and is refused
/// rather than silently truncated.
fn scaled_offset(ty: MType, offset: i64) -> Result<i64, String> {
    offset
        .checked_mul(mtype_size_bytes(ty) as i64)
        .ok_or_else(|| format!("Load/store offset out of range: element {offset} of {ty:?}"))
}

/// Mask an integer constant to its type's width.
///
/// Cranelift's verifier (`iconst_bounds`) rejects an `iconst` whose immediate
/// does not fit the result type's unsigned range, so a constant that the MSSA
/// producer expressed out of range is truncated here — the same bits the LLVM
/// backend's `const_int(v as u64, /*sign_extend=*/true)` produces.
fn mask_int(v: i64, ty: MType) -> i64 {
    let bits = ty.size_bits();
    if bits >= 64 {
        v
    } else {
        (v as u64 & ((1u64 << bits) - 1)) as i64
    }
}

/// The in-image symbol a `MOp::DirectCall` names.
///
/// Key `0` is the ENTRY function — the driver derives its dispatch symbol from
/// the entry block id — and `k` is companion `k`.
fn function_symbol(entry_key: u32, func: u32) -> String {
    let key = if func == 0 { entry_key } else { func };
    format!("jx_func_{key}")
}

/// The JX-MSSA → Cranelift builder.
///
/// Owns the IR functions it produces (in declaration order, entry first) plus
/// the C4 safepoint machine maps captured while lowering them. Per-function
/// lowering state lives in [`FnLower`], which owns the `FunctionBuilder` for
/// one body: a `FunctionBuilder` mutably borrows its `Function`, so keeping it
/// in this struct would make the struct self-referential.
pub struct CraneliftBuilder {
    /// Built functions in declaration order: `(symbol, clif)`. Index `i` is
    /// declared as `FuncId(i)`, which is why each function is named
    /// `UserFuncName::user(0, i)`.
    functions: Vec<(String, Function)>,
    /// The entry function's symbol (`jx_func_<entry block id>`).
    entry_symbol: String,
    /// Entry-block id of the image being built; `DirectCall { func: 0 }` names
    /// the entry function, so key `0` resolves against this.
    entry_key: u32,
    /// C4: machine maps captured at each safepoint, in order.
    safepoint_maps: Vec<SafepointMachineMap>,
    /// Number of leading entries of [`Self::safepoint_maps`] that belong to the
    /// ENTRY function. Companions append their own maps after these; the
    /// entry-facing consumers ([`Self::verify_machine_map_coverage`],
    /// [`Self::native_stack_maps`]) only ever see the first
    /// `entry_safepoint_count`, so a companion's safepoint can never fail the
    /// entry's coverage check with "safepoint not in function".
    entry_safepoint_count: usize,
    /// Extern symbols referenced by the image, in first-use order. Declared
    /// after the entry and every companion, so their `FuncId`s follow.
    externs: Vec<String>,
    /// Function key (`DirectCall::func`, 0 = entry) → declaration index.
    decl_of: HashMap<u32, usize>,
    /// Reused across functions; `FunctionBuilder::new` requires an empty one.
    ctx: FunctionBuilderContext,
    /// Native→VM transfer records, keyed by the MSSA instruction that leaves
    /// native code. The Cranelift twin of the LLVM backend's field of the
    /// same name: an exit with a record hands its continuation to the JX-VM,
    /// and an exit without one keeps the generic runtime trap.
    #[cfg(feature = "llvm-backend")]
    transfer_records: HashMap<MInstId, TransferRecord>,
    /// Block → source-line map per built function, parallel to `functions`
    /// (index 0 is the entry). Empty when the caller supplied none, which is
    /// what leaves the emitted object byte-identical to one built without
    /// debug info at all.
    source_lines: Vec<SourceLineMap>,
    /// Per built function (parallel to `functions`): the source-location table
    /// that function's `SourceLoc` bits index into. The emitter decodes the
    /// compiled code's source-location ranges through this table, so the
    /// encoding is shared between the two halves rather than assumed.
    source_loc_tables: Vec<Vec<SourceLocation>>,
    /// How many Cranelift instructions were tagged with a source location
    /// across the last [`Self::build_function`]. Zero means the built image
    /// carries no provenance at all, which is what a caller with nothing to
    /// say must get — never a guess.
    annotated_instructions: usize,
}

impl CraneliftBuilder {
    /// A fresh builder. `name` is the module name recorded for diagnostics.
    pub fn new(_name: &str) -> Self {
        CraneliftBuilder {
            functions: Vec::new(),
            entry_symbol: String::new(),
            entry_key: 0,
            safepoint_maps: Vec::new(),
            entry_safepoint_count: 0,
            externs: Vec::new(),
            decl_of: HashMap::new(),
            ctx: FunctionBuilderContext::new(),
            #[cfg(feature = "llvm-backend")]
            transfer_records: HashMap::new(),
            source_lines: Vec::new(),
            source_loc_tables: Vec::new(),
            annotated_instructions: 0,
        }
    }

    /// Attach block → source-line maps to the image about to be built.
    ///
    /// `lines[i]` is the map for function `i` in declaration order — index 0
    /// is the entry function, and the companions follow in the order
    /// [`Self::functions`] reports them. A function with no map of its own
    /// (a short list, or a companion the caller has no provenance for) simply
    /// gets no source locations, which is the honest outcome: the emitted
    /// object then names no line for it rather than a line belonging to
    /// another function.
    ///
    /// The maps are consumed by [`Self::build_function`], which tags every
    /// Cranelift instruction of a block with that block's location. The
    /// compiled code later reports the machine range each tag covers, and the
    /// emitter turns those ranges into `.debug_line` rows — see
    /// [`crate::backend::cranelift::debug`].
    ///
    /// Calling this changes only the debug metadata: the code bytes are the
    /// same either way, because a `SourceLoc` is bookkeeping the compiler
    /// carries, not an input to code generation.
    pub fn with_source_lines(mut self, lines: Vec<SourceLineMap>) -> Self {
        self.source_lines = lines;
        self
    }

    /// The source-location table of built function `index`, if it has one.
    ///
    /// The emitter decodes the compiled code's source-location ranges through
    /// this table. `None` means the function carries no debug locations, so
    /// there is nothing to decode and no rows to emit.
    pub fn source_locations(&self, index: usize) -> Option<&[SourceLocation]> {
        self.source_loc_tables.get(index).map(|t| t.as_slice())
    }

    /// How many instructions of the last built image carry a source location.
    ///
    /// Zero is a meaningful answer, not a failure: it means the caller
    /// supplied no provenance, so the emitted object will name no line. A
    /// caller that *did* supply provenance can use this to tell "the map was
    /// attached but nothing was tagged" (a bug) from "there was nothing to
    /// attach" (the honest case).
    pub fn annotated_instruction_count(&self) -> usize {
        self.annotated_instructions
    }

    /// Install the native→VM transfer records for the function about to be
    /// built.
    ///
    /// Exactly the LLVM backend's contract: the producer builds one record per
    /// exit that hands its continuation to the JX-VM, and the lowering emits a
    /// transfer only for an exit that has one. An exit with no record keeps
    /// its generic runtime trap, which is always correct — so a producer that
    /// cannot establish the identity, the state map or the resume PC simply
    /// supplies an empty map and nothing changes.
    #[cfg(feature = "llvm-backend")]
    pub fn set_transfer_records(&mut self, records: HashMap<MInstId, TransferRecord>) {
        self.transfer_records = records;
    }

    /// Build an entire MSSA function into Cranelift IR.
    ///
    /// Single-function fast path: the image holds exactly one function named
    /// `jx_func_<entry block id>`. If the MSSA function carries companions
    /// (multi-function AOT image) they are laid out in the same image, so a
    /// cross-function direct call resolves internally instead of becoming an
    /// unresolved external.
    pub fn build_function(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        self.functions.clear();
        self.safepoint_maps.clear();
        self.source_loc_tables.clear();
        self.annotated_instructions = 0;
        self.entry_safepoint_count = 0;
        self.externs.clear();
        self.decl_of.clear();
        // Start from an empty builder context. `FunctionBuilder::new` asserts
        // it is empty, so a context left dirty by a *declined* unit (a boxed
        // branch condition, say — the error propagates out of `lower` mid
        // block) would abort the next build instead of compiling it. A decline
        // must leave no half-built state behind, exactly as the LLVM twin
        // leaves its module verifiable for the next unit. The context is a
        // reusable scratch pool, so replacing it costs one allocation per
        // unit and nothing else.
        self.ctx = FunctionBuilderContext::new();

        // Symbol plan. The entry keeps `jx_func_<entry block id>` (the driver
        // derives the dispatch symbol from `mfunc.entry.0`); companions are
        // named `jx_func_<func_id>`. A collision would silently merge two
        // bodies into one symbol, so it is a clean decline, not a warning.
        let entry_name = function_symbol(mssa.entry.0, 0);
        for (fid, _) in &mssa.companions {
            if *fid == mssa.entry.0 {
                return Err(format!(
                    "native image: companion func_id {fid} collides with the entry symbol {entry_name}"
                ));
            }
        }
        self.entry_key = mssa.entry.0;
        self.entry_symbol = entry_name.clone();
        // Declaration order: entry = 0, companions = 1.., externs follow.
        self.decl_of.insert(0, 0);
        for (i, (fid, _)) in mssa.companions.iter().enumerate() {
            self.decl_of.insert(*fid, i + 1);
        }

        // Bodies: entry first, then companions. `entry_key` must be published
        // before the entry body is lowered (a `DirectCall { func: 0 }` inside
        // it names the entry function). Safepoint maps accumulated so far
        // belong to the entry; the count is frozen before any companion body
        // appends its own.
        let entry_sig = lower_signature(mssa);
        // Declared signatures keyed by function key, for direct-call argument
        // coercion, plus the declaration index the first extern symbol takes.
        let mut sigs: HashMap<u32, Signature> = HashMap::new();
        sigs.insert(0, entry_sig.clone());
        for (fid, cmf) in &mssa.companions {
            sigs.insert(*fid, lower_signature(cmf));
        }
        let extern_base = self.decl_of.len();
        let mut entry_func = Function::with_name_signature(UserFuncName::user(0, 0), entry_sig);
        self.source_loc_tables.push(Vec::new());
        let entry_table = self
            .source_loc_tables
            .last_mut()
            .expect("a table was just pushed for the entry function");
        FnLower::new(
            &mut entry_func,
            &mut self.ctx,
            &mut self.safepoint_maps,
            self.entry_key,
            &mut self.externs,
            &self.decl_of,
            &sigs,
            extern_base,
            #[cfg(feature = "llvm-backend")]
            mssa.ret_ty,
            self.source_lines.first(),
            entry_table,
            #[cfg(feature = "llvm-backend")]
            &self.transfer_records,
        )
        .lower(mssa)
        .map(|annotated| {
            self.annotated_instructions += annotated;
            annotated
        })?;
        self.functions.push((entry_name, entry_func));
        self.entry_safepoint_count = self.safepoint_maps.len();

        for (i, (fid, cmf)) in mssa.companions.iter().enumerate() {
            let name = function_symbol(self.entry_key, *fid);
            let idx = self
                .decl_of
                .get(fid)
                .copied()
                .ok_or_else(|| format!("native image companion {name}: no declaration slot"))?;
            let sig = lower_signature(cmf);
            let mut func = Function::with_name_signature(
                UserFuncName::user(0, idx as u32),
                sig,
            );
            self.source_loc_tables.push(Vec::new());
            let companion_table = self
                .source_loc_tables
                .last_mut()
                .expect("a table was just pushed for this companion");
            FnLower::new(
                &mut func,
                &mut self.ctx,
                &mut self.safepoint_maps,
                self.entry_key,
                &mut self.externs,
                &self.decl_of,
                &sigs,
                extern_base,
                #[cfg(feature = "llvm-backend")]
                cmf.ret_ty,
                self.source_lines.get(1 + i),
                companion_table,
                #[cfg(feature = "llvm-backend")]
                &self.transfer_records,
            )
            .lower(cmf)
            .map(|annotated| {
                self.annotated_instructions += annotated;
            })
            .map_err(|e| format!("native image companion {name}: {e}"))?;
            self.functions.push((name, func));
        }
        Ok(())
    }

    /// The built functions, in declaration order (entry first).
    pub fn functions(&self) -> &[(String, Function)] {
        &self.functions
    }

    /// The built functions rendered as Cranelift IR text, in declaration
    /// order.
    ///
    /// The acceptance suites assert on this the way the LLVM suite asserts on
    /// `.ll` text: which extern a path calls, and whether a path ends in a
    /// trap or a return. The text is the backend's own rendering of the IR the
    /// verifier already ran on, so an assertion here is an assertion about
    /// verified IR rather than about a private field.
    pub fn clif_text(&self) -> String {
        let mut out = String::new();
        for (_, func) in &self.functions {
            // Writing into a `String` cannot fail, but a rendering error must
            // not silently produce a shorter text an assertion would then read
            // as "the call is absent".
            if cranelift_codegen::write_function(&mut out, func).is_err() {
                out.push_str("; <clif rendering failed>\n");
            }
            out.push('\n');
        }
        out
    }

    /// The entry function's symbol.
    pub fn entry_symbol(&self) -> &str {
        &self.entry_symbol
    }

    /// Extern symbols the image imports, in first-use order. The emitter
    /// declares them after the entry and every companion so their `FuncId`s
    /// match the `UserExternalName` indices the lowering baked in.
    pub fn extern_symbols(&self) -> &[String] {
        &self.externs
    }

    /// The C4 machine maps captured while lowering.
    pub fn safepoint_maps(&self) -> &[SafepointMachineMap] {
        &self.safepoint_maps
    }

    /// Run Cranelift's own verifier over every built function.
    ///
    /// The emitter runs this too (and `ctx.compile` runs it again when
    /// `enable_verifier` is set, which [`crate::backend::cranelift::pipeline`]
    /// always does); exposing it here lets a caller check the IR without an
    /// ISA-backed emitter.
    pub fn verify_with(&self, isa: &dyn TargetIsa) -> Result<(), String> {
        for (name, func) in &self.functions {
            let errors = verify_function(func, isa);
            if let Err(errors) = errors {
                if !errors.is_empty() {
                    return Err(format!("cranelift: {name} failed verification: {errors}"));
                }
            }
        }
        Ok(())
    }

    /// C4 coverage verification: every value live at any safepoint must have
    /// an entry in that safepoint's machine map. Liveness here is computed
    /// over the MSSA function: a value is live at safepoint `s` if it is
    /// defined at or before `s` (in block/instruction order, params included)
    /// and used by some instruction after `s`.
    ///
    /// Identical to the LLVM backend's check: it is a property of the MSSA
    /// input and the machine maps, not of the code generator.
    pub fn verify_machine_map_coverage(&self, mssa: &MssaFunction) -> Result<(), String> {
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
    ///
    /// Identical to the LLVM backend's projection.
    pub fn native_stack_maps(&self, mssa: &MssaFunction) -> Vec<crate::artifact::format::StackMap> {
        use crate::artifact::format::{GcRefLocation, StackMap};
        use crate::vm::bytecode::Pc;
        let mut out = Vec::new();
        for map in self.safepoint_maps.iter().take(self.entry_safepoint_count) {
            let offset = mssa
                .blocks
                .get(&map.block)
                .and_then(|ids| ids.iter().position(|&i| i == map.safepoint))
                .unwrap_or(0) as u32;
            let pc = Pc::new(map.block.0, offset);
            let sp_rec = mssa
                .safepoints
                .iter()
                .find(|s| s.inst_id.0 as u64 == map.safepoint.0 as u64);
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

    /// Emit a safepoint's machine map for an `MFunction::Safepoint` record.
    ///
    /// The MSSA `Safepoint` record carries a PC-SSA `InstId`; the machine map
    /// is keyed by the `MInstId` of the `MOp::Safepoint`, so look it up by id.
    pub fn emit_safepoint(&mut self, safepoint: &Safepoint) -> Result<(), String> {
        let id = safepoint.inst_id.0 as u64;
        self.lower_safepoint_record(id, MInstId(safepoint.inst_id.0), MBlockId(0))
    }

    /// Placeholder kept for API parity with the LLVM backend: stack maps are
    /// produced by [`Self::native_stack_maps`], not per safepoint.
    pub fn emit_stack_map(&mut self, _safepoint: &Safepoint) -> Result<(), String> {
        Ok(())
    }

    /// Record a safepoint machine map without emitting IR. Used by
    /// [`Self::emit_safepoint`], which is driven by an MSSA record rather than
    /// by a lowering pass.
    fn lower_safepoint_record(
        &mut self,
        _id: u64,
        safepoint: MInstId,
        block: MBlockId,
    ) -> Result<(), String> {
        // No IR is emitted here: the record carries no machine values, and a
        // map with no entries would fail C4 coverage for any live value. The
        // lowering path (`MOp::Safepoint`) is the one that produces real maps.
        self.safepoint_maps.push(SafepointMachineMap {
            safepoint,
            block,
            entries: Vec::new(),
        });
        Ok(())
    }
}

/// Lower an MSSA function signature to a Cranelift signature.
///
/// The JX ABI is `extern "C"`, i.e. `CallConv::SystemV` on x86-64 — the same
/// convention the LLVM backend's default C ABI lowers to.
fn lower_signature(mssa: &MssaFunction) -> Signature {
    let mut sig = Signature::new(cranelift_codegen::isa::CallConv::SystemV);
    for (_, ty) in &mssa.params {
        sig.params.push(AbiParam::new(mtype_to_type(*ty)));
    }
    if mssa.ret_ty != MType::Void {
        sig.returns.push(AbiParam::new(mtype_to_type(mssa.ret_ty)));
    }
    sig
}
// ---------------------------------------------------------------------------
// Per-function lowering
// ---------------------------------------------------------------------------

/// Per-function lowering state.
///
/// Owns the `FunctionBuilder` for one body. A `FunctionBuilder` mutably
/// borrows its `Function`, so it cannot live in [`CraneliftBuilder`] (which
/// owns the functions it produces); everything else here is the per-body SSA
/// mapping, which is discarded when the body is finished.
struct FnLower<'a> {
    fb: FunctionBuilder<'a>,
    /// MSSA value → Cranelift value.
    value_map: HashMap<MValueId, Value>,
    /// MSSA value → Cranelift type. Cranelift values are untyped, so every
    /// coercion needs the type recorded next to the value.
    ty_map: HashMap<MValueId, types::Type>,
    /// MSSA value → the *machine* type it was produced with.
    ///
    /// `ty_map` cannot answer every question, because `mtype_to_type` is not
    /// injective: `MType::Ptr` and `MType::I64` both lower to `types::I64`
    /// (Cranelift has no reference types). The LLVM backend keeps the two apart
    /// for free — an `IntValue` and a `PointerValue` are different LLVM types —
    /// and `lower_cond_to_bool` depends on that distinction: a boxed JS value
    /// must decline, an integer word must not. Recording the machine type next
    /// to the Cranelift one is what lets this backend make the same call the
    /// LLVM backend makes, instead of guessing from the width.
    mty_map: HashMap<MValueId, MType>,
    /// The body's MSSA return type.
    ///
    /// The Cranelift signature cannot tell a boxed return from an integer one
    /// (`MType::Ptr` lowers to `types::I64`), and `build_transfer_return` must:
    /// the verdict rides back only for an integer return type, exactly as the
    /// LLVM emitter's does. This is the machine type that decides.
    #[cfg(feature = "llvm-backend")]
    ret_mty: MType,
    /// MSSA block → the Cranelift block its body STARTS in.
    block_map: HashMap<MBlockId, Block>,
    /// MSSA block → the Cranelift block its remaining instructions go into.
    /// A `Guard` or a `HelperCall` splits the block, so from the split point
    /// on this differs from `block_map`.
    emit_block: HashMap<MBlockId, Block>,
    /// Every branch edge emitted so far, as `(src, dst, inst, dest_index)`.
    /// Φ operands are attached to these edges in a final pass, once every
    /// value of the function is mapped.
    edges: Vec<(MBlockId, MBlockId, Inst, usize)>,
    safepoint_maps: &'a mut Vec<SafepointMachineMap>,
    /// Entry-block id of the image; `DirectCall { func: 0 }` names the entry.
    entry_key: u32,
    /// Extern symbols referenced so far, in first-use order.
    externs: &'a mut Vec<String>,
    /// Function key (`DirectCall::func`, 0 = entry) → declaration index.
    decl_of: &'a HashMap<u32, usize>,
    /// Function key → declared signature, for direct-call argument coercion.
    sigs: &'a HashMap<u32, Signature>,
    /// Declaration index of the first extern symbol (entry + companions
    /// come first, in that order).
    extern_base: usize,
    /// extern symbol → `FuncRef` cache.
    extern_refs: HashMap<String, FuncRef>,
    /// extern symbol → the signature it was first declared with.
    ///
    /// `extern_ref` caches by symbol name alone, so a second declaration with
    /// a different signature would silently reuse the first `FuncRef` and emit
    /// a call whose arguments no callee reads. Recording the signature each
    /// symbol was declared with is what lets [`Self::extern_ref_checked`]
    /// refuse that instead of shipping it.
    extern_sigs: HashMap<String, Signature>,
    /// Native→VM transfer records, borrowed from the owning builder.
    #[cfg(feature = "llvm-backend")]
    transfer_records: &'a HashMap<MInstId, TransferRecord>,
    /// Block → source-line map for this body, or `None` when the caller
    /// supplied no provenance for it.
    source_lines: Option<&'a SourceLineMap>,
    /// The source-location table this body's `SourceLoc` bits index into.
    /// Filled by [`Self::attach_source_locations`] and read back by the
    /// emitter, so the encoding lives in exactly one place.
    source_loc_table: &'a mut Vec<SourceLocation>,
    /// Guarded-overflow folds planned for this body.
    ///
    /// The Metal scalar bridge admits an `i32` add/sub/mul it cannot prove
    /// overflow-free by emitting the exact `i64` result, a branchless in-range
    /// test over it, and a `Guard` whose failure is a native exit. That recipe
    /// is Cranelift's `sadd_overflow` (and its `ssub`/`smul` twins) spelled out
    /// longhand, so this backend recognises the shape and emits the checked
    /// instruction instead — the same fold the LLVM backend applies, with the
    /// same rule: an exit that **transfers** is never folded, because its C4
    /// state map carries the recipe's intermediates.
    overflow_folds: Vec<OverflowFold>,
    /// Instructions consumed by an overflow fold; skipped when lowering.
    folded_overflow: HashSet<MInstId>,
    /// The `ok` word each overflow fold's checked instruction produced, keyed
    /// by the `sum` instruction it belongs to.
    overflow_ok: HashMap<MInstId, Value>,
}

/// One recognised guarded-overflow recipe, shared by both backends' planners.
#[derive(Clone, Copy)]
struct OverflowFold {
    /// The `i64` add/sub/mul whose result the guard protects.
    sum: MInstId,
    /// Its two operands, as the checked instruction takes them.
    a: MValueId,
    b: MValueId,
    /// `0` = add, `1` = sub, `2` = mul — which checked instruction to name.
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
#[cfg(feature = "llvm-backend")]
fn plan_overflow_folds(
    mssa: &MssaFunction,
    transfer_records: &HashMap<MInstId, TransferRecord>,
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

impl<'a> FnLower<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        func: &'a mut Function,
        ctx: &'a mut FunctionBuilderContext,
        safepoint_maps: &'a mut Vec<SafepointMachineMap>,
        entry_key: u32,
        externs: &'a mut Vec<String>,
        decl_of: &'a HashMap<u32, usize>,
        sigs: &'a HashMap<u32, Signature>,
        extern_base: usize,
        #[cfg(feature = "llvm-backend")] ret_mty: MType,
        source_lines: Option<&'a SourceLineMap>,
        source_loc_table: &'a mut Vec<SourceLocation>,
        #[cfg(feature = "llvm-backend")] transfer_records: &'a HashMap<MInstId, TransferRecord>,
    ) -> Self {
        FnLower {
            fb: FunctionBuilder::new(func, ctx),
            value_map: HashMap::new(),
            ty_map: HashMap::new(),
            mty_map: HashMap::new(),
            #[cfg(feature = "llvm-backend")]
            ret_mty,
            block_map: HashMap::new(),
            emit_block: HashMap::new(),
            edges: Vec::new(),
            safepoint_maps,
            entry_key,
            externs,
            decl_of,
            sigs,
            extern_base,
            extern_refs: HashMap::new(),
            extern_sigs: HashMap::new(),
            source_lines,
            source_loc_table,
            #[cfg(feature = "llvm-backend")]
            transfer_records,
            overflow_folds: Vec::new(),
            folded_overflow: HashSet::new(),
            overflow_ok: HashMap::new(),
        }
    }

    /// Pass 1.5: lower every `MOp::Const` at the top of the entry block.
    ///
    /// Cranelift has no value that is not produced by an instruction:
    /// `ins().iconst` emits `vN = iconst.i64 k` into whichever block the
    /// builder is positioned in, and the verifier then requires that block to
    /// dominate every use. LLVM's `iconst` produces a *constant*, which
    /// dominates every block by construction — so the LLVM backend accepts a
    /// use of a constant from a block its definition does not dominate, while
    /// lowering it in place here would emit IR the verifier rejects.
    ///
    /// Constants are pure, so moving all of them to the top of the entry
    /// block is semantics-preserving and gives them exactly the function-wide
    /// dominance LLVM's constants have. A constant already defined in the
    /// entry block is simply lowered earlier in the same block.
    ///
    /// The caller has already switched to the entry block, and the entry
    /// block is pristine at that point: `FunctionBuilder` refuses to leave a
    /// partially-filled block behind, so this cannot be a pass of its own.
    fn hoist_constants(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        for inst_ids in mssa.blocks.values() {
            for &id in inst_ids {
                let Some(inst) = mssa.insts.get(&id) else {
                    continue;
                };
                let MOp::Const { ty, imm } = inst.op else {
                    continue;
                };
                let v = self.lower_const(ty, imm)?;
                self.value_map.insert(MValueId(id.0), v);
                self.record(MValueId(id.0), ty);
            }
        }
        Ok(())
    }

    /// Lower one MSSA function body.
    ///
    /// Three passes, mirroring the LLVM backend's φ handling:
    ///
    /// 1. create every block (entry first, so it is the layout's first block)
    ///    and append a block parameter per φ;
    /// 2. lower every instruction, including terminators — a terminator's
    ///    block arguments are correctly-typed placeholders here;
    /// 3. replace those placeholders with the real φ operands, which may be
    ///    defined in a block lowered after the edge's source (every loop back
    ///    edge is).
    /// `finalize` consumes the `FunctionBuilder`, so this takes `self` by
    /// value; every caller already lowers into a temporary.
    ///
    /// Returns how many instructions were tagged with a source location, so
    /// the builder can report it without re-walking the built IR.
    fn lower(mut self, mssa: &MssaFunction) -> Result<usize, String> {
        // Guarded-overflow folds are planned from the same machine form the
        // body is about to be lowered from, so the plan and the lowering read
        // one function. An exit that transfers is excluded: its state map
        // carries the recipe's intermediates.
        #[cfg(feature = "llvm-backend")]
        {
            self.overflow_folds = plan_overflow_folds(mssa, self.transfer_records);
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
        }
        self.create_blocks(mssa)?;
        self.lower_parameters(mssa);
        self.lower_phi_params(mssa)?;
        self.lower_body(mssa)?;
        self.fill_phi_args(mssa)?;
        let annotated = self.attach_source_locations();
        self.fb.seal_all_blocks();
        self.fb.finalize();
        Ok(annotated)
    }

    /// Tag every Cranelift instruction of a block with that block's source
    /// location.
    ///
    /// This is the only hop in the debug-info chain that needs the generated
    /// IR, and it runs before `seal_all_blocks` so the terminator
    /// `finalize` would otherwise append is annotated too.
    ///
    /// A block with no recorded location is left alone rather than given a
    /// neighbouring block's: Cranelift then reports the default location for
    /// it, which decodes to no slot at all (see
    /// [`crate::backend::cranelift::debug::decode_source_loc`]), and the
    /// emitter produces no row for that range. A debugger asked about such an
    /// address gets "no line", which is the truth.
    ///
    /// Returns how many instructions were annotated.
    fn attach_source_locations(&mut self) -> usize {
        let Some(lines) = self.source_lines else {
            return 0;
        };
        let mut annotated = 0usize;
        // The block map is iterated rather than the layout so the annotation
        // follows the MSSA block the instructions came from, not the order the
        // optimizer's layout happens to be in.
        let blocks: Vec<(MBlockId, Block)> = self
            .emit_block
            .iter()
            .map(|(&m, &b)| (m, b))
            .collect();
        for (mblock, clblock) in blocks {
            let Some(location) = lines.get(mblock) else {
                continue;
            };
            // First use of this location in this body takes the next table
            // slot, so the table stays dense and the encoding stays small.
            let slot = match self.source_loc_table.iter().position(|l| *l == location) {
                Some(at) => at,
                None => {
                    self.source_loc_table.push(location);
                    self.source_loc_table.len() - 1
                }
            };
            let bits = encode_source_loc(slot as u32);
            let insts: Vec<Inst> = self.fb.func.layout.block_insts(clblock).collect();
            for inst in insts {
                self.fb.func.set_srcloc(inst, cranelift_codegen::ir::SourceLoc::new(bits));
                annotated += 1;
            }
        }
        annotated
    }

    /// Create a Cranelift block per MSSA block.
    ///
    /// The entry block is created FIRST: `Layout::entry_block()` is the
    /// layout's first block, Cranelift's verifier requires the entry block to
    /// be there, and blocks join the layout the first time an instruction is
    /// inserted into them — so creation order (and the body order that
    /// follows) is what keeps the entry first.
    fn create_blocks(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        let entry = self.fb.create_block();
        self.block_map.insert(mssa.entry, entry);
        self.emit_block.insert(mssa.entry, entry);
        for &b in mssa.blocks.keys() {
            if b == mssa.entry {
                continue;
            }
            let blk = self.fb.create_block();
            self.block_map.insert(b, blk);
            self.emit_block.insert(b, blk);
        }
        // The entry block's parameters are the function's parameters, in
        // signature order.
        self.fb.append_block_params_for_function_params(entry);
        Ok(())
    }

    /// Map the entry block's parameters onto the MSSA parameter values.
    fn lower_parameters(&mut self, mssa: &MssaFunction) {
        let entry = match self.block_map.get(&mssa.entry) {
            Some(&b) => b,
            None => return,
        };
        let params: Vec<Value> = self.fb.block_params(entry).to_vec();
        for (i, (mval, ty)) in mssa.params.iter().enumerate() {
            if let Some(&v) = params.get(i) {
                self.value_map.insert(*mval, v);
                self.record(*mval, *ty);
            }
        }
    }

    /// Pass 1: append a block parameter per φ, before any instruction exists
    /// (`append_block_param` requires a pristine block).
    fn lower_phi_params(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        for (&b, phi_ids) in &mssa.phis {
            let blk = *self
                .block_map
                .get(&b)
                .ok_or_else(|| format!("Missing block {b:?}"))?;
            for &id in phi_ids {
                if b == mssa.entry {
                    // The entry block's parameters must match the function
                    // signature exactly; a φ there has no incoming edge to
                    // read, so the MSSA is malformed. Decline rather than
                    // emit IR the verifier will reject.
                    return Err(format!(
                        "phi {id:?} in the entry block has no incoming edge"
                    ));
                }
                let inst = mssa
                    .insts
                    .get(&id)
                    .ok_or_else(|| format!("Missing phi instruction {id:?}"))?;
                let ty = mtype_to_type(inst.ty);
                let v = self.fb.append_block_param(blk, ty);
                self.value_map.insert(MValueId(id.0), v);
                self.record(MValueId(id.0), inst.ty);
            }
        }
        Ok(())
    }

    /// Pass 2: lower every instruction of every block, terminators included.
    fn lower_body(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        for (&b, inst_ids) in &mssa.blocks {
            let blk = *self
                .emit_block
                .get(&b)
                .ok_or_else(|| format!("Missing block {b:?}"))?;
            self.fb.switch_to_block(blk);
            if b == mssa.entry {
                self.hoist_constants(mssa)?;
            }
            for &id in inst_ids {
                let inst = mssa
                    .insts
                    .get(&id)
                    .ok_or_else(|| format!("Missing instruction {id:?}"))?;
                if matches!(inst.op, MOp::Const { .. }) {
                    // Already lowered into the entry block by
                    // `hoist_constants`; lowering it again here would emit a
                    // second definition of the same MSSA value.
                    continue;
                }
                self.lower_mop(mssa, &inst.op, id, b)?;
            }
        }
        // A block whose last instruction is not a terminator — and a block
        // with no instructions at all — still needs one: `finalize` requires
        // every non-pristine block to be filled. The LLVM backend appends
        // `unreachable` in exactly this case; Cranelift has no `unreachable`,
        // so this is a trap.
        for (&b, inst_ids) in &mssa.blocks {
            let terminated = inst_ids
                .last()
                .and_then(|&id| mssa.insts.get(&id))
                .map(|i| is_terminator(&i.op))
                .unwrap_or(false);
            if terminated {
                continue;
            }
            let blk = *self
                .emit_block
                .get(&b)
                .ok_or_else(|| format!("Missing block {b:?}"))?;
            self.fb.switch_to_block(blk);
            self.fb.ins().trap(user_trap(UNREACHABLE_TRAP_CODE));
        }
        Ok(())
    }

    /// Pass 3: replace each branch destination's placeholder block arguments
    /// with the real φ operands of the incoming edge.
    fn fill_phi_args(&mut self, mssa: &MssaFunction) -> Result<(), String> {
        let edges = std::mem::take(&mut self.edges);
        // Edges are recorded in emission order, so counting the occurrences
        // of a (src, dst) pair pairs the k-th edge with the k-th operand each
        // φ carries for that source block.
        let mut seen: HashMap<(MBlockId, MBlockId), usize> = HashMap::new();
        for (src, dst, inst, dest) in &edges {
            let occ = seen.entry((*src, *dst)).or_insert(0);
            let args = self.phi_edge_args(mssa, *src, *dst, *occ)?;
            self.set_block_args(*inst, *dest, &args)?;
            *occ += 1;
        }
        Ok(())
    }

    /// The values one edge passes to its destination's φ parameters.
    fn phi_edge_args(
        &self,
        mssa: &MssaFunction,
        src: MBlockId,
        dst: MBlockId,
        occ: usize,
    ) -> Result<Vec<Value>, String> {
        let Some(phi_ids) = mssa.phis.get(&dst) else {
            return Ok(Vec::new());
        };
        let mut args = Vec::with_capacity(phi_ids.len());
        for &phi_id in phi_ids {
            let inst = mssa
                .insts
                .get(&phi_id)
                .ok_or_else(|| format!("Missing phi instruction {phi_id:?}"))?;
            let MOp::Phi { operands, .. } = &inst.op else {
                return Err(format!(
                    "instruction {phi_id:?} is listed as a phi but is not one"
                ));
            };
            // Operands are keyed by `EdgeId` and iterated in that order, which
            // is the order the k-th edge from `src` consumes.
            let from_src: Vec<(EdgeId, MValueId)> = operands
                .iter()
                .filter(|(_, (s, _))| *s == src)
                .map(|(&e, (_, v))| (e, *v))
                .collect();
            let v = from_src
                .get(occ)
                .map(|(_, v)| *v)
                .ok_or_else(|| {
                    format!(
                        "phi {phi_id:?} has no operand for edge {} -> {} (occurrence {occ})",
                        src.0, dst.0
                    )
                })?;
            let val = self
                .value_map
                .get(&v)
                .copied()
                .ok_or_else(|| format!("phi {phi_id:?} operand {v:?} has no machine value"))?;
            args.push(val);
        }
        Ok(args)
    }

    /// Replace the block arguments of one branch destination of `inst`.
    fn set_block_args(&mut self, inst: Inst, dest: usize, args: &[Value]) -> Result<(), String> {
        let func: &mut Function = &mut *self.fb.func;
        let stencil = &mut func.stencil;
        let dfg = &mut stencil.dfg;
        let data = &mut dfg.insts[inst];
        let dests = data.branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables);
        let call = dests
            .get_mut(dest)
            .ok_or_else(|| format!("branch destination {dest} out of range"))?;
        let pool = &mut dfg.value_lists;
        let mut i = 0usize;
        call.update_args(pool, |old| {
            let idx = i;
            i += 1;
            match args.get(idx) {
                Some(&v) => BlockArg::from(v),
                None => old,
            }
        });
        Ok(())
    }

    /// Correctly-typed placeholder block arguments for one destination, so
    /// the IR typechecks before [`Self::fill_phi_args`] runs.
    fn placeholder_args(
        &mut self,
        mssa: &MssaFunction,
        target: MBlockId,
    ) -> Result<Vec<BlockArg>, String> {
        let Some(phi_ids) = mssa.phis.get(&target) else {
            return Ok(Vec::new());
        };
        let mut args = Vec::with_capacity(phi_ids.len());
        for &phi_id in phi_ids {
            let inst = mssa
                .insts
                .get(&phi_id)
                .ok_or_else(|| format!("Missing phi instruction {phi_id:?}"))?;
            let ty = mtype_to_type(inst.ty);
            let v = self.placeholder(ty).ok_or_else(|| {
                format!(
                    "phi {phi_id:?} of type {:?} has no block-parameter placeholder",
                    inst.ty
                )
            })?;
            args.push(BlockArg::from(v));
        }
        Ok(args)
    }

    /// A zero of `ty`, used as a placeholder block argument.
    fn placeholder(&mut self, ty: types::Type) -> Option<Value> {
        if ty.is_float() {
            if ty == types::F32 {
                Some(self.fb.ins().f32const(Ieee32::with_bits(0)))
            } else if ty == types::F64 {
                Some(self.fb.ins().f64const(Ieee64::with_bits(0)))
            } else {
                None
            }
        } else if ty.is_int() {
            Some(self.fb.ins().iconst(ty, 0))
        } else {
            None
        }
    }

    // -----------------------------------------------------------------------
    // Instruction lowering
    // -----------------------------------------------------------------------

    /// Lower a single MOp. The dispatch mirrors the LLVM backend's one for
    /// one; every deviation is Cranelift-shaped and noted at its use site.
    /// Lower a guarded-overflow fold to the checked add/sub/mul.
    ///
    /// Cranelift's `sadd_overflow` (and `ssub`/`smul`) returns
    /// `(i64 result, i8 overflow)` — the same pair `llvm.sadd.with.overflow`
    /// returns. The scalar ABI carries an `i32` as a sign-extended `i64`, so
    /// the operands are truncated to `i32`, the wrapped result sign-extended
    /// back, and the overflow flag is the exact negation of the longhand
    /// in-range test the fold replaced: the `i64` sum of two sign-extended
    /// `i32`s is inside `i32` precisely when the `i32` add does not overflow.
    ///
    /// The `ok` word this leaves behind is an `i64` that is `1` when the add
    /// is exact and `0` when it is not — the same contract the longhand
    /// recipe's `nlo * nhi` had — so `lower_guard` truncates it to `i8`
    /// exactly as it truncated the recipe's own condition.
    #[cfg(feature = "llvm-backend")]
    fn lower_overflow_checked(&mut self, fold: OverflowFold, inst_id: MInstId) -> Result<(), String> {
        let a = self.get_int_value(fold.a)?;
        let b = self.get_int_value(fold.b)?;
        let i32_ty = types::I32;
        let a32 = self.fb.ins().ireduce(i32_ty, a);
        let b32 = self.fb.ins().ireduce(i32_ty, b);
        let (wrapped, flag) = match fold.kind {
            0 => {
                let r = self.fb.ins().sadd_overflow(a32, b32);
                (r.0, r.1)
            }
            1 => {
                let r = self.fb.ins().ssub_overflow(a32, b32);
                (r.0, r.1)
            }
            _ => {
                let r = self.fb.ins().smul_overflow(a32, b32);
                (r.0, r.1)
            }
        };
        // `flag` is 1 on overflow and 0 when the add is exact, so `ok` is its
        // inverse widened into the scalar `i64` ABI. The flag's width is the
        // instruction's own, so the widening is conditional rather than
        // assumed.
        let exact = self.fb.ins().bxor_imm(flag, 1);
        let ok = self.widen_to_i64(exact);
        // The wrapped `i32` result is carried in the scalar `i64` ABI
        // SIGN-extended — the same representation every other `i32` value in
        // the image has, and the one the transfer's payload tag describes.
        let sum = self.sign_widen_to_i64(wrapped);
        self.value_map.insert(MValueId(inst_id.0), sum);
        self.record(MValueId(inst_id.0), MType::I64);
        self.overflow_ok.insert(inst_id, ok);
        Ok(())
    }

    /// Widen an integer machine value to the scalar `i64` ABI, leaving an
    /// `i64` alone.
    #[cfg(feature = "llvm-backend")]
    fn widen_to_i64(&mut self, value: Value) -> Value {
        let ty = self.fb.func.dfg.value_type(value);
        if ty == types::I64 {
            value
        } else if ty.is_int() && !ty.is_vector() && ty.bits() < 64 {
            self.fb.ins().uextend(types::I64, value)
        } else {
            self.fb.ins().sextend(types::I64, value)
        }
    }

    /// SIGN-widen an integer machine value to the scalar `i64` ABI, leaving an
    /// `i64` alone.
    ///
    /// The scalar ABI carries an `i32` as a sign-extended `i64`, so the
    /// wrapped result of a checked add — which is an `i32` — must be
    /// sign-extended, never zero-extended: a negative sum widened the other
    /// way would be a different number.
    #[cfg(feature = "llvm-backend")]
    fn sign_widen_to_i64(&mut self, value: Value) -> Value {
        let ty = self.fb.func.dfg.value_type(value);
        if ty == types::I64 {
            value
        } else if ty.is_int() && !ty.is_vector() && ty.bits() < 64 {
            self.fb.ins().sextend(types::I64, value)
        } else {
            self.fb.ins().sextend(types::I64, value)
        }
    }

    /// Lower a single MOp to Cranelift IR.
    fn lower_mop(
        &mut self,
        mssa: &MssaFunction,
        op: &MOp,
        inst_id: MInstId,
        mssa_block: MBlockId,
    ) -> Result<(), String> {
        // A guarded-overflow fold removes the longhand in-range test: its
        // intermediates are gone, and the sum itself becomes the checked
        // instruction.
        if self.folded_overflow.contains(&inst_id) {
            return Ok(());
        }
        #[cfg(feature = "llvm-backend")]
        if let Some(fold) = self.overflow_folds.iter().find(|f| f.sum == inst_id).copied() {
            return self.lower_overflow_checked(fold, inst_id);
        }
        match op {
            MOp::Const { ty, imm } => {
                let v = self.lower_const(*ty, *imm)?;
                self.value_map.insert(MValueId(inst_id.0), v);
                self.record(MValueId(inst_id.0), *ty);
            }
            MOp::Add { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |f, x, y| f.iadd(x, y))?,
            MOp::Sub { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |f, x, y| f.isub(x, y))?,
            MOp::Mul { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |f, x, y| f.imul(x, y))?,
            MOp::Div { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |f, x, y| f.sdiv(x, y))?,
            MOp::FAdd { ty, a, b } => self.lower_binop_float(*ty, *a, *b, inst_id, |f, x, y| f.fadd(x, y))?,
            MOp::FSub { ty, a, b } => self.lower_binop_float(*ty, *a, *b, inst_id, |f, x, y| f.fsub(x, y))?,
            MOp::FMul { ty, a, b } => self.lower_binop_float(*ty, *a, *b, inst_id, |f, x, y| f.fmul(x, y))?,
            MOp::FDiv { ty, a, b } => self.lower_binop_float(*ty, *a, *b, inst_id, |f, x, y| f.fdiv(x, y))?,
            MOp::And { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |f, x, y| f.band(x, y))?,
            MOp::Or { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |f, x, y| f.bor(x, y))?,
            MOp::Xor { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |f, x, y| f.bxor(x, y))?,
            MOp::Shl { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |f, x, y| f.ishl(x, y))?,
            MOp::Sar { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |f, x, y| f.sshr(x, y))?,
            MOp::ShrU { ty, a, b } => self.lower_binop_int(*ty, *a, *b, inst_id, |f, x, y| f.ushr(x, y))?,
            MOp::ICmp { op, ty, a, b } => self.lower_icmp(*op, *ty, *a, *b, inst_id)?,
            MOp::FCmp { op, a, b } => self.lower_fcmp(*op, *a, *b, inst_id)?,
            MOp::Load { ty, addr, offset } => self.lower_load(*ty, *addr, *offset, inst_id)?,
            MOp::Store { ty, addr, offset, val } => self.lower_store(*ty, *addr, *offset, *val)?,
            MOp::Call { target, args, ret } => self.lower_call(*target, args, *ret, inst_id)?,
            MOp::DirectCall { func, args, ret } => self.lower_direct_call(*func, args, *ret, inst_id)?,
            MOp::HelperCall { helper, args, ret } => {
                self.lower_helper_call(*helper, args, *ret, inst_id, mssa_block)?
            }
            MOp::Br { cond, then, els } => self.lower_br(mssa, *cond, *then, *els, mssa_block)?,
            MOp::Jump { target } => self.lower_jump(mssa, *target, mssa_block)?,
            MOp::Ret { val } => self.lower_ret(mssa, *val)?,
            MOp::Switch { disc, cases, default } => {
                self.lower_switch(mssa, *disc, cases, *default, mssa_block)?
            }
            MOp::Throw { val } => self.lower_throw(*val, inst_id)?,
            MOp::TryEnter { body, catch, finally } => {
                self.lower_try_enter(mssa, *body, *catch, *finally, mssa_block)?
            }
            MOp::Unreachable => {
                self.fb.ins().trap(user_trap(UNREACHABLE_TRAP_CODE));
            }
            // A trap and a deopt are exits too, and the producer builds
            // records for them (`exit_kind_of` classifies `Trap`, `Deopt` and
            // `Guard`), so they attempt the VM transfer first exactly as the
            // LLVM backend does. Without a record the generic trap stays,
            // which is always correct.
            MOp::Trap { trap_id } => {
                #[cfg(feature = "llvm-backend")]
                if self.lower_vm_transfer(inst_id)? {
                    // The continuation was handed to the VM.
                } else {
                    self.lower_trap(*trap_id)?
                }
                #[cfg(not(feature = "llvm-backend"))]
                self.lower_trap(*trap_id)?
            }
            MOp::Deopt { continuation, values: _ } => {
                #[cfg(feature = "llvm-backend")]
                if self.lower_vm_transfer(inst_id)? {
                    // The continuation was handed to the VM.
                } else {
                    self.lower_deopt(*continuation)?
                }
                #[cfg(not(feature = "llvm-backend"))]
                self.lower_deopt(*continuation)?
            }
            MOp::Guard { cond, trap } => self.lower_guard(*cond, *trap, inst_id, mssa_block)?,
            MOp::AddrOf { obj } => self.lower_addr_of(*obj, inst_id)?,
            MOp::GlobalBase { name } => self.lower_global_base(*name, inst_id)?,
            MOp::Phi { .. } => {
                // Created in pass 1; its operands are attached in pass 3.
            }
            MOp::Gep { ty, base, index } => self.lower_gep(*ty, *base, *index, inst_id)?,
            MOp::Alloc { ty, count } => self.lower_alloc(*ty, *count, inst_id)?,
            MOp::Safepoint { id } => self.lower_safepoint(*id, inst_id, mssa_block)?,
            MOp::Box { val, ty: _ } => self.lower_box(*val, inst_id)?,
            MOp::Unbox { val, src: _ } => self.lower_unbox(*val, inst_id)?,
            MOp::Convert { from, to, val, js_to_int32 } => {
                self.lower_convert(*from, *to, *val, *js_to_int32, inst_id)?
            }
            MOp::VecLoad { ty, addr, offset } => self.lower_load(*ty, *addr, *offset, inst_id)?,
            MOp::VecStore { ty, addr, offset, val } => self.lower_store(*ty, *addr, *offset, *val)?,
            MOp::VecBinOp { op, ty: _, a, b } => self.lower_vec_binop(*op, *a, *b, inst_id)?,
        }
        Ok(())
    }

    /// Lower a constant. `Ptr` lowers to `I64`, so a pointer constant is an
    /// integer constant; `Undef` has no Cranelift form for integers and
    /// becomes 0 (a null pointer is the conservative reading of "any value":
    /// using it traps in the runtime instead of reading arbitrary memory).
    fn lower_const(&mut self, ty: MType, imm: ConstImm) -> Result<Value, String> {
        let ct = mtype_to_type(ty);
        let v = match (ty, imm) {
            (MType::I8 | MType::I16 | MType::I32 | MType::I64 | MType::Ptr, ConstImm::Int(i)) => {
                self.fb.ins().iconst(ct, mask_int(i, ty))
            }
            (MType::F32, ConstImm::Float(bits)) => self.fb.ins().f32const(Ieee32::with_bits(bits as u32)),
            (MType::F64, ConstImm::Float(bits)) => self.fb.ins().f64const(Ieee64::with_bits(bits)),
            (MType::Ptr, ConstImm::Null) | (MType::Ptr, ConstImm::Undef) => {
                self.fb.ins().iconst(types::I64, 0)
            }
            (MType::I8 | MType::I32, ConstImm::Bool(b)) => self.fb.ins().iconst(ct, i64::from(b)),
            _ => return Err(format!("Unsupported constant: {ty:?} {imm:?}")),
        };
        Ok(v)
    }

    /// Lower an integer binary op.
    ///
    /// The op is passed as a builder closure over an **owned**
    /// `FuncInstBuilder`: every `InstBuilder` method consumes its receiver, so
    /// a `&mut` receiver cannot be moved out of.
    fn lower_binop_int<F>(&mut self, ty: MType, a: MValueId, b: MValueId, inst_id: MInstId, f: F) -> Result<(), String>
    where
        F: FnOnce(FuncInstBuilder<'_, '_>, Value, Value) -> Value,
    {
        let x = self.get_int_value(a)?;
        let y = self.get_int_value(b)?;
        let v = f(self.fb.ins(), x, y);
        self.value_map.insert(MValueId(inst_id.0), v);
        self.record(MValueId(inst_id.0), ty);
        Ok(())
    }

    /// Lower a floating-point binary op; see [`Self::lower_binop_int`].
    fn lower_binop_float<F>(&mut self, ty: MType, a: MValueId, b: MValueId, inst_id: MInstId, f: F) -> Result<(), String>
    where
        F: FnOnce(FuncInstBuilder<'_, '_>, Value, Value) -> Value,
    {
        let x = self.get_float_value(a)?;
        let y = self.get_float_value(b)?;
        let v = f(self.fb.ins(), x, y);
        self.value_map.insert(MValueId(inst_id.0), v);
        self.record(MValueId(inst_id.0), ty);
        Ok(())
    }

    /// Integer comparison. Cranelift's `icmp` produces `i8` natively, so the
    /// LLVM backend's `zext i1 → i8` is implicit.
    fn lower_icmp(&mut self, op: CmpOp, _ty: MType, a: MValueId, b: MValueId, inst_id: MInstId) -> Result<(), String> {
        let x = self.get_int_value(a)?;
        let y = self.get_int_value(b)?;
        let cc = match op {
            CmpOp::Eq => IntCC::Equal,
            CmpOp::Ne => IntCC::NotEqual,
            CmpOp::Lt => IntCC::SignedLessThan,
            CmpOp::Le => IntCC::SignedLessThanOrEqual,
            CmpOp::Gt => IntCC::SignedGreaterThan,
            CmpOp::Ge => IntCC::SignedGreaterThanOrEqual,
            CmpOp::LtU => IntCC::UnsignedLessThan,
            CmpOp::LeU => IntCC::UnsignedLessThanOrEqual,
            CmpOp::GtU => IntCC::UnsignedGreaterThan,
            CmpOp::GeU => IntCC::UnsignedGreaterThanOrEqual,
        };
        let v = self.fb.ins().icmp(cc, x, y);
        self.value_map.insert(MValueId(inst_id.0), v);
        self.record(MValueId(inst_id.0), MType::I8);
        Ok(())
    }

    /// Float comparison, with the LLVM predicate mapping.
    ///
    /// The two "not equal" forms are where Cranelift and LLVM name the same
    /// thing differently, so they are spelled out rather than trusted:
    ///
    /// * `FloatCC::OrderedNotEqual` (`LT | GT`) is LLVM's **`one`** — ordered
    ///   AND not equal, so NaN is *false*.
    /// * `FloatCC::NotEqual` (`UN | LT | GT`) is LLVM's **`une`** — unordered
    ///   OR not equal, so NaN is *true*.
    ///
    /// Reading `NotEqual` as "the not-equal one" silently swaps the two and
    /// inverts both answers on NaN, which is why each arm names its LLVM
    /// predicate. `lower_cond_to_bool` depends on the ordered form for
    /// `ToBoolean`, so the two must not disagree.
    fn lower_fcmp(&mut self, op: FCmpOp, a: MValueId, b: MValueId, inst_id: MInstId) -> Result<(), String> {
        let x = self.get_float_value(a)?;
        let y = self.get_float_value(b)?;
        let v = match op {
            FCmpOp::Oeq => self.fb.ins().fcmp(FloatCC::Equal, x, y),
            // LLVM `one`: ordered AND not equal (NaN → false).
            FCmpOp::One => self.fb.ins().fcmp(FloatCC::OrderedNotEqual, x, y),
            FCmpOp::Olt => self.fb.ins().fcmp(FloatCC::LessThan, x, y),
            FCmpOp::Ole => self.fb.ins().fcmp(FloatCC::LessThanOrEqual, x, y),
            FCmpOp::Ogt => self.fb.ins().fcmp(FloatCC::GreaterThan, x, y),
            FCmpOp::Oge => self.fb.ins().fcmp(FloatCC::GreaterThanOrEqual, x, y),
            FCmpOp::Ueq => self.fb.ins().fcmp(FloatCC::UnorderedOrEqual, x, y),
            // LLVM `une`: unordered OR not equal (NaN → true).
            FCmpOp::Une => self.fb.ins().fcmp(FloatCC::NotEqual, x, y),
            FCmpOp::Ult => self.fb.ins().fcmp(FloatCC::UnorderedOrLessThan, x, y),
            FCmpOp::Ule => self.fb.ins().fcmp(FloatCC::UnorderedOrLessThanOrEqual, x, y),
            FCmpOp::Ugt => self.fb.ins().fcmp(FloatCC::UnorderedOrGreaterThan, x, y),
            FCmpOp::Uge => self.fb.ins().fcmp(FloatCC::UnorderedOrGreaterThanOrEqual, x, y),
            FCmpOp::Ord => self.fb.ins().fcmp(FloatCC::Ordered, x, y),
            FCmpOp::Uno => self.fb.ins().fcmp(FloatCC::Unordered, x, y),
        };
        self.value_map.insert(MValueId(inst_id.0), v);
        self.record(MValueId(inst_id.0), MType::I8);
        Ok(())
    }

    /// Load. A fixed offset that fits `Offset32` folds into the load's
    /// offset operand (Cranelift has no `gep`); a wider one is added first.
    ///
    /// The MSSA `offset` is an **element index**, exactly the unit the LLVM
    /// backend's `build_gep(elem_ty, addr, [offset])` scales by
    /// `sizeof(ty)`: the Metal scalar bridge emits `k = (byte_offset - 8) / 8`
    /// for a literal element store and `0` for a `Gep`-addressed access.
    /// Cranelift's `Offset32` operand is a **byte** count, so the index is
    /// multiplied by the element size here — reading it as bytes would land
    /// every element of a literal buffer in its first `count` bytes and leave
    /// the rest of the stack slot uninitialized.
    fn lower_load(&mut self, ty: MType, addr: MValueId, offset: i64, inst_id: MInstId) -> Result<(), String> {
        let ct = mtype_to_type(ty);
        let p = self.ptr_value(addr)?;
        let byte_off = scaled_offset(ty, offset)?;
        let flags = MemFlags::new();
        let v = if byte_off == 0 {
            self.fb.ins().load(ct, flags, p, 0)
        } else if let Ok(off) = i32::try_from(byte_off) {
            self.fb.ins().load(ct, flags, p, off)
        } else {
            let p = self.fb.ins().iadd_imm(p, byte_off);
            self.fb.ins().load(ct, flags, p, 0)
        };
        self.value_map.insert(MValueId(inst_id.0), v);
        self.record(MValueId(inst_id.0), ty);
        Ok(())
    }

    /// Store, with the same offset folding as [`Self::lower_load`] — and the
    /// same element-index-to-byte scaling (see [`Self::lower_load`]).
    fn lower_store(&mut self, ty: MType, addr: MValueId, offset: i64, val: MValueId) -> Result<(), String> {
        let p = self.ptr_value(addr)?;
        let x = self
            .value_map
            .get(&val)
            .copied()
            .ok_or_else(|| format!("Missing value for store: {val:?}"))?;
        let byte_off = scaled_offset(ty, offset)?;
        let flags = MemFlags::new();
        if byte_off == 0 {
            self.fb.ins().store(flags, x, p, 0);
        } else if let Ok(off) = i32::try_from(byte_off) {
            self.fb.ins().store(flags, x, p, off);
        } else {
            let p = self.fb.ins().iadd_imm(p, byte_off);
            self.fb.ins().store(flags, x, p, 0);
        }
        Ok(())
    }

    /// Indirect call. The signature is built from the argument types and the
    /// declared return type — the caller's contract, exactly as in the LLVM
    /// backend's `build_indirect_call`.
    fn lower_call(&mut self, target: MValueId, args: &[MValueId], ret: MType, inst_id: MInstId) -> Result<(), String> {
        let callee = self.ptr_value(target)?;
        let mut sig = Signature::new(cranelift_codegen::isa::CallConv::SystemV);
        let mut arg_vals = Vec::with_capacity(args.len());
        for a in args {
            let v = self
                .value_map
                .get(a)
                .copied()
                .ok_or_else(|| format!("Missing call argument {a:?}"))?;
            let ty = self
                .ty_map
                .get(a)
                .copied()
                .ok_or_else(|| format!("Missing type for call argument {a:?}"))?;
            sig.params.push(AbiParam::new(ty));
            arg_vals.push(v);
        }
        if ret != MType::Void {
            sig.returns.push(AbiParam::new(mtype_to_type(ret)));
        }
        let sigref = self.fb.import_signature(sig);
        let inst = self.fb.ins().call_indirect(sigref, callee, &arg_vals);
        if ret != MType::Void {
            let v = self
                .fb
                .inst_results(inst)
                .first()
                .copied()
                .ok_or_else(|| "indirect call produced no result".to_string())?;
            self.value_map.insert(MValueId(inst_id.0), v);
            self.record(MValueId(inst_id.0), ret);
        }
        Ok(())
    }

    /// The in-image symbol a `MOp::DirectCall` names.
    fn function_symbol(&self, func: u32) -> String {
        function_symbol(self.entry_key, func)
    }

    /// Coerce `v` to `target`, inserting the conversion the two types imply.
    ///
    /// Cross-class conversions (integer ↔ float) are REFUSED, exactly as in
    /// the LLVM backend: the ABI must match at admission, and inventing a
    /// conversion would change a value's meaning rather than its
    /// representation. A refusal declines the unit, which falls back to the
    /// JX-VM.
    fn coerce_to(&mut self, v: Value, src: types::Type, target: types::Type, what: &str) -> Result<Value, String> {
        if src == target {
            return Ok(v);
        }
        match (src.is_int() && !src.is_vector(), target.is_int() && !target.is_vector()) {
            (true, true) => {
                if src.bits() < target.bits() {
                    Ok(self.fb.ins().sextend(target, v))
                } else {
                    Ok(self.fb.ins().ireduce(target, v))
                }
            }
            _ => match (src.is_float(), target.is_float()) {
                (true, true) => {
                    if src.bits() < target.bits() {
                        Ok(self.fb.ins().fpromote(target, v))
                    } else {
                        Ok(self.fb.ins().fdemote(target, v))
                    }
                }
                _ => Err(format!(
                    "{what}: cannot coerce {src} to {target} (cross-class conversion)"
                )),
            },
        }
    }

    /// Reinterpret an i64 machine word as the MSSA type a helper returns.
    fn word_to_mtype(&mut self, word: Value, ty: MType, what: &str) -> Result<Value, String> {
        match ty {
            MType::I64 | MType::Ptr => Ok(word),
            MType::I8 | MType::I16 | MType::I32 => {
                Ok(self.fb.ins().ireduce(mtype_to_type(ty), word))
            }
            MType::F64 => Ok(self.fb.ins().bitcast(types::F64, MemFlags::new(), word)),
            MType::F32 => {
                let narrow = self.fb.ins().ireduce(types::I32, word);
                Ok(self.fb.ins().bitcast(types::F32, MemFlags::new(), narrow))
            }
            MType::V128 | MType::V256 | MType::V512 => {
                Err(format!("{what}: vector result has no machine-word form"))
            }
            MType::Void => Err(format!("{what}: void result has no machine-word form")),
        }
    }

    /// A direct call to another function of the SAME native image.
    ///
    /// The callee is resolved by symbol inside the module, so no function
    /// pointer is materialised. Arguments are coerced to the callee's
    /// declared parameter types; a mismatch that cannot be represented
    /// declines the unit.
    fn lower_direct_call(&mut self, func: u32, args: &[MValueId], ret: MType, inst_id: MInstId) -> Result<(), String> {
        let name = self.function_symbol(func);
        let idx = *self
            .decl_of
            .get(&func)
            .ok_or_else(|| format!("direct call target {name} is not part of the native image"))?;
        let sig = self
            .sigs
            .get(&func)
            .cloned()
            .ok_or_else(|| format!("direct call target {name} has no declared signature"))?;
        if sig.params.len() != args.len() {
            return Err(format!(
                "direct call to {name}: {} arguments for {} parameters",
                args.len(),
                sig.params.len()
            ));
        }
        let sigref = self.fb.import_signature(sig.clone());
        // `ExternalName::user` takes the *reference* the function's own
        // external-name table hands back, not the name itself.
        let name_ref = self
            .fb
            .func
            .declare_imported_user_function(UserExternalName::new(0, idx as u32));
        let fref = self.fb.import_function(ExtFuncData {
            name: ExternalName::user(name_ref),
            signature: sigref,
            // Same image: the distance is known to be near, which is what
            // lets the x64 backend emit a direct PC-relative call.
            colocated: true,
        });
        let mut arg_vals = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
            let v = self
                .value_map
                .get(a)
                .copied()
                .ok_or_else(|| format!("Missing direct-call argument {a:?}"))?;
            let pty = sig.params[i].value_type;
            arg_vals.push(self.coerce_to(v, self.ty_of(*a)?, pty, &format!("direct call to {name}"))?);
        }
        let inst = self.fb.ins().call(fref, &arg_vals);
        if ret != MType::Void {
            let declared = sig.returns.first().map(|p| p.value_type);
            let v = self
                .fb
                .inst_results(inst)
                .first()
                .copied()
                .ok_or_else(|| format!("direct call to {name} returned void"))?;
            // The callee's declared return type is authoritative; adapt it to
            // the type the caller's SSA expects.
            let v = match declared {
                Some(dt) if dt != mtype_to_type(ret) => {
                    self.coerce_to(v, dt, mtype_to_type(ret), &format!("direct call to {name} result"))?
                }
                _ => v,
            };
            self.value_map.insert(MValueId(inst_id.0), v);
            self.record(MValueId(inst_id.0), ret);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Terminators
    // -----------------------------------------------------------------------

    /// Convert an MSSA branch/guard condition into the boolean a conditional
    /// branch consumes, applying `ToBoolean` semantics for the machine types
    /// that carry a JS value directly.
    ///
    /// This is the Cranelift twin of the LLVM backend's `lower_cond_to_bool`
    /// (`src/backend/llvm/builder.rs`): same contract, same cases, same decline
    /// set. The bytecode `Jcc`/guard contract is "branch if `ToBoolean(cond)`"
    /// (`vm/opcodes.rs`), and the bytecode→PC-SSA lowering passes the condition
    /// through untyped (`lower/bytecode_to_pcssa.rs`), so the machine type here
    /// is whatever produced it:
    ///
    /// * `I8`/`I16`/`I32`/`I64` — a boolean-valued word (an `ICmp` result or a
    ///   0/1 flag), the shape every admitted scalar comparison lowers to.
    ///   LLVM truncates it to `i1`; Cranelift has no `i1`, so the same
    ///   truncation is spelled `band <v>, 1` followed by `icmp ne _, 0`, which
    ///   yields an `i8` that is `1` exactly when the low bit was set. The low
    ///   bit — not "non-zero" — is the contract: `2` truncates to false, which
    ///   is what the LLVM backend does and what every admitted scalar
    ///   comparison relies on.
    /// * `F64`/`F32` — a JS *number*. `ToBoolean(number)` is false exactly for
    ///   `+0`, `-0` and `NaN`, which is `fcmp one <v>, 0.0` ("ordered and not
    ///   equal"): NaN is unordered so it fails, `-0.0 == 0.0` so both zeroes
    ///   fail, and every other value passes. No user code runs, so this needs
    ///   no helper and has no side effect — the numeric half of the truthiness
    ///   table (`runtime/coercion.rs::to_boolean`) lowered inline. An `f32` is
    ///   widened with `fpromote` first, exactly as the LLVM backend `fpext`s
    ///   it, so the compare is always against a 64-bit zero.
    /// * `Ptr` — a *boxed* JS value (the bytecode boundary type). Its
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
    ///
    ///   Note *why* this needs `mty_map`: `MType::Ptr` and `MType::I64` both
    ///   lower to `types::I64`, so the Cranelift type alone cannot tell a boxed
    ///   value from an integer word. Reading the machine type is what keeps
    ///   this backend's answer identical to the LLVM backend's instead of
    ///   width-guessed.
    /// * vectors — no scalar boolean form; declined.
    ///
    /// Shared by [`Self::lower_br`] and [`Self::lower_guard`], so a guard and a
    /// branch on the same value always agree.
    fn lower_cond_to_bool(&mut self, cond: MValueId) -> Result<Value, String> {
        let mty = self.mty_of(cond)?;
        match mty {
            MType::I8 | MType::I16 | MType::I32 | MType::I64 => {
                let v = self.get_int_value(cond)?;
                let ty = self.ty_of(cond)?;
                // `trunc to i1`: the low bit, normalised to an `i8` boolean.
                let one = self.fb.ins().iconst(ty, 1);
                let low = self.fb.ins().band(v, one);
                let zero = self.fb.ins().iconst(ty, 0);
                Ok(self.fb.ins().icmp(IntCC::NotEqual, low, zero))
            }
            MType::F32 | MType::F64 => {
                let v = self.get_float_value(cond)?;
                // `ToBoolean(number)`: false for +0, -0 and NaN; true otherwise.
                let wide = if mty == MType::F64 {
                    v
                } else {
                    self.fb.ins().fpromote(types::F64, v)
                };
                let zero = self.fb.ins().f64const(Ieee64::with_float(0.0));
                // `FloatCC::OrderedNotEqual` is LLVM's `one` (ordered AND not
                // equal). `FloatCC::NotEqual` is the *unordered* form — true
                // for NaN — which would make NaN truthy and break the table.
                Ok(self.fb.ins().fcmp(FloatCC::OrderedNotEqual, wide, zero))
            }
            MType::Ptr => Err(format!(
                "branch condition {cond:?} is a boxed JS value: ToBoolean needs the \
                 jx_rt_to_boolean runtime helper, which has no pinned wire encoding yet; \
                 falling back to JX-VM bytecode"
            )),
            MType::V128 | MType::V256 | MType::V512 | MType::Void => Err(format!(
                "branch condition {cond:?} has no scalar boolean form; falling back to JX-VM bytecode"
            )),
        }
    }

    /// Lower conditional branch. The condition goes through
    /// [`Self::lower_cond_to_bool`], so a numeric condition is `ToBoolean` and
    /// a boxed one declines to the VM rather than being guessed at.
    fn lower_br(
        &mut self,
        mssa: &MssaFunction,
        cond: MValueId,
        then: MBlockId,
        els: MBlockId,
        mssa_block: MBlockId,
    ) -> Result<(), String> {
        // Before any block argument is materialised: a decline must leave no
        // half-built terminator behind.
        let cond_val = self.lower_cond_to_bool(cond)?;
        let then_blk = *self.block_map.get(&then).ok_or("Missing then block")?;
        let else_blk = *self.block_map.get(&els).ok_or("Missing else block")?;
        let then_args = self.placeholder_args(mssa, then)?;
        let else_args = self.placeholder_args(mssa, els)?;
        let inst = self.fb.ins().brif(cond_val, then_blk, &then_args, else_blk, &else_args);
        self.edges.push((mssa_block, then, inst, 0));
        self.edges.push((mssa_block, els, inst, 1));
        Ok(())
    }

    /// Lower unconditional jump.
    fn lower_jump(
        &mut self,
        mssa: &MssaFunction,
        target: MBlockId,
        mssa_block: MBlockId,
    ) -> Result<(), String> {
        let blk = *self.block_map.get(&target).ok_or("Missing jump target")?;
        let args = self.placeholder_args(mssa, target)?;
        let inst = self.fb.ins().jump(blk, &args);
        self.edges.push((mssa_block, target, inst, 0));
        Ok(())
    }

    /// Lower return, coercing the value to the function's declared return
    /// type (Cranelift's verifier checks the two match exactly).
    fn lower_ret(&mut self, _mssa: &MssaFunction, val: Option<MValueId>) -> Result<(), String> {
        let declared = self
            .fb
            .func
            .stencil
            .signature
            .returns
            .first()
            .map(|p| p.value_type);
        match (val, declared) {
            (Some(v), Some(target)) => {
                let x = self
                    .value_map
                    .get(&v)
                    .copied()
                    .ok_or_else(|| format!("Missing return value {v:?}"))?;
                let x = self.coerce_to(x, self.ty_of(v)?, target, "return value")?;
                self.fb.ins().return_(&[x]);
            }
            (Some(v), None) => {
                let x = self
                    .value_map
                    .get(&v)
                    .copied()
                    .ok_or_else(|| format!("Missing return value {v:?}"))?;
                self.fb.ins().return_(&[x]);
            }
            (None, _) => {
                self.fb.ins().return_(&[]);
            }
        }
        Ok(())
    }

    /// Lower switch.
    ///
    /// `br_table` is used only when it can express the switch exactly: its
    /// index must equal the case value (so the cases must be the dense set
    /// `{0..n-1}`) and it cannot pass block arguments (so no target may carry
    /// a φ). Anything else lowers as a comparison chain, which has neither
    /// restriction.
    fn lower_switch(
        &mut self,
        mssa: &MssaFunction,
        disc: MValueId,
        cases: &[(i64, MBlockId)],
        default: MBlockId,
        mssa_block: MBlockId,
    ) -> Result<(), String> {
        let disc_ty = self.ty_of(disc)?;
        let disc_val = self.get_int_value(disc)?;
        let def_blk = *self.block_map.get(&default).ok_or("Missing default block")?;

        let dense = {
            let mut sorted: Vec<i64> = cases.iter().map(|(v, _)| *v).collect();
            sorted.sort_unstable();
            sorted.iter().enumerate().all(|(i, v)| *v == i as i64) && !cases.is_empty()
        };
        let any_phis = cases.iter().any(|(_, b)| mssa.phis.contains_key(b))
            || mssa.phis.contains_key(&default);

        if dense && !any_phis {
            let mut sorted: Vec<(i64, MBlockId)> = cases.to_vec();
            sorted.sort_unstable_by_key(|(v, _)| *v);
            let idx = self.fb.ins().ireduce(types::I32, disc_val);
            let mut table: Vec<BlockCall> = Vec::with_capacity(sorted.len());
            for (_, b) in &sorted {
                let blk = *self.block_map.get(b).ok_or("Missing case block")?;
                table.push(BlockCall::new(blk, std::iter::empty::<BlockArg>(), &mut self.fb.func.dfg.value_lists));
            }
            let def_call =
                BlockCall::new(def_blk, std::iter::empty::<BlockArg>(), &mut self.fb.func.dfg.value_lists);
            let jt = self.fb.create_jump_table(JumpTableData::new(def_call, &table));
            self.fb.ins().br_table(idx, jt);
            return Ok(());
        }

        // Comparison chain: each case tests the discriminant and branches to
        // its target or to a fresh block holding the remaining tests.
        for (value, target) in cases {
            let blk = *self.block_map.get(target).ok_or("Missing case block")?;
            let args = self.placeholder_args(mssa, *target)?;
            let cv = self.fb.ins().iconst(disc_ty, mask_to_type(*value, disc_ty));
            let cond = self.fb.ins().icmp(IntCC::Equal, disc_val, cv);
            let next = self.fb.create_block();
            let inst = self.fb.ins().brif(cond, blk, &args, next, &[]);
            self.edges.push((mssa_block, *target, inst, 0));
            self.fb.switch_to_block(next);
        }
        let def_args = self.placeholder_args(mssa, default)?;
        let inst = self.fb.ins().jump(def_blk, &def_args);
        self.edges.push((mssa_block, default, inst, 0));
        Ok(())
    }

    /// Lower throw.
    ///
    /// The LLVM twin of this method (`backend::llvm::builder::lower_throw`)
    /// tries the VM transfer first and keeps the generic runtime trap when the
    /// exit has no admissible record. Cranelift does the same, in the same
    /// order, from the same verified MSSA — the two backends are not allowed to
    /// disagree about what a throw means.
    ///
    /// The callee's parameter type is the thrown value's own machine type.
    /// Declaring a fixed one instead would emit a call whose argument no callee
    /// reads whenever the value is not that type — a call the x64 backend would
    /// happily assemble and a linker would happily ship. Two throws of
    /// different machine types in one unit cannot share a declaration, so that
    /// conflict is an error and the unit falls back to bytecode rather than
    /// being emitted wrong.
    fn lower_throw(&mut self, val: MValueId, inst_id: MInstId) -> Result<(), String> {
        #[cfg(feature = "llvm-backend")]
        if self.lower_vm_transfer(inst_id)? {
            return Ok(());
        }
        let _ = inst_id;
        let v = self
            .value_map
            .get(&val)
            .copied()
            .ok_or_else(|| format!("Missing throw value {val:?}"))?;
        let vty = self.ty_of(val)?;
        let mut sig = Signature::new(cranelift_codegen::isa::CallConv::SystemV);
        sig.params.push(AbiParam::new(vty));
        let fref = self.extern_ref_checked("jx_throw", sig)?;
        self.fb.ins().call(fref, &[v]);
        self.fb.ins().trap(user_trap(UNREACHABLE_TRAP_CODE));
        Ok(())
    }

    /// Lower an exit that hands its continuation to the JX-VM.
    ///
    /// Returns `true` when the transfer was emitted. `false` means this exit
    /// has no admissible record, and the caller must keep the generic runtime
    /// trap — the always-correct fallback.
    ///
    /// The record the producer built names *logical* locations. This backend
    /// emits its own frame, so before the call it reconciles the map to the
    /// locations it actually produced: one spill slot, one 8-byte word per live
    /// value, and a frame pointer that is one past the end of that slot so
    /// every word sits at a negative, 8-aligned offset from it. That is the C4
    /// state reconciliation — the packager must never hand the receiver a
    /// location the emitted code did not write.
    ///
    /// Cranelift stack slots are function-level rather than instructions, so
    /// the spill needs no entry-block placement the way LLVM's alloca does;
    /// the *stores* into it stay at the exit site, because that is where the
    /// live values exist.
    #[cfg(feature = "llvm-backend")]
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

        // Identity gate, exactly as the LLVM emitter's: without the bytecode
        // version, module hash, heap owner, relocation epoch and function id
        // the receiver refuses the record before it reads the state map.
        // Emitting it anyway would ship an artifact whose only exit is a
        // guaranteed rejection.
        let Some(identity) = record.identity else {
            return Ok(false);
        };

        let flags = MemFlags::new();
        let spill_bytes = (n as u32) * 8;
        let spill = self.fb.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            spill_bytes,
            3,
        ));
        let spill_base = self.fb.ins().stack_addr(types::I64, spill, 0);
        // One past the end of the array: word `i` is then at `-8*(n-i)` from
        // the pointer the receiver is handed, which is exactly the negative,
        // 8-aligned, in-frame form the continuation vocabulary expresses.
        let frame_end = self.fb.ins().stack_addr(types::I64, spill, spill_bytes as i32);

        // The payload tag each spilled word carries, keyed by value id. It is
        // derived here, from the machine value this backend actually produced,
        // exactly as the LLVM emitter's: the producer's record names logical
        // state and cannot know which words are root handles.
        let mut tags: HashMap<u32, u32> = HashMap::new();
        for (i, value) in order.iter().enumerate() {
            let raw = *self
                .value_map
                .get(value)
                .ok_or_else(|| format!("transfer value {} has no machine value", value.0))?;
            let (word, tag) = self.transfer_word(*value, raw)?;
            tags.insert(value.0, tag);
            self.fb.ins().store(flags, word, spill_base, (i as i32) * 8);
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
            v.kind = LOC_KIND_STACK;
            v.reg_or_const = 0;
            v.offset = slot_offset(slot_of(v.value_id));
            v.reserved = tag_of(v.value_id);
        }
        for r in record.gc_refs.iter_mut() {
            r.kind = LOC_KIND_STACK;
            r.reg_or_const = 0;
            r.offset = slot_offset(slot_of(r.value_id));
            r.reserved = tag_of(r.value_id);
        }

        // The location arrays and the record itself are stack memory, not
        // module globals. A global initialiser that points at another global is
        // an absolute (R_X86_64_64) relocation in a writable data section, and
        // `link_text_image` resolves PC-relative relocations only — so a global
        // record would make every unit that transferred uninstallable. Building
        // them in the frame leaves the only cross-references in the code,
        // where they are PC-relative.
        let values_slot = self.materialise_locations(&record.values)?;
        let refs_slot = self.materialise_locations(&record.gc_refs)?;
        let record_slot = self.materialise_record(&record, &identity, values_slot, refs_slot)?;

        // `i32 jx_deopt_transfer(ptr record, ptr frame)` — declared, never
        // defined here. The artifact gate refuses an image that leaves it
        // unresolved, which is why the identity gate above runs first.
        let mut sig = Signature::new(cranelift_codegen::isa::CallConv::SystemV);
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I32));
        let fref = self.extern_ref_checked(TRANSFER_STUB_SYMBOL, sig)?;
        let inst = self.fb.ins().call(fref, &[record_slot, frame_end]);
        let verdict = self
            .fb
            .inst_results(inst)
            .first()
            .copied()
            .ok_or("the transfer receiver must return the verdict word")?;
        self.build_transfer_return(verdict)?;
        Ok(true)
    }

    /// Materialise one `JxTransferValue` array as a stack slot, returning its
    /// address.
    ///
    /// Every entry is a constant: the reconciliation above has already rewritten
    /// each location to `LOC_KIND_STACK` with a fixed frame offset, so there is
    /// nothing runtime-dependent to store.
    #[cfg(feature = "llvm-backend")]
    fn materialise_locations(&mut self, entries: &[JxTransferValue]) -> Result<Value, String> {
        const VALUE_SIZE: u32 = 24;
        let bytes = (entries.len() as u32) * VALUE_SIZE;
        let slot = self.fb.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            bytes.max(VALUE_SIZE),
            3,
        ));
        let base = self.fb.ins().stack_addr(types::I64, slot, 0);
        let flags = MemFlags::new();
        for (i, e) in entries.iter().enumerate() {
            let off = (i as i32) * (VALUE_SIZE as i32);
            // value_id | kind << 32
            let head = (u64::from(e.value_id)) | (u64::from(e.kind) << 32);
            let head_v = self.fb.ins().iconst(types::I64, head as i64);
            self.fb.ins().store(flags, head_v, base, off);
            let reg_v = self.fb.ins().iconst(types::I64, e.reg_or_const as i64);
            self.fb.ins().store(flags, reg_v, base, off + 8);
            // offset (i32) | reserved << 32
            let tail = (e.offset as u32 as u64) | (u64::from(e.reserved) << 32);
            let tail_v = self.fb.ins().iconst(types::I64, tail as i64);
            self.fb.ins().store(flags, tail_v, base, off + 16);
        }
        Ok(base)
    }

    /// Materialise the wire record in the frame, returning its address.
    ///
    /// The field order and sizes mirror the `#[repr(C)]` [`JxTransferRecord`]
    /// exactly, so the runtime reads the same layout this backend writes. The
    /// identity block comes first because that is the order the receiver reads
    /// in.
    #[cfg(feature = "llvm-backend")]
    fn materialise_record(
        &mut self,
        record: &TransferRecord,
        identity: &crate::backend::mssa::continuation::NativeExitIdentity,
        values: Value,
        gc_refs: Value,
    ) -> Result<Value, String> {
        const RECORD_SIZE: u32 = 112;
        let slot = self.fb.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            RECORD_SIZE,
            3,
        ));
        let base = self.fb.ins().stack_addr(types::I64, slot, 0);
        let flags = MemFlags::new();
        // The 32-byte hash as four 64-bit words, in the platform's own byte
        // order — the same bytes the receiver's `[u8; 32]` reads.
        for (w, chunk) in identity.bytecode_hash.chunks_exact(8).enumerate() {
            let word = u64::from_ne_bytes(chunk.try_into().expect("chunks_exact(8)"));
            let word_v = self.fb.ins().iconst(types::I64, word as i64);
            self.fb.ins().store(flags, word_v, base, (w as i32) * 8);
        }
        let words: [(i32, i64); 8] = [
            (32, record.bytecode_pc as i64),
            (40, identity.heap_owner as i64),
            (48, identity.relocation_epoch as i64),
            // phase | value_count << 32
            (56, i64::from(record.phase) | (i64::from(record.values.len() as u32) << 32)),
            // gc_ref_count | frame_size << 32
            (
                64,
                i64::from(record.gc_refs.len() as u32) | (i64::from(record.frame_size) << 32),
            ),
            // state_id | exit_tag << 32
            (
                72,
                i64::from(record.state_id) | (i64::from(record.exit_tag) << 32),
            ),
            // bytecode_version | function_id << 32
            (
                80,
                i64::from(identity.bytecode_version) | (i64::from(identity.function_id) << 32),
            ),
            // reserved; the wire version, so a reader that knows payload
            // tags refuses a pre-tag record instead of misreading it. It is
            // the same constant the LLVM emitter stamps, because there is
            // one receiver on the other side of both.
            (88, i64::from(TRANSFER_WIRE_VERSION)),
        ];
        for (off, word) in words {
            let word_v = self.fb.ins().iconst(types::I64, word);
            self.fb.ins().store(flags, word_v, base, off);
        }
        self.fb.ins().store(flags, values, base, 96);
        self.fb.ins().store(flags, gc_refs, base, 104);
        Ok(base)
    }

    /// Terminate a transferred exit with the native function's own return.
    ///
    /// The receiver's verdict rides back in that return value when the function
    /// returns an integer, because the caller is the party that has to act on
    /// it. For any other return type the value is a zero of that type: after a
    /// transfer the native frame has no JS result to give — the VM produced
    /// it — and what matters is that the frame *returns*, so the owner of the
    /// JX-VM regains control with a defined continuation instead of a trap.
    ///
    /// "Integer" is the MSSA machine type, not the Cranelift type: `MType::Ptr`
    /// lowers to `types::I64`, so the signature alone cannot tell a boxed
    /// return from an integer one, and the LLVM emitter — whose `IntValue` and
    /// `PointerValue` *are* different types — returns a zero for a pointer
    /// return. `ret_mty` is what lets this backend make the same call instead
    /// of handing the caller a verdict dressed up as an object reference.
    #[cfg(feature = "llvm-backend")]
    fn build_transfer_return(&mut self, verdict: Value) -> Result<(), String> {
        let ret_ty = self
            .fb
            .func
            .stencil
            .signature
            .returns
            .first()
            .map(|p| p.value_type);
        let args: &[Value] = match ret_ty {
            // Cranelift has no void *type*: a function that returns nothing
            // declares no return value at all, so `None` is the void case.
            None => &[],
            Some(ty) if ty.is_int() && !ty.is_vector() && self.ret_mty != MType::Ptr => {
                if ty == types::I32 {
                    &[verdict]
                } else if ty.bits() > 32 {
                    &[self.fb.ins().uextend(ty, verdict)]
                } else {
                    &[self.fb.ins().ireduce(ty, verdict)]
                }
            }
            Some(ty) => &[self.zero_value(ty)?],
        };
        self.fb.ins().return_(args);
        Ok(())
    }

    /// The all-zero value of `ty`.
    #[cfg(feature = "llvm-backend")]
    fn zero_value(&mut self, ty: types::Type) -> Result<Value, String> {
        if ty.is_int() && !ty.is_vector() {
            Ok(self.fb.ins().iconst(ty, 0))
        } else if ty.is_float() && !ty.is_vector() {
            match ty {
                types::F32 => Ok(self.fb.ins().f32const(Ieee32::with_float(0.0))),
                types::F64 => Ok(self.fb.ins().f64const(Ieee64::with_float(0.0))),
                _ => Err(format!("no zero value exists for machine type {ty}")),
            }
        } else if ty.is_vector() {
            // A zeroed vector: the scalar zero, splatted.
            let lane = ty.lane_type();
            let zero = self.zero_value(lane)?;
            Ok(self.fb.ins().splat(ty, zero))
        } else {
            Err(format!("no zero value exists for machine type {ty}"))
        }
    }

    /// Reinterpret a machine value as the 64-bit word a transfer slot holds,
    /// together with the payload tag that says what the word is.
    ///
    /// The Cranelift twin of `LlvmBuilder::transfer_word`, and the reason it
    /// exists rather than a bare `as_i64_word`: an integer machine value
    /// transfers as an integer word ([`PAYLOAD_TAG_I64`]); a pointer machine
    /// value transfers as a root handle ([`PAYLOAD_TAG_PTR_ROOT`]), because
    /// the word is the object reference the receiver resolves and pins in the
    /// receiving heap. The tag is derived from the value itself, so the two
    /// can never disagree.
    ///
    /// `MType::Ptr` and `MType::I64` both lower to `types::I64`, so the
    /// Cranelift type alone cannot tell a boxed value from an integer word —
    /// the tag comes from `mty_map`, the machine type the value was produced
    /// with, which is the same distinction `lower_cond_to_bool` relies on.
    /// That is what keeps this backend's answer identical to the LLVM
    /// backend's instead of width-guessed.
    ///
    /// Anything else — a float bit pattern, a vector — has no honest wire
    /// form: the exit keeps its generic runtime trap rather than handing the
    /// receiver a word it would have to guess about.
    #[cfg(feature = "llvm-backend")]
    fn transfer_word(&mut self, value: MValueId, raw: Value) -> Result<(Value, u32), String> {
        use crate::backend::mssa::continuation::{PAYLOAD_TAG_I64, PAYLOAD_TAG_PTR_ROOT};
        match self.mty_of(value)? {
            MType::I64 | MType::I8 | MType::I16 | MType::I32 => {
                Ok((self.as_i64_word(raw)?, PAYLOAD_TAG_I64))
            }
            // The pointer is never dereferenced here: the slot holds the
            // word, and the receiver resolves it as an object reference in
            // the heap it owns. A moving collection cannot invalidate it,
            // because the receiver pins it before anything can move.
            MType::Ptr => Ok((self.as_i64_word(raw)?, PAYLOAD_TAG_PTR_ROOT)),
            other => Err(format!(
                "a transferred value must be an integer or pointer machine value, got {other:?}"
            )),
        }
    }

    /// Reinterpret a machine value as the 64-bit word a transfer slot holds.
    ///
    /// The word half of [`Self::transfer_word`]: every transferable machine
    /// value — an integer of any width, or a pointer — has an i64 word form,
    /// and the *tag* that says which of those it is comes from the machine
    /// type, not from here.
    #[cfg(feature = "llvm-backend")]
    fn as_i64_word(&mut self, value: Value) -> Result<Value, String> {
        let ty = self.fb.func.dfg.value_type(value);
        if ty == types::I64 {
            Ok(value)
        } else if ty.is_int() && !ty.is_vector() {
            if ty.bits() < 64 {
                Ok(self.fb.ins().uextend(types::I64, value))
            } else {
                Ok(self.fb.ins().ireduce(types::I64, value))
            }
        } else {
            Err(format!(
                "a transferred value must be an integer machine value, got {ty}"
            ))
        }
    }

    /// Lower try-enter: a plain branch to the body. The exceptional edge is
    /// carried by the unwind metadata the packager builds, exactly as in the
    /// LLVM backend.
    fn lower_try_enter(
        &mut self,
        mssa: &MssaFunction,
        body: MBlockId,
        _catch: MBlockId,
        _finally: Option<MBlockId>,
        mssa_block: MBlockId,
    ) -> Result<(), String> {
        let blk = *self.block_map.get(&body).ok_or("Missing try body block")?;
        let args = self.placeholder_args(mssa, body)?;
        let inst = self.fb.ins().jump(blk, &args);
        self.edges.push((mssa_block, body, inst, 0));
        Ok(())
    }

    /// Lower trap: report the id to the runtime, then end the block.
    fn lower_trap(&mut self, trap_id: u64) -> Result<(), String> {
        let mut sig = Signature::new(cranelift_codegen::isa::CallConv::SystemV);
        sig.params.push(AbiParam::new(types::I64));
        let fref = self.extern_ref("jx_trap", sig)?;
        let id = self.fb.ins().iconst(types::I64, trap_id as i64);
        self.fb.ins().call(fref, &[id]);
        self.fb.ins().trap(user_trap(UNREACHABLE_TRAP_CODE));
        Ok(())
    }

    /// Lower deopt: hand the continuation id to the runtime, then end the
    /// block. The continuation producer's transfer stub owns the resume.
    fn lower_deopt(&mut self, continuation: u64) -> Result<(), String> {
        let mut sig = Signature::new(cranelift_codegen::isa::CallConv::SystemV);
        sig.params.push(AbiParam::new(types::I64));
        let fref = self.extern_ref("jx_deopt", sig)?;
        let id = self.fb.ins().iconst(types::I64, continuation as i64);
        self.fb.ins().call(fref, &[id]);
        self.fb.ins().trap(user_trap(UNREACHABLE_TRAP_CODE));
        Ok(())
    }

    /// Lower guard: split the block, trap on the fail edge, continue on the
    /// pass edge. The pass edge is where the rest of this MSSA block's
    /// instructions go, so `emit_block` moves with it.
    ///
    /// The condition goes through [`Self::lower_cond_to_bool`] first — the
    /// same lowering `lower_br` uses — so a guard and a branch on the same
    /// value always agree, and a boxed condition declines before any block is
    /// created (a decline here must not leave an orphaned `fail` block that
    /// traps unconditionally).
    fn lower_guard(
        &mut self,
        cond: MValueId,
        trap: u64,
        inst_id: MInstId,
        mssa_block: MBlockId,
    ) -> Result<(), String> {
        // A guarded-overflow fold replaced the longhand in-range test with the
        // checked instruction, so the condition is that instruction's own `ok`
        // word rather than the value `cond` names.
        #[cfg(feature = "llvm-backend")]
        let folded = self
            .overflow_folds
            .iter()
            .find(|f| f.guard == inst_id)
            .and_then(|f| self.overflow_ok.get(&f.sum).copied());
        #[cfg(not(feature = "llvm-backend"))]
        let folded: Option<Value> = None;
        let cond_val = match folded {
            Some(v) => {
                let wide = self.widen_to_i64(v);
                self.fb.ins().icmp_imm(IntCC::NotEqual, wide, 0)
            }
            None => self.lower_cond_to_bool(cond)?,
        };
        let pass = self.fb.create_block();
        let fail = self.fb.create_block();
        self.fb.ins().brif(cond_val, pass, &[], fail, &[]);
        self.fb.switch_to_block(fail);
        self.lower_trap(trap)?;
        self.fb.switch_to_block(pass);
        self.emit_block.insert(mssa_block, pass);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Addresses, globals, safepoints, boxing
    // -----------------------------------------------------------------------

    /// Lower address-of: the object value IS its address (Cranelift addresses
    /// are plain integers), so this is the identity the LLVM backend emits.
    fn lower_addr_of(&mut self, obj: MValueId, inst_id: MInstId) -> Result<(), String> {
        let v = self
            .value_map
            .get(&obj)
            .copied()
            .ok_or_else(|| format!("Missing addr_of object {obj:?}"))?;
        let ty = self.ty_of(obj)?;
        let mty = self.mty_of(obj).unwrap_or(MType::Ptr);
        self.value_map.insert(MValueId(inst_id.0), v);
        self.ty_map.insert(MValueId(inst_id.0), ty);
        self.mty_map.insert(MValueId(inst_id.0), mty);
        Ok(())
    }

    /// Lower global base.
    ///
    /// The LLVM backend resolves this against a module-level global table and
    /// declines when the global is absent. This builder owns no such table
    /// (it produces functions, not a module), so the same decline happens
    /// here — one step earlier and with the reason stated. `GlobalBase` is a
    /// D5 relocation hook; no admitted shape reaches it yet.
    fn lower_global_base(&mut self, name: u32, _inst_id: MInstId) -> Result<(), String> {
        Err(format!(
            "global base {name}: the Cranelift backend keeps no module-level symbol table \
             (the LLVM backend declines identically when the global is absent)"
        ))
    }

    /// Lower safepoint, and capture the C4 machine map: a snapshot of every
    /// logical value → machine value live at this point.
    fn lower_safepoint(&mut self, id: u64, inst_id: MInstId, block: MBlockId) -> Result<(), String> {
        let mut sig = Signature::new(cranelift_codegen::isa::CallConv::SystemV);
        sig.params.push(AbiParam::new(types::I64));
        let fref = self.extern_ref("jx_safepoint", sig)?;
        let id_val = self.fb.ins().iconst(types::I64, id as i64);
        self.fb.ins().call(fref, &[id_val]);

        let entries: Vec<(MValueId, Value)> =
            self.value_map.iter().map(|(k, v)| (*k, *v)).collect();
        self.safepoint_maps.push(SafepointMachineMap {
            safepoint: inst_id,
            block,
            entries,
        });
        Ok(())
    }

    /// Lower box (PC-SSA value → machine value): the identity mapping, with a
    /// null pointer where the LLVM backend would use `undef`.
    fn lower_box(&mut self, val: ValueId, inst_id: MInstId) -> Result<(), String> {
        let val_id = MValueId(val.0);
        if let Some(&v) = self.value_map.get(&val_id) {
            let ty = self.ty_of(val_id)?;
            let mty = self.mty_of(val_id).unwrap_or(MType::Ptr);
            self.value_map.insert(MValueId(inst_id.0), v);
            self.ty_map.insert(MValueId(inst_id.0), ty);
            self.mty_map.insert(MValueId(inst_id.0), mty);
        } else {
            let v = self.fb.ins().iconst(types::I64, 0);
            self.value_map.insert(MValueId(inst_id.0), v);
            self.ty_map.insert(MValueId(inst_id.0), types::I64);
            self.mty_map.insert(MValueId(inst_id.0), MType::Ptr);
        }
        Ok(())
    }

    /// Lower unbox (machine value → PC-SSA value): the identity mapping.
    fn lower_unbox(&mut self, val: MValueId, inst_id: MInstId) -> Result<(), String> {
        if let Some(&v) = self.value_map.get(&val) {
            let ty = self.ty_of(val)?;
            let mty = self.mty_of(val).unwrap_or(MType::Ptr);
            self.value_map.insert(MValueId(inst_id.0), v);
            self.ty_map.insert(MValueId(inst_id.0), ty);
            self.mty_map.insert(MValueId(inst_id.0), mty);
        } else {
            let v = self.fb.ins().iconst(types::I64, 0);
            self.value_map.insert(MValueId(inst_id.0), v);
            self.ty_map.insert(MValueId(inst_id.0), types::I64);
            self.mty_map.insert(MValueId(inst_id.0), MType::Ptr);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Memory arithmetic
    // -----------------------------------------------------------------------

    /// Lower GEP: `base + index * sizeof(ty)`. Cranelift has no `gep`, so the
    /// scaling is explicit; the index is widened to the pointer width first
    /// so a 32-bit index cannot truncate the offset.
    fn lower_gep(&mut self, ty: MType, base: MValueId, index: MValueId, inst_id: MInstId) -> Result<(), String> {
        let p = self.ptr_value(base)?;
        let idx = self.get_int_value(index)?;
        let idx = self.coerce_to(idx, self.ty_of(index)?, types::I64, "gep index")?;
        let scale = mtype_size_bytes(ty);
        let v = if scale <= 1 {
            p
        } else {
            let scaled = self.fb.ins().imul_imm(idx, scale as i64);
            self.fb.ins().iadd(p, scaled)
        };
        self.value_map.insert(MValueId(inst_id.0), v);
        self.record(MValueId(inst_id.0), MType::Ptr);
        Ok(())
    }

    /// Lower stack allocation: a sized stack slot addressed by `stack_addr`.
    ///
    /// `count` is a compile-time constant (the MSSA producer only emits `Alloc`
    /// for a buffer admission proves never escapes and holds no GC pointer),
    /// so the frame stays static and the collector neither moves nor scans it.
    fn lower_alloc(&mut self, ty: MType, count: u32, inst_id: MInstId) -> Result<(), String> {
        let size = mtype_size_bytes(ty).saturating_mul(count.max(1));
        let align = mtype_align_shift(ty);
        let slot = self
            .fb
            .create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, size, align));
        let v = self.fb.ins().stack_addr(types::I64, slot, 0);
        self.value_map.insert(MValueId(inst_id.0), v);
        self.record(MValueId(inst_id.0), MType::Ptr);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Conversions and vectors
    // -----------------------------------------------------------------------

    /// Lower type conversion, with the LLVM backend's case-for-case mapping.
    /// The fallback is a `bitcast`, which Cranelift requires to be between
    /// equal-width types — the same restriction LLVM's bitcast has.
    fn lower_convert(
        &mut self,
        from: MType,
        to: MType,
        val: MValueId,
        js_to_int32: bool,
        inst_id: MInstId,
    ) -> Result<(), String> {
        let ct = mtype_to_type(to);
        let v = match (from, to) {
            (MType::F64, MType::I32) if js_to_int32 => {
                let f = self.get_float_value(val)?;
                self.lower_js_to_int32(f)?
            }
            (MType::F64, MType::I32) => {
                let f = self.get_float_value(val)?;
                self.fb.ins().fcvt_to_sint_sat(types::I32, f)
            }
            (MType::I32, MType::F64) => {
                let i = self.get_int_value(val)?;
                self.fb.ins().fcvt_from_sint(types::F64, i)
            }
            (MType::I64, MType::F64) => {
                let i = self.get_int_value(val)?;
                self.fb.ins().fcvt_from_sint(types::F64, i)
            }
            (MType::F32, MType::F64) => {
                let f = self.get_float_value(val)?;
                self.fb.ins().fpromote(types::F64, f)
            }
            (MType::F64, MType::F32) => {
                let f = self.get_float_value(val)?;
                self.fb.ins().fdemote(types::F32, f)
            }
            (MType::I32, MType::I64) => {
                let i = self.get_int_value(val)?;
                self.fb.ins().sextend(types::I64, i)
            }
            (MType::I64, MType::I32) => {
                let i = self.get_int_value(val)?;
                self.fb.ins().ireduce(types::I32, i)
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
                let i = self.get_int_value(val)?;
                self.fb.ins().uextend(types::I64, i)
            }
            (MType::I8, MType::I32) => {
                let i = self.get_int_value(val)?;
                self.fb.ins().uextend(types::I32, i)
            }
            // A boolean own-data slot holds one full 8-byte word, so the slot
            // read narrows it back to the `I8` boolean word the rest of the
            // MSSA uses. The `ireduce` drops the upper bits *of a word proven
            // to be 0 or 1*, so it changes nothing — and the fallback below is
            // a `bitcast`, which Cranelift requires to be between equal-width
            // types and would reject outright. This is the LLVM backend's
            // `(I64, I8)` arm, lowered the same way: parity between the two is
            // the point, because the same MSSA image feeds both.
            (MType::I64, MType::I8) => {
                let i = self.get_int_value(val)?;
                self.fb.ins().ireduce(types::I8, i)
            }
            _ => {
                let x = self
                    .value_map
                    .get(&val)
                    .copied()
                    .ok_or_else(|| format!("Missing convert value {val:?}"))?;
                self.fb.ins().bitcast(ct, MemFlags::new(), x)
            }
        };
        self.value_map.insert(MValueId(inst_id.0), v);
        self.record(MValueId(inst_id.0), to);
        Ok(())
    }

    /// ECMAScript ToInt32: truncate toward zero, then reduce modulo 2^32.
    ///
    /// The IEEE-754 representation is decoded directly instead of using
    /// `fcvt_to_sint_sat`, whose out-of-range and NaN inputs saturate rather
    /// than following the spec. Every shift count is masked even on unselected
    /// paths, so no path can shift by an out-of-range amount; no floating-point
    /// mode or libm dependency is introduced. This is the LLVM backend's
    /// sequence, instruction for instruction.
    fn lower_js_to_int32(&mut self, value: Value) -> Result<Value, String> {
        let i64_ty = types::I64;
        let i32_ty = types::I32;
        // Each constant is materialised before it is used: a closure that
        // emits an `iconst` on demand would hold the builder borrow across
        // the instructions that consume it.
        let k52 = self.fb.ins().iconst(i64_ty, 52);
        let bits = self.fb.ins().bitcast(i64_ty, MemFlags::new(), value);
        let exponent = self.fb.ins().ushr(bits, k52);
        let k2047 = self.fb.ins().iconst(i64_ty, 2047);
        let exponent = self.fb.ins().band(exponent, k2047);
        let kmant = self.fb.ins().iconst(i64_ty, (1i64 << 52) - 1);
        let mantissa = self.fb.ins().band(bits, kmant);
        let khidden = self.fb.ins().iconst(i64_ty, 1i64 << 52);
        let mantissa = self.fb.ins().bor(mantissa, khidden);
        let k1075 = self.fb.ins().iconst(i64_ty, 1075);
        let right_count = self.fb.ins().isub(k1075, exponent);
        let k63 = self.fb.ins().iconst(i64_ty, 63);
        let right_count = self.fb.ins().band(right_count, k63);
        let left_count = self.fb.ins().isub(exponent, k1075);
        let left_count = self.fb.ins().band(left_count, k63);
        let lo = self.fb.ins().ushr(mantissa, right_count);
        let hi = self.fb.ins().ishl(mantissa, left_count);
        let use_right = self.fb.ins().icmp(IntCC::UnsignedLessThan, exponent, k1075);
        let mag = self.fb.ins().select(use_right, lo, hi);
        let low = self.fb.ins().ireduce(i32_ty, mag);
        let kzero = self.fb.ins().iconst(i64_ty, 0);
        let negative = self.fb.ins().icmp(IntCC::SignedLessThan, bits, kzero);
        let zero32 = self.fb.ins().iconst(i32_ty, 0);
        let neg = self.fb.ins().isub(zero32, low);
        let signed = self.fb.ins().select(negative, neg, low);
        // Magnitudes below 1 truncate to zero. At exponent >= 84 every
        // representable finite value is divisible by 2^32; NaN/Inf also
        // occupy this excluded exponent interval.
        let k1023 = self.fb.ins().iconst(i64_ty, 1023);
        let ge_one = self.fb.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, exponent, k1023);
        let k1107 = self.fb.ins().iconst(i64_ty, 1107);
        let lt_limit = self.fb.ins().icmp(IntCC::UnsignedLessThan, exponent, k1107);
        let valid = self.fb.ins().band(ge_one, lt_limit);
        Ok(self.fb.ins().select(valid, signed, zero32))
    }

    /// Lower vector binary operation: the same integer ops, on vector types.
    fn lower_vec_binop(&mut self, op: BinOp, a: MValueId, b: MValueId, inst_id: MInstId) -> Result<(), String> {
        let x = self
            .value_map
            .get(&a)
            .copied()
            .ok_or_else(|| format!("Missing vector operand {a:?}"))?;
        let y = self
            .value_map
            .get(&b)
            .copied()
            .ok_or_else(|| format!("Missing vector operand {b:?}"))?;
        let ty = self.ty_of(a)?;
        if !ty.is_vector() {
            return Err(format!("vector op operand {a:?} is not a vector ({ty})"));
        }
        let v = match op {
            BinOp::Add => self.fb.ins().iadd(x, y),
            BinOp::Sub => self.fb.ins().isub(x, y),
            BinOp::Mul => self.fb.ins().imul(x, y),
            BinOp::And => self.fb.ins().band(x, y),
            BinOp::Or => self.fb.ins().bor(x, y),
            BinOp::Xor => self.fb.ins().bxor(x, y),
            BinOp::Shl => self.fb.ins().ishl(x, y),
            BinOp::Shr => self.fb.ins().ushr(x, y),
        };
        self.value_map.insert(MValueId(inst_id.0), v);
        // The result is the same vector machine type as the operand.
        self.record(MValueId(inst_id.0), self.mty_of(a)?);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Runtime helper calls
    // -----------------------------------------------------------------------

    /// Declare an extern symbol once and return its `FuncRef`.
    ///
    /// The declaration index is `extern_base + first-use position`, which is
    /// exactly the `FuncId` the emitter assigns when it declares the image's
    /// externs after the entry and every companion.
    fn extern_ref(&mut self, symbol: &str, sig: Signature) -> Result<FuncRef, String> {
        if let Some(&r) = self.extern_refs.get(symbol) {
            return Ok(r);
        }
        let pos = match self.externs.iter().position(|s| s == symbol) {
            Some(p) => p,
            None => {
                self.externs.push(symbol.to_string());
                self.externs.len() - 1
            }
        };
        let sigref = self.fb.import_signature(sig);
        let name_ref = self
            .fb
            .func
            .declare_imported_user_function(UserExternalName::new(0, (self.extern_base + pos) as u32));
        let fref = self.fb.import_function(ExtFuncData {
            name: ExternalName::user(name_ref),
            signature: sigref,
            // Colocated: the JX artifact format patches external call sites as
            // rel32 (the same PC32/PLT32 shape the LLVM backend emits and
            // `link_text_image` resolves), so the x64 backend must take the
            // near PC-relative `call` path rather than the absolute `movabs`
            // form, which would leave an R_X86_64_64 the linker cannot patch.
            colocated: true,
        });
        self.extern_refs.insert(symbol.to_string(), fref);
        Ok(fref)
    }

    /// Declare an extern symbol once and return its `FuncRef`, refusing a
    /// second declaration whose signature differs from the first.
    ///
    /// The LLVM backend's `lower_throw` makes the same check against the
    /// module's existing declaration: a callee declared with one signature and
    /// called through another is a call whose arguments no callee reads, which
    /// is malformed IR that a linker would happily ship. Two throws of
    /// different machine types in one unit cannot share a declaration, so that
    /// conflict is an error and the unit falls back to bytecode rather than
    /// being emitted wrong.
    fn extern_ref_checked(&mut self, symbol: &str, sig: Signature) -> Result<FuncRef, String> {
        if let Some(prev) = self.extern_sigs.get(symbol) {
            if *prev != sig {
                return Err(format!(
                    "{symbol} is already declared with a signature this call cannot use; \
                     falling back to JX-VM bytecode"
                ));
            }
        } else {
            self.extern_sigs.insert(symbol.to_string(), sig.clone());
        }
        self.extern_ref(symbol, sig)
    }

    /// The wire tag a tagged helper argument carries, derived from the
    /// MACHINE (MSSA) type of the value being passed.
    ///
    /// This mirrors the LLVM backend's `wire_tag_for_value` decision on the
    /// value's LLVM type, and it must be read off `MType` rather than off the
    /// Cranelift `types::Type`: Cranelift has no pointer type, so
    /// `mtype_to_type(MType::Ptr)` is `types::I64` and a bare pointer would
    /// otherwise be indistinguishable from an integer word. Encoding a
    /// pointer under `WIRE_INT32` is not a cosmetic difference — the shim
    /// would decode a root handle as a JS integer — so the pointer case
    /// declines here exactly as it does on the LLVM side.
    ///
    /// Only the two types the scalar native path produces are encodable: an
    /// integer word is `WIRE_INT32` (the wire decodes it as a sign-extended
    /// `i32`, and a word outside `i32` range fails to decode — fail-closed),
    /// and a double is `WIRE_F64`. Pointers, narrow integers and vectors
    /// have no tag.
    fn wire_tag_for_mtype(mty: MType) -> Option<u64> {
        use crate::backend::metal_dispatch::{WIRE_F64, WIRE_INT32};
        match mty {
            MType::I64 => Some(WIRE_INT32),
            MType::F32 | MType::F64 => Some(WIRE_F64),
            _ => None,
        }
    }

    /// The wire tag for a value, read off its recorded MSSA machine type.
    fn wire_tag_for_arg(&self, id: MValueId) -> Option<u64> {
        self.mty_of(id).ok().and_then(Self::wire_tag_for_mtype)
    }

    /// Lower a generic runtime-helper call.
    ///
    /// `extern "C" i64 jx_rt_<name>(ptr block)` where `block` is a
    /// `RuntimeHelperArgs`-shaped, zero-initialised stack slot:
    /// `{ [6 x i64] words, [6 x i64] tags, i64 argc, i64 ret, i64 ret_tag,
    ///    i64 thrown, i64 thrown_tag }` — 136 bytes, 8-byte aligned.
    ///
    /// A variadic helper (`helper_wire_arity` says so) carries its tail
    /// outside the block: the two slots after the fixed ones hold the header
    /// (`argc`, args pointer) and the arguments themselves ride in a separate
    /// stack slot of `2 * argc` words — `words[0..n]` then `tags[0..n]`, the
    /// same layout `RuntimeHelperArgs` uses, so the shim can find the tags
    /// from the pointer alone. An empty tail encodes a null pointer, which is
    /// the well-formed "no arguments"; a dangling one would look malformed to
    /// the shim's `argc > 0 ⇒ args_ptr != 0` check.
    ///
    /// The call site is a GC safepoint whose machine map covers the live
    /// values plus the block itself, recorded under the reserved synthetic id
    /// `MValueId(u32::MAX)`: no PC-SSA value owns it, and the artifact stack
    /// map has no slot for a whole-block root yet. A variadic tail buffer is
    /// a second such root, recorded under `MValueId(u32::MAX - 1)` — it holds
    /// tagged JS words in this frame, so a moving collection must be able to
    /// find them.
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
        let id = runtime_helper_from_dispatch_id(helper)
            .ok_or_else(|| format!("runtime helper dispatch id {helper:#x} has no table row"))?;
        let symbol = runtime_helper_symbol(id)
            .ok_or_else(|| format!("runtime helper {id:?} has no extern \"C\" symbol"))?;
        // The wire encoding of every slot must be pinned before a single
        // store is emitted. A helper with no specified encoding declines
        // here rather than guessing a tag that only surfaces as a wrong
        // value once someone writes the shim.
        //
        // `helper_wire_arity` is the authority on shape — the SAME function
        // the LLVM lowering reads, so the two backends admit and refuse the
        // same wire forms by construction rather than by coincidence. It
        // reports how many leading slots are fixed and whether the call site
        // may append a tail. A non-variadic helper keeps the exact-arity
        // check it always had: a wider call to it is a caller bug, not a
        // convention. A variadic one accepts any width at or above its fixed
        // slots, because the tail is carried by the argc/args-pointer header
        // rather than by block slots.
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
        // buffer and only the header must fit. This replaces the old
        // total-slot capacity check: counting the tail against the block is
        // what made a seven-argument call unencodable, which is exactly the
        // case the pointer convention exists for.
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
        debug_assert!(
            block_slots <= RUNTIME_HELPER_MAX_ARGS,
            "runtime helper {symbol}: {block_slots} block slots exceed the \
             {RUNTIME_HELPER_MAX_ARGS}-slot block"
        );

        // Field offsets in the 136-byte block.
        const WORDS: i32 = 0;
        const TAGS: i32 = (RUNTIME_HELPER_MAX_ARGS as i32) * 8;
        const ARGC: i32 = TAGS + (RUNTIME_HELPER_MAX_ARGS as i32) * 8;
        const RET: i32 = ARGC + 8;
        const RET_TAG: i32 = RET + 8;
        const THROWN: i32 = RET_TAG + 8;
        const THROWN_TAG: i32 = THROWN + 8;
        const BLOCK_SIZE: u32 = (THROWN_TAG + 8) as u32;
        debug_assert_eq!(BLOCK_SIZE, 136);

        let flags = MemFlags::new();
        let slot = self.fb.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            BLOCK_SIZE,
            3,
        ));
        let block = self.fb.ins().stack_addr(types::I64, slot, 0);

        // Zero the whole block first. The block is a typed root set that a
        // safepoint's stack map covers, so an uninitialised tag is not merely
        // untidy — it is a root the collector would have to guess about.
        // `WIRE_UNDEFINED` is 0, so a raw slot's tag is exactly "no tag"
        // without a separate store.
        let zero = self.fb.ins().iconst(types::I64, 0);
        for off in (0..BLOCK_SIZE as i32).step_by(8) {
            self.fb.ins().store(flags, zero, block, off);
        }

        // Store each argument: its machine word, and its tag when the slot is
        // tagged. A raw slot's tag stays `WIRE_UNDEFINED`, which the shim
        // never reads.
        for (i, (a, kind)) in args.iter().zip(kinds.iter()).enumerate() {
            let v = self
                .value_map
                .get(a)
                .copied()
                .ok_or_else(|| format!("Missing runtime-helper argument {a:?}"))?;
            let vty = self.ty_of(*a)?;
            let w = self.coerce_to(v, vty, types::I64, &format!("runtime helper {symbol}"))?;
            self.fb.ins().store(flags, w, block, WORDS + (i as i32) * 8);
            if *kind == HelperArgKind::Tagged {
                // The tag comes from the argument's own MACHINE type. For the
                // one family this is pinned for, a tagged slot is a scalar
                // value: an integer word or a double. Anything else declines
                // rather than being encoded under a tag it does not have —
                // the same refusal the LLVM backend makes, read off the same
                // MSSA machine type.
                let tag = self.wire_tag_for_arg(*a).ok_or_else(|| {
                    format!(
                        "runtime helper {symbol}: argument {i} is a tagged JS value but its \
                         machine type has no wire tag; falling back to JX-VM bytecode"
                    )
                })?;
                let t = self.fb.ins().iconst(types::I64, tag as i64);
                self.fb.ins().store(flags, t, block, TAGS + (i as i32) * 8);
            }
        }

        // The variadic tail, in its own slot.
        //
        // One flat `2 * tail_len` word allocation: `[words[0..n], tags[0..n]]`.
        // A single pointer is what the wire carries, so the layout has to be
        // derivable from the pointer alone — two separate slots would leave
        // the tag array at an address the shim cannot compute. The slot lives
        // in this frame: it dies with the frame, the shim never stores it, and
        // a safepoint's stack map covers it (below) so a moving collection can
        // find every tagged word in it.
        //
        // An empty tail stores a null pointer rather than a zero-length slot's
        // address: the shim's header check is `argc > 0 ⇒ args_ptr != 0`, and a
        // dangling non-null pointer would make an empty tail look like a
        // malformed one.
        let mut tail_buffer: Option<Value> = None;
        if variadic && tail_len > 0 {
            let slot = self.fb.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (2 * tail_len * 8) as u32,
                3,
            ));
            let buf = self.fb.ins().stack_addr(types::I64, slot, 0);
            for (i, a) in tail.iter().enumerate() {
                let v = self
                    .value_map
                    .get(a)
                    .copied()
                    .ok_or_else(|| format!("Missing runtime-helper argument {a:?}"))?;
                let vty = self.ty_of(*a)?;
                let w = self.coerce_to(v, vty, types::I64, &format!("runtime helper {symbol}"))?;
                let tag = self.wire_tag_for_arg(*a).ok_or_else(|| {
                    format!(
                        "runtime helper {symbol}: tail argument {i} is a tagged JS value but its \
                         machine type has no wire tag; falling back to JX-VM bytecode"
                    )
                })?;
                let t = self.fb.ins().iconst(types::I64, tag as i64);
                self.fb
                    .ins()
                    .store(flags, w, buf, (i as i32) * 8);
                self.fb
                    .ins()
                    .store(flags, t, buf, ((tail_len + i) as i32) * 8);
            }
            tail_buffer = Some(buf);
        }

        // The tail header, in the two slots after the fixed ones. Both are
        // raw machine words: the shim reads them with `arg_word`, which
        // ignores the tag.
        if variadic {
            let tail_argc = self.fb.ins().iconst(types::I64, tail_len as i64);
            self.fb
                .ins()
                .store(flags, tail_argc, block, WORDS + (fixed as i32) * 8);
            let ptr_word = match tail_buffer {
                Some(buf) => buf,
                None => self.fb.ins().iconst(types::I64, 0),
            };
            self.fb
                .ins()
                .store(flags, ptr_word, block, WORDS + ((fixed + 1) as i32) * 8);
        }

        // The block's `argc` is the number of slots it carries, not the call's
        // width: a variadic tail rides in its own buffer, so the block reports
        // the fixed slots plus the header and the shim reads the real arity
        // from the header instead.
        let argc = self.fb.ins().iconst(types::I64, block_slots as i64);
        self.fb.ins().store(flags, argc, block, ARGC);

        // `i64 jx_rt_<name>(ptr)` — declared, never defined here.
        let mut sig = Signature::new(cranelift_codegen::isa::CallConv::SystemV);
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        let fref = self.extern_ref(symbol, sig)?;
        let inst = self.fb.ins().call(fref, &[block]);
        let status = self
            .fb
            .inst_results(inst)
            .first()
            .copied()
            .ok_or_else(|| format!("runtime helper {symbol} returned no status"))?;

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
        let mut entries: Vec<(MValueId, Value)> =
            self.value_map.iter().map(|(k, v)| (*k, *v)).collect();
        entries.push((HELPER_BLOCK_ROOT, block));
        if let Some(buf) = tail_buffer {
            entries.push((HELPER_TAIL_ROOT, buf));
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
        let ret_tag = self.fb.ins().load(types::I64, flags, block, RET_TAG);
        let kwire_object = self.fb.ins().iconst(types::I64, WIRE_OBJECT as i64);
        let is_object = self.fb.ins().icmp(IntCC::Equal, ret_tag, kwire_object);
        let krt_ok = self.fb.ins().iconst(types::I64, JX_RT_OK as i64);
        let is_ok = self.fb.ins().icmp(IntCC::Equal, status, krt_ok);
        let kone_i8 = self.fb.ins().iconst(types::I8, 1);
        let not_object = self.fb.ins().bxor(is_object, kone_i8);
        let take_ok = self.fb.ins().band(is_ok, not_object);

        let ok_block = self.fb.create_block();
        let exit_block = self.fb.create_block();
        self.fb.ins().brif(take_ok, ok_block, &[], exit_block, &[]);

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
        self.fb.switch_to_block(exit_block);
        let krt_thrown = self.fb.ins().iconst(types::I64, JX_RT_THROWN as i64);
        let is_thrown = self.fb.ins().icmp(IntCC::Equal, status, krt_thrown);
        let thrown_block = self.fb.create_block();
        let fallback_block = self.fb.create_block();
        self.fb
            .ins()
            .brif(is_thrown, thrown_block, &[], fallback_block, &[]);

        // Exceptional edge. The producer's record names the MSSA values live
        // at this call — the receiver, the key, the accumulator — and the
        // phase it carries is the exceptional one. When it exists the
        // transfer hands the VM that state; when it does not, the generic
        // trap stays, which is the always-correct fallback.
        self.fb.switch_to_block(thrown_block);
        #[cfg(feature = "llvm-backend")]
        if !self.lower_vm_transfer(inst_id)? {
            self.lower_trap(HELPER_THROWN_TRAP_ID)?;
        }
        #[cfg(not(feature = "llvm-backend"))]
        self.lower_trap(HELPER_THROWN_TRAP_ID)?;

        // Fallback edge. Nothing completed, so there is nothing to carry and
        // no phase to name: the unit traps to the generic path exactly as it
        // always has.
        self.fb.switch_to_block(fallback_block);
        self.lower_trap(HELPER_THROWN_TRAP_ID)?;

        // Success path LAST, so the builder is left positioned here and the
        // instructions that follow the call in the same MSSA block continue
        // down the ok path. Positioning the ok path first would strand them
        // after the exit block's trap, which is invalid IR.
        self.fb.switch_to_block(ok_block);
        self.emit_block.insert(mssa_block, ok_block);
        if ret != MType::Void {
            // A root handle is a machine word (an index into the active
            // scope's table), so it lowers exactly like any other i64; the
            // tag check above is what keeps it from being confused with a
            // scalar or with a bare object index.
            let w = self.fb.ins().load(types::I64, flags, block, RET);
            let v = self.word_to_mtype(w, ret, &format!("runtime helper {symbol} result"))?;
            self.value_map.insert(MValueId(inst_id.0), v);
            self.record(MValueId(inst_id.0), ret);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Value helpers
    // -----------------------------------------------------------------------

    /// Record a produced value under both type maps.
    ///
    /// Every producer goes through here so the two maps can never disagree:
    /// `ty_map` answers "what Cranelift type is this", `mty_map` answers "what
    /// machine type was it produced as", and only the second can tell a boxed
    /// pointer from an integer word (see the field's doc comment).
    fn record(&mut self, id: MValueId, ty: MType) {
        self.ty_map.insert(id, mtype_to_type(ty));
        self.mty_map.insert(id, ty);
    }

    /// The machine type an MSSA value was produced with.
    fn mty_of(&self, id: MValueId) -> Result<MType, String> {
        self.mty_map
            .get(&id)
            .copied()
            .ok_or_else(|| format!("Missing machine type for value {id:?}"))
    }

    /// The Cranelift type recorded for an MSSA value.
    fn ty_of(&self, id: MValueId) -> Result<types::Type, String> {
        self.ty_map
            .get(&id)
            .copied()
            .ok_or_else(|| format!("Missing type for value {id:?}"))
    }

    fn get_int_value(&self, id: MValueId) -> Result<Value, String> {
        let v = self
            .value_map
            .get(&id)
            .copied()
            .ok_or_else(|| format!("Missing int value: {id:?}"))?;
        let ty = self.ty_of(id)?;
        if ty.is_int() {
            Ok(v)
        } else {
            Err(format!("Wrong type for int value: {id:?} ({ty})"))
        }
    }

    fn get_float_value(&self, id: MValueId) -> Result<Value, String> {
        let v = self
            .value_map
            .get(&id)
            .copied()
            .ok_or_else(|| format!("Missing float value: {id:?}"))?;
        let ty = self.ty_of(id)?;
        if ty.is_float() {
            Ok(v)
        } else {
            Err(format!("Wrong type for float value: {id:?} ({ty})"))
        }
    }

    /// A value usable as an address. Cranelift addresses are plain integers
    /// and its verifier only checks pointer width, so any integer value will
    /// do — the type map says which one it is.
    fn ptr_value(&self, id: MValueId) -> Result<Value, String> {
        self.get_int_value(id)
    }
}

/// Mask an integer to a Cranelift type's unsigned range, so `iconst` passes
/// the verifier's `iconst_bounds` check for narrow types.
fn mask_to_type(v: i64, ty: types::Type) -> i64 {
    match ty.bits() {
        8 => v as u8 as i64,
        16 => v as u16 as i64,
        32 => v as u32 as i64,
        _ => v,
    }
}

/// True for the ops that end a block.
///
/// `Guard` and `HelperCall` are NOT in this set even though both end their
/// current block with a branch: each continues in a fresh block, so the MSSA
/// block they belong to still needs a terminator of its own.
fn is_terminator(op: &MOp) -> bool {
    matches!(
        op,
        MOp::Ret { .. }
            | MOp::Jump { .. }
            | MOp::Br { .. }
            | MOp::Switch { .. }
            | MOp::Throw { .. }
            | MOp::TryEnter { .. }
            | MOp::Unreachable
            | MOp::Trap { .. }
            | MOp::Deopt { .. }
    )
}
