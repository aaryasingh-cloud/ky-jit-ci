//! Bytecode → PC-SSA construction for the JX-Metal path (BASELINE M3).
//!
//! JX-Metal consumes a [`PcssaFunctionView`]. Until now the only producer of
//! that view was the AST→SSA front end (`lower::ast_to_ssa` →
//! `bin/jx::llvm_entry::view`). This module is the second, independent
//! producer: it takes the **VM's own [`BytecodeModule`]** — the artifact the
//! JX-VM actually executes — and builds a verified PC-SSA view from it, so the
//! native path and the generic path become two consumers of one bytecode
//! artifact instead of two compilations of one source.
//!
//! # Construction contract
//!
//! 1. **The VM verifier runs first.** [`crate::vm::verify::verify_module`] is
//!    the gate. Unverified bytecode is never trusted as PC-SSA input, so a
//!    malformed module is rejected before a single SSA node exists.
//! 2. **One PC-SSA block per bytecode block, split at throwing sites.** A
//!    bytecode block becomes a chain of PC-SSA blocks; a new block starts
//!    after every instruction that may throw *and* is covered by a handler.
//!    The split is what makes an exceptional edge precise: the throwing
//!    instruction is the last instruction of its block, so every definition
//!    visible on that edge genuinely precedes the throw (pc_ssa.md §4.3,
//!    Review Feedback §1). It also places a throwing instruction's *result*
//!    definition in the continuation block, which models "an assignment
//!    completes only if the instruction does not throw" — exactly the VM's
//!    register semantics.
//! 3. **Every opcode becomes a semantic op.** [`PcssaOp`] has no JS-level
//!    vocabulary, so each instruction lowers to
//!    [`PcssaOp::Other`] carrying a stable [`opcode_tag`] and its operand
//!    `ValueId`s. `Other` is the documented semantic-op carrier and lowers to
//!    the `MOp::Box` boundary — never a panic, never a guess.
//! 4. **Raw ops are never emitted.** `RawLoad`/`RawStore`/`Gep`/`Alloc` (and
//!    the machine-level `Bin`/`ICmp`/`Convert`/`Call` forms) require facts
//!    the bytecode level does not have: a bytecode register is a *tagged JS
//!    value*, not a proven `f64`/`i64`/pointer. Emitting one would be an
//!    unsound rewrite (BASELINE finding F3: a valid-looking lowering is not a
//!    valid rewrite). [`raw_op_count`] is the audit hook for that rule.
//! 5. **The result is verified, not assumed.** Every view is run through
//!    [`verify_structural`] (six checks, CORRECTIONS C and G) and
//!    [`verify_dominance`] (edge-aware, CORRECTION A) before it is returned.
//!    A construction that cannot be verified is a construction error, not a
//!    warning.
//!
//! # Deliberate limitations (recorded, not hidden)
//!
//! * `Ret`, `Break` and `Continue` are modelled as their natural terminators
//!   (`Return`/`Jump`) **without** handler-transfer edges. In the VM those
//!   completions run covering `finally` blocks (`vm::exceptions::
//!   plan_unwind`); modelling that needs `EdgeKind::Unwind`/`Finally` edges
//!   with a resume point per terminator, which is a separate feature. The
//!   affected program points are recorded in
//!   [`LoweredBytecodeFunction::finally_terminators`] so an admission gate can
//!   decline them instead of silently mis-lowering them.
//! * Unreachable bytecode blocks are dropped (dead code). They are listed in
//!   [`LoweredBytecodeFunction::skipped_blocks`].
//! * Constant payloads (notably strings, which [`ConstImm`] cannot express)
//!   ride beside the view in [`LoweredBytecodeFunction::const_payloads`],
//!   because [`PcssaFunctionView`] has no slot for them.
//!
//! # Determinism
//!
//! Same module → byte-identical view. Block, edge, value and instruction ids
//! are allocated in one deterministic walk; every map in the view is a
//! `BTreeMap`.

use std::collections::{BTreeMap, HashMap};

use crate::backend::mssa::{BinOp, CmpOp, MType, PcssaFunctionView, PcssaInst, PcssaOp, ShiftOp};
use crate::ir::pcssa::ids::{BlockId, EdgeId, InstId, ParamId, ValueId};
use crate::ir::pcssa::{
    verify_dominance, verify_structural, Cfg, EffectSummary, EdgeKind, EdgeOrigin, LocationSet,
    Phi, SsaBuilder, Terminator, TransferPhase, ValueDefinition, VarId,
};
use crate::vm::bytecode::{
    Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc,
};
use crate::vm::opcodes::{BlockId as VmBlockId, ConstIdx, FuncIdx, Instr, Opcode, Reg};
use crate::vm::verify::verify_module;

/// The machine type of every value at this boundary.
///
/// A bytecode register holds a *tagged JS value*. Nothing here proves an
/// unboxed representation, so every value — instruction results, φ results,
/// parameters — is `Ptr`. This is also why no view produced by this module is
/// ever scalar-ABI admissible: `ret_ty` and every parameter type are `Ptr`,
/// so the dispatcher's `abi_sig` is `None` and the unit declines to JX-VM
/// bytecode instead of running unproven native code.
const BOUNDARY_TY: MType = MType::Ptr;

/// How an instruction completes (pc_ssa.md §6 effect model, bytecode view).
///
/// Carried beside the view because [`PcssaFunctionView`] has no completion
/// field; the terminator variants already encode the structural half.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionKind {
    /// Ordinary completion; control falls through.
    Normal,
    /// May produce an abrupt completion by throwing.
    MayThrow,
    /// Returns from the function.
    Return,
    /// Abrupt `break` completion (runs covering `finally` blocks).
    Break,
    /// Abrupt `continue` completion (runs covering `finally` blocks).
    Continue,
    /// Suspends the function (generator `yield` / `await`).
    Suspend,
    /// Unconditionally throws.
    Throw,
}

/// One bytecode function lowered to a verified PC-SSA view, plus the
/// side-tables the view's shape cannot carry.
#[derive(Debug, Clone)]
pub struct LoweredBytecodeFunction {
    /// Index of the source function in [`BytecodeModule::functions`].
    pub func_idx: u32,
    /// The verified PC-SSA view (the JX-Metal input).
    pub view: PcssaFunctionView,
    /// Effect summary per PC-SSA instruction, derived from the opcode's
    /// `may_allocate` / `may_call` / `may_throw` / `is_safepoint` predicates.
    pub effects: BTreeMap<InstId, EffectSummary>,
    /// Completion kind per PC-SSA instruction.
    pub completion: BTreeMap<InstId, CompletionKind>,
    /// PC-SSA instruction → the bytecode `Pc` it was lowered from.
    pub bytecode_pc: BTreeMap<InstId, Pc>,
    /// PC-SSA instruction → flat bytecode index (the `src_map` key).
    pub flat_index: BTreeMap<InstId, u32>,
    /// PC-SSA instruction → the opcode it was lowered from.
    pub semantic_ops: BTreeMap<InstId, Opcode>,
    /// Constant payloads for `Const`/`Str` instructions. [`ConstImm`] cannot
    /// express a string, so the payload rides beside the view.
    pub const_payloads: BTreeMap<InstId, Constant>,
    /// Exceptional edges as `(edge, throwing instruction, handler block)`.
    pub exceptional_edges: Vec<(EdgeId, InstId, BlockId)>,
    /// Bytecode PCs of `Ret`/`Break`/`Continue` terminators covered by a
    /// handler: the `finally`-on-abrupt-completion path is *not* modelled as
    /// CFG edges (see the module docs). An admission gate must decline these.
    pub finally_terminators: Vec<Pc>,
    /// Bytecode blocks dropped as unreachable.
    pub skipped_blocks: Vec<u32>,
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Lower one function of `module` to a verified PC-SSA view.
///
/// Runs [`verify_module`] first: an unverified module is rejected outright.
/// The function index is range-checked before that only so a caller asking for
/// a function that does not exist gets that answer instead of a verification
/// error about some other function — it trusts nothing either way.
pub fn build_view(
    module: &BytecodeModule,
    func_idx: u32,
) -> Result<LoweredBytecodeFunction, String> {
    let f = module
        .functions
        .get(func_idx as usize)
        .ok_or_else(|| {
            format!(
                "function index {func_idx} out of range (module has {} function(s))",
                module.functions.len()
            )
        })?;
    verify_module_gate(module)?;
    let lowered = build_function(f, func_idx)?;
    verify_exact_bytecode_provenance(module, &lowered)?;
    Ok(lowered)
}

/// Lower every function of `module`, in module order.
pub fn build_all_views(module: &BytecodeModule) -> Result<Vec<LoweredBytecodeFunction>, String> {
    verify_module_gate(module)?;
    let mut out = Vec::with_capacity(module.functions.len());
    for (i, f) in module.functions.iter().enumerate() {
        let lowered = build_function(f, i as u32)?;
        verify_exact_bytecode_provenance(module, &lowered)?;
        out.push(lowered);
    }
    Ok(out)
}

/// Re-run the independent verifier pipeline over an already-built view.
///
/// The construction runs this itself before returning; exposing it lets the
/// Metal admission path (and the tests) check a view that travelled through
/// a cache or a side channel.
pub fn verify_lowered(f: &LoweredBytecodeFunction) -> Result<(), String> {
    let defs: Vec<(ValueId, ValueDefinition)> =
        f.view.value_defs.iter().map(|(&v, &d)| (v, d)).collect();
    let phis: HashMap<_, _> = phis_by_id(&f.view);
    // F34: retain the exact exceptional origin when rebuilding the CFG.
    // Treating these as ordinary block-exit edges would silently weaken
    // exception-path dominance and phi availability checks.
    let cfg = cfg_of(f)?;
    verify_structural(&cfg, &defs, &phis).map_err(|e| e.to_string())?;
    let defs_map: HashMap<ValueId, ValueDefinition> = defs.iter().copied().collect();
    // `inst_uses` is rebuilt from the view's operand lists: every instruction
    // that is not in the map is skipped by the dominance verifier, so an
    // empty map would silently check nothing.
    let inst_uses = inst_uses_of(&f.view);
    verify_dominance(&cfg, &defs_map, &phis, &inst_uses).map_err(|e| e.to_string())
}

/// F39 prerequisite: every machine-transfer site needs a real bytecode PC,
/// not `entry_pc + InstId`. The latter is wrong after CFG blocks/splits and
/// would restart on a different instruction, potentially replaying effects.
/// Check the source PC, opcode and flat-index mapping against the *verified*
/// module before giving the view to JX-Metal. This does not admit a native
/// continuation: machine live registers/roots and effect phase still require
/// independent StateMap verification.
pub fn verify_exact_bytecode_provenance(
    module: &BytecodeModule,
    lowered: &LoweredBytecodeFunction,
) -> Result<(), String> {
    let function = module.functions.get(lowered.func_idx as usize)
        .ok_or_else(|| format!("F39 provenance: function {} does not exist", lowered.func_idx))?;
    if lowered.bytecode_pc.len() != lowered.view.insts.len()
        || lowered.semantic_ops.len() != lowered.view.insts.len()
        || lowered.flat_index.len() != lowered.view.insts.len()
    {
        return Err("F39 provenance: incomplete per-instruction source StateMap".into());
    }
    let mut visited = std::collections::HashSet::new();
    for id in lowered.view.insts.keys() {
        let pc = *lowered.bytecode_pc.get(id)
            .ok_or_else(|| format!("F39 provenance: {id:?} has no bytecode PC"))?;
        let actual = function.instr_at(pc)
            .ok_or_else(|| format!("F39 provenance: {id:?} references an invalid PC {pc:?}"))?;
        if lowered.semantic_ops.get(id) != Some(&actual.opcode()) {
            return Err(format!("F39 provenance: opcode at {pc:?} changed for {id:?}"));
        }
        if lowered.flat_index.get(id).copied() != function.flat_index(pc) {
            return Err(format!("F39 provenance: incorrect flat index at {pc:?} for {id:?}"));
        }
        if !visited.insert(pc.to_u64()) {
            return Err(format!("F39 provenance: multiple instructions claim bytecode PC {pc:?}"));
        }
    }
    Ok(())
}

/// Number of raw (fact-requiring) ops in `view`.
///
/// The bytecode level has no facts, so this must always be `0` for a view
/// produced by this module. It is the executable form of construction rule 4.
pub fn raw_op_count(view: &PcssaFunctionView) -> usize {
    view.insts
        .values()
        .filter(|i| {
            matches!(
                i.op,
                PcssaOp::RawLoad { .. }
                    | PcssaOp::RawStore { .. }
                    | PcssaOp::Gep { .. }
                    | PcssaOp::Alloc { .. }
                    | PcssaOp::Bin { .. }
                    | PcssaOp::FDiv { .. }
                    | PcssaOp::Shift { .. }
                    | PcssaOp::ICmp { .. }
                    | PcssaOp::FCmp { .. }
                    | PcssaOp::Convert { .. }
                    | PcssaOp::Call { .. }
                    | PcssaOp::DirectCall { .. }
                    | PcssaOp::HelperCall { .. }
                    | PcssaOp::Guard { .. }
                    | PcssaOp::Trap { .. }
            )
        })
        .count()
}

/// Number of semantic (`Other`) ops in `view` — the expected shape of every
/// instruction this module lowers.
pub fn semantic_op_count(view: &PcssaFunctionView) -> usize {
    view.insts
        .values()
        .filter(|i| matches!(i.op, PcssaOp::Other { .. }))
        .count()
}

// ---------------------------------------------------------------------------
// The gate
// ---------------------------------------------------------------------------

fn verify_module_gate(module: &BytecodeModule) -> Result<(), String> {
    verify_module(module).map_err(|errs| {
        format!(
            "bytecode module failed VM verification ({} error(s)): {}",
            errs.len(),
            errs.iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; ")
        )
    })
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

fn build_function(f: &BytecodeFunction, func_idx: u32) -> Result<LoweredBytecodeFunction, String> {
    let ctx = format!("function `{}` (#{func_idx})", f.name);
    if f.blocks.is_empty() {
        // `verify_module` rejects this too; the guard keeps the indexing below
        // total instead of panicking on a module that reached us another way.
        return Err(format!("{ctx}: function has no basic blocks"));
    }

    // ---- 0. which bytecode blocks the CFG can actually reach ----------------
    // Reachability is derived from exactly the edge set this construction
    // emits (terminator targets, `Jcc` fallthrough, and handler targets of
    // covered throwing instructions), so a reachable block always has at
    // least one predecessor and never trips the verifier's
    // `PhiWithoutPredecessors` check.
    let reachable = bytecode_reachable(f);
    let skipped_blocks: Vec<u32> = (0..f.blocks.len() as u32)
        .filter(|&b| !reachable[b as usize])
        .collect();

    // ---- 1. the split plan: how many PC-SSA blocks each bytecode block gets -
    let split_count = split_plan(f, &reachable);
    let mut first_split: Vec<BlockId> = vec![BlockId(0); f.blocks.len()];
    let mut total_blocks = 0u32;
    for bi in 0..f.blocks.len() {
        first_split[bi] = BlockId(total_blocks);
        total_blocks += split_count[bi];
    }

    let mut cfg = Cfg::new();
    for _ in 0..total_blocks {
        cfg.add_block();
    }
    // `compute_dominators` pins the entry at `BlockId(0)`; the first split of
    // bytecode block 0 is allocated first, so the pin holds by construction.
    let entry = BlockId(0);
    debug_assert_eq!(first_split[0], entry);

    // ---- 2. registers → SSA variables --------------------------------------
    // One SSA variable per bytecode register. The builder must exist before
    // `new_var` can be called, and the CFG must exist before the builder, so
    // the table is filled in one pass right after the builder is created.
    let mut vars: Vec<VarId> = Vec::with_capacity(f.register_count as usize);
    let mut b = SsaBuilder::new(&mut cfg, entry);
    for _ in 0..f.register_count {
        vars.push(b.new_var());
    }

    // Entry definitions. Parameters are the parameter value; every *other*
    // register that is read anywhere starts as the VM's frame-initialisation
    // `undefined` (the interpreter fills the register file with
    // `Value::Undefined`). A register that is never read needs no definition
    // at all, which keeps the entry block small for wide register files.
    let read_regs = registers_read(f, &reachable);
    let mut params: Vec<(ValueId, MType)> = Vec::with_capacity(f.param_count as usize);
    for r in 0..f.register_count {
        let var = vars[r as usize];
        if r < f.param_count {
            params.push((b.entry_param(var, ParamId(r)), BOUNDARY_TY));
        } else if read_regs.contains(&r) {
            b.entry_undefined(var);
        }
    }

    // ---- 3. the walk --------------------------------------------------------
    let mut insts: BTreeMap<InstId, PcssaInst> = BTreeMap::new();
    let mut inst_uses: HashMap<InstId, Vec<ValueId>> = HashMap::new();
    let mut effects: BTreeMap<InstId, EffectSummary> = BTreeMap::new();
    let mut completion: BTreeMap<InstId, CompletionKind> = BTreeMap::new();
    let mut bytecode_pc: BTreeMap<InstId, Pc> = BTreeMap::new();
    let mut flat_index: BTreeMap<InstId, u32> = BTreeMap::new();
    let mut semantic_ops: BTreeMap<InstId, Opcode> = BTreeMap::new();
    let mut const_payloads: BTreeMap<InstId, Constant> = BTreeMap::new();
    let mut exceptional: Vec<(EdgeId, InstId, BlockId)> = Vec::new();
    let mut finally_terminators: Vec<Pc> = Vec::new();

    // Edges are collected here and added only after every block is filled:
    // `SsaBuilder::link` asserts its source is filled, and `Cfg::add_edge`
    // rejects an edge into an already-sealed target.
    let mut pending_normal: Vec<(BlockId, BlockId)> = Vec::new();
    let mut pending_exceptional: Vec<(BlockId, InstId, BlockId)> = Vec::new();

    for bi in 0..f.blocks.len() {
        if !reachable[bi] {
            continue;
        }
        let block = &f.blocks[bi];
        let mut cur = first_split[bi];
        let mut splits_taken = 0u32;

        for oi in 0..block.instrs.len() {
            let ins = &block.instrs[oi];
            if ins.opcode().is_terminator() {
                break; // the VM verifier guarantees it is the last instruction
            }
            let pc = Pc::new(bi as VmBlockId, oi as u32);
            let op = ins.opcode();
            let handler = if op.may_throw() { handler_at(f, pc) } else { None };

            // Operands are read in `cur` — the block that actually executes
            // them, which is the block *before* any split this instruction
            // causes.
            let mut operands: Vec<ValueId> = Vec::with_capacity(ins.uses().len());
            for r in ins.uses() {
                operands.push(b.read_variable(vars[r as usize], cur));
            }

            let inst = b.fresh_inst();
            let result = b.register_instruction(cur, inst);
            insts.insert(
                inst,
                PcssaInst {
                    id: inst,
                    op: PcssaOp::Other {
                        tag: opcode_tag(op),
                        operands: operands.clone(),
                    },
                    ty: BOUNDARY_TY,
                },
            );
            inst_uses.insert(inst, operands);
            effects.insert(inst, effect_summary(op));
            completion.insert(inst, completion_kind(op));
            bytecode_pc.insert(inst, pc);
            flat_index.insert(inst, f.flat_index(pc).unwrap_or(u32::MAX));
            semantic_ops.insert(inst, op);
            if let Some(c) = const_payload(ins, f) {
                const_payloads.insert(inst, c);
            }

            // A throwing instruction with a handler ends its block: the split
            // is what makes the exceptional edge precise, and it puts this
            // instruction's *result* in the continuation block so the handler
            // never observes a value the thrower never produced.
            let cont = if handler.is_some() {
                splits_taken += 1;
                let next = BlockId(first_split[bi].0 + splits_taken);
                // The block that just executed the throwing instruction ends
                // here: `SsaBuilder::link` requires its source to be filled,
                // and a block with no terminator would also fail the
                // structural verifier's `check_cfg_consistency`.
                b.fill(cur, Terminator::Jump { target: next });
                pending_normal.push((cur, next));
                next
            } else {
                cur
            };
            if let Some(&dst) = ins.defs().first() {
                b.write_variable(vars[dst as usize], cont, result);
            }
            if let Some(h) = handler {
                pending_exceptional.push((cur, inst, first_split[h.handler.block as usize]));
            }
            cur = cont;
        }

        // ---- terminator -----------------------------------------------------
        let last_oi = block.instrs.len().saturating_sub(1);
        let tpc = Pc::new(bi as VmBlockId, last_oi as u32);
        match block.instrs.last() {
            Some(Instr::Jmp { target }) => {
                let t = split_target(&first_split, *target, &ctx)?;
                b.fill(cur, Terminator::Jump { target: t });
                pending_normal.push((cur, t));
            }
            Some(Instr::Jcc { cond, target }) => {
                let c = b.read_variable(vars[*cond as usize], cur);
                let t = split_target(&first_split, *target, &ctx)?;
                // `Jcc` falls through to the next block in layout order; the
                // VM verifier already proved that block exists.
                let e = *bi
                    .checked_add(1)
                    .and_then(|n| first_split.get(n))
                    .ok_or_else(|| {
                        format!("{ctx}: `Jcc` in the last block falls through into nowhere")
                    })?;
                b.fill(cur, Terminator::CondBranch { cond: c, then: t, r#else: e });
                pending_normal.push((cur, t));
                pending_normal.push((cur, e));
            }
            Some(Instr::Ret { val }) => {
                let v = b.read_variable(vars[*val as usize], cur);
                b.fill(cur, Terminator::Return { value: Some(v) });
                if handler_at(f, tpc).is_some() {
                    // A `return` runs covering `finally` blocks in the VM.
                    finally_terminators.push(tpc);
                }
            }
            Some(Instr::Throw { val }) => {
                // Modelled as a real instruction (so the thrown value is a
                // dominance-checked operand and the exceptional edge has a
                // CORRECTION-A `Instruction` origin) followed by
                // `Unreachable`: a throw has no normal successor.
                let v = b.read_variable(vars[*val as usize], cur);
                let inst = b.fresh_inst();
                let _result = b.register_instruction(cur, inst);
                insts.insert(
                    inst,
                    PcssaInst {
                        id: inst,
                        op: PcssaOp::Other {
                            tag: opcode_tag(Opcode::Throw),
                            operands: vec![v],
                        },
                        ty: BOUNDARY_TY,
                    },
                );
                inst_uses.insert(inst, vec![v]);
                effects.insert(inst, effect_summary(Opcode::Throw));
                completion.insert(inst, CompletionKind::Throw);
                bytecode_pc.insert(inst, tpc);
                flat_index.insert(inst, f.flat_index(tpc).unwrap_or(u32::MAX));
                semantic_ops.insert(inst, Opcode::Throw);
                b.fill(cur, Terminator::Unreachable);
                if let Some(h) = handler_at(f, tpc) {
                    pending_exceptional.push((cur, inst, first_split[h.handler.block as usize]));
                }
            }
            Some(Instr::LoopPoll { target })
            | Some(Instr::Break { target })
            | Some(Instr::Continue { target }) => {
                let t = split_target(&first_split, *target, &ctx)?;
                b.fill(cur, Terminator::Jump { target: t });
                pending_normal.push((cur, t));
                if !matches!(block.instrs.last(), Some(Instr::LoopPoll { .. }))
                    && handler_at(f, tpc).is_some()
                {
                    // `break`/`continue` run covering `finally` blocks.
                    finally_terminators.push(tpc);
                }
            }
            _ => {
                return Err(format!(
                    "{ctx}: block {bi} does not end with a terminator \
                     (the VM verifier should have rejected this module)"
                ))
            }
        }
    }

    // ---- 4. edges, then sealing --------------------------------------------
    for (src, tgt) in pending_normal {
        b.link(src, tgt, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .map_err(|e| format!("{ctx}: normal edge {src:?} → {tgt:?}: {e:?}"))?;
    }
    for (src, inst, tgt) in pending_exceptional {
        let e = b
            .link(
                src,
                tgt,
                EdgeKind::Exceptional,
                EdgeOrigin::Instruction {
                    inst,
                    phase: TransferPhase::ExceptionalCompletion,
                },
            )
            .map_err(|e| format!("{ctx}: exceptional edge {src:?} → {tgt:?}: {e:?}"))?;
        exceptional.push((e, inst, tgt));
    }
    b.seal_all();

    // ---- 5. collect the view ------------------------------------------------
    let phis: HashMap<_, _> = b.phis().clone();
    let mut blocks: BTreeMap<BlockId, Vec<InstId>> = BTreeMap::new();
    let mut terminators: BTreeMap<BlockId, Terminator> = BTreeMap::new();
    for raw in 0..b.cfg().block_count() {
        let bid = BlockId(raw);
        let blk = b.cfg().block(bid);
        blocks.insert(bid, blk.instructions.clone());
        if let Some(t) = &blk.terminator {
            terminators.insert(bid, t.clone());
        }
    }
    let mut edges: BTreeMap<EdgeId, (BlockId, BlockId)> = BTreeMap::new();
    for (e, ed) in b.cfg().live_edges() {
        edges.insert(e, (ed.source, ed.target));
    }
    let value_defs: BTreeMap<ValueId, ValueDefinition> =
        b.value_defs().iter().map(|(&v, &d)| (v, d)).collect();
    drop(b);

    // Check 5 (`check_cfg_consistency`) requires the block predecessor and
    // successor lists to mirror the live-edge table; `SsaBuilder::link` does
    // not maintain them (the same gap `pcssa::gate` mirrors by hand).
    mirror_edges(&mut cfg);

    let view = PcssaFunctionView {
        entry,
        ret_ty: BOUNDARY_TY,
        blocks,
        insts,
        phis: phis_by_block(&phis),
        terminators,
        value_defs,
        params,
        constants: BTreeMap::new(),
        edges,
    };

    let lowered = LoweredBytecodeFunction {
        func_idx,
        view,
        effects,
        completion,
        bytecode_pc,
        flat_index,
        semantic_ops,
        const_payloads,
        exceptional_edges: exceptional,
        finally_terminators,
        skipped_blocks,
    };

    // ---- 6. verify before handing the view to anyone ------------------------
    verify_lowered(&lowered)?;
    Ok(lowered)
}

// ---------------------------------------------------------------------------
// Bytecode-level analyses
// ---------------------------------------------------------------------------

/// Blocks the emitted CFG can reach: block 0, every terminator target, every
/// `Jcc` fallthrough, and every handler block targeted by a covered throwing
/// instruction. Exactly the edge set the construction emits.
fn bytecode_reachable(f: &BytecodeFunction) -> Vec<bool> {
    let n = f.blocks.len();
    let mut reach = vec![false; n];
    if n == 0 {
        return reach;
    }
    reach[0] = true;
    let mut work = vec![0u32];
    while let Some(bi) = work.pop() {
        let block = &f.blocks[bi as usize];
        for oi in 0..block.instrs.len() {
            let ins = &block.instrs[oi];
            if ins.opcode().is_terminator() {
                break;
            }
            if ins.opcode().may_throw() {
                if let Some(h) = handler_at(f, Pc::new(bi as VmBlockId, oi as u32)) {
                    mark(&mut reach, &mut work, h.handler.block);
                }
            }
        }
        let last_oi = block.instrs.len().saturating_sub(1) as u32;
        let tpc = Pc::new(bi as VmBlockId, last_oi);
        match block.instrs.last() {
            Some(Instr::Jmp { target })
            | Some(Instr::LoopPoll { target })
            | Some(Instr::Break { target })
            | Some(Instr::Continue { target }) => mark(&mut reach, &mut work, *target),
            Some(Instr::Jcc { target, .. }) => {
                mark(&mut reach, &mut work, *target);
                mark(&mut reach, &mut work, bi + 1); // fallthrough
            }
            Some(Instr::Throw { .. }) => {
                if let Some(h) = handler_at(f, tpc) {
                    mark(&mut reach, &mut work, h.handler.block);
                }
            }
            _ => {}
        }
    }
    reach
}

fn mark(reach: &mut [bool], work: &mut Vec<u32>, bi: u32) {
    if let Some(slot) = reach.get_mut(bi as usize) {
        if !*slot {
            *slot = true;
            work.push(bi);
        }
    }
}

/// PC-SSA block count per bytecode block: one, plus one per covered throwing
/// instruction.
fn split_plan(f: &BytecodeFunction, reachable: &[bool]) -> Vec<u32> {
    let mut plan = vec![0u32; f.blocks.len()];
    for (bi, block) in f.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        let mut n = 1u32;
        for oi in 0..block.instrs.len() {
            let ins = &block.instrs[oi];
            if ins.opcode().is_terminator() {
                break;
            }
            if ins.opcode().may_throw()
                && handler_at(f, Pc::new(bi as VmBlockId, oi as u32)).is_some()
            {
                n += 1;
            }
        }
        plan[bi] = n;
    }
    plan
}

/// Registers read anywhere in the reachable blocks (terminators included).
/// Only these need an entry definition.
fn registers_read(f: &BytecodeFunction, reachable: &[bool]) -> std::collections::BTreeSet<Reg> {
    let mut set = std::collections::BTreeSet::new();
    for (bi, block) in f.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        for ins in &block.instrs {
            for r in ins.uses() {
                set.insert(r);
            }
        }
    }
    set
}

/// The innermost handler covering `pc`, matching `Interpreter::unwind`.
fn handler_at(f: &BytecodeFunction, pc: Pc) -> Option<Handler> {
    crate::vm::exceptions::find_handler(&f.handlers, pc)
}

/// The first PC-SSA block of bytecode block `target`.
fn split_target(
    first_split: &[BlockId],
    target: VmBlockId,
    ctx: &str,
) -> Result<BlockId, String> {
    first_split
        .get(target as usize)
        .copied()
        .ok_or_else(|| format!("{ctx}: branch target block {target} is out of range"))
}

/// The constant payload of a `Const`/`Str` instruction, if any.
fn const_payload(ins: &Instr, f: &BytecodeFunction) -> Option<Constant> {
    let k = match ins {
        Instr::Const { k, .. } | Instr::Str { k, .. } => *k,
        _ => return None,
    };
    f.constants.get(k as usize).cloned()
}

// ---------------------------------------------------------------------------
// Effects and completions
// ---------------------------------------------------------------------------

/// The effect summary implied by an opcode's own predicates.
///
/// Conservative by construction: reads and writes are `top` for anything that
/// is not a pure value producer, because the bytecode level carries no
/// location facts. A pass that *removes* an effect must prove it can; this
/// table only ever claims what the opcode itself declares.
fn effect_summary(op: Opcode) -> EffectSummary {
    let pure = matches!(
        op,
        Opcode::Const
            | Opcode::Mov
            | Opcode::Undef
            | Opcode::Null
            | Opcode::Bool
            | Opcode::Tdz
    );
    let mut e = EffectSummary::pure();
    if !pure {
        e.reads = LocationSet::top();
        e.writes = LocationSet::top();
    }
    e.may_throw = op.may_throw();
    e.may_allocate = op.may_allocate();
    e.may_call_user_code = op.may_call();
    // A bytecode call site may reach user code, a host builtin, or both, and
    // either can re-enter this frame; the level carries no callee summary.
    e.may_call_host = op.may_call();
    e.may_reenter = op.may_call();
    e.may_safepoint = op.is_safepoint() || op.may_allocate();
    e.may_suspend = matches!(op, Opcode::Yield | Opcode::YieldStar | Opcode::Await);
    e
}

fn completion_kind(op: Opcode) -> CompletionKind {
    match op {
        Opcode::Ret => CompletionKind::Return,
        Opcode::Break => CompletionKind::Break,
        Opcode::Continue => CompletionKind::Continue,
        Opcode::Throw => CompletionKind::Throw,
        Opcode::Yield | Opcode::YieldStar | Opcode::Await => CompletionKind::Suspend,
        _ if op.may_throw() => CompletionKind::MayThrow,
        _ => CompletionKind::Normal,
    }
}

// ---------------------------------------------------------------------------
// Stable opcode tags
// ---------------------------------------------------------------------------

/// The stable tag carried by [`PcssaOp::Other`] for `op`.
///
/// An exhaustive match, not `op as u32`: adding an opcode to the VM then fails
/// to compile here instead of silently shifting every tag (the tags end up in
/// serialized views, so a silent shift would invalidate artifacts). Tags are
/// declaration-order-stable and unique per opcode.
pub fn opcode_tag(op: Opcode) -> u32 {
    match op {
        Opcode::Const => 1,
        Opcode::Mov => 2,
        Opcode::Undef => 3,
        Opcode::Null => 4,
        Opcode::Bool => 5,
        Opcode::Str => 6,
        Opcode::Tdz => 7,
        Opcode::CheckTDZ => 8,
        Opcode::ToBoolean => 9,
        Opcode::ToNumber => 10,
        Opcode::TypeOf => 11,
        Opcode::RefError => 12,
        Opcode::Add => 13,
        Opcode::Sub => 14,
        Opcode::Mul => 15,
        Opcode::Div => 16,
        Opcode::Mod => 17,
        Opcode::Neg => 18,
        Opcode::Not => 19,
        Opcode::BitNot => 20,
        Opcode::BitAnd => 21,
        Opcode::BitOr => 22,
        Opcode::BitXor => 23,
        Opcode::Shl => 24,
        Opcode::Shr => 25,
        Opcode::UShr => 26,
        Opcode::Pow => 27,
        Opcode::Eq => 28,
        Opcode::Ne => 29,
        Opcode::StrictEq => 30,
        Opcode::StrictNe => 31,
        Opcode::Lt => 32,
        Opcode::Le => 33,
        Opcode::Gt => 34,
        Opcode::Ge => 35,
        Opcode::Jmp => 36,
        Opcode::Jcc => 37,
        Opcode::Ret => 38,
        Opcode::LoopPoll => 39,
        Opcode::Break => 40,
        Opcode::Continue => 41,
        Opcode::Closure => 42,
        Opcode::Call => 43,
        Opcode::CallThis => 44,
        Opcode::Throw => 45,
        Opcode::Catch => 46,
        Opcode::NewObject => 47,
        Opcode::GetProp => 48,
        Opcode::SetProp => 49,
        Opcode::DefineField => 50,
        Opcode::DelProp => 51,
        Opcode::HasProp => 52,
        Opcode::GetProto => 53,
        Opcode::SetProto => 54,
        Opcode::NewArray => 55,
        Opcode::GetElem => 56,
        Opcode::SetElem => 57,
        Opcode::ArrayLength => 58,
        Opcode::ArrayPush => 59,
        Opcode::CallMethod => 60,
        Opcode::New => 61,
        Opcode::GetThis => 62,
        Opcode::MakeArguments => 63,
        Opcode::GetSelfClosure => 64,
        Opcode::ClosureEnv => 65,
        Opcode::GetEnv => 66,
        Opcode::SetEnv => 67,
        Opcode::StrLen => 68,
        Opcode::StrCharAt => 69,
        Opcode::StrSlice => 70,
        Opcode::IteratorClose => 71,
        Opcode::GetIterator => 72,
        Opcode::IteratorDone => 73,
        Opcode::EnumKeys => 74,
        Opcode::SetGlobalEnv => 75,
        Opcode::GetGlobalEnv => 76,
        Opcode::Yield => 77,
        Opcode::YieldStar => 78,
        Opcode::Await => 79,
        Opcode::GenParamBound => 80,
        Opcode::NewClass => 81,
        Opcode::SuperProto => 82,
        Opcode::InstanceOf => 83,
        Opcode::SuperCall => 84,
        Opcode::SuperMethodCall => 85,
        Opcode::ToPropKey => 86,
        Opcode::CheckBase => 87,
        Opcode::RestArgs => 88,
        Opcode::GetCurEnv => 89,
        Opcode::PushEnv => 90,
        Opcode::EnumOwnKeys => 91,
        Opcode::CallSpread => 92,
        Opcode::CallMethodSpread => 93,
        Opcode::NewSpread => 94,
        Opcode::PushWithEnv => 95,
        Opcode::PopEnv => 96,
        Opcode::GetEnvStrict => 97,
        Opcode::DynDelete => 98,
        Opcode::SetEnvStrict => 99,
        Opcode::Eval => 100,
        Opcode::NewArrayHoles => 101,
        Opcode::CallThisSpread => 102,
        Opcode::ToNumeric => 103,
        Opcode::NumericStep => 104,
        Opcode::UsingBind => 105,
        Opcode::Dispose => 106,
        Opcode::DisposeSeed => 107,
        Opcode::DisposeEnd => 108,
        Opcode::GetEnvRef => 109,
        Opcode::SetEnvRef => 110,
        // Added to the VM after this table was written: it takes the next free
        // tag rather than shifting the existing (already-serialized) ones.
        Opcode::SetLiteralProto => 111,
        Opcode::GetPropConst => 112,
        Opcode::SetPropConst => 113,
        // Added to the VM after this table was written: it takes the next free
        // tag rather than shifting the existing (already-serialized) ones.
        Opcode::CallMethodConst => 114,
    }
}

// ---------------------------------------------------------------------------
// View helpers
// ---------------------------------------------------------------------------

fn phis_by_id(view: &PcssaFunctionView) -> HashMap<crate::ir::pcssa::ids::PhiId, Phi> {
    let mut out = HashMap::new();
    for phis in view.phis.values() {
        for phi in phis {
            out.insert(phi.id, phi.clone());
        }
    }
    out
}

fn phis_by_block(phis: &HashMap<crate::ir::pcssa::ids::PhiId, Phi>) -> BTreeMap<BlockId, Vec<Phi>> {
    let mut out: BTreeMap<BlockId, Vec<Phi>> = BTreeMap::new();
    for phi in phis.values() {
        out.entry(phi.block).or_default().push(phi.clone());
    }
    // Deterministic order within a block: φ id, then result.
    for v in out.values_mut() {
        v.sort_by_key(|p| (p.id.0, p.result.0));
    }
    out
}

/// Rebuild `inst_uses` from the view's operand lists.
///
/// The dominance verifier skips any instruction absent from this map, so an
/// empty map would check nothing — this must be the real operand set.
fn inst_uses_of(view: &PcssaFunctionView) -> HashMap<InstId, Vec<ValueId>> {
    let mut out = HashMap::new();
    for inst in view.insts.values() {
        if let PcssaOp::Other { operands, .. } = &inst.op {
            out.insert(inst.id, operands.clone());
        }
    }
    out
}

/// The CFG a view describes: blocks, terminators and the mirrored edge lists.
///
/// [`verify_structural`] and [`verify_dominance`] take a `&Cfg`, and the view
/// is the serialized form of one, so the verifiers are re-run over the view's
/// own CFG rather than the builder's.
///
/// Total: a view whose edge ids are not the dense `0..n` sequence this
/// construction produces cannot be re-materialized faithfully (the φ operand
/// keys would name edges the rebuilt CFG does not have), so that is reported
/// as an error instead of being papered over.
fn cfg_of(lowered: &LoweredBytecodeFunction) -> Result<Cfg, String> {
    let view = &lowered.view;
    let mut exception_origins: BTreeMap<EdgeId, (InstId, BlockId)> = BTreeMap::new();
    for &(edge, inst, handler) in &lowered.exceptional_edges {
        if exception_origins.insert(edge, (inst, handler)).is_some() {
            return Err(format!("exceptional edge {edge:?} has duplicate origins"));
        }
    }
    let mut cfg = Cfg::new();
    for bid in view.blocks.keys() {
        while cfg.block_count() <= bid.0 {
            cfg.add_block();
        }
    }
    for (bid, insts) in &view.blocks {
        let blk = cfg.block_mut(*bid);
        blk.instructions.clone_from(insts);
        if let Some(t) = view.terminators.get(bid) {
            blk.set_terminator(t.clone());
        }
    }
    for (&e, &(src, tgt)) in &view.edges {
        let (kind, origin) = if let Some((inst, handler)) = exception_origins.remove(&e) {
            if handler != tgt {
                return Err(format!("exceptional edge {e:?} has handler {handler:?}, but targets {tgt:?}"));
            }
            if view.blocks.get(&src).and_then(|insts| insts.last()) != Some(&inst) {
                return Err(format!("exceptional edge {e:?} origin {inst:?} is not the final instruction of {src:?}"));
            }
            if !matches!(lowered.completion.get(&inst),
                Some(CompletionKind::Throw | CompletionKind::MayThrow)) {
                return Err(format!("exceptional edge {e:?} origin {inst:?} cannot throw"));
            }
            (EdgeKind::Exceptional, EdgeOrigin::Instruction {
                inst, phase: TransferPhase::ExceptionalCompletion
            })
        } else {
            (EdgeKind::Normal, EdgeOrigin::BlockExit)
        };
        let got = cfg
            .add_edge(src, tgt, kind, origin)
            .map_err(|err| format!("view edge {e:?} ({src:?} → {tgt:?}) does not rebuild: {err:?}"))?;
        if got != e {
            return Err(format!(
                "view edge ids are not dense: expected {e:?}, rebuilt as {got:?}"
            ));
        }
    }
    if !exception_origins.is_empty() {
        return Err(format!("exceptional origin metadata names missing CFG edge(s): {:?}",
            exception_origins.keys().collect::<Vec<_>>()));
    }
    mirror_edges(&mut cfg);
    Ok(cfg)
}

/// Mirror the live-edge table into the block predecessor/successor lists.
///
/// `SsaBuilder::link` (like `Cfg::add_edge`) maintains only the edge table,
/// but `verify_structural` check 5 and `compute_dominators` both read the
/// block lists. Same helper `ir::pcssa::gate` uses.
fn mirror_edges(cfg: &mut Cfg) {
    let live: Vec<(EdgeId, BlockId, BlockId)> = cfg
        .live_edges()
        .map(|(e, ed)| (e, ed.source, ed.target))
        .collect();
    for (e, src, tgt) in live {
        cfg.block_mut(src).successors.push(e);
        cfg.block_mut(tgt).predecessors.push(e);
    }
}

// ---------------------------------------------------------------------------
// Aligned receiver: the admitted PC-SSA view → a bytecode module the JX-VM
// can resume at a *truthful* PC (BASELINE finding F2 / contract C4)
//
// The other producer in this module (`build_view`) answers "what does this
// bytecode mean as PC-SSA?". This one answers the opposite question, and it
// exists for one reason: a Metal guard that fails has to hand its
// continuation to the JX-VM, and the wire record it hands over names a PC as
// `base_pc + MInstId` (`mssa::continuation::build_exit_state_table`). That PC
// is only truthful if the receiver bytecode has, at exactly that offset, the
// instruction that re-executes the guarded operation, reading the registers
// the transferred words land in.
//
// The receiver's register file is the machine-value-id space, because
// `metal_dispatch`'s receiver uses a transferred value's wire id directly as
// the VM register index — and that id is the machine value id
// `MssaBuilder::lower_image` assigned. `machine_value_map` reproduces that
// assignment, so a spilled word lands in the register the receiver reads.
//
// Everything the producer could hand over must be aligned, so the builder
// refuses a view that carries any exit it cannot re-execute (`Trap`, a `Throw`
// terminator), and refuses a guard whose live set is not all integer words —
// such an exit gets no transfer record, so admitting it would turn a clean
// decline into a runtime trap. A refusal is an `Err`: the caller then publishes
// nothing, `guarded_admission()` stays false, and the unit keeps the strict
// decline it always had — the JX-VM answers, which is always correct.
// ---------------------------------------------------------------------------

/// The VM register each PC-SSA value transfers into.
///
/// Deterministic and derived entirely from the view: instruction results keep
/// the identity `MValueId(inst.0)`; every other definition takes a fresh id
/// from one counter starting above the largest instruction id, in the order
/// parameters, `value_defs`, then φ-results. This is exactly
/// [`crate::backend::mssa::MssaBuilder::lower_image`]'s allocation, so the two
/// can never disagree about which register a value lives in.
pub fn machine_value_map(view: &PcssaFunctionView) -> BTreeMap<ValueId, u32> {
    let mut vmap: BTreeMap<ValueId, u32> = BTreeMap::new();
    for (&v, def) in &view.value_defs {
        if let ValueDefinition::Instruction(i) = def {
            vmap.insert(v, i.0);
        }
    }
    let max_inst = view.insts.keys().next_back().map_or(0, |k| k.0);
    let mut next_extra = max_inst + 1;
    for &(v, _ty) in &view.params {
        vmap.insert(v, next_extra);
        next_extra += 1;
    }
    for (&v, def) in &view.value_defs {
        match def {
            ValueDefinition::Parameter(_) | ValueDefinition::InternalDefinition(_) => {
                if !vmap.contains_key(&v) {
                    vmap.insert(v, next_extra);
                    next_extra += 1;
                }
            }
            ValueDefinition::Constant(_) | ValueDefinition::EntryDefinition(_) => {
                vmap.insert(v, next_extra);
                next_extra += 1;
            }
            ValueDefinition::Instruction(_) => {}
        }
    }
    // φ-results are renumbered last, overwriting the identity mapping the
    // pre-pass left behind — the same two-sub-pass order the builder uses.
    for phis in view.phis.values() {
        for phi in phis {
            vmap.insert(phi.result, next_extra);
            next_extra += 1;
        }
    }
    vmap
}

/// The PC bias every aligned receiver is built with.
///
/// `Pc::from_u64(ALIGNED_BASE_PC + i)` is `Pc { block: 1, offset: i }` for
/// every instruction id `i < 2^32`, which is what puts the receiver's corridor
/// at block 1 with one instruction per PC-SSA `InstId`. Block 0 stays the
/// dummy entry so the corridor is a non-entry block: the structural verifier's
/// greatest-fixpoint dominance then starts it at TOP, which is what lets its
/// instructions read registers no earlier corridor instruction defined (the
/// transferred machine values).
pub const ALIGNED_BASE_PC: u64 = 1 << 32;

/// The entry function's name in every module [`build_aligned_receiver`] emits.
///
/// Nothing else in the engine names a function this, and the receiver's
/// identity check (below) reads it: the name is the marker that tells a
/// synthetic corridor from a program's own bytecode, which matters because the
/// two use the *same* PC encoding and cannot be told apart by PC alone.
pub const ALIGNED_RECEIVER_NAME: &str = "«aligned-receiver»";

/// The name of the dummy function at index 0 of the same module.
pub const ALIGNED_RECEIVER_DUMMY_NAME: &str = "unused";

/// True when `module` is a synthetic aligned receiver built by
/// [`build_aligned_receiver`] rather than a program's own bytecode.
///
/// The shape is checked as well as the name, so a program that happened to
/// declare a function called `«aligned-receiver»` still reads as business as
/// usual: the receiver is exactly two functions, entered at index 1, with the
/// dummy at index 0 (a one-block `{ Const; Ret }`).
///
/// This is the discriminator the native→VM receiver uses to refuse a resume
/// from a corridor, and it is deliberately conservative: a `false` answer for a
/// receiver that *is* synthetic would be a wrong answer, so the test is only
/// as narrow as the shape the builder emits. A `true` answer for a program's
/// own module cannot arise — every field below is one the builder chose.
pub fn is_aligned_receiver_module(module: &BytecodeModule) -> bool {
    let entry = module.entry as usize;
    if module.functions.len() != 2 || entry != 1 {
        return false;
    }
    let Some(receiver) = module.functions.get(entry) else {
        return false;
    };
    let Some(dummy) = module.functions.first() else {
        return false;
    };
    receiver.name == ALIGNED_RECEIVER_NAME
        && dummy.name == ALIGNED_RECEIVER_DUMMY_NAME
        && dummy.param_count == 0
        && dummy.register_count == 1
        && dummy.blocks.len() == 1
        && dummy.blocks[0].instrs.len() == 2
}

/// A bytecode module aligned with one admitted PC-SSA view.
#[derive(Debug, Clone)]
pub struct AlignedReceiver {
    /// The receiver module. Its entry function is index 1 — index 0 is a dummy
    /// the VM never enters — because the dispatcher registers the entry view
    /// under func_id 1 and the receiver refuses any other function id.
    pub module: BytecodeModule,
    /// The PC bias: `Pc::from_u64(base_pc + MInstId)` is the receiver PC of
    /// the instruction `MInstId` names.
    pub base_pc: u64,
    /// Guard `MInstId` → the receiver PC that re-executes the guarded op.
    pub guard_pcs: BTreeMap<u32, Pc>,
    /// The entry function's register-file size.
    pub register_count: u32,
    /// How many guards this receiver aligns.
    pub guard_count: usize,
}

/// The value ids a PC-SSA operation reads.
fn pcssa_operands(op: &PcssaOp) -> Vec<ValueId> {
    match op {
        PcssaOp::Bin { a, b, .. } => vec![*a, *b],
        PcssaOp::FDiv { a, b } => vec![*a, *b],
        PcssaOp::Shift { a, b, .. } => vec![*a, *b],
        PcssaOp::ICmp { a, b, .. } => vec![*a, *b],
        PcssaOp::FCmp { a, b, .. } => vec![*a, *b],
        PcssaOp::Convert { val, .. } => vec![*val],
        PcssaOp::RawLoad { addr, .. } => vec![*addr],
        PcssaOp::RawStore { addr, val, .. } => vec![*addr, *val],
        PcssaOp::Gep { base, index, .. } => vec![*base, *index],
        PcssaOp::Alloc { .. } => Vec::new(),
        PcssaOp::GcAllocObject { shape, field_count } => vec![*shape, *field_count],
        PcssaOp::GcWriteBarrier { obj, field, val } => vec![*obj, *field, *val],
        PcssaOp::GcSafepoint { roots, .. } => roots.clone(),
        PcssaOp::Call { target, args, .. } => {
            let mut v = vec![*target];
            v.extend(args.iter().copied());
            v
        }
        PcssaOp::DirectCall { args, .. } => args.clone(),
        PcssaOp::HelperCall { args, .. } => args.clone(),
        PcssaOp::Guard { cond, .. } => vec![*cond],
        PcssaOp::Trap { .. } => Vec::new(),
        PcssaOp::Other { operands, .. } => operands.clone(),
    }
}

/// The value ids a terminator reads.
fn terminator_operands(term: &Terminator) -> Vec<ValueId> {
    match term {
        Terminator::Jump { .. } => Vec::new(),
        Terminator::CondBranch { cond, .. } => vec![*cond],
        Terminator::Switch { disc, .. } => vec![*disc],
        Terminator::Return { value } => value.iter().copied().collect(),
        Terminator::Throw { value } => vec![*value],
        Terminator::TryEnter { .. } => Vec::new(),
        Terminator::Unreachable => Vec::new(),
    }
}

/// The blocks a terminator can transfer to.
fn terminator_targets(term: &Terminator) -> Vec<BlockId> {
    match term {
        Terminator::Jump { target } => vec![*target],
        Terminator::CondBranch { then, r#else, .. } => vec![*then, *r#else],
        Terminator::Switch { cases, default, .. } => {
            let mut v: Vec<BlockId> = cases.iter().map(|(_, b)| *b).collect();
            v.push(*default);
            v
        }
        Terminator::Return { .. } | Terminator::Throw { .. } | Terminator::Unreachable => Vec::new(),
        Terminator::TryEnter { body, catch, finally } => {
            let mut v = vec![*body, *catch];
            v.extend(finally.iter().copied());
            v
        }
    }
}

/// The bytecode form of one PC-SSA instruction, or `None` when this lowering
/// has no honest form for it.
///
/// Every accepted form is the *semantic* operation, not the machine one: the
/// VM re-executes it with full JavaScript semantics, which is exactly what a
/// failed guard needs (the machine form computed a wrapped answer). An
/// integer `Bin` therefore becomes the VM's own `Add`/`Sub`/`Mul`, whose
/// result is the JS result whenever the guard's proof would have held.
fn lower_op(
    op: &PcssaOp,
    dst: Reg,
    reg: &dyn Fn(ValueId) -> Reg,
    r_zero: Reg,
) -> Option<Instr> {
    let int = |ty: MType| matches!(ty, MType::I64 | MType::I32);
    match op {
        PcssaOp::Bin { op: BinOp::Add, ty, a, b } if int(*ty) => {
            Some(Instr::Add { dst, a: reg(*a), b: reg(*b) })
        }
        PcssaOp::Bin { op: BinOp::Sub, ty, a, b } if int(*ty) => {
            Some(Instr::Sub { dst, a: reg(*a), b: reg(*b) })
        }
        PcssaOp::Bin { op: BinOp::Mul, ty, a, b } if int(*ty) => {
            Some(Instr::Mul { dst, a: reg(*a), b: reg(*b) })
        }
        // JS division is the machine division's own semantics for the values
        // this lowering admits (integers and doubles), and the VM answers the
        // JS quotient where the machine form truncated.
        PcssaOp::FDiv { a, b } => Some(Instr::Div { dst, a: reg(*a), b: reg(*b) }),
        PcssaOp::ICmp { op: CmpOp::Eq, ty, a, b } if int(*ty) => {
            Some(Instr::Eq { dst, a: reg(*a), b: reg(*b) })
        }
        PcssaOp::ICmp { op: CmpOp::Ne, ty, a, b } if int(*ty) => {
            Some(Instr::Ne { dst, a: reg(*a), b: reg(*b) })
        }
        PcssaOp::ICmp { op: CmpOp::Lt, ty, a, b } if int(*ty) => {
            Some(Instr::Lt { dst, a: reg(*a), b: reg(*b) })
        }
        PcssaOp::ICmp { op: CmpOp::Le, ty, a, b } if int(*ty) => {
            Some(Instr::Le { dst, a: reg(*a), b: reg(*b) })
        }
        PcssaOp::ICmp { op: CmpOp::Gt, ty, a, b } if int(*ty) => {
            Some(Instr::Gt { dst, a: reg(*a), b: reg(*b) })
        }
        PcssaOp::ICmp { op: CmpOp::Ge, ty, a, b } if int(*ty) => {
            Some(Instr::Ge { dst, a: reg(*a), b: reg(*b) })
        }
        // An `I64` shift is the overflow recipe's own sign extraction
        // (`lo = u >>>u 63`, `nhi = hi >>>u 63`). Its result feeds only the
        // `Guard`, which is a VM no-op, so the value is dead: re-executing it
        // in the VM's 32-bit `ToUint32` shift cannot change any observable
        // value. `build_aligned_receiver` proves that deadness with a live-set
        // fixpoint before it lowers one; a *live* `I64` shift is refused there.
        // An `I32` shift is not lowered: the recipe never emits one, and a
        // bytecode-level shift carries no proven unboxed operand here.
        PcssaOp::Shift { op: ShiftOp::ShrU, ty: MType::I64, a, b } => {
            Some(Instr::UShr { dst, a: reg(*a), b: reg(*b) })
        }
        PcssaOp::Shift { op: ShiftOp::Shl, ty: MType::I64, a, b } => {
            Some(Instr::Shl { dst, a: reg(*a), b: reg(*b) })
        }
        PcssaOp::Shift { op: ShiftOp::Sar, ty: MType::I64, a, b } => {
            Some(Instr::Shr { dst, a: reg(*a), b: reg(*b) })
        }
        // A widening of an integer word into a double is the identity on JS
        // numbers: the VM's tagged values already carry the number, so the
        // conversion is a move and never a reinterpretation.
        PcssaOp::Convert {
            from: MType::I64,
            to: MType::F64,
            val,
            ..
        } => Some(Instr::Mov { dst, src: reg(*val) }),
        // A boolean word widened into the integer ABI is the same 0/1.
        PcssaOp::Convert {
            from: MType::I8,
            to: MType::I64,
            val,
            ..
        } => Some(Instr::Mov { dst, src: reg(*val) }),
        // A `Guard` is a no-op here: the VM re-executes the operation with
        // full JavaScript semantics, so there is nothing left to check. It
        // appears in a continuation block when one guarded op's block is
        // reachable from another's.
        PcssaOp::Guard { .. } => Some(Instr::Mov { dst, src: dst }),
        // `| 0` — ToInt32 of a double. The VM's bitwise OR applies ToInt32 to
        // both operands, and an undefined operand is 0, so `x | undefined` is
        // exactly ToInt32(x).
        PcssaOp::Convert {
            from: MType::F64,
            to: MType::I32,
            val,
            js_to_int32: true,
        } => Some(Instr::BitOr { dst, a: reg(*val), b: r_zero }),
        _ => None,
    }
}

/// Blocks reachable from `from` in one or more terminator steps.
///
/// Transitively closed: a block's successors are followed whether or not the
/// block was the start, so "reachable from the guard's block" really is the
/// whole continuation.
fn blocks_after(view: &PcssaFunctionView, from: BlockId) -> BTreeMap<BlockId, ()> {
    let mut seen: BTreeMap<BlockId, ()> = BTreeMap::new();
    let mut work: Vec<BlockId> = Vec::new();
    if let Some(term) = view.terminators.get(&from) {
        work.extend(terminator_targets(term));
    }
    while let Some(b) = work.pop() {
        // `insert` answers `Some` when the block was already visited.
        if seen.insert(b, ()).is_some() {
            continue;
        }
        if let Some(term) = view.terminators.get(&b) {
            work.extend(terminator_targets(term));
        }
    }
    seen
}

/// One guard's protected operation: the instruction whose result the guard's
/// condition is derived from *and* which the guard exists to protect.
///
/// Found structurally, from the shape the bridge emits around a checked
/// integer op (`view_one`'s overflow recipe):
///
/// ```text
///   sum = a + b            (the exact JS result — the protected op)
///   u   = sum + 2^31
///   lo  = u  >>>u 63       (1 iff u < 0)
///   nlo = 1 - lo           (1 iff u >= 0)
///   hi  = u - 2^32
///   nhi = hi >>>u 63       (1 iff u < 2^32)
///   ok  = nlo * nhi        (1 iff the i64 result is the i32 result)
///   guard ok
/// ```
///
/// `u` is the only instruction in that recipe whose result two *other* recipe
/// instructions read (the logical shift and the subtraction), and its
/// non-constant operand is the protected sum. Everything else in the closure is
/// either the recipe's own arithmetic — dead once the guard has run — or an
/// operand of the protected op, which is not what the guard protects.
///
/// Anything this cannot identify uniquely is an error: a guard resumed at the
/// wrong instruction is a wrong answer, so the receiver refuses instead.
fn protected_instruction(
    view: &PcssaFunctionView,
    block: BlockId,
    guard: InstId,
    result_of: &BTreeMap<InstId, ValueId>,
    uses: &BTreeMap<ValueId, BTreeMap<BlockId, ()>>,
) -> Result<InstId, String> {
    let _ = (block, uses);
    let Some(guard_inst) = view.insts.get(&guard) else {
        return Err("the guard instruction is absent from the view".into());
    };
    let PcssaOp::Guard { cond, .. } = &guard_inst.op else {
        return Err("the instruction is not a guard".into());
    };
    // Backward closure over the guard's condition.
    let mut closure: BTreeMap<InstId, ()> = BTreeMap::new();
    let mut work: Vec<ValueId> = vec![*cond];
    while let Some(v) = work.pop() {
        if let Some(ValueDefinition::Instruction(i)) = view.value_defs.get(&v) {
            if closure.insert(*i, ()).is_none() {
                if let Some(inst) = view.insts.get(i) {
                    work.extend(pcssa_operands(&inst.op));
                }
            }
        }
    }
    if closure.is_empty() {
        return Err("the guard's condition names no instruction this view defines".into());
    }
    // How many *other* closure instructions read each closure result.
    let mut readers: BTreeMap<InstId, usize> = BTreeMap::new();
    for &i in closure.keys() {
        let Some(inst) = view.insts.get(&i) else {
            continue;
        };
        for v in pcssa_operands(&inst.op) {
            if let Some(ValueDefinition::Instruction(def)) = view.value_defs.get(&v) {
                if closure.contains_key(def) && *def != i {
                    *readers.entry(*def).or_insert(0) += 1;
                }
            }
        }
    }
    // `u`: the unique closure instruction two other closure instructions read.
    let spine: Vec<InstId> = readers
        .iter()
        .filter(|(_, &n)| n >= 2)
        .map(|(&i, _)| i)
        .collect();
    let &spine = spine.iter().find(|i| {
        matches!(
            view.insts.get(i).map(|inst| &inst.op),
            Some(PcssaOp::Bin { .. })
        )
    }).ok_or_else(|| {
        format!(
            "no instruction in the guard's {}-instruction condition closure is read \
             by two others, so the overflow recipe is not the one this lowering \
             knows",
            closure.len()
        )
    })?;
    // The protected op: `u`'s operand that is not a constant.
    let Some(inst) = view.insts.get(&spine) else {
        return Err("the recipe's widening add is absent from the view".into());
    };
    let PcssaOp::Bin { a, b, .. } = &inst.op else {
        return Err("the recipe's widening step is not an integer add".into());
    };
    let is_const = |v: &ValueId| {
        matches!(
            view.value_defs.get(v),
            Some(ValueDefinition::Constant(_) | ValueDefinition::EntryDefinition(_))
        )
    };
    let protected_value = match (is_const(a), is_const(b)) {
        (false, true) => Some(*a),
        (true, false) => Some(*b),
        _ => None,
    };
    let protected_value = protected_value.ok_or_else(|| {
        "the recipe's widening step does not have exactly one non-constant operand".to_string()
    })?;
    let Some(ValueDefinition::Instruction(protected)) = view.value_defs.get(&protected_value) else {
        return Err("the protected operation's result is not an instruction".into());
    };
    let protected = *protected;
    // The protected op must be integer arithmetic this lowering can re-execute.
    let Some(pinst) = view.insts.get(&protected) else {
        return Err("the protected operation is absent from the view".into());
    };
    let ok = matches!(
        &pinst.op,
        PcssaOp::Bin { op: BinOp::Add | BinOp::Sub | BinOp::Mul, ty, .. }
            if matches!(ty, MType::I64 | MType::I32)
    );
    if !ok {
        return Err(format!(
            "the protected operation is not integer add/sub/mul ({:?})",
            pinst.op
        ));
    }
    Ok(protected)
}

/// The machine type of one PC-SSA value, as the MSSA builder types it.
fn value_machine_type(view: &PcssaFunctionView, v: ValueId) -> Option<MType> {
    match view.value_defs.get(&v)? {
        ValueDefinition::Instruction(i) => view.insts.get(i).map(|inst| inst.ty),
        ValueDefinition::Parameter(_) => {
            view.params.iter().find(|(p, _)| *p == v).map(|(_, t)| *t)
        }
        ValueDefinition::Constant(cid) => view.constants.get(cid).map(|(t, _)| *t),
        // An entry definition is boxed `undefined`: a pointer, not a word.
        ValueDefinition::EntryDefinition(_) => Some(MType::Ptr),
        // An internal definition has no machine type at all.
        ValueDefinition::InternalDefinition(_) => None,
    }
}

/// Whether every value live at `guard` is an integer word the wire can carry.
///
/// The producer builds a transfer record only for an exit whose live values
/// all have a payload tag, and an integer word is the only one the receiver
/// can resolve without a heap object. A guard whose live set holds a float, a
/// pointer or an untyped value therefore has **no record**, and an exit with
/// no record keeps its generic runtime trap.
///
/// That is why this check exists. Engaging guarded admission beside such a
/// guard would turn a clean decline — the JX-VM answers, which is always
/// correct — into a runtime trap, which is strictly worse. So the receiver
/// refuses, and the unit keeps the decline it always had.
fn guard_live_values_are_integer(
    view: &PcssaFunctionView,
    block: BlockId,
    guard: InstId,
) -> bool {
    // Definitions and uses per block, in the block's own instruction order.
    let mut defs_of: BTreeMap<BlockId, Vec<ValueId>> = BTreeMap::new();
    let mut uses_of: BTreeMap<BlockId, Vec<ValueId>> = BTreeMap::new();
    for (&bid, insts) in &view.blocks {
        let mut defined: BTreeMap<ValueId, ()> = BTreeMap::new();
        let mut defs: Vec<ValueId> = Vec::new();
        let mut uses: Vec<ValueId> = Vec::new();
        for phi in view.phis.get(&bid).into_iter().flatten() {
            defined.insert(phi.result, ());
            defs.push(phi.result);
        }
        for &iid in insts {
            if let Some(inst) = view.insts.get(&iid) {
                for v in pcssa_operands(&inst.op) {
                    if !defined.contains_key(&v) {
                        uses.push(v);
                    }
                }
            }
            if let Some(&r) = view
                .value_defs
                .iter()
                .find(|(_, d)| matches!(d, ValueDefinition::Instruction(i) if *i == iid))
                .map(|(v, _)| v)
            {
                defined.insert(r, ());
                defs.push(r);
            }
        }
        if let Some(term) = view.terminators.get(&bid) {
            for v in terminator_operands(term) {
                if !defined.contains_key(&v) {
                    uses.push(v);
                }
            }
        }
        defs_of.insert(bid, defs);
        uses_of.insert(bid, uses);
    }
    // Backward liveness to a fixpoint.
    let mut live_in: BTreeMap<BlockId, BTreeMap<ValueId, ()>> = BTreeMap::new();
    let mut live_out: BTreeMap<BlockId, BTreeMap<ValueId, ()>> = BTreeMap::new();
    for &bid in view.blocks.keys() {
        live_in.insert(bid, BTreeMap::new());
        live_out.insert(bid, BTreeMap::new());
    }
    loop {
        let mut changed = false;
        for (&bid, _) in &view.blocks {
            let mut out: BTreeMap<ValueId, ()> = BTreeMap::new();
            if let Some(term) = view.terminators.get(&bid) {
                for t in terminator_targets(term) {
                    if let Some(inner) = live_in.get(&t) {
                        for v in inner.keys() {
                            out.insert(*v, ());
                        }
                    }
                }
            }
            let defs: BTreeMap<ValueId, ()> =
                defs_of.get(&bid).into_iter().flatten().map(|&v| (v, ())).collect();
            let mut inn: BTreeMap<ValueId, ()> = uses_of
                .get(&bid)
                .into_iter()
                .flatten()
                .map(|&v| (v, ()))
                .collect();
            for v in out.keys() {
                if !defs.contains_key(v) {
                    inn.insert(*v, ());
                }
            }
            if live_out.get(&bid) != Some(&out) {
                live_out.insert(bid, out);
                changed = true;
            }
            if live_in.get(&bid) != Some(&inn) {
                live_in.insert(bid, inn);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Live at the guard: everything defined before it in its block, the
    // block's φ results, and whatever is live on entry to the block.
    let mut live: BTreeMap<ValueId, ()> = live_in.get(&block).cloned().unwrap_or_default();
    for phi in view.phis.get(&block).into_iter().flatten() {
        live.insert(phi.result, ());
    }
    let guard_index = view
        .blocks
        .get(&block)
        .into_iter()
        .flatten()
        .position(|&i| i == guard);
    if let Some(k) = guard_index {
        for &iid in view.blocks.get(&block).into_iter().flatten().take(k) {
            if let Some(&r) = view
                .value_defs
                .iter()
                .find(|(_, d)| matches!(d, ValueDefinition::Instruction(i) if *i == iid))
                .map(|(v, _)| v)
            {
                live.insert(r, ());
            }
        }
    }
    live.keys()
        .all(|v| matches!(value_machine_type(view, *v), Some(MType::I64)))
}

/// Build the aligned receiver for one admitted view.
///
/// `Err` means "this view has no aligned receiver", which is a *decline*: the
/// caller publishes nothing and the unit keeps its strict decline. It is
/// never a wrong answer.
pub fn build_aligned_receiver(view: &PcssaFunctionView) -> Result<AlignedReceiver, String> {
    // ---- 0. every exit the producer could hand over must be alignable -----
    //
    // `build_transfer_records` builds a record for every exit that transfers
    // to the VM (`Trap`, `Deopt`, `Guard`, `Exception`), and each record's PC
    // is `base_pc + MInstId`. A view is never the source of a `Deopt`; a
    // `Trap` and a `Throw` terminator are, and neither has a re-executable
    // bytecode form here. Refusing the whole receiver is the only sound
    // answer: a base_pc published beside an unaligned exit would resume the
    // VM at an instruction that is not the one that failed.
    for inst in view.insts.values() {
        if matches!(inst.op, PcssaOp::Trap { .. }) {
            return Err("aligned receiver: a Trap exit has no re-executable bytecode form".into());
        }
    }
    // `Unreachable` is allowed: it is not an exit (it lowers to the machine
    // `unreachable`), and the receiver lowers it to a jump at the decline
    // sink, so a continuation that reaches one declines instead of answering.
    // `Throw` and `TryEnter` are not: a `Throw` *is* an exit the producer
    // would hand over, and neither has a re-executable bytecode form here.
    for term in view.terminators.values() {
        if !matches!(
            term,
            Terminator::Jump { .. }
                | Terminator::CondBranch { .. }
                | Terminator::Return { .. }
                | Terminator::Unreachable
        ) {
            return Err(format!(
                "aligned receiver: terminator {term:?} has no re-executable bytecode form"
            ));
        }
    }

    // ---- 1. the register file ---------------------------------------------
    let vmap = machine_value_map(view);
    let max_vid = view.value_defs.keys().next_back().map_or(0, |k| k.0);
    let max_reg = vmap
        .values()
        .copied()
        .chain(std::iter::once(max_vid))
        .max()
        .unwrap_or(0);
    // Scratch registers above every real one. `scratch` is written only by
    // corridor filler, by the decline sink and by the dead terminators this
    // lowering appends; the print tail's registers are written only by the
    // tail itself. None of them is ever a transferred value, so none can
    // collide with a live machine value.
    let scratch = max_reg + 1;
    let r_val = scratch + 1;
    let r_bool = scratch + 2;
    let r_key = scratch + 3;
    let r_fn = scratch + 4;
    let r_dst = scratch + 5;
    // A register nothing ever writes: it reads as `undefined`, which is the
    // zero operand the `| 0` lowering above needs.
    let r_zero = scratch + 6;
    let register_count = r_zero + 1;
    let reg = |v: ValueId| -> Reg { vmap.get(&v).copied().unwrap_or(v.0) };

    // ---- 2. reverse maps: inst → result, value → using blocks -------------
    let mut result_of: BTreeMap<InstId, ValueId> = BTreeMap::new();
    for (&v, def) in &view.value_defs {
        if let ValueDefinition::Instruction(i) = def {
            result_of.insert(*i, v);
        }
    }
    let mut uses: BTreeMap<ValueId, BTreeMap<BlockId, ()>> = BTreeMap::new();
    for (&bid, insts) in &view.blocks {
        for &iid in insts {
            if let Some(inst) = view.insts.get(&iid) {
                for v in pcssa_operands(&inst.op) {
                    uses.entry(v).or_default().insert(bid, ());
                }
            }
        }
        if let Some(term) = view.terminators.get(&bid) {
            for v in terminator_operands(term) {
                uses.entry(v).or_default().insert(bid, ());
            }
        }
    }

    // ---- 2b. the values the continuation actually needs -------------------
    //
    // A backward fixpoint from the terminator operands, the φ operands and the
    // φ results, closed through the instructions that define a live value. A
    // `Guard` defines a value nothing reads, so it never propagates: the
    // overflow recipe's arithmetic (`u`, `lo`, `nlo`, `hi`, `nhi`, `ok`) feeds
    // only the guard and is therefore *not* live. That is the licence for
    // re-executing an `I64` recipe shift in the 32-bit VM — its result is dead,
    // so the truncation cannot change any observable value. A *live* `I64`
    // shift has no such licence and is refused below.
    let mut live: BTreeMap<ValueId, ()> = BTreeMap::new();
    for term in view.terminators.values() {
        for v in terminator_operands(term) {
            live.insert(v, ());
        }
    }
    for phis in view.phis.values() {
        for phi in phis {
            live.insert(phi.result, ());
            for &operand in phi.operands.values() {
                live.insert(operand, ());
            }
        }
    }
    loop {
        let mut changed = false;
        for (&v, def) in &view.value_defs {
            if let ValueDefinition::Instruction(i) = def {
                if !live.contains_key(&v) {
                    continue;
                }
                if let Some(inst) = view.insts.get(i) {
                    for operand in pcssa_operands(&inst.op) {
                        if live.insert(operand, ()).is_none() {
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    // An `I64` shift may only be re-executed when its result is dead.
    let i64_shift_is_live = |inst: &PcssaInst, result: ValueId| -> bool {
        matches!(&inst.op, PcssaOp::Shift { ty: MType::I64, .. }) && live.contains_key(&result)
    };

    // ---- 3. the guards -----------------------------------------------------
    let mut guards: Vec<(InstId, BlockId, InstId)> = Vec::new();
    for (&bid, insts) in &view.blocks {
        for &iid in insts {
            let Some(inst) = view.insts.get(&iid) else {
                continue;
            };
            if !matches!(inst.op, PcssaOp::Guard { .. }) {
                continue;
            }
            let protected = protected_instruction(view, bid, iid, &result_of, &uses)
                .map_err(|why| {
                    format!("aligned receiver: guard {iid:?} in {bid:?}: {why}")
                })?;
            // A guard whose live set is not all integer words has no transfer
            // record, so admitting it would turn a decline into a trap.
            if !guard_live_values_are_integer(view, bid, iid) {
                return Err(format!(
                    "aligned receiver: guard {iid:?} in {bid:?} has a live value that is \
                     not an integer word, so its exit carries no transfer record"
                ));
            }
            guards.push((iid, bid, protected));
        }
    }
    if guards.is_empty() {
        return Err("aligned receiver: the view carries no guard to align".into());
    }
    // Two guards on adjacent instruction ids would both claim one corridor
    // offset (the op and the jump that follows it). Refuse rather than pick.
    for w in guards.windows(2) {
        if w[1].0 .0 == w[0].0 .0 + 1 {
            return Err(format!(
                "aligned receiver: guards {:?} and {:?} are adjacent instruction ids",
                w[0].0, w[1].0
            ));
        }
    }

    // ---- 4. which blocks the VM actually executes --------------------------
    //
    // The corridor resumes *at* a guard, so the guarded block's own
    // instructions are never re-executed from there. Every block the guard's
    // block can still reach is, through the terminator the corridor jumps to.
    let mut executed: BTreeMap<BlockId, ()> = BTreeMap::new();
    for &(_, block, _) in &guards {
        for b in blocks_after(view, block).keys() {
            executed.insert(*b, ());
        }
    }
    // A guarded block that is itself reachable from another guarded block is
    // entered normally too, so its instructions must lower.
    let guarded_blocks: BTreeMap<BlockId, ()> = guards.iter().map(|&(_, b, _)| (b, ())).collect();
    for &b in executed.keys() {
        for &iid in view.blocks.get(&b).into_iter().flatten() {
            let Some(inst) = view.insts.get(&iid) else {
                continue;
            };
            if lower_op(&inst.op, 0, &reg, 0).is_none() {
                return Err(format!(
                    "aligned receiver: instruction {iid:?} in {b:?} has no re-executable \
                     bytecode form ({:?})",
                    inst.op
                ));
            }
            if let Some(&result) = result_of.get(&iid) {
                if i64_shift_is_live(inst, result) {
                    return Err(format!(
                        "aligned receiver: instruction {iid:?} in {b:?} is a live I64 shift, \
                         which the 32-bit VM cannot re-execute exactly"
                    ));
                }
            }
        }
    }
    // The post-guard instructions of every guard must lower too. For a guard in
    // an executed block these are a subset of the block (already checked above);
    // for a guard in a guarded-only block they exist only in the tail, so this
    // is the check that covers them. This is the loop-continuation tail: the
    // instructions after the guard that the corridor must re-run.
    for &(g, b, _) in &guards {
        let Some(block_insts) = view.blocks.get(&b) else { continue };
        let Some(guard_pos) = block_insts.iter().position(|&i| i == g) else { continue };
        for &iid in block_insts.iter().skip(guard_pos + 1) {
            let Some(inst) = view.insts.get(&iid) else {
                continue;
            };
            if lower_op(&inst.op, 0, &reg, 0).is_none() {
                return Err(format!(
                    "aligned receiver: post-guard instruction {iid:?} in {b:?} has no \
                     re-executable bytecode form ({:?})",
                    inst.op
                ));
            }
            if let Some(&result) = result_of.get(&iid) {
                if i64_shift_is_live(inst, result) {
                    return Err(format!(
                        "aligned receiver: post-guard instruction {iid:?} in {b:?} is a live \
                         I64 shift, which the 32-bit VM cannot re-execute exactly"
                    ));
                }
            }
        }
    }

    // ---- 5. the block layout ------------------------------------------------
    //
    //   0        the dummy entry the VM never enters
    //   1        the corridor: one instruction per PC-SSA InstId, at offset =
    //            InstId, so `Pc::from_u64(base_pc + i)` is instruction `i`
    //   2        the decline sink
    //   3..6     the print tail (see below)
    //   7..      the CFG: R(B), BR(B) and the branch trampolines
    //
    // Every control transfer is a *mid-block* terminator. The VM's `Jmp` arm
    // does `self.jump(target)` and its `Jcc` arm does `self.jump(target)` or
    // `self.jump(pc.block + 1)`, neither of which falls through to
    // `offset + 1`, so a terminator in the middle of a block transfers
    // control exactly as a last one would. The structural verifier only
    // requires that a block's *last* instruction be a terminator and that
    // branch targets be in bounds. And because no block's last instruction is
    // ever a branch, no block except the dummy entry has a registered
    // predecessor — so the verifier's greatest-fixpoint "defs dominate uses"
    // starts every non-entry block at TOP and never rejects a register the
    // corridor or a predecessor defined. That is what lets the register file
    // be the raw machine-value-id space instead of a renumbered one.
    const DUMMY: VmBlockId = 0;
    const CORRIDOR: VmBlockId = 1;
    const DECLINE: VmBlockId = 2;
    const PRINT_CHECK: VmBlockId = 3;
    const PRINT_FALL: VmBlockId = 4;
    const PRINT_BODY: VmBlockId = 5;
    const PRINT_RET: VmBlockId = 6;
    let mut blocks: Vec<Vec<Instr>> = vec![
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    let mut markers: Vec<Marker> = Vec::new();
    let mut consts: Vec<Constant> = Vec::new();
    let k_zero: ConstIdx = 0;
    consts.push(Constant::Int(0));
    let k_undef: ConstIdx = consts.len() as ConstIdx;
    consts.push(Constant::Undefined);
    let k_print: ConstIdx = consts.len() as ConstIdx;
    consts.push(Constant::Str("print".to_string()));

    // A closure that appends one instruction plus the markers its opcode
    // requires, so the module always satisfies verifier rule 5.
    let mut push = |blocks: &mut Vec<Vec<Instr>>,
                    markers: &mut Vec<Marker>,
                    bi: VmBlockId,
                    instr: Instr| {
        let off = blocks[bi as usize].len() as u32;
        let op = instr.opcode();
        if op.may_allocate() {
            markers.push(Marker { pc: Pc::new(bi, off), kind: MarkerKind::Alloc });
        }
        if op.may_call() {
            markers.push(Marker { pc: Pc::new(bi, off), kind: MarkerKind::Call });
        }
        if op.is_safepoint() {
            markers.push(Marker { pc: Pc::new(bi, off), kind: MarkerKind::Safepoint });
        }
        blocks[bi as usize].push(instr);
    };

    // Block 0: the dummy entry. A C1 entry-resume handoff that lands here
    // (PC 0, an empty register file) finds a `Throw` rather than a value, so
    // it declines and keeps the generic report-and-exit instead of answering
    // with a number this receiver never computed.
    push(
        &mut blocks,
        &mut markers,
        DUMMY,
        Instr::Const { dst: 0, k: k_zero },
    );
    push(&mut blocks, &mut markers, DUMMY, Instr::Throw { val: 0 });

    // Block 2: the decline sink. Reached only by corridor filler, i.e. only
    // by a resume at a PC this receiver did not align.
    push(&mut blocks, &mut markers, DECLINE, Instr::Throw { val: scratch });

    // Blocks 3..6: the print tail.
    //
    // A guard transfer reports a *verdict word* to the native frame and drops
    // the VM's value, so the continuation has to produce the program's own
    // output itself. It does that by printing the value the view returns —
    // which, for a program whose entire output is the entry's own scalar
    // print, is exactly the value the program would have printed (the bridge
    // rebinds the entry's return to the printed scalar). A value that is
    // `undefined` is not printed: the driver renders that completion itself,
    // so a silent program stays silent.
    push(
        &mut blocks,
        &mut markers,
        PRINT_CHECK,
        Instr::ToBoolean { dst: r_bool, src: r_val },
    );
    push(
        &mut blocks,
        &mut markers,
        PRINT_CHECK,
        Instr::Jcc { cond: r_bool, target: PRINT_BODY },
    );
    push(
        &mut blocks,
        &mut markers,
        PRINT_CHECK,
        Instr::Jmp { target: PRINT_RET },
    );
    push(
        &mut blocks,
        &mut markers,
        PRINT_FALL,
        Instr::Jmp { target: PRINT_RET },
    );
    // `print` is a *builtin global*: the VM resolves it through the
    // environment walk's builtin fallback, so the tail needs no global
    // environment of its own — which matters, because a transferred frame
    // carries none.
    push(
        &mut blocks,
        &mut markers,
        PRINT_BODY,
        Instr::Str { dst: r_key, k: k_print },
    );
    push(
        &mut blocks,
        &mut markers,
        PRINT_BODY,
        Instr::GetEnv { dst: r_fn, name: r_key },
    );
    push(
        &mut blocks,
        &mut markers,
        PRINT_BODY,
        Instr::Call { dst: r_dst, callee: r_fn, args: vec![r_val] },
    );
    push(
        &mut blocks,
        &mut markers,
        PRINT_BODY,
        Instr::Jmp { target: PRINT_RET },
    );
    push(&mut blocks, &mut markers, PRINT_BODY, Instr::Ret { val: scratch });
    push(&mut blocks, &mut markers, PRINT_RET, Instr::Ret { val: r_val });

    // ---- 6. the CFG blocks -------------------------------------------------
    // R(B) carries the block's instructions; BR(B) carries its terminator and
    // the φ copies of its outgoing edges. TAIL(B, guard) carries the block's
    // *post-guard* instructions and then jumps to BR(B): the corridor enters
    // TAIL, never R(B), so a transferred guard re-runs the instructions after
    // it (the loop increment, the condition, …) before the φ copies and the
    // terminator — which is what resumes a loop instead of skipping to its
    // terminator with stale back-edge operands.
    //
    // A conditional terminator's else arm is the block that *follows* BR(B) in
    // layout order, which is where the VM's `Jcc` fallthrough goes. That block
    // is reserved here as a dedicated else-trampoline so the fallthrough never
    // lands on another block's R(..).
    let mut r_of: BTreeMap<BlockId, VmBlockId> = BTreeMap::new();
    let mut br_of: BTreeMap<BlockId, VmBlockId> = BTreeMap::new();
    let mut tail_of: BTreeMap<(BlockId, InstId), VmBlockId> = BTreeMap::new();
    let needs_else = |b: BlockId| -> bool {
        matches!(view.terminators.get(&b), Some(Terminator::CondBranch { .. }))
    };
    let mut next: VmBlockId = 7;
    for &b in executed.keys() {
        r_of.insert(b, next);
        next += 1;
        br_of.insert(b, next);
        next += 1;
        if needs_else(b) {
            // The dedicated else-trampoline at `br_of[b] + 1`.
            next += 1;
        }
    }
    for &b in guarded_blocks.keys() {
        if !br_of.contains_key(&b) {
            br_of.insert(b, next);
            next += 1;
            if needs_else(b) {
                next += 1;
            }
        }
    }
    // One post-guard tail per guard, laid out after every R/BR block so a
    // `Jmp` to it (from the corridor) never collides with a fallthrough target.
    for &(g, b, _) in &guards {
        tail_of.insert((b, g), next);
        next += 1;
    }
    while (blocks.len() as VmBlockId) < next {
        blocks.push(Vec::new());
    }

    // The φ copies for one outgoing edge, in the φ's own deterministic order.
    let phi_copies = |view: &PcssaFunctionView,
                      target: BlockId,
                      edge: Option<EdgeId>|
     -> Vec<Instr> {
        let mut out = Vec::new();
        let Some(phis) = view.phis.get(&target) else {
            return out;
        };
        for phi in phis {
            let Some(e) = edge else { continue };
            let Some(&operand) = phi.operands.get(&e) else {
                continue;
            };
            out.push(Instr::Mov { dst: reg(phi.result), src: reg(operand) });
        }
        out
    };

    // The single edge from `src` to `tgt`, when the view names exactly one.
    let edge_between = |view: &PcssaFunctionView, src: BlockId, tgt: BlockId| -> Option<EdgeId> {
        let mut found: Option<EdgeId> = None;
        for (&e, &(s, t)) in &view.edges {
            if s == src && t == tgt {
                if found.is_some() {
                    return None; // parallel edges: no unique φ operand set
                }
                found = Some(e);
            }
        }
        found
    };

    for &b in executed.keys() {
        let r = r_of[&b];
        let br = br_of[&b];
        for &iid in view.blocks.get(&b).into_iter().flatten() {
            let Some(inst) = view.insts.get(&iid) else {
                continue;
            };
            let Some(&result) = result_of.get(&iid) else {
                return Err(format!(
                    "aligned receiver: instruction {iid:?} in {b:?} defines no value this \
                     view registers"
                ));
            };
            let Some(lowered) = lower_op(&inst.op, reg(result), &reg, r_zero) else {
                return Err(format!(
                    "aligned receiver: instruction {iid:?} in {b:?} has no bytecode form"
                ));
            };
            push(&mut blocks, &mut markers, r, lowered);
        }
        push(&mut blocks, &mut markers, r, Instr::Jmp { target: br });
        push(&mut blocks, &mut markers, r, Instr::Ret { val: scratch });

        // BR(B): the terminator.
        let Some(term) = view.terminators.get(&b) else {
            return Err(format!("aligned receiver: block {b:?} has no terminator"));
        };
        match term {
            Terminator::Return { value } => {
                // The value rides in one fixed register so every `Return` in
                // the view shares one print tail.
                match value {
                    Some(v) => push(
                        &mut blocks,
                        &mut markers,
                        br,
                        Instr::Mov { dst: r_val, src: reg(*v) },
                    ),
                    None => push(
                        &mut blocks,
                        &mut markers,
                        br,
                        Instr::Const { dst: r_val, k: k_undef },
                    ),
                }
                push(&mut blocks, &mut markers, br, Instr::Jmp { target: PRINT_CHECK });
                push(&mut blocks, &mut markers, br, Instr::Ret { val: scratch });
            }
            Terminator::Jump { target } => {
                for c in phi_copies(view, *target, edge_between(view, b, *target)) {
                    push(&mut blocks, &mut markers, br, c);
                }
                let tgt = r_of.get(target).copied().ok_or_else(|| {
                    format!(
                        "aligned receiver: jump target {target:?} of {b:?} is not lowered \
                         ({} blocks are)",
                        executed.len()
                    )
                })?;
                push(&mut blocks, &mut markers, br, Instr::Jmp { target: tgt });
                push(&mut blocks, &mut markers, br, Instr::Ret { val: scratch });
            }
            Terminator::CondBranch { cond, then, r#else } => {
                // The then arm gets its own trampoline so its φ copies run
                // only on that arm; the else arm is the block that follows
                // BR(B), which is where the `Jcc` fallthrough lands.
                let then_tramp = next;
                next += 1;
                let else_tramp = br + 1;
                while (blocks.len() as VmBlockId) <= then_tramp {
                    blocks.push(Vec::new());
                }
                let else_tgt = r_of.get(r#else).copied().ok_or_else(|| {
                    format!("aligned receiver: else target {:?} of {b:?} is not lowered ({} blocks are)", r#else, executed.len())
                })?;
                let then_tgt = r_of.get(then).copied().ok_or_else(|| {
                    format!("aligned receiver: then target {then:?} of {b:?} is not lowered ({} blocks are)", executed.len())
                })?;
                push(
                    &mut blocks,
                    &mut markers,
                    br,
                    Instr::Jcc { cond: reg(*cond), target: then_tramp },
                );
                push(&mut blocks, &mut markers, br, Instr::Ret { val: scratch });
                for c in phi_copies(view, *r#else, edge_between(view, b, *r#else)) {
                    push(&mut blocks, &mut markers, else_tramp, c);
                }
                push(&mut blocks, &mut markers, else_tramp, Instr::Jmp { target: else_tgt });
                push(&mut blocks, &mut markers, else_tramp, Instr::Ret { val: scratch });
                for c in phi_copies(view, *then, edge_between(view, b, *then)) {
                    push(&mut blocks, &mut markers, then_tramp, c);
                }
                push(&mut blocks, &mut markers, then_tramp, Instr::Jmp { target: then_tgt });
                push(&mut blocks, &mut markers, then_tramp, Instr::Ret { val: scratch });
            }
            Terminator::Unreachable => {
                // A continuation that reaches a point the admission itself
                // proved unreachable declines rather than answering.
                push(&mut blocks, &mut markers, br, Instr::Jmp { target: DECLINE });
                push(&mut blocks, &mut markers, br, Instr::Ret { val: scratch });
            }
            _ => unreachable!("non-re-executable terminators are refused above"),
        }
    }

    // BR(B) for a guarded block the VM reaches only through the corridor.
    for &b in guarded_blocks.keys() {
        if executed.contains_key(&b) {
            continue;
        }
        let br = br_of[&b];
        let Some(term) = view.terminators.get(&b) else {
            return Err(format!("aligned receiver: block {b:?} has no terminator"));
        };
        match term {
            Terminator::Return { value } => {
                match value {
                    Some(v) => push(
                        &mut blocks,
                        &mut markers,
                        br,
                        Instr::Mov { dst: r_val, src: reg(*v) },
                    ),
                    None => push(
                        &mut blocks,
                        &mut markers,
                        br,
                        Instr::Const { dst: r_val, k: k_undef },
                    ),
                }
                push(&mut blocks, &mut markers, br, Instr::Jmp { target: PRINT_CHECK });
                push(&mut blocks, &mut markers, br, Instr::Ret { val: scratch });
            }
            Terminator::Jump { target } => {
                for c in phi_copies(view, *target, edge_between(view, b, *target)) {
                    push(&mut blocks, &mut markers, br, c);
                }
                let tgt = r_of.get(target).copied().ok_or_else(|| {
                    format!(
                        "aligned receiver: jump target {target:?} of {b:?} is not lowered \
                         ({} blocks are)",
                        executed.len()
                    )
                })?;
                push(&mut blocks, &mut markers, br, Instr::Jmp { target: tgt });
                push(&mut blocks, &mut markers, br, Instr::Ret { val: scratch });
            }
            Terminator::CondBranch { cond, then, r#else } => {
                let then_tramp = next;
                next += 1;
                let else_tramp = br + 1;
                while (blocks.len() as VmBlockId) <= then_tramp {
                    blocks.push(Vec::new());
                }
                push(
                    &mut blocks,
                    &mut markers,
                    br,
                    Instr::Jcc { cond: reg(*cond), target: then_tramp },
                );
                push(&mut blocks, &mut markers, br, Instr::Ret { val: scratch });
                for c in phi_copies(view, *r#else, edge_between(view, b, *r#else)) {
                    push(&mut blocks, &mut markers, else_tramp, c);
                }
                let else_tgt = r_of.get(r#else).copied().ok_or_else(|| {
                    format!("aligned receiver: else target {:?} of {b:?} is not lowered ({} blocks are)", r#else, executed.len())
                })?;
                push(&mut blocks, &mut markers, else_tramp, Instr::Jmp { target: else_tgt });
                push(&mut blocks, &mut markers, else_tramp, Instr::Ret { val: scratch });
                for c in phi_copies(view, *then, edge_between(view, b, *then)) {
                    push(&mut blocks, &mut markers, then_tramp, c);
                }
                let then_tgt = r_of.get(then).copied().ok_or_else(|| {
                    format!("aligned receiver: then target {then:?} of {b:?} is not lowered ({} blocks are)", executed.len())
                })?;
                push(&mut blocks, &mut markers, then_tramp, Instr::Jmp { target: then_tgt });
                push(&mut blocks, &mut markers, then_tramp, Instr::Ret { val: scratch });
            }
            Terminator::Unreachable => {
                push(&mut blocks, &mut markers, br, Instr::Jmp { target: DECLINE });
                push(&mut blocks, &mut markers, br, Instr::Ret { val: scratch });
            }
            _ => unreachable!("non-re-executable terminators are refused above"),
        }
    }

    // ---- 6b. the post-guard tails -----------------------------------------
    //
    // TAIL(B, guard) re-runs the block's instructions *after* the guard, in
    // order, then jumps to BR(B). Each operand is either live-in (carried by
    // the transfer record), the protected op's freshly recomputed result, or
    // an earlier tail result, so re-running them reproduces exactly the state
    // the native frame would have produced had the guard not fired. The φ
    // copies in BR(B) then run with fresh back-edge operands. This is the loop
    // continuation: a `for`/`while` body's increment and test are the post-guard
    // instructions, and skipping them (the old behaviour) left the induction
    // variable stale after the transfer.
    for &(g, b, _) in &guards {
        let tail = tail_of[&(b, g)];
        let br = br_of[&b];
        let Some(block_insts) = view.blocks.get(&b) else { continue };
        let Some(guard_pos) = block_insts.iter().position(|&i| i == g) else { continue };
        for &iid in block_insts.iter().skip(guard_pos + 1) {
            let Some(inst) = view.insts.get(&iid) else {
                continue;
            };
            let Some(&result) = result_of.get(&iid) else {
                return Err(format!(
                    "aligned receiver: post-guard instruction {iid:?} in {b:?} defines no value \
                     this view registers"
                ));
            };
            let Some(lowered) = lower_op(&inst.op, reg(result), &reg, r_zero) else {
                return Err(format!(
                    "aligned receiver: post-guard instruction {iid:?} in {b:?} has no bytecode form"
                ));
            };
            push(&mut blocks, &mut markers, tail, lowered);
        }
        push(&mut blocks, &mut markers, tail, Instr::Jmp { target: br });
        push(&mut blocks, &mut markers, tail, Instr::Ret { val: scratch });
    }

    // ---- 7. the corridor ---------------------------------------------------
    //
    // One instruction per PC-SSA InstId, at offset = InstId, with
    // `base_pc = 1 << 32` so `Pc::from_u64(base_pc + i)` is `Pc{1, i}`.
    //
    // SEV-1 (2026-12-23) — read this before changing anything here. The
    // corridor is published so a guarded admission can be *admitted* (the
    // producer emits its C4 records only beside a published PC) and so a
    // failed guard *declines* instead of trapping. It is **not** an answer
    // path: `backend::metal_dispatch::receive_transfer` refuses every resume
    // whose published receiver is one of these modules
    // (`is_aligned_receiver_module`), because the corridor cannot reconstruct
    // the program's value for the shape it was built for.
    //
    // The reason is a loss in the view, not in this lowering. A source `| 0`
    // is `Op::I32Wrap`, and the bridge lowers `I32Wrap` of an int-typed value
    // to the identity (`bin/jx/llvm_entry.rs`): sound where the machine word
    // already *is* the i32, which is exactly what a failed guard disproves.
    // `var t = (a*b)|0` and `var t = a*b` therefore produce byte-identical
    // views (differing only by a dead `const 0`), and they need different
    // answers — ToInt32(a*b) and a*b — precisely in the case the guard fires
    // for. So a guard transfer must reach the JX-VM, which runs the program's
    // own bytecode (with the `| 0` in it). When the bridge carries the
    // truncation into the view as an explicit `Convert{I64, I32}`, this
    // module's re-execution becomes faithful again and the gate can go.
    let max_guard = guards.iter().map(|&(g, _, _)| g.0).max().unwrap_or(0);
    let corridor_len = max_guard as usize + 2;
    let guard_at: BTreeMap<u32, (InstId, BlockId, InstId)> =
        guards.iter().map(|&(g, b, p)| (g.0, (g, b, p))).collect();
    let mut guard_pcs: BTreeMap<u32, Pc> = BTreeMap::new();
    for off in 0..corridor_len as u32 {
        if let Some(&(g, block, protected)) = guard_at.get(&off) {
            let Some(inst) = view.insts.get(&protected) else {
                return Err(format!(
                    "aligned receiver: guard {g:?}'s protected instruction {protected:?} is absent"
                ));
            };
            let Some(lowered) = lower_op(&inst.op, reg(result_of[&protected]), &reg, r_zero) else {
                return Err(format!(
                    "aligned receiver: guard {g:?} protects {protected:?}, which has no \
                     re-executable bytecode form ({:?})",
                    inst.op
                ));
            };
            push(&mut blocks, &mut markers, CORRIDOR, lowered);
            guard_pcs.insert(g.0, Pc::new(CORRIDOR, off));
            continue;
        }
        // The jump that carries the guarded op's continuation. It sits at
        // `guard + 1`, which the adjacency check above proved free. It goes to
        // the guard's post-guard tail, which re-runs the block's instructions
        // after the guard and then falls into BR(B) for the φ copies and the
        // terminator — so a transferred guard resumes the loop instead of
        // jumping straight to the terminator with stale back-edge state.
        let follow: Option<(InstId, BlockId, InstId)> = guard_at
            .iter()
            .find(|(&g, _)| g + 1 == off)
            .map(|(_, v)| *v);
        if let Some((g, block, _)) = follow {
            let tail = tail_of
                .get(&(block, g))
                .copied()
                .ok_or_else(|| format!("aligned receiver: guard block {block:?} is not lowered"))?;
            push(&mut blocks, &mut markers, CORRIDOR, Instr::Jmp { target: tail });
            continue;
        }
        // Filler. A resume here is a resume at a PC this receiver did not
        // align, so it goes to the decline sink rather than running on.
        push(&mut blocks, &mut markers, CORRIDOR, Instr::Jmp { target: DECLINE });
    }

    // ---- 8. assemble -------------------------------------------------------
    let receiver_fn = BytecodeFunction {
        name: ALIGNED_RECEIVER_NAME.into(),
        param_count: 0,
        register_count,
        constants: consts,
        blocks: blocks.into_iter().map(|instrs| Block { instrs }).collect(),
        handlers: Vec::new(),
        markers,
        src_map: Vec::new(),
    };
    let dummy_fn = BytecodeFunction {
        name: ALIGNED_RECEIVER_DUMMY_NAME.into(),
        param_count: 0,
        register_count: 1,
        constants: vec![Constant::Int(0)],
        blocks: vec![Block {
            instrs: vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
        }],
        handlers: Vec::new(),
        markers: Vec::new(),
        src_map: Vec::new(),
    };
    let module = BytecodeModule::new(vec![dummy_fn, receiver_fn], 1);
    verify_module(&module).map_err(|errs| {
        format!(
            "aligned receiver failed VM verification ({} error(s)): {}",
            errs.len(),
            errs.iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; ")
        )
    })?;

    Ok(AlignedReceiver {
        module,
        base_pc: ALIGNED_BASE_PC,
        guard_pcs,
        register_count,
        guard_count: guards.len(),
    })
}
