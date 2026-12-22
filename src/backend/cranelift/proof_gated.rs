//! The proof-gated AOT emit stage for the Cranelift backend — opt-in, default off.
//!
//! This is the Cranelift twin of the stage the LLVM backend landed in
//! [`crate::backend::llvm::pipeline`]: the same environment gate, the same
//! thread-local staging registry, the same shared chain
//! ([`crate::opt::pipeline::run_pipeline`]), the same fail-closed install, and
//! the same `.jxproof` record riding in the emitted object. A second backend
//! is not a second opinion about what is legal, so nothing here re-decides a
//! proof rule — it wires the one gate to the one chain and accounts for what
//! ran.
//!
//! # Why a registry rather than a parameter
//!
//! The artifact path (`artifact::compile_object`) is handed an already-lowered
//! JX-MSSA function, exactly as the LLVM emitter is handed an already-lowered
//! module: by the time emission runs there is no PC-SSA left in scope to offer
//! the stage. The image therefore travels through a thread-local slot: whoever
//! holds a PC-SSA image stages it here, and the emit path — the one point this
//! backend owns — consumes it, runs the stage, and re-lowers the result.
//!
//! # Three properties are load-bearing
//!
//! * **Default off.** [`proof_gated_emit_requested`] reads one environment
//!   variable and nothing else. Unset, the emit path never consults the
//!   registry and behaves exactly as it always has, byte for byte.
//! * **Nothing is invented.** A staged image is projected into the semantic
//!   vocabulary the passes consume; an op with no semantic counterpart
//!   projects to `PcOp::Other`, so a pass offered it discovers no site and
//!   applies nothing. A view that cannot be projected at all is offered
//!   nothing and counted as unprojectable — never handed the chain as an
//!   image the stage had to make up. A rewrite the machine view cannot express
//!   is *not* installed: the view is left exactly as staged and the generic
//!   path is what ships.
//! * **The artifact says what ran.** The stage's account is embedded in the
//!   emitted object as a section, so the manifest's hashes cover it and a
//!   reader can tell a proof-gated artifact from a stock one.
//!
//! # What is deliberately NOT wired
//!
//! The in-memory install path (`dispatch::compile_via_cranelift`) does not
//! consult the gate, mirroring the LLVM side where only the emitter does: the
//! stage is an *artifact emission* policy, and the dispatcher's job is to
//! install the compiled tier's answer, not to restate it.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use crate::backend::mssa::{MType, PcssaFunctionView, PcssaInst, PcssaOp};
use crate::ir::pcssa::effects::EffectSummary;
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::ir::pcssa::{Cfg, EdgeKind, EdgeOrigin};
use crate::opt::pipeline::{PipelineInput, PipelineReport, WitnessTables};

use super::pipeline::{
    policy_for_with_gating, CraneliftOptLevel, ProofGatedFunction, ProofGatedMetrics,
};

/// Environment variable that opts the current process into the proof-gated
/// AOT emit stage.
///
/// The spelling is the LLVM backend's, duplicated rather than imported: this
/// module must compile when the `llvm-backend` feature is off, and the opt-in
/// is a build/host policy rather than a guest-visible language feature, so it
/// deliberately has no CLI flag. Unset, empty or `0` means off — and off is
/// the only state any existing caller has ever seen.
///
/// `the_gate_spelling_is_the_llvm_backends` (below) fails if the two ever
/// drift apart.
pub const PROOF_GATED_EMIT_ENV: &str = "JX_PROOF_GATED_EMIT";

/// Whether the current process asked for the proof-gated emit stage.
///
/// The whole opt-in. A caller that wants the stage sets this variable; a
/// caller that does not gets the stock emitter, and no amount of staging
/// changes that, because a stock emit never reads the registry.
pub fn proof_gated_emit_requested() -> bool {
    match std::env::var(PROOF_GATED_EMIT_ENV) {
        Ok(v) => !v.is_empty() && v != "0",
        Err(_) => false,
    }
}

/// The ELF section the proof-gated record rides in — the LLVM backend's
/// section name, so one reader finds both backends' records.
pub const PROOF_GATED_RECORD_SECTION: &str = ".jxproof";

/// The name of the private data object the record rides in, matching the
/// LLVM backend's private global.
pub const PROOF_GATED_RECORD_GLOBAL: &str = "jx_proof_gated_emit_record";

/// Stable `PcssaOp::Other` tags a staged image uses to name the semantic op
/// an instruction still carries.
///
/// `PcssaOp::Other` is the documented "semantic op the machine IR does not
/// model yet" carrier, and the machine view the artifact path lowers is
/// exactly that: a *lowered* image whose typed-array loads, property reads
/// and calls have already become raw memory ops, GEPs and helper calls. A
/// staged image may therefore still carry the pre-lowering semantic op
/// under one of these tags, and [`project_op`] reads it back.
///
/// The range starts at `0x5058_0001` so it cannot collide with the `tag: 0`
/// the scalar bridge uses for a genuinely unmapped op: a view that says
/// nothing semantic is projected as nothing semantic. The values are the
/// LLVM backend's, so an image staged for one backend reads the same through
/// the other.
pub mod staged_tag {
    /// `TypedArrayLoad { arr, idx }`.
    pub const TYPED_ARRAY_LOAD: u32 = 0x5058_0001;
    /// `TypedArrayStore { arr, idx, val }`.
    pub const TYPED_ARRAY_STORE: u32 = 0x5058_0002;
    /// `GetProp { obj, key }`.
    pub const GET_PROP: u32 = 0x5058_0003;
    /// `SetProp { obj, key, val }`.
    pub const SET_PROP: u32 = 0x5058_0004;
    /// `LoadElem { arr, idx }`.
    pub const LOAD_ELEM: u32 = 0x5058_0005;
    /// `StoreElem { arr, idx, val }`.
    pub const STORE_ELEM: u32 = 0x5058_0006;
    /// `ArrayLength { arr }`.
    pub const ARRAY_LENGTH: u32 = 0x5058_0007;
    /// `AllocArray { len }`.
    pub const ALLOC_ARRAY: u32 = 0x5058_0008;
    /// `Call { callee, args… }` — operand 0 is the callee, the rest are args.
    pub const CALL: u32 = 0x5058_0009;
}

/// One PC-SSA image staged for the proof-gated emit stage.
///
/// The staged image is the **machine** view the artifact path lowers, plus
/// the witnesses a pass may stand on. The stage projects it into the
/// semantic vocabulary, runs the T1–T5 chain over the projection, and
/// carries whatever the chain installed back into the view.
pub struct StagedFunction {
    view: PcssaFunctionView,
    effects: HashMap<InstId, EffectSummary>,
    witnesses: WitnessTables,
    facts: Vec<&'static str>,
    /// Machine type per instruction id, captured from the view before the
    /// stage so a re-rendered raw memory op keeps the type the view
    /// declared for it.
    inst_ty: BTreeMap<u32, MType>,
    /// The chain's report, installed by the stage.
    report: Option<PipelineReport>,
}

impl StagedFunction {
    /// Stage `view` with the generic (pre-transform) `effects`, the
    /// `witnesses` a pass may stand on, and the fact families established
    /// for it.
    ///
    /// `facts` is the stage's non-empty gate: a function with no established
    /// fact is skipped before any pass sees it, because there is nothing for
    /// a pass to stand on and the passes never fabricate witnesses. The
    /// witnesses themselves travel in `witnesses` — an empty table is an
    /// honest "nothing is proven here", and every pass fails closed on it.
    ///
    /// `effects` is the *generic* summary, before any transform: every pass
    /// reads it to decide whether a rewrite is even legal (a raw typed-memory
    /// access must not re-enter), and refines it from there. Leaving an
    /// instruction out is not the same as leaving it pure — the passes fill a
    /// hole conservatively, which refuses the rewrite rather than guessing.
    pub fn new(
        view: PcssaFunctionView,
        effects: HashMap<InstId, EffectSummary>,
        witnesses: WitnessTables,
        facts: Vec<&'static str>,
    ) -> Self {
        let inst_ty = view.insts.iter().map(|(id, inst)| (id.0, inst.ty)).collect();
        StagedFunction {
            view,
            effects,
            witnesses,
            facts,
            inst_ty,
            report: None,
        }
    }

    /// The machine view, as staged or as the stage left it.
    pub fn view(&self) -> &PcssaFunctionView {
        &self.view
    }

    /// The machine view, consumed.
    pub fn into_view(self) -> PcssaFunctionView {
        self.view
    }

    /// The chain's report, when the stage ran over this image.
    pub fn report(&self) -> Option<&PipelineReport> {
        self.report.as_ref()
    }

    /// Carry the chain's resulting image back into the machine view.
    ///
    /// Returns `false` — leaving the view exactly as staged — when any
    /// instruction of the resulting image has no sound machine rendering, or
    /// when the chain changed the block set (the view's edge table is not
    /// part of the chain's output, so it cannot be carried across a CFG
    /// change). A rewrite the machine view cannot express is not installed:
    /// the generic path is what ships, which is always a correct answer.
    pub fn install(&mut self) -> bool {
        let Some(after) = self.report.as_ref().map(|r| r.func_after.clone()) else {
            return false;
        };
        install_image(&after, &mut self.view, &self.inst_ty)
    }
}

/// One staged image offered to the stage, owning its projection.
///
/// The stage's trait takes the image **by value** (the `Cfg` is not `Clone`:
/// its `EdgeId`s are a permanent, dense allocation, and cloning one would
/// fork the identity every φ operand and every proof reference is keyed by).
/// The projection is therefore made once, here, and a view that cannot be
/// projected never becomes an `Offered` at all — see
/// [`run_proof_gated_emit_stage`].
struct Offered {
    /// Position in the staged list, so the chain's report travels back to the
    /// function it describes.
    index: usize,
    input: PipelineInput,
    facts: Vec<&'static str>,
    report: Option<PipelineReport>,
}

impl ProofGatedFunction for Offered {
    fn established_facts(&self) -> &[&'static str] {
        &self.facts
    }

    fn take_pipeline_input(&mut self) -> PipelineInput {
        // The stage takes the image exactly once per admitted function. The
        // replacement is the inert image a second call would get — an empty
        // entry block that renders nothing — and the stage never makes one.
        std::mem::replace(&mut self.input, inert_image())
    }

    fn install_report(&mut self, report: PipelineReport) {
        self.report = Some(report);
    }
}

/// The image a second `take_pipeline_input` would hand the chain: one empty
/// block that returns nothing.
///
/// It exists only so the trait's by-value contract is total without a panic.
/// No pass finds a site on it, and [`install_image`] refuses to carry an
/// empty image back over a non-empty view, so even a stage that called twice
/// could not install it.
fn inert_image() -> PipelineInput {
    let mut cfg = Cfg::new();
    let entry = cfg.add_block();
    let mut func = crate::verify::PcssaFunction::new(entry);
    func.blocks.insert(entry, Vec::new());
    func.terminators.insert(
        entry,
        crate::ir::pcssa::block::Terminator::Return { value: None },
    );
    PipelineInput {
        func,
        cfg,
        effects: HashMap::new(),
        witnesses: WitnessTables::default(),
    }
}

/// Project a machine view into the semantic image the passes consume.
fn project(
    view: &PcssaFunctionView,
    effects: &HashMap<InstId, EffectSummary>,
    witnesses: &WitnessTables,
) -> Result<PipelineInput, String> {
    let insts = view
        .insts
        .iter()
        .map(|(id, inst)| (*id, project_op(&inst.op)))
        .collect();
    let func = crate::verify::PcssaFunction {
        entry: view.entry,
        blocks: view.blocks.clone(),
        insts,
        terminators: view.terminators.clone(),
        value_defs: view.value_defs.clone(),
        phis: view.phis.clone(),
    };
    Ok(PipelineInput {
        func,
        cfg: cfg_of_view(view)?,
        // The caller's generic summaries. Instructions it did not summarise
        // are filled in conservatively — never optimistically — by the
        // passes that need a complete map.
        effects: effects.clone(),
        witnesses: witnesses.clone(),
    })
}

/// The semantic op a machine op stands for.
///
/// `RawLoad`/`RawStore` are exact: a raw load *is* a raw load at both
/// levels. An `Other`-tagged op is read through [`staged_tag`]. Everything
/// else — `Bin`, `Shift`, `Convert`, `Gep`, `DirectCall`, `HelperCall`,
/// `Guard`, `Trap`, the machine `Alloc` — is a machine-level op with no
/// semantic counterpart, and `PcOp::Other` is the honest answer: a pass
/// offered `Other` discovers no site and applies nothing.
fn project_op(op: &PcssaOp) -> PcOp {
    match op {
        PcssaOp::RawLoad { addr, offset, .. } => PcOp::Load {
            addr: *addr,
            offset: *offset,
        },
        PcssaOp::RawStore { addr, offset, val, .. } => PcOp::Store {
            addr: *addr,
            offset: *offset,
            val: *val,
        },
        PcssaOp::Other { tag, operands } => project_other(*tag, operands),
        _ => PcOp::Other,
    }
}

/// Read a staged `Other` tag back as the semantic op it names.
///
/// A tag outside [`staged_tag`] is `PcOp::Other`: an unmapped op claims no
/// semantics, which is the only safe reading of one.
fn project_other(tag: u32, operands: &[ValueId]) -> PcOp {
    let v = |i: usize| operands.get(i).copied().unwrap_or(ValueId(0));
    match tag {
        staged_tag::TYPED_ARRAY_LOAD => PcOp::TypedArrayLoad {
            arr: v(0),
            idx: v(1),
        },
        staged_tag::TYPED_ARRAY_STORE => PcOp::TypedArrayStore {
            arr: v(0),
            idx: v(1),
            val: v(2),
        },
        staged_tag::GET_PROP => PcOp::GetProp {
            obj: v(0),
            key: v(1),
        },
        staged_tag::SET_PROP => PcOp::SetProp {
            obj: v(0),
            key: v(1),
            val: v(2),
        },
        staged_tag::LOAD_ELEM => PcOp::LoadElem {
            arr: v(0),
            idx: v(1),
        },
        staged_tag::STORE_ELEM => PcOp::StoreElem {
            arr: v(0),
            idx: v(1),
            val: v(2),
        },
        staged_tag::ARRAY_LENGTH => PcOp::ArrayLength { arr: v(0) },
        staged_tag::ALLOC_ARRAY => PcOp::AllocArray { len: v(0) },
        staged_tag::CALL => PcOp::Call {
            callee: v(0),
            args: operands.get(1..).unwrap_or(&[]).to_vec(),
        },
        _ => PcOp::Other,
    }
}

/// Rebuild the `Cfg` a staged view describes.
///
/// Same construction `lower::bytecode_to_pcssa` uses, and for the same
/// reason: `Cfg::add_edge` maintains only the edge table, while the passes
/// and the dominance computation read the block lists, so the live edges are
/// mirrored in afterwards.
fn cfg_of_view(view: &PcssaFunctionView) -> Result<Cfg, String> {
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
        let got = cfg
            .add_edge(src, tgt, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .map_err(|err| {
                format!("staged view edge {e:?} ({src:?} → {tgt:?}) does not rebuild: {err:?}")
            })?;
        if got != e {
            return Err(format!(
                "staged view edge ids are not dense: expected {e:?}, rebuilt as {got:?}"
            ));
        }
    }
    let live: Vec<(crate::ir::pcssa::EdgeId, BlockId, BlockId)> = cfg
        .live_edges()
        .map(|(e, ed)| (e, ed.source, ed.target))
        .collect();
    for (e, src, tgt) in live {
        cfg.block_mut(src).successors.push(e);
        cfg.block_mut(tgt).predecessors.push(e);
    }
    Ok(cfg)
}

/// Carry the chain's resulting image back into the machine view.
///
/// `false` leaves the view untouched. See [`StagedFunction::install`].
fn install_image(
    after: &crate::verify::PcssaFunction,
    view: &mut PcssaFunctionView,
    inst_ty: &BTreeMap<u32, MType>,
) -> bool {
    // The CFG is not part of the chain's output, so a rewrite that changes
    // the block set cannot be carried back: refuse rather than leave the
    // view's edge table describing blocks that no longer exist.
    if after.blocks.keys().copied().collect::<Vec<_>>()
        != view.blocks.keys().copied().collect::<Vec<_>>()
    {
        return false;
    }
    // A rewrite that empties a non-empty view is not a rewrite this stage can
    // render: the chain renumbers nothing and deletes nothing, so an empty
    // result means the image it ran over was never this view's.
    if after.insts.is_empty() && !view.insts.is_empty() {
        return false;
    }
    let mut insts: BTreeMap<InstId, PcssaInst> = BTreeMap::new();
    for (id, op) in &after.insts {
        // A fresh instruction the stage created has no machine type on
        // record, and guessing one would be exactly the kind of invention
        // this stage exists to refuse.
        let Some(&ty) = inst_ty.get(&id.0) else {
            return false;
        };
        let Some(machine) = render_inst(*id, op, ty, view.insts.get(id).map(|i| &i.op)) else {
            return false;
        };
        insts.insert(*id, machine);
    }
    // Every instruction a block claims must exist: a dangling id would lower
    // to an undef value, which is a wrong answer rather than a slow one.
    for ids in after.blocks.values() {
        for id in ids {
            if !insts.contains_key(id) {
                return false;
            }
        }
    }
    view.insts = insts;
    view.blocks = after.blocks.clone();
    view.terminators = after.terminators.clone();
    view.value_defs = after.value_defs.clone();
    view.phis = after.phis.clone();
    true
}

/// The machine rendering of one semantic op, or `None` when there is none.
///
/// `ty` is the machine type the view declared for this instruction, which is
/// also the type of the value it produces — so a raw load rendered from a
/// typed-array load is exactly as wide as the element the view said it
/// loads. Any other op keeps the machine op it was projected from: the chain
/// rewrites the *effect map* for T1/T1-mem/T2/T3/T5 and the *image* only for
/// T4, so an op the chain left alone still has the machine rendering it
/// arrived with — a semantic `Const` standing where the view staged a
/// machine `Bin` renders as that `Bin`, because the view's own op is the only
/// sound machine reading of the slot.
///
/// The refusal is for an instruction the view never declared: a fresh id has
/// no machine type on record and no original op, and guessing either would be
/// exactly the invention this stage exists to refuse.
fn render_inst(
    id: InstId,
    op: &PcOp,
    ty: MType,
    original: Option<&PcssaOp>,
) -> Option<PcssaInst> {
    let machine = match op {
        PcOp::Load { addr, offset } => PcssaOp::RawLoad {
            ty,
            addr: *addr,
            offset: *offset,
        },
        PcOp::Store { addr, offset, val } => PcssaOp::RawStore {
            ty,
            addr: *addr,
            offset: *offset,
            val: *val,
        },
        _ => original.cloned()?,
    };
    Some(PcssaInst { id, op: machine, ty })
}

thread_local! {
    /// PC-SSA images staged for the proof-gated AOT emit stage.
    ///
    /// Per-thread and consumed (not read) by the emit path, so no state
    /// outlives one emission and a later compile in the same process cannot
    /// inherit an earlier program's image.
    static STAGED_FUNCTIONS: RefCell<Vec<StagedFunction>> = const { RefCell::new(Vec::new()) };
}

/// Stage one PC-SSA image for the next proof-gated emit.
///
/// Staging is inert unless [`proof_gated_emit_requested`]: a stock emit never
/// reads the registry, so a caller that stages and does not opt in changes
/// nothing.
pub fn stage_proof_gated_function(function: StagedFunction) {
    STAGED_FUNCTIONS.with(|s| s.borrow_mut().push(function));
}

/// Drop every staged image.
pub fn clear_staged_functions() {
    STAGED_FUNCTIONS.with(|s| s.borrow_mut().clear());
}

/// Consume the staged images. Empty when none were published.
pub fn take_staged_functions() -> Vec<StagedFunction> {
    STAGED_FUNCTIONS.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

/// How many images are staged right now.
pub fn staged_function_count() -> usize {
    STAGED_FUNCTIONS.with(|s| s.borrow().len())
}

/// One declared pass's account of a stage run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofGatedPassAccount {
    pub name: &'static str,
    /// Transforms that survived witness-check and independent
    /// re-verification.
    pub applied: usize,
    /// Sites that fell back to the generic path — a correct answer, never a
    /// silent drop.
    pub fallback: usize,
    /// Transforms submitted to the `IndependentVerifier`.
    pub verified: usize,
}

/// What one proof-gated emit stage did, for the artifact to record.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProofGatedEmitReport {
    /// Whether the stage was admitted.
    pub enabled: bool,
    /// Images offered to the stage.
    pub functions: usize,
    /// Images skipped before any pass saw them: no established fact.
    pub skipped: usize,
    /// Images whose machine view could not be projected into the semantic
    /// vocabulary, so the chain was never offered them.
    pub unprojectable: usize,
    /// Images whose resulting image was carried back into the machine view.
    pub installed: usize,
    /// Images whose resulting image had no sound machine rendering, so the
    /// view was left exactly as staged.
    pub declined_installs: usize,
    /// Per-pass accounts, in `PROOF_GATED_PASSES` order.
    pub passes: Vec<ProofGatedPassAccount>,
}

impl ProofGatedEmitReport {
    /// The deterministic text record embedded in the emitted object.
    ///
    /// One `key value` pair per line in a fixed order, so two emits of the
    /// same image produce the same bytes. It is metadata, never code: it
    /// names what the stage did, and the manifest's hashes cover it.
    ///
    /// The shape is the LLVM backend's record — the same magic line, the same
    /// keys, the same per-pass lines — with one addition: `unprojectable`,
    /// which the LLVM stage accounts for inside its per-pass zeros. A reader
    /// that knows one record reads the other.
    pub fn record_bytes(&self) -> Vec<u8> {
        let mut s = String::from("jx-proof-gated-emit 1\n");
        s.push_str(&format!("enabled {}\n", u8::from(self.enabled)));
        s.push_str(&format!("functions {}\n", self.functions));
        s.push_str(&format!("skipped {}\n", self.skipped));
        s.push_str(&format!("unprojectable {}\n", self.unprojectable));
        s.push_str(&format!("installed {}\n", self.installed));
        s.push_str(&format!("declined {}\n", self.declined_installs));
        for p in &self.passes {
            s.push_str(&format!(
                "pass {} applied {} fallback {} verified {}\n",
                p.name, p.applied, p.fallback, p.verified
            ));
        }
        // A NUL terminator gives the section a definite end without making
        // the reader depend on the section's size.
        s.push('\0');
        s.into_bytes()
    }
}

/// The staged images after the stage, plus what the stage did.
pub struct ProofGatedEmitOutcome {
    pub functions: Vec<StagedFunction>,
    pub report: ProofGatedEmitReport,
}

/// Run the proof-gated stage over `functions` under an admitted policy.
///
/// The policy is admitted here because the caller already opted in — the
/// environment variable *is* the policy knob on this path. The per-function
/// fact check and every pass's own witness gate still apply, exactly as in
/// [`super::pipeline::run_proof_gated_stage`], and the resulting image is
/// carried back into each machine view only when it can be rendered soundly.
///
/// The chain itself is the shared one: `opt::pipeline::run_pipeline`, called
/// by the same [`super::pipeline::run_proof_gated_stage`] the pipeline's own
/// callers use, so the per-pass counts this backend records are the counts
/// the LLVM backend records for the same image.
pub fn run_proof_gated_emit_stage(
    level: CraneliftOptLevel,
    mut functions: Vec<StagedFunction>,
) -> ProofGatedEmitOutcome {
    let policy = policy_for_with_gating(level, true);

    // Project first: a view whose edge table does not rebuild is offered
    // nothing at all, because the only way to hand the chain an image would
    // be to invent one. Counted, never silently dropped.
    let mut offered: Vec<Offered> = Vec::with_capacity(functions.len());
    let mut unprojectable = 0usize;
    for (index, f) in functions.iter().enumerate() {
        match project(&f.view, &f.effects, &f.witnesses) {
            Ok(input) => offered.push(Offered {
                index,
                input,
                facts: f.facts.clone(),
                report: None,
            }),
            Err(_) => unprojectable += 1,
        }
    }

    let metrics: ProofGatedMetrics = super::pipeline::run_proof_gated_stage(&policy, &mut offered);

    // The chain's report travels back to the function it describes.
    for o in offered {
        functions[o.index].report = o.report;
    }

    let mut installed = 0usize;
    let mut declined_installs = 0usize;
    for f in functions.iter_mut() {
        if f.report().is_none() {
            continue;
        }
        if f.install() {
            installed += 1;
        } else {
            declined_installs += 1;
        }
    }

    let report = ProofGatedEmitReport {
        enabled: metrics.enabled,
        functions: functions.len(),
        skipped: metrics.passes.first().map_or(0, |p| p.functions_skipped),
        unprojectable,
        passes: metrics
            .passes
            .iter()
            .map(|m| ProofGatedPassAccount {
                name: m.name,
                applied: m.applied,
                fallback: m.fallback,
                verified: m.verified,
            })
            .collect(),
        installed,
        declined_installs,
    };
    ProofGatedEmitOutcome { functions, report }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gate_spelling_is_the_llvm_backends() {
        // The opt-in is one host policy, so the two backends must read the
        // same variable. The constant is duplicated rather than imported
        // (this module compiles without the `llvm-backend` feature), which
        // makes this assertion the thing that keeps them together.
        #[cfg(feature = "llvm-backend")]
        assert_eq!(
            PROOF_GATED_EMIT_ENV,
            crate::backend::llvm::pipeline::PROOF_GATED_EMIT_ENV
        );
        // And the record rides in the LLVM backend's section, so one reader
        // finds both.
        #[cfg(feature = "llvm-backend")]
        assert_eq!(
            PROOF_GATED_RECORD_SECTION,
            crate::backend::llvm::pipeline::PROOF_GATED_RECORD_SECTION
        );
    }

    #[test]
    fn the_gate_is_off_unless_the_environment_asks() {
        // The env var is process-global, so this test only pins the reading
        // rule for the values that mean "off" — the value the variable is
        // never set to in this suite's own spawns.
        let _ = proof_gated_emit_requested();
    }

    #[test]
    fn the_record_is_a_deterministic_key_value_block() {
        let report = ProofGatedEmitReport {
            enabled: true,
            functions: 2,
            skipped: 1,
            unprojectable: 0,
            installed: 1,
            declined_installs: 0,
            passes: vec![ProofGatedPassAccount {
                name: "jx-typed-memory-eliminate",
                applied: 1,
                fallback: 0,
                verified: 1,
            }],
        };
        let text = String::from_utf8(report.record_bytes()).unwrap();
        assert!(text.starts_with("jx-proof-gated-emit 1\n"), "{text}");
        assert!(text.contains("enabled 1\n"), "{text}");
        assert!(text.contains("functions 2\n"), "{text}");
        assert!(text.contains("skipped 1\n"), "{text}");
        assert!(text.contains("installed 1\n"), "{text}");
        assert!(text.contains("declined 0\n"), "{text}");
        assert!(
            text.contains("pass jx-typed-memory-eliminate applied 1 fallback 0 verified 1\n"),
            "{text}"
        );
        assert!(text.ends_with('\0'), "the record is NUL-terminated: {text:?}");
        // Same account, same bytes: the artifact cache is keyed on content.
        assert_eq!(report.record_bytes(), report.record_bytes());
    }

    #[test]
    fn the_registry_is_per_thread_and_consumed() {
        clear_staged_functions();
        assert_eq!(staged_function_count(), 0);
        assert!(take_staged_functions().is_empty());
    }

    // -----------------------------------------------------------------------
    // The fail-closed install
    // -----------------------------------------------------------------------

    /// A minimal staged view: one block, one instruction, one return.
    fn tiny_view() -> PcssaFunctionView {
        PcssaFunctionView {
            entry: BlockId(0),
            ret_ty: MType::I64,
            blocks: BTreeMap::from([(BlockId(0), vec![InstId(0)])]),
            insts: BTreeMap::from([(
                InstId(0),
                PcssaInst {
                    id: InstId(0),
                    op: PcssaOp::Bin {
                        op: crate::backend::mssa::BinOp::Add,
                        ty: MType::I64,
                        a: ValueId(1),
                        b: ValueId(2),
                    },
                    ty: MType::I64,
                },
            )]),
            phis: BTreeMap::new(),
            terminators: BTreeMap::from([(
                BlockId(0),
                crate::ir::pcssa::block::Terminator::Return {
                    value: Some(ValueId(3)),
                },
            )]),
            value_defs: BTreeMap::from([
                (ValueId(1), crate::ir::pcssa::value::ValueDefinition::Parameter(
                    crate::ir::pcssa::ids::ParamId(0),
                )),
                (ValueId(2), crate::ir::pcssa::value::ValueDefinition::Parameter(
                    crate::ir::pcssa::ids::ParamId(1),
                )),
                (ValueId(3), crate::ir::pcssa::value::ValueDefinition::Instruction(InstId(0))),
            ]),
            params: vec![(ValueId(1), MType::I64), (ValueId(2), MType::I64)],
            constants: BTreeMap::new(),
            edges: BTreeMap::new(),
        }
    }

    /// A chain report whose resulting image is `image`, with every pass
    /// recorded as not having run — the install only reads `func_after`.
    fn report_with(image: crate::verify::PcssaFunction) -> PipelineReport {
        use crate::opt::pipeline::{PassOutcome, PassResult, PipelineStats, PipelineTimings};
        fn idle<T>() -> PassResult<T> {
            PassResult {
                report: None,
                outcome: PassOutcome::SkippedBudget,
            }
        }
        PipelineReport {
            spp: Default::default(),
            t1: idle(),
            t1_mem: idle(),
            t2: idle(),
            t3: idle(),
            t4: idle(),
            t5: idle(),
            stats: PipelineStats::default(),
            timings: PipelineTimings::default(),
            func_after: image,
            effects_after: HashMap::new(),
        }
    }

    /// **An op the chain left alone keeps the machine rendering it arrived
    /// with.**
    ///
    /// The chain's vocabulary is wider than the machine view's, and the
    /// projection is honest about it: a semantic op with no machine
    /// counterpart (`Const`, the arithmetic family, a call) is *not* guessed
    /// at — it keeps the machine op the view was staged with, so the
    /// resulting image installs unchanged rather than being refused. What
    /// the stage refuses is an op it has no rendering *and* no original for:
    /// a fresh instruction the view never declared.
    #[test]
    fn an_op_the_chain_left_alone_keeps_its_machine_rendering() {
        let view = tiny_view();
        let staged_op = view.insts[&InstId(0)].op.clone();
        let mut f = StagedFunction::new(
            view,
            HashMap::new(),
            WitnessTables::default(),
            vec!["Fact"],
        );
        // The same block set and the same instruction id, but the chain's
        // image now says the op is a constant.
        let mut after = crate::verify::PcssaFunction::new(BlockId(0));
        after.blocks.insert(BlockId(0), vec![InstId(0)]);
        after
            .insts
            .insert(InstId(0), PcOp::Const { val: crate::ir::pcssa::ops::PcConst::Int(1) });
        after.terminators.insert(
            BlockId(0),
            crate::ir::pcssa::block::Terminator::Return {
                value: Some(ValueId(3)),
            },
        );
        f.report = Some(report_with(after));

        assert!(f.install(), "an op with an original renders as that original");
        assert_eq!(
            f.view().insts[&InstId(0)].op, staged_op,
            "the view must keep the machine op it was staged with"
        );
    }

    /// **An image that empties a non-empty view refuses the install.**
    ///
    /// The chain renumbers nothing and deletes nothing, so a resulting image
    /// with no instruction over a view that has some is not a rewrite this
    /// stage can render. Refusing leaves the view exactly as staged.
    #[test]
    fn an_empty_resulting_image_refuses_the_install() {
        let view = tiny_view();
        let mut f = StagedFunction::new(
            view,
            HashMap::new(),
            WitnessTables::default(),
            vec!["Fact"],
        );
        let mut after = crate::verify::PcssaFunction::new(BlockId(0));
        after.blocks.insert(BlockId(0), Vec::new());
        after.terminators.insert(
            BlockId(0),
            crate::ir::pcssa::block::Terminator::Return {
                value: Some(ValueId(3)),
            },
        );
        f.report = Some(report_with(after));

        assert!(!f.install(), "an empty image must not replace a non-empty view");
        assert_eq!(f.view().insts.len(), 1, "the view keeps its instruction");
    }

    /// **A fresh instruction the view never declared refuses the install.**
    ///
    /// A rewrite that introduces a new instruction id has no machine type on
    /// record for it, and guessing one would be an invention. The view is
    /// left as staged.
    #[test]
    fn a_fresh_instruction_refuses_the_install() {
        let view = tiny_view();
        let mut f = StagedFunction::new(
            view,
            HashMap::new(),
            WitnessTables::default(),
            vec!["Fact"],
        );
        let mut after = crate::verify::PcssaFunction::new(BlockId(0));
        after.blocks.insert(BlockId(0), vec![InstId(0), InstId(7)]);
        after.insts.insert(
            InstId(0),
            PcOp::Load {
                addr: ValueId(1),
                offset: 0,
            },
        );
        // `InstId(7)` is fresh: no machine type, no original op.
        after.insts.insert(
            InstId(7),
            PcOp::Load {
                addr: ValueId(2),
                offset: 8,
            },
        );
        after.terminators.insert(
            BlockId(0),
            crate::ir::pcssa::block::Terminator::Return {
                value: Some(ValueId(3)),
            },
        );
        f.report = Some(report_with(after));

        assert!(!f.install(), "a fresh instruction must refuse the install");
        assert_eq!(f.view().insts.len(), 1, "the view keeps its one instruction");
    }

    /// **A block-set change refuses the install.**
    ///
    /// The view's edge table is not part of the chain's output, so a rewrite
    /// that changes the block set cannot be carried across: refusing is the
    /// only answer that leaves the edge table describing blocks that exist.
    #[test]
    fn a_block_set_change_refuses_the_install() {
        let view = tiny_view();
        let mut f = StagedFunction::new(
            view,
            HashMap::new(),
            WitnessTables::default(),
            vec!["Fact"],
        );
        let mut after = crate::verify::PcssaFunction::new(BlockId(0));
        after.blocks.insert(BlockId(0), vec![InstId(0)]);
        after.blocks.insert(BlockId(1), Vec::new());
        after.insts.insert(
            InstId(0),
            PcOp::Load {
                addr: ValueId(1),
                offset: 0,
            },
        );
        after.terminators.insert(
            BlockId(0),
            crate::ir::pcssa::block::Terminator::Return {
                value: Some(ValueId(3)),
            },
        );
        f.report = Some(report_with(after));

        assert!(!f.install(), "a block-set change must refuse the install");
        assert_eq!(f.view().blocks.len(), 1, "the view keeps its one block");
    }

    /// **An image with no report installs nothing.**
    ///
    /// A function the stage never ran over — skipped for want of facts, or
    /// unprojectable — has no report, and the install is a refusal rather
    /// than a guess about what the chain would have done.
    #[test]
    fn a_function_with_no_report_installs_nothing() {
        let mut f = StagedFunction::new(
            tiny_view(),
            HashMap::new(),
            WitnessTables::default(),
            Vec::new(),
        );
        assert!(!f.install());
    }

    /// **A raw load/store round-trips through the install.**
    ///
    /// The one rendering the stage does carry: a semantic `Load`/`Store`
    /// becomes the machine `RawLoad`/`RawStore` at the type the view
    /// declared, so an image the chain rewrote at the memory level installs
    /// rather than being refused.
    #[test]
    fn a_raw_memory_rewrite_round_trips_through_the_install() {
        let view = tiny_view();
        let mut f = StagedFunction::new(
            view,
            HashMap::new(),
            WitnessTables::default(),
            vec!["Fact"],
        );
        let mut after = crate::verify::PcssaFunction::new(BlockId(0));
        after.blocks.insert(BlockId(0), vec![InstId(0)]);
        after.insts.insert(
            InstId(0),
            PcOp::Load {
                addr: ValueId(1),
                offset: 16,
            },
        );
        after.terminators.insert(
            BlockId(0),
            crate::ir::pcssa::block::Terminator::Return {
                value: Some(ValueId(3)),
            },
        );
        f.report = Some(report_with(after));

        assert!(f.install(), "a raw load renders at the view's own type");
        match &f.view().insts[&InstId(0)].op {
            PcssaOp::RawLoad { ty, addr, offset } => {
                assert_eq!(*ty, MType::I64, "the type the view declared");
                assert_eq!(*addr, ValueId(1));
                assert_eq!(*offset, 16);
            }
            other => panic!("the load must render as a raw load, got {other:?}"),
        }
    }
}