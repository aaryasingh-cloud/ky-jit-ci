//! PC-SSA Phase A completion gate — pc_ssa.md Completion Gate items 1–8.
//!
//! Builds ONE representative function through [`SsaBuilder`] (entry block,
//! if/else diamond, while loop with an unsealed-until-backedge header,
//! try/catch with an `EdgeKind::Exceptional` edge whose origin is
//! `EdgeOrigin::Instruction { phase: ExceptionalCompletion }`, a `let`
//! binding with a TDZ entry def read after a `CheckTDZ`, and effectful
//! instructions — a may-throw call and a may-safepoint allocation), then
//! runs the FULL verifier pipeline in order and collects measurements.
//!
//! REPORTED builder API gaps (not fixed — `builder.rs` is another agent's
//! file):
//! 1. `SsaBuilder::link` does NOT mirror edges into the block
//!    predecessor/successor lists, but `verify_structural` check 5
//!    (`check_cfg_consistency`) requires the mirror. This gate mirrors the
//!    live edges itself after the builder is dropped (`mirror_edges`).
//! 2. The builder exposes no bulk accessor for its `value_defs` registry
//!    (only per-value `value_def`), so this gate collects the used-value set
//!    while building and queries each value individually.

use super::block::{Phi, PhiState, Terminator};
use super::builder::SsaBuilder;
use super::cfg::Cfg;
use super::edge::{EdgeKind, EdgeOrigin, TransferPhase};
use super::effects::{can_commute, EffectSummary, Location, LocationSet};
use super::ids::{BlockId, EdgeId, InstId, ParamId, PhiId, ValueId};
use super::phi::check_phi_coverage;
use super::runtime::{
    compute_liveness, verify_exception_metadata, verify_gc_contract, DerivedPointer,
    ExceptionHandler, Safepoint, SafepointKind, SafepointSet,
};
use super::tdz::{verify_tdz_safety, CheckTDZ, UseSite};
use super::transform::{
    validate_transformation, CorrectnessRoute, IndependentVerifier, Transform, TransformId,
};
use super::value::ValueDefinition;
use super::verify_dominance::verify_dominance;
use super::verify_structural::{apply_fault, verify_structural, Fault};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::time::Instant;

/// Measurements + per-check results of the Phase A gate.
#[derive(Debug, Clone)]
pub struct PhaseAGateReport {
    pub blocks: usize,
    pub edges: usize,
    pub peak_phi_count: usize,
    pub inst_count: usize,
    pub structural_ok: bool,
    pub dominance_ok: bool,
    pub tdz_ok: bool,
    pub phi_coverage_ok: bool,
    /// No unsafe commute found among the effectful instructions.
    pub effects_ok: bool,
    /// Sample transform validated via `IndependentVerifier`.
    pub transform_route_ok: bool,
    /// Exception metadata + GC contract on the built CFG.
    pub runtime_ok: bool,
    pub verify_time_us: u128,
}

/// Gate failure, mapped onto the pipeline stage that produced it.
#[derive(Debug)]
pub enum GateError {
    Structural(String),
    Dominance(String),
    Tdz(String),
    Coverage(String),
    Runtime(String),
}

/// Everything the gate built, kept so tests can re-run individual checks
/// (e.g. after fault injection).
struct Built {
    cfg: Cfg,
    phis: HashMap<PhiId, Phi>,
    defs: Vec<(ValueId, ValueDefinition)>,
    inst_uses: HashMap<InstId, Vec<ValueId>>,
    inst_defs: HashMap<InstId, ValueId>,
    effects: HashMap<InstId, EffectSummary>,
    tdz_values: HashSet<ValueId>,
    check_tdz: HashMap<InstId, CheckTDZ>,
    uses: HashMap<ValueId, Vec<(InstId, UseSite)>>,
    handlers: Vec<ExceptionHandler>,
    safepoints: SafepointSet,
    derived: HashMap<InstId, Vec<DerivedPointer>>,
    loop_header: BlockId,
    call_inst: InstId,
}

/// Mirror the live edge table into the block predecessor/successor lists
/// (REPORTED gap 1: `SsaBuilder::link` / `Cfg::add_edge` do not do this, but
/// `verify_structural` check 5 requires the mirror).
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

/// Build the representative function:
///
/// ```text
/// B0 entry:  entry defs (param, var-undefined, let-TDZ); CheckTDZ(let);
///            let = checked; cond; CondBranch -> B1 / B2
///            exceptional edge B0->B6 (origin: the CheckTDZ inst)
/// B1 then:   x = v_then; Jump -> B3
/// B2 else:   x = v_else; Jump -> B3
/// B3 join:   phi(x) over {B1,B2}; Jump -> B4
/// B4 header: phi(x) over {B3, backedge B5} (unsealed until the backedge);
///            CondBranch -> B5 / B7
/// B5 body:   x = v_body; call (may_throw); alloc (may_safepoint);
///            backedge B5->B4; exceptional edge B5->B6 (origin: the call)
/// B6 catch:  Jump -> B7
/// B7 exit:   phi(x), read let; ret inst; Return(ret)
/// ```
fn build_representative() -> Result<Built, GateError> {
    let mut cfg = Cfg::new();
    let b0 = cfg.add_block();
    let b1 = cfg.add_block();
    let b2 = cfg.add_block();
    let b3 = cfg.add_block();
    let b4 = cfg.add_block();
    let b5 = cfg.add_block();
    let b6 = cfg.add_block();
    let b7 = cfg.add_block();

    let mut inst_uses: HashMap<InstId, Vec<ValueId>> = HashMap::new();
    let mut inst_defs: HashMap<InstId, ValueId> = HashMap::new();
    let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
    let mut tdz_values: HashSet<ValueId> = HashSet::new();
    let mut check_tdz: HashMap<InstId, CheckTDZ> = HashMap::new();
    let mut uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
    let mut handlers: Vec<ExceptionHandler> = Vec::new();
    let mut safepoints = SafepointSet::new();
    let mut derived: HashMap<InstId, Vec<DerivedPointer>> = HashMap::new();
    let mut used_values: BTreeSet<ValueId> = BTreeSet::new();

    fn link_err(what: &str, e: super::cfg::CfgError) -> GateError {
        GateError::Structural(format!("link {what}: {e:?}"))
    }

    let (phis, defs, call_inst, loop_header) = {
        let mut s = SsaBuilder::new(&mut cfg, b0);

        // ---- entry definitions (A2.2 policy) ----
        let v_p = s.new_var();
        let p_val = s.entry_param(v_p, ParamId(0));
        let v_x = s.new_var();
        let x_entry = s.entry_undefined(v_x);
        let v_l = s.new_var();
        let l_tdz = s.entry_tdz(v_l);
        tdz_values.insert(l_tdz);
        used_values.extend([p_val, x_entry, l_tdz]);

        // ---- B0: CheckTDZ on the `let` binding, then read it after the check ----
        let i_check = s.fresh_inst();
        let v_check = s.register_instruction(b0, i_check);
        inst_defs.insert(i_check, v_check);
        inst_uses.insert(i_check, vec![l_tdz]);
        uses.entry(l_tdz).or_default().push((i_check, UseSite::Observable));
        check_tdz.insert(i_check, CheckTDZ::new(i_check, l_tdz, v_l, v_check));
        used_values.insert(v_check);

        let i_cond = s.fresh_inst();
        let v_cond = s.register_instruction(b0, i_cond);
        inst_defs.insert(i_cond, v_cond);
        inst_uses.insert(i_cond, vec![p_val]);
        uses.entry(p_val).or_default().push((i_cond, UseSite::Observable));
        used_values.insert(v_cond);

        s.fill(b0, Terminator::CondBranch { cond: v_cond, then: b1, r#else: b2 });
        let _e0 = s.link(b0, b1, EdgeKind::Normal, EdgeOrigin::BlockExit).map_err(|e| link_err("b0->b1", e))?;
        let _e1 = s.link(b0, b2, EdgeKind::Normal, EdgeOrigin::BlockExit).map_err(|e| link_err("b0->b2", e))?;
        let e_exc0 = s
            .link(
                b0,
                b6,
                EdgeKind::Exceptional,
                EdgeOrigin::Instruction { inst: i_check, phase: TransferPhase::ExceptionalCompletion },
            )
            .map_err(|e| link_err("b0->b6 exceptional", e))?;
        handlers.push(ExceptionHandler { try_body: b0, catch: Some(b6), finally: None, edge: e_exc0 });

        // ---- B1 then arm: initialize the `let` with the checked value, then
        //      read it AFTER the CheckTDZ ----
        s.write_variable(v_l, b1, v_check);
        let l_after = s.read_variable(v_l, b1); // read after the CheckTDZ
        used_values.insert(l_after);
        let i_then = s.fresh_inst();
        let v_then = s.register_instruction(b1, i_then);
        inst_defs.insert(i_then, v_then);
        inst_uses.insert(i_then, vec![x_entry, l_after]);
        uses.entry(x_entry).or_default().push((i_then, UseSite::Observable));
        uses.entry(l_after).or_default().push((i_then, UseSite::Observable));
        used_values.insert(v_then);
        s.write_variable(v_x, b1, v_then);
        s.fill(b1, Terminator::Jump { target: b3 });
        let _e2 = s.link(b1, b3, EdgeKind::Normal, EdgeOrigin::BlockExit).map_err(|e| link_err("b1->b3", e))?;

        // ---- B2 else arm ----
        s.write_variable(v_l, b2, v_check);
        let i_else = s.fresh_inst();
        let v_else = s.register_instruction(b2, i_else);
        inst_defs.insert(i_else, v_else);
        inst_uses.insert(i_else, vec![p_val]);
        s.write_variable(v_x, b2, v_else);
        s.fill(b2, Terminator::Jump { target: b3 });
        let _e3 = s.link(b2, b3, EdgeKind::Normal, EdgeOrigin::BlockExit).map_err(|e| link_err("b2->b3", e))?;

        // ---- B3 diamond join ----
        let phi_d = s.read_variable(v_x, b3);
        used_values.insert(phi_d);
        s.fill(b3, Terminator::Jump { target: b4 });
        let _e4 = s.link(b3, b4, EdgeKind::Normal, EdgeOrigin::BlockExit).map_err(|e| link_err("b3->b4", e))?;

        // ---- B4 loop header: stays unsealed until the backedge is added ----
        let phi_h = s.read_variable(v_x, b4);
        used_values.insert(phi_h);
        s.fill(b4, Terminator::CondBranch { cond: phi_h, then: b5, r#else: b7 });
        let _e5 = s.link(b4, b5, EdgeKind::Normal, EdgeOrigin::BlockExit).map_err(|e| link_err("b4->b5", e))?;
        let _e6 = s.link(b4, b7, EdgeKind::Normal, EdgeOrigin::BlockExit).map_err(|e| link_err("b4->b7", e))?;

        // ---- B5 loop body: write x first, then the may-throw call, then the alloc ----
        let r_raw = s.read_variable(v_x, b5);
        let r = s.canonical(r_raw);
        used_values.insert(r);
        let i_body = s.fresh_inst();
        let v_body = s.register_instruction(b5, i_body);
        inst_defs.insert(i_body, v_body);
        inst_uses.insert(i_body, vec![r]);
        uses.entry(r).or_default().push((i_body, UseSite::Observable));
        s.write_variable(v_x, b5, v_body);

        let i_call = s.fresh_inst();
        let v_call = s.register_instruction(b5, i_call);
        inst_defs.insert(i_call, v_call);
        inst_uses.insert(i_call, vec![v_body]);
        uses.entry(v_body).or_default().push((i_call, UseSite::CallArg));
        let mut call_eff = EffectSummary::pure();
        call_eff.may_throw = true;
        call_eff.may_call_user_code = true;
        call_eff.reads = LocationSet::top();
        effects.insert(i_call, call_eff);

        let i_alloc = s.fresh_inst();
        let v_alloc = s.register_instruction(b5, i_alloc);
        inst_defs.insert(i_alloc, v_alloc);
        inst_uses.insert(i_alloc, vec![v_call]);
        uses.entry(v_call).or_default().push((i_alloc, UseSite::Observable));
        let mut alloc_eff = EffectSummary::pure();
        alloc_eff.may_allocate = true;
        alloc_eff.may_safepoint = true;
        alloc_eff.writes.insert(Location::BumpState);
        effects.insert(i_alloc, alloc_eff);

        // A derived pointer whose base is NOT live at any safepoint.
        derived.insert(i_body, vec![DerivedPointer { base: v_then, offset: 8 }]);

        s.fill(b5, Terminator::Jump { target: b4 });
        // Backedge added while the header is STILL unsealed (invariant 4 / A2.5).
        let _e7 = s.link(b5, b4, EdgeKind::Normal, EdgeOrigin::BlockExit).map_err(|e| link_err("b5->b4 backedge", e))?;
        let e_exc1 = s
            .link(
                b5,
                b6,
                EdgeKind::Exceptional,
                EdgeOrigin::Instruction { inst: i_call, phase: TransferPhase::ExceptionalCompletion },
            )
            .map_err(|e| link_err("b5->b6 exceptional", e))?;
        handlers.push(ExceptionHandler { try_body: b5, catch: Some(b6), finally: None, edge: e_exc1 });
        safepoints.insert(Safepoint { inst: i_call, block: b5, kind: SafepointKind::Call });
        safepoints.insert(Safepoint { inst: i_alloc, block: b5, kind: SafepointKind::Allocation });

        // ---- B6 catch handler ----
        s.fill(b6, Terminator::Jump { target: b7 });
        let _e8 = s.link(b6, b7, EdgeKind::Normal, EdgeOrigin::BlockExit).map_err(|e| link_err("b6->b7", e))?;

        // ---- B7 exit: read x and the `let` after the loop, use both in the return ----
        let phi_x = s.read_variable(v_x, b7);
        let phi_l = s.read_variable(v_l, b7);
        used_values.extend([phi_x, phi_l]);
        let i_ret = s.fresh_inst();
        let v_ret = s.register_instruction(b7, i_ret);
        inst_defs.insert(i_ret, v_ret);
        inst_uses.insert(i_ret, vec![s.canonical(phi_x), s.canonical(phi_l)]);
        uses.entry(s.canonical(phi_l)).or_default().push((i_ret, UseSite::Return));
        used_values.insert(v_ret);
        s.fill(b7, Terminator::Return { value: Some(v_ret) });

        s.seal_all();

        // ---- collect the definition registry for every used value (REPORTED gap 2) ----
        for p in s.phis().values() {
            used_values.insert(p.result);
            for &v in p.operands.values() {
                used_values.insert(v);
            }
        }
        for &v in inst_defs.values() {
            used_values.insert(v);
        }
        for u in inst_uses.values() {
            for &v in u {
                used_values.insert(v);
            }
        }
        let mut defs: Vec<(ValueId, ValueDefinition)> = Vec::new();
        for &v in &used_values {
            match s.value_def(v) {
                Some(d) => defs.push((v, d)),
                None => {
                    return Err(GateError::Structural(format!(
                        "value {v:?} has no registered definition (CORRECTION C)"
                    )))
                }
            }
        }
        (s.phis().clone(), defs, i_call, b4)
    };

    Ok(Built {
        cfg,
        phis,
        defs,
        inst_uses,
        inst_defs,
        effects,
        tdz_values,
        check_tdz,
        uses,
        handlers,
        safepoints,
        derived,
        loop_header,
        call_inst,
    })
}

/// A tiny sample transform: claims to remove the may-throw effect of the
/// call instruction. Route: sound independent validation.
struct SampleTransform {
    target: InstId,
}

impl Transform for SampleTransform {
    fn id(&self) -> TransformId {
        TransformId(0)
    }
    fn correctness_route(&self) -> CorrectnessRoute {
        CorrectnessRoute::SoundIndependentValidation
    }
    fn claimed_removed_effects(&self) -> Vec<InstId> {
        vec![self.target]
    }
}

/// Run the Phase A completion gate: build the representative function, then
/// run the full verifier pipeline in order, collecting measurements.
pub fn run_phase_a_gate() -> Result<PhaseAGateReport, GateError> {
    let mut built = build_representative()?;
    mirror_edges(&mut built.cfg);

    let blocks = built.cfg.block_count() as usize;
    let edges = built.cfg.live_edge_count();
    let mut inst_count = 0usize;
    let mut peak_phi_count = 0usize;
    for raw in 0..built.cfg.block_count() {
        let b = built.cfg.block(BlockId(raw));
        inst_count += b.instructions.len();
        peak_phi_count = peak_phi_count.max(b.phi_list.len());
    }

    let start = Instant::now();

    // 1. structural verifier (six checks, CORRECTIONS C and G).
    verify_structural(&built.cfg, &built.defs, &built.phis)
        .map_err(|e| GateError::Structural(e.to_string()))?;
    let structural_ok = true;

    // 2. edge-aware dominance verifier.
    let defs_map: HashMap<ValueId, ValueDefinition> = built.defs.iter().copied().collect();
    verify_dominance(&built.cfg, &defs_map, &built.phis, &built.inst_uses)
        .map_err(|e| GateError::Dominance(e.to_string()))?;
    let dominance_ok = true;

    // 3. per-φ coverage (erratum G) for every φ in the module.
    for p in built.phis.values() {
        check_phi_coverage(p, &built.cfg).map_err(|e| GateError::Coverage(format!("{e:?}")))?;
    }
    let phi_coverage_ok = true;

    // Gate assertion: at least one loop φ exists (the header φ is non-trivial).
    let header_has_loop_phi = built
        .cfg
        .block(built.loop_header)
        .phi_list
        .iter()
        .any(|&pid| matches!(built.phis.get(&pid), Some(p) if p.state == PhiState::NonTrivial));
    if !header_has_loop_phi {
        return Err(GateError::Coverage(
            "loop header has no non-trivial φ (no loop φ exists)".into(),
        ));
    }

    // Gate assertion: an exceptional edge is present.
    let has_exceptional = built.cfg.live_edges().any(|(_, e)| e.kind == EdgeKind::Exceptional);
    if !has_exceptional {
        return Err(GateError::Runtime("no EdgeKind::Exceptional edge present".into()));
    }

    // 4. TDZ safety (erratum E): the sentinel passes through CheckTDZ.
    verify_tdz_safety(&built.cfg, &built.tdz_values, &built.check_tdz, &built.uses)
        .map_err(|e| GateError::Tdz(format!("{e:?}")))?;
    let tdz_ok = true;

    // 5. effects: no unsafe commute among the effectful instructions.
    let effectful: Vec<InstId> = {
        let mut v: Vec<InstId> = built.effects.keys().copied().collect();
        v.sort();
        v
    };
    let mut effects_ok = true;
    for &a in &effectful {
        for &b in &effectful {
            if a != b && can_commute(&built.effects[&a], &built.effects[&b]) {
                effects_ok = false;
            }
        }
    }
    if !effects_ok {
        return Err(GateError::Runtime(
            "unsafe commute found among effectful instructions".into(),
        ));
    }

    // 6. sample transform validated through the IndependentVerifier, with an
    //    effect removed between the before/after effect maps.
    let mut before: HashMap<InstId, EffectSummary> = HashMap::new();
    let mut after: HashMap<InstId, EffectSummary> = HashMap::new();
    let call_eff = built.effects[&built.call_inst].clone();
    before.insert(built.call_inst, call_eff.clone());
    let mut removed = call_eff;
    removed.may_throw = false; // the claimed removed effect
    after.insert(built.call_inst, removed);
    let mut verifier = IndependentVerifier::new();
    validate_transformation(
        &mut verifier,
        &SampleTransform { target: built.call_inst },
        &before,
        &after,
        None,
    )
    .map_err(|e| GateError::Runtime(format!("transform validation failed: {e:?}")))?;
    let transform_route_ok = true;

    // 7. runtime contracts: exception metadata + GC contract on the built CFG.
    verify_exception_metadata(&built.cfg, &built.handlers)
        .map_err(|e| GateError::Runtime(format!("exception metadata: {e:?}")))?;
    let block_order: Vec<BlockId> = (0..built.cfg.block_count()).map(BlockId).collect();
    let mut block_insts: HashMap<BlockId, Vec<InstId>> = HashMap::new();
    let mut block_succs: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for &b in &block_order {
        block_insts.insert(b, built.cfg.block(b).instructions.clone());
        block_succs.insert(
            b,
            built
                .cfg
                .successors(b)
                .filter_map(|e| built.cfg.edge(e))
                .map(|e| e.target)
                .collect(),
        );
    }
    let liveness = compute_liveness(&block_order, &built.inst_uses, &built.inst_defs, &block_insts, &block_succs);
    verify_gc_contract(&built.safepoints, &liveness, &built.derived)
        .map_err(|e| GateError::Runtime(format!("gc contract: {e:?}")))?;
    let runtime_ok = true;

    let verify_time_us = start.elapsed().as_micros();

    Ok(PhaseAGateReport {
        blocks,
        edges,
        peak_phi_count,
        inst_count,
        structural_ok,
        dominance_ok,
        tdz_ok,
        phi_coverage_ok,
        effects_ok,
        transform_route_ok,
        runtime_ok,
        verify_time_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_a_gate_passes() {
        let r = run_phase_a_gate().expect("Phase A gate passes");
        assert!(r.blocks >= 4, "blocks = {}", r.blocks);
        assert!(r.peak_phi_count >= 1, "peak_phi_count = {}", r.peak_phi_count);
        assert!(r.structural_ok);
        assert!(r.dominance_ok);
        assert!(r.tdz_ok);
        assert!(r.phi_coverage_ok);
        assert!(r.effects_ok);
        assert!(r.transform_route_ok);
        assert!(r.runtime_ok);
        assert!(r.verify_time_us < 60_000_000, "verify_time_us recorded: {}", r.verify_time_us);
    }

    #[test]
    fn gate_rejects_fault() {
        let mut built = build_representative().expect("build ok");
        mirror_edges(&mut built.cfg);
        // Pick the first φ (sorted) that has at least one operand, and drop
        // that operand via the fault-injection framework.
        let mut keys: Vec<PhiId> = built.phis.keys().copied().collect();
        keys.sort();
        let (phi, edge) = keys
            .iter()
            .find_map(|&k| built.phis[&k].operands.keys().next().map(|&e| (k, e)))
            .expect("a φ with an operand exists");
        apply_fault(
            &mut built.cfg,
            &mut built.defs,
            &mut built.phis,
            Fault::MissingPhiOperand { phi, edge },
        );
        let res = verify_structural(&built.cfg, &built.defs, &built.phis);
        assert!(res.is_err(), "injected MissingPhiOperand must be rejected, got {res:?}");
    }

    #[test]
    fn measurements_collected() {
        let r = run_phase_a_gate().expect("Phase A gate passes");
        assert!(r.edges > 0, "edges = {}", r.edges);
        assert!(r.inst_count > 0, "inst_count = {}", r.inst_count);
    }
}

