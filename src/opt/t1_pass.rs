//! T1 numeric pass driver over PC-SSA — Phase E1 (AGENTS.md Phase 7.1).
//!
//! The pass is the *producer* side of the T1 numeric package: it walks an
//! admitted PC-SSA function, produces the T1 facts (`fact_producers`), builds
//! one candidate transform per eligible op, witness-checks it
//! (`t1_numeric::check_t1_facts`), applies it (`t1_numeric::apply_t1`) and
//! lets the `IndependentVerifier` validate the before→after effect
//! refinement. Nothing here validates itself (A8.2); the independent replay
//! of the approved rewrite rules lives in `src/verify/t1_numeric.rs`.
//!
//! Three producer-side disciplines matter for soundness:
//!
//! * **No fabricated witnesses.** `GcPin` and `NonNull` are *not* derivable
//!   from `StableBacking`/`TypedArrayKind` — a stable backing store can still
//!   be relocated by a compacting GC, and a typed-array receiver can still be
//!   `null`/`undefined`. The pass derives only `ExactType` from
//!   `TypedArrayKind` (which *is* the exact-type witness for a typed array);
//!   every other witness must be supplied by the caller. A missing witness is
//!   a fallback to a helper call, never a guess.
//! * **Integer-preserving ops only.** `Div`/`Mod`/`Neg` are never unboxed:
//!   `1/2` is `0.5` in JS, so an i32 unboxing would change the result. Only
//!   `Add`/`Sub`/`Mul`/`CheckedAdd`/`CheckedMul` are candidates, and the
//!   verifier re-derives the *result* interval (not just the operand
//!   intervals) before accepting the unboxing.
//! * **Total coverage.** Every eligible op ends up either in `applied` or in
//!   `helper_calls`; an op is never silently dropped
//!   (`T1PassReport::covers_every_site`).

use crate::ir::facts::grammar::FactId;
use crate::ir::pcssa::cfg::Cfg;
use crate::ir::pcssa::effects::EffectSummary;
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::ir::pcssa::transform::{
    validate_transformation, IndependentVerifier, ValidationError,
};
use crate::opt::fact_producers::{produce_facts, FactInput};
use crate::opt::t1_numeric::{apply_t1, check_t1_facts, T1Fact, T1Transform};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// One admitted PC-SSA function, in the shape the pass consumes.
///
/// The four CFG-shaped fields are exactly [`FactInput`], so fact production
/// needs no adaptation layer. `supplied` carries the witnesses the pass may
/// not fabricate (`NonNull`, `GcPin`, `NoAlias`, …); `fact_ids` maps each
/// witness to its grammar `FactId` so the pass can emit C3 proof-package
/// references; `bitwise_sites` declares the ToInt32/ToUint32 sites, because
/// the general `PcOp` vocabulary has no bitwise variant (bitwise ops lower
/// straight to `TerminalAction::BitwiseToInt32`).
#[derive(Clone, Copy)]
pub struct T1Function<'a> {
    pub cfg: &'a Cfg,
    pub insts: &'a HashMap<InstId, PcOp>,
    pub inst_block: &'a HashMap<InstId, BlockId>,
    pub value_inst: &'a HashMap<ValueId, InstId>,
    pub effects: &'a HashMap<InstId, EffectSummary>,
    pub supplied: &'a HashSet<T1Fact>,
    pub fact_ids: &'a BTreeMap<T1Fact, FactId>,
    pub bitwise_sites: &'a [(InstId, ValueId)],
}

/// Which approved T1 rule an eligible op maps to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum T1SiteKind {
    TypedArrayLoad,
    TypedArrayStore,
    IntArith,
    Bitwise,
}

/// One rewrite candidate: the instruction, the rule, and the operand values
/// the rule's facts must be attached to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T1Site {
    pub inst: InstId,
    pub kind: T1SiteKind,
    pub operands: Vec<ValueId>,
}

/// Why a candidate was not applied. Always specific — a fallback names the
/// missing witness, never "not optimized".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T1RejectReason {
    /// The op is not covered by any approved T1 rule.
    NoCandidate,
    /// The witness check failed; carries every missing/violated fact.
    MissingFacts(Vec<T1Fact>),
    /// `apply_t1` refused (instruction absent from the effect map).
    ApplyFailed,
    /// The `IndependentVerifier` refused the effect refinement.
    VerifierRejected(ValidationError),
}

/// One rejected candidate (the op falls back to a runtime helper call).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T1Rejection {
    pub inst: InstId,
    pub kind: T1SiteKind,
    pub reason: T1RejectReason,
}

/// The result of running the T1 pass over one function.
#[derive(Debug, Clone, Default)]
pub struct T1PassReport {
    /// Transforms that passed witness-check + verifier validation, in
    /// deterministic site order.
    pub applied: Vec<T1Transform>,
    /// Candidates that fell back to a helper call, in the same order.
    pub rejected: Vec<T1Rejection>,
    /// Instructions that must be lowered through a runtime helper call.
    pub helper_calls: Vec<InstId>,
    /// C3 proof-package fact references per rewritten instruction.
    pub fact_refs: BTreeMap<InstId, Vec<FactId>>,
    /// Witnesses the applied transforms actually relied on.
    pub facts_used: BTreeSet<T1Fact>,
    /// Witnesses relied on but absent from `fact_ids` — they cannot be
    /// serialized into a proof package, so the artifact must not claim them.
    pub unresolved_facts: BTreeSet<T1Fact>,
    /// Effect map after every applied transform.
    pub effects_after: HashMap<InstId, EffectSummary>,
}

impl T1PassReport {
    /// True when every discovered site is accounted for: applied or helper.
    /// A `false` result means the pass silently dropped an op — a bug.
    pub fn covers_every_site(&self, sites: &[T1Site]) -> bool {
        let mut covered: BTreeSet<InstId> = BTreeSet::new();
        covered.extend(self.applied.iter().map(|t| t.inst()));
        covered.extend(self.helper_calls.iter().copied());
        sites.iter().all(|s| covered.contains(&s.inst))
    }
}

/// Does fact `f` mention any of `subjects`?
fn mentions(f: &T1Fact, subjects: &[ValueId]) -> bool {
    let hit = |v: ValueId| subjects.contains(&v);
    match f {
        T1Fact::NonNull(v)
        | T1Fact::ExactType(v, _)
        | T1Fact::ExactInteger(v)
        | T1Fact::IntRange(v, ..)
        | T1Fact::InBounds(v, ..)
        | T1Fact::StableBacking(v)
        | T1Fact::GcPin(v)
        | T1Fact::TypedArrayKind(v, _)
        | T1Fact::LoopPollSafepoint(v)
        | T1Fact::ShapeFact(v, _)
        | T1Fact::PrototypeFact(v, _)
        | T1Fact::OwnDataProperty(v, _, _) => hit(*v),
        T1Fact::NoAlias(a, b) => hit(*a) || hit(*b),
        T1Fact::NoByteOffsetOverflow(v, _, _) => hit(*v),
    }
}

/// The witnesses attached to `subjects`, in deterministic order.
fn declared_facts(facts: &HashSet<T1Fact>, subjects: &[ValueId]) -> Vec<T1Fact> {
    let mut out: Vec<T1Fact> = facts
        .iter()
        .filter(|f| mentions(f, subjects))
        .copied()
        .collect();
    out.sort();
    out
}

/// The fact set the pass works with: producer facts, the one legal
/// derivation (`TypedArrayKind` → `ExactType`), and the caller-supplied
/// witnesses. Nothing else is ever invented.
pub fn build_fact_set(f: &T1Function) -> HashSet<T1Fact> {
    let input = FactInput {
        cfg: f.cfg,
        insts: f.insts,
        inst_block: f.inst_block,
        value_inst: f.value_inst,
    };
    let mut facts = produce_facts(&input);
    // TypedArrayKind *is* the exact-type witness for a typed array: it is the
    // same claim ("this receiver is exactly a Float64Array") in the shape the
    // T1 witness checker consumes.
    let derived: Vec<T1Fact> = facts
        .iter()
        .filter_map(|fact| match fact {
            T1Fact::TypedArrayKind(arr, kind) => Some(T1Fact::ExactType(*arr, *kind)),
            _ => None,
        })
        .collect();
    facts.extend(derived);
    facts.extend(f.supplied.iter().copied());
    facts
}

/// Every T1-eligible op in `f`, in deterministic order (blocks by id,
/// instructions in block order, declared bitwise sites last).
pub fn discover_t1_sites(f: &T1Function) -> Vec<T1Site> {
    let mut sites = Vec::new();
    let mut blocks: Vec<BlockId> = (0..f.cfg.block_count()).map(BlockId).collect();
    blocks.sort_by_key(|b| b.0);
    for block in blocks {
        for &inst in &f.cfg.block(block).instructions {
            let Some(op) = f.insts.get(&inst) else { continue };
            let site = match op {
                PcOp::TypedArrayLoad { arr, idx } => Some(T1Site {
                    inst,
                    kind: T1SiteKind::TypedArrayLoad,
                    operands: vec![*arr, *idx],
                }),
                PcOp::TypedArrayStore { arr, idx, val } => Some(T1Site {
                    inst,
                    kind: T1SiteKind::TypedArrayStore,
                    operands: vec![*arr, *idx, *val],
                }),
                // Integer-preserving binary ops only (see module docs).
                PcOp::Add { a, b }
                | PcOp::Sub { a, b }
                | PcOp::Mul { a, b }
                | PcOp::CheckedAdd { a, b }
                | PcOp::CheckedMul { a, b } => Some(T1Site {
                    inst,
                    kind: T1SiteKind::IntArith,
                    operands: vec![*a, *b],
                }),
                _ => None,
            };
            if let Some(site) = site {
                sites.push(site);
            }
        }
    }
    for &(inst, operand) in f.bitwise_sites {
        sites.push(T1Site {
            inst,
            kind: T1SiteKind::Bitwise,
            operands: vec![operand],
        });
    }
    sites.sort_by_key(|s| s.inst.0);
    sites
}

/// Build the candidate transform for `site`, declaring exactly the witnesses
/// that exist for its operands. `None` when the site's operands are not in
/// the shape the rule expects (a malformed site, never a soundness hole —
/// the caller falls back to a helper call).
pub fn candidate_transform(site: &T1Site, facts: &HashSet<T1Fact>) -> Option<T1Transform> {
    match site.kind {
        T1SiteKind::TypedArrayLoad => {
            let (Some(&buffer), Some(&index)) = (site.operands.first(), site.operands.get(1)) else {
                return None;
            };
            Some(T1Transform::TypedArrayLoadToRaw {
                inst: site.inst,
                buffer,
                index,
                facts: declared_facts(facts, &site.operands),
            })
        }
        T1SiteKind::TypedArrayStore => {
            let (Some(&buffer), Some(&index)) = (site.operands.first(), site.operands.get(1)) else {
                return None;
            };
            let Some(&value) = site.operands.get(2) else {
                return None;
            };
            Some(T1Transform::TypedArrayStoreToRaw {
                inst: site.inst,
                buffer,
                index,
                value,
                facts: declared_facts(facts, &site.operands),
            })
        }
        T1SiteKind::IntArith => {
            let (Some(&a), Some(&b)) = (site.operands.first(), site.operands.get(1)) else {
                return None;
            };
            let _ = (a, b);
            Some(T1Transform::IntArithUnbox {
                inst: site.inst,
                facts: declared_facts(facts, &site.operands),
            })
        }
        T1SiteKind::Bitwise => {
            let Some(&_operand) = site.operands.first() else {
                return None;
            };
            Some(T1Transform::BitwiseToInt32 {
                inst: site.inst,
                facts: declared_facts(facts, &site.operands),
            })
        }
    }
}

/// Witness-check, apply, and verifier-validate one candidate — the same
/// sequence as [`crate::opt::t1_numeric::run_t1`], but structured so the pass
/// can record *why* a candidate fell back.
pub fn run_t1_checked(
    t: &T1Transform,
    known_facts: &HashSet<T1Fact>,
    effects: &HashMap<InstId, EffectSummary>,
    verifier: &mut IndependentVerifier,
) -> Result<HashMap<InstId, EffectSummary>, T1RejectReason> {
    if let Err(missing) = check_t1_facts(t, known_facts, effects) {
        return Err(T1RejectReason::MissingFacts(missing));
    }
    let after = apply_t1(t, effects).ok_or(T1RejectReason::ApplyFailed)?;
    validate_transformation(verifier, t, effects, &after, None)
        .map(|()| after)
        .map_err(T1RejectReason::VerifierRejected)
}

/// Record the C3 proof-package references for one applied transform.
fn record_fact_refs(
    report: &mut T1PassReport,
    inst: InstId,
    t: &T1Transform,
    fact_ids: &BTreeMap<T1Fact, FactId>,
) {
    let mut refs: Vec<FactId> = Vec::new();
    for fact in t.facts() {
        report.facts_used.insert(*fact);
        match fact_ids.get(fact) {
            Some(id) => refs.push(*id),
            // A witness with no grammar FactId cannot be serialized into the
            // proof package; the artifact must not claim it.
            None => {
                report.unresolved_facts.insert(*fact);
            }
        }
    }
    refs.sort_by_key(|id| id.0);
    report.fact_refs.insert(inst, refs);
}

/// Run the T1 numeric package over one admitted PC-SSA function.
///
/// Deterministic: sites are visited in instruction-id order, so the report's
/// vectors and the resulting effect map are reproducible (rule 7).
pub fn run_t1_pass(f: &T1Function, verifier: &mut IndependentVerifier) -> T1PassReport {
    let facts = build_fact_set(f);
    let sites = discover_t1_sites(f);
    let mut report = T1PassReport::default();
    let mut current = f.effects.clone();

    for site in &sites {
        let Some(t) = candidate_transform(site, &facts) else {
            report.rejected.push(T1Rejection {
                inst: site.inst,
                kind: site.kind,
                reason: T1RejectReason::NoCandidate,
            });
            report.helper_calls.push(site.inst);
            continue;
        };
        match run_t1_checked(&t, &facts, &current, verifier) {
            Ok(after) => {
                record_fact_refs(&mut report, site.inst, &t, f.fact_ids);
                report.applied.push(t);
                current = after;
            }
            Err(reason) => {
                report.rejected.push(T1Rejection {
                    inst: site.inst,
                    kind: site.kind,
                    reason,
                });
                report.helper_calls.push(site.inst);
            }
        }
    }

    report.effects_after = current;
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::effects::{Location, LocationSet};
    use crate::ir::pcssa::ops::PcConst;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }
    fn iid(n: u32) -> InstId {
        InstId(n)
    }

    /// A one-block CFG: `arr = TypedArrayLoad(buf, idx)` then `Return(arr)`.
    fn ta_function(
    ) -> (Cfg, HashMap<InstId, PcOp>, HashMap<InstId, BlockId>, HashMap<ValueId, InstId>) {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let mut insts = HashMap::new();
        let mut inst_block = HashMap::new();
        let mut value_inst = HashMap::new();
        insts.insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
        inst_block.insert(iid(0), b0);
        value_inst.insert(vid(3), iid(0));
        insts.insert(iid(1), PcOp::Return { val: Some(vid(3)) });
        inst_block.insert(iid(1), b0);
        cfg.block_mut(b0).instructions.push(iid(0));
        cfg.block_mut(b0).instructions.push(iid(1));
        (cfg, insts, inst_block, value_inst)
    }

    fn effects_for(insts: &HashMap<InstId, PcOp>) -> HashMap<InstId, EffectSummary> {
        let mut out = HashMap::new();
        for (&inst, op) in insts {
            let mut e = EffectSummary::pure();
            match op {
                PcOp::TypedArrayLoad { arr, .. } => {
                    e.may_throw = true;
                    e.may_call_user_code = true;
                    e.reads.insert(Location::Elements(*arr));
                }
                PcOp::TypedArrayStore { arr, .. } => {
                    e.may_throw = true;
                    e.may_call_user_code = true;
                    e.reads.insert(Location::Elements(*arr));
                    e.writes.insert(Location::Elements(*arr));
                }
                PcOp::Add { .. } | PcOp::CheckedAdd { .. } => {
                    e.may_throw = true;
                }
                _ => {}
            }
            out.insert(inst, e);
        }
        out
    }

    fn full_ta_facts() -> HashSet<T1Fact> {
        [
            T1Fact::NonNull(vid(1)),
            T1Fact::TypedArrayKind(vid(1), "Float64Array"),
            T1Fact::StableBacking(vid(1)),
            T1Fact::GcPin(vid(1)),
            T1Fact::ExactInteger(vid(2)),
            T1Fact::IntRange(vid(2), 0, 99),
            T1Fact::InBounds(vid(2), 0, 99),
        ]
        .into_iter()
        .collect()
    }

    #[test]
    fn pass_applies_typed_array_load_with_full_witnesses() {
        let (cfg, insts, inst_block, value_inst) = ta_function();
        let effects = effects_for(&insts);
        let supplied = full_ta_facts();
        let fact_ids = BTreeMap::new();
        let bitwise: Vec<(InstId, ValueId)> = Vec::new();
        let f = T1Function {
            cfg: &cfg,
            insts: &insts,
            inst_block: &inst_block,
            value_inst: &value_inst,
            effects: &effects,
            supplied: &supplied,
            fact_ids: &fact_ids,
            bitwise_sites: &bitwise,
        };
        let sites = discover_t1_sites(&f);
        assert_eq!(sites.len(), 1);
        assert_eq!(sites[0].kind, T1SiteKind::TypedArrayLoad);

        let mut v = IndependentVerifier::new();
        let report = run_t1_pass(&f, &mut v);
        assert_eq!(report.applied.len(), 1);
        assert!(report.helper_calls.is_empty());
        assert!(report.covers_every_site(&sites));
        let after = &report.effects_after[&iid(0)];
        assert!(!after.may_throw && !after.may_call_user_code);
        assert!(after.reads.contains(&Location::Elements(vid(1))));
        assert!(after.writes.is_empty());
    }

    #[test]
    fn pass_falls_back_to_helper_when_gc_pin_missing() {
        let (cfg, insts, inst_block, value_inst) = ta_function();
        let effects = effects_for(&insts);
        // GcPin is NOT derivable from StableBacking — a compacting GC can
        // still relocate the backing store. Missing it must be a fallback.
        let mut supplied = full_ta_facts();
        supplied.remove(&T1Fact::GcPin(vid(1)));
        let fact_ids = BTreeMap::new();
        let bitwise: Vec<(InstId, ValueId)> = Vec::new();
        let f = T1Function {
            cfg: &cfg,
            insts: &insts,
            inst_block: &inst_block,
            value_inst: &value_inst,
            effects: &effects,
            supplied: &supplied,
            fact_ids: &fact_ids,
            bitwise_sites: &bitwise,
        };
        let mut v = IndependentVerifier::new();
        let report = run_t1_pass(&f, &mut v);
        assert!(report.applied.is_empty());
        assert_eq!(report.helper_calls, vec![iid(0)]);
        match &report.rejected[0].reason {
            T1RejectReason::MissingFacts(missing) => {
                assert!(missing.contains(&T1Fact::GcPin(vid(1))), "missing: {missing:?}");
            }
            other => panic!("expected MissingFacts, got {other:?}"),
        }
        // The generic effects are untouched by a fallback.
        assert!(report.effects_after[&iid(0)].may_throw);
    }

    #[test]
    fn pass_never_unboxes_division() {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let mut insts = HashMap::new();
        let mut inst_block = HashMap::new();
        let mut value_inst = HashMap::new();
        insts.insert(iid(0), PcOp::Div { a: vid(1), b: vid(2) });
        inst_block.insert(iid(0), b0);
        value_inst.insert(vid(3), iid(0));
        cfg.block_mut(b0).instructions.push(iid(0));
        let effects = effects_for(&insts);
        let supplied: HashSet<T1Fact> = [
            T1Fact::ExactInteger(vid(1)),
            T1Fact::ExactInteger(vid(2)),
            T1Fact::IntRange(vid(1), 0, 10),
            T1Fact::IntRange(vid(2), 1, 10),
        ]
        .into_iter()
        .collect();
        let fact_ids = BTreeMap::new();
        let bitwise: Vec<(InstId, ValueId)> = Vec::new();
        let f = T1Function {
            cfg: &cfg,
            insts: &insts,
            inst_block: &inst_block,
            value_inst: &value_inst,
            effects: &effects,
            supplied: &supplied,
            fact_ids: &fact_ids,
            bitwise_sites: &bitwise,
        };
        // 1/2 == 0.5 in JS: an i32 unboxing would be a different program.
        assert!(discover_t1_sites(&f).is_empty());
        let mut v = IndependentVerifier::new();
        let report = run_t1_pass(&f, &mut v);
        assert!(report.applied.is_empty());
    }

    #[test]
    fn pass_records_fact_refs_and_unresolved_witnesses() {
        let (cfg, insts, inst_block, value_inst) = ta_function();
        let effects = effects_for(&insts);
        let supplied = full_ta_facts();
        // Only two of the witnesses have grammar FactIds.
        let fact_ids: BTreeMap<T1Fact, FactId> = [
            (T1Fact::NonNull(vid(1)), FactId(1)),
            (T1Fact::StableBacking(vid(1)), FactId(2)),
        ]
        .into_iter()
        .collect();
        let bitwise: Vec<(InstId, ValueId)> = Vec::new();
        let f = T1Function {
            cfg: &cfg,
            insts: &insts,
            inst_block: &inst_block,
            value_inst: &value_inst,
            effects: &effects,
            supplied: &supplied,
            fact_ids: &fact_ids,
            bitwise_sites: &bitwise,
        };
        let mut v = IndependentVerifier::new();
        let report = run_t1_pass(&f, &mut v);
        assert_eq!(report.applied.len(), 1);
        let refs = &report.fact_refs[&iid(0)];
        assert_eq!(refs, &vec![FactId(1), FactId(2)]);
        // Witnesses without a FactId are reported, not silently claimed.
        assert!(report.unresolved_facts.contains(&T1Fact::GcPin(vid(1))));
        assert!(report.unresolved_facts.contains(&T1Fact::InBounds(vid(2), 0, 99)));
    }

    #[test]
    fn bitwise_site_requires_exact_integer_on_its_operand() {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let mut insts = HashMap::new();
        let mut inst_block = HashMap::new();
        let mut value_inst = HashMap::new();
        // The bitwise source op lives in the lowering; here it is `Const`,
        // which is not T1-eligible, so only the declared site is a candidate.
        insts.insert(iid(5), PcOp::Const { val: PcConst::Int(3) });
        inst_block.insert(iid(5), b0);
        value_inst.insert(vid(9), iid(5));
        cfg.block_mut(b0).instructions.push(iid(5));
        let effects = effects_for(&insts);
        let supplied: HashSet<T1Fact> = [T1Fact::ExactInteger(vid(9))].into_iter().collect();
        let fact_ids = BTreeMap::new();
        let bitwise = vec![(iid(5), vid(9))];
        let f = T1Function {
            cfg: &cfg,
            insts: &insts,
            inst_block: &inst_block,
            value_inst: &value_inst,
            effects: &effects,
            supplied: &supplied,
            fact_ids: &fact_ids,
            bitwise_sites: &bitwise,
        };
        let sites = discover_t1_sites(&f);
        assert_eq!(sites.len(), 1);
        assert_eq!(sites[0].kind, T1SiteKind::Bitwise);
        let mut v = IndependentVerifier::new();
        let report = run_t1_pass(&f, &mut v);
        assert_eq!(report.applied.len(), 1);

        // Without the ExactInteger witness on the operand: fallback.
        let empty: HashSet<T1Fact> = HashSet::new();
        let f2 = T1Function { supplied: &empty, ..f };
        let mut v2 = IndependentVerifier::new();
        let report2 = run_t1_pass(&f2, &mut v2);
        assert!(report2.applied.is_empty());
        assert_eq!(report2.helper_calls, vec![iid(5)]);
    }

    #[test]
    fn location_set_helpers_agree_with_pass_expectations() {
        // A pure location set is empty and not top; `Elements` inserts fine.
        let mut ls = LocationSet::pure();
        assert!(ls.is_empty());
        ls.insert(Location::Elements(vid(1)));
        assert_eq!(ls.len(), 1);
        assert!(ls.contains(&Location::Elements(vid(1))));
    }
}