//! DORADD Phase 1 — independent verification of footprint tables.
//!
//! Finding F3: a valid fact is not automatically a valid rewrite. A
//! footprint table is a *producer claim* about which memory regions each
//! instruction touches, and every disjointness admission leans on it — a
//! write to lease interval A not killing `StableBacking`/`NoAlias` of a
//! disjoint interval B is only sound if the table is right. This module
//! re-derives the table from the IR and the admitted facts with its own
//! implementation (its own element-size table, its own bound extraction,
//! its own key/offset arithmetic) and rejects a mismatch.
//!
//! What is rejected:
//!
//! * a claimed footprint that does not equal the re-derivation (a
//!   *narrowed* region would be unsound; a *widened* one would be a lazy
//!   producer that tops everything out — both are refused so the table
//!   means exactly what the rules produce);
//! * a `complete` footprint carrying `Top`, or inverted interval
//!   endpoints (malformed);
//! * a footprint stamped with an epoch other than the one it is checked
//!   against (stale: the region arithmetic was derived from a world that
//!   no longer holds);
//! * a dynamic property key claimed as a static key set;
//! * a footprint for an instruction that does not exist (stale subject).
//!
//! What is always admissible: the **unknown** footprint (absent entries
//! included). Failing closed is never an error — it only costs precision.

use std::collections::{BTreeSet, HashMap};

use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::effects::{
    check_footprint_well_formed, EffectSummary, Footprint, FootprintError, FootprintRegion,
    FootprintTable, LeaseInterval, PropertyKey,
};
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::pcssa::memory::FactSet;
use crate::ir::pcssa::ops::{PcConst, PcOp};
use crate::ir::pcssa::value::ValueDefinition;
use crate::verify::PcssaFunction;

/// Verify a claimed footprint table against an independent re-derivation.
///
/// `expected_epoch` is the world epoch the table is checked against: a
/// known footprint stamped with any other epoch is stale and refused.
/// `Ok(())` means every known entry equals what the rules produce; every
/// `Err` means the table proves nothing and its consumer must fall back
/// to the coarse location relation.
pub fn verify_footprints(
    func: &PcssaFunction,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
    claimed: &FootprintTable,
    expected_epoch: u64,
) -> Result<(), FootprintError> {
    for (inst, fp) in claimed.iter() {
        // ---- structural well-formedness ----
        check_footprint_well_formed(inst, fp)?;
        let Some(op) = func.op(inst) else {
            // The table names an instruction the function does not have.
            return Err(FootprintError::Mismatch {
                inst,
                claimed: Box::new(fp.clone()),
                rederived: Box::new(Footprint::unknown()),
            });
        };
        if fp.is_unknown() {
            // The unknown footprint makes no claims: always admissible.
            continue;
        }
        // ---- epoch ----
        if fp.epoch != expected_epoch {
            return Err(FootprintError::StaleEpoch {
                inst,
                claimed: fp.epoch,
                expected: expected_epoch,
            });
        }
        // ---- the effect gate, re-derived ----
        if !effect_gate_passes(effects, inst) {
            return Err(FootprintError::Mismatch {
                inst,
                claimed: Box::new(fp.clone()),
                rederived: Box::new(Footprint::unknown()),
            });
        }
        // ---- a dynamic key may never be claimed as a static key set ----
        if let PcOp::GetProp { key, .. } | PcOp::SetProp { key, .. } = op {
            let claims_static = fp
                .reads
                .iter()
                .chain(fp.writes.iter())
                .any(|r| matches!(r, FootprintRegion::Prop { .. }));
            if claims_static && verifier_static_key(func, *key).is_none() {
                return Err(FootprintError::DynamicKeyClaimedStatic { inst });
            }
        }
        // ---- the region sets, re-derived ----
        let rederived = rederive_footprint(func, inst, op, effects, facts, expected_epoch);
        if *fp != rederived {
            // A claim that *covers* the derivation is the lazy-producer
            // case (sound but useless: it tops the region out); anything
            // else — a narrowed region, a wrong base, a missing metadata
            // dependency — is a plain mismatch.
            let claimed_covers = !rederived.is_unknown()
                && rederived
                    .writes
                    .iter()
                    .all(|r| fp.writes.iter().any(|c| c.covers(r)))
                && rederived
                    .reads
                    .iter()
                    .all(|r| fp.reads.iter().any(|c| c.covers(r)));
            if claimed_covers {
                return Err(FootprintError::Widened { inst });
            }
            return Err(FootprintError::Mismatch {
                inst,
                claimed: Box::new(fp.clone()),
                rederived: Box::new(rederived),
            });
        }
    }
    Ok(())
}

/// The verifier's own effect gate: an observable, throwing, safepointing
/// or unknown-write effect — and a missing summary — cannot carry a
/// complete footprint.
fn effect_gate_passes(effects: &HashMap<InstId, EffectSummary>, inst: InstId) -> bool {
    match effects.get(&inst) {
        Some(e) => !(e.is_observable() || e.may_throw || e.may_safepoint || e.writes.is_top()),
        None => false,
    }
}

/// The verifier's own element-size table (independent of the producer's).
fn verifier_elem_size(kind: &str) -> Option<u64> {
    if kind == "I8" || kind == "U8" || kind == "U8C" {
        Some(1)
    } else if kind == "I16" || kind == "U16" {
        Some(2)
    } else if kind == "I32" || kind == "U32" || kind == "F32" {
        Some(4)
    } else if kind == "I64" || kind == "U64" || kind == "F64" {
        Some(8)
    } else {
        None
    }
}

/// The verifier's own index-bound extraction: the *widest* admitted
/// bound, folded in the opposite direction from the producer's loop so a
/// shared off-by-one cannot pass both.
fn verifier_index_bounds(facts: &FactSet, idx: ValueId) -> Option<(u64, u64)> {
    let mut lo = u64::MAX;
    let mut hi = 0u64;
    let mut seen = false;
    for f in facts.admitted().iter().rev() {
        let (l, h) = match f {
            Fact::IntRange(v, l, h) if *v == idx => {
                if *l < 0 || *h < 0 {
                    return None; // a negative bound is not an element index
                }
                (*l as u64, (*h as u64).saturating_add(1))
            }
            Fact::InBounds(v, l, h) if *v == idx => (*l, *h),
            _ => continue,
        };
        if l >= h {
            continue; // an empty interval bounds nothing
        }
        seen = true;
        lo = lo.min(l);
        hi = hi.max(h);
    }
    if seen && lo < hi {
        Some((lo, hi))
    } else {
        None
    }
}

/// The verifier's own lease-interval computation for a typed-array access.
fn verifier_lease_interval(
    func: &PcssaFunction,
    arr: ValueId,
    idx: ValueId,
    facts: &FactSet,
) -> Option<LeaseInterval> {
    if !facts.non_null(arr) || !facts.exact_integer(idx) {
        return None;
    }
    let kind = func.insts.values().find_map(|op| match op {
        PcOp::TypedArrayKind { arr: a, kind } if *a == arr => Some(*kind),
        _ => None,
    })?;
    let size = verifier_elem_size(kind)?;
    let (lo, hi) = verifier_index_bounds(facts, idx)?;
    let start = lo.checked_mul(size)?;
    let end = hi.checked_mul(size)?;
    if start >= end {
        return None;
    }
    Some(LeaseInterval { base: arr, start, end })
}

/// The verifier's own static-key extraction: the key value's defining
/// instruction must be an integer constant that fits `u32`.
fn verifier_static_key(func: &PcssaFunction, key: ValueId) -> Option<u32> {
    let inst = match func.value_defs.get(&key)? {
        ValueDefinition::Instruction(i) => *i,
        _ => return None,
    };
    match func.op(inst)? {
        PcOp::Const { val: PcConst::Int(k) } => u32::try_from(*k).ok(),
        _ => None,
    }
}

/// The verifier's own result lookup.
fn verifier_result_of(func: &PcssaFunction, inst: InstId) -> Option<ValueId> {
    func.value_defs.iter().find_map(|(&v, d)| match d {
        ValueDefinition::Instruction(i) if *i == inst => Some(v),
        _ => None,
    })
}

/// The verifier's own footprint re-derivation. Structured as "build the
/// expected region sets op by op" rather than the producer's early-return
/// match, so the two are separate code paths over the same contract.
fn rederive_footprint(
    func: &PcssaFunction,
    inst: InstId,
    op: &PcOp,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
    epoch: u64,
) -> Footprint {
    if !effect_gate_passes(effects, inst) {
        return Footprint::unknown();
    }
    if facts.memory_dependence_free(inst) {
        return Footprint::pure(epoch);
    }
    let mut reads: BTreeSet<FootprintRegion> = BTreeSet::new();
    let mut writes: BTreeSet<FootprintRegion> = BTreeSet::new();
    match op {
        PcOp::TypedArrayLoad { arr, idx } => {
            let Some(i) = verifier_lease_interval(func, *arr, *idx, facts) else {
                return Footprint::unknown();
            };
            reads.insert(FootprintRegion::LeaseMeta { base: *arr });
            reads.insert(FootprintRegion::Lease(i));
        }
        PcOp::TypedArrayStore { arr, idx, .. } => {
            let Some(i) = verifier_lease_interval(func, *arr, *idx, facts) else {
                return Footprint::unknown();
            };
            reads.insert(FootprintRegion::LeaseMeta { base: *arr });
            writes.insert(FootprintRegion::Lease(i));
        }
        PcOp::LoadElem { arr, idx } => {
            let Some((lo, hi)) = verifier_index_bounds(facts, *idx) else {
                return Footprint::unknown();
            };
            reads.insert(FootprintRegion::LeaseMeta { base: *arr });
            reads.insert(FootprintRegion::Elems { base: *arr, lo, hi });
        }
        PcOp::StoreElem { arr, idx, .. } => {
            let Some((lo, hi)) = verifier_index_bounds(facts, *idx) else {
                return Footprint::unknown();
            };
            reads.insert(FootprintRegion::LeaseMeta { base: *arr });
            writes.insert(FootprintRegion::Elems { base: *arr, lo, hi });
            writes.insert(FootprintRegion::LeaseMeta { base: *arr });
        }
        PcOp::Load { addr, offset } => {
            let Ok(offset) = u32::try_from(*offset) else {
                return Footprint::unknown();
            };
            reads.insert(FootprintRegion::Field { base: *addr, offset });
        }
        PcOp::Store { addr, offset, .. } => {
            let Ok(offset) = u32::try_from(*offset) else {
                return Footprint::unknown();
            };
            writes.insert(FootprintRegion::Field { base: *addr, offset });
        }
        PcOp::GetProp { obj, key } => {
            let region = match verifier_static_key(func, *key) {
                Some(k) => FootprintRegion::Prop { base: *obj, key: k },
                None => FootprintRegion::PropsAll { base: *obj },
            };
            reads.insert(region);
        }
        PcOp::SetProp { obj, key, .. } => {
            // A write narrows to one slot only when the property is proven
            // to be an existing own data property.
            let region = match verifier_static_key(func, *key) {
                Some(k) => {
                    let own = facts.admitted().iter().any(|f| {
                        matches!(
                            f,
                            Fact::OwnDataProperty(v, PropertyKey::Static(x))
                                if *v == *obj && *x == k
                        )
                    });
                    if own {
                        FootprintRegion::Prop { base: *obj, key: k }
                    } else {
                        FootprintRegion::PropsAll { base: *obj }
                    }
                }
                None => FootprintRegion::PropsAll { base: *obj },
            };
            writes.insert(region);
        }
        PcOp::Alloc { .. } | PcOp::AllocArray { .. } => {
            let Some(v) = verifier_result_of(func, inst) else {
                return Footprint::unknown();
            };
            writes.insert(FootprintRegion::PropsAll { base: v });
            writes.insert(FootprintRegion::LeaseMeta { base: v });
            if matches!(op, PcOp::AllocArray { .. }) {
                writes.insert(FootprintRegion::Elems { base: v, lo: 0, hi: u64::MAX });
            }
        }
        PcOp::ArrayLength { arr } => {
            reads.insert(FootprintRegion::LeaseMeta { base: *arr });
        }
        // Pure arithmetic / constants / control flow: no memory.
        PcOp::Const { .. }
        | PcOp::Param { .. }
        | PcOp::Phi { .. }
        | PcOp::TypedArrayKind { .. }
        | PcOp::Add { .. }
        | PcOp::Sub { .. }
        | PcOp::Mul { .. }
        | PcOp::Div { .. }
        | PcOp::Mod { .. }
        | PcOp::Neg { .. }
        | PcOp::Eq { .. }
        | PcOp::Ne { .. }
        | PcOp::Lt { .. }
        | PcOp::Le { .. }
        | PcOp::Gt { .. }
        | PcOp::Ge { .. }
        | PcOp::Branch { .. }
        | PcOp::Jump { .. }
        | PcOp::Return { .. } => return Footprint::pure(epoch),
        // Everything else: fail closed.
        PcOp::Call { .. }
        | PcOp::Throw { .. }
        | PcOp::CheckedAdd { .. }
        | PcOp::CheckedMul { .. }
        | PcOp::Other => return Footprint::unknown(),
    }
    Footprint::known(reads, writes, epoch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::effects::LocationSet;
    use crate::ir::pcssa::ids::BlockId;
    use crate::ir::pcssa::memory::{derive_footprints, FactSet};
    use crate::ir::pcssa::value::ValueDefinition;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }
    fn iid(n: u32) -> InstId {
        InstId(n)
    }

    /// A non-observable effect summary (the gate's pass case).
    fn quiet() -> EffectSummary {
        EffectSummary::pure()
    }

    /// One block, straight-line, with the given `(inst, op, result)` triples.
    fn func_of(items: &[(InstId, PcOp, Option<ValueId>)]) -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        let mut insts = Vec::new();
        for (i, op, res) in items {
            f.insts.insert(*i, op.clone());
            insts.push(*i);
            if let Some(v) = res {
                f.value_defs.insert(*v, ValueDefinition::Instruction(*i));
            }
        }
        f.blocks.insert(BlockId(0), insts);
        f.terminators
            .insert(BlockId(0), crate::ir::pcssa::block::Terminator::Return { value: None });
        f
    }

    /// The Float64Array map-loop shape: `src` and `dst` are two distinct
    /// typed arrays, `i` a proven index, the accesses proven.
    fn ta_fixture() -> (PcssaFunction, HashMap<InstId, EffectSummary>, FactSet) {
        let f = func_of(&[
            (iid(0), PcOp::TypedArrayKind { arr: vid(1), kind: "F64" }, Some(vid(9))),
            (iid(1), PcOp::TypedArrayKind { arr: vid(2), kind: "F64" }, Some(vid(10))),
            (iid(2), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(3) }, Some(vid(4))),
            (iid(3), PcOp::TypedArrayStore { arr: vid(2), idx: vid(3), val: vid(4) }, None),
        ]);
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        for i in [iid(0), iid(1), iid(2), iid(3)] {
            effects.insert(i, quiet());
        }
        let mut facts = FactSet::new();
        facts.admit(&Fact::NonNull(vid(1)));
        facts.admit(&Fact::NonNull(vid(2)));
        facts.admit(&Fact::ExactInteger(vid(3)));
        facts.admit(&Fact::InBounds(vid(3), 0, 8));
        facts.admit(&Fact::StableBacking(vid(1)));
        facts.admit(&Fact::StableBacking(vid(2)));
        facts.admit(&Fact::NoAlias(vid(1), vid(2)));
        (f, effects, facts)
    }

    #[test]
    fn the_rederivation_agrees_with_the_producer() {
        let (f, effects, facts) = ta_fixture();
        let table = derive_footprints(&f, &effects, &facts, 7);
        assert_eq!(verify_footprints(&f, &effects, &facts, &table, 7), Ok(()));
        // The load reads a byte interval of `src`'s lease plus its metadata.
        let load = table.get(iid(2)).expect("load footprint");
        assert!(!load.is_unknown());
        assert_eq!(load.reads.len(), 2);
        // The store writes a byte interval of `dst`'s lease.
        let store = table.get(iid(3)).expect("store footprint");
        assert_eq!(store.writes.len(), 1);
        assert!(store.reads.iter().any(|r| matches!(
            r,
            FootprintRegion::LeaseMeta { base } if *base == vid(2)
        )));
    }

    #[test]
    fn a_tampered_interval_is_rejected() {
        let (f, effects, facts) = ta_fixture();
        let mut table = derive_footprints(&f, &effects, &facts, 7);
        // Widen the store's interval past what the derivation proves:
        // sound in isolation, but it is not what the rules produce, so the
        // table is refused (a lazy producer must not top everything out).
        let mut widened = table.get(iid(3)).expect("store").clone();
        widened.writes.clear();
        widened.writes.insert(FootprintRegion::Lease(
            LeaseInterval::new(vid(2), 0, 128).unwrap(),
        ));
        table.insert(iid(3), widened);
        assert_eq!(
            verify_footprints(&f, &effects, &facts, &table, 7),
            Err(FootprintError::Widened { inst: iid(3) })
        );
    }

    #[test]
    fn a_narrowed_interval_is_rejected_as_a_mismatch() {
        let (f, effects, facts) = ta_fixture();
        let mut table = derive_footprints(&f, &effects, &facts, 7);
        let mut narrowed = table.get(iid(2)).expect("load").clone();
        narrowed.reads.clear();
        narrowed.reads.insert(FootprintRegion::LeaseMeta { base: vid(1) });
        narrowed.reads.insert(FootprintRegion::Lease(
            LeaseInterval::new(vid(1), 0, 8).unwrap(),
        ));
        table.insert(iid(2), narrowed);
        assert!(matches!(
            verify_footprints(&f, &effects, &facts, &table, 7),
            Err(FootprintError::Mismatch { inst, .. }) if inst == iid(2)
        ));
    }

    #[test]
    fn a_stale_epoch_is_rejected() {
        let (f, effects, facts) = ta_fixture();
        let table = derive_footprints(&f, &effects, &facts, 5);
        // The table iterates in instruction order, so the first stale
        // known entry is the first instruction with a computed footprint.
        assert_eq!(
            verify_footprints(&f, &effects, &facts, &table, 7),
            Err(FootprintError::StaleEpoch {
                inst: iid(0),
                claimed: 5,
                expected: 7
            })
        );
    }

    #[test]
    fn a_complete_footprint_carrying_top_is_rejected() {
        let (f, effects, facts) = ta_fixture();
        let mut table = derive_footprints(&f, &effects, &facts, 7);
        let mut bad = table.get(iid(2)).expect("load").clone();
        bad.reads.insert(FootprintRegion::Top);
        table.insert(iid(2), bad);
        assert_eq!(
            verify_footprints(&f, &effects, &facts, &table, 7),
            Err(FootprintError::KnownContainsTop { inst: iid(2) })
        );
    }

    #[test]
    fn a_dynamic_key_claimed_static_is_rejected() {
        // `GetProp` with a non-constant key: the producer must claim the
        // whole object, never a key set.
        let f = func_of(&[
            (iid(0), PcOp::Const { val: PcConst::Str("k".into()) }, Some(vid(5))),
            (iid(1), PcOp::GetProp { obj: vid(1), key: vid(5) }, Some(vid(6))),
        ]);
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(iid(0), quiet());
        effects.insert(iid(1), quiet());
        let facts = FactSet::new();
        let mut table = derive_footprints(&f, &effects, &facts, 7);
        // The honest table claims PropsAll.
        assert!(table
            .get(iid(1))
            .expect("getprop")
            .reads
            .iter()
            .any(|r| matches!(r, FootprintRegion::PropsAll { .. })));
        // A forged table claiming a static key is refused.
        let mut forged = Footprint::unknown();
        forged.reads.insert(FootprintRegion::Prop { base: vid(1), key: 3 });
        forged.complete = true;
        forged.epoch = 7;
        table.insert(iid(1), forged);
        assert_eq!(
            verify_footprints(&f, &effects, &facts, &table, 7),
            Err(FootprintError::DynamicKeyClaimedStatic { inst: iid(1) })
        );
    }

    #[test]
    fn an_observable_effect_cannot_carry_a_known_footprint() {
        let (f, mut effects, facts) = ta_fixture();
        // A call-like effect on the store: the gate must refuse.
        let mut observable = quiet();
        observable.may_call_user_code = true;
        effects.insert(iid(3), observable);
        let table = derive_footprints(&f, &effects, &facts, 7);
        assert!(table.get(iid(3)).expect("store").is_unknown());
        assert_eq!(verify_footprints(&f, &effects, &facts, &table, 7), Ok(()));
        // Forging a known footprint over the observable effect is refused.
        let mut forged = Footprint::pure(7);
        forged.writes.insert(FootprintRegion::Lease(
            LeaseInterval::new(vid(2), 0, 8).unwrap(),
        ));
        let mut forged_table = derive_footprints(&f, &effects, &facts, 7);
        forged_table.insert(iid(3), forged);
        assert!(matches!(
            verify_footprints(&f, &effects, &facts, &forged_table, 7),
            Err(FootprintError::Mismatch { inst, .. }) if inst == iid(3)
        ));
    }

    #[test]
    fn a_footprint_for_a_nonexistent_instruction_is_rejected() {
        let (f, effects, facts) = ta_fixture();
        let mut table = derive_footprints(&f, &effects, &facts, 7);
        table.insert(iid(99), Footprint::pure(7));
        assert!(matches!(
            verify_footprints(&f, &effects, &facts, &table, 7),
            Err(FootprintError::Mismatch { inst, .. }) if inst == iid(99)
        ));
    }

    #[test]
    fn the_unknown_footprint_is_always_admissible() {
        let (f, effects, facts) = ta_fixture();
        let mut table = derive_footprints(&f, &effects, &facts, 7);
        // Wipe every entry to unknown: fail-closed is never an error.
        for i in [iid(0), iid(1), iid(2), iid(3)] {
            table.insert(i, Footprint::unknown());
        }
        assert_eq!(verify_footprints(&f, &effects, &facts, &table, 7), Ok(()));
        // An empty table is the same thing.
        assert_eq!(
            verify_footprints(&f, &effects, &facts, &FootprintTable::new(), 7),
            Ok(())
        );
    }

    #[test]
    fn a_missing_fact_forces_the_unknown_footprint() {
        let (f, effects, _full) = ta_fixture();
        // Drop the index bounds: the byte interval is no longer provable.
        let mut facts = FactSet::new();
        facts.admit(&Fact::NonNull(vid(1)));
        facts.admit(&Fact::NonNull(vid(2)));
        facts.admit(&Fact::ExactInteger(vid(3)));
        facts.admit(&Fact::StableBacking(vid(1)));
        facts.admit(&Fact::StableBacking(vid(2)));
        facts.admit(&Fact::NoAlias(vid(1), vid(2)));
        let table = derive_footprints(&f, &effects, &facts, 7);
        assert!(table.get(iid(2)).expect("load").is_unknown());
        assert!(table.get(iid(3)).expect("store").is_unknown());
        assert_eq!(verify_footprints(&f, &effects, &facts, &table, 7), Ok(()));
    }

    #[test]
    fn a_property_write_narrows_only_for_a_proven_own_property() {
        let f = func_of(&[
            (iid(0), PcOp::Const { val: PcConst::Int(3) }, Some(vid(5))),
            (iid(1), PcOp::SetProp { obj: vid(1), key: vid(5), val: vid(6) }, None),
        ]);
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(iid(0), quiet());
        effects.insert(iid(1), quiet());
        // Without the own-data-property proof: the whole object.
        let facts = FactSet::new();
        let table = derive_footprints(&f, &effects, &facts, 7);
        assert!(table
            .get(iid(1))
            .expect("setprop")
            .writes
            .iter()
            .any(|r| matches!(r, FootprintRegion::PropsAll { .. })));
        assert_eq!(verify_footprints(&f, &effects, &facts, &table, 7), Ok(()));
        // With it: one slot.
        let mut facts2 = FactSet::new();
        facts2.admit(&Fact::OwnDataProperty(vid(1), PropertyKey::Static(3)));
        let table2 = derive_footprints(&f, &effects, &facts2, 7);
        assert!(table2
            .get(iid(1))
            .expect("setprop")
            .writes
            .iter()
            .any(|r| matches!(r, FootprintRegion::Prop { base, key: 3 } if *base == vid(1))));
        assert_eq!(verify_footprints(&f, &effects, &facts2, &table2, 7), Ok(()));
    }

    #[test]
    fn an_allocation_footprint_is_rooted_at_the_fresh_object() {
        let f = func_of(&[(iid(0), PcOp::AllocArray { len: vid(7) }, Some(vid(1)))]);
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let mut alloc = quiet();
        alloc.may_allocate = true;
        effects.insert(iid(0), alloc);
        let facts = FactSet::new();
        let table = derive_footprints(&f, &effects, &facts, 7);
        let fp = table.get(iid(0)).expect("alloc");
        assert!(!fp.is_unknown());
        assert!(fp.writes.iter().all(|r| r.base() == Some(vid(1))));
        assert_eq!(verify_footprints(&f, &effects, &facts, &table, 7), Ok(()));
    }

    #[test]
    fn a_top_write_effect_forces_the_unknown_footprint() {
        let f = func_of(&[(iid(0), PcOp::Load { addr: vid(1), offset: 8 }, Some(vid(2)))]);
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let mut top = quiet();
        top.writes = LocationSet::top();
        effects.insert(iid(0), top);
        let facts = FactSet::new();
        let table = derive_footprints(&f, &effects, &facts, 7);
        assert!(table.get(iid(0)).expect("load").is_unknown());
        assert_eq!(verify_footprints(&f, &effects, &facts, &table, 7), Ok(()));
    }
}