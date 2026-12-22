//! Witness checker for [`Fact::MemoryDependenceFree`] — the instruction has
//! no memory dependence (pure w.r.t. MemorySSA), so it can be reordered
//! freely within its block (subject to effect rules).
//!
//! Independent re-derivation: the instruction must exist in the function and
//! its op must be a non-memory op, AND its effect summary must agree (empty
//! reads/writes). A memory op or a memory-recording effect summary is a
//! direct contradiction; a missing instruction or missing effect summary
//! fails closed.

use super::{contradicted, malformed, not_witnessed, WitnessContext, WitnessError};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::PcOp;

/// Is `op` a memory-accessing op (load/store/alloc/property/call/throw)?
fn is_memory_op(op: &PcOp) -> bool {
    matches!(
        op,
        PcOp::Load { .. }
            | PcOp::Store { .. }
            | PcOp::Alloc { .. }
            | PcOp::AllocArray { .. }
            | PcOp::LoadElem { .. }
            | PcOp::StoreElem { .. }
            | PcOp::TypedArrayLoad { .. }
            | PcOp::TypedArrayStore { .. }
            | PcOp::GetProp { .. }
            | PcOp::SetProp { .. }
            | PcOp::Call { .. }
            | PcOp::Throw { .. }
    )
}

/// Independently witness `Fact::MemoryDependenceFree(inst)`.
pub fn check_memory_dependence_free(
    fact: &Fact,
    ctx: &WitnessContext,
) -> Result<(), WitnessError> {
    let inst = match fact {
        Fact::MemoryDependenceFree(inst) => *inst,
        _ => return Err(malformed(fact, "expected Fact::MemoryDependenceFree")),
    };
    let Some(op) = ctx.func.op(inst) else {
        return Err(not_witnessed(fact));
    };
    if is_memory_op(op) {
        return Err(contradicted(
            fact,
            format!("InstId({}) is a memory-accessing op", inst.0),
        ));
    }
    match ctx.effects.get(&inst) {
        // Missing effect summary fails closed.
        None => Err(not_witnessed(fact)),
        Some(e) if !e.reads.is_empty() || !e.writes.is_empty() => Err(contradicted(
            fact,
            format!("effect summary at InstId({}) records memory access", inst.0),
        )),
        Some(_) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::facts::validity::DominatorTree;
    use crate::ir::facts::witness::fixtures::func;
    use crate::ir::pcssa::effects::{EffectSummary, Location};
    use crate::ir::pcssa::ids::{InstId, ValueId};
    use crate::ir::pcssa::ops::PcConst;
    use std::collections::HashMap;

    #[test]
    fn test_memory_dependence_free_witnessed() {
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(1) })],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_memory_dependence_free(&Fact::MemoryDependenceFree(InstId(0)), &ctx).is_ok());
    }

    #[test]
    fn test_memory_dependence_free_rejected() {
        let doms = DominatorTree::new();
        // A load is a memory op -> Contradicted.
        let f = func(
            &[(InstId(0), PcOp::Load { addr: ValueId(8), offset: 0 })],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_memory_dependence_free(&Fact::MemoryDependenceFree(InstId(0)), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // An effect summary recording a write contradicts the fact.
        let f2 = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(1) })],
            &[(ValueId(1), InstId(0))],
        );
        let mut w = EffectSummary::pure();
        w.writes.insert(Location::Field(ValueId(8), 0));
        let mut effects2: HashMap<InstId, EffectSummary> = HashMap::new();
        effects2.insert(InstId(0), w);
        let ctx2 = WitnessContext::new(&f2, &effects2, &doms);
        assert!(matches!(
            check_memory_dependence_free(&Fact::MemoryDependenceFree(InstId(0)), &ctx2),
            Err(WitnessError::Contradicted { .. })
        ));
        // Unknown instruction -> NotWitnessed.
        let effects3: HashMap<InstId, EffectSummary> = HashMap::new();
        let ctx3 = WitnessContext::new(&f2, &effects3, &doms);
        assert!(matches!(
            check_memory_dependence_free(&Fact::MemoryDependenceFree(InstId(77)), &ctx3),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // Missing effect summary -> NotWitnessed (fail closed).
        assert!(matches!(
            check_memory_dependence_free(&Fact::MemoryDependenceFree(InstId(0)), &ctx3),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }

    #[test]
    fn test_malformed_fact_rejected() {
        let f = func(&[], &[]);
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_memory_dependence_free(&Fact::FPReassoc(InstId(0)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
    }
}
