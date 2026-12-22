//! Alias Verifier — BASELINE.md Phase 4.4 (`src/verify/alias.rs`).
//!
//! Independent re-check of alias claims against the IR's effect summaries
//! (F3): a `NoAlias` fact is only valid if no intervening effect can write
//! between the two accesses. The verifier derives everything from the IR +
//! the effect table — producer kill sets are never trusted (A8.4).
//!
//! For every pair of memory accesses `(i, j)`, `i` before `j` in the same
//! block, whose [`AliasClass`]es may alias:
//! 1. if `i` is a write, its own effect summary must record the write of
//!    `j`'s location — otherwise [`AliasError::MayAlias`] (the claimed
//!    effects are inconsistent with the may-alias);
//! 2. every instruction strictly between `i` and `j` must have an effect
//!    summary that neither writes an intersecting location nor runs
//!    user/host code, re-enters, or touches shared memory — otherwise
//!    [`AliasError::InterveningEffect`]. A missing effect summary is
//!    treated conservatively as an intervening effect.
//!
//! Iteration is in block/instruction order, so the first violation reported
//! is deterministic.

use crate::ir::pcssa::effects::{AliasClass, EffectSummary, Location, LocationSet, PropertyKey};
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::verify::PcssaFunction;
use std::collections::HashMap;
use std::fmt;

/// An alias violation found by the verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasError {
    /// Two may-aliasing accesses whose write is not recorded in the
    /// writer's effect summary.
    MayAlias { a: ValueId, b: ValueId },
    /// An instruction between two may-aliasing accesses may write an
    /// intersecting location or run observable code.
    InterveningEffect { inst: InstId },
}

impl fmt::Display for AliasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AliasError::MayAlias { a, b } => write!(
                f,
                "ValueId({}) and ValueId({}) may alias but the write is not in the effect summary",
                a.0, b.0
            ),
            AliasError::InterveningEffect { inst } => {
                write!(f, "intervening effect at InstId({}) between may-aliasing accesses", inst.0)
            }
        }
    }
}

impl std::error::Error for AliasError {}

/// One memory access in program order.
struct Access {
    inst: InstId,
    /// The address/base value (reported in `MayAlias`).
    addr: ValueId,
    /// The abstract location accessed (for effect intersection).
    loc: Location,
    /// The alias class of the access.
    class: AliasClass,
    is_write: bool,
}

/// Classify a memory op as an [`Access`]; `None` for non-memory ops.
fn access_of(inst: InstId, op: &PcOp) -> Option<Access> {
    match op {
        PcOp::Load { addr, offset } => Some(Access {
            inst,
            addr: *addr,
            loc: Location::Field(*addr, *offset as u32),
            class: AliasClass::Property { base: *addr, key: PropertyKey::Static(*offset as u32) },
            is_write: false,
        }),
        PcOp::Store { addr, offset, .. } => Some(Access {
            inst,
            addr: *addr,
            loc: Location::Field(*addr, *offset as u32),
            class: AliasClass::Property { base: *addr, key: PropertyKey::Static(*offset as u32) },
            is_write: true,
        }),
        PcOp::LoadElem { arr, .. } | PcOp::TypedArrayLoad { arr, .. } => Some(Access {
            inst,
            addr: *arr,
            loc: Location::Elements(*arr),
            class: AliasClass::Element { base: *arr },
            is_write: false,
        }),
        PcOp::StoreElem { arr, .. } | PcOp::TypedArrayStore { arr, .. } => Some(Access {
            inst,
            addr: *arr,
            loc: Location::Elements(*arr),
            class: AliasClass::Element { base: *arr },
            is_write: true,
        }),
        PcOp::GetProp { obj, .. } => Some(Access {
            inst,
            addr: *obj,
            loc: Location::AllFields(*obj),
            class: AliasClass::Property { base: *obj, key: PropertyKey::Dynamic },
            is_write: false,
        }),
        PcOp::SetProp { obj, .. } => Some(Access {
            inst,
            addr: *obj,
            loc: Location::AllFields(*obj),
            class: AliasClass::Property { base: *obj, key: PropertyKey::Dynamic },
            is_write: true,
        }),
        _ => None,
    }
}

/// Verify that no pair of may-aliasing accesses is separated by an
/// intervening effect, and that every may-aliasing write is recorded in its
/// own effect summary. `Ok(())` = the alias structure is consistent.
pub fn verify_alias(
    func: &PcssaFunction,
    effects: &HashMap<InstId, EffectSummary>,
) -> Result<(), AliasError> {
    for insts in func.blocks.values() {
        let accesses: Vec<Access> = insts
            .iter()
            .filter_map(|&i| func.op(i).and_then(|op| access_of(i, op)))
            .collect();
        for i in 0..accesses.len() {
            for j in (i + 1)..accesses.len() {
                let (a, b) = (&accesses[i], &accesses[j]);
                if !a.class.may_alias(&b.class) {
                    continue;
                }
                // (1) A may-aliasing write must be recorded in the writer's
                // own effect summary.
                if a.is_write {
                    match effects.get(&a.inst) {
                        None => {
                            return Err(AliasError::MayAlias { a: a.addr, b: b.addr });
                        }
                        Some(e) if !e.writes.is_top() && !e.writes.contains(&b.loc) => {
                            return Err(AliasError::MayAlias { a: a.addr, b: b.addr });
                        }
                        _ => {}
                    }
                }
                // (2) No instruction strictly between the two accesses may
                // write an intersecting location or run observable code.
                let pos_i = insts.iter().position(|&x| x == a.inst).unwrap_or(0);
                let pos_j = insts.iter().position(|&x| x == b.inst).unwrap_or(insts.len());
                for &mid in &insts[(pos_i + 1)..pos_j] {
                    match effects.get(&mid) {
                        None => return Err(AliasError::InterveningEffect { inst: mid }),
                        Some(e) => {
                            let mut want = LocationSet::new();
                            want.insert(b.loc);
                            if e.may_call_user_code
                                || e.may_call_host
                                || e.may_reenter
                                || e.may_access_shared_memory
                                || e.writes.intersects(&want)
                            {
                                return Err(AliasError::InterveningEffect { inst: mid });
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::block::Terminator;
    use crate::ir::pcssa::ids::BlockId;

    fn func(insts: Vec<(InstId, PcOp)>) -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        f.blocks.insert(BlockId(0), insts.iter().map(|(i, _)| *i).collect());
        for (i, op) in insts {
            f.insts.insert(i, op);
        }
        f.terminators.insert(BlockId(0), Terminator::Return { value: None });
        f
    }

    fn eff_with_write(loc: Location) -> EffectSummary {
        let mut e = EffectSummary::pure();
        e.writes.insert(loc);
        e
    }

    /// Store then load of the same field, store's effect records the write:
    /// accepted.
    #[test]
    fn verify_alias_accepts_recorded_write_then_read() {
        let f = func(vec![
            (InstId(0), PcOp::Store { addr: ValueId(0), offset: 8, val: ValueId(1) }),
            (InstId(1), PcOp::Load { addr: ValueId(0), offset: 8 }),
        ]);
        let mut effects = HashMap::new();
        effects.insert(InstId(0), eff_with_write(Location::Field(ValueId(0), 8)));
        effects.insert(InstId(1), EffectSummary::pure());
        assert!(verify_alias(&f, &effects).is_ok());
    }

    /// Same shape but the store has no effect summary: MayAlias.
    #[test]
    fn verify_alias_rejects_unrecorded_write() {
        let f = func(vec![
            (InstId(0), PcOp::Store { addr: ValueId(0), offset: 8, val: ValueId(1) }),
            (InstId(1), PcOp::Load { addr: ValueId(0), offset: 8 }),
        ]);
        let effects = HashMap::new();
        let err = verify_alias(&f, &effects).unwrap_err();
        assert_eq!(err, AliasError::MayAlias { a: ValueId(0), b: ValueId(0) });
    }

    /// A call between a store and a may-aliasing load: InterveningEffect.
    #[test]
    fn verify_alias_rejects_intervening_call() {
        let f = func(vec![
            (InstId(0), PcOp::Store { addr: ValueId(0), offset: 8, val: ValueId(1) }),
            (InstId(1), PcOp::Call { callee: ValueId(2), args: vec![] }),
            (InstId(2), PcOp::Load { addr: ValueId(0), offset: 8 }),
        ]);
        let mut effects = HashMap::new();
        effects.insert(InstId(0), eff_with_write(Location::Field(ValueId(0), 8)));
        let mut call_eff = EffectSummary::pure();
        call_eff.may_call_user_code = true;
        effects.insert(InstId(1), call_eff);
        effects.insert(InstId(2), EffectSummary::pure());
        let err = verify_alias(&f, &effects).unwrap_err();
        assert_eq!(err, AliasError::InterveningEffect { inst: InstId(1) });
    }
}
