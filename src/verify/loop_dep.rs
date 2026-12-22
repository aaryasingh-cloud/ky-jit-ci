//! Loop Dependence Verifier — BASELINE.md Phase 4.4 (`src/verify/loop_dep.rs`).
//!
//! Independent check that a loop nest has no RAW/WAR/WAW hazards before a
//! vectorizing or distributing transform (T5) is admitted. Per BASELINE
//! §4.4 the checker requires an affine result or a trusted witness; this
//! verifier takes the conservative route — accesses on the *same base* are
//! treated as may-aliasing (distinct `ValueId` indices cannot be proven
//! disjoint without an affine witness), and any write paired with another
//! access on that base is a hazard:
//!
//! - write `i` then read `j` → [`LoopDepError::RawHazard`] (read-after-write)
//! - read `i` then write `j` → [`LoopDepError::WarHazard`] (write-after-read)
//! - write `i` then write `j` → [`LoopDepError::WawHazard`] (write-after-write)
//!
//! Read-only pairs and accesses on distinct bases are accepted. The hazard
//! is reported on the *later* access, whose instruction is taken from
//! `body_insts` at the same position as the access in `memory_accesses`
//! (`InstId(u32::MAX)` sentinel when the lists differ in length). Iteration
//! is in access order, so the first hazard reported is deterministic.

use crate::ir::pcssa::ids::InstId;
use crate::opt::simd_tiling::LoopNest;
use std::fmt;

/// A loop dependence violation found by the verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopDepError {
    /// Read-after-write hazard on the same base.
    RawHazard { inst: InstId },
    /// Write-after-read hazard on the same base.
    WarHazard { inst: InstId },
    /// Write-after-write hazard on the same base.
    WawHazard { inst: InstId },
}

impl fmt::Display for LoopDepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoopDepError::RawHazard { inst } => {
                write!(f, "RAW hazard at InstId({}) in loop nest", inst.0)
            }
            LoopDepError::WarHazard { inst } => {
                write!(f, "WAR hazard at InstId({}) in loop nest", inst.0)
            }
            LoopDepError::WawHazard { inst } => {
                write!(f, "WAW hazard at InstId({}) in loop nest", inst.0)
            }
        }
    }
}

impl std::error::Error for LoopDepError {}

/// Verify that `loop_nest` has no RAW/WAR/WAW hazards between its memory
/// accesses. `Ok(())` = the nest is dependence-free (or read-only on each
/// base), so vectorization/distribution may be considered.
pub fn verify_loop_dependence(loop_nest: &LoopNest) -> Result<(), LoopDepError> {
    let acc = &loop_nest.memory_accesses;
    // The instruction of the access at position `idx` — `memory_accesses`
    // are listed in the same order as their instructions in `body_insts`.
    let inst_of = |idx: usize| loop_nest.body_insts.get(idx).copied().unwrap_or(InstId(u32::MAX));
    for i in 0..acc.len() {
        for j in (i + 1)..acc.len() {
            // Distinct base values are treated as disjoint; the same base
            // may alias (no affine witness is available here).
            if acc[i].base != acc[j].base {
                continue;
            }
            let err = match (acc[i].is_write, acc[j].is_write) {
                (true, false) => Some(LoopDepError::RawHazard { inst: inst_of(j) }),
                (false, true) => Some(LoopDepError::WarHazard { inst: inst_of(j) }),
                (true, true) => Some(LoopDepError::WawHazard { inst: inst_of(j) }),
                (false, false) => None,
            };
            if let Some(e) = err {
                return Err(e);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::ids::{BlockId, ValueId};
    use crate::opt::simd_tiling::MemoryAccess;

    fn access(base: u32, is_write: bool) -> MemoryAccess {
        MemoryAccess {
            base: ValueId(base),
            index: ValueId(0),
            stride: 1,
            elem_size: 8,
            is_write,
            is_contiguous: true,
        }
    }

    fn nest(accesses: Vec<MemoryAccess>, body: Vec<InstId>) -> LoopNest {
        LoopNest {
            header: BlockId(0),
            latch: BlockId(1),
            iv: ValueId(0),
            bounds: (0, 10, 1),
            body_insts: body,
            memory_accesses: accesses,
            depth: 0,
            parent: None,
        }
    }

    /// Read-only loop body (two loads on the same base): accepted.
    #[test]
    fn verify_loop_dependence_accepts_read_only_body() {
        let n = nest(
            vec![access(0, false), access(0, false)],
            vec![InstId(0), InstId(1)],
        );
        assert!(verify_loop_dependence(&n).is_ok());
    }

    /// Write then read on the same base: RAW hazard on the later inst.
    #[test]
    fn verify_loop_dependence_rejects_raw_hazard() {
        let n = nest(
            vec![access(0, true), access(0, false)],
            vec![InstId(0), InstId(1)],
        );
        let err = verify_loop_dependence(&n).unwrap_err();
        assert_eq!(err, LoopDepError::RawHazard { inst: InstId(1) });
    }

    /// Read then write (WAR) and write then write (WAW) on the same base.
    #[test]
    fn verify_loop_dependence_rejects_war_and_waw_hazards() {
        let war = nest(
            vec![access(0, false), access(0, true)],
            vec![InstId(0), InstId(1)],
        );
        assert_eq!(
            verify_loop_dependence(&war).unwrap_err(),
            LoopDepError::WarHazard { inst: InstId(1) }
        );
        let waw = nest(
            vec![access(0, true), access(0, true)],
            vec![InstId(0), InstId(1)],
        );
        assert_eq!(
            verify_loop_dependence(&waw).unwrap_err(),
            LoopDepError::WawHazard { inst: InstId(1) }
        );
        // Distinct bases never alias: accepted even with writes.
        let disjoint = nest(
            vec![access(0, true), access(1, false)],
            vec![InstId(0), InstId(1)],
        );
        assert!(verify_loop_dependence(&disjoint).is_ok());
    }
}
