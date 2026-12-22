//! 2026-10-27 §9.5 amendment: the producer for
//! [`crate::certificate::Claim::BasePressure`].
//!
//! Emits the certified count of distinct array bases the loop's body touches.
//! The fact is trivially re-derivable (the checker counts base names in the
//! loop on disk); the claim exists so a consumer deciding between a split and
//! a register spill need not re-walk the IR itself. Advisory only — never
//! soundness-load-bearing.
//!
//! A loop with **no** array accesses emits nothing. Zero is the degenerate
//! answer, and a claim asserting it would tell a consumer only what an empty
//! `body` already says: there is no pressure to manage, so there is no fact
//! worth an artifact. The choice is also the conservative one for the
//! certificate channel — the absence of a claim is never read as a fact, so a
//! consumer that sees no `BasePressure` entry falls back to counting the
//! accesses itself, which for an empty body is trivially zero.

use crate::certificate::{Certificate, Claim, Witness};
use crate::ir::Loop;

/// The base-pressure certificate for `loop_`, or `None` when the loop has no
/// array accesses (a zero-base loop carries no pressure fact worth a claim).
///
/// The count is the number of **distinct** `Access::base` names in
/// `loop_.body`: two accesses on the same base (`A[i]` and `A[i+1]`) hold one
/// base register, not two, so counting accesses would overstate the pressure
/// a consumer's emitter actually faces. The names are compared as strings,
/// which is the same identity rule the rest of the crate uses — the IR spells
/// one allocation with one base name.
pub fn base_pressure_certificate(loop_: &Loop) -> Option<Certificate> {
    let bases = distinct_base_count(loop_);
    if bases == 0 {
        return None;
    }
    Some(Certificate {
        level: "BASEPRESSURE".to_string(),
        loop_hash: loop_.hash(),
        pair: crate::certificate::emit::evidence_pair(loop_),
        claim: Claim::BasePressure { bases },
        witness: Witness::Phase5Evidence { loop_: Box::new(loop_.clone()) },
        checker: "m0-check".to_string(),
    })
}

/// The number of distinct array base names `loop_`'s body touches.
///
/// Deliberately **not** shared with the checker arm, which re-counts with its
/// own loop: the checker's value is that it re-derives a fact from the carried
/// IR rather than believing the claim, and a shared helper would make the two
/// halves of that agreement one computation wearing two names — a bug in the
/// counting rule would then be certified and re-certified identically. Counting
/// base names is cheap enough that independence costs nothing.
pub fn distinct_base_count(loop_: &Loop) -> usize {
    let mut seen: Vec<&str> = Vec::new();
    for access in &loop_.body {
        if !seen.iter().any(|b| *b == access.base.as_str()) {
            seen.push(access.base.as_str());
        }
    }
    seen.len()
}
