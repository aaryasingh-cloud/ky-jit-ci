//! 2026-10-27 §9.5 amendment: the checker arm for
//! [`m0::certificate::Claim::BasePressure`].
//!
//! The claim certifies the number of distinct array bases a loop's body
//! touches. It is **advisory**: a consumer whose vector emitter holds a fixed
//! number of base registers reads the certified count to decide when to split
//! a loop or spill, and no correctness-relevant emission decision may depend
//! on it. The re-derivation counts the distinct base names in the loop on
//! disk and requires exact agreement — trivially checkable, which is the
//! point: the claim exists so the consumer need not re-walk the IR itself.
//!
//! The count below is written out rather than borrowed from the producer's
//! helper. The checker's whole value is that it re-derives a fact from the
//! carried IR instead of believing the claim, and a shared helper would make
//! the two halves of that agreement one computation wearing two names — a bug
//! in the counting rule would then be certified and re-certified identically.
//! Counting base names is cheap enough that independence costs nothing here.

use m0::ir::Loop;

/// Re-derive the distinct-base count from `loop_` (the hash-bound loop on
/// disk) and require it to equal `bases`.
///
/// Returns `Ok(())` on exact agreement and `Err` naming both numbers
/// otherwise. A claim that asserts a count the loop on disk does not have is
/// rejected: a consumer would size its register allocation from a number that
/// does not describe the loop it is about to emit, which is precisely the
/// disagreement the certificate channel exists to catch.
pub fn verify(loop_: &Loop, bases: usize) -> Result<(), String> {
    let mut seen: Vec<&str> = Vec::new();
    for access in &loop_.body {
        if !seen.iter().any(|b| *b == access.base.as_str()) {
            seen.push(access.base.as_str());
        }
    }
    let actual = seen.len();
    if actual != bases {
        return Err(format!(
            "base-pressure claim says {} distinct base(s), the loop on disk has {}",
            bases, actual
        ));
    }
    Ok(())
}
