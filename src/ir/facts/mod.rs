//! Proof facts — BASELINE Phase 4.2 (FINAL.md §6.1): fact grammar, core fact
//! families, and the validity checker.
//!
//! A *fact* is a proof-carrying claim attached to a PC-SSA value or
//! instruction. Facts are produced by fact producers, serialized into proof
//! packages (C3 package format), and re-checked by the independent verifier.
//! A valid fact is necessary but NOT sufficient for a valid rewrite (finding
//! F3): [`validity::ValidityChecker`] validates the fact itself (dominance,
//! effects, world dependencies, runtime preconditions, GC), while
//! `src/verify/` replays the approved rewrite rules. The per-family
//! [`witness`] checkers independently re-derive each fact from the IR
//! (producer claims are never trusted, A8.4).

pub mod grammar;
pub mod core;
pub mod validity;
pub mod witness;

pub use grammar::{Fact, FactId};
pub use core::{FactFamily, NonNull, ValueType, ExactInteger, IntRange, ShapeFact, OwnDataProperty, PrototypeFact, InBounds, StableBacking, NoAlias, NoEscape, NoCapture, IdentityPreserved, MemoryDependenceFree, CallTarget, Aligned, FPReassoc};
pub use validity::{ValidityChecker, ValidityError, check_validity};
pub use witness::{check_fact, Witness, WitnessChecker, WitnessContext, WitnessError};
