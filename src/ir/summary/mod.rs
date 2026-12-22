//! Interprocedural function summaries — BASELINE Phase 9.1 (FINAL.md §2.3).
//!
//! A [`FunctionSummary`] is the serialized, proof-carrying summary of one
//! function: its signature, effect summary, attached proof facts, and the
//! hashes that bind it to its bytecode and to its transitive dependencies.
//! Summaries are what the artifact cache (C3) stores and what the world
//! policy matcher checks before a cached native variant is reused (F6).

pub mod serialize;
pub mod deps;
pub mod world;
// BASELINE Phase 9.1 (FINAL.md §11): the canonical, deterministic encoding of
// a summary — the artifact payload a loader validates on load.
pub mod canonical;
// BASELINE Phase 9.1 (FINAL.md §11, F6): world policy matching for one summary.
pub mod world_match;
// BASELINE Phase 9.1 (FINAL.md §11, F6): transitive dependency hashes over the
// whole call graph, so a package's world hash covers every callee.
pub mod transitive;
// BASELINE Phase 7.3 (FINAL.md §7 T3): the whole-program inputs of the
// call-target package — closed-world call graph, exact intrinsic identity
// table, inlining profile (selection only, invariant 5), and the callee
// effect contract (reentrancy/exception/suspension).
pub mod t3;
// Whole-program specialization planner: the plan an artifact manifest carries
// as a C3 `Metadata` entry, binding every native/VM and direct/helper-call
// decision to the witnesses that justify it (F6, F3).
pub mod dps;

pub use serialize::{FunctionSummary, serialize_summary, deserialize_summary, SummaryError};
pub use deps::{DependencyGraph, DependencyHash, compute_transitive_deps, compute_summary_hash};
pub use world::{WorldPolicy, WorldState, WorldMatch, MutationKind, match_world};
pub use canonical::{
    decode_summary_record, encode_summary_record, record_hash, verify_summary_record,
    SummaryExtras, SummaryRecord, SUMMARY_ENCODING_VERSION, SUMMARY_HASH_DOMAIN,
};
pub use world_match::{
    admissible_functions, fp_profile_from_tag, match_package_world, match_summary_world,
    FpProfile, HostSummaryRef, LoadingWorld, WorldDeps, WorldRejectReason, WorldVerdict,
    GC_STACKMAP_ABI_VERSION, RUNTIME_ABI_VERSION,
};
pub use transitive::{
    compute_transitive_hash_of, SummaryPackage, TransitiveHashError, PACKAGE_WORLD_HASH_DOMAIN,
    TRANSITIVE_HASH_DOMAIN,
};
