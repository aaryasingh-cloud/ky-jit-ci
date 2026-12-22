//! PC-SSA — proof-carrying SSA (pc_ssa.md Phase 1).
//!
//! Phase A1: stable-ID CFG and value representation. `cfg` is the CFG
//! container with the strict sealing policy (erratum B); `ids`/`edge`/
//! `value`/`block` are the pinned representation types.

pub mod block;
pub mod builder;
pub mod cfg;
pub mod edge;
pub mod effects;
pub mod facts_producer;
pub mod gate;
pub mod hoist;
pub mod ids;
pub mod memory;
pub mod ops;
pub mod phi;
pub mod runtime;
pub mod tdz;
pub mod transform;
pub mod value;
pub mod spp_adapter;
pub mod verify_dominance;
pub mod verify_structural;

pub use block::{Block, Phi, PhiState, Terminator};
pub use builder::{SsaBuilder, VarId};
pub use cfg::{Cfg, CfgError};
pub use edge::{Edge, EdgeKind, EdgeOrigin, TransferPhase};
pub use effects::{can_commute, invalidate_on_unknown_call, AliasClass, AtomicOrdering, DependencyGraph, EffectSummary, Location, LocationSet, MemoryDef, MemoryPhi, MemorySsa, MemoryUse, MemDefId, MemPhiId, MemUseId, PropertyKey, LOCATION_CAP};
pub use ops::{ArithOp, BitwiseOp, Guard, GuardRecipe, PcPropertyOp, PropertyKey as OpsPropertyKey, TerminalAction};
pub use gate::{run_phase_a_gate, GateError, PhaseAGateReport};
pub use hoist::{
    apply_hoist, discover_loops, dominators_of, effect_table, generic_effect_of, guard_array_kind,
    guard_execution_count, guard_invalidation_keys, guard_kind_name, guard_obligations, guard_reads,
    guard_shape, grammar_key, inventory_census, top_effect, GuardHoistProposal, GuardHoister,
    GuardInventory, GuardObligation, HoistedGuards, LoopInfo,
};
pub use ids::{
    BlockId, ConstantId, EdgeId, EntryDefId, IdArena, IdNew, InstId, InternalDefId, ParamId, PhiId,
    ValueId,
};
pub use phi::{check_phi_coverage, CoverageError, PhiSimplifier, Use};
pub use runtime::{
    compute_liveness, stack_map_at, verify_exception_metadata, verify_gc_contract, Continuation,
    DerivedPointer, ExceptionHandler, FieldId, GcError, MaterializationMap, MetadataError, Safepoint,
    SafepointKind, SafepointSet, Slot, SlotLocation, StackMap, VirtualObjId,
};
pub use spp_adapter::{validate_result_contract, AdapterError, SPPRequest, SPPResult};
pub use tdz::{verify_tdz_safety, CheckTDZ, ReferenceErrorValue, TdzError, UseSite, TDZ_SENTINEL_DESC};
pub use transform::{validate_transformation, derive_kill_set, facts_invalidated_by_unknown_call, Certificate, CorrectnessRoute, FactKind, IndependentVerifier, Transform, TransformId, TrustBoundary, ValidationError, TRUST_BOUNDARY};
pub use value::ValueDefinition;
pub use verify_dominance::{compute_dominators, dominates, verify_dominance, DominanceError};
pub use verify_structural::{
    apply_fault, build_value_defs, check_cfg_consistency, check_join_point_placement,
    check_operand_liveness, check_phi_operands_match_preds, check_termination,
    check_unique_definitions, verify_structural, Fault, StructuralError,
};
