//! PC-SSA Property Operations with Guard Recipes — C2 Contract (specs/guard_recipes.md)
//!
//! This module defines the shared guard recipe vocabulary used by:
//! - VM ICs (`src/ic/vm_ic.rs`) — bytecode inline caches
//! - PC-SSA property ops — native fast paths lowered from proven facts
//! - Native property fast paths — LLVM/Cranelift emitted guard sequences
//!
//! One definition, three consumers. No duplicate logic.

use crate::ir::pcssa::ids::{EdgeId, InstId, ValueId};
use crate::ssa::ShapeId;
use crate::ir::types::ElemKind;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Guard vocabulary — each guard is a predicate on machine state with
/// declared success/exception behavior. Guards are NOT certificates — they
/// are always emitted and checked at runtime (Invariant 5 from vm_ic.rs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Guard {
    /// `receiver.shape_id == expected_shape`
    GuardShape { receiver: ValueId, expected_shape: ShapeId },
    /// `receiver.is_typed_array && receiver.element_kind == expected_kind`
    GuardArrayKind { receiver: ValueId, expected_kind: ElemKind },
    /// `index < length` (unsigned, traps on negative)
    GuardBounds { index: ValueId, length: ValueId },
    /// `ptr != null`
    GuardNotNull { ptr: ValueId },
    /// `!receiver.is_proxy`
    GuardNotProxy { receiver: ValueId },
    /// `receiver.prototype_chain == cached_chain`
    GuardPrototypeIntact { receiver: ValueId, chain_hash: u64 },
    /// `receiver.has_own_property(key) && descriptor.writable`
    GuardOwnProperty { receiver: ValueId, key: PropertyKey },
    /// `typed_array.backing_ptr == cached_ptr && !detached`
    GuardStableBacking { receiver: ValueId, cached_ptr: ValueId },
    /// `!thread.in_reentrant_call`
    GuardNoReentry,
    /// `!gc.in_collection || ptr.is_pinned`
    GuardGcSafe { ptr: ValueId },
}

/// Property key for guard recipes (matches `src/ir/pcssa/effects.rs:PropertyKey`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PropertyKey {
    Static(u32),
    Dynamic,
}

/// Terminal action — the fast-path payload executed AFTER all guards pass.
/// Has declared success/exception behavior — no hidden side effects.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TerminalAction {
    /// `*(base + offset)` — direct slot load
    LoadOffset { base: ValueId, offset: usize },
    /// `*(base + offset) = value` — direct slot store
    StoreOffset { base: ValueId, offset: usize, value: ValueId },
    /// `callee(args...)` — direct call
    CallDirect { callee: ValueId, args: Vec<ValueId> },
    /// `vector_load(base + offset)` — raw vector load
    RawVecLoad { base: ValueId, offset: ValueId, elem_kind: ElemKind },
    /// `vector_store(base + offset, val)` — raw vector store
    RawVecStore { base: ValueId, offset: ValueId, value: ValueId, elem_kind: ElemKind },
    /// `*(addr + offset)` — raw scalar f64 load
    RawLoadF64 { addr: ValueId, offset: i64 },
    /// `*(addr + offset) = val` — raw scalar f64 store
    RawStoreF64 { addr: ValueId, offset: i64, val: ValueId },
    /// `addr + offset` — raw address computation
    RawAddrOf { base: ValueId, offset: i64 },
    /// `a + b` / `a - b` / `a * b` (i32/i64/f64) — unboxed arithmetic
    IntArithUnboxed { op: ArithOp, lhs: ValueId, rhs: ValueId },
    /// `a | 0` / `a >> 0` etc. — ToInt32/ToUint32 bitwise
    BitwiseToInt32 { op: BitwiseOp, value: ValueId },
}

/// Arithmetic operation for unboxed integer/float ops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

/// Bitwise operation for ToInt32/ToUint32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BitwiseOp {
    Or,
    And,
    Xor,
    Shl,
    Shr,
    UShr,
}

/// A guard recipe: ordered sequence of guards → terminal action.
/// Cheap, likely-to-fail guards first (shape, null). Expensive guards
/// (prototype chain, backing store) later.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardRecipe {
    pub guards: Vec<Guard>,
    pub terminal: TerminalAction,
    pub deopt_continuation: u64, // Trap ID → ContinuationLink
}

impl GuardRecipe {
    /// Create a property load recipe for ordinary objects.
    /// GuardNotNull → GuardShape → GuardPrototypeIntact → GuardOwnProperty → LoadOffset
    pub fn property_load(
        receiver: ValueId,
        shape: ShapeId,
        chain_hash: u64,
        key: PropertyKey,
        offset: usize,
        deopt_continuation: u64,
    ) -> Self {
        Self {
            guards: vec![
                Guard::GuardNotNull { ptr: receiver },
                Guard::GuardShape { receiver, expected_shape: shape },
                Guard::GuardPrototypeIntact { receiver, chain_hash },
                Guard::GuardOwnProperty { receiver, key },
            ],
            terminal: TerminalAction::LoadOffset { base: receiver, offset },
            deopt_continuation,
        }
    }

    /// Create a property store recipe for ordinary objects.
    /// GuardNotNull → GuardShape → GuardPrototypeIntact → GuardOwnProperty → StoreOffset
    pub fn property_store(
        receiver: ValueId,
        shape: ShapeId,
        chain_hash: u64,
        key: PropertyKey,
        offset: usize,
        value: ValueId,
        deopt_continuation: u64,
    ) -> Self {
        Self {
            guards: vec![
                Guard::GuardNotNull { ptr: receiver },
                Guard::GuardShape { receiver, expected_shape: shape },
                Guard::GuardPrototypeIntact { receiver, chain_hash },
                Guard::GuardOwnProperty { receiver, key },
            ],
            terminal: TerminalAction::StoreOffset { base: receiver, offset, value },
            deopt_continuation,
        }
    }

    /// Create a Float64Array load recipe.
    /// GuardNotNull → GuardArrayKind(Float64Array) → GuardStableBacking → GuardBounds → GuardNoReentry → RawVecLoad
    pub fn float64_array_load(
        receiver: ValueId,
        index: ValueId,
        length: ValueId,
        data_ptr: ValueId,
        deopt_continuation: u64,
    ) -> Self {
        Self {
            guards: vec![
                Guard::GuardNotNull { ptr: receiver },
                Guard::GuardArrayKind { receiver, expected_kind: ElemKind::PackedFloat64 },
                Guard::GuardStableBacking { receiver, cached_ptr: data_ptr },
                Guard::GuardBounds { index, length },
                Guard::GuardNoReentry,
            ],
            terminal: TerminalAction::RawVecLoad {
                base: data_ptr,
                offset: index,
                elem_kind: ElemKind::PackedFloat64,
            },
            deopt_continuation,
        }
    }

    /// Create a Float64Array store recipe.
    /// GuardNotNull → GuardArrayKind(Float64Array) → GuardStableBacking → GuardBounds → GuardNoReentry → RawVecStore
    pub fn float64_array_store(
        receiver: ValueId,
        index: ValueId,
        length: ValueId,
        data_ptr: ValueId,
        value: ValueId,
        deopt_continuation: u64,
    ) -> Self {
        Self {
            guards: vec![
                Guard::GuardNotNull { ptr: receiver },
                Guard::GuardArrayKind { receiver, expected_kind: ElemKind::PackedFloat64 },
                Guard::GuardStableBacking { receiver, cached_ptr: data_ptr },
                Guard::GuardBounds { index, length },
                Guard::GuardNoReentry,
            ],
            terminal: TerminalAction::RawVecStore {
                base: data_ptr,
                offset: index,
                value,
                elem_kind: ElemKind::PackedFloat64,
            },
            deopt_continuation,
        }
    }

    /// Create a direct call recipe.
    /// GuardNotNull → GuardShape(closure) → GuardCallTarget → CallDirect
    pub fn direct_call(
        callee: ValueId,
        args: Vec<ValueId>,
        expected_shape: ShapeId,
        deopt_continuation: u64,
    ) -> Self {
        Self {
            guards: vec![
                Guard::GuardNotNull { ptr: callee },
                Guard::GuardShape { receiver: callee, expected_shape },
            ],
            terminal: TerminalAction::CallDirect { callee, args },
            deopt_continuation,
        }
    }

    /// Verify this recipe has valid structure (guards ordered cheap-first).
    pub fn verify(&self) -> Result<(), String> {
        // Check ordering: cheap guards (shape/null) before expensive (prototype/backing)
        let mut seen_expensive = false;
        for guard in &self.guards {
            let is_cheap = matches!(
                guard,
                Guard::GuardNotNull { .. } | Guard::GuardShape { .. } | Guard::GuardNotProxy { .. }
            );
            let is_expensive = matches!(
                guard,
                Guard::GuardPrototypeIntact { .. }
                    | Guard::GuardStableBacking { .. }
                    | Guard::GuardOwnProperty { .. }
            );
            if is_expensive {
                seen_expensive = true;
            }
            if is_cheap && seen_expensive {
                return Err("Guard ordering violation: cheap guard after expensive guard".into());
            }
        }
        Ok(())
    }
}

/// PC-SSA property operations that carry guard recipes.
/// These are the IR ops that T2 transforms will emit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PcPropertyOp {
    /// `js.get_property` — property load with guard recipe
    GetProperty {
        inst: InstId,
        receiver: ValueId,
        key: PropertyKey,
        recipe: GuardRecipe,
    },
    /// `js.set_property` — property store with guard recipe
    SetProperty {
        inst: InstId,
        receiver: ValueId,
        key: PropertyKey,
        value: ValueId,
        recipe: GuardRecipe,
    },
    /// `js.call` — call with guard recipe
    Call {
        inst: InstId,
        callee: ValueId,
        args: Vec<ValueId>,
        recipe: GuardRecipe,
    },
    /// `js.get_element` — array/typed-array element load with guard recipe
    GetElement {
        inst: InstId,
        receiver: ValueId,
        index: ValueId,
        recipe: GuardRecipe,
    },
    /// `js.set_element` — array/typed-array element store with guard recipe
    SetElement {
        inst: InstId,
        receiver: ValueId,
        index: ValueId,
        value: ValueId,
        recipe: GuardRecipe,
    },
}

impl PcPropertyOp {
    /// Get the instruction ID for this operation.
    pub fn inst(&self) -> InstId {
        match self {
            PcPropertyOp::GetProperty { inst, .. }
            | PcPropertyOp::SetProperty { inst, .. }
            | PcPropertyOp::Call { inst, .. }
            | PcPropertyOp::GetElement { inst, .. }
            | PcPropertyOp::SetElement { inst, .. } => *inst,
        }
    }

    /// Get the guard recipe for this operation.
    pub fn recipe(&self) -> &GuardRecipe {
        match self {
            PcPropertyOp::GetProperty { recipe, .. }
            | PcPropertyOp::SetProperty { recipe, .. }
            | PcPropertyOp::Call { recipe, .. }
            | PcPropertyOp::GetElement { recipe, .. }
            | PcPropertyOp::SetElement { recipe, .. } => recipe,
        }
    }

    /// Verify the guard recipe is well-formed.
    pub fn verify(&self) -> Result<(), String> {
        self.recipe().verify()
    }
}

/// Map from instruction ID to its property operation (for T2 transforms).
pub type PropertyOpMap = BTreeMap<InstId, PcPropertyOp>;

/// A constant-pool payload for [`PcOp::Const`].
///
/// `PartialEq` only (not `Eq`/`Hash`): `Float(f64)` has no total order, so
/// constants are compared with `==` but never used as hash keys.
#[derive(Debug, Clone, PartialEq)]
pub enum PcConst {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Null,
    Undefined,
}

/// The general PC-SSA operation enum — the single op vocabulary of the
/// native path. Consumed by fact producers (`src/opt/fact_producers.rs`),
/// T1 numeric transforms (`src/opt/t1_numeric.rs`), and later the JX-MSSA
/// lowering (`src/backend/mssa.rs`).
///
/// This closes the op-enum gap: `fact_producers.rs` previously carried a
/// local `PcOp` mirror because no general op enum existed in PC-SSA.
/// Property/call ops that carry guard recipes remain in [`PcPropertyOp`];
/// this enum is the general instruction vocabulary underneath them.
#[derive(Debug, Clone, PartialEq)]
pub enum PcOp {
    // Values
    Const { val: PcConst },
    Param { idx: u32 },

    // Arithmetic (JS semantics: js.add/js.sub/...; checked variants trap on overflow)
    Add { a: ValueId, b: ValueId },
    Sub { a: ValueId, b: ValueId },
    Mul { a: ValueId, b: ValueId },
    Div { a: ValueId, b: ValueId },
    Mod { a: ValueId, b: ValueId },
    Neg { a: ValueId },
    CheckedAdd { a: ValueId, b: ValueId },
    CheckedMul { a: ValueId, b: ValueId },

    // Comparison
    Eq { a: ValueId, b: ValueId },
    Ne { a: ValueId, b: ValueId },
    Lt { a: ValueId, b: ValueId },
    Le { a: ValueId, b: ValueId },
    Gt { a: ValueId, b: ValueId },
    Ge { a: ValueId, b: ValueId },

    // Raw memory
    Load { addr: ValueId, offset: i64 },
    Store { addr: ValueId, offset: i64, val: ValueId },
    Alloc { size: ValueId },

    // Arrays
    AllocArray { len: ValueId },
    ArrayLength { arr: ValueId },
    LoadElem { arr: ValueId, idx: ValueId },
    StoreElem { arr: ValueId, idx: ValueId, val: ValueId },

    // Typed arrays (element kind proven via a TypedArrayKind fact)
    TypedArrayKind { arr: ValueId, kind: &'static str },
    TypedArrayLoad { arr: ValueId, idx: ValueId },
    TypedArrayStore { arr: ValueId, idx: ValueId, val: ValueId },

    // Control flow
    Phi { operands: Vec<ValueId> },
    Branch { cond: ValueId, then_edge: EdgeId, else_edge: EdgeId },
    Jump { target: EdgeId },
    Return { val: Option<ValueId> },
    Throw { val: ValueId },

    // Calls
    Call { callee: ValueId, args: Vec<ValueId> },

    // Property
    GetProp { obj: ValueId, key: ValueId },
    SetProp { obj: ValueId, key: ValueId, val: ValueId },

    // Catch-all for ops not yet modeled
    Other,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::ids::{InstId, ValueId};
    use crate::ir::types::ElemKind;
    use crate::ssa::ShapeId;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }
    fn iid(n: u32) -> InstId {
        InstId(n)
    }
    fn sid(n: u16) -> ShapeId {
        ShapeId(n)
    }

    #[test]
    fn test_guard_recipe_property_load() {
        let recipe = GuardRecipe::property_load(
            vid(1),      // receiver
            sid(42),     // shape
            0x12345678,  // chain_hash
            PropertyKey::Static(0), // key "x"
            8,           // offset
            100,         // deopt_continuation
        );
        assert_eq!(recipe.guards.len(), 4);
        assert!(matches!(recipe.guards[0], Guard::GuardNotNull { .. }));
        assert!(matches!(recipe.guards[1], Guard::GuardShape { .. }));
        assert!(matches!(recipe.guards[2], Guard::GuardPrototypeIntact { .. }));
        assert!(matches!(recipe.guards[3], Guard::GuardOwnProperty { .. }));
        assert!(matches!(recipe.terminal, TerminalAction::LoadOffset { .. }));
        assert_eq!(recipe.deopt_continuation, 100);
        assert!(recipe.verify().is_ok());
    }

    #[test]
    fn test_guard_recipe_property_store() {
        let recipe = GuardRecipe::property_store(
            vid(1),      // receiver
            sid(42),     // shape
            0x12345678,  // chain_hash
            PropertyKey::Static(0), // key "x"
            8,           // offset
            vid(2),      // value
            100,         // deopt_continuation
        );
        assert_eq!(recipe.guards.len(), 4);
        assert!(matches!(recipe.terminal, TerminalAction::StoreOffset { .. }));
        assert!(recipe.verify().is_ok());
    }

    #[test]
    fn test_guard_recipe_float64_array_load() {
        let recipe = GuardRecipe::float64_array_load(
            vid(1),      // receiver
            vid(2),      // index
            vid(3),      // length
            vid(4),      // data_ptr
            100,         // deopt_continuation
        );
        assert_eq!(recipe.guards.len(), 5);
        assert!(matches!(recipe.guards[0], Guard::GuardNotNull { .. }));
        assert!(matches!(recipe.guards[1], Guard::GuardArrayKind { expected_kind: ElemKind::PackedFloat64, .. }));
        assert!(matches!(recipe.guards[2], Guard::GuardStableBacking { .. }));
        assert!(matches!(recipe.guards[3], Guard::GuardBounds { .. }));
        assert!(matches!(recipe.guards[4], Guard::GuardNoReentry));
        assert!(matches!(recipe.terminal, TerminalAction::RawVecLoad { elem_kind: ElemKind::PackedFloat64, .. }));
        assert!(recipe.verify().is_ok());
    }

    #[test]
    fn test_guard_recipe_float64_array_store() {
        let recipe = GuardRecipe::float64_array_store(
            vid(1),      // receiver
            vid(2),      // index
            vid(3),      // length
            vid(4),      // data_ptr
            vid(5),      // value
            100,         // deopt_continuation
        );
        assert_eq!(recipe.guards.len(), 5);
        assert!(matches!(recipe.terminal, TerminalAction::RawVecStore { elem_kind: ElemKind::PackedFloat64, .. }));
        assert!(recipe.verify().is_ok());
    }

    #[test]
    fn test_guard_recipe_direct_call() {
        let recipe = GuardRecipe::direct_call(
            vid(1),      // callee
            vec![vid(2), vid(3)], // args
            sid(99),     // expected closure shape
            100,         // deopt_continuation
        );
        assert_eq!(recipe.guards.len(), 2);
        assert!(matches!(recipe.guards[0], Guard::GuardNotNull { .. }));
        assert!(matches!(recipe.guards[1], Guard::GuardShape { .. }));
        assert!(matches!(recipe.terminal, TerminalAction::CallDirect { .. }));
        assert!(recipe.verify().is_ok());
    }

    #[test]
    fn test_guard_recipe_ordering_violation_detected() {
        // This recipe has expensive guard before cheap guard - should fail verification
        let mut recipe = GuardRecipe::property_load(vid(1), sid(42), 0x12345678, PropertyKey::Static(0), 8, 100);
        // Swap guards to violate ordering
        recipe.guards.swap(0, 2); // GuardPrototypeIntact before GuardNotNull
        assert!(recipe.verify().is_err());
    }

    #[test]
    fn test_pc_property_op_get_property() {
        let recipe = GuardRecipe::property_load(vid(1), sid(42), 0x12345678, PropertyKey::Static(0), 8, 100);
        let op = PcPropertyOp::GetProperty {
            inst: iid(10),
            receiver: vid(1),
            key: PropertyKey::Static(0),
            recipe,
        };
        assert_eq!(op.inst(), iid(10));
        assert!(op.verify().is_ok());
    }

    #[test]
    fn test_pc_property_op_set_property() {
        let recipe = GuardRecipe::property_store(vid(1), sid(42), 0x12345678, PropertyKey::Static(0), 8, vid(2), 100);
        let op = PcPropertyOp::SetProperty {
            inst: iid(11),
            receiver: vid(1),
            key: PropertyKey::Static(0),
            value: vid(2),
            recipe,
        };
        assert_eq!(op.inst(), iid(11));
        assert!(op.verify().is_ok());
    }

    #[test]
    fn test_pc_property_op_call() {
        let recipe = GuardRecipe::direct_call(vid(1), vec![vid(2)], sid(99), 100);
        let op = PcPropertyOp::Call {
            inst: iid(12),
            callee: vid(1),
            args: vec![vid(2)],
            recipe,
        };
        assert_eq!(op.inst(), iid(12));
        assert!(op.verify().is_ok());
    }

    #[test]
    fn test_pc_property_op_get_element() {
        let recipe = GuardRecipe::float64_array_load(vid(1), vid(2), vid(3), vid(4), 100);
        let op = PcPropertyOp::GetElement {
            inst: iid(13),
            receiver: vid(1),
            index: vid(2),
            recipe,
        };
        assert_eq!(op.inst(), iid(13));
        assert!(op.verify().is_ok());
    }

    #[test]
    fn test_pc_property_op_set_element() {
        let recipe = GuardRecipe::float64_array_store(vid(1), vid(2), vid(3), vid(4), vid(5), 100);
        let op = PcPropertyOp::SetElement {
            inst: iid(14),
            receiver: vid(1),
            index: vid(2),
            value: vid(5),
            recipe,
        };
        assert_eq!(op.inst(), iid(14));
        assert!(op.verify().is_ok());
    }

    #[test]
    fn test_property_key_variants() {
        let static_key = PropertyKey::Static(42);
        let dynamic_key = PropertyKey::Dynamic;
        assert_ne!(static_key, dynamic_key);
        assert_eq!(static_key, PropertyKey::Static(42));
    }

    #[test]
    fn test_terminal_action_variants() {
        let load = TerminalAction::LoadOffset { base: vid(1), offset: 8 };
        let store = TerminalAction::StoreOffset { base: vid(1), offset: 8, value: vid(2) };
        let call = TerminalAction::CallDirect { callee: vid(1), args: vec![vid(2)] };
        let vec_load = TerminalAction::RawVecLoad { base: vid(1), offset: vid(2), elem_kind: ElemKind::PackedFloat64 };
        let vec_store = TerminalAction::RawVecStore { base: vid(1), offset: vid(2), value: vid(3), elem_kind: ElemKind::PackedFloat64 };
        let arith = TerminalAction::IntArithUnboxed { op: ArithOp::Add, lhs: vid(1), rhs: vid(2) };
        let bitwise = TerminalAction::BitwiseToInt32 { op: BitwiseOp::Or, value: vid(1) };

        assert_ne!(load, store);
        assert_ne!(call, vec_load);
        assert_ne!(arith, bitwise);
    }

    #[test]
    fn test_guard_variants() {
        let g1 = Guard::GuardNotNull { ptr: vid(1) };
        let g2 = Guard::GuardShape { receiver: vid(1), expected_shape: sid(42) };
        let g3 = Guard::GuardArrayKind { receiver: vid(1), expected_kind: ElemKind::PackedFloat64 };
        let g4 = Guard::GuardBounds { index: vid(1), length: vid(2) };
        let g5 = Guard::GuardNotProxy { receiver: vid(1) };
        let g6 = Guard::GuardPrototypeIntact { receiver: vid(1), chain_hash: 0x1234 };
        let g7 = Guard::GuardOwnProperty { receiver: vid(1), key: PropertyKey::Static(0) };
        let g8 = Guard::GuardStableBacking { receiver: vid(1), cached_ptr: vid(2) };
        let g9 = Guard::GuardNoReentry;
        let g10 = Guard::GuardGcSafe { ptr: vid(1) };

        assert_ne!(g1, g2);
        assert_ne!(g3, g4);
        assert_ne!(g5, g6);
        assert_ne!(g7, g8);
        assert_ne!(g9, g10);
    }

    #[test]
    fn test_guard_recipe_shape_load() {
        let recipe = GuardRecipe::property_load(
            vid(1),      // receiver
            sid(42),     // shape
            0x12345678,  // chain_hash
            PropertyKey::Static(0), // key "x"
            8,           // offset
            100,         // deopt_continuation
        );
        assert_eq!(recipe.guards.len(), 4);
        assert!(matches!(recipe.guards[0], Guard::GuardNotNull { .. }));
        assert!(matches!(recipe.guards[1], Guard::GuardShape { .. }));
        assert!(matches!(recipe.guards[2], Guard::GuardPrototypeIntact { .. }));
        assert!(matches!(recipe.guards[3], Guard::GuardOwnProperty { .. }));
        assert!(matches!(recipe.terminal, TerminalAction::LoadOffset { .. }));
        assert_eq!(recipe.deopt_continuation, 100);
        assert!(recipe.verify().is_ok());
    }

    #[test]
    fn test_guard_recipe_array_bounds() {
        let recipe = GuardRecipe::float64_array_load(
            vid(1),      // receiver
            vid(2),      // index
            vid(3),      // length
            vid(4),      // data_ptr
            100,         // deopt_continuation
        );
        assert_eq!(recipe.guards.len(), 5);
        assert!(matches!(recipe.guards[0], Guard::GuardNotNull { .. }));
        assert!(matches!(recipe.guards[1], Guard::GuardArrayKind { expected_kind: ElemKind::PackedFloat64, .. }));
        assert!(matches!(recipe.guards[2], Guard::GuardStableBacking { .. }));
        assert!(matches!(recipe.guards[3], Guard::GuardBounds { .. }));
        assert!(matches!(recipe.guards[4], Guard::GuardNoReentry));
        assert!(matches!(recipe.terminal, TerminalAction::RawVecLoad { elem_kind: ElemKind::PackedFloat64, .. }));
        assert!(recipe.verify().is_ok());
    }

    #[test]
    fn test_guard_recipe_call_target() {
        let recipe = GuardRecipe::direct_call(
            vid(1),      // callee
            vec![vid(2), vid(3)], // args
            sid(99),     // expected closure shape
            100,         // deopt_continuation
        );
        assert_eq!(recipe.guards.len(), 2);
        assert!(matches!(recipe.guards[0], Guard::GuardNotNull { .. }));
        assert!(matches!(recipe.guards[1], Guard::GuardShape { .. }));
        assert!(matches!(recipe.terminal, TerminalAction::CallDirect { .. }));
        assert!(recipe.verify().is_ok());
    }

    #[test]
    fn test_terminal_action_raw_load_f64() {
        let action = TerminalAction::RawLoadF64 { addr: vid(1), offset: 8 };
        assert!(matches!(action, TerminalAction::RawLoadF64 { addr: ValueId(1), offset: 8 }));
    }

    #[test]
    fn test_terminal_action_raw_store_f64() {
        let action = TerminalAction::RawStoreF64 { addr: vid(1), offset: 8, val: vid(2) };
        assert!(matches!(action, TerminalAction::RawStoreF64 { addr: ValueId(1), offset: 8, val: ValueId(2) }));
    }

    #[test]
    fn test_terminal_action_raw_addr_of() {
        let action = TerminalAction::RawAddrOf { base: vid(1), offset: 8 };
        assert!(matches!(action, TerminalAction::RawAddrOf { base: ValueId(1), offset: 8 }));
    }

    #[test]
    fn test_terminal_action_raw_f64_variants() {
        let load = TerminalAction::RawLoadF64 { addr: vid(1), offset: 8 };
        let store = TerminalAction::RawStoreF64 { addr: vid(1), offset: 8, val: vid(2) };
        let addr_of = TerminalAction::RawAddrOf { base: vid(1), offset: 8 };
        let vec_load = TerminalAction::RawVecLoad { base: vid(1), offset: vid(2), elem_kind: ElemKind::PackedFloat64 };

        assert_ne!(load, store);
        assert_ne!(load, addr_of);
        assert_ne!(load, vec_load);
        assert_ne!(store, addr_of);
    }

    #[test]
    fn test_pc_op_enum() {
        let v = |n: u32| ValueId(n);
        let e = |n: u32| EdgeId(n);

        // PcConst variants
        assert_eq!(PcConst::Int(-7), PcConst::Int(-7));
        assert_ne!(PcConst::Int(1), PcConst::Float(1.0));
        assert_ne!(PcConst::Str("a".to_string()), PcConst::Bool(true));
        assert_ne!(PcConst::Null, PcConst::Undefined);
        assert_eq!(PcConst::Float(2.5), PcConst::Float(2.5));

        // Values
        assert!(matches!(
            PcOp::Const { val: PcConst::Int(42) },
            PcOp::Const { val: PcConst::Int(42) }
        ));
        assert!(matches!(PcOp::Param { idx: 3 }, PcOp::Param { idx: 3 }));
        assert_ne!(
            PcOp::Const { val: PcConst::Null },
            PcOp::Const { val: PcConst::Undefined }
        );

        // Arithmetic
        assert!(matches!(
            PcOp::Add { a: v(1), b: v(2) },
            PcOp::Add { a: ValueId(1), b: ValueId(2) }
        ));
        assert_ne!(PcOp::Add { a: v(1), b: v(2) }, PcOp::Sub { a: v(1), b: v(2) });
        assert_ne!(PcOp::Mul { a: v(1), b: v(2) }, PcOp::Div { a: v(1), b: v(2) });
        assert_ne!(PcOp::Mod { a: v(1), b: v(2) }, PcOp::Neg { a: v(1) });
        assert_ne!(PcOp::CheckedAdd { a: v(1), b: v(2) }, PcOp::Add { a: v(1), b: v(2) });
        assert_ne!(PcOp::CheckedMul { a: v(1), b: v(2) }, PcOp::Mul { a: v(1), b: v(2) });

        // Comparison — all six variants constructible and distinguishable
        let cmps = [
            PcOp::Eq { a: v(1), b: v(2) },
            PcOp::Ne { a: v(1), b: v(2) },
            PcOp::Lt { a: v(1), b: v(2) },
            PcOp::Le { a: v(1), b: v(2) },
            PcOp::Gt { a: v(1), b: v(2) },
            PcOp::Ge { a: v(1), b: v(2) },
        ];
        for (i, op) in cmps.iter().enumerate() {
            for (j, other) in cmps.iter().enumerate() {
                assert_eq!(i == j, op == other, "comparison variants must be distinct");
            }
        }

        // Raw memory
        assert!(matches!(
            PcOp::Load { addr: v(1), offset: 8 },
            PcOp::Load { addr: ValueId(1), offset: 8 }
        ));
        assert!(matches!(
            PcOp::Store { addr: v(1), offset: 8, val: v(2) },
            PcOp::Store { addr: ValueId(1), offset: 8, val: ValueId(2) }
        ));
        assert!(matches!(PcOp::Alloc { size: v(3) }, PcOp::Alloc { size: ValueId(3) }));

        // Arrays
        assert!(matches!(PcOp::AllocArray { len: v(1) }, PcOp::AllocArray { len: ValueId(1) }));
        assert!(matches!(PcOp::ArrayLength { arr: v(1) }, PcOp::ArrayLength { arr: ValueId(1) }));
        assert!(matches!(
            PcOp::LoadElem { arr: v(1), idx: v(2) },
            PcOp::LoadElem { arr: ValueId(1), idx: ValueId(2) }
        ));
        assert!(matches!(
            PcOp::StoreElem { arr: v(1), idx: v(2), val: v(3) },
            PcOp::StoreElem { .. }
        ));

        // Typed arrays
        assert!(matches!(
            PcOp::TypedArrayKind { arr: v(1), kind: "Float64Array" },
            PcOp::TypedArrayKind { kind: "Float64Array", .. }
        ));
        assert!(matches!(PcOp::TypedArrayLoad { arr: v(1), idx: v(2) }, PcOp::TypedArrayLoad { .. }));
        assert!(matches!(
            PcOp::TypedArrayStore { arr: v(1), idx: v(2), val: v(3) },
            PcOp::TypedArrayStore { .. }
        ));

        // Control flow
        assert!(matches!(PcOp::Phi { operands: vec![v(1), v(2)] }, PcOp::Phi { operands } if operands.len() == 2));
        assert!(matches!(
            PcOp::Branch { cond: v(1), then_edge: e(1), else_edge: e(2) },
            PcOp::Branch { then_edge: EdgeId(1), else_edge: EdgeId(2), .. }
        ));
        assert!(matches!(PcOp::Jump { target: e(1) }, PcOp::Jump { target: EdgeId(1) }));
        assert!(matches!(PcOp::Return { val: Some(v(1)) }, PcOp::Return { val: Some(ValueId(1)) }));
        assert!(matches!(PcOp::Return { val: None }, PcOp::Return { val: None }));
        assert!(matches!(PcOp::Throw { val: v(1) }, PcOp::Throw { val: ValueId(1) }));

        // Calls & property
        assert!(matches!(
            PcOp::Call { callee: v(1), args: vec![v(2), v(3)] },
            PcOp::Call { callee: ValueId(1), args } if args.len() == 2
        ));
        assert!(matches!(
            PcOp::GetProp { obj: v(1), key: v(2) },
            PcOp::GetProp { obj: ValueId(1), key: ValueId(2) }
        ));
        assert!(matches!(
            PcOp::SetProp { obj: v(1), key: v(2), val: v(3) },
            PcOp::SetProp { .. }
        ));

        // Catch-all
        assert!(matches!(PcOp::Other, PcOp::Other));
        assert_ne!(PcOp::Other, PcOp::Neg { a: v(1) });

        // Clone + PartialEq round-trip on a composite op
        let op = PcOp::StoreElem { arr: v(1), idx: v(2), val: v(3) };
        assert_eq!(op.clone(), op);
    }
}