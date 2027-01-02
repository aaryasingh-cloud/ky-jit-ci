// JX-IR Effect Analysis
use crate::ssa::braun::{Op, FunctionEffects, Effect, Block, BId, VReg, TrapId};

/// A set of memory locations (base + offset) accessed during analysis.
/// Used for Memory SSA construction and alias analysis.
#[derive(Debug, Clone, Default)]
pub struct LocationSet {
    locations: Vec<(VReg, u32)>,
}

impl LocationSet {
    pub fn new() -> Self {
        Self { locations: Vec::new() }
    }

    /// Insert a location (base, offset) into the set. No duplicates.
    pub fn insert(&mut self, base: VReg, offset: u32) {
        if !self.locations.contains(&(base, offset)) {
            self.locations.push((base, offset));
        }
    }

    /// Returns true if the location is in the set.
    pub fn contains(&self, base: VReg, offset: u32) -> bool {
        self.locations.contains(&(base, offset))
    }

    pub fn is_empty(&self) -> bool {
        self.locations.is_empty()
    }

    pub fn len(&self) -> usize {
        self.locations.len()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, (VReg, u32)> {
        self.locations.iter()
    }

    pub fn clear(&mut self) {
        self.locations.clear();
    }
}

pub struct EffectAnalyzer;

impl EffectAnalyzer {
    pub fn analyze(func: &crate::ssa::braun::Function) -> FunctionEffects {
        let mut effects = FunctionEffects::default();

        for block in func.blocks.as_slice() {
            for op in block.ops.as_slice() {
                Self::analyze_op(op, &mut effects);
            }
        }

        effects
    }

    fn analyze_op(op: &Op, effects: &mut FunctionEffects) {
        use Op::*;

        match op {
            // ---- Indexed element access ----
            LoadElem { object, index, offset, .. } => {
                effects.reads.push(Effect::Read { base: *object, offset: *offset });
                effects.reads.push(Effect::Read { base: *index, offset: 0 });
            }
            StoreElem { object, index, offset, .. } => {
                effects.writes.push(Effect::Write { base: *object, offset: *offset });
                effects.reads.push(Effect::Read { base: *index, offset: 0 });
            }
            Print { value } | PrintF64 { value } | PrintStr { value } => {
                effects.reads.push(Effect::Read { base: *value, offset: 0 });
            }
            FuncAddr { .. } | GlobalBase => {}
            // ---- Constants: pure, no effects ----
            ConstInt { .. } | ConstFloat { .. } | ConstBool { .. }
            | ConstNull | ConstUndefined | ConstString { .. } => {}

            // ---- Arithmetic: pure, no memory effects ----
            I32Add { .. } | I32Sub { .. } | I32Mul { .. }
            | I32And { .. } | I32Or { .. } | I32Xor { .. } | I32Div { .. } | I32Mod { .. }
            | CheckedI32Add { .. } | CheckedI32Sub { .. } | CheckedI32Mul { .. }
            | F64Add { .. } | F64Sub { .. } | F64Mul { .. } | F64Div { .. } | F64Mod { .. }
            | I32ToF64 { .. } | F64ToI32 { .. } | I32Wrap { .. }
            | I32ShlImm { .. } | I32SarImm { .. } | I32ShrUImm { .. } => {}

            // ---- Comparisons: pure ----
            I32Eq { .. } | I32Ne { .. } | I32Lt { .. } | I32Le { .. }
            | I32Gt { .. } | I32Ge { .. }
            | F64Eq { .. } | F64Lt { .. } | F64Le { .. } => {}

            // ---- Memory: Load ----
            Load { object, offset, .. } => {
                effects.reads.push(Effect::Read { base: *object, offset: *offset });
                effects.read_locations.insert(*object, *offset);
            }

            // ---- Memory: Store ----
            Store { object, offset, value: _, .. } => {
                effects.writes.push(Effect::Write { base: *object, offset: *offset });
                effects.write_locations.insert(*object, *offset);
            }

            // ---- Memory: Allocation ----
            AllocObject { shape: _, field_count } => {
                effects.allocates = true;
                effects.total_alloc_size += *field_count;
            }
            AllocArray { elem_kind: _, length: _ } => {
                effects.allocates = true;
            }

            // ---- Memory: ArrayLength ----
            ArrayLength { array } => {
                effects.reads.push(Effect::Read { base: *array, offset: 0 });
                effects.read_locations.insert(*array, 0);
            }

            // ---- Control flow: no memory effects ----
            Branch { .. } | Jump { .. } | Return { .. } => {}

            // ---- Calls ----
            Call { callee, args: _ } | TailCall { callee, args: _ } => {
                effects.calls = true;
                effects.reads.push(Effect::Call { target: *callee });
                effects.read_locations.insert(*callee, 0);
            }

            // ---- Guards: may deopt ----
            GuardType { .. } | GuardShape { .. } | GuardElemKind { .. }
            | GuardBounds { .. } | GuardNotNull { .. } | GuardNotUndefined { .. } => {
                effects.may_deopt = true;
            }

            // ---- Deoptimization / Trap ----
            Deopt { .. } | Trap { .. } => {
                effects.may_deopt = true;
            }

            // ---- OSR ----
            OsrEntry { .. } | OsrExit { .. } => {
                effects.may_osr = true;
            }

            // ---- Dynamic: Proxy operations ----
            // ProxyCreate allocates a new proxy object and may trap
            ProxyCreate { .. } => {
                effects.allocates = true;
                effects.calls = true;
                effects.may_deopt = true;
            }
            // ProxyGet reads a property through a proxy (arbitrary read)
            ProxyGet { proxy, key: _, receiver: _ } => {
                effects.reads.push(Effect::Read { base: *proxy, offset: 0 });
                effects.read_locations.insert(*proxy, 0);
                effects.calls = true;
                effects.may_deopt = true;
            }
            // ProxySet writes a property through a proxy (arbitrary write)
            ProxySet { proxy, key: _, value: _, receiver: _ } => {
                effects.writes.push(Effect::Write { base: *proxy, offset: 0 });
                effects.write_locations.insert(*proxy, 0);
                effects.calls = true;
                effects.may_deopt = true;
            }
            // ProxyHas reads a property through a proxy
            ProxyHas { proxy, key: _ } => {
                effects.reads.push(Effect::Read { base: *proxy, offset: 0 });
                effects.read_locations.insert(*proxy, 0);
                effects.calls = true;
                effects.may_deopt = true;
            }
            // ProxyDelete writes (removes) a property through a proxy
            ProxyDelete { proxy, key: _ } => {
                effects.writes.push(Effect::Write { base: *proxy, offset: 0 });
                effects.write_locations.insert(*proxy, 0);
                effects.calls = true;
                effects.may_deopt = true;
            }
            // ProxyOwnKeys reads all keys
            ProxyOwnKeys { proxy } => {
                effects.reads.push(Effect::Read { base: *proxy, offset: 0 });
                effects.read_locations.insert(*proxy, 0);
                effects.calls = true;
                effects.may_deopt = true;
            }
            // ProxyGetPrototypeOf reads the prototype
            ProxyGetPrototypeOf { proxy } => {
                effects.reads.push(Effect::Read { base: *proxy, offset: 0 });
                effects.read_locations.insert(*proxy, 0);
                effects.calls = true;
                effects.may_deopt = true;
            }
            // ProxySetPrototypeOf writes the prototype
            ProxySetPrototypeOf { proxy, proto: _ } => {
                effects.writes.push(Effect::Write { base: *proxy, offset: 0 });
                effects.write_locations.insert(*proxy, 0);
                effects.calls = true;
                effects.may_deopt = true;
            }
            // ProxyIsExtensible reads extensibility
            ProxyIsExtensible { proxy } => {
                effects.reads.push(Effect::Read { base: *proxy, offset: 0 });
                effects.read_locations.insert(*proxy, 0);
                effects.calls = true;
                effects.may_deopt = true;
            }
            // ProxyPreventExtensions writes extensibility
            ProxyPreventExtensions { proxy } => {
                effects.writes.push(Effect::Write { base: *proxy, offset: 0 });
                effects.write_locations.insert(*proxy, 0);
                effects.calls = true;
                effects.may_deopt = true;
            }
            // ProxyApply calls through a proxy
            ProxyApply { proxy, this_arg: _, args: _ } => {
                effects.calls = true;
                effects.reads.push(Effect::Read { base: *proxy, offset: 0 });
                effects.read_locations.insert(*proxy, 0);
                effects.may_deopt = true;
            }
            // ProxyConstruct constructs through a proxy
            ProxyConstruct { proxy, args: _, new_target: _ } => {
                effects.calls = true;
                effects.allocates = true;
                effects.reads.push(Effect::Read { base: *proxy, offset: 0 });
                effects.read_locations.insert(*proxy, 0);
                effects.may_deopt = true;
            }

            // ---- Dynamic: With scope operations ----
            WithScopeEnter { object } => {
                effects.reads.push(Effect::Read { base: *object, offset: 0 });
                effects.read_locations.insert(*object, 0);
                effects.may_deopt = true;
            }
            WithScopeExit => {}
            WithScopeGet { name: _ } => {
                effects.reads.push(Effect::Read { base: VReg(0), offset: 0 });
                effects.read_locations.insert(VReg(0), 0);
                effects.may_deopt = true;
            }
            WithScopeSet { name: _, value: _ } => {
                effects.writes.push(Effect::Write { base: VReg(0), offset: 0 });
                effects.write_locations.insert(VReg(0), 0);
                effects.may_deopt = true;
            }

            // ---- Dynamic: Prototype mutation ----
            // ProtoMutate invalidates all ICs/guards that depend on the prototype chain
            ProtoMutate { object } => {
                effects.writes.push(Effect::Write { base: *object, offset: 0 });
                effects.write_locations.insert(*object, 0);
                effects.may_deopt = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::braun::*;
    use crate::ir::types::Type;
    use crate::region::Region;

    fn make_func() -> Function {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);
        builder.return_(VReg(0));
        builder.finish_function()
    }

    #[test]
    fn test_effects_load_store() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);

        let obj = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});
        let _loaded = builder.emit(Op::Load { object: obj, offset: 8, ty: Type::I32 { range: None }});
        builder.emit(Op::Store { object: obj, offset: 16, value: obj, ty: Type::I32 { range: None }});
        builder.return_(obj);
        let func = builder.finish_function();

        let effects = EffectAnalyzer::analyze(&func);
        assert!(effects.reads.iter().any(|e| matches!(e, Effect::Read { base, offset: 8 } if *base == obj)));
        assert!(effects.writes.iter().any(|e| matches!(e, Effect::Write { base, offset: 16 } if *base == obj)));
        assert!(effects.read_locations.contains(obj, 8));
        assert!(effects.write_locations.contains(obj, 16));
    }

    #[test]
    fn test_effects_call() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);

        let callee = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});
        builder.emit(Op::Call { callee, args: vec![] });
        builder.return_(callee);
        let func = builder.finish_function();

        let effects = EffectAnalyzer::analyze(&func);
        assert!(effects.calls);
        assert!(effects.reads.iter().any(|e| matches!(e, Effect::Call { target } if *target == callee)));
    }

    #[test]
    fn test_effects_alloc() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);

        builder.emit(Op::AllocObject { shape: ShapeId(1), field_count: 4 });
        builder.return_(VReg(0));
        let func = builder.finish_function();

        let effects = EffectAnalyzer::analyze(&func);
        assert!(effects.allocates);
    }

    #[test]
    fn test_effects_guard_deopt() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);

        let v = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});
        builder.emit(Op::GuardType { value: v, expected: Type::I32 { range: None }, trap: TrapId(1) });
        builder.emit(Op::Trap { trap_id: TrapId(2) });
        builder.return_(v);
        let func = builder.finish_function();

        let effects = EffectAnalyzer::analyze(&func);
        assert!(effects.may_deopt);
    }

    #[test]
    fn test_effects_osr() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);

        let frame = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});
        builder.emit(Op::OsrEntry { frame });
        builder.emit(Op::OsrExit { frame });
        builder.return_(frame);
        let func = builder.finish_function();

        let effects = EffectAnalyzer::analyze(&func);
        assert!(effects.may_osr);
    }

    #[test]
    fn test_effects_proxy() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);

        let proxy = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});
        let key = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});
        let receiver = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});
        let value = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});

        builder.emit(Op::ProxyGet { proxy, key, receiver });
        builder.emit(Op::ProxySet { proxy, key, value, receiver });
        builder.emit(Op::ProxyCreate { target: proxy, handler: proxy });
        builder.emit(Op::ProtoMutate { object: proxy });
        builder.return_(proxy);
        let func = builder.finish_function();

        let effects = EffectAnalyzer::analyze(&func);
        assert!(effects.calls);
        assert!(effects.may_deopt);
        assert!(effects.allocates);
        assert!(effects.read_locations.contains(proxy, 0));
        assert!(effects.write_locations.contains(proxy, 0));
    }

    #[test]
    fn test_effects_with_scope() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);

        let obj = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});
        let name = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});
        let val = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: None }});

        builder.emit(Op::WithScopeEnter { object: obj });
        builder.emit(Op::WithScopeGet { name });
        builder.emit(Op::WithScopeSet { name, value: val });
        builder.emit(Op::WithScopeExit);
        builder.return_(obj);
        let func = builder.finish_function();

        let effects = EffectAnalyzer::analyze(&func);
        assert!(effects.may_deopt);
    }

    #[test]
    fn test_effects_pure_ops_no_effects() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);

        let a = builder.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: None }});
        let b = builder.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: None }});
        let sum = builder.emit(Op::I32Add { left: a, right: b, ty: Type::I32 { range: None }});
        let cmp = builder.emit(Op::I32Gt { left: sum, right: b });
        builder.emit(Op::Branch {
                cond: cmp,
                then: BId(1),
                then_args: Vec::new(),
                else_: BId(2),
                else_args: Vec::new(),
            });
        builder.emit(Op::Jump { target: BId(1), args: Vec::new() });
        builder.return_(sum);
        let func = builder.finish_function();

        let effects = EffectAnalyzer::analyze(&func);
        assert!(!effects.calls);
        assert!(!effects.allocates);
        assert!(!effects.may_deopt);
        assert!(!effects.may_osr);
        assert!(effects.reads.is_empty());
        assert!(effects.writes.is_empty());
    }

    #[test]
    fn test_location_set_dedup() {
        let mut set = LocationSet::new();
        set.insert(VReg(1), 0);
        set.insert(VReg(1), 0); // duplicate
        set.insert(VReg(1), 8);
        assert_eq!(set.len(), 2);
        assert!(set.contains(VReg(1), 0));
        assert!(set.contains(VReg(1), 8));
        assert!(!set.contains(VReg(2), 0));
    }
}
