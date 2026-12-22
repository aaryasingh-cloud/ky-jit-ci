// JX-IR Dynamic Feature Lowering: With Scope — Phase 9 (Dynamic Extension)
// First-class IR ops for `with` statement scope chain manipulation

use crate::ir::{Module, Function, Block, Op, VReg, BId, FId, ShapeId, Type};
use crate::region::{Region, ArenaVec};

/// With Scope Operations
/// 
/// `with (obj) { ... }` pushes an object onto the scope chain.
/// All identifier lookups inside walk the scope chain dynamically.
/// No static resolution possible - requires runtime scope walk.

#[derive(Debug, Clone)]
pub enum WithScopeOp {
    /// WithScopeEnter(obj) → pushes scope frame
    Enter { object: VReg },
    /// WithScopeExit() → pops scope frame
    Exit,
    /// WithScopeGet(name) → value (walks scope chain)
    Get { name: VReg },
    /// WithScopeSet(name, value) → value (walks scope chain)
    Set { name: VReg, value: VReg },
    /// WithScopeHas(name) → bool
    Has { name: VReg },
    /// WithScopeDelete(name) → bool
    Delete { name: VReg },
}

/// With Scope Frame (runtime representation)
#[derive(Debug, Clone)]
pub struct WithFrame {
    pub object: VReg,           // The `with` object
    pub parent: Option<*mut WithFrame>, // Previous frame in chain
    pub depth: u32,             // Nesting depth
}

/// With Scope Type in lattice
#[derive(Debug, Clone)]
pub struct WithScopeType {
    pub object_type: Type,
    pub nesting_depth: u32,
}

impl WithScopeType {
    pub fn new(object_type: Type, depth: u32) -> Self {
        Self { object_type, nesting_depth: depth }
    }
}

/// Scope Chain for identifier resolution
#[derive(Debug, Clone)]
pub struct ScopeChain {
    pub frames: Vec<ScopeFrame>,
}

#[derive(Debug, Clone)]
pub enum ScopeFrame {
    /// Normal lexical scope (let/const/var)
    Lexical { bindings: Vec<(String, VReg)> },
    /// With scope frame
    With { object: VReg },
    /// Global scope
    Global { bindings: Vec<(String, VReg)> },
    /// Function scope (for eval)
    Function { bindings: Vec<(String, VReg)> },
}

impl ScopeChain {
    pub fn new() -> Self {
        Self { frames: Vec::new() }
    }

    pub fn push_with(&mut self, object: VReg) {
        self.frames.push(ScopeFrame::With { object });
    }

    pub fn pop_with(&mut self) -> Option<VReg> {
        if let Some(ScopeFrame::With { object }) = self.frames.pop() {
            Some(object)
        } else {
            None
        }
    }

    /// Resolve identifier by walking scope chain (dynamic)
    pub fn resolve(&self, name: &str) -> Option<VReg> {
        // First check lexical/global/function frames
        for frame in self.frames.iter().rev() {
            match frame {
                ScopeFrame::Lexical { bindings } | ScopeFrame::Global { bindings } | ScopeFrame::Function { bindings } => {
                    for (n, v) in bindings {
                        if n == name { return Some(*v); }
                    }
                }
                _ => {}
            }
        }
        // Then check with frames
        for frame in self.frames.iter().rev() {
            if let ScopeFrame::With { object } = frame {
                return Some(*object);
            }
        }
        None
    }
}

/// Lowering for With Scope ops
pub struct WithScopeLowering<'a> {
    region: &'a mut Region,
    module: &'a mut Module,
}

impl<'a> WithScopeLowering<'a> {
    pub fn new(region: &'a mut Region, module: &'a mut Module) -> Self {
        Self { region, module }
    }

    pub fn lower(&mut self, func: &mut Function, op: WithScopeOp) -> VReg {
        match op {
            WithScopeOp::Enter { object } => self.emit_enter(func, object),
            WithScopeOp::Exit => self.emit_exit(func),
            WithScopeOp::Get { name } => self.emit_get(func, name),
            WithScopeOp::Set { name, value } => self.emit_set(func, name, value),
            WithScopeOp::Has { name } => self.emit_has(func, name),
            WithScopeOp::Delete { name } => self.emit_delete(func, name),
        }
    }

    fn emit_enter(&mut self, func: &mut Function, object: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::WithScopeEnter { object })
    }

    fn emit_exit(&mut self, func: &mut Function) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::WithScopeExit)
    }

    fn emit_get(&mut self, func: &mut Function, name: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::WithScopeGet { name })
    }

    fn emit_set(&mut self, func: &mut Function, name: VReg, value: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::WithScopeSet { name, value })
    }

    fn emit_has(&mut self, func: &mut Function, name: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        // Would add Op::WithScopeHas
        block.add_op(Op::WithScopeGet { name }) // Placeholder
    }

    fn emit_delete(&mut self, func: &mut Function, name: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        // Would add Op::WithScopeDelete
        block.add_op(Op::WithScopeGet { name }) // Placeholder
    }
}

/// With Scope Guard Speculation
/// 
/// If the `with` object has a known shape, we can speculate
/// and inline property access with guards.
pub struct WithScopeSpeculator;

impl WithScopeSpeculator {
    /// Try to speculatively resolve a `with` scope access
    pub fn try_speculate(func: &Function, with_object: VReg, name: &str) -> Option<SpeculatedWithAccess> {
        // Would check type of with_object
        // If ShapeObject with known field:
        // - GuardShape(with_object, shape)
        // - Direct Load with offset
        // - Fallback to runtime scope walk
        None
    }
}

#[derive(Debug)]
pub struct SpeculatedWithAccess {
    pub guards: Vec<Op>,
    pub load: Op,          // Direct load from known offset
    pub fallback: BId,     // Runtime scope walk on guard failure
}

/// With Scope Effect Analysis
/// 
/// `with` scope accesses have unknown effects - could read/write any property.
/// Must be conservative in effect analysis.
pub mod effects {
    use super::*;
    use crate::ir::EffectAnalyzer; use crate::ssa::braun::Effect;

    pub struct WithScopeEffectAnalyzer;

    impl WithScopeEffectAnalyzer {
        /// Analyze effects of with scope operations
        pub fn analyze_op(op: &Op) -> Vec<Effect> {
            match op {
                Op::WithScopeEnter { object } => {
                    vec![Effect::Read { base: *object, offset: 0 }]
                }
                Op::WithScopeGet { name } | Op::WithScopeSet { name, .. } => {
                    // Conservative: may read/write any property of any object in scope chain
                    vec![Effect::Read { base: VReg(0), offset: 0 }, Effect::Write { base: VReg(0), offset: 0 }]
                }
                Op::WithScopeExit => vec![],
                _ => vec![],
            }
        }
    }
}

/// Runtime support for with scope
pub mod runtime {
    use super::*;
    use crate::dynamic::t0_runtime::Value;

    /// Runtime scope chain (thread-local)
    pub struct RuntimeScopeChain {
        pub frames: Vec<RuntimeScopeFrame>,
    }

    #[derive(Debug, Clone)]
    pub struct RuntimeScopeFrame {
        pub kind: FrameKind,
        pub bindings: std::collections::HashMap<String, Value>,
        pub with_object: Option<Value>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum FrameKind {
        Lexical,
        With,
        Global,
        Function,
    }

    impl RuntimeScopeChain {
        pub fn new() -> Self {
            Self { frames: Vec::new() }
        }

        pub fn enter_with(&mut self, obj: Value) {
            self.frames.push(RuntimeScopeFrame {
                kind: FrameKind::With,
                bindings: std::collections::HashMap::new(),
                with_object: Some(obj),
            });
        }

        pub fn exit_with(&mut self) -> Option<Value> {
            if let Some(frame) = self.frames.pop() {
                if frame.kind == FrameKind::With {
                    return frame.with_object;
                }
            }
            None
        }

        pub fn get(&self, name: &str) -> Option<Value> {
            for frame in self.frames.iter().rev() {
                match frame.kind {
                    FrameKind::Lexical | FrameKind::Global | FrameKind::Function => {
                        if let Some(v) = frame.bindings.get(name) {
                            return Some(v.clone());
                        }
                    }
                    FrameKind::With => {
                        if let Some(obj) = &frame.with_object {
                            if let Some(v) = Self::get_property(obj, name) {
                                return Some(v);
                            }
                        }
                    }
                }
            }
            None
        }

        pub fn set(&mut self, name: &str, value: Value) -> bool {
            for frame in self.frames.iter_mut().rev() {
                match frame.kind {
                    FrameKind::Lexical | FrameKind::Global | FrameKind::Function => {
                        if frame.bindings.contains_key(name) {
                            frame.bindings.insert(name.to_string(), value);
                            return true;
                        }
                    }
                    FrameKind::With => {
                        if let Some(obj) = &frame.with_object {
                            // Dynamic property set
                            return Self::set_property(obj, name, value);
                        }
                    }
                }
            }
            false
        }

        fn get_property(obj: &Value, name: &str) -> Option<Value> {
            // Would do actual property lookup
            None
        }

        fn set_property(obj: &Value, name: &str, value: Value) -> bool {
            // Would do actual property set
            false
        }
    }
}

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::dynamic::t0_runtime::Value;

    #[test]
    fn test_scope_chain() {
        let mut chain = ScopeChain::new();
        chain.frames.push(ScopeFrame::Lexical { bindings: vec![("x".into(), VReg(1))] });
        chain.push_with(VReg(2));
        
        assert_eq!(chain.resolve("x"), Some(VReg(1)));
        // With object would be returned for unknown names
        assert_eq!(chain.resolve("y"), Some(VReg(2)));
    }

    #[test]
    fn test_runtime_scope_chain() {
        let mut chain = runtime::RuntimeScopeChain::new();
        chain.frames.push(runtime::RuntimeScopeFrame {
            kind: runtime::FrameKind::Lexical,
            bindings: [("x".into(), Value::Int(1))].into_iter().collect(),
            with_object: None,
        });
        
        chain.enter_with(Value::Int(0));
        
        assert_eq!(chain.get("x"), Some(Value::Int(1)));
    }
}
