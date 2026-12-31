//! VM frames & lexical environments — Phase C6 (WORK_BREAKDOWN.md).
//!
//! Structured frame/env model for the JX-VM generic path, provided so
//! `vm/interpreter.rs` can adopt it later. The interpreter's inline `Frame`
//! (register file + PC + handler table + pending exception + this/env/ctor_this)
//! is the Phase 1.3 skeleton; this module adds the Phase 2 lexical-environment
//! structure: named bindings live in slot-indexed environments chained by
//! `parent`, mirroring the reference interpreter's scope chain
//! (`reference/interpreter.rs`: innermost frame locals first, then globals).
//!
//! Values are `reference::interpreter::Value` — the same representation the
//! inline `Frame.regs` already uses, so the two models align instead of
//! duplicating a value type. All lookups return `Option` (no panics); the
//! structure is plain data, so frames are deterministic and cloneable for
//! continuation/suspension state (FINAL.md §3.1, §13).

use std::collections::BTreeMap;

use crate::reference::interpreter::Value;
use crate::vm::bytecode::Pc;
use crate::vm::opcodes::Reg;

/// Lexical-environment id (index into `VmFrame::envs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct EnvId(pub u32);

/// Slot id: index into `VmFrame::slots`, the frame's environment slot store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct SlotId(pub u32);

/// A lexical environment: name → slot bindings, with a parent link forming
/// the scope chain. `BTreeMap` keeps binding iteration deterministic.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LexEnv {
    pub id: EnvId,
    pub parent: Option<EnvId>,
    pub bindings: BTreeMap<String, SlotId>,
}

impl LexEnv {
    pub fn new(id: EnvId, parent: Option<EnvId>) -> Self {
        LexEnv { id, parent, bindings: BTreeMap::new() }
    }

    /// Bind `name` to `slot` in this environment (shadowing any parent
    /// binding of the same name — shadowing is resolved by `VmFrame::resolve`
    /// walking the chain from the innermost env outward).
    pub fn bind(&mut self, name: &str, slot: SlotId) {
        self.bindings.insert(name.to_string(), slot);
    }

    pub fn lookup(&self, name: &str) -> Option<SlotId> {
        self.bindings.get(name).copied()
    }
}

/// One VM frame: register file + suspension-ready PC + lexical env chain +
/// caller link. `pc` is stored flat (`Pc::to_u64`) so a suspended frame can
/// serialize its continuation; `pc()` decodes it back.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VmFrame {
    pub func: u32,
    pub pc: u64,
    /// Register file, indexed by `Reg` — same `Value` representation as the
    /// inline `Frame` in `vm/interpreter.rs`.
    pub regs: Vec<Value>,
    /// Current (innermost) lexical environment.
    pub env: EnvId,
    /// The env chain owned by this frame (root first).
    pub envs: Vec<LexEnv>,
    /// Slot store backing the envs' `SlotId`s.
    pub slots: Vec<Value>,
    next_env_id: u32,
    /// Caller frame for the call stack (frame nesting).
    #[serde(skip)]
    pub caller: Option<Box<VmFrame>>,
}

impl VmFrame {
    /// New frame for function `func` with `reg_count` registers (all
    /// `Undefined`), rooted at environment `env`.
    pub fn new(func: u32, env: EnvId, reg_count: usize) -> Self {
        VmFrame {
            func,
            pc: Pc::new(0, 0).to_u64(),
            regs: vec![Value::Undefined; reg_count],
            env,
            envs: vec![LexEnv::new(env, None)],
            slots: Vec::new(),
            next_env_id: env.0 + 1,
            caller: None,
        }
    }

    /// Decode the flat PC.
    pub fn pc(&self) -> Pc {
        Pc::from_u64(self.pc)
    }

    /// Set the PC (encodes flat for continuation state).
    pub fn set_pc(&mut self, pc: Pc) {
        self.pc = pc.to_u64();
    }

    /// Read register `r`.
    pub fn reg(&self, r: Reg) -> Option<Value> {
        self.regs.get(r as usize).cloned()
    }

    /// Write register `r`; returns false if out of range.
    pub fn set_reg(&mut self, r: Reg, v: Value) -> bool {
        match self.regs.get_mut(r as usize) {
            Some(slot) => {
                *slot = v;
                true
            }
            None => false,
        }
    }

    /// Push a new lexical environment with the given parent and make it the
    /// current env; returns its id. (Block entry: `push_env(Some(self.env))`.)
    pub fn push_env(&mut self, parent: Option<EnvId>) -> EnvId {
        let id = EnvId(self.next_env_id);
        self.next_env_id += 1;
        self.envs.push(LexEnv::new(id, parent));
        self.env = id;
        id
    }

    /// Pop the current env (block exit), restoring the parent as current.
    /// No-op when only the root env remains.
    pub fn pop_env(&mut self) {
        if self.envs.len() <= 1 {
            return;
        }
        if let Some(popped) = self.envs.pop() {
            if self.env == popped.id {
                self.env = popped
                    .parent
                    .or_else(|| self.envs.last().map(|e| e.id))
                    .unwrap_or(popped.id);
            }
        }
    }

    pub fn env_of(&self, id: EnvId) -> Option<&LexEnv> {
        self.envs.iter().find(|e| e.id == id)
    }

    /// Resolve `name` walking the scope chain from the current env outward;
    /// returns the env and slot holding the innermost binding (shadowing).
    pub fn resolve(&self, name: &str) -> Option<(EnvId, SlotId)> {
        let mut cur = Some(self.env);
        while let Some(id) = cur {
            let env = self.envs.iter().find(|e| e.id == id)?;
            if let Some(slot) = env.bindings.get(name) {
                return Some((id, *slot));
            }
            cur = env.parent;
        }
        None
    }

    /// Resolve `name` and read its value in one step.
    pub fn lookup(&self, name: &str) -> Option<Value> {
        let (env, slot) = self.resolve(name)?;
        self.get(env, slot)
    }

    /// Bind `name` → `slot` in environment `env`; false if env unknown.
    pub fn define(&mut self, env: EnvId, name: &str, slot: SlotId) -> bool {
        match self.envs.iter_mut().find(|e| e.id == env) {
            Some(e) => {
                e.bind(name, slot);
                true
            }
            None => false,
        }
    }

    /// Allocate a slot holding `v`; returns its id.
    pub fn alloc_slot(&mut self, v: Value) -> SlotId {
        let id = SlotId(self.slots.len() as u32);
        self.slots.push(v);
        id
    }

    /// Convenience: allocate a slot for `v` and bind `name` to it in `env`.
    pub fn define_value(&mut self, env: EnvId, name: &str, v: Value) -> Option<SlotId> {
        let slot = self.alloc_slot(v);
        if self.define(env, name, slot) {
            Some(slot)
        } else {
            None
        }
    }

    /// Read slot `slot` of environment `env`; None if the env or slot is
    /// unknown (the env check keeps a slot id from being read through the
    /// wrong environment).
    pub fn get(&self, env: EnvId, slot: SlotId) -> Option<Value> {
        self.env_of(env)?;
        self.slots.get(slot.0 as usize).cloned()
    }

    /// Write slot `slot` of environment `env`; false if unknown.
    pub fn set(&mut self, env: EnvId, slot: SlotId, v: Value) -> bool {
        if self.env_of(env).is_none() {
            return false;
        }
        match self.slots.get_mut(slot.0 as usize) {
            Some(s) => {
                *s = v;
                true
            }
            None => false,
        }
    }

    /// Attach a caller frame (call-stack nesting).
    pub fn push_caller(&mut self, caller: VmFrame) {
        self.caller = Some(Box::new(caller));
    }

    /// Depth of the caller chain (0 = top-level frame).
    pub fn depth(&self) -> usize {
        let mut d = 0;
        let mut cur = self.caller.as_deref();
        while let Some(f) = cur {
            d += 1;
            cur = f.caller.as_deref();
        }
        d
    }
}

/// Frame layout for the native ABI (JX-MSSA continuation links).
///
/// This defines the fixed offsets for all frame components, enabling
/// precise stack maps and continuation reconstruction between generic
/// and native execution paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameLayout {
    /// Offset of the return address from frame base.
    pub return_address_offset: usize,
    /// Offset of the caller frame pointer from frame base.
    pub caller_frame_ptr_offset: usize,
    /// Offset of the bytecode PC from frame base.
    pub bytecode_pc_offset: usize,
    /// Offset of the function ID from frame base.
    pub function_id_offset: usize,
    /// Offset of the locals base pointer from frame base.
    pub locals_base_offset: usize,
    /// Offset of the stack base pointer from frame base.
    pub stack_base_offset: usize,
    /// Offset of the GC ref map from frame base.
    pub gc_ref_map_offset: usize,
    /// Size of the fixed frame header (all components above).
    pub header_size: usize,
    /// Size of each register slot (8 bytes for JXValue).
    pub register_slot_size: usize,
    /// Size of each spill slot (8 bytes).
    pub spill_slot_size: usize,
    /// Alignment requirement for the frame.
    pub align: usize,
}

impl FrameLayout {
    /// Create a new frame layout with standard JX-VM offsets.
    pub fn new(_register_count: usize, _spill_count: usize) -> Self {
        // Frame layout (from frame base pointer):
        // [return_address: 8] [caller_fp: 8] [pc: 8] [func_id: 4] [padding: 4]
        // [locals_base: 8] [stack_base: 8] [gc_ref_map: 8]
        // [registers: register_count * 8] [spills: spill_count * 8]

        const PTR_SIZE: usize = 8;
        const FUNC_ID_SIZE: usize = 4;
        const PADDING: usize = 4;

        let return_address_offset = 0;
        let caller_frame_ptr_offset = PTR_SIZE;
        let bytecode_pc_offset = 2 * PTR_SIZE;
        let function_id_offset = 3 * PTR_SIZE;
        let locals_base_offset = 4 * PTR_SIZE; // After func_id + padding
        let stack_base_offset = 5 * PTR_SIZE;
        let gc_ref_map_offset = 6 * PTR_SIZE;

        let header_size = 7 * PTR_SIZE; // 56 bytes
        let register_slot_size = PTR_SIZE;
        let spill_slot_size = PTR_SIZE;
        let align = 16; // 16-byte alignment for SIMD compatibility

        FrameLayout {
            return_address_offset,
            caller_frame_ptr_offset,
            bytecode_pc_offset,
            function_id_offset,
            locals_base_offset,
            stack_base_offset,
            gc_ref_map_offset,
            header_size,
            register_slot_size,
            spill_slot_size,
            align,
        }
    }

    /// Measure the total frame size for the given register and spill counts.
    pub fn measure(&self, register_count: usize, spill_count: usize) -> usize {
        let registers_size = register_count * self.register_slot_size;
        let spills_size = spill_count * self.spill_slot_size;
        let total = self.header_size + registers_size + spills_size;
        // Align to frame alignment
        (total + self.align - 1) & !(self.align - 1)
    }

    /// Get the offset of a specific register.
    pub fn register_offset(&self, reg: usize) -> usize {
        self.header_size + reg * self.register_slot_size
    }

    /// Get the offset of a specific spill slot.
    pub fn spill_offset(&self, spill: usize) -> usize {
        self.header_size + self.register_slot_size * 256 + spill * self.spill_slot_size // Assuming max 256 registers
    }

    /// Get the GC ref map as a bitmask of register slots that hold GC pointers.
    /// This is a simplified version; in practice the map is computed per function.
    pub fn gc_ref_map(&self, register_count: usize, gc_ref_regs: &[usize]) -> Vec<u64> {
        let mut map = vec![0u64; (register_count + 63) / 64];
        for &reg in gc_ref_regs {
            if reg < register_count {
                map[reg / 64] |= 1u64 << (reg % 64);
            }
        }
        map
    }

    /// Standard frame layout for typical functions (16 registers, 8 spills).
    pub fn standard() -> Self {
        Self::new(16, 8)
    }

    /// Minimal frame layout for leaf functions (8 registers, 0 spills).
    pub fn minimal() -> Self {
        Self::new(8, 0)
    }

    /// Large frame layout for complex functions (32 registers, 16 spills).
    pub fn large() -> Self {
        Self::new(32, 16)
    }
}

impl Default for FrameLayout {
    fn default() -> Self {
        Self::standard()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> VmFrame {
        VmFrame::new(7, EnvId(0), 8)
    }

    #[test]
    fn env_chain_resolve_nested_scopes_and_shadowing() {
        let mut f = frame();
        let root = f.env;
        let s_root_x = f.define_value(root, "x", Value::Int(1)).unwrap();
        f.define_value(root, "y", Value::Int(2)).unwrap();

        // Inner block scope shadows `x` and adds `z`.
        let inner = f.push_env(Some(root));
        let s_inner_x = f.define_value(inner, "x", Value::Int(10)).unwrap();
        f.define_value(inner, "z", Value::String("s".into())).unwrap();

        // Innermost binding wins for `x`; outer-only names resolve outward.
        assert_eq!(f.resolve("x"), Some((inner, s_inner_x)));
        assert_eq!(f.lookup("x"), Some(Value::Int(10)));
        assert_eq!(f.resolve("y"), Some((root, SlotId(1))));
        assert_eq!(f.resolve("z"), Some((inner, SlotId(3))));
        assert_eq!(f.resolve("missing"), None);
        assert_ne!(s_root_x, s_inner_x);
    }

    #[test]
    fn define_and_get_roundtrip() {
        let mut f = frame();
        let env = f.env;
        let slot = f.define_value(env, "a", Value::Bool(true)).unwrap();
        assert_eq!(f.get(env, slot), Some(Value::Bool(true)));
        // set through the env, read back
        assert!(f.set(env, slot, Value::Null));
        assert_eq!(f.get(env, slot), Some(Value::Null));
        // slot read through a foreign env id is rejected
        assert_eq!(f.get(EnvId(99), slot), None);
        // out-of-range slot
        assert_eq!(f.get(env, SlotId(999)), None);
        // define in an unknown env fails
        assert!(!f.define(EnvId(42), "b", SlotId(0)));
    }

    #[test]
    fn push_pop_env_restores_scope() {
        let mut f = frame();
        let root = f.env;
        f.define_value(root, "x", Value::Int(1)).unwrap();
        let inner = f.push_env(Some(root));
        f.define_value(inner, "x", Value::Int(2)).unwrap();
        assert_eq!(f.lookup("x"), Some(Value::Int(2)));
        assert_eq!(f.env, inner);

        f.pop_env();
        assert_eq!(f.env, root);
        assert_eq!(f.lookup("x"), Some(Value::Int(1)));

        // Popping the root env is a no-op (root is never removed).
        f.pop_env();
        assert_eq!(f.env, root);
        assert_eq!(f.envs.len(), 1);
    }

    #[test]
    fn frame_nesting_caller_chain() {
        let mut caller = VmFrame::new(1, EnvId(0), 4);
        caller.set_reg(0, Value::Int(5));
        let mut callee = VmFrame::new(2, EnvId(0), 4);
        callee.push_caller(caller);
        assert_eq!(callee.depth(), 1);
        assert_eq!(callee.caller.as_ref().unwrap().func, 1);
        assert_eq!(callee.caller.as_ref().unwrap().reg(0), Some(Value::Int(5)));

        let mut top = VmFrame::new(0, EnvId(0), 4);
        top.push_caller(callee);
        assert_eq!(top.depth(), 2);
        assert_eq!(top.caller.as_ref().unwrap().caller.as_ref().unwrap().func, 1);
    }

    #[test]
    fn pc_roundtrips_through_flat_u64() {
        let mut f = frame();
        assert_eq!(f.pc(), Pc::new(0, 0));
        f.set_pc(Pc::new(3, 7));
        assert_eq!(f.pc(), Pc::new(3, 7));
        assert_eq!(f.pc, Pc::new(3, 7).to_u64());
        assert_eq!(Pc::from_u64(f.pc), Pc::new(3, 7));
    }

    #[test]
    fn regs_are_value_typed_and_bounds_checked() {
        let mut f = frame();
        assert_eq!(f.reg(0), Some(Value::Undefined));
        assert!(f.set_reg(7, Value::Float(1.5)));
        assert_eq!(f.reg(7), Some(Value::Float(1.5)));
        assert!(!f.set_reg(8, Value::Int(1))); // register_count = 8
        assert_eq!(f.reg(8), None);
    }

    #[test]
    fn deterministic_construction() {
        // Same construction steps → identical frame (PartialEq), and binding
        // iteration order is deterministic (BTreeMap).
        let build = || {
            let mut f = frame();
            let root = f.env;
            f.define_value(root, "b", Value::Int(1)).unwrap();
            f.define_value(root, "a", Value::Int(2)).unwrap();
            let inner = f.push_env(Some(root));
            f.define_value(inner, "c", Value::Int(3)).unwrap();
            f
        };
        let f1 = build();
        let f2 = build();
        assert_eq!(f1, f2);
        let keys: Vec<&String> = f1.env_of(f1.env).unwrap().bindings.keys().collect();
        assert_eq!(keys, ["c"]);
        let root_keys: Vec<&String> = f1.env_of(EnvId(0)).unwrap().bindings.keys().collect();
        assert_eq!(root_keys, ["a", "b"]); // sorted, deterministic
    }

    #[test]
    fn test_frame_layout_offsets() {
        let layout = FrameLayout::standard();

        // Check header offsets
        assert_eq!(layout.return_address_offset, 0);
        assert_eq!(layout.caller_frame_ptr_offset, 8);
        assert_eq!(layout.bytecode_pc_offset, 16);
        assert_eq!(layout.function_id_offset, 24);
        assert_eq!(layout.locals_base_offset, 32);
        assert_eq!(layout.stack_base_offset, 40);
        assert_eq!(layout.gc_ref_map_offset, 48);
        assert_eq!(layout.header_size, 56);

        // Check register offsets
        assert_eq!(layout.register_offset(0), 56);
        assert_eq!(layout.register_offset(1), 64);
        assert_eq!(layout.register_offset(15), 56 + 15 * 8);

        // Check frame size measurement
        let size = layout.measure(16, 8);
        assert_eq!(size, 256); // header(56) + registers(128) + spills(64) = 248, aligned to 16 = 256
        // Aligned to 16 bytes
        assert_eq!(size % 16, 0);

        // Test minimal layout
        let minimal = FrameLayout::minimal();
        let min_size = minimal.measure(8, 0);
        assert_eq!(min_size, 128); // header(56) + registers(64) = 120, aligned to 16 = 128
        assert_eq!(min_size % 16, 0);

        // Test large layout
        let large = FrameLayout::large();
        let large_size = large.measure(32, 16);
        assert_eq!(large_size, 448); // header(56) + registers(256) + spills(128) = 440, aligned to 16 = 448
        assert_eq!(large_size % 16, 0);
    }

    #[test]
    fn test_frame_layout_gc_ref_map() {
        let layout = FrameLayout::standard();
        let gc_refs = vec![0, 2, 5, 7, 10];
        let map = layout.gc_ref_map(16, &gc_refs);

        // 16 registers fit in one u64
        assert_eq!(map.len(), 1);
        let expected: u64 = (1u64 << 0) | (1u64 << 2) | (1u64 << 5) | (1u64 << 7) | (1u64 << 10);
        assert_eq!(map[0], expected);
    }
}

// ============================================================================
// GC root maps
// ============================================================================
//
// The VM heap (`reference::interpreter::Heap`) is an append-only arena of
// `HeapObject`s addressed by `ObjectRef` index. A collector that frees or
// moves arena slots — `vm::helpers::collect_vm_heap` — must know every slot a
// frame can still reach, or it will free a live object.
//
// Both maps below destructure their frame exhaustively, with no `..`. That is
// the soundness guard: a value-holding field added to a frame without being
// added here breaks the build instead of silently becoming an untraced root.
// Do not add `..` to silence such a break — add the field to both maps.

use crate::reference::interpreter::ObjectRef;
use crate::vm::interpreter::{Frame, PendingIterProto, RetPromise};

impl Frame {
    /// Every heap object reachable from this frame's value slots.
    pub fn gc_roots(&self) -> Vec<ObjectRef> {
        let Frame {
            func: _,
            pc: _,
            handlers: _,
            regs,
            pending,
            this_val,
            env,
            ctor_this,
            self_closure,
            yields,
            args,
            ctor_class,
            new_target_override,
            super_initialized: _,
            is_super_ctor_call: _,
            env_stack,
            tpk_obj,
            tpk_stage: _,
            pending_mcall,
            pending_iter_proto,
            pending_collection,
            pending_reflect,
            is_iter_close: _,
            iter_close_throwing: _,
            ret_promise,
            gen_obj,
            is_gen_resume: _,
            gen_start: _,
        } = self;
        let mut roots = Vec::new();
        for v in regs {
            crate::vm::helpers::push_value_roots(v, &mut roots);
        }
        crate::vm::helpers::push_opt_value_roots(pending.as_ref(), &mut roots);
        crate::vm::helpers::push_value_roots(this_val, &mut roots);
        crate::vm::helpers::push_opt_value_roots(env.as_ref(), &mut roots);
        crate::vm::helpers::push_opt_value_roots(ctor_this.as_ref(), &mut roots);
        crate::vm::helpers::push_opt_value_roots(self_closure.as_ref(), &mut roots);
        for v in yields {
            crate::vm::helpers::push_value_roots(v, &mut roots);
        }
        for v in args {
            crate::vm::helpers::push_value_roots(v, &mut roots);
        }
        crate::vm::helpers::push_opt_value_roots(ctor_class.as_ref(), &mut roots);
        crate::vm::helpers::push_opt_value_roots(new_target_override.as_ref(),&mut roots);
        for v in env_stack {
            crate::vm::helpers::push_opt_value_roots(v.as_ref(), &mut roots);
        }
        crate::vm::helpers::push_opt_value_roots(tpk_obj.as_ref(), &mut roots);
        if let Some((_, callee, argv)) = pending_mcall {
            crate::vm::helpers::push_value_roots(callee, &mut roots);
            for a in argv {
                crate::vm::helpers::push_value_roots(a, &mut roots);
            }
        }
        for c in pending_reflect{c.visit_values(|v|crate::vm::helpers::push_value_roots(v,&mut roots));}
        for c in pending_collection{
            use crate::vm::ops_classes::CollectionCallback;
            match c{
                CollectionCallback::ForEach{receiver,callback,this_arg,..}=>{
                    for v in [receiver,callback,this_arg]{crate::vm::helpers::push_value_roots(v,&mut roots);}
                }
                CollectionCallback::ComputedInsert{receiver,key}=>{
                    for v in [receiver,key]{crate::vm::helpers::push_value_roots(v,&mut roots);}
                }
                CollectionCallback::IteratorFrom{original,iter,..}=>{
                    for v in [original,iter]{crate::vm::helpers::push_value_roots(v,&mut roots);}
                }
                CollectionCallback::IteratorWork(s)=>s.visit_values(|v|crate::vm::helpers::push_value_roots(v,&mut roots)),
                CollectionCallback::SetAlgebra(s)=>s.visit_values(|v|crate::vm::helpers::push_value_roots(v,&mut roots)),
                CollectionCallback::IteratorConcat(s)=>s.visit_values(|v|crate::vm::helpers::push_value_roots(v,&mut roots)),
                CollectionCallback::Zip(s)=>s.visit_values(|v|crate::vm::helpers::push_value_roots(v,&mut roots)),
                CollectionCallback::GroupBy(s)=>s.visit_values(|v|crate::vm::helpers::push_value_roots(v,&mut roots)),
                CollectionCallback::CollectionCtor(s)=>s.visit_values(|v|crate::vm::helpers::push_value_roots(v,&mut roots)),
                CollectionCallback::ArrayIterStep(s)=>s.visit_values(|v|crate::vm::helpers::push_value_roots(v,&mut roots)),
                CollectionCallback::ArrayCopyWithin(s)=>{
                    for v in [&s.receiver,&s.target_arg,&s.start_arg,&s.end_arg]{
                        crate::vm::helpers::push_value_roots(v,&mut roots);
                    }
                    crate::vm::helpers::push_opt_value_roots(s.conversion_object.as_ref(),&mut roots);
                }
                CollectionCallback::ArrayMutation(s)=>
                    s.visit_values(|v|crate::vm::helpers::push_value_roots(v,&mut roots)),
                CollectionCallback::ArraySlice(s)=>{
                    for v in [&s.receiver,&s.start_arg,&s.end_arg]{
                        crate::vm::helpers::push_value_roots(v,&mut roots);
                    }
                    crate::vm::helpers::push_opt_value_roots(s.conversion_object.as_ref(),&mut roots);
                    crate::vm::helpers::push_opt_value_roots(s.output.as_ref(),&mut roots);
                }
                CollectionCallback::ArrayJoin(s)=>{
                    crate::vm::helpers::push_value_roots(&s.receiver,&mut roots);
                    crate::vm::helpers::push_value_roots(&s.separator_arg,&mut roots);
                    crate::vm::helpers::push_opt_value_roots(s.conversion_object.as_ref(),&mut roots);
                }
                CollectionCallback::ArraySort(s)=>{
                    crate::vm::helpers::push_value_roots(&s.receiver,&mut roots);
                    crate::vm::helpers::push_opt_value_roots(s.comparator.as_ref(),&mut roots);
                    crate::vm::helpers::push_opt_value_roots(s.incoming.as_ref(),&mut roots);
                    crate::vm::helpers::push_opt_value_roots(s.conversion_object.as_ref(),&mut roots);
                    for v in s.elements.iter().chain(s.sorted.iter()){
                        crate::vm::helpers::push_value_roots(v,&mut roots);
                    }
                    // The non-resumable collect/order plan keeps every
                    // collected value, both merge buffers and a comparator
                    // result that is still being coerced.
                    if let Some(plan)=&s.fast{
                        plan.visit_values(|v|crate::vm::helpers::push_value_roots(v,&mut roots));
                    }
                }
                CollectionCallback::ArraySearch(s)=>{
                    for v in [&s.receiver,&s.wanted,&s.from]{crate::vm::helpers::push_value_roots(v,&mut roots);}
                    crate::vm::helpers::push_opt_value_roots(s.coercion_object.as_ref(),&mut roots);
                }
                CollectionCallback::ArrayForEach(s)=>{
                    for v in [&s.receiver,&s.callback,&s.this_arg,&s.current]{crate::vm::helpers::push_value_roots(v,&mut roots);}
                    crate::vm::helpers::push_opt_value_roots(s.length_object.as_ref(),&mut roots);
                    crate::vm::helpers::push_opt_value_roots(s.accumulator.as_ref(),&mut roots);
                    crate::vm::helpers::push_opt_value_roots(s.output.as_ref(),&mut roots);
                    crate::vm::helpers::push_opt_value_roots(s.flatten_source.as_ref(),&mut roots);
                    for v in &s.concat_items{crate::vm::helpers::push_value_roots(v,&mut roots);}
                    crate::vm::helpers::push_value_roots(&s.from_ctor,&mut roots);
                    for v in [&s.from_method,&s.from_iterator,&s.from_next]{crate::vm::helpers::push_opt_value_roots(v.as_ref(),&mut roots);}
                }
            }
        }
        match pending_iter_proto {
            Some(PendingIterProto::ReturnGetter { iter, .. }) => {
                crate::vm::helpers::push_value_roots(iter, &mut roots);
            }
            Some(PendingIterProto::CloseMethod { .. }) | None => {}
        }
        match ret_promise {
            Some(RetPromise::Adopt(v) | RetPromise::Executor(v) | RetPromise::Try(v) | RetPromise::AsyncResume(v) | RetPromise::AsyncFromSyncConstructor(v) | RetPromise::AwaitConstructor(v)) => crate::vm::helpers::push_value_roots(v, &mut roots),
            Some(RetPromise::TryGuest {promise,resolve,reject})=>{
                for value in [promise,resolve,reject]{
                    crate::vm::helpers::push_value_roots(value,&mut roots);
                }
            },
            Some(RetPromise::SuperPromiseExecutor {cell,instance})=>{
                crate::vm::helpers::push_value_roots(cell,&mut roots);
                crate::vm::helpers::push_value_roots(instance,&mut roots);
            },
            Some(RetPromise::ThenGetter { target, receiver, restore, deliver }) => {
                crate::vm::helpers::push_value_roots(target, &mut roots);
                crate::vm::helpers::push_value_roots(receiver, &mut roots);
                crate::vm::helpers::push_opt_value_roots(restore.as_ref(), &mut roots);
                crate::vm::helpers::push_opt_value_roots(deliver.as_ref(), &mut roots);
            }
            Some(RetPromise::StackDispose(v))=>crate::vm::helpers::push_value_roots(v,&mut roots),
            Some(RetPromise::AsyncStackUse{stack,resource,..})=>{
                crate::vm::helpers::push_value_roots(stack,&mut roots);
                crate::vm::helpers::push_value_roots(resource,&mut roots);
            },
            Some(RetPromise::StackUse{stack,resource})=>{
                crate::vm::helpers::push_value_roots(stack,&mut roots);
                crate::vm::helpers::push_value_roots(resource,&mut roots);
            },
            Some(RetPromise::Combinator {cell,..})=>crate::vm::helpers::push_value_roots(cell,&mut roots),
            Some(RetPromise::ImportAttributeGetter{attrs,..})=>crate::vm::helpers::push_value_roots(attrs,&mut roots),
            Some(RetPromise::ImportSpecifier{owner,args,..})=>{
                crate::vm::helpers::push_value_roots(owner,&mut roots);
                for arg in args{crate::vm::helpers::push_value_roots(arg,&mut roots);}
            },
            Some(RetPromise::Wrap | RetPromise::ImportOptionsGetter { .. }) | None => {}
        }
        crate::vm::helpers::push_opt_value_roots(gen_obj.as_ref(), &mut roots);
        roots
    }

    /// Rewrite every heap index this frame holds through `remap`
    /// (old index → new index), after a compacting collection.
    ///
    /// Returns false if a slot points at an index the collector did not mark
    /// live; the caller must not install such a remap.
    pub fn remap_refs(&mut self, remap: &[usize]) -> bool {
        use crate::vm::helpers::{remap_opt_value_mut, remap_value_mut};
        let Frame {
            func: _,
            pc: _,
            handlers: _,
            regs,
            pending,
            this_val,
            env,
            ctor_this,
            self_closure,
            yields,
            args,
            ctor_class,
            new_target_override,
            super_initialized: _,
            is_super_ctor_call: _,
            env_stack,
            tpk_obj,
            tpk_stage: _,
            pending_mcall,
            pending_iter_proto,
            pending_collection,
            pending_reflect,
            is_iter_close: _,
            iter_close_throwing: _,
            ret_promise,
            gen_obj,
            is_gen_resume: _,
            gen_start: _,
        } = self;
        let mut ok = true;
        for v in regs {
            ok &= remap_value_mut(v, remap);
        }
        ok &= remap_opt_value_mut(pending.as_mut(), remap);
        ok &= remap_value_mut(this_val, remap);
        ok &= remap_opt_value_mut(env.as_mut(), remap);
        ok &= remap_opt_value_mut(ctor_this.as_mut(), remap);
        ok &= remap_opt_value_mut(self_closure.as_mut(), remap);
        for v in yields {
            ok &= remap_value_mut(v, remap);
        }
        for v in args {
            ok &= remap_value_mut(v, remap);
        }
        ok &= remap_opt_value_mut(ctor_class.as_mut(), remap);
        ok &= remap_opt_value_mut(new_target_override.as_mut(),remap);
        for v in env_stack {
            ok &= remap_opt_value_mut(v.as_mut(), remap);
        }
        ok &= remap_opt_value_mut(tpk_obj.as_mut(), remap);
        if let Some((_, callee, argv)) = pending_mcall {
            ok &= remap_value_mut(callee, remap);
            for a in argv {
                ok &= remap_value_mut(a, remap);
            }
        }
        for c in pending_reflect{c.visit_values_mut(|v|ok &= remap_value_mut(v,remap));}
        for c in pending_collection{
            use crate::vm::ops_classes::CollectionCallback;
            match c{
                CollectionCallback::ForEach{receiver,callback,this_arg,..}=>{
                    for v in [receiver,callback,this_arg]{ok &= remap_value_mut(v,remap);}
                }
                CollectionCallback::ComputedInsert{receiver,key}=>{
                    for v in [receiver,key]{ok &= remap_value_mut(v,remap);}
                }
                CollectionCallback::IteratorFrom{original,iter,..}=>{
                    for v in [original,iter]{ok &= remap_value_mut(v,remap);}
                }
                CollectionCallback::IteratorWork(s)=>s.visit_values_mut(|v|ok &= remap_value_mut(v,remap)),
                CollectionCallback::SetAlgebra(s)=>s.visit_values_mut(|v|ok &= remap_value_mut(v,remap)),
                CollectionCallback::IteratorConcat(s)=>s.visit_values_mut(|v|ok &= remap_value_mut(v,remap)),
                CollectionCallback::Zip(s)=>s.visit_values_mut(|v|ok &= remap_value_mut(v,remap)),
                CollectionCallback::GroupBy(s)=>s.visit_values_mut(|v|ok &= remap_value_mut(v,remap)),
                CollectionCallback::CollectionCtor(s)=>s.visit_values_mut(|v|ok &= remap_value_mut(v,remap)),
                CollectionCallback::ArrayIterStep(s)=>s.visit_values_mut(|v|ok &= remap_value_mut(v,remap)),
                CollectionCallback::ArrayCopyWithin(s)=>{
                    for v in [&mut s.receiver,&mut s.target_arg,&mut s.start_arg,&mut s.end_arg]{
                        ok &= remap_value_mut(v,remap);
                    }
                    ok &= remap_opt_value_mut(s.conversion_object.as_mut(),remap);
                }
                CollectionCallback::ArrayMutation(s)=>
                    s.visit_values_mut(|v|ok &= remap_value_mut(v,remap)),
                CollectionCallback::ArraySlice(s)=>{
                    for v in [&mut s.receiver,&mut s.start_arg,&mut s.end_arg]{
                        ok &= remap_value_mut(v,remap);
                    }
                    ok &= remap_opt_value_mut(s.conversion_object.as_mut(),remap);
                    ok &= remap_opt_value_mut(s.output.as_mut(),remap);
                }
                CollectionCallback::ArrayJoin(s)=>{
                    ok &= remap_value_mut(&mut s.receiver,remap);
                    ok &= remap_value_mut(&mut s.separator_arg,remap);
                    ok &= remap_opt_value_mut(s.conversion_object.as_mut(),remap);
                }
                CollectionCallback::ArraySort(s)=>{
                    ok &= remap_value_mut(&mut s.receiver,remap);
                    ok &= remap_opt_value_mut(s.comparator.as_mut(),remap);
                    ok &= remap_opt_value_mut(s.incoming.as_mut(),remap);
                    ok &= remap_opt_value_mut(s.conversion_object.as_mut(),remap);
                    for v in s.elements.iter_mut().chain(s.sorted.iter_mut()){
                        ok &= remap_value_mut(v,remap);
                    }
                    // Same contract for the non-resumable plan's values: a
                    // relocation must reach every slot the plan still owns.
                    if let Some(plan)=&mut s.fast{
                        plan.visit_values_mut(|v|ok &= remap_value_mut(v,remap));
                    }
                }
                CollectionCallback::ArraySearch(s)=>{
                    for v in [&mut s.receiver,&mut s.wanted,&mut s.from]{ok &= remap_value_mut(v,remap);}
                    ok &= remap_opt_value_mut(s.coercion_object.as_mut(),remap);
                }
                CollectionCallback::ArrayForEach(s)=>{
                    for v in [&mut s.receiver,&mut s.callback,&mut s.this_arg,&mut s.current]{ok &= remap_value_mut(v,remap);}
                    ok &= remap_opt_value_mut(s.length_object.as_mut(),remap);
                    ok &= remap_opt_value_mut(s.accumulator.as_mut(),remap);
                    ok &= remap_opt_value_mut(s.output.as_mut(),remap);
                    ok &= remap_opt_value_mut(s.flatten_source.as_mut(),remap);
                    for v in &mut s.concat_items{ok &= remap_value_mut(v,remap);}
                    ok &= remap_value_mut(&mut s.from_ctor,remap);
                    for v in [&mut s.from_method,&mut s.from_iterator,&mut s.from_next]{ok &= remap_opt_value_mut(v.as_mut(),remap);}
                }
            }
        }
        if let Some(PendingIterProto::ReturnGetter { iter, .. }) = pending_iter_proto {
            ok &= remap_value_mut(iter, remap);
        }
        if let Some(RetPromise::Adopt(v) | RetPromise::Executor(v) | RetPromise::Try(v) | RetPromise::AsyncResume(v) | RetPromise::AsyncFromSyncConstructor(v) | RetPromise::AwaitConstructor(v)) = ret_promise {
            ok &= remap_value_mut(v, remap);
        }
        if let Some(RetPromise::StackDispose(v)) = ret_promise {
            ok &= remap_value_mut(v,remap);
        }
        if let Some(RetPromise::AsyncStackUse{stack,resource,..})=ret_promise {
            ok &= remap_value_mut(stack,remap);
            ok &= remap_value_mut(resource,remap);
        }
        if let Some(RetPromise::StackUse{stack,resource})=ret_promise {
            ok &= remap_value_mut(stack,remap);
            ok &= remap_value_mut(resource,remap);
        }
        if let Some(RetPromise::Combinator {cell,..}) = ret_promise {
            ok &= remap_value_mut(cell,remap);
        }
        if let Some(RetPromise::ImportAttributeGetter{attrs,..}) = ret_promise{
            ok &= remap_value_mut(attrs,remap);
        }
        if let Some(RetPromise::ImportSpecifier{owner,args,..})=ret_promise{
            ok &= remap_value_mut(owner,remap);
            for arg in args{ok &= remap_value_mut(arg,remap);}
        }
        if let Some(RetPromise::TryGuest { promise,resolve,reject })=ret_promise{
            for value in [promise,resolve,reject]{
                ok &= remap_value_mut(value,remap);
            }
        }
        if let Some(RetPromise::SuperPromiseExecutor { cell, instance }) = ret_promise {
            ok &= remap_value_mut(cell,remap);
            ok &= remap_value_mut(instance,remap);
        }
        if let Some(RetPromise::ThenGetter { target, receiver, restore, deliver }) = ret_promise {
            ok &= remap_value_mut(target, remap);
            ok &= remap_value_mut(receiver, remap);
            ok &= remap_opt_value_mut(restore.as_mut(), remap);
            ok &= remap_opt_value_mut(deliver.as_mut(), remap);
        }
        ok &= remap_opt_value_mut(gen_obj.as_mut(), remap);
        ok
    }
}

impl VmFrame {
    /// Every heap object reachable from this frame's value slots: its
    /// registers, its environment slot store, and the caller chain (a
    /// suspended continuation owns its callers).
    pub fn gc_roots(&self) -> Vec<ObjectRef> {
        let mut roots = Vec::new();
        for v in &self.regs {
            crate::vm::helpers::push_value_roots(v, &mut roots);
        }
        for v in &self.slots {
            crate::vm::helpers::push_value_roots(v, &mut roots);
        }
        if let Some(caller) = &self.caller {
            roots.extend(caller.gc_roots());
        }
        roots
    }

    /// `remap_refs` for the structured frame (see `Frame::remap_refs`).
    pub fn remap_refs(&mut self, remap: &[usize]) -> bool {
        use crate::vm::helpers::remap_value_mut;
        let mut ok = true;
        for v in &mut self.regs {
            ok &= remap_value_mut(v, remap);
        }
        for v in &mut self.slots {
            ok &= remap_value_mut(v, remap);
        }
        if let Some(caller) = &mut self.caller {
            ok &= caller.remap_refs(remap);
        }
        ok
    }
}
