// JX-IR Core IR Module — Phase 4
// Types, Shapes, Effects, Memory SSA, Guards

pub mod types;
pub mod shapes;
pub mod effects;
pub mod guards;
pub mod memory_ssa;

// BASELINE Phase 4.2: proof facts — grammar, core families, validity checker.
pub mod facts;

// Phase 4 (PC-SSA, pc_ssa.md): the NEW proof-carrying SSA representation.
// Additive only — `ssa/braun.rs` and everything above are untouched.
pub mod pcssa;

// Phase 9.1: interprocedural summaries — serialization, transitive dependency
// hashes (F6), and world policy matching (C3).
pub mod summary;

use crate::region::Region;
use std::collections::HashMap;

// Re-export core types from braun (these are already public)
pub use crate::ssa::braun::{
    Op, BlockParams, FunctionEffects, Effect, Safepoint, GcMap, CompiledCode, 
    StackMap, StackMapEntry, SpillSlot,
    Global, Shape, TransitionTable, ShapeTransition, TrapTable, TrapEntry, TargetTier,
    ModuleGcMap, PicTable, PicEntry, Profile, TypeFeedback, PerfMap,
    Block, Function, Module, VReg, BId, FId, ShapeId, TrapId
};
pub use crate::ir::types::{Type, ElemKind, FunctionTarget};
pub use crate::ir::shapes::ShapeTable;
pub use crate::ir::effects::EffectAnalyzer;
pub use crate::ir::memory_ssa::{MemorySSA, MemoryPhi, MemoryDef, MemoryUse};
pub use crate::ir::guards::{Guard, GuardDischarge, GuardHoister};

/// Build a complete module from Braun SSA
pub struct ModuleBuilder<'a> {
    region: &'a mut Region,
    shapes: ShapeTable,
    functions: Vec<Function>,
    globals: Vec<Global>,
    transitions: TransitionTable,
    trap_table: TrapTable,
    next_fid: u32,
    next_shape_id: u16,
    next_trap_id: u32,
}

impl<'a> ModuleBuilder<'a> {
    pub fn new(region: &'a mut Region) -> Self {
        Self {
            region,
            shapes: ShapeTable::new(),
            functions: Vec::new(),
            globals: Vec::new(),
            transitions: TransitionTable::default(),
            trap_table: TrapTable::default(),
            next_fid: 1,
            next_shape_id: 1,
            next_trap_id: 1,
        }
    }

    pub fn add_function(&mut self, mut func: Function) -> FId {
        let fid = FId(self.next_fid);
        self.next_fid += 1;
        func.id = fid;
        self.functions.push(func);
        fid
    }

    pub fn add_global(&mut self, name: String, ty: Type, mutable: bool) -> VReg {
        let vreg = VReg(self.globals.len() as u32);
        self.globals.push(Global { name, ty, init: None, mutable });
        vreg
    }

    pub fn create_shape(&mut self, name: String, field_names: Vec<String>, field_types: Vec<Type>, flags: u16, elem_kind: ElemKind) -> ShapeId {
        let id = ShapeId(self.next_shape_id);
        self.next_shape_id += 1;
        let shape = Shape { id, name, field_names, field_types, flags, elem_kind };
        self.shapes.insert(shape);
        id
    }

    pub fn add_transition(&mut self, from: ShapeId, property: String, to: ShapeId) {
        self.transitions.transitions.push(ShapeTransition { from, property, to });
    }

    pub fn fresh_trap(&mut self) -> TrapId {
        let t = TrapId(self.next_trap_id);
        self.next_trap_id += 1;
        t
    }

    pub fn build(mut self) -> Module {
        let mut func_vec = crate::region::ArenaVec::new(self.region);
        for f in self.functions {
            func_vec.push(f);
        }

        Module {
            globals: self.globals,
            shapes: self.shapes.into_vec().into_iter().map(|s| Shape {
                id: s.id,
                name: s.name,
                field_names: s.field_names,
                field_types: s.field_types,
                flags: s.flags,
                elem_kind: s.elem_kind,
            }).collect(),
            functions: func_vec,
            transitions: self.transitions,
            trap_table: self.trap_table,
            gc_map: ModuleGcMap::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: PerfMap::default(),
        }
    }
}
