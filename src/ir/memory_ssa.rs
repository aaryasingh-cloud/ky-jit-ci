// JX-IR Memory SSA
use crate::ssa::braun::{Op, Block, BId, VReg};
use crate::region::{Region, ArenaVec};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryDef(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryUse(pub u32);

#[derive(Debug, Clone)]
pub struct MemoryPhi {
    pub block: BId,
    pub operands: Vec<(BId, MemoryDef)>,
    pub result: MemoryDef,
}

#[derive(Debug)]
pub struct MemorySSA {
    pub defs: ArenaVec<MemoryDefInfo>,
    pub uses: ArenaVec<MemoryUseInfo>,
    pub phis: Vec<MemoryPhi>,
    pub block_def: Vec<Option<MemoryDef>>,
}

#[derive(Debug, Clone)]
pub struct MemoryDefInfo {
    pub def: MemoryDef,
    pub block: BId,
    pub op_index: usize,
    pub kind: DefKind,
    pub base: Option<VReg>,
    pub offset: u32,
}

#[derive(Debug, Clone)]
pub struct MemoryUseInfo {
    pub use_: MemoryUse,
    pub block: BId,
    pub op_index: usize,
    pub reaching_def: Option<MemoryDef>,
    pub base: Option<VReg>,
    pub offset: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefKind {
    Store,
    Alloc,
    Call,
    Guard,
}

impl MemorySSA {
    pub fn new() -> Self {
        let mut region = Region::new();
        Self {
            defs: ArenaVec::new(&mut region),
            uses: ArenaVec::new(&mut region),
            phis: Vec::new(),
            block_def: Vec::new(),
        }
    }

    pub fn build<'a>(func: &crate::ssa::braun::Function, region: &'a mut crate::region::Region) -> Self {
        let mut builder = MemorySSABuilder::new(func, region);
        builder.build()
    }
}

struct MemorySSABuilder<'a> {
    func: &'a crate::ssa::braun::Function,
    region: &'a mut crate::region::Region,
    next_def: u32,
    next_use: u32,
    defs: ArenaVec<MemoryDefInfo>,
    uses: ArenaVec<MemoryUseInfo>,
    phis: Vec<MemoryPhi>,
    block_def: Vec<Option<MemoryDef>>,
    current_def: Option<MemoryDef>,
}

impl<'a> MemorySSABuilder<'a> {
    fn new(func: &'a crate::ssa::braun::Function, region: &'a mut crate::region::Region) -> Self {
        let defs = ArenaVec::new(region);
        let uses = ArenaVec::new(region);
        Self {
            func,
            region,
            next_def: 1,
            next_use: 1,
            defs,
            uses,
            phis: Vec::new(),
            block_def: vec![None; func.blocks.len()],
            current_def: None,
        }
    }

    fn build(mut self) -> MemorySSA {
        let mut blocks: Vec<_> = self.func.blocks.as_slice().iter().collect();
        blocks.sort_by_key(|b| b.rpo);

        for block in blocks {
            self.process_block(block);
        }

        self.insert_phis();

        MemorySSA {
            defs: std::mem::take(&mut self.defs),
            uses: std::mem::take(&mut self.uses),
            phis: self.phis,
            block_def: self.block_def,
        }
    }

    fn process_block(&mut self, block: &Block) {
        let reaching = if block.predecessors.is_empty() {
            None
        } else if block.predecessors.len() == 1 {
            self.block_def[block.predecessors[0].0 as usize]
        } else {
            None
        };
        
        self.current_def = reaching;
        self.block_def[block.id.0 as usize] = reaching;

        for (op_idx, op) in block.ops.as_slice().iter().enumerate() {
            self.process_op(block.id, op_idx, op);
        }

        self.block_def[block.id.0 as usize] = self.current_def;
    }

    fn process_op(&mut self, block: BId, op_idx: usize, op: &Op) {
        use Op::*;
        match op {
            Load { object, offset, .. } => {
                let use_id = MemoryUse(self.next_use); self.next_use += 1;
                self.uses.push(MemoryUseInfo {
                    use_: use_id,
                    block,
                    op_index: op_idx,
                    reaching_def: self.current_def,
                    base: Some(*object),
                    offset: *offset,
                });
            }
            Store { object, offset, .. } => {
                let def_id = MemoryDef(self.next_def); self.next_def += 1;
                self.defs.push(MemoryDefInfo {
                    def: def_id,
                    block,
                    op_index: op_idx,
                    kind: DefKind::Store,
                    base: Some(*object),
                    offset: *offset,
                });
                self.current_def = Some(def_id);
            }
            AllocObject { .. } | AllocArray { .. } => {
                let def_id = MemoryDef(self.next_def); self.next_def += 1;
                self.defs.push(MemoryDefInfo {
                    def: def_id,
                    block,
                    op_index: op_idx,
                    kind: DefKind::Alloc,
                    base: None,
                    offset: 0,
                });
                self.current_def = Some(def_id);
            }
            Call { .. } | TailCall { .. } => {
                let def_id = MemoryDef(self.next_def); self.next_def += 1;
                self.defs.push(MemoryDefInfo {
                    def: def_id,
                    block,
                    op_index: op_idx,
                    kind: DefKind::Call,
                    base: None,
                    offset: 0,
                });
                self.current_def = Some(def_id);
            }
            GuardType { .. } | GuardShape { .. } | GuardElemKind { .. }
            | GuardBounds { .. } | GuardNotNull { .. } | GuardNotUndefined { .. } => {
                let def_id = MemoryDef(self.next_def); self.next_def += 1;
                self.defs.push(MemoryDefInfo {
                    def: def_id,
                    block,
                    op_index: op_idx,
                    kind: DefKind::Guard,
                    base: None,
                    offset: 0,
                });
                self.current_def = Some(def_id);
            }
            _ => {}
        }
    }

    fn insert_phis(&mut self) {
        for block in self.func.blocks.as_slice() {
            if block.predecessors.len() <= 1 { continue; }
            
            let mut operands = Vec::new();
            for pred in &block.predecessors {
                if let Some(def) = self.block_def[pred.0 as usize] {
                    operands.push((*pred, def));
                }
            }
            
            if operands.len() > 1 {
                let phi_def = MemoryDef(self.next_def); self.next_def += 1;
                self.phis.push(MemoryPhi {
                    block: block.id,
                    operands: operands.clone(),
                    result: phi_def,
                });
                self.block_def[block.id.0 as usize] = Some(phi_def);
            }
        }
    }
}
