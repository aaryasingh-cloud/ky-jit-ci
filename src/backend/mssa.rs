//! JX-MSSA — machine-level SSA for the Metal path (Phase D1: types & ops,
//! D2: op-set gaps + PC-SSA→MSSA builder, D3–D5: stack frame/spill/safepoints,
//! continuation links/unwind metadata, relocations).
//!
//! PC-SSA (`crate::ir::pcssa`) lowers to this target-independent machine IR,
//! which the LLVM and Cranelift backends (Phase 5/6) consume. D1 pins the
//! type system, the register classes, and the base op set; D2 fills the
//! reported MOp gaps (compares, constants, conversions, split shifts,
//! trap/deopt/guard, address-of/relocation, remaining terminators) and adds
//! the `MssaBuilder` that lowers a `PcssaFunctionView` to an `MFunction`;
//! D3–D5 (stack frame / spill, continuation links, relocations) build on
//! these types.
//!
//! Design notes:
//! - `MValueId(n)` is the SSA definition produced by `MInstId(n)` — one def
//!   per defining instruction, so `defs()` needs no extra table.
//! - Raw loads/stores (`Load`/`Store`/`VecLoad`/`VecStore`) are fixed-offset
//!   and unboxed; they are only emitted under proof facts (Phase 4) and are
//!   never produced for a generic `JxValue` access.
//! - `Box`/`Unbox` are the explicit PC-SSA ↔ machine-value boundary ops.
//! - `Safepoint` marks a GC/stack-map location (Phase 3 GC hardening).
//! - D2 shift policy: scalar shifts are the distinct variants `Shl`/`Sar`/
//!   `ShrU` (JS needs both arithmetic `>>` and logical `>>>`). `BinOp::Shr`
//!   remains only inside `VecBinOp`, where it denotes the logical (unsigned)
//!   vector shift; a scalar `BinOp::Shr` lowered by the builder maps to
//!   `ShrU`, and `Sar` is expressed explicitly.
//! - D2 compare policy: `ICmp` produces an `I8` condition consumed by
//!   `Br`/`Guard`; `FCmp` carries the full ordered/unordered set because JS
//!   number comparisons are ordered (NaN → false) while NaN checks need
//!   `Uno`.
//!
//! NOTE: `x86_64.rs` is another agent's domain (SPP/UDDP); this module is
//! additive and does not touch it.

use crate::ir::pcssa::ids::{BlockId, ConstantId, InstId, ValueId};
use crate::ir::pcssa::{Phi, Terminator, ValueDefinition};
use std::collections::{BTreeMap, HashMap};

// ============================================================================
// D3: Stack Frame / Spill / Safepoints
// ============================================================================

/// Spill slot for a value that cannot be kept in a register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct SpillSlot {
    pub slot_id: u32,
    pub mtype: MType,
    pub size: u32,
    pub alignment: u32,
}

impl SpillSlot {
    pub fn new(slot_id: u32, mtype: MType) -> Self {
        let size = mtype.size_bits() / 8;
        let alignment = size.min(16); // max 16-byte alignment
        SpillSlot { slot_id, mtype, size, alignment }
    }
}

/// Machine location for a value at a safepoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum LocKind {
    Reg,
    Stack,
    Const,
}

/// Machine location of a value at a safepoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct MachineLoc {
    pub kind: LocKind,
    pub reg: Option<RegClass>,
    pub offset: Option<i32>, // stack offset from frame base (negative = below frame pointer)
}

impl MachineLoc {
    pub fn reg(reg: RegClass) -> Self {
        MachineLoc { kind: LocKind::Reg, reg: Some(reg), offset: None }
    }
    pub fn stack(offset: i32) -> Self {
        MachineLoc { kind: LocKind::Stack, reg: None, offset: Some(offset) }
    }
    pub fn const_val() -> Self {
        MachineLoc { kind: LocKind::Const, reg: None, offset: None }
    }
}

/// Safepoint record for GC/stack-map emission.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Safepoint {
    pub inst_id: InstId,
    pub live_gc_refs: Vec<ValueId>,
    pub live_values: Vec<(ValueId, MachineLoc)>,
}

// ============================================================================
// D4: Continuation Links / Unwind Metadata
// ============================================================================

/// Continuation kind for state transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ContKind {
    Normal,
    Exception,
    Deopt,
    OsrEntry,
    OsrExit,
}

/// Logical state identifier (maps to PC-SSA state: bytecode PC + phase + inlined frame chain + live VM registers + completion/handler state).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct StateId(pub u32);

/// Continuation link between logical states.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ContinuationLink {
    pub from_state: StateId,
    pub to_state: StateId,
    pub kind: ContKind,
}

/// Function identifier for unwind info.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct FuncId(pub u32);

/// Unwind information for a function (used by runtime for stack walking and deopt).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UnwindInfo {
    pub func_id: FuncId,
    pub frame_size: u32,
    pub spill_map: HashMap<ValueId, u32>, // ValueId -> spill slot offset
    pub gc_ref_offsets: Vec<u32>,         // Offsets of GC refs in frame
    pub continuation_links: Vec<ContinuationLink>,
}

// ============================================================================
// D5: Relocations
// ============================================================================

/// Relocation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum RelocKind {
    CodeRelative,
    DataRelative,
    Absolute,
}

/// Relocation target.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum RelocTarget {
    Function(FuncId),
    Constant(ConstantId),
    GlobalSymbol(String),
    External(String),
}

/// Relocation entry for code/data emission.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Relocation {
    pub offset: u32,
    pub kind: RelocKind,
    pub target: RelocTarget,
}

/// Machine scalar/vector types (target-independent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum MType {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    Ptr,
    V128,
    V256,
    V512,
    Void,
}

impl MType {
    /// Size of the type in bits (`Void` is 0).
    pub fn size_bits(&self) -> u32 {
        match self {
            MType::I8 => 8,
            MType::I16 => 16,
            MType::I32 => 32,
            MType::I64 => 64,
            MType::F32 => 32,
            MType::F64 => 64,
            MType::Ptr => 64,
            MType::V128 => 128,
            MType::V256 => 256,
            MType::V512 => 512,
            MType::Void => 0,
        }
    }

    /// Is this a floating-point scalar type?
    pub fn is_float(&self) -> bool {
        matches!(self, MType::F32 | MType::F64)
    }

    /// Is this a vector type?
    pub fn is_vector(&self) -> bool {
        matches!(self, MType::V128 | MType::V256 | MType::V512)
    }

    /// Lane count: 32-bit lanes for vectors (V128 = 4×F32), 1 for scalars,
    /// 0 for `Void`.
    pub fn lanes(&self) -> u32 {
        if self.is_vector() {
            self.size_bits() / 32
        } else if *self == MType::Void {
            0
        } else {
            1
        }
    }

    /// The register class a value of this type lives in. Backends map the
    /// class to a physical register file (GPR / FPR / vector / stack slot).
    pub fn reg_class(&self) -> RegClass {
        match self {
            MType::I8 | MType::I16 | MType::I32 | MType::I64 | MType::Ptr => RegClass::Gpr,
            MType::F32 | MType::F64 => RegClass::Fpr,
            MType::V128 | MType::V256 | MType::V512 => RegClass::Vec,
            MType::Void => RegClass::Stack,
        }
    }
}

/// Register classes (target-independent; backends map to physical regs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum RegClass {
    Gpr,
    Fpr,
    Vec,
    Stack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct MValueId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct MInstId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct MBlockId(pub u32);

impl Default for MBlockId {
    fn default() -> Self {
        MBlockId(0)
    }
}

impl Default for MType {
    fn default() -> Self {
        MType::Void
    }
}

/// PC-SSA block → machine block (lowering keeps the numeric identity).
impl From<BlockId> for MBlockId {
    fn from(b: BlockId) -> Self {
        MBlockId(b.0)
    }
}

/// PC-SSA instruction → machine instruction (lowering keeps the numeric identity).
impl From<InstId> for MInstId {
    fn from(i: InstId) -> Self {
        MInstId(i.0)
    }
}

/// Target-independent machine ops (D1 base set + D2 gap fill). Each carries
/// its result type + operand MValueIds.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MOp {
    // raw loads/stores (fixed offset, unboxed — only emitted under proof facts)
    Load { ty: MType, addr: MValueId, offset: i64 },
    Store { ty: MType, addr: MValueId, offset: i64, val: MValueId },
    // unboxed arithmetic
    Add { ty: MType, a: MValueId, b: MValueId },
    Sub { ty: MType, a: MValueId, b: MValueId },
    Mul { ty: MType, a: MValueId, b: MValueId },
    Div { ty: MType, a: MValueId, b: MValueId },
    // unboxed float arithmetic (IEEE 754, strict JS numeric semantics)
    FAdd { ty: MType, a: MValueId, b: MValueId },
    FSub { ty: MType, a: MValueId, b: MValueId },
    FMul { ty: MType, a: MValueId, b: MValueId },
    FDiv { ty: MType, a: MValueId, b: MValueId },
    // D2: scalar bitwise (so a scalar `BinOp` lowers totally; vector forms
    // stay in `VecBinOp`)
    And { ty: MType, a: MValueId, b: MValueId },
    Or { ty: MType, a: MValueId, b: MValueId },
    Xor { ty: MType, a: MValueId, b: MValueId },
    // D2: scalar shifts, split — `Sar` (arithmetic, JS `>>`) vs `ShrU`
    // (logical, JS `>>>`) are distinct ops; `Shl` is JS `<<`
    Shl { ty: MType, a: MValueId, b: MValueId },
    Sar { ty: MType, a: MValueId, b: MValueId },
    ShrU { ty: MType, a: MValueId, b: MValueId },
    // D2: comparisons — both produce an I8 condition for `Br`/`Guard`
    ICmp { op: CmpOp, ty: MType, a: MValueId, b: MValueId },
    FCmp { op: FCmpOp, a: MValueId, b: MValueId },
    // D2: constants
    Const { ty: MType, imm: ConstImm },
    // D2: int↔float conversion / extensions. `js_to_int32` marks the
    // F64→I32 case as JS `ToInt32` (truncate toward zero, NaN→0, out-of-range
    // saturates to INT32_MIN/MAX) instead of the machine `cvttsd2si` trap.
    Convert { from: MType, to: MType, val: MValueId, js_to_int32: bool },
    // vector
    VecLoad { ty: MType, addr: MValueId, offset: i64 },
    VecStore { ty: MType, addr: MValueId, offset: i64, val: MValueId },
    VecBinOp { op: BinOp, ty: MType, a: MValueId, b: MValueId },
    // control
    Br { cond: MValueId, then: MBlockId, els: MBlockId },
    Jump { target: MBlockId },
    Ret { val: Option<MValueId> },
    // D2: remaining PC-SSA terminators
    Switch { disc: MValueId, cases: Vec<(i64, MBlockId)>, default: MBlockId },
    Throw { val: MValueId },
    TryEnter { body: MBlockId, catch: MBlockId, finally: Option<MBlockId> },
    Unreachable,
    Call { target: MValueId, args: Vec<MValueId>, ret: MType },
    /// Direct call to another function of the SAME native image, named by its
    /// dispatch-table `func_id` (the LLVM backend emits `jx_func_<func_id>`).
    /// Unlike `Call` this needs no pointer operand, so a proven call target is
    /// never materialised as a value.
    DirectCall { func: u32, args: Vec<MValueId>, ret: MType },
    /// Generic runtime-helper call: `extern "C" i64 jx_rt_<name>(ptr block)`
    /// where `helper` is the reserved dispatch id
    /// (`RUNTIME_HELPER_ID_BASE + discriminant`). The argument block is a
    /// `RuntimeHelperArgs` alloca; the call site is a GC safepoint.
    HelperCall { helper: u32, args: Vec<MValueId>, ret: MType },
    // D2: traps / deopt / guards
    Trap { trap_id: u64 },
    Deopt { continuation: u64, values: Vec<MValueId> },
    Guard { cond: MValueId, trap: u64 },
    // D2: address-of / relocation hooks (D5 owns the actual reloc table)
    AddrOf { obj: MValueId },
    GlobalBase { name: u32 },
    // SSA. Each φ operand carries the MBlockId of the edge's SOURCE block so
    // the backend can emit the correct LLVM `incoming` block per operand.
    Phi { block: MBlockId, operands: BTreeMap<crate::ir::pcssa::EdgeId, (MBlockId, MValueId)> },
    // pointer arithmetic: `base + index` in units of `ty` (GEP) — used for
    // variable-index typed-array access under proven InBounds facts.
    Gep { ty: MType, base: MValueId, index: MValueId },
    /// Stack allocation of `count` elements of `ty`; the result is a pointer
    /// to element 0. Emitted only for a buffer admission proves never escapes
    /// the function and holds no GC pointer, so the collector can neither move
    /// nor scan it — the strongest form of the M3 GC-pin contract. `count` is
    /// a compile-time constant, so the frame stays static.
    Alloc { ty: MType, count: u32 },
    // safepoint / GC
    Safepoint { id: u64 },
    // conversion between PC-SSA value and machine value
    Box { val: ValueId, ty: MType },
    Unbox { val: MValueId, src: ValueId },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    /// Logical (unsigned) shift. Scalar `>>` (arithmetic) is `MOp::Sar` /
    /// `ShiftOp::Sar`; this variant is only meaningful inside `VecBinOp`
    /// (vector logical shift) or when lowered as `ShrU`.
    Shr,
}

/// Integer comparison predicate (D2). `Lt..Ge` are signed; `LtU..GeU` are
/// unsigned. Result type of `MOp::ICmp` is always `I8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    LtU,
    LeU,
    GtU,
    GeU,
}

/// F64 comparison predicate (D2). The `O*` forms are ORDERED (any NaN
/// operand → false) — these are what JS `< <= > >= ==` on numbers lower to;
/// `One` is JS `!=`. The `U*` forms are UNORDERED (any NaN operand → true);
/// `Uno` is the NaN check, `Ord` the not-NaN check. Result of `MOp::FCmp` is
/// always `I8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum FCmpOp {
    Oeq,
    One,
    Olt,
    Ole,
    Ogt,
    Oge,
    Ueq,
    Une,
    Ult,
    Ule,
    Ugt,
    Uge,
    Ord,
    Uno,
}

/// Constant payload (D2). `Float` stores the IEEE-754 **bits** as `u64` so
/// `MOp` keeps `Eq`/`Hash` (an `f64` field would not); use
/// `ConstImm::from_f64` / `as_f64` at the boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ConstImm {
    Int(i64),
    /// IEEE-754 double bits.
    Float(u64),
    Bool(bool),
    Null,
    Undef,
}

impl ConstImm {
    pub fn from_f64(x: f64) -> Self {
        ConstImm::Float(x.to_bits())
    }
    pub fn as_f64(self) -> f64 {
        match self {
            ConstImm::Float(bits) => f64::from_bits(bits),
            _ => f64::NAN,
        }
    }
}

/// Scalar shift kind (D2, PC-SSA side). `Sar` = arithmetic (JS `>>`),
/// `ShrU` = logical (JS `>>>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ShiftOp {
    Shl,
    Sar,
    ShrU,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MInst {
    pub id: MInstId,
    pub op: MOp,
    pub ty: MType,
    pub block: MBlockId,
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MFunction {
    pub blocks: BTreeMap<MBlockId, Vec<MInstId>>,
    pub insts: BTreeMap<MInstId, MInst>,
    pub phis: BTreeMap<MBlockId, Vec<MInstId>>,
    pub entry: MBlockId,
    pub params: Vec<(MValueId, MType)>,
    pub ret_ty: MType,
    // D3: Stack frame / spill / safepoints
    pub spill_slots: Vec<SpillSlot>,
    pub safepoints: Vec<Safepoint>,
    // D4: Continuation links / unwind metadata
    pub continuation_links: Vec<ContinuationLink>,
    // D5: Relocations
    pub relocations: Vec<Relocation>,
    /// Companion functions of the same native image, as `(func_id, MFunction)`.
    ///
    /// A multi-function AOT image is emitted from ONE registered view (the
    /// entry function); every other admitted function travels here so the
    /// LLVM backend lays them all out in a single module and cross-function
    /// direct calls resolve internally instead of becoming unresolved
    /// externals. `func_id` is the dispatch-table id the entry calls through.
    /// Empty for the single-function fast path.
    pub companions: Vec<(u32, MFunction)>,
}

/// Type alias for compatibility with existing code.
pub type MssaFunction = MFunction;

impl MFunction {
    /// New function with an empty entry block.
    pub fn new(ret_ty: MType) -> Self {
        let mut f = MFunction { ret_ty, ..Default::default() };
        f.entry = f.add_block();
        f
    }

    /// Allocate a fresh block (monotonic IDs, never reused).
    pub fn add_block(&mut self) -> MBlockId {
        let id = MBlockId(self.blocks.keys().next_back().map_or(0, |k| k.0 + 1));
        self.blocks.insert(id, Vec::new());
        self.phis.entry(id).or_default();
        id
    }

    /// Append an instruction to `block`. Phi nodes are additionally recorded
    /// in `phis[block]`.
    pub fn add_inst(&mut self, block: MBlockId, op: MOp, ty: MType) -> MInstId {
        let id = MInstId(self.insts.keys().next_back().map_or(0, |k| k.0 + 1));
        self.add_inst_at(block, id, op, ty);
        id
    }

    /// Append an instruction with an explicit ID (D2 builder: keeps
    /// `MInstId` == PC-SSA `InstId` identity for ordinary instructions).
    /// The caller must guarantee `id` is not already present.
    pub fn add_inst_at(&mut self, block: MBlockId, id: MInstId, op: MOp, ty: MType) {
        self.insts.insert(id, MInst { id, op: op.clone(), ty, block });
        self.blocks.entry(block).or_default().push(id);
        if matches!(op, MOp::Phi { .. }) {
            self.phis.entry(block).or_default().push(id);
        }
    }

    /// The SSA definitions produced by instruction `i`. By convention the
    /// def of `MInstId(n)` is `MValueId(n)`; side-effecting ops (stores,
    /// branches, jumps, returns, switches, throws, try-enter, unreachable,
    /// traps, deopts, guards, safepoints, and `Call` with `Void` result)
    /// define nothing.
    pub fn defs(&self, i: MInstId) -> Vec<MValueId> {
        let Some(inst) = self.insts.get(&i) else { return Vec::new() };
        let defines = match &inst.op {
            MOp::Store { .. } | MOp::VecStore { .. } | MOp::Br { .. } | MOp::Jump { .. }
            | MOp::Ret { .. } | MOp::Safepoint { .. } | MOp::Switch { .. } | MOp::Throw { .. }
            | MOp::TryEnter { .. } | MOp::Unreachable | MOp::Trap { .. } | MOp::Deopt { .. }
            | MOp::Guard { .. } => false,
            MOp::Call { ret, .. } => *ret != MType::Void,
            MOp::DirectCall { ret, .. } => *ret != MType::Void,
            MOp::HelperCall { ret, .. } => *ret != MType::Void,
            _ => true,
        };
        if defines { vec![MValueId(i.0)] } else { Vec::new() }
    }

    /// The machine-value operands used by instruction `i`, in a deterministic
    /// order (phi operands follow `EdgeId` order).
    pub fn uses(&self, i: MInstId) -> Vec<MValueId> {
        let Some(inst) = self.insts.get(&i) else { return Vec::new() };
        match &inst.op {
            MOp::Load { addr, .. } | MOp::VecLoad { addr, .. } => vec![*addr],
            MOp::Store { addr, val, .. } | MOp::VecStore { addr, val, .. } => vec![*addr, *val],
            MOp::Add { a, b, .. } | MOp::Sub { a, b, .. } | MOp::Mul { a, b, .. }
            | MOp::Div { a, b, .. } | MOp::FAdd { a, b, .. } | MOp::FSub { a, b, .. }
            | MOp::FMul { a, b, .. } | MOp::FDiv { a, b, .. }
            | MOp::VecBinOp { a, b, .. } | MOp::And { a, b, .. }
            | MOp::Or { a, b, .. } | MOp::Xor { a, b, .. } | MOp::Shl { a, b, .. }
            | MOp::Sar { a, b, .. } | MOp::ShrU { a, b, .. } | MOp::ICmp { a, b, .. }
            | MOp::FCmp { a, b, .. } => vec![*a, *b],
            MOp::Convert { val, .. } => vec![*val],
            MOp::Br { cond, .. } => vec![*cond],
            MOp::Guard { cond, .. } => vec![*cond],
            MOp::Switch { disc, .. } => vec![*disc],
            MOp::Throw { val } => vec![*val],
            MOp::Ret { val } => val.map(|v| vec![v]).unwrap_or_default(),
            MOp::Call { target, args, .. } => {
                let mut v = Vec::with_capacity(args.len() + 1);
                v.push(*target);
                v.extend_from_slice(args);
                v
            }
            MOp::DirectCall { args, .. } | MOp::HelperCall { args, .. } => args.clone(),
            MOp::Deopt { values, .. } => values.clone(),
            MOp::AddrOf { obj } => vec![*obj],
            MOp::Phi { operands, .. } => operands.values().map(|(_, v)| *v).collect(),
            MOp::Gep { base, index, .. } => vec![*base, *index],
            MOp::Unbox { val, .. } => vec![*val],
            MOp::Const { .. } | MOp::Jump { .. } | MOp::Safepoint { .. } | MOp::Box { .. }
            | MOp::Trap { .. } | MOp::TryEnter { .. } | MOp::Unreachable
            | MOp::GlobalBase { .. } | MOp::Alloc { .. } => Vec::new(),
        }
    }

    // ========================================================================
    // D3: Stack Frame / Spill / Safepoints
    // ========================================================================

    /// Assign spill slots for values that are not allocated to registers.
    /// This assigns spill slots to all SSA values that are live across
    /// safepoints, calls, or have their address taken.
    pub fn assign_spill_slots(&mut self) {
        // Collect all values that need spill slots:
        // - Values live at safepoints
        // - Values used by calls (arguments, return values)
        // - Values whose address is taken (AddrOf)
        // - Values used by stores that may need to be preserved
        let mut needs_spill: BTreeMap<MValueId, MType> = BTreeMap::new();

        // Values live at safepoints (convert ValueId to MValueId)
        for sp in &self.safepoints {
            for (v, _loc) in &sp.live_values {
                let mv = MValueId(v.0);
                if let Some(inst) = self.insts.get(&MInstId(mv.0)) {
                    needs_spill.insert(mv, inst.ty);
                }
            }
            for v in &sp.live_gc_refs {
                let mv = MValueId(v.0);
                if let Some(inst) = self.insts.get(&MInstId(mv.0)) {
                    needs_spill.insert(mv, inst.ty);
                }
            }
        }

        // Values used by calls (arguments and return)
        for inst in self.insts.values() {
            if let MOp::Call { args, ret, .. } = &inst.op {
                for arg in args {
                    if let Some(def_inst) = self.insts.get(&MInstId(arg.0)) {
                        needs_spill.insert(*arg, def_inst.ty);
                    }
                }
                if *ret != MType::Void {
                    // Return value will be defined by the call itself
                    needs_spill.insert(MValueId(inst.id.0), *ret);
                }
            }
            // Values whose address is taken
            if let MOp::AddrOf { obj } = &inst.op {
                if let Some(def_inst) = self.insts.get(&MInstId(obj.0)) {
                    needs_spill.insert(*obj, def_inst.ty);
                }
            }
        }

        // Assign spill slots in deterministic order (by MValueId)
        let mut slot_id = 0;
        for (v, ty) in needs_spill {
            let slot = SpillSlot::new(slot_id, ty);
            self.spill_slots.push(slot);
            slot_id += 1;
        }
    }

    /// Emit safepoints at every call, allocation, loop poll, and deopt point.
    /// This populates the `safepoints` vector with live GC refs and live values.
    pub fn emit_safepoints(&mut self) {
        let mut safepoint_id = 0u64;

        // For each block, find instructions that need safepoints
        for (block_id, inst_ids) in &self.blocks {
            for (idx, &inst_id) in inst_ids.iter().enumerate() {
                let inst = self.insts.get(&inst_id).unwrap();
                let needs_safepoint = matches!(
                    &inst.op,
                    MOp::Call { .. } | MOp::Trap { .. } | MOp::Deopt { .. } | MOp::Guard { .. }
                ) || (matches!(&inst.op, MOp::Safepoint { .. }) && idx + 1 < inst_ids.len());

                // Also add safepoint at loop backedges (Jump to a predecessor)
                let is_loop_backedge = matches!(&inst.op, MOp::Jump { target } if self.is_backedge(*block_id, *target));

                if needs_safepoint || is_loop_backedge {
                    // Compute live values at this point (simplified: all values defined before this point in the block)
                    let mut live_values = Vec::new();
                    let mut live_gc_refs = Vec::new();

                    // Values defined earlier in this block
                    for &prev_id in inst_ids.iter().take(idx) {
                        let prev_inst = self.insts.get(&prev_id).unwrap();
                        if let Some(def) = self.defs(prev_id).first() {
                            let loc = if self.spill_slots.iter().any(|s| s.mtype == prev_inst.ty) {
                                MachineLoc::stack(-(slot_offset_for_type(prev_inst.ty) as i32))
                            } else {
                                MachineLoc::reg(prev_inst.ty.reg_class())
                            };
                            // Convert MValueId to ValueId for PC-SSA compatibility
                            live_values.push((ValueId(def.0), loc));
                            // GC refs are pointer-typed values
                            if prev_inst.ty == MType::Ptr {
                                live_gc_refs.push(ValueId(def.0));
                            }
                        }
                    }

                    // Parameters are also live
                    for (param_v, param_ty) in &self.params {
                        let loc = MachineLoc::reg(param_ty.reg_class());
                        live_values.push((ValueId(param_v.0), loc));
                        if *param_ty == MType::Ptr {
                            live_gc_refs.push(ValueId(param_v.0));
                        }
                    }

                    self.safepoints.push(Safepoint {
                        inst_id: InstId(inst_id.0),
                        live_gc_refs,
                        live_values,
                    });
                    safepoint_id += 1;
                }
            }
        }
    }

    /// Check if a jump target is a backedge (loop).
    fn is_backedge(&self, from: MBlockId, to: MBlockId) -> bool {
        // Simplified: a backedge is a jump to a block with a lower ID
        // In a real implementation, this would use dominator analysis
        to.0 < from.0
    }

    /// Emit machine locations for all live values at each safepoint.
    /// This performs a simplified register allocation to assign each live value
    /// to either a register or a stack slot, based on spill slot assignments.
    /// Returns a map from ValueId to MachineLoc for all values live at safepoints.
    pub fn emit_machine_locations(&self) -> HashMap<ValueId, MachineLoc> {
        let mut locations = HashMap::new();
        
        // Build a map of which values have spill slots assigned
        let mut spill_slot_map: HashMap<MValueId, u32> = HashMap::new();
        for (idx, slot) in self.spill_slots.iter().enumerate() {
            // In a real implementation, this mapping would come from register allocation
            // For now, we map spill slots to values by type matching
        }
        
        // For each safepoint, assign locations to live values
        for sp in &self.safepoints {
            for (value_id, _existing_loc) in &sp.live_values {
                let mvalue_id = MValueId(value_id.0);
                
                // Determine if this value has a spill slot
                let has_spill_slot = self.spill_slots.iter().any(|s| {
                    // Check if there's an instruction defining this value with matching type
                    if let Some(inst) = self.insts.get(&MInstId(mvalue_id.0)) {
                        s.mtype == inst.ty
                    } else {
                        false
                    }
                });
                
                let loc = if has_spill_slot {
                    // Assign to stack slot (negative offset from frame base)
                    let slot_idx = self.spill_slots.iter()
                        .position(|s| {
                            if let Some(inst) = self.insts.get(&MInstId(mvalue_id.0)) {
                                s.mtype == inst.ty
                            } else {
                                false
                            }
                        })
                        .unwrap_or(0);
                    let offset = -((slot_idx as i32 + 1) * 8); // 8 bytes per slot, negative = below FP
                    MachineLoc::stack(offset)
                } else {
                    // Assign to register based on type
                    let reg_class = if let Some(inst) = self.insts.get(&MInstId(mvalue_id.0)) {
                        inst.ty.reg_class()
                    } else {
                        RegClass::Gpr
                    };
                    MachineLoc::reg(reg_class)
                };
                
                locations.insert(*value_id, loc);
            }
            
            // Also handle GC refs
            for value_id in &sp.live_gc_refs {
                if !locations.contains_key(value_id) {
                    let mvalue_id = MValueId(value_id.0);
                    let reg_class = if let Some(inst) = self.insts.get(&MInstId(mvalue_id.0)) {
                        inst.ty.reg_class()
                    } else {
                        RegClass::Gpr
                    };
                    locations.insert(*value_id, MachineLoc::reg(reg_class));
                }
            }
        }
        
        // Also handle parameters (always live at function entry)
        for (param_v, param_ty) in &self.params {
            let value_id = ValueId(param_v.0);
            if !locations.contains_key(&value_id) {
                locations.insert(value_id, MachineLoc::reg(param_ty.reg_class()));
            }
        }
        
        locations
    }

    // ========================================================================
    // D4: Continuation Links / Unwind Metadata
    // ========================================================================

    /// Build unwind information for this function.
    pub fn build_unwind_info(&self, func_id: FuncId) -> UnwindInfo {
        let mut spill_map = HashMap::new();
        let mut gc_ref_offsets = Vec::new();
        let mut frame_size = 0u32;

        // Calculate frame layout:
        // 1. Incoming arguments (registers + stack)
        // 2. Spill slots
        // 3. Callee-saved registers
        // 4. GC refs at known offsets

        // Spill slots layout
        for (idx, slot) in self.spill_slots.iter().enumerate() {
            let offset = frame_size;
            frame_size = (frame_size + slot.alignment - 1) & !(slot.alignment - 1);
            frame_size += slot.size;
            // Map the value to its spill slot offset
            // We need to find which value corresponds to this slot
            // For now, use a simple mapping based on slot_id
            // In reality, this would come from register allocation
        }

        // GC ref offsets (pointers in the frame)
        for sp in &self.safepoints {
            for v in &sp.live_gc_refs {
                // Find the spill slot for this value
                if let Some(slot) = self.spill_slots.iter().find(|s| s.mtype == MType::Ptr) {
                    let offset = frame_size; // simplified
                    gc_ref_offsets.push(offset);
                }
            }
        }

        // Add callee-saved area (simplified: 16 bytes for 2 GPRs)
        frame_size = (frame_size + 15) & !15;
        frame_size += 16;

        UnwindInfo {
            func_id,
            frame_size,
            spill_map,
            gc_ref_offsets,
            continuation_links: self.continuation_links.clone(),
        }
    }

    // ========================================================================
    // D5: Relocations
    // ========================================================================

    /// Collect relocations for code emission.
    ///
    /// Delegates to [`crate::backend::mssa::reloc::collect_relocations`], which
    /// is the single source of truth for both the table and the D5 coverage
    /// rule [`crate::backend::mssa::reloc::validate_relocs`] checks it against.
    /// The copy that used to live here had no arm for `DirectCall` or
    /// `HelperCall`, so a call to a companion function carried no relocation
    /// at all and the loader had nothing to patch.
    pub fn collect_relocations(&self) -> Vec<Relocation> {
        crate::backend::mssa::reloc::collect_relocations(self)
    }

    /// Estimate instruction size in bytes for relocation offset calculation.
    ///
    /// Delegates to [`crate::backend::mssa::reloc`]'s table so the two can never
    /// drift again: this copy and the one the relocation offsets are derived from
    /// used to disagree on `FAdd`/`FSub`/`FMul`/`FDiv`, `DirectCall`/`HelperCall`
    /// and `Gep`, which meant an offset one function produced meant nothing to
    /// the other.
    fn estimate_inst_size(op: &MOp) -> u32 {
        crate::backend::mssa::reloc::estimate_inst_size(op)
    }
}

/// Helper to get stack offset for a type (simplified).
fn slot_offset_for_type(ty: MType) -> u32 {
    (ty.size_bits() / 8).max(8)
}

// ---------------------------------------------------------------------------
// D2: PC-SSA → MSSA builder
// ---------------------------------------------------------------------------

/// Map a PC-SSA `ValueId` to its machine `MValueId`. Unknown IDs fall back to
/// the identity mapping `MValueId(v.0)` — total, never panics.
fn mv(vmap: &BTreeMap<ValueId, MValueId>, v: ValueId) -> MValueId {
    vmap.get(&v).copied().unwrap_or(MValueId(v.0))
}

/// Minimal read-only view of a PC-SSA function. The Phase-4 pcssa side
/// (`SsaBuilder` over `Cfg`) will produce this from its CFG + φ arena +
/// `ValueDefinition` registry; until then it is constructed directly (tests).
/// All maps are `BTreeMap`, so lowering is deterministic (§4 rule 7).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PcssaFunctionView {
    pub entry: BlockId,
    pub ret_ty: MType,
    /// block → ordinary (non-φ) instruction IDs, in order.
    pub blocks: BTreeMap<BlockId, Vec<InstId>>,
    pub insts: BTreeMap<InstId, PcssaInst>,
    /// block → φ-nodes (lowered before the block's instructions).
    pub phis: BTreeMap<BlockId, Vec<Phi>>,
    pub terminators: BTreeMap<BlockId, Terminator>,
    /// CORRECTION-C registry: every `ValueId` → its single definition kind.
    pub value_defs: BTreeMap<ValueId, ValueDefinition>,
    /// Function parameters as (ValueId, machine type), in order.
    pub params: Vec<(ValueId, MType)>,
    /// Constant-pool payloads for `ValueDefinition::Constant`.
    pub constants: BTreeMap<ConstantId, (MType, ConstImm)>,
    /// CFG edges: EdgeId → (source BlockId, target BlockId). Used to give
    /// each φ operand its source block for backend lowering.
    pub edges: BTreeMap<crate::ir::pcssa::EdgeId, (BlockId, BlockId)>,
}

// ============================================================================
// Multi-function images: companion side-channel
// ============================================================================

thread_local! {
    /// Companion views of the native image being lowered right now.
    ///
    /// A multi-function AOT image is registered under ONE entry `func_id`, and
    /// [`MssaBuilder::lower_function`] lowers exactly one `PcssaFunctionView`
    /// per call — the signature the dispatcher uses. The companions therefore
    /// travel beside the view rather than inside it: the admission bridge
    /// publishes them immediately before asking the dispatcher to compile,
    /// and the first `lower_function` consumes them.
    ///
    /// Consuming (not reading) is what makes this safe: the slot is empty
    /// again afterwards, so a single-function compile sees no companions, a
    /// companion's own recursive lowering sees none either (they are handed
    /// down explicitly), and no state outlives a compilation.
    static IMAGE_COMPANIONS: std::cell::RefCell<Vec<(u32, PcssaFunctionView)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Publish the companion views that travel with the next lowered function.
///
/// Called by the admission bridge right before the dispatcher compiles the
/// entry view. Publishing replaces anything left over, so a stale list can
/// never be mistaken for this image's.
pub fn set_image_companions(companions: Vec<(u32, PcssaFunctionView)>) {
    IMAGE_COMPANIONS.with(|c| *c.borrow_mut() = companions);
}

/// Consume the published companion views. Empty when none were published.
fn take_image_companions() -> Vec<(u32, PcssaFunctionView)> {
    IMAGE_COMPANIONS.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

/// One PC-SSA instruction as seen by the D2 builder.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PcssaInst {
    pub id: InstId,
    pub op: PcssaOp,
    /// Result machine type (`I8` for comparisons).
    pub ty: MType,
}

/// PC-SSA instruction payload consumed by [`MssaBuilder`]. Semantic
/// (JS-level) ops the machine IR does not model yet arrive as
/// `Other` and lower to the `Box` boundary.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum PcssaOp {
    Bin { op: BinOp, ty: MType, a: ValueId, b: ValueId },
    FDiv { a: ValueId, b: ValueId },
    Shift { op: ShiftOp, ty: MType, a: ValueId, b: ValueId },
    ICmp { op: CmpOp, ty: MType, a: ValueId, b: ValueId },
    FCmp { op: FCmpOp, a: ValueId, b: ValueId },
    Convert { from: MType, to: MType, val: ValueId, js_to_int32: bool },
    RawLoad { ty: MType, addr: ValueId, offset: i64 },
    RawStore { ty: MType, addr: ValueId, offset: i64, val: ValueId },
    /// `base + index` in units of `ty` (GEP). The address of element `index`
    /// of a buffer whose base is `base`.
    Gep { ty: MType, base: ValueId, index: ValueId },
    /// Stack allocation of `count` elements of `ty`; result type is `Ptr`.
    Alloc { ty: MType, count: u32 },
    /// Agent E / D2: canonical GC object allocation. Result type is `Ptr`
    /// (a root handle in the wire ABI, never a bare pointer). The op carries
    /// a `gc_alloc` effect: an allocation IS a safepoint, so a collection
    /// may run at it, every raw pointer held across it is invalidated, and
    /// it may throw. It lowers to the canonical runtime helper
    /// (`RuntimeHelper::AllocObject`, symbol `jx_rt_alloc_object`), which
    /// allocates in the ONE physical owner. See [`crate::backend::mssa::native_gc`].
    /// Both operands are PC-SSA values (the producer materializes the shape
    /// id and the field count as constants), because the machine helper ABI
    /// takes machine words only.
    GcAllocObject { shape: ValueId, field_count: ValueId },
    /// Agent E / blueprint B5: reference store WITH its write barrier. The
    /// barrier is part of the store's semantics (remembered-set insert for
    /// old→young, SATB enqueue while marking), so it is an IR op rather than
    /// an optimization that may be silently elided. Elision requires a
    /// verified proof and is re-checked, never assumed. Lowers to
    /// `RuntimeHelper::StoreRootReference` (`jx_rt_store_root_reference`).
    /// All three operands are PC-SSA values: the machine helper ABI takes
    /// machine words only.
    GcWriteBarrier { obj: ValueId, field: ValueId, val: ValueId },
    /// Agent E / blueprint B4: explicit GC safepoint naming its exact root
    /// set. Every value in `roots` must have a verifiable machine location
    /// (frame pointer + spill slot + token) published by the compiled
    /// activation; a root without one refuses the safepoint. Lowers to
    /// [`MOp::Safepoint`].
    GcSafepoint { id: u64, roots: Vec<ValueId> },
    Call { target: ValueId, args: Vec<ValueId>, ret: MType },
    /// Direct call to another admitted function of the same image, named by
    /// dispatch-table `func_id`. Produced only when the callee is a proven
    /// `FuncAddr` of an admitted function with a matching scalar ABI.
    DirectCall { func: u32, args: Vec<ValueId>, ret: MType },
    /// Generic runtime-helper call for an operation the bridge cannot prove.
    /// `helper` is the reserved dispatch id; the shared runtime owns the
    /// semantics (C6 §3). An unresolved symbol declines the whole compile.
    HelperCall { helper: u32, args: Vec<ValueId>, ret: MType },
    Guard { cond: ValueId, trap: u64 },
    Trap { trap_id: u64 },
    /// Semantic/unmapped op → `Box`/`Unbox` boundary fallback (never panics).
    Other { tag: u32, operands: Vec<ValueId> },
}

/// D2 builder: lowers a [`PcssaFunctionView`] to an [`MFunction`].
///
/// Conventions:
/// - Ordinary instructions keep their numeric identity: `MInstId(i.0)` for
///   PC-SSA `InstId(i)`, so the def of `MInstId(n)` is `MValueId(n)`.
/// - φ-nodes, constants, entry definitions and terminators get fresh
///   `MInstId`s from a single counter starting above every instruction ID,
///   so no ID space collides. A φ result (`InternalDefinition` on the PC-SSA
///   side) is re-pointed at the machine def `MValueId(phi_inst.0)`.
/// - Parameters become `MFunction::params`; constants and entry definitions
///   become `Const` ops in the entry block; internal definitions get a bare
///   `MValueId` (only reachable on unreachable paths).
/// - Unknown instructions lower to `MOp::Box` (boundary fallback) and
///   unknown `ValueId`s to the identity mapping — the builder is total and
///   never panics.
pub struct MssaBuilder;

impl MssaBuilder {
    /// Lower one PC-SSA function view into JX-MSSA.
    ///
    /// A multi-function image's companion views are consumed from the
    /// side-channel published by [`set_image_companions`] and lowered into
    /// the same [`MFunction`], so the backend can lay the whole image out in
    /// one module and resolve cross-function direct calls internally. The
    /// single-function fast path publishes nothing and lowers exactly one
    /// body.
    pub fn lower_function(view: &PcssaFunctionView) -> MFunction {
        let companions = take_image_companions();
        Self::lower_image(view, &companions)
    }

    /// Lower `view` plus `companions` into one machine function.
    fn lower_image(view: &PcssaFunctionView, companions: &[(u32, PcssaFunctionView)]) -> MFunction {
        // Value map: PC-SSA ValueId → machine MValueId. Instruction results
        // keep the identity mapping MValueId(inst.0).
        let mut vmap: BTreeMap<ValueId, MValueId> = BTreeMap::new();
        let mut inst_result: BTreeMap<InstId, ValueId> = BTreeMap::new();
        for (&v, def) in &view.value_defs {
            if let ValueDefinition::Instruction(i) = def {
                inst_result.insert(*i, v);
                vmap.insert(v, MValueId(i.0));
            }
        }
        // One counter for every non-instruction ID (value-space and
        // inst-space extras alike), starting above all instruction IDs.
        let max_inst = view.insts.keys().next_back().map_or(0, |k| k.0);
        let mut next_extra = max_inst + 1;

        let mut f = MFunction {
            blocks: BTreeMap::new(),
            insts: BTreeMap::new(),
            phis: BTreeMap::new(),
            entry: MBlockId(0),
            params: Vec::new(),
            ret_ty: view.ret_ty,
            spill_slots: Vec::new(),
            safepoints: Vec::new(),
            continuation_links: Vec::new(),
            relocations: Vec::new(),
            companions: Vec::new(),
        };
        let mut block_map: BTreeMap<BlockId, MBlockId> = BTreeMap::new();
        for &bid in view.blocks.keys() {
            let mb = f.add_block();
            block_map.insert(bid, mb);
        }
        let entry = block_map.get(&view.entry).copied().unwrap_or(MBlockId(0));
        f.entry = entry;

        // Pre-pass: non-instruction definitions. Parameters → MFunction
        // params; constants and entry definitions → `Const` in the entry
        // block (entry defs are `undefined`/TDZ → boxed `Undef`); internal
        // definitions → a bare MValueId.
        for &(v, ty) in &view.params {
            let id = MValueId(next_extra);
            next_extra += 1;
            vmap.insert(v, id);
            f.params.push((id, ty));
        }
        for (&v, def) in &view.value_defs {
            match def {
                ValueDefinition::Parameter(_) | ValueDefinition::InternalDefinition(_) => {
                    if !vmap.contains_key(&v) {
                        let id = MValueId(next_extra);
                        next_extra += 1;
                        vmap.insert(v, id);
                    }
                }
                ValueDefinition::Constant(cid) => {
                    let (ty, imm) = view
                        .constants
                        .get(cid)
                        .copied()
                        .unwrap_or((MType::Ptr, ConstImm::Undef));
                    let id = MInstId(next_extra);
                    next_extra += 1;
                    f.add_inst_at(entry, id, MOp::Const { ty, imm }, ty);
                    vmap.insert(v, MValueId(id.0));
                }
                ValueDefinition::EntryDefinition(_) => {
                    let id = MInstId(next_extra);
                    next_extra += 1;
                    f.add_inst_at(
                        entry,
                        id,
                        MOp::Const { ty: MType::Ptr, imm: ConstImm::Undef },
                        MType::Ptr,
                    );
                    vmap.insert(v, MValueId(id.0));
                }
                ValueDefinition::Instruction(_) => {}
            }
        }

        // Pass 1: all φ-nodes first, so every φ result is mapped before any
        // use (block IDs do not imply dominance order).
        //
        // Two sub-passes. 1a allocates an id for every φ result and publishes
        // it in `vmap`; 1b builds the φ instructions. Resolving operands in
        // the same pass that publishes results is not enough: a φ operand can
        // itself be another block's φ result (a value that crosses a chain of
        // merges, e.g. a loop counter feeding a merge after the loop), and
        // that result would still be bound to its stale pre-pass
        // `InternalDefinition` id — producing an LLVM φ with a missing
        // incoming value and a failed function verification.
        let mut pending_phis: Vec<(MBlockId, &Phi, MInstId)> = Vec::new();
        for (&bid, phis) in &view.phis {
            let mb = block_map.get(&bid).copied().unwrap_or(MBlockId(0));
            for phi in phis {
                let id = MInstId(next_extra);
                next_extra += 1;
                vmap.insert(phi.result, MValueId(id.0));
                pending_phis.push((mb, phi, id));
            }
        }
        for (mb, phi, id) in pending_phis {
            let mut operands = BTreeMap::new();
            for (&edge, &v) in &phi.operands {
                // Resolve the edge's source block via the view's edge table.
                let src = view
                    .edges
                    .get(&edge)
                    .map(|(s, _)| *s)
                    .unwrap_or(view.entry);
                let src_mb = block_map.get(&src).copied().unwrap_or(MBlockId(0));
                operands.insert(edge, (src_mb, mv(&vmap, v)));
            }
            // The φ's machine type comes from its result's
            // `Instruction` definition in the view (the φ placeholder
            // instruction, which is never in any block list). Reading
            // it here keeps a non-pointer φ (integer/float merge)
            // from being typed as `Ptr`, which the LLVM backend would
            // then reject when lowering the incoming values.
            let phi_ty = view
                .value_defs
                .get(&phi.result)
                .and_then(|d| match d {
                    ValueDefinition::Instruction(i) => view.insts.get(i).map(|inst| inst.ty),
                    _ => None,
                })
                .unwrap_or(MType::Ptr);
            f.add_inst_at(mb, id, MOp::Phi { block: mb, operands }, phi_ty);
        }

        // Pass 2: ordinary instructions (identity MInstId) + terminators.
        for (&bid, inst_ids) in &view.blocks {
            let mb = block_map.get(&bid).copied().unwrap_or(MBlockId(0));
            for &iid in inst_ids {
                let Some(inst) = view.insts.get(&iid) else { continue };
                let (op, ty) = Self::lower_inst(inst, &vmap, &inst_result);
                f.add_inst_at(mb, MInstId(iid.0), op, ty);
            }
            if let Some(term) = view.terminators.get(&bid) {
                let op = Self::lower_terminator(term, &block_map, &vmap);
                let id = MInstId(next_extra);
                next_extra += 1;
                f.add_inst_at(mb, id, op, MType::Void);
            }
        }
        // Companions: each is lowered independently (its own ID space) and
        // travels with the image so cross-function direct calls resolve
        // inside one LLVM module. A companion that fails to lower is dropped
        // rather than poisoning the entry function — the entry's own
        // admission already proved every call target it names.
        for (fid, cview) in companions {
            let cmf = Self::lower_image(cview, &[]);
            f.companions.push((*fid, cmf));
        }
        f
    }

    fn lower_inst(
        inst: &PcssaInst,
        vmap: &BTreeMap<ValueId, MValueId>,
        inst_result: &BTreeMap<InstId, ValueId>,
    ) -> (MOp, MType) {
        match &inst.op {
            PcssaOp::Bin { op, ty, a, b } => {
                let (a, b) = (mv(vmap, *a), mv(vmap, *b));
                // Arithmetic on float-typed values lowers to the float MOps;
                // bitwise/shift ops are integer-only (a float operand there
                // is a lowering bug upstream, kept as the int op for the
                // verifier to reject).
                let is_float = matches!(ty, MType::F32 | MType::F64);
                let mop = match (op, is_float) {
                    (BinOp::Add, true) => MOp::FAdd { ty: *ty, a, b },
                    (BinOp::Sub, true) => MOp::FSub { ty: *ty, a, b },
                    (BinOp::Mul, true) => MOp::FMul { ty: *ty, a, b },
                    (BinOp::Add, false) => MOp::Add { ty: *ty, a, b },
                    (BinOp::Sub, false) => MOp::Sub { ty: *ty, a, b },
                    (BinOp::Mul, false) => MOp::Mul { ty: *ty, a, b },
                    (BinOp::And, _) => MOp::And { ty: *ty, a, b },
                    (BinOp::Or, _) => MOp::Or { ty: *ty, a, b },
                    (BinOp::Xor, _) => MOp::Xor { ty: *ty, a, b },
                    (BinOp::Shl, _) => MOp::Shl { ty: *ty, a, b },
                    // scalar BinOp::Shr is the logical shift (module doc)
                    (BinOp::Shr, _) => MOp::ShrU { ty: *ty, a, b },
                };
                (mop, *ty)
            }
            PcssaOp::FDiv {a,b} => (MOp::FDiv{ty:MType::F64,a:mv(vmap,*a),b:mv(vmap,*b)},MType::F64),
            PcssaOp::Shift { op, ty, a, b } => {
                let (a, b) = (mv(vmap, *a), mv(vmap, *b));
                let mop = match op {
                    ShiftOp::Shl => MOp::Shl { ty: *ty, a, b },
                    ShiftOp::Sar => MOp::Sar { ty: *ty, a, b },
                    ShiftOp::ShrU => MOp::ShrU { ty: *ty, a, b },
                };
                (mop, *ty)
            }
            PcssaOp::ICmp { op, ty, a, b } => (
                MOp::ICmp { op: *op, ty: *ty, a: mv(vmap, *a), b: mv(vmap, *b) },
                MType::I8,
            ),
            PcssaOp::FCmp { op, a, b } => (
                MOp::FCmp { op: *op, a: mv(vmap, *a), b: mv(vmap, *b) },
                MType::I8,
            ),
            PcssaOp::Convert { from, to, val, js_to_int32 } => (
                MOp::Convert {
                    from: *from,
                    to: *to,
                    val: mv(vmap, *val),
                    js_to_int32: *js_to_int32,
                },
                *to,
            ),
            PcssaOp::RawLoad { ty, addr, offset } => (
                MOp::Load { ty: *ty, addr: mv(vmap, *addr), offset: *offset },
                *ty,
            ),
            PcssaOp::RawStore { ty, addr, offset, val } => (
                MOp::Store { ty: *ty, addr: mv(vmap, *addr), offset: *offset, val: mv(vmap, *val) },
                MType::Void,
            ),
            PcssaOp::Gep { ty, base, index } => (
                MOp::Gep { ty: *ty, base: mv(vmap, *base), index: mv(vmap, *index) },
                MType::Ptr,
            ),
            PcssaOp::Alloc { ty, count } => (MOp::Alloc { ty: *ty, count: *count }, MType::Ptr),
            // Agent E / D2: the canonical allocation op lowers to the one
            // canonical runtime helper. The helper's own contract makes the
            // allocation a safepoint (`HelperEffects::THROWS_ALLOCATES`), so
            // no separate `MOp::Safepoint` is emitted here: the safepoint
            // obligation travels with the effect, and `frame.rs` reads it
            // from the helper's table row.
            PcssaOp::GcAllocObject { shape, field_count } => (
                MOp::HelperCall {
                    helper: crate::backend::metal_dispatch::runtime_helper_dispatch_id(
                        crate::backend::metal_dispatch::RuntimeHelper::AllocObject,
                    ),
                    args: vec![mv(vmap, *shape), mv(vmap, *field_count)],
                    ret: MType::Ptr,
                },
                MType::Ptr,
            ),
            // Agent E / B5: the barrier op lowers to the canonical
            // reference-store helper, which runs the write barrier on the
            // one physical owner.
            PcssaOp::GcWriteBarrier { obj, field, val } => (
                MOp::HelperCall {
                    helper: crate::backend::metal_dispatch::runtime_helper_dispatch_id(
                        crate::backend::metal_dispatch::RuntimeHelper::StoreRootReference,
                    ),
                    args: vec![mv(vmap, *obj), mv(vmap, *field), mv(vmap, *val)],
                    ret: MType::Void,
                },
                MType::Void,
            ),
            // Agent E / B4: the explicit safepoint lowers to the machine
            // safepoint; its root set is consumed by the frame/stack-map
            // analysis through the PC-SSA instruction it came from.
            PcssaOp::GcSafepoint { id, .. } => (MOp::Safepoint { id: *id }, MType::Void),
            PcssaOp::Call { target, args, ret } => (
                MOp::Call {
                    target: mv(vmap, *target),
                    args: args.iter().map(|&v| mv(vmap, v)).collect(),
                    ret: *ret,
                },
                *ret,
            ),
            PcssaOp::DirectCall { func, args, ret } => (
                MOp::DirectCall {
                    func: *func,
                    args: args.iter().map(|&v| mv(vmap, v)).collect(),
                    ret: *ret,
                },
                *ret,
            ),
            PcssaOp::HelperCall { helper, args, ret } => (
                MOp::HelperCall {
                    helper: *helper,
                    args: args.iter().map(|&v| mv(vmap, v)).collect(),
                    ret: *ret,
                },
                *ret,
            ),
            PcssaOp::Guard { cond, trap } => {
                (MOp::Guard { cond: mv(vmap, *cond), trap: *trap }, MType::Void)
            }
            PcssaOp::Trap { trap_id } => (MOp::Trap { trap_id: *trap_id }, MType::Void),
            PcssaOp::Other { .. } => {
                // Boundary fallback: the machine value of an unknown op is
                // the boxed PC-SSA value; the generic path owns it.
                let result = inst_result.get(&inst.id).copied().unwrap_or(ValueId(inst.id.0));
                (MOp::Box { val: result, ty: MType::Ptr }, MType::Ptr)
            }
        }
    }

    fn lower_terminator(
        term: &Terminator,
        block_map: &BTreeMap<BlockId, MBlockId>,
        vmap: &BTreeMap<ValueId, MValueId>,
    ) -> MOp {
        let mb = |b: BlockId| block_map.get(&b).copied().unwrap_or(MBlockId(b.0));
        match term {
            Terminator::Jump { target } => MOp::Jump { target: mb(*target) },
            Terminator::CondBranch { cond, then, r#else } => MOp::Br {
                cond: mv(vmap, *cond),
                then: mb(*then),
                els: mb(*r#else),
            },
            Terminator::Switch { disc, cases, default } => MOp::Switch {
                disc: mv(vmap, *disc),
                cases: cases.iter().map(|&(v, b)| (v, mb(b))).collect(),
                default: mb(*default),
            },
            Terminator::Return { value } => MOp::Ret { val: value.map(|v| mv(vmap, v)) },
            Terminator::Throw { value } => MOp::Throw { val: mv(vmap, *value) },
            Terminator::TryEnter { body, catch, finally } => MOp::TryEnter {
                body: mb(*body),
                catch: mb(*catch),
                finally: finally.map(|b| mb(b)),
            },
            Terminator::Unreachable => MOp::Unreachable,
        }
    }
}

// ============================================================================
// D4/D5: Continuation Links / Relocations (submodules)
// ============================================================================

pub mod continuation;
pub mod native_gc;

// ============================================================================
// D5: Relocations
// ============================================================================
//
// This module used to be orphaned: nothing declared `mod reloc`, so it was
// never compiled, its `estimate_inst_size` had drifted behind `mssa`'s, and
// its six tests never ran. It now holds the reference relocation collector
// and the independent D5 check (`validate_relocs`).

pub mod reloc;

// ============================================================================
// Producer side of the native→VM continuation transfer (BASELINE C4)
// ============================================================================

pub mod producer;

// ============================================================================
// The D3–D5 contract, in one call
// ============================================================================

/// Why an MSSA function is not admissible for native emission.
///
/// One enum over the three halves of the contract so a backend has a single
/// fail-closed gate to call and a single error type to report. Each variant
/// keeps the specific error, because "the frame is wrong" and "the relocations
/// are wrong" need different fixes and the caller must be able to tell them
/// apart without string matching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MssaContractError {
    /// D3: frame / spill / safepoint set.
    Frame(crate::backend::mssa::continuation::FrameContractError),
    /// D4: continuation links / exit state maps.
    Continuation(crate::backend::mssa::continuation::ExitVerifyError),
    /// D5: relocations.
    Relocations(crate::backend::mssa::reloc::RelocContractError),
}

impl std::fmt::Display for MssaContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MssaContractError::Frame(e) => write!(f, "frame contract: {}", e),
            MssaContractError::Continuation(e) => write!(f, "continuation contract: {}", e),
            MssaContractError::Relocations(e) => write!(f, "relocation contract: {}", e),
        }
    }
}

impl std::error::Error for MssaContractError {}

impl From<crate::backend::mssa::continuation::FrameContractError> for MssaContractError {
    fn from(e: crate::backend::mssa::continuation::FrameContractError) -> Self {
        MssaContractError::Frame(e)
    }
}

impl From<crate::backend::mssa::continuation::ExitVerifyError> for MssaContractError {
    fn from(e: crate::backend::mssa::continuation::ExitVerifyError) -> Self {
        MssaContractError::Continuation(e)
    }
}

impl From<crate::backend::mssa::reloc::RelocContractError> for MssaContractError {
    fn from(e: crate::backend::mssa::reloc::RelocContractError) -> Self {
        MssaContractError::Relocations(e)
    }
}

/// Validate the D3–D5 contract for one MSSA function.
///
/// The single gate a backend calls before it emits anything. It runs the
/// three independent checks — [`crate::backend::mssa::continuation::frame::validate_frame`],
/// [`crate::backend::mssa::continuation::validate_continuation_links`] and
/// [`crate::backend::mssa::reloc::validate_relocs`] — and refuses the function
/// on the first failure. None of the three repairs anything, so an `Err` here
/// is a decision the caller has to act on: decline the native variant and
/// keep the generic path.
///
/// `func_id` is the dispatch-table id of `mfunc` itself, used to tell a
/// legitimate self-reference from a dangling one. `table` is the C4 exit
/// state table the backend built; `layout` is the frame it built.
///
/// The three checks are deliberately independent: each re-derives what it
/// checks from the `MFunction` rather than from the others' answers, so a
/// producer that is wrong in two places at once is reported twice rather than
/// once with a confusing cause.
pub fn validate_mssa_contract(
    mfunc: &MFunction,
    func_id: FuncId,
    layout: &crate::backend::mssa::continuation::FrameLayout,
    table: &crate::backend::mssa::continuation::ExitStateTable,
    relocs: &[Relocation],
) -> Result<(), MssaContractError> {
    crate::backend::mssa::continuation::frame::validate_frame(mfunc, layout)?;
    crate::backend::mssa::continuation::validate_continuation_links(mfunc, layout, table)?;
    crate::backend::mssa::reloc::validate_relocs(mfunc, func_id, relocs)?;
    Ok(())
}

/// Build the three artifacts the D3–D5 gate reads, then validate them.
///
/// The convenience form for a caller that has an `MFunction` and nothing else:
/// a backend test, a packager admission check, or a benchmark that wants the
/// contract answer without reproducing the three construction steps. It
/// constructs exactly what a backend constructs — [`FrameLayout::new`],
/// [`build_exit_state_table`], [`MFunction::collect_relocations`] — so a
/// function that passes here is one a backend can emit, and one that fails
/// fails for the same reason it would there.
///
/// `bytecode_pc` is the PC the function's entry state resumes at; each exit
/// derives its own from the instruction that leaves native code.
pub fn validate_mssa_function(
    mfunc: &MFunction,
    func_id: FuncId,
    bytecode_pc: u64,
) -> Result<(), MssaContractError> {
    let layout = crate::backend::mssa::continuation::FrameLayout::new(mfunc);
    let table = crate::backend::mssa::continuation::build_exit_state_table(
        mfunc,
        &layout,
        bytecode_pc,
    );
    let relocs = mfunc.collect_relocations();
    validate_mssa_contract(mfunc, func_id, &layout, &table, &relocs)
}

/// What the D3–D5 gate cost, and how much work it did to earn it.
///
/// The contract is a *pre-emission* check, so it sits on the compilation
/// critical path: a gate that costs more than the code it guards is a gate
/// nobody keeps enabled. These numbers are what the BASELINE performance
/// admission gates ask for on the checking side (compilation time, and the
/// exit/guard frequency that makes a fallback expensive), measured rather
/// than asserted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MssaContractTiming {
    /// Time spent in the D3 frame / spill / safepoint check.
    pub frame: std::time::Duration,
    /// Time spent in the D4 continuation-link check.
    pub continuation: std::time::Duration,
    /// Time spent in the D5 relocation check.
    pub relocations: std::time::Duration,
    /// Wall time of the whole gate, including building the three artifacts.
    pub total: std::time::Duration,
    /// Instructions the gate walked.
    pub instructions: usize,
    /// Safepoint records the gate checked.
    pub safepoints: usize,
    /// Exit state maps the gate checked.
    pub exits: usize,
    /// Relocations the gate checked.
    pub relocations_checked: usize,
}

impl MssaContractTiming {
    /// Nanoseconds per instruction walked, as a single comparable number.
    ///
    /// Zero for an empty function, so a caller dividing by it cannot panic.
    pub fn ns_per_instruction(&self) -> u64 {
        if self.instructions == 0 {
            return 0;
        }
        self.total.as_nanos() as u64 / self.instructions as u64
    }
}

/// Run [`validate_mssa_function`] and report both the verdict and what it cost.
///
/// The timing is of the *checks*, not of the artifact construction that
/// surrounds them, so the three per-half fields are the numbers a caller
/// tuning the gate cares about; `total` is what an end-to-end admission pays.
pub fn measure_mssa_contract(
    mfunc: &MFunction,
    func_id: FuncId,
    bytecode_pc: u64,
) -> (Result<(), MssaContractError>, MssaContractTiming) {
    let start = std::time::Instant::now();
    let layout = crate::backend::mssa::continuation::FrameLayout::new(mfunc);
    let table = crate::backend::mssa::continuation::build_exit_state_table(
        mfunc,
        &layout,
        bytecode_pc,
    );
    let relocs = mfunc.collect_relocations();

    let t0 = std::time::Instant::now();
    let frame = crate::backend::mssa::continuation::frame::validate_frame(mfunc, &layout);
    let t1 = std::time::Instant::now();
    let continuation =
        crate::backend::mssa::continuation::validate_continuation_links(mfunc, &layout, &table);
    let t2 = std::time::Instant::now();
    let relocations =
        crate::backend::mssa::reloc::validate_relocs(mfunc, func_id, &relocs);
    let t3 = std::time::Instant::now();

    let verdict = match (frame, continuation, relocations) {
        (Ok(()), Ok(()), Ok(())) => Ok(()),
        (Err(e), _, _) => Err(MssaContractError::Frame(e)),
        (Ok(()), Err(e), _) => Err(MssaContractError::Continuation(e)),
        (Ok(()), Ok(()), Err(e)) => Err(MssaContractError::Relocations(e)),
    };

    let timing = MssaContractTiming {
        frame: t1 - t0,
        continuation: t2 - t1,
        relocations: t3 - t2,
        total: t3 - start,
        instructions: mfunc.insts.len(),
        safepoints: layout.safepoints.len(),
        exits: table.exits.len(),
        relocations_checked: relocs.len(),
    };
    (verdict, timing)
}

// ============================================================================
// Executable transfer proof: actual compiled Metal -> JX-VM continuation
// ============================================================================

#[cfg(feature = "llvm-backend")]
pub mod transfer_proof;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::ids::{EdgeId, EntryDefId, InternalDefId, ParamId, PhiId};
    use crate::ir::pcssa::PhiState;

    #[test]
    fn mtype_sizes_floats_vectors_lanes() {
        assert_eq!(MType::I8.size_bits(), 8);
        assert_eq!(MType::I16.size_bits(), 16);
        assert_eq!(MType::I32.size_bits(), 32);
        assert_eq!(MType::I64.size_bits(), 64);
        assert_eq!(MType::F32.size_bits(), 32);
        assert_eq!(MType::F64.size_bits(), 64);
        assert_eq!(MType::Ptr.size_bits(), 64);
        assert_eq!(MType::V128.size_bits(), 128); // 16 bytes
        assert_eq!(MType::V256.size_bits(), 256); // 32 bytes
        assert_eq!(MType::V512.size_bits(), 512); // 64 bytes
        assert_eq!(MType::Void.size_bits(), 0);

        assert!(MType::F32.is_float() && MType::F64.is_float());
        assert!(!MType::I64.is_float() && !MType::V128.is_float() && !MType::Void.is_float());

        assert!(MType::V128.is_vector() && MType::V256.is_vector() && MType::V512.is_vector());
        assert!(!MType::F64.is_vector() && !MType::Ptr.is_vector());

        // V128 = 16 bytes = 4 x F32 lanes, etc.
        assert_eq!(MType::V128.lanes(), 4);
        assert_eq!(MType::V256.lanes(), 8);
        assert_eq!(MType::V512.lanes(), 16);
        assert_eq!(MType::F64.lanes(), 1);
        assert_eq!(MType::I32.lanes(), 1);
        assert_eq!(MType::Void.lanes(), 0);

        assert_eq!(MType::I64.reg_class(), RegClass::Gpr);
        assert_eq!(MType::Ptr.reg_class(), RegClass::Gpr);
        assert_eq!(MType::F64.reg_class(), RegClass::Fpr);
        assert_eq!(MType::V256.reg_class(), RegClass::Vec);
        assert_eq!(MType::Void.reg_class(), RegClass::Stack);
    }

    /// Build a small function exercising every structural feature and check
    /// the block/inst/phi tables plus defs/uses per instruction.
    #[test]
    fn mfunction_build_blocks_insts_phis_defs_uses() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        assert_eq!(entry, MBlockId(0));

        let b1 = f.add_block();
        let b2 = f.add_block();
        assert_eq!(b1, MBlockId(1));
        assert_eq!(b2, MBlockId(2));

        f.params.push((MValueId(100), MType::Ptr));
        f.params.push((MValueId(101), MType::F64));

        // entry: load, add, store, br
        let l = f.add_inst(entry, MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 }, MType::F64);
        let a = f.add_inst(entry, MOp::Add { ty: MType::F64, a: MValueId(l.0), b: MValueId(101) }, MType::F64);
        let s = f.add_inst(entry, MOp::Store { ty: MType::F64, addr: MValueId(100), offset: 8, val: MValueId(a.0) }, MType::Void);
        let br = f.add_inst(entry, MOp::Br { cond: MValueId(a.0), then: b1, els: b2 }, MType::Void);

        // b1: phi + ret
        let mut operands = BTreeMap::new();
        operands.insert(EdgeId(0), (entry, MValueId(a.0)));
        operands.insert(EdgeId(1), (b2, MValueId(101)));
        let phi = f.add_inst(b1, MOp::Phi { block: b1, operands }, MType::F64);
        let ret = f.add_inst(b1, MOp::Ret { val: Some(MValueId(phi.0)) }, MType::I64);

        // b2: safepoint + jump
        let sp = f.add_inst(b2, MOp::Safepoint { id: 7 }, MType::Void);
        let j = f.add_inst(b2, MOp::Jump { target: b1 }, MType::Void);

        // block tables
        assert_eq!(f.blocks[&entry], vec![l, a, s, br]);
        assert_eq!(f.blocks[&b1], vec![phi, ret]);
        assert_eq!(f.blocks[&b2], vec![sp, j]);
        assert_eq!(f.phis[&b1], vec![phi]);
        assert!(f.phis[&entry].is_empty());

        // defs: defining ops produce MValueId(inst.0); side-effecting ops none
        assert_eq!(f.defs(l), vec![MValueId(l.0)]);
        assert_eq!(f.defs(a), vec![MValueId(a.0)]);
        assert_eq!(f.defs(s), Vec::<MValueId>::new());
        assert_eq!(f.defs(br), Vec::<MValueId>::new());
        assert_eq!(f.defs(phi), vec![MValueId(phi.0)]);
        assert_eq!(f.defs(ret), Vec::<MValueId>::new());
        assert_eq!(f.defs(sp), Vec::<MValueId>::new());
        assert_eq!(f.defs(j), Vec::<MValueId>::new());

        // uses
        assert_eq!(f.uses(l), vec![MValueId(100)]);
        assert_eq!(f.uses(a), vec![MValueId(l.0), MValueId(101)]);
        assert_eq!(f.uses(s), vec![MValueId(100), MValueId(a.0)]);
        assert_eq!(f.uses(br), vec![MValueId(a.0)]);
        assert_eq!(f.uses(phi), vec![MValueId(a.0), MValueId(101)]); // EdgeId order
        assert_eq!(f.uses(ret), vec![MValueId(phi.0)]);
        assert_eq!(f.uses(sp), Vec::<MValueId>::new());
        assert_eq!(f.uses(j), Vec::<MValueId>::new());

        // unknown id: empty, no panic
        assert_eq!(f.defs(MInstId(999)), Vec::<MValueId>::new());
        assert_eq!(f.uses(MInstId(999)), Vec::<MValueId>::new());
    }

    /// Regression: a φ operand that is *another block's* φ result must
    /// resolve to that φ's machine definition.
    ///
    /// `MssaBuilder::lower_function` Pass 1 is split into 1a (allocate an id
    /// for every φ result and publish it in the value map) and 1b (build the
    /// φ instructions with fully resolved operands). With a single combined
    /// pass, a lower-numbered block's φ taking an operand from a
    /// higher-numbered block's φ — a value crossing a chain of merges, e.g.
    /// a loop counter feeding a post-loop merge — resolved against the stale
    /// pre-pass `InternalDefinition` id, producing an LLVM φ with a missing
    /// incoming value and a failed function verification.
    ///
    /// Shape (a loop whose header φ is fed from the loop's own exit merge):
    /// ```text
    ///   0: const 0              jump 1
    ///   1: φ i0 = (0 -> c0, 3 -> m)   ; header
    ///      t = icmp lt i0, c1
    ///      br t then 2 else 4
    ///   2: n = add i0, c1       jump 3
    ///   3: φ m = (1 -> i0, 2 -> n)    ; exit merge
    ///      jump 1
    ///   4: return m
    /// ```
    #[test]
    fn lower_function_phi_chain_resolves_cross_block_phi_operands() {
        let phi = |id: PhiId, result: ValueId, block: BlockId, operands: BTreeMap<EdgeId, ValueId>| Phi {
            id,
            result,
            operands,
            state: PhiState::Completed,
            block,
        };
        let mut ops_hdr = BTreeMap::new();
        ops_hdr.insert(EdgeId(0), ValueId(10)); // entry -> header: const 0
        ops_hdr.insert(EdgeId(4), ValueId(40)); // merge -> header: the merge's φ
        let mut ops_mrg = BTreeMap::new();
        ops_mrg.insert(EdgeId(2), ValueId(20)); // header -> merge: the header φ
        ops_mrg.insert(EdgeId(3), ValueId(13)); // body -> merge: the add

        let view = PcssaFunctionView {
            entry: BlockId(0),
            ret_ty: MType::I64,
            blocks: [
                (BlockId(0), vec![]),
                (BlockId(1), vec![InstId(11)]),
                (BlockId(2), vec![InstId(13)]),
                (BlockId(3), vec![]),
                (BlockId(4), vec![]),
            ]
            .into_iter()
            .collect(),
            insts: [
                // The header compare: `icmp lt i0, c1`, result typed I8.
                (
                    InstId(11),
                    PcssaInst {
                        id: InstId(11),
                        op: PcssaOp::ICmp {
                            op: CmpOp::Lt,
                            ty: MType::I64,
                            a: ValueId(20),
                            b: ValueId(12),
                        },
                        ty: MType::I8,
                    },
                ),
                // The body add: `n = i0 + c1`.
                (
                    InstId(13),
                    PcssaInst {
                        id: InstId(13),
                        op: PcssaOp::Bin {
                            op: BinOp::Add,
                            ty: MType::I64,
                            a: ValueId(20),
                            b: ValueId(12),
                        },
                        ty: MType::I64,
                    },
                ),
                // φ placeholder instructions: never in any block list; they
                // exist so each φ result carries its real machine type
                // through `PcssaFunctionView::insts`.
                (
                    InstId(20),
                    PcssaInst {
                        id: InstId(20),
                        op: PcssaOp::Other {
                            tag: 0,
                            operands: vec![],
                        },
                        ty: MType::I64,
                    },
                ),
                (
                    InstId(40),
                    PcssaInst {
                        id: InstId(40),
                        op: PcssaOp::Other {
                            tag: 0,
                            operands: vec![],
                        },
                        ty: MType::I64,
                    },
                ),
            ]
            .into_iter()
            .collect(),
            phis: [
                (BlockId(1), vec![phi(PhiId(1), ValueId(20), BlockId(1), ops_hdr)]),
                (BlockId(3), vec![phi(PhiId(2), ValueId(40), BlockId(3), ops_mrg)]),
            ]
            .into_iter()
            .collect(),
            terminators: [
                (BlockId(0), Terminator::Jump { target: BlockId(1) }),
                (
                    BlockId(1),
                    Terminator::CondBranch {
                        cond: ValueId(11),
                        then: BlockId(2),
                        r#else: BlockId(4),
                    },
                ),
                (BlockId(2), Terminator::Jump { target: BlockId(3) }),
                (BlockId(3), Terminator::Jump { target: BlockId(1) }),
                (BlockId(4), Terminator::Return { value: Some(ValueId(40)) }),
            ]
            .into_iter()
            .collect(),
            value_defs: [
                (ValueId(10), ValueDefinition::Constant(ConstantId(1))),
                (ValueId(12), ValueDefinition::Constant(ConstantId(2))),
                (ValueId(11), ValueDefinition::Instruction(InstId(11))),
                (ValueId(13), ValueDefinition::Instruction(InstId(13))),
                (ValueId(20), ValueDefinition::Instruction(InstId(20))),
                (ValueId(40), ValueDefinition::Instruction(InstId(40))),
            ]
            .into_iter()
            .collect(),
            params: Vec::new(),
            constants: [
                (ConstantId(1), (MType::I64, ConstImm::Int(0))),
                (ConstantId(2), (MType::I64, ConstImm::Int(1))),
            ]
            .into_iter()
            .collect(),
            edges: [
                (EdgeId(0), (BlockId(0), BlockId(1))),
                (EdgeId(1), (BlockId(1), BlockId(2))),
                (EdgeId(2), (BlockId(1), BlockId(3))),
                (EdgeId(3), (BlockId(2), BlockId(3))),
                (EdgeId(4), (BlockId(3), BlockId(1))),
            ]
            .into_iter()
            .collect(),
        };

        let f = MssaBuilder::lower_function(&view);
        assert_eq!(f.entry, MBlockId(0));
        assert_eq!(f.blocks.len(), 5, "one machine block per PC-SSA block");

        let phi_hdr = f.phis[&MBlockId(1)][0];
        let phi_mrg = f.phis[&MBlockId(3)][0];

        // Both φ-nodes carry the real machine type of their result (I64),
        // not the `Ptr` fallback the LLVM backend would reject.
        assert_eq!(f.insts[&phi_hdr].ty, MType::I64);
        assert_eq!(f.insts[&phi_mrg].ty, MType::I64);

        let (hdr_ops, mrg_ops) = match (&f.insts[&phi_hdr].op, &f.insts[&phi_mrg].op) {
            (
                MOp::Phi {
                    block: b1,
                    operands: o1,
                },
                MOp::Phi {
                    block: b3,
                    operands: o3,
                },
            ) => {
                assert_eq!(*b1, MBlockId(1));
                assert_eq!(*b3, MBlockId(3));
                (o1.clone(), o3.clone())
            }
            other => panic!("expected two φ-nodes, got {other:?}"),
        };

        // The header φ's back-edge operand (edge 3 -> 1) is the exit-merge
        // φ's machine definition — the cross-block φ chain. Before the
        // 1a/1b split this was the stale pre-pass internal-definition id.
        assert_eq!(hdr_ops[&EdgeId(4)], (MBlockId(3), f.defs(phi_mrg)[0]));
        // The header φ's entry operand is the constant `0`'s machine def.
        assert_eq!(hdr_ops[&EdgeId(0)].1, f.defs(f.blocks[&MBlockId(0)][0])[0]);
        // The merge φ takes the header φ on edge 1 -> 3 ...
        assert_eq!(mrg_ops[&EdgeId(2)], (MBlockId(1), f.defs(phi_hdr)[0]));
        // ... and the body's add on edge 2 -> 3 (identity MInstId mapping).
        assert_eq!(mrg_ops[&EdgeId(3)], (MBlockId(2), MValueId(13)));

        // The body add and the header compare both consume the *header φ*
        // and the constant `1`, never a stale internal definition.
        let c1 = f.defs(f.blocks[&MBlockId(0)][1])[0];
        match &f.insts[&MInstId(13)].op {
            MOp::Add { ty, a, b } => {
                assert_eq!(*ty, MType::I64);
                assert_eq!(*a, f.defs(phi_hdr)[0]);
                assert_eq!(*b, c1);
            }
            other => panic!("expected add, got {other:?}"),
        }
        assert_eq!(f.insts[&MInstId(11)].ty, MType::I8);
        match &f.insts[&MInstId(11)].op {
            MOp::ICmp { op, ty, a, b } => {
                assert_eq!(*op, CmpOp::Lt);
                assert_eq!(*ty, MType::I64);
                assert_eq!(*a, f.defs(phi_hdr)[0]);
                assert_eq!(*b, c1);
            }
            other => panic!("expected icmp, got {other:?}"),
        }

        // Terminators: jump / conditional branch / two jumps / return.
        let last = |mb: MBlockId| f.blocks[&mb].last().copied().expect("block has instructions");
        assert!(matches!(f.insts[&last(MBlockId(0))].op, MOp::Jump { target } if target == MBlockId(1)));
        assert!(
            matches!(f.insts[&last(MBlockId(1))].op, MOp::Br { cond, then, els }
                if cond == MValueId(11) && then == MBlockId(2) && els == MBlockId(4))
        );
        assert!(matches!(f.insts[&last(MBlockId(2))].op, MOp::Jump { target } if target == MBlockId(3)));
        assert!(matches!(f.insts[&last(MBlockId(3))].op, MOp::Jump { target } if target == MBlockId(1)));
        assert!(
            matches!(f.insts[&last(MBlockId(4))].op, MOp::Ret { val: Some(v) } if v == f.defs(phi_mrg)[0])
        );

        // Deterministic: two lowerings of the same view serialize identically.
        let g = MssaBuilder::lower_function(&view);
        assert_eq!(
            bincode::serialize(&f).expect("serialize f"),
            bincode::serialize(&g).expect("serialize g"),
            "two lowerings of the same view must be identical"
        );
    }

    /// Every MOp variant is constructible and its defs/uses are exactly the
    /// expected totals.
    #[test]
    fn all_mop_variants_defs_uses_total() {
        let v = |n: u32| MValueId(n);
        let mut phi_ops = BTreeMap::new();
        phi_ops.insert(EdgeId(3), (MBlockId(0), v(9)));
        phi_ops.insert(EdgeId(1), (MBlockId(0), v(8)));

        // (op, result ty, expected defs, expected uses)
        let cases: Vec<(MOp, MType, usize, Vec<MValueId>)> = vec![
            (MOp::Load { ty: MType::I64, addr: v(1), offset: 0 }, MType::I64, 1, vec![v(1)]),
            (MOp::Store { ty: MType::I64, addr: v(1), offset: 4, val: v(2) }, MType::Void, 0, vec![v(1), v(2)]),
            (MOp::Add { ty: MType::I32, a: v(1), b: v(2) }, MType::I32, 1, vec![v(1), v(2)]),
            (MOp::Sub { ty: MType::I32, a: v(1), b: v(2) }, MType::I32, 1, vec![v(1), v(2)]),
            (MOp::Mul { ty: MType::F64, a: v(1), b: v(2) }, MType::F64, 1, vec![v(1), v(2)]),
            (MOp::Div { ty: MType::F64, a: v(1), b: v(2) }, MType::F64, 1, vec![v(1), v(2)]),
            (MOp::VecLoad { ty: MType::V128, addr: v(1), offset: 16 }, MType::V128, 1, vec![v(1)]),
            (MOp::VecStore { ty: MType::V128, addr: v(1), offset: 16, val: v(2) }, MType::Void, 0, vec![v(1), v(2)]),
            (MOp::VecBinOp { op: BinOp::Add, ty: MType::V256, a: v(1), b: v(2) }, MType::V256, 1, vec![v(1), v(2)]),
            (MOp::Br { cond: v(1), then: MBlockId(1), els: MBlockId(2) }, MType::Void, 0, vec![v(1)]),
            (MOp::Jump { target: MBlockId(1) }, MType::Void, 0, vec![]),
            (MOp::Ret { val: Some(v(1)) }, MType::I64, 0, vec![v(1)]),
            (MOp::Ret { val: None }, MType::Void, 0, vec![]),
            (MOp::Call { target: v(1), args: vec![v(2), v(3)], ret: MType::I64 }, MType::I64, 1, vec![v(1), v(2), v(3)]),
            (MOp::Call { target: v(1), args: vec![], ret: MType::Void }, MType::Void, 0, vec![v(1)]),
            (MOp::Phi { block: MBlockId(1), operands: phi_ops }, MType::I64, 1, vec![v(8), v(9)]), // EdgeId order: 1 then 3
            (MOp::Safepoint { id: 42 }, MType::Void, 0, vec![]),
            (MOp::Box { val: ValueId(5), ty: MType::Ptr }, MType::Ptr, 1, vec![]),
            (MOp::Unbox { val: v(7), src: ValueId(5) }, MType::F64, 1, vec![v(7)]),
        ];

        let mut f = MFunction::new(MType::Void);
        let b = f.add_block();
        for (op, ty, want_defs, want_uses) in cases {
            let id = f.add_inst(b, op, ty);
            assert_eq!(f.defs(id).len(), want_defs, "defs for {:?}", f.insts[&id].op);
            assert_eq!(f.uses(id), want_uses, "uses for {:?}", f.insts[&id].op);
            if want_defs == 1 {
                assert_eq!(f.defs(id), vec![MValueId(id.0)]);
            }
        }
        // 19 instructions, all in block b (entry has none)
        assert_eq!(f.insts.len(), 19);
        assert_eq!(f.blocks[&b].len(), 19);
        assert_eq!(f.blocks[&f.entry].len(), 0);
    }

    #[test]
    fn serde_roundtrip_mfunction() {
        let mut f = MFunction::new(MType::F64);
        let b0 = f.entry;
        let b1 = f.add_block();
        f.params.push((MValueId(50), MType::Ptr));
        let l = f.add_inst(b0, MOp::Load { ty: MType::F64, addr: MValueId(50), offset: 0 }, MType::F64);
        let m = f.add_inst(b0, MOp::Mul { ty: MType::F64, a: MValueId(l.0), b: MValueId(l.0) }, MType::F64);
        let mut ops = BTreeMap::new();
        ops.insert(EdgeId(0), (b0, MValueId(m.0)));
        let p = f.add_inst(b1, MOp::Phi { block: b1, operands: ops }, MType::F64);
        f.add_inst(b1, MOp::Ret { val: Some(MValueId(p.0)) }, MType::F64);
        f.add_inst(b0, MOp::Call { target: MValueId(60), args: vec![MValueId(m.0)], ret: MType::Void }, MType::Void);

        let bytes = bincode::serialize(&f).expect("serialize");
        let back: MFunction = bincode::deserialize(&bytes).expect("deserialize");
        // Byte-identical re-serialization proves the roundtrip is lossless.
        let bytes2 = bincode::serialize(&back).expect("re-serialize");
        assert_eq!(bytes, bytes2);
        assert_eq!(back.entry, f.entry);
        assert_eq!(back.ret_ty, f.ret_ty);
        assert_eq!(back.params, f.params);
        assert_eq!(back.blocks.len(), f.blocks.len());
        assert_eq!(back.insts.len(), f.insts.len());
        assert_eq!(back.phis.len(), f.phis.len());
        for (id, inst) in &f.insts {
            assert_eq!(&back.insts[id].op, &inst.op);
            assert_eq!(back.insts[id].ty, inst.ty);
            assert_eq!(back.insts[id].block, inst.block);
        }
    }

    #[test]
    fn deterministic_two_identical_builds() {
        fn build() -> MFunction {
            let mut f = MFunction::new(MType::I64);
            let e = f.entry;
            let t = f.add_block();
            let l = f.add_inst(e, MOp::VecLoad { ty: MType::V128, addr: MValueId(1), offset: 0 }, MType::V128);
            let v = f.add_inst(e, MOp::VecBinOp { op: BinOp::Mul, ty: MType::V128, a: MValueId(l.0), b: MValueId(l.0) }, MType::V128);
            let c = f.add_inst(e, MOp::Call { target: MValueId(9), args: vec![MValueId(v.0)], ret: MType::I32 }, MType::I32);
            f.add_inst(e, MOp::Br { cond: MValueId(c.0), then: t, els: e }, MType::Void);
            let mut ops = BTreeMap::new();
            ops.insert(EdgeId(2), (e, MValueId(c.0)));
            ops.insert(EdgeId(0), (e, MValueId(v.0)));
            let p = f.add_inst(t, MOp::Phi { block: t, operands: ops }, MType::I32);
            f.add_inst(t, MOp::Safepoint { id: 1 }, MType::Void);
            f.add_inst(t, MOp::Ret { val: Some(MValueId(p.0)) }, MType::I64);
            f
        }
        let a = build();
        let b = build();
        let ba = bincode::serialize(&a).expect("serialize a");
        let bb = bincode::serialize(&b).expect("serialize b");
        assert_eq!(ba, bb, "two identical builds must serialize identically");
        assert_eq!(format!("{:?}", a), format!("{:?}", b));
    }

    #[test]
    fn pcssa_id_conversions_preserve_raw() {
        assert_eq!(MBlockId::from(BlockId(7)), MBlockId(7));
        assert_eq!(MInstId::from(InstId(9)), MInstId(9));
    }

    // ========================================================================
    // D3: Stack Frame / Spill / Safepoints Tests
    // ========================================================================

    #[test]
    fn test_spill_slot_assignment() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let b1 = f.add_block();

        // Add parameters
        f.params.push((MValueId(100), MType::Ptr));
        f.params.push((MValueId(101), MType::F64));

        // Add some instructions
        let l = f.add_inst(entry, MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 }, MType::F64);
        let a = f.add_inst(entry, MOp::Add { ty: MType::F64, a: MValueId(l.0), b: MValueId(101) }, MType::F64);
        let call = f.add_inst(entry, MOp::Call { target: MValueId(200), args: vec![MValueId(a.0)], ret: MType::I64 }, MType::I64);
        let ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        // Add a safepoint at the call (using ValueId for PC-SSA compatibility)
        f.safepoints.push(Safepoint {
            inst_id: InstId(call.0),
            live_gc_refs: vec![ValueId(100)],
            live_values: vec![
                (ValueId(100), MachineLoc::reg(RegClass::Gpr)),
                (ValueId(l.0), MachineLoc::reg(RegClass::Fpr)),
                (ValueId(a.0), MachineLoc::reg(RegClass::Fpr)),
            ],
        });

        // Assign spill slots
        f.assign_spill_slots();

        // Should have spill slots for values live at safepoint
        assert!(!f.spill_slots.is_empty(), "Should have spill slots for live values");

        // Check that spill slots have correct types
        for slot in &f.spill_slots {
            assert!(slot.size > 0, "Spill slot size should be > 0");
            assert!(slot.alignment > 0, "Spill slot alignment should be > 0");
            assert_eq!(slot.alignment, slot.size.min(16), "Alignment should be min(size, 16)");
        }
    }

    #[test]
    fn test_safepoint_at_call() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;

        f.params.push((MValueId(100), MType::Ptr));
        f.params.push((MValueId(101), MType::F64));

        let l = f.add_inst(entry, MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 }, MType::F64);
        let call = f.add_inst(entry, MOp::Call { target: MValueId(200), args: vec![MValueId(l.0)], ret: MType::I64 }, MType::I64);
        let ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        // Emit safepoints
        f.emit_safepoints();

        // Should have a safepoint at the call instruction
        assert_eq!(f.safepoints.len(), 1, "Should have exactly one safepoint at call");
        let sp = &f.safepoints[0];
        assert_eq!(sp.inst_id, InstId(call.0), "Safepoint should be at call instruction");
        assert!(!sp.live_gc_refs.is_empty(), "Should have live GC refs at call");
        assert!(!sp.live_values.is_empty(), "Should have live values at call");

        // Check that the parameter (Ptr) is in live_gc_refs (as ValueId)
        assert!(sp.live_gc_refs.contains(&ValueId(100)), "Parameter Ptr should be live GC ref");
    }

    #[test]
    fn test_safepoint_at_loop_poll() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let loop_header = f.add_block();
        let loop_body = f.add_block();

        f.params.push((MValueId(100), MType::I64));

        // Entry: jump to loop header
        let j1 = f.add_inst(entry, MOp::Jump { target: loop_header }, MType::Void);

        // Loop header: phi, icmp, branch
        let mut phi_ops = BTreeMap::new();
        phi_ops.insert(EdgeId(0), (entry, MValueId(100)));
        phi_ops.insert(EdgeId(1), (loop_body, MValueId(200)));
        let phi = f.add_inst(loop_header, MOp::Phi { block: loop_header, operands: phi_ops }, MType::I64);
        let cmp = f.add_inst(loop_header, MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(phi.0), b: MValueId(101) }, MType::I8);
        let br = f.add_inst(loop_header, MOp::Br { cond: MValueId(cmp.0), then: loop_body, els: entry }, MType::Void);

        // Loop body: add, jump back to header (backedge)
        let add = f.add_inst(loop_body, MOp::Add { ty: MType::I64, a: MValueId(phi.0), b: MValueId(102) }, MType::I64);
        let j2 = f.add_inst(loop_body, MOp::Jump { target: loop_header }, MType::Void);

        // Emit safepoints
        f.emit_safepoints();

        // Should have a safepoint at the loop backedge (jump from loop_body to loop_header)
        let backedge_safepoints: Vec<_> = f.safepoints.iter().filter(|sp| sp.inst_id == InstId(j2.0)).collect();
        assert_eq!(backedge_safepoints.len(), 1, "Should have safepoint at loop backedge");
    }

    // ========================================================================
    // D4: Continuation Links / Unwind Metadata Tests
    // ========================================================================

    #[test]
    fn test_unwind_info_frame_size() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;

        f.params.push((MValueId(100), MType::Ptr));
        f.params.push((MValueId(101), MType::F64));

        let l = f.add_inst(entry, MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 }, MType::F64);
        let call = f.add_inst(entry, MOp::Call { target: MValueId(200), args: vec![MValueId(l.0)], ret: MType::I64 }, MType::I64);
        let ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        // Add safepoint
        f.safepoints.push(Safepoint {
            inst_id: InstId(call.0),
            live_gc_refs: vec![ValueId(100)],
            live_values: vec![
                (ValueId(100), MachineLoc::reg(RegClass::Gpr)),
                (ValueId(l.0), MachineLoc::reg(RegClass::Fpr)),
            ],
        });

        // Assign spill slots
        f.assign_spill_slots();

        // Add continuation links
        f.continuation_links.push(ContinuationLink {
            from_state: StateId(1),
            to_state: StateId(2),
            kind: ContKind::Normal,
        });
        f.continuation_links.push(ContinuationLink {
            from_state: StateId(2),
            to_state: StateId(3),
            kind: ContKind::Exception,
        });

        // Build unwind info
        let unwind = f.build_unwind_info(FuncId(42));

        // Frame size should include spill slots + callee-saved area
        assert!(unwind.frame_size > 0, "Frame size should be > 0");
        assert!(unwind.frame_size >= 16, "Frame size should include callee-saved area (16 bytes)");

        // Should have continuation links
        assert_eq!(unwind.continuation_links.len(), 2, "Should have 2 continuation links");
        assert_eq!(unwind.continuation_links[0].kind, ContKind::Normal);
        assert_eq!(unwind.continuation_links[1].kind, ContKind::Exception);

        // Should have func_id
        assert_eq!(unwind.func_id, FuncId(42));
    }

    #[test]
    fn test_continuation_link_normal() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let b1 = f.add_block();

        f.params.push((MValueId(100), MType::I64));

        let br = f.add_inst(entry, MOp::Br { cond: MValueId(100), then: b1, els: entry }, MType::Void);
        let ret = f.add_inst(b1, MOp::Ret { val: Some(MValueId(100)) }, MType::I64);

        // Add normal continuation link (entry -> b1)
        f.continuation_links.push(ContinuationLink {
            from_state: StateId(1),
            to_state: StateId(2),
            kind: ContKind::Normal,
        });

        assert_eq!(f.continuation_links.len(), 1);
        assert_eq!(f.continuation_links[0].kind, ContKind::Normal);
        assert_eq!(f.continuation_links[0].from_state, StateId(1));
        assert_eq!(f.continuation_links[0].to_state, StateId(2));
    }

    #[test]
    fn test_continuation_link_exception() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let catch_block = f.add_block();

        f.params.push((MValueId(100), MType::Ptr));

        let try_enter = f.add_inst(entry, MOp::TryEnter { body: entry, catch: catch_block, finally: None }, MType::Void);
        let throw = f.add_inst(entry, MOp::Throw { val: MValueId(100) }, MType::Void);
        let catch_ret = f.add_inst(catch_block, MOp::Ret { val: None }, MType::I64);

        // Add exception continuation link (try -> catch)
        f.continuation_links.push(ContinuationLink {
            from_state: StateId(1),
            to_state: StateId(2),
            kind: ContKind::Exception,
        });

        assert_eq!(f.continuation_links.len(), 1);
        assert_eq!(f.continuation_links[0].kind, ContKind::Exception);
    }

    // ========================================================================
    // D5: Relocations Tests
    // ========================================================================

    #[test]
    fn test_relocation_rip_relative_const() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;

        // Add a constant pointer (address)
        let const_addr = f.add_inst(entry, MOp::Const { ty: MType::Ptr, imm: ConstImm::Int(0x1000) }, MType::Ptr);
        let ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(const_addr.0)) }, MType::I64);

        let relocations = f.collect_relocations();

        // Should have a relocation for the constant pointer
        let const_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::Constant(_))).collect();
        assert_eq!(const_relocs.len(), 1, "Should have one constant relocation");
        assert_eq!(const_relocs[0].kind, RelocKind::DataRelative);
    }

    #[test]
    fn test_relocation_call_target() {
        // An indirect `Call` carries no relocation: its target is a pointer
        // value the backend reads out of a register, not a function id. This
        // test used to assert the opposite, which is what let the collector
        // name a value id as a function id.
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        f.params.push((MValueId(100), MType::Ptr));

        let call = f.add_inst(entry, MOp::Call { target: MValueId(100), args: vec![MValueId(100)], ret: MType::I64 }, MType::I64);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        let relocations = f.collect_relocations();
        let call_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::Function(_))).collect();
        assert_eq!(call_relocs.len(), 0, "an indirect call has no function id to relocate");

        // A `DirectCall` names a function by id, so it is the form that
        // carries the code relocation.
        let mut g = MFunction::new(MType::I64);
        let gentry = g.entry;
        let direct = g.add_inst(gentry, MOp::DirectCall { func: 200, args: vec![], ret: MType::I64 }, MType::I64);
        let _ret = g.add_inst(gentry, MOp::Ret { val: Some(MValueId(direct.0)) }, MType::I64);

        let relocations = g.collect_relocations();
        let call_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::Function(_))).collect();
        assert_eq!(call_relocs.len(), 1, "Should have one direct-call relocation");
        assert_eq!(call_relocs[0].kind, RelocKind::CodeRelative);
        if let RelocTarget::Function(FuncId(id)) = call_relocs[0].target {
            assert_eq!(id, 200, "Direct-call target should be FuncId(200)");
        } else {
            panic!("Expected Function relocation target");
        }
    }

    // -----------------------------------------------------------------------
    // Multi-function images: the companion side-channel
    // -----------------------------------------------------------------------

    /// A one-block view that returns the constant `k`.
    fn const_view(k: i64) -> PcssaFunctionView {
        PcssaFunctionView {
            entry: BlockId(0),
            ret_ty: MType::I64,
            blocks: [(BlockId(0), vec![])].into_iter().collect(),
            insts: BTreeMap::new(),
            phis: BTreeMap::new(),
            terminators: [(BlockId(0), Terminator::Return { value: Some(ValueId(10)) })]
                .into_iter()
                .collect(),
            value_defs: [(ValueId(10), ValueDefinition::Constant(ConstantId(1)))]
                .into_iter()
                .collect(),
            params: Vec::new(),
            constants: [(ConstantId(1), (MType::I64, ConstImm::Int(k)))].into_iter().collect(),
            edges: BTreeMap::new(),
        }
    }

    /// A companion published beside a view is lowered into the SAME machine
    /// function, tagged with its dispatch-table func_id.
    #[test]
    fn lower_function_attaches_published_companions() {
        set_image_companions(vec![(7, const_view(11)), (9, const_view(22))]);
        let entry = MssaBuilder::lower_function(&const_view(0));
        assert_eq!(
            entry.companions.iter().map(|(f, _)| *f).collect::<Vec<_>>(),
            vec![7, 9],
            "companions travel in publication order"
        );
        for (fid, mf) in &entry.companions {
            assert_eq!(mf.entry, MBlockId(0), "companion {fid} has its own body");
            assert!(!mf.blocks.is_empty(), "companion {fid} must be lowered");
        }
    }

    /// The side-channel is consumed, not read: a second `lower_function`
    /// (a single-function compile, or a companion's own recursive lowering)
    /// sees nothing left over.
    #[test]
    fn lower_function_consumes_the_companion_channel() {
        set_image_companions(vec![(7, const_view(11))]);
        let first = MssaBuilder::lower_function(&const_view(0));
        assert_eq!(first.companions.len(), 1);

        let second = MssaBuilder::lower_function(&const_view(0));
        assert!(
            second.companions.is_empty(),
            "a stale companion list must never leak into a later unit"
        );
    }

    /// Publishing replaces rather than appends, so a declined unit cannot
    /// leave companions that a later unit would mistake for its own.
    #[test]
    fn set_image_companions_replaces_rather_than_appends() {
        set_image_companions(vec![(7, const_view(11))]);
        set_image_companions(Vec::new());
        let f = MssaBuilder::lower_function(&const_view(0));
        assert!(f.companions.is_empty());
    }

    /// The single-function fast path publishes nothing and lowers exactly
    /// one body.
    #[test]
    fn lower_function_without_companions_is_the_single_function_fast_path() {
        let f = MssaBuilder::lower_function(&const_view(0));
        assert!(f.companions.is_empty());
        assert_eq!(f.blocks.len(), 1);
    }
}
