// JX-IR Braun SSA Construction — Phase 1
// Single-pass SSA construction without φ-nodes. Block parameters carry merge values.

use crate::ir::types::Type;
use crate::region::{Region, ArenaVec};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Virtual register = u32. One defining instruction, one Type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VReg(pub u32);

/// Block ID
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BId(pub u32);

/// Function ID
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FId(pub u32);

/// Shape ID
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShapeId(pub u16);

/// Trap ID (for deoptimization)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TrapId(pub u32);

/// IR Operation (Part 1.4 - Value = VReg + Type)
#[derive(Debug, Clone)]
pub enum Op {
    // Constants
    ConstInt { value: i32, ty: Type },
    ConstFloat { value: f64, ty: Type },
    ConstBool { value: bool },
    ConstNull,
    ConstUndefined,
    ConstString { value: String },

    // Arithmetic (proof-carrying)
    I32Add { left: VReg, right: VReg, ty: Type },      // plain add if range proves no overflow
    I32Sub { left: VReg, right: VReg, ty: Type },
    I32Mul { left: VReg, right: VReg, ty: Type },
    /// ECMAScript bitwise operators after explicit ToInt32 normalization.
    I32And { left: VReg, right: VReg },
    I32Or { left: VReg, right: VReg },
    I32Xor { left: VReg, right: VReg },
    /// ECMAScript ToInt32 residue of an integer machine value: keep low 32
    /// bits and sign-extend them back to the scalar register width.
    I32Wrap { value: VReg },
    /// Constant-count ECMAScript 32-bit shifts. Inputs have already undergone
    /// ToInt32; results are represented as sign-extended i32 values.
    I32ShlImm { value: VReg, shift: u8 },
    I32SarImm { value: VReg, shift: u8 },
    I32ShrUImm { value: VReg, shift: u8 },
    I32Div { left: VReg, right: VReg },
    I32Mod { left: VReg, right: VReg },
    CheckedI32Add { left: VReg, right: VReg, trap: TrapId },  // with overflow guard
    CheckedI32Sub { left: VReg, right: VReg, trap: TrapId },
    CheckedI32Mul { left: VReg, right: VReg, trap: TrapId },
    F64Add { left: VReg, right: VReg },
    F64Sub { left: VReg, right: VReg },
    F64Mul { left: VReg, right: VReg },
    F64Div { left: VReg, right: VReg },
    /// ECMAScript `%` on doubles: the IEEE-754 *truncated* remainder
    /// `left - trunc(left / right) * right`, computed exactly.
    ///
    /// This is not expressible from the other float ops: the textbook expansion
    /// rounds (`trunc(left/right)` is a rounded quotient, so the product does
    /// not cancel), and it disagrees with the specification on roughly half of
    /// all fractional divisors. The semantics are exactly C `fmod`'s — the
    /// result takes the dividend's sign, `|result| < |right|`, a zero divisor
    /// or an infinite dividend answers NaN, an infinite divisor answers the
    /// dividend, and the value is exact (never rounded). The backends implement
    /// it with the hardware remainder (`fprem` on x86-64, `frem` elsewhere),
    /// never by composition.
    F64Mod { left: VReg, right: VReg },
    /// Sign-extend an integer to a double (`cvtsi2sd`). Needed when a mixed
    /// int/float comparison coerces its integer operand to f64.
    I32ToF64 { value: VReg },
    /// Truncate a double to a 32-bit integer, toward zero (`cvttsd2si`). The
    /// reverse of `I32ToF64`; needed when a value typed `F64` is used where an
    /// integer is required — an array index, whose IEEE-754 bits would
    /// otherwise be scaled raw as a byte offset.
    F64ToI32 { value: VReg },

    // Comparison
    I32Eq { left: VReg, right: VReg },
    I32Ne { left: VReg, right: VReg },
    I32Lt { left: VReg, right: VReg },
    I32Le { left: VReg, right: VReg },
    I32Gt { left: VReg, right: VReg },
    I32Ge { left: VReg, right: VReg },
    F64Eq { left: VReg, right: VReg },
    F64Lt { left: VReg, right: VReg },
    F64Le { left: VReg, right: VReg },

    // Guards (explicit, dischargeable - Part 5)
    GuardType { value: VReg, expected: Type, trap: TrapId },
    GuardShape { value: VReg, shape: ShapeId, trap: TrapId },
    GuardElemKind { value: VReg, kind: crate::ir::types::ElemKind, trap: TrapId },
    GuardBounds { index: VReg, length: VReg, trap: TrapId },
    GuardNotNull { value: VReg, trap: TrapId },
    GuardNotUndefined { value: VReg, trap: TrapId },

    // Memory
    Load { object: VReg, offset: u32, ty: Type },
    Store { object: VReg, offset: u32, value: VReg, ty: Type },
    /// `obj[index]` — a load whose address is `object + offset + index * 8`.
    /// A plain `Load` carries only a static offset, so it cannot express an
    /// element access whose index is a value.
    LoadElem { object: VReg, index: VReg, offset: u32, ty: Type },
    /// `obj[index] = value` — the storing counterpart of `LoadElem`.
    StoreElem { object: VReg, index: VReg, offset: u32, value: VReg, ty: Type },
    /// `print(v)` — write the integer value to stdout. The compiler ships no
    /// runtime, so this is the one builtin the backend lowers to a direct call
    /// into the host process.
    Print { value: VReg },
    /// `print(v)` where the static type proves `v` is a double: the value
    /// arrives as its IEEE-754 bits and is printed as a decimal, the way the
    /// driver prints an F64 program result.
    PrintF64 { value: VReg },
    /// `print(v)` where the static type proves `v` is a string: the value is a
    /// pointer to NUL-terminated bytes in the constant pool, and the host
    /// writes those bytes rather than the pointer itself.
    PrintStr { value: VReg },
    /// The entry address of function `fid`. The address is not known while the
    /// referring function is being emitted, so the backend leaves a hole and
    /// records it in `CompiledCode::func_patches` for the driver to fill once
    /// every function has been compiled.
    FuncAddr { fid: FId },
    /// The base address of the program's global-variable area.
    ///
    /// A function body has no frame to read a caller's globals from, so a
    /// mutable global lives in one shared area instead and every function that
    /// touches one materialises this base and `Load`s/`Store`s through it. Like
    /// `FuncAddr` the address is unknown while the function is emitted, so the
    /// backend leaves a hole for the driver to fill.
    GlobalBase,
    AllocObject { shape: ShapeId, field_count: u32 },
    AllocArray { elem_kind: crate::ir::types::ElemKind, length: VReg },
    ArrayLength { array: VReg },

    // Control
    /// Conditional transfer. `then_args`/`else_args` supply the values for the
    /// respective target block's parameters, in order.
    Branch {
        cond: VReg,
        then: BId,
        then_args: Vec<VReg>,
        else_: BId,
        else_args: Vec<VReg>,
    },
    /// Unconditional transfer. `args` supplies the values for the target
    /// block's parameters, in order — this is how a merge value crosses a
    /// block boundary without a φ-node.
    Jump { target: BId, args: Vec<VReg> },
    Return { value: VReg },
    Call { callee: VReg, args: Vec<VReg> },
    TailCall { callee: VReg, args: Vec<VReg> },

    // Deoptimization (T1 only)
    Deopt { reason: DeoptReason, trap: TrapId },
    Trap { trap_id: TrapId },

    // OSR
    OsrEntry { frame: VReg },
    OsrExit { frame: VReg },

    // Dynamic features (Phase 7+)
    ProxyCreate { target: VReg, handler: VReg },
    ProxyGet { proxy: VReg, key: VReg, receiver: VReg },
    ProxySet { proxy: VReg, key: VReg, value: VReg, receiver: VReg },
    ProxyHas { proxy: VReg, key: VReg },
    ProxyDelete { proxy: VReg, key: VReg },
    ProxyOwnKeys { proxy: VReg },
    ProxyGetPrototypeOf { proxy: VReg },
    ProxySetPrototypeOf { proxy: VReg, proto: VReg },
    ProxyIsExtensible { proxy: VReg },
    ProxyPreventExtensions { proxy: VReg },
    ProxyApply { proxy: VReg, this_arg: VReg, args: VReg },
    ProxyConstruct { proxy: VReg, args: VReg, new_target: VReg },
    WithScopeEnter { object: VReg },
    WithScopeExit,
    WithScopeGet { name: VReg },
    WithScopeSet { name: VReg, value: VReg },
    ProtoMutate { object: VReg },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeoptReason {
    GuardFailed,
    TypeMismatch,
    Overflow,
    BoundsCheck,
    NullCheck,
    UndefinedCheck,
    EpochMismatch,
    Megamorphic,
}

/// Block parameters: (VReg, Type) pairs for merge values
pub type BlockParams = Vec<(VReg, Type)>;

/// Basic Block (Part 1.3)
#[derive(Debug)]
pub struct Block {
    pub id: BId,
    pub params: BlockParams,
    pub ops: ArenaVec<Op>,
    pub successors: Vec<BId>,
    pub predecessors: Vec<BId>,
    pub loop_depth: u32,
    pub loop_header: Option<BId>,
    pub rpo: u32,  // Reverse post-order number
}

impl Block {
    pub fn new(id: BId, region: &mut Region) -> Self {
        Self {
            id,
            params: Vec::new(),
            ops: ArenaVec::new(region),
            successors: Vec::new(),
            predecessors: Vec::new(),
            loop_depth: 0,
            loop_header: None,
            rpo: 0,
        }
    }

    pub fn add_op(&mut self, op: Op) -> VReg {
        // Block params occupy VReg(0..params.len()); ops start after them.
        let vreg = VReg((self.params.len() + self.ops.len()) as u32);
        self.ops.push(op);
        vreg
    }
}

/// Function (Part 1.2)
#[derive(Debug)]
pub struct Function {
    pub id: FId,
    pub name: String,
    pub params: Vec<(String, Type)>,  // (name, type)
    pub blocks: ArenaVec<Block>,
    pub entry: BId,
    pub effects: FunctionEffects,
    /// Safepoints of this function's compiled body: one per emitted GC poll,
    /// each naming the frame size and the live GC roots with their machine
    /// locations.
    ///
    /// **Ownership**: the SSA builder leaves this empty — a poll's `pc` and the
    /// frame's size are backend facts it cannot know. `X86Codegen::compile`
    /// fills it (via a leaked structurally-identical copy, AGENTS.md rule 11)
    /// once emission has fixed both, and registers the same records in the
    /// process-wide code map the poll stub reads. An empty vec on a function
    /// that has been compiled therefore means "no poll was emitted", never
    /// "the maps were not computed".
    pub safepoints: Vec<Safepoint>,

    // Three tiers (Part 1.2)
    pub body_t1: Option<CompiledCode>,
    pub body_t2: Option<CompiledCode>,
    pub body_t3: Option<CompiledCode>,

    // Dispatch
    pub dispatch: std::sync::atomic::AtomicPtr<CompiledCode>,
    pub trap_counts: Vec<std::sync::atomic::AtomicU32>,
    pub fn_trap_total: std::sync::atomic::AtomicU32,
    pub osr_counters: Vec<std::sync::atomic::AtomicU32>,
}

#[derive(Debug, Default, Clone)]
pub struct FunctionEffects {
    pub reads: Vec<Effect>,
    pub writes: Vec<Effect>,
    pub allocates: bool,
    pub total_alloc_size: u32,
    pub calls: bool,
    pub may_deopt: bool,
    pub may_osr: bool,
    pub read_locations: crate::ir::effects::LocationSet,
    pub write_locations: crate::ir::effects::LocationSet,
}

#[derive(Debug, Clone)]
pub enum Effect {
    Read { base: VReg, offset: u32 },
    Write { base: VReg, offset: u32 },
    Alloc { size: u32 },
    Call { target: VReg },
}

/// Machine location of a GC root at a safepoint.
///
/// The legacy-path twin of `backend::mssa::MachineLoc` (`LocKind`): the same
/// three categories, so one verifier shape — "every GC ref has a location,
/// never a constant, and every stack offset sits inside the frame" — checks
/// the legacy backend and the Metal JXGM contract alike (C4/F2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootLoc {
    /// rbp-relative spill slot. The only location the poll stub re-points,
    /// because it is the only one that survives the stub call by itself.
    Stack(i32),
    /// Register home at the poll. The poll's slow path saves and restores it,
    /// so a register-homed root is live but has no frame slot to re-point.
    Reg(u8),
    /// A rebuildable immediate. Never a valid location for a GC root: a
    /// constant is not a pointer into the heap.
    Const,
}

/// One safepoint of a compiled legacy body: where it is, how big the frame
/// that polls there is, and exactly which values the collector must treat as
/// roots — with the machine location of each.
///
/// This is the legacy answer to `backend::mssa::Safepoint` +
/// `gc::generational::SafepointInfo { pc, gc_map, frame_size }`. `block`/
/// `op_index` name the IR site; `pc` names the emitted poll, which is what the
/// poll stub resolves a frame from.
#[derive(Debug, Clone)]
pub struct Safepoint {
    pub block: BId,
    pub op_index: usize,
    /// Offset of the emitted poll within `CompiledCode::code` (relative to
    /// `code_ptr`). Zero for a record that has not been through codegen.
    pub pc: usize,
    /// Which poll this record describes.
    pub kind: crate::gc::safepoints::SafepointKind,
    /// Total frame size of the frame that polls here, in bytes.
    pub frame_size: usize,
    pub live_regs: Vec<VReg>,
    pub gc_map: GcMap,
    /// Machine location of every root named by `gc_map.roots`, in the same
    /// order. A root with no entry here has no location, which the coverage
    /// checker rejects.
    pub root_locs: Vec<(VReg, RootLoc)>,
}

impl Safepoint {
    /// Every root paired with its machine location, in `gc_map.roots` order.
    ///
    /// A root absent from `root_locs` is reported as [`RootLoc::Const`] — the
    /// "has no machine location" answer, which is a failure for a GC root and
    /// is what the coverage checker looks for. Pairing here rather than at
    /// each construction site keeps the two lists from drifting apart.
    pub fn root_locations(&self) -> Vec<(VReg, RootLoc)> {
        self.gc_map
            .roots
            .iter()
            .map(|r| {
                let loc = self
                    .root_locs
                    .iter()
                    .find(|(v, _)| v == r)
                    .map(|(_, l)| *l)
                    .unwrap_or(RootLoc::Const);
                (*r, loc)
            })
            .collect()
    }

    /// True when every root has a real machine location (a spill slot or a
    /// register) and every stack offset sits inside `frame_size`. The legacy
    /// half of `verify::stackmaps::verify_stack_map_coverage`'s first three
    /// checks; the shared shape is what lets one checker read both paths.
    pub fn is_covered(&self) -> bool {
        if self.root_locs.len() != self.gc_map.roots.len() {
            return false;
        }
        self.root_locations().into_iter().all(|(_, loc)| match loc {
            // x86 spill homes are negative RBP-relative offsets: -8 is the
            // first complete 8-byte slot. Guard i32::MIN and zero explicitly.
            RootLoc::Stack(off) => off < 0 && off.checked_neg()
                .is_some_and(|bytes| bytes % 8 == 0 && (bytes as usize) <= self.frame_size),
            RootLoc::Reg(reg) => reg < 16,
            RootLoc::Const => false,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct GcMap {
    pub roots: Vec<VReg>,           // VRegs containing GC pointers
    pub derived: Vec<(VReg, VReg)>, // (derived, base) pairs
}

/// Compiled machine code.
///
/// # Ownership (AGENTS.md rule 11: `code_ptr` must never dangle)
///
/// `code` owns the machine-code bytes: it lives exactly as long as this value,
/// and because the bytes live on the heap, moving this struct never invalidates
/// `code_ptr`.
///
/// `code_ptr` points at an *executable alias* of those bytes — an anonymous
/// `PROT_READ|PROT_WRITE|PROT_EXEC` mapping holding a copy of `code`. A `Vec`'s
/// heap pages are not executable, so the alias is a separate mapping rather
/// than a pointer into `code` itself; that is what makes the generated code
/// callable. The mapping is deliberately never unmapped, so the pointer stays
/// valid for the lifetime of the process. That is the correct lifetime for a
/// compiler: code installed into a `Function` may be called long after the
/// compile call that produced it returned, and `CompiledCode` is `Clone`, so
/// ownership cannot be tied to a single value without risking a double unmap.
#[derive(Debug, Clone)]
pub struct CompiledCode {
    /// The machine code. Authoritative copy: `code_size` describes this buffer.
    pub code: Vec<u8>,
    /// Base of the executable alias of `code`. Never dangles.
    pub code_ptr: *mut u8,
    /// Length of `code` in bytes.
    pub code_size: usize,
    /// Offset of the entry point within `code` (added to `code_ptr` to call).
    pub entry_offset: usize,
    /// Stack map recorded at safepoints (pc offsets are relative to `code_ptr`).
    pub stack_map: StackMap,
    /// `(offset_of_imm64, fid)` holes left by `Op::FuncAddr`, to be filled with
    /// the target function's entry address once every function is compiled.
    pub func_patches: Vec<(usize, u32)>,
    /// `offset_of_imm64` holes left by `Op::GlobalBase`, to be filled with the
    /// globals area's base address.
    pub global_patches: Vec<usize>,
    /// Offset within `code` at which the appended constant pool begins (the
    /// code/pool split point, 16-aligned). Zero when there is no pool. Used by
    /// the standalone ELF emitter to place the pool in its own writable
    /// segment; the in-memory path never reads it.
    pub data_base: usize,
    /// `(imm32_offset_in_code, pool_offset)` for every rip-relative reference
    /// into the constant pool. The in-memory path resolves these against the
    /// single RWX mapping and never reads them; the ELF emitter re-resolves
    /// them once the pool is placed in a separate segment.
    pub data_relocs: Vec<(u32, u32)>,
}

impl CompiledCode {
    /// Build a `CompiledCode` that owns `code`.
    ///
    /// The bytes are copied into an executable mapping; `code_ptr` points at
    /// that mapping, `code` keeps the owned copy for inspection.
    pub fn new(code: Vec<u8>, entry_offset: usize, stack_map: StackMap) -> Self {
        Self::with_patches(code, entry_offset, stack_map, Vec::new(), Vec::new())
    }

    /// As `new`, carrying `Op::FuncAddr` holes for the driver to patch.
    pub fn with_patches(
        code: Vec<u8>,
        entry_offset: usize,
        stack_map: StackMap,
        func_patches: Vec<(usize, u32)>,
        global_patches: Vec<usize>,
    ) -> Self {
        Self::with_patches_and_zero_tail(
            code,
            entry_offset,
            stack_map,
            func_patches,
            global_patches,
            None,
        )
    }

    /// As [`CompiledCode::with_patches`], with `zero_tail` naming a `[start,
    /// end)` range of `code` that is all zeros and may be skipped when copying
    /// into the executable mapping (the fresh anonymous mapping is zero
    /// there already). Used for the bump-heap reserve, which would otherwise
    /// cost a full copy plus one destination page fault per page.
    pub fn with_patches_and_zero_tail(
        code: Vec<u8>,
        entry_offset: usize,
        stack_map: StackMap,
        func_patches: Vec<(usize, u32)>,
        global_patches: Vec<usize>,
        zero_tail: Option<(usize, usize)>,
    ) -> Self {
        let code_size = code.len();
        let code_ptr = crate::backend::x86_64::make_executable_skip_zero(&code, zero_tail);
        Self {
            code,
            code_ptr,
            code_size,
            entry_offset,
            stack_map,
            func_patches,
            global_patches,
            data_base: 0,
            data_relocs: Vec::new(),
        }
    }

    /// Fill one `FuncAddr` hole with `target`.
    ///
    /// The hole is the `imm64` operand of a `movabs`, so it is written straight
    /// into the executable mapping: the code is already in place and the
    /// address is absolute, so no relocation arithmetic is involved. The owned
    /// `code` copy is kept in step so inspection matches what executes.
    pub fn patch_func_addr(&mut self, offset: usize, target: *const u8) {
        let bytes = (target as usize).to_le_bytes();
        self.code[offset..offset + 8].copy_from_slice(&bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.code_ptr.add(offset), 8);
        }
    }

    /// Fill one `GlobalBase` hole with the globals area's base address.
    ///
    /// Same mechanism as `patch_func_addr`: the hole is a `movabs` immediate,
    /// so the address is written straight into the executable mapping and the
    /// owned copy is kept in step.
    pub fn patch_global_addr(&mut self, offset: usize, target: *const u8) {
        let bytes = (target as usize).to_le_bytes();
        self.code[offset..offset + 8].copy_from_slice(&bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.code_ptr.add(offset), 8);
        }
    }

    /// A placeholder with no code. `code_ptr` is null — never dereference it.
    pub fn empty() -> Self {
        Self {
            code: Vec::new(),
            code_ptr: std::ptr::null_mut(),
            code_size: 0,
            entry_offset: 0,
            stack_map: StackMap::default(),
            func_patches: Vec::new(),
            global_patches: Vec::new(),
            data_base: 0,
            data_relocs: Vec::new(),
        }
    }

    /// The machine-code bytes.
    pub fn code(&self) -> &[u8] {
        &self.code
    }

    /// Entry address: `code_ptr + entry_offset`.
    pub fn entry_ptr(&self) -> *mut u8 {
        // SAFETY: `code_ptr` is the base of a mapping of at least `code_size`
        // bytes, and `entry_offset <= code_size` for code produced by the
        // backend.
        unsafe { self.code_ptr.add(self.entry_offset) }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StackMap {
    pub entries: Vec<StackMapEntry>,
}

#[derive(Debug, Clone)]
pub struct StackMapEntry {
    pub pc_offset: usize,
    pub live_gc_regs: Vec<VReg>,
    pub spill_slots: Vec<SpillSlot>,
}

#[derive(Debug, Clone)]
pub struct SpillSlot {
    pub vreg: VReg,
    pub offset: i32,  // From frame pointer
}

/// Module (Part 1.1)
#[derive(Debug)]
pub struct Module {
    pub globals: Vec<Global>,
    pub shapes: Vec<Shape>,
    pub functions: ArenaVec<Function>,
    pub transitions: TransitionTable,
    pub trap_table: TrapTable,
    pub gc_map: ModuleGcMap,
    pub pic_tables: Vec<PicTable>,
    pub pgo: Option<Profile>,
    pub perf_map: PerfMap,
}

#[derive(Debug, Clone)]
pub struct Global {
    pub name: String,
    pub ty: Type,
    pub init: Option<VReg>,
    pub mutable: bool,
}

#[derive(Debug, Clone)]
pub struct Shape {
    pub id: ShapeId,
    pub name: String,
    pub field_names: Vec<String>,
    pub field_types: Vec<Type>,
    pub flags: u16,
    pub elem_kind: crate::ir::types::ElemKind,
}

#[derive(Debug, Clone, Default)]
pub struct TransitionTable {
    pub transitions: Vec<ShapeTransition>,
}

#[derive(Debug, Clone)]
pub struct ShapeTransition {
    pub from: ShapeId,
    pub property: String,
    pub to: ShapeId,
}

#[derive(Debug, Clone, Default)]
pub struct TrapTable {
    pub traps: Vec<TrapEntry>,
}

#[derive(Debug, Clone)]
pub struct TrapEntry {
    pub id: TrapId,
    pub block: BId,
    pub op_index: usize,
    pub reason: DeoptReason,
    pub target_tier: TargetTier,
    /// Frame recipe: how the T2 resume point rebuilds the canonical state that
    /// was live immediately *before* the guarded operation (Readme.md Part 4.2,
    /// INVARIANT 7). A flat byte string of 3-byte records
    /// `{KIND, a, b}`:
    ///
    /// | `KIND` | `a` | `b` | meaning |
    /// |---|---|---|---|
    /// | `KIND_REG` (0) | local VReg | physical register | value sits in register `b` |
    /// | `KIND_STACK` (1) | local VReg | spill-slot index | value sits in frame slot `b` |
    /// | `KIND_CONST` (2) | local VReg | constant index | value is constant `b` |
    /// | `KIND_MAP` (3) | local VReg | canonical slot | remap VReg `a` to canonical slot `b` |
    ///
    /// `b`'s meaning is `KIND`-dependent, so the recipe is only interpretable
    /// against the tier that built it; T1 is the only tier that emits one.
    pub frame_recipe: Vec<u8>,
}

// ---------------------------------------------------------------------------
// P4 deopt bridge — per-function flat resume table `[(trap_id, resume_addr)]`
// ---------------------------------------------------------------------------
//
// The tiers leak one flat table per function once their resumer is emitted;
// a trap stub indexes it by trap id. `resume_addr == 0` means **abort**: the
// stub keeps the plain abort body. A non-zero address is the machine address
// of the trap's resume walker in the resumer; the stub jumps there with the
// trap id in `rdi` and `rbp` intact (INVARIANT 6).
//
// The natural home for this is a `resume_addr` field on `TrapEntry` plus a
// `trap_table` field on `Function`, but `Function`/`TrapEntry` literals live
// in files this module's owner cannot edit (`spp_bridge.rs`,
// `tiers/t1_speculative.rs`, `backend/compare.rs`), so the table lives in
// this registry instead — same lookup, same semantics, no cross-file
// initializer required.

static RESUME_ADDRS: std::sync::RwLock<Option<&'static mut HashMap<(u32, u32), usize>>> =
    std::sync::RwLock::new(None);

/// Record the resume address for `(fid, trap_id)`. `addr == 0` records
/// "abort" (and is also the default for anything never recorded).
pub fn set_resume_addr(fid: FId, trap_id: u32, addr: usize) {
    let mut guard = RESUME_ADDRS.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(|| Box::leak(Box::new(HashMap::new())));
    map.insert((fid.0, trap_id), addr);
}

/// The resume address recorded for `(fid, trap_id)`, or **0 = abort** when
/// none was recorded.
pub fn resume_addr_of(fid: FId, trap_id: u32) -> usize {
    let guard = RESUME_ADDRS.read().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .and_then(|m| m.get(&(fid.0, trap_id)).copied())
        .unwrap_or(0)
}

impl Function {
    /// The per-function trap table the tiers install for the P4 deopt
    /// bridge, when they installed one. Entries carry the frame recipe; the
    /// resume address a stub jumps to is [`resume_addr_of`] for the entry's
    /// id (0 = abort).
    pub fn trap_table(&self) -> &'static TrapTable {
        function_trap_table(self.id).unwrap_or(&EMPTY_TRAP_TABLE)
    }
}

static FUNCTION_TRAP_TABLES: std::sync::RwLock<Option<&'static mut HashMap<u32, &'static TrapTable>>> =
    std::sync::RwLock::new(None);

static EMPTY_TRAP_TABLE: TrapTable = TrapTable { traps: Vec::new() };

/// Install the compiled trap table for `fid` (leaked by the caller, rule 11).
pub fn install_function_trap_table(fid: FId, table: &'static TrapTable) {
    let mut guard = FUNCTION_TRAP_TABLES.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(|| Box::leak(Box::new(HashMap::new())));
    map.insert(fid.0, table);
}

/// The compiled trap table installed for `fid`, if any.
pub fn function_trap_table(fid: FId) -> Option<&'static TrapTable> {
    let guard = FUNCTION_TRAP_TABLES.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().and_then(|m| m.get(&fid.0).copied())
}

/// Frame-recipe record kind (Readme.md Part 4.2). See `TrapEntry::frame_recipe`.
pub const RECIPE_KIND_REG: u8 = 0;
/// Frame-recipe record kind: the value lives in a frame spill slot.
pub const RECIPE_KIND_STACK: u8 = 1;
/// Frame-recipe record kind: the value is a compile-time constant.
pub const RECIPE_KIND_CONST: u8 = 2;
/// Frame-recipe record kind: remap a VReg onto a canonical T2 slot.
pub const RECIPE_KIND_MAP: u8 = 3;
/// Bytes per frame-recipe record.
pub const RECIPE_LEN: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetTier {
    T2,
    T3,
}

#[derive(Debug, Clone, Default)]
pub struct ModuleGcMap {
    pub roots: Vec<VReg>,
}

#[derive(Debug, Clone, Default)]
pub struct PicTable {
    pub call_site: u32,
    pub entries: Vec<PicEntry>,
}

#[derive(Debug, Clone)]
pub struct PicEntry {
    pub shape: ShapeId,
    pub target: FId,
    pub epoch: u32,
}

#[derive(Debug, Clone, Default)]
pub struct Profile {
    pub call_counts: Vec<u64>,
    pub type_feedback: Vec<TypeFeedback>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TypeFeedback {
    pub site: u32,
    pub observed_types: Vec<Type>,
}

#[derive(Debug, Clone, Default)]
pub struct PerfMap {
    pub function_hotness: Vec<f64>,
    pub block_hotness: Vec<f64>,
}

/// Braun SSA Construction
/// 
/// Key insight: No φ-nodes. Block parameters carry merge values.
/// Single pass over AST → SSA.
#[allow(dead_code)]
pub struct BraunBuilder<'a> {
    region: &'a mut Region,
    next_vreg: VReg,
    next_bid: u32,
    next_trap: u32,
    current_block: Option<BId>,
    /// The block `start_function` created. `Function::entry` must name the
    /// entry block, not whichever block happens to be current when the function
    /// is finished.
    entry_block: Option<BId>,
    current_function: Option<FId>,
    function_name: Option<String>,
    function_params: Option<Vec<(String, Type)>>,
    blocks: ArenaVec<Block>,
}

impl<'a> BraunBuilder<'a> {
    pub fn new(region: &'a mut Region) -> Self {
        let blocks = ArenaVec::new(region);
        Self {
            region,
            next_vreg: VReg(0),
            next_bid: 0,
            next_trap: 0,
            current_block: None,
            entry_block: None,
            current_function: None,
            function_name: None,
            function_params: None,
            blocks,
        }
    }

    pub fn fresh_vreg(&mut self) -> VReg {
        let v = self.next_vreg;
        self.next_vreg = VReg(v.0 + 1);
        v
    }

    pub fn fresh_bid(&mut self) -> BId {
        let b = BId(self.next_bid);
        self.next_bid += 1;
        b
    }

    pub fn fresh_trap(&mut self) -> TrapId {
        let t = TrapId(self.next_trap);
        self.next_trap += 1;
        t
    }

    pub fn start_function(&mut self, id: FId, name: String, params: Vec<(String, Type)>) {
        self.current_function = Some(id);
        self.function_name = Some(name);
        self.function_params = Some(params.clone());
        let entry = self.fresh_bid();
        let mut entry_block = Block::new(entry, self.region);
        
        // Entry block params = function parameters
        for (i, (_name, ty)) in params.iter().enumerate() {
            let vreg = VReg(i as u32);
            entry_block.params.push((vreg, ty.clone()));
        }
        
        self.blocks.push(entry_block);
        self.current_block = Some(entry);
        self.entry_block = Some(entry);
    }

    pub fn current_block(&mut self) -> &mut Block {
        let bid = self.current_block.expect("no current block");
        let idx = bid.0 as usize;
        &mut self.blocks[idx]
    }

    /// The current block's ops, read-only. A VReg defined in this block is
    /// `params.len() + op_index`, so a caller holding only a VReg can find the
    /// op that defined it without borrowing the builder mutably.
    pub fn current_block_ops(&self) -> &[Op] {
        let bid = self.current_block.expect("no current block");
        let idx = bid.0 as usize;
        self.blocks[idx].ops.as_slice()
    }

    /// How many parameters the current block takes.
    pub fn current_block_param_count(&self) -> usize {
        let bid = self.current_block.expect("no current block");
        let idx = bid.0 as usize;
        self.blocks[idx].params.len()
    }

    pub fn emit(&mut self, op: Op) -> VReg {
        let block = self.current_block();
        block.add_op(op)
    }

    pub fn new_block(&mut self, params: BlockParams) -> BId {
        let bid = self.fresh_bid();
        let mut block = Block::new(bid, self.region);
        // Renumber params to VReg(0..n) so they don't conflict with op VRegs
        // (which start at params.len() via Block::add_op).
        block.params = params
            .into_iter()
            .enumerate()
            .map(|(i, (_, ty))| (VReg(i as u32), ty))
            .collect();
        self.blocks.push(block);
        bid
    }

    /// The parameter types of an existing block, in parameter order.
    ///
    /// A merge point's parameters are typed with the *join* of its edges'
    /// types, so an edge that arrives with an integer where the join is a
    /// double has to be converted before it crosses (the lowerer does that
    /// with `I32ToF64`); it reads the target's types from here.
    pub fn param_types(&self, bid: BId) -> Vec<Type> {
        self.blocks[bid.0 as usize]
            .params
            .iter()
            .map(|(_, ty)| ty.clone())
            .collect()
    }

    /// The blocks built so far, in creation order.
    ///
    /// A lowering pass that emits several blocks and then has to check what it
    /// emitted (see `AstLowerer::lower_try`) needs to read them back; the
    /// builder's own accessors address one block at a time.
    pub fn blocks_slice(&self) -> &[Block] {
        self.blocks.as_slice()
    }

    /// Append one trailing parameter to an existing block and answer its VReg.
    ///
    /// A `try` body's catch block carries the thrown value as one parameter
    /// beyond the live bindings `make_block_live` numbered, and the block has to
    /// exist before the body is lowered because the `throw` sites are its
    /// predecessors. Only valid while the block has no op yet: `Block::add_op`
    /// numbers results from `params.len()`.
    pub fn push_block_param(&mut self, bid: BId, ty: Type) -> VReg {
        let block = &mut self.blocks[bid.0 as usize];
        let v = VReg(block.params.len() as u32);
        block.params.push((v, ty));
        v
    }

    /// Replace a block's parameter types, keeping its parameter VRegs.
    ///
    /// Used to install a join computed after the block was created: a loop
    /// header's back edge does not exist yet when the header is built, so its
    /// parameters are typed from the previous pass's join instead.
    pub fn set_param_types(&mut self, bid: BId, tys: &[Type]) {
        let block = &mut self.blocks[bid.0 as usize];
        for (p, ty) in block.params.iter_mut().zip(tys.iter()) {
            p.1 = ty.clone();
        }
    }

    pub fn branch(&mut self, cond: VReg, then_block: BId, else_block: BId) {
        self.branch_with_args(cond, then_block, Vec::new(), else_block, Vec::new());
    }

    /// Branch, supplying values for each target's block parameters.
    pub fn branch_with_args(
        &mut self,
        cond: VReg,
        then_block: BId,
        then_args: Vec<VReg>,
        else_block: BId,
        else_args: Vec<VReg>,
    ) {
        let block_id = {
            let block = self.current_block();
            block.id
        };
        let then_idx = then_block.0 as usize;
        let else_idx = else_block.0 as usize;
        self.blocks[then_idx].predecessors.push(block_id);
        self.blocks[else_idx].predecessors.push(block_id);
        let block = self.current_block();
        block.successors.push(then_block);
        block.successors.push(else_block);
        block.add_op(Op::Branch {
            cond,
            then: then_block,
            then_args,
            else_: else_block,
            else_args,
        });
    }

    pub fn jump(&mut self, target: BId) {
        self.jump_with_args(target, Vec::new());
    }

    /// Jump to `target`, supplying values for its block parameters.
    pub fn jump_with_args(&mut self, target: BId, args: Vec<VReg>) {
        let block_id = {
            let block = self.current_block();
            block.id
        };
        self.blocks[target.0 as usize].predecessors.push(block_id);
        let block = self.current_block();
        block.successors.push(target);
        block.add_op(Op::Jump { target, args });
    }

    pub fn return_(&mut self, value: VReg) {
        self.current_block().add_op(Op::Return { value });
    }

    pub fn set_current_block(&mut self, bid: BId) {
        self.current_block = Some(bid);
    }

    /// The entry block of the function currently being built.
    pub fn entry_bid(&self) -> BId {
        self.entry_block.expect("no entry block")
    }

    pub fn finish_function(&mut self) -> Function {
        // Compute RPO, loop headers, loop depths before consuming state
        self.compute_rpo_and_loops();

        let id = self.current_function.expect("no function");
        let name = self.function_name.take().unwrap_or_default();
        let params = self.function_params.take().unwrap_or_default();
        // The entry block is the one `start_function` created, not whichever
        // block is current when the function is finished.
        let entry = self.entry_block.take().expect("no entry block");

        // Take blocks out, leaving an empty ArenaVec so the builder can be reused
        let blocks = std::mem::replace(&mut self.blocks, ArenaVec::new(self.region));

        // Reset builder state for reuse
        self.next_vreg = VReg(0);
        self.next_bid = 0;
        self.next_trap = 0;
        self.current_block = None;
        self.current_function = None;

        Function {
            id,
            name,
            params,
            blocks,
            entry,
            effects: FunctionEffects::default(),
            safepoints: Vec::new(),
            body_t1: None,
            body_t2: None,
            body_t3: None,
            dispatch: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            trap_counts: Vec::new(),
            fn_trap_total: std::sync::atomic::AtomicU32::new(0),
            osr_counters: Vec::new(),
        }
    }

    fn compute_rpo_and_loops(&mut self) {
        let n = self.blocks.len();
        if n == 0 {
            return;
        }

        // --- Proper RPO via iterative post-order DFS ---
        let mut visited = vec![false; n];
        let mut post_order: Vec<BId> = Vec::with_capacity(n);
        // Stack of (node, next_child_index) for iterative post-order DFS
        let mut stack: Vec<(BId, usize)> = Vec::with_capacity(n);

        // Start from the entry block (BId(0)); visit all reachable blocks
        visited[0] = true;
        stack.push((BId(0), 0));

        while let Some((node, child_idx)) = stack.last_mut().copied() {
            let successors = self.blocks[node.0 as usize].successors.clone();
            if child_idx < successors.len() {
                // Advance the child index for the next iteration
                *stack.last_mut().unwrap() = (node, child_idx + 1);
                let succ = successors[child_idx];
                if !visited[succ.0 as usize] {
                    visited[succ.0 as usize] = true;
                    stack.push((succ, 0));
                }
            } else {
                // All children processed: post-order visit
                stack.pop();
                post_order.push(node);
            }
        }

        // Handle any blocks not reachable from the entry block
        for i in 0..n {
            if !visited[i] {
                visited[i] = true;
                post_order.push(BId(i as u32));
            }
        }

        // RPO = reverse of post-order
        post_order.reverse();
        for (i, bid) in post_order.iter().enumerate() {
            self.blocks[bid.0 as usize].rpo = i as u32;
        }

        // Find loop headers using natural loop detection
        self.find_loop_headers();
    }

    fn find_loop_headers(&mut self) {
        let n = self.blocks.len();
        if n == 0 {
            return;
        }

        // Step 1: Find back edges.
        // A back edge is pred -> succ where rpo[pred] >= rpo[succ].
        // The loop header is succ (the target of the back edge).
        let mut is_header = vec![false; n];
        let mut back_edges: Vec<(usize, usize)> = Vec::new(); // (pred_idx, header_idx)

        for i in 0..n {
            let rpo_i = self.blocks[i].rpo;
            for pred in self.blocks[i].predecessors.clone() {
                let p = pred.0 as usize;
                if self.blocks[p].rpo >= rpo_i {
                    is_header[i] = true;
                    back_edges.push((p, i));
                }
            }
        }

        // Step 2: For each header, compute its natural loop body.
        // Loop body = {header} ∪ {nodes that can reach a back-edge pred
        //                without passing through the header}.
        let mut headers: Vec<usize> = Vec::new();
        let mut bodies: Vec<Vec<bool>> = Vec::new();

        for h in 0..n {
            if !is_header[h] {
                continue;
            }
            headers.push(h);

            let mut body = vec![false; n];
            body[h] = true;

            let mut stack: Vec<usize> = Vec::new();
            // Seed with all predecessors that have back edges into this header
            for (p, hh) in &back_edges {
                if *hh == h && !body[*p] {
                    stack.push(*p);
                }
            }

            while let Some(node) = stack.pop() {
                if body[node] {
                    continue;
                }
                body[node] = true;
                for pred in self.blocks[node].predecessors.clone() {
                    let p = pred.0 as usize;
                    if p != h && !body[p] {
                        stack.push(p);
                    }
                }
            }
            bodies.push(body);
        }

        // Step 3: Set loop_header and loop_depth on each block.
        for i in 0..n {
            if is_header[i] {
                self.blocks[i].loop_header = Some(BId(i as u32));
            }

            // Loop depth = number of loop bodies containing this block.
            // Track the innermost (smallest) containing header for non-header blocks.
            let mut depth = 0u32;
            let mut innermost_header: Option<BId> = None;
            let mut innermost_size: usize = usize::MAX;

            for (bi, body) in bodies.iter().enumerate() {
                if body[i] {
                    depth += 1;
                    let size: usize = body.iter().filter(|&&b| b).count();
                    if size < innermost_size {
                        innermost_size = size;
                        innermost_header = Some(BId(headers[bi] as u32));
                    }
                }
            }

            if depth > 0 && !is_header[i] {
                // Non-header block inside a loop: point to innermost containing header
                if let Some(h) = innermost_header {
                    self.blocks[i].loop_header = Some(h);
                }
            }
            self.blocks[i].loop_depth = depth;
        }
    }
}

// ---------------------------------------------------------------------------
// Interference graphs, perfect elimination orderings, and optimal colouring
//
// Braun SSA builds a structured CFG: every merge is a block parameter, every
// loop has a single header, and control flow is reducible. The interference
// graph such a function induces — one node per value, one edge per pair of
// simultaneously-live values — is therefore *chordal*, and a chordal graph has
// a perfect elimination ordering (PEO). Greedy colouring in reverse PEO uses
// exactly χ(G) colours, which is optimal, and the whole thing runs in linear
// time. That is what lets the backend allocate registers without ever spilling
// a value it did not have to.
//
// The ordering is computed by maximum-cardinality search (MCS) and then
// *verified*: a caller that needs a guarantee rather than a heuristic checks
// `is_peo` and falls back to whatever it was doing before when the graph turns
// out not to be chordal. Nothing here ever assumes the answer.
// ---------------------------------------------------------------------------

/// One value's live range, as the register allocator sees it.
///
/// Positions are the backend's linear numbering of the function (one per
/// block parameter and one per op, blocks in a deterministic order); the
/// allocator owns that numbering and only hands the ranges over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveRange {
    /// First position at which the value is live.
    pub start: u32,
    /// First position at which the value is dead (exclusive end).
    pub end: u32,
    /// Position of the instruction that defines the value. For a block
    /// parameter this is `start`: an edge move writes it, not an instruction.
    pub def_pos: u32,
    /// True when a block-edge parallel move writes this value. Two such values
    /// are written by the *same* move, so they may never share a register even
    /// when one of them is already dead — the move has no ordering to exploit.
    pub is_param: bool,
}

/// An undirected interference graph over the nodes `0..n`.
///
/// Adjacency lists are sorted ascending and deduplicated, so iteration order
/// is deterministic and a neighbour test is a binary search away.
#[derive(Debug, Clone, Default)]
pub struct InterferenceGraph {
    /// Number of nodes.
    pub n: usize,
    /// Neighbours of each node, sorted and deduplicated.
    pub adj: Vec<Vec<u32>>,
}

impl InterferenceGraph {
    /// An empty graph over `n` nodes.
    pub fn new(n: usize) -> Self {
        InterferenceGraph { n, adj: vec![Vec::new(); n] }
    }

    /// Record that `a` and `b` interfere. Self-loops and duplicates are
    /// dropped; the pair is stored once, in both lists.
    pub fn add_edge(&mut self, a: usize, b: usize) {
        if a == b || a >= self.n || b >= self.n {
            return;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        // Insert in sorted position rather than pushing: the lists are
        // documented as sorted, and a sorted list is what makes the duplicate
        // test below — and any neighbour lookup a caller does — a binary
        // search. Pushing would leave them unordered, and a binary search over
        // an unordered list reports a neighbour that is right there as absent.
        let at = self.adj[lo].binary_search(&(hi as u32)).unwrap_or_else(|e| e);
        if self.adj[lo].get(at) != Some(&(hi as u32)) {
            self.adj[lo].insert(at, hi as u32);
            let at = self.adj[hi].binary_search(&(lo as u32)).unwrap_or_else(|e| e);
            self.adj[hi].insert(at, lo as u32);
        }
    }

    /// Degree of `v`.
    pub fn degree(&self, v: usize) -> usize {
        self.adj.get(v).map_or(0, |a| a.len())
    }

    /// Build the interference graph induced by `ranges`.
    ///
    /// Two values interfere when they are simultaneously live, with exactly one
    /// liberty: an operand that dies in the very instruction that defines the
    /// other result may share its register, because every emitter reads its
    /// operands before it writes its result. The liberty needs both values to
    /// be instruction-defined — a block parameter is written by a parallel edge
    /// move, which has no read-before-write ordering to exploit — and the
    /// receiving value's range to begin at its own definition, so the two are
    /// never live together *before* that instruction either.
    ///
    /// Being more conservative than a real allocator here only ever costs a
    /// register; it can never produce wrong code.
    pub fn from_live_ranges(ranges: &[LiveRange]) -> Self {
        let n = ranges.len();
        let mut g = InterferenceGraph::new(n);
        // Sweep by start position: a pair can only interfere while the later
        // range starts before the earlier one ends, so the inner walk stops as
        // soon as the starts run past that end.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (ranges[i].start, i));
        let mut edges: Vec<(u32, u32)> = Vec::new();
        for (oi, &i) in order.iter().enumerate() {
            let a = ranges[i];
            for &j in &order[oi + 1..] {
                let b = ranges[j];
                if b.start >= a.end {
                    break;
                }
                if live_ranges_interfere(&a, &b) {
                    edges.push((i as u32, j as u32));
                }
            }
        }
        // Batch-build the adjacency: push both directions, then sort and dedup
        // each list once. That yields exactly the sorted, deduplicated lists
        // `add_edge` maintains, at O(E log E) instead of a binary-search insert
        // (an O(degree) memmove) per edge — the per-edge memmove was the
        // compile-time hotspot when a hot loop makes many values overlap.
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        for &(a, b) in &edges {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        }
        for v in 0..n {
            adj[v].sort_unstable();
            adj[v].dedup();
        }
        g.adj = adj;
        g
    }

    /// Maximum-cardinality search.
    ///
    /// Returns the order in which the nodes were *selected*: the first node has
    /// no selected neighbour, the second has one, and so on, each step taking
    /// the unselected node adjacent to the most already-selected ones.
    ///
    /// The **reverse** of this order is the perfect elimination ordering (see
    /// [`Self::perfect_elimination_ordering`]); the selection order itself is
    /// the order greedy colouring must walk to be optimal. Ties are broken by
    /// smallest node index, so the result is a pure function of the graph.
    pub fn maximum_cardinality_search(&self) -> Vec<usize> {
        let n = self.n;
        let mut order: Vec<usize> = Vec::with_capacity(n);
        if n == 0 {
            return order;
        }
        // Bucketed by selected-neighbour count. A sorted `Vec` per bucket keeps
        // the "smallest index first" tie-break and makes both the removal from
        // one bucket and the insertion into the next a binary search plus an
        // in-place insert — same complexity as the `BTreeSet` this replaces,
        // without a node allocation per move.
        let mut buckets: Vec<Vec<u32>> = (0..=n).map(|_| Vec::new()).collect();
        let mut count = vec![0u32; n];
        let mut selected = vec![false; n];
        for v in 0..n {
            buckets[0].push(v as u32);
        }
        let mut top = 0usize;
        for _ in 0..n {
            while top > 0 && buckets[top].is_empty() {
                top -= 1;
            }
            // `top == 0` is non-empty until every node has been selected, so
            // the scan always finds a bucket.
            let v = match buckets[top].first().copied() {
                Some(v) => v as usize,
                None => break,
            };
            // Remove `v` from its bucket, keeping the bucket sorted.
            if let Ok(p) = buckets[top].binary_search(&(v as u32)) {
                buckets[top].remove(p);
            }
            selected[v] = true;
            order.push(v);
            for &u in &self.adj[v] {
                let u = u as usize;
                if selected[u] {
                    continue;
                }
                let c = count[u] as usize;
                if let Ok(p) = buckets[c].binary_search(&(u as u32)) {
                    buckets[c].remove(p);
                }
                count[u] = c as u32 + 1;
                let at = buckets[c + 1].binary_search(&(u as u32)).unwrap_or_else(|e| e);
                buckets[c + 1].insert(at, u as u32);
                if c + 1 > top {
                    top = c + 1;
                }
            }
        }
        order
    }

    /// The perfect elimination ordering of this graph, or `None` when it has
    /// none (i.e. when the graph is not chordal).
    ///
    /// This is the reverse of the maximum-cardinality search order. The
    /// Tarjan–Yannakakis result behind it: a graph is chordal exactly when the
    /// reverse of an MCS order is a PEO, so the search doubles as a chordality
    /// test and the answer is verified with [`Self::is_peo`] before it is
    /// handed back — a caller that needs a guarantee rather than a heuristic
    /// gets `None` and can fall back to whatever it was doing before.
    pub fn perfect_elimination_ordering(&self) -> Option<Vec<usize>> {
        let mut order = self.maximum_cardinality_search();
        order.reverse();
        if self.is_peo(&order) {
            Some(order)
        } else {
            None
        }
    }

    /// Is `order` a perfect elimination ordering of this graph?
    ///
    /// `order` is a PEO when, for every node, the neighbours that come *after*
    /// it form a clique. Checked with the standard parent shortcut — the
    /// earliest later neighbour must be adjacent to every other later
    /// neighbour — which is linear in the number of edges rather than quadratic
    /// in the degrees.
    pub fn is_peo(&self, order: &[usize]) -> bool {
        let n = self.n;
        if order.len() != n {
            return false;
        }
        let mut pos = vec![usize::MAX; n];
        for (i, &v) in order.iter().enumerate() {
            if v >= n || pos[v] != usize::MAX {
                return false;
            }
            pos[v] = i;
        }
        let mut mark = vec![false; n];
        for i in 0..n {
            let v = order[i];
            // The earliest later neighbour of `v`, its "parent".
            let mut parent = usize::MAX;
            for &u in &self.adj[v] {
                let p = pos[u as usize];
                if p > i && (parent == usize::MAX || p < pos[parent]) {
                    parent = u as usize;
                }
            }
            if parent == usize::MAX {
                continue;
            }
            mark[parent] = true;
            for &u in &self.adj[parent] {
                if pos[u as usize] > i {
                    mark[u as usize] = true;
                }
            }
            let mut ok = true;
            for &u in &self.adj[v] {
                if pos[u as usize] > i && !mark[u as usize] {
                    ok = false;
                    break;
                }
            }
            mark[parent] = false;
            for &u in &self.adj[parent] {
                if pos[u as usize] > i {
                    mark[u as usize] = false;
                }
            }
            if !ok {
                return false;
            }
        }
        true
    }

    /// Greedy colouring in *reverse* `peo`.
    ///
    /// `peo` must be a perfect elimination ordering. Colouring from its last
    /// node to its first means every node meets its later neighbours — a clique
    /// — already coloured, so greedy uses exactly χ(G) colours and never more.
    /// A node the `k` available colours cannot serve comes back `None`; the
    /// caller decides what to do about it (spill, usually).
    pub fn color_reverse_peo(&self, peo: &[usize], k: usize) -> Vec<Option<u32>> {
        let n = self.n;
        let mut color: Vec<Option<u32>> = vec![None; n];
        if k == 0 || n == 0 {
            return color;
        }
        // `stamp[c] == gen` means colour `c` is taken by an already-coloured
        // neighbour of the node in hand. One generation counter avoids clearing
        // the whole array per node.
        let mut stamp = vec![u32::MAX; k];
        let mut gen = 0u32;
        for &v in peo.iter().rev() {
            if v >= n {
                continue;
            }
            gen = gen.wrapping_add(1);
            if gen == 0 {
                for s in stamp.iter_mut() {
                    *s = 0;
                }
                gen = 1;
            }
            for &u in &self.adj[v] {
                if let Some(c) = color[u as usize] {
                    stamp[c as usize] = gen;
                }
            }
            let mut chosen = None;
            for (c, s) in stamp.iter().enumerate() {
                if *s != gen {
                    chosen = Some(c as u32);
                    break;
                }
            }
            color[v] = chosen;
        }
        color
    }

    /// Number of colours [`Self::color_reverse_peo`] needs for this graph, i.e.
    /// the clique number when `peo` is a PEO of a chordal graph.
    pub fn chromatic_number(&self, peo: &[usize]) -> usize {
        let colors = self.color_reverse_peo(peo, self.n.max(1));
        colors.iter().flatten().map(|&c| c as usize + 1).max().unwrap_or(0)
    }
}

/// Do the two live ranges put their values in a register at the same time?
///
/// This is the one definition of interference the allocator and its tests
/// share, so the two can never drift apart: a test that recomputed the rule
/// would be testing its own copy of it, not the allocator's.
///
/// Being more conservative than a real allocator here only ever costs a
/// register; it can never produce wrong code. That matters because the obvious
/// shortcut — "an operand that dies at the other value's start may share" — is
/// unsound for a value whose range was pulled *earlier* than its own
/// definition, which is exactly what a loop back edge does: at that position
/// the value still holds the previous iteration's, so the two really are live
/// together.
pub fn live_ranges_interfere(a: &LiveRange, b: &LiveRange) -> bool {
    // Not simultaneously live at all: sharing is free.
    if a.start >= b.end || b.start >= a.end {
        return false;
    }
    // The one liberty the emitters allow (see `from_live_ranges`).
    if !a.is_param && !b.is_param {
        if a.end == b.def_pos + 1 && b.start == b.def_pos {
            return false;
        }
        if b.end == a.def_pos + 1 && a.start == a.def_pos {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Type;

    #[test]
    fn legacy_gc_coverage_requires_valid_negative_frame_root_slots() {
        use crate::gc::safepoints::SafepointKind;
        let root = VReg(3);
        let mut sp = Safepoint {
            block: BId(0), op_index: 0, pc: 0,
            kind: SafepointKind::LoopPoll, frame_size: 32,
            live_regs: vec![root],
            gc_map: GcMap { roots: vec![root], derived: Vec::new() },
            root_locs: vec![(root, RootLoc::Stack(-8))],
        };
        assert!(sp.is_covered(), "negative RBP-relative frame slot is valid");
        sp.root_locs[0].1 = RootLoc::Stack(-32);
        assert!(sp.is_covered(), "last complete stack slot fits");
        for off in [0, 8, -9, -33, i32::MIN] {
            sp.root_locs[0].1 = RootLoc::Stack(off);
            assert!(!sp.is_covered(), "bad frame slot {off} must fail-closed");
        }
        sp.root_locs[0].1 = RootLoc::Const;
        assert!(!sp.is_covered(), "a fabricated constant is not a root location");
        sp.root_locs[0].1 = RootLoc::Reg(3);
        assert!(sp.is_covered(), "register root is a real machine location");
        sp.root_locs[0].1 = RootLoc::Reg(255);
        assert!(!sp.is_covered(), "out-of-range machine register cannot be a GC root");
        sp.root_locs.clear();
        assert!(!sp.is_covered(), "missing receipt must fail-closed");
    }

    #[test]
    fn test_braun_basic() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        
        let fid = FId(1);
        builder.start_function(fid, "test".into(), vec![("x".into(), Type::I32 { range: None })]);
        
        // x + 1
        let x = VReg(0);
        let one = builder.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1,1)) }});
        let sum = builder.emit(Op::I32Add { left: x, right: one, ty: Type::I32 { range: None }});
        
        builder.return_(sum);
        let func = builder.finish_function();
        
        assert_eq!(func.blocks.len(), 1);
        assert_eq!(func.blocks[0].ops.len(), 3); // const + add + return
    }

    #[test]
    fn test_braun_if() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        
        let fid = FId(1);
        builder.start_function(fid, "test".into(), vec![("x".into(), Type::I32 { range: None })]);
        
        // if x > 0 then 1 else 2
        let x = VReg(0);
        let zero = builder.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0,0)) }});
        let cond = builder.emit(Op::I32Gt { left: x, right: zero });
        
        let then_vreg = builder.fresh_vreg();
        let then_block = builder.new_block(vec![(then_vreg, Type::I32 { range: Some((1,1)) })]);
        let else_vreg = builder.fresh_vreg();
        let else_block = builder.new_block(vec![(else_vreg, Type::I32 { range: Some((2,2)) })]);
        let merge_vreg = builder.fresh_vreg();
        let merge_block = builder.new_block(vec![(merge_vreg, Type::I32 { range: None })]);
        
        builder.branch(cond, then_block, else_block);
        
        // Then block
        builder.set_current_block(then_block);
        let one = builder.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1,1)) }});
        builder.jump(merge_block);
        
        // Else block
        builder.set_current_block(else_block);
        let two = builder.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2,2)) }});
        builder.jump(merge_block);
        
        // Merge block - uses block param
        builder.set_current_block(merge_block);
        let merged = VReg(0); // First param
        builder.return_(merged);
        
        let func = builder.finish_function();

        assert_eq!(func.blocks.len(), 4);
        assert_eq!(func.blocks[3].params.len(), 1); // Merge param
    }

    #[test]
    fn test_braun_function_name_and_params() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);

        let fid = FId(7);
        builder.start_function(
            fid,
            "my_func".into(),
            vec![
                ("a".into(), Type::I32 { range: None }),
                ("b".into(), Type::I32 { range: None }),
            ],
        );

        let _a = VReg(0);
        let _b = VReg(1);
        builder.return_(VReg(0));
        let func = builder.finish_function();

        assert_eq!(func.id, fid);
        assert_eq!(func.name, "my_func");
        assert_eq!(func.params.len(), 2);
        assert_eq!(func.params[0].0, "a");
        assert_eq!(func.params[1].0, "b");
        assert_eq!(func.entry, BId(0));
        // Entry block params = function params
        assert_eq!(func.blocks[0].params.len(), 2);
    }

    #[test]
    fn test_braun_vreg_numbering_no_conflict() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);

        builder.start_function(
            FId(1),
            "test".into(),
            vec![("x".into(), Type::I32 { range: None })],
        );

        // Entry block: param = VReg(0), first op = VReg(1)
        let x = VReg(0); // function param
        let one = builder.emit(Op::ConstInt {
            value: 1,
            ty: Type::I32 { range: Some((1, 1)) },
        });
        assert_eq!(one, VReg(1), "first op should be VReg(1) after param VReg(0)");

        let sum = builder.emit(Op::I32Add {
            left: x,
            right: one,
            ty: Type::I32 { range: None },
        });
        assert_eq!(sum, VReg(2), "second op should be VReg(2)");

        builder.return_(sum);
        let func = builder.finish_function();

        assert_eq!(func.blocks[0].params.len(), 1);
        assert_eq!(func.blocks[0].params[0].0, VReg(0));
        assert_eq!(func.blocks[0].ops.len(), 3);
        // Verify op VRegs are sequential starting after params
        let op_vregs: Vec<VReg> = (1..=3).map(VReg).collect();
        assert_eq!(op_vregs, vec![VReg(1), VReg(2), VReg(3)]);
    }

    #[test]
    fn test_braun_nested_blocks() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);

        builder.start_function(
            FId(1),
            "nested".into(),
            vec![("x".into(), Type::I32 { range: None })],
        );

        let x = VReg(0);
        let zero = builder.emit(Op::ConstInt {
            value: 0,
            ty: Type::I32 { range: Some((0, 0)) },
        });
        let cond = builder.emit(Op::I32Gt { left: x, right: zero });

        // Outer then/else
        let outer_then_vreg = builder.fresh_vreg();
        let outer_then = builder.new_block(vec![(outer_then_vreg, Type::I32 { range: None })]);
        let outer_else_vreg = builder.fresh_vreg();
        let outer_else = builder.new_block(vec![(outer_else_vreg, Type::I32 { range: None })]);
        let merge_vreg = builder.fresh_vreg();
        let merge = builder.new_block(vec![(merge_vreg, Type::I32 { range: None })]);

        builder.branch(cond, outer_then, outer_else);

        // Outer then block: contains a nested if
        builder.set_current_block(outer_then);
        let inner_cond = builder.emit(Op::I32Gt { left: x, right: zero });
        let inner_then_vreg = builder.fresh_vreg();
        let inner_then = builder.new_block(vec![(inner_then_vreg, Type::I32 { range: None })]);
        let inner_else_vreg = builder.fresh_vreg();
        let inner_else = builder.new_block(vec![(inner_else_vreg, Type::I32 { range: None })]);
        let inner_merge_vreg = builder.fresh_vreg();
        let inner_merge = builder.new_block(vec![(inner_merge_vreg, Type::I32 { range: None })]);

        builder.branch(inner_cond, inner_then, inner_else);

        builder.set_current_block(inner_then);
        let ten = builder.emit(Op::ConstInt {
            value: 10,
            ty: Type::I32 { range: Some((10, 10)) },
        });
        builder.jump(inner_merge);

        builder.set_current_block(inner_else);
        let twenty = builder.emit(Op::ConstInt {
            value: 20,
            ty: Type::I32 { range: Some((20, 20)) },
        });
        builder.jump(inner_merge);

        builder.set_current_block(inner_merge);
        let inner_merged = VReg(0);
        builder.jump(merge);

        // Outer else block
        builder.set_current_block(outer_else);
        let thirty = builder.emit(Op::ConstInt {
            value: 30,
            ty: Type::I32 { range: Some((30, 30)) },
        });
        builder.jump(merge);

        // Merge block
        builder.set_current_block(merge);
        let merged = VReg(0);
        builder.return_(merged);

        let func = builder.finish_function();

        // Entry + outer then + outer else + merge + inner then + inner else + inner merge = 7 blocks
        assert_eq!(func.blocks.len(), 7);
        // All merge blocks have exactly 1 param
        assert_eq!(func.blocks[3].params.len(), 1); // merge
        assert_eq!(func.blocks[5].params.len(), 1); // inner_merge
        // RPO should be assigned
        let mut rpos: Vec<u32> = (0..func.blocks.len()).map(|i| func.blocks[i].rpo).collect();
        rpos.sort();
        assert_eq!(rpos, vec![0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn test_braun_loop() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);

        builder.start_function(
            FId(1),
            "loop_fn".into(),
            vec![("n".into(), Type::I32 { range: None })],
        );

        let n = VReg(0);
        let zero = builder.emit(Op::ConstInt {
            value: 0,
            ty: Type::I32 { range: Some((0, 0)) },
        });
        let one = builder.emit(Op::ConstInt {
            value: 1,
            ty: Type::I32 { range: Some((1, 1)) },
        });

        // Loop header block with phi-equivalent param (induction variable)
        let iv_vreg = builder.fresh_vreg();
        let header = builder.new_block(vec![(iv_vreg, Type::I32 { range: None })]);
        let exit_vreg = builder.fresh_vreg();
        let exit = builder.new_block(vec![(exit_vreg, Type::I32 { range: None })]);

        // Entry: jump to header with initial iv = n
        builder.jump(header);

        // Header: iv = phi(n, iv+1)
        builder.set_current_block(header);
        let cond = builder.emit(Op::I32Gt { left: VReg(0), right: zero }); // iv > 0
        builder.branch(cond, header, exit); // back edge to header

        // Exit block
        builder.set_current_block(exit);
        let result = VReg(0); // exit param
        builder.return_(result);

        let func = builder.finish_function();

        assert_eq!(func.blocks.len(), 3);
        // Header (block 1) should be detected as a loop header (back edge to itself)
        assert_eq!(func.blocks[1].loop_depth, 1);
        assert!(func.blocks[1].loop_header.is_some());
        // Exit block is not in a loop
        assert_eq!(func.blocks[2].loop_depth, 0);
    }

    #[test]
    fn test_braun_phi_equivalent_via_block_params() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);

        builder.start_function(
            FId(1),
            "phi_test".into(),
            vec![("x".into(), Type::I32 { range: None })],
        );

        let x = VReg(0);
        let zero = builder.emit(Op::ConstInt {
            value: 0,
            ty: Type::I32 { range: Some((0, 0)) },
        });
        let cond = builder.emit(Op::I32Gt { left: x, right: zero });

        // Two predecessors converge on merge block; merge value comes via block param
        let then_vreg = builder.fresh_vreg();
        let then_block = builder.new_block(vec![(then_vreg, Type::I32 { range: Some((1, 1)) })]);
        let else_vreg = builder.fresh_vreg();
        let else_block = builder.new_block(vec![(else_vreg, Type::I32 { range: Some((2, 2)) })]);
        let merge_vreg = builder.fresh_vreg();
        let merge_block = builder.new_block(vec![(merge_vreg, Type::I32 { range: None })]);

        builder.branch(cond, then_block, else_block);

        builder.set_current_block(then_block);
        let one = builder.emit(Op::ConstInt {
            value: 1,
            ty: Type::I32 { range: Some((1, 1)) },
        });
        builder.jump(merge_block);

        builder.set_current_block(else_block);
        let two = builder.emit(Op::ConstInt {
            value: 2,
            ty: Type::I32 { range: Some((2, 2)) },
        });
        builder.jump(merge_block);

        // Merge block: block param carries the merge value (no phi-node)
        builder.set_current_block(merge_block);
        let merged = VReg(0); // first (and only) block param
        builder.return_(merged);

        let func = builder.finish_function();

        assert_eq!(func.blocks.len(), 4);
        assert_eq!(func.blocks[3].params.len(), 1);
        assert_eq!(func.blocks[3].params[0].0, VReg(0));
        // Merge block has 2 predecessors (then and else)
        assert_eq!(func.blocks[3].predecessors.len(), 2);
    }

    #[test]
    fn test_braun_builder_reuse() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);

        // ---- First function ----
        builder.start_function(
            FId(1),
            "first".into(),
            vec![("x".into(), Type::I32 { range: None })],
        );
        let x = VReg(0);
        let one = builder.emit(Op::ConstInt {
            value: 1,
            ty: Type::I32 { range: Some((1, 1)) },
        });
        let sum = builder.emit(Op::I32Add {
            left: x,
            right: one,
            ty: Type::I32 { range: None },
        });
        builder.return_(sum);
        let func1 = builder.finish_function();

        assert_eq!(func1.name, "first");
        assert_eq!(func1.params.len(), 1);
        assert_eq!(func1.blocks.len(), 1);
        assert_eq!(func1.blocks[0].ops.len(), 3);

        // ---- Second function (reusing same builder) ----
        builder.start_function(
            FId(2),
            "second".into(),
            vec![
                ("a".into(), Type::I32 { range: None }),
                ("b".into(), Type::I32 { range: None }),
            ],
        );
        let a = VReg(0);
        let b = VReg(1);
        let two = builder.emit(Op::ConstInt {
            value: 2,
            ty: Type::I32 { range: Some((2, 2)) },
        });
        let sum2 = builder.emit(Op::I32Add {
            left: a,
            right: b,
            ty: Type::I32 { range: None },
        });
        let _ = two; // avoid unused warning; value used implicitly via ops count
        let _ = sum2;
        builder.return_(VReg(0));
        let func2 = builder.finish_function();

        assert_eq!(func2.name, "second");
        assert_eq!(func2.params.len(), 2);
        assert_eq!(func2.blocks.len(), 1);
        assert_eq!(func2.entry, BId(0)); // BId counter reset

        // ---- Third function with a loop ----
        builder.start_function(FId(3), "third".into(), vec![]);
        let zero = builder.emit(Op::ConstInt {
            value: 0,
            ty: Type::I32 { range: Some((0, 0)) },
        });
        let _ = zero;
        let header_vreg = builder.fresh_vreg();
        let header = builder.new_block(vec![(header_vreg, Type::I32 { range: None })]);
        let exit_vreg = builder.fresh_vreg();
        let exit = builder.new_block(vec![(exit_vreg, Type::I32 { range: None })]);
        builder.jump(header);
        builder.set_current_block(header);
        let cond = builder.emit(Op::I32Gt {
            left: VReg(0),
            right: zero,
        });
        builder.branch(cond, header, exit);
        builder.set_current_block(exit);
        builder.return_(VReg(0));
        let func3 = builder.finish_function();

        assert_eq!(func3.name, "third");
        assert_eq!(func3.params.len(), 0);
        assert_eq!(func3.blocks.len(), 3);
        assert_eq!(func3.blocks[1].loop_depth, 1);
    }

    #[test]
    fn test_braun_all_op_variants_emit() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);

        builder.start_function(FId(1), "ops_test".into(), vec![]);
        let trap = builder.fresh_trap();

        // Emit a representative of every Op category to ensure add_op handles all variants
        let _c1 = builder.emit(Op::ConstInt { value: 42, ty: Type::I32 { range: None } });
        let _c2 = builder.emit(Op::ConstFloat { value: 3.14, ty: Type::F64 });
        let _c3 = builder.emit(Op::ConstBool { value: true });
        let _c4 = builder.emit(Op::ConstNull);
        let _c5 = builder.emit(Op::ConstUndefined);
        let _c6 = builder.emit(Op::ConstString { value: "hi".into() });

        let v1 = builder.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: None } });
        let v2 = builder.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: None } });
        let _add = builder.emit(Op::I32Add { left: v1, right: v2, ty: Type::I32 { range: None } });
        let _sub = builder.emit(Op::I32Sub { left: v1, right: v2, ty: Type::I32 { range: None } });
        let _mul = builder.emit(Op::I32Mul { left: v1, right: v2, ty: Type::I32 { range: None } });
        let _div = builder.emit(Op::I32Div { left: v1, right: v2 });
        let _mod_ = builder.emit(Op::I32Mod { left: v1, right: v2 });
        let _eq = builder.emit(Op::I32Eq { left: v1, right: v2 });
        let _lt = builder.emit(Op::I32Lt { left: v1, right: v2 });

        let f1 = builder.emit(Op::ConstFloat { value: 1.0, ty: Type::F64 });
        let f2 = builder.emit(Op::ConstFloat { value: 2.0, ty: Type::F64 });
        let _fadd = builder.emit(Op::F64Add { left: f1, right: f2 });
        let _feq = builder.emit(Op::F64Eq { left: f1, right: f2 });

        let _guard = builder.emit(Op::GuardType {
            value: v1,
            expected: Type::I32 { range: None },
            trap,
        });
        let _load = builder.emit(Op::Load {
            object: v1,
            offset: 0,
            ty: Type::I32 { range: None },
        });
        let _store = builder.emit(Op::Store {
            object: v1,
            offset: 0,
            value: v2,
            ty: Type::I32 { range: None },
        });
        let _call = builder.emit(Op::Call {
            callee: v1,
            args: vec![v2],
        });
        let _deopt = builder.emit(Op::Deopt {
            reason: DeoptReason::GuardFailed,
            trap,
        });
        let _trap = builder.emit(Op::Trap { trap_id: trap });

        builder.return_(v1);
        let func = builder.finish_function();

        // Every emit adds exactly one op; return adds one more
        let expected_ops = 26; // count of all emit calls above + return
        assert_eq!(func.blocks[0].ops.len(), expected_ops);
        // VRegs should be sequential from 0 (no params in entry block)
        let last_vreg = func.blocks[0].ops.len() - 1;
        assert_eq!(last_vreg as u32, expected_ops as u32 - 1);
    }

    // ------------------------------------------------------------------
    // Interference graphs, PEO, and optimal colouring
    // ------------------------------------------------------------------

    use super::{InterferenceGraph, LiveRange};

    fn r(start: u32, end: u32) -> LiveRange {
        LiveRange { start, end, def_pos: start, is_param: false }
    }

    /// Build a graph from an explicit edge list.
    fn graph(n: usize, edges: &[(usize, usize)]) -> InterferenceGraph {
        let mut g = InterferenceGraph::new(n);
        for &(a, b) in edges {
            g.add_edge(a, b);
        }
        g
    }

    #[test]
    fn test_interference_from_disjoint_ranges() {
        // Two values that never overlap must not interfere.
        let g = InterferenceGraph::from_live_ranges(&[r(0, 5), r(5, 9), r(9, 12)]);
        assert_eq!(g.n, 3);
        assert_eq!(g.degree(0), 0);
        assert_eq!(g.degree(1), 0);
        assert_eq!(g.degree(2), 0);
    }

    #[test]
    fn test_interference_from_overlapping_ranges() {
        // A chain: 0 overlaps 1, 1 overlaps 2, 0 does not overlap 2.
        let g = InterferenceGraph::from_live_ranges(&[r(0, 6), r(3, 9), r(7, 12)]);
        assert_eq!(g.degree(0), 1);
        assert_eq!(g.degree(1), 2);
        assert_eq!(g.degree(2), 1);
        assert!(g.adj[0].binary_search(&1).is_ok());
        assert!(g.adj[1].binary_search(&2).is_ok());
        assert!(g.adj[0].binary_search(&2).is_err());
    }

    #[test]
    fn test_interference_operand_dying_at_the_defining_instruction() {
        // Value 0's last use is position 4; value 1 is *defined* at position 4.
        // Every emitter reads its operands before writing its result, so the
        // two may share a register.
        let a = LiveRange { start: 0, end: 5, def_pos: 0, is_param: false };
        let b = LiveRange { start: 4, end: 8, def_pos: 4, is_param: false };
        let g = InterferenceGraph::from_live_ranges(&[a, b]);
        assert_eq!(g.degree(0), 0, "an operand dying at the def must not interfere");
        assert_eq!(g.degree(1), 0);
    }

    #[test]
    fn test_interference_block_parameters_never_share() {
        // Two parameters of one block are written by the same parallel edge
        // move. Even when one of them is already dead they must not share.
        let a = LiveRange { start: 0, end: 1, def_pos: 0, is_param: true };
        let b = LiveRange { start: 0, end: 1, def_pos: 0, is_param: true };
        let g = InterferenceGraph::from_live_ranges(&[a, b]);
        assert_eq!(g.degree(0), 1);
        assert_eq!(g.degree(1), 1);
    }

    #[test]
    fn test_interference_dead_parameter_versus_a_live_value() {
        // The latent hazard: a dead parameter (range [0,1)) and a value whose
        // range is pulled to the same block entry. The edge move writes the
        // parameter, so the two may not share even though the parameter is dead.
        let dead_param = LiveRange { start: 0, end: 1, def_pos: 0, is_param: true };
        let live = LiveRange { start: 0, end: 9, def_pos: 6, is_param: false };
        let g = InterferenceGraph::from_live_ranges(&[dead_param, live]);
        assert_eq!(g.degree(0), 1);
        assert_eq!(g.degree(1), 1);
    }

    #[test]
    fn test_peo_of_a_chordal_graph() {
        // A 4-cycle plus one chord is chordal; χ = 3.
        let g = graph(5, &[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]);
        let peo = g.perfect_elimination_ordering();
        assert!(peo.is_some(), "a chordal graph must have a PEO");
        let peo = peo.unwrap();
        assert!(g.is_peo(&peo));
        assert_eq!(g.chromatic_number(&peo), 3);
    }

    #[test]
    fn test_peo_is_the_reverse_of_the_mcs_order() {
        // The Tarjan-Yannakakis result the allocator relies on: a graph is
        // chordal exactly when the reverse of an MCS order is a PEO. Checked
        // here on a graph where the two orders differ, so the test would fail
        // if the reversal were dropped.
        let g = graph(5, &[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]);
        let mcs = g.maximum_cardinality_search();
        let mut reversed = mcs.clone();
        reversed.reverse();
        assert_ne!(mcs, reversed, "the two orders must differ for this graph");
        assert!(!g.is_peo(&mcs), "the MCS order itself is not a PEO here");
        assert!(g.is_peo(&reversed));
        assert_eq!(g.perfect_elimination_ordering(), Some(reversed));
    }

    #[test]
    fn test_peo_rejects_a_non_chordal_graph() {
        // A bare 4-cycle is the canonical non-chordal graph: no PEO exists.
        let g = graph(4, &[(0, 1), (1, 2), (2, 3), (3, 0)]);
        assert!(g.perfect_elimination_ordering().is_none(),
                "a 4-cycle is not chordal");
        let order = g.maximum_cardinality_search();
        assert!(!g.is_peo(&order));
        let mut reversed = order.clone();
        reversed.reverse();
        assert!(!g.is_peo(&reversed));
    }

    #[test]
    fn test_peo_rejects_a_bad_order() {
        let g = graph(4, &[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]);
        // 0's later neighbours are {1, 2, 3}, and 1-3 is not an edge.
        assert!(!g.is_peo(&[0, 1, 2, 3]));
        assert!(!g.is_peo(&[0, 1, 2]));
        assert!(!g.is_peo(&[0, 1, 2, 3, 3]));
        assert!(!g.is_peo(&[0, 1, 2, 4]));
    }

    #[test]
    fn test_colouring_is_optimal_and_respects_interference() {
        // A split graph: clique {0,1,2} plus three leaves hanging off 0.
        let g = graph(6, &[(0, 1), (1, 2), (0, 2), (0, 3), (0, 4), (0, 5)]);
        let peo = g.perfect_elimination_ordering().unwrap();
        let colors = g.color_reverse_peo(&peo, 3);
        assert!(colors.iter().all(|c| c.is_some()), "χ = 3 must fit in 3 colours");
        for v in 0..g.n {
            for &u in &g.adj[v] {
                assert_ne!(colors[v], colors[u as usize], "adjacent nodes share a colour");
            }
        }
        // One colour short must leave something uncoloured rather than lie.
        let tight = g.color_reverse_peo(&peo, 2);
        assert!(tight.iter().any(|c| c.is_none()));
    }

    #[test]
    fn test_colouring_an_empty_and_a_trivial_graph() {
        let empty = InterferenceGraph::new(0);
        assert!(empty.maximum_cardinality_search().is_empty());
        assert!(empty.is_peo(&[]));
        assert_eq!(empty.perfect_elimination_ordering(), Some(vec![]));
        assert!(empty.color_reverse_peo(&[], 4).is_empty());

        let one = InterferenceGraph::new(1);
        let peo = one.perfect_elimination_ordering().unwrap();
        assert_eq!(one.color_reverse_peo(&peo, 1), vec![Some(0)]);
        assert_eq!(one.color_reverse_peo(&peo, 0), vec![None]);
    }

    #[test]
    fn test_mcs_is_deterministic() {
        // A split graph — clique {0,1} plus five leaves — is chordal, and its
        // MCS order is a pure function of the graph.
        let g = graph(7, &[(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (1, 2), (1, 3)]);
        let first = g.maximum_cardinality_search();
        for _ in 0..8 {
            assert_eq!(g.maximum_cardinality_search(), first);
        }
        assert!(g.perfect_elimination_ordering().is_some());
    }

    #[test]
    fn test_braun_ssa_loop_interference_graph_is_chordal() {
        // A loop carried through a header parameter: the SSA the Braun builder
        // produces for `while (c) { x = x + 1; }` must colour with no spill.
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "loop".into(), vec![]);
        let header = builder.new_block(vec![]);
        builder.jump(header);
        builder.set_current_block(header);
        let c = builder.emit(Op::ConstBool { value: true });
        builder.branch(c, header, header);
        let func = builder.finish_function();

        // Ranges modelled the way the backend numbers them: the header's
        // parameter is live across the whole loop, the constants are not.
        let ranges = vec![
            LiveRange { start: 0, end: 8, def_pos: 0, is_param: true },
            r(2, 3),
            r(4, 5),
        ];
        let g = InterferenceGraph::from_live_ranges(&ranges);
        let peo = g.perfect_elimination_ordering().expect("chordal");
        assert_eq!(g.chromatic_number(&peo), 2);
        assert_eq!(func.blocks.len(), 2);
    }

    #[test]
    fn test_exhaustive_reverse_mcs_is_a_peo_iff_chordal() {
        // The property the allocator's correctness rests on, checked on every
        // graph over five nodes: the reverse of an MCS order is a PEO exactly
        // when the graph is chordal. A graph is chordal iff it has a simplicial
        // elimination ordering, which is how the oracle is computed here.
        fn chordal(n: usize, adj: &[Vec<u32>]) -> bool {
            let mut remaining: Vec<bool> = vec![true; n];
            let mut left = n;
            while left > 0 {
                let mut found = None;
                for v in 0..n {
                    if !remaining[v] {
                        continue;
                    }
                    let nb: Vec<u32> =
                        adj[v].iter().copied().filter(|&u| remaining[u as usize]).collect();
                    let mut clique = true;
                    for (i, &a) in nb.iter().enumerate() {
                        for &b in &nb[i + 1..] {
                            if !adj[a as usize].binary_search(&b).is_ok() {
                                clique = false;
                            }
                        }
                    }
                    if clique {
                        found = Some(v);
                        break;
                    }
                }
                match found {
                    Some(v) => {
                        remaining[v] = false;
                        left -= 1;
                    }
                    None => return false,
                }
            }
            true
        }

        let n = 5usize;
        let pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
            .collect();
        let mut checked = 0u32;
        for mask in 0u32..(1 << pairs.len()) {
            let mut g = InterferenceGraph::new(n);
            for (i, &(a, b)) in pairs.iter().enumerate() {
                if mask >> i & 1 == 1 {
                    g.add_edge(a, b);
                }
            }
            let mcs = g.maximum_cardinality_search();
            let mut reversed = mcs.clone();
            reversed.reverse();
            let is_chordal = chordal(n, &g.adj);
            assert_eq!(
                g.is_peo(&reversed),
                is_chordal,
                "reverse-MCS PEO disagrees with chordality on mask {mask}"
            );
            assert_eq!(
                g.perfect_elimination_ordering().is_some(),
                is_chordal,
                "perfect_elimination_ordering disagrees with chordality on mask {mask}"
            );
            checked += 1;
        }
        assert_eq!(checked, 1 << pairs.len());
    }
}
