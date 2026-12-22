// JX-VM Register Bytecode Format — Phase 1.2 (AGENTS.md §9 Agent 3)
//
// Per spec/bytecode-semantics.md §0/§1 and FINAL.md §3.1:
//   - compact register-based bytecode with explicit operand registers
//     (see `vm/opcodes.rs`);
//   - compact constant/literal pool per function (`constants`);
//   - explicit basic blocks and branch targets (`blocks`, `BlockId`);
//   - suspension-ready bytecode PC (`Pc`, encodable as u64 for
//     continuation state — FINAL.md §3.1 "bytecode PC suitable for
//     suspension/continuation");
//   - source-location mappings stored separately/compressed (`src_map`,
//     flat-instruction-index → line; populated by the frontend in Phase 2);
//   - explicit exception-handler metadata (`handlers`);
//   - explicit call/allocation/safepoint markers (`markers`);
//   - versioned encoding + structural verifier (`BYTECODE_VERSION`,
//     `vm/verify.rs`, `encode`/`decode` via serde + bincode).
//
// Determinism: all structures are plain data; `encode` is byte-deterministic
// for a given module (bincode, fixed layout).

use serde::{Deserialize, Serialize};

use crate::runtime::value::Value;
use crate::vm::opcodes::{BlockId, ConstIdx, FuncIdx, Instr, Opcode, Reg};

/// Encoding version. Bump on any incompatible format change; `decode` and the
/// verifier reject any other version (spec §2 item 6).
///
/// v4 adds the `CallMethodConst` instruction (constant-pool method key, the
/// `CallMethod` twin of `GetPropConst`). The change is additive in the
/// instruction stream but NOT backward compatible: a decoder built before v4
/// reads the new opcode's operands as a different instruction, so packages and
/// artifacts carrying it must be rejected rather than misread.
pub const BYTECODE_VERSION: u32 = 4; // CallMethodConst (const-pool method key)

/// A constant/literal pool entry (spec §1.1: number/BigInt/string/symbol/bool/
/// null/undefined literals live here; `Const`/`Str` reference it by index).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Constant {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Null,
    Undefined,
    /// ECMAScript strings may contain unpaired UTF-16 surrogates.
    Utf16(Vec<u16>),
}

impl Constant {
    /// The runtime value this constant denotes (canonical helper: literal →
    /// value, FINAL.md §3.3).
    pub fn to_value(&self) -> Value {
        match self {
            Constant::Int(i) => {
                if *i >= i32::MIN as i64 && *i <= i32::MAX as i64 {
                    Value::Int(*i as i32)
                } else {
                    Value::Float(*i as f64)
                }
            }
            Constant::Float(f) => Value::Float(*f),
            Constant::Str(s) => Value::String(s.clone().into()),
            Constant::Bool(b) => Value::Bool(*b),
            Constant::Null => Value::Null,
            Constant::Undefined => Value::Undefined,
            Constant::Utf16(u) => Value::from_utf16_units(u.clone()),
        }
    }
}

/// A bytecode program counter: block id + instruction offset within the block.
/// Encodable as a flat u64 so a suspended frame can serialize its PC into a
/// continuation (FINAL.md §3.1, §13 continuation model).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Pc {
    pub block: BlockId,
    pub offset: u32,
}

impl Pc {
    pub fn new(block: BlockId, offset: u32) -> Pc {
        Pc { block, offset }
    }
    /// Flat encoding for suspension/continuation state.
    pub fn to_u64(self) -> u64 {
        ((self.block as u64) << 32) | self.offset as u64
    }
    pub fn from_u64(v: u64) -> Pc {
        Pc { block: (v >> 32) as u32, offset: v as u32 }
    }
}

/// One explicit basic block. Its id is its index in `BytecodeFunction::blocks`.
/// A block must be non-empty and end with a terminator instruction (verifier
/// enforces this: "no fallthrough into nowhere", spec §2 item 1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub instrs: Vec<Instr>,
}

/// Explicit marker kinds (FINAL.md §3.1: "explicit call, allocation and
/// safepoint markers"). The verifier requires a marker at the PC of every
/// instruction whose opcode has the corresponding property, and rejects
/// markers at PCs that do not require them (spec §2 item 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MarkerKind {
    /// A call site (user/host code may run — IC slot, reentrancy).
    Call,
    /// An allocation site (GC safepoint).
    Alloc,
    /// A safepoint (loop back-edge / OSR poll).
    Safepoint,
    /// A source catch (never entered for a return/break/continue).
    CatchHandler,
    /// The exact synthetic rethrow that resumes an abrupt completion
    /// saved on entry to the specified cleanup handler.
    FinallyResume { handler: Pc },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Marker {
    pub pc: Pc,
    pub kind: MarkerKind,
}

/// Exception-handler metadata (spec §1.8, §2 item 4): the protected PC range
/// `[start, end)` transfers to `handler` (a block whose first instruction is
/// `Catch`) with the pending exception bound to `catch_reg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Handler {
    pub start: Pc,
    pub end: Pc,
    pub handler: Pc,
    pub catch_reg: Reg,
}

/// One compiled function: register-file size, constant pool, explicit blocks,
/// handler table, marker table, compressed source map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BytecodeFunction {
    pub name: String,
    /// Number of parameter registers: regs `0..param_count` are bound to the
    /// call arguments at frame entry.
    pub param_count: u32,
    /// Register-file size; every register operand must be `< register_count`.
    pub register_count: u32,
    pub constants: Vec<Constant>,
    pub blocks: Vec<Block>,
    pub handlers: Vec<Handler>,
    pub markers: Vec<Marker>,
    /// Compressed source mapping: (flat instruction index, source line).
    /// Stored separately from the instruction stream per FINAL.md §3.1.
    pub src_map: Vec<(u32, u32)>,
}

impl BytecodeFunction {
    /// Flat instruction index of a PC (for `src_map` and diagnostics).
    pub fn flat_index(&self, pc: Pc) -> Option<u32> {
        let mut flat = 0u32;
        for (b, block) in self.blocks.iter().enumerate() {
            if b as u32 == pc.block {
                return flat.checked_add(pc.offset);
            }
            flat = flat.checked_add(block.instrs.len() as u32)?;
        }
        None
    }

    pub fn instr_at(&self, pc: Pc) -> Option<&Instr> {
        self.blocks.get(pc.block as usize)?.instrs.get(pc.offset as usize)
    }

    /// Constant pool index for `c`, inserting it if new (deterministic: first
    /// occurrence order).
    pub fn const_index(&mut self, c: Constant) -> ConstIdx {
        if let Some(i) = self.constants.iter().position(|x| *x == c) {
            return i as u32;
        }
        self.constants.push(c);
        (self.constants.len() - 1) as u32
    }
}

/// Upper bound on the flat instruction count of a function that gets a
/// precomputed per-site index.
///
/// The index costs one `u32` per instruction, so this bounds a single
/// function's sidecar map at 4 MiB. A function larger than this simply keeps
/// the existing generic property path — never a wrong answer, only an
/// unoptimised one. No real function reaches it (1,048,576 bytecode
/// instructions in one body).
pub const MAX_INDEXED_INSTRS: u32 = 1 << 20;

/// Precomputed flat-PC → inline-cache-site index for ONE immutable
/// `BytecodeFunction`.
///
/// Why this exists: `Pc` is `(block, offset)`, and `BytecodeFunction::
/// flat_index` walks every block to flatten it — O(block_count) per property
/// access, which erases the gain a per-site IC is supposed to deliver
/// (audit finding 5). A function's blocks are immutable once compiled, so the
/// block base offsets and the site map are computed ONCE and shared.
///
/// This is DERIVED, RUNTIME-ONLY data:
///   * it is not a field of `BytecodeFunction` (that struct stays plain,
///     serializable, and immutable);
///   * it is never serialized into a package or artifact;
///   * it carries no IC state — only the static PC → site-index mapping.
///
/// Determinism: `build` is a pure function of the function's instruction
/// stream and constant pool.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PcSiteTable {
    /// Interleaved `(base, len)` per block: `spans[2*b]` is the flat index at
    /// which block `b` starts, `spans[2*b+1]` its instruction count. One
    /// allocation, so a site lookup touches one cache line for the block
    /// bounds instead of two.
    spans: Vec<u32>,
    /// Total instruction count (== `flat_site.len()` when indexed).
    total: u32,
    /// `flat_pc + 1` for every IC-eligible property site, `0` elsewhere.
    /// Empty when the function has no eligible site or exceeds
    /// `MAX_INDEXED_INSTRS`.
    flat_site: Vec<u32>,
    /// Number of IC sites (== the largest entry in `flat_site`).
    site_count: u32,
}

impl PcSiteTable {
    /// A table that admits no site: every `site_of` answers `None`.
    pub fn empty() -> PcSiteTable {
        PcSiteTable::default()
    }

    /// True when this table indexes at least one property site.
    pub fn is_indexed(&self) -> bool {
        !self.flat_site.is_empty()
    }

    /// Number of IC sites this function's bytecode contains.
    pub fn site_count(&self) -> u32 {
        self.site_count
    }

    /// The constant-pool key index of the property site at `pc`, if `pc` is an
    /// IC-eligible `GetPropConst`/`SetPropConst` with a `Str` constant key.
    ///
    /// `Utf16` (lone-surrogate) keys are deliberately NOT admitted: they have
    /// no `&str` fast lane, so they keep the existing generic path unchanged.
    fn site_key_const(func: &BytecodeFunction, instr: &Instr) -> Option<ConstIdx> {
        let key = match instr {
            Instr::GetPropConst { key, .. } | Instr::SetPropConst { key, .. } => *key,
            _ => return None,
        };
        match func.constants.get(key as usize) {
            Some(Constant::Str(_)) => Some(key),
            _ => None,
        }
    }

    /// Build the site index for `func`.
    ///
    /// Two passes: the first counts eligible sites so the flat map is only
    /// allocated for functions that actually have one (the common case is a
    /// handful of sites in a small function).
    pub fn build(func: &BytecodeFunction) -> PcSiteTable {
        let mut spans = Vec::with_capacity(func.blocks.len() * 2);
        let mut total: u32 = 0;
        for block in &func.blocks {
            let len = block.instrs.len() as u32;
            spans.push(total);
            spans.push(len);
            total = match total.checked_add(len) {
                Some(t) => t,
                None => return PcSiteTable::empty(),
            };
        }
        if total == 0 || total > MAX_INDEXED_INSTRS {
            return PcSiteTable::empty();
        }
        let mut site_count: u32 = 0;
        for block in &func.blocks {
            for instr in &block.instrs {
                if Self::site_key_const(func, instr).is_some() {
                    site_count += 1;
                }
            }
        }
        if site_count == 0 {
            return PcSiteTable::empty();
        }
        let mut flat_site = vec![0u32; total as usize];
        let mut flat: u32 = 0;
        let mut next_site: u32 = 0;
        for block in &func.blocks {
            for instr in &block.instrs {
                if Self::site_key_const(func, instr).is_some() {
                    next_site += 1;
                    flat_site[flat as usize] = next_site;
                }
                flat += 1;
            }
        }
        PcSiteTable { spans, total, flat_site, site_count: next_site }
    }

    /// Flat instruction index of `pc` — O(1) (block base + offset).
    ///
    /// `None` when the block or the offset is outside the function, so a
    /// malformed PC can never index a neighbouring block's site.
    #[inline]
    pub fn flat_index(&self, pc: Pc) -> Option<u32> {
        let b = pc.block as usize;
        let base = *self.spans.get(b * 2)?;
        let len = *self.spans.get(b * 2 + 1)?;
        if pc.offset >= len {
            return None;
        }
        base.checked_add(pc.offset)
    }

    /// Site index of the property site at `pc`, or `None` when `pc` is not an
    /// IC-eligible property site (or is out of range).
    #[inline]
    pub fn site_of(&self, pc: Pc) -> Option<u32> {
        let flat = self.flat_index(pc)? as usize;
        let tagged = *self.flat_site.get(flat)?;
        if tagged == 0 {
            None
        } else {
            Some(tagged - 1)
        }
    }

    /// Retire the site at `pc`: later `site_of` calls answer `None`, so the
    /// interpreter stops resolving (and probing) it entirely.
    ///
    /// Used when a site has proved it can never serve the own-DATA fast path
    /// (see `ic::vm_ic::FRUITLESS_MISS_LIMIT`). Retiring is safe: the caller
    /// then runs the unchanged generic lane, which is the correctness floor.
    pub fn retire_site(&mut self, pc: Pc) {
        if let Some(flat) = self.flat_index(pc) {
            if let Some(slot) = self.flat_site.get_mut(flat as usize) {
                *slot = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Per-function saturating execution feedback (sidecar, never in BytecodeFunction)
// ---------------------------------------------------------------------------

/// Upper bound on the block count of a function that gets a feedback sidecar.
///
/// The sidecar costs one byte of loop-header bitmap plus two bytes of
/// saturating counter per block, so this bounds a single function's feedback
/// at 192 KiB. A function larger than this simply keeps the generic path —
/// never a wrong answer, only an unoptimised one. No real function reaches it
/// (65,536 basic blocks in one body).
pub const MAX_FEEDBACK_BLOCKS: u32 = 1 << 16;

/// Saturating execution counter.
///
/// 65,535 is far past every admission threshold this module uses, so the
/// counter saturates rather than wraps: a wrap could make a hot loop look
/// cold again, and "cold" is the only answer that changes behaviour.
pub type SatCount = u16;

/// A function body must be entered at least this many times before its
/// property sites are admitted to the quickened lane.
///
/// Admission is a one-way, monotone decision: once a function is hot it stays
/// hot for the life of the sidecar, so the threshold is crossed at most once
/// per function and the branch that tests it is perfectly predicted after it.
pub const HOT_FUNCTION_ENTRIES: SatCount = 16;

/// A loop must execute at least this many backedges before it counts as hot.
pub const HOT_LOOP_BACKEDGES: SatCount = 128;

/// Per-function saturating execution feedback: how many times the body was
/// entered, and how many times each loop ran.
///
/// This is DERIVED, RUNTIME-ONLY data, exactly like `PcSiteTable`:
///   * it is not a field of `BytecodeFunction` (that struct stays plain,
///     serializable and immutable — verified bytecode is never rewritten);
///   * it is never serialized into a package or artifact;
///   * it is dropped wholesale when the installed module arena changes
///     identity, and re-validated against the live function's structural
///     fingerprint before use.
///
/// The counters are ADVISORY ONLY. Every consumer treats "not yet hot" as
/// "run the unchanged generic lane", so a stale, missing or wrong counter can
/// never change an observable result — only how fast it is produced.
///
/// Determinism: `build` is a pure function of the instruction stream.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FunctionFeedback {
    /// Structural fingerprint of the function this was built from, re-checked
    /// on every use (same discipline as `PcSiteTable`'s consumers).
    pub blocks_len: u32,
    pub constants_len: u32,
    /// Saturating count of entries into this function's body.
    pub entries: SatCount,
    /// Saturating count of executed backedges, indexed by block id. Only a
    /// loop header's slot is ever non-zero. Empty when the function contains
    /// no loop, so a loop-free function pays one length test and nothing else.
    pub backedges: Vec<SatCount>,
    /// `true` for a block that is the target of a backedge (a loop header).
    /// Parallel in spirit to `backedges`: empty exactly when it is.
    pub loop_headers: Vec<bool>,
}

impl FunctionFeedback {
    /// Build the feedback sidecar for `func`.
    ///
    /// A loop header is a block that some LATER block branches to. That is a
    /// pure function of the instruction stream, so it is computed once here
    /// rather than re-derived per branch, and it is exact for every layout the
    /// lowerer produces (a loop's header always precedes its body).
    pub fn build(func: &BytecodeFunction) -> FunctionFeedback {
        let blocks_len = func.blocks.len() as u32;
        // An empty or oversized function still gets its REAL fingerprint, so
        // `matches` accepts it and the consumer never rebuilds it on every
        // access. It simply carries no per-block state, so nothing is counted.
        if blocks_len == 0 || blocks_len > MAX_FEEDBACK_BLOCKS {
            return FunctionFeedback {
                blocks_len,
                constants_len: func.constants.len() as u32,
                entries: 0,
                backedges: Vec::new(),
                loop_headers: Vec::new(),
            };
        }
        let mut loop_headers = vec![false; blocks_len as usize];
        let mut any = false;
        for (b, block) in func.blocks.iter().enumerate() {
            for instr in &block.instrs {
                for target in instr.branch_targets() {
                    // A branch to a strictly later block is a forward edge; a
                    // branch to an earlier (or own) block is a backedge, and
                    // its target is the loop header.
                    if (target as usize) < b {
                        loop_headers[target as usize] = true;
                        any = true;
                    }
                }
            }
        }
        if !any {
            // Loop-free function: no per-block state at all.
            return FunctionFeedback {
                blocks_len,
                constants_len: func.constants.len() as u32,
                entries: 0,
                backedges: Vec::new(),
                loop_headers: Vec::new(),
            };
        }
        FunctionFeedback {
            blocks_len,
            constants_len: func.constants.len() as u32,
            entries: 0,
            backedges: vec![0; blocks_len as usize],
            loop_headers,
        }
    }

    /// True when this sidecar still describes `func`.
    #[inline]
    pub fn matches(&self, func: &BytecodeFunction) -> bool {
        self.blocks_len == func.blocks.len() as u32
            && self.constants_len == func.constants.len() as u32
    }

    /// True when `block` is a loop header, i.e. a backedge target.
    ///
    /// `false` for every block of a loop-free function, and for an
    /// out-of-range block, so a malformed target can never index a
    /// neighbouring block's counter.
    #[inline]
    pub fn is_loop_header(&self, block: u32) -> bool {
        match self.loop_headers.get(block as usize) {
            Some(true) => true,
            _ => false,
        }
    }

    /// Record one entry into this function's body. Saturating.
    #[inline]
    pub fn note_entry(&mut self) {
        self.entries = self.entries.saturating_add(1);
    }

    /// Record one execution of the backedge into `block`. Saturating, and a
    /// no-op for a block that is not a loop header.
    #[inline]
    pub fn note_backedge(&mut self, block: u32) {
        if let Some(slot) = self.backedges.get_mut(block as usize) {
            *slot = slot.saturating_add(1);
        }
    }

    /// Executed-backedge count of the loop headed by `block`.
    #[inline]
    pub fn loop_heat(&self, block: u32) -> SatCount {
        self.backedges.get(block as usize).copied().unwrap_or(0)
    }

    /// True when this function has proved hot: entered often enough, or
    /// containing a loop that has run often enough.
    #[inline]
    pub fn is_hot(&self) -> bool {
        self.entries >= HOT_FUNCTION_ENTRIES
            || self
                .backedges
                .iter()
                .any(|&n| n >= HOT_LOOP_BACKEDGES)
    }
}

/// A whole module: versioned function table + entry point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BytecodeModule {
    pub version: u32,
    pub functions: Vec<BytecodeFunction>,
    /// Index of the top-level ("<main>") function in `functions`.
    pub entry: FuncIdx,
}

impl BytecodeModule {
    pub fn new(functions: Vec<BytecodeFunction>, entry: FuncIdx) -> BytecodeModule {
        BytecodeModule { version: BYTECODE_VERSION, functions, entry }
    }

    /// Versioned encoding (serde + bincode, already crate dependencies).
    /// Byte-deterministic for a given module.
    pub fn encode(&self) -> Vec<u8> {
        // bincode 1.3 default config: fixed-width, little-endian, no varint.
        bincode::serialize(self).expect("BytecodeModule is plain serializable data")
    }

    /// Decode + version check (spec §2 item 6: "versioned encoding accepted").
    pub fn decode(bytes: &[u8]) -> Result<BytecodeModule, String> {
        let m: BytecodeModule =
            bincode::deserialize(bytes).map_err(|e| format!("bytecode decode failed: {e}"))?;
        if m.version != BYTECODE_VERSION {
            return Err(format!(
                "bytecode version mismatch: got {}, expected {}",
                m.version, BYTECODE_VERSION
            ));
        }
        Ok(m)
    }
}

// ----------------------------------------------------------------------
// Predecoded instruction stream (VM plan P4 — dispatch overhead)
//
// `Instr` is a tagged enum whose variants carry a variable number of
// operands, and a function's instructions live in a `Vec<Block>` of
// `Vec<Instr>`. Reaching one instruction therefore costs a block bounds
// check, an instruction bounds check and an enum-discriminant match, and
// the interpreter re-resolves the active frame around it on every step.
//
// A `BytecodeFunction` is immutable once compiled (dynamic `eval`/`Function`
// and module merging install a brand-new `Rc<BytecodeModule>`; the only
// in-place `Rc::make_mut` writes the scalar `entry` field). So the whole
// instruction stream can be flattened ONCE into fixed-width records that
// the dispatch loop reads with a single bounds check and a dense opcode
// jump table.
//
// This is DERIVED, RUNTIME-ONLY data, exactly like `PcSiteTable`:
//   * it is not a field of `BytecodeFunction` (that struct stays plain,
//     serializable and immutable);
//   * it is never serialized into a package or artifact;
//   * a stale entry is impossible: the interpreter drops the whole cache
//     when the module arena changes identity, and re-validates each entry
//     against the live function's structural fingerprint before use.
//
// Determinism: `DecodedFunction::build` is a pure function of the
// instruction stream.
// ----------------------------------------------------------------------

/// One predecoded instruction: a fixed-width opcode plus its operands,
/// flattened out of the `Instr` enum.
///
/// Operand slots are positional and reused across opcodes; `vm/opcodes.rs`
/// documents what each opcode's real operands are, and
/// `DecodedFunction::build` is the single place that maps them. Every
/// opcode the interpreter executes inline in its predecoded loop has an
/// explicit arm there, so a mis-decoded operand cannot reach that loop.
///
/// This is the COLD, reassembled form: one 20-byte aggregate, built on
/// demand by [`DecodedArena::instr`] from the split hot/cold storage below.
/// It exists so that callers that want all five fields at once (diagnostics,
/// tests, and the single-step lane) keep a single plain value; it is NOT what
/// the dispatch loop reads.
///
/// The split exists because this 20-byte aggregate cannot be held in
/// registers: a fetch that produces it is a store-to-stack of every field
/// followed by a re-copy of the whole record (the epoch's disassembly showed
/// five loads, six stores for the scalarized form, then a further five loads
/// and six stores to rebuild the contiguous 20 bytes), and each arm then
/// reloaded its own fields from those stack slots. See [`DecodedHot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedInstr {
    pub op: Opcode,
    pub dst: Reg,
    pub a: Reg,
    pub b: Reg,
    /// Opcode-specific scalar: constant index, block id, function id, bool,
    /// `skip` count, or `u32::MAX` for an absent `Option<Reg>`.
    pub aux: u32,
}

/// The HOT prefix of one predecoded instruction: exactly 16 bytes.
///
/// This is what the dispatch loop actually reads, and it is sized so that the
/// whole fetch is two aligned 8-byte loads that stay in registers:
///
/// ```text
///   offset 0 .. 8   : op (u8) + 3 pad + dst   -> ONE 8-byte load
///   offset 8 .. 16  : a + aux                 -> ONE 8-byte load
/// ```
///
/// `op`, `dst`, `a` and `aux` are the fields the epoch's inline arms touch;
/// the census of the dispatch-heavy workloads shows the remaining operand
/// `b` is needed by well under a third of dispatched instructions (Richards:
/// 29 % of all opcodes, versus 48 % for `aux`), so it lives in the parallel
/// [`DecodedArena::bs`] array and is loaded only by the arms that read it.
///
/// `#[repr(C)]` pins the layout, so the record never grows a hidden tail and
/// the two-load shape above is a property of the type rather than of the
/// current compiler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct DecodedHot {
    pub op: Opcode,
    pub dst: Reg,
    pub a: Reg,
    /// Same opcode-specific scalar as [`DecodedInstr::aux`].
    pub aux: u32,
}

impl DecodedHot {
    /// Build the hot prefix of one decoded instruction.
    #[inline]
    pub const fn new(op: Opcode, dst: Reg, a: Reg, aux: u32) -> DecodedHot {
        DecodedHot { op, dst, a, aux }
    }

    /// The full 20-byte record this prefix belongs to, with `b` supplied by
    /// the caller (the cold side of the split).
    #[inline]
    pub const fn with_b(self, b: Reg) -> DecodedInstr {
        DecodedInstr { op: self.op, dst: self.dst, a: self.a, b, aux: self.aux }
    }
}

impl Default for DecodedInstr {
    #[inline]
    fn default() -> DecodedInstr {
        DecodedInstr { op: Opcode::PopEnv, dst: 0, a: 0, b: 0, aux: 0 }
    }
}

/// Where one function's decode lives inside a [`DecodedArena`].
///
/// Offsets, not pointers: appending another function's decode to the arena
/// never moves an existing one's data, so a cached entry stays valid for the
/// life of the arena (which is dropped wholesale when the module arena
/// changes identity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecodedEntry {
    /// Offset of this function's instructions in `DecodedArena::instrs`.
    pub start: u32,
    /// Instruction count.
    pub len: u32,
    /// Offset of this function's block-start table in `DecodedArena::blocks`.
    pub bstart: u32,
    /// Number of blocks.
    pub blen: u32,
    /// Structural fingerprint of the function this was built from, re-checked
    /// before every use so an arena rewrite can never leave a stale decode
    /// behind (same discipline as `PcSiteTable`'s consumers).
    pub blocks_len: u32,
    pub constants_len: u32,
}

/// The interpreter's whole predecoded instruction store.
///
/// One flat `instrs` arena plus one flat `blocks` arena, indexed by
/// per-function [`DecodedEntry`] records. Flattening across functions (rather
/// than one `Vec` per function behind a `Box`) is what makes the hot lookup
/// cheap: reaching an instruction is `entries[fid]` → `instrs[start + flat]`,
/// with no per-function allocation to chase.
///
/// DERIVED, RUNTIME-ONLY data, exactly like `PcSiteTable`:
///   * it is never a field of `BytecodeFunction` (that struct stays plain,
///     serializable and immutable);
///   * it is never serialized into a package or artifact;
///   * the interpreter drops the whole arena when the installed module arena
///     changes identity, and re-validates each entry's fingerprint.
///
/// Determinism: `entry_for` is a pure function of the instruction stream.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecodedArena {
    /// Every function's hot prefixes, back to back in function order. 16 bytes
    /// per instruction, so four records share a cache line.
    pub instrs: Vec<DecodedHot>,
    /// The `b` operand of every flat instruction, parallel to `instrs`.
    ///
    /// The cold half of the split: `b` is the one operand the epoch's inline
    /// arms read least often (Richards: 29 % of dispatched opcodes, against
    /// 48 % for `aux`), so it is fetched only by the arms that name it and the
    /// hot stream stays half as wide.
    ///
    /// Always exactly as long as `instrs`: both are appended once per decoded
    /// instruction in `entry_for` and truncated together on the empty-function
    /// path, so `instrs[i]` and `bs[i]` always describe the same instruction.
    pub bs: Vec<u32>,
    /// Every function's block-start table, back to back. Block `b` of the
    /// function owning `[bstart, bstart + blen)` starts at flat index
    /// `blocks[bstart + b]`; the table is followed by the function's total
    /// instruction count, so a block's end is the next entry (or the total).
    pub blocks: Vec<u32>,
    /// Per-function entries, indexed by function id.
    pub entries: Vec<Option<DecodedEntry>>,
    /// Inline-cache site index + 1 for every flat instruction, `0` elsewhere.
    /// Parallel to `instrs`, so a site resolves with ONE bounds check and ONE
    /// load instead of re-walking the function's blocks and re-validating the
    /// sidecar fingerprint on every property access.
    ///
    /// Built only when the caller asks for it (`entry_for(.., with_sites)`),
    /// so a run with the feedback sidecar disabled pays nothing for it. It is
    /// DERIVED, RUNTIME-ONLY data like the rest of this arena: never a field
    /// of `BytecodeFunction`, never serialized, and dropped with the arena.
    ///
    /// The numbering is `PcSiteTable`'s, produced by the same pure function of
    /// the instruction stream, so it stays valid across a sidecar rebuild
    /// (which recomputes the identical numbering).
    pub sites: Vec<u32>,
}

impl DecodedArena {
    /// Flatten `func` and append it to the arena, returning its entry.
    ///
    /// A pure append: it never reuses or rewrites an existing entry, so two
    /// structurally similar functions can never be conflated. The caller
    /// decides whether a rebuild is needed by comparing the cached entry's
    /// fingerprint against the live function.
    ///
    /// `with_sites` also fills the parallel `sites` map (flat instruction →
    /// IC site index + 1). It is built in the same pass, so asking for it
    /// costs one extra `u32` store per IC-eligible instruction and nothing
    /// per any other instruction.
    ///
    /// `None` when the function is empty or its flat instruction count does
    /// not fit `u32`; the caller then keeps the existing generic path, which
    /// is always correct.
    pub fn entry_for(&mut self, func: &BytecodeFunction, with_sites: bool) -> Option<DecodedEntry> {
        let start = u32::try_from(self.instrs.len()).ok()?;
        let bstart = u32::try_from(self.blocks.len()).ok()?;
        let sites_start = self.sites.len();
        let mut len: u32 = 0;
        let mut block_starts = Vec::with_capacity(func.blocks.len() + 1);
        let mut next_site: u32 = 0;
        for block in &func.blocks {
            block_starts.push(len);
            for instr in &block.instrs {
                len = len.checked_add(1)?;
                let d = DecodedFunction::decode_one(instr);
                self.instrs.push(DecodedHot::new(d.op, d.dst, d.a, d.aux));
                self.bs.push(d.b);
                if with_sites {
                    // Same admission rule as `PcSiteTable::build`: only a
                    // `GetPropConst`/`SetPropConst` with a `Str` constant key
                    // is a site, so the two numberings agree by construction.
                    let site = if PcSiteTable::site_key_const(func, instr).is_some() {
                        next_site += 1;
                        next_site
                    } else {
                        0
                    };
                    self.sites.push(site);
                }
            }
        }
        if len == 0 {
            // Nothing was appended for this function; undo the partial site
            // and `b` writes so the parallel arrays stay exactly the same
            // length as `instrs`.
            if with_sites {
                self.sites.truncate(sites_start);
            }
            self.bs.truncate(start as usize);
            return None;
        }
        // Both parallel arrays describe exactly the decoded instructions.
        debug_assert_eq!(self.instrs.len(), self.bs.len());
        // The block-start table is terminated by the total, so a block's end
        // is the next table entry.
        block_starts.push(len);
        // Jmp/LoopPoll have unused dst/b operands; Jcc uses only a/aux.
        // Encode the already-validated target's absolute flat start and
        // instruction count into those two otherwise-idle fields: the flat
        // start in the hot record's `dst`, the block's length in the cold
        // `b` array. The source bytecode remains unchanged, and an invalid
        // target gets a sentinel and must still take the canonical error path.
        for i in start as usize..start as usize + len as usize {
            if matches!(self.instrs[i].op, Opcode::Jmp | Opcode::LoopPoll | Opcode::Jcc) {
                let index = self.instrs[i].aux as usize;
                let encoded = match (
                    block_starts.get(index),
                    block_starts.get(index.saturating_add(1)),
                ) {
                    (Some(&base), Some(&end)) => start.checked_add(base).map(|flat| (flat, end - base)),
                    _ => None,
                };
                match encoded {
                    Some((flat, count)) => {
                        self.instrs[i].dst = flat;
                        self.bs[i] = count;
                    }
                    None => self.instrs[i].dst = u32::MAX,
                }
            }
        }
        self.blocks.extend_from_slice(&block_starts);
        Some(DecodedEntry {
            start,
            len,
            bstart,
            blen: func.blocks.len() as u32,
            blocks_len: func.blocks.len() as u32,
            constants_len: func.constants.len() as u32,
        })
    }

    /// True when `entry` still describes `func`.
    #[inline]
    pub fn entry_matches(entry: &DecodedEntry, func: &BytecodeFunction) -> bool {
        entry.blocks_len == func.blocks.len() as u32
            && entry.constants_len == func.constants.len() as u32
    }

    /// The flat index at which block `b` of the function owning `entry`
    /// starts, and that block's instruction count.
    ///
    /// `None` when `b` is outside the function, so a malformed PC can never
    /// index a neighbouring function's instructions.
    #[inline]
    pub fn block_span(&self, entry: &DecodedEntry, b: u32) -> Option<(u32, u32)> {
        let i = entry.bstart.checked_add(b)? as usize;
        let base = *self.blocks.get(i)?;
        let end = *self.blocks.get(i + 1)?;
        Some((entry.start + base, end - base))
    }

    /// The decoded instruction at flat index `flat`, reassembled from the hot
    /// prefix and the cold `b` array.
    ///
    /// The COLD accessor: it rebuilds a 20-byte aggregate, so the dispatch loop
    /// does not use it (see [`DecodedArena::hot_at`]). Diagnostics, the
    /// single-step lane and tests read it.
    #[inline]
    pub fn instr(&self, flat: u32) -> Option<DecodedInstr> {
        let h = self.instrs.get(flat as usize)?;
        Some(h.with_b(self.bs[flat as usize]))
    }

    /// The hot 16-byte prefix at flat index `flat`.
    ///
    /// The dispatch loop's fetch: one bounds check and a reference, from which
    /// the four hot fields are read straight into registers. No 20-byte
    /// aggregate is ever formed on this path.
    #[inline]
    pub fn hot_at(&self, flat: u32) -> Option<&DecodedHot> {
        self.instrs.get(flat as usize)
    }

    /// The `b` operand at flat index `flat`.
    ///
    /// Only valid for a `flat` this arena already answered for with
    /// [`Self::hot_at`]: `bs` is exactly as long as `instrs`, so the bounds
    /// check the caller already paid covers this index.
    #[inline]
    pub fn b_at(&self, flat: u32) -> Reg {
        self.bs[flat as usize]
    }

    /// True when `flat` names a decoded instruction in this arena.
    #[inline]
    pub fn valid_flat(&self, flat: u32) -> bool {
        (flat as usize) < self.instrs.len()
    }

    /// The inline-cache site index at flat index `flat`, or `None` when that
    /// instruction is not an IC-eligible property site.
    ///
    /// One bounds check and one load: this is the whole point of the parallel
    /// map, and it is what lets the dispatch epoch resolve a site without
    /// re-walking the function's blocks or re-validating a fingerprint.
    ///
    /// `None` also answers when the map was not built for this arena (the
    /// feedback sidecar is disabled), so the caller keeps the generic
    /// resolution path rather than guessing.
    #[inline]
    pub fn site_of(&self, flat: u32) -> Option<u32> {
        match self.sites.get(flat as usize) {
            Some(&0) | None => None,
            Some(&n) => Some(n - 1),
        }
    }

    /// True when this arena carries the parallel site map.
    #[inline]
    pub fn has_sites(&self) -> bool {
        !self.sites.is_empty()
    }
}

/// The flattened, predecoded form of ONE immutable `BytecodeFunction`.
///
/// Retained as the single place that maps an `Instr` onto its fixed-width
/// record; [`DecodedArena`] owns the flattened storage.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecodedFunction {
    /// Instructions in flat execution order: block 0's instructions, then
    /// block 1's, and so on (layout order).
    pub instrs: Vec<DecodedInstr>,
    /// Flat index at which each block starts (`block_start[b]`).
    pub block_start: Vec<u32>,
    /// Total instruction count (`instrs.len()`).
    pub total: u32,
    /// Structural fingerprint of the function this was built from, re-checked
    /// before every use so an arena rewrite can never leave a stale decode
    /// behind (same discipline as `PcSiteTable`'s consumers).
    pub blocks_len: u32,
    pub constants_len: u32,
}

impl DecodedFunction {
    /// Flatten `func` into records. `None` when the function is empty or its
    /// flat instruction count does not fit `u32`; the caller then keeps the
    /// existing generic path, which is always correct.
    pub fn build(func: &BytecodeFunction) -> Option<DecodedFunction> {
        let mut block_start = Vec::with_capacity(func.blocks.len());
        let mut instrs = Vec::new();
        let mut total: u32 = 0;
        for block in &func.blocks {
            block_start.push(total);
            for instr in &block.instrs {
                total = total.checked_add(1)?;
                instrs.push(DecodedFunction::decode_one(instr));
            }
        }
        if total == 0 {
            return None;
        }
        Some(DecodedFunction {
            instrs,
            block_start,
            total,
            blocks_len: func.blocks.len() as u32,
            constants_len: func.constants.len() as u32,
        })
    }

    /// True when this decode still describes `func`.
    #[inline]
    pub fn matches(&self, func: &BytecodeFunction) -> bool {
        self.blocks_len == func.blocks.len() as u32
            && self.constants_len == func.constants.len() as u32
            && self.total as usize == self.instrs.len()
    }

    /// Flat index of `pc`, or `None` when the block or the offset is outside
    /// the function (a malformed PC can never index a neighbouring block).
    #[inline]
    pub fn flat_of(&self, pc: Pc) -> Option<u32> {
        let b = pc.block as usize;
        let base = *self.block_start.get(b)?;
        let end = self
            .block_start
            .get(b + 1)
            .copied()
            .unwrap_or(self.total);
        if pc.offset >= end.saturating_sub(base) {
            return None;
        }
        base.checked_add(pc.offset)
    }

    /// The `Pc` a flat index denotes (for diagnostics and the generic lane).
    #[inline]
    pub fn pc_of(&self, flat: u32) -> Option<Pc> {
        if flat >= self.total {
            return None;
        }
        // `block_start` is sorted, so the last start <= flat is the block.
        let mut b = 0usize;
        for (i, start) in self.block_start.iter().enumerate() {
            if *start <= flat {
                b = i;
            } else {
                break;
            }
        }
        let offset = flat - self.block_start[b];
        Some(Pc::new(b as u32, offset))
    }

    fn decode_one(instr: &Instr) -> DecodedInstr {
        let mut d = DecodedInstr::default();
        d.op = instr.opcode();
        match instr {            // --- 1.1 values ---
            Instr::Const { dst, k } => {
                d.dst = *dst;
                d.aux = *k;
            }
            Instr::Mov { dst, src } => {
                d.dst = *dst;
                d.a = *src;
            }
            Instr::Undef { dst } => d.dst = *dst,
            Instr::Null { dst } => d.dst = *dst,
            Instr::Tdz { dst } => d.dst = *dst,
            Instr::Bool { dst, val } => {
                d.dst = *dst;
                d.aux = *val as u32;
            }
            Instr::Str { dst, k } => {
                d.dst = *dst;
                d.aux = *k;
            }
            Instr::CheckTDZ { dst, src } => {
                d.dst = *dst;
                d.a = *src;
            }
            // --- 1.2 conversion ---
            Instr::ToBoolean { dst, src } => {
                d.dst = *dst;
                d.a = *src;
            }
            Instr::ToNumber { dst, src } => {
                d.dst = *dst;
                d.a = *src;
            }
            Instr::TypeOf { dst, src } => {
                d.dst = *dst;
                d.a = *src;
            }
            Instr::RefError { dst, name } => {
                d.dst = *dst;
                d.a = *name;
            }
            // --- 1.3 arithmetic / comparison / equality ---
            Instr::Add { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Sub { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Mul { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Div { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Mod { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Neg { dst, a } => {
                d.dst = *dst;
                d.a = *a;
            }
            Instr::Not { dst, a } => {
                d.dst = *dst;
                d.a = *a;
            }
            Instr::BitNot { dst, a } => {
                d.dst = *dst;
                d.a = *a;
            }
            Instr::BitAnd { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::BitOr { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::BitXor { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Shl { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Shr { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::UShr { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Pow { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Eq { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Ne { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::StrictEq { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::StrictNe { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Lt { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Le { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Gt { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            Instr::Ge { dst, a, b } => {
                d.dst = *dst;
                d.a = *a;
                d.b = *b;
            }
            // --- 1.7 control flow ---
            Instr::Jmp { target } => d.aux = *target,
            Instr::Jcc { cond, target } => {
                d.a = *cond;
                d.aux = *target;
            }
            Instr::Ret { val } => d.a = *val,
            Instr::LoopPoll { target } => d.aux = *target,
            Instr::Break { target } => d.aux = *target,
            Instr::Continue { target } => d.aux = *target,
            // --- 1.6 functions / calls ---
            Instr::Closure { dst, fid } => {
                d.dst = *dst;
                d.aux = *fid;
            }
            Instr::Call { dst, callee, args: _ } => {
                d.dst = *dst;
                d.a = *callee;
            }
            Instr::CallThis { dst, callee, this, args: _ } => {
                d.dst = *dst;
                d.a = *callee;
                d.b = *this;
            }
            Instr::CallMethod { dst, obj, key, args: _ } => {
                d.dst = *dst;
                d.a = *obj;
                d.b = *key;
            }
            Instr::CallMethodConst { dst, obj, method, args: _ } => {
                d.dst = *dst;
                d.a = *obj;
                d.aux = *method;
            }
            Instr::New { dst, ctor, args: _ } => {
                d.dst = *dst;
                d.a = *ctor;
            }
            Instr::Throw { val } => d.a = *val,
            Instr::Catch { dst } => d.dst = *dst,
            Instr::GetThis { dst } => d.dst = *dst,
            Instr::MakeArguments { dst } => d.dst = *dst,
            Instr::GetSelfClosure { dst } => d.dst = *dst,
            Instr::ClosureEnv { dst, fid, env } => {
                d.dst = *dst;
                d.aux = *fid;
                d.a = *env;
            }
            Instr::GetEnv { dst, name } => {
                d.dst = *dst;
                d.a = *name;
            }
            Instr::SetEnv { name, src } => {
                d.a = *name;
                d.b = *src;
            }
            // --- strings ---
            Instr::StrLen { dst, src } => {
                d.dst = *dst;
                d.a = *src;
            }
            Instr::StrCharAt { dst, src, idx } => {
                d.dst = *dst;
                d.a = *src;
                d.b = *idx;
            }
            Instr::StrSlice { dst, src, start, end } => {
                d.dst = *dst;
                d.a = *src;
                d.b = *start;
                d.aux = *end;
            }
            // --- 1.8 exceptions, extended ---
            Instr::IteratorClose { iter, throwing, done } => {
                d.a = *iter;
                d.b = *throwing;
                d.aux = done.map_or(u32::MAX, |r| r);
            }
            // --- iteration / enumeration ---
            Instr::GetIterator { dst, obj } => {
                d.dst = *dst;
                d.a = *obj;
            }
            Instr::IteratorDone { dst, res } => {
                d.dst = *dst;
                d.a = *res;
            }
            Instr::EnumKeys { dst, obj } => {
                d.dst = *dst;
                d.a = *obj;
            }
            Instr::SetGlobalEnv { env } => d.a = *env,
            Instr::GetGlobalEnv { dst } => d.dst = *dst,
            // --- 1.9 suspension ---
            Instr::Yield { dst, val } => {
                d.dst = *dst;
                d.a = *val;
            }
            Instr::YieldStar { dst, val } => {
                d.dst = *dst;
                d.a = *val;
            }
            Instr::Await { dst, val } => {
                d.dst = *dst;
                d.a = *val;
            }
            Instr::GenParamBound => {}
            // --- classes ---
            Instr::NewClass { dst, super_ } => {
                d.dst = *dst;
                d.a = *super_;
            }
            Instr::SuperProto { dst, super_ } => {
                d.dst = *dst;
                d.a = *super_;
            }
            Instr::InstanceOf { dst, lhs, rhs } => {
                d.dst = *dst;
                d.a = *lhs;
                d.b = *rhs;
            }
            Instr::SuperCall { dst, args } => {
                d.dst = *dst;
                d.a = *args;
            }
            Instr::SuperMethodCall { dst, key, args, home } => {
                d.dst = *dst;
                d.a = *key;
                d.b = *args;
                d.aux = home.map_or(u32::MAX, |r| r);
            }
            Instr::ToPropKey { dst, src } => {
                d.dst = *dst;
                d.a = *src;
            }
            Instr::CheckBase { obj } => d.a = *obj,
            Instr::RestArgs { dst, skip } => {
                d.dst = *dst;
                d.aux = *skip;
            }
            Instr::GetCurEnv { dst } => d.dst = *dst,
            Instr::PushEnv { env } => d.a = *env,
            Instr::EnumOwnKeys { dst, obj } => {
                d.dst = *dst;
                d.a = *obj;
            }
            Instr::CallSpread { dst, callee, args } => {
                d.dst = *dst;
                d.a = *callee;
                d.b = *args;
            }
            Instr::CallMethodSpread { dst, obj, key, args } => {
                d.dst = *dst;
                d.a = *obj;
                d.b = *key;
                d.aux = *args;
            }
            Instr::NewSpread { dst, ctor, args } => {
                d.dst = *dst;
                d.a = *ctor;
                d.b = *args;
            }
            Instr::PushWithEnv { obj } => d.a = *obj,
            Instr::PopEnv => {}
            Instr::GetEnvStrict { dst, name } => {
                d.dst = *dst;
                d.a = *name;
            }
            Instr::DynDelete { dst, name } => {
                d.dst = *dst;
                d.a = *name;
            }
            Instr::SetEnvStrict { name, src } => {
                d.a = *name;
                d.b = *src;
            }
            Instr::Eval { dst, src } => {
                d.dst = *dst;
                d.a = *src;
            }
            Instr::NewArrayHoles { dst, len } => {
                d.dst = *dst;
                d.a = *len;
            }
            Instr::CallThisSpread { dst, callee, this, args } => {
                d.dst = *dst;
                d.a = *callee;
                d.b = *this;
                d.aux = *args;
            }
            Instr::ToNumeric { dst, src } => {
                d.dst = *dst;
                d.a = *src;
            }
            Instr::NumericStep { dst, src, inc } => {
                d.dst = *dst;
                d.a = *src;
                d.aux = *inc as u32;
            }
            Instr::UsingBind { recv, method, src } => {
                d.a = *recv;
                d.b = *method;
                d.aux = *src;
            }
            Instr::Dispose { recv, method, err } => {
                d.a = *recv;
                d.b = *method;
                d.aux = *err;
            }
            Instr::DisposeSeed { err, src } => {
                d.a = *err;
                d.b = *src;
            }
            Instr::DisposeEnd { err } => d.a = *err,
            Instr::GetEnvRef { dst, name } => {
                d.dst = *dst;
                d.a = *name;
            }
            Instr::SetEnvRef { env, name, src } => {
                d.a = *env;
                d.b = *name;
                d.aux = *src;
            }
            // --- 1.4 objects ---
            Instr::NewObject { dst } => d.dst = *dst,
            Instr::GetProp { dst, obj, key } => {
                d.dst = *dst;
                d.a = *obj;
                d.b = *key;
            }
            Instr::SetProp { dst, obj, key, val } => {
                d.dst = *dst;
                d.a = *obj;
                d.b = *key;
                d.aux = *val;
            }
            Instr::GetPropConst { dst, obj, key } => {
                d.dst = *dst;
                d.a = *obj;
                d.aux = *key;
            }
            Instr::SetPropConst { dst, obj, key, val } => {
                d.dst = *dst;
                d.a = *obj;
                d.aux = *key;
                d.b = *val;
            }
            Instr::DefineField { obj, key, val } => {
                d.a = *obj;
                d.b = *key;
                d.aux = *val;
            }
            Instr::DelProp { dst, obj, key } => {
                d.dst = *dst;
                d.a = *obj;
                d.b = *key;
            }
            Instr::HasProp { dst, obj, key } => {
                d.dst = *dst;
                d.a = *obj;
                d.b = *key;
            }
            Instr::GetProto { dst, obj } => {
                d.dst = *dst;
                d.a = *obj;
            }
            Instr::SetProto { obj, proto } => {
                d.a = *obj;
                d.b = *proto;
            }
            Instr::SetLiteralProto { obj, proto } => {
                d.a = *obj;
                d.b = *proto;
            }
            // --- 1.5 arrays ---
            Instr::NewArray { dst, len } => {
                d.dst = *dst;
                d.a = *len;
            }
            Instr::GetElem { dst, arr, idx } => {
                d.dst = *dst;
                d.a = *arr;
                d.b = *idx;
            }
            Instr::SetElem { arr, idx, val } => {
                d.a = *arr;
                d.b = *idx;
                d.aux = *val;
            }
            Instr::ArrayLength { dst, arr } => {
                d.dst = *dst;
                d.a = *arr;
            }
            Instr::ArrayPush { dst, arr, val } => {
                d.dst = *dst;
                d.a = *arr;
                d.b = *val;
            }
        }
        d
    }
}
