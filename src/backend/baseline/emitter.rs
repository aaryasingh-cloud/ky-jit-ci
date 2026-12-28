//! Tier-1 baseline native code generator (BASELINE R3-R4, `backend/baseline`).
//!
//! A cheap bytecode -> machine-code compiler in the Sparkplug spirit: linear
//! lowering, one machine block per bytecode block, VM-compatible frames, and
//! a call into the shared runtime for everything the emitter does not
//! inline. It never invokes PC-SSA, SPP or LLVM.
//!
//! Design rules (all of them load-bearing):
//!
//!  1. **No proof, no fast path.** Every inline sequence is guarded by a
//!     runtime check on the *live* value. A guard that fails transfers to the
//!     shared runtime handler, which re-executes exactly that one bytecode
//!     operation on the JX-VM with the frame's exact register state. Nothing
//!     is replayed from function entry, and a guard failure is never a
//!     refusal and never a wrong answer.
//!  2. **The register file is the only mutable state the emitter touches
//!     directly.** `this`, the closure environment, the argument vector and
//!     the PC are reached through Rust helpers, so this module never depends
//!     on the field layout of a non-`repr(C)` struct.
//!  3. **GC safepoints sit at every helper call that can allocate.** The
//!     frame is a live `Interpreter::frames` entry, so the collector's own
//!     root census covers every register: the "stack map" of a Tier-1 frame
//!     IS its register file.
//!  4. **Unverified bytecode is never compiled.** The caller runs
//!     `vm::verify` first; this module additionally refuses (cleanly, by
//!     returning `None`) any function whose shape it cannot lower soundly.

use super::frame::{pack_pc, CTX_OFF_REGS, CTX_OFF_UNWIND_TARGET, ST_THROWN};
use super::{
    bump, C_DIRECT_ENV, C_DIRECT_MISS, C_DIRECT_STRICT, C_HELPER_CALLS, C_LEX_FALLBACK,
    C_LEX_FALLBACK_STRICT, C_LEX_HIT, C_LEX_NATIVE_ENV, C_LEX_NATIVE_HIT, C_LEX_NATIVE_STRICT,
    C_LEX_READ, C_TA_ELEM_HITS,
};
use crate::runtime::value::Value;
use crate::vm::exceptions::Completion;
use crate::vm::{BlockId, BytecodeFunction, Constant, Instr, Opcode, Pc, Reg};

/// The discovered `Value` representation (see [`super::ValueLayout`]).
///
/// The emitter only ever *reads* these constants; they are produced by
/// probing real `Value`s at startup and are re-validated on every compile.
#[derive(Debug, Clone, Copy)]
pub struct ValueLayout {
    /// `size_of::<Value>()`.
    pub size: usize,
    /// Discriminant word of each variant (offset 0 of the value).
    pub tag_undefined: u64,
    pub tag_null: u64,
    pub tag_bool: u64,
    pub tag_int: u64,
    pub tag_float: u64,
    pub tag_number: u64,
    pub tag_string: u64,
    pub tag_utf16: u64,
    pub tag_object: u64,
    pub tag_symbol: u64,
    pub tag_closure: u64,
    pub tag_builtin: u64,
    pub tag_tdz: u64,
    /// Byte offset of the scalar payload (Int/Bool/Float/Closure fields).
    pub payload_off: usize,
    /// True when `BuiltinMethod`'s discriminant word is **not** a fixed tag
    /// but the method `String`'s capacity (verified by
    /// [`super::discover_value_layout`]). The ownership guards then need the
    /// extra "high bit clear ⟹ `BuiltinMethod`" test, because a capacity can
    /// land in any bucket and a bucketed guard would bitwise-copy it.
    pub untagged_builtin: bool,
    /// Low-bit mask that maps every variant tag to a bucket below 64 (see
    /// [`super::discover_value_layout`]). Combined with the two masks below
    /// this turns "does this value own heap memory?" into one `and` + `bt`.
    pub own_and: u32,
    /// Buckets whose **every** tag owns heap memory. Used by the release
    /// guard, where a miss can only leak — never double-free.
    pub own_mask: u64,
    /// Buckets that **any** owning tag lands in. Used by the copy guard,
    /// where a miss would give two owners one buffer.
    pub copy_mask: u64,
}

/// Absolute addresses of the runtime handlers the emitted code calls.
///
/// Every one of them is an `extern "C"` function defined in this module tree;
/// the addresses are resolved once per compile unit and baked into the code
/// as `mov rax, imm64; call rax`, which is position-independent and cannot
/// overflow a rel32 branch.
#[derive(Debug, Clone, Copy)]
pub struct HelperAddrs {
    /// `jx_bl_op` — perform one bytecode operation through the runtime.
    pub op: usize,
    /// `jx_bl_op_nolane` — the same, with the guarded property lanes already
    /// spent by an inline probe.
    pub op_nolane: usize,
    /// `jx_bl_vm_op` — perform one bytecode operation on the JX-VM itself.
    pub vm_op: usize,
    /// `jx_bl_gc_poll` — budget-gated GC safepoint.
    pub gc_poll: usize,
    /// `jx_bl_call` — call lowering (native-to-native fast path).
    pub call: usize,
    /// Only emit fused method calls when the guarded call entry is installed.
    pub direct_methods: bool,
    /// `jx_bl_to_bool` — ToBoolean of one register, 0/1 in `rax`.
    pub to_bool: usize,
    /// `jx_bl_release` — drop the current occupant of a register.
    pub release: usize,
    /// `jx_bl_mov` — `regs[dst] = regs[src].clone()`.
    pub mov: usize,
    /// `jx_bl_const` — `regs[dst] = consts[k].clone()`.
    pub const_clone: usize,
    /// `jx_bl_ret` — move a register into `ctx.result` and complete.
    pub ret: usize,
    /// `jx_bl_prop_load` — the guarded own-data load lane (IC first).
    pub prop_load: usize,
    /// `jx_bl_str_length` — the primitive-String `length` load lane (a
    /// `Value::String` receiver with the constant key `"length"`), tried in a
    /// property-load site's slow path before the per-operation park.
    pub str_length: usize,
    /// Dedicated lexical read entry (full chain walk), absent for the generic control build.
    pub lexical_read: Option<usize>,
    /// `jx_bl_lex_read` — the guarded direct native lexical slot read, with
    /// the exact VM operation as its fallback. Absent for the generic
    /// control build.
    pub lex_read: Option<usize>,
    /// `jx_bl_prop_store` — the guarded own-data store lane (IC first).
    pub prop_store: usize,
    /// `jx_bl_alloc` — ordinary-object allocation on the shared heap.
    pub alloc: usize,
    /// `jx_bl_array_op` — the guarded array lanes (construction, length,
    /// push, element read/write); a decline falls back to the shared
    /// runtime handler.
    pub array_op: usize,
    /// `jx_bl_unwind` — the native abrupt-completion protocol (throw /
    /// return / break / continue through the frame's handler table).
    pub unwind: usize,
    /// `jx_bl_finally_resume` — a finally block's trailing rethrow: resume
    /// the suspended completion, or throw afresh.
    pub finally_resume: usize,
    /// `jx_bl_catch` — handler-entry op: bind the pending exception.
    pub catch: usize,
}

/// One inline-cache entry for a guarded property site.
///
/// The key is the full `(heap owner, immutable shape id)` pair. Shape ids are
/// handed out densely from 1 and never reused *within* one heap, but a
/// `CompiledUnit` outlives a single run and can be driven against more than
/// one interpreter (each with its own heap), so the owner id is what makes an
/// entry unambiguous — the same invariant the VM's own ICs rely on. A
/// zero-initialized entry is therefore *empty*: neither a heap owner id nor a
/// shape id is ever 0.
///
/// The entry records only what a shape id proves: the own-field slot of the
/// site's key. Every per-object fact (the proxy bit, a non-writable
/// descriptor, the field count) is re-checked on every probe, and every
/// (shape, name) fact (ordinary shape, own data field, no accessor pair, no
/// private/marker key) was proven when the entry was learned.
///
/// # The negative-descriptor proof (`neg_*`)
///
/// The guarded store lane must know whether the live object carries a
/// property-attribute row for this key, because a non-writable descriptor
/// makes the store a silently-ignored `false` (and an accessor row means the
/// write is not an own-field write at all). Probing `Interpreter::property_attrs`
/// costs a hashbrown lookup on the hot path even when the answer is "no row",
/// which is the overwhelmingly common case.
///
/// The `neg_*` fields memorize exactly that answer:
///
/// > at attribute-table state `(neg_table_id, neg_epoch)`, object `neg_obj`
/// > had **no** attribute row for the site's key.
///
/// ## Why this is an *object* key and never a shape key
///
/// A shape id proves facts about the shape, never about one object carrying
/// it: two objects with the same immutable shape are exactly the case where
/// one has a descriptor (`Object.defineProperty(o, "n", {writable: false})`)
/// and the other does not. A shape-keyed negative bit would therefore answer
/// "no descriptor" for the second object by looking at the first one, which is
/// a **wrong answer**, not a slow one. The key is consequently
///
/// ```text
/// (neg_obj, neg_key_src, neg_table_id, neg_epoch)
/// ```
///
/// — the exact object index, the site's compile-time key, and the identity and
/// mutation epoch of the attribute table the answer was observed on. Every
/// component is re-checked against live state on every hit, and any doubt
/// (a different object, a different table instance, any mutation at all) is a
/// miss that re-probes the table — fail-closed.
///
/// ## Why `(table_id, epoch)` makes it exact
///
/// `AttrTable::table_id` is drawn from a process-wide monotone counter and is
/// never reused, and `epoch` is bumped by every mutation of that table (all
/// mutators, including the instrumented `insert`/`remove`/`clear`) and by a
/// moving collection's `rekey`. Two states with the same `(id, epoch)` are
/// therefore the *same* state, so a memorized absence cannot survive a write
/// that could have created the row. The one mutator that does not bump — the
/// sweep-only `retain_live` — can only *remove* rows, which cannot falsify an
/// absence.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct IcEntry {
    /// `Heap::owner_id` the entry was learned against.
    pub heap_id: u64,
    /// Immutable shape id the entry is valid for.
    pub shape_id: u32,
    /// Own-field slot of the site's key inside that shape.
    pub slot: u32,
    /// The site's packed key source the negative proof was recorded for
    /// (`pack_key_src(KEY_REG_NONE, k)`). A site that learns is a constant-key
    /// site, and the lane additionally re-checks the `KEY_REG_NONE` half, so a
    /// dynamic-key site can never be answered from a memorized absence.
    pub neg_key_src: u64,
    /// `ObjectRef` index of the object the absence was proven for. Object
    /// indices are recycled by the collector, which is why the proof is also
    /// tagged with the attribute table's state: a compaction re-keys that
    /// table and advances its epoch, so the entry misses instead of naming a
    /// different object.
    pub neg_obj: u64,
    /// `AttrTable::table_id` in force when the absence was observed.
    pub neg_table_id: u64,
    /// `AttrTable::epoch` in force when the absence was observed.
    pub neg_epoch: u64,
}

/// Ways per guarded property site.
///
/// One entry per site thrashes on a site that sees more than one receiver
/// shape: every execution of a second shape evicts the first, so *both* shapes
/// pay the full re-learn (shape lookup, key name, lane-cache probe) on every
/// operation and the inline cache never answers. Four ways cover the
/// polymorphic sites real programs have (a method reading a field of two or
/// three receiver shapes, a loop over a small array of mixed objects) while
/// keeping a site's table a fixed-size record.
pub const IC_WAYS: usize = 4;

/// Longest scope chain a learned lexical entry re-proves on every hit.
///
/// The chains the lowerer builds are short — a function environment plus the
/// block environments opened inside it — and the VM's own memo walk is
/// bounded at 16. A deeper chain is a clean decline: the shared runtime
/// handler answers it exactly as the VM would, so nothing is lost but the
/// cache. The bound is what keeps a learned entry a fixed-size record and
/// the hit path a bounded loop.
pub const LEX_MAX_HOPS: usize = 8;

/// Longest binding name a learned lexical entry validates in place.
///
/// The name guard is a byte compare against the live register, so a longer
/// name is simply not cached (the site keeps working through the memo and
/// the VM handler). `0` marks an entry that has not been learned: no source
/// identifier is empty.
pub const LEX_NAME_MAX: usize = 32;

/// One learned lexical site — the machine-side record of "this
/// `GetEnvStrict`/`GetEnv` instruction reads this binding of this scope
/// chain".
///
/// ## What a shape id proves
///
/// An environment record carries its bindings as ordinary fields of an
/// *immutable* shape, so `shape_ids[i] == live.shape_id` at hop `i` re-proves
/// that hop's whole field list — including that no environment *before* the
/// owning one binds the name. A binding can only enter a record by *adding a
/// field*, and shapes are never mutated: the object gets a different shape
/// id and the guard misses. Shadowing therefore cannot appear silently, and
/// neither can an intermediate record turning into a `with`-environment
/// (that is also a field-list change).
///
/// ## What is deliberately NOT stored
///
/// No object reference and no value. Object indices are recycled by the
/// collector, so an index match is not evidence; the owning record of the
/// one chain hop that needs identity (the global object environment, which
/// `env_is_record` admits by identity rather than by shape) is re-checked
/// against the live `Interpreter::global_env` on every hit. Every hit
/// reloads the current `Value`, so a moving collection can never leave the
/// entry pointing at a stale field, and the TDZ check runs on the live value.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LexEntry {
    /// `Heap::owner_id` the entry was learned against. Shape ids are dense
    /// and never reused *within* a heap, but a compiled unit outlives a
    /// single run and can be driven against more than one interpreter (each
    /// with its own heap), so the owner id is what makes the shapes
    /// unambiguous. `0` marks an empty entry: no heap owner id is ever 0.
    pub heap_id: u64,
    /// How many chain hops the entry re-proves (1..=`LEX_MAX_HOPS`).
    pub hops: u32,
    /// Index of the hop that owns the binding.
    pub own_hop: u32,
    /// Own-field slot of the binding inside that hop's record.
    pub slot: u32,
    /// Hop that is the live global object environment record — the one hop
    /// `env_is_record` admits by object identity — or `u32::MAX`.
    pub global_hop: u32,
    /// Immutable shape id of every hop, innermost (the frame's current
    /// environment) first.
    pub shape_ids: [u32; LEX_MAX_HOPS],
    /// The site's binding name, compared byte-for-byte on every hit: a
    /// register is not guaranteed to hold the same string at every point of
    /// the body, so the learned slot is only used for the name it was
    /// learned for.
    pub name: [u8; LEX_NAME_MAX],
    /// Length of the used prefix of `name` (`0` = not learned).
    pub name_len: u32,
}

impl Default for LexEntry {
    fn default() -> Self {
        LexEntry {
            heap_id: 0,
            hops: 0,
            own_hop: 0,
            slot: 0,
            global_hop: u32::MAX,
            shape_ids: [0; LEX_MAX_HOPS],
            name: [0; LEX_NAME_MAX],
            name_len: 0,
        }
    }
}

/// Which lane answered a lexical read.
///
/// The native direct hit is counted separately from the VM's own ordinary
/// lexical cache (`vm::ops_calls::tier1_plain_env_read`), so Tier-1's
/// direct-hit statistics never contaminate the VM's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LexLane {
    /// The guarded direct native read: the learned scope chain, the slot
    /// index and the TDZ check all held on the live heap state.
    Native,
    /// The VM's ordinary plain-record memo (a first execution, or a
    /// re-learn after a guard miss).
    Memo,
}

/// Key-register sentinel: the property name comes from the constant pool,
/// not from a register.
pub const KEY_REG_NONE: u32 = u32::MAX;

/// Site sentinel: no inline-cache slot (a dynamic-key site, whose name is
/// not a compile-time constant, resolves through the per-unit lane cache
/// instead).
pub const SITE_NONE: u32 = u32::MAX;

/// `jx_bl_unwind` value-register sentinel: the completion's value is
/// `ctx.thrown` (an exception arriving from a callee or a runtime handler).
pub const VAL_CTX_THROWN: u32 = u32::MAX;
/// `jx_bl_unwind` value-register sentinel: the completion carries no value
/// (a break/continue, whose finally entry binds `undefined`).
pub const VAL_NONE: u32 = u32::MAX - 1;

/// Pack a probe's key source: the constant-pool index in the low half, the
/// key *register* in the high half (`KEY_REG_NONE` for a constant key).
#[inline]
pub fn pack_key_src(key_reg: u32, k: u32) -> u64 {
    ((key_reg as u64) << 32) | k as u64
}

/// The packed key source of a constant-pool key.
#[inline]
fn key_reg_const(k: u32) -> u64 {
    pack_key_src(KEY_REG_NONE, k)
}

/// A compiled Tier-1 function: its machine code, its materialized constant
/// pool, and the native-address -> bytecode-PC map.
pub struct CompiledFunction {
    /// Machine code bytes (copied into the executable mapping at install).
    pub code: Vec<u8>,
    /// Entry address, filled in by [`super::CompiledUnit::install`].
    pub entry: usize,
    /// Materialized constants, indexed exactly like `func.constants`.
    pub consts: Vec<Value>,
    /// `(code offset, bytecode pc)` per lowered instruction, in code order.
    pub pc_map: Vec<(usize, Pc)>,
    /// Register-file size this code was lowered against.
    pub register_count: u32,
    /// Inline-cache slots for this function's guarded property sites,
    /// `IC_WAYS` per site, indexed by the site number the lowering baked into
    /// the code. A unit can be run against more than one interpreter, so an
    /// entry is only ever used when its `(heap owner, shape id)` key matches
    /// (see [`IcEntry`]).
    ///
    /// Each slot is a `Cell` so the lanes can reach it through a shared
    /// borrow of the owning unit (`Cell::as_ptr` is the one way to hold a
    /// write pointer into the table for the whole probe, which is what lets
    /// the site table's base address be cached in the native context).
    pub ics: Vec<std::cell::Cell<IcEntry>>,
    /// Learned lexical sites, indexed exactly like `ics`: one slot per
    /// `GetEnvStrict`/`GetEnv` instruction whose guarded direct read the
    /// lowering emitted. Never resized after compilation.
    pub lex: Vec<LexEntry>,
}

// ---------------------------------------------------------------------------
// x86-64 encoder
// ---------------------------------------------------------------------------

/// Condition codes (the low nibble of `0F 8x` / `0F 9x`).
mod cc {
    pub const B: u8 = 0x2; // below / carry
    pub const AE: u8 = 0x3; // above-or-equal / not-carry
    pub const E: u8 = 0x4; // equal / zero
    pub const NE: u8 = 0x5;
    pub const BE: u8 = 0x6;
    pub const A: u8 = 0x7; // above / not-below-or-equal
    pub const S: u8 = 0x8;
    pub const NS: u8 = 0x9;
    pub const P: u8 = 0xA;
    pub const NP: u8 = 0xB;
    pub const L: u8 = 0xC;
    pub const GE: u8 = 0xD;
    pub const LE: u8 = 0xE;
    pub const G: u8 = 0xF;
}

/// GPR indices.
mod r {
    pub const RAX: u8 = 0;
    pub const RCX: u8 = 1;
    pub const RDX: u8 = 2;
    pub const RBX: u8 = 3;
    pub const RSI: u8 = 6;
    pub const RDI: u8 = 7;
    pub const R8: u8 = 8;
    pub const R9: u8 = 9;
    pub const R10: u8 = 10;
    pub const R11: u8 = 11;
    pub const R12: u8 = 12;
    /// Callee-saved: holds the "definitely owns heap memory" tag mask for
    /// the whole activation (see [`ValueLayout::own_mask`]).
    pub const R13: u8 = 13;
    /// Callee-saved: holds the "may own heap memory" tag mask used by the
    /// copy guard (see [`ValueLayout::copy_mask`]).
    pub const R14: u8 = 14;
    /// Callee-saved: scratch that survives a runtime-helper call, used to
    /// carry a computed value across a release call.
    pub const R15: u8 = 15;
}

/// A pending rel32 branch.
struct Fixup {
    at: usize,
    label: u32,
}

/// A jump-table entry: a 32-bit displacement from the table's own base label
/// to the target label (resolved after every label is bound).
struct FixupRel {
    at: usize,
    label: u32,
    base: u32,
}

/// Minimal x86-64 assembler: a byte buffer plus label fixups. Only the
/// encodings the Tier-1 lowering needs are implemented; anything else is a
/// compile error in this file rather than a silent mis-encoding.
struct Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
    rel_fixups: Vec<FixupRel>,
}

impl Asm {
    fn new(nlabels: usize) -> Asm {
        Asm {
            buf: Vec::with_capacity(4096),
            labels: vec![None; nlabels],
            fixups: Vec::new(),
            rel_fixups: Vec::new(),
        }
    }

    fn here(&self) -> usize {
        self.buf.len()
    }

    fn label(&mut self, id: u32) {
        let i = id as usize;
        if i >= self.labels.len() {
            self.labels.resize(i + 1, None);
        }
        // A label is bound at most once; a second bind is a lowering bug.
        debug_assert!(self.labels[i].is_none(), "label {id} bound twice");
        self.labels[i] = Some(self.buf.len());
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// REX prefix: W = 64-bit operand; R/X/B are bit 3 of the register
    /// number, extending the modrm reg / SIB index / modrm rm(or base)
    /// fields to r8..r15. (Bit 0 of the register number is already carried
    /// in the low three bits of those fields.)
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let mut v = 0x40u8;
        if w {
            v |= 0x08;
        }
        if (r >> 3) & 1 != 0 {
            v |= 0x04;
        }
        if (x >> 3) & 1 != 0 {
            v |= 0x02;
        }
        if (b >> 3) & 1 != 0 {
            v |= 0x01;
        }
        self.u8(v);
    }

    /// Emit modrm (+sib+disp) for `[base + disp]` with the given reg field.
    fn mem(&mut self, reg: u8, base: u8, disp: i32) {
        let rm = base & 7;
        let needs_sib = rm == 4; // rsp/r12 as base always needs SIB
        if disp == 0 && rm != 5 {
            self.u8((((reg & 7) << 3) | rm) as u8);
            if needs_sib {
                self.u8(((4 << 3) | (base & 7)) as u8);
            }
            return;
        }
        if (-128..=127).contains(&disp) {
            self.u8((0x01 << 6) | (((reg & 7) << 3) | rm) as u8);
            if needs_sib {
                self.u8(((4 << 3) | (base & 7)) as u8);
            }
            self.u8(disp as i8 as u8);
            return;
        }
        self.u8((0x02 << 6) | (((reg & 7) << 3) | rm) as u8);
        if needs_sib {
            self.u8(((4 << 3) | (base & 7)) as u8);
        }
        self.u32(disp as u32);
    }

    /// modrm for a register-register operation.
    fn modrm_rr(&mut self, reg: u8, rm: u8) {
        self.u8((0x03 << 6) | (((reg & 7) << 3) | (rm & 7)) as u8);
    }

    /// modrm for an opcode-extension group (`/digit`, register operand).
    /// Always mod=3: a memory form would need a SIB byte for rsp/r12.
    fn modrm_ext(&mut self, digit: u8, rm: u8) {
        self.u8((0x03 << 6) | (((digit & 7) << 3) | (rm & 7)) as u8);
    }

    fn mov_r_imm64(&mut self, dst: u8, imm: u64) {
        self.rex(true, 0, 0, dst);
        self.u8(0xB8 + (dst & 7));
        self.u64(imm);
    }

    /// `mov r32, imm32` — zero-extends into the 64-bit register, so it is
    /// also the compact way to materialise a small unsigned operand.
    fn mov_r_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(false, 0, 0, dst);
        self.u8(0xB8 + (dst & 7));
        self.u32(imm);
    }

    fn mov_r_r(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.u8(0x89);
        self.modrm_rr(src, dst);
    }

    /// `mov r32, r/m32` (89 /r, **no** REX.W) — copies the low 32 bits and
    /// zero-extends into the 64-bit destination. This is the unsigned view
    /// `ToUint32` needs (`(x as u32) as u64`), and it cannot be spelled with
    /// [`Asm::mov_r_r`]: that one is the 64-bit form and would carry the
    /// sign-extension of the source's upper half.
    fn mov32_r_r(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.u8(0x89);
        self.modrm_rr(src, dst);
    }

    fn load_r_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.u8(0x8B);
        self.mem(dst, base, disp);
    }

    // A Rust Bool payload occupies one byte. VM writes may leave the
    // following padding nonzero. MOVZX r32, r/m8 also clears the high bits.
    fn load_bool(&mut self, dst: u8, src: Reg) {
        self.rex(false, dst, 0, r::R12);
        self.u8(0x0F);
        self.u8(0xB6);
        self.mem(dst, r::R12, pay_off(src));
    }

    fn load_r_mem32(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, 0, base);
        self.u8(0x8B);
        self.mem(dst, base, disp);
    }

    fn store_mem_r(&mut self, base: u8, disp: i32, src: u8) {
        self.rex(true, src, 0, base);
        self.u8(0x89);
        self.mem(src, base, disp);
    }

    fn store_mem_r32(&mut self, base: u8, disp: i32, src: u8) {
        self.rex(false, src, 0, base);
        self.u8(0x89);
        self.mem(src, base, disp);
    }

    fn movsxd_r_mem32(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.u8(0x63);
        self.mem(dst, base, disp);
    }

    /// `movsxd dst, src32` (sign-extend a 32-bit register into a 64-bit one).
    fn movsxd_r_r(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.u8(0x63);
        self.modrm_rr(dst, src);
    }

    fn alu_rr(&mut self, opcode: u8, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.u8(opcode);
        self.modrm_rr(src, dst);
    }

    fn add_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x01, dst, src);
    }

    fn sub_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x29, dst, src);
    }

    fn and_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x21, dst, src);
    }

    fn or_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x09, dst, src);
    }

    fn xor_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x31, dst, src);
    }

    fn cmp_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x39, dst, src);
    }

    fn test_rr(&mut self, dst: u8, src: u8) {
        self.alu_rr(0x85, dst, src);
    }

    fn imul_rr(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.u8(0x0F);
        self.u8(0xAF);
        self.modrm_rr(dst, src);
    }

    /// `shl/shr/sar dst, cl` (shift count in cl).
    fn shift_r_cl(&mut self, opcode_ext: u8, dst: u8) {
        // The reg field is the opcode extension, so REX.R stays clear.
        self.rex(true, 0, 0, dst);
        self.u8(0xD3);
        self.modrm_ext(opcode_ext, dst);
    }

    /// `shr dst, imm8` (64-bit).
    fn shr_r_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xC1);
        self.modrm_ext(4, dst);
        self.u8(imm & 0x3f);
    }

    /// `and eax, imm32` — zero-extends into `rax`, so the result is a small
    /// unsigned bucket index (the `bt` index the ownership guard needs).
    fn and_eax_imm32(&mut self, imm: u32) {
        self.u8(0x25); // AND EAX, imm32 (no REX: 32-bit dest zero-extends)
        self.u32(imm);
    }

    /// `bt mask, idx` — test bit `idx` of `mask`, result in CF.
    ///
    /// `idx` must be < 64: the emitted code guarantees that by masking the
    /// tag with [`ValueLayout::own_and`] first.
    fn bt_rr(&mut self, mask: u8, idx: u8) {
        self.rex(true, idx, 0, mask);
        self.u8(0x0F);
        self.u8(0xA3);
        self.modrm_rr(idx, mask);
    }

    fn neg_r(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xF7);
        self.modrm_ext(3, dst);
    }

    fn not_r(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.u8(0xF7);
        self.modrm_ext(2, dst);
    }

    fn cqo(&mut self) {
        self.rex(true, 0, 0, 0);
        self.u8(0x99);
    }

    /// `idiv src` (F7 /7) — **signed** 64-bit divide of RDX:RAX by `src`.
    ///
    /// The `/7` opcode extension is `IDIV`; `/6` is `DIV`, the *unsigned*
    /// form. Emitting `/6` after `cqo` is a wrong answer for a non-negative
    /// dividend (where RDX is zero, so the two forms agree) and a **#DE trap**
    /// for a negative one: `cqo` leaves RDX = -1, the unsigned 128-bit
    /// dividend is then enormous, and the quotient does not fit in 64 bits —
    /// the CPU raises #DE and the process dies with SIGFPE. Measured:
    /// `function r(x){return x%5;} var v=r(-17); print(v,1);` trapped on
    /// every run while `17 % 5` answered `2`.
    fn idiv_r(&mut self, src: u8) {
        self.rex(true, 0, 0, src);
        self.u8(0xF7);
        self.modrm_ext(7, src);
    }

    /// `cvtsi2sd xmm, r/m64` (F2 REX.W 0F 2A /r).
    ///
    /// The legacy prefix (F2) must come BEFORE the REX: x86 requires the REX
    /// to be the last prefix, immediately before the opcode. Emitting the REX
    /// first makes the CPU drop it, silently degrading the 64-bit move to its
    /// 32-bit form (here: a 32-bit integer convert), which is a wrong answer,
    /// not a fault.
    fn cvtsi2sd(&mut self, xmm: u8, gpr: u8) {
        self.u8(0xF2);
        self.rex(true, xmm, 0, gpr);
        self.u8(0x0F);
        self.u8(0x2A);
        self.modrm_rr(xmm, gpr);
    }

    /// `movq xmm, r/m64` (66 REX.W 0F 6E /r) — legacy prefix before the REX.
    fn movq_xmm_r(&mut self, xmm: u8, gpr: u8) {
        self.u8(0x66);
        self.rex(true, xmm, 0, gpr);
        self.u8(0x0F);
        self.u8(0x6E);
        self.modrm_rr(xmm, gpr);
    }

    /// `movq r/m64, xmm` (66 REX.W 0F 7E /r) — legacy prefix before the REX.
    fn movq_r_xmm(&mut self, gpr: u8, xmm: u8) {
        self.u8(0x66);
        self.rex(true, xmm, 0, gpr);
        self.u8(0x0F);
        self.u8(0x7E);
        self.modrm_rr(xmm, gpr);
    }

    /// SSE register-register op: the mandatory prefix (66/F2/F3) comes first,
    /// then the REX, then `0F opcode` — the REX must be the last prefix.
    fn sse_rr(&mut self, prefix: u8, opcode: u8, dst_xmm: u8, src_xmm: u8) {
        self.u8(prefix);
        self.rex(false, dst_xmm, 0, src_xmm);
        self.u8(0x0F);
        self.u8(opcode);
        self.modrm_rr(dst_xmm, src_xmm);
    }

    fn addsd(&mut self, d: u8, s: u8) {
        self.sse_rr(0xF2, 0x58, d, s);
    }

    fn subsd(&mut self, d: u8, s: u8) {
        self.sse_rr(0xF2, 0x5C, d, s);
    }

    fn mulsd(&mut self, d: u8, s: u8) {
        self.sse_rr(0xF2, 0x59, d, s);
    }

    fn divsd(&mut self, d: u8, s: u8) {
        self.sse_rr(0xF2, 0x5E, d, s);
    }

    /// `ucomisd d, s` (66 0F 2E /r) — the ordered/unordered compare the float
    /// lanes use, in its *quiet* form.
    ///
    /// Both encoders set the same flags (`ZF` for equal-or-unordered, `PF` for
    /// unordered, `CF` for below-or-unordered), so this is a drop-in for
    /// `comisd`. It is also the only correct one when an operand is a JS
    /// value: `comisd` raises `#IA` for a *quiet* NaN as well as a signalling
    /// one, and a JS `NaN` is an ordinary operand — `NaN == NaN` must answer
    /// `false`, not fault. `emit_cmp`'s Float/Float lane used `comisd` until
    /// this audit; every flag it read was already right, so this is a
    /// hardening, not a fix.
    fn ucomisd(&mut self, d: u8, s: u8) {
        self.sse_rr(0x66, 0x2E, d, s);
    }

    /// `cvttsd2si r64, xmm` (F2 REX.W 0F 2C /r) — truncate toward zero into a
    /// signed 64-bit integer.
    ///
    /// Only used behind a range guard: an out-of-range or NaN operand stores
    /// the "integer indefinite" value (0x8000_0000_0000_0000) instead of
    /// trapping, which would be a silent wrong answer. Every caller checks
    /// the range with `ucomisd` first and leaves through the slow path
    /// otherwise.
    fn cvttsd2si(&mut self, gpr: u8, xmm: u8) {
        self.u8(0xF2);
        self.rex(true, gpr, 0, xmm);
        self.u8(0x0F);
        self.u8(0x2C);
        self.modrm_rr(gpr, xmm);
    }

    /// `pxor d, s` (66 0F EF /r). `pxor xmm, xmm` is the canonical way to
    /// materialise `+0.0` without a constant pool.
    fn pxor(&mut self, d: u8, s: u8) {
        self.sse_rr(0x66, 0xEF, d, s);
    }

    /// 16-byte unaligned load/store (used for the 32-byte `Value` copies).
    fn movups_load(&mut self, xmm: u8, base: u8, disp: i32) {
        self.rex(false, xmm, 0, base);
        self.u8(0x0F);
        self.u8(0x10);
        self.mem(xmm, base, disp);
    }

    fn movups_store(&mut self, base: u8, disp: i32, xmm: u8) {
        self.rex(false, xmm, 0, base);
        self.u8(0x0F);
        self.u8(0x11);
        self.mem(xmm, base, disp);
    }

    fn setcc(&mut self, code: u8, r8: u8) {
        // al/bl/cl/dl are encodable without REX; sil/dil/bpl/spl and
        // r8b..r15b need one.
        if r8 >= 4 {
            self.rex(false, 0, 0, r8);
        }
        self.u8(0x0F);
        self.u8(0x90 + code);
        self.u8((0x03 << 6) | (r8 & 7));
    }

    fn movzx_r32_r8(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.u8(0x0F);
        self.u8(0xB6);
        self.modrm_rr(dst, src);
    }

    fn jmp_label(&mut self, label: u32) {
        self.u8(0xE9);
        let at = self.here();
        self.u32(0);
        self.fixups.push(Fixup { at, label });
    }

    fn jcc_label(&mut self, code: u8, label: u32) {
        self.u8(0x0F);
        self.u8(0x80 + code);
        let at = self.here();
        self.u32(0);
        self.fixups.push(Fixup { at, label });
    }

    /// `mov rax, imm64; call rax` — a position-independent direct call.
    fn call_abs(&mut self, addr: usize) {
        self.mov_r_imm64(r::RAX, addr as u64);
        self.u8(0xFF);
        self.u8(0xD0); // call rax
    }

    fn ret(&mut self) {
        self.u8(0xC3);
    }

    fn push_r(&mut self, reg: u8) {
        if reg >= 8 {
            self.rex(false, 0, 0, reg);
        }
        self.u8(0x50 + (reg & 7));
    }

    fn pop_r(&mut self, reg: u8) {
        if reg >= 8 {
            self.rex(false, 0, 0, reg);
        }
        self.u8(0x58 + (reg & 7));
    }

    fn sub_rsp_imm8(&mut self, imm: i8) {
        self.rex(true, 0, 0, 0);
        self.u8(0x83);
        self.u8((0x03 << 6) | (5 << 3) | 4); // /5, rm=rsp
        self.u8(imm as u8);
    }

    fn add_rsp_imm8(&mut self, imm: i8) {
        self.rex(true, 0, 0, 0);
        self.u8(0x83);
        // mod=3 (register-direct): rm=100 without a SIB byte is rsp.
        self.u8((0x03 << 6) | (0 << 3) | 4); // /0, rm=rsp
        self.u8(imm as u8);
    }

    /// `lea reg, [rip+disp32]` — a position-independent address of a label
    /// inside this function's code (used for the abrupt-completion jump
    /// table, whose entries are rel32 displacements).
    fn lea_rip(&mut self, reg: u8, label: u32) {
        self.rex(true, reg, 0, 0);
        self.u8(0x8D);
        // mod=00, rm=101 → RIP-relative disp32.
        self.u8((reg & 7) << 3 | 0x05);
        let at = self.here();
        self.u32(0);
        self.fixups.push(Fixup { at, label });
    }

    /// `movsxd dst, [base + index*scale]` (scale is 4 or 8).
    fn movsxd_r_mem_sib(&mut self, dst: u8, base: u8, index: u8, scale: u8) {
        let s = match scale {
            8 => 3u8,
            _ => 2,
        };
        self.rex(true, dst, index, base);
        self.u8(0x63);
        // mod=00, rm=100 → SIB follows.
        self.u8((dst & 7) << 3 | 0x04);
        self.u8((s << 6) | ((index & 7) << 3) | (base & 7));
    }

    /// `jmp reg` — an indirect jump through a register.
    fn jmp_r(&mut self, reg: u8) {
        if reg >= 8 {
            self.rex(false, 0, 0, reg);
        }
        self.u8(0xFF);
        // mod=11, /4 (jmp r/m64).
        self.u8((0x3 << 6) | (4 << 3) | (reg & 7));
    }

    /// `cmp reg, imm8` (sign-extended).
    fn cmp_r_imm8(&mut self, dst: u8, imm: i8) {
        self.rex(true, 0, 0, dst);
        self.u8(0x83);
        // mod=11, /7 (cmp).
        self.u8((0x3 << 6) | (7 << 3) | (dst & 7));
        self.u8(imm as u8);
    }

    /// One jump-table entry: `dd label - base`.
    fn dd_label(&mut self, label: u32, base: u32) {
        let at = self.here();
        self.u32(0);
        self.rel_fixups.push(FixupRel { at, label, base });
    }

    fn resolve(mut self) -> Vec<u8> {
        for f in &self.fixups {
            let target = self
                .labels
                .get(f.label as usize)
                .copied()
                .flatten()
                .unwrap_or_else(|| panic!("unresolved label {}", f.label));
            let rel = target as i64 - (f.at as i64 + 4);
            let rel = i32::try_from(rel).expect("branch out of rel32 range");
            self.buf[f.at..f.at + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for f in &self.rel_fixups {
            let target = self
                .labels
                .get(f.label as usize)
                .copied()
                .flatten()
                .unwrap_or_else(|| panic!("unresolved label {}", f.label));
            let base = self
                .labels
                .get(f.base as usize)
                .copied()
                .flatten()
                .unwrap_or_else(|| panic!("unresolved base label {}", f.base));
            let rel = target as i64 - base as i64;
            let rel = i32::try_from(rel).expect("jump-table entry out of range");
            self.buf[f.at..f.at + 4].copy_from_slice(&rel.to_le_bytes());
        }
        self.buf
    }
}

// ---------------------------------------------------------------------------
// Lowering
// ---------------------------------------------------------------------------

/// Label id space: `0..nblocks` are block entries; the rest are internal.
struct Labels {
    nblocks: u32,
    next: u32,
    /// The shared epilogue label (returns the status in rax).
    epi: u32,
    /// The shared abrupt-completion dispatch stub (status in rax → block
    /// label through the jump table), allocated on first use.
    resume_dispatch: Option<u32>,
    /// The jump table the dispatch stub branches through, one entry per
    /// block, allocated on first use.
    jump_table: Option<u32>,
}

impl Labels {
    fn fresh(&mut self) -> u32 {
        let l = self.next;
        self.next += 1;
        l
    }

    /// The shared dispatch stub's label, allocating it (and the jump table it
    /// branches through) on first use.
    fn dispatch(&mut self) -> u32 {
        if let Some(l) = self.resume_dispatch {
            return l;
        }
        let l = self.fresh();
        self.resume_dispatch = Some(l);
        self.table();
        l
    }

    /// The jump table's label, allocating it on first use.
    fn table(&mut self) -> u32 {
        if let Some(l) = self.jump_table {
            return l;
        }
        let l = self.fresh();
        self.jump_table = Some(l);
        l
    }
}

/// Register-file byte offset of register `r`'s tag word.
#[inline]
fn tag_off(r: Reg) -> i32 {
    (r as i32) * 32
}

/// Register-file byte offset of register `r`'s payload word.
#[inline]
fn pay_off(r: Reg) -> i32 {
    (r as i32) * 32 + 8
}

/// Can a function with an exception-handler table be lowered natively?
///
/// The handler table itself is fine — the dispatch replicates the VM's
/// `plan_unwind` on the very same table. What is NOT fine is a *cleanup*
/// whose VM implementation reads or writes frame state the shared runtime
/// handler's synthetic frame does not carry (it restores the register file
/// and the closure environment, and nothing else):
///
///   * `with`/direct-eval push and pop the frame's environment STACK, which
///     the synthetic frame does not share;
///   * `using` disposals read the frame's suspended completion kind, which
///     lives in the VM's private `pending_stack`;
///   * `arguments`/rest parameters read the frame's argument vector, and
///     `super()` reads the constructor's class and receiver — all absent
///     from the synthetic frame.
///
/// Every one of those is a clean decline: the JX-VM runs the function.
fn admit_handler_table(func: &BytecodeFunction) -> bool {
    for b in &func.blocks {
        for i in &b.instrs {
            if matches!(
                i.opcode(),
                Opcode::PushWithEnv
                    | Opcode::PopEnv
                    | Opcode::Dispose
                    | Opcode::DisposeSeed
                    | Opcode::DisposeEnd
                    | Opcode::UsingBind
                    | Opcode::MakeArguments
                    | Opcode::RestArgs
                    | Opcode::SuperCall
                    | Opcode::SuperMethodCall
            ) {
                return false;
            }
        }
    }
    // Every handler must be classifiable from the marker protocol the
    // lowerer always emits (a `CatchHandler` marker for a catch, a
    // `FinallyResume` marker for a finally), and its handler PC must be a
    // block start — the native dispatch branches to a block label.
    for h in &func.handlers {
        if h.handler.offset != 0 {
            return false;
        }
        let is_catch = func
            .markers
            .iter()
            .any(|m| m.pc == h.handler && m.kind == crate::vm::bytecode::MarkerKind::CatchHandler);
        let is_finally = super::finally_resume_pc(func, h.handler.block).is_some();
        if !is_catch && !is_finally {
            return false;
        }
    }
    true
}

/// The block an abrupt completion at `pc` transfers to, if any handler
/// covers it — the VM's `plan_unwind` target for a throw.
fn throw_target(func: &BytecodeFunction, pc: Pc) -> Option<BlockId> {
    crate::vm::exceptions::plan_unwind(&func.handlers, pc, Completion::Throw)
        .map(|p| p.target_pc.block)
}

/// The finally block a return/break/continue at `pc` enters, if any covers
/// it — the VM's `completion_transfer` + `innermost_finally`.
fn finally_entry(
    func: &BytecodeFunction,
    pc: Pc,
    completion: Completion,
) -> Option<(BlockId, u64)> {
    let plan = crate::vm::exceptions::plan_unwind(&func.handlers, pc, completion)?;
    let (fe_pc, resume_pc) = super::innermost_finally_pc(func, &func.handlers, &plan)?;
    Some((
        fe_pc.block,
        resume_pc.map(|p| p.to_u64()).unwrap_or(u64::MAX),
    ))
}

/// The `FinallyResume` marker PC of the `Throw` at `pc`, when the lowerer
/// annotated it as a cleanup's synthesized rethrow.
fn finally_resume_at(func: &BytecodeFunction, pc: Pc) -> bool {
    func.markers.iter().any(|m| match m.kind {
        crate::vm::bytecode::MarkerKind::FinallyResume { handler } => m.pc == pc && handler.offset == 0,
        _ => false,
    })
}

/// Lower one verified function to machine code.
///
/// Returns `None` when the function's shape cannot be lowered soundly (the
/// caller then leaves the function to the JX-VM). An *unsupported opcode* is
/// never a refusal: it lowers to a call into the shared runtime handler.
///
/// A function with an exception-handler table IS lowered (BASELINE R8): the
/// handler table is the source of truth, the protected ranges become native
/// guarded regions, and a throw transfers to the covering handler block with
/// the pending exception bound for its entry `Catch` — the VM's own
/// `plan_unwind` selection, executed natively. What is declined is any shape
/// whose *cleanup* needs VM-frame state a linear body cannot model (see
/// [`admit_handler_table`]).
pub fn compile_function(
    func: &BytecodeFunction,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
) -> Option<CompiledFunction> {
    // --- admission ------------------------------------------------------
    // Generators/async functions park and resume through VM continuation
    // state a linear native body cannot reproduce.
    if crate::vm::helpers::has_gen_marker(&func.name)
        || crate::vm::helpers::has_async_marker(&func.name)
    {
        return None;
    }
    let has_handlers = !func.handlers.is_empty();
    if has_handlers && !admit_handler_table(func) {
        return None;
    }
    let nblocks = func.blocks.len() as u32;
    if nblocks == 0 {
        return None;
    }
    // Diagnostics: dump a small function's verified bytecode once, so a
    // register-level divergence between the emitted body and the interpreter
    // can be read off directly (`JX_BL_DEBUG=1`).
    if func.register_count <= 64 && super::baseline_debug_enabled() {
        bl_trace!(
            "DBG bytecode func={} regs={} blocks={} handlers={}",
            func.name,
            func.register_count,
            func.blocks.len(),
            func.handlers.len()
        );
        for (bi, b) in func.blocks.iter().enumerate() {
            for (oi, i) in b.instrs.iter().enumerate() {
                bl_trace!("DBG   [{bi}:{oi}] {i:?}");
            }
        }
    }
    // A register file this large cannot be addressed with the packed
    // operand fields the runtime handlers use.
    if func.register_count > (1 << 20) {
        return None;
    }
    for b in &func.blocks {
        if b.instrs.is_empty() {
            return None;
        }
    }
    // Defensive: a suspension opcode must never reach a linear body.
    for b in &func.blocks {
        for i in &b.instrs {
            if matches!(
                i.opcode(),
                Opcode::Yield | Opcode::YieldStar | Opcode::Await | Opcode::GenParamBound | Opcode::Eval
            ) {
                return None;
            }
        }
    }

    // Materialize the constant pool once: `Const`/`Str` become 32-byte
    // copies out of this table, so a literal costs two `movups` and a
    // string literal allocates its Rust String at compile time, not per
    // execution.
    let consts: Vec<Value> = func.constants.iter().map(Constant::to_value).collect();

    let mut labels = Labels {
        nblocks,
        // Block labels occupy 0..nblocks; the shared epilogue takes nblocks;
        // internal labels start after it.
        next: nblocks + 1,
        epi: nblocks,
        resume_dispatch: None,
        jump_table: None,
    };
    let mut asm = Asm::new(nblocks as usize + 64);
    let mut pc_map: Vec<(usize, Pc)> = Vec::new();
    // One inline-cache slot per guarded property site, allocated in lowering
    // order so the site number baked into the code is the index into `ics`.
    let mut next_site: u32 = 0;
    // One learned-lexical slot per guarded direct read, likewise in lowering
    // order.
    let mut next_lex: u32 = 0;
    // Out-of-line throw-dispatch stubs for the guarded regions: (label, the
    // PC whose handler table the dispatch consults).
    let mut throw_bails: Vec<(u32, Pc)> = Vec::new();

    // --- prologue -------------------------------------------------------
    // rbx = ctx, r12 = register file base, r13 = definitely-owning tag
    // mask, r14 = maybe-owning tag mask, r15 = scratch that survives a
    // runtime-helper call. Five pushes leave rsp 16-byte aligned at every
    // helper call (the SysV requirement: 8 at entry, minus 40).
    asm.push_r(r::RBX);
    asm.push_r(r::R12);
    asm.push_r(r::R13);
    asm.push_r(r::R14);
    asm.push_r(r::R15);
    asm.mov_r_r(r::RBX, r::RDI); // rdi = ctx
    asm.load_r_mem(r::R12, r::RBX, CTX_OFF_REGS as i32);
    asm.mov_r_imm64(r::R13, layout.own_mask);
    asm.mov_r_imm64(r::R14, layout.copy_mask);

    for (bi, block) in func.blocks.iter().enumerate() {
        asm.label(bi as u32);
        let n = block.instrs.len();
        for (oi, instr) in block.instrs.iter().enumerate() {
            let pc = Pc::new(bi as BlockId, oi as u32);
            pc_map.push((asm.here(), pc));
            let __t0 = std::time::Instant::now();
            lower_instr(
                &mut asm,
                &mut labels,
                layout,
                helpers,
                func,
                instr,
                pc,
                &mut next_site,
                &mut next_lex,
                &mut throw_bails,
            );
            let __dt = __t0.elapsed();
            if __dt.as_millis() >= 5 {
                bl_trace!(
                    "DBG slow-instr func={} pc={pc:?} {:?} {}ms",
                    func.name,
                    instr,
                    __dt.as_millis()
                );
            }
        }
        // The verifier requires a terminator; if one is ever missing, fall
        // through to the next block in layout order (the VM's rule).
        if !matches!(
            block.instrs.last().map(|i| i.opcode()),
            Some(Opcode::Jmp) | Some(Opcode::Ret) | Some(Opcode::Jcc) | Some(Opcode::LoopPoll)
        ) {
            asm.jmp_label((bi as u32) + 1);
        }
    }

    // --- shared epilogue -------------------------------------------------
    // Every exit funnels here with the status already in rax.
    asm.label(labels.epi);
    asm.pop_r(r::R15);
    asm.pop_r(r::R14);
    asm.pop_r(r::R13);
    asm.pop_r(r::R12);
    asm.pop_r(r::RBX);
    asm.ret();

    // --- abrupt-completion dispatch (out of line) --------------------------
    // One stub per guarded throw site: the helper's status is in rax, and a
    // propagating exception (ST_THROWN) is re-raised at this PC through the
    // frame's own handler table — the VM's `plan_unwind`, natively. Anything
    // else (a decline) takes the epilogue exactly as before.
    for (label, pc) in &throw_bails {
        asm.label(*label);
        // A propagating exception (ST_THROWN) is re-raised at this PC
        // through the frame's own handler table; a DECLINE is not an
        // exception — routing one into the throw dispatch would raise an
        // undefined value, so it leaves through the plain epilogue exactly
        // as the unguarded path does.
        asm.cmp_r_imm8(r::RAX, ST_THROWN as i8);
        let not_thrown = labels.fresh();
        asm.jcc_label(cc::NE, not_thrown);
        asm.mov_r_r(r::RDI, r::RBX);
        asm.mov_r_imm64(r::RSI, pack_pc(pc.block, pc.offset));
        asm.xor_rr(r::RDX, r::RDX); // kind = throw
        asm.mov_r_imm32(r::RCX, VAL_CTX_THROWN); // the value is ctx.thrown
        asm.xor_rr(r::R8, r::R8); // no break/continue target
        asm.call_abs(helpers.unwind);
        // The dispatch stub MUST exist here: the bail fires for an
        // exception arriving from a callee just as it does for a `Throw`
        // in this body, and falling back to the epilogue would drop the
        // exception (the activation would complete with a stale result).
        // `dispatch()` allocates it once, on first use.
        asm.jmp_label(labels.dispatch());
        asm.label(not_thrown);
        asm.jmp_label(labels.epi);
    }
    // The shared dispatch stub: a helper that transferred control returns
    // ST_OK with the destination block in `ctx.unwind_target`; every other
    // status is an ordinary epilogue exit.
    if let Some(d) = labels.resume_dispatch {
        asm.label(d);
        asm.test_rr(r::RAX, r::RAX);
        asm.jcc_label(cc::NE, labels.epi);
        asm.load_r_mem32(r::RAX, r::RBX, CTX_OFF_UNWIND_TARGET as i32);
        let jt = labels.table();
        asm.lea_rip(r::R10, jt);
        asm.movsxd_r_mem_sib(r::RAX, r::R10, r::RAX, 4);
        asm.add_rr(r::RAX, r::R10);
        asm.jmp_r(r::RAX);
    }
    // The jump table itself: one rel32 entry per block, indexed by the block
    // id a dispatch wrote into `ctx.unwind_target`.
    if let Some(jt) = labels.jump_table {
        asm.label(jt);
        for b in 0..nblocks {
            asm.dd_label(b, jt);
        }
    }

    let code = asm.resolve();
    Some(CompiledFunction {
        code,
        entry: 0,
        consts,
        pc_map,
        register_count: func.register_count,
        // `IC_WAYS` entries per site, laid out contiguously: site `s` owns
        // `ics[s * IC_WAYS .. (s + 1) * IC_WAYS]`. The base pointer and the
        // site count are what the lanes cache in `NativeCtx`.
        ics: vec![std::cell::Cell::new(IcEntry::default()); next_site as usize * IC_WAYS],
        lex: vec![LexEntry::default(); next_lex as usize],
    })
}

/// Can this opcode raise a guest-visible exception from the emitted code?
///
/// [`Opcode::may_throw`] answers that question for the interpreter's own
/// dispatch, where the loose-comparison family is executed by a routine that
/// returns `Result` like every other op. The native body does not run those
/// comparisons through a fallible routine: the `Int`/`Float`/`Bool` lanes are
/// inline and cannot throw, but the residual lane is the shared runtime
/// handler, and that handler *can* throw — `==`/`!=` and the abstract
/// relational operators run `ToPrimitive` on their operands, which calls a
/// guest `valueOf`/`toString`/`Symbol.toPrimitive` and therefore may raise
/// anything at all.
///
/// A throw from that lane must transfer to the covering handler *at this PC*
/// exactly like a `Throw` in the body does. Without the guard the status
/// (`ST_THROWN`) falls through to the plain epilogue, which leaves the
/// function with the exception instead of entering the frame's own catch —
/// the exception then escapes the program (measured on
/// `language/expressions/equals/S11.9.1_A7.8`, whose CHECK#7/#8 expect the
/// `valueOf` throw to be caught by the `try` around the `==`).
///
/// The predicate is deliberately a superset: over-approximating only costs a
/// `test`/`jcc` on a path that already made a call.
fn may_throw_here(op: Opcode) -> bool {
    op.may_throw()
        || matches!(
            op,
            Opcode::Eq
                | Opcode::Ne
                | Opcode::Lt
                | Opcode::Le
                | Opcode::Gt
                | Opcode::Ge
        )
}

/// Lower one instruction.
fn lower_instr(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    func: &BytecodeFunction,
    instr: &Instr,
    pc: Pc,
    next_site: &mut u32,
    next_lex: &mut u32,
    throw_bails: &mut Vec<(u32, Pc)>,
) {
    let epi = labels.epi;
    // A guarded region: an instruction that can throw inside a protected
    // range re-raises at its own PC through the frame's handler table
    // instead of leaving the function. The stub is out of line, so the
    // fast path pays exactly what it paid before (`test` + `jcc`).
    let bail = if may_throw_here(instr.opcode()) && throw_target(func, pc).is_some() {
        let l = labels.fresh();
        throw_bails.push((l, pc));
        l
    } else {
        epi
    };
    match instr {
        // ---- values ---------------------------------------------------
        Instr::Const { dst, k } | Instr::Str { dst, k } => {
            // The materialized pool is indexed exactly like `func.constants`.
            let owning = func
                .constants
                .get(*k as usize)
                .map(constant_is_owning)
                .unwrap_or(true);
            emit_const_load(asm, labels, helpers, layout, *k, owning, *dst);
        }
        Instr::Mov { dst, src } => {
            // A self-move is a no-op (the bootstrap patch emits one); doing
            // it as a copy would release the source before reading it.
            if dst != src {
                emit_reg_copy(asm, labels, helpers, layout, *src, *dst);
            }
        }
        Instr::Undef { dst } => {
            store_imm_value(asm, labels, helpers, layout, layout.tag_undefined, 0, *dst)
        }
        Instr::Null { dst } => {
            store_imm_value(asm, labels, helpers, layout, layout.tag_null, 0, *dst)
        }
        Instr::Bool { dst, val } => store_imm_value(
            asm,
            labels,
            helpers,
            layout,
            layout.tag_bool,
            u64::from(*val),
            *dst,
        ),
        Instr::Tdz { dst } => {
            store_imm_value(asm, labels, helpers, layout, layout.tag_tdz, 0, *dst)
        }
        Instr::CheckTDZ { dst, src } => {
            // A TDZ read is a ReferenceError: hand the op to the VM, which
            // throws through its own unwind machinery.
            asm.load_r_mem(r::RAX, r::R12, tag_off(*src));
            asm.mov_r_imm64(r::RCX, layout.tag_tdz);
            asm.cmp_rr(r::RAX, r::RCX);
            let slow = labels.fresh();
            asm.jcc_label(cc::E, slow);
            emit_reg_copy(asm, labels, helpers, layout, *src, *dst);
            let done = labels.fresh();
            asm.jmp_label(done);
            asm.label(slow);
            emit_vm_op(asm, helpers, pc, bail);
            asm.label(done);
        }

        // ---- arithmetic / bitwise --------------------------------------
        Instr::Add { dst, a, b } => {
            emit_arith(asm, labels, layout, helpers, pc, Arith::Add, *a, *b, *dst, bail)
        }
        Instr::Sub { dst, a, b } => {
            emit_arith(asm, labels, layout, helpers, pc, Arith::Sub, *a, *b, *dst, bail)
        }
        Instr::Mul { dst, a, b } => {
            emit_arith(asm, labels, layout, helpers, pc, Arith::Mul, *a, *b, *dst, bail)
        }
        Instr::Div { dst, a, b } => {
            emit_arith(asm, labels, layout, helpers, pc, Arith::Div, *a, *b, *dst, bail)
        }
        Instr::Mod { dst, a, b } => {
            emit_arith(asm, labels, layout, helpers, pc, Arith::Mod, *a, *b, *dst, bail)
        }
        Instr::Neg { dst, a } => emit_neg(asm, labels, layout, helpers, pc, *a, *dst, bail),
        Instr::Not { dst, a } => emit_not(asm, labels, layout, helpers, pc, *a, *dst, bail),
        Instr::BitNot { dst, a } => emit_bitnot(asm, labels, layout, helpers, pc, *a, *dst, bail),
        Instr::BitAnd { dst, a, b } => emit_bitop(asm, labels, layout, helpers, pc, BitOp::And, *a, *b, *dst, bail),
        Instr::BitOr { dst, a, b } => emit_bitop(asm, labels, layout, helpers, pc, BitOp::Or, *a, *b, *dst, bail),
        Instr::BitXor { dst, a, b } => emit_bitop(asm, labels, layout, helpers, pc, BitOp::Xor, *a, *b, *dst, bail),
        Instr::Shl { dst, a, b } => emit_bitop(asm, labels, layout, helpers, pc, BitOp::Shl, *a, *b, *dst, bail),
        Instr::Shr { dst, a, b } => emit_bitop(asm, labels, layout, helpers, pc, BitOp::Shr, *a, *b, *dst, bail),
        Instr::UShr { dst, a, b } => emit_bitop(asm, labels, layout, helpers, pc, BitOp::UShr, *a, *b, *dst, bail),

        // ---- comparison / equality -------------------------------------
        Instr::Eq { dst, a, b } => emit_cmp(asm, labels, layout, helpers, pc, Cmp::Eq, *a, *b, *dst, bail),
        Instr::Ne { dst, a, b } => emit_cmp(asm, labels, layout, helpers, pc, Cmp::Ne, *a, *b, *dst, bail),
        Instr::StrictEq { dst, a, b } => emit_cmp(asm, labels, layout, helpers, pc, Cmp::StrictEq, *a, *b, *dst, bail),
        Instr::StrictNe { dst, a, b } => emit_cmp(asm, labels, layout, helpers, pc, Cmp::StrictNe, *a, *b, *dst, bail),
        Instr::Lt { dst, a, b } => emit_cmp(asm, labels, layout, helpers, pc, Cmp::Lt, *a, *b, *dst, bail),
        Instr::Le { dst, a, b } => emit_cmp(asm, labels, layout, helpers, pc, Cmp::Le, *a, *b, *dst, bail),
        Instr::Gt { dst, a, b } => emit_cmp(asm, labels, layout, helpers, pc, Cmp::Gt, *a, *b, *dst, bail),
        Instr::Ge { dst, a, b } => emit_cmp(asm, labels, layout, helpers, pc, Cmp::Ge, *a, *b, *dst, bail),

        // ---- conversion ------------------------------------------------
        Instr::ToBoolean { dst, src } => emit_to_boolean(asm, labels, layout, helpers, pc, *src, *dst, bail),
        Instr::ToNumber { dst, src } => {
            emit_to_number(asm, labels, layout, helpers, pc, *src, *dst)
        }
        Instr::TypeOf { .. } => emit_helper_op(asm, helpers, pc, bail),
        // ToNumeric/NumericStep inline the VM's own scalar arms (Int/Float/
        // Number) and send everything else to the shared runtime handler.
        Instr::ToNumeric { dst, src } => {
            emit_to_numeric(asm, labels, layout, helpers, pc, *src, *dst, bail)
        }
        Instr::NumericStep { dst, src, inc } => {
            emit_numeric_step(asm, labels, layout, helpers, pc, *src, *dst, *inc, bail)
        }

        // ---- control ---------------------------------------------------
        Instr::Jmp { target } => asm.jmp_label(*target),
        Instr::LoopPoll { target } => asm.jmp_label(*target),
        Instr::Jcc { cond, target } => {
            // ToBoolean on the live value; the object case is a runtime call.
            emit_to_boolean_into(asm, labels, layout, helpers, *cond);
            asm.test_rr(r::RAX, r::RAX);
            asm.jcc_label(cc::NE, *target);
            // Not taken: the VM falls through to the next block in layout
            // order, which is what a `Jcc` at the end of a block means.
            asm.jmp_label(pc.block + 1);
        }
        Instr::Ret { val } => {
            // A return inside a protected range runs the covering *finally*
            // blocks first (the VM's `completion_transfer`): enter the
            // innermost one and suspend the return there. With no covering
            // finally the return takes its final action now.
            if !func.handlers.is_empty()
                && finally_entry(func, pc, Completion::Return).is_some()
            {
                emit_completion(asm, labels, helpers, pc, 1, *val as u32, 0);
                return;
            }
            // A move, not a copy: the runtime handler takes the value out of
            // the register (leaving `Undefined` behind) so exactly one owner
            // survives, and records the completion status.
            asm.mov_r_r(r::RDI, r::RBX);
            asm.mov_r_imm32(r::RSI, *val as u32);
            asm.call_abs(helpers.ret);
            asm.jmp_label(bail);
        }

        // ---- calls / closures ------------------------------------------
        Instr::CallMethodConst { .. } if helpers.direct_methods => {
            emit_gc_poll(asm, helpers);
            emit_call(asm, helpers, pc, bail);
        }
        Instr::RestArgs { .. } | Instr::MakeArguments { .. }
        | Instr::Call { .. } | Instr::CallThis { .. } | Instr::New { .. } => {
            emit_gc_poll(asm, helpers);
            emit_call(asm, helpers, pc, bail);
        }
        Instr::Closure { dst, fid } => {
            // `Value::Closure { func, env: 0 }` — env 0 is the VM's own
            // encoding for "no captured environment".
            emit_release(asm, labels, helpers, layout, *dst, None);
            asm.mov_r_imm64(r::RAX, layout.tag_closure);
            asm.store_mem_r(r::R12, tag_off(*dst), r::RAX);
            asm.mov_r_imm64(r::RAX, *fid as u64);
            asm.store_mem_r(r::R12, pay_off(*dst), r::RAX);
            asm.mov_r_imm64(r::RAX, 0);
            asm.store_mem_r(r::R12, pay_off(*dst) + 8, r::RAX);
        }
        Instr::GetEnv { dst, name } | Instr::GetEnvStrict { dst, name } => {
            let is_strict = matches!(instr, Instr::GetEnvStrict { .. });
            if let Some(entry) = helpers.lex_read {
                // The guarded direct read. The emitted call carries the
                // lexical-site number (the index into the function's learned
                // `lex` table) and the PC of THIS instruction, so the
                // helper's fallback is the exact VM operation for this
                // instruction — never a replay from function entry.
                let site = *next_lex;
                *next_lex += 1;
                emit_lex_read(
                    asm,
                    labels,
                    helpers,
                    entry,
                    site,
                    *name,
                    *dst,
                    is_strict as u32,
                    pc,
                    bail,
                );
            } else if let Some(entry) = helpers.lexical_read {
                // SysV: ctx, packed PC, name register, destination, strict flag.
                // The helper owns the cold continuation, including VM parking.
                asm.mov_r_r(r::RDI, r::RBX);
                asm.mov_r_imm64(r::RSI, pack_pc(pc.block, pc.offset));
                asm.mov_r_imm32(r::RDX, *name);
                asm.mov_r_imm32(r::RCX, *dst);
                asm.mov_r_imm32(r::R8, is_strict as u32);
                asm.call_abs(entry);
                asm.test_rr(r::RAX, r::RAX);
                asm.jcc_label(cc::NE, bail);
            } else {
                emit_helper_op(asm, helpers, pc, bail);
            }
        }
        Instr::GetThis { .. }
        | Instr::GetSelfClosure { .. }
        | Instr::GetGlobalEnv { .. }
        | Instr::SetEnv { .. }
        | Instr::GetCurEnv { .. }
        | Instr::PushEnv { .. }
        | Instr::PopEnv
        | Instr::SetEnvStrict { .. }
        | Instr::GetEnvRef { .. }
        | Instr::SetEnvRef { .. }
        | Instr::DynDelete { .. }
        // Realm bootstrap: the entry prologue performs one of each per
        // program. They are pure register/realm bookkeeping the shared
        // handler answers directly, so routing them here instead of the
        // VM-op park removes two order-of-magnitude-more-expensive calls
        // from every program's startup.
        | Instr::ClosureEnv { .. }
        | Instr::SetGlobalEnv { .. } => emit_helper_op(asm, helpers, pc, bail),

        // ---- objects ---------------------------------------------------
        Instr::NewObject { dst } => emit_alloc(asm, labels, helpers, pc, bail, *dst),
        Instr::ToPropKey { dst, src } => {
            let done = emit_index_probe(asm, labels, layout, *src, *dst, None);
            emit_vm_op(asm, helpers, pc, bail);
            asm.label(done);
        }
        Instr::GetProp { dst, obj, key } => {
            let done = emit_index_probe(asm, labels, layout, *key, *dst, Some(*obj));
            // A dynamic key still takes the guarded own-data lane: the probe
            // reads the name straight out of the key register, so a
            // monomorphic site never allocates a key string. The lane cache
            // is keyed on (heap, shape, name), which is exactly the VM's own
            // keying, so a polymorphic or exotic site simply declines.
            emit_prop_load(
                asm,
                labels,
                layout,
                helpers,
                pc,
                bail,
                *obj,
                *dst,
                pack_key_src(*key, 0),
                SITE_NONE,
                false,
            );
            asm.label(done);
        }
        Instr::GetPropConst { dst, obj, key } => {
            // A plain string key gets its own inline-cache slot; anything
            // else (an ill-formed UTF-16 key) keeps the shared handler,
            // which preserves the VM's own conversion order.
            let site = match func.constants.get(*key as usize) {
                Some(Constant::Str(_)) => {
                    let s = *next_site;
                    *next_site += 1;
                    s
                }
                _ => {
                    emit_gc_poll(asm, helpers);
                    emit_helper_op(asm, helpers, pc, bail);
                    return;
                }
            };
            emit_prop_load(
                asm,
                labels,
                layout,
                helpers,
                pc,
                bail,
                *obj,
                *dst,
                key_reg_const(*key),
                site,
                // The primitive-String `length` lane is emitted only for the
                // site whose key IS the constant `"length"`: every other site
                // keeps byte-identical code, and a dynamic key
                // (`Instr::GetProp`) never takes it.
                matches!(func.constants.get(*key as usize), Some(Constant::Str(s)) if s.as_str() == "length")
                    && super::str_length_lane_enabled(),
            )
        }
        Instr::SetProp { dst, obj, key, val } => emit_prop_store(
            asm,
            labels,
            layout,
            helpers,
            pc,
            bail,
            *obj,
            *dst,
            *val,
            pack_key_src(*key, 0),
            SITE_NONE,
        ),
        Instr::SetPropConst { dst, obj, key, val } => {
            let site = match func.constants.get(*key as usize) {
                Some(Constant::Str(_)) => {
                    let s = *next_site;
                    *next_site += 1;
                    s
                }
                _ => {
                    emit_gc_poll(asm, helpers);
                    emit_helper_op(asm, helpers, pc, bail);
                    return;
                }
            };
            emit_prop_store(
                asm,
                labels,
                layout,
                helpers,
                pc,
                bail,
                *obj,
                *dst,
                *val,
                key_reg_const(*key),
                site,
            )
        }

        // ---- arrays -----------------------------------------------------
        // The guarded array lanes answer the dense cases directly; any
        // decline (a non-zero status, with no effect) performs the exact
        // operation on the JX-VM through the shared runtime handler, which
        // is what the catch-all at the end of this match does.
        Instr::NewArray { .. }
        | Instr::NewArrayHoles { .. }
        | Instr::ArrayLength { .. }
        | Instr::ArrayPush { .. }
        | Instr::GetElem { .. }
        | Instr::SetElem { .. } => {
            let done = labels.fresh();
            let declined = labels.fresh();
            asm.mov_r_r(r::RDI, r::RBX);
            asm.mov_r_imm64(r::RSI, pack_pc(pc.block, pc.offset));
            asm.call_abs(helpers.array_op);
            asm.test_rr(r::RAX, r::RAX);
            asm.jcc_label(cc::E, done);
            asm.label(declined);
            emit_vm_op(asm, helpers, pc, bail);
            asm.label(done);
        }

        Instr::CheckBase { obj } => {
            // RequireObjectCoercible has no effects on a non-nullish base.
            // Keep the original PC on failure, ahead of ToPropertyKey.
            let fail = labels.fresh();
            let done = labels.fresh();
            asm.load_r_mem(r::RAX, r::R12, tag_off(*obj));
            jump_if_nullish(asm, layout, r::RAX, fail);
            asm.jmp_label(done);
            asm.label(fail);
            emit_vm_op(asm, helpers, pc, bail);
            asm.label(done);
        }

        // ---- strings ---------------------------------------------------
        Instr::StrLen { .. } | Instr::StrCharAt { .. } | Instr::StrSlice { .. } => {
            emit_helper_op(asm, helpers, pc, bail)
        }

        // ---- abrupt completions ----------------------------------------
        // Break/continue run covering *finally* blocks inner-to-outer and
        // then transfer to the lowerer-resolved target; with no covering
        // handler they are plain jumps, exactly as the VM's
        // `completion_transfer` resolves them.
        Instr::Break { target } | Instr::Continue { target } => {
            let completion = if matches!(instr, Instr::Break { .. }) {
                Completion::Break
            } else {
                Completion::Continue
            };
            if !func.handlers.is_empty()
                && finally_entry(func, pc, completion).is_some()
            {
                let kind = if matches!(completion, Completion::Break) { 2 } else { 3 };
                emit_completion(asm, labels, helpers, pc, kind, VAL_NONE, *target as u32);
                return;
            }
            asm.jmp_label(*target);
        }
        // `Catch dst` — handler-entry op: bind the pending exception. Only
        // reachable in a function with a handler table (admission), and the
        // dispatch always sets the pending value before transferring here.
        Instr::Catch { dst } => {
            asm.mov_r_r(r::RDI, r::RBX);
            asm.mov_r_imm32(r::RSI, *dst as u32);
            asm.call_abs(helpers.catch);
            asm.test_rr(r::RAX, r::RAX);
            asm.jcc_label(cc::NE, bail);
        }
        Instr::Throw { val } => {
            if !func.handlers.is_empty() {
                if finally_resume_at(func, pc) {
                    // The synthesized rethrow that ends a cleanup block:
                    // resume the completion suspended on entry to it, or
                    // throw afresh (the VM's `Throw` arm).
                    asm.mov_r_r(r::RDI, r::RBX);
                    asm.mov_r_imm64(r::RSI, pack_pc(pc.block, pc.offset));
                    asm.mov_r_imm32(r::RDX, *val as u32);
                    asm.call_abs(helpers.finally_resume);
                    asm.jmp_label(labels.dispatch());
                    return;
                }
                // A throw inside a protected range transfers to the covering
                // handler (a catch block, or a finally's exceptional path)
                // with the pending exception bound; with no covering handler
                // it leaves the frame as ST_THROWN, value in `ctx.thrown`.
                emit_completion(asm, labels, helpers, pc, 0, *val as u32, 0);
                return;
            }
            emit_vm_op(asm, helpers, pc, bail);
        }

        // ---- everything else -------------------------------------------
        // Never a refusal: the operation is performed by the shared runtime
        // handler on the JX-VM with this frame's exact register state.
        _ => emit_vm_op(asm, helpers, pc, bail),
    }
}

/// `call jx_bl_unwind(ctx, pc, kind, val_reg, target)` followed by the
/// shared dispatch stub — the native abrupt-completion protocol for
/// `Ret`/`Break`/`Continue`/`Throw` inside a protected region.
fn emit_completion(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    pc: Pc,
    kind: u32,
    val_reg: u32,
    target: u32,
) {
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm64(r::RSI, pack_pc(pc.block, pc.offset));
    asm.mov_r_imm32(r::RDX, kind);
    asm.mov_r_imm32(r::RCX, val_reg);
    asm.mov_r_imm32(r::R8, target);
    asm.call_abs(helpers.unwind);
    asm.jmp_label(labels.dispatch());
}

/// Write a 32-byte immediate value (tag + payload) into a register slot.
///
/// The slot is an *owned* slot: the previous occupant is released first (a
/// no-op guard for the scalar values this helper writes).
fn store_imm_value(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    layout: &ValueLayout,
    tag: u64,
    payload: u64,
    dst: Reg,
) {
    emit_release(asm, labels, helpers, layout, dst, None);
    asm.mov_r_imm64(r::RAX, tag);
    asm.store_mem_r(r::R12, tag_off(dst), r::RAX);
    asm.mov_r_imm64(r::RAX, payload);
    asm.store_mem_r(r::R12, pay_off(dst), r::RAX);
}

// ---------------------------------------------------------------------------
// Ownership
// ---------------------------------------------------------------------------

/// Release the current occupant of `dst` before it is overwritten.
///
/// `Value` is a Rust enum whose `String` / `Utf16String` / `BuiltinMethod`
/// variants own heap buffers, so a register slot is an owned slot: the VM's
/// own `regs[dst] = v` assignment drops the previous value, and the native
/// body must do the same or the program leaks (and, worse, a bitwise copy of
/// an owning value would give two owners one buffer).
///
/// `live` names a register holding a value that must survive the release
/// call; it is parked in the callee-saved `r15` across the call.
///
/// The guard (`shr` the tag into a small index, `bt` it against the owning
/// mask in `r13`) keeps the scalar case free of a call: a hot numeric loop
/// never takes it.
fn emit_release(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    layout: &ValueLayout,
    dst: Reg,
    live: Option<u8>,
) {
    if let Some(v) = live {
        asm.mov_r_r(r::R15, v);
    }
    asm.load_r_mem(r::RAX, r::R12, tag_off(dst));
    if layout.untagged_builtin {
        // A `BuiltinMethod`'s first word is its method String's capacity,
        // never a tag: bit 63 is clear for it and set for every real tag
        // (verified in `discover_value_layout`). It owns heap memory, so it
        // must be released like a `String`.
        asm.test_rr(r::RAX, r::RAX);
        let own = labels.fresh();
        asm.jcc_label(cc::NS, own);
        asm.and_eax_imm32(layout.own_and);
        asm.bt_rr(r::R13, r::RAX);
        let skip = labels.fresh();
        // CF set => the tag is in the owning mask.
        asm.jcc_label(cc::AE, skip);
        asm.label(own);
        asm.mov_r_r(r::RDI, r::RBX);
        asm.mov_r_imm32(r::RSI, dst as u32);
        asm.call_abs(helpers.release);
        asm.label(skip);
    } else {
        asm.and_eax_imm32(layout.own_and);
        asm.bt_rr(r::R13, r::RAX);
        let skip = labels.fresh();
        // CF set => the tag is in the owning mask.
        asm.jcc_label(cc::AE, skip);
        asm.mov_r_r(r::RDI, r::RBX);
        asm.mov_r_imm32(r::RSI, dst as u32);
        asm.call_abs(helpers.release);
        asm.label(skip);
    }
    if let Some(v) = live {
        asm.mov_r_r(v, r::R15);
    }
}

/// `regs[dst] = regs[src]` with correct ownership.
///
/// A scalar source is two `movups`; an owning source is cloned through the
/// runtime so exactly one owner survives. The guard uses the *conservative*
/// mask: a false negative here would alias one buffer to two owners.
fn emit_reg_copy(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    layout: &ValueLayout,
    src: Reg,
    dst: Reg,
) {
    emit_release(asm, labels, helpers, layout, dst, None);
    asm.load_r_mem(r::RAX, r::R12, tag_off(src));
    if layout.untagged_builtin {
        // A `BuiltinMethod`'s first word is its method String's capacity,
        // never a tag: bit 63 is clear for it and set for every real tag.
        // It owns a `Box` and a `String`, so a bitwise copy would alias both
        // — clone it instead, exactly as the conservative mask does for the
        // tagged owning variants.
        asm.test_rr(r::RAX, r::RAX);
        let clone = labels.fresh();
        asm.jcc_label(cc::NS, clone);
        asm.and_eax_imm32(layout.own_and);
        asm.bt_rr(r::R14, r::RAX);
        let fast = labels.fresh();
        asm.jcc_label(cc::AE, fast);
        asm.label(clone);
        asm.mov_r_r(r::RDI, r::RBX);
        asm.mov_r_imm32(r::RSI, dst as u32);
        asm.mov_r_imm32(r::RDX, src as u32);
        asm.call_abs(helpers.mov);
        let done = labels.fresh();
        asm.jmp_label(done);
        asm.label(fast);
        asm.movups_load(0, r::R12, tag_off(src));
        asm.movups_store(r::R12, tag_off(dst), 0);
        asm.movups_load(0, r::R12, tag_off(src) + 16);
        asm.movups_store(r::R12, tag_off(dst) + 16, 0);
        asm.label(done);
    } else {
        asm.and_eax_imm32(layout.own_and);
        asm.bt_rr(r::R14, r::RAX);
        let fast = labels.fresh();
        asm.jcc_label(cc::AE, fast);
        asm.mov_r_r(r::RDI, r::RBX);
        asm.mov_r_imm32(r::RSI, dst as u32);
        asm.mov_r_imm32(r::RDX, src as u32);
        asm.call_abs(helpers.mov);
        let done = labels.fresh();
        asm.jmp_label(done);
        asm.label(fast);
        asm.movups_load(0, r::R12, tag_off(src));
        asm.movups_store(r::R12, tag_off(dst), 0);
        asm.movups_load(0, r::R12, tag_off(src) + 16);
        asm.movups_store(r::R12, tag_off(dst) + 16, 0);
        asm.label(done);
    }
}

/// `regs[dst] = consts[k]`.
///
/// `owning` is decided at compile time from the `Constant` itself, so a
/// literal costs two `movups` out of the materialized pool and only a
/// string literal takes the cloning path.
fn emit_const_load(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    layout: &ValueLayout,
    k: u32,
    owning: bool,
    dst: Reg,
) {
    emit_release(asm, labels, helpers, layout, dst, None);
    if owning {
        asm.mov_r_r(r::RDI, r::RBX);
        asm.mov_r_imm32(r::RSI, dst as u32);
        asm.mov_r_imm32(r::RDX, k);
        asm.call_abs(helpers.const_clone);
        return;
    }
    asm.load_r_mem(r::RCX, r::RBX, super::frame::CTX_OFF_CONSTS as i32);
    let disp = (k as i32) * 32;
    asm.movups_load(0, r::RCX, disp);
    asm.movups_store(r::R12, tag_off(dst), 0);
    asm.movups_load(0, r::RCX, disp + 16);
    asm.movups_store(r::R12, tag_off(dst) + 16, 0);
}

/// Does materialising this constant produce a value that owns heap memory?
fn constant_is_owning(c: &Constant) -> bool {
    matches!(
        c,
        Constant::Str(_) | Constant::Utf16(_)
    )
}

/// `call jx_bl_op(ctx, pc)` — the operation is read from the bytecode at
/// `pc`, performed through the runtime, and its result written to the
/// destination register. A non-zero status leaves the function.
fn emit_helper_op(asm: &mut Asm, helpers: &HelperAddrs, pc: Pc, epi: u32) {
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm64(r::RSI, pack_pc(pc.block, pc.offset));
    asm.call_abs(helpers.op);
    asm.test_rr(r::RAX, r::RAX);
    asm.jcc_label(cc::NE, epi);
}

/// `call jx_bl_op_nolane(ctx, pc)` — the shared runtime handler with the
/// guarded property lanes already spent.
///
/// The fallback of an inline property probe (and of the inline allocator):
/// the probe ran the VM's own guarded lane, so re-running it here would
/// perform the same admission twice. Everything the handler does *after*
/// the lane — the synchronous ordinary [[Set]], the VM-operation park — is
/// unchanged, so the answer is byte-for-byte the one [`emit_helper_op`]
/// would have produced.
fn emit_helper_op_nolane(asm: &mut Asm, helpers: &HelperAddrs, pc: Pc, epi: u32) {
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm64(r::RSI, pack_pc(pc.block, pc.offset));
    asm.call_abs(helpers.op_nolane);
    asm.test_rr(r::RAX, r::RAX);
    asm.jcc_label(cc::NE, epi);
}

/// `call jx_bl_vm_op(ctx, pc)` — the same operation, executed on the JX-VM.
fn emit_vm_op(asm: &mut Asm, helpers: &HelperAddrs, pc: Pc, epi: u32) {
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm64(r::RSI, pack_pc(pc.block, pc.offset));
    asm.call_abs(helpers.vm_op);
    asm.test_rr(r::RAX, r::RAX);
    asm.jcc_label(cc::NE, epi);
}

/// `call jx_bl_gc_poll(ctx)` — budget-gated safepoint.
fn emit_gc_poll(asm: &mut Asm, helpers: &HelperAddrs) {
    asm.mov_r_r(r::RDI, r::RBX);
    asm.call_abs(helpers.gc_poll);
}

// ---------------------------------------------------------------------------
// Guarded property lanes and ordinary-object allocation
// ---------------------------------------------------------------------------

/// `call jx_bl_prop_load(ctx, site, obj, dst, key_src)` — the guarded
/// own-data load lane.
///
/// The only inline part is the receiver's tag: everything that needs the
/// heap (the shape guard, the slot, the field) is one probe call, because a
/// `Value::Object` is a semantic handle whose resolution belongs to the heap
/// owner. The probe answers from the site's inline cache when the receiver's
/// shape matches; otherwise it re-learns the slot or declines. A decline is
/// never a refusal and never a wrong answer: the shared runtime handler then
/// performs the VM's exact operation with this frame's register state.
fn emit_prop_load(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    epi: u32,
    obj: Reg,
    dst: Reg,
    key_src: u64,
    site: u32,
    str_length: bool,
) {
    // A site that can learn is a CONSTANT-key site (the lowering allocates a
    // site id only for a `Constant::Str` key), which is what lets the store
    // lane's negative-descriptor proof compare `key_src` alone and treat the
    // site's key as fixed. Pin that invariant here instead of assuming it
    // silently: a dynamic-key site must keep `SITE_NONE`.
    debug_assert!(
        site == SITE_NONE || (key_src >> 32) == KEY_REG_NONE as u64,
        "a learned site must carry a constant key"
    );
    asm.load_r_mem(r::RAX, r::R12, tag_off(obj));
    asm.mov_r_imm64(r::RCX, layout.tag_object);
    asm.cmp_rr(r::RAX, r::RCX);
    let slow = labels.fresh();
    asm.jcc_label(cc::NE, slow);
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm32(r::RSI, site);
    asm.mov_r_imm32(r::RDX, obj);
    asm.mov_r_imm32(r::RCX, dst);
    asm.mov_r_imm64(r::R8, key_src);
    asm.call_abs(helpers.prop_load);
    asm.test_rr(r::RAX, r::RAX);
    let done = labels.fresh();
    // ST_OK is 0: the destination register already holds the value.
    asm.jcc_label(cc::E, done);
    asm.label(slow);
    if str_length {
        // `s.length` on a primitive String: the guarded own-data lane needs a
        // `Value::Object` receiver, so a primitive one reaches only the park.
        // The answer is a pure function of the string (the String exotic own
        // `length` is the code-unit count and shadows the prototype), so the
        // site whose key is the constant `"length"` answers it here, with the
        // unchanged park as its decline.
        asm.mov_r_r(r::RDI, r::RBX);
        asm.mov_r_imm32(r::RSI, obj);
        asm.mov_r_imm32(r::RDX, dst);
        asm.mov_r_imm64(r::RCX, key_src);
        asm.call_abs(helpers.str_length);
        asm.test_rr(r::RAX, r::RAX);
        // ST_OK is 0: the destination register already holds the length.
        asm.jcc_label(cc::E, done);
    }
    emit_gc_poll(asm, helpers);
    emit_helper_op_nolane(asm, helpers, pc, epi);
    asm.label(done);
}

/// `call jx_bl_prop_store(ctx, site, obj, dst, val, key_src)` — the guarded
/// own-data store lane. Same contract as [`emit_prop_load`]: the probe
/// answers from the inline cache, and anything it declines is performed by
/// the shared runtime handler.
fn emit_prop_store(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    epi: u32,
    obj: Reg,
    dst: Reg,
    val: Reg,
    key_src: u64,
    site: u32,
) {
    // A site that can learn is a CONSTANT-key site (the lowering allocates a
    // site id only for a `Constant::Str` key), which is what lets the store
    // lane's negative-descriptor proof compare `key_src` alone and treat the
    // site's key as fixed. Pin that invariant here instead of assuming it
    // silently: a dynamic-key site must keep `SITE_NONE`.
    debug_assert!(
        site == SITE_NONE || (key_src >> 32) == KEY_REG_NONE as u64,
        "a learned site must carry a constant key"
    );
    asm.load_r_mem(r::RAX, r::R12, tag_off(obj));
    asm.mov_r_imm64(r::RCX, layout.tag_object);
    asm.cmp_rr(r::RAX, r::RCX);
    let slow = labels.fresh();
    asm.jcc_label(cc::NE, slow);
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm32(r::RSI, site);
    asm.mov_r_imm32(r::RDX, obj);
    asm.mov_r_imm32(r::RCX, dst);
    asm.mov_r_imm32(r::R8, val);
    asm.mov_r_imm64(r::R9, key_src);
    asm.call_abs(helpers.prop_store);
    asm.test_rr(r::RAX, r::RAX);
    let done = labels.fresh();
    asm.jcc_label(cc::E, done);
    asm.label(slow);
    emit_gc_poll(asm, helpers);
    emit_helper_op_nolane(asm, helpers, pc, epi);
    asm.label(done);
}

/// `call jx_bl_lex_read(ctx, site, name, dst, strict, packed_pc)` — the
/// guarded direct native read of a lexical slot.
///
/// Unlike the property lanes this one has no register-side guard: the whole
/// admission lives in the scope chain, which only the heap can answer (see
/// design rule 2). What the emitted code *does* buy is that the guards — the
/// learned scope chain's shapes, the global record's identity, the slot
/// index against the live field count, the binding name, and the TDZ check
/// on the reloaded value — are evaluated per execution inside the native
/// activation, with no interpreter dispatch, no register copy through a
/// handler's synthetic frame, and no string allocation for the name.
///
/// The helper returns `ST_OK` with the value already in `dst`, or whatever
/// status the exact VM operation for this PC returns. A guard miss is
/// therefore never a refusal and never a wrong answer: the VM runs *this*
/// instruction with *this* frame's register state.
fn emit_lex_read(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    entry: usize,
    site: u32,
    name: Reg,
    dst: Reg,
    strict: u32,
    pc: Pc,
    epi: u32,
) {
    let _ = (labels, helpers);
    // SysV: ctx, site, name register, destination, strict flag, packed PC.
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm32(r::RSI, site);
    asm.mov_r_imm32(r::RDX, name);
    asm.mov_r_imm32(r::RCX, dst);
    asm.mov_r_imm32(r::R8, strict);
    asm.mov_r_imm64(r::R9, pack_pc(pc.block, pc.offset));
    asm.call_abs(entry);
    asm.test_rr(r::RAX, r::RAX);
    asm.jcc_label(cc::NE, epi);
}

/// `call jx_bl_alloc(ctx, dst)` — ordinary-object allocation on the shared
/// heap.
///
/// One call instead of a safepoint plus a dispatched operation: the probe
/// folds the budget-gated poll in (allocation is the operation that needs
/// it) and then performs the VM's own `vm_new_object`, so the object's
/// canonical identity, its `Object.prototype` link and its GC treatment are
/// the heap's — the frame's register file is the precise root set, and the
/// new object is a root the moment it lands in `dst`. A decline hands the
/// operation to the shared runtime handler, which reports the VM's own
/// error.
fn emit_alloc(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    pc: Pc,
    epi: u32,
    dst: Reg,
) {
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm32(r::RSI, dst);
    asm.call_abs(helpers.alloc);
    asm.test_rr(r::RAX, r::RAX);
    let done = labels.fresh();
    asm.jcc_label(cc::E, done);
    emit_gc_poll(asm, helpers);
    emit_helper_op_nolane(asm, helpers, pc, epi);
    asm.label(done);
}

/// `call jx_bl_call(ctx, pc)` — call lowering.
fn emit_call(asm: &mut Asm, helpers: &HelperAddrs, pc: Pc, epi: u32) {
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm64(r::RSI, pack_pc(pc.block, pc.offset));
    asm.call_abs(helpers.call);
    asm.test_rr(r::RAX, r::RAX);
    asm.jcc_label(cc::NE, epi);
}

// ---------------------------------------------------------------------------
// Inline numeric fast paths
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Arith {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Clone, Copy)]
enum BitOp {
    And,
    Or,
    Xor,
    Shl,
    Shr,
    UShr,
}

#[derive(Clone, Copy)]
enum Cmp {
    Eq,
    Ne,
    StrictEq,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Store the i64 in `rax` as `Int` when it fits in i32, else as `Float`
/// (the VM's `int_or_float`).
fn emit_store_int_or_float(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    layout: &ValueLayout,
    dst: Reg,
    float_label: u32,
    done: u32,
) {
    emit_release(asm, labels, helpers, layout, dst, Some(r::RAX));
    asm.movsxd_r_r(r::RDX, r::RAX); // sign-extend the low 32 bits
    asm.cmp_rr(r::RAX, r::RDX);
    asm.jcc_label(cc::NE, float_label);
    asm.mov_r_imm64(r::RCX, layout.tag_int);
    asm.store_mem_r(r::R12, tag_off(dst), r::RCX);
    asm.store_mem_r32(r::R12, pay_off(dst), r::RAX); // 32-bit store zeroes the upper half
    asm.jmp_label(done);
    asm.label(float_label);
    emit_release(asm, labels, helpers, layout, dst, Some(r::RAX));
    asm.cvtsi2sd(0, r::RAX);
    asm.movq_r_xmm(r::RAX, 0);
    asm.mov_r_imm64(r::RCX, layout.tag_float);
    asm.store_mem_r(r::R12, tag_off(dst), r::RCX);
    asm.store_mem_r(r::R12, pay_off(dst), r::RAX);
    asm.jmp_label(done);
}

/// Store the f64 bits in `rax` as a `Float`.
fn emit_store_float(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    layout: &ValueLayout,
    dst: Reg,
    done: u32,
) {
    emit_release(asm, labels, helpers, layout, dst, Some(r::RAX));
    asm.mov_r_imm64(r::RCX, layout.tag_float);
    asm.store_mem_r(r::R12, tag_off(dst), r::RCX);
    asm.store_mem_r(r::R12, pay_off(dst), r::RAX);
    asm.jmp_label(done);
}

/// Store `Bool(rax)` (rax must be 0 or 1) into `dst`.
fn emit_store_bool(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    layout: &ValueLayout,
    dst: Reg,
    done: u32,
) {
    emit_release(asm, labels, helpers, layout, dst, Some(r::RAX));
    asm.mov_r_imm64(r::RCX, layout.tag_bool);
    asm.store_mem_r(r::R12, tag_off(dst), r::RCX);
    asm.store_mem_r(r::R12, pay_off(dst), r::RAX);
    asm.jmp_label(done);
}

/// Put the *double* value of one numeric operand into `xmm`, or jump to
/// `slow`.
///
/// Only the three variants that ARE a double are admitted: `Int` (widened
/// exactly — `i32 as f64` is lossless), `Float` and `Number` (their payload
/// word is already the IEEE-754 bit pattern). Every other tag — a string, a
/// boolean, `null`/`undefined`, a Symbol, a BigInt, an object whose
/// `valueOf`/`toString` may run guest code, and the TDZ sentinel — leaves
/// through `slow`, so the shared runtime handler performs the VM's exact
/// operation. That guard is what makes the mixed lane below a re-encoding of
/// `vm::helpers::num_binop`'s `as_f64` arm instead of a guess.
///
/// Clobbers `R10`, `R11` and `xmm`; leaves `RAX`/`RCX`/`RDX` untouched so it
/// can be used while they hold live operands.
fn emit_numeric_operand_f64(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    src: Reg,
    xmm: u8,
    slow: u32,
) {
    let check_float = labels.fresh();
    let check_number = labels.fresh();
    let load_bits = labels.fresh();
    let done = labels.fresh();

    asm.load_r_mem(r::R10, r::R12, tag_off(src));
    asm.mov_r_imm64(r::R11, layout.tag_int);
    asm.cmp_rr(r::R10, r::R11);
    asm.jcc_label(cc::NE, check_float);
    // `Int(i)` → `i as f64`: exact, and sign-extends the stored i32 first.
    asm.movsxd_r_mem32(r::R11, r::R12, pay_off(src));
    asm.cvtsi2sd(xmm, r::R11);
    asm.jmp_label(done);

    asm.label(check_float);
    asm.mov_r_imm64(r::R11, layout.tag_float);
    asm.cmp_rr(r::R10, r::R11);
    asm.jcc_label(cc::E, load_bits);
    asm.label(check_number);
    asm.mov_r_imm64(r::R11, layout.tag_number);
    asm.cmp_rr(r::R10, r::R11);
    asm.jcc_label(cc::NE, slow);
    asm.label(load_bits);
    asm.load_r_mem(r::R11, r::R12, pay_off(src));
    asm.movq_xmm_r(xmm, r::R11);
    asm.label(done);
}

/// Put `ToInt32(operand)` into `gpr` (sign-extended, canonical i32), or jump
/// to `slow`.
///
/// `Int` is its own `ToInt32`. A `Float`/`Number` is admitted only when its
/// truncation is exactly representable in an `i64` — `|n| < 2^63` — and there
/// the answer is the low 32 bits of `n.trunc()`, because truncating a two's
/// complement integer to 32 bits *is* the `mod 2^32` reduction `ToInt32`
/// performs (`runtime::number::to_int32`: `n.trunc().rem_euclid(2^32) as i64
/// as i32`). The `cvttsd2si`/`movsxd` pair below computes exactly that, so
/// the lane covers the whole range, not just `to_int32`'s own `|n| < 2^32`
/// fast arm.
///
/// NaN, ±Infinity and every magnitude at or beyond 2^63 leave through
/// `slow`: there `cvttsd2si` would answer the integer-indefinite value, and
/// the helper applies the general reduction.
///
/// Clobbers `R10`, `R11` and `xmm0`/`xmm1`; leaves `RAX`/`RCX`/`RDX`
/// untouched so a second operand can be converted while the first is live.
fn emit_to_i32_gpr(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    src: Reg,
    gpr: u8,
    slow: u32,
) {
    let check_float = labels.fresh();
    let check_number = labels.fresh();
    let as_double = labels.fresh();
    let done = labels.fresh();

    asm.load_r_mem(r::R10, r::R12, tag_off(src));
    asm.mov_r_imm64(r::R11, layout.tag_int);
    asm.cmp_rr(r::R10, r::R11);
    asm.jcc_label(cc::NE, check_float);
    asm.movsxd_r_mem32(gpr, r::R12, pay_off(src));
    asm.jmp_label(done);

    asm.label(check_float);
    asm.mov_r_imm64(r::R11, layout.tag_float);
    asm.cmp_rr(r::R10, r::R11);
    asm.jcc_label(cc::E, as_double);
    asm.label(check_number);
    asm.mov_r_imm64(r::R11, layout.tag_number);
    asm.cmp_rr(r::R10, r::R11);
    asm.jcc_label(cc::NE, slow);

    asm.label(as_double);
    asm.load_r_mem(r::R11, r::R12, pay_off(src));
    asm.movq_xmm_r(0, r::R11);
    // n >= 2^63 → slow. `ucomisd` is the quiet compare: a NaN operand sets
    // ZF and PF, never #IA, and `jae` would be taken on the unordered flags,
    // so the parity test comes first.
    asm.mov_r_imm64(r::R11, 9223372036854775808.0f64.to_bits());
    asm.movq_xmm_r(1, r::R11);
    asm.ucomisd(0, 1);
    asm.jcc_label(cc::P, slow);
    asm.jcc_label(cc::AE, slow);
    // n < -2^63 → slow (NaN is already gone, so CF here means "below").
    asm.mov_r_imm64(r::R11, (-9223372036854775808.0f64).to_bits());
    asm.movq_xmm_r(1, r::R11);
    asm.ucomisd(0, 1);
    asm.jcc_label(cc::B, slow);
    // In range: `n.trunc() as i64`, then its low 32 bits sign-extended —
    // `(|n| < 2^63` makes both steps exact and total).
    asm.cvttsd2si(gpr, 0);
    asm.movsxd_r_r(gpr, gpr);
    asm.label(done);
}

/// Numeric binary op with the exact `vm::helpers::num_binop` semantics for
/// the Int/Int and Float/Float cases; everything else is a runtime call.
fn emit_arith(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    op: Arith,
    a: Reg,
    b: Reg,
    dst: Reg,
    epi: u32,
) {
    let done = labels.fresh();
    let float_lane = labels.fresh();

    // --- fast path: both operands Int --------------------------------------
    asm.load_r_mem(r::RAX, r::R12, tag_off(a));
    asm.mov_r_imm64(r::RCX, layout.tag_int);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_int_int = labels.fresh();
    asm.jcc_label(cc::NE, not_int_int);
    asm.load_r_mem(r::RAX, r::R12, tag_off(b));
    asm.cmp_rr(r::RAX, r::RCX);
    asm.jcc_label(cc::NE, not_int_int);

    // rax = x (i64), rcx = y (i64)
    asm.movsxd_r_mem32(r::RAX, r::R12, pay_off(a));
    asm.movsxd_r_mem32(r::RCX, r::R12, pay_off(b));

    match op {
        Arith::Add => {
            asm.add_rr(r::RAX, r::RCX);
            emit_store_int_or_float(asm, labels, helpers, layout, dst, float_lane, done);
        }
        Arith::Sub => {
            asm.sub_rr(r::RAX, r::RCX);
            emit_store_int_or_float(asm, labels, helpers, layout, dst, float_lane, done);
        }
        Arith::Mul => {
            // `(x == 0 && y < 0) || (y == 0 && x < 0)` -> Float(-0.0)
            let not_neg_zero = labels.fresh();
            let neg_zero = labels.fresh();
            let do_mul = labels.fresh();
            asm.test_rr(r::RAX, r::RAX);
            asm.jcc_label(cc::NE, not_neg_zero);
            asm.test_rr(r::RCX, r::RCX);
            asm.jcc_label(cc::S, neg_zero); // x == 0 && y < 0 -> -0.0
            asm.label(not_neg_zero);
            asm.test_rr(r::RCX, r::RCX);
            asm.jcc_label(cc::NE, do_mul); // y != 0 -> ordinary product
            asm.test_rr(r::RAX, r::RAX);
            asm.jcc_label(cc::S, neg_zero); // y == 0 && x < 0 -> -0.0
            asm.label(do_mul);
            asm.imul_rr(r::RAX, r::RCX);
            emit_store_int_or_float(asm, labels, helpers, layout, dst, float_lane, done);
            asm.label(neg_zero);
            asm.mov_r_imm64(r::RAX, 0x8000_0000_0000_0000); // -0.0
            emit_store_float(asm, labels, helpers, layout, dst, done);
        }
        Arith::Div => {
            // JS `/` always produces a double (1/2 === 0.5, never 0).
            asm.cvtsi2sd(0, r::RAX);
            asm.cvtsi2sd(1, r::RCX);
            asm.divsd(0, 1);
            asm.movq_r_xmm(r::RAX, 0);
            emit_store_float(asm, labels, helpers, layout, dst, done);
        }
        Arith::Mod => {
            // y == 0 -> NaN; y == -1 -> 0 (idiv would trap); then the
            // `rem == 0 && x < 0` -> -0.0 rule.
            let nan = labels.fresh();
            let mod_done = labels.fresh();
            asm.test_rr(r::RCX, r::RCX);
            asm.jcc_label(cc::E, nan);
            asm.mov_r_r(r::R8, r::RAX); // keep x for the sign test
            asm.mov_r_imm64(r::R9, u64::MAX); // -1
            asm.cmp_rr(r::RCX, r::R9);
            let not_m1 = labels.fresh();
            asm.jcc_label(cc::NE, not_m1);
            // y == -1: the remainder is always 0; the *sign* is x's
            // (`-0.0` iff x < 0).
            asm.test_rr(r::R8, r::R8);
            let x_neg = labels.fresh();
            asm.jcc_label(cc::S, x_neg);
            // x >= 0 -> Int(0). `rax` still holds x here, so it must be
            // zeroed: jumping to `mod_done` with x in `rax` stored x as the
            // remainder (`2147483647 % -1` answered `2147483647` while the VM
            // answers `0`).
            asm.mov_r_imm64(r::RAX, 0);
            asm.jmp_label(mod_done);
            asm.label(x_neg);
            asm.mov_r_imm64(r::RAX, 0x8000_0000_0000_0000); // -0.0
            emit_store_float(asm, labels, helpers, layout, dst, done);
            asm.label(not_m1);
            asm.cqo();
            asm.idiv_r(r::RCX); // rdx = remainder
            asm.mov_r_r(r::RAX, r::RDX);
            asm.test_rr(r::RAX, r::RAX);
            asm.jcc_label(cc::NE, mod_done);
            asm.test_rr(r::R8, r::R8);
            asm.jcc_label(cc::NS, mod_done); // rem == 0 && x >= 0 -> Int(0)
            asm.mov_r_imm64(r::RAX, 0x8000_0000_0000_0000); // -0.0
            emit_store_float(asm, labels, helpers, layout, dst, done);
            asm.label(mod_done);
            emit_store_int_or_float(asm, labels, helpers, layout, dst, float_lane, done);
            asm.label(nan);
            asm.mov_r_imm64(r::RAX, 0x7FF8_0000_0000_0000); // quiet NaN
            emit_store_float(asm, labels, helpers, layout, dst, done);
        }
    }

    // --- fast path: both operands Float ------------------------------------
    // (Float/Float remainder has no SSE instruction, so `%` on two doubles
    // goes to the runtime helper, which applies Rust's f64 `%` exactly as
    // `vm::helpers::num_binop` does.)
    asm.label(not_int_int);
    if !matches!(op, Arith::Mod) {
        asm.load_r_mem(r::RAX, r::R12, tag_off(a));
        asm.mov_r_imm64(r::RCX, layout.tag_float);
        asm.cmp_rr(r::RAX, r::RCX);
        let not_ff = labels.fresh();
        asm.jcc_label(cc::NE, not_ff);
        asm.load_r_mem(r::RAX, r::R12, tag_off(b));
        asm.cmp_rr(r::RAX, r::RCX);
        asm.jcc_label(cc::NE, not_ff);
        asm.load_r_mem(r::RAX, r::R12, pay_off(a));
        asm.movq_xmm_r(0, r::RAX);
        asm.load_r_mem(r::RAX, r::R12, pay_off(b));
        asm.movq_xmm_r(1, r::RAX);
        match op {
            Arith::Add => asm.addsd(0, 1),
            Arith::Sub => asm.subsd(0, 1),
            Arith::Mul => asm.mulsd(0, 1),
            Arith::Div => asm.divsd(0, 1),
            Arith::Mod => unreachable!(),
        }
        asm.movq_r_xmm(r::RAX, 0);
        emit_store_float(asm, labels, helpers, layout, dst, done);

        // --- fast path: mixed numeric (Int with Float/Number, etc.) --------
        //
        // `num_binop`'s non-Int/Int arm is `as_f64(a)? op as_f64(b)?` and
        // answers `Value::Float(r)` — ALWAYS a Float, never `int_or_float`.
        // That is exactly what this lane computes: each operand is converted
        // by [`emit_numeric_operand_f64`], which declines everything that is
        // not already an Int/Float/Number (so `+`'s string-concat and
        // ToPrimitive paths, BigInt, Symbol and object operands can never
        // reach the SSE instruction), then the SSE operation produces the
        // same IEEE-754 double and the tag is the Float tag.
        //
        // Signed zeros need no special case here: `Int` widens to the
        // matching non-negative zero, so `0 + (-0.0)` is `+0.0` and
        // `(-0.0) - 0` is `-0.0`, exactly as the f64 arithmetic the VM
        // performs. `1/0` is `+Infinity` and `0/0` is NaN from `divsd`, the
        // same as Rust's `/`.
        asm.label(not_ff);
        {
            let mixed_slow = labels.fresh();
            emit_numeric_operand_f64(asm, labels, layout, a, 0, mixed_slow);
            emit_numeric_operand_f64(asm, labels, layout, b, 1, mixed_slow);
            match op {
                Arith::Add => asm.addsd(0, 1),
                Arith::Sub => asm.subsd(0, 1),
                Arith::Mul => asm.mulsd(0, 1),
                Arith::Div => asm.divsd(0, 1),
                // No SSE remainder instruction: `%` on doubles stays with
                // the runtime helper (see the note above).
                Arith::Mod => unreachable!(),
            }
            asm.movq_r_xmm(r::RAX, 0);
            emit_store_float(asm, labels, helpers, layout, dst, done);
            asm.label(mixed_slow);
        }
    }

    // --- everything else ---------------------------------------------------
    emit_helper_op(asm, helpers, pc, epi);
    asm.label(done);
}

/// Unary `-` with the exact `vm::helpers::neg` semantics.
fn emit_neg(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    a: Reg,
    dst: Reg,
    epi: u32,
) {
    let done = labels.fresh();
    let float_lane = labels.fresh();

    asm.load_r_mem(r::RAX, r::R12, tag_off(a));
    asm.mov_r_imm64(r::RCX, layout.tag_int);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_int = labels.fresh();
    asm.jcc_label(cc::NE, not_int);
    // Int(0) -> Float(-0.0); Int(i) -> int_or_float(-(i as i64))
    asm.movsxd_r_mem32(r::RAX, r::R12, pay_off(a));
    asm.test_rr(r::RAX, r::RAX);
    let not_zero = labels.fresh();
    asm.jcc_label(cc::NE, not_zero);
    asm.mov_r_imm64(r::RAX, 0x8000_0000_0000_0000); // -0.0
    emit_store_float(asm, labels, helpers, layout, dst, done);
    asm.label(not_zero);
    asm.neg_r(r::RAX);
    emit_store_int_or_float(asm, labels, helpers, layout, dst, float_lane, done);

    asm.label(not_int);
    // Reload the tag: the Int lane above consumed `rax`.
    asm.load_r_mem(r::RAX, r::R12, tag_off(a));
    asm.mov_r_imm64(r::RCX, layout.tag_float);
    asm.cmp_rr(r::RAX, r::RCX);
    let as_double = labels.fresh();
    let not_float = labels.fresh();
    asm.jcc_label(cc::E, as_double);
    // `neg` answers `Value::Float(-f)` for BOTH double carriers, so the
    // `Number` variant takes the same sign-bit flip and the same Float tag.
    asm.mov_r_imm64(r::RCX, layout.tag_number);
    asm.cmp_rr(r::RAX, r::RCX);
    asm.jcc_label(cc::NE, not_float);
    asm.label(as_double);
    asm.load_r_mem(r::RAX, r::R12, pay_off(a));
    // IEEE-754 negation is a SIGN-BIT FLIP, not an integer two's-complement
    // `neg`: the payload is the IEEE-754 bit pattern, and `~x + 1` on those
    // bits corrupts the exponent (e.g. `-0.75` would become `-6.0`) and is
    // not a negation at all. XOR the sign bit, which is exact for every
    // double including the signed zeros (`-(-0.0) → +0.0`, `-(0.0) → -0.0`).
    asm.mov_r_imm64(r::RCX, 0x8000_0000_0000_0000);
    asm.xor_rr(r::RAX, r::RCX);
    emit_store_float(asm, labels, helpers, layout, dst, done);

    asm.label(not_float);
    emit_helper_op(asm, helpers, pc, epi);
    asm.label(done);
}

/// Logical `!`: ToBoolean then negate.
fn emit_not(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    a: Reg,
    dst: Reg,
    epi: u32,
) {
    let done = labels.fresh();
    emit_to_boolean_into(asm, labels, layout, helpers, a);
    // rax is 0/1; flip it.
    asm.mov_r_imm64(r::RCX, 1);
    asm.xor_rr(r::RAX, r::RCX);
    emit_store_bool(asm, labels, helpers, layout, dst, done);
    asm.label(done);
    let _ = (epi, pc);
}

/// `~a` (ToInt32 then complement) for the Int case and for a Float/Number
/// inside `to_int32`'s exact truncation range; everything else is a runtime
/// call.
fn emit_bitnot(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    a: Reg,
    dst: Reg,
    epi: u32,
) {
    let done = labels.fresh();
    let slow = labels.fresh();
    emit_to_i32_gpr(asm, labels, layout, a, r::RAX, slow);
    asm.not_r(r::RAX);
    // `!x` on an i32 always fits in i32, so the result is always an Int.
    emit_release(asm, labels, helpers, layout, dst, Some(r::RAX));
    asm.mov_r_imm64(r::RCX, layout.tag_int);
    asm.store_mem_r(r::R12, tag_off(dst), r::RCX);
    asm.store_mem_r32(r::R12, pay_off(dst), r::RAX);
    asm.jmp_label(done);
    asm.label(slow);
    emit_helper_op(asm, helpers, pc, epi);
    asm.label(done);
}

/// Called only with a live verified frame. No guest code or VM allocation.
/// Match the interpreter's fresh ToPropertyKey state even for an alias.
unsafe extern "C" fn int_key(raw: *mut super::frame::NativeCtx, src: u32, dst: u32) -> i64 {
    let ctx = &mut *raw;
    let Some(Value::Int(i)) = ctx.reg_ref(src) else {
        return 0;
    };
    let key = *i;
    if !ctx.set_reg(dst, Value::Int(key)) {
        return 0;
    }
    let frame = ctx.frame_mut();
    frame.tpk_stage = Some(0);
    frame.tpk_obj = None;
    1
}

/// A hit proves an existing own element. No prototype fact survives a miss.
/// Borrow only within the probe. The caller owns the result before writing dst.
fn own_element(heap: &crate::runtime::value::Heap, obj: &Value, key: &Value) -> Option<Value> {
    use crate::runtime::object::{has_indexed_descriptors, PROXY_INSTANCE};
    use crate::vm::helpers::{heap_get, FLAG_ARRAY};
    let (Value::Object(o), Value::Int(i)) = (obj, key) else {
        return None;
    };
    let index = usize::try_from(*i).ok()?;
    let h = heap_get(heap, *o).ok()?;
    let shape = heap.get_shape(h.shape_id)?;
    if shape.flags & FLAG_ARRAY == 0
        || shape.name != "Array"
        || !shape.field_names.is_empty()
        || h.flags & PROXY_INSTANCE != 0
        || has_indexed_descriptors(h)
        || heap.array_length_override(*o).is_some()
        || heap.array_named(*o).is_some()
        || heap.indexed_accessors(*o).is_some()
    {
        return None;
    }
    let v = h.fields.get(index)?;
    // No buffers, allocation, callback, or hidden receiver on this lane.
    match v {
        Value::Int(_) | Value::Number(_) | Value::Float(_) | Value::Bool(_)
        | Value::Object(_) | Value::Undefined | Value::Null | Value::Symbol(_) => Some(v.clone()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Guarded direct lexical reads
// ---------------------------------------------------------------------------

/// `call jx_bl_lex_read(ctx, site, name, dst, strict, packed_pc)` — the
/// guarded direct native read of a `GetEnvStrict`/`GetEnv` lexical slot.
///
/// Three outcomes, in this order:
///
///  1. **native direct hit** — the site's learned [`LexEntry`] re-proves the
///     live scope chain (per-hop shape identity, the global record's object
///     identity, the slot index against the live field count) and the
///     reloaded value is not the TDZ sentinel. The value lands in `dst` and
///     only the native direct-hit counters move.
///  2. **the VM's own plain-record memo** — a first execution, or a
///     re-learn after a guard miss. The answer is the VM's answer, the
///     entry is (re)learned, and the VM's ordinary lexical counters move.
///  3. **the exact VM operation** for this PC — every guard miss, TDZ
///     included. The VM runs *this* instruction against *this* frame, so a
///     `ReferenceError: Cannot access 'x' before initialization`, a
///     `with`-shadowed read, an eval-injected binding and a missing name
///     all produce byte-for-byte the VM-only outcome, with no replay.
///
/// The safepoint discipline is the frame's: nothing between the field read
/// and `set_reg` allocates or polls (a `Value::String` clone uses the
/// platform allocator this heap's collector does not hook), and the value
/// becomes a precise root the moment it lands in a register, because the
/// register file of a live frame *is* the collector's root census. The
/// entry stores no object reference and no value, so a moving collection
/// cannot stale it.
pub(super) unsafe extern "C" fn jx_bl_lex_read(
    raw: *mut super::frame::NativeCtx,
    site: u32,
    name: u32,
    dst: u32,
    strict: u32,
    pc: u64,
) -> i64 {
    let ctx = &mut *raw;
    bump(&C_HELPER_CALLS);
    match lex_read_inner(ctx, site, name, dst) {
        Some(LexLane::Native) => {
            // The native direct-hit family, kept separate from the VM's own
            // ordinary lexical cache counters so Tier-1's evidence can never
            // contaminate VM statistics.
            if strict != 0 {
                bump(&C_LEX_NATIVE_STRICT);
                // `direct_lexical_counts` means "an emitted read answered,
                // without the generic handler": a guarded direct hit is one,
                // so it is counted there as well as in the native family.
                bump(&C_DIRECT_STRICT);
            } else {
                bump(&C_LEX_NATIVE_ENV);
                bump(&C_DIRECT_ENV);
            }
            bump(&C_LEX_NATIVE_HIT);
            super::frame::ST_OK
        }
        Some(LexLane::Memo) => {
            // The VM's own plain-record memo answered: its counters move,
            // exactly as they do without Tier 1 in the picture.
            bump(&C_LEX_READ);
            bump(&C_LEX_HIT);
            if strict != 0 {
                bump(&C_DIRECT_STRICT);
            } else {
                bump(&C_DIRECT_ENV);
            }
            super::frame::ST_OK
        }
        None => {
            bump(&C_LEX_FALLBACK);
            if strict != 0 {
                bump(&C_LEX_FALLBACK_STRICT);
            }
            bump(&C_DIRECT_MISS);
            super::vm_op_inner(ctx, crate::vm::Pc::from_u64(pc))
        }
    }
}

/// Resolve one lexical read and write it into `dst`.
///
/// `None` means the site is not answerable here and the caller must run the
/// exact VM operation. The register is written only after every borrow of
/// the frame is released, so a destination that aliases the name register
/// cannot invalidate the name mid-walk (and is refused up front anyway).
unsafe fn lex_read_inner(
    ctx: &mut super::frame::NativeCtx,
    site: u32,
    name: u32,
    dst: u32,
) -> Option<LexLane> {
    if name >= ctx.regs_len || dst >= ctx.regs_len || dst == name {
        return None;
    }
    let (lane, value) = {
        // The name, by reference: the read path never allocates one. The
        // resolver takes the context immutably (it reaches the unit through
        // the raw pointer the rest of this file uses), so the borrow of the
        // register does not overlap the register write below.
        let key = ctx.reg_ref(name)?;
        lex_slot(ctx, site, key)?
    };
    if !ctx.set_reg(dst, value) {
        return None;
    }
    Some(lane)
}

/// Which lane answered, plus the value it answered with.
type LexAnswer = (LexLane, crate::runtime::value::Value);

/// The guarded direct read, or the VM's memo that learns it.
///
/// The frame must be the interpreter's top frame (the invariant every
/// Tier-1 helper relies on); the walk then starts exactly where the VM's
/// own lexical read starts, at `env_head`.
unsafe fn lex_slot(
    ctx: &super::frame::NativeCtx,
    site: u32,
    key: &crate::runtime::value::Value,
) -> Option<LexAnswer> {
    // Compiler-private sentinels (`«…»`) are never guest identifiers: the
    // VM resolves them on its own path, before any environment walk.
    if let crate::runtime::value::Value::String(s) = key {
        if s.starts_with('«') {
            return None;
        }
    } else {
        return None;
    }
    let interp = &*ctx.interp;
    // A linked module environment, or a second realm, changes what a name
    // resolves to in ways an immutable shape cannot re-prove.
    if interp.has_linked_module_envs() || interp.realms.len() > 1 {
        return None;
    }
    let frame = interp.frames.last()?;
    if !std::ptr::eq(frame, ctx.frame) {
        return None;
    }
    // The frame's current environment. A frame without one falls back to
    // the realm's global record in the VM; that case is rare enough to hand
    // to the VM operation rather than to duplicate here.
    let crate::runtime::value::Value::Object(head) = frame.env.as_ref()? else {
        return None;
    };
    let head = *head;
    let heap_id = interp.heap.owner_id();
    // --- the learned entry, re-proved against the live chain ----------------
    {
        let unit = &*ctx.unit;
        let fid = (*ctx.frame).func as usize;
        let entry = unit
            .funcs
            .get(fid)
            .and_then(|f| f.as_ref())
            .and_then(|f| f.lex.get(site as usize))
            .filter(|e| e.heap_id == heap_id);
        if let Some(entry) = entry {
            if let Some(owner) = lex_chain_matches(interp, entry, key, head) {
                let Ok(h) = crate::vm::helpers::heap_get(&interp.heap, owner) else {
                    return None;
                };
                // The slot index is re-checked against the LIVE field count,
                // and the TDZ sentinel is a miss (never a value): an
                // uninitialized `let`/`const` must raise the VM's own
                // ReferenceError, which the exact VM operation does.
                let Some(v) = h.fields.get(entry.slot as usize) else {
                    return None;
                };
                if matches!(v, crate::runtime::value::Value::TdzSentinel) {
                    return None;
                }
                return Some((LexLane::Native, crate::vm::ops_objects::clone_value(v)));
            }
        }
    }
    // --- the VM's own plain-record memo, which also (re)learns --------------
    let memo = interp.tier1_plain_env_read(key)?;
    {
        // The unit is reached through its raw pointer, exactly as the
        // property lanes' inline cache does.
        let unit = &mut *(ctx.unit as *mut super::CompiledUnit);
        let fid = (*ctx.frame).func as usize;
        if let Some(entry) = unit
            .funcs
            .get_mut(fid)
            .and_then(|f| f.as_mut())
            .and_then(|f| f.lex.get_mut(site as usize))
        {
            lex_learn(interp, entry, key, head, heap_id);
        }
    }
    Some((LexLane::Memo, memo))
}

/// Does `entry` re-prove the live chain `head` .. owning record? Returns
/// the owning record when it does.
///
/// Every hop must still exist, still be an unflagged ordinary environment
/// record with the *same immutable shape* it was learned against, still
/// carry no buffer or mapped-arguments side table, and — for the global
/// object environment record — still be the live global. The owning hop's
/// field count must still cover the learned slot.
unsafe fn lex_chain_matches(
    interp: &crate::vm::interpreter::Interpreter,
    e: &LexEntry,
    key: &crate::runtime::value::Value,
    head: crate::runtime::value::ObjectRef,
) -> Option<crate::runtime::value::ObjectRef> {
    if e.hops == 0 || e.hops as usize > LEX_MAX_HOPS {
        return None;
    }
    let crate::runtime::value::Value::String(key) = key else {
        return None;
    };
    let kb = key.as_bytes();
    if e.name_len as usize != kb.len() || &e.name[..kb.len()] != kb {
        return None;
    }
    let object = crate::runtime::value::Value::Object;
    let mut o = head;
    for i in 0..e.hops as usize {
        let Ok(h) = crate::vm::helpers::heap_get(&interp.heap, o) else {
            return None;
        };
        if h.flags != 0 || h.shape_id != e.shape_ids[i] {
            return None;
        }
        let Some(shape) = interp.heap.get_shape(h.shape_id) else {
            return None;
        };
        if shape.flags != 0 {
            return None;
        }
        // The two per-object side tables the VM's own admission refuses: a
        // shape id says nothing about them, an object index does.
        if interp.buffers.get(o.0).is_some() || interp.heap.arguments_map(o).is_some() {
            return None;
        }
        if i as u32 == e.global_hop && interp.global_env.as_ref() != Some(&object(o)) {
            return None;
        }
        if i as u32 + 1 == e.hops {
            // The owning record: the slot must still be inside its field
            // list (the caller checks TDZ on the value).
            if e.slot as usize >= h.fields.len() {
                return None;
            }
            return Some(o);
        }
        // Walk `«outer»`, exactly as the VM does: field zero for a lexical
        // record, the guarded full-key search for anything unusual.
        let slot = if shape.field_names.first().is_some_and(|f| f == "«outer»") {
            Some(0)
        } else {
            crate::vm::ops_objects::cached_own_field_slot(&interp.heap, shape, "«outer»")
        };
        match h.fields.get(slot?).map(crate::vm::ops_objects::clone_value) {
            Some(crate::runtime::value::Value::Object(next)) => o = next,
            _ => return None,
        }
    }
    None
}

/// Record the live chain that resolves `key`, so a later read can re-prove
/// it. Returns without writing anything the VM would not itself answer:
/// the same admission the memo applies (a plain declarative or global
/// record chain, no `with`, no proxy, no exotic record) plus the caches'
/// own bounds.
unsafe fn lex_learn(
    interp: &crate::vm::interpreter::Interpreter,
    e: &mut LexEntry,
    key: &crate::runtime::value::Value,
    head: crate::runtime::value::ObjectRef,
    heap_id: u64,
) {
    *e = LexEntry::default();
    let crate::runtime::value::Value::String(name) = key else {
        return;
    };
    let nb = name.as_bytes();
    if nb.len() > LEX_NAME_MAX {
        return;
    }
    let object = crate::runtime::value::Value::Object;
    let mut o = head;
    let mut hops = 0usize;
    let mut own_hop = u32::MAX;
    let mut slot = 0u32;
    let mut global_hop = u32::MAX;
    let mut shape_ids = [0u32; LEX_MAX_HOPS];
    // Same bound as the VM's own memo walk.
    for _ in 0..16 {
        if hops >= LEX_MAX_HOPS {
            return;
        }
        let Ok(h) = crate::vm::helpers::heap_get(&interp.heap, o) else {
            return;
        };
        let Some(shape) = interp.heap.get_shape(h.shape_id) else {
            return;
        };
        // A with-environment, a proxy, an exotic record or a non-ordinary
        // shape: the VM answers it on its own path.
        if h.flags != 0
            || shape.flags != 0
            || interp.buffers.get(o.0).is_some()
            || interp.heap.arguments_map(o).is_some()
            || crate::vm::ops_objects::cached_own_field_slot(&interp.heap, shape, "«with»").is_some()
            || !(shape.name == "Object" || shape.name.starts_with("shape+"))
        {
            return;
        }
        let is_global = interp.global_env.as_ref() == Some(&object(o));
        if !interp.env_is_record(o, shape) && !is_global {
            return;
        }
        // An own accessor pair (`«get»x`/`«set»x`) is a binding the VM runs
        // guest code for; a plain own data slot is not. The memo refuses the
        // accessor case on every hop, so the learned entry must too.
        if crate::vm::ops_objects::shape_has_accessor_marker(&interp.heap, shape, name) {
            return;
        }
        if is_global {
            global_hop = hops as u32;
        }
        shape_ids[hops] = h.shape_id;
        // Does THIS record own the binding?
        if let Some(s) = crate::vm::ops_objects::cached_own_field_slot(&interp.heap, shape, name) {
            // A global record's own accessor pair is a binding the VM runs
            // guest code for; a plain own data slot is not.
            if is_global
                && crate::vm::ops_objects::shape_has_accessor_marker(&interp.heap, shape, name)
            {
                return;
            }
            own_hop = hops as u32;
            slot = s as u32;
            hops += 1;
            break;
        }
        // Not here: continue outward through `«outer»`, exactly as the VM
        // does, and stop at the end of the chain (a name no record owns is
        // a builtin-global or a ReferenceError, both of which the VM
        // operation answers exactly).
        let outer = if shape.field_names.first().is_some_and(|f| f == "«outer»") {
            Some(0)
        } else {
            crate::vm::ops_objects::cached_own_field_slot(&interp.heap, shape, "«outer»")
        };
        let Some(outer) = outer else {
            return;
        };
        match h.fields.get(outer).map(crate::vm::ops_objects::clone_value) {
            Some(crate::runtime::value::Value::Object(next)) => o = next,
            _ => return,
        }
        hops += 1;
    }
    if own_hop == u32::MAX {
        return;
    }
    e.heap_id = heap_id;
    e.hops = hops as u32;
    e.own_hop = own_hop;
    e.slot = slot;
    e.global_hop = global_hop;
    e.shape_ids = shape_ids;
    e.name[..nb.len()].copy_from_slice(nb);
    e.name_len = nb.len() as u32;
}

/// Zero means a side-effect-free miss. Never retain references across set_reg.
///
/// Two lanes, in this order:
///
///  1. **plain dense `Array`** — [`own_element`], unchanged: an own element
///     that is not a hole reads as its stored value and never consults the
///     prototype chain.
///  2. **typed-array view** — `ta[i]` on a canonical `%TypedArray%` view is
///     answered by the VM's own Tier-0 element reader
///     (`Interpreter::ta_fast_get`), i.e. the *same* body the JX-VM's element
///     dispatch runs, so the answer is the VM's answer by construction: the
///     element for a valid integer index, and `undefined` for an out-of-range
///     index, a detached buffer, a missing backing store or an invalid index.
///     Before this lane existed the operation parked the whole frame on the
///     JX-VM once per element (~9–19 µs), which made an in-function
///     typed-array loop 14–24× slower than the same loop in the VM.
///
/// The typed lane is entered **only after** `own_element` missed, so the
/// dense-array read path is untouched. Its admission is exactly the VM's
/// own (`vm_get_elem`'s `(Value::Object(_), Value::Int(_))` arm): an object
/// receiver and an integer key. The receiver guard (`ta_fast_elem_eligible`:
/// a `%TypedArray%` shape name plus the canonical «buffer»/«off»/«len»
/// triple) is the same one the VM applies before routing here, and the body
/// re-proves it per access, so a receiver the VM would have handled
/// differently can never be answered by this lane. Any miss — a non-view
/// receiver, a non-integer key, a key that is not a canonical numeric index,
/// or an undecodable backing — returns 0 with nothing observed, and the
/// unchanged property lane (and its park) owns the answer.
unsafe extern "C" fn load_element(
    raw: *mut super::frame::NativeCtx,
    key: u32,
    dst: u32,
    obj: u32,
) -> i64 {
    let ctx = &mut *raw;
    let (Some(base), Some(k)) = (ctx.reg_ref(obj), ctx.reg_ref(key)) else {
        return 0;
    };
    // Copied out of `ctx` so the interpreter borrow below is independent of
    // the register borrows (a raw pointer field: the deref is unbounded).
    let interp = ctx.interp;
    if let Some(v) = own_element(&(*interp).heap, base, k) {
        return ctx.set_reg(dst, v) as i64;
    }
    // ---- typed-array element lane --------------------------------------
    let Value::Object(oref) = base else {
        return 0;
    };
    let oref = *oref;
    // The VM's own typed-array admission is a non-negative integer key
    // (`vm_get_elem`'s typed route requires `i >= 0`); a negative, `Float` or
    // `String` key is `vm_get_prop`'s route and stays a park (fail-closed,
    // exact).
    let Value::Int(i) = k else {
        return 0;
    };
    if *i < 0 {
        return 0;
    }
    // `Ok(None)` = not a canonical typed-array view (nothing observed): the
    // unchanged property lane, and its park, own the answer.
    match (*interp).ta_fast_get_index(oref, k) {
        // Total for an eligible receiver: `undefined` for an out-of-range
        // index or a detached/missing backing.
        Ok(Some(v)) => {
            bump(&C_TA_ELEM_HITS);
            ctx.set_reg(dst, v) as i64
        }
        // An undecodable backing is the VM's own `TypeError`, which the park
        // raises verbatim; nothing has been observed here.
        _ => 0,
    }
}

/// Dispatch integer keys only. Preserve the existing string IC and the
/// original bytecode PC for every miss. Both leaf calls use the SysV ABI.
fn emit_index_probe(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    key: Reg,
    dst: Reg,
    obj: Option<Reg>,
) -> u32 {
    let miss = labels.fresh();
    let done = labels.fresh();
    asm.load_r_mem(r::RAX, r::R12, tag_off(key));
    asm.mov_r_imm64(r::RCX, layout.tag_int);
    asm.cmp_rr(r::RAX, r::RCX);
    asm.jcc_label(cc::NE, miss);
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm32(r::RSI, key);
    asm.mov_r_imm32(r::RDX, dst);
    if let Some(base) = obj {
        asm.mov_r_imm32(r::RCX, base);
        asm.call_abs(load_element as *const () as usize);
    } else {
        asm.call_abs(int_key as *const () as usize);
    }
    asm.test_rr(r::RAX, r::RAX);
    asm.jcc_label(cc::NE, done);
    asm.label(miss);
    done
}

/// Unary plus (ToNumber). Never release dst before the last input read:
/// src may alias dst, and the original frame must survive a coercion miss.
/// The VM keeps Int and returns Float for every other admitted value.
fn emit_to_number(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    src: Reg,
    dst: Reg,
) {
    let integer = labels.fresh();
    let double = labels.fresh();
    let boolean = labels.fresh();
    let null = labels.fresh();
    let undefined = labels.fresh();
    let store_float = labels.fresh();
    let done = labels.fresh();
    asm.load_r_mem(r::RAX, r::R12, tag_off(src));
    for (tag, target) in [
        (layout.tag_int, integer),
        (layout.tag_float, double),
        (layout.tag_number, double),
        (layout.tag_bool, boolean),
        (layout.tag_null, null),
        (layout.tag_undefined, undefined),
    ] {
        asm.mov_r_imm64(r::RCX, tag);
        asm.cmp_rr(r::RAX, r::RCX);
        asm.jcc_label(cc::E, target);
    }
    // Preserve the existing handler, PC, exception and continuation path.
    emit_helper_op(asm, helpers, pc, labels.epi);
    asm.jmp_label(done);

    asm.label(integer);
    if src != dst {
        emit_release(asm, labels, helpers, layout, dst, None);
        asm.load_r_mem(r::RAX, r::R12, pay_off(src));
        asm.mov_r_imm64(r::RCX, layout.tag_int);
        asm.store_mem_r(r::R12, tag_off(dst), r::RCX);
        asm.store_mem_r(r::R12, pay_off(dst), r::RAX);
    }
    asm.jmp_label(done);

    asm.label(boolean);
    asm.load_bool(r::RAX, src);
    asm.cvtsi2sd(0, r::RAX);
    asm.movq_r_xmm(r::RAX, 0);
    asm.jmp_label(store_float);
    asm.label(null);
    asm.mov_r_imm64(r::RAX, 0);
    asm.jmp_label(store_float);
    asm.label(undefined);
    asm.mov_r_imm64(r::RAX, f64::NAN.to_bits());
    asm.jmp_label(store_float);
    asm.label(double);
    // Preserve both zero signs and all NaN payload bits.
    asm.load_r_mem(r::RAX, r::R12, pay_off(src));
    asm.label(store_float);
    emit_store_float(asm, labels, helpers, layout, dst, done);
    asm.label(done);
}

/// `ToNumeric` — the VM's scalar arm, inlined.
///
/// `ToNumeric` keeps a BigInt as-is and numbers everything else
/// (`vm::coerce::CoerceKind::ToNumeric`). For an `Int`, `Float` or `Number`
/// operand the answer *is* the operand, so the inline lane is a register
/// copy behind a tag guard. Every other value — a string, a boolean,
/// `undefined`/`null`, a BigInt, or an object whose `valueOf`/`toString`
/// may run guest code — takes the shared runtime handler, which performs
/// the VM's exact coercion (including the reentrant ToPrimitive
/// continuation for objects). The guard can therefore never admit a case
/// the VM would answer differently.
fn emit_to_numeric(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    src: Reg,
    dst: Reg,
    epi: u32,
) {
    let done = labels.fresh();
    asm.load_r_mem(r::RAX, r::R12, tag_off(src));
    asm.mov_r_imm64(r::RCX, layout.tag_int);
    asm.cmp_rr(r::RAX, r::RCX);
    let numeric = labels.fresh();
    asm.jcc_label(cc::E, numeric);
    asm.mov_r_imm64(r::RCX, layout.tag_float);
    asm.cmp_rr(r::RAX, r::RCX);
    asm.jcc_label(cc::E, numeric);
    asm.mov_r_imm64(r::RCX, layout.tag_number);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_numeric = labels.fresh();
    asm.jcc_label(cc::NE, not_numeric);
    // Int / Float / Number: `dst = src`. Both slots are scalars here, so the
    // release guard is a no-op and the copy is the tag plus the payload word
    // (the upper half of a scalar slot is never read).
    asm.label(numeric);
    emit_release(asm, labels, helpers, layout, dst, None);
    asm.load_r_mem(r::RAX, r::R12, tag_off(src));
    asm.store_mem_r(r::R12, tag_off(dst), r::RAX);
    asm.load_r_mem(r::RAX, r::R12, pay_off(src));
    asm.store_mem_r(r::R12, pay_off(dst), r::RAX);
    asm.jmp_label(done);
    asm.label(not_numeric);
    emit_vm_op(asm, helpers, pc, epi);
    asm.label(done);
}

/// `NumericStep` — the VM's scalar arms, inlined.
///
/// `Int(n) -> int_or_float(n ± 1)` and `Float(n)/Number(n) -> Float(n ±
/// 1.0)`, exactly the VM's own `NumericStep` match arms. A BigInt operand —
/// or anything else — takes the shared runtime handler, which performs the
/// VM's exact step (BigInt arithmetic, or the TypeError for a non-numeric
/// value).
fn emit_numeric_step(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    src: Reg,
    dst: Reg,
    inc: bool,
    epi: u32,
) {
    let done = labels.fresh();
    let float_lane = labels.fresh();

    // --- Int(n) -> int_or_float(n ± 1) --------------------------------------
    asm.load_r_mem(r::RAX, r::R12, tag_off(src));
    asm.mov_r_imm64(r::RCX, layout.tag_int);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_int = labels.fresh();
    asm.jcc_label(cc::NE, not_int);
    asm.movsxd_r_mem32(r::RAX, r::R12, pay_off(src));
    asm.mov_r_imm64(r::RCX, 1);
    if inc {
        asm.add_rr(r::RAX, r::RCX);
    } else {
        asm.sub_rr(r::RAX, r::RCX);
    }
    emit_store_int_or_float(asm, labels, helpers, layout, dst, float_lane, done);
    asm.label(not_int);

    // --- Float(n) / Number(n) -> Float(n ± 1.0) -----------------------------
    // The VM widens a Number operand to Float on the step, which is what the
    // shared lane below stores (`tag_float`).
    asm.load_r_mem(r::RAX, r::R12, tag_off(src));
    asm.mov_r_imm64(r::RCX, layout.tag_float);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_float = labels.fresh();
    asm.jcc_label(cc::NE, not_float);
    emit_numeric_step_float(asm, labels, layout, helpers, src, dst, done, inc);
    asm.label(not_float);
    asm.load_r_mem(r::RAX, r::R12, tag_off(src));
    asm.mov_r_imm64(r::RCX, layout.tag_number);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_number = labels.fresh();
    asm.jcc_label(cc::NE, not_number);
    emit_numeric_step_float(asm, labels, layout, helpers, src, dst, done, inc);
    asm.label(not_number);

    // --- BigInt / everything else: the VM's own step -------------------------
    emit_vm_op(asm, helpers, pc, epi);
    asm.label(done);
}

/// `dst = Float(src ± 1.0)` — the shared Float/Number lane of
/// [`emit_numeric_step`]. The addition is the same `addsd`/`subsd` the
/// arithmetic lowering uses, so the result is bit-identical to the VM's
/// Rust `n ± 1.0` (NaN payloads and signed zeros included).
fn emit_numeric_step_float(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    src: Reg,
    dst: Reg,
    done: u32,
    inc: bool,
) {
    asm.load_r_mem(r::RAX, r::R12, pay_off(src));
    asm.movq_xmm_r(0, r::RAX);
    asm.mov_r_imm64(r::RAX, 1.0f64.to_bits());
    asm.movq_xmm_r(1, r::RAX);
    if inc {
        asm.addsd(0, 1);
    } else {
        asm.subsd(0, 1);
    }
    asm.movq_r_xmm(r::RAX, 0);
    emit_store_float(asm, labels, helpers, layout, dst, done);
}

/// Bitwise/shift binary op with the exact `vm::helpers::bit_binop` semantics
/// for the Int/Int case.
fn emit_bitop(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    op: BitOp,
    a: Reg,
    b: Reg,
    dst: Reg,
    epi: u32,
) {
    let done = labels.fresh();
    let float_lane = labels.fresh();

    let slow = labels.fresh();
    // `ToInt32` of both operands, in place: `Int` is its own, a Float/Number
    // inside `to_int32`'s exact truncation range is converted by
    // [`emit_to_i32_gpr`], and every other value (NaN, ±Infinity, a
    // magnitude at or beyond 2^32, or any non-number) takes the shared
    // handler, which applies the modular reduction the fast path cannot.
    emit_to_i32_gpr(asm, labels, layout, a, r::RAX, slow);
    emit_to_i32_gpr(asm, labels, layout, b, r::RCX, slow);
    if matches!(op, BitOp::UShr) {
        // `(x as u32).wrapping_shr(y as u32)`: above i32::MAX the VM stores
        // a Float, never a wrapped Int.
        asm.mov_r_r(r::RDX, r::RCX);
        asm.mov_r_imm64(r::RCX, 31);
        asm.and_rr(r::RDX, r::RCX);
        asm.mov_r_r(r::RCX, r::RDX);
        // `x as u32`, zero-extended: `x` is the ToInt32 result the lane
        // above produced (which may have come from a double operand), so it
        // must be read from RAX — not re-loaded from the slot, whose payload
        // is only an integer when the operand's tag is Int.
        asm.mov32_r_r(r::RDX, r::RAX);
        asm.shift_r_cl(5, r::RDX); // /5 shr (logical)
        asm.mov_r_imm64(r::RCX, i32::MAX as u64);
        asm.cmp_rr(r::RDX, r::RCX);
        asm.jcc_label(cc::A, float_lane);
        emit_release(asm, labels, helpers, layout, dst, Some(r::RDX));
        asm.mov_r_imm64(r::RCX, layout.tag_int);
        asm.store_mem_r(r::R12, tag_off(dst), r::RCX);
        asm.store_mem_r32(r::R12, pay_off(dst), r::RDX);
        asm.jmp_label(done);
        asm.label(float_lane);
        asm.cvtsi2sd(0, r::RDX);
        asm.movq_r_xmm(r::RAX, 0);
        emit_store_float(asm, labels, helpers, layout, dst, done);
    } else {
        match op {
            BitOp::And => asm.and_rr(r::RAX, r::RCX),
            BitOp::Or => asm.or_rr(r::RAX, r::RCX),
            BitOp::Xor => asm.xor_rr(r::RAX, r::RCX),
            BitOp::Shl | BitOp::Shr => {
                // Rust's `wrapping_shl(y as u32)` masks an i32 shift count
                // to 5 bits; x86 masks a 64-bit count to 6, so mask here.
                asm.mov_r_r(r::RDX, r::RCX);
                asm.mov_r_imm64(r::RCX, 31);
                asm.and_rr(r::RDX, r::RCX);
                asm.mov_r_r(r::RCX, r::RDX); // count in cl
                match op {
                    BitOp::Shl => asm.shift_r_cl(4, r::RAX), // /4 shl
                    _ => asm.shift_r_cl(7, r::RAX),          // /7 sar (arithmetic)
                }
            }
            BitOp::UShr => unreachable!(),
        }
        // Every JS bitwise result is an i32 (`ToInt32` on both operands),
        // so the shifted 64-bit value must be TRUNCATED to its low 32 bits
        // and sign-extended back: `65535 << 16` is -65536, not 4294901760.
        // A widened (or Float) answer would be a wrong value, not a decline.
        asm.movsxd_r_r(r::RAX, r::RAX);
        emit_release(asm, labels, helpers, layout, dst, Some(r::RAX));
        asm.mov_r_imm64(r::RCX, layout.tag_int);
        asm.store_mem_r(r::R12, tag_off(dst), r::RCX);
        asm.store_mem_r32(r::R12, pay_off(dst), r::RAX);
        asm.jmp_label(done);
    }

    asm.label(slow);
    emit_helper_op(asm, helpers, pc, epi);
    asm.label(done);
}

/// Test an already-loaded tag without consuming either operand. Clobbers RCX.
fn jump_if_nullish(asm: &mut Asm, layout: &ValueLayout, tag: u8, target: u32) {
    for sentinel in [layout.tag_null, layout.tag_undefined] {
        asm.mov_r_imm64(r::RCX, sentinel);
        asm.cmp_rr(tag, r::RCX);
        asm.jcc_label(cc::E, target);
    }
}

/// Comparison / equality with the exact `vm::helpers::compare` semantics for
/// the same-tag Int/Float/Bool cases; everything else is a runtime call.
fn emit_cmp(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    op: Cmp,
    a: Reg,
    b: Reg,
    dst: Reg,
    epi: u32,
) {
    let done = labels.fresh();
    let slow = labels.fresh();
    // Where a pair whose two tags differ goes: the mixed-numeric lane below
    // (a pair of *different* tags can still be two numbers — that is exactly
    // the Int-vs-Float case this lane exists for). Every pair the lane
    // refuses falls through to `slow`.
    let tags_differ = labels.fresh();

    // --- Int / Int ---------------------------------------------------------
    asm.load_r_mem(r::RAX, r::R12, tag_off(a));
    asm.load_r_mem(r::RDX, r::R12, tag_off(b));
    asm.cmp_rr(r::RAX, r::RDX);
    asm.jcc_label(cc::NE, tags_differ);
    asm.mov_r_imm64(r::RCX, layout.tag_int);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_ii = labels.fresh();
    asm.jcc_label(cc::NE, not_ii);
    asm.movsxd_r_mem32(r::RAX, r::R12, pay_off(a));
    asm.movsxd_r_mem32(r::RDX, r::R12, pay_off(b));
    asm.cmp_rr(r::RAX, r::RDX);
    emit_cmp_result(asm, labels, helpers, layout, op, dst, done, false);

    // --- Float / Float -----------------------------------------------------
    // Reload both tags: the Int lane above consumed `rax`/`rdx`.
    asm.label(not_ii);
    asm.load_r_mem(r::RAX, r::R12, tag_off(a));
    asm.load_r_mem(r::RDX, r::R12, tag_off(b));
    asm.mov_r_imm64(r::RCX, layout.tag_float);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_ff = labels.fresh();
    asm.jcc_label(cc::NE, not_ff);
    asm.load_r_mem(r::RAX, r::R12, pay_off(a));
    asm.movq_xmm_r(0, r::RAX);
    asm.load_r_mem(r::RAX, r::R12, pay_off(b));
    asm.movq_xmm_r(1, r::RAX);
    // `ucomisd`, not `comisd`: a JS NaN is an ordinary operand, and only the
    // quiet form leaves `#IA` for the signalling NaNs.
    asm.ucomisd(0, 1);
    emit_cmp_result(asm, labels, helpers, layout, op, dst, done, true);

    // --- Bool / Bool -------------------------------------------------------
    asm.label(not_ff);
    asm.mov_r_imm64(r::RCX, layout.tag_bool);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_bb = labels.fresh();
    asm.jcc_label(cc::NE, not_bb);
    asm.load_bool(r::RAX, a);
    asm.load_bool(r::RDX, b);
    asm.cmp_rr(r::RAX, r::RDX);
    emit_cmp_result(asm, labels, helpers, layout, op, dst, done, false);

    asm.label(not_bb);
    // A pair whose tags differ arrives here directly (see `tags_differ`): two
    // numbers with different representations are the case the lane below is
    // for.
    asm.label(tags_differ);
    // --- fast path: mixed numeric (one Int, the other Float/Number) --------
    //
    // Between two Numbers every relational operator and every equality is a
    // numeric comparison, and widening the `Int` operand is exact (`i32 as
    // f64` is lossless), so the `ucomisd` below is the comparison the VM
    // performs. Both operands must carry a numeric tag to reach it: a string
    // (relational uses code-unit order), an object (ToPrimitive may run guest
    // code), a BigInt, or a nullish operand all leave through the slow path.
    {
        let mixed_slow = labels.fresh();
        emit_numeric_operand_f64(asm, labels, layout, a, 0, mixed_slow);
        emit_numeric_operand_f64(asm, labels, layout, b, 1, mixed_slow);
        // Quiet compare: a NaN operand yields false for every ordering and
        // for `==`, and true for `!=` — the `emit_cmp_result` float case.
        asm.ucomisd(0, 1);
        emit_cmp_result(asm, labels, helpers, layout, op, dst, done, true);
        asm.label(mixed_slow);
        // The strict-equality shortcut at `slow` reads the two live tags out
        // of RAX/RDX; the lane above clobbered them, so restore both.
        asm.load_r_mem(r::RAX, r::R12, tag_off(a));
        asm.load_r_mem(r::RDX, r::R12, tag_off(b));
    }
    asm.label(slow);
    if matches!(op, Cmp::StrictEq | Cmp::StrictNe) {
        // Both incoming branches still have the original tags in RAX/RDX.
        // If either is nullish, strict equality is exactly tag equality.
        // Other pairs may need numeric, string or BigInt value comparison.
        let compare_tags = labels.fresh();
        let generic = labels.fresh();
        jump_if_nullish(asm, layout, r::RAX, compare_tags);
        jump_if_nullish(asm, layout, r::RDX, compare_tags);
        asm.jmp_label(generic);
        asm.label(compare_tags);
        asm.cmp_rr(r::RAX, r::RDX);
        emit_cmp_result(asm, labels, helpers, layout, op, dst, done, false);
        asm.label(generic);
    }
    emit_helper_op(asm, helpers, pc, epi);
    asm.label(done);
}

/// Emit the `setcc` sequence for a comparison whose flags are already set,
/// storing `Bool` into `dst`. `float_case` selects the NaN-aware variant:
/// `ucomisd` sets PF on an unordered operand and every JS ordering is false
/// for NaN (and `NaN !== NaN`).
fn emit_cmp_result(
    asm: &mut Asm,
    labels: &mut Labels,
    helpers: &HelperAddrs,
    layout: &ValueLayout,
    op: Cmp,
    dst: Reg,
    done: u32,
    float_case: bool,
) {
    // The condition that yields `true`, and the fallback value when the
    // operand pair is unordered (floats only).
    let (true_cc, unordered_result) = match op {
        Cmp::Eq | Cmp::StrictEq => (cc::E, 0u64),
        Cmp::Ne | Cmp::StrictNe => (cc::NE, 1),
        // CMP sees sign-extended i32 or zero-extended bool. UCOMISD
        // encodes ordered relations with carry/zero instead.
        Cmp::Lt if !float_case => (cc::L, 0),
        Cmp::Le if !float_case => (cc::LE, 0),
        Cmp::Gt if !float_case => (cc::G, 0),
        Cmp::Ge if !float_case => (cc::GE, 0),
        Cmp::Lt => (cc::B, 0),
        Cmp::Le => (cc::BE, 0),
        Cmp::Gt => (cc::A, 0),
        Cmp::Ge => (cc::AE, 0),
    };
    if float_case {
        let unordered = labels.fresh();
        asm.jcc_label(cc::P, unordered);
        asm.setcc(true_cc, r::R10);
        asm.movzx_r32_r8(r::R10, r::R10);
        let store = labels.fresh();
        asm.jmp_label(store);
        asm.label(unordered);
        asm.mov_r_imm64(r::R10, unordered_result);
        asm.label(store);
    } else {
        asm.setcc(true_cc, r::R10);
        asm.movzx_r32_r8(r::R10, r::R10);
    }
    asm.mov_r_r(r::RAX, r::R10);
    emit_release(asm, labels, helpers, layout, dst, Some(r::RAX));
    asm.mov_r_imm64(r::RCX, layout.tag_bool);
    asm.store_mem_r(r::R12, tag_off(dst), r::RCX);
    asm.store_mem_r(r::R12, pay_off(dst), r::RAX);
    asm.jmp_label(done);
}

/// ToBoolean, leaving 0/1 in `rax`.
///
/// The tag tests cover every variant whose truthiness needs no allocation:
/// undefined/null are false, a Bool is its payload, an Int is non-zero, a
/// Float/Number is a number that is neither zero nor `NaN` (see
/// [`emit_float_truthiness`]: `-0` is falsy, so this can never be a test of the
/// payload's bit pattern), and every reference type is true.
/// A string's length lives behind a Rust `String`, so that case (and the
/// TDZ sentinel) goes through the runtime helper.
fn emit_to_boolean_into(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    src: Reg,
) {
    let done = labels.fresh();
    let is_true = labels.fresh();
    let is_false = labels.fresh();

    // `rax` holds the variant tag for the whole dispatch below; every
    // payload is read into `rdx` so the tag is never clobbered.
    asm.load_r_mem(r::RAX, r::R12, tag_off(src));
    // undefined / null -> false
    asm.mov_r_imm64(r::RCX, layout.tag_undefined);
    asm.cmp_rr(r::RAX, r::RCX);
    asm.jcc_label(cc::E, is_false);
    asm.mov_r_imm64(r::RCX, layout.tag_null);
    asm.cmp_rr(r::RAX, r::RCX);
    asm.jcc_label(cc::E, is_false);
    // bool -> payload
    asm.mov_r_imm64(r::RCX, layout.tag_bool);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_bool = labels.fresh();
    asm.jcc_label(cc::NE, not_bool);
    asm.load_bool(r::RDX, src);
    asm.test_rr(r::RDX, r::RDX);
    asm.jcc_label(cc::NE, is_true);
    asm.jmp_label(is_false);
    asm.label(not_bool);
    // int -> != 0
    asm.mov_r_imm64(r::RCX, layout.tag_int);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_int = labels.fresh();
    asm.jcc_label(cc::NE, not_int);
    asm.movsxd_r_mem32(r::RDX, r::R12, pay_off(src));
    asm.test_rr(r::RDX, r::RDX);
    asm.jcc_label(cc::NE, is_true);
    asm.jmp_label(is_false);
    asm.label(not_int);
    // float / number -> != 0 and not NaN
    asm.mov_r_imm64(r::RCX, layout.tag_float);
    asm.cmp_rr(r::RAX, r::RCX);
    let not_float = labels.fresh();
    asm.jcc_label(cc::NE, not_float);
    emit_float_truthiness(asm, labels, src, is_true, is_false, done);
    asm.mov_r_imm64(r::RCX, layout.tag_number);
    asm.cmp_rr(r::RAX, r::RCX);
    asm.jcc_label(cc::NE, not_float);
    emit_float_truthiness(asm, labels, src, is_true, is_false, done);
    asm.label(not_float);
    // reference types -> true
    for tag in [
        layout.tag_object,
        layout.tag_symbol,
        layout.tag_closure,
        layout.tag_builtin,
    ] {
        asm.mov_r_imm64(r::RCX, tag);
        asm.cmp_rr(r::RAX, r::RCX);
        asm.jcc_label(cc::E, is_true);
    }
    // string / utf16 / tdz -> runtime helper
    asm.mov_r_r(r::RDI, r::RBX);
    asm.mov_r_imm64(r::RSI, src as u64);
    asm.call_abs(helpers.to_bool);
    asm.jmp_label(done);

    asm.label(is_true);
    asm.mov_r_imm64(r::RAX, 1);
    asm.jmp_label(done);
    asm.label(is_false);
    asm.mov_r_imm64(r::RAX, 0);
    asm.label(done);
}

/// Float truthiness: false for NaN and for both zeros; true otherwise.
///
/// `ToBoolean(number)` (ES 7.1.2) is false exactly for `+0`, `-0` and `NaN`.
/// The test is a *float* comparison against `+0.0`, never a test of the
/// payload's **bit pattern**: `-0.0` is `0x8000_0000_0000_0000` as a pattern —
/// non-zero — so a `test rdx, rdx` on the payload answered *true* for `-0`
/// where node, the JX-VM and the compiled (Metal/MSSA, `fcmp one`) arm all
/// answer false. Every branch form reads its answer off this one helper
/// (`Instr::Jcc`, `Instr::Not`, `Instr::ToBoolean`), so one wrong test put
/// `if (v)`, `v ? a : b`, `while (v)`, `v && x`, `v || x`, `!v` and `!!v` on
/// the wrong arm whenever the condition was a float carrying `-0`.
///
/// `ucomisd` against a zeroed register answers with `ZF` for "equal" — which
/// covers `+0` **and** `-0`, because `-0.0 == 0.0` — and with `PF` for
/// "unordered", i.e. `NaN`. `PF` is tested first on purpose: an unordered
/// compare also sets `ZF`, so an `je` alone would not separate `NaN` from `0`.
/// This is the exact predicate the two MSSA backends lower for an `f64`
/// condition (`backend/llvm/builder.rs`, `backend/cranelift/builder.rs`:
/// `fcmp one <v>, 0.0`), so all three tiers agree by construction.
fn emit_float_truthiness(
    asm: &mut Asm,
    labels: &mut Labels,
    src: Reg,
    is_true: u32,
    is_false: u32,
    done: u32,
) {
    asm.load_r_mem(r::RDX, r::R12, pay_off(src));
    asm.movq_xmm_r(0, r::RDX);
    asm.pxor(1, 1); // xmm1 = +0.0
    asm.ucomisd(0, 1); // xmm0 ? +0.0
    asm.jcc_label(cc::P, is_false); // unordered: NaN is falsy
    asm.jcc_label(cc::E, is_false); // equal: +0 and -0 are falsy
    asm.jmp_label(is_true);
    let _ = (labels, done);
}

/// ToBoolean into a register slot as a `Bool` value.
fn emit_to_boolean(
    asm: &mut Asm,
    labels: &mut Labels,
    layout: &ValueLayout,
    helpers: &HelperAddrs,
    pc: Pc,
    src: Reg,
    dst: Reg,
    epi: u32,
) {
    let done = labels.fresh();
    emit_to_boolean_into(asm, labels, layout, helpers, src);
    emit_store_bool(asm, labels, helpers, layout, dst, done);
    asm.label(done);
    let _ = (epi, pc);
}