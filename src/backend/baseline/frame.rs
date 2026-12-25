//! Tier-1 baseline native frames (BASELINE R3-R4, `backend/baseline`).
//!
//! A Tier-1 compiled function runs on the *same* frame object the JX-VM
//! interpreter uses: the native entry is handed a pointer to the live
//! [`crate::vm::interpreter::Frame`] that `Interpreter::prepare_call` pushed,
//! and the register file it reads and writes is that frame's `regs` vector.
//! Nothing about a Tier-1 frame is a second, shadow representation:
//!
//!   * the GC root census (`vm::helpers::gather_vm_roots`) walks
//!     `Interpreter::frames`, so every live register of every native frame is
//!     a precise root with no extra bookkeeping — the "stack map" of a
//!     Tier-1 frame IS its register file;
//!   * `prepare_call` performs the call (strict-mode `this` binding, closure
//!     environment extraction, the 8000-frame depth limit), so a native call
//!     is byte-for-byte the VM's call;
//!   * a Tier-1 frame is popped by the same code path that pops a VM frame.
//!
//! What the emitter needs from a frame is deliberately tiny: the register
//! base pointer and the register count. Everything else (pc, `this`, env,
//! args, self-closure) is reached through Rust helpers, so this module never
//! depends on the field order of a non-`repr(C)` Rust struct.

use crate::runtime::value::Value;
use crate::vm::Pc;
use crate::vm::interpreter::{Frame, Interpreter};

/// Tier-1 native status codes. A native function returns one of these in
/// `rax`; `NativeCtx::result` / `NativeCtx::thrown` carry the payload.
pub const ST_OK: i64 = 0;
/// The function completed; `ctx.result` holds the return value.
pub const ST_COMPLETED: i64 = 1;
/// An exception is propagating out of this function (no admitted handler
/// covers the completing PC); `ctx.thrown` holds it.
pub const ST_THROWN: i64 = 2;
/// Tier-1 could not continue (an unsupported construct, or a runtime
/// handler that declined). The caller must fall back to the JX-VM path.
pub const ST_DECLINE: i64 = 3;

/// Byte offset of `NativeCtx::interp`.
pub const CTX_OFF_INTERP: usize = 0;
/// Byte offset of `NativeCtx::module`.
pub const CTX_OFF_MODULE: usize = 8;
/// Byte offset of `NativeCtx::frame`.
pub const CTX_OFF_FRAME: usize = 16;
/// Byte offset of `NativeCtx::regs`.
pub const CTX_OFF_REGS: usize = 24;
/// Byte offset of `NativeCtx::regs_len`.
pub const CTX_OFF_REGS_LEN: usize = 32;
/// Byte offset of `NativeCtx::consts`.
pub const CTX_OFF_CONSTS: usize = 40;
/// Byte offset of `NativeCtx::entries`.
pub const CTX_OFF_ENTRIES: usize = 48;
/// Byte offset of `NativeCtx::entries_len`.
pub const CTX_OFF_ENTRIES_LEN: usize = 56;
/// Byte offset of `NativeCtx::unit`.
pub const CTX_OFF_UNIT: usize = 64;
/// Byte offset of `NativeCtx::result`.
pub const CTX_OFF_RESULT: usize = 72;
/// Byte offset of `NativeCtx::status`.
pub const CTX_OFF_STATUS: usize = 104;
/// Byte offset of `NativeCtx::thrown`.
pub const CTX_OFF_THROWN: usize = 112;
/// Byte offset of `NativeCtx::unwind_target` — the block id an abrupt
/// completion transferred to, valid when a dispatch helper returns
/// [`ST_OK`].
pub const CTX_OFF_UNWIND_TARGET: usize = 144;
/// `size_of::<NativeCtx>()`.
pub const CTX_SIZE: usize = 168;

/// The per-invocation context a Tier-1 native function receives in `rdi`.
///
/// `#[repr(C)]` with a fixed field order so the emitter can address it with
/// compile-time-constant offsets (see the `CTX_OFF_*` constants). Every
/// pointer is derived from live Rust-owned state and stays valid for the
/// whole call: `regs` is the frame's register buffer, `consts` is this
/// function's materialized constant pool, `entries` is the module's
/// native-entry table.
#[repr(C)]
pub struct NativeCtx {
    /// The interpreter that owns the frame (never null while native code runs).
    pub interp: *mut Interpreter,
    /// The verified bytecode module the frame belongs to.
    pub module: *const crate::vm::BytecodeModule,
    /// The live VM frame this native activation runs in.
    pub frame: *mut Frame,
    /// `frame.regs.as_mut_ptr()` — the register file base.
    pub regs: *mut Value,
    /// `frame.regs.len()`.
    pub regs_len: u32,
    pub _pad0: u32,
    /// This function's materialized constant pool (`Constant::to_value`).
    pub consts: *const Value,
    /// `func_id -> native entry address`; `0` means "not compiled".
    pub entries: *const usize,
    /// Length of `entries`.
    pub entries_len: u32,
    pub _pad1: u32,
    /// The owning [`super::CompiledUnit`] (runtime-handler state).
    pub unit: *mut super::CompiledUnit,
    /// Valid when the returned status is [`ST_COMPLETED`].
    pub result: Value,
    /// Valid when the returned status is [`ST_THROWN`].
    pub status: i64,
    /// Valid when the returned status is [`ST_THROWN`].
    pub thrown: Value,
    /// The bytecode block an abrupt-completion dispatch transferred to
    /// (valid when a dispatch helper returns [`ST_OK`]). The native body
    /// reads it to branch to that block's label.
    pub unwind_target: u32,
    pub _pad2: u32,
    /// This function's guarded-property site table: `ic_sites_len` sites of
    /// [`super::emitter::IC_WAYS`] [`super::emitter::IcEntry`] records each,
    /// laid out contiguously, so site `s` starts at `s * IC_WAYS`.
    ///
    /// It is cached here because re-deriving it per property operation costs
    /// four dependent loads through the unit (`funcs[fid]` → the `Option` →
    /// the `Vec` header → the element), and the guarded load/store lanes run
    /// it on every operation they answer. Null when the function has no site
    /// table (or is not compiled at all), which the lane reads as "no site".
    ///
    /// It points into the owning [`super::CompiledUnit`]'s function table, so
    /// it is re-derived by [`NativeCtx::refresh_frame`] (every nested call and
    /// every park re-derives the frame pointer anyway) and it is validated
    /// against [`super::CompiledUnit::site_generation`] before each use: a
    /// unit that rebuilt its function table (the realm bootstrap adopting the
    /// environment) has moved every site table, and the generation mismatch
    /// re-derives instead of dereferencing a freed buffer.
    pub ic_sites: *mut super::emitter::IcEntry,
    /// Number of sites in `ic_sites` (not entries — see [`super::emitter::IC_WAYS`]).
    pub ic_sites_len: u32,
    /// The `CompiledUnit::site_generation` this `ic_sites` was derived for.
    pub ic_gen: u32,
}

impl NativeCtx {
    /// Build a context for `frame`, which must be the top frame of
    /// `interp.frames` (that is the invariant every Tier-1 helper relies on:
    /// the frame the native code runs in is the frame the VM's own
    /// `frames.last()` helpers would operate on).
    ///
    /// # Safety
    /// `interp` must be valid and `frame` must be a live frame of that
    /// interpreter; `consts`/`entries` must outlive the call.
    pub unsafe fn new(
        interp: *mut Interpreter,
        module: *const crate::vm::BytecodeModule,
        frame: *mut Frame,
        consts: *const Value,
        entries: *const usize,
        entries_len: usize,
        unit: *mut super::CompiledUnit,
    ) -> NativeCtx {
        let regs = (*frame).regs.as_mut_ptr();
        let regs_len = (*frame).regs.len() as u32;
        let (ic_sites, ic_sites_len, ic_gen) = if unit.is_null() {
            (std::ptr::null_mut(), 0, 0)
        } else {
            (*unit).site_table((*frame).func as usize)
        };
        NativeCtx {
            interp,
            module,
            frame,
            regs,
            regs_len,
            _pad0: 0,
            consts,
            entries,
            entries_len: entries_len as u32,
            _pad1: 0,
            unit,
            result: Value::Undefined,
            status: ST_OK,
            thrown: Value::Undefined,
            unwind_target: 0,
            _pad2: 0,
            ic_sites,
            ic_sites_len,
            ic_gen,
        }
    }

    /// The interpreter behind this context (the frame is its top frame).
    #[inline]
    pub unsafe fn interp(&self) -> &mut Interpreter {
        &mut *self.interp
    }

    /// The live frame this activation runs in.
    #[inline]
    pub unsafe fn frame_ref(&self) -> &Frame {
        &*self.frame
    }

    /// The live frame this activation runs in, mutably.
    #[inline]
    pub unsafe fn frame_mut(&mut self) -> &mut Frame {
        &mut *self.frame
    }

    /// Read register `r` (bounds-checked: an out-of-range register is a
    /// decline, never a read of adjacent memory).
    #[inline]
    pub unsafe fn reg(&self, r: u32) -> Option<Value> {
        if r >= self.regs_len {
            return None;
        }
        Some((*self.regs.add(r as usize)).clone())
    }

    /// Read register `r` **by reference** (bounds-checked, no clone).
    ///
    /// The guarded property lanes only inspect their receiver and their key,
    /// so they never need an owned copy: cloning a `Value::String` key on
    /// every property access is exactly the cost the lanes exist to remove.
    /// The borrow is released before any register write.
    #[inline]
    pub unsafe fn reg_ref(&self, r: u32) -> Option<&Value> {
        if r >= self.regs_len {
            return None;
        }
        Some(&*self.regs.add(r as usize))
    }

    /// Write register `r`.
    #[inline]
    pub unsafe fn set_reg(&mut self, r: u32, v: Value) -> bool {
        if r >= self.regs_len {
            return false;
        }
        *self.regs.add(r as usize) = v;
        true
    }

    /// The native entry for `fid`, or `None` when the function is not
    /// Tier-1 compiled (the caller then uses the VM path).
    #[inline]
    pub unsafe fn entry_of(&self, fid: usize) -> Option<usize> {
        if fid >= self.entries_len as usize {
            return None;
        }
        let e = *self.entries.add(fid);
        if e == 0 {
            None
        } else {
            Some(e)
        }
    }

    /// Re-derive the frame and register-file pointers from the interpreter.
    ///
    /// `Interpreter::frames` is a `Vec<Frame>`: pushing a callee frame can
    /// reallocate it, which **moves** every `Frame` struct and leaves any
    /// raw pointer taken earlier dangling. The register buffer itself lives
    /// in the `Vec` owned by the frame and does not move, but the frame
    /// pointer — and therefore `func`, `pc`, `this_val`, `env` and every
    /// other field reached through it — does.
    ///
    /// Every runtime handler that mutates the frame stack (a call, or the
    /// park/restore of the shared handler) must call this before touching
    /// the context again.
    ///
    /// # Safety
    /// `interp` must be valid and this context's frame must be the
    /// interpreter's top frame.
    pub unsafe fn refresh_frame(&mut self) -> bool {
        let Some(f) = (*self.interp).frames.last_mut() else {
            return false;
        };
        self.frame = f as *mut Frame;
        self.regs = f.regs.as_mut_ptr();
        self.regs_len = f.regs.len() as u32;
        // A nested call or a park can have rebuilt the unit's function table
        // (the realm bootstrap), which moves every site table; re-derive the
        // cached pointer from the same place `new` took it.
        if !self.unit.is_null() {
            let (sites, len, gen) = (*self.unit).site_table(f.func as usize);
            self.ic_sites = sites;
            self.ic_sites_len = len;
            self.ic_gen = gen;
        }
        true
    }

    /// The guarded-property site table of the function this activation runs,
    /// re-derived if the unit rebuilt its function table since the pointer was
    /// cached.
    ///
    /// The generation check is what makes the cached pointer safe to keep in
    /// the context at all: `CompiledUnit::rebuild` replaces the whole
    /// `funcs` vector (moving every site table), and it is legal for it to run
    /// while an outer activation's context exists. A mismatch costs one
    /// re-derivation (never a wrong answer, never a stale dereference).
    #[inline]
    pub unsafe fn site_table_ptr(&mut self) -> (*mut super::emitter::IcEntry, u32) {
        if self.unit.is_null() || self.frame.is_null() {
            return (std::ptr::null_mut(), 0);
        }
        if (*self.unit).site_generation() != self.ic_gen {
            let (sites, len, gen) = (*self.unit).site_table((*self.frame).func as usize);
            self.ic_sites = sites;
            self.ic_sites_len = len;
            self.ic_gen = gen;
        }
        (self.ic_sites, self.ic_sites_len)
    }
}

/// A packed bytecode PC (`block << 32 | offset`) — the same encoding as
/// [`Pc::to_u64`], used to hand a static instruction location to a runtime
/// handler without a pointer into the bytecode.
#[inline]
pub fn pack_pc(block: u32, offset: u32) -> u64 {
    ((block as u64) << 32) | offset as u64
}

/// Unpack a packed PC.
#[inline]
pub fn unpack_pc(v: u64) -> Pc {
    Pc::from_u64(v)
}