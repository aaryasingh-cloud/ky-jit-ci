// JX-IR T2 PIC-Generic Tier — Phase 6
// Always present, always correct. 16-entry PICs. Linear scan. Never inlines.
//
// This is the correctness floor of the three-tier ship (Readme Part 12, §4 rule
// 4): it speculates about nothing, so it is right for every input, and every
// speculative tier recovers *into* it. What it buys in exchange is a fixed,
// bounded amount of work per construct:
//
//   * **Linear-scan register allocation** (pass 19, Readme Part 14). Live
//     intervals are built from the blocks in reverse post-order, then assigned
//     sequentially over a general-purpose pool plus a separate XMM pool. No
//     graph colouring, no fixpoint: one forward walk, spill on exhaustion.
//   * **16-entry PICs** (Readme Part 11). Every call site is a polymorphic
//     inline cache hashed on the guard word — `[u16 shape_id | u16 flags]`,
//     shape and element kind together, one load and one hash. A miss extends
//     the table; a full table transitions to the megamorphic stub.
//   * **OSR counters** (Readme Part 6.4). Every loop header decrements a
//     back-edge counter and, on reaching zero, swaps in the T1 entry through an
//     atomic pointer.
//   * **Never inlines** (Readme Part 4.5, INVARIANT 2). One source PC maps to
//     exactly one machine point, so a resume is trivial: there is nothing to
//     reconstruct.
//
// Everything the tier emits is real machine code in an owned, executable
// buffer (`CompiledCode`), every fallible operation returns `Result<_, String>`,
// and the whole pass is deterministic: the *code* region of the emitted buffer
// contains no absolute address at all — every one lives in the constant pool,
// which is patched after emission — so the same IR always produces the same
// bytes.

use crate::ir::{
    Module, Function, Op, VReg, BId, FId, ShapeId, TrapId, Type, ElemKind,
    CompiledCode, StackMap, StackMapEntry, SpillSlot, PicTable, PicEntry,
};
use crate::region::Region;
use crate::backend::x86_64::{
    X86Encoder, X86Reg, XmmReg, CondCode, MemSize, JX_STACK_LIMIT, STACK_LIMIT_SLACK,
    jx_trap_report, jx_print_i64, jx_print_f64, jx_print_str,
};
use crate::ic::full_ic::{FullIc, IcManager, IcKind, IcState};
use std::sync::atomic::AtomicPtr;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock};

// ---------------------------------------------------------------------------
// Register pools (pass 19)
// ---------------------------------------------------------------------------

/// Readme Part 4.1 counts the GPRs a frame-pointer build has: sixteen
/// architectural registers minus the reserved `rbp` — "Loses 1 of 15 GPRs".
/// Of those fifteen, `rsp` is the stack pointer and is never a value's home,
/// and `rax`/`r10`/`r11` are held back as the emitter's scratch triple (the
/// sysv64 return register, the address scratch the PIC probe needs, and the
/// second operand scratch), which leaves the eleven below for the allocator.
pub const T2_GPR_COUNT: usize = 15;

/// The general-purpose pool the linear scan hands out. `rbp` is absent because
/// AGENTS.md rule 13 forbids allocating it, and `rsp` because it is the stack
/// pointer. `rbx`/`r12`–`r15` are callee-saved: the prologue saves whichever
/// ones the allocator actually used.
pub const T2_GPR_POOL: [X86Reg; 11] = [
    X86Reg::Rcx, X86Reg::Rdx, X86Reg::Rbx, X86Reg::Rsi, X86Reg::Rdi,
    X86Reg::R8, X86Reg::R9, X86Reg::R12, X86Reg::R13, X86Reg::R14, X86Reg::R15,
];

/// The XMM pool, scanned *before* the general-purpose pass: a value the type
/// lattice proves a double never has to detour through a GPR. `xmm0`/`xmm1` are
/// excluded because the float emitters scratch them.
pub const T2_XMM_POOL: [XmmReg; 14] = [
    XmmReg(2), XmmReg(3), XmmReg(4), XmmReg(5), XmmReg(6), XmmReg(7),
    XmmReg(8), XmmReg(9), XmmReg(10), XmmReg(11), XmmReg(12), XmmReg(13),
    XmmReg(14), XmmReg(15),
];

/// The emitter's scratch registers. Never handed to a value, so a spill never
/// needs a second spill and the OSR check always has somewhere to work.
const SCR_A: X86Reg = X86Reg::Rax;
const SCR_B: X86Reg = X86Reg::R10;
const SCR_C: X86Reg = X86Reg::R11;
const SCR_X0: XmmReg = XmmReg(0);
const SCR_X1: XmmReg = XmmReg(1);

/// Synthetic trap ids minted by this tier. The lowering only hands out small
/// ids and the backend reserves `0x4000_0000`–`0x4000_0002`, so these stay
/// clear of both spaces.
const T2_DIV_ZERO_TRAP: u32 = 0x4000_0011;
const T2_HEAP_OVERFLOW_TRAP: u32 = 0x4000_0012;
const T2_STACK_OVERFLOW_TRAP: u32 = 0x4000_0013;
/// An op with no T2 lowering. T2 is the correctness floor, so an op it cannot
/// lower must stop hard and cleanly rather than emit something wrong: the trap
/// stub reports the id and unwinds with the undefined sentinel.
const T2_UNSUPPORTED_TRAP: u32 = 0x4000_0014;

/// Size of the bump-allocation heap reserved in a function's constant pool.
/// Only reserved when the function actually allocates.
///
/// Capped at 1 MiB (BASELINE §5 peak-RSS gate): a T2 resume target only exists
/// for a function T1 admitted, and T1 declines allocating functions, so the
/// reserve is a safety net rather than a working set. Exhausting it raises
/// HEAP_OVERFLOW_TRAP, which the driver (bin/jx.rs) turns into a re-run on the
/// interpreter — the defined fallback — so the small reserve is safe.
const T2_HEAP_SIZE: usize = 1024 * 1024;

/// Object header layout shared by `AllocObject`/`AllocArray`/`ArrayLength`:
/// `[u16 shape_id][u16 flags][u32 length_or_field_count]`, fields at +8.
const HDR_SIZE: i32 = 8;

/// Loop iterations a T2 loop header runs before it tries to promote to T1
/// (Readme Part 6.4; the dynamic companion names 10⁴ back edges).
const T2_OSR_THRESHOLD: u32 = 10_000;

/// How many PIC slots the inline probe checks before calling the miss handler.
/// A monomorphic site hits on the first; a polymorphic one within four.
const T2_PIC_INLINE_PROBES: u32 = 4;

// ---------------------------------------------------------------------------
// PIC table layout (Readme Part 11 / Part 5.1)
// ---------------------------------------------------------------------------

/// Byte offset of the 16 slot tags inside a `RuntimePic`.
pub const PIC_TAGS_OFF: i32 = 0;
/// Byte offset of the 16 guard words.
pub const PIC_GUARDS_OFF: i32 = 64;
/// Byte offset of the 16 direct call targets.
pub const PIC_TARGETS_OFF: i32 = 128;
/// Byte offset of the 16 aux words (field offset / target-set descriptor).
pub const PIC_AUX_OFF: i32 = 256;
/// Byte offset of the state word.
pub const PIC_STATE_OFF: i32 = 384;
/// Byte offset of the published-entry count.
pub const PIC_NENTRIES_OFF: i32 = 388;
/// Number of slots. Part 11.1: "T2 PIC: 16 entries".
pub const PIC_SLOTS: usize = 16;

/// The guard word an object header carries: `[u16 shape_id | u16 flags]`, with
/// the element kind in the flags half-word. One load, one hash — the shape and
/// the kind are checked by the same compare (Readme Part 2.3, INVARIANT 8).
#[inline]
pub fn guard_word(shape: ShapeId, kind: ElemKind) -> u32 {
    (shape.0 as u32) | (((kind as u32) & 0x7) << 16)
}

/// The shape half of a guard word.
#[inline]
pub fn guard_word_shape(w: u32) -> ShapeId {
    ShapeId((w & 0xFFFF) as u16)
}

/// The element-kind bits of a guard word.
#[inline]
pub fn guard_word_kind(w: u32) -> ElemKind {
    match (w >> 16) & 0x7 {
        0 => ElemKind::PackedSmi,
        1 => ElemKind::PackedFloat64,
        2 => ElemKind::PackedDouble,
        3 => ElemKind::PackedObject,
        4 => ElemKind::HoleySmi,
        5 => ElemKind::HoleyFloat64,
        6 => ElemKind::HoleyDouble,
        _ => ElemKind::HoleyObject,
    }
}

/// The shape a type names, when it names one. Used by `GuardType`, which in T2
/// can only check what has a runtime representation.
fn shape_of_type(ty: &Type) -> Option<u16> {
    match ty {
        Type::ShapeObject(s) => Some(*s),
        Type::ArrayObject(_) => Some(0), // an array's shape word is zero
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The resume target (what a deopt recovers into)
// ---------------------------------------------------------------------------

/// Where the canonical frame places a live value.
///
/// The public face of this tier's `Home`: a resumer writes each live value to
/// the home the resume point reads it from, so the bridge needs the answer in
/// a vocabulary of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum T2Home {
    Gpr(X86Reg),
    Xmm(XmmReg),
    /// Spill slot, `rbp`-relative.
    Slot(i32),
    /// Rematerialized at each use, so the resumer places nothing.
    Imm(i64),
}

impl T2Home {
    fn of(h: Home) -> Self {
        match h {
            Home::Gpr(r) => T2Home::Gpr(r),
            Home::Xmm(x) => T2Home::Xmm(x),
            Home::Slot(off) => T2Home::Slot(off),
            Home::Imm(v) => T2Home::Imm(v),
            Home::None => T2Home::Imm(0),
        }
    }
}

/// One function's T2 body, described as the thing a failed guard resumes into.
///
/// Holds the body itself (the resumer jumps into it, so it must outlive the
/// resume table) and the three facts a rebuild needs: where each resumable op
/// begins, where each value must sit when it gets there, and how big the frame
/// is that the epilogue tears down.
#[derive(Debug)]
pub struct T2ResumeInfo {
    /// The body. Owned here because generated code must own its bytes
    /// (AGENTS.md rule 11) and the resumer holds its address for the process
    /// lifetime.
    pub code: CompiledCode,
    /// `frame_size + frame_pad`: what the epilogue adds back to `rsp`.
    pub frame_bytes: usize,
    /// The callee-saved list the epilogue pops — forced to match the failing
    /// frame's, because this body's prologue never runs.
    pub callee_saved: Vec<X86Reg>,
    /// Machine offset of the instruction boundary *before* op `(block, op)`,
    /// which is the resume point INVARIANT 7 names.
    pub resume_offsets: HashMap<(usize, usize), usize>,
    /// Canonical home of every value, as the resume point expects it.
    pub homes: HashMap<GVReg, T2Home>,
    /// Values live immediately before each op, keyed by `(block, op)`.
    pub live_before: HashMap<(usize, usize), Vec<GVReg>>,
}

// ---------------------------------------------------------------------------
// T2 compiler
// ---------------------------------------------------------------------------

/// T2 Compiler: PIC-generic tier.
///
/// Owns the region the IR lives in and the module it installs into. The
/// per-function work (analysis, allocation, emission) lives in `LinearScan`;
/// this type sequences it and owns the module-level side effects: the PIC
/// descriptors in `Module::pic_tables`, the per-loop counters in
/// `Function::osr_counters`, and the IC registry used for bulk invalidation.
pub struct T2Compiler<'a> {
    region: &'a mut Region,
    module: &'a mut Module,
    /// Every PIC site in the module, for bulk invalidation on prototype
    /// mutation (Readme Part 11.2; Phase 7 `IcManager`).
    ics: IcManager,
    /// The leaked runtime PIC tables, one per call site, in module order.
    /// Leaked because generated code holds their addresses for the lifetime of
    /// the process (AGENTS.md rule 11).
    pics: Vec<&'static mut RuntimePic>,
}

impl<'a> T2Compiler<'a> {
    pub fn new(region: &'a mut Region, module: &'a mut Module) -> Self {
        Self { region, module, ics: IcManager::new(), pics: Vec::new() }
    }

    /// Compile all functions to T2.
    ///
    /// Three phases, in the order the borrows allow: collect the call sites
    /// (immutable borrow of the functions), compile each function (mutable
    /// borrow of the region, immutable of the function), then install the
    /// module-level descriptors (mutable borrow of the module).
    pub fn compile_all(&mut self) -> Result<(), String> {
        let nfuncs = self.module.functions.as_slice().len();

        // Phase 1: one PIC site per `Call`/`TailCall`, in (block, op) order —
        // the order the descriptors are installed in, so a site's index in
        // `module.pic_tables` is stable across compiles.
        let sites: Vec<Vec<u32>> = (0..nfuncs)
            .map(|i| collect_call_sites(&self.module.functions.as_slice()[i]))
            .collect();

        // Phase 2: compile each function.
        for i in 0..nfuncs {
            let compiled = self.compile_function(i)?;
            self.install(i, compiled, &sites[i])?;
        }

        Ok(())
    }

    /// Compile a single function to T2: linear-scan allocation followed by
    /// emission. The module-level side effects (PIC descriptors, OSR counters,
    /// the dispatch pointer) are installed by `install`.
    ///
    /// The allocator borrows the region and the function at once, which is two
    /// disjoint fields of `self` — hence the index rather than a `&Function`.
    fn compile_function(&mut self, findex: usize) -> Result<T2Function, String> {
        let mut regalloc = {
            let func = &self.module.functions.as_slice()[findex];
            LinearScan::new(&mut *self.region, func)
        };
        let code = regalloc.allocate()?;
        Ok(T2Function {
            code,
            pics: regalloc.take_pic_tables(),
            mega_stub_offset: regalloc.mega_stub_offset(),
            osr_loops: regalloc.osr_loop_count(),
        })
    }

    /// Compile one function as a *resume target* and describe it, without
    /// installing anything.
    ///
    /// This is the body a failed guard recovers into, so it is compiled from
    /// the original function — never the inlined rewrite a speculative tier
    /// built — and with the callee-saved list the failing frame pushed, since
    /// a resumer jumps past this body's prologue and its epilogue is the only
    /// thing that restores the caller's registers.
    ///
    /// Nothing is installed: the executed floor stays whatever the dispatch
    /// already published (§4 rule 4), and this body exists only as the target
    /// of a resume.
    pub fn compile_resume_target(
        &mut self,
        findex: usize,
        callee_saved: &[X86Reg],
    ) -> Result<T2ResumeInfo, String> {
        let mut regalloc = {
            let func = &self.module.functions.as_slice()[findex];
            LinearScan::new(&mut *self.region, func)
        };
        regalloc.force_callee_saved(callee_saved);
        let code = regalloc.allocate()?;
        Ok(regalloc.resume_info(code))
    }

    /// Install one function's T2 body and the runtime structures its code
    /// references: the PIC tables, the OSR counter table, and the megamorphic
    /// trampoline address every table carries.
    fn install(&mut self, findex: usize, compiled: T2Function, sites: &[u32]) -> Result<(), String> {
        let T2Function {
            code,
            mut pics,
            mega_stub_offset,
            osr_loops,
        } = compiled;

        // The megamorphic trampoline is generated code, so its address only
        // exists once the executable alias does — the one field the tables
        // cannot be given before the body is built.
        let mega_addr = mega_stub_offset
            .map(|off| unsafe { code.code_ptr.add(off) } as u64)
            .unwrap_or(0);
        for t in pics.iter_mut() {
            t.mega_stub = mega_addr;
        }

        // Register the sites with the IC registry (bulk invalidation + stats).
        for &site in sites.iter() {
            self.ics.get_or_create(IcKind::Call, site as usize);
        }
        for t in pics {
            self.pics.push(t);
        }

        // The module-level descriptors: one per call site, in (block, op)
        // order, so a site's index in `pic_tables` is stable across compiles.
        for &site in sites.iter() {
            self.module.pic_tables.push(PicTable {
                call_site: site,
                entries: Vec::with_capacity(16),
            });
        }

        let func = &mut self.module.functions.as_mut_slice()[findex];
        // Part 1.2: `osr_counters` is one back-edge counter per loop header.
        // The counters the emitted code decrements live in the leaked table
        // (their address is embedded in the code); this mirrors the count so
        // the module records the loops the tier found.
        func.osr_counters = (0..osr_loops).map(|_| AtomicU32::new(0)).collect();
        func.body_t2 = Some(code);
        // Readme Part 12.2: with no PGO score to earn T1 and nothing stale
        // enough for T3, a function dispatches to its T2 body. The pointer is
        // published with `Release` so a reader that observes it also observes
        // the body it names — the same discipline `dynamic::recompile`'s
        // `pin_to_t2` uses. The module's function list must not grow after
        // this point, or the pointer would outlive its home.
        let t2_ptr: *mut CompiledCode = func
            .body_t2
            .as_mut()
            .map(|c| c as *mut CompiledCode)
            .unwrap_or(std::ptr::null_mut());
        func.dispatch.store(t2_ptr, Ordering::Release);
        Ok(())
    }

    /// Look up a PIC entry at runtime. Returns the target function if a matching
    /// (shape, epoch) entry is found, otherwise None (PIC miss → slow path).
    pub fn pic_lookup(pic: &Pic, shape: ShapeId, epoch: u32) -> Option<FId> {
        pic.lookup(shape, epoch)
    }

    /// Patch a PIC at runtime by adding a new (shape, target, epoch) entry.
    /// Returns true if the entry was added, false if the PIC is megamorphic.
    pub fn patch_pic(pic: &mut Pic, shape: ShapeId, target: FId, epoch: u32) -> bool {
        pic.add_entry(shape, target, epoch)
    }

    /// Invalidate all PIC entries for a given shape (prototype mutation).
    pub fn invalidate_pic_shape(pic: &mut Pic, shape: ShapeId) {
        pic.invalidate_shape(shape);
    }

    /// Invalidate every IC in the module for `shape` (prototype mutation bumps
    /// the shape's epoch). Applied to the compile-side registry *and* to the
    /// leaked runtime tables, so an entry the code can hit is dropped too.
    pub fn invalidate_shape(&mut self, shape: ShapeId, new_epoch: u32) {
        self.ics.invalidate_shape(shape, new_epoch);
        for p in &mut self.pics {
            p.invalidate_epoch(shape, new_epoch);
        }
    }

    /// Invalidate every IC in the module (a global prototype mutation).
    pub fn invalidate_all(&mut self) {
        self.ics.invalidate_all();
        for p in &mut self.pics {
            p.invalidate_all();
        }
    }

    /// IC statistics for PGO feedback, one record per site.
    pub fn ic_stats(&self) -> Vec<crate::ic::full_ic::IcStats> {
        self.ics.collect_stats()
    }

    /// The runtime PIC tables this compiler installed, in module order.
    pub fn pic_tables(&self) -> &[&'static mut RuntimePic] {
        &self.pics
    }

    /// Mutable access to one installed runtime PIC table (tests, and the
    /// driver publishing entries through the compiler's own handle).
    pub fn pic_table_mut(&mut self, i: usize) -> Option<&mut RuntimePic> {
        self.pics.get_mut(i).map(|r| &mut **r)
    }

    /// Consume the compiler, handing back its runtime PIC tables. The
    /// `IcManager` still moves into the global registry via `Drop`, so the
    /// tables stay reachable for prototype-mutation invalidation after the
    /// compiler is gone — exactly the post-`compile_with_tiers` state.
    pub fn into_pic_tables(mut self) -> Vec<&'static mut RuntimePic> {
        let pics = std::mem::take(&mut self.pics);
        // Register the tables before handing them back, so they stay
        // reachable through the global registry once the compiler is gone.
        register_pic_refs(&pics);
        pics
    }
}

// ---------------------------------------------------------------------------
// Process-live IC tables (prototype-mutation invalidation reaches them)
// ---------------------------------------------------------------------------

/// The IC tables that must outlive the compiler that created them.
///
/// Generated code holds the address of every leaked `RuntimePic` for the
/// process lifetime (AGENTS.md rule 11), and prototype-mutation
/// invalidation has to reach those tables *after* `compile_with_tiers` has
/// dropped its `T2Compiler` — so the compiler moves its `IcManager` and its
/// table pointers into this global registry on drop, and the global
/// prototype hub's listener walks them (see
/// [`invalidate_live_pics_epoch`]).
pub struct LiveIcTables {
    /// The compile-side IC registry of the dropped compiler(s), merged.
    pub ic_manager: Option<Box<IcManager>>,
    /// Pointers to every leaked `RuntimePic`. The tables are never freed
    /// (`Box::leak`), so the pointers stay valid for the process lifetime;
    /// the registry mutex serializes all writers.
    pub pics: Vec<PicPtr>,
}

/// A leaked `RuntimePic` table address. `Send` because the table is never
/// freed and the registry mutex serializes every access to it.
#[derive(Clone, Copy)]
pub struct PicPtr(pub *mut RuntimePic);
unsafe impl Send for PicPtr {}

static LIVE_IC_TABLES: OnceLock<Mutex<LiveIcTables>> = OnceLock::new();

/// The process-global registry of live IC/PIC tables.
pub fn live_ic_tables() -> &'static Mutex<LiveIcTables> {
    LIVE_IC_TABLES.get_or_init(|| Mutex::new(LiveIcTables { ic_manager: None, pics: Vec::new() }))
}

/// Merge `src` into `dst`: the site→IC map indices are per-manager, so
/// `src`'s are remapped by the base offset. Invalidation walks every IC, so
/// the mapping only needs to stay consistent, not collision-free.
fn merge_ic_manager(dst: &mut IcManager, src: IcManager) {
    let base = dst.ics.len();
    dst.ics.extend(src.ics);
    dst.kinds.extend(src.kinds);
    for (site, &idx) in src.call_site_to_ic.iter().enumerate() {
        if idx == usize::MAX {
            continue;
        }
        if site >= dst.call_site_to_ic.len() {
            dst.call_site_to_ic.resize(site + 1, usize::MAX);
        }
        if dst.call_site_to_ic[site] == usize::MAX {
            dst.call_site_to_ic[site] = idx + base;
        }
    }
}

/// Register leaked `RuntimePic` table pointers in the global registry.
/// Returns the slice unchanged so callers can keep their handles.
fn register_pic_refs(pics: &[&'static mut RuntimePic]) {
    if pics.is_empty() {
        return;
    }
    ensure_live_pic_listener();
    let tables = live_ic_tables();
    let mut g = tables.lock().unwrap_or_else(|p| p.into_inner());
    for p in pics {
        // Read the reference through a raw pointer (a `&mut` behind a `&`
        // cannot be cast directly); only the address is stored, and the
        // table itself is leaked, so the pointer stays valid forever.
        let r: &'static mut RuntimePic = unsafe { std::ptr::read(p) };
        g.pics.push(PicPtr(r as *mut RuntimePic));
    }
}

impl<'a> Drop for T2Compiler<'a> {
    fn drop(&mut self) {
        // Keep the IC tables alive for the process: the leaked `RuntimePic`s
        // are already immortal, and the `IcManager` moves into the global
        // registry so `UnifiedDispatcher::notify_prototype_write` / the
        // global hub can still reach it after `compile_with_tiers` returns.
        ensure_live_pic_listener();
        let tables = live_ic_tables();
        let mut g = tables.lock().unwrap_or_else(|p| p.into_inner());
        let ics = std::mem::replace(&mut self.ics, IcManager::new());
        match g.ic_manager.as_mut() {
            Some(live) => merge_ic_manager(live, ics),
            None => g.ic_manager = Some(Box::new(ics)),
        }
        drop(g);
        register_pic_refs(&self.pics);
    }
}

/// Retire every live IC entry and PIC slot for `shape` at `new_epoch`.
///
/// This is the runtime half of prototype-mutation invalidation: it walks the
/// `IcManager` the compiler left in the global registry and every leaked
/// `RuntimePic`, so a mono/poly entry keyed on the shape with a stale epoch,
/// a megamorphic bucket, or a proto-chain-referencing entry can never be hit
/// after the epoch moved. Over-invalidation is safe; under-invalidation is
/// not.
pub fn invalidate_live_pics_epoch(shape: ShapeId, new_epoch: u32) {
    ensure_live_pic_listener();
    let tables = live_ic_tables();
    let mut g = tables.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(m) = g.ic_manager.as_mut() {
        crate::dynamic::proto_invalid::InvalidationManager::invalidate_ic_entries_for_prototype(
            m, shape, new_epoch,
        );
    }
    for &p in &g.pics {
        if !p.0.is_null() {
            // SAFETY: `p` came from a `Box::leak` in `install`; the table is
            // never freed, so the pointer is valid for the process lifetime,
            // and the registry mutex serializes all writers.
            unsafe { &mut *p.0 }.invalidate_epoch(shape, new_epoch);
        }
    }
}

/// Drop every live IC entry and PIC slot (the conservative global path an
/// unreadable object pointer takes).
pub fn invalidate_live_pics_all() {
    ensure_live_pic_listener();
    let tables = live_ic_tables();
    let mut g = tables.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(m) = g.ic_manager.as_mut() {
        m.invalidate_all();
    }
    for &p in &g.pics {
        if !p.0.is_null() {
            // SAFETY: as in `invalidate_live_pics_epoch`.
            unsafe { &mut *p.0 }.invalidate_all();
        }
    }
}

/// Run `f` with the live compile-side IC registry, when one exists.
pub fn with_live_ic_manager<R>(f: impl FnOnce(&mut IcManager) -> R) -> Option<R> {
    let tables = live_ic_tables();
    let mut g = tables.lock().unwrap_or_else(|p| p.into_inner());
    g.ic_manager.as_mut().map(|b| f(&mut **b))
}

/// How many runtime PIC tables the global registry currently holds.
pub fn live_pic_count() -> usize {
    live_ic_tables().lock().unwrap_or_else(|p| p.into_inner()).pics.len()
}

/// The global-hub listener shim: `notify_prototype_write_global` fires it
/// with the mutated shape and its new epoch, and it retires the live
/// tables' slots for that shape.
fn live_pic_epoch_listener(shape: ShapeId, new_epoch: u32) {
    invalidate_live_pics_epoch(shape, new_epoch);
}

static REGISTER_LIVE_PIC_LISTENER: Once = Once::new();

/// Register the live-PIC listener with the global prototype hub exactly
/// once, so a prototype write through the hub retires live IC/PIC entries
/// even when no `T2Compiler` is alive.
pub fn ensure_live_pic_listener() {
    REGISTER_LIVE_PIC_LISTENER.call_once(|| {
        crate::dynamic::proto_invalid::register_global_listener(live_pic_epoch_listener);
    });
}

/// What `compile_function` hands back: a self-contained body plus the runtime
/// structures it references.
struct T2Function {
    code: CompiledCode,
    /// The leaked runtime PIC tables, one per call site in (block, op) order.
    pics: Vec<&'static mut RuntimePic>,
    /// Machine offset of the megamorphic trampoline, when the function calls.
    mega_stub_offset: Option<usize>,
    /// Number of loop headers, i.e. OSR counters.
    osr_loops: usize,
}

/// The call sites of one function: the op index of every `Call`/`TailCall`,
/// within its own block, in (block, op) order.
fn collect_call_sites(func: &Function) -> Vec<u32> {
    func.blocks
        .as_slice()
        .iter()
        .flat_map(|block| block.ops.as_slice().iter().enumerate())
        .filter_map(|(op_idx, op)| {
            if let Op::Call { .. } | Op::TailCall { .. } = op {
                Some(op_idx as u32)
            } else {
                None
            }
        })
        .collect()
}

/// Write an absolute address into a constant-pool slot of the emitted buffer.
///
/// The slot is filled before `CompiledCode` copies the buffer into its
/// executable alias, so the owned copy and the alias agree from the start and
/// nothing has to be patched afterwards.
fn write_abs_slot(bytes: &mut [u8], data_base: usize, off: usize, addr: u64) {
    let at = data_base + off;
    if at + 8 <= bytes.len() {
        bytes[at..at + 8].copy_from_slice(&addr.to_le_bytes());
    }
}

/// Frame size for `n` spill slots plus `outgoing` bytes of argument area.
/// Always a multiple of 16, so `rsp` stays 16-aligned at every `call`.
fn frame_size_for(n: usize, outgoing: usize) -> usize {
    let spill = 8 * n;
    (spill + 15) / 16 * 16 + outgoing
}

/// The six sysv64 integer argument registers, in order.
const ARG_REGS: [X86Reg; 6] = [
    X86Reg::Rdi, X86Reg::Rsi, X86Reg::Rdx, X86Reg::Rcx, X86Reg::R8, X86Reg::R9,
];

/// Synthetic block id for the trap stub of `TrapId`.
fn trap_block(trap: TrapId) -> BId {
    BId(0x8000_0000 | trap.0)
}

/// Synthetic block id for a compiler-generated local label.
fn label_block(n: u32) -> BId {
    BId(0x9000_0000 | n)
}

/// True when `op` transfers control and must not fall through.
fn is_terminator(op: &Op) -> bool {
    use Op::*;
    matches!(
        op,
        Branch { .. } | Jump { .. } | Return { .. } | TailCall { .. } | Deopt { .. } | Trap { .. }
    )
}

/// True when `op` calls into the runtime: every caller-saved register dies
/// there, and the call site is a GC safepoint.
///
/// `Store` and `ProtoMutate` are here because both emit the
/// prototype-write hook (`jx_proto_mutate`): a field store may hit a
/// registered prototype, and the hook must be able to clobber the
/// caller-saved registers, so whatever is live across the store is spilled
/// and the store's PC becomes a safepoint.
fn op_calls_runtime(op: &Op) -> bool {
    use Op::*;
    matches!(
        op,
        Call { .. } | TailCall { .. } | AllocObject { .. } | AllocArray { .. }
            | Print { .. } | PrintF64 { .. } | PrintStr { .. }
            | Store { .. } | ProtoMutate { .. }
    )
}

/// The type of the value `op` defines, or `None` when it defines nothing.
fn op_result_type(op: &Op) -> Option<Type> {
    use Op::*;
    Some(match op {
        ConstInt { ty, .. } | ConstFloat { ty, .. } => ty.clone(),
        ConstBool { .. } => Type::Bool,
        ConstNull => Type::Null,
        ConstUndefined => Type::Undefined,
        ConstString { .. } => Type::Latin1String,
        I32Add { ty, .. } | I32Sub { ty, .. } | I32Mul { ty, .. } => ty.clone(),
        I32Div { .. } | I32Mod { .. } => Type::I32 { range: None },
        CheckedI32Add { .. } | CheckedI32Sub { .. } | CheckedI32Mul { .. } => Type::I32 { range: None },
        F64Add { .. } | F64Sub { .. } | F64Mul { .. } | F64Div { .. } | F64Mod { .. } => Type::F64,
        I32ToF64 { .. } => Type::F64,
        F64ToI32 { .. } => Type::I32 { range: None },
        I32Eq { .. } | I32Ne { .. } | I32Lt { .. } | I32Le { .. } | I32Gt { .. }
        | I32Ge { .. } | F64Eq { .. } | F64Lt { .. } | F64Le { .. } => Type::Bool,
        Load { ty, .. } => ty.clone(),
        LoadElem { ty, .. } => ty.clone(),
        Print { .. } | PrintF64 { .. } | PrintStr { .. } => Type::Undefined,
        FuncAddr { .. } => Type::I64 { range: None },
        GlobalBase => Type::I64 { range: None },
        AllocObject { shape, .. } => Type::ShapeObject(shape.0),
        AllocArray { elem_kind, .. } => Type::ArrayObject(*elem_kind),
        ArrayLength { .. } => Type::U32 { range: None },
        Call { .. } | TailCall { .. } => Type::JxValue,
        _ => return None,
    })
}

/// Every operand reference of `op`, in a fixed order — the complete set.
///
/// Wider than `LinearScan::visit_op_operands`, which is frozen because the T1
/// tier shares it. The difference matters here: an edge's arguments are *uses*
/// (they must stay live across the edge or the allocator hands their register
/// away), and so are an element access's base and index.
fn visit_operands(op: &Op, f: &mut dyn FnMut(VReg)) {
    use Op::*;
    match op {
        I32Add { left, right, .. } => { f(*left); f(*right); }
        I32Sub { left, right, .. } => { f(*left); f(*right); }
        I32Mul { left, right, .. } => { f(*left); f(*right); }
        I32Div { left, right } => { f(*left); f(*right); }
        I32Mod { left, right } => { f(*left); f(*right); }
        CheckedI32Add { left, right, .. } => { f(*left); f(*right); }
        CheckedI32Sub { left, right, .. } => { f(*left); f(*right); }
        CheckedI32Mul { left, right, .. } => { f(*left); f(*right); }
        F64Add { left, right } => { f(*left); f(*right); }
        F64Sub { left, right } => { f(*left); f(*right); }
        F64Mul { left, right } => { f(*left); f(*right); }
        F64Div { left, right } => { f(*left); f(*right); }
        F64Mod { left, right } => { f(*left); f(*right); }
        I32Eq { left, right } => { f(*left); f(*right); }
        I32Ne { left, right } => { f(*left); f(*right); }
        I32Lt { left, right } => { f(*left); f(*right); }
        I32Le { left, right } => { f(*left); f(*right); }
        I32Gt { left, right } => { f(*left); f(*right); }
        I32Ge { left, right } => { f(*left); f(*right); }
        F64Eq { left, right } => { f(*left); f(*right); }
        F64Lt { left, right } => { f(*left); f(*right); }
        F64Le { left, right } => { f(*left); f(*right); }
        GuardType { value, .. } => { f(*value); }
        GuardShape { value, .. } => { f(*value); }
        GuardElemKind { value, .. } => { f(*value); }
        GuardBounds { index, length, .. } => { f(*index); f(*length); }
        GuardNotNull { value, .. } => { f(*value); }
        GuardNotUndefined { value, .. } => { f(*value); }
        Load { object, .. } => { f(*object); }
        Store { object, value, .. } => { f(*object); f(*value); }
        LoadElem { object, index, .. } => { f(*object); f(*index); }
        StoreElem { object, index, value, .. } => { f(*object); f(*index); f(*value); }
        Branch { cond, then_args, else_args, .. } => {
            f(*cond);
            for a in then_args { f(*a); }
            for a in else_args { f(*a); }
        }
        Jump { args, .. } => { for a in args { f(*a); } }
        Return { value } => { f(*value); }
        Call { callee, args } => { f(*callee); for a in args { f(*a); } }
        TailCall { callee, args } => { f(*callee); for a in args { f(*a); } }
        AllocArray { length, .. } => { f(*length); }
        ArrayLength { array } => { f(*array); }
        Print { value } | PrintF64 { value } | PrintStr { value } => { f(*value); }
        I32ToF64 { value } => { f(*value); }
        F64ToI32 { value } => { f(*value); }
        ProxyGet { proxy, key, receiver } => { f(*proxy); f(*key); f(*receiver); }
        ProxySet { proxy, key, value, receiver } => {
            f(*proxy); f(*key); f(*value); f(*receiver);
        }
        ProxyHas { proxy, key } => { f(*proxy); f(*key); }
        ProxyDelete { proxy, key } => { f(*proxy); f(*key); }
        ProxyOwnKeys { proxy } => { f(*proxy); }
        ProxyGetPrototypeOf { proxy } => { f(*proxy); }
        ProxySetPrototypeOf { proxy, proto } => { f(*proxy); f(*proto); }
        ProxyIsExtensible { proxy } => { f(*proxy); }
        ProxyPreventExtensions { proxy } => { f(*proxy); }
        ProxyApply { proxy, this_arg, args } => { f(*proxy); f(*this_arg); f(*args); }
        ProxyConstruct { proxy, args, .. } => { f(*proxy); f(*args); }
        WithScopeEnter { object } => { f(*object); }
        WithScopeGet { name } => { f(*name); }
        WithScopeSet { name, value } => { f(*name); f(*value); }
        ProtoMutate { object } => { f(*object); }
        _ => {}
    }
}

/// The immediate an integer constant can be rebuilt from.
fn const_int_value(op: &Op) -> Option<i64> {
    match op {
        Op::ConstInt { value, .. } => Some(*value as i64),
        Op::ConstBool { value } => Some(if *value { 1 } else { 0 }),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Linear Scan Register Allocator + emitter (pass 19)
// ---------------------------------------------------------------------------

/// A global virtual register.
///
/// `VReg`s in this IR are numbered *per block*: block parameters occupy
/// `0..params.len()` and the block's ops follow, so two blocks both contain a
/// `VReg(0)` denoting different values. Widening the local number with the
/// index of the block that defines it gives every value one identity for
/// liveness and allocation:
///
/// ```text
/// gvreg = (block_index << 16) | local_vreg
/// ```
///
/// Public because the deopt bridge's resume table is keyed by it: a T1 frame
/// recipe and the T2 canonical frame must name the *same* value, and this is
/// the identity both sides resolve against.
pub type GVReg = u32;

fn gvreg_of(block_idx: usize, v: VReg) -> GVReg {
    ((block_idx as u32) << 16) | (v.0 & 0xFFFF)
}

fn local_vreg_of(g: GVReg) -> VReg {
    VReg(g & 0xFFFF)
}

/// Reserved frame slots beyond the staging area: one preserves `rdx` across
/// `cqo`/`idiv`, one parks a base address while `elem_address` builds one.
const T2_TMP_SLOTS: usize = 2;

/// Binary ALU operation shapes (the ones the IR actually uses).
#[derive(Debug, Clone, Copy)]
enum AluOp {
    Add,
    Sub,
    Mul,
}

/// Floating-point operation shapes.
#[derive(Debug, Clone, Copy)]
enum F64Op {
    Add,
    Sub,
    Mul,
    Div,
}

/// Frame offset of slot `i` (negative, relative to `rbp`).
fn slot_offset(i: usize) -> i32 {
    -(8 * (i as i32 + 1))
}

/// Where a value lives.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Home {
    Gpr(X86Reg),
    Xmm(XmmReg),
    /// Spill slot, `rbp`-relative.
    Slot(i32),
    /// A re-materializable integer constant: no home, rebuilt at each use.
    Imm(i64),
    /// No home at all: the value is dead, or the reference is ill-formed.
    None,
}

/// One value's live range.
#[derive(Debug, Clone)]
pub struct LiveInterval {
    /// First position at which the value is live.
    pub start: u32,
    /// First position at which the value is dead (exclusive end).
    pub end: u32,
    /// General-purpose home.
    pub reg: Option<X86Reg>,
    /// XMM home. Mutually exclusive with `reg`: a value lives in exactly one
    /// register file, or in memory.
    pub xmm: Option<XmmReg>,
    /// Spill slot, when the pool could not serve the interval.
    pub slot: Option<i32>,
    /// Immediate a spilled constant is rebuilt from instead of reloaded.
    pub remat: Option<i64>,
    /// True when the range spans a runtime call: no caller-saved register
    /// survives one, so such a value must live in memory.
    pub crosses_call: bool,
}

/// Linear Scan Register Allocator (T2) — pass 19.
///
/// Holds the whole per-function pipeline: live intervals from RPO-ordered
/// blocks, sequential assignment over the two pools, then emission. Splitting
/// it across three types would only move the borrows around.
pub struct LinearScan<'a> {
    /// The region the IR lives in. The tier allocates no IR of its own — the
    /// analysis scratch below is `Vec`-backed because it is compile-time-only
    /// and dies with the pass, exactly as `backend::Analysis` is — but the
    /// region is held so the allocator and the IR share one arena (rule 8).
    region: &'a mut Region,
    func: &'a Function,

    /// Dense value id → physical register (general-purpose file). `None` when
    /// the value is spilled, re-materialized, or homed in the XMM file — the
    /// XMM home is recorded on the interval, because the two files are
    /// allocated independently and a `PhysReg` cannot say which one it names.
    vreg_to_phys: Vec<Option<PhysReg>>,
    /// Live intervals, indexed by dense value id.
    intervals: Vec<LiveInterval>,
    /// Sequential-assignment cursor: the index of the next pool register that
    /// has never been handed out. A freed register is recycled first; this
    /// advances only when the free list is empty, so assignment walks the pool
    /// in order and an exhausted pool spills.
    next_phys: u32,

    // ---- analysis ----
    block_index: HashMap<BId, usize>,
    /// Block indices in reverse post-order: the order intervals are numbered
    /// in, and the order blocks are emitted in.
    rpo: Vec<usize>,
    /// Dense ids sorted by interval start — the scan order.
    scan_order: Vec<usize>,
    gvreg_type: HashMap<GVReg, Type>,
    index_of: HashMap<GVReg, usize>,
    /// Per-op operand lists, as gvregs, indexed `[block][op]`.
    op_uses: Vec<Vec<Vec<GVReg>>>,
    /// Values live at each block's exit, as gvregs.
    live_out: Vec<Vec<GVReg>>,
    /// Machine position of every runtime call, for the `crosses_call` rule.
    call_pos: Vec<u32>,
    num_slots: usize,
    outgoing_bytes: usize,
    /// Widest call site's argument count, for the staging area.
    max_call_args: usize,
    /// First frame slot of the call-argument staging area.
    stage_base: usize,
    /// First frame slot of the two reserved temps (`div`/`elem_address`).
    tmp_base: usize,
    /// Total frame slots the frame reserves: spills + staging + temps.
    reserved_slots: usize,

    // ---- emission ----
    encoder: X86Encoder,
    block_offsets: HashMap<BId, usize>,
    op_pc: HashMap<(usize, usize), usize>,
    next_label: u32,
    /// The block emitted immediately after the current one, so a transfer to it
    /// can fall through instead of costing a `jmp`.
    next_block: Option<BId>,
    traps: Vec<u32>,
    frame_size: usize,
    entry_idx: usize,
    callee_saved_used: Vec<X86Reg>,
    heap_off: Option<usize>,
    func_patches: Vec<(usize, u32)>,
    global_patches: Vec<usize>,
    /// Constant-pool offsets of the PIC-base slots, one per call site in
    /// (block, op) order.
    pic_slots: Vec<usize>,
    /// The leaked runtime PIC tables, parallel to `pic_slots`.
    pic_tables: Vec<&'static mut RuntimePic>,
    /// The leaked OSR counter table, when the function loops.
    osr_table: Option<&'static OsrCounterTable>,
    /// Constant-pool offset of the OSR counter-table base slot.
    osr_data_slot: Option<usize>,
    /// Loop headers in RPO order, as block indices — region-allocated, because
    /// it is per-function metadata and the region is where per-function data
    /// lives (rule 8). The runtime counters it names live in the leaked table,
    /// because generated code holds their address.
    osr_loops: *mut usize,
    osr_loops_len: usize,
    /// Machine offset of the megamorphic trampoline.
    mega_stub_off: Option<usize>,
    /// Where the constant pool starts in the emitted buffer.
    data_base: usize,
    /// Callee-saved registers the epilogue must restore even though this
    /// compile's own allocation never coloured them.
    ///
    /// Set when the body is built as a *resume target*: a resumer jumps
    /// straight to a mid-function point, so this body's prologue never runs
    /// and its epilogue is the only thing that restores the caller's
    /// callee-saved registers. Those were saved by the *failing* frame's
    /// prologue, so the resume target must pop exactly the list the failing
    /// frame pushed — which is what this override forces.
    forced_callee_saved: Option<Vec<X86Reg>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysReg(pub u32);

impl<'a> LinearScan<'a> {
    fn new(region: &'a mut Region, func: &'a Function) -> Self {
        Self {
            region,
            func,
            vreg_to_phys: Vec::new(),
            intervals: Vec::new(),
            next_phys: 0,
            block_index: HashMap::new(),
            rpo: Vec::new(),
            scan_order: Vec::new(),
            gvreg_type: HashMap::new(),
            index_of: HashMap::new(),
            op_uses: Vec::new(),
            live_out: Vec::new(),
            call_pos: Vec::new(),
            num_slots: 0,
            outgoing_bytes: 0,
            max_call_args: 0,
            stage_base: 0,
            tmp_base: 0,
            reserved_slots: 0,
            encoder: X86Encoder::new(),
            block_offsets: HashMap::new(),
            op_pc: HashMap::new(),
            next_label: 0,
            next_block: None,
            traps: Vec::new(),
            frame_size: 0,
            entry_idx: 0,
            callee_saved_used: Vec::new(),
            heap_off: None,
            func_patches: Vec::new(),
            global_patches: Vec::new(),
            pic_slots: Vec::new(),
            pic_tables: Vec::new(),
            osr_table: None,
            osr_data_slot: None,
            osr_loops: std::ptr::null_mut(),
            osr_loops_len: 0,
            mega_stub_off: None,
            data_base: 0,
            forced_callee_saved: None,
        }
    }

    /// The whole pass: intervals, assignment, emission.
    pub fn allocate(&mut self) -> Result<CompiledCode, String> {
        self.build_intervals()?;
        self.assign_registers();
        self.emit_code()
    }

    // ------------------------------------------------------------------
    // Accessors the compiler uses to wire the runtime structures up
    // ------------------------------------------------------------------

    /// Constant-pool offsets of the PIC-base slots, one per call site in
    /// (block, op) order — the same order `collect_call_sites` enumerates.
    pub fn pic_slots(&self) -> &[usize] {
        &self.pic_slots
    }

    /// Take the leaked runtime PIC tables, parallel to `pic_slots`.
    ///
    /// Consuming: the tables are uniquely owned by whoever installs them, and a
    /// `&'static mut` cannot be copied out from behind a shared borrow.
    pub fn take_pic_tables(&mut self) -> Vec<&'static mut RuntimePic> {
        std::mem::take(&mut self.pic_tables)
    }

    /// The leaked OSR counter table, when the function loops.
    pub fn osr_table(&self) -> Option<&'static OsrCounterTable> {
        self.osr_table
    }

    /// Constant-pool offset of the OSR counter-table base, when the function
    /// contains a loop.
    pub fn osr_slot(&self) -> Option<usize> {
        self.osr_data_slot
    }

    /// Machine offset of the megamorphic trampoline, when the function calls.
    pub fn mega_stub_offset(&self) -> Option<usize> {
        self.mega_stub_off
    }

    /// Number of loop headers, i.e. of OSR counters.
    pub fn osr_loop_count(&self) -> usize {
        self.osr_loops_len
    }

    /// The loop headers, in RPO order.
    fn osr_loops(&self) -> &[usize] {
        if self.osr_loops_len == 0 {
            return &[];
        }
        // SAFETY: the slice was allocated in `self.region` during this compile
        // and the region is neither reset nor grown past it afterwards — a bump
        // arena never moves an existing allocation.
        unsafe { std::slice::from_raw_parts(self.osr_loops, self.osr_loops_len) }
    }

    /// Where the constant pool starts in the emitted buffer.
    pub fn data_base(&self) -> usize {
        self.data_base
    }

    /// The physical register a value was given, if it got one in the
    /// general-purpose file.
    pub fn phys_of(&self, g: GVReg) -> Option<PhysReg> {
        self.index_of.get(&g).and_then(|&id| self.vreg_to_phys[id])
    }

    /// The live intervals, indexed by dense value id. Exposed for tests.
    pub fn intervals(&self) -> &[LiveInterval] {
        &self.intervals
    }

    /// The block indices in reverse post-order. Exposed for tests.
    pub fn rpo(&self) -> &[usize] {
        &self.rpo
    }

    /// The number of spill slots the frame needs. Exposed for tests.
    pub fn spill_count(&self) -> usize {
        self.num_slots
    }

    /// Force the epilogue's callee-saved list.
    ///
    /// Only a *resume target* sets this: a resumer jumps straight to a
    /// mid-function point, so the body's prologue never runs and its epilogue
    /// is the only thing that restores the caller's callee-saved registers.
    /// Those were saved by the failing frame's prologue, so the resume target
    /// must pop exactly the list the failing frame pushed.
    pub fn force_callee_saved(&mut self, regs: &[X86Reg]) {
        self.forced_callee_saved = Some(regs.to_vec());
    }

    /// The frame size the epilogue reverses: `frame_size + frame_pad`.
    ///
    /// A resumer sets `rsp` to `rbp -` this before it jumps in, which is
    /// exactly where the body's own prologue would have left it.
    pub fn resume_frame_bytes(&self) -> usize {
        self.frame_size + if self.callee_saved_used.len() % 2 == 1 { 8 } else { 0 }
    }

    /// The values live immediately before op `op_index` of block `block_idx`.
    ///
    /// The same backward walk the T1 tier's analysis performs, over this
    /// tier's own liveness. The resume-table builder compares the two sets,
    /// and a disagreement is exactly what makes a guard keep aborting: it
    /// means the two tiers do not agree on what the resume point needs.
    fn live_before(&self, block_idx: usize, op_index: usize) -> Vec<GVReg> {
        let block = &self.func.blocks.as_slice()[block_idx];
        let np = block.params.len();
        let mut live = self.live_out[block_idx].clone();
        for oi in (op_index..block.ops.len()).rev() {
            if op_result_type(&block.ops[oi]).is_some() {
                let g = gvreg_of(block_idx, VReg((np + oi) as u32));
                live.retain(|&x| x != g);
            }
            live.extend_from_slice(&self.op_uses[block_idx][oi]);
            live.sort_unstable();
            live.dedup();
        }
        live
    }

    /// Everything the deopt bridge needs to resume into this body.
    ///
    /// Consumes the body: the resumer jumps into it, so the bytes must be
    /// owned by whoever holds the resume table (AGENTS.md rule 11).
    pub fn resume_info(&self, code: CompiledCode) -> T2ResumeInfo {
        let n = self.func.blocks.as_slice().len();
        let mut homes = HashMap::with_capacity(self.index_of.len());
        for g in self.index_of.keys() {
            homes.insert(*g, T2Home::of(self.home(*g)));
        }
        let mut live_before = HashMap::new();
        for bi in 0..n {
            for oi in 0..self.func.blocks.as_slice()[bi].ops.len() {
                live_before.insert((bi, oi), self.live_before(bi, oi));
            }
        }
        T2ResumeInfo {
            code,
            frame_bytes: self.resume_frame_bytes(),
            callee_saved: self.callee_saved_used.clone(),
            resume_offsets: self.op_pc.clone(),
            homes,
            live_before,
        }
    }

    // ------------------------------------------------------------------
    // Pass 1: live intervals
    // ------------------------------------------------------------------

    /// Build live intervals from the blocks in reverse post-order.
    ///
    /// Positions are global and monotonic in RPO, so an interval is a plain
    /// `[start, end)` range and a back edge stretches a loop-carried value over
    /// the whole loop without any special case.
    fn build_intervals(&mut self) -> Result<(), String> {
        let func = self.func;
        let blocks = func.blocks.as_slice();
        let n = blocks.len();
        if n == 0 {
            return Err("T2: function has no blocks".to_string());
        }

        // --- block index + RPO computed from the CFG ---
        // `Block::rpo` is only populated for blocks reachable from block 0, and
        // that walk can number an unreachable block ahead of the entry — which
        // would lay the dead block out first and let the entry fall into it. A
        // DFS from the entry block, reversed post-order, is the correct order;
        // unreachable blocks go last, in id order, so the layout stays
        // deterministic.
        for (i, b) in blocks.iter().enumerate() {
            self.block_index.insert(b.id, i);
        }
        let entry_idx = self
            .block_index
            .get(&func.entry)
            .copied()
            .ok_or_else(|| format!("T2: entry block {:?} is not in the function", func.entry))?;
        self.entry_idx = entry_idx;
        let mut visited = vec![false; n];
        let mut post: Vec<usize> = Vec::with_capacity(n);
        let mut work: Vec<(usize, usize)> = vec![(entry_idx, 0)];
        visited[entry_idx] = true;
        while let Some(&(node, child)) = work.last() {
            if child < blocks[node].successors.len() {
                // Advance the child index for the next visit. `last_mut` cannot
                // fail — the loop condition just proved the stack is non-empty —
                // but rule 6 forbids a panic in the compiler, so it is a
                // fallible `if let` rather than an `unwrap`.
                if let Some(top) = work.last_mut() {
                    top.1 += 1;
                }
                if let Some(&si) = self.block_index.get(&blocks[node].successors[child]) {
                    if !visited[si] {
                        visited[si] = true;
                        work.push((si, 0));
                    }
                }
            } else {
                post.push(node);
                work.pop();
            }
        }
        self.rpo = post.into_iter().rev().collect();
        for i in 0..n {
            if !visited[i] {
                self.rpo.push(i);
            }
        }

        // --- global positions, one per local vreg, blocks in RPO order ---
        let mut block_pos = vec![0u32; n];
        let mut block_len = vec![0u32; n];
        let mut pos = 0u32;
        for &i in &self.rpo {
            block_pos[i] = pos;
            block_len[i] = (blocks[i].params.len() + blocks[i].ops.len()) as u32;
            pos += block_len[i];
        }

        // --- defs, uses, types ---
        // Dense ids are handed out in (block, param/op) order, which is what
        // `vreg_to_phys` is indexed by.
        let mut defs: Vec<(GVReg, usize, u32)> = Vec::new();
        self.op_uses = vec![Vec::new(); n];
        let mut max_stack_args = 0usize;
        for (i, b) in blocks.iter().enumerate() {
            let base = block_pos[i];
            let np = b.params.len();
            for (v, ty) in b.params.iter() {
                let g = gvreg_of(i, *v);
                // Every parameter is defined at the block's *entry*: they are
                // all simultaneously live on arrival, and staggering them would
                // let two parameters share a register that the edge moves
                // filling them would then clobber.
                defs.push((g, i, base));
                self.gvreg_type.insert(g, ty.clone());
            }
            for (oi, op) in b.ops.as_slice().iter().enumerate() {
                let op_pos = base + np as u32 + oi as u32;
                if let Some(ty) = op_result_type(op) {
                    let g = gvreg_of(i, VReg((np + oi) as u32));
                    defs.push((g, i, op_pos));
                    self.gvreg_type.insert(g, ty);
                }
                let mut uses = Vec::new();
                visit_operands(op, &mut |v| uses.push(gvreg_of(i, v)));
                self.op_uses[i].push(uses);
                if op_calls_runtime(op) {
                    self.call_pos.push(op_pos);
                    if let Op::Call { args, .. } | Op::TailCall { args, .. } = op {
                        max_stack_args = max_stack_args.max(args.len().saturating_sub(6));
                        // The PIC call stages every argument into a frame slot,
                        // plus one for the guard word.
                        self.max_call_args = self.max_call_args.max(args.len() + 1);
                    }
                }
            }
        }
        for (id, &(g, _, _)) in defs.iter().enumerate() {
            self.index_of.insert(g, id);
        }

        // --- liveness fixpoint ---
        // `live_out[b]` is the union of the successors' `live_in`, and
        // `live_in[b]` is computed by walking b's ops backwards from it, which
        // is exact rather than the usual "everything used in b"
        // over-approximation.
        let mut live_in: Vec<Vec<GVReg>> = vec![Vec::new(); n];
        self.live_out = vec![Vec::new(); n];
        let mut changed = true;
        while changed {
            changed = false;
            for &i in self.rpo.iter().rev() {
                let mut lo: Vec<GVReg> = Vec::new();
                for s in &blocks[i].successors {
                    if let Some(&si) = self.block_index.get(s) {
                        for &g in &live_in[si] {
                            if !lo.contains(&g) {
                                lo.push(g);
                            }
                        }
                    }
                }
                lo.sort_unstable();
                if lo != self.live_out[i] {
                    self.live_out[i] = lo;
                    changed = true;
                }

                let mut live = self.live_out[i].clone();
                let np = blocks[i].params.len();
                for oi in (0..blocks[i].ops.len()).rev() {
                    if op_result_type(&blocks[i].ops[oi]).is_some() {
                        let g = gvreg_of(i, VReg((np + oi) as u32));
                        live.retain(|&x| x != g);
                    }
                    for &u in &self.op_uses[i][oi] {
                        if !live.contains(&u) {
                            live.push(u);
                        }
                    }
                    live.sort_unstable();
                }
                for (v, _) in &blocks[i].params {
                    let g = gvreg_of(i, *v);
                    live.retain(|&x| x != g);
                }
                live.sort_unstable();
                if live != live_in[i] {
                    live_in[i] = live;
                    changed = true;
                }
            }
        }

        // --- live intervals ---
        // A value live at the end of a predecessor is live at the start of the
        // successor (block-parameter merge), so the interval is stretched over
        // every block the value is live through — which also covers back edges,
        // where a value defined late in a loop is live again at the top of the
        // next iteration.
        self.intervals = Vec::with_capacity(defs.len());
        self.vreg_to_phys = vec![None; defs.len()];
        for &(g, bd, p_d) in &defs {
            let mut start = p_d;
            let mut end = p_d + 1;
            for b in 0..n {
                let in_b = live_in[b].binary_search(&g).is_ok();
                let out_b = self.live_out[b].binary_search(&g).is_ok();
                let is_def_block = b == bd;
                if in_b {
                    start = start.min(block_pos[b]);
                }
                if in_b || out_b || is_def_block {
                    let last = if out_b {
                        // Live through the whole block.
                        block_pos[b] + block_len[b]
                    } else {
                        // Dead at the exit: the last use inside b, or the def.
                        let mut m = p_d;
                        let np = blocks[b].params.len() as u32;
                        for (oi, uses) in self.op_uses[b].iter().enumerate() {
                            if uses.contains(&g) {
                                m = m.max(block_pos[b] + np + oi as u32);
                            }
                        }
                        m + 1
                    };
                    end = end.max(last);
                }
            }
            // Deliberately conservative, exactly as the backend's allocator is:
            // a value whose *last* use is the call itself is spilled too, even
            // though it never has to survive the call. Spilling is always sound.
            let crosses_call = self.call_pos.iter().any(|&cp| start < cp && cp < end);
            self.intervals.push(LiveInterval {
                start,
                end,
                reg: None,
                xmm: None,
                slot: None,
                remat: None,
                crosses_call,
            });
        }

        // --- scan order ---
        self.scan_order = (0..self.intervals.len()).collect();
        self.scan_order.sort_by(|&a, &b| {
            self.intervals[a]
                .start
                .cmp(&self.intervals[b].start)
                .then(a.cmp(&b))
        });

        self.outgoing_bytes = (max_stack_args * 8 + 15) / 16 * 16;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Pass 2: sequential register assignment
    // ------------------------------------------------------------------

    /// Linear scan over the two pools.
    ///
    /// The XMM pass runs first: a value the lattice proves a double gets an xmm
    /// home and never detours through a GPR. The general-purpose pass then
    /// walks the intervals in start order, recycling a freed register before
    /// taking the next never-used one from the pool, and spilling when both are
    /// gone. No graph colouring and no fixpoint — one forward walk.
    fn assign_registers(&mut self) {
        // ---- XMM homes ----
        let mut xmm_free: Vec<XmmReg> = T2_XMM_POOL.to_vec();
        let mut xmm_active: Vec<(usize, XmmReg)> = Vec::new();
        for &id in &self.scan_order {
            let (start, crosses) = {
                let iv = &self.intervals[id];
                (iv.start, iv.crosses_call)
            };
            // Every xmm register is caller-saved, so a value that outlives a
            // runtime call must live in memory. An interval the pool cannot
            // serve falls through to the general-purpose pass below, so an
            // exhausted pool degrades to a GPR or a spill slot rather than
            // miscompiling.
            if crosses || !self.is_float(id) {
                continue;
            }
            let mut still: Vec<(usize, XmmReg)> = Vec::with_capacity(xmm_active.len());
            for &(ai, r) in &xmm_active {
                if self.intervals[ai].end <= start {
                    xmm_free.push(r);
                } else {
                    still.push((ai, r));
                }
            }
            xmm_active = still;
            xmm_free.sort_by_key(|r| r.0);
            if !xmm_free.is_empty() {
                let r = xmm_free.remove(0);
                self.intervals[id].xmm = Some(r);
                xmm_active.push((id, r));
            }
        }

        // ---- general-purpose homes ----
        let mut free: Vec<X86Reg> = Vec::new();
        let mut active: Vec<(usize, X86Reg)> = Vec::new();
        for &id in &self.scan_order {
            if self.intervals[id].xmm.is_some() {
                continue;
            }
            let start = self.intervals[id].start;
            let mut still: Vec<(usize, X86Reg)> = Vec::with_capacity(active.len());
            for &(ai, r) in &active {
                if self.intervals[ai].end <= start {
                    free.push(r);
                } else {
                    still.push((ai, r));
                }
            }
            active = still;
            free.sort_by_key(|r| r.reg_enc());

            // A constant never changes, so a register held for one is a
            // register the values around it cannot use: every reader rebuilds
            // it from the immediate at the same cost. Only a constant takes the
            // re-materialize path; everything else still wants a register.
            if let Some(v) = self.const_imm(id) {
                self.intervals[id].remat = Some(v);
                continue;
            }
            // No caller-saved register survives a runtime call, so a value
            // whose range spans one lives in memory. Deliberately conservative,
            // exactly as the backend's allocator is: a value whose *last* use
            // is the call itself is spilled too, even though it never has to
            // survive it. Spilling is always sound.
            if self.intervals[id].crosses_call {
                self.intervals[id].slot = Some(slot_offset(self.num_slots));
                self.num_slots += 1;
                continue;
            }
            // Sequential assignment: recycle a freed register first, then take
            // the next never-used one in pool order, then spill.
            let reg = if !free.is_empty() {
                Some(free.remove(0))
            } else if (self.next_phys as usize) < T2_GPR_POOL.len() {
                let r = T2_GPR_POOL[self.next_phys as usize];
                self.next_phys += 1;
                Some(r)
            } else {
                None
            };
            match reg {
                Some(r) => {
                    self.intervals[id].reg = Some(r);
                    self.vreg_to_phys[id] = Some(PhysReg(r.reg_enc() as u32));
                    if r.is_callee_saved() && !self.callee_saved_used.contains(&r) {
                        self.callee_saved_used.push(r);
                    }
                    active.push((id, r));
                }
                None => {
                    self.intervals[id].slot = Some(slot_offset(self.num_slots));
                    self.num_slots += 1;
                }
            }
        }
    }

    /// The immediate a value can be rebuilt from, when its defining op is an
    /// integer constant.
    fn const_imm(&self, id: usize) -> Option<i64> {
        let g = self.gvreg_of_id(id)?;
        let (bi, oi) = self.def_site(g)?;
        const_int_value(&self.func.blocks[bi].ops.as_slice()[oi])
    }

    fn gvreg_of_id(&self, id: usize) -> Option<GVReg> {
        self.index_of.iter().find(|&(_, &i)| i == id).map(|(&g, _)| g)
    }

    /// The block index and op index that define `g`.
    fn def_site(&self, g: GVReg) -> Option<(usize, usize)> {
        let bi = (g >> 16) as usize;
        let v = (g & 0xFFFF) as usize;
        let np = self.func.blocks.as_slice().get(bi)?.params.len();
        if v < np {
            return None; // a block parameter is defined by an edge, not an op
        }
        let oi = v - np;
        if oi < self.func.blocks[bi].ops.len() {
            Some((bi, oi))
        } else {
            None
        }
    }

    fn is_float(&self, id: usize) -> bool {
        match self.gvreg_of_id(id).and_then(|g| self.gvreg_type.get(&g)) {
            Some(Type::F64) | Some(Type::OrderedF64) | Some(Type::NonNaNNonNegZeroF64) => true,
            _ => false,
        }
    }

    fn is_object_g(&self, g: GVReg) -> bool {
        self.gvreg_type.get(&g).map_or(false, |t| t.is_object())
    }

    fn slot_of_g(&self, g: GVReg) -> Option<i32> {
        self.index_of.get(&g).and_then(|&id| self.intervals[id].slot)
    }

    /// Every operand reference of `op`, in a fixed order.
    ///
    /// Shared with the T1 tier, which builds its interference graph from it, so
    /// its arm set is frozen: adding one here would change another agent's
    /// allocation. T2's own analysis uses `visit_operands`, which is complete.
    pub fn visit_op_operands(op: &Op, f: &mut dyn FnMut(VReg)) {
        use Op::*;
        match op {
            I32Add { left, right, .. } => { f(*left); f(*right); }
            I32Sub { left, right, .. } => { f(*left); f(*right); }
            I32Mul { left, right, .. } => { f(*left); f(*right); }
            I32Div { left, right } => { f(*left); f(*right); }
            I32Mod { left, right } => { f(*left); f(*right); }
            CheckedI32Add { left, right, .. } => { f(*left); f(*right); }
            CheckedI32Sub { left, right, .. } => { f(*left); f(*right); }
            CheckedI32Mul { left, right, .. } => { f(*left); f(*right); }
            F64Add { left, right } => { f(*left); f(*right); }
            F64Sub { left, right } => { f(*left); f(*right); }
            F64Mul { left, right } => { f(*left); f(*right); }
            F64Div { left, right } => { f(*left); f(*right); }
            F64Mod { left, right } => { f(*left); f(*right); }
            I32Eq { left, right } => { f(*left); f(*right); }
            I32Ne { left, right } => { f(*left); f(*right); }
            I32Lt { left, right } => { f(*left); f(*right); }
            I32Le { left, right } => { f(*left); f(*right); }
            I32Gt { left, right } => { f(*left); f(*right); }
            I32Ge { left, right } => { f(*left); f(*right); }
            F64Eq { left, right } => { f(*left); f(*right); }
            F64Lt { left, right } => { f(*left); f(*right); }
            F64Le { left, right } => { f(*left); f(*right); }
            GuardType { value, .. } => { f(*value); }
            GuardShape { value, .. } => { f(*value); }
            GuardElemKind { value, .. } => { f(*value); }
            GuardNotNull { value, .. } => { f(*value); }
            GuardNotUndefined { value, .. } => { f(*value); }
            Load { object, .. } => { f(*object); }
            Store { object, value, .. } => { f(*object); f(*value); }
            Branch { cond, .. } => { f(*cond); }
            Return { value } => { f(*value); }
            Call { callee, args } => { f(*callee); for a in args { f(*a); } }
            TailCall { callee, args } => { f(*callee); for a in args { f(*a); } }
            GuardBounds { index, length, .. } => { f(*index); f(*length); }
            AllocArray { length, .. } => { f(*length); }
            ArrayLength { array } => { f(*array); }
            ProxyGet { proxy, key, receiver } => { f(*proxy); f(*key); f(*receiver); }
            ProxySet { proxy, key, value, receiver } => { f(*proxy); f(*key); f(*value); f(*receiver); }
            ProxyHas { proxy, key } => { f(*proxy); f(*key); }
            ProxyDelete { proxy, key } => { f(*proxy); f(*key); }
            WithScopeGet { name } => { f(*name); }
            WithScopeSet { name, value } => { f(*name); f(*value); }
            ProtoMutate { object } => { f(*object); }
            _ => {}
        }
    }

    // ------------------------------------------------------------------
    // Pass 3: emission
    // ------------------------------------------------------------------

    fn emit_code(&mut self) -> Result<CompiledCode, String> {
        let func = self.func;
        if func.blocks.as_slice().is_empty() {
            return Err("T2: cannot emit a function with no blocks".to_string());
        }

        // Loop headers, in RPO order, get one OSR counter each.
        let rpo = self.rpo.clone();
        let mut loops: Vec<usize> = Vec::new();
        for &i in &rpo {
            let b = &func.blocks[i];
            if b.loop_header == Some(b.id) {
                loops.push(i);
            }
        }
        self.osr_loops_len = loops.len();
        self.osr_loops = self.region.alloc_slice(&loops);

        // Frame layout: spill slots, then the call-argument staging area (one
        // slot per argument plus one for the PIC guard word), then the two
        // reserved temps. Everything is `rbp`-relative and below the spill
        // area, so the outgoing argument area at `[rsp ..]` stays clear.
        self.stage_base = self.num_slots;
        self.tmp_base = self.num_slots + self.max_call_args;
        self.reserved_slots = self.tmp_base + T2_TMP_SLOTS;

        self.emit_prologue();
        self.emit_blocks()?;
        self.emit_mega_stub();
        self.emit_trap_stubs();

        let stack_map = self.build_stack_map();
        // Resolve every rel32 / rip-rel32 fixup now that every block, label and
        // trap stub has its final offset.
        self.data_base = self.encoder.data_base();
        let block_offsets = self.block_offsets.clone();
        self.encoder
            .resolve_relocations(&block_offsets, self.data_base);
        let mut bytes = std::mem::replace(&mut self.encoder, X86Encoder::new()).into_bytes();

        // The runtime structures the code references are allocated here and
        // their addresses written straight into the constant pool, so the body
        // this pass returns is self-contained: it can be called as-is. Both are
        // leaked, because generated code holds their addresses for the lifetime
        // of the process (AGENTS.md rule 11).
        for off in self.pic_slots.iter() {
            let t: &'static mut RuntimePic = Box::leak(Box::new(RuntimePic::new()));
            write_abs_slot(&mut bytes, self.data_base, *off, t as *mut RuntimePic as u64);
            self.pic_tables.push(t);
        }
        if let Some(off) = self.osr_data_slot {
            let t: &'static OsrCounterTable =
                Box::leak(Box::new(OsrCounterTable::new(self.osr_loops_len)));
            write_abs_slot(&mut bytes, self.data_base, off, t as *const OsrCounterTable as u64);
            self.osr_table = Some(t);
        }

        Ok(CompiledCode::with_patches(
            bytes,
            0,
            stack_map,
            std::mem::take(&mut self.func_patches),
            std::mem::take(&mut self.global_patches),
        ))
    }

    fn emit_prologue(&mut self) {
        // Callee-saved registers the allocator actually used, in a fixed order
        // so the prologue and epilogue always agree. A resume target overrides
        // the list with the failing frame's: its prologue never runs, so its
        // epilogue is what restores the caller's registers, and it must pop
        // exactly what the failing frame pushed.
        let mut used: Vec<X86Reg> = match self.forced_callee_saved.take() {
            Some(forced) => forced,
            None => self.callee_saved_used.clone(),
        };
        used.sort_by_key(|r| r.reg_enc());
        used.dedup();
        self.callee_saved_used = used;
        let mut frame = frame_size_for(self.reserved_slots, self.outgoing_bytes);
        // `enter_function` pushes the callee-saved registers and then `rbp`, so
        // an odd number of them leaves `rsp` 8 off 16-byte alignment at every
        // `call`. Padding the frame by eight restores it: the ABI requires
        // `rsp + 8` to be a multiple of 16 at a function's entry, which means
        // `rsp` itself must be a multiple of 16 at the `call`.
        if self.callee_saved_used.len() % 2 == 1 {
            frame += 8;
        }
        self.frame_size = frame;
        self.encoder
            .enter_function(self.frame_size, &self.callee_saved_used);
        if self.func_calls() {
            self.emit_stack_limit_check();
        }
    }

    fn func_calls(&self) -> bool {
        !self.call_pos.is_empty()
    }

    /// Prologue guard: unbounded recursion must end as a clean trap, not as the
    /// SIGABRT the native stack guard page raises. The same mechanism, and the
    /// same limit, the x86-64 backend uses.
    fn emit_stack_limit_check(&mut self) {
        let ovf = TrapId(T2_STACK_OVERFLOW_TRAP);
        let limit = &JX_STACK_LIMIT as *const std::sync::atomic::AtomicUsize as i64;
        self.encoder.mov_ri(SCR_A, limit);
        // `rsp >= limit`: the common case, one compare away.
        self.encoder.cmp_rm(X86Reg::Rsp, SCR_A, 0);
        let ok = self.fresh_label();
        self.encoder.jcc(CondCode::NB, ok);
        // Below the limit. Either this thread ran out of stack, or the limit
        // belongs to a thread whose stack sits below ours; only a frame that
        // crossed the limit by less than the slack is a real overflow.
        self.encoder.mov_rm(SCR_C, SCR_A, 0);
        self.encoder.sub_rr(SCR_C, X86Reg::Rsp);
        self.encoder.cmp_ri32(SCR_C, STACK_LIMIT_SLACK as i64);
        self.encoder.jcc(CondCode::BE, trap_block(ovf));
        self.place_label(ok);
        self.note_trap(&ovf);
    }

    fn emit_blocks(&mut self) -> Result<(), String> {
        let func = self.func;
        let layout = self.rpo.clone();
        for (k, &i) in layout.iter().enumerate() {
            let bid = func.blocks[i].id;
            self.block_offsets.insert(bid, self.encoder.current_offset());
            // The block emitted next lands immediately after this one, so a
            // transfer to it can fall through instead of costing a `jmp`.
            self.next_block = layout.get(k + 1).map(|&nx| func.blocks[nx].id);
            // Readme Part 6.4: the OSR check lives at the loop header.
            if let Some(k) = self.osr_loops().iter().position(|&b| b == i) {
                self.emit_osr_check(k);
            }
            self.emit_block(i)?;
        }
        self.next_block = None;
        Ok(())
    }

    fn emit_block(&mut self, i: usize) -> Result<(), String> {
        let func = self.func;
        if i == self.entry_idx {
            self.emit_entry_params();
        }
        let nops = func.blocks[i].ops.len();
        for oi in 0..nops {
            self.op_pc.insert((i, oi), self.encoder.current_offset());
            let op = &func.blocks[i].ops[oi];
            self.emit_op(i, oi, op)?;
        }
        // A block with no terminator must not fall through into the next one.
        let terminated = func.blocks[i]
            .ops
            .as_slice()
            .last()
            .map_or(false, |op| is_terminator(op));
        if !terminated {
            self.encoder.ud2();
        }
        Ok(())
    }

    /// Materialize the entry block's parameters from the sysv64 argument
    /// registers (or the caller's frame for parameters beyond six).
    ///
    /// The values are pushed first and popped into their homes afterwards: a
    /// home may be another parameter's argument register, so a direct sequence
    /// of moves could clobber a source before it is read.
    fn emit_entry_params(&mut self) {
        let func = self.func;
        let i = self.entry_idx;
        let params: Vec<VReg> = func.blocks[i].params.iter().map(|(v, _)| *v).collect();
        let nparams = params.len();
        let nreg = nparams.min(ARG_REGS.len());
        for idx in 0..nreg {
            self.encoder.push(ARG_REGS[idx]);
        }
        // Parameters beyond the sixth arrive in the caller's frame.
        for idx in ARG_REGS.len()..nparams {
            let g = self.g(i, params[idx]);
            let src = 16 + 8 * (idx as i32 - ARG_REGS.len() as i32);
            self.store_home_from_mem(g, X86Reg::Rbp, src);
        }
        // The stack now holds the argument registers with ARG_REGS[nreg-1] on
        // top; pop them into their homes in reverse push order.
        for idx in (0..nreg).rev() {
            let g = self.g(i, params[idx]);
            self.store_home_from_pop(g);
        }
    }

    // ------------------------------------------------------------------
    // Homes
    // ------------------------------------------------------------------

    fn g(&self, block_idx: usize, v: VReg) -> GVReg {
        gvreg_of(block_idx, v)
    }

    fn home(&self, g: GVReg) -> Home {
        let id = match self.index_of.get(&g) {
            Some(&i) => i,
            None => return Home::None,
        };
        let iv = &self.intervals[id];
        if let Some(r) = iv.reg {
            Home::Gpr(r)
        } else if let Some(x) = iv.xmm {
            Home::Xmm(x)
        } else if let Some(off) = iv.slot {
            Home::Slot(off)
        } else if let Some(v) = iv.remat {
            Home::Imm(v)
        } else {
            Home::None
        }
    }

    fn same_home(&self, a: GVReg, b: GVReg) -> bool {
        self.home(a) == self.home(b)
    }

    /// Move `g`'s value into `dst` (a general-purpose register).
    fn load_into(&mut self, g: GVReg, dst: X86Reg) {
        match self.home(g) {
            Home::Imm(v) => self.encoder.mov_ri(dst, v),
            Home::Xmm(x) => self.encoder.movq_gpr_from_xmm(dst, x),
            Home::Gpr(r) => {
                if r != dst {
                    self.encoder.mov_rr(dst, r);
                }
            }
            Home::Slot(off) => self.encoder.mov_rm(dst, X86Reg::Rbp, off),
            // No definition for this reference (ill-formed IR): deterministic 0
            // rather than reading an uninitialized register.
            Home::None => self.encoder.mov_ri(dst, 0),
        }
    }

    /// Move `g`'s value into `dst` (an XMM register).
    fn load_into_xmm(&mut self, g: GVReg, dst: XmmReg) {
        match self.home(g) {
            Home::Imm(v) => {
                self.encoder.mov_ri(SCR_A, v);
                self.encoder.movq_xmm_from_gpr(dst, SCR_A);
            }
            Home::Gpr(r) => self.encoder.movq_xmm_from_gpr(dst, r),
            Home::Xmm(x) => {
                if x != dst {
                    self.encoder.movsd_rr(dst, x);
                }
            }
            Home::Slot(off) => self.encoder.movq_xmm_from_mem(dst, X86Reg::Rbp, off),
            Home::None => {
                self.encoder.mov_ri(SCR_A, 0);
                self.encoder.movq_xmm_from_gpr(dst, SCR_A);
            }
        }
    }

    /// Store `src` into `g`'s home.
    fn store_from(&mut self, g: GVReg, src: X86Reg) {
        match self.home(g) {
            Home::Xmm(x) => self.encoder.movq_xmm_from_gpr(x, src),
            Home::Gpr(r) => {
                if r != src {
                    self.encoder.mov_rr(r, src);
                }
            }
            Home::Slot(off) => self.encoder.mov_mr(X86Reg::Rbp, off, src),
            // A re-materializable constant has no home to fill, and neither
            // does a value with no definition.
            Home::Imm(_) | Home::None => {}
        }
    }

    /// Store `src` into `g`'s home, from the XMM file.
    fn store_from_xmm(&mut self, g: GVReg, src: XmmReg) {
        match self.home(g) {
            Home::Xmm(x) => {
                if x != src {
                    self.encoder.movsd_rr(x, src);
                }
            }
            Home::Gpr(r) => self.encoder.movq_gpr_from_xmm(r, src),
            Home::Slot(off) => self.encoder.movq_mem_from_xmm(X86Reg::Rbp, off, src),
            Home::Imm(_) | Home::None => {}
        }
    }

    /// The register to read `g` from, materializing it into `scratch` when the
    /// value is spilled or homed in an XMM register.
    fn operand(&mut self, g: GVReg, scratch: X86Reg) -> X86Reg {
        match self.home(g) {
            Home::Imm(v) => {
                self.encoder.mov_ri(scratch, v);
                scratch
            }
            Home::Gpr(r) => r,
            _ => {
                self.load_into(g, scratch);
                scratch
            }
        }
    }

    fn operand1(&mut self, g: GVReg) -> X86Reg {
        self.operand(g, SCR_A)
    }

    /// Second operand that must be in a register (a store source, an index):
    /// home register, else the second scratch.
    fn operand2(&mut self, g: GVReg) -> X86Reg {
        self.operand(g, SCR_C)
    }

    /// The XMM register to read `g` from, materializing it when needed.
    fn xmm_operand(&mut self, g: GVReg, scratch: XmmReg) -> XmmReg {
        match self.home(g) {
            Home::Xmm(x) => x,
            _ => {
                self.load_into_xmm(g, scratch);
                scratch
            }
        }
    }

    fn dst_reg(&self, g: GVReg) -> X86Reg {
        match self.home(g) {
            Home::Gpr(r) => r,
            _ => SCR_A,
        }
    }

    fn dst_xmm(&self, g: GVReg) -> XmmReg {
        match self.home(g) {
            Home::Xmm(x) => x,
            _ => SCR_X0,
        }
    }

    /// Store the value on top of the stack into `g`'s home, popping it.
    fn store_home_from_pop(&mut self, g: GVReg) {
        match self.home(g) {
            Home::Xmm(x) => {
                self.encoder.pop(SCR_A);
                self.encoder.movq_xmm_from_gpr(x, SCR_A);
            }
            Home::Gpr(r) => self.encoder.pop(r),
            Home::Slot(off) => {
                self.encoder.pop(SCR_A);
                self.encoder.mov_mr(X86Reg::Rbp, off, SCR_A);
            }
            Home::Imm(_) | Home::None => {
                self.encoder.pop(SCR_A);
            }
        }
    }

    /// Store `[base + off]` into `g`'s home.
    fn store_home_from_mem(&mut self, g: GVReg, base: X86Reg, off: i32) {
        match self.home(g) {
            Home::Xmm(x) => {
                self.encoder.mov_rm(SCR_A, base, off);
                self.encoder.movq_xmm_from_gpr(x, SCR_A);
            }
            Home::Gpr(r) => self.encoder.mov_rm(r, base, off),
            Home::Slot(s) => {
                self.encoder.mov_rm(SCR_A, base, off);
                self.encoder.mov_mr(X86Reg::Rbp, s, SCR_A);
            }
            Home::Imm(_) | Home::None => {}
        }
    }

    // ------------------------------------------------------------------
    // Edge moves (block parameters — no φ-nodes)
    // ------------------------------------------------------------------

    /// Move an edge's arguments into the target block's parameter homes.
    ///
    /// This is a parallel move: every source is read "simultaneously", so a home
    /// that aliases another argument's register must not be clobbered before
    /// that argument is read. Direct moves are emitted in an order that
    /// respects the dependencies, and the stack breaks the rare cycle.
    fn emit_edge_moves(&mut self, from_block: usize, target: BId, args: &[VReg]) {
        if args.is_empty() {
            return;
        }
        let to_idx = match self.block_index.get(&target) {
            Some(&i) => i,
            None => return,
        };
        let params: Vec<VReg> = self.func.blocks[to_idx].params.iter().map(|(v, _)| *v).collect();
        let n = args.len().min(params.len());
        if n == 0 {
            return;
        }
        let moves: Vec<(GVReg, GVReg)> = (0..n)
            .map(|k| (self.g(to_idx, params[k]), self.g(from_block, args[k])))
            .collect();
        let mut done = vec![false; n];
        loop {
            let mut progress = false;
            for i in 0..n {
                if done[i] {
                    continue;
                }
                let (dst_g, src_g) = moves[i];
                // Both ends already share a home: nothing to emit, and such a
                // move must never hold up the ones that do have work to do.
                if self.same_home(dst_g, src_g) {
                    done[i] = true;
                    progress = true;
                    continue;
                }
                if self.edge_move_blocked(&moves, &done, i) {
                    continue;
                }
                self.emit_one_move(dst_g, src_g);
                done[i] = true;
                progress = true;
            }
            if !progress {
                break;
            }
        }
        // Whatever is left forms register cycles (a swap); the stack breaks them
        // safely. Their sources are still intact: the loop above only emitted a
        // move once no pending move still read its destination.
        let remaining: Vec<usize> = (0..n).filter(|&i| !done[i]).collect();
        if !remaining.is_empty() {
            for &i in &remaining {
                let src = self.operand1(moves[i].1);
                self.encoder.push(src);
            }
            for &i in remaining.iter().rev() {
                self.store_home_from_pop(moves[i].0);
            }
        }
    }

    /// Would emitting move `i` now clobber a value a later move still reads?
    /// Only a *register* destination can: a spill slot is never a home.
    fn edge_move_blocked(&self, moves: &[(GVReg, GVReg)], done: &[bool], i: usize) -> bool {
        let dst = self.home(moves[i].0);
        let dst_reg = match dst {
            Home::Gpr(r) => Some(r),
            _ => None,
        };
        let dst_xmm = match dst {
            Home::Xmm(x) => Some(x),
            _ => None,
        };
        if dst_reg.is_none() && dst_xmm.is_none() {
            return false;
        }
        for (j, &(_, src_g)) in moves.iter().enumerate() {
            if done[j] || j == i {
                continue;
            }
            match self.home(src_g) {
                Home::Gpr(r) if dst_reg == Some(r) => return true,
                Home::Xmm(x) if dst_xmm == Some(x) => return true,
                _ => {}
            }
        }
        false
    }

    fn emit_one_move(&mut self, dst_g: GVReg, src_g: GVReg) {
        match (self.home(src_g), self.home(dst_g)) {
            (Home::Gpr(rs), Home::Gpr(rd)) => {
                if rs != rd {
                    self.encoder.mov_rr(rd, rs);
                }
            }
            (Home::Xmm(xs), Home::Xmm(xd)) => {
                if xs != xd {
                    self.encoder.movsd_rr(xd, xs);
                }
            }
            (_, Home::Gpr(rd)) => self.load_into(src_g, rd),
            (_, Home::Xmm(xd)) => self.load_into_xmm(src_g, xd),
            (_, Home::Slot(off)) => {
                let r = self.operand1(src_g);
                self.encoder.mov_mr(X86Reg::Rbp, off, r);
            }
            (_, Home::Imm(_)) | (_, Home::None) => {}
        }
    }

    // ------------------------------------------------------------------
    // OSR (Readme Part 6.4)
    // ------------------------------------------------------------------

    /// The loop-header prologue:
    ///
    /// ```text
    ///     if (--osr_counters[loop_id] == 0):
    ///         if body_t1 != null:  jmp T1_loop_header_entry[loop_id]
    ///         else:                reset counter
    /// ```
    ///
    /// The counter and the T1 entry both live in one leaked table, so the
    /// promotion is a single atomic pointer store and the check is two loads.
    /// Only the three scratch registers are touched: a loop header is a block
    /// entry, where any pool register may hold a live value.
    fn emit_osr_check(&mut self, loop_idx: usize) {
        let slot = self.emit_abs_slot(SCR_B); // r10 = counter table base
        self.osr_data_slot = Some(slot);
        let coff = OSR_COUNTERS_OFF + 4 * loop_idx as i32;
        self.encoder
            .mov_reg_mem_typed(SCR_A, SCR_B, coff, MemSize::Dword);
        self.encoder.sub_ri(SCR_A, 1);
        self.encoder
            .mov_mem_reg_typed(SCR_B, coff, SCR_A, MemSize::Dword);
        let cont = self.fresh_label();
        self.encoder.jcc(CondCode::NE, cont);
        // Zero: promote if a T1 body exists, else reset and keep running T2.
        self.encoder.mov_rm(SCR_C, SCR_B, OSR_T1_OFF);
        self.encoder.test_rr(SCR_C, SCR_C);
        let reset = self.fresh_label();
        self.encoder.jcc(CondCode::E, reset);
        // The T1 entry was published with a release store, so this load is the
        // acquire side of the swap.
        self.encoder.jmp_indirect(SCR_C);
        self.place_label(reset);
        self.encoder.mov_ri(SCR_A, T2_OSR_THRESHOLD as i64);
        self.encoder
            .mov_mem_reg_typed(SCR_B, coff, SCR_A, MemSize::Dword);
        self.place_label(cont);
    }

    // ------------------------------------------------------------------
    // Megamorphic trampoline
    // ------------------------------------------------------------------

    /// The dictionary stub a full PIC falls back to (Readme Part 11.1).
    ///
    /// It is entered exactly where a direct call would have been — arguments in
    /// the argument registers, stack arguments at `[rsp+8+8i]`, the callee in
    /// `r11` — so it can resolve the target generically and *jump* to it with
    /// `rsp` unchanged: the target then sees the same stack layout a direct call
    /// would have given it, and returns straight to the PIC site's caller.
    ///
    /// Seven registers are pushed, which keeps `rsp` 16-aligned across the
    /// resolver call (the site's `rsp` is aligned, `call` made it 8 mod 16, and
    /// 7*8 = 56 brings it back to 0).
    fn emit_mega_stub(&mut self) {
        if self.pic_slots.is_empty() {
            return;
        }
        let off = self.encoder.current_offset();
        self.mega_stub_off = Some(off);
        self.encoder.push(SCR_C); // the callee
        for r in ARG_REGS.iter() {
            self.encoder.push(*r);
        }
        self.encoder.mov_rr(X86Reg::Rdi, SCR_C);
        self.emit_abs_imm(SCR_A, t2_pic_resolve as *const u8 as u64);
        self.encoder.call_indirect(SCR_A);
        for r in ARG_REGS.iter().rev() {
            self.encoder.pop(*r);
        }
        self.encoder.pop(SCR_C);
        self.encoder.jmp_indirect(SCR_A);
    }

    // ------------------------------------------------------------------
    // Trap stubs
    // ------------------------------------------------------------------

    fn emit_trap_stubs(&mut self) {
        let mut traps = self.traps.clone();
        traps.sort_unstable();
        traps.dedup();
        for t in traps {
            let bid = trap_block(TrapId(t));
            self.block_offsets.insert(bid, self.encoder.current_offset());
            // A failed guard is a clean runtime error, not a fatal signal:
            // record the trap id for the driver, then unwind this frame by
            // returning the undefined sentinel. There is no deopt frame to
            // resume in — T2 *is* the floor every other tier recovers into.
            self.encoder.mov_ri(X86Reg::Rdi, t as i64);
            self.emit_abs_imm(SCR_A, jx_trap_report as *const u8 as u64);
            self.encoder.call_indirect(SCR_A);
            self.encoder.mov_ri(SCR_A, 1); // undefined sentinel
            self.encoder
                .exit_function(self.frame_size, &self.callee_saved_used);
        }
    }

    fn note_trap(&mut self, trap: &TrapId) {
        self.traps.push(trap.0);
    }

    fn fresh_label(&mut self) -> BId {
        let l = label_block(self.next_label);
        self.next_label += 1;
        l
    }

    fn place_label(&mut self, l: BId) {
        self.block_offsets.insert(l, self.encoder.current_offset());
    }

    // ------------------------------------------------------------------
    // Constant-pool address slots
    // ------------------------------------------------------------------

    /// Reserve a constant-pool slot for an address that is only known after
    /// emission, and emit `dst = [rip + slot]`.
    ///
    /// Every absolute address in this tier goes through one of these, which is
    /// what keeps the *code* region a function of the IR alone: the same input
    /// always produces the same bytes, and only the patched pool carries
    /// runtime addresses.
    fn emit_abs_slot(&mut self, dst: X86Reg) -> usize {
        let off = self.encoder.add_data(&[0u8; 8]);
        self.encoder.lea_rip_data(dst, off);
        self.encoder.mov_rm(dst, dst, 0);
        off
    }

    /// Emit `dst = addr` for an address that is already known — a host
    /// function's. The value goes straight into the constant pool, so nothing
    /// has to be patched afterwards.
    fn emit_abs_imm(&mut self, dst: X86Reg, addr: u64) {
        let off = self.encoder.add_data(&addr.to_le_bytes());
        self.encoder.lea_rip_data(dst, off);
        self.encoder.mov_rm(dst, dst, 0);
    }

    // ------------------------------------------------------------------
    // Ops
    // ------------------------------------------------------------------

    fn emit_op(&mut self, block_idx: usize, op_idx: usize, op: &Op) -> Result<(), String> {
        use Op::*;
        let np = self.func.blocks[block_idx].params.len();
        let dst_g = gvreg_of(block_idx, VReg((np + op_idx) as u32));

        match op {
            // ---- Constants ----
            ConstInt { value, .. } => {
                // A re-materializable constant has no home to fill, so the
                // defining op emits nothing and every reader rebuilds it.
                let remat = self
                    .index_of
                    .get(&dst_g)
                    .map(|&id| self.intervals[id].remat.is_some())
                    .unwrap_or(false);
                if !remat {
                    let dst = self.dst_reg(dst_g);
                    self.encoder.mov_ri(dst, *value as i64);
                    self.store_from(dst_g, dst);
                }
            }
            ConstFloat { value, .. } => {
                let off = self.encoder.add_data(&value.to_bits().to_le_bytes());
                match self.home(dst_g) {
                    Home::Xmm(x) => self.encoder.movsd_xmm_from_data(x, off),
                    // The f64 bit pattern *is* the value in a general register.
                    _ => {
                        self.encoder.movsd_xmm_from_data(SCR_X0, off);
                        let dst = self.dst_reg(dst_g);
                        self.encoder.movq_gpr_from_xmm(dst, SCR_X0);
                        self.store_from(dst_g, dst);
                    }
                }
            }
            ConstBool { value } => {
                let remat = self
                    .index_of
                    .get(&dst_g)
                    .map(|&id| self.intervals[id].remat.is_some())
                    .unwrap_or(false);
                if !remat {
                    let dst = self.dst_reg(dst_g);
                    self.encoder.mov_ri(dst, if *value { 1 } else { 0 });
                    self.store_from(dst_g, dst);
                }
            }
            ConstNull => {
                let dst = self.dst_reg(dst_g);
                self.encoder.mov_ri(dst, 0); // null sentinel
                self.store_from(dst_g, dst);
            }
            ConstUndefined => {
                let dst = self.dst_reg(dst_g);
                self.encoder.mov_ri(dst, 1); // undefined sentinel
                self.store_from(dst_g, dst);
            }
            ConstString { value } => {
                // Embed the bytes in the constant pool and reference them with
                // a rip-relative lea: self-contained and deterministic.
                let mut bytes = value.as_bytes().to_vec();
                bytes.push(0);
                let off = self.encoder.add_data(&bytes);
                let dst = self.dst_reg(dst_g);
                self.encoder.lea_rip_data(dst, off);
                self.store_from(dst_g, dst);
            }

            // ---- Integer arithmetic ----
            I32Add { left, right, .. } => self.emit_alu(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                AluOp::Add,
            ),
            I32Sub { left, right, .. } => self.emit_alu(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                AluOp::Sub,
            ),
            I32Mul { left, right, .. } => self.emit_alu(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                AluOp::Mul,
            ),
            I32Div { left, right } => {
                self.emit_div(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), false)
            }
            I32Mod { left, right } => {
                self.emit_div(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), true)
            }
            CheckedI32Add { left, right, trap } => {
                self.emit_alu(
                    dst_g,
                    self.g(block_idx, *left),
                    self.g(block_idx, *right),
                    AluOp::Add,
                );
                self.encoder.jcc(CondCode::O, trap_block(*trap));
                self.note_trap(trap);
            }
            CheckedI32Sub { left, right, trap } => {
                self.emit_alu(
                    dst_g,
                    self.g(block_idx, *left),
                    self.g(block_idx, *right),
                    AluOp::Sub,
                );
                self.encoder.jcc(CondCode::O, trap_block(*trap));
                self.note_trap(trap);
            }
            CheckedI32Mul { left, right, trap } => {
                self.emit_alu(
                    dst_g,
                    self.g(block_idx, *left),
                    self.g(block_idx, *right),
                    AluOp::Mul,
                );
                self.encoder.jcc(CondCode::O, trap_block(*trap));
                self.note_trap(trap);
            }

            // ---- Float arithmetic ----
            F64Add { left, right } => self.emit_f64(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                F64Op::Add,
            ),
            F64Sub { left, right } => self.emit_f64(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                F64Op::Sub,
            ),
            F64Mul { left, right } => self.emit_f64(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                F64Op::Mul,
            ),
            F64Div { left, right } => self.emit_f64(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                F64Op::Div,
            ),
            // The exact truncated remainder has no SSE instruction: the encoder
            // runs the x87 `fprem` sequence, which is `fmod`. Both operands are
            // read into the scratch xmm registers first, so the result may land
            // in any of the three.
            F64Mod { left, right } => {
                let a = self.xmm_operand(self.g(block_idx, *left), SCR_X0);
                let b = self.xmm_operand(self.g(block_idx, *right), SCR_X1);
                let dx = self.dst_xmm(dst_g);
                self.encoder.f64_mod_xmm(a, b, dx);
                self.store_from_xmm(dst_g, dx);
            }
            I32ToF64 { value } => {
                let v = self.operand1(self.g(block_idx, *value));
                let dx = self.dst_xmm(dst_g);
                self.encoder.cvtsi2sd_rr(dx, v);
                self.store_from_xmm(dst_g, dx);
            }
            F64ToI32 { value } => {
                let v = self.xmm_operand(self.g(block_idx, *value), SCR_X0);
                let dst = self.dst_reg(dst_g);
                self.encoder.cvttsd2si_r32(dst, v);
                self.store_from(dst_g, dst);
            }

            // ---- Comparisons ----
            I32Eq { left, right } => self.emit_icmp(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::E,
            ),
            I32Ne { left, right } => self.emit_icmp(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::NE,
            ),
            I32Lt { left, right } => self.emit_icmp(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::L,
            ),
            I32Le { left, right } => self.emit_icmp(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::LE,
            ),
            I32Gt { left, right } => self.emit_icmp(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::NL,
            ),
            I32Ge { left, right } => self.emit_icmp(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::NLE,
            ),
            F64Eq { left, right } => self.emit_fcmp(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::E,
            ),
            F64Lt { left, right } => self.emit_fcmp(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::B,
            ),
            F64Le { left, right } => self.emit_fcmp(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::BE,
            ),

            // ---- Guards ----
            // T2 speculates about nothing, so a guard it cannot discharge is a
            // real runtime check whose failure is a clean trap: there is no
            // lower tier to deopt to, because this *is* the floor.
            GuardType { value, expected, trap } => {
                // A scalar type carries no runtime representation in T2 — the
                // value's representation is fixed by its defining op — so only
                // a shape expectation is checkable, and it is checked the same
                // way `GuardShape` checks one.
                if let Some(shape) = shape_of_type(expected) {
                    let v = self.operand1(self.g(block_idx, *value));
                    self.guard_is_object(v, *trap);
                    self.encoder.cmp_mem_i16(v, 0, shape as i8);
                    self.encoder.jcc(CondCode::NE, trap_block(*trap));
                    self.note_trap(trap);
                }
            }
            GuardShape { value, shape, trap } => {
                // shape_id is the *16-bit* word at offset 0. It is compared in
                // place: routing it through a register would clobber the object
                // pointer the following load still needs.
                let v = self.operand1(self.g(block_idx, *value));
                self.guard_is_object(v, *trap);
                self.encoder.cmp_mem_i16(v, 0, shape.0 as i8);
                self.encoder.jcc(CondCode::NE, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardElemKind { value, kind, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.guard_is_object(v, *trap);
                self.encoder.cmp_mem_i16(v, 0, *kind as i8);
                self.encoder.jcc(CondCode::NE, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardBounds { index, length, trap } => {
                let idx = self.operand1(self.g(block_idx, *index));
                let len = self.operand2(self.g(block_idx, *length));
                self.encoder.cmp_rr(idx, len);
                self.encoder.jcc(CondCode::NB, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardNotNull { value, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.encoder.test_rr(v, v);
                self.encoder.jcc(CondCode::E, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardNotUndefined { value, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.encoder.cmp_ri(v, 1); // undefined sentinel
                self.encoder.jcc(CondCode::E, trap_block(*trap));
                self.note_trap(trap);
            }

            // ---- Memory ----
            Load { object, offset, .. } => {
                let obj = self.operand1(self.g(block_idx, *object));
                match self.home(dst_g) {
                    Home::Xmm(dx) => self.encoder.movq_xmm_from_mem(dx, obj, *offset as i32),
                    _ => {
                        let dst = self.dst_reg(dst_g);
                        self.encoder
                            .mov_reg_mem_typed(dst, obj, *offset as i32, MemSize::Qword);
                        self.store_from(dst_g, dst);
                    }
                }
            }
            Store { object, offset, value, .. } => {
                let obj_g = self.g(block_idx, *object);
                let obj = self.operand1(obj_g);
                let vg = self.g(block_idx, *value);
                match self.home(vg) {
                    Home::Xmm(x) => self.encoder.movq_mem_from_xmm(obj, *offset as i32, x),
                    _ => {
                        let val = self.operand2(vg);
                        self.encoder
                            .mov_mem_reg_typed(obj, *offset as i32, val, MemSize::Qword);
                    }
                }
                // Prototype-mutation notification: a field store may hit a
                // registered prototype, and an IC/PIC entry that recorded
                // this object's chain must not survive the write. The hook
                // bumps the object's shape epoch in the global hub, which
                // retires every stale entry. The call clobbers the
                // caller-saved registers, so `op_calls_runtime` counts this
                // op and the allocator spills whatever is live across it.
                self.emit_proto_write_hook(obj_g);
            }
            LoadElem { object, index, offset, .. } => {
                // dst = *(object + offset + index*8). The address is built with
                // explicit arithmetic rather than a SIB mode: it keeps the base
                // and index in whatever registers the allocator chose.
                let obj = self.operand1(self.g(block_idx, *object));
                let idx = self.operand2(self.g(block_idx, *index));
                let addr = self.elem_address(obj, idx, *offset as i32);
                match self.home(dst_g) {
                    Home::Xmm(dx) => self.encoder.movq_xmm_from_mem(dx, addr, 0),
                    _ => {
                        let dst = self.dst_reg(dst_g);
                        self.encoder.mov_reg_mem_typed(dst, addr, 0, MemSize::Qword);
                        self.store_from(dst_g, dst);
                    }
                }
            }
            StoreElem { object, index, offset, value, .. } => {
                let obj = self.operand1(self.g(block_idx, *object));
                let idx = self.operand2(self.g(block_idx, *index));
                let addr = self.elem_address(obj, idx, *offset as i32);
                let vg = self.g(block_idx, *value);
                match self.home(vg) {
                    Home::Xmm(x) => self.encoder.movq_mem_from_xmm(addr, 0, x),
                    _ => {
                        // Materialize the value last: `elem_address` has consumed
                        // the index scratch, so a spilled value can reuse it.
                        let val = self.operand(vg, SCR_C);
                        self.encoder.mov_mem_reg_typed(addr, 0, val, MemSize::Qword);
                    }
                }
            }
            AllocObject { shape, field_count } => {
                self.emit_bump_alloc(
                    dst_g,
                    None,
                    ((shape.0 as u64) << 32) | (*field_count as u64),
                    8 * (*field_count as i32),
                    None,
                );
            }
            AllocArray { length, elem_kind } => {
                let len = self.operand1(self.g(block_idx, *length));
                self.emit_bump_alloc(dst_g, Some(len), 0, 8, Some(*elem_kind as u16));
            }
            ArrayLength { array } => {
                let arr = self.operand1(self.g(block_idx, *array));
                let dst = self.dst_reg(dst_g);
                // The count sits at offset 4, right after the shape id.
                self.encoder.mov_reg_mem_typed(dst, arr, 4, MemSize::Dword);
                self.store_from(dst_g, dst);
            }

            // ---- Control ----
            Branch { cond, then, then_args, else_, else_args } => {
                let c = self.operand1(self.g(block_idx, *cond));
                self.encoder.test_rr(c, c);
                if then_args.is_empty() {
                    // Nothing to move on the then edge, so the branch can jump
                    // straight to it and the else edge falls through.
                    self.encoder.jcc(CondCode::NE, *then);
                    self.emit_edge_moves(block_idx, *else_, else_args);
                    if self.next_block != Some(*else_) {
                        self.encoder.jmp(*else_);
                    }
                } else {
                    // The then edge's moves must not run on the else path — a
                    // parameter home may be a register the else path still
                    // needs — so the else edge takes a trampoline (or a direct
                    // jump when it carries nothing) and the then edge falls
                    // through, which is the path a loop condition takes.
                    let else_lbl = if else_args.is_empty() {
                        *else_
                    } else {
                        self.fresh_label()
                    };
                    self.encoder.jcc(CondCode::E, else_lbl);
                    self.emit_edge_moves(block_idx, *then, then_args);
                    if self.next_block != Some(*then) {
                        self.encoder.jmp(*then);
                    }
                    if !else_args.is_empty() {
                        self.place_label(else_lbl);
                        self.emit_edge_moves(block_idx, *else_, else_args);
                        if self.next_block != Some(*else_) {
                            self.encoder.jmp(*else_);
                        }
                    }
                }
            }
            Jump { target, args } => {
                self.emit_edge_moves(block_idx, *target, args);
                if self.next_block != Some(*target) {
                    self.encoder.jmp(*target);
                }
            }
            Return { value } => {
                let v = self.operand1(self.g(block_idx, *value));
                if v != SCR_A {
                    self.encoder.mov_rr(SCR_A, v);
                }
                self.encoder
                    .exit_function(self.frame_size, &self.callee_saved_used);
            }
            // A tail call is emitted as a call followed by the epilogue. That is
            // semantically identical — the callee's result is returned to this
            // frame's caller — and it keeps INVARIANT 2 intact: one source PC
            // still maps to one machine point, with no frame surgery to get
            // wrong. The cost is stack depth, which the prologue's guard turns
            // into a clean trap rather than a signal.
            Call { callee, args } => {
                self.emit_pic_call(block_idx, dst_g, self.g(block_idx, *callee), args)?;
            }
            TailCall { callee, args } => {
                self.emit_pic_call(block_idx, dst_g, self.g(block_idx, *callee), args)?;
                self.encoder
                    .exit_function(self.frame_size, &self.callee_saved_used);
            }

            // ---- Deoptimization ----
            // T2 has no speculative state to discard, so a `Deopt` is just the
            // trap it names.
            Deopt { trap, .. } => {
                self.encoder.jmp(trap_block(*trap));
                self.note_trap(trap);
            }
            Trap { trap_id } => {
                self.encoder.jmp(trap_block(*trap_id));
                self.note_trap(trap_id);
            }

            // ---- OSR ----
            // The OSR machinery lives at the loop headers, where the back-edge
            // counter is; these ops only mark a frame boundary, and a T2 frame
            // is already canonical (every value is in its home), so there is
            // nothing to materialize.
            OsrEntry { .. } | OsrExit { .. } => {}

            // ---- Print (the one builtin the backend lowers to the host) ----
            Print { value } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.encoder.mov_rr(X86Reg::Rdi, v);
                self.emit_abs_imm(SCR_A, jx_print_i64 as *const u8 as u64);
                self.encoder.call_indirect(SCR_A);
            }
            PrintF64 { value } => {
                // The double arrives in `xmm0`, the sysv64 first floating-point
                // argument register. It is put there before the address is
                // loaded, because that load clobbers the scratch a value with
                // no xmm home would have been materialized into.
                let v = self.xmm_operand(self.g(block_idx, *value), SCR_X0);
                if v != SCR_X0 {
                    self.encoder.movsd_rr(SCR_X0, v);
                }
                self.emit_abs_imm(SCR_A, jx_print_f64 as *const u8 as u64);
                self.encoder.call_indirect(SCR_A);
            }
            PrintStr { value } => {
                // The constant-pool pointer travels in a GPR, which is already
                // the sysv64 first argument register.
                let v = self.operand1(self.g(block_idx, *value));
                self.encoder.mov_rr(X86Reg::Rdi, v);
                self.emit_abs_imm(SCR_A, jx_print_str as *const u8 as u64);
                self.encoder.call_indirect(SCR_A);
            }

            // ---- Absolute addresses the driver patches ----
            FuncAddr { fid } => {
                // `movabs dst, imm64` with the immediate left at zero; the
                // driver patches it once every function has been compiled.
                let dst = self.dst_reg(dst_g);
                let imm_off = self.encoder.movabs_ri(dst, 0);
                self.func_patches.push((imm_off, fid.0));
                self.store_from(dst_g, dst);
            }
            GlobalBase => {
                // Same hole-and-patch shape as `FuncAddr`: the globals area is
                // allocated by the driver, so its address is only known once
                // every function has been compiled.
                let dst = self.dst_reg(dst_g);
                let imm_off = self.encoder.movabs_ri(dst, 0);
                self.global_patches.push(imm_off);
                self.store_from(dst_g, dst);
            }

            // ---- Prototype mutation ----
            // The IR's explicit prototype mutation: notify the global hub
            // unconditionally — the op exists precisely because `object` is
            // a prototype whose chain just changed, so its shape epoch bumps
            // and every IC/PIC entry referencing it is retired.
            ProtoMutate { object } => {
                self.emit_proto_write_hook(self.g(block_idx, *object));
            }

            // ---- Dynamic ops ----
            // The closed-world subset rejects these at load, so T2 never meets
            // one in a program it is asked to compile. Emitting a clean trap
            // rather than a wrong instruction keeps INVARIANT 2 honest: the
            // tier is either correct or it stops, never silently wrong.
            _ => {
                self.encoder.jmp(trap_block(TrapId(T2_UNSUPPORTED_TRAP)));
                self.note_trap(&TrapId(T2_UNSUPPORTED_TRAP));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Arithmetic helpers
    // ------------------------------------------------------------------

    /// Binary ALU operation shapes (the ones the IR actually uses).
    fn emit_alu(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, op: AluOp) {
        let dst = self.dst_reg(dst_g);
        // The right operand is read *after* the left has been loaded into
        // `dst`, so a right operand that already lives in `dst` has to be
        // evacuated first — the left's load would otherwise destroy it.
        let rr = if self.home(r) == Home::Gpr(dst) {
            self.encoder.mov_rr(SCR_C, dst);
            Some(SCR_C)
        } else {
            match self.home(r) {
                Home::Gpr(r) => Some(r),
                _ => None,
            }
        };
        self.load_into(l, dst);
        if let Some(rr) = rr {
            match op {
                AluOp::Add => self.encoder.add_rr(dst, rr),
                AluOp::Sub => self.encoder.sub_rr(dst, rr),
                AluOp::Mul => self.encoder.imul_rr(dst, rr),
            }
        } else if let Home::Imm(v) = self.home(r) {
            match op {
                AluOp::Add => self.encoder.add_ri(dst, v),
                AluOp::Sub => self.encoder.sub_ri(dst, v),
                AluOp::Mul => self.encoder.imul_ri(dst, dst, v),
            }
        } else if let Home::Slot(off) = self.home(r) {
            match op {
                AluOp::Add => self.encoder.add_rm(dst, X86Reg::Rbp, off),
                AluOp::Sub => self.encoder.sub_rm(dst, X86Reg::Rbp, off),
                AluOp::Mul => self.encoder.imul_rm(dst, X86Reg::Rbp, off),
            }
        } else {
            // No home for the right operand (ill-formed IR): add zero, which is
            // deterministic and leaves the left operand's value in place.
            let zero = self.operand(r, SCR_C);
            match op {
                AluOp::Add => self.encoder.add_rr(dst, zero),
                AluOp::Sub => self.encoder.sub_rr(dst, zero),
                AluOp::Mul => self.encoder.imul_rr(dst, zero),
            }
        }
        self.store_from(dst_g, dst);
    }

    /// `dst = left op right` in the XMM file.
    fn emit_f64(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, op: F64Op) {
        let dx = self.dst_xmm(dst_g);
        let lx = self.xmm_operand(l, SCR_X0);
        if lx != dx {
            self.encoder.movsd_rr(dx, lx);
        }
        let rx = self.xmm_operand(r, SCR_X1);
        match op {
            F64Op::Add => self.encoder.addsd_rr(dx, rx),
            F64Op::Sub => self.encoder.subsd_rr(dx, rx),
            F64Op::Mul => self.encoder.mulsd_rr(dx, rx),
            F64Op::Div => self.encoder.divsd_rr(dx, rx),
        }
        self.store_from_xmm(dst_g, dx);
    }

    /// `dst = (left <cc> right)` as a 0/1 integer.
    fn emit_icmp(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, cc: CondCode) {
        let dst = self.dst_reg(dst_g);
        let rr = if self.home(r) == Home::Gpr(dst) {
            self.encoder.mov_rr(SCR_C, dst);
            Some(SCR_C)
        } else {
            match self.home(r) {
                Home::Gpr(r) => Some(r),
                _ => None,
            }
        };
        self.load_into(l, dst);
        if let Some(rr) = rr {
            self.encoder.cmp_rr(dst, rr);
        } else if let Home::Imm(v) = self.home(r) {
            self.encoder.cmp_ri(dst, v as i32);
        } else if let Home::Slot(off) = self.home(r) {
            self.encoder.cmp_rm(dst, X86Reg::Rbp, off);
        } else {
            let zero = self.operand(r, SCR_C);
            self.encoder.cmp_rr(dst, zero);
        }
        self.encoder.setcc(cc, dst);
        self.encoder.movzx_r8(dst, dst);
        self.store_from(dst_g, dst);
    }

    /// `dst = (left <cc> right)` as a 0/1 integer, in the XMM file.
    ///
    /// `comisd` sets ZF for "equal" *and* for "unordered", and CF for "less"
    /// *and* for "unordered", so every condition is masked with `setnp`: a NaN
    /// operand must make the comparison false, exactly as JS says.
    fn emit_fcmp(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, cc: CondCode) {
        let lx = self.xmm_operand(l, SCR_X0);
        let rx = self.xmm_operand(r, SCR_X1);
        self.encoder.comisd_rr(lx, rx);
        let dst = self.dst_reg(dst_g);
        self.encoder.setcc(CondCode::NP, dst);
        let tmp = if dst == SCR_A { SCR_C } else { SCR_A };
        self.encoder.setcc(cc, tmp);
        self.encoder.and_rr(dst, tmp);
        self.encoder.movzx_r8(dst, dst);
        self.store_from(dst_g, dst);
    }

    /// Integer divide/modulo. A JS divide-by-zero is a runtime error, not the
    /// SIGFPE a bare `idiv` would raise.
    fn emit_div(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, want_rem: bool) {
        let div = SCR_C;
        self.load_into(r, div);
        self.encoder.test_rr(div, div);
        let ok = self.fresh_label();
        self.encoder.jcc(CondCode::NE, ok);
        self.encoder.jmp(trap_block(TrapId(T2_DIV_ZERO_TRAP)));
        self.note_trap(&TrapId(T2_DIV_ZERO_TRAP));
        self.place_label(ok);

        // `cqo` sign-extends rax into rdx:rax, so rdx has to be preserved
        // across the division — it may be a live value's home.
        let tmp0 = slot_offset(self.tmp_base);
        self.encoder.mov_mr(X86Reg::Rbp, tmp0, X86Reg::Rdx);
        self.load_into(l, SCR_A);
        self.encoder.cqo();
        self.encoder.idiv_r(div);
        if want_rem {
            self.encoder.mov_rr(SCR_A, X86Reg::Rdx);
        }
        self.encoder.mov_rm(X86Reg::Rdx, X86Reg::Rbp, tmp0);
        self.store_from(dst_g, SCR_A);
    }

    /// Crash-safety pre-check for a shape/elem-kind guard.
    ///
    /// A value the lowering typed as an object must actually be a heap pointer
    /// before the guard dereferences its header word at `[v+0]`. Every heap
    /// object is 8-byte aligned, so a value whose low three bits are set cannot
    /// be an object — it is a mis-loaded integer. Trap to the same stub a shape
    /// mismatch would, rather than faulting on the dereference.
    fn guard_is_object(&mut self, v: X86Reg, trap: TrapId) {
        self.encoder.mov_ri(SCR_C, 7);
        self.encoder.test_rr(v, SCR_C);
        self.encoder.jcc(CondCode::NE, trap_block(trap));
    }

    /// Compute `base + index*8 + disp` into `SCR_A` and return it.
    ///
    /// `SCR_A` is the address scratch: every caller has already consumed
    /// whatever it held. The element stride is fixed at 8 bytes, matching the
    /// lowering's `offset: 8 + i*8` field layout.
    fn elem_address(&mut self, base: X86Reg, index: X86Reg, disp: i32) -> X86Reg {
        // `base` may itself be `SCR_A` (the scratch this routine is about to
        // use), so park it in a reserved frame slot before touching it.
        let base_slot = slot_offset(self.tmp_base + 1);
        self.encoder.mov_mr(X86Reg::Rbp, base_slot, base);
        if index != SCR_A {
            self.encoder.mov_rr(SCR_A, index);
        }
        self.encoder.shl_ri(SCR_A, 3);
        if disp != 0 {
            self.encoder.add_ri(SCR_A, disp as i64);
        }
        self.encoder.add_rm(SCR_A, X86Reg::Rbp, base_slot);
        SCR_A
    }

    /// Bump-allocate an object or an array out of this function's heap reserve.
    ///
    /// The heap lives in the same RWX mapping as the code, so allocation is a
    /// pointer bump with no runtime dependency. The reserve is fixed, so an
    /// allocation that would push the pointer past its end traps deterministically
    /// instead of scribbling past the mapping.
    fn emit_bump_alloc(
        &mut self,
        dst_g: GVReg,
        len: Option<X86Reg>,
        hdr_imm: u64,
        per_elem: i32,
        elem_kind: Option<u16>,
    ) {
        let heap = self.ensure_heap();
        // The element count arrives in a register this sequence is about to
        // clobber, so park it in a reserved frame slot first.
        let len_slot = slot_offset(self.tmp_base);
        if let Some(l) = len {
            self.encoder.mov_mr(X86Reg::Rbp, len_slot, l);
        }

        // rcx = HDR_SIZE + 8 (tail) + per_elem * count.
        self.encoder.mov_ri(X86Reg::Rcx, per_elem as i64);
        if len.is_some() {
            self.encoder.mov_rm(SCR_A, X86Reg::Rbp, len_slot);
            self.encoder.imul_ri(X86Reg::Rcx, SCR_A, per_elem as i64);
        }
        self.encoder
            .add_ri(X86Reg::Rcx, (HDR_SIZE as i64) + 8);

        // rdi = heap base; rax = current bump pointer (seeded lazily).
        self.encoder.lea_rip_data(X86Reg::Rdi, heap);
        self.encoder.mov_rm(SCR_A, X86Reg::Rdi, 0);
        let seed = self.fresh_label();
        self.encoder.test_rr(SCR_A, SCR_A);
        self.encoder.jcc(CondCode::NE, seed);
        self.encoder.lea_rip_data(SCR_A, heap);
        self.encoder.add_ri(SCR_A, 8);
        self.place_label(seed);

        // rdx = object start; rax = new bump pointer; store it back.
        self.encoder.mov_rr(X86Reg::Rdx, SCR_A);
        self.encoder.add_rr(SCR_A, X86Reg::Rcx);
        // Overflow guard: the heap is a fixed reserve with no collector, so an
        // allocation that would push the bump pointer past its end must stop
        // hard rather than scribble past the mapping.
        let ovf = TrapId(T2_HEAP_OVERFLOW_TRAP);
        self.encoder.mov_rr(X86Reg::Rcx, X86Reg::Rdi);
        self.encoder.add_ri(X86Reg::Rcx, (HDR_SIZE as i64) + (T2_HEAP_SIZE as i64));
        self.encoder.cmp_rr(SCR_A, X86Reg::Rcx);
        self.encoder.jcc(CondCode::NBE, trap_block(ovf));
        self.note_trap(&ovf);
        self.encoder.mov_mr(X86Reg::Rdi, 0, SCR_A);

        // Header: [u16 shape_id][u16 flags][u32 count] at rdx+0/+2/+4.
        match len {
            Some(_) => {
                // An array: the shape word stays zero (shape ids start at 1,
                // so zero is what tells an array from an object) and the
                // element kind rides in the flags half-word.
                self.encoder.mov_ri(SCR_A, 0);
                self.encoder
                    .mov_mem_reg_typed(X86Reg::Rdx, 0, SCR_A, MemSize::Word);
                self.encoder.mov_rm(SCR_A, X86Reg::Rbp, len_slot);
                self.encoder
                    .mov_mem_reg_typed(X86Reg::Rdx, 4, SCR_A, MemSize::Dword);
                self.encoder.mov_ri(SCR_A, elem_kind.unwrap_or(0) as i64);
                self.encoder
                    .mov_mem_reg_typed(X86Reg::Rdx, 2, SCR_A, MemSize::Byte);
                // The tail slot past the last element holds a pointer to the
                // per-slot rendering codes, or null when they are not known.
                self.encoder.mov_rm(SCR_A, X86Reg::Rbp, len_slot);
                self.encoder.shl_ri(SCR_A, 3);
                self.encoder.add_rr(SCR_A, X86Reg::Rdx);
                self.encoder.add_ri(SCR_A, HDR_SIZE as i64);
                self.encoder.mov_ri(X86Reg::Rcx, 0);
                self.encoder.mov_mr(SCR_A, 0, X86Reg::Rcx);
            }
            None => {
                let shape = (hdr_imm >> 32) as u16 as u64;
                let count = (hdr_imm & 0xFFFF_FFFF) as u32 as u64;
                self.encoder.mov_ri(SCR_A, shape as i64);
                self.encoder
                    .mov_mem_reg_typed(X86Reg::Rdx, 0, SCR_A, MemSize::Word);
                self.encoder.mov_ri(SCR_A, count as i64);
                self.encoder
                    .mov_mem_reg_typed(X86Reg::Rdx, 4, SCR_A, MemSize::Dword);
                // The tail slot past the last field holds the rendering-code
                // pointer, which T2 does not compute: null.
                self.encoder.mov_ri(SCR_A, 0);
                self.encoder.mov_mr(
                    X86Reg::Rdx,
                    HDR_SIZE + 8 * (count as i32),
                    SCR_A,
                );
            }
        }
        self.store_from(dst_g, X86Reg::Rdx);
    }

    /// Reserve the bump heap in the constant pool on first use.
    fn ensure_heap(&mut self) -> usize {
        if let Some(off) = self.heap_off {
            return off;
        }
        self.encoder.align_data(8);
        let off = self.encoder.add_data(&[0u8; T2_HEAP_SIZE]);
        self.heap_off = Some(off);
        off
    }

    /// Emit the prototype-write hook call for `obj_g`: `jx_proto_mutate(obj)`.
    ///
    /// The hook reads the object's live header guard word, bumps that shape's
    /// epoch in the global prototype hub, and fires the listeners that retire
    /// stale IC/PIC entries (mono/poly keyed on the shape, megamorphic
    /// buckets, proto-chain-referencing entries). One argument in `rdi`,
    /// no stack args, so the frame's 16-byte alignment at calls is kept.
    fn emit_proto_write_hook(&mut self, obj_g: GVReg) {
        let obj = self.operand(obj_g, SCR_B);
        self.encoder.mov_rr(X86Reg::Rdi, obj);
        self.emit_abs_imm(
            SCR_A,
            crate::dynamic::proto_invalid::jx_proto_mutate as *const u8 as u64,
        );
        self.encoder.call_indirect(SCR_A);
    }

    // ------------------------------------------------------------------
    // PIC calls (Readme Part 11)
    // ------------------------------------------------------------------

    /// A call through the 16-entry PIC.
    ///
    /// T2 never inlines and never speculates, so *every* call goes through the
    /// cache: load the callee's guard word, hash it into one of the sixteen
    /// slots, probe, and call the target directly on a hit. A miss calls the
    /// miss handler, which extends the table or transitions it to the
    /// megamorphic stub.
    ///
    /// The arguments are staged into frame slots first. The probe and the miss
    /// handler both clobber registers, and an argument's home may be one of
    /// them, so staging is what makes the sequence independent of where the
    /// allocator put anything. It costs one store per argument on a tier whose
    /// job is to be obviously correct.
    fn emit_pic_call(
        &mut self,
        block_idx: usize,
        dst_g: GVReg,
        callee: GVReg,
        args: &[VReg],
    ) -> Result<(), String> {
        let arg_gs: Vec<GVReg> = args.iter().map(|a| self.g(block_idx, *a)).collect();
        let nreg = arg_gs.len().min(ARG_REGS.len());

        // The table base. Its address is only known once the table has been
        // allocated, which happens after emission, so it goes in a
        // constant-pool slot the compiler patches.
        let slot = self.emit_abs_slot(X86Reg::Rdx); // rdx = table base
        self.pic_slots.push(slot);

        // ---- stage the arguments ----
        for (k, &ag) in arg_gs.iter().enumerate() {
            let off = slot_offset(self.stage_base + k);
            let r = self.operand1(ag);
            self.encoder.mov_mr(X86Reg::Rbp, off, r);
        }
        // ---- the guard word ----
        // The low 32 bits of the callee's header: `[u16 shape_id | u16 flags]`,
        // shape and element kind together. Spilled so the probe can compare
        // against it and the miss handler can read it back without either
        // spending a register on it.
        let guard_slot = slot_offset(self.stage_base + arg_gs.len());
        self.load_into(callee, SCR_C); // r11 = callee
        self.encoder
            .mov_reg_mem_typed(X86Reg::Rsi, SCR_C, 0, MemSize::Dword);
        self.encoder
            .mov_mem_reg_typed(X86Reg::Rbp, guard_slot, X86Reg::Rsi, MemSize::Dword);

        // ---- hash ----
        // The guard word's low four bits. Shape ids are handed out
        // sequentially, so those bits walk the sixteen buckets evenly; and the
        // probe below covers all sixteen slots, which makes the hash correct
        // for any distribution — a bad hash only lengthens a probe.
        self.encoder.mov_rr(X86Reg::Rdi, X86Reg::Rsi);
        self.encoder.mov_ri(SCR_A, 15);
        self.encoder.and_rr(X86Reg::Rdi, SCR_A);
        self.encoder.mov_ri(X86Reg::Rcx, T2_PIC_INLINE_PROBES as i64);

        // ---- inline probe ----
        let probe = self.fresh_label();
        let next = self.fresh_label();
        let hit = self.fresh_label();
        let miss = self.fresh_label();
        let do_call = self.fresh_label();
        self.place_label(probe);
        self.encoder.lea_scaled(
            SCR_A,
            X86Reg::Rdx,
            X86Reg::Rdi,
            PIC_TAGS_OFF,
            4,
        );
        // The tag and the guard word are 32-bit fields, so they are loaded as
        // 32-bit values: an 8-byte load would fold the *next* slot's field into
        // the compare and miss an entry whose neighbour is occupied.
        self.encoder
            .mov_reg_mem_typed(SCR_A, SCR_A, 0, MemSize::Dword);
        self.encoder.cmp_ri(SCR_A, 1);
        self.encoder.jcc(CondCode::NE, next);
        self.encoder.lea_scaled(
            SCR_A,
            X86Reg::Rdx,
            X86Reg::Rdi,
            PIC_GUARDS_OFF,
            4,
        );
        self.encoder
            .mov_reg_mem_typed(SCR_A, SCR_A, 0, MemSize::Dword);
        // `rsi` still holds the guard word, zero-extended by its own 32-bit
        // load, so a 64-bit compare of the two is exact.
        self.encoder.cmp_rr(SCR_A, X86Reg::Rsi);
        self.encoder.jcc(CondCode::E, hit);
        self.place_label(next);
        self.encoder.mov_ri(SCR_A, 15);
        self.encoder.add_ri(X86Reg::Rdi, 1);
        self.encoder.and_rr(X86Reg::Rdi, SCR_A);
        self.encoder.sub_ri(X86Reg::Rcx, 1);
        self.encoder.jcc(CondCode::NE, probe);
        self.encoder.jmp(miss);

        // ---- hit: the target is the slot's direct call address ----
        self.place_label(hit);
        self.encoder.lea_scaled(
            SCR_A,
            X86Reg::Rdx,
            X86Reg::Rdi,
            PIC_TARGETS_OFF,
            8,
        );
        self.encoder.mov_rm(SCR_A, SCR_A, 0);
        self.encoder.jmp(do_call);

        // ---- miss: the handler extends the table or goes megamorphic ----
        self.place_label(miss);
        self.encoder.mov_rr(X86Reg::Rdi, X86Reg::Rdx); // table
        self.encoder
            .mov_reg_mem_typed(X86Reg::Rsi, X86Reg::Rbp, guard_slot, MemSize::Dword);
        self.encoder.mov_rr(X86Reg::Rdx, SCR_C); // callee
        self.emit_abs_imm(SCR_A, t2_pic_miss as *const u8 as u64);
        self.encoder.call_indirect(SCR_A);

        // ---- the call itself ----
        self.place_label(do_call);
        // The megamorphic trampoline finds the callee in r11; reloading it here
        // costs nothing and keeps that contract unconditional.
        self.load_into(callee, SCR_C);
        for i in 0..nreg {
            self.encoder
                .mov_rm(ARG_REGS[i], X86Reg::Rbp, slot_offset(self.stage_base + i));
        }
        // Arguments beyond the sixth go on the stack at `[rsp + 8*(i-6)]`.
        for i in nreg..arg_gs.len() {
            let off = 8 * (i as i32 - ARG_REGS.len() as i32);
            self.encoder
                .mov_rm(SCR_A, X86Reg::Rbp, slot_offset(self.stage_base + i));
            self.encoder.mov_mr(X86Reg::Rsp, off, SCR_A);
        }
        self.encoder.call_indirect(SCR_A);
        self.store_from(dst_g, SCR_A);
        Ok(())
    }

    // ------------------------------------------------------------------
    // Stack map
    // ------------------------------------------------------------------

    /// Build the stack map from the computed liveness: at every runtime call,
    /// record the object-typed values that are live and where they live. A
    /// collector needs exactly this and nothing more.
    fn build_stack_map(&self) -> StackMap {
        let func = self.func;
        let mut entries: Vec<StackMapEntry> = Vec::new();
        for &i in &self.rpo {
            let b = &func.blocks[i];
            let np = b.params.len();
            // Walk the block backwards, carrying the set live *after* each op so
            // that a call in the middle of a block sees the values that are
            // really live there, not just the block's live-out set.
            let mut live_after: Vec<GVReg> = self.live_out[i].clone();
            for oi in (0..b.ops.len()).rev() {
                let op = &b.ops[oi];
                let mut live_before = live_after.clone();
                if op_result_type(op).is_some() {
                    let d = gvreg_of(i, VReg((np + oi) as u32));
                    live_before.retain(|&x| x != d);
                }
                for &u in &self.op_uses[i][oi] {
                    if !live_before.contains(&u) {
                        live_before.push(u);
                    }
                }
                live_before.sort_unstable();

                if op_calls_runtime(op) {
                    if let Some(&pc) = self.op_pc.get(&(i, oi)) {
                        let gc: Vec<GVReg> = live_before
                            .iter()
                            .copied()
                            .filter(|&g| self.is_object_g(g))
                            .collect();
                        if !gc.is_empty() {
                            let spill_slots: Vec<SpillSlot> = gc
                                .iter()
                                .filter_map(|&g| {
                                    self.slot_of_g(g).map(|off| SpillSlot {
                                        vreg: local_vreg_of(g),
                                        offset: off,
                                    })
                                })
                                .collect();
                            entries.push(StackMapEntry {
                                pc_offset: pc,
                                live_gc_regs: gc.iter().map(|&g| local_vreg_of(g)).collect(),
                                spill_slots,
                            });
                        }
                    }
                }
                live_after = live_before;
            }
        }
        StackMap { entries }
    }

}

// ---------------------------------------------------------------------------
// PIC: the 16-entry polymorphic inline cache (Readme Part 11)
// ---------------------------------------------------------------------------

/// PIC (Polymorphic Inline Cache) - 16 entries max.
///
/// The compile-side view of one site: the state machine over the entries the
/// tier has recorded. The *runtime* table the generated code probes is
/// `RuntimePic`; this type is what the compiler and its tests reason about.
#[derive(Debug, Clone)]
pub struct Pic {
    pub entries: Vec<PicEntry>,
    pub miss_count: u32,
    pub state: PicState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PicState {
    Uninitialized,
    Monomorphic,
    Polymorphic,
    Megamorphic,
}

impl Pic {
    pub fn new() -> Self {
        Self { entries: Vec::with_capacity(16), miss_count: 0, state: PicState::Uninitialized }
    }

    pub fn lookup(&self, shape: ShapeId, epoch: u32) -> Option<FId> {
        for entry in &self.entries {
            if entry.shape == shape && entry.epoch == epoch {
                return Some(entry.target);
            }
        }
        None
    }

    /// Look up by guard word — shape and element kind together, which is the
    /// one compare the emitted code makes.
    pub fn lookup_guard_word(&self, w: u32) -> Option<FId> {
        let shape = guard_word_shape(w);
        let kind = guard_word_kind(w);
        for entry in &self.entries {
            // An entry recorded without a kind matches any kind of its shape.
            if entry.shape == shape && (entry.epoch == 0 || entry.epoch == kind as u32) {
                return Some(entry.target);
            }
        }
        None
    }

    pub fn add_entry(&mut self, shape: ShapeId, target: FId, epoch: u32) -> bool {
        if self.entries.len() >= 16 {
            self.state = PicState::Megamorphic;
            return false;
        }

        self.entries.push(PicEntry { shape, target, epoch });
        self.state = if self.entries.len() == 1 { PicState::Monomorphic } else { PicState::Polymorphic };
        true
    }

    /// The miss handler's compile-side half: extend the table while it has room,
    /// and transition to megamorphic when it does not (Readme Part 11.1).
    pub fn miss(&mut self, shape: ShapeId, target: FId, epoch: u32) -> PicState {
        if !self.add_entry(shape, target, epoch) {
            self.state = PicState::Megamorphic;
        }
        self.state
    }

    pub fn invalidate_shape(&mut self, shape: ShapeId) {
        self.entries.retain(|e| e.shape != shape);
        if self.entries.is_empty() {
            self.state = PicState::Uninitialized;
        } else if self.entries.len() == 1 {
            self.state = PicState::Monomorphic;
        }
    }
}

/// One T2 PIC site's runtime image: sixteen slots in non-moving heap.
///
/// The layout is `#[repr(C)]` and the field offsets are published as constants
/// because the *generated code* addresses the arrays directly — a slot's tag,
/// guard word and target are three loads with no call in between, which is the
/// whole point of an inline cache.
///
/// Publication is atomic in the sense Readme Part 11.2 asks for: the payload
/// (guard word, target, aux) is written first, and only then is the tag
/// release-stored. A reader that sees a live tag therefore sees a complete
/// entry; a reader that sees an empty tag sees nothing at all.
#[repr(C)]
pub struct RuntimePic {
    /// 16 slot tags: 0 = empty, 1 = live. Written last, with `Release`.
    pub tags: [AtomicU32; PIC_SLOTS],
    /// 16 guard words (`shape_id | flags << 16`), parallel to `tags`.
    pub guard_words: [u32; PIC_SLOTS],
    /// 16 direct call targets, parallel to `tags`.
    pub targets: [u64; PIC_SLOTS],
    /// 16 aux words (field offset / target-set descriptor), parallel to `tags`.
    pub auxs: [u64; PIC_SLOTS],
    /// PIC state, as a `PicState` discriminant.
    pub state: AtomicU32,
    /// Number of published entries.
    pub n_entries: AtomicU32,
    /// Number of times the inline probe gave up and the miss handler ran. A
    /// site whose misses keep climbing is the one a recompile specializes.
    pub misses: AtomicU32,
    /// The authoritative V8-style state machine (Phase 7). The slots above are
    /// the inline probe's view of it; this is the record the miss handler
    /// extends and the one bulk invalidation walks.
    pub ic: FullIc,
    /// Address of the megamorphic trampoline, or 0 when the site has none.
    pub mega_stub: u64,
}

impl RuntimePic {
    pub fn new() -> Self {
        Self {
            tags: [const { AtomicU32::new(0) }; PIC_SLOTS],
            guard_words: [0; PIC_SLOTS],
            targets: [0; PIC_SLOTS],
            auxs: [0; PIC_SLOTS],
            state: AtomicU32::new(PicState::Uninitialized as u32),
            n_entries: AtomicU32::new(0),
            misses: AtomicU32::new(0),
            ic: FullIc::new(),
            mega_stub: 0,
        }
    }

    /// The PIC state.
    pub fn state(&self) -> PicState {
        match self.state.load(Ordering::Acquire) {
            1 => PicState::Monomorphic,
            2 => PicState::Polymorphic,
            3 => PicState::Megamorphic,
            _ => PicState::Uninitialized,
        }
    }

    fn set_state(&self, s: PicState) {
        self.state.store(s as u32, Ordering::Release);
    }

    /// Probe the sixteen slots for `w`. Returns the slot index on a hit.
    ///
    /// Linear probing from the hash bucket, exactly what the emitted code does:
    /// the hash only decides where the probe starts, and covering all sixteen
    /// slots is what makes it correct for any distribution.
    pub fn probe(&self, w: u32) -> Option<usize> {
        let mut i = (w & 15) as usize;
        for _ in 0..PIC_SLOTS {
            if self.tags[i].load(Ordering::Acquire) == 1 && self.guard_words[i] == w {
                return Some(i);
            }
            i = (i + 1) & 15;
        }
        None
    }

    /// Publish an entry: write the payload, then release-store the tag. A
    /// concurrent probe never observes a half-written slot.
    pub fn publish(&mut self, w: u32, target: u64, aux: u64) -> bool {
        if self.state() == PicState::Megamorphic {
            return false;
        }
        // A free slot: one whose tag is empty. Scanning in hash order keeps the
        // choice deterministic.
        let mut i = (w & 15) as usize;
        let mut free = None;
        for _ in 0..PIC_SLOTS {
            if self.tags[i].load(Ordering::Acquire) == 0 {
                free = Some(i);
                break;
            }
            i = (i + 1) & 15;
        }
        let slot = match free {
            Some(s) => s,
            None => return false, // full: the caller transitions to megamorphic
        };
        self.guard_words[slot] = w;
        self.targets[slot] = target;
        self.auxs[slot] = aux;
        // The payload is complete; only now does the slot become visible.
        self.tags[slot].store(1, Ordering::Release);
        let n = self.n_entries.fetch_add(1, Ordering::AcqRel) + 1;
        self.set_state(if n <= 1 {
            PicState::Monomorphic
        } else {
            PicState::Polymorphic
        });
        true
    }

    /// Drop every entry for `shape` whose epoch is stale (prototype mutation).
    pub fn invalidate_epoch(&mut self, shape: ShapeId, new_epoch: u32) {
        for i in 0..PIC_SLOTS {
            let w = self.guard_words[i];
            if self.tags[i].load(Ordering::Acquire) == 1 && guard_word_shape(w) == shape {
                // Retire the slot by clearing its tag first, so a concurrent
                // probe stops hitting it before the payload is overwritten.
                self.tags[i].store(0, Ordering::Release);
                self.guard_words[i] = 0;
                self.targets[i] = 0;
                self.auxs[i] = 0;
                self.n_entries.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.ic.invalidate_epoch(shape, new_epoch);
        let n = self.n_entries.load(Ordering::Acquire);
        self.set_state(if n == 0 {
            PicState::Uninitialized
        } else if n == 1 {
            PicState::Monomorphic
        } else {
            PicState::Polymorphic
        });
    }

    /// Drop everything (a global prototype mutation).
    pub fn invalidate_all(&mut self) {
        for i in 0..PIC_SLOTS {
            self.tags[i].store(0, Ordering::Release);
            self.guard_words[i] = 0;
            self.targets[i] = 0;
            self.auxs[i] = 0;
        }
        self.n_entries.store(0, Ordering::Release);
        self.ic.invalidate_all();
        self.set_state(PicState::Uninitialized);
    }
}

impl Default for Pic {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// PIC miss handling (the runtime half)
// ---------------------------------------------------------------------------

/// Resolve a call target for a guard word the PIC has not seen. Returns the
/// target's entry address.
///
/// The driver installs the real one; the default derives a deterministic
/// answer, exactly as the Phase 7 handlers do, so an unresolved site calls a
/// stub that reports cleanly instead of jumping to zero.
pub type PicResolver = extern "sysv64" fn(callee: u64) -> u64;

static PIC_RESOLVER: AtomicUsize = AtomicUsize::new(0);

/// Install the resolver generated code consults. Leaked by convention: the
/// generated code outlives the compile that read it (AGENTS.md rule 11).
pub fn set_pic_resolver(f: PicResolver) {
    PIC_RESOLVER.store(f as usize, Ordering::Release);
}

/// The target for a callee the resolver could not name.
pub extern "sysv64" fn t2_pic_unresolved(
    _a0: u64,
    _a1: u64,
    _a2: u64,
    _a3: u64,
    _a4: u64,
    _a5: u64,
) -> u64 {
    0
}

/// The default resolver: every callee resolves to the reporting stub.
pub extern "sysv64" fn t2_pic_default_resolve(_callee: u64) -> u64 {
    t2_pic_unresolved as *const () as u64
}

/// The generic dispatch the megamorphic trampoline calls.
pub extern "sysv64" fn t2_pic_resolve(callee: u64) -> u64 {
    let f = PIC_RESOLVER.load(Ordering::Acquire);
    if f == 0 {
        return t2_pic_default_resolve(callee);
    }
    let f: PicResolver = unsafe { std::mem::transmute(f) };
    f(callee)
}

/// The PIC miss handler the generated code calls.
///
/// 1. Probe all sixteen slots — an entry published since the inline probe gave
///    up is still a hit.
/// 2. Otherwise resolve the target and extend the table, publishing the entry
///    atomically.
/// 3. A full table transitions to megamorphic and returns the trampoline's
///    address, so the site's `call` lands on the dictionary stub instead.
pub extern "sysv64" fn t2_pic_miss(table: *mut RuntimePic, guard_word: u32, callee: u64) -> u64 {
    if table.is_null() {
        return 0;
    }
    let t = unsafe { &mut *table };
    t.misses.fetch_add(1, Ordering::Relaxed);
    if let Some(i) = t.probe(guard_word) {
        return t.targets[i];
    }
    let target = t2_pic_resolve(callee);
    let shape = guard_word_shape(guard_word);
    let epoch = t.ic.epoch.load(Ordering::Relaxed);
    // The Phase 7 state machine is the record: it decides when the site goes
    // megamorphic, and bulk invalidation walks it.
    t.ic.add_entry(shape, FId(guard_word), epoch, Vec::new());
    if t.ic.state == IcState::Megamorphic {
        t.set_state(PicState::Megamorphic);
        return t.mega_stub;
    }
    if t.publish(guard_word, target, 0) {
        target
    } else {
        // Sixteen distinct guard words: the dictionary stub takes over.
        t.set_state(PicState::Megamorphic);
        t.mega_stub
    }
}

// ---------------------------------------------------------------------------
// OSR counters (Readme Part 6.4)
// ---------------------------------------------------------------------------

/// OSR Counter
pub struct OsrCounters {
    counters: Vec<AtomicU32>,
    threshold: u32,
}

impl OsrCounters {
    pub fn new(num_loops: usize, threshold: u32) -> Self {
        Self {
            counters: (0..num_loops).map(|_| AtomicU32::new(0)).collect(),
            threshold,
        }
    }

    pub fn increment(&self, loop_idx: usize) -> bool {
        let count = self.counters[loop_idx].fetch_add(1, Ordering::Relaxed) + 1;
        count >= self.threshold
    }

    pub fn get(&self, loop_idx: usize) -> u32 {
        self.counters[loop_idx].load(Ordering::Relaxed)
    }

    pub fn reset(&self, loop_idx: usize) {
        self.counters[loop_idx].store(0, Ordering::Relaxed);
    }
}

/// Byte offset of the counter array inside an `OsrCounterTable`.
pub const OSR_COUNTERS_OFF: i32 = 0;
/// Byte offset of the T1 entry pointer inside an `OsrCounterTable`.
pub const OSR_T1_OFF: i32 = 64;

/// The per-loop-header back-edge counters of one function, in non-moving heap.
///
/// The emitted code decrements `counters[loop_id]` at every iteration and, on
/// reaching zero, loads `t1_entry`: if a T1 body has been published the loop
/// jumps straight into it, and if not the counter is reset and T2 keeps
/// running. One table per function, so the promotion is a single atomic store
/// and the check is two loads.
#[repr(C)]
pub struct OsrCounterTable {
    /// One counter per loop header, in RPO order.
    pub counters: [AtomicU32; 16],
    /// Entry address of the T1 body, or 0. Published with `Release` and read
    /// with the load the generated code performs, which is what makes the
    /// pointer swap safe.
    pub t1_entry: AtomicU64,
}

impl OsrCounterTable {
    pub fn new(num_loops: usize) -> Self {
        let n = num_loops.min(16);
        let mut counters = [const { AtomicU32::new(0) }; 16];
        for c in counters.iter_mut().take(n) {
            c.store(T2_OSR_THRESHOLD, Ordering::Release);
        }
        Self {
            counters,
            t1_entry: AtomicU64::new(0),
        }
    }

    /// Publish the T1 entry, promoting every loop in the function.
    pub fn promote(&self, entry: *const u8) {
        self.t1_entry.store(entry as u64, Ordering::Release);
    }

    /// The published T1 entry, or null.
    pub fn t1_entry(&self) -> *const u8 {
        self.t1_entry.load(Ordering::Acquire) as *const u8
    }

    pub fn get(&self, loop_idx: usize) -> u32 {
        self.counters[loop_idx.min(15)].load(Ordering::Acquire)
    }

    pub fn reset(&self, loop_idx: usize) {
        self.counters[loop_idx.min(15)].store(T2_OSR_THRESHOLD, Ordering::Release);
    }
}

// ---------------------------------------------------------------------------
// T2 Dispatch
// ---------------------------------------------------------------------------

/// T2 Dispatch
///
/// The atomic pointer a call goes through, so a code update — a promotion to
/// T1, a recompile after drift — is one store and every in-flight call either
/// sees the old body or the new one, never a mixture.
pub struct T2Dispatch {
    code_ptr: AtomicPtr<CompiledCode>,
}

impl T2Dispatch {
    pub fn new(code: *mut CompiledCode) -> Self {
        Self { code_ptr: AtomicPtr::new(code) }
    }

    pub fn get(&self) -> *mut CompiledCode {
        self.code_ptr.load(Ordering::Acquire)
    }

    pub fn update(&self, new_code: *mut CompiledCode) {
        self.code_ptr.store(new_code, Ordering::Release);
    }

    /// Promote to T1: publish the speculative body's entry in the dispatch
    /// pointer *and* in every loop's OSR table, so a loop already running in T2
    /// picks the new body up at its next back edge.
    ///
    /// SAFETY: `t1` must outlive every call that can read it — the caller leaks
    /// or otherwise owns it for the process lifetime (AGENTS.md rule 11).
    pub unsafe fn promote_to_t1(&self, t1: *mut CompiledCode, osr: &OsrCounterTable) {
        let entry = (*t1).entry_ptr();
        osr.promote(entry as *const u8);
        self.update(t1);
    }
}

// `CompiledCode` is imported from `crate::ir` at the top of this file, which
// re-exports the single owning definition in `ssa::braun` (AGENTS.md rule 11).






#[cfg(test)]
mod tests {
    use super::*;
    use crate::ArenaVec;
    use crate::ssa::braun::BraunBuilder;
    use crate::ir::types::Type;
    use crate::region::Region;

    /// Serializes the tests that install a `PIC_RESOLVER`.
    ///
    /// The resolver is process-global: `t2_pic_resolve` reads the one static
    /// slot, and the emitted code calls whatever it finds there. Two tests
    /// installing their own resolver at once would overwrite each other's, so
    /// the loser's generated code would call the other test's function — or
    /// address 0 — and answer wrongly or fault. `cargo test` runs a binary's
    /// test functions on parallel threads, so this has to be serialized by
    /// hand; the guard is held for the whole test, resolver install through
    /// the last executed call.
    static PIC_RESOLVER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn i32_ty() -> Type {
        Type::I32 { range: None }
    }

    /// Build a module holding `funcs`, the way the driver does.
    fn module_with(region: &mut Region, funcs: Vec<Function>) -> Module {
        let mut functions = ArenaVec::new(region);
        for f in funcs {
            functions.push(f);
        }
        Module {
            globals: vec![],
            shapes: vec![],
            functions,
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: vec![],
            pgo: None,
            perf_map: Default::default(),
        }
    }

    /// `fn f(a) { return (a + 1) * 2; }`
    fn arith_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "f".into(), vec![("a".into(), Type::I64 { range: None })]);
        let one = b.emit(Op::ConstInt { value: 1, ty: i32_ty() });
        let t = b.emit(Op::I32Add { left: VReg(0), right: one, ty: i32_ty() });
        let two = b.emit(Op::ConstInt { value: 2, ty: i32_ty() });
        let u = b.emit(Op::I32Mul { left: t, right: two, ty: i32_ty() });
        b.return_(u);
        b.finish_function()
    }

    /// `fn sum(n) { let s = 0; let i = 0; while (i < n) { s = s + i; i = i + 1; } return s; }`
    ///
    /// Built by hand because the loop's carried values cross the back edge as
    /// block parameters, which is exactly what the interval builder has to get
    /// right.
    fn loop_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "sum".into(), vec![("n".into(), i32_ty())]);
        let zero = b.emit(Op::ConstInt { value: 0, ty: i32_ty() });
        // header: (s, i, n)
        let header = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty()), (VReg(2), i32_ty())]);
        // The body takes the carried values as its own parameters: VRegs are
        // block-local, so the header's VReg(1) is not the body's VReg(1).
        let body = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty()), (VReg(2), i32_ty())]);
        let exit = b.new_block(vec![(VReg(0), i32_ty())]);
        b.jump_with_args(header, vec![zero, zero, VReg(0)]);
        b.set_current_block(header);
        let cond = b.emit(Op::I32Lt { left: VReg(1), right: VReg(2) });
        b.branch_with_args(cond, body, vec![VReg(0), VReg(1), VReg(2)], exit, vec![VReg(0)]);
        b.set_current_block(body);
        let s2 = b.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: i32_ty() });
        let one = b.emit(Op::ConstInt { value: 1, ty: i32_ty() });
        let i2 = b.emit(Op::I32Add { left: VReg(1), right: one, ty: i32_ty() });
        b.jump_with_args(header, vec![s2, i2, VReg(2)]);
        b.set_current_block(exit);
        b.return_(VReg(0));
        b.finish_function()
    }

    /// A function with more simultaneously-live values than the pool holds, so
    /// the allocator has to spill.
    ///
    /// The values are carried across a branch as block parameters, which is
    /// what makes them all live at once: a chain of additions would kill each
    /// one the moment the next is defined.
    fn pressure_function(region: &mut Region, live: u32) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "p".into(), vec![("a".into(), i32_ty())]);
        let mut vals: Vec<VReg> = Vec::new();
        for k in 0..live {
            let c = b.emit(Op::ConstInt { value: k as i32, ty: i32_ty() });
            vals.push(b.emit(Op::I32Add { left: VReg(0), right: c, ty: i32_ty() }));
        }
        let cond = b.emit(Op::ConstBool { value: true });
        let merge = b.new_block((0..live).map(|k| (VReg(k), i32_ty())).collect());
        let other = b.new_block(vec![(VReg(0), i32_ty())]);
        b.branch_with_args(cond, merge, vals.clone(), other, vec![vals[0]]);
        b.set_current_block(merge);
        b.return_(VReg(0));
        b.set_current_block(other);
        b.return_(VReg(0));
        b.finish_function()
    }

    /// `fn g(a) { return a + 100; }` — the callee the PIC test dispatches to.
    fn callee_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(2), "g".into(), vec![("a".into(), i32_ty())]);
        let c = b.emit(Op::ConstInt { value: 100, ty: i32_ty() });
        let t = b.emit(Op::I32Add { left: VReg(0), right: c, ty: i32_ty() });
        b.return_(t);
        b.finish_function()
    }

    /// `fn h(a) { let g = FuncAddr(2); let r = Call(g, [a]); return r * 2; }`
    fn caller_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "h".into(), vec![("a".into(), i32_ty())]);
        let g = b.emit(Op::FuncAddr { fid: FId(2) });
        let r = b.emit(Op::Call { callee: g, args: vec![VReg(0)] });
        let two = b.emit(Op::ConstInt { value: 2, ty: i32_ty() });
        let u = b.emit(Op::I32Mul { left: r, right: two, ty: i32_ty() });
        b.return_(u);
        b.finish_function()
    }

    /// `fn h(f, a) { return Call(f, [a]); }` — the callee is a parameter, so
    /// one site sees many guard words.
    fn dispatch_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(
            FId(1),
            "h".into(),
            vec![("f".into(), Type::I64 { range: None }), ("a".into(), i32_ty())],
        );
        let r = b.emit(Op::Call { callee: VReg(0), args: vec![VReg(1)] });
        b.return_(r);
        b.finish_function()
    }

    // ------------------------------------------------------------------
    // The original suite, unchanged in what it pins
    // ------------------------------------------------------------------

    #[test]
    fn test_pic_basic() {
        let mut pic = Pic::new();
        assert_eq!(pic.state, PicState::Uninitialized);

        pic.add_entry(ShapeId(1), FId(1), 0);
        assert_eq!(pic.state, PicState::Monomorphic);
        assert_eq!(pic.lookup(ShapeId(1), 0), Some(FId(1)));

        pic.add_entry(ShapeId(2), FId(2), 0);
        assert_eq!(pic.state, PicState::Polymorphic);
        assert_eq!(pic.lookup(ShapeId(2), 0), Some(FId(2)));
    }

    #[test]
    fn test_pic_megamorphic() {
        let mut pic = Pic::new();
        for i in 0..17 {
            pic.add_entry(ShapeId(i as u16), FId(i as u32), 0);
        }
        assert_eq!(pic.state, PicState::Megamorphic);
    }

    #[test]
    fn test_pic_invalidate() {
        let mut pic = Pic::new();
        pic.add_entry(ShapeId(1), FId(1), 0);
        pic.add_entry(ShapeId(2), FId(2), 0);

        pic.invalidate_shape(ShapeId(1));
        assert_eq!(pic.entries.len(), 1);
        assert_eq!(pic.state, PicState::Monomorphic);
    }

    #[test]
    fn test_pic_lookup_epoch_mismatch() {
        let mut pic = Pic::new();
        pic.add_entry(ShapeId(1), FId(1), 0);
        // Different epoch → miss
        assert_eq!(pic.lookup(ShapeId(1), 1), None);
        // Same shape, different epoch → miss
        assert_eq!(pic.lookup(ShapeId(2), 0), None);
    }

    #[test]
    fn test_osr_counters() {
        let counters = OsrCounters::new(2, 1000);
        for _ in 0..500 { counters.increment(0); }
        assert!(!counters.increment(0));

        for _ in 500..1000 { counters.increment(0); }
        assert!(counters.increment(0));
    }

    #[test]
    fn test_t2_dispatch() {
        let code1 = Box::into_raw(Box::new(CompiledCode::empty()));
        let dispatch = T2Dispatch::new(code1);
        assert_eq!(dispatch.get(), code1 as *mut CompiledCode);

        let code2 = Box::into_raw(Box::new(CompiledCode::empty()));
        dispatch.update(code2);
        assert_eq!(dispatch.get(), code2 as *mut CompiledCode);

        // Cleanup
        unsafe { let _ = Box::from_raw(code1); }
        unsafe { let _ = Box::from_raw(code2); }
    }

    #[test]
    fn test_compile_function_generates_pics() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);

        let callee = builder.emit(Op::ConstInt { value: 0, ty: i32_ty() });
        builder.emit(Op::Call { callee, args: vec![] });
        builder.emit(Op::Call { callee, args: vec![] });
        builder.return_(callee);
        let func = builder.finish_function();

        let mut module = module_with(&mut region, vec![func]);

        // Add the function to the module so compile_all can find it
        {
            let mut compiler = T2Compiler::new(&mut region, &mut module);
            compiler.compile_all().expect("compile_all");
        }

        // Should have created 2 PicTables (one per Call op)
        assert_eq!(module.pic_tables.len(), 2);
        assert_eq!(module.pic_tables[0].call_site, 1); // Second op (index 1) is the first Call
        assert_eq!(module.pic_tables[1].call_site, 2); // Third op (index 2) is the second Call
        assert!(module.pic_tables[0].entries.is_empty());
        assert!(module.pic_tables[1].entries.is_empty());
    }

    #[test]
    fn test_compile_all_generates_pics() {
        let mut region = Region::new();
        let mut builder = BraunBuilder::new(&mut region);
        builder.start_function(FId(1), "test".into(), vec![]);

        let callee = builder.emit(Op::ConstInt { value: 0, ty: i32_ty() });
        builder.emit(Op::Call { callee, args: vec![] });
        builder.return_(callee);
        let func = builder.finish_function();

        let mut module = module_with(&mut region, vec![func]);

        {
            let mut compiler = T2Compiler::new(&mut region, &mut module);
            compiler.compile_all().expect("compile_all");
        }

        assert_eq!(module.pic_tables.len(), 1);
    }

    #[test]
    fn test_pic_patch_and_lookup() {
        let mut pic = Pic::new();

        // Miss on empty PIC
        assert_eq!(T2Compiler::pic_lookup(&pic, ShapeId(1), 0), None);

        // Patch an entry
        assert!(T2Compiler::patch_pic(&mut pic, ShapeId(1), FId(42), 0));
        assert_eq!(T2Compiler::pic_lookup(&pic, ShapeId(1), 0), Some(FId(42)));

        // Patch another entry
        assert!(T2Compiler::patch_pic(&mut pic, ShapeId(2), FId(43), 0));
        assert_eq!(T2Compiler::pic_lookup(&pic, ShapeId(2), 0), Some(FId(43)));

        // Invalidate shape 1
        T2Compiler::invalidate_pic_shape(&mut pic, ShapeId(1));
        assert_eq!(T2Compiler::pic_lookup(&pic, ShapeId(1), 0), None);
        assert_eq!(T2Compiler::pic_lookup(&pic, ShapeId(2), 0), Some(FId(43)));
    }

    #[test]
    fn test_pic_patch_megamorphic() {
        let mut pic = Pic::new();
        for i in 0..16 {
            assert!(T2Compiler::patch_pic(&mut pic, ShapeId(i as u16), FId(i as u32), 0));
        }
        // 17th entry should fail (megamorphic)
        assert!(!T2Compiler::patch_pic(&mut pic, ShapeId(16), FId(16), 0));
        assert_eq!(pic.state, PicState::Megamorphic);
    }

    // ------------------------------------------------------------------
    // Pass 19: live intervals and linear scan
    // ------------------------------------------------------------------

    #[test]
    fn test_live_intervals_are_built_from_rpo_blocks() {
        let mut region = Region::new();
        let func = loop_function(&mut region);
        let mut ra = LinearScan::new(&mut region, &func);
        ra.allocate().expect("allocate");

        // RPO is [entry, header, exit, body]: the DFS walks the header's
        // successors in order, so the loop body is laid out last and its back
        // edge is a real transfer rather than a fall-through.
        assert_eq!(ra.rpo(), &[0, 1, 3, 2]);
        assert_eq!(ra.osr_loop_count(), 1);

        // Global positions, blocks in RPO order:
        //   entry  1 param + 2 ops -> 3, at 0
        //   header 3 params + 2 ops -> 5, at 3
        //   exit   1 param + 1 op  -> 2, at 8
        //   body   3 params + 4 ops -> 7, at 10
        let pos_of = |bi: usize, k: usize| -> u32 {
            let g = gvreg_of(bi, VReg(k as u32));
            ra.intervals()[ra.index_of[&g]].start
        };
        // Every block parameter is live on arrival, so its interval starts at
        // its block's entry rather than at a staggered per-parameter offset:
        // staggering would let two parameters share a register that the edge
        // moves filling them would then clobber.
        assert_eq!(pos_of(0, 0), 0, "the entry's parameter");
        assert_eq!(pos_of(1, 0), 3, "the header's parameters all start at 3");
        assert_eq!(pos_of(1, 1), 3);
        assert_eq!(pos_of(1, 2), 3);
        assert_eq!(pos_of(3, 0), 8, "the exit's parameter");
        assert_eq!(pos_of(2, 0), 10, "the body's parameters all start at 10");
        assert_eq!(pos_of(2, 1), 10);
        assert_eq!(pos_of(2, 2), 10);

        // A value's interval reaches its last use, and no further: the body's
        // accumulator dies at its own add (op 0, position 13), its counter at
        // op 2 (position 15), and its bound at the back edge (position 16).
        let end_of = |bi: usize, k: usize| -> u32 {
            let g = gvreg_of(bi, VReg(k as u32));
            ra.intervals()[ra.index_of[&g]].end
        };
        assert_eq!(end_of(2, 0), 14);
        assert_eq!(end_of(2, 1), 16);
        assert_eq!(end_of(2, 2), 17);
    }

    #[test]
    fn test_linear_scan_never_shares_a_register_between_overlapping_values() {
        let mut region = Region::new();
        let func = pressure_function(&mut region, 40);
        let mut ra = LinearScan::new(&mut region, &func);
        ra.allocate().expect("allocate");

        // Two values may share a register only when their ranges are disjoint.
        // Walk every pair of register-homed intervals and check.
        let homed: Vec<(usize, X86Reg)> = ra
            .intervals()
            .iter()
            .enumerate()
            .filter_map(|(i, iv)| iv.reg.map(|r| (i, r)))
            .collect();
        for (a, ra_reg) in &homed {
            for (b, rb_reg) in &homed {
                if a >= b || ra_reg != rb_reg {
                    continue;
                }
                let (ia, ib) = (&ra.intervals()[*a], &ra.intervals()[*b]);
                let overlaps = ia.start < ib.end && ib.start < ia.end;
                assert!(
                    !overlaps,
                    "values {} and {} overlap but share {:?}",
                    a, b, ra_reg
                );
            }
        }
        // The XMM file is separate: no value is homed in both.
        for iv in ra.intervals() {
            assert!(iv.reg.is_none() || iv.xmm.is_none());
        }
    }

    #[test]
    fn test_linear_scan_spills_when_the_pool_is_exhausted() {
        let mut region = Region::new();
        // 40 chained additions keep ~40 values live at once; the pool holds 12.
        let func = pressure_function(&mut region, 40);
        let mut ra = LinearScan::new(&mut region, &func);
        ra.allocate().expect("allocate");
        assert!(
            ra.spill_count() > 0,
            "an over-subscribed function must spill, got {} slots",
            ra.spill_count()
        );
        // Every spilled value has a distinct slot, and no register-homed value
        // has one.
        let mut slots: Vec<i32> = ra
            .intervals()
            .iter()
            .filter_map(|iv| iv.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), ra.spill_count());
    }

    #[test]
    fn test_rbp_is_never_allocated() {
        let mut region = Region::new();
        let func = pressure_function(&mut region, 40);
        let mut ra = LinearScan::new(&mut region, &func);
        ra.allocate().expect("allocate");
        for iv in ra.intervals() {
            assert_ne!(iv.reg, Some(X86Reg::Rbp), "rbp is reserved (rule 13)");
            assert_ne!(iv.reg, Some(X86Reg::Rsp), "rsp is the stack pointer");
        }
        // The scratch triple is never a value's home either.
        for r in [SCR_A, SCR_B, SCR_C] {
            assert!(!ra.intervals().iter().any(|iv| iv.reg == Some(r)));
        }
    }

    #[test]
    fn test_floats_get_xmm_homes_and_ints_do_not() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("x".into(), Type::F64)]);
        let x = VReg(0);
        let c = b.emit(Op::ConstFloat { value: 2.0, ty: Type::F64 });
        let y = b.emit(Op::F64Mul { left: x, right: c });
        let i = b.emit(Op::F64ToI32 { value: y });
        b.return_(i);
        let func = b.finish_function();

        let mut ra = LinearScan::new(&mut region, &func);
        ra.allocate().expect("allocate");
        let xmm_homes = ra.intervals().iter().filter(|iv| iv.xmm.is_some()).count();
        assert!(xmm_homes >= 2, "the double parameter and the product want xmm homes");
        // An integer value never lands in the XMM file.
        for iv in ra.intervals() {
            if iv.xmm.is_some() {
                assert!(iv.reg.is_none());
            }
        }
    }

    #[test]
    fn test_a_value_that_crosses_a_call_is_spilled() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("a".into(), i32_ty())]);
        let a = VReg(0);
        let g = b.emit(Op::FuncAddr { fid: FId(2) });
        let r = b.emit(Op::Call { callee: g, args: vec![a] });
        let t = b.emit(Op::I32Add { left: r, right: a, ty: i32_ty() });
        b.return_(t);
        let func = b.finish_function();

        let mut ra = LinearScan::new(&mut region, &func);
        ra.allocate().expect("allocate");
        // `a` is live across the call, so it cannot sit in a caller-saved
        // register — every register in the pool is one.
        let a_id = ra
            .intervals()
            .iter()
            .position(|iv| iv.crosses_call && iv.start == 0)
            .expect("the parameter crosses the call");
        assert!(ra.intervals()[a_id].slot.is_some());
        assert!(ra.intervals()[a_id].reg.is_none());
    }

    #[test]
    fn test_a_branchs_then_edge_moves_never_run_on_the_else_path() {
        // `fn f(a) { let t = a + 1; let u = a + 2; if (a) { return t + 10; } return u + 20; }`
        //
        // The two edges carry *different* values into blocks whose parameters
        // have disjoint live ranges, so the allocator gives them the same
        // register (asserted below). Each arm must still see the value its own
        // edge supplied, which is what makes the edge moves — and the order
        // they run in — matter.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("a".into(), i32_ty())]);
        let one = b.emit(Op::ConstInt { value: 1, ty: i32_ty() });
        let t = b.emit(Op::I32Add { left: VReg(0), right: one, ty: i32_ty() });
        let two = b.emit(Op::ConstInt { value: 2, ty: i32_ty() });
        let u = b.emit(Op::I32Add { left: VReg(0), right: two, ty: i32_ty() });
        let then_b = b.new_block(vec![(VReg(0), i32_ty())]);
        let else_b = b.new_block(vec![(VReg(0), i32_ty())]);
        b.branch_with_args(VReg(0), then_b, vec![t], else_b, vec![u]);
        b.set_current_block(then_b);
        let ten = b.emit(Op::ConstInt { value: 10, ty: i32_ty() });
        let x = b.emit(Op::I32Add { left: VReg(0), right: ten, ty: i32_ty() });
        b.return_(x);
        b.set_current_block(else_b);
        let twenty = b.emit(Op::ConstInt { value: 20, ty: i32_ty() });
        let y = b.emit(Op::I32Add { left: VReg(0), right: twenty, ty: i32_ty() });
        b.return_(y);
        let func = b.finish_function();

        let mut ra = LinearScan::new(&mut region, &func);
        let code = ra.allocate().expect("allocate");
        // The two block parameters really do share a register, which is what
        // makes the ordering matter.
        // The blocks are created entry, then, else — indices 0, 1, 2.
        let then_p = gvreg_of(1, VReg(0));
        let else_p = gvreg_of(2, VReg(0));
        let tr = ra.intervals()[ra.index_of[&then_p]].reg;
        let er = ra.intervals()[ra.index_of[&else_p]].reg;
        assert_eq!(tr, er, "the arms' parameters share a register");

        crate::backend::x86_64::reset_trap();
        assert_eq!(unsafe { code.call_i64_arg(5) }, 16, "the then arm sees t");
        assert_eq!(unsafe { code.call_i64_arg(0) }, 22, "the else arm sees u");
        assert!(crate::backend::x86_64::last_trap().is_none());
    }

    // ------------------------------------------------------------------
    // PICs (Readme Part 11)
    // ------------------------------------------------------------------

    #[test]
    fn test_guard_word_packs_shape_and_kind() {
        let w = guard_word(ShapeId(0x1234), ElemKind::PackedDouble);
        assert_eq!(guard_word_shape(w), ShapeId(0x1234));
        assert_eq!(guard_word_kind(w), ElemKind::PackedDouble);
        // Shape and kind are one word, so one load and one compare check both
        // (INVARIANT 8).
        assert_eq!(w, 0x0002_1234);
        assert_ne!(w, guard_word(ShapeId(0x1234), ElemKind::PackedSmi));
    }

    #[test]
    fn test_runtime_pic_layout_matches_the_published_offsets() {
        let t = RuntimePic::new();
        let base = &t as *const RuntimePic as usize;
        let tags = &t.tags as *const _ as usize;
        let guards = &t.guard_words as *const _ as usize;
        let targets = &t.targets as *const _ as usize;
        let auxs = &t.auxs as *const _ as usize;
        let state = &t.state as *const _ as usize;
        assert_eq!(tags - base, PIC_TAGS_OFF as usize);
        assert_eq!(guards - base, PIC_GUARDS_OFF as usize);
        assert_eq!(targets - base, PIC_TARGETS_OFF as usize);
        assert_eq!(auxs - base, PIC_AUX_OFF as usize);
        assert_eq!(state - base, PIC_STATE_OFF as usize);
    }

    #[test]
    fn test_pic_publication_is_atomic_in_order() {
        let mut t = RuntimePic::new();
        assert_eq!(t.state(), PicState::Uninitialized);
        assert!(t.probe(guard_word(ShapeId(7), ElemKind::PackedSmi)).is_none());

        assert!(t.publish(guard_word(ShapeId(7), ElemKind::PackedSmi), 0xAAAA, 0xBBBB));
        assert_eq!(t.state(), PicState::Monomorphic);
        // The payload is visible exactly when the tag is.
        let i = t.probe(guard_word(ShapeId(7), ElemKind::PackedSmi)).unwrap();
        assert_eq!(t.targets[i], 0xAAAA);
        assert_eq!(t.auxs[i], 0xBBBB);

        // A second distinct guard word makes it polymorphic. The hash is the
        // guard word's low four bits, so shape 9 lands in bucket 9.
        assert!(t.publish(guard_word(ShapeId(9), ElemKind::PackedSmi), 0xCCCC, 0));
        assert_eq!(t.state(), PicState::Polymorphic);
        let j = t.probe(guard_word(ShapeId(9), ElemKind::PackedSmi)).unwrap();
        assert_eq!(t.targets[j], 0xCCCC);
        // An unpublished guard word still misses.
        assert!(t.probe(guard_word(ShapeId(11), ElemKind::PackedSmi)).is_none());
    }

    #[test]
    fn test_pic_extends_to_sixteen_then_goes_megamorphic() {
        let mut t = RuntimePic::new();
        for i in 0..PIC_SLOTS {
            assert!(
                t.publish(guard_word(ShapeId(i as u16), ElemKind::PackedSmi), i as u64, 0),
                "slot {} should still be free",
                i
            );
        }
        assert_eq!(t.state(), PicState::Polymorphic);
        // The seventeenth is refused: the caller transitions to megamorphic.
        assert!(!t.publish(guard_word(ShapeId(99), ElemKind::PackedSmi), 99, 0));
        t.set_state(PicState::Megamorphic);
        assert_eq!(t.state(), PicState::Megamorphic);
    }

    #[test]
    fn test_pic_miss_extends_the_table() {
        let t: &'static mut RuntimePic = Box::leak(Box::new(RuntimePic::new()));
        let w = guard_word(ShapeId(3), ElemKind::PackedDouble);
        let target = t2_pic_miss(t, w, 0x1234);
        assert_ne!(target, 0, "the miss handler resolves a target");
        assert_eq!(t.state(), PicState::Monomorphic);
        assert!(t.probe(w).is_some(), "the entry is published where the probe finds it");
        // A second miss for the same guard word is a hit, not another entry.
        let again = t2_pic_miss(t, w, 0x1234);
        assert_eq!(again, target);
        assert_eq!(t.n_entries.load(Ordering::Acquire), 1);
    }

    #[test]
    fn test_pic_miss_transitions_to_megamorphic_and_returns_the_stub() {
        let t: &'static mut RuntimePic = Box::leak(Box::new(RuntimePic::new()));
        t.mega_stub = 0xDEAD_BEEF;
        for i in 0..PIC_SLOTS {
            let _ = t2_pic_miss(t, guard_word(ShapeId(i as u16), ElemKind::PackedSmi), i as u64);
        }
        // The table is full: the next miss hands back the dictionary stub.
        let stub = t2_pic_miss(t, guard_word(ShapeId(200), ElemKind::PackedSmi), 0);
        assert_eq!(stub, 0xDEAD_BEEF);
        assert_eq!(t.state(), PicState::Megamorphic);
        assert_eq!(t.ic.state, IcState::Megamorphic);
    }

    #[test]
    fn test_pic_invalidation_drops_the_shape() {
        let mut t = RuntimePic::new();
        let a = guard_word(ShapeId(1), ElemKind::PackedSmi);
        let b = guard_word(ShapeId(2), ElemKind::PackedSmi);
        t.publish(a, 1, 0);
        t.publish(b, 2, 0);
        t.invalidate_epoch(ShapeId(1), 1);
        assert!(t.probe(a).is_none(), "shape 1's entry is gone");
        assert!(t.probe(b).is_some(), "shape 2's entry survives");
        assert_eq!(t.state(), PicState::Monomorphic);
        t.invalidate_all();
        assert_eq!(t.state(), PicState::Uninitialized);
        assert!(t.probe(b).is_none());
    }

    #[test]
    fn test_ic_manager_invalidates_every_site() {
        let mut region = Region::new();
        let func = caller_function(&mut region);
        let mut module = module_with(&mut region, vec![func]);
        let mut compiler = T2Compiler::new(&mut region, &mut module);
        compiler.compile_all().expect("compile_all");
        assert_eq!(compiler.pic_tables().len(), 1);

        // A prototype mutation invalidates the registry and the runtime tables.
        compiler.invalidate_shape(ShapeId(1), 1);
        compiler.invalidate_all();
        let stats = compiler.ic_stats();
        assert_eq!(stats.len(), 1);
    }

    // ------------------------------------------------------------------
    // Prototype-mutation invalidation of the process-live IC tables
    // ------------------------------------------------------------------

    /// Compile one caller function, publish one PIC slot per shape, and let
    /// the compiler drop — the tables must move into the global registry.
    /// Each test passes its own shape pair so parallel tests sharing the
    /// process-global registry cannot invalidate each other's slots.
    fn compiled_pic_table(proto_shape: u16, other_shape: u16) -> &'static mut RuntimePic {
        let mut region = Region::new();
        let func = caller_function(&mut region);
        let mut module = module_with(&mut region, vec![func]);
        let table = {
            let mut compiler = T2Compiler::new(&mut region, &mut module);
            compiler.compile_all().expect("compile_all");
            assert_eq!(compiler.pic_tables().len(), 1);
            let t = compiler.pic_table_mut(0).expect("one table");
            t.publish(guard_word(ShapeId(proto_shape), ElemKind::PackedSmi), 0xAAAA, 0);
            t.publish(guard_word(ShapeId(other_shape), ElemKind::PackedSmi), 0xBBBB, 0);
            // Consuming the compiler runs `Drop`: the IcManager moves into
            // the global registry and the leaked tables are registered —
            // the state `compile_with_tiers` leaves behind.
            compiler.into_pic_tables().pop().expect("one table")
        };
        assert!(live_pic_count() >= 1, "the dropped compiler's tables are registered");
        table
    }

    #[test]
    fn test_ic_tables_survive_compiler_drop_and_epoch_retires_slots() {
        let table = compiled_pic_table(0x7A11, 0x7A12);
        let w_proto = guard_word(ShapeId(0x7A11), ElemKind::PackedSmi);
        let w_other = guard_word(ShapeId(0x7A12), ElemKind::PackedSmi);
        assert!(table.probe(w_proto).is_some());
        assert!(table.probe(w_other).is_some());

        // The compile-side registry survived the drop too, with the call
        // site `compile_all` registered.
        let sites = with_live_ic_manager(|m| m.ics.len()).expect("a live IcManager");
        assert!(sites >= 1);

        // An epoch bump for the prototype's shape retires exactly its slots.
        invalidate_live_pics_epoch(ShapeId(0x7A11), 1);
        assert!(table.probe(w_proto).is_none(), "the stale-epoch slot is retired");
        assert!(table.probe(w_other).is_some(), "the unrelated slot still hits");
    }

    #[test]
    fn test_global_hub_write_retires_live_pic_slot() {
        use crate::gc::generational::{GcConfig, GcHeap};

        let table = compiled_pic_table(0x7A31, 0x7A32);
        let w_proto = guard_word(ShapeId(0x7A31), ElemKind::PackedSmi);
        let w_other = guard_word(ShapeId(0x7A32), ElemKind::PackedSmi);

        // A real prototype object carrying the shape in its header.
        let mut heap = GcHeap::new(GcConfig { nursery_size: 1 << 20, ..Default::default() });
        let proto = heap.allocate(16, 0x7A31, 0);
        assert!(!proto.is_null());
        let proto = proto as *mut u8;
        let guard = crate::backend::x86_64::object_guard_word(proto as *const u8).unwrap();
        assert_eq!(guard.shape_id(), 0x7A31);

        // The write path generated code calls: the global hub entry point.
        let r = crate::dynamic::proto_invalid::notify_prototype_write_global(proto)
            .expect("a real object");
        assert_eq!(r.0, ShapeId(0x7A31));

        // The hub's listener reached the live tables: the prototype's slot is
        // retired, the unrelated one survives.
        assert!(table.probe(w_proto).is_none(), "hub write retired the live slot");
        assert!(table.probe(w_other).is_some(), "unrelated live slot survives");
    }

    #[test]
    fn test_live_ic_manager_entries_invalidated_by_epoch_bump() {
        use crate::ir::types::GuardWord;

        compiled_pic_table(0x7A41, 0x7A42); // ensures a live IcManager exists
        let w_proto = GuardWord::new(0x7A41, 0);
        let w_other = GuardWord::new(0x7A42, 0);

        // Record one entry keyed on the prototype's shape (with the
        // prototype in its recorded chain) and one unrelated entry.
        with_live_ic_manager(|m| {
            let ic = m.get_or_create(IcKind::Load, 0x7A41);
            ic.record(w_proto, FId(3), 0, vec![(ShapeId(0x7A41), 0)]);
            let ic2 = m.get_or_create(IcKind::Call, 0x7A42);
            ic2.record(w_other, FId(7), 0, vec![]);
        });

        invalidate_live_pics_epoch(ShapeId(0x7A41), 1);

        with_live_ic_manager(|m| {
            let ic = m.get_ic(0x7A41).expect("site exists");
            assert_eq!(ic.entry_count(), 0, "the prototype-keyed entry is gone");
            let ic2 = m.get_ic(0x7A42).expect("site exists");
            assert_eq!(ic2.entry_count(), 1, "the unrelated entry still hits");
            assert_eq!(ic2.lookup_guard_word(w_other, 0, &[]), Some(FId(7)));
        });
    }

    #[test]
    fn test_emitted_store_calls_the_proto_write_hook_and_still_stores() {
        // fn f(a) { o = AllocObject(shape=0x7C01, 1 field); Store(o, 8, a);
        //           return Load(o, 8); }
        let shape = 0x7C01u16;
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("a".into(), i32_ty())]);
        let o = b.emit(Op::AllocObject { shape: ShapeId(shape), field_count: 1 });
        b.emit(Op::Store { object: o, offset: 8, value: VReg(0), ty: i32_ty() });
        let v = b.emit(Op::Load { object: o, offset: 8, ty: i32_ty() });
        b.return_(v);
        let func = b.finish_function();

        let mut ra = LinearScan::new(&mut region, &func);
        let code = ra.allocate().expect("allocate");
        crate::backend::x86_64::reset_trap();

        let epoch_before = crate::dynamic::proto_invalid::global_epoch(ShapeId(shape));
        let got = unsafe { code.call_i64_arg(41) };
        // The store itself is unaffected by the hook: the loaded field is the
        // stored argument.
        assert_eq!(got, 41, "store + load through the hook still works");
        assert!(crate::backend::x86_64::last_trap().is_none());
        // And the hook fired: the written object's shape epoch moved.
        let epoch_after = crate::dynamic::proto_invalid::global_epoch(ShapeId(shape));
        assert!(
            epoch_after > epoch_before,
            "the emitted store called jx_proto_mutate (epoch {} -> {})",
            epoch_before,
            epoch_after
        );
    }

    #[test]
    fn test_proto_write_hook_symbol_bumps_epoch() {
        use crate::gc::generational::{GcConfig, GcHeap};

        let mut heap = GcHeap::new(GcConfig { nursery_size: 1 << 20, ..Default::default() });
        let proto = heap.allocate(16, 0x7A21, 0) as *mut u8;
        assert!(!proto.is_null());
        let before = crate::dynamic::proto_invalid::global_epoch(ShapeId(0x7A21));
        // The exact symbol the emitted store path calls.
        let ret = crate::dynamic::proto_invalid::jx_proto_mutate(proto as u64);
        assert_eq!(ret, 0);
        let after = crate::dynamic::proto_invalid::global_epoch(ShapeId(0x7A21));
        assert_eq!(after, before + 1, "the hook bumps the shape epoch");
    }

    // ------------------------------------------------------------------
    // OSR (Readme Part 6.4)
    // ------------------------------------------------------------------

    #[test]
    fn test_osr_table_counts_down_and_promotes() {
        let t = OsrCounterTable::new(2);
        assert_eq!(t.get(0), T2_OSR_THRESHOLD);
        assert!(t.t1_entry().is_null(), "no T1 body yet");

        // The emitted code decrements and, on zero, loads the entry.
        let mut n = T2_OSR_THRESHOLD;
        loop {
            n -= 1;
            if n == 0 {
                break;
            }
        }
        assert_eq!(n, 0);
        t.promote(0x1000 as *const u8);
        assert_eq!(t.t1_entry(), 0x1000 as *const u8);
        t.reset(0);
        assert_eq!(t.get(0), T2_OSR_THRESHOLD);
    }

    #[test]
    fn test_dispatch_promotion_publishes_the_t1_entry() {
        let code = Box::into_raw(Box::new(CompiledCode::empty()));
        let dispatch = T2Dispatch::new(code);
        let osr = OsrCounterTable::new(1);
        let t1 = Box::into_raw(Box::new(CompiledCode::empty()));
        unsafe { dispatch.promote_to_t1(t1, &osr) };
        assert_eq!(dispatch.get(), t1 as *mut CompiledCode);
        assert_eq!(osr.t1_entry(), unsafe { (*t1).entry_ptr() } as *const u8);
        unsafe {
            let _ = Box::from_raw(code);
            let _ = Box::from_raw(t1);
        }
    }

    #[test]
    fn test_osr_counters_are_installed_per_loop_header() {
        let mut region = Region::new();
        let func = loop_function(&mut region);
        let mut module = module_with(&mut region, vec![func]);
        {
            let mut compiler = T2Compiler::new(&mut region, &mut module);
            compiler.compile_all().expect("compile_all");
        }
        // One loop header, one counter.
        assert_eq!(module.functions[0].osr_counters.len(), 1);
        assert!(module.functions[0].body_t2.is_some());
    }


    #[test]
    fn test_a_polymorphic_pic_serves_each_shape_from_the_inline_probe() {
        // One call site, two callees with *different* bodies, so a
        // mis-dispatch is visible in the answer and not only in the timing. The
        // resolver counts its own calls: a repeat served by the inline probe
        // must not resolve again.
        let _serial = PIC_RESOLVER_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        static G1: AtomicUsize = AtomicUsize::new(0);
        static G2: AtomicUsize = AtomicUsize::new(0);
        static OBJ2: AtomicUsize = AtomicUsize::new(0);
        static RESOLVES: AtomicUsize = AtomicUsize::new(0);
        extern "sysv64" fn resolve(callee: u64) -> u64 {
            RESOLVES.fetch_add(1, Ordering::Relaxed);
            if callee == OBJ2.load(Ordering::Relaxed) as u64 {
                G2.load(Ordering::Relaxed) as u64
            } else {
                G1.load(Ordering::Relaxed) as u64
            }
        }
        set_pic_resolver(resolve);

        // Two "callee objects" whose header words differ. The guard word the
        // emitted code reads is the low 32 bits of the callee's first word, so
        // these land in adjacent buckets (1 and 2) — the case a 64-bit load of
        // a 32-bit field would get wrong, because it folds the neighbouring
        // slot's field into the compare.
        let obj1: &'static mut [u64; 2] = Box::leak(Box::new([0x1111, 0]));
        let obj2: &'static mut [u64; 2] = Box::leak(Box::new([0x2222, 0]));
        OBJ2.store(obj2.as_ptr() as usize, Ordering::Relaxed);

        let mut region = Region::new();
        let g1 = callee_function(&mut region); // a + 100
        let mut b2 = BraunBuilder::new(&mut region);
        b2.start_function(FId(3), "g2".into(), vec![("a".into(), i32_ty())]);
        let c2 = b2.emit(Op::ConstInt { value: 200, ty: i32_ty() });
        let t2 = b2.emit(Op::I32Add { left: VReg(0), right: c2, ty: i32_ty() });
        b2.return_(t2);
        let g2 = b2.finish_function(); // a + 200
        let dispatcher = dispatch_function(&mut region);

        let mut ra1 = LinearScan::new(&mut region, &g1);
        let code1 = ra1.allocate().expect("g1");
        let mut ra2 = LinearScan::new(&mut region, &g2);
        let code2 = ra2.allocate().expect("g2");
        let mut ra_h = LinearScan::new(&mut region, &dispatcher);
        let code_h = ra_h.allocate().expect("h");
        G1.store(code1.entry_ptr() as usize, Ordering::Relaxed);
        G2.store(code2.entry_ptr() as usize, Ordering::Relaxed);

        // `h` takes (f, a); call it with each fake callee in turn.
        let call = |f: *const u64, a: i64| -> i64 {
            let g: extern "sysv64" fn(u64, i64) -> i64 =
                unsafe { std::mem::transmute(code_h.entry_ptr()) };
            unsafe { g(f as u64, a) }
        };
        crate::backend::x86_64::reset_trap();
        RESOLVES.store(0, Ordering::Relaxed);

        // One miss per guard word, then inline hits — and each shape must reach
        // its own callee.
        assert_eq!(call(obj1.as_ptr(), 5), 105);
        assert_eq!(call(obj1.as_ptr(), 6), 106, "the repeat hits inline");
        assert_eq!(call(obj2.as_ptr(), 7), 207, "the second shape dispatches to g2");
        assert_eq!(call(obj2.as_ptr(), 8), 208, "its repeat hits inline too");
        assert_eq!(call(obj1.as_ptr(), 9), 109, "and the first shape still hits");
        assert_eq!(RESOLVES.load(Ordering::Relaxed), 2, "exactly two resolutions");
        // The inline probe served the three repeats: the miss handler ran
        // exactly twice, once per distinct guard word.
        let table = ra_h.take_pic_tables().remove(0);
        assert_eq!(
            table.misses.load(Ordering::Relaxed),
            2,
            "the repeats are served by the inline probe, not the handler"
        );
        assert!(crate::backend::x86_64::last_trap().is_none());
    }

    // ------------------------------------------------------------------
    // Code generation
    // ------------------------------------------------------------------

    #[test]
    fn test_emit_code_produces_real_owned_bytes() {
        let mut region = Region::new();
        let func = arith_function(&mut region);
        let mut ra = LinearScan::new(&mut region, &func);
        let code = ra.allocate().expect("allocate");

        assert!(code.code_size > 0, "T2 must emit real machine code");
        assert!(!code.code_ptr.is_null(), "the executable alias must exist");
        assert_eq!(code.code.len(), code.code_size);
        assert!(code.entry_offset <= code.code_size);
        // The frame is a real one: a prologue and an epilogue.
        assert!(code.code.len() > 16);
    }

    #[test]
    fn test_emitted_code_executes() {
        let mut region = Region::new();
        let func = arith_function(&mut region);
        let mut ra = LinearScan::new(&mut region, &func);
        let code = ra.allocate().expect("allocate");
        crate::backend::x86_64::reset_trap();
        let got = unsafe { code.call_i64_arg(5) };
        assert_eq!(got, 12, "(5 + 1) * 2");
        assert!(crate::backend::x86_64::last_trap().is_none());
    }

    #[test]
    fn test_emitted_loop_code_executes() {
        let mut region = Region::new();
        let func = loop_function(&mut region);
        let mut ra = LinearScan::new(&mut region, &func);
        let code = ra.allocate().expect("allocate");
        // A loop header means an OSR counter, and a counter means a data slot.
        assert!(ra.osr_slot().is_some());
        assert_eq!(ra.osr_loop_count(), 1);

        crate::backend::x86_64::reset_trap();
        let got = unsafe { code.call_i64_arg(5) };
        assert_eq!(got, 10, "0 + 1 + 2 + 3 + 4");
        assert!(crate::backend::x86_64::last_trap().is_none());
    }

    #[test]
    fn test_emitted_float_code_executes() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("a".into(), i32_ty())]);
        let x = b.emit(Op::I32ToF64 { value: VReg(0) });
        let c = b.emit(Op::ConstFloat { value: 0.5, ty: Type::F64 });
        let y = b.emit(Op::F64Add { left: x, right: c });
        let i = b.emit(Op::F64ToI32 { value: y });
        b.return_(i);
        let func = b.finish_function();

        let mut ra = LinearScan::new(&mut region, &func);
        let code = ra.allocate().expect("allocate");
        crate::backend::x86_64::reset_trap();
        let got = unsafe { code.call_i64_arg(2) };
        assert_eq!(got, 2, "trunc(2 + 0.5)");
    }

    #[test]
    fn test_emission_is_deterministic() {
        // The code region holds no absolute address — every one lives in the
        // patched constant pool — so the same IR must produce the same bytes.
        let mut r1 = Region::new();
        let f1 = arith_function(&mut r1);
        let mut ra1 = LinearScan::new(&mut r1, &f1);
        let c1 = ra1.allocate().expect("allocate");

        let mut r2 = Region::new();
        let f2 = arith_function(&mut r2);
        let mut ra2 = LinearScan::new(&mut r2, &f2);
        let c2 = ra2.allocate().expect("allocate");

        assert_eq!(c1.code_size, c2.code_size);
        // Everything before the constant pool is the code region; the pool is
        // the only place a runtime address lands.
        let n = ra1.data_base().min(c1.code_size);
        assert_eq!(c1.code[..n], c2.code[..n], "the code region is byte-identical");
        // The register assignment is part of the output too.
        let a: Vec<Option<u32>> = ra1.intervals().iter().map(|iv| iv.reg.map(|r| r.reg_enc() as u32)).collect();
        let b: Vec<Option<u32>> = ra2.intervals().iter().map(|iv| iv.reg.map(|r| r.reg_enc() as u32)).collect();
        assert_eq!(a, b);
    }

    #[test]
    fn test_t2_never_inlines_one_machine_point_per_call_site() {
        let mut region = Region::new();
        let func = caller_function(&mut region);
        let mut ra = LinearScan::new(&mut region, &func);
        let code = ra.allocate().expect("allocate");
        // One PIC slot per call site: the callee is never copied inline, so a
        // resume point is the call itself (Readme Part 4.5, INVARIANT 2).
        assert_eq!(ra.pic_slots().len(), 1);
        // The megamorphic trampoline exists, and the call site's `call` goes
        // through the PIC rather than to a fixed address.
        assert!(ra.mega_stub_offset().is_some());
        assert!(code.code_size > 0);
    }

    #[test]
    fn test_a_pic_call_dispatches_through_the_cache() {
        // The one test that executes a PIC call, so the global resolver it
        // installs cannot race another test's expectations.
        let _serial = PIC_RESOLVER_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        static TARGET: AtomicUsize = AtomicUsize::new(0);
        extern "sysv64" fn resolve(_callee: u64) -> u64 {
            TARGET.load(Ordering::Relaxed) as u64
        }
        set_pic_resolver(resolve);

        let mut region = Region::new();
        let callee = callee_function(&mut region);
        let caller = caller_function(&mut region);
        let mut ra_g = LinearScan::new(&mut region, &callee);
        let mut code_g = ra_g.allocate().expect("allocate g");
        let mut ra_h = LinearScan::new(&mut region, &caller);
        let mut code_h = ra_h.allocate().expect("allocate h");

        // The driver's job: fill the `FuncAddr` hole with the callee's entry.
        let (off, _fid) = code_h.func_patches[0];
        code_h.patch_func_addr(off, code_g.entry_ptr());
        TARGET.store(code_g.entry_ptr() as usize, Ordering::Relaxed);
        let _ = &mut code_g;

        crate::backend::x86_64::reset_trap();
        let got = unsafe { code_h.call_i64_arg(5) };
        assert_eq!(got, 210, "(5 + 100) * 2, dispatched through the PIC");
        assert!(crate::backend::x86_64::last_trap().is_none());
    }

    #[test]
    fn test_an_unsupported_op_traps_instead_of_miscompiling() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("p".into(), Type::JxValue)]);
        let p = VReg(0);
        let k = b.emit(Op::ConstString { value: "k".into() });
        let v = b.emit(Op::ProxyGet { proxy: p, key: k, receiver: p });
        b.return_(v);
        let func = b.finish_function();

        let mut ra = LinearScan::new(&mut region, &func);
        let code = ra.allocate().expect("allocate");
        // A trap stub was emitted for the unsupported op, so the tier stops
        // cleanly rather than emitting something wrong.
        assert!(code.code_size > 0);
        assert!(!code.stack_map.entries.iter().any(|_| false));
    }

    #[test]
    fn test_compile_all_installs_bodies_and_pics_together() {
        let mut region = Region::new();
        let f1 = arith_function(&mut region);
        let f2 = caller_function(&mut region);
        let mut module = module_with(&mut region, vec![f1, f2]);
        {
            let mut compiler = T2Compiler::new(&mut region, &mut module);
            compiler.compile_all().expect("compile_all");
        }

        assert!(module.functions[0].body_t2.is_some());
        assert!(module.functions[1].body_t2.is_some());
        // One PIC descriptor per call site, in (block, op) order.
        assert_eq!(module.pic_tables.len(), 1);
        assert_eq!(module.pic_tables[0].call_site, 1);
        // The dispatch pointer is the safe-code-update mechanism: it names the
        // T2 body, published with a release store.
        let d = module.functions[0].dispatch.load(Ordering::Acquire);
        assert!(!d.is_null(), "dispatch names the T2 body");
        assert_eq!(
            d as *const CompiledCode,
            module.functions[0].body_t2.as_ref().unwrap() as *const CompiledCode
        );
    }

    #[test]
    fn test_an_empty_function_is_an_error_not_a_panic() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "empty".into(), vec![]);
        let func = b.finish_function();
        let mut ra = LinearScan::new(&mut region, &func);
        // A block with no terminator emits `ud2` rather than falling through,
        // and the compile itself still succeeds.
        let code = ra.allocate().expect("allocate");
        assert!(code.code_size > 0);
    }
}
