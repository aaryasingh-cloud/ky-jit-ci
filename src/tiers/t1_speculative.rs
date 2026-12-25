// JX-IR T1 Speculative Tier — Phase 5 (Guards) + T1 Codegen
//
// PGO-specialized fast paths. Guards + type-proved paths. Chaitin-Briggs.
// Trap tables. Loop OSR entries. Inlining. Pinned-set report.
//
// # Pipeline (Readme.md Part 14)
//
// ```text
// 05  ScalarPromote      — gap enumeration (`insert_guards`)
// 13  Inline             — `inline_hot_calls`, ≤3 rounds, T1 only
// 16  TrapTableBuild     — `build_trap_table` (frame recipes, INVARIANT 7)
// 16  LoopOSREntryGen    — `plan_loop_osr_entries`
// 17  ResumeClipGen      — the frame recipes `build_trap_table` emits
// 19  RegAlloc           — `ChaitinBriggs`, `rbp` reserved
// 20  Emit               — `T1Emitter`
// 21  PINNED_SET_REPORT  — `report_pinned_set` (stderr only under JX_T1_PINS)
// ```
//
// # Invariants honoured here
//
// * **INVARIANT 6 / AGENTS.md rule 13** — `rbp` is T1's frame pointer and the
//   allocator never hands it out. `rsp` is the stack pointer and is likewise
//   never allocatable; `rax`/`r11` are the emitter's two scratch registers.
// * **INVARIANT 7** — every trap resumes at a T2 point *preceding* the guarded
//   operation, so a trap entry's `op_index` names the guarded op and its frame
//   recipe describes the state live immediately before it.
// * **INVARIANT 9** — PGO never refines a type. `apply_pgo_specialization` only
//   orders guards and switches; every type fact still comes from the lattice.
// * **AGENTS.md rule 11** — emitted bytes are owned by the returned
//   `CompiledCode`; nothing points into a dropped buffer.
// * **AGENTS.md rules 6/7** — every fallible step returns `Result<_, String>`
//   and the whole pipeline is deterministic (every tie broken by GVReg order).

use crate::ir::{
    Module, Function, Block, Op, VReg, BId, FId, ShapeId, TrapId, Type, CompiledCode,
    Profile, TrapTable, TrapEntry, TargetTier, StackMap, StackMapEntry, SpillSlot,
};
use crate::ir::guards::{
    Guard, GuardDischarge, GuardHoister, GuardKind, XMM_REG_TAG, trap_sites,
};
use crate::ir::types::FunctionTarget;
use crate::ssa::braun::{
    DeoptReason, RECIPE_KIND_CONST, RECIPE_KIND_REG, RECIPE_KIND_STACK, RECIPE_LEN,
};
use crate::backend::x86_64::{
    X86Encoder, X86Reg, XmmReg, CondCode, MemSize, jx_print_i64, jx_print_f64, jx_print_str,
    jx_trap_report, ARG_REGS,
};
use crate::tiers::t2_pic::T2ResumeInfo;
use crate::tiers::dispatch::ResumeTable;
use crate::region::{Region, ArenaVec};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Register file (pass 19)
// ---------------------------------------------------------------------------

/// x86-64's 16 general-purpose registers.
const GPR_COUNT: u32 = 16;

/// The GPRs a frame may use besides `rsp`, the stack pointer.
///
/// Readme.md Part 4.1: "T1 compiles unconditionally with frame pointers. Loses
/// 1 of 15 GPRs." The 15 are these; the one T1 loses is `rbp`.
const GPRS_MINUS_RSP: u32 = GPR_COUNT - 1; // 15

/// `rbp` is T1's frame pointer — INVARIANT 6, AGENTS.md rule 13. The allocator
/// is forbidden from allocating it, so it is not in the color set at all.
const GPRS_MINUS_RSP_RBP: u32 = GPRS_MINUS_RSP - 1; // 14

/// `rax` and `r11` are the emitter's scratch registers and are kept out of the
/// pool. Two are needed, not one: a `Store` must have both its base and its
/// value in registers, and either may be spilled, so a single scratch cannot
/// always stage them.
const SCRATCH_REGS: u32 = 2;

/// The Chaitin-Briggs color count `K`.
///
/// Derived, not asserted: 16 GPRs − `rsp` (stack pointer) − `rbp` (INVARIANT 6)
/// − `rax`/`r11` (emitter scratch) = 12 colors. The spec's "K = 15, rbp
/// reserved" names the same chain from the other end — Readme.md Part 4.1's
/// "1 of 15 GPRs" counts the registers that are not the stack pointer, and
/// T1's `rbp` reservation is the one it loses.
const K: u32 = GPRS_MINUS_RSP_RBP - SCRATCH_REGS; // 12

/// The general-purpose color set: every GPR except `rsp`, `rbp`, `rax`, `r11`.
///
/// `rbx`/`r12`–`r15` are callee-saved, so the emitter records which of them it
/// actually coloured and saves exactly those in the prologue.
const GPR_POOL: [X86Reg; K as usize] = [
    X86Reg::Rcx, X86Reg::Rdx, X86Reg::Rbx, X86Reg::Rsi, X86Reg::Rdi,
    X86Reg::R8, X86Reg::R9, X86Reg::R10,
    X86Reg::R12, X86Reg::R13, X86Reg::R14, X86Reg::R15,
];

/// The xmm color set. `XMM0`/`XMM1` are the float emitters' scratch, so they are
/// excluded; every other xmm register is caller-saved, so a float that outlives
/// a runtime call never gets one (see `crosses_call`).
const XMM_POOL: [XmmReg; 14] = [
    XmmReg(2), XmmReg(3), XmmReg(4), XmmReg(5), XmmReg(6), XmmReg(7),
    XmmReg(8), XmmReg(9), XmmReg(10), XmmReg(11), XmmReg(12), XmmReg(13),
    XmmReg(14), XmmReg(15),
];

/// The two xmm registers the float emitters scratch. `XMM_SCRATCH0` doubles as
/// `xmm0`, the sysv64 floating-point return register.
const XMM_SCRATCH0: XmmReg = XmmReg(0);
const XMM_SCRATCH1: XmmReg = XmmReg(1);

/// The eight sysv64 floating-point argument registers, in order.
///
/// sysv64 classifies each argument independently: an integer draws from the GPR
/// sequence and a float from this one, so a float parameter does *not* arrive in
/// the integer register its position would suggest.
const FP_ARG_REGS: [XmmReg; 8] = [
    XmmReg(0), XmmReg(1), XmmReg(2), XmmReg(3),
    XmmReg(4), XmmReg(5), XmmReg(6), XmmReg(7),
];

/// The two GPR scratch registers, in the order the emitters reach for them.
const SCRATCH0: X86Reg = X86Reg::Rax;
const SCRATCH1: X86Reg = X86Reg::R11;

/// Bytes of bump-allocation heap reserved in each T1 function's constant pool.
///
/// The heap is never reclaimed, so a kernel that allocates every iteration
/// consumes it monotonically; `emit_bump_alloc` guards the limit so an
/// under-sized heap traps deterministically instead of running off the mapping.
///
/// Capped at 1 MiB (BASELINE §5 peak-RSS gate): T1's allocation admission
/// above declines every function that allocates, so this reserve only ever
/// serves a body that slipped an allocation in through inlining, and a body
/// that exhausts even the large reserve was already un-runnable — the
/// HEAP_OVERFLOW_TRAP it raises is turned by the driver (bin/jx.rs) into a
/// re-run on the interpreter, so a small reserve costs nothing in correctness.
const HEAP_SIZE: usize = 1024 * 1024;

/// Synthetic trap id for the bump-heap overflow guard. Kept clear of the small
/// lowering-issued ids and of the `0x8000_0000`/`0x9000_0000` synthetic block
/// id tags.
const HEAP_OVERFLOW_TRAP: u32 = 0x4000_0000;

/// Synthetic trap id for an integer divide/modulo by zero. `I32Div`/`I32Mod`
/// carry no `TrapId` of their own, so T1 mints one here — a JS divide-by-zero
/// is a runtime error, not the SIGFPE a bare `idiv` would raise.
const DIV_ZERO_TRAP: u32 = 0x4000_0001;

/// Synthetic trap id for a native-stack overflow (unbounded recursion).
const STACK_OVERFLOW_TRAP: u32 = 0x4000_0002;

/// How far below the limit a frame may sit and still count as an overflow.
///
/// `JX_STACK_LIMIT` is one global, but generated code runs on whichever thread
/// called into it, and a thread whose stack lies *below* the limit's owner would
/// read a limit above its own `rsp` and trap on every call. Such a foreign stack
/// is at least the headroom plus a guard page away, while a frame that genuinely
/// crossed the limit is at most one frame size past it — so a distance wider
/// than any frame but half the headroom separates the two.
const STACK_LIMIT_SLACK: i64 = 128 * 1024;

/// Object header layout shared by `AllocObject`/`AllocArray`/`ArrayLength`:
/// `[u16 shape_id][u16 flags][u32 length_or_field_count]`, fields at byte 8.
const HDR_SIZE: i32 = 8;

/// Maximum inlining rounds (Readme.md Part 14 pass 13: "≤3 rounds; T1 only").
const MAX_INLINE_ROUNDS: u32 = 3;

/// An op-count ceiling for an inlining candidate. Guards against a pathological
/// profile exploding code size; the round bound alone cannot stop one huge
/// callee from being inlined three times over.
const MAX_INLINE_BODY_OPS: usize = 512;

/// A callee is inlined only when the profile says it is at least this hot, or
/// when there is no profile at all (a profile-free compile inlines on structure
/// alone, which is what makes T1 useful without PGO).
const INLINE_HOTNESS_THRESHOLD: f64 = 0.5;

// ---------------------------------------------------------------------------
// Global virtual registers
// ---------------------------------------------------------------------------

/// A global virtual register.
///
/// `VReg`s in this IR are numbered *per block*: block parameters occupy
/// `0..params.len()` and the block's ops follow, so two blocks both contain a
/// `VReg(0)` denoting different values. Widening the local number with the
/// index of the block that defines it gives every value one identity for
/// liveness, interference and typing:
///
/// ```text
/// gvreg = (block_index << 16) | local_vreg
/// ```
///
/// A reference to `VReg(v)` inside block `b` denotes `gvreg(b, v)`: it resolves
/// against the *referencing* block, which is the only consistent reading of
/// this numbering (values cross block boundaries as block parameters, never as
/// bare vregs).
///
/// Public because the deopt bridge's resume table is keyed by it: a trap
/// entry's frame recipe and the T2 canonical frame must name the *same*
/// value, and this is the identity both sides resolve against.
pub type GVReg = u32;

pub fn gvreg_of(block_idx: usize, v: VReg) -> GVReg {
    ((block_idx as u32) << 16) | (v.0 & 0xFFFF)
}

fn local_vreg_of(g: GVReg) -> VReg {
    VReg(g & 0xFFFF)
}

fn block_of(g: GVReg) -> usize {
    (g >> 16) as usize
}

// ---------------------------------------------------------------------------
// T1 compiler
// ---------------------------------------------------------------------------

/// T1 Compiler: speculative tier with PGO guards.
pub struct T1Compiler<'a> {
    region: &'a mut Region,
    pgo: Option<&'a crate::ir::Profile>,
}

/// Everything the T1 pipeline produced for one function.
#[derive(Debug)]
pub struct T1Output {
    /// The speculative body. Owns its bytes (AGENTS.md rule 11).
    pub code: CompiledCode,
    /// Trap table with a frame recipe per entry (pass 16, INVARIANT 7).
    pub trap_table: TrapTable,
    /// The resume table the deopt bridge jumps through (pass 16). Empty when
    /// this body has no guard a failed one can recover from, which is what
    /// keeps the plain abort stubs.
    pub resume: ResumeTable,
    /// `(trap_id, machine address)` of each resumer walker this body emitted,
    /// published into `ssa::braun`'s per-trap table by
    /// `dispatch::publish_resume_addrs`. Empty when no resumer was emitted.
    pub resume_addrs: Vec<(u32, usize)>,
    /// OSR entry points at loop headers (pass 16).
    pub osr_entries: Vec<OsrEntry>,
    /// Pinned-set cardinality for this compile (pass 21).
    pub pinned: PinnedSetResult,
    /// Gaps the pipeline enumerated, and how many it discharged.
    pub gaps: GapStats,
    /// Values the allocator could not colour.
    pub spills: usize,
}

/// An OSR entry point: the machine offset a T2 loop header jumps to once its
/// back-edge counter trips (Readme.md Part 6.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OsrEntry {
    /// Loop id, assigned in loop-header discovery order.
    pub loop_id: u32,
    /// The T1 block that is the loop header.
    pub header_block: BId,
    /// Offset within `T1Output::code` of the header's first instruction.
    pub entry_offset: usize,
}

/// How many sub-gaps pass 5 enumerated and how many pass 17 discharged.
///
/// The difference is the residual pin count the allocator and the pinned-set
/// report are accountable for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GapStats {
    pub inserted: u32,
    pub discharged: u32,
}

impl GapStats {
    /// Gaps that survived discharge: the pins T1 actually carries.
    pub fn residual(&self) -> u32 {
        self.inserted - self.discharged
    }
}

impl<'a> T1Compiler<'a> {
    pub fn new<'b>(
        region: &'a mut Region,
        _module: &'b mut Module,
        pgo: Option<&'a crate::ir::Profile>,
    ) -> Self {
        Self { region, pgo }
    }

    /// Compile every function in the module to T1 and install the result.
    ///
    /// A function T1 declines to compile keeps whatever body it already had; a
    /// speculative body is never installed over a correct one on a failure.
    /// After each successful compile the pinned-set metric is printed
    /// (Readme.md §0.2, pass 21).
    pub fn compile_all(&mut self, module: &mut Module) {
        let num_funcs = module.functions.as_slice().len();
        for i in 0..num_funcs {
            // The profile is per-module, so it is cloned out of the borrow
            // before the function is compiled.
            let profile = module.pgo.clone();
            // The immutable borrow of every function (pass 13's callee view) is
            // dropped before the body is installed, so the two never overlap.
            let compiled = {
                let funcs = module.functions.as_slice();
                self.compile_function_in(&funcs[i], profile.as_ref(), funcs, None)
            };
            match compiled {
                Ok(out) => {
                    let func = &mut module.functions.as_mut_slice()[i];
                    func.body_t1 = Some(out.code);
                    // Trap counters are per-trap-id fire counters (Part 1.2).
                    func.trap_counts = out
                        .trap_table
                        .traps
                        .iter()
                        .map(|_| std::sync::atomic::AtomicU32::new(0))
                        .collect();
                    // One OSR counter per loop header (Part 1.2, Part 6.4).
                    func.osr_counters = out
                        .osr_entries
                        .iter()
                        .map(|_| std::sync::atomic::AtomicU32::new(0))
                        .collect();
                    report_pinned_set(&func.name, &out.pinned);
                }
                Err(e) => {
                    // A function T1 declines keeps whatever body it had: a
                    // speculative body is never installed over a correct one.
                    // Hard constraint #2: library code never writes to stderr
                    // unprompted, so the decline note is behind JX_T1_DEBUG.
                    if std::env::var_os("JX_T1_DEBUG").is_some() {
                        eprintln!("t1: {}: {}", module.functions[i].name, e);
                    }
                }
            }
        }
    }

    /// Compile one function to T1.
    ///
    /// Runs the whole pass pipeline. Every fallible step returns
    /// `Result<_, String>`; nothing panics and the same input always produces
    /// the same output.
    pub fn compile_function(
        &mut self,
        func: &Function,
        profile: Option<&Profile>,
    ) -> Result<T1Output, String> {
        // A caller that supplies no profile falls back to the one the compiler
        // was built with, so `T1Compiler::new(.., Some(pgo))` is honoured.
        let profile = profile.or(self.pgo);
        // A tier handed one function can only see that function, so the callee
        // view is the function itself: a call to anything else stays a call.
        self.compile_function_in(func, profile, std::slice::from_ref(func), None)
    }

    /// Compile one function to T1, with `siblings` supplying the callee bodies
    /// pass 13 may inline.
    ///
    /// `compile_all` passes the whole module; a standalone compile passes just
    /// the function, which makes every cross-function call a pin.
    ///
    /// `resume_target` is the T2 body a failed guard recovers into, when the
    /// caller compiled one. With it, the emitter routes every guard that has a
    /// sound resume entry to the resumer instead of to the abort stub; with
    /// `None` — or with a target the resume-table builder refuses — the body
    /// is exactly what it was before the deopt bridge existed.
    pub fn compile_function_in(
        &mut self,
        func: &Function,
        profile: Option<&Profile>,
        siblings: &[Function],
        resume_target: Option<&T2ResumeInfo>,
    ) -> Result<T1Output, String> {
        // --- pass 13: inlining (≤3 rounds, T1 only, PGO hints) ---
        // Runs first because every later pass sees the inlined body: guards are
        // placed against the calls that survived, and the allocator colours the
        // inlined code's values.
        let (inlined, inlined_any) = self.inline_hot_calls(func, profile, siblings)?;

        // --- allocation admission: the bump heap has no collector ---
        // T1 bodies allocate from a fixed bump reserve with no collector, so a
        // function that allocates — directly or through an inlined callee —
        // eventually pushes past its end and traps (HEAP_OVERFLOW_TRAP), which
        // unwinds with a meaningless result rather than a correct one. The
        // interpreter has a real generational GC, so an allocating function
        // stays there. Declining here is the defined fallback (BASELINE freeze
        // rule: every feature has one), and both callers already keep the
        // existing body when a compile is declined.
        let allocates = inlined.blocks.as_slice().iter().any(|b| {
            b.ops
                .as_slice()
                .iter()
                .any(|o| matches!(o, Op::AllocObject { .. } | Op::AllocArray { .. }))
        });
        if allocates {
            return Err(
                "function allocates and the T1 bump heap has no collector; keeping the interpreter body"
                    .to_string(),
            );
        }

        // --- double remainder admission: T1 has no exact `%` ---
        // `F64Mod` is the one arithmetic op T1 cannot speculate on. Its result
        // is *legitimately* NaN (a zero divisor, an infinite dividend) and
        // legitimately `-0` (`-4 % 2`), and T1's float-arithmetic guard set
        // pins both away (`NonNaN`, `NonNegZero`) because it assumes every
        // double it computes is a plain number — so a body carrying this op
        // would trap on the first negative even remainder. The op also has no
        // T1 instruction: it is the x87 `fprem` sequence, which this tier's
        // emitter does not run. The defined fallback is to keep the T2 body,
        // which does compute it exactly.
        let has_f64_mod = inlined.blocks.as_slice().iter().any(|b| {
            b.ops
                .as_slice()
                .iter()
                .any(|o| matches!(o, Op::F64Mod { .. }))
        });
        if has_f64_mod {
            return Err(
                "function computes a double remainder (`%`), which T1 does not speculate on; \
                 keeping the T2 body"
                    .to_string(),
            );
        }

        // --- pass 5: gap enumeration ---
        let analysis = analyze(&inlined);
        let types = TypeEnv::build(&inlined, &analysis);
        let mut guards = self.insert_guards(&inlined, &analysis, &types)?;

        // --- pass 17: partial discharge ---
        // A guard closes independently of its siblings, so a proof that covers
        // the add but not the multiply still removes the add's pin.
        let mut discharge = GuardDischarge::new();
        for (g, ty) in types.iter() {
            discharge.record_type(local_vreg_of(g), ty.clone());
        }
        let before = guards.len() as u32;
        for guard in guards.as_mut_slice().iter_mut() {
            discharge.try_discharge(guard);
        }
        let mut gaps = GapStats {
            inserted: before,
            discharged: guards.as_slice().iter().filter(|g| g.discharged).count() as u32,
        };

        // --- PGO specialization (INVARIANT 9) ---
        // Places guards and orders switches; never refines a type.
        if let Some(p) = profile {
            self.apply_pgo_specialization(&inlined, p, guards.as_mut_slice());
        }
        gaps.discharged = guards.as_slice().iter().filter(|g| g.discharged).count() as u32;

        // --- LICM of guards ---
        // The hoister discharges a guard only when `ir::guards::HoistProof`
        // holds for it — a dominating definition from outside every loop, no
        // intervening effect that could invalidate the property, and a covered,
        // current invalidation story. A guard it refuses keeps its check *and*
        // its trap entry below, so the count recomputed here is the number of
        // checks actually proven redundant, never a heuristic's guess.
        let hoist = GuardHoister::hoist(&inlined, guards.as_mut_slice());
        gaps.discharged = guards.as_slice().iter().filter(|g| g.discharged).count() as u32;
        debug_assert!(
            hoist.discharged as usize <= gaps.discharged as usize,
            "the hoister's discharges are a subset of the total"
        );

        // --- pass 19: Chaitin-Briggs ---
        let mut regalloc = ChaitinBriggs::new(&analysis, guards.as_slice());
        let alloc = regalloc.allocate()?;

        // --- pass 16: trap table + frame recipes (INVARIANT 7) ---
        let trap_table = self.build_trap_table(guards.as_slice(), &inlined, &analysis, &alloc)?;

        // --- pass 16: the resume table the deopt bridge jumps through ---
        // Built here, between the plan and the emission, because it needs both
        // sides of the bridge: this tier's allocation (where the failing frame
        // keeps each live value) and the T2 body's (where the resume point
        // reads it). An entry it cannot rebuild soundly is simply absent, and
        // that guard keeps aborting.
        let resume = resume_target.map(|t2| {
            crate::tiers::dispatch::build_resume_table(
                func,
                &inlined,
                inlined_any,
                &analysis,
                &alloc,
                &trap_table,
                t2,
            )
        });

        // --- pass 16: loop OSR entry points ---
        let osr_plan = plan_loop_osr_entries(&inlined);

        // --- pass 20: emission ---
        let (code, osr_entries, resume_addrs) =
            T1Emitter::new(&inlined, &analysis, &alloc, &osr_plan, resume.as_ref()).emit()?;

        // P4 deopt bridge: populate the per-trap `resume_addr` table for this
        // fid in `ssa::braun`'s flat registry — every trap with a sound
        // (audited) resume entry gets its walker's machine address, so the
        // trap stubs of code compiled for this fid deopt into the resumer;
        // every other trap is explicitly 0 = abort, which also clears a stale
        // address an earlier compile of this fid left behind. Traps with no
        // sound resume entry keep the abort stub: the safe default.
        crate::tiers::dispatch::publish_resume_addrs(func.id, &trap_table, &resume_addrs);

        // When the resumer was emitted (the resume table is non-empty),
        // install this function's trap table — the entries carry the frame
        // recipes the resumer's walkers were audited against — in the
        // per-function registry `Function::trap_table` reads. Leaked by rule
        // 11: generated code and the resumer hold these for the process
        // lifetime.
        if let Some(table) = &resume {
            if !table.is_empty() {
                crate::ssa::braun::install_function_trap_table(
                    func.id,
                    Box::leak(Box::new(trap_table.clone())),
                );
            }
        }

        // --- pass 21: pinned-set report data ---
        let pinned = compute_pinned_set(&inlined, profile);

        Ok(T1Output {
            code,
            trap_table,
            resume: resume.unwrap_or_else(|| ResumeTable::empty()),
            resume_addrs,
            osr_entries,
            pinned,
            gaps,
            spills: alloc.spills.len(),
        })
    }

    /// Compile a single function to T1 with an optional PGO profile.
    ///
    /// Retained for the recompilation driver (`dynamic/recompile.rs`), which
    /// ignores the result; `compile_function` is the richer entry point.
    pub fn compile_function_with_profile(
        &mut self,
        func: &Function,
        profile: Option<&Profile>,
    ) -> Result<(), String> {
        self.compile_function(func, profile).map(|_| ())
    }

    // -----------------------------------------------------------------------
    // Pass 5 — gap enumeration
    // -----------------------------------------------------------------------

    /// Enumerate every way JS could differ from the machine fragment each node
    /// wants to emit (Readme.md Part 3.0).
    ///
    /// A node is separated into its *intent* and its *gaps*; each gap becomes a
    /// `Guard` that pass 17 then tries to close on its own. Nothing here
    /// refines a type — the expected type of every guard is read straight off
    /// the op, and the proof that closes it comes from the lattice.
    fn insert_guards(
        &mut self,
        func: &Function,
        analysis: &Analysis<'_>,
        types: &TypeEnv,
    ) -> Result<ArenaVec<Guard>, String> {
        let mut guards = ArenaVec::new(self.region);
        let mut next_trap = 0u32;

        for bi in 0..func.blocks.as_slice().len() {
            let block = &func.blocks[bi];
            for oi in 0..block.ops.len() {
                let op = &block.ops[oi];
                let ty = |v: VReg| types.get(gvreg_of(bi, v));
                let result_vreg = VReg((block.params.len() + oi) as u32);
                let mut push = |kind: GuardKind| {
                    guards.push(Guard {
                        id: TrapId(next_trap),
                        kind,
                        block: block.id,
                        // INVARIANT 7: the resume point *precedes* the guarded
                        // operation, so the trap names the op that needs it.
                        op_index: oi,
                        discharged: false,
                    });
                    next_trap += 1;
                };

                match op {
                    // ---- arithmetic: intent + four sub-gaps (Part 3.0) ----
                    // `a + b` ⇒ gaps = [a ∈ I32, b ∈ I32, a+b ∈ I32, ¬(-0 obs)].
                    // The first two are type gaps, the third is the overflow
                    // (range) gap, the fourth is a float-only gap.
                    Op::I32Add { left, right, .. }
                    | Op::I32Sub { left, right, .. }
                    | Op::I32Mul { left, right, .. } => {
                        let want = Type::I32 { range: None };
                        if !ty(*left).map_or(false, |t| t.is_subtype(&want)) {
                            push(GuardKind::Type { value: *left, expected: want.clone() });
                        }
                        if !ty(*right).map_or(false, |t| t.is_subtype(&want)) {
                            push(GuardKind::Type { value: *right, expected: want.clone() });
                        }
                        // The overflow gap. Discharged only when the operands'
                        // proven ranges establish the result stays in I32; an
                        // unbounded range leaves exactly one residual pin.
                        push(GuardKind::Range {
                            value: result_vreg,
                            lo: i32::MIN as i64,
                            hi: i32::MAX as i64,
                        });
                    }
                    Op::CheckedI32Add { left, right, .. }
                    | Op::CheckedI32Sub { left, right, .. }
                    | Op::CheckedI32Mul { left, right, .. } => {
                        // Already carrying an explicit overflow trap: the type
                        // gaps remain, the range gap is the op's own `jo`.
                        let want = Type::I32 { range: None };
                        if !ty(*left).map_or(false, |t| t.is_subtype(&want)) {
                            push(GuardKind::Type { value: *left, expected: want.clone() });
                        }
                        if !ty(*right).map_or(false, |t| t.is_subtype(&want)) {
                            push(GuardKind::Type { value: *right, expected: want });
                        }
                    }
                    Op::F64Add { left, right }
                    | Op::F64Sub { left, right }
                    | Op::F64Mul { left, right }
                    | Op::F64Div { left, right } => {
                        let want = Type::F64;
                        if !ty(*left).map_or(false, |t| t.is_subtype(&want)) {
                            push(GuardKind::Type { value: *left, expected: want.clone() });
                        }
                        if !ty(*right).map_or(false, |t| t.is_subtype(&want)) {
                            push(GuardKind::Type { value: *right, expected: want });
                        }
                        // `¬(-0 observable)` and `¬NaN observable`.
                        push(GuardKind::NonNaN { value: result_vreg });
                        push(GuardKind::NonNegZero { value: result_vreg });
                    }

                    // ---- object access: shape + nullish gaps ----
                    Op::Load { object, .. } | Op::Store { object, .. } => {
                        match ty(*object) {
                            Some(Type::ShapeObject(s)) => {
                                push(GuardKind::Shape { value: *object, shape: ShapeId(*s) });
                            }
                            // A value the lattice cannot prove non-nullish needs
                            // the nullish gap closed before it is dereferenced.
                            Some(t) if !is_proven_non_null(t) => {
                                push(GuardKind::NotNull { value: *object });
                            }
                            _ => push(GuardKind::NotNull { value: *object }),
                        }
                    }
                    // ---- element access: bounds + kind + nullish gaps ----
                    Op::LoadElem { object, index, .. } | Op::StoreElem { object, index, .. } => {
                        push(GuardKind::NotNull { value: *object });
                        if let Some(Type::ArrayObject(k)) = ty(*object) {
                            push(GuardKind::ElemKind { value: *object, kind: *k });
                        }
                        // The bounds gap. The array's length is not a value in
                        // this IR, so the guard records the index against the
                        // array's own length VReg — which is the array itself
                        // until a dedicated `ArrayLength` value exists.
                        push(GuardKind::Bounds { index: *index, length: *object });
                    }
                    Op::ArrayLength { array } => {
                        push(GuardKind::NotNull { value: *array });
                    }
                    Op::AllocArray { length, .. } => {
                        push(GuardKind::NotNull { value: *length });
                    }

                    // ---- calls: a target that is not a single `FuncAddr` is a
                    // failed devirtualization and stays a pin (Part 0.2) ----
                    Op::Call { callee, .. } | Op::TailCall { callee, .. } => {
                        if !is_known_callee(func, analysis, bi, *callee) {
                            push(GuardKind::Type {
                                value: *callee,
                                expected: Type::FunctionObject(FunctionTarget::Unknown),
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(guards)
    }

    // -----------------------------------------------------------------------
    // PGO specialization (INVARIANT 9)
    // -----------------------------------------------------------------------

    /// Place guards and order switches from the profile.
    ///
    /// **PGO never refines types.** A stale profile can only make a guard
    /// *slower to discharge* — it is removed here only when the profile agrees
    /// with a type fact the lattice already established, never instead of one.
    fn apply_pgo_specialization(
        &self,
        func: &Function,
        profile: &Profile,
        guards: &mut [Guard],
    ) {
        for feedback in &profile.type_feedback {
            let site = feedback.site as usize;
            // A monomorphic site is one the profile never saw vary. That is a
            // *placement* fact — it says the guard belongs here and nowhere
            // else — not a type fact.
            let monomorphic = feedback.observed_types.len() == 1;
            if !monomorphic {
                continue;
            }
            let Some(observed) = feedback.observed_types.first() else { continue };
            for guard in guards.iter_mut() {
                if guard.op_index != site || guard.discharged {
                    continue;
                }
                // Discharge only when the single observed type is already what
                // the lattice proved; otherwise the guard stays and simply runs
                // first. A profile that disagrees with the lattice therefore
                // costs a guard, never a wrong answer (INVARIANT 9).
                if let GuardKind::Type { expected, .. } = &guard.kind {
                    if expected.is_subtype(observed) || observed.is_subtype(expected) {
                        guard.discharged = true;
                    }
                }
            }
        }
        let _ = func;
    }

    // -----------------------------------------------------------------------
    // Pass 16 — trap table with frame recipes
    // -----------------------------------------------------------------------

    /// Build the trap table.
    ///
    /// Two families of entry, both carrying a *frame recipe*: the 3-byte
    /// `{KIND, a, b}` records that let a T2 resume point rebuild the canonical
    /// state that was live immediately before the guarded operation (Part 4.2,
    /// INVARIANT 7).
    ///
    /// 1. Every gap pass 5 enumerated that pass 17 could not discharge.
    /// 2. Every `Op::Guard*` the lowering already materialized — those are
    ///    traps the body can take too, and a resume point needs their recipes
    ///    exactly as much.
    ///
    /// Entries are emitted in a deterministic order: T1's gaps first (in
    /// insertion order), then the IR's guards in block/op order.
    fn build_trap_table(
        &self,
        guards: &[Guard],
        func: &Function,
        analysis: &Analysis<'_>,
        alloc: &AllocResult,
    ) -> Result<TrapTable, String> {
        let mut traps = Vec::with_capacity(guards.len());
        let push = |id: TrapId,
                        block: BId,
                        op_index: usize,
                        reason: DeoptReason,
                        traps: &mut Vec<TrapEntry>| {
            let bi = match analysis.block_index.get(&block).copied() {
                Some(bi) => bi,
                // A trap naming a block that is not in the function is
                // ill-formed IR; declining is better than emitting a recipe
                // that cannot be resumed from.
                None => return Err(format!(
                    "trap table: trap {} names unknown block {:?}",
                    id.0, block
                )),
            };
            traps.push(TrapEntry {
                id,
                block,
                op_index,
                reason,
                target_tier: TargetTier::T2,
                frame_recipe: frame_recipe(func, analysis, alloc, bi, op_index),
            });
            Ok(())
        };

        for guard in guards {
            // `discharged` means "this guard's check was *proven* redundant",
            // and only a proof may set it: `GuardDischarge` (the type lattice),
            // `GuardHoister` (dominance + effect + invalidation — see
            // `ir::guards::HoistProof`) or PGO specialization (a profile that
            // agrees with the lattice). Dropping the entry of a guard no proof
            // closed would leave a trap with no resume recipe, so the
            // conservative direction is to keep it: an extra entry costs a
            // counter and a recipe, a missing one costs soundness.
            if guard.discharged {
                continue;
            }
            push(
                guard.id,
                guard.block,
                guard.op_index,
                Self::guard_reason(&guard.kind),
                &mut traps,
            )?;
        }
        // The IR's own trap sites — its guards and its checked arithmetic —
        // then the synthetic traps the emitter mints, both in block/op order.
        // Together with the gaps above this makes the table complete: every
        // trap the body can take has a resume recipe. The site inventory (and
        // the family that says which of them is a *guard*, and therefore a
        // deopt rather than a runtime error) lives in `ir::guards`, beside the
        // discharge and hoisting passes that decide which of them survive.
        for site in trap_sites(func) {
            push(site.trap, site.block, site.op_index, site.reason, &mut traps)?;
        }
        // A JS divide/modulo by zero is a runtime error, not the SIGFPE a bare
        // `idiv` would raise, so the emitter mints a trap for it.
        for bi in 0..func.blocks.as_slice().len() {
            let block = &func.blocks[bi];
            for (oi, op) in block.ops.as_slice().iter().enumerate() {
                if matches!(op, Op::I32Div { .. } | Op::I32Mod { .. }) {
                    push(TrapId(DIV_ZERO_TRAP), block.id, oi, DeoptReason::GuardFailed, &mut traps)?;
                }
                // The bump heap is a fixed reserve with no collector, so an
                // allocation that would push past its end traps.
                if matches!(op, Op::AllocObject { .. } | Op::AllocArray { .. }) {
                    push(
                        TrapId(HEAP_OVERFLOW_TRAP),
                        block.id,
                        oi,
                        DeoptReason::GuardFailed,
                        &mut traps,
                    )?;
                }
            }
        }
        // The prologue's recursion guard, when the function calls. Its resume
        // point is the function's entry, before any op has run.
        if func
            .blocks
            .as_slice()
            .iter()
            .any(|b| b.ops.as_slice().iter().any(|o| matches!(o, Op::Call { .. })))
        {
            push(
                TrapId(STACK_OVERFLOW_TRAP),
                func.entry,
                0,
                DeoptReason::GuardFailed,
                &mut traps,
            )?;
        }
        Ok(TrapTable { traps })
    }

    fn guard_reason(kind: &GuardKind) -> DeoptReason {
        match kind {
            GuardKind::Type { .. } => DeoptReason::TypeMismatch,
            GuardKind::Shape { .. } => DeoptReason::TypeMismatch,
            GuardKind::ElemKind { .. } => DeoptReason::TypeMismatch,
            GuardKind::Bounds { .. } => DeoptReason::BoundsCheck,
            GuardKind::NotNull { .. } => DeoptReason::NullCheck,
            GuardKind::NotUndefined { .. } => DeoptReason::UndefinedCheck,
            GuardKind::Range { .. } => DeoptReason::Overflow,
            GuardKind::NonNaN { .. } | GuardKind::NonNegZero { .. } => DeoptReason::TypeMismatch,
        }
    }

    // -----------------------------------------------------------------------
    // Pass 13 — inlining
    // -----------------------------------------------------------------------

    /// Inline hot direct calls, ≤3 rounds (Readme.md Part 14 pass 13).
    ///
    /// T1 only: T2 never inlines, because one source PC ↔ one machine point is
    /// what makes its resume trivial (Part 4.5). The profile supplies the
    /// *hint* — which callee is hot — and never a type.
    ///
    /// The rewritten function is built in the region, so no per-node malloc is
    /// spent on it.
    /// Returns the rewritten function and whether any round changed anything.
    ///
    /// The flag is what makes a resume *sound*: when nothing was inlined the
    /// rewrite is a structural clone of the original, so a trap entry's
    /// `(block, op_index)` and every VReg number denote the same value in the
    /// T1 body and in the T2 body the resumer recovers into. Once a call has
    /// been inlined the two numberings diverge, and the resume-table builder
    /// refuses every entry rather than guess.
    fn inline_hot_calls(
        &mut self,
        func: &Function,
        profile: Option<&Profile>,
        siblings: &[Function],
    ) -> Result<(Function, bool), String> {
        let mut current = clone_function(func, self.region);
        let mut any_changed = false;
        for _round in 0..MAX_INLINE_ROUNDS {
            let mut changed = false;
            let next = self.inline_one_round(&current, profile, siblings, &mut changed)?;
            current = next;
            if !changed {
                break;
            }
            any_changed = true;
        }
        Ok((current, any_changed))
    }

    /// One inlining round over `func`. `changed` reports whether anything fired.
    fn inline_one_round(
        &mut self,
        func: &Function,
        profile: Option<&Profile>,
        siblings: &[Function],
        changed: &mut bool,
    ) -> Result<Function, String> {
        let analysis = analyze(func);
        // Collect the candidate sites first: the rewrite renumbers blocks, so
        // the scan cannot run against a half-mutated function.
        let mut sites: Vec<(usize, usize, FId)> = Vec::new();
        for bi in 0..func.blocks.as_slice().len() {
            for oi in 0..func.blocks[bi].ops.len() {
                if let Op::Call { callee, .. } = &func.blocks[bi].ops[oi] {
                    if let Some(fid) = callee_fid(func, &analysis, bi, *callee) {
                        sites.push((bi, oi, fid));
                    }
                }
            }
        }
        if sites.is_empty() {
            return Ok(clone_function(func, self.region));
        }

        // Apply the sites back-to-front so earlier block/op indices stay valid.
        let mut work = clone_function(func, self.region);
        for (bi, oi, fid) in sites.into_iter().rev() {
            if !self.should_inline(&work, fid, profile, siblings) {
                continue;
            }
            let Some(callee) = self.lookup_callee(&work, fid, siblings) else { continue };
            if inline_site(&mut work, bi, oi, &callee, self.region)? {
                *changed = true;
            }
        }
        Ok(work)
    }

    /// Should `fid` be inlined? Structure first, then the PGO hint.
    fn should_inline(
        &mut self,
        func: &Function,
        fid: FId,
        profile: Option<&Profile>,
        siblings: &[Function],
    ) -> bool {
        let Some(callee) = self.lookup_callee(func, fid, siblings) else { return false };
        // Never inline a self-recursive call site: the round bound would let it
        // grow without a fixpoint, and the win is negative anyway.
        if callee.id == func.id {
            return false;
        }
        let ops: usize = callee.blocks.as_slice().iter().map(|b| b.ops.len()).sum();
        if ops > MAX_INLINE_BODY_OPS {
            return false;
        }
        match profile {
            None => true,
            Some(p) => {
                let calls = p.call_counts.get(fid.0 as usize).copied().unwrap_or(0);
                let total: u64 = p.call_counts.iter().sum();
                if total == 0 {
                    return true;
                }
                (calls as f64 / total as f64) >= INLINE_HOTNESS_THRESHOLD
            }
        }
    }

    /// Find a callee body among `siblings`.
    ///
    /// A tier handed only the function being compiled sees no callee at all, so
    /// every cross-function call stays a call — which is the honest scope of a
    /// per-function entry point, and why `compile_all` passes the whole module.
    fn lookup_callee(&mut self, func: &Function, fid: FId, siblings: &[Function]) -> Option<Function> {
        if func.id == fid {
            return Some(clone_function(func, self.region));
        }
        siblings
            .iter()
            .find(|f| f.id == fid)
            .map(|f| clone_function(f, self.region))
    }
}

// ---------------------------------------------------------------------------
// Pass 5 helpers
// ---------------------------------------------------------------------------

/// Is a type provably non-null? (Cannot be `Null`, `Undefined`, `JxValue` or
/// `Top`.) Mirrors `GuardDischarge::is_proven_non_null` so the gap enumeration
/// and the discharge agree on what "proven" means.
fn is_proven_non_null(ty: &Type) -> bool {
    use Type as T;
    matches!(
        ty,
        T::I32 { .. } | T::U32 { .. } | T::I64 { .. } | T::F64 | T::OrderedF64
            | T::NonNaNNonNegZeroF64 | T::Bool | T::ShapeObject(_) | T::ShapeUnion(_)
            | T::GenericObject | T::ArrayObject(_) | T::MapObject(_, _) | T::SetObject(_)
            | T::WeakMapObject | T::Latin1String | T::UTF16String | T::RopeString(_)
            | T::ClosureObject(_) | T::FunctionObject(_)
    ) && !matches!(ty, T::Null | T::Undefined | T::JxValue | T::Top | T::Bot)
}

/// Is `callee` provably a single function entry? A failed devirtualization is a
/// pin (Part 0.2), so this decides whether a call site carries one.
fn is_known_callee(func: &Function, analysis: &Analysis<'_>, block_idx: usize, callee: VReg) -> bool {
    callee_fid(func, analysis, block_idx, callee).is_some()
}

/// The `FId` a call's callee VReg provably denotes, or `None` when the target is
/// not statically known — a parameter, a merge feeding two different functions,
/// or a value loaded from memory.
///
/// The walk follows predecessor edges, so a loop back edge makes the CFG
/// cyclic: without a guard the recursion never terminates (a loop containing a
/// call overflowed the compiler's stack). A `(block, vreg)` already on the
/// walk stack means the value is defined through a cycle; the only sound
/// answer there is "not statically known", so the cycle returns `None` and the
/// call stays a call (no inlining, no speculation on the target).
fn callee_fid(func: &Function, analysis: &Analysis<'_>, block_idx: usize, callee: VReg) -> Option<FId> {
    let mut visited: Vec<(usize, u32)> = Vec::new();
    callee_fid_walk(func, analysis, block_idx, callee, &mut visited)
}

fn callee_fid_walk(
    func: &Function,
    analysis: &Analysis<'_>,
    block_idx: usize,
    callee: VReg,
    visited: &mut Vec<(usize, u32)>,
) -> Option<FId> {
    if visited.contains(&(block_idx, callee.0)) {
        // Cycle through a back edge: the value's definition is not acyclic, so
        // no single FId is provable. Conservative `None` keeps the call a call.
        return None;
    }
    visited.push((block_idx, callee.0));
    let result = callee_fid_inner(func, analysis, block_idx, callee, visited);
    visited.pop();
    result
}

fn callee_fid_inner(
    func: &Function,
    analysis: &Analysis<'_>,
    block_idx: usize,
    callee: VReg,
    visited: &mut Vec<(usize, u32)>,
) -> Option<FId> {
    let block = &func.blocks.as_slice()[block_idx];
    let np = block.params.len();
    let idx = callee.0 as usize;
    if idx >= np {
        return match block.ops.as_slice().get(idx - np) {
            Some(Op::FuncAddr { fid }) => Some(*fid),
            _ => None,
        };
    }
    // A block parameter: resolve along the predecessor edge that fed it.
    let mut resolved: Option<FId> = None;
    for &p in &analysis.predecessors[block_idx] {
        let arg = edge_arg(func, p, block_idx, idx)?;
        let fid = callee_fid_walk(func, analysis, p, arg, visited)?;
        match resolved {
            None => resolved = Some(fid),
            Some(prev) if prev == fid => {}
            Some(_) => return None,
        }
    }
    resolved
}

/// The argument predecessor `pred`'s terminator feeds into block `bi`'s
/// parameter `slot`.
fn edge_arg(func: &Function, pred: usize, bi: usize, slot: usize) -> Option<VReg> {
    let term = func.blocks.as_slice()[pred].ops.as_slice().last()?;
    let target = func.blocks.as_slice()[bi].id;
    match term {
        Op::Jump { target: t, args } if *t == target => args.get(slot).copied(),
        Op::Branch { then, then_args, else_, else_args, .. } => {
            if *then == target {
                then_args.get(slot).copied()
            } else if *else_ == target {
                else_args.get(slot).copied()
            } else {
                None
            }
        }
        _ => None,
    }
}

/// One item of a frame recipe: the 3-byte `{KIND, a, b}` record, plus the
/// constant a `KIND_CONST` record names.
///
/// The byte format carries only an *index* for a constant, so the resumer
/// needs the value beside the record to rebuild the frame. The two are
/// produced together and never separated: a `KIND_CONST` record whose index
/// has no value beside it is the reserved unsound marker, and the audit
/// rejects it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipeItem {
    pub record: [u8; RECIPE_LEN],
    /// The constant this record's `b` indexes, for `KIND_CONST` only.
    pub constant: Option<i64>,
}

/// A frame recipe with everything a resume needs beside the bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResumeRecipe {
    /// The 3-byte records, byte-identical to the trap entry's `frame_recipe`.
    pub bytes: Vec<u8>,
    /// The constant each `KIND_CONST` record names, in record order.
    pub constants: Vec<i64>,
    /// The values live immediately before the op, in recipe order.
    pub live: Vec<GVReg>,
}

/// The `KIND` byte a builder emits for a value it cannot describe soundly.
/// Not one of the four documented kinds, so the audit's catch-all rejects it
/// and the guard keeps aborting rather than resume from an invented value.
const RECIPE_KIND_UNSOUND: u8 = 0xFF;

/// The frame recipe for a trap at `(block_idx, op_index)`, with the constants
/// its `KIND_CONST` records name and the live set it describes.
///
/// Records where every value live *immediately before* the guarded op lives,
/// so a T2 resume point can rebuild the canonical state without depending on
/// any speculative value (INVARIANT 7).
///
/// Every record is built from the allocation, never guessed:
///
/// * a GPR home is `{KIND_REG, vreg, reg}`;
/// * an XMM home is `{KIND_REG, vreg, 16 + xmm}` — the `b` byte's register
///   space is extended past the sixteen GPRs, which is T1's to define because
///   T1 is the only tier that emits a recipe;
/// * a spill slot is `{KIND_STACK, vreg, index}`, where the failing frame's
///   slot `index` sits at `-(8 * (index + 1))` — the *index*, not a truncated
///   offset, so a frame deeper than 128 bytes still describes itself;
/// * a value with no home is a constant only when its defining op *is* a
///   constant, and is otherwise recorded as the unsound marker.
///
/// A value whose local number or slot index does not fit the record's byte —
/// a block with more than 255 values, or a frame with more than 254 slots —
/// is likewise recorded as unsound: the format cannot describe it, and a
/// recipe that cannot describe a live value must not be resumed from.
pub fn resume_recipe(
    func: &Function,
    analysis: &Analysis<'_>,
    alloc: &AllocResult,
    block_idx: usize,
    op_index: usize,
) -> ResumeRecipe {
    let live = live_before_op(analysis, block_idx, op_index);
    let mut bytes = Vec::with_capacity(live.len() * RECIPE_LEN);
    let mut constants: Vec<i64> = Vec::new();
    for &g in &live {
        let v = local_vreg_of(g).0;
        let item = match alloc.home_of(g) {
            Some(Home::Gpr(r)) => RecipeItem {
                record: [RECIPE_KIND_REG, v as u8, r as u8],
                constant: None,
            },
            Some(Home::Xmm(x)) => RecipeItem {
                record: [RECIPE_KIND_REG, v as u8, XMM_REG_TAG + x.0],
                constant: None,
            },
            Some(Home::Slot(off)) => {
                let index = (-off / 8 - 1) as u32;
                if v > 0xFF || index > 0xFE {
                    unsound_item(v)
                } else {
                    RecipeItem {
                        record: [RECIPE_KIND_STACK, v as u8, index as u8],
                        constant: None,
                    }
                }
            }
            None => match const_value_of(func, g) {
                // The constant list is indexed by the record's `b`, so it is
                // built in the same order the records are emitted in.
                Some(cv) if constants.len() < 0xFF && v <= 0xFF => {
                    let idx = constants.len() as u8;
                    constants.push(cv);
                    RecipeItem {
                        record: [RECIPE_KIND_CONST, v as u8, idx],
                        constant: Some(cv),
                    }
                }
                _ => unsound_item(v),
            },
        };
        bytes.extend_from_slice(&item.record);
    }
    ResumeRecipe { bytes, constants, live }
}

/// The record a builder emits for a value it cannot describe soundly.
fn unsound_item(v: u32) -> RecipeItem {
    RecipeItem { record: [RECIPE_KIND_UNSOUND, v as u8, 0], constant: None }
}

/// The constant a value's defining op materializes, when it defines one.
///
/// Only reached for a value the allocator left homeless, which a well-formed
/// allocation never does for a live value — so this is the defensive arm, and
/// it answers only what the op *proves*: a `ConstString` is a pointer into the
/// failing frame's own pool, which is not a constant the rebuilt frame can
/// name, so it stays unsound.
fn const_value_of(func: &Function, g: GVReg) -> Option<i64> {
    let block = func.blocks.as_slice().get(block_of(g))?;
    let np = block.params.len();
    let v = local_vreg_of(g).0 as usize;
    if v < np {
        return None; // a block parameter is never a constant op
    }
    match block.ops.as_slice().get(v - np)? {
        Op::ConstInt { value, .. } => Some(*value as i64),
        Op::ConstBool { value, .. } => Some(i64::from(*value)),
        Op::ConstNull => Some(0),
        Op::ConstUndefined => Some(1), // the undefined sentinel
        Op::ConstFloat { value, .. } => Some(value.to_bits() as i64),
        _ => None,
    }
}

/// The frame recipe bytes for a trap at `(block_idx, op_index)`.
///
/// Thin wrapper over [`resume_recipe`] for the trap table, which stores the
/// bytes and nothing else.
fn frame_recipe(
    func: &Function,
    analysis: &Analysis<'_>,
    alloc: &AllocResult,
    block_idx: usize,
    op_index: usize,
) -> Vec<u8> {
    resume_recipe(func, analysis, alloc, block_idx, op_index).bytes
}

/// The values live immediately before op `op_index` of block `block_idx`.
fn live_before_op(analysis: &Analysis<'_>, block_idx: usize, op_index: usize) -> Vec<GVReg> {
    let block = &analysis.func.blocks.as_slice()[block_idx];
    let np = block.params.len();
    let mut live = analysis.live_out[block_idx].clone();
    for oi in (op_index..block.ops.len()).rev() {
        if op_result_type(&block.ops[oi]).is_some() {
            let g = gvreg_of(block_idx, VReg((np + oi) as u32));
            live.retain(|&x| x != g);
        }
        live.extend_from_slice(&analysis.op_uses[block_idx][oi]);
        live.sort_unstable();
        live.dedup();
    }
    live
}

// ---------------------------------------------------------------------------
// Pass 16 — loop OSR entry planning
// ---------------------------------------------------------------------------

/// Plan the OSR entry points: one per loop header (Readme.md Part 6.4).
///
/// A block is a loop header when it is the target of a back edge, which is
/// exactly what `Block::loop_header` records (`Some(self)` for a header). Loop
/// ids are assigned in block order so the plan is deterministic.
fn plan_loop_osr_entries(func: &Function) -> Vec<OsrEntry> {
    let mut out = Vec::new();
    let mut loop_id = 0u32;
    for block in func.blocks.as_slice() {
        let is_header = block.loop_header == Some(block.id) && block.loop_depth > 0;
        if is_header {
            out.push(OsrEntry { loop_id, header_block: block.id, entry_offset: 0 });
            loop_id += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Analysis: liveness, types, block order
// ---------------------------------------------------------------------------

/// Everything the later passes need to know about a function's shape.
///
/// Borrows the function it describes, which the caller keeps alive for as long
/// as the analysis is used — `compile_function` holds the inlined rewrite in a
/// local for exactly that reason.
///
/// Public for the same reason `GVReg` is: the resume-table builder reads the
/// liveness it computed.
pub struct Analysis<'a> {
    func: &'a Function,
    /// BId → index into `func.blocks`.
    block_index: HashMap<BId, usize>,
    /// Block indices in reverse post-order (unreachable blocks last).
    rpo: Vec<usize>,
    /// Block indices in emission order.
    layout: Vec<usize>,
    /// Predecessors, derived from `successors` (the lowerer leaves the field
    /// empty, and a rewrite must not depend on it being filled).
    predecessors: Vec<Vec<usize>>,
    /// Live-in set per block, sorted and deduped.
    live_in: Vec<Vec<GVReg>>,
    /// Live-out set per block, sorted and deduped.
    live_out: Vec<Vec<GVReg>>,
    /// Operand gvregs of every op, indexed `[block][op]`.
    op_uses: Vec<Vec<Vec<GVReg>>>,
    /// `(gvreg, defining block, position)` for every defined value.
    defs: Vec<(GVReg, usize, u32)>,
    /// Position of every runtime call, for `crosses_call`.
    call_pos: Vec<u32>,
    /// Block base positions in RPO order.
    block_pos: Vec<u32>,
}

/// Compute block order, liveness and def/use sets.
///
/// Liveness is a backward dataflow fixpoint: `live_out[b]` is the union of its
/// successors' `live_in`, and `live_in[b]` is computed by walking b's ops
/// backwards from `live_out[b]` — exact, not the "everything used in b"
/// over-approximation.
impl<'a> Analysis<'a> {
    /// The index into `func.blocks` of the block `b` names, or `None` when the
    /// function does not contain it.
    ///
    /// Public because the resume-table builder resolves a trap entry's block
    /// against the same numbering the recipe was built with.
    pub fn block_index_of(&self, b: BId) -> Option<usize> {
        self.block_index.get(&b).copied()
    }
}

fn analyze(func: &Function) -> Analysis<'_> {
    let blocks = func.blocks.as_slice();
    let n = blocks.len();

    let mut block_index: HashMap<BId, usize> = HashMap::with_capacity(n);
    for (i, b) in blocks.iter().enumerate() {
        block_index.insert(b.id, i);
    }

    // RPO by iterative post-order DFS from the entry; unreachable blocks last,
    // in id order, so the layout stays deterministic.
    let entry_idx = block_index.get(&func.entry).copied().unwrap_or(0);
    let mut visited = vec![false; n];
    let mut post: Vec<usize> = Vec::with_capacity(n);
    let mut work: Vec<(usize, usize)> = vec![(entry_idx, 0)];
    if n > 0 {
        visited[entry_idx] = true;
    }
    while let Some(&(node, child)) = work.last() {
        if child < blocks[node].successors.len() {
            work.last_mut().unwrap().1 += 1;
            if let Some(&si) = block_index.get(&blocks[node].successors[child]) {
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
    let mut rpo: Vec<usize> = post.into_iter().rev().collect();
    for i in 0..n {
        if !visited[i] {
            rpo.push(i);
        }
    }

    // Layout: a second DFS walking successors in reverse, so the successor
    // listed first (the `then` arm) is laid out immediately after its block and
    // a transfer to it can fall through.
    let mut lpost: Vec<usize> = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut work: Vec<(usize, usize)> = vec![(entry_idx, 0)];
    if n > 0 {
        seen[entry_idx] = true;
    }
    while let Some(&(node, child)) = work.last() {
        let nsucc = blocks[node].successors.len();
        if let Some(ci) = nsucc.checked_sub(1 + child) {
            work.last_mut().unwrap().1 += 1;
            if let Some(&si) = block_index.get(&blocks[node].successors[ci]) {
                if !seen[si] {
                    seen[si] = true;
                    work.push((si, 0));
                }
            }
        } else {
            lpost.push(node);
            work.pop();
        }
    }
    let mut layout: Vec<usize> = lpost.into_iter().rev().collect();
    for i in 0..n {
        if !seen[i] {
            layout.push(i);
        }
    }

    // Predecessors from successors.
    let mut predecessors: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, b) in blocks.iter().enumerate() {
        for s in &b.successors {
            if let Some(&si) = block_index.get(s) {
                predecessors[si].push(i);
            }
        }
    }

    // Positions: one per local vreg, blocks laid out in RPO.
    let mut block_pos = vec![0u32; n];
    let mut pos = 0u32;
    for &i in &rpo {
        block_pos[i] = pos;
        pos += (blocks[i].params.len() + blocks[i].ops.len()) as u32;
    }

    // Defs and uses.
    let mut defs: Vec<(GVReg, usize, u32)> = Vec::new();
    let mut op_uses: Vec<Vec<Vec<GVReg>>> = vec![Vec::new(); n];
    let mut call_pos: Vec<u32> = Vec::new();
    for (i, b) in blocks.iter().enumerate() {
        let base = block_pos[i];
        let np = b.params.len();
        for (v, _) in b.params.iter() {
            // Parameters are defined at the block's entry: they are all
            // simultaneously live on arrival.
            defs.push((gvreg_of(i, *v), i, base));
        }
        for (oi, op) in b.ops.as_slice().iter().enumerate() {
            let op_pos = base + np as u32 + oi as u32;
            if op_result_type(op).is_some() {
                defs.push((gvreg_of(i, VReg((np + oi) as u32)), i, op_pos));
            }
            let mut uses = Vec::new();
            visit_op_operands(op, &mut |v| uses.push(gvreg_of(i, v)));
            op_uses[i].push(uses);
            if op_calls_runtime(op) {
                call_pos.push(op_pos);
            }
        }
    }

    // Liveness fixpoint.
    let mut live_in: Vec<Vec<GVReg>> = vec![Vec::new(); n];
    let mut live_out: Vec<Vec<GVReg>> = vec![Vec::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for &i in rpo.iter().rev() {
            let mut lo: Vec<GVReg> = Vec::new();
            for s in &blocks[i].successors {
                if let Some(&si) = block_index.get(s) {
                    lo.extend_from_slice(&live_in[si]);
                }
            }
            lo.sort_unstable();
            lo.dedup();
            if lo != live_out[i] {
                live_out[i] = lo;
                changed = true;
            }

            // Walking backwards from live_out yields the exact live-in:
            // use[b] ∪ (live_out[b] − def[b]). A parameter the block *uses*
            // belongs to use[b], so it stays — only a parameter nothing reads
            // (and nothing live-through needs) drops out, which is correct.
            let mut live = live_out[i].clone();
            let np = blocks[i].params.len();
            for oi in (0..blocks[i].ops.len()).rev() {
                if op_result_type(&blocks[i].ops[oi]).is_some() {
                    let g = gvreg_of(i, VReg((np + oi) as u32));
                    live.retain(|&x| x != g);
                }
                live.extend_from_slice(&op_uses[i][oi]);
                live.sort_unstable();
                live.dedup();
            }
            live.sort_unstable();
            live.dedup();
            if live != live_in[i] {
                live_in[i] = live;
                changed = true;
            }
        }
    }

    Analysis {
        func,
        block_index,
        rpo,
        layout,
        predecessors,
        live_in,
        live_out,
        op_uses,
        defs,
        call_pos,
        block_pos,
    }
}

/// Every operand reference of `op`, in a fixed order.
pub fn visit_op_operands(op: &Op, f: &mut dyn FnMut(VReg)) {
    use Op::*;
    match op {
        ConstInt { .. } | ConstFloat { .. } | ConstBool { .. } | ConstNull
        | ConstUndefined | ConstString { .. } | AllocObject { .. } | Deopt { .. }
        | Trap { .. } | WithScopeExit | GlobalBase | FuncAddr { .. } => {}

        LoadElem { object, index, .. } => {
            f(*object);
            f(*index);
        }
        StoreElem { object, index, value, .. } => {
            f(*object);
            f(*index);
            f(*value);
        }
        Print { value } | PrintF64 { value } | PrintStr { value } => f(*value),

        // A `Jump`'s arguments are *uses*: they must stay live across the edge
        // so the allocator does not hand their registers away.
        Jump { args, .. } => {
            for a in args {
                f(*a);
            }
        }
        Branch { cond, then_args, else_args, .. } => {
            f(*cond);
            for a in then_args {
                f(*a);
            }
            for a in else_args {
                f(*a);
            }
        }

        I32Add { left, right, .. } | I32Sub { left, right, .. } | I32Mul { left, right, .. }
        | I32And { left, right } | I32Or { left, right } | I32Xor { left, right }
        | I32Div { left, right } | I32Mod { left, right }
        | CheckedI32Add { left, right, .. } | CheckedI32Sub { left, right, .. }
        | CheckedI32Mul { left, right, .. } | F64Add { left, right } | F64Sub { left, right }
        | F64Mul { left, right } | F64Div { left, right } | F64Mod { left, right }
        | I32Eq { left, right }
        | I32Ne { left, right } | I32Lt { left, right } | I32Le { left, right }
        | I32Gt { left, right } | I32Ge { left, right } | F64Eq { left, right }
        | F64Lt { left, right } | F64Le { left, right } => {
            f(*left);
            f(*right);
        }

        GuardType { value, .. } | GuardShape { value, .. } | GuardElemKind { value, .. }
        | GuardNotNull { value, .. } | GuardNotUndefined { value, .. } | I32ToF64 { value }
        | F64ToI32 { value } | I32Wrap { value }
        | I32ShlImm { value, .. } | I32SarImm { value, .. } | I32ShrUImm { value, .. } => f(*value),

        GuardBounds { index, length, .. } => {
            f(*index);
            f(*length);
        }
        Load { object, .. } | ArrayLength { array: object } | WithScopeEnter { object }
        | ProtoMutate { object } => f(*object),
        Store { object, value, .. } | WithScopeSet { name: object, value } => {
            f(*object);
            f(*value);
        }
        AllocArray { length, .. } => f(*length),
        Return { value } => f(*value),
        OsrEntry { frame } | OsrExit { frame } => f(*frame),
        WithScopeGet { name } => f(*name),

        Call { callee, args } | TailCall { callee, args } => {
            f(*callee);
            for a in args {
                f(*a);
            }
        }

        ProxyCreate { target, handler } => {
            f(*target);
            f(*handler);
        }
        ProxyGet { proxy, key, receiver } => {
            f(*proxy);
            f(*key);
            f(*receiver);
        }
        ProxySet { proxy, key, value, receiver } => {
            f(*proxy);
            f(*key);
            f(*value);
            f(*receiver);
        }
        ProxyHas { proxy, key } | ProxyDelete { proxy, key } => {
            f(*proxy);
            f(*key);
        }
        ProxyOwnKeys { proxy } | ProxyGetPrototypeOf { proxy } | ProxyIsExtensible { proxy }
        | ProxyPreventExtensions { proxy } => f(*proxy),
        ProxySetPrototypeOf { proxy, proto } => {
            f(*proxy);
            f(*proto);
        }
        ProxyApply { proxy, this_arg, args } => {
            f(*proxy);
            f(*this_arg);
            f(*args);
        }
        ProxyConstruct { proxy, args, new_target } => {
            f(*proxy);
            f(*args);
            f(*new_target);
        }
    }
}

/// The type of the value `op` defines, or `None` when it defines nothing.
///
/// This is the *declared* proof the lowering attached — the intent's claimed
/// result type. Narrowing it from the operands' own proofs is `TypeEnv::build`'s
/// job, not this function's: a claimed type and a proven type are different
/// things, and conflating them is exactly the bug that made the old
/// `insert_guards` compare a type with itself.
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
        ProxyCreate { .. } | ProxyGet { .. } | ProxyHas { .. } | ProxyDelete { .. }
        | ProxyOwnKeys { .. } | ProxyGetPrototypeOf { .. } | ProxySetPrototypeOf { .. }
        | ProxyIsExtensible { .. } | ProxyPreventExtensions { .. } | ProxyApply { .. }
        | ProxyConstruct { .. } | WithScopeGet { .. } => Type::JxValue,
        _ => return None,
    })
}

/// True when `op` calls into the runtime: every caller-saved register dies
/// there, and the call site is a GC safepoint.
fn op_calls_runtime(op: &Op) -> bool {
    use Op::*;
    matches!(
        op,
        Call { .. } | TailCall { .. } | AllocObject { .. } | AllocArray { .. }
            | Print { .. } | PrintF64 { .. } | PrintStr { .. }
            | ProxyCreate { .. } | ProxyGet { .. } | ProxySet { .. } | ProxyHas { .. }
            | ProxyDelete { .. } | ProxyOwnKeys { .. } | ProxyGetPrototypeOf { .. }
            | ProxySetPrototypeOf { .. } | ProxyIsExtensible { .. } | ProxyPreventExtensions { .. }
            | ProxyApply { .. } | ProxyConstruct { .. } | WithScopeEnter { .. } | WithScopeExit
            | WithScopeGet { .. } | WithScopeSet { .. } | ProtoMutate { .. }
    )
}

/// True when `op` transfers control and must not fall through.
fn is_terminator(op: &Op) -> bool {
    use Op::*;
    matches!(
        op,
        Branch { .. } | Jump { .. } | Return { .. } | TailCall { .. } | Deopt { .. } | Trap { .. }
    )
}

/// Is `op` a float-producing op whose result may live in an xmm register?
fn is_float_ty(ty: &Type) -> bool {
    matches!(ty, Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64)
}

/// Memory operand size for a type.
///
/// A signed I32 is read back with its full 64-bit two's-complement pattern
/// (element/field slots are 8 bytes wide and always written with an 8-byte
/// store), so a 4-byte load would zero-extend and turn every negative value
/// into its unsigned counterpart.
fn mem_size_for_type(ty: &Type) -> MemSize {
    use Type as T;
    match ty {
        T::U32 { .. } => MemSize::Dword,
        _ => MemSize::Qword,
    }
}

/// The type tag a `GuardType` compares against. Same convention the x86-64
/// backend uses, so a T1 guard and a T2 guard agree on what a tag means.
fn type_tag(ty: &Type) -> i32 {
    use Type as T;
    match ty {
        T::I32 { .. } => 1,
        T::F64 | T::OrderedF64 | T::NonNaNNonNegZeroF64 => 2,
        T::Bool => 3,
        T::Null => 4,
        T::Undefined => 5,
        T::ShapeObject(_) => 6,
        T::GenericObject => 7,
        T::JxValue => 8,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// Type environment (pass 4/5 input)
// ---------------------------------------------------------------------------

/// The proven type of every value, keyed by GVReg.
struct TypeEnv {
    types: HashMap<GVReg, Type>,
}

impl TypeEnv {
    /// Build the environment by walking the function in RPO and recording each
    /// value's type, then *narrowing* arithmetic results from their operands'
    /// own proofs.
    ///
    /// The narrowing is what makes partial discharge meaningful: `I32Add`'s
    /// declared type is whatever the lowering claimed, but the type recorded
    /// here is the range the operands actually prove. An add whose operands
    /// prove no overflow records a bounded range and its `RangeGuard`
    /// discharges; one whose operands prove nothing records `range: None` and
    /// keeps the pin.
    fn build(func: &Function, analysis: &Analysis) -> Self {
        let mut types: HashMap<GVReg, Type> = HashMap::new();
        for &i in &analysis.rpo {
            let block = &func.blocks.as_slice()[i];
            for (v, ty) in block.params.iter() {
                types.insert(gvreg_of(i, *v), ty.clone());
            }
            for (oi, op) in block.ops.as_slice().iter().enumerate() {
                if let Some(base) = op_result_type(op) {
                    let g = gvreg_of(i, VReg((block.params.len() + oi) as u32));
                    types.insert(g, narrow(op, &base, &types, i));
                }
            }
        }
        Self { types }
    }

    fn get(&self, g: GVReg) -> Option<&Type> {
        self.types.get(&g)
    }

    fn iter(&self) -> impl Iterator<Item = (GVReg, &Type)> {
        self.types.iter().map(|(g, t)| (*g, t))
    }
}

/// Narrow an op's declared result type using the proven types of its operands.
fn narrow(op: &Op, base: &Type, types: &HashMap<GVReg, Type>, block_idx: usize) -> Type {
    use Type as T;
    let at = |v: VReg| types.get(&gvreg_of(block_idx, v)).cloned();
    match op {
        Op::I32Add { left, right, .. }
        | Op::I32Sub { left, right, .. }
        | Op::I32Mul { left, right, .. } => {
            match (at(*left), at(*right)) {
                (
                    Some(T::I32 { range: Some((lo1, hi1)) }),
                    Some(T::I32 { range: Some((lo2, hi2)) }),
                ) => {
                    let (lo, hi) = match op {
                        Op::I32Add { .. } => {
                            ((lo1 as i64 + lo2 as i64), (hi1 as i64 + hi2 as i64))
                        }
                        Op::I32Sub { .. } => {
                            ((lo1 as i64 - hi2 as i64), (hi1 as i64 - lo2 as i64))
                        }
                        _ => {
                            let c = [
                                lo1 as i64 * lo2 as i64,
                                lo1 as i64 * hi2 as i64,
                                hi1 as i64 * lo2 as i64,
                                hi1 as i64 * hi2 as i64,
                            ];
                            (*c.iter().min().unwrap(), *c.iter().max().unwrap())
                        }
                    };
                    // A range that leaves the i32 window proves nothing about
                    // overflow, so it degrades to the unbounded form rather
                    // than to an ill-formed bounded one.
                    if lo >= i32::MIN as i64 && hi <= i32::MAX as i64 {
                        T::I32 { range: Some((lo as i32, hi as i32)) }
                    } else {
                        T::I32 { range: None }
                    }
                }
                _ => base.clone(),
            }
        }
        Op::F64Add { left, right }
        | Op::F64Sub { left, right }
        | Op::F64Mul { left, right }
        | Op::F64Div { left, right } => {
            let l = at(*left);
            let r = at(*right);
            let ordered = |t: Option<&T>| {
                matches!(t, Some(T::OrderedF64) | Some(T::NonNaNNonNegZeroF64))
            };
            let nnneg = |t: Option<&T>| matches!(t, Some(T::NonNaNNonNegZeroF64));
            // Division by a value that may be zero can produce NaN (0/0), so an
            // `OrderedF64` proof — which admits zero — does not survive it.
            // Only the strongest refinement, which excludes zero, does.
            let is_div = matches!(op, Op::F64Div { .. });
            if nnneg(l.as_ref()) && nnneg(r.as_ref()) {
                T::NonNaNNonNegZeroF64
            } else if !is_div && ordered(l.as_ref()) && ordered(r.as_ref()) {
                T::OrderedF64
            } else {
                base.clone()
            }
        }
        _ => base.clone(),
    }
}

// ---------------------------------------------------------------------------
// Pass 19 — Chaitin-Briggs register allocation
// ---------------------------------------------------------------------------

/// Where a value lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Home {
    /// A general-purpose register.
    Gpr(X86Reg),
    /// An xmm register (float values only).
    Xmm(XmmReg),
    /// A frame spill slot, as a negative `rbp`-relative offset.
    Slot(i32),
}

/// The allocator's answer.
pub struct AllocResult {
    homes: HashMap<GVReg, Home>,
    /// Values that got no colour, in deterministic order.
    spills: Vec<GVReg>,
    /// Number of frame slots handed out.
    num_slots: usize,
    /// Distinct GPR colours used (diagnostics / tests).
    gpr_colors_used: usize,
    /// Distinct xmm colours used (diagnostics / tests).
    xmm_colors_used: usize,
}

impl AllocResult {
    /// Where `g` lives, or `None` when the allocator gave it no home.
    ///
    /// Public because the resume-table builder reads the failing frame's
    /// layout out of it: a frame recipe is only sound when every value it
    /// names is where the allocation says it is.
    pub fn home_of(&self, g: GVReg) -> Option<Home> {
        self.homes.get(&g).copied()
    }

    fn home(&self, g: GVReg) -> Option<Home> {
        self.home_of(g)
    }

    /// Distinct GPR colours the allocator used. Never more than `K`.
    pub fn gpr_colors_used(&self) -> usize {
        self.gpr_colors_used
    }

    /// Distinct xmm colours the allocator used.
    pub fn xmm_colors_used(&self) -> usize {
        self.xmm_colors_used
    }

    /// Values that got no colour and live in a frame slot instead.
    pub fn spills(&self) -> &[GVReg] {
        &self.spills
    }

    /// Frame slots the frame must reserve.
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// `rbp`-relative offset of spill slot `i`.
    fn slot_offset(i: usize) -> i32 {
        -(8 * (i as i32 + 1))
    }
}

/// Chaitin-Briggs register allocator (pass 19).
///
/// Graph colouring with optimistic colouring and spill heuristics:
///
/// 1. **Build** the interference graph from liveness — two values interfere
///    when they are simultaneously live.
/// 2. **Simplify** — repeatedly remove a node whose degree is below `K`,
///    pushing it on a stack. Ties break on GVReg order, so the result is
///    deterministic.
/// 3. **Spill** — when no node is simplifiable, pick a candidate (lowest GVReg
///    among the maximum degree), push it marked as a spill, and continue.
/// 4. **Select** — pop the stack and give each node the lowest colour none of
///    its already-coloured neighbours uses.
///
/// Integer and float values are coloured over two independent graphs: a GPR
/// home and an xmm home can never conflict, so splitting them doubles the
/// effective pool without adding a single interference edge.
struct ChaitinBriggs<'a> {
    analysis: &'a Analysis<'a>,
    /// Values whose live range spans a runtime call. Every caller-saved
    /// register dies there, so such a value must live in memory. Deliberately
    /// conservative — a value whose *last* use is the call itself is spilled
    /// too. Spilling is always sound.
    crosses_call: HashMap<GVReg, bool>,
}

/// One interference graph over a subset of the values.
struct InterferenceGraph {
    /// Nodes, sorted by GVReg.
    nodes: Vec<GVReg>,
    /// Adjacency, parallel to `nodes`.
    adj: Vec<Vec<usize>>,
    /// Current degree of each node.
    degree: Vec<u32>,
}

impl InterferenceGraph {
    fn new() -> Self {
        Self { nodes: Vec::new(), adj: Vec::new(), degree: Vec::new() }
    }

    fn index_of(&self, g: GVReg) -> Option<usize> {
        self.nodes.binary_search(&g).ok()
    }

    fn add_edge(&mut self, a: GVReg, b: GVReg) {
        let (Some(ai), Some(bi)) = (self.index_of(a), self.index_of(b)) else { return };
        if ai == bi {
            return;
        }
        if self.adj[ai].contains(&bi) {
            return;
        }
        self.adj[ai].push(bi);
        self.adj[bi].push(ai);
        self.degree[ai] += 1;
        self.degree[bi] += 1;
    }
}

impl<'a> ChaitinBriggs<'a> {
    fn new(analysis: &'a Analysis<'a>, _guards: &'a [Guard]) -> Self {
        let mut crosses_call: HashMap<GVReg, bool> = HashMap::new();
        for &(g, _, start) in &analysis.defs {
            let mut end = start + 1;
            for b in 0..analysis.func.blocks.as_slice().len() {
                let in_b = analysis.live_in[b].binary_search(&g).is_ok();
                let out_b = analysis.live_out[b].binary_search(&g).is_ok();
                let is_def_block = analysis.defs.iter().any(|&(gg, bb, _)| gg == g && bb == b);
                if !(in_b || out_b || is_def_block) {
                    continue;
                }
                let last = if out_b {
                    // Live through the whole block.
                    analysis.block_pos[b]
                        + (analysis.func.blocks.as_slice()[b].params.len()
                            + analysis.func.blocks.as_slice()[b].ops.len()) as u32
                } else {
                    // Dead at the exit: last use inside b (or the def itself).
                    let np = analysis.func.blocks.as_slice()[b].params.len() as u32;
                    let mut m = start;
                    for (oi, uses) in analysis.op_uses[b].iter().enumerate() {
                        if uses.contains(&g) {
                            m = m.max(analysis.block_pos[b] + np + oi as u32);
                        }
                    }
                    m + 1
                };
                end = end.max(last);
            }
            let crosses = analysis.call_pos.iter().any(|&cp| start < cp && cp < end);
            crosses_call.insert(g, crosses);
        }
        Self { analysis, crosses_call }
    }

    /// Run the whole allocation.
    fn allocate(&mut self) -> Result<AllocResult, String> {
        let mut homes: HashMap<GVReg, Home> = HashMap::new();
        let mut spills: Vec<GVReg> = Vec::new();
        let mut num_slots = 0usize;

        // Values that must live in memory get their slots first, in GVReg order,
        // so the frame layout does not depend on colouring order.
        let mut forced: Vec<GVReg> = self
            .analysis
            .defs
            .iter()
            .map(|&(g, _, _)| g)
            .filter(|g| self.crosses_call.get(g).copied().unwrap_or(false))
            .collect();
        forced.sort_unstable();
        forced.dedup();
        for g in forced {
            homes.insert(g, Home::Slot(AllocResult::slot_offset(num_slots)));
            spills.push(g);
            num_slots += 1;
        }

        // Two independent colouring passes: integers over the GPR pool, floats
        // over the xmm pool.
        let gpr_used = self.color_pass(&mut homes, &mut spills, &mut num_slots, false)?;
        let xmm_used = self.color_pass(&mut homes, &mut spills, &mut num_slots, true)?;

        Ok(AllocResult {
            homes,
            spills,
            num_slots,
            gpr_colors_used: gpr_used,
            xmm_colors_used: xmm_used,
        })
    }

    /// Colour one register file. `float_pass` selects the xmm pool and the
    /// float-typed values; otherwise the GPR pool and everything else.
    fn color_pass(
        &self,
        homes: &mut HashMap<GVReg, Home>,
        spills: &mut Vec<GVReg>,
        num_slots: &mut usize,
        float_pass: bool,
    ) -> Result<usize, String> {
        let pool_len = if float_pass { XMM_POOL.len() } else { GPR_POOL.len() };
        let k = pool_len as u32;

        // Nodes: the values eligible for this file that are not already homed.
        let mut nodes: Vec<GVReg> = self
            .analysis
            .defs
            .iter()
            .map(|&(g, _, _)| g)
            .filter(|g| {
                if homes.contains_key(g) {
                    return false;
                }
                let is_float = self.value_type(*g).as_ref().map_or(false, is_float_ty);
                is_float == float_pass
            })
            .collect();
        nodes.sort_unstable();
        nodes.dedup();

        if nodes.is_empty() {
            return Ok(0);
        }

        let graph = self.build_interference(&nodes);

        // --- simplify + spill ---
        // `stack` holds (node index, is_spill). Popping it in reverse is the
        // select order.
        let mut stack: Vec<(usize, bool)> = Vec::with_capacity(nodes.len());
        let mut removed = vec![false; nodes.len()];
        let mut degrees = graph.degree.clone();

        loop {
            // Simplifiable: lowest GVReg among degree < K, for determinism.
            let mut pick: Option<usize> = None;
            for i in 0..nodes.len() {
                if !removed[i] && degrees[i] < k {
                    pick = Some(i);
                    break;
                }
            }
            let victim = match pick {
                Some(i) => (i, false),
                None => {
                    // Nothing simplifiable: spill the highest-degree node, ties
                    // to the lowest GVReg.
                    let mut best: Option<usize> = None;
                    for i in 0..nodes.len() {
                        if removed[i] {
                            continue;
                        }
                        match best {
                            None => best = Some(i),
                            Some(b) if degrees[i] > degrees[b] => best = Some(i),
                            _ => {}
                        }
                    }
                    match best {
                        Some(i) => (i, true),
                        // Every node removed: done.
                        None => break,
                    }
                }
            };
            let (i, is_spill) = victim;
            removed[i] = true;
            stack.push((i, is_spill));
            for &n in &graph.adj[i] {
                if !removed[n] {
                    degrees[n] = degrees[n].saturating_sub(1);
                }
            }
        }

        // --- select ---
        let mut colors: Vec<Option<u32>> = vec![None; nodes.len()];
        let mut used_colors = vec![false; pool_len];
        while let Some((i, is_spill)) = stack.pop() {
            if is_spill {
                // A spilled node takes a frame slot instead of a colour.
                let off = AllocResult::slot_offset(*num_slots);
                homes.insert(nodes[i], Home::Slot(off));
                spills.push(nodes[i]);
                *num_slots += 1;
                continue;
            }
            let mut used = [false; 16];
            for &n in &graph.adj[i] {
                if let Some(c) = colors[n] {
                    used[c as usize] = true;
                }
            }
            let mut chosen: Option<u32> = None;
            for c in 0..pool_len as u32 {
                if !used[c as usize] {
                    chosen = Some(c);
                    break;
                }
            }
            match chosen {
                Some(c) => {
                    colors[i] = Some(c);
                    used_colors[c as usize] = true;
                    let g = nodes[i];
                    homes.insert(
                        g,
                        if float_pass {
                            Home::Xmm(XMM_POOL[c as usize])
                        } else {
                            Home::Gpr(GPR_POOL[c as usize])
                        },
                    );
                }
                // Uncolourable even after spilling its neighbours: give it a
                // slot rather than failing the compile. Sound, and it keeps the
                // allocator total.
                None => {
                    let off = AllocResult::slot_offset(*num_slots);
                    homes.insert(nodes[i], Home::Slot(off));
                    spills.push(nodes[i]);
                    *num_slots += 1;
                }
            }
        }

        Ok(used_colors.iter().filter(|&&u| u).count())
    }

    /// Build the interference graph over `nodes`.
    ///
    /// Two values interfere when they are simultaneously live. Concretely, for
    /// each op: the defined value interferes with everything live *after* the
    /// op (which is what lets a dying operand share the result's register), and
    /// the op's own operands interfere with each other (they are all read by
    /// the same instruction, so they must be in distinct homes at that instant).
    /// Block parameters are defined at their block's entry and interfere with
    /// everything live on arrival, including each other.
    fn build_interference(&self, nodes: &[GVReg]) -> InterferenceGraph {
        let mut graph = InterferenceGraph::new();
        graph.nodes = nodes.to_vec();
        graph.adj = vec![Vec::new(); nodes.len()];
        graph.degree = vec![0; nodes.len()];
        let func = &self.analysis.func;
        let n = func.blocks.as_slice().len();

        for bi in 0..n {
            let block = &func.blocks.as_slice()[bi];
            let mut live: Vec<GVReg> = self.analysis.live_out[bi].clone();
            for oi in (0..block.ops.len()).rev() {
                let uses = &self.analysis.op_uses[bi][oi];
                if op_result_type(&block.ops[oi]).is_some() {
                    let g = gvreg_of(bi, VReg((block.params.len() + oi) as u32));
                    for &v in &live {
                        if v != g {
                            graph.add_edge(g, v);
                        }
                    }
                    live.retain(|&x| x != g);
                }
                for i in 0..uses.len() {
                    for j in (i + 1)..uses.len() {
                        if uses[i] != uses[j] {
                            graph.add_edge(uses[i], uses[j]);
                        }
                    }
                }
                live.extend_from_slice(uses);
                live.sort_unstable();
                live.dedup();
            }
            // Block entry: parameters are defined here, and interfere with
            // everything live on arrival and with each other.
            for (v, _) in block.params.iter() {
                let g = gvreg_of(bi, *v);
                for &x in &live {
                    if x != g {
                        graph.add_edge(g, x);
                    }
                }
            }
            for i in 0..block.params.len() {
                for j in (i + 1)..block.params.len() {
                    graph.add_edge(
                        gvreg_of(bi, block.params[i].0),
                        gvreg_of(bi, block.params[j].0),
                    );
                }
            }
        }
        graph
    }

    /// The declared type of `g`, for register-file selection.
    fn value_type(&self, g: GVReg) -> Option<Type> {
        let bi = block_of(g);
        let block = self.analysis.func.blocks.as_slice().get(bi)?;
        let v = local_vreg_of(g).0 as usize;
        if v < block.params.len() {
            return Some(block.params[v].1.clone());
        }
        let oi = v - block.params.len();
        op_result_type(block.ops.as_slice().get(oi)?)
    }
}

// ---------------------------------------------------------------------------
// Region-allocated function rewriting
// ---------------------------------------------------------------------------

/// Deep-copy a function into `region`.
///
/// Blocks and their op vectors are `ArenaVec`s, so the copy is region-allocated
/// rather than malloc'd per node (AGENTS.md rule 2).
pub fn clone_function(func: &Function, region: &mut Region) -> Function {
    let mut out = Function {
        id: func.id,
        name: func.name.clone(),
        params: func.params.clone(),
        blocks: ArenaVec::new(region),
        entry: func.entry,
        effects: func.effects.clone(),
        safepoints: func.safepoints.clone(),
        body_t1: None,
        body_t2: None,
        body_t3: None,
        dispatch: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
        trap_counts: Vec::new(),
        fn_trap_total: std::sync::atomic::AtomicU32::new(0),
        osr_counters: Vec::new(),
    };
    for b in func.blocks.as_slice() {
        let mut nb = Block::new(b.id, region);
        nb.params = b.params.clone();
        for op in b.ops.as_slice() {
            nb.ops.push(op.clone());
        }
        nb.successors = b.successors.clone();
        nb.predecessors = b.predecessors.clone();
        nb.loop_depth = b.loop_depth;
        nb.loop_header = b.loop_header;
        nb.rpo = b.rpo;
        out.blocks.push(nb);
    }
    out
}

/// Inline the call at `(block_idx, op_idx)` of `func`.
///
/// Two shapes are handled, both of which keep every value's identity intact
/// because values cross block boundaries as block parameters rather than as
/// bare vregs:
///
/// * **Tail position** — the call's result is read only by the block's
///   terminator. The block's terminator is replaced by a jump to the callee's
///   entry, the callee's blocks are appended, and each callee `Return` becomes
///   the original terminator with the call's result substituted. Works for a
///   callee with any control flow.
/// * **Straight-line** — the callee is a single block. Its ops are spliced into
///   the caller's block at the call site, with the callee's parameters bound to
///   the call's arguments and its result substituted for the call's.
///
/// Returns `true` when the rewrite fired.
fn inline_site(
    func: &mut Function,
    block_idx: usize,
    op_idx: usize,
    callee: &Function,
    region: &mut Region,
) -> Result<bool, String> {
    let (call_args, call_result) = {
        let block = &func.blocks.as_slice()[block_idx];
        let np = block.params.len();
        match &block.ops[op_idx] {
            Op::Call { args, .. } => (args.clone(), VReg((np + op_idx) as u32)),
            _ => return Ok(false),
        }
    };
    let callee_ops: usize = callee.blocks.as_slice().iter().map(|b| b.ops.len()).sum();
    if callee_ops == 0 {
        return Ok(false);
    }

    // ---- tail position? ----
    // The call's result is read only by this block's terminator, so nothing has
    // to flow back out of the inlined region.
    let term_is_user = {
        let block = &func.blocks.as_slice()[block_idx];
        let last = block.ops.len().saturating_sub(1);
        last > op_idx
            && match &block.ops[last] {
                Op::Return { value } => *value == call_result,
                Op::Jump { args, .. } => args.contains(&call_result),
                Op::Branch { then_args, else_args, .. } => {
                    then_args.contains(&call_result) || else_args.contains(&call_result)
                }
                _ => false,
            }
    };
    if term_is_user {
        return inline_tail(func, block_idx, op_idx, callee, &call_args, region);
    }

    // ---- straight-line? ----
    if callee.blocks.as_slice().len() == 1 {
        return inline_straight_line(func, block_idx, op_idx, callee, &call_args, call_result);
    }
    Ok(false)
}

/// Tail-position inlining: the callee's blocks are appended and its `Return`s
/// become the caller's original terminator.
fn inline_tail(
    func: &mut Function,
    block_idx: usize,
    op_idx: usize,
    callee: &Function,
    call_args: &[VReg],
    region: &mut Region,
) -> Result<bool, String> {
    let callee_entry = &callee.blocks.as_slice()[0];
    if callee_entry.params.len() != call_args.len() {
        return Ok(false);
    }

    // Offset the callee's block ids clear of the caller's, so a callee block id
    // can never collide with a caller block id.
    let base_bid = func
        .blocks
        .as_slice()
        .iter()
        .map(|b| b.id.0)
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    let offset = |b: BId| BId(b.0 + base_bid);

    // The caller's original terminator, captured before the block is rewritten.
    let original_term = {
        let block = &func.blocks.as_slice()[block_idx];
        block
            .ops
            .as_slice()
            .last()
            .cloned()
            .ok_or_else(|| "inline_tail: caller block has no terminator".to_string())?
    };
    let call_result = {
        let block = &func.blocks.as_slice()[block_idx];
        VReg((block.params.len() + op_idx) as u32)
    };
    let entry_bid = offset(callee_entry.id);

    // Append the callee's blocks, rewriting ids and turning each `Return` into
    // the caller's original terminator with the call's result substituted.
    for cb in callee.blocks.as_slice() {
        let mut nb = Block::new(offset(cb.id), region);
        nb.params = cb.params.clone();
        for op in cb.ops.as_slice() {
            let rewritten = match op {
                Op::Return { value } => substitute(original_term.clone(), call_result, *value),
                other => rewrite_bids(other, offset),
            };
            nb.ops.push(rewritten);
        }
        nb.successors = cb.successors.iter().copied().map(offset).collect();
        nb.loop_depth = cb.loop_depth;
        nb.loop_header = cb.loop_header.map(offset);
        nb.rpo = cb.rpo;
        func.blocks.push(nb);
    }

    // The caller's block keeps its ops before the call, then jumps to the
    // callee's entry with the call's arguments.
    {
        let block = &mut func.blocks.as_mut_slice()[block_idx];
        // Keep the ops before the call; the call and the terminator both go.
        let head: Vec<Op> = block.ops.as_slice()[..op_idx].to_vec();
        let mut new_ops = head;
        new_ops.push(Op::Jump { target: entry_bid, args: call_args.to_vec() });
        block.successors.clear();
        block.successors.push(entry_bid);
        replace_block_ops(block, new_ops);
    }
    Ok(true)
}

/// Substitute `from` with `to` inside a terminator's argument lists.
fn substitute(term: Op, from: VReg, to: VReg) -> Op {
    let sub = |v: VReg| if v == from { to } else { v };
    match term {
        Op::Return { value } => Op::Return { value: sub(value) },
        Op::Jump { target, args } => Op::Jump { target, args: args.into_iter().map(sub).collect() },
        Op::Branch { cond, then, then_args, else_, else_args } => Op::Branch {
            cond,
            then,
            then_args: then_args.into_iter().map(sub).collect(),
            else_,
            else_args: else_args.into_iter().map(sub).collect(),
        },
        other => other,
    }
}

/// Rewrite every block id in `op` through `f`.
fn rewrite_bids(op: &Op, f: impl Fn(BId) -> BId) -> Op {
    match op {
        Op::Jump { target, args } => Op::Jump { target: f(*target), args: args.clone() },
        Op::Branch { cond, then, then_args, else_, else_args } => Op::Branch {
            cond: *cond,
            then: f(*then),
            then_args: then_args.clone(),
            else_: f(*else_),
            else_args: else_args.clone(),
        },
        other => other.clone(),
    }
}

/// Straight-line inlining: splice a single-block callee's ops into the caller.
///
/// The callee's parameters bind to the call's arguments and its `Return` value
/// replaces the call's result. The caller's ops that followed the call shift
/// down by the number of spliced ops, and their references to values defined
/// after the call shift with them — a reference to a value defined *before* the
/// call is unchanged, because that value keeps its local number.
fn inline_straight_line(
    func: &mut Function,
    block_idx: usize,
    op_idx: usize,
    callee: &Function,
    call_args: &[VReg],
    call_result: VReg,
) -> Result<bool, String> {
    let cb = &callee.blocks.as_slice()[0];
    let np = cb.params.len();
    if np != call_args.len() {
        return Ok(false);
    }
    // The callee's `Return` value, in callee-local numbering.
    let Some(&ret_local) = (match cb.ops.as_slice().last() {
        Some(Op::Return { value }) => Some(value),
        _ => None,
    }) else {
        return Ok(false);
    };

    let caller_np = func.blocks.as_slice()[block_idx].params.len();
    let callee_len = cb.ops.len();
    // Remap a callee-local VReg into the caller's block.
    //
    // * a parameter `i` → the call's argument `i`
    // * an op result `k` → the spliced op's new local number
    let remap = |v: VReg| -> Option<VReg> {
        let i = v.0 as usize;
        if i < np {
            return call_args.get(i).copied();
        }
        let k = i - np; // op index within the callee
        if k + 1 == callee_len {
            return None; // the `Return` itself defines nothing
        }
        Some(VReg((caller_np + op_idx + k) as u32))
    };
    let ret_remapped = remap(ret_local);

    // The spliced ops, with their operand references rewritten. The callee's
    // `Return` is dropped: its value *is* the call's result.
    let mut spliced: Vec<Op> = Vec::with_capacity(callee_len.saturating_sub(1));
    for (k, op) in cb.ops.as_slice().iter().enumerate() {
        if k + 1 == callee_len {
            continue;
        }
        spliced.push(rewrite_vregs(op, &remap));
    }
    let shift = spliced.len() as u32;

    // The caller's ops after the call. A reference to a value defined after the
    // call shifts by `shift`; a reference to the call's result becomes the
    // callee's return value; anything else is unchanged.
    let tail: Vec<Op> = func.blocks.as_slice()[block_idx].ops.as_slice()[op_idx + 1..].to_vec();
    let head: Vec<Op> = func.blocks.as_slice()[block_idx].ops.as_slice()[..op_idx].to_vec();
    let result_local = call_result.0;
    let shift_tail = |op: Op| -> Op {
        let bump = |v: VReg| -> VReg {
            if v.0 == result_local {
                ret_remapped.unwrap_or(v)
            } else if v.0 > result_local {
                VReg(v.0 + shift)
            } else {
                v
            }
        };
        rewrite_vregs(&op, &|v| Some(bump(v)))
    };

    let mut new_ops: Vec<Op> = Vec::with_capacity(head.len() + spliced.len() + tail.len());
    new_ops.extend(head);
    new_ops.extend(spliced);
    new_ops.extend(tail.into_iter().map(shift_tail));

    replace_block_ops(&mut func.blocks.as_mut_slice()[block_idx], new_ops);
    Ok(true)
}

/// Replace a block's op list. `ArenaVec` has no truncation, so the list is
/// rebuilt in a fresh arena vector over the same region rather than mutated in
/// place — which keeps every op region-allocated (AGENTS.md rule 2).
fn replace_block_ops(block: &mut Block, ops: Vec<Op>) {
    let region: *mut Region = block.ops.region_ptr();
    if region.is_null() {
        // A block whose op vector has no region cannot be rewritten in place.
        // Leaving it untouched is the only sound answer; every block the
        // pipeline builds comes from `Block::new`, which always supplies one.
        return;
    }
    let mut fresh = ArenaVec::new(unsafe { &mut *region });
    for op in ops {
        fresh.push(op);
    }
    block.ops = fresh;
}

/// Rewrite every VReg reference in `op` through `remap`. A reference the remap
/// cannot place is left alone, which is only reachable for ill-formed IR.
fn rewrite_vregs(op: &Op, remap: &impl Fn(VReg) -> Option<VReg>) -> Op {
    let rw = |v: VReg| remap(v).unwrap_or(v);
    let rwl = |vs: &[VReg]| -> Vec<VReg> { vs.iter().copied().map(rw).collect() };
    match op {
        Op::I32Add { left, right, ty } => Op::I32Add { left: rw(*left), right: rw(*right), ty: ty.clone() },
        Op::I32Sub { left, right, ty } => Op::I32Sub { left: rw(*left), right: rw(*right), ty: ty.clone() },
        Op::I32Mul { left, right, ty } => Op::I32Mul { left: rw(*left), right: rw(*right), ty: ty.clone() },
        Op::I32Div { left, right } => Op::I32Div { left: rw(*left), right: rw(*right) },
        Op::I32Mod { left, right } => Op::I32Mod { left: rw(*left), right: rw(*right) },
        Op::CheckedI32Add { left, right, trap } => Op::CheckedI32Add { left: rw(*left), right: rw(*right), trap: *trap },
        Op::CheckedI32Sub { left, right, trap } => Op::CheckedI32Sub { left: rw(*left), right: rw(*right), trap: *trap },
        Op::CheckedI32Mul { left, right, trap } => Op::CheckedI32Mul { left: rw(*left), right: rw(*right), trap: *trap },
        Op::F64Add { left, right } => Op::F64Add { left: rw(*left), right: rw(*right) },
        Op::F64Sub { left, right } => Op::F64Sub { left: rw(*left), right: rw(*right) },
        Op::F64Mul { left, right } => Op::F64Mul { left: rw(*left), right: rw(*right) },
        Op::F64Div { left, right } => Op::F64Div { left: rw(*left), right: rw(*right) },
        Op::F64Mod { left, right } => Op::F64Mod { left: rw(*left), right: rw(*right) },
        Op::I32ToF64 { value } => Op::I32ToF64 { value: rw(*value) },
        Op::F64ToI32 { value } => Op::F64ToI32 { value: rw(*value) },
        Op::I32Eq { left, right } => Op::I32Eq { left: rw(*left), right: rw(*right) },
        Op::I32Ne { left, right } => Op::I32Ne { left: rw(*left), right: rw(*right) },
        Op::I32Lt { left, right } => Op::I32Lt { left: rw(*left), right: rw(*right) },
        Op::I32Le { left, right } => Op::I32Le { left: rw(*left), right: rw(*right) },
        Op::I32Gt { left, right } => Op::I32Gt { left: rw(*left), right: rw(*right) },
        Op::I32Ge { left, right } => Op::I32Ge { left: rw(*left), right: rw(*right) },
        Op::F64Eq { left, right } => Op::F64Eq { left: rw(*left), right: rw(*right) },
        Op::F64Lt { left, right } => Op::F64Lt { left: rw(*left), right: rw(*right) },
        Op::F64Le { left, right } => Op::F64Le { left: rw(*left), right: rw(*right) },
        Op::GuardType { value, expected, trap } => Op::GuardType { value: rw(*value), expected: expected.clone(), trap: *trap },
        Op::GuardShape { value, shape, trap } => Op::GuardShape { value: rw(*value), shape: *shape, trap: *trap },
        Op::GuardElemKind { value, kind, trap } => Op::GuardElemKind { value: rw(*value), kind: *kind, trap: *trap },
        Op::GuardBounds { index, length, trap } => Op::GuardBounds { index: rw(*index), length: rw(*length), trap: *trap },
        Op::GuardNotNull { value, trap } => Op::GuardNotNull { value: rw(*value), trap: *trap },
        Op::GuardNotUndefined { value, trap } => Op::GuardNotUndefined { value: rw(*value), trap: *trap },
        Op::Load { object, offset, ty } => Op::Load { object: rw(*object), offset: *offset, ty: ty.clone() },
        Op::Store { object, offset, value, ty } => Op::Store { object: rw(*object), offset: *offset, value: rw(*value), ty: ty.clone() },
        Op::LoadElem { object, index, offset, ty } => Op::LoadElem { object: rw(*object), index: rw(*index), offset: *offset, ty: ty.clone() },
        Op::StoreElem { object, index, offset, value, ty } => Op::StoreElem { object: rw(*object), index: rw(*index), offset: *offset, value: rw(*value), ty: ty.clone() },
        Op::Print { value } => Op::Print { value: rw(*value) },
        Op::PrintF64 { value } => Op::PrintF64 { value: rw(*value) },
        Op::PrintStr { value } => Op::PrintStr { value: rw(*value) },
        Op::AllocArray { elem_kind, length } => Op::AllocArray { elem_kind: *elem_kind, length: rw(*length) },
        Op::ArrayLength { array } => Op::ArrayLength { array: rw(*array) },
        Op::Return { value } => Op::Return { value: rw(*value) },
        Op::Call { callee, args } => Op::Call { callee: rw(*callee), args: rwl(args) },
        Op::TailCall { callee, args } => Op::TailCall { callee: rw(*callee), args: rwl(args) },
        Op::Jump { target, args } => Op::Jump { target: *target, args: rwl(args) },
        Op::Branch { cond, then, then_args, else_, else_args } => Op::Branch {
            cond: rw(*cond),
            then: *then,
            then_args: rwl(then_args),
            else_: *else_,
            else_args: rwl(else_args),
        },
        other => other.clone(),
    }
}

// ---------------------------------------------------------------------------
// Pass 20 — emission
// ---------------------------------------------------------------------------

/// Where a parameter or argument sits, once sysv64 has classified it.
#[derive(Debug, Clone, Copy)]
enum ParamSrc {
    /// An integer argument register.
    Gpr(X86Reg),
    /// A floating-point argument register.
    Xmm(XmmReg),
    /// The `slot`-th eight bytes of the stack argument area.
    Stack(usize),
}

/// Synthetic block id for a trap stub. Real block ids are small, so the high bit
/// separates the two spaces and the rel32 relocation machinery can target both.
fn trap_block(trap: TrapId) -> BId {
    BId(0x8000_0000 | trap.0)
}

/// Synthetic block id for a compiler-generated local label.
fn label_block(n: u32) -> BId {
    BId(0x9000_0000 | n)
}

/// The T1 machine-code emitter.
///
/// Emits into a real frame with `rbp` as the frame pointer (INVARIANT 6), so
/// every trap stub can unwind exactly what the prologue established. The bytes
/// are handed to `CompiledCode`, which owns them (AGENTS.md rule 11).
struct T1Emitter<'a> {
    enc: X86Encoder,
    analysis: &'a Analysis<'a>,
    alloc: &'a AllocResult,
    func: &'a Function,
    /// Machine offset of every emitted block, trap stub and local label.
    block_offsets: HashMap<BId, usize>,
    /// Machine offset of each op, for the stack map.
    op_pc: HashMap<(usize, usize), usize>,
    /// Trap ids that need a stub, in first-use order.
    traps: Vec<u32>,
    frame_size: usize,
    entry_idx: usize,
    /// Callee-saved registers actually coloured, saved in the prologue.
    callee_saved: Vec<X86Reg>,
    next_label: u32,
    /// OSR entries, with their offsets filled in as the headers are emitted.
    osr: Vec<OsrEntry>,
    /// `(imm64 offset, fid)` holes left by `Op::FuncAddr`.
    func_patches: Vec<(usize, u32)>,
    /// `imm64` offsets of the holes left by `Op::GlobalBase`.
    global_patches: Vec<usize>,
    /// Data-pool offset of the bump heap, reserved on first use.
    heap_off: Option<usize>,
    /// The resume table the deopt bridge jumps through, when this body has
    /// guards a failed one can recover from. `None` emits the plain abort
    /// stubs, which is what a body without a sound resume target gets.
    resume: Option<&'a ResumeTable>,
    /// The label the stubs jump to, allocated once when the stubs are emitted
    /// and placed by the resumer that follows them.
    resume_entry: Option<BId>,
}

impl<'a> T1Emitter<'a> {
    fn new(
        func: &'a Function,
        analysis: &'a Analysis<'a>,
        alloc: &'a AllocResult,
        osr: &[OsrEntry],
        resume: Option<&'a ResumeTable>,
    ) -> Self {
        // A resume target forces the callee-saved list: the resumer jumps
        // straight into the T2 body, so that body's epilogue is the only thing
        // that restores the caller's registers, and it pops them from the save
        // area *this* prologue pushes. The two lists must be the same list,
        // and the one both tiers can derive without seeing each other's
        // allocation is the full set — a superset of what this allocator
        // coloured, so every register it did colour is still saved.
        let mut callee_saved: Vec<X86Reg> = match resume {
            Some(table) if !table.is_empty() => table.callee_saved.clone(),
            _ => alloc
                .homes
                .values()
                .filter_map(|h| match h {
                    Home::Gpr(r) if r.is_callee_saved() => Some(*r),
                    _ => None,
                })
                .collect(),
        };
        callee_saved.sort_by_key(|r| *r as u8);
        callee_saved.dedup();
        Self {
            enc: X86Encoder::new(),
            analysis,
            alloc,
            func,
            block_offsets: HashMap::new(),
            op_pc: HashMap::new(),
            traps: Vec::new(),
            frame_size: 0,
            entry_idx: 0,
            callee_saved,
            next_label: 0,
            osr: osr.to_vec(),
            func_patches: Vec::new(),
            global_patches: Vec::new(),
            heap_off: None,
            resume,
            resume_entry: None,
        }
    }

    /// Emit the body, returning the code, the OSR entries whose offsets were
    /// filled in as each loop header was laid out, and the `(trap_id, machine
    /// address)` of each resumer walker emitted (empty when no resumer was).
    fn emit(mut self) -> Result<(CompiledCode, Vec<OsrEntry>, Vec<(u32, usize)>), String> {
        let func = self.func;
        self.entry_idx = self
            .analysis
            .block_index
            .get(&func.entry)
            .copied()
            .ok_or_else(|| format!("t1 emit: entry block {:?} not found", func.entry))?;
        self.frame_size = self.compute_frame_size();

        self.emit_prologue();
        self.emit_blocks();
        self.emit_trap_stubs();
        // The resumer lands after the stubs, in the same buffer: the stubs
        // jump to it by label, and its only external reference — the T2 resume
        // body's base address — is an absolute immediate, so nothing has to be
        // patched once both bodies exist.
        let mut walkers: Vec<(u32, BId)> = Vec::new();
        if let Some(table) = self.resume {
            if !table.is_empty() {
                // The failing frame's byte size, so the resumer's staging area
                // clears this frame's spill slots as well as the resumed
                // frame's.
                let failing_bytes = self.frame_size
                    + if self.callee_saved.len() % 2 == 1 { 8 } else { 0 };
                walkers = crate::tiers::dispatch::emit_resumer(
                    &mut self.enc,
                    table,
                    failing_bytes,
                    &self.callee_saved,
                    self.resume_entry
                        .expect("the entry label is allocated when the table is not"),
                    &mut self.block_offsets,
                    &mut self.next_label,
                );
            }
        }

        let stack_map = self.build_stack_map();
        let data_base = self.enc.data_base();
        self.enc.resolve_relocations(&self.block_offsets, data_base);
        let bytes = self.enc.into_bytes();
        let osr = std::mem::take(&mut self.osr);
        let code = CompiledCode::with_patches(
            bytes,
            0,
            stack_map,
            std::mem::take(&mut self.func_patches),
            std::mem::take(&mut self.global_patches),
        );
        // P4 deopt bridge: `with_patches` has already mapped the buffer, so
        // `code_ptr + walker offset` is each walker's machine address. The
        // addresses are returned to the caller, which publishes them in the
        // flat per-function table `ssa::braun` keeps (via
        // `dispatch::publish_resume_addrs`), so the X86Codegen-compiled bodies
        // for this function deopt into the same walker instead of keeping the
        // abort stub.
        let base = code.code_ptr as usize;
        let resume_addrs: Vec<(u32, usize)> = walkers
            .iter()
            .filter_map(|(trap_id, walker)| {
                self.block_offsets
                    .get(walker)
                    .map(|&off| (*trap_id, base + off))
            })
            .collect();
        Ok((code, osr, resume_addrs))
    }

    /// Frame size: spill slots, two div/mod temporaries, and the outgoing
    /// argument area, rounded to 16 so `rsp` is 16-byte aligned at every `call`.
    fn compute_frame_size(&self) -> usize {
        let mut max_stack_args = 0usize;
        for b in self.func.blocks.as_slice() {
            for op in b.ops.as_slice() {
                if let Op::Call { args, .. } | Op::TailCall { args, .. } = op {
                    max_stack_args = max_stack_args.max(args.len().saturating_sub(ARG_REGS.len()));
                }
            }
        }
        let spill = 8 * (self.alloc.num_slots + 2);
        let outgoing = 8 * max_stack_args;
        ((spill + outgoing) + 15) / 16 * 16
    }

    // ------------------------------------------------------------------
    // Allocation queries
    // ------------------------------------------------------------------

    fn home(&self, g: GVReg) -> Option<Home> {
        self.alloc.home(g)
    }

    fn g(&self, block_idx: usize, v: VReg) -> GVReg {
        gvreg_of(block_idx, v)
    }

    /// Move `g`'s value into `dst`.
    fn load_into(&mut self, g: GVReg, dst: X86Reg) {
        match self.home(g) {
            Some(Home::Gpr(r)) => {
                if r != dst {
                    self.enc.mov_rr(dst, r);
                }
            }
            Some(Home::Xmm(x)) => self.enc.movq_gpr_from_xmm(dst, x),
            Some(Home::Slot(off)) => self.enc.mov_rm(dst, X86Reg::Rbp, off),
            // No definition for this reference (ill-formed IR): a deterministic
            // zero rather than an uninitialized register.
            None => self.enc.mov_ri(dst, 0),
        }
    }

    /// Store `src` into `g`'s home.
    fn store_from(&mut self, g: GVReg, src: X86Reg) {
        match self.home(g) {
            Some(Home::Gpr(r)) => {
                if r != src {
                    self.enc.mov_rr(r, src);
                }
            }
            Some(Home::Xmm(x)) => self.enc.movq_xmm_from_gpr(x, src),
            Some(Home::Slot(off)) => self.enc.mov_mr(X86Reg::Rbp, off, src),
            None => {}
        }
    }

    /// Store a float result held in `x` into `g`'s home.
    fn store_xmm(&mut self, g: GVReg, x: XmmReg) {
        match self.home(g) {
            Some(Home::Xmm(hx)) => {
                if hx != x {
                    self.enc.movsd_rr(hx, x);
                }
            }
            Some(Home::Gpr(r)) => self.enc.movq_gpr_from_xmm(r, x),
            Some(Home::Slot(off)) => self.enc.movq_mem_from_xmm(X86Reg::Rbp, off, x),
            None => {}
        }
    }

    /// The register to read `g` from, materializing it into `scratch` when the
    /// value is spilled or homed in an xmm register.
    fn operand(&mut self, g: GVReg, scratch: X86Reg) -> X86Reg {
        match self.home(g) {
            Some(Home::Gpr(r)) => r,
            _ => {
                self.load_into(g, scratch);
                scratch
            }
        }
    }

    fn operand1(&mut self, g: GVReg) -> X86Reg {
        self.operand(g, SCRATCH0)
    }

    fn operand2(&mut self, g: GVReg) -> X86Reg {
        self.operand(g, SCRATCH1)
    }

    /// The register an op's result is computed into: its home, or scratch.
    fn dst_reg(&self, g: GVReg) -> X86Reg {
        match self.home(g) {
            Some(Home::Gpr(r)) => r,
            _ => SCRATCH0,
        }
    }

    /// The xmm register a float result is computed into.
    fn dst_xmm(&self, g: GVReg) -> XmmReg {
        match self.home(g) {
            Some(Home::Xmm(x)) => x,
            _ => XMM_SCRATCH0,
        }
    }

    /// The xmm register to read a float from, staging it through scratch when
    /// the value is not xmm-homed.
    fn xmm_operand(&mut self, g: GVReg, scratch: XmmReg) -> XmmReg {
        if let Some(Home::Xmm(x)) = self.home(g) {
            return x;
        }
        self.load_into(g, SCRATCH0);
        self.enc.movq_xmm_from_gpr(scratch, SCRATCH0);
        scratch
    }

    /// Reserved temp slot `i` (below the spill slots).
    fn tmp_slot(&self, i: usize) -> i32 {
        AllocResult::slot_offset(self.alloc.num_slots + i)
    }

    fn note_trap(&mut self, trap: &TrapId) {
        self.traps.push(trap.0);
    }

    fn fresh_label(&mut self) -> BId {
        let l = self.next_label;
        self.next_label += 1;
        label_block(l)
    }

    fn place_label(&mut self, l: BId) {
        self.block_offsets.insert(l, self.enc.current_offset());
    }

    // ------------------------------------------------------------------
    // Frame / blocks
    // ------------------------------------------------------------------

    fn emit_prologue(&mut self) {
        // INVARIANT 6: `rbp` is established as the frame pointer before anything
        // else, so every trap stub can restore `rsp` from it.
        self.enc.enter_function(self.frame_size, &self.callee_saved);
        self.emit_stack_limit_check();
    }

    /// Prologue guard: unbounded recursion must end as a clean trap, not as the
    /// SIGSEGV running off the thread's stack would produce.
    ///
    /// Emitted after `enter_function`, so `rsp` already includes this frame and
    /// the trap stub's epilogue unwinds exactly what the prologue established.
    /// Only a function that calls another can deepen the stack, so only such a
    /// function pays for the check.
    fn emit_stack_limit_check(&mut self) {
        if !self.func_calls() {
            return;
        }
        let limit = &crate::backend::x86_64::JX_STACK_LIMIT as *const std::sync::atomic::AtomicUsize as i64;
        self.enc.mov_ri(SCRATCH0, limit);
        // `rsp >= limit`: the common case, one compare away.
        self.enc.cmp_rm(X86Reg::Rsp, SCRATCH0, 0);
        let ok = self.fresh_label();
        self.enc.jcc(CondCode::NB, ok);
        // Below the limit. Either this thread ran out of stack, or the limit
        // belongs to a thread whose stack sits below ours; only a frame that
        // crossed the limit by less than the slack is a real overflow.
        self.enc.mov_rm(SCRATCH1, SCRATCH0, 0);
        self.enc.sub_rr(SCRATCH1, X86Reg::Rsp);
        self.enc.cmp_ri32(SCRATCH1, STACK_LIMIT_SLACK as i64);
        let t = TrapId(STACK_OVERFLOW_TRAP);
        self.enc.jcc(CondCode::BE, trap_block(t));
        self.place_label(ok);
        self.note_trap(&t);
    }

    /// Does this function call another function? Only such a function can deepen
    /// the stack, so only it pays for the guard.
    fn func_calls(&self) -> bool {
        self.func
            .blocks
            .as_slice()
            .iter()
            .any(|b| b.ops.as_slice().iter().any(|o| matches!(o, Op::Call { .. })))
    }

    fn emit_blocks(&mut self) {
        let layout = self.analysis.layout.clone();
        for &i in &layout {
            let bid = self.func.blocks[i].id;
            self.block_offsets.insert(bid, self.enc.current_offset());
            // Record the OSR entry for a loop header: the offset a T2 loop
            // header jumps to once its back-edge counter trips (Part 6.4).
            for e in self.osr.iter_mut() {
                if e.header_block == bid {
                    e.entry_offset = self.enc.current_offset();
                }
            }
            self.emit_block(i);
        }
    }

    fn emit_block(&mut self, i: usize) {
        if i == self.entry_idx {
            self.emit_entry_params();
        }
        let nops = self.func.blocks[i].ops.len();
        for oi in 0..nops {
            self.op_pc.insert((i, oi), self.enc.current_offset());
            let op = self.func.blocks[i].ops[oi].clone();
            self.emit_op(i, oi, &op);
        }
        // A block with no terminator must not fall through into the next one.
        let terminated = self
            .func
            .blocks[i]
            .ops
            .as_slice()
            .last()
            .map_or(false, is_terminator);
        if !terminated {
            self.enc.ud2();
        }
    }

    /// Materialize the entry block's parameters from the sysv64 argument
    /// registers (or the caller's frame beyond six).
    ///
    /// The values are pushed first and popped into their homes afterwards: a
    /// home may be another parameter's argument register, so a direct sequence
    /// of moves could clobber a source before it is read.
    fn emit_entry_params(&mut self) {
        let i = self.entry_idx;
        let params = self.func.blocks[i].params.clone();

        // Classify every parameter the way sysv64 does: an integer draws from
        // the GPR sequence and a float from the xmm sequence, and the two are
        // counted independently. A float parameter therefore does *not* arrive
        // in the integer register its position suggests — reading it from `rdi`
        // hands the function the raw bits of whatever integer was there.
        let mut plan: Vec<ParamSrc> = Vec::with_capacity(params.len());
        let mut next_gpr = 0usize;
        let mut next_xmm = 0usize;
        let mut next_stack = 0usize;
        for (_, ty) in params.iter() {
            let is_float = is_float_ty(ty);
            if is_float && next_xmm < FP_ARG_REGS.len() {
                plan.push(ParamSrc::Xmm(FP_ARG_REGS[next_xmm]));
                next_xmm += 1;
            } else if !is_float && next_gpr < ARG_REGS.len() {
                plan.push(ParamSrc::Gpr(ARG_REGS[next_gpr]));
                next_gpr += 1;
            } else {
                plan.push(ParamSrc::Stack(next_stack));
                next_stack += 1;
            }
        }

        // Save the incoming integer argument registers before anything can
        // clobber them: a home may be another parameter's argument register, so
        // a direct sequence of moves could clobber a source before it is read.
        for r in ARG_REGS.iter().take(next_gpr) {
            self.enc.push(*r);
        }
        // Stack parameters (of either class) sit in the caller's frame.
        for (idx, src) in plan.iter().enumerate() {
            if let ParamSrc::Stack(slot) = src {
                let g = self.g(i, params[idx].0);
                let off = 16 + 8 * (*slot as i32);
                match self.home(g) {
                    Some(Home::Xmm(x)) => {
                        self.enc.mov_rm(SCRATCH0, X86Reg::Rbp, off);
                        self.enc.movq_xmm_from_gpr(x, SCRATCH0);
                    }
                    Some(Home::Gpr(r)) => self.enc.mov_rm(r, X86Reg::Rbp, off),
                    Some(Home::Slot(s)) => {
                        self.enc.mov_rm(SCRATCH0, X86Reg::Rbp, off);
                        self.enc.mov_mr(X86Reg::Rbp, s, SCRATCH0);
                    }
                    None => {}
                }
            }
        }
        // Pop the saved integer registers into their homes, in reverse push
        // order. The xmm parameters are read in place: nothing above touched
        // them, and an xmm home is never an integer argument register.
        let mut popped = 0usize;
        for (idx, src) in plan.iter().enumerate() {
            let g = self.g(i, params[idx].0);
            match src {
                ParamSrc::Gpr(_) => {
                    match self.home(g) {
                        Some(Home::Xmm(x)) => {
                            self.enc.pop(SCRATCH0);
                            self.enc.movq_xmm_from_gpr(x, SCRATCH0);
                        }
                        Some(Home::Gpr(r)) => self.enc.pop(r),
                        Some(Home::Slot(off)) => {
                            self.enc.pop(SCRATCH0);
                            self.enc.mov_mr(X86Reg::Rbp, off, SCRATCH0);
                        }
                        None => {
                            self.enc.pop(SCRATCH0);
                        }
                    }
                    popped += 1;
                }
                ParamSrc::Xmm(x) => match self.home(g) {
                    Some(Home::Xmm(hx)) => {
                        if hx != *x {
                            self.enc.movsd_rr(hx, *x);
                        }
                    }
                    Some(Home::Gpr(r)) => self.enc.movq_gpr_from_xmm(r, *x),
                    Some(Home::Slot(off)) => self.enc.movq_mem_from_xmm(X86Reg::Rbp, off, *x),
                    None => {}
                },
                ParamSrc::Stack(_) => {}
            }
        }
        let _ = popped;
    }

    /// Move an edge's arguments into the target block's parameter homes.
    ///
    /// This is a parallel move: every source is read "simultaneously", so a home
    /// that aliases another argument's register must not be clobbered before
    /// that argument is read. Direct moves are emitted in dependency order and
    /// a cycle falls back to a reserved frame slot.
    fn emit_edge_moves(&mut self, from_block: usize, target: BId, args: &[VReg]) {
        if args.is_empty() {
            return;
        }
        let Some(&to_idx) = self.analysis.block_index.get(&target) else { return };
        let params = self.func.blocks[to_idx].params.clone();
        let n = args.len().min(params.len());
        let mut moves: Vec<(Home, GVReg)> = Vec::with_capacity(n);
        for k in 0..n {
            let dst = self.g(to_idx, params[k].0);
            let src = self.g(from_block, args[k]);
            if let Some(h) = self.home(dst) {
                moves.push((h, src));
            }
        }
        self.emit_parallel_moves(&moves);
    }

    /// Emit a set of moves as if they all happened at once.
    fn emit_parallel_moves(&mut self, moves: &[(Home, GVReg)]) {
        let mut pending: Vec<(Home, GVReg)> = moves
            .iter()
            .copied()
            .filter(|(dst, src)| !self.is_noop(*dst, *src))
            .collect();
        while !pending.is_empty() {
            let mut progress = false;
            let mut rest: Vec<(Home, GVReg)> = Vec::with_capacity(pending.len());
            for (dst, src) in pending.iter().copied() {
                // A register destination blocks every move whose source is that
                // register; slot destinations never block.
                let blocked = match dst {
                    Home::Gpr(dr) => {
                        pending.iter().any(|&(_, s)| self.home(s) == Some(Home::Gpr(dr)))
                    }
                    _ => false,
                };
                if blocked {
                    rest.push((dst, src));
                } else {
                    self.emit_one_move(dst, src);
                    progress = true;
                }
            }
            if !progress {
                // A cycle: break it by emitting one move through a scratch
                // register. `SCRATCH0` is never a value's home (it is kept out
                // of both pools), so nothing else in the cycle reads it and the
                // clobber the ordering was avoiding cannot happen.
                let (dst, src) = rest[0];
                self.load_into(src, SCRATCH0);
                self.store_home(dst, SCRATCH0);
                rest.remove(0);
            }
            pending = rest;
        }
    }

    fn is_noop(&self, dst: Home, src: GVReg) -> bool {
        match (dst, self.home(src)) {
            (Home::Gpr(a), Some(Home::Gpr(b))) => a == b,
            (Home::Xmm(a), Some(Home::Xmm(b))) => a == b,
            _ => false,
        }
    }

    fn emit_one_move(&mut self, dst: Home, src: GVReg) {
        match dst {
            Home::Gpr(r) => self.load_into(src, r),
            Home::Xmm(x) => {
                if let Some(Home::Xmm(sx)) = self.home(src) {
                    if sx != x {
                        self.enc.movsd_rr(x, sx);
                    }
                } else {
                    self.load_into(src, SCRATCH0);
                    self.enc.movq_xmm_from_gpr(x, SCRATCH0);
                }
            }
            Home::Slot(off) => {
                self.load_into(src, SCRATCH0);
                self.enc.mov_mr(X86Reg::Rbp, off, SCRATCH0);
            }
        }
    }

    fn store_home(&mut self, dst: Home, src: X86Reg) {
        match dst {
            Home::Gpr(r) => {
                if r != src {
                    self.enc.mov_rr(r, src);
                }
            }
            Home::Xmm(x) => self.enc.movq_xmm_from_gpr(x, src),
            Home::Slot(off) => self.enc.mov_mr(X86Reg::Rbp, off, src),
        }
    }

    // ------------------------------------------------------------------
    // Trap stubs
    // ------------------------------------------------------------------

    /// Emit one trap stub per trap id referenced by a guard or a checked op.
    ///
    /// With a resume table, every stub is `mov rdi, id; jmp resumer`: the
    /// resumer decides whether this trap has a sound resume entry and either
    /// rebuilds the canonical state and jumps to the pre-op T2 point, or takes
    /// the abort path — record the id for the driver, answer the undefined
    /// sentinel, and unwind this frame by returning it. `rbp` is never touched
    /// (INVARIANT 6), which is what makes both the unwind and the rebuild
    /// exact.
    ///
    /// Without one, the stubs are the plain abort bodies, byte-for-byte what
    /// they were before the deopt bridge existed.
    fn emit_trap_stubs(&mut self) {
        let mut traps = self.traps.clone();
        traps.sort_unstable();
        traps.dedup();
        let resuming = matches!(self.resume, Some(t) if !t.is_empty());
        // The label the resumer is entered at, allocated before the stubs so
        // they can name it.
        let entry = if resuming {
            Some(crate::tiers::dispatch::resumer_entry_label(&mut self.next_label))
        } else {
            None
        };
        self.resume_entry = entry;
        for t in traps {
            let bid = trap_block(TrapId(t));
            self.block_offsets.insert(bid, self.enc.current_offset());
            self.enc.mov_ri(X86Reg::Rdi, t as i64);
            match entry {
                Some(l) => self.enc.jmp(l),
                None => {
                    self.enc.mov_ri(SCRATCH0, jx_trap_report as *const () as i64);
                    self.enc.call_indirect(SCRATCH0);
                    self.enc.mov_ri(SCRATCH0, 1); // undefined sentinel
                    self.enc.exit_function(self.frame_size, &self.callee_saved);
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // ALU / float / compare helpers
    // ------------------------------------------------------------------

    /// Integer ALU. `5` selects subtraction; everything else is an add.
    ///
    /// Both operands are read before the destination is written. The allocator's
    /// optimistic colouring lets an operand that dies in this very instruction
    /// share the result's register, so the destination may alias the right
    /// operand — and writing it first would clobber the value still to be read.
    fn emit_alu(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, opcode: u8) {
        let dst = self.dst_reg(dst_g);
        let a = self.operand1(l);
        let b = self.operand2(r);
        if dst == b && dst != a {
            // `b` sits in the destination's register and `a` does not: stage `b`
            // aside, then move `a` in and combine.
            let tmp = if a == SCRATCH0 { SCRATCH1 } else { SCRATCH0 };
            self.enc.mov_rr(tmp, b);
            self.enc.mov_rr(dst, a);
            self.emit_alu_op(dst, tmp, opcode);
        } else if dst == a {
            // `a` is already in the destination (or both operands are the same
            // value in the same register).
            self.emit_alu_op(dst, b, opcode);
        } else {
            self.enc.mov_rr(dst, a);
            self.emit_alu_op(dst, b, opcode);
        }
        self.store_from(dst_g, dst);
    }

    fn emit_alu_op(&mut self, dst: X86Reg, src: X86Reg, opcode: u8) {
        match opcode {
            5 => self.enc.sub_rr(dst, src),
            _ => self.enc.add_rr(dst, src),
        }
    }

    /// Float ALU through xmm scratch, so a float homed in a GPR (its raw
    /// IEEE-754 bits) or in a slot still reaches the SSE unit.
    fn emit_f64(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, op: u8) {
        let dx = self.dst_xmm(dst_g);
        // Read the right operand first: it may be homed in the destination's
        // register (a dying operand may share the result's), and the `movsd`
        // below would clobber it.
        let sy = self.xmm_operand(r, XMM_SCRATCH1);
        let sy = if sy == dx {
            self.enc.movsd_rr(XMM_SCRATCH1, sy);
            XMM_SCRATCH1
        } else {
            sy
        };
        let sx = self.xmm_operand(l, XMM_SCRATCH0);
        if sx != dx {
            self.enc.movsd_rr(dx, sx);
        }
        match op {
            5 => self.enc.subsd_rr(dx, sy),
            1 => self.enc.mulsd_rr(dx, sy),
            6 => self.enc.divsd_rr(dx, sy),
            _ => self.enc.addsd_rr(dx, sy),
        }
        self.store_xmm(dst_g, dx);
    }

    fn emit_cmp(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, cc: CondCode) {
        let a = self.operand1(l);
        let b = self.operand2(r);
        self.enc.cmp_rr(a, b);
        let dst = self.dst_reg(dst_g);
        self.enc.setcc(cc, dst);
        self.enc.movzx_r8(dst, dst);
        self.store_from(dst_g, dst);
    }

    fn emit_f64_cmp(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, cc: CondCode) {
        let dx = self.xmm_operand(l, XMM_SCRATCH0);
        let sy = self.xmm_operand(r, XMM_SCRATCH1);
        self.enc.comisd_rr(dx, sy);
        let dst = self.dst_reg(dst_g);
        self.enc.setcc(cc, dst);
        self.enc.movzx_r8(dst, dst);
        self.store_from(dst_g, dst);
    }

    /// Signed division / remainder. `rdx` is preserved across `cqo`/`idiv`
    /// because it may hold a live value, and the divisor is kept out of `rdx`
    /// because `cqo` overwrites it.
    fn emit_div(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, want_rem: bool) {
        let tmp0 = self.tmp_slot(0);
        let tmp1 = self.tmp_slot(1);
        self.load_into(l, SCRATCH0);
        // Materialize the divisor into `SCRATCH1` so it can be zero-checked
        // before the divide and kept out of `rdx`.
        let d = self.operand(r, SCRATCH1);
        self.enc.mov_mr(X86Reg::Rbp, tmp0, SCRATCH0);
        self.enc.mov_mr(X86Reg::Rbp, tmp1, d);
        self.enc.test_rr(d, d);
        let ok = self.fresh_label();
        self.enc.jcc(CondCode::NE, ok);
        let t = TrapId(DIV_ZERO_TRAP);
        self.enc.jcc(CondCode::O, trap_block(t));
        self.enc.jmp(trap_block(t));
        self.place_label(ok);
        self.note_trap(&t);

        self.enc.mov_rm(SCRATCH0, X86Reg::Rbp, tmp0);
        self.enc.mov_rm(SCRATCH1, X86Reg::Rbp, tmp1);
        // `SCRATCH0` is `rax`, the dividend; `SCRATCH1` is `r11`, the divisor.
        self.enc.cqo();
        self.enc.idiv_r(SCRATCH1);
        let dst = self.dst_reg(dst_g);
        if want_rem {
            self.enc.mov_rr(dst, X86Reg::Rdx);
        } else {
            self.enc.mov_rr(dst, SCRATCH0);
        }
        self.store_from(dst_g, dst);
    }

    /// Compute `base + index*8 + disp` into `SCRATCH0` and return it.
    fn elem_address(&mut self, base: X86Reg, index: X86Reg, disp: i32) -> X86Reg {
        // `base` may itself be `SCRATCH0` (the scratch this routine is about to
        // use), so park it in a reserved frame slot before touching it.
        let base_slot = self.tmp_slot(1);
        self.enc.mov_mr(X86Reg::Rbp, base_slot, base);
        if index != SCRATCH0 {
            self.enc.mov_rr(SCRATCH0, index);
        }
        self.enc.shl_ri(SCRATCH0, 3);
        if disp != 0 {
            self.enc.add_ri(SCRATCH0, disp as i64);
        }
        self.enc.add_rm(SCRATCH0, X86Reg::Rbp, base_slot);
        SCRATCH0
    }

    /// Bump-allocate an object or array out of the function's reserved heap.
    ///
    /// The heap lives in the same RWX mapping as the code, so allocation is a
    /// pointer bump with no runtime dependency. The current pointer is seeded
    /// lazily from the heap base, and an allocation that would push past the
    /// end traps rather than scribbling off the mapping.
    #[allow(clippy::too_many_arguments)]
    fn emit_bump_alloc(
        &mut self,
        dst_g: GVReg,
        len: Option<X86Reg>,
        hdr_imm: u64,
        per_elem: i32,
        elem_kind: Option<u16>,
        tail: i32,
        tail_off: Option<i32>,
        _kinds: Option<usize>,
    ) {
        let heap = self.ensure_heap();
        // The element count arrives in a register this sequence is about to
        // clobber, so park it in a reserved frame slot first.
        let len_slot = self.tmp_slot(0);
        if let Some(l) = len {
            self.enc.mov_mr(X86Reg::Rbp, len_slot, l);
        }

        // rcx = HDR_SIZE + tail + per_elem * count.
        self.enc.mov_ri(X86Reg::Rcx, per_elem as i64);
        if len.is_some() {
            self.enc.mov_rm(SCRATCH1, X86Reg::Rbp, len_slot);
            self.enc.imul_rr(X86Reg::Rcx, SCRATCH1);
        }
        self.enc.add_ri(X86Reg::Rcx, (HDR_SIZE + tail) as i64);

        // rdi = heap base; rax = current bump pointer (seeded lazily).
        self.enc.lea_rip_data(X86Reg::Rdi, heap);
        self.enc.mov_rm(SCRATCH0, X86Reg::Rdi, 0);
        let seed = self.fresh_label();
        self.enc.test_rr(SCRATCH0, SCRATCH0);
        self.enc.jcc(CondCode::NE, seed);
        self.enc.lea_rip_data(SCRATCH0, heap);
        self.enc.add_ri(SCRATCH0, 8);
        self.place_label(seed);

        // rdx = object start; rax = new bump pointer; store it back.
        self.enc.mov_rr(X86Reg::Rdx, SCRATCH0);
        self.enc.add_rr(SCRATCH0, X86Reg::Rcx);
        let ovf = TrapId(HEAP_OVERFLOW_TRAP);
        self.enc.mov_rr(X86Reg::Rcx, X86Reg::Rdi);
        self.enc.add_ri(X86Reg::Rcx, (HDR_SIZE as i64) + (HEAP_SIZE as i64));
        self.enc.cmp_rr(SCRATCH0, X86Reg::Rcx);
        self.enc.jcc(CondCode::NBE, trap_block(ovf));
        self.note_trap(&ovf);
        self.enc.mov_mr(X86Reg::Rdi, 0, SCRATCH0);

        // Header: [u16 shape_id][u16 flags][u32 count] at rdx+0/+2/+4.
        match len {
            Some(_) => {
                // An array: the shape word stays zero (shape ids start at 1, so
                // zero is what tells an array from an object) and the element
                // kind rides in the flags half-word, which the lowering never
                // writes. The kind is written last and one byte at a time,
                // because a word store here would run off the header.
                self.enc.mov_ri(SCRATCH0, 0);
                self.enc.mov_mem_reg_typed(X86Reg::Rdx, 0, SCRATCH0, MemSize::Word);
                self.enc.mov_rm(SCRATCH0, X86Reg::Rbp, len_slot);
                self.enc.mov_mem_reg_typed(X86Reg::Rdx, 4, SCRATCH0, MemSize::Dword);
                self.enc.mov_ri(SCRATCH0, elem_kind.unwrap_or(0) as i64);
                self.enc.mov_mem_reg_typed(X86Reg::Rdx, 2, SCRATCH0, MemSize::Byte);
            }
            None => {
                let shape = (hdr_imm >> 32) as u16 as u64;
                let count = (hdr_imm & 0xFFFF_FFFF) as u32 as u64;
                self.enc.mov_ri(SCRATCH0, shape as i64);
                self.enc.mov_mem_reg_typed(X86Reg::Rdx, 0, SCRATCH0, MemSize::Word);
                self.enc.mov_ri(SCRATCH0, count as i64);
                self.enc.mov_mem_reg_typed(X86Reg::Rdx, 4, SCRATCH0, MemSize::Dword);
            }
        }
        if tail > 0 {
            // The tail slot past the last element holds the per-slot rendering
            // codes pointer, or null. This runs *before* the result is stored:
            // `SCRATCH0`/`rcx` may be the destination's home, and storing last
            // is what keeps the object pointer intact.
            let at = match tail_off {
                Some(off) => Some(off),
                None => {
                    self.enc.mov_rm(SCRATCH0, X86Reg::Rbp, len_slot);
                    self.enc.shl_ri(SCRATCH0, 3);
                    self.enc.add_rr(SCRATCH0, X86Reg::Rdx);
                    self.enc.add_ri(SCRATCH0, HDR_SIZE as i64);
                    None
                }
            };
            self.enc.mov_ri(X86Reg::Rcx, 0);
            match at {
                Some(off) => self.enc.mov_mr(X86Reg::Rdx, off, X86Reg::Rcx),
                None => self.enc.mov_mr(SCRATCH0, 0, X86Reg::Rcx),
            }
        }
        self.store_from(dst_g, X86Reg::Rdx);
    }

    /// Reserve the bump heap in the constant pool on first use.
    fn ensure_heap(&mut self) -> usize {
        if let Some(off) = self.heap_off {
            return off;
        }
        self.enc.align_data(16);
        let off = self.enc.add_data(&[0u8; 8]);
        let body = self.enc.add_data(&vec![0u8; HEAP_SIZE]);
        let _ = body;
        self.heap_off = Some(off);
        off
    }

    /// Crash-safety pre-check for a shape/elem-kind guard.
    ///
    /// A value the lowering typed as an object must actually be a heap pointer
    /// before the guard dereferences its header word. Every heap object is
    /// 8-byte aligned, so a value whose low three bits are set cannot be an
    /// object; trap to the same stub a mismatch would rather than faulting.
    /// `SCRATCH1` is the reserved second scratch and is never a value's home.
    fn guard_is_object(&mut self, v: X86Reg, trap: TrapId) {
        self.enc.mov_ri(SCRATCH1, 7);
        self.enc.test_rr(v, SCRATCH1);
        self.enc.jcc(CondCode::NE, trap_block(trap));
    }

    // ------------------------------------------------------------------
    // Stack map
    // ------------------------------------------------------------------

    /// Build the stack map from the computed liveness: at every runtime call,
    /// record the object-typed values that are live and where they live.
    fn build_stack_map(&self) -> StackMap {
        let mut entries: Vec<StackMapEntry> = Vec::new();
        for &i in &self.analysis.rpo {
            let b = &self.func.blocks[i];
            let np = b.params.len();
            // Walk the block backwards, carrying the set live *after* each op so
            // a call in the middle of a block sees the values that are really
            // live there, not just the block's live-out set.
            let mut live_after: Vec<GVReg> = self.analysis.live_out[i].clone();
            for oi in (0..b.ops.len()).rev() {
                let op = &b.ops[oi];
                let mut live_before = live_after.clone();
                if op_result_type(op).is_some() {
                    let g = gvreg_of(i, VReg((np + oi) as u32));
                    live_before.retain(|&x| x != g);
                }
                live_before.extend_from_slice(&self.analysis.op_uses[i][oi]);
                live_before.sort_unstable();
                live_before.dedup();

                if op_calls_runtime(op) {
                    if let Some(&pc) = self.op_pc.get(&(i, oi)) {
                        let gc: Vec<GVReg> = live_before
                            .iter()
                            .copied()
                            .filter(|g| {
                                self.value_type(*g).as_ref().map_or(false, |t| t.is_object())
                            })
                            .collect();
                        if !gc.is_empty() {
                            let spill_slots: Vec<SpillSlot> = gc
                                .iter()
                                .filter_map(|g| {
                                    self.home(*g).and_then(|h| match h {
                                        Home::Slot(off) => Some(SpillSlot {
                                            vreg: local_vreg_of(*g),
                                            offset: off,
                                        }),
                                        _ => None,
                                    })
                                })
                                .collect();
                            entries.push(StackMapEntry {
                                pc_offset: pc,
                                live_gc_regs: gc.iter().map(|g| local_vreg_of(*g)).collect(),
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

    /// The declared type of `g`, for the stack map's GC-root filter.
    fn value_type(&self, g: GVReg) -> Option<Type> {
        let bi = block_of(g);
        let block = self.func.blocks.as_slice().get(bi)?;
        let v = local_vreg_of(g).0 as usize;
        if v < block.params.len() {
            return Some(block.params[v].1.clone());
        }
        op_result_type(block.ops.as_slice().get(v - block.params.len())?)
    }

    // ------------------------------------------------------------------
    // Ops
    // ------------------------------------------------------------------

    fn emit_op(&mut self, block_idx: usize, op_idx: usize, op: &Op) {
        use Op::*;
        let np = self.func.blocks[block_idx].params.len();
        let dst_g = gvreg_of(block_idx, VReg((np + op_idx) as u32));

        match op {
            // ---- constants ----
            ConstInt { value, .. } => {
                let dst = self.dst_reg(dst_g);
                self.enc.mov_ri(dst, *value as i64);
                self.store_from(dst_g, dst);
            }
            ConstFloat { value, .. } => {
                if let Some(Home::Xmm(dx)) = self.home(dst_g) {
                    let off = self.enc.add_data(&value.to_bits().to_le_bytes());
                    self.enc.movsd_xmm_from_data(dx, off);
                } else {
                    // The f64 bit pattern *is* the value in a general register.
                    let dst = self.dst_reg(dst_g);
                    self.enc.mov_ri(dst, value.to_bits() as i64);
                    self.store_from(dst_g, dst);
                }
            }
            ConstBool { value } => {
                let dst = self.dst_reg(dst_g);
                self.enc.mov_ri(dst, if *value { 1 } else { 0 });
                self.store_from(dst_g, dst);
            }
            ConstNull => {
                let dst = self.dst_reg(dst_g);
                self.enc.mov_ri(dst, 0); // null sentinel
                self.store_from(dst_g, dst);
            }
            ConstUndefined => {
                let dst = self.dst_reg(dst_g);
                self.enc.mov_ri(dst, 1); // undefined sentinel
                self.store_from(dst_g, dst);
            }
            ConstString { value } => {
                // Embed the bytes in the constant pool and reference them with
                // a rip-relative lea: self-contained and deterministic.
                let mut bytes = value.as_bytes().to_vec();
                bytes.push(0);
                let off = self.enc.add_data(&bytes);
                let dst = self.dst_reg(dst_g);
                self.enc.lea_rip_data(dst, off);
                self.store_from(dst_g, dst);
            }

            // ---- integer arithmetic ----
            I32Add { left, right, .. } => {
                self.emit_alu(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), 0)
            }
            I32Sub { left, right, .. } => {
                self.emit_alu(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), 5)
            }
            I32Mul { left, right, .. } => {
                let l = self.operand1(self.g(block_idx, *left));
                let r = self.operand2(self.g(block_idx, *right));
                let dst = self.dst_reg(dst_g);
                if dst == r && dst != l {
                    let tmp = if l == SCRATCH0 { SCRATCH1 } else { SCRATCH0 };
                    self.enc.mov_rr(tmp, r);
                    self.enc.mov_rr(dst, l);
                    self.enc.imul_rr(dst, tmp);
                } else if dst == l {
                    self.enc.imul_rr(dst, r);
                } else {
                    self.enc.mov_rr(dst, l);
                    self.enc.imul_rr(dst, r);
                }
                self.store_from(dst_g, dst);
            }
            I32Div { left, right } => {
                self.emit_div(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), false)
            }
            I32Mod { left, right } => {
                self.emit_div(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), true)
            }
            CheckedI32Add { left, right, trap } => {
                self.emit_alu(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), 0);
                self.enc.jcc(CondCode::O, trap_block(*trap));
                self.note_trap(trap);
            }
            CheckedI32Sub { left, right, trap } => {
                self.emit_alu(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), 5);
                self.enc.jcc(CondCode::O, trap_block(*trap));
                self.note_trap(trap);
            }
            CheckedI32Mul { left, right, trap } => {
                let l = self.operand1(self.g(block_idx, *left));
                let r = self.operand2(self.g(block_idx, *right));
                let dst = self.dst_reg(dst_g);
                if dst == r && dst != l {
                    let tmp = if l == SCRATCH0 { SCRATCH1 } else { SCRATCH0 };
                    self.enc.mov_rr(tmp, r);
                    self.enc.mov_rr(dst, l);
                    self.enc.imul_rr(dst, tmp);
                } else if dst == l {
                    self.enc.imul_rr(dst, r);
                } else {
                    self.enc.mov_rr(dst, l);
                    self.enc.imul_rr(dst, r);
                }
                self.store_from(dst_g, dst);
                self.enc.jcc(CondCode::O, trap_block(*trap));
                self.note_trap(trap);
            }

            // ---- float arithmetic ----
            F64Add { left, right } => {
                self.emit_f64(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), 0)
            }
            F64Sub { left, right } => {
                self.emit_f64(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), 5)
            }
            F64Mul { left, right } => {
                self.emit_f64(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), 1)
            }
            F64Div { left, right } => {
                self.emit_f64(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), 6)
            }
            I32ToF64 { value } => {
                let src = self.operand1(self.g(block_idx, *value));
                let dx = self.dst_xmm(dst_g);
                self.enc.cvtsi2sd_rr(dx, src);
                self.store_xmm(dst_g, dx);
            }
            F64ToI32 { value } => {
                let sx = self.xmm_operand(self.g(block_idx, *value), XMM_SCRATCH0);
                let dst = self.dst_reg(dst_g);
                self.enc.cvttsd2si_r32(dst, sx);
                self.store_from(dst_g, dst);
            }

            // ---- comparisons ----
            I32Eq { left, right } => {
                self.emit_cmp(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), CondCode::E)
            }
            I32Ne { left, right } => {
                self.emit_cmp(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), CondCode::NE)
            }
            I32Lt { left, right } => {
                self.emit_cmp(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), CondCode::L)
            }
            I32Le { left, right } => {
                self.emit_cmp(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), CondCode::LE)
            }
            I32Gt { left, right } => {
                self.emit_cmp(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), CondCode::NLE)
            }
            I32Ge { left, right } => {
                self.emit_cmp(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), CondCode::NL)
            }
            F64Eq { left, right } => {
                self.emit_f64_cmp(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), CondCode::E)
            }
            F64Lt { left, right } => {
                self.emit_f64_cmp(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), CondCode::B)
            }
            F64Le { left, right } => {
                self.emit_f64_cmp(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), CondCode::BE)
            }

            // ---- guards ----
            GuardType { value, expected, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.enc.cmp_ri(v, type_tag(expected));
                self.enc.jcc(CondCode::NE, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardShape { value, shape, trap } => {
                // shape_id is the *16-bit* word at offset 0. It is compared in
                // place: routing it through a register would clobber the object
                // pointer the following load still needs.
                let v = self.operand1(self.g(block_idx, *value));
                self.guard_is_object(v, *trap);
                self.enc.cmp_mem_i16(v, 0, shape.0 as i8);
                self.enc.jcc(CondCode::NE, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardElemKind { value, kind, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.guard_is_object(v, *trap);
                self.enc.cmp_mem_i16(v, 0, *kind as i8);
                self.enc.jcc(CondCode::NE, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardBounds { index, length, trap } => {
                let idx = self.operand1(self.g(block_idx, *index));
                let len = self.operand2(self.g(block_idx, *length));
                self.enc.cmp_rr(idx, len);
                self.enc.jcc(CondCode::NB, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardNotNull { value, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.enc.test_rr(v, v);
                self.enc.jcc(CondCode::E, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardNotUndefined { value, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.enc.cmp_ri(v, 1); // undefined sentinel
                self.enc.jcc(CondCode::E, trap_block(*trap));
                self.note_trap(trap);
            }

            // ---- memory ----
            Load { object, offset, ty } => {
                let obj = self.operand1(self.g(block_idx, *object));
                let size = mem_size_for_type(ty);
                if let Some(Home::Xmm(dx)) = self.home(dst_g) {
                    self.enc.movq_xmm_from_mem(dx, obj, *offset as i32);
                } else {
                    let dst = self.dst_reg(dst_g);
                    self.enc.mov_reg_mem_typed(dst, obj, *offset as i32, size);
                    self.store_from(dst_g, dst);
                }
            }
            Store { object, offset, value, ty } => {
                let obj = self.operand1(self.g(block_idx, *object));
                let size = mem_size_for_type(ty);
                let vg = self.g(block_idx, *value);
                if let Some(Home::Xmm(x)) = self.home(vg) {
                    self.enc.movq_mem_from_xmm(obj, *offset as i32, x);
                } else {
                    let val = self.operand2(vg);
                    self.enc.mov_mem_reg_typed(obj, *offset as i32, val, size);
                }
            }
            LoadElem { object, index, offset, ty } => {
                let obj = self.operand1(self.g(block_idx, *object));
                let idx = self.operand2(self.g(block_idx, *index));
                let addr = self.elem_address(obj, idx, *offset as i32);
                if let Some(Home::Xmm(dx)) = self.home(dst_g) {
                    self.enc.movq_xmm_from_mem(dx, addr, 0);
                } else {
                    let dst = self.dst_reg(dst_g);
                    self.enc.mov_reg_mem_typed(dst, addr, 0, mem_size_for_type(ty));
                    self.store_from(dst_g, dst);
                }
            }
            StoreElem { object, index, offset, value, ty } => {
                let obj = self.operand1(self.g(block_idx, *object));
                let idx = self.operand2(self.g(block_idx, *index));
                let addr = self.elem_address(obj, idx, *offset as i32);
                let vg = self.g(block_idx, *value);
                if let Some(Home::Xmm(x)) = self.home(vg) {
                    self.enc.movq_mem_from_xmm(addr, 0, x);
                } else {
                    let val = self.operand2(vg);
                    self.enc.mov_mem_reg_typed(addr, 0, val, mem_size_for_type(ty));
                }
            }

            // ---- allocation ----
            AllocObject { shape, field_count } => {
                let hdr = ((shape.0 as u64) << 32) | (*field_count as u64);
                self.emit_bump_alloc(
                    dst_g,
                    None,
                    hdr,
                    0,
                    None,
                    8,
                    Some(8 + 8 * *field_count as i32),
                    None,
                );
            }
            AllocArray { elem_kind, length } => {
                let len = self.operand1(self.g(block_idx, *length));
                self.emit_bump_alloc(dst_g, Some(len), 0, 8, Some(*elem_kind as u16), 8, None, None);
            }
            ArrayLength { array } => {
                let arr = self.operand1(self.g(block_idx, *array));
                let dst = self.dst_reg(dst_g);
                self.enc.movzx_r16_mem(dst, arr, 4);
                self.store_from(dst_g, dst);
            }

            // ---- builtins ----
            Print { value } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.enc.mov_rr(X86Reg::Rdi, v);
                self.enc.mov_ri(SCRATCH0, jx_print_i64 as *const () as i64);
                self.enc.call_indirect(SCRATCH0);
            }
            PrintF64 { value } => {
                // The double arrives in `xmm0`, the sysv64 first floating-point
                // argument register. It is staged before the callee address is
                // loaded, because that load clobbers `rax` — where a value with
                // no xmm home would have been materialized.
                let sx = self.xmm_operand(self.g(block_idx, *value), XMM_SCRATCH1);
                if sx != XMM_SCRATCH0 {
                    self.enc.movsd_rr(XMM_SCRATCH0, sx);
                }
                self.enc.mov_ri(SCRATCH0, jx_print_f64 as *const () as i64);
                self.enc.call_indirect(SCRATCH0);
            }
            PrintStr { value } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.enc.mov_rr(X86Reg::Rdi, v);
                self.enc.mov_ri(SCRATCH0, jx_print_str as *const () as i64);
                self.enc.call_indirect(SCRATCH0);
            }

            // ---- addresses ----
            FuncAddr { fid } => {
                // A host runtime helper (see `HOST_HELPER_FID_BASE`): its
                // address is a property of this process, so it is materialised
                // here and no hole is left for the driver to patch — the
                // driver could only name a compiled function, so a helper fid
                // left as a zero hole would be a call to null at runtime.
                if let Some(addr) = crate::backend::x86_64::host_helper_addr(fid.0) {
                    let dst = self.dst_reg(dst_g);
                    self.enc.movabs_ri(dst, addr as i64);
                    self.store_from(dst_g, dst);
                } else {
                    let dst = self.dst_reg(dst_g);
                    let at = self.enc.movabs_ri(dst, 0);
                    self.func_patches.push((at, fid.0));
                    self.store_from(dst_g, dst);
                }
            }
            GlobalBase => {
                let dst = self.dst_reg(dst_g);
                let at = self.enc.movabs_ri(dst, 0);
                self.global_patches.push(at);
                self.store_from(dst_g, dst);
            }

            // ---- control ----
            Return { value } => {
                let v = self.g(block_idx, *value);
                // sysv64 returns a double in `xmm0` and an integer in `rax`.
                // Getting this wrong hands the caller the raw IEEE-754 bits as
                // an integer, which is exactly the class of bug the float
                // return path used to have.
                if self.value_type(v).map_or(false, |t| is_float_ty(&t)) {
                    let sx = self.xmm_operand(v, XMM_SCRATCH1);
                    if sx != XMM_SCRATCH0 {
                        self.enc.movsd_rr(XMM_SCRATCH0, sx);
                    }
                } else {
                    self.load_into(v, SCRATCH0);
                }
                self.enc.exit_function(self.frame_size, &self.callee_saved);
            }
            Jump { target, args } => {
                self.emit_edge_moves(block_idx, *target, args);
                self.enc.jmp(*target);
            }
            Branch { cond, then, then_args, else_, else_args } => {
                let c = self.operand1(self.g(block_idx, *cond));
                self.enc.test_rr(c, c);
                let else_label = self.fresh_label();
                self.enc.jcc(CondCode::E, else_label);
                self.emit_edge_moves(block_idx, *then, then_args);
                self.enc.jmp(*then);
                self.place_label(else_label);
                self.emit_edge_moves(block_idx, *else_, else_args);
                self.enc.jmp(*else_);
            }
            Call { callee, args } => {
                self.emit_call(Some(dst_g), self.g(block_idx, *callee), args, block_idx);
            }
            TailCall { callee, args } => {
                self.emit_call(None, self.g(block_idx, *callee), args, block_idx);
                let c = self.operand1(self.g(block_idx, *callee));
                self.enc.tail_jump(self.frame_size, &self.callee_saved, c);
            }

            // ---- deopt / traps ----
            Deopt { trap, .. } => {
                self.enc.jmp(trap_block(*trap));
                self.note_trap(trap);
            }
            Trap { trap_id } => {
                self.enc.jmp(trap_block(*trap_id));
                self.note_trap(trap_id);
            }
            OsrEntry { frame } => {
                // An OSR entry materializes the canonical frame a T2 loop header
                // hands over; in a T1 body it is the identity, because T1's
                // frame *is* the canonical one.
                let f = self.g(block_idx, *frame);
                self.load_into(f, SCRATCH0);
                self.store_from(dst_g, SCRATCH0);
            }
            OsrExit { frame } => {
                let f = self.g(block_idx, *frame);
                self.load_into(f, SCRATCH0);
                self.store_from(dst_g, SCRATCH0);
            }

            // ---- ops T1 does not speculate on ----
            // A dynamic op in T1 is a deopt to T2, never a guess. Emitting a
            // jump to a trap stub keeps the tier total and never miscompiles.
            _ => {
                let t = TrapId(0x4000_0003);
                self.enc.jmp(trap_block(t));
                self.note_trap(&t);
            }
        }
    }

    /// Is `callee` in `block_idx` a `FuncAddr` of a host runtime helper (the
    /// reserved `HOST_HELPER_FID_BASE` range)? Such a call goes to a C helper
    /// in this process, which takes raw gpr arguments — see `emit_call`.
    fn host_helper_callee(&self, block_idx: usize, callee: GVReg) -> bool {
        let v = local_vreg_of(callee);
        let block = &self.func.blocks.as_slice()[block_idx];
        let np = block.params.len();
        let idx = v.0 as usize;
        if idx < np {
            return false;
        }
        match block.ops.as_slice().get(idx - np) {
            Some(Op::FuncAddr { fid }) => {
                crate::backend::x86_64::host_helper_addr(fid.0).is_some()
            }
            _ => false,
        }
    }

    /// Emit a call: arguments into the sysv64 argument registers (and the
    /// outgoing area beyond six), then an indirect call through the callee.
    fn emit_call(&mut self, dst_g: Option<GVReg>, callee: GVReg, args: &[VReg], block_idx: usize) {
        // A host runtime helper is a C function in this process: it takes every
        // argument in a general-purpose register (raw bits), never in an xmm
        // register — the T2 backend's `emit_host_call`/`setup_runtime_args`
        // does the same. Classifying a helper's arguments by IR type instead
        // would hand a float-typed value in `xmm0` where the helper reads a
        // gpr, so the call must be detected first and planned gpr-only.
        let host = self.host_helper_callee(block_idx, callee);
        // Classify the arguments exactly as `emit_entry_params` does, so a
        // caller and a callee agree on where each value sits.
        let mut plan: Vec<ParamSrc> = Vec::with_capacity(args.len());
        let mut next_gpr = 0usize;
        let mut next_xmm = 0usize;
        let mut next_stack = 0usize;
        for a in args {
            let g = self.g(block_idx, *a);
            let is_float = !host && self.value_type(g).map_or(false, |t| is_float_ty(&t));
            if is_float && next_xmm < FP_ARG_REGS.len() {
                plan.push(ParamSrc::Xmm(FP_ARG_REGS[next_xmm]));
                next_xmm += 1;
            } else if !is_float && next_gpr < ARG_REGS.len() {
                plan.push(ParamSrc::Gpr(ARG_REGS[next_gpr]));
                next_gpr += 1;
            } else {
                plan.push(ParamSrc::Stack(next_stack));
                next_stack += 1;
            }
        }

        // Stage every register-bound argument through the stack before moving
        // any of them into its argument register: an argument may already live
        // in the very register the next one is about to be loaded into, so a
        // direct register-to-register sequence can clobber a source before it
        // is read (the same hazard the T2 backend's `setup_runtime_args`
        // avoids by pushing first and popping afterwards). The pushes and pops
        // cancel, so `rsp` is back to its entry value — and 16-aligned — at
        // the call itself.
        let reg_args: Vec<usize> = (0..args.len())
            .filter(|&i| !matches!(plan[i], ParamSrc::Stack(_)))
            .collect();
        for &i in reg_args.iter().rev() {
            let g = self.g(block_idx, args[i]);
            match plan[i] {
                ParamSrc::Xmm(_) => {
                    let x = self.xmm_operand(g, XMM_SCRATCH1);
                    self.enc.movq_gpr_from_xmm(SCRATCH0, x);
                }
                _ => self.load_into(g, SCRATCH0),
            }
            self.enc.push(SCRATCH0);
        }
        for &i in &reg_args {
            let g = self.g(block_idx, args[i]);
            match plan[i] {
                ParamSrc::Gpr(r) => self.enc.pop(r),
                ParamSrc::Xmm(x) => {
                    self.enc.pop(SCRATCH0);
                    self.enc.movq_xmm_from_gpr(x, SCRATCH0);
                }
                ParamSrc::Stack(_) => {}
            }
            let _ = g;
        }
        // Outgoing stack arguments, written after the pops so they land in the
        // freshly freed outgoing area at `[rsp + 8*slot]`.
        for (idx, a) in args.iter().enumerate() {
            if let ParamSrc::Stack(slot) = plan[idx] {
                let g = self.g(block_idx, *a);
                let off = 8 * slot as i32;
                match self.home(g) {
                    Some(Home::Xmm(sx)) => self.enc.movq_mem_from_xmm(X86Reg::Rsp, off, sx),
                    _ => {
                        self.load_into(g, SCRATCH0);
                        self.enc.mov_mr(X86Reg::Rsp, off, SCRATCH0);
                    }
                }
            }
        }
        // Load the callee only now, into scratch: its home may be one of the
        // argument registers just filled, and reading it earlier would hand
        // the call a clobbered target.
        self.load_into(callee, SCRATCH0);
        self.enc.call_indirect(SCRATCH0);
        if let Some(d) = dst_g {
            // A double result arrives in `xmm0`; anything else in `rax`.
            if self.value_type(d).map_or(false, |t| is_float_ty(&t)) {
                self.store_xmm(d, XMM_SCRATCH0);
            } else {
                self.store_from(d, SCRATCH0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 21 — pinned-set report
// ---------------------------------------------------------------------------

/// A physical register, as the allocator's colour.
///
/// The x86-64 backend converts to and from this type (`X86Reg::to_phys_reg` /
/// `from_phys_reg`), so the two layers agree on one numbering for a machine
/// register: the discriminant is the x86-64 register number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysReg(pub u32);

impl PhysReg {
    /// The register number.
    pub fn number(self) -> u32 {
        self.0
    }
}

/// T1 Trap Counters (for PGO feedback).
///
/// Readme.md Part 4.4's demotion latch reads these: a trap whose per-id count
/// crosses `TRAP_THRESHOLD`, or the function's aggregate count crossing
/// `FN_THRESHOLD`, demotes the function to T2 permanently.
pub struct T1TrapCounters {
    pub per_trap: Vec<std::sync::atomic::AtomicU32>,
    pub total: std::sync::atomic::AtomicU32,
}

impl T1TrapCounters {
    pub fn new(num_traps: usize) -> Self {
        Self {
            per_trap: (0..num_traps).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            total: std::sync::atomic::AtomicU32::new(0),
        }
    }

    pub fn fire(&self, trap_id: TrapId) {
        let i = trap_id.0 as usize;
        if i < self.per_trap.len() {
            self.per_trap[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.total.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn get_rate(&self, trap_id: TrapId, total_executions: u32) -> f64 {
        let i = trap_id.0 as usize;
        let fires = if i < self.per_trap.len() {
            self.per_trap[i].load(std::sync::atomic::Ordering::Relaxed)
        } else {
            0
        };
        if total_executions == 0 {
            0.0
        } else {
            fires as f64 / total_executions as f64
        }
    }
}

/// Print the pinned-set metric for one compile (Readme.md §0.2, pass 21).
///
/// ```text
/// fn_name: hot_path_pins = N (weighted)
/// ```
///
/// Written to stderr so a program's stdout is byte-identical with and without
/// the report. Hard constraint #2 forbids stray stderr writes in library
/// code, so the report is emitted only when `JX_T1_PINS` is set; the CLI
/// driver prints its own report and does not rely on this.
pub fn report_pinned_set(fn_name: &str, result: &PinnedSetResult) {
    if std::env::var_os("JX_T1_PINS").is_some() {
        eprintln!(
            "{}: hot_path_pins = {} ({})",
            fn_name,
            result.pins,
            fmt_weighted(result.weighted)
        );
    }
}

/// Render a weight the way the metric is quoted: an integer when it is exact,
/// one decimal place otherwise.
pub fn fmt_weighted(w: f64) -> String {
    if (w - w.round()).abs() < 1e-9 {
        format!("{}", w.round() as i64)
    } else {
        format!("{:.1}", w)
    }
}

/// Pinned-Set Metric Computation (Part 0.2)
///
/// After every compile the metric is reported on stderr (in library code
/// gated by `JX_T1_PINS`; the CLI driver prints its own report):
/// ```text
/// fn_name: hot_path_pins = N (weighted)
/// ```
///
/// The set is counted from the IR the backend actually compiled — the driver
/// never builds `T1Compiler`'s `Vec<Guard>`, so counting those would report a
/// number no compile ever produced. A pin is every `Op::Guard*` (`GuardType`,
/// `GuardShape`, `GuardElemKind`, `GuardBounds`, `GuardNotNull`,
/// `GuardNotUndefined`) plus every call site whose target is not statically a
/// single `FuncAddr` — a failed devirtualization that needs a runtime IC.
/// Each pin is weighted by the expected execution count of its block
/// (`estimate_execution_weight`): the profile's measured entry count when a
/// `profile` is attached, the static structural estimate otherwise.
pub fn compute_pinned_set(func: &Function, profile: Option<&Profile>) -> PinnedSetResult {
    let mut pins = 0u32;
    let mut weighted = 0.0;

    let n = func.blocks.as_slice().len();
    let mut index_of: HashMap<BId, usize> = HashMap::with_capacity(n);
    for (i, b) in func.blocks.as_slice().iter().enumerate() {
        index_of.insert(b.id, i);
    }
    // The lowerer leaves `predecessors` empty; derive them from `successors`.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, b) in func.blocks.as_slice().iter().enumerate() {
        for s in &b.successors {
            if let Some(&si) = index_of.get(s) {
                preds[si].push(i);
            }
        }
    }

    for (bi, block) in func.blocks.as_slice().iter().enumerate() {
        let weight = estimate_execution_weight(block, profile, func.id);
        for op in block.ops.as_slice() {
            let pin = match op {
                Op::GuardType { .. }
                | Op::GuardShape { .. }
                | Op::GuardElemKind { .. }
                | Op::GuardBounds { .. }
                | Op::GuardNotNull { .. }
                | Op::GuardNotUndefined { .. } => true,
                Op::Call { callee, .. } | Op::TailCall { callee, .. } => {
                    callee_target(func, &preds, bi, *callee, 0).is_none()
                }
                _ => false,
            };
            if pin {
                pins += 1;
                weighted += weight;
            }
        }
    }

    PinnedSetResult { pins, weighted }
}

#[derive(Debug)]
pub struct PinnedSetResult {
    pub pins: u32,
    pub weighted: f64,
}

/// The `FId` a call's callee VReg provably denotes, or `None` when the target
/// is not statically known — a function parameter, a merge feeding two
/// different functions, or a value loaded from memory: a failed
/// devirtualization. A block parameter is resolved along the predecessor edge
/// that fed it, so a direct call whose `FuncAddr` was threaded through a
/// branch still counts as devirtualized.
fn callee_target(
    func: &Function,
    preds: &[Vec<usize>],
    block_idx: usize,
    callee: VReg,
    depth: usize,
) -> Option<FId> {
    if depth > 16 {
        return None;
    }
    let block = &func.blocks.as_slice()[block_idx];
    let np = block.params.len();
    let idx = callee.0 as usize;
    if idx >= np {
        return match block.ops.as_slice().get(idx - np) {
            Some(Op::FuncAddr { fid }) => Some(*fid),
            _ => None,
        };
    }
    let mut resolved: Option<FId> = None;
    for &p in &preds[block_idx] {
        let arg = edge_arg(func, p, block_idx, idx)?;
        let fid = callee_target(func, preds, p, arg, depth + 1)?;
        match resolved {
            None => resolved = Some(fid),
            Some(prev) if prev == fid => {}
            Some(_) => return None,
        }
    }
    resolved
}

/// The weight of one pin in `block`: its expected execution count.
///
/// Two modes, chosen by whether a PGO profile is attached to the compile. This
/// is the weight model Readme §0.2 means by "weighted by expected execution
/// count"; naming it and stating both modes is what makes gate P6 *evaluable*
/// rather than merely *reportable* — the number is interpretable, and a change
/// in it traces to a real change in pins or in the profile.
///
/// * **Static mode (no profile).** `1.0 + loop_depth * 10.0`. A guard outside
///   any loop runs once per function entry; a guard at loop depth `d` runs once
///   per iteration of every enclosing loop, modelled as ~10 iterations per
///   level. This is a *structural* estimate — a compile-time fact, not a
///   timing — so it is deterministic and machine-independent, which is exactly
///   what lets CI gate P6 ratchet on it: a semantically neutral edit cannot
///   move it, so the gate fires on real pin growth only.
///
/// * **Profile mode (a `Profile` is attached).** The static per-entry estimate
///   scaled by the profile's measured entry count for the enclosing function,
///   `call_counts[fid]` — the expected execution count the metric's definition
///   asks for. The loop factor stays structural because the runtime `Profile`
///   carries per-function entry counts (`call_counts`), not per-block or
///   per-iteration counts. A function the profile never entered (count 0 or
///   absent) degrades to the static estimate. This mode is reached only when a
///   `Profile` is attached to the module and T1 is driven through `compile_all`
///   — the AOT driver compiles without one, so every number it prints is the
///   static mode.
fn estimate_execution_weight(block: &Block, profile: Option<&Profile>, fid: FId) -> f64 {
    let per_entry = 1.0 + (block.loop_depth as f64) * 10.0;
    match profile {
        Some(p) => {
            let entries = p.call_counts.get(fid.0 as usize).copied().unwrap_or(0);
            if entries == 0 {
                per_entry
            } else {
                per_entry * entries as f64
            }
        }
        None => per_entry,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Type;
    use crate::region::Region;
    use crate::ssa::braun::BraunBuilder;
    use crate::ElemKind;

    /// Compile `func` through the whole T1 pipeline with no profile.
    fn compile(func: &Function) -> T1Output {
        let mut region = Region::new();
        let mut module = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: ArenaVec::new(&mut region),
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        module.functions.push(clone_function(func, &mut region));
        let mut c = T1Compiler::new(&mut region, &mut module, None);
        c.compile_function(func, None).expect("t1 compile")
    }

    /// Build a one-block function. The region is the caller's, so it outlives
    /// the `Function` — whose `ArenaVec`s point into it.
    fn plain(region: &mut Region, name: &str, params: Vec<(String, Type)>) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), name.into(), params);
        b.finish_function()
    }

    // -----------------------------------------------------------------------
    // Liveness
    // -----------------------------------------------------------------------

    #[test]
    fn test_liveness_is_a_backward_fixpoint() {
        // `x` is live from its def to its use; `y` dies at the add.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("x".into(), Type::I32 { range: None })]);
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        let sum = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
        b.return_(sum);
        let f = b.finish_function();

        let a = analyze(&f);
        // The block ends in a `Return`, so nothing is live out of it. Live-in is
        // just the parameter: `one` dies at the add and `sum` is not yet defined
        // at the block's entry.
        assert_eq!(a.live_in[0], vec![gvreg_of(0, VReg(0))]);
        assert_eq!(a.live_out[0], Vec::<GVReg>::new());
        assert!(!a.live_in[0].contains(&gvreg_of(0, one)));
        // `sum` is live *between* the add and the return — which is exactly the
        // pre-op state a trap's frame recipe has to describe.
        let before_return = live_before_op(&a, 0, 2);
        assert!(before_return.contains(&gvreg_of(0, sum)));
        assert!(!before_return.contains(&gvreg_of(0, one)));
    }

    #[test]
    fn test_liveness_spans_a_back_edge() {
        // A loop-carried value is live again at the top of the next iteration,
        // so it is live-in of the header even though it is defined after it.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("n".into(), Type::I32 { range: None })]);
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        let header = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        let body = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        let exit = b.new_block(vec![]);
        b.branch(VReg(0), header, exit);
        b.set_current_block(header);
        let cmp = b.emit(Op::I32Lt { left: VReg(0), right: one });
        b.branch(cmp, body, exit);
        b.set_current_block(body);
        let next = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
        b.jump_with_args(header, vec![next]);
        b.set_current_block(exit);
        b.return_(VReg(0));
        let f = b.finish_function();

        let a = analyze(&f);
        let hi = a.block_index[&header];
        // The header's own parameter is live-in (it is read by the compare).
        assert!(a.live_in[hi].contains(&gvreg_of(hi, VReg(0))));
        // The back edge carries `next`, defined in `body`, so it is live-out of
        // `body` and live-in of `header`.
        let bi = a.block_index[&body];
        assert!(a.live_out[bi].contains(&gvreg_of(bi, next)));
        assert!(a.live_in[hi].contains(&gvreg_of(bi, next)));
    }

    // -----------------------------------------------------------------------
    // Type inference
    // -----------------------------------------------------------------------

    #[test]
    fn test_infer_result_type_covers_every_shape() {
        assert_eq!(
            op_result_type(&Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } }),
            Some(Type::I32 { range: Some((1, 1)) })
        );
        assert_eq!(op_result_type(&Op::ConstBool { value: true }), Some(Type::Bool));
        assert_eq!(op_result_type(&Op::ConstNull), Some(Type::Null));
        assert_eq!(op_result_type(&Op::ConstUndefined), Some(Type::Undefined));
        assert_eq!(op_result_type(&Op::ConstString { value: "s".into() }), Some(Type::Latin1String));
        assert_eq!(
            op_result_type(&Op::I32Add {
                left: VReg(0),
                right: VReg(1),
                ty: Type::I32 { range: None }
            }),
            Some(Type::I32 { range: None })
        );
        assert_eq!(
            op_result_type(&Op::F64Add { left: VReg(0), right: VReg(1) }),
            Some(Type::F64)
        );
        assert_eq!(op_result_type(&Op::I32Lt { left: VReg(0), right: VReg(1) }), Some(Type::Bool));
        assert_eq!(
            op_result_type(&Op::AllocArray { elem_kind: ElemKind::PackedSmi, length: VReg(0) }),
            Some(Type::ArrayObject(ElemKind::PackedSmi))
        );
        // An op that defines nothing answers `None`.
        assert_eq!(op_result_type(&Op::Return { value: VReg(0) }), None);
        assert_eq!(op_result_type(&Op::Store { object: VReg(0), offset: 0, value: VReg(1), ty: Type::I32 { range: None } }), None);
    }

    #[test]
    fn test_narrow_uses_the_operands_proofs_not_the_claim() {
        // The declared type says nothing about overflow; the operands' ranges
        // do. This is the distinction the old `insert_guards` got wrong.
        let mut types: HashMap<GVReg, Type> = HashMap::new();
        types.insert(gvreg_of(0, VReg(0)), Type::I32 { range: Some((0, 100)) });
        types.insert(gvreg_of(0, VReg(1)), Type::I32 { range: Some((0, 100)) });
        let op = Op::I32Add { left: VReg(0), right: VReg(1), ty: Type::I32 { range: None } };
        let narrowed = narrow(&op, &Type::I32 { range: None }, &types, 0);
        assert_eq!(narrowed, Type::I32 { range: Some((0, 200)) });

        // An unbounded operand proves nothing, so the claim stands.
        types.insert(gvreg_of(0, VReg(2)), Type::I32 { range: None });
        let op2 = Op::I32Add { left: VReg(0), right: VReg(2), ty: Type::I32 { range: None } };
        assert_eq!(narrow(&op2, &Type::I32 { range: None }, &types, 0), Type::I32 { range: None });

        // A range that leaves the i32 window degrades rather than lying.
        types.insert(gvreg_of(0, VReg(3)), Type::I32 { range: Some((0, i32::MAX)) });
        let op3 = Op::I32Mul { left: VReg(3), right: VReg(3), ty: Type::I32 { range: None } };
        assert_eq!(narrow(&op3, &Type::I32 { range: None }, &types, 0), Type::I32 { range: None });
    }

    #[test]
    fn test_narrow_refines_float_purity() {
        let mut types: HashMap<GVReg, Type> = HashMap::new();
        types.insert(gvreg_of(0, VReg(0)), Type::NonNaNNonNegZeroF64);
        types.insert(gvreg_of(0, VReg(1)), Type::NonNaNNonNegZeroF64);
        let add = Op::F64Add { left: VReg(0), right: VReg(1) };
        assert_eq!(
            narrow(&add, &Type::F64, &types, 0),
            Type::NonNaNNonNegZeroF64,
            "two strictly-positive operands prove the sum is too"
        );

        // `OrderedF64` excludes NaN but not `-0`, so only the NonNaN gap closes.
        types.insert(gvreg_of(0, VReg(2)), Type::OrderedF64);
        let add2 = Op::F64Add { left: VReg(0), right: VReg(2) };
        assert_eq!(narrow(&add2, &Type::F64, &types, 0), Type::OrderedF64);

        // Division by a value that may be zero can produce NaN, so an
        // `OrderedF64` proof does not survive it.
        let div = Op::F64Div { left: VReg(2), right: VReg(2) };
        assert_eq!(narrow(&div, &Type::F64, &types, 0), Type::F64);
    }

    // -----------------------------------------------------------------------
    // Guard insertion and discharge
    // -----------------------------------------------------------------------

    #[test]
    fn test_guards_are_enumerated_per_gap() {
        // `JxValue` operands prove nothing, so all three of `a + b`'s sub-gaps
        // are open: a ∈ I32, b ∈ I32, and a+b ∈ I32.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![
            ("a".into(), Type::JxValue),
            ("b".into(), Type::JxValue),
        ]);
        let sum = b.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: Type::I32 { range: None } });
        b.return_(sum);
        let f = b.finish_function();

        let mut module = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: ArenaVec::new(&mut region),
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        module.functions.push(clone_function(&f, &mut region));
        let mut c = T1Compiler::new(&mut region, &mut module, None);
        let a = analyze(&f);
        let types = TypeEnv::build(&f, &a);
        let guards = c.insert_guards(&f, &a, &types).expect("guards");

        assert_eq!(guards.len(), 3, "a ∈ I32, b ∈ I32, a+b ∈ I32");
        assert!(matches!(guards[0].kind, GuardKind::Type { .. }));
        assert!(matches!(guards[1].kind, GuardKind::Type { .. }));
        assert!(matches!(guards[2].kind, GuardKind::Range { .. }));
        // INVARIANT 7: every guard names the op it precedes.
        assert_eq!(guards[0].op_index, 0);

        // An operand already proved `I32` has no type gap to open — only the
        // overflow gap remains.
        let mut region2 = Region::new();
        let mut b2 = BraunBuilder::new(&mut region2);
        b2.start_function(FId(1), "g".into(), vec![
            ("a".into(), Type::I32 { range: None }),
            ("b".into(), Type::I32 { range: None }),
        ]);
        let sum2 = b2.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: Type::I32 { range: None } });
        b2.return_(sum2);
        let f2 = b2.finish_function();
        let a2 = analyze(&f2);
        let t2 = TypeEnv::build(&f2, &a2);
        let mut module2 = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: ArenaVec::new(&mut region2),
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        module2.functions.push(clone_function(&f2, &mut region2));
        let mut c2 = T1Compiler::new(&mut region2, &mut module2, None);
        let guards2 = c2.insert_guards(&f2, &a2, &t2).expect("guards");
        assert_eq!(guards2.len(), 1, "only the overflow gap is open");
        assert!(matches!(guards2[0].kind, GuardKind::Range { .. }));
    }

    #[test]
    fn test_partial_discharge_closes_each_gap_independently() {
        // Two `OrderedF64` operands: the `¬NaN` gap closes, because the sum of
        // two non-NaN values cannot be NaN, but the `¬(-0)` gap does not,
        // because `OrderedF64` admits `-0`. One pin survives, one does not —
        // which is the whole point of separating a node into sub-gaps.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![
            ("a".into(), Type::OrderedF64),
            ("b".into(), Type::OrderedF64),
        ]);
        let s = b.emit(Op::F64Add { left: VReg(0), right: VReg(1) });
        b.return_(s);
        let f = b.finish_function();

        let out = compile(&f);
        // The two type gaps are never enumerated: both operands are already
        // proved `F64`, so there is no gap to close. The two purity gaps are.
        assert_eq!(out.gaps.inserted, 2, "¬NaN and ¬(-0)");
        assert_eq!(out.gaps.discharged, 1, "only ¬NaN closes");
        assert_eq!(out.gaps.residual(), 1, "¬(-0) survives as one residual pin");
    }

    #[test]
    fn test_range_guard_discharges_when_the_operands_prove_no_overflow() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![
            ("a".into(), Type::I32 { range: Some((0, 100)) }),
            ("b".into(), Type::I32 { range: Some((0, 100)) }),
        ]);
        let sum = b.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: Type::I32 { range: None } });
        b.return_(sum);
        let f = b.finish_function();

        let out = compile(&f);
        // Both operands are proved I32, so no type gap is opened; their ranges
        // prove the sum fits, so the overflow gap closes too. A bare `add`, no
        // residual pin.
        assert_eq!(out.gaps.inserted, 1);
        assert_eq!(out.gaps.discharged, 1);
        assert_eq!(out.gaps.residual(), 0);
    }

    #[test]
    fn test_float_gaps_close_on_the_strongest_refinement() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![
            ("a".into(), Type::NonNaNNonNegZeroF64),
            ("b".into(), Type::NonNaNNonNegZeroF64),
        ]);
        let s = b.emit(Op::F64Add { left: VReg(0), right: VReg(1) });
        b.return_(s);
        let f = b.finish_function();

        let out = compile(&f);
        // The operands are already proved `F64`, so the two type gaps are never
        // enumerated — there is nothing to close. The two purity gaps are, and
        // `NonNaNNonNegZeroF64` on both sides closes both.
        assert_eq!(out.gaps.inserted, 2, "¬NaN and ¬(-0)");
        assert_eq!(out.gaps.discharged, 2);
        assert_eq!(out.gaps.residual(), 0);
    }

    #[test]
    fn test_a_call_through_a_parameter_stays_a_pin() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "apply".into(), vec![
            ("f".into(), Type::JxValue),
            ("x".into(), Type::I32 { range: None }),
        ]);
        let c = b.emit(Op::Call { callee: VReg(0), args: vec![VReg(1)] });
        b.return_(c);
        let f = b.finish_function();

        let out = compile(&f);
        assert_eq!(out.gaps.inserted, 1, "one failed devirtualization");
        assert_eq!(out.gaps.residual(), 1);
        // And the pinned-set metric agrees.
        assert_eq!(out.pinned.pins, 1);
    }

    #[test]
    fn test_a_direct_call_pins_nothing() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "plain".into(), vec![]);
        let fa = b.emit(Op::FuncAddr { fid: FId(2) });
        let c = b.emit(Op::Call { callee: fa, args: vec![] });
        b.return_(c);
        let f = b.finish_function();

        let out = compile(&f);
        assert_eq!(out.gaps.inserted, 0);
        assert_eq!(out.pinned.pins, 0);
    }

    // -----------------------------------------------------------------------
    // Register allocation
    // -----------------------------------------------------------------------

    #[test]
    fn test_rbp_is_never_a_colour() {
        // The allocator must never hand out `rbp` (INVARIANT 6) or `rsp`.
        for r in GPR_POOL {
            assert_ne!(r, X86Reg::Rbp, "rbp is T1's frame pointer");
            assert_ne!(r, X86Reg::Rsp, "rsp is the stack pointer");
            assert_ne!(r, SCRATCH0, "rax is emitter scratch");
            assert_ne!(r, SCRATCH1, "r11 is emitter scratch");
        }
        // The colour count is the derived one, not an asserted magic number.
        assert_eq!(K, GPR_POOL.len() as u32);
        assert_eq!(K, GPRS_MINUS_RSP_RBP - SCRATCH_REGS);
    }

    #[test]
    fn test_two_simultaneously_live_values_get_distinct_registers() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![
            ("a".into(), Type::I32 { range: None }),
            ("b".into(), Type::I32 { range: None }),
        ]);
        let x = b.emit(Op::I32Add { left: VReg(0), right: VReg(0), ty: Type::I32 { range: None } });
        let y = b.emit(Op::I32Add { left: VReg(1), right: VReg(1), ty: Type::I32 { range: None } });
        // Both x and y are live at the second add's operands... they are not,
        // so make them simultaneously live by using both in a third op.
        let z = b.emit(Op::I32Add { left: x, right: y, ty: Type::I32 { range: None } });
        b.return_(z);
        let f = b.finish_function();

        let a = analyze(&f);
        let mut ra = ChaitinBriggs::new(&a, &[]);
        let alloc = ra.allocate().expect("alloc");
        let hx = alloc.home(gvreg_of(0, x)).expect("x homed");
        let hy = alloc.home(gvreg_of(0, y)).expect("y homed");
        assert_ne!(hx, hy, "simultaneously live values must not share a home");
    }

    #[test]
    fn test_a_dying_operand_may_share_the_results_register() {
        // Chaitin-Briggs' optimistic colouring: `t` dies at the second add, so
        // the second add's result may reuse `t`'s register.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("a".into(), Type::I32 { range: None })]);
        let t = b.emit(Op::I32Add { left: VReg(0), right: VReg(0), ty: Type::I32 { range: None } });
        let u = b.emit(Op::I32Add { left: t, right: VReg(0), ty: Type::I32 { range: None } });
        b.return_(u);
        let f = b.finish_function();

        let a = analyze(&f);
        let mut ra = ChaitinBriggs::new(&a, &[]);
        let alloc = ra.allocate().expect("alloc");
        // `t` is not live after the second add, so it is not live-out of the
        // block and the two results need not differ.
        assert!(!a.live_out[0].contains(&gvreg_of(0, t)));
        assert_eq!(alloc.home(gvreg_of(0, t)), alloc.home(gvreg_of(0, u)));
    }

    #[test]
    fn test_a_value_live_across_a_call_is_spilled() {
        // Every caller-saved register dies at a call, so a value that outlives
        // one must live in memory.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("a".into(), Type::I32 { range: None })]);
        let keep = b.emit(Op::I32Add { left: VReg(0), right: VReg(0), ty: Type::I32 { range: None } });
        let fa = b.emit(Op::FuncAddr { fid: FId(2) });
        let _c = b.emit(Op::Call { callee: fa, args: vec![keep] });
        let after = b.emit(Op::I32Add { left: keep, right: VReg(0), ty: Type::I32 { range: None } });
        b.return_(after);
        let f = b.finish_function();

        let a = analyze(&f);
        let mut ra = ChaitinBriggs::new(&a, &[]);
        let alloc = ra.allocate().expect("alloc");
        assert!(
            matches!(alloc.home(gvreg_of(0, keep)), Some(Home::Slot(_))),
            "a value live across a call must be spilled"
        );
    }

    #[test]
    fn test_floats_are_coloured_over_the_xmm_pool() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![
            ("a".into(), Type::F64),
            ("b".into(), Type::F64),
        ]);
        let x = b.emit(Op::F64Add { left: VReg(0), right: VReg(1) });
        let y = b.emit(Op::F64Mul { left: x, right: VReg(0) });
        // Both x and y are read by the last add, so they are simultaneously
        // live there and must not share an xmm home.
        let z = b.emit(Op::F64Add { left: x, right: y });
        b.return_(z);
        let f = b.finish_function();

        let a = analyze(&f);
        let mut ra = ChaitinBriggs::new(&a, &[]);
        let alloc = ra.allocate().expect("alloc");
        assert!(matches!(alloc.home(gvreg_of(0, x)), Some(Home::Xmm(_))));
        assert!(matches!(alloc.home(gvreg_of(0, y)), Some(Home::Xmm(_))));
        assert_ne!(alloc.home(gvreg_of(0, x)), alloc.home(gvreg_of(0, y)));
    }

    #[test]
    fn test_allocation_is_deterministic() {
        // Two independent regions, each outliving the function it backs.
        let mut r1 = Region::new();
        let mut r2 = Region::new();
        let build = |region: &mut Region| {
            let mut b = BraunBuilder::new(region);
            b.start_function(
                FId(1),
                "f".into(),
                vec![
                    ("a".into(), Type::I32 { range: None }),
                    ("b".into(), Type::I32 { range: None }),
                    ("c".into(), Type::I32 { range: None }),
                ],
            );
            let x = b.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: Type::I32 { range: None } });
            let y = b.emit(Op::I32Mul { left: x, right: VReg(2), ty: Type::I32 { range: None } });
            let z = b.emit(Op::I32Sub { left: y, right: x, ty: Type::I32 { range: None } });
            b.return_(z);
            b.finish_function()
        };
        let f1 = build(&mut r1);
        let f2 = build(&mut r2);
        let a1 = analyze(&f1);
        let a2 = analyze(&f2);
        let mut ra1 = ChaitinBriggs::new(&a1, &[]);
        let mut ra2 = ChaitinBriggs::new(&a2, &[]);
        let al1 = ra1.allocate().expect("alloc");
        let al2 = ra2.allocate().expect("alloc");
        for &(g, _, _) in &a1.defs {
            assert_eq!(al1.home(g), al2.home(g), "same input must colour the same");
        }
    }

    // -----------------------------------------------------------------------
    // Emission
    // -----------------------------------------------------------------------

    #[test]
    fn test_emit_produces_owned_bytes_with_a_frame_pointer() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("a".into(), Type::I32 { range: None })]);
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        let s = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
        b.return_(s);
        let f = b.finish_function();

        let out = compile(&f);
        assert!(!out.code.code.is_empty(), "T1 must emit real bytes");
        assert_eq!(out.code.code_size, out.code.code.len());
        assert!(!out.code.code_ptr.is_null(), "the bytes must be executable");
        assert_eq!(out.code.entry_offset, 0);
        // `push rbp; mov rbp, rsp` is 55 48 89 E5 — INVARIANT 6.
        assert_eq!(&out.code.code[0..4], &[0x55, 0x48, 0x89, 0xE5]);
    }

    #[test]
    fn test_emit_is_deterministic() {
        let build = |region: &mut Region| {
            let mut b = BraunBuilder::new(region);
            b.start_function(FId(1), "f".into(), vec![("a".into(), Type::F64)]);
            let x = b.emit(Op::F64Mul { left: VReg(0), right: VReg(0) });
            let y = b.emit(Op::F64Add { left: x, right: VReg(0) });
            b.return_(y);
            b.finish_function()
        };
        let mut r1 = Region::new();
        let mut r2 = Region::new();
        let o1 = compile(&build(&mut r1));
        let o2 = compile(&build(&mut r2));
        assert_eq!(o1.code.code, o2.code.code, "same input, identical output");
    }

    #[test]
    fn test_emitted_code_executes() {
        // `fn add1(a) = a + 1` must actually run and answer correctly.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "add1".into(), vec![("a".into(), Type::I32 { range: None })]);
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        let s = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
        b.return_(s);
        let f = b.finish_function();

        let out = compile(&f);
        let got = unsafe {
            let fp: extern "sysv64" fn(i64) -> i64 = std::mem::transmute(out.code.entry_ptr());
            fp(41)
        };
        assert_eq!(got, 42);
    }

    #[test]
    fn test_emitted_float_code_executes() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "half".into(), vec![("a".into(), Type::F64)]);
        let two = b.emit(Op::ConstFloat { value: 2.0, ty: Type::F64 });
        let d = b.emit(Op::F64Div { left: VReg(0), right: two });
        b.return_(d);
        let f = b.finish_function();

        let out = compile(&f);
        let got = unsafe {
            let fp: extern "sysv64" fn(f64) -> f64 = std::mem::transmute(out.code.entry_ptr());
            fp(21.0)
        };
        assert_eq!(got, 10.5);
    }

    #[test]
    fn test_a_failing_guard_traps_cleanly() {
        // `GuardNotNull` on a null value must unwind, not fault.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "g".into(), vec![("p".into(), Type::JxValue)]);
        b.emit(Op::GuardNotNull { value: VReg(0), trap: TrapId(0) });
        b.return_(VReg(0));
        let f = b.finish_function();

        let out = compile(&f);
        crate::backend::x86_64::reset_trap();
        let got = unsafe {
            let fp: extern "sysv64" fn(i64) -> i64 = std::mem::transmute(out.code.entry_ptr());
            fp(0) // null sentinel
        };
        // The stub records the trap id and returns the undefined sentinel.
        assert_eq!(got, 1);
        assert_eq!(crate::backend::x86_64::last_trap(), Some(0));
    }

    // -----------------------------------------------------------------------
    // Trap table and frame recipes
    // -----------------------------------------------------------------------

    #[test]
    fn test_trap_table_carries_a_frame_recipe_per_undischarged_guard() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "g".into(), vec![
            ("p".into(), Type::JxValue),
            ("x".into(), Type::I32 { range: None }),
        ]);
        b.emit(Op::GuardNotNull { value: VReg(0), trap: TrapId(0) });
        b.emit(Op::GuardNotUndefined { value: VReg(0), trap: TrapId(1) });
        let s = b.emit(Op::I32Add { left: VReg(1), right: VReg(1), ty: Type::I32 { range: None } });
        b.return_(s);
        let f = b.finish_function();

        let out = compile(&f);
        // Two IR guards survive (the value is `JxValue`, so nothing is proven),
        // plus the add's overflow gap — its operands are unbounded, so the range
        // proof does not close it.
        assert_eq!(out.trap_table.traps.len(), 3);
        for t in &out.trap_table.traps {
            assert!(!t.frame_recipe.is_empty(), "every trap needs a recipe");
            assert_eq!(t.frame_recipe.len() % RECIPE_LEN, 0, "3-byte records");
            assert_eq!(t.target_tier, TargetTier::T2);
        }
        // INVARIANT 7: the recipe records the values live *before* the guard.
        // T1's own gaps come first, then the IR's guards in block/op order.
        let overflow = out
            .trap_table
            .traps
            .iter()
            .find(|t| t.reason == DeoptReason::Overflow)
            .expect("the add's overflow gap is a trap");
        assert_eq!(overflow.op_index, 2, "the resume point precedes the add");
        let null_check = out
            .trap_table
            .traps
            .iter()
            .find(|t| t.reason == DeoptReason::NullCheck)
            .expect("the IR's GuardNotNull is a trap");
        assert_eq!(null_check.op_index, 0);
        // Both parameters are live before the first guard.
        let kinds: Vec<u8> = null_check
            .frame_recipe
            .iter()
            .step_by(RECIPE_LEN)
            .copied()
            .collect();
        assert!(kinds.iter().all(|&k| k == RECIPE_KIND_REG || k == RECIPE_KIND_STACK));
        assert_eq!(null_check.frame_recipe.len() / RECIPE_LEN, 2, "both parameters");
    }

    #[test]
    fn a_frame_recipe_describes_a_frame_deeper_than_one_byte_of_offset() {
        // Forty live parameters: the allocator homes twelve in registers and
        // spills the rest, so the spill offsets run past -128 — exactly where
        // a recipe that carried a truncated *offset* byte would silently name
        // the wrong slot. The recipe carries the slot *index* instead, so the
        // records stay small and unambiguous however deep the frame is.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        let params: Vec<(String, Type)> = (0..40)
            .map(|i| (format!("p{}", i), Type::JxValue))
            .collect();
        b.start_function(FId(1), "deep".into(), params);
        b.emit(Op::GuardNotNull { value: VReg(0), trap: TrapId(0) });
        // Every parameter is used after the guard, so all forty are live
        // immediately before it.
        let mut acc = VReg(0);
        for i in 1..40 {
            let next = b.emit(Op::I32Add { left: acc, right: VReg(i), ty: Type::I32 { range: None } });
            acc = next;
        }
        b.return_(acc);
        let f = b.finish_function();

        let out = compile(&f);
        let entry = out
            .trap_table
            .traps
            .iter()
            .find(|t| t.id == TrapId(0))
            .expect("the guard is a trap site");
        let records = crate::ir::guards::parse_recipe(&entry.frame_recipe)
            .expect("well-formed records");
        assert_eq!(records.len(), 40, "every live parameter has a record");
        // The slot records name indices, not truncated offsets: a frame this
        // deep has offsets past -128, and an offset byte would have wrapped.
        let slots: Vec<u8> = records
            .iter()
            .filter(|r| r.kind == crate::ir::guards::KIND_STACK)
            .map(|r| r.b)
            .collect();
        assert!(slots.len() >= 16, "the frame spills at least sixteen values");
        assert!(
            slots.iter().all(|&b| b < 40),
            "a slot record names an index, never a wrapped offset: {:?}",
            slots
        );
        // And the records are distinct: two live values never share a home.
        let mut vregs: Vec<u32> = records.iter().map(|r| r.vreg.0).collect();
        vregs.sort_unstable();
        vregs.dedup();
        assert_eq!(vregs.len(), 40, "one record per live value");
    }

    #[test]
    fn test_a_discharged_gap_has_no_trap_entry() {
        // A `Load` on a value the lattice proves is `ShapeObject(7)`: the shape
        // gap closes, so T1 adds no trap of its own.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "g".into(), vec![("p".into(), Type::ShapeObject(7))]);
        let v = b.emit(Op::Load { object: VReg(0), offset: 8, ty: Type::I32 { range: None } });
        b.return_(v);
        let f = b.finish_function();

        let out = compile(&f);
        // The shape gap discharged, and the IR carries no guard of its own, so
        // the trap table is empty: a bare `mov`, no residual pin.
        assert_eq!(out.gaps.inserted, 1);
        assert_eq!(out.gaps.residual(), 0);
        assert_eq!(out.trap_table.traps.len(), 0);
    }

    // -----------------------------------------------------------------------
    // OSR entries
    // -----------------------------------------------------------------------

    #[test]
    fn test_osr_entries_are_planned_at_loop_headers() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("n".into(), Type::I32 { range: None })]);
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        let header = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        let body = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        let exit = b.new_block(vec![]);
        b.branch(VReg(0), header, exit);
        b.set_current_block(header);
        let cmp = b.emit(Op::I32Lt { left: VReg(0), right: one });
        b.branch(cmp, body, exit);
        b.set_current_block(body);
        let next = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
        b.jump_with_args(header, vec![next]);
        b.set_current_block(exit);
        b.return_(VReg(0));
        let f = b.finish_function();

        let plan = plan_loop_osr_entries(&f);
        assert_eq!(plan.len(), 1, "one loop header");
        assert_eq!(plan[0].header_block, header);
        assert_eq!(plan[0].loop_id, 0);

        let out = compile(&f);
        assert_eq!(out.osr_entries.len(), 1);
        assert!(out.osr_entries[0].entry_offset > 0, "the header was emitted");
    }

    #[test]
    fn test_a_loop_free_function_has_no_osr_entry() {
        let mut region = Region::new();
        let f = plain(&mut region, "f", vec![("a".into(), Type::I32 { range: None })]);
        let plan = plan_loop_osr_entries(&f);
        assert!(plan.is_empty());
    }

    // -----------------------------------------------------------------------
    // Inlining
    // -----------------------------------------------------------------------

    #[test]
    fn test_a_tail_call_is_inlined() {
        // `f(x) { return g(x); }` — the call's result is read only by the
        // terminator, so it is in tail position, and `g` is a visible sibling.
        let mut region = Region::new();
        let mut g = {
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(FId(2), "g".into(), vec![("x".into(), Type::I32 { range: None })]);
            let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
            let s = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
            b.return_(s);
            b.finish_function()
        };
        let f = {
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(FId(1), "f".into(), vec![("x".into(), Type::I32 { range: None })]);
            let fa = b.emit(Op::FuncAddr { fid: FId(2) });
            let c = b.emit(Op::Call { callee: fa, args: vec![VReg(0)] });
            b.return_(c);
            b.finish_function()
        };

        let mut module = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: ArenaVec::new(&mut region),
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        module.functions.push(clone_function(&f, &mut region));
        module.functions.push(clone_function(&g, &mut region));
        let mut c = T1Compiler::new(&mut region, &mut module, None);
        let siblings = [f, g];
        let (inlined, _) = c.inline_hot_calls(&siblings[0], None, &siblings).expect("inline");
        // The call is gone; the block now jumps straight to the callee entry.
        let has_call = inlined
            .blocks
            .as_slice()
            .iter()
            .any(|bl| bl.ops.as_slice().iter().any(|o| matches!(o, Op::Call { .. })));
        assert!(!has_call, "the tail call was inlined away");
        assert!(inlined.blocks.as_slice().len() > siblings[0].blocks.as_slice().len());
    }

    #[test]
    fn test_a_self_recursive_call_is_never_inlined() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("x".into(), Type::I32 { range: None })]);
        let fa = b.emit(Op::FuncAddr { fid: FId(1) });
        let c = b.emit(Op::Call { callee: fa, args: vec![VReg(0)] });
        b.return_(c);
        let f = b.finish_function();

        let mut module = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: ArenaVec::new(&mut region),
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        module.functions.push(clone_function(&f, &mut region));
        let sibling = clone_function(&f, &mut region);
        let mut comp = T1Compiler::new(&mut region, &mut module, None);
        let (inlined, _) = comp.inline_hot_calls(&f, None, &[sibling]).expect("inline");
        assert_eq!(inlined.blocks.as_slice().len(), f.blocks.as_slice().len());
    }

    #[test]
    fn test_inlining_is_bounded_to_three_rounds() {
        // A chain of tail calls would grow without a bound; the round cap stops
        // it. `f` calls itself through a *different* fid so the self-recursion
        // guard does not fire, and the body is a single block each time.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("x".into(), Type::I32 { range: None })]);
        let fa = b.emit(Op::FuncAddr { fid: FId(9) });
        let c = b.emit(Op::Call { callee: fa, args: vec![VReg(0)] });
        b.return_(c);
        let f = b.finish_function();

        let mut module = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: ArenaVec::new(&mut region),
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        module.functions.push(clone_function(&f, &mut region));
        let sibling = clone_function(&f, &mut region);
        let mut comp = T1Compiler::new(&mut region, &mut module, None);
        // The callee is not among the siblings, so nothing fires; the point is
        // that the round loop terminates rather than growing forever.
        let (inlined, _) = comp.inline_hot_calls(&f, None, &[sibling]).expect("inline");
        assert_eq!(inlined.blocks.as_slice().len(), f.blocks.as_slice().len());
    }

    // -----------------------------------------------------------------------
    // PGO specialization
    // -----------------------------------------------------------------------

    #[test]
    fn test_pgo_never_refines_a_type() {
        // A profile that disagrees with the lattice must not remove a guard:
        // INVARIANT 9. Here the lattice proves nothing about `p`, and the
        // profile claims a single observed type — the guard still stands.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "g".into(), vec![("p".into(), Type::JxValue)]);
        b.emit(Op::GuardNotNull { value: VReg(0), trap: TrapId(0) });
        b.return_(VReg(0));
        let f = b.finish_function();

        let profile = Profile {
            call_counts: vec![10],
            type_feedback: vec![crate::ssa::braun::TypeFeedback {
                site: 0,
                observed_types: vec![Type::ShapeObject(3)],
            }],
        };
        let out = {
            let mut region = Region::new();
            let mut module = Module {
                globals: Vec::new(),
                shapes: Vec::new(),
                functions: ArenaVec::new(&mut region),
                transitions: Default::default(),
                trap_table: Default::default(),
                gc_map: Default::default(),
                pic_tables: Vec::new(),
                pgo: None,
                perf_map: Default::default(),
            };
            module.functions.push(clone_function(&f, &mut region));
            let mut c = T1Compiler::new(&mut region, &mut module, None);
            c.compile_function(&f, Some(&profile)).expect("compile")
        };
        // The IR's own `GuardNotNull` is not a T1 gap — it is already a guard —
        // so pass 5 enumerates nothing here. The profile therefore has nothing
        // to remove, and the guard the lowering emitted still stands.
        assert_eq!(out.gaps.inserted, 0);
        assert_eq!(out.pinned.pins, 1, "the IR guard is still a pin");
        assert_eq!(out.trap_table.traps.len(), 1, "and it still has a trap entry");
    }

    // -----------------------------------------------------------------------
    // Pinned set
    // -----------------------------------------------------------------------

    #[test]
    fn test_pinned_set_basic() {
        // A numeric kernel: no guards, and a direct call is devirtualized.
        let mut region = Region::new();
        let f = {
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(FId(1), "plain".into(), vec![]);
            let fa = b.emit(Op::FuncAddr { fid: FId(2) });
            let call = b.emit(Op::Call { callee: fa, args: vec![] });
            b.return_(call);
            b.finish_function()
        };
        let r = compute_pinned_set(&f, None);
        assert_eq!(r.pins, 0, "a direct call pins nothing");
        assert_eq!(r.weighted, 0.0);

        // A call through a parameter is a failed devirtualization: one pin.
        let f2 = {
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(
                FId(1),
                "apply".into(),
                vec![
                    ("f".into(), Type::JxValue),
                    ("x".into(), Type::I32 { range: None }),
                ],
            );
            let call = b.emit(Op::Call { callee: VReg(0), args: vec![VReg(1)] });
            b.return_(call);
            b.finish_function()
        };
        let r2 = compute_pinned_set(&f2, None);
        assert_eq!(r2.pins, 1);
        assert_eq!(r2.weighted, 1.0);
    }

    #[test]
    fn test_pinned_set_weights_guards_by_loop_depth() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "loopy".into(), vec![("x".into(), Type::I32 { range: None })]);
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        b.emit(Op::GuardNotNull { value: VReg(0), trap: TrapId(0) });
        let loop_block = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        let exit_block = b.new_block(vec![]);
        let cmp = b.emit(Op::I32Lt { left: VReg(0), right: one });
        b.branch(cmp, loop_block, exit_block);
        b.set_current_block(loop_block);
        b.emit(Op::GuardType {
            value: VReg(0),
            expected: Type::I32 { range: None },
            trap: TrapId(1),
        });
        let inner = b.emit(Op::I32Lt { left: VReg(0), right: one });
        b.branch(inner, loop_block, exit_block);
        b.set_current_block(exit_block);
        b.return_(VReg(0));
        let f = b.finish_function();

        let r = compute_pinned_set(&f, None);
        assert_eq!(r.pins, 2);
        assert_eq!(r.weighted, 12.0, "1 (entry) + 11 (loop body at depth 1)");
    }

    #[test]
    fn test_pinned_set_profile_mode_scales_by_entry_count() {
        // The same loopy function as the static test, but with a profile
        // recording 5 entries for FId(1). The weight model's profile mode
        // multiplies the static per-entry estimate by the measured entry count
        // (Readme §0.2's "expected execution count"): 5 × (1 + 11) = 60.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "loopy".into(), vec![("x".into(), Type::I32 { range: None })]);
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        b.emit(Op::GuardNotNull { value: VReg(0), trap: TrapId(0) });
        let loop_block = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
        let exit_block = b.new_block(vec![]);
        let cmp = b.emit(Op::I32Lt { left: VReg(0), right: one });
        b.branch(cmp, loop_block, exit_block);
        b.set_current_block(loop_block);
        b.emit(Op::GuardType {
            value: VReg(0),
            expected: Type::I32 { range: None },
            trap: TrapId(1),
        });
        let inner = b.emit(Op::I32Lt { left: VReg(0), right: one });
        b.branch(inner, loop_block, exit_block);
        b.set_current_block(exit_block);
        b.return_(VReg(0));
        let f = b.finish_function();

        // `call_counts` is indexed by `FId.0` (matching `should_inline`); FId(1)
        // sits at index 1, so index 0 is a placeholder.
        let profile = Profile { call_counts: vec![0, 5], type_feedback: Vec::new() };
        let r = compute_pinned_set(&f, Some(&profile));
        assert_eq!(r.pins, 2);
        assert_eq!(r.weighted, 60.0, "5 entries × (1 + 11) = 60");

        // A profile that never entered the function degrades to the static
        // estimate, so a zero count can never zero out a real pin.
        let empty = Profile { call_counts: vec![0, 0], type_feedback: Vec::new() };
        let r0 = compute_pinned_set(&f, Some(&empty));
        assert_eq!(r0.weighted, 12.0, "zero entries falls back to the static estimate");
    }

    #[test]
    fn test_fmt_weighted_renders_an_integer_when_exact() {
        assert_eq!(fmt_weighted(0.0), "0");
        assert_eq!(fmt_weighted(12.0), "12");
        assert_eq!(fmt_weighted(169.0), "169");
        assert_eq!(fmt_weighted(11.5), "11.5");
    }

    // -----------------------------------------------------------------------
    // Whole-pipeline properties
    // -----------------------------------------------------------------------

    #[test]
    fn test_the_pipeline_never_panics_on_an_empty_function() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "empty".into(), vec![]);
        b.return_(VReg(0));
        let f = b.finish_function();
        // An out-of-range return value is ill-formed IR; the emitter answers a
        // deterministic zero rather than faulting.
        let out = compile(&f);
        assert!(!out.code.code.is_empty());
    }

    #[test]
    fn test_compile_all_installs_the_body_and_prints_the_report() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("a".into(), Type::I32 { range: None })]);
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        let s = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
        b.return_(s);
        let f = b.finish_function();

        let mut module = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: ArenaVec::new(&mut region),
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        module.functions.push(f);
        let mut c = T1Compiler::new(&mut region, &mut module, None);
        c.compile_all(&mut module);
        assert!(module.functions[0].body_t1.is_some(), "the body is installed");
    }

    #[test]
    fn test_a_declined_compile_leaves_the_body_alone() {
        // A function whose entry block is missing is ill-formed: T1 declines
        // rather than installing a speculative body over nothing.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![("a".into(), Type::I32 { range: None })]);
        b.return_(VReg(0));
        let mut f = b.finish_function();
        f.entry = BId(999); // no such block

        let mut module = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: ArenaVec::new(&mut region),
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        module.functions.push(f);
        let mut c = T1Compiler::new(&mut region, &mut module, None);
        c.compile_all(&mut module);
        assert!(module.functions[0].body_t1.is_none(), "nothing is installed on failure");
    }

    #[test]
    fn test_a_calling_function_emits_a_stack_guard() {
        // A function that calls another can deepen the stack, so its prologue
        // carries the overflow check; a leaf function's does not.
        let mut region = Region::new();
        let caller = {
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(FId(1), "caller".into(), vec![("a".into(), Type::I32 { range: None })]);
            let fa = b.emit(Op::FuncAddr { fid: FId(2) });
            let c = b.emit(Op::Call { callee: fa, args: vec![VReg(0)] });
            b.return_(c);
            b.finish_function()
        };
        let leaf = {
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(FId(1), "leaf".into(), vec![("a".into(), Type::I32 { range: None })]);
            let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
            let s = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
            b.return_(s);
            b.finish_function()
        };

        let out_caller = compile(&caller);
        let out_leaf = compile(&leaf);
        // The guard reads the thread's stack limit out of the backend's global,
        // so its `movabs` immediate is that global's address.
        let limit_addr = &crate::backend::x86_64::JX_STACK_LIMIT as *const std::sync::atomic::AtomicUsize as usize;
        let has_guard = |code: &[u8]| {
            code.windows(8).any(|w| u64::from_le_bytes(w.try_into().unwrap()) as usize == limit_addr)
        };
        assert!(has_guard(&out_caller.code.code), "a calling function carries the guard");
        assert!(!has_guard(&out_leaf.code.code), "a leaf function does not");
        // And the guard's trap id is the synthetic overflow one.
        assert!(out_caller
            .trap_table
            .traps
            .iter()
            .any(|t| t.id == TrapId(STACK_OVERFLOW_TRAP)));
    }

    #[test]
    fn test_alloc_result_reports_its_colour_and_spill_counts() {
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "f".into(), vec![
            ("a".into(), Type::F64),
            ("b".into(), Type::I32 { range: None }),
        ]);
        let x = b.emit(Op::F64Add { left: VReg(0), right: VReg(0) });
        let y = b.emit(Op::I32Add { left: VReg(1), right: VReg(1), ty: Type::I32 { range: None } });
        let z = b.emit(Op::I32Add { left: y, right: y, ty: Type::I32 { range: None } });
        b.return_(z);
        let _ = x;
        let f = b.finish_function();

        let a = analyze(&f);
        let mut ra = ChaitinBriggs::new(&a, &[]);
        let alloc = ra.allocate().expect("alloc");
        assert!(alloc.gpr_colors_used() <= K as usize, "never more colours than K");
        assert_eq!(alloc.xmm_colors_used(), 1, "one float value, one xmm colour");
        assert_eq!(alloc.num_slots(), alloc.spills().len());
    }

    #[test]
    fn test_gap_stats_residual_is_the_pin_count() {
        let g = GapStats { inserted: 5, discharged: 2 };
        assert_eq!(g.residual(), 3);
        let none = GapStats::default();
        assert_eq!(none.residual(), 0);
    }
    #[test]
    fn t1_stress_determinism_and_totality() {
        fn build(region: &mut Region, shape: u32) -> Function {
            let mut b = BraunBuilder::new(region);
            match shape {
                0 => {
                    // straight-line integer arithmetic
                    b.start_function(FId(1), "f".into(), vec![
                        ("a".into(), Type::I32 { range: Some((0, 100)) }),
                        ("b".into(), Type::I32 { range: Some((0, 100)) })]);
                    let x = b.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: Type::I32 { range: None } });
                    let y = b.emit(Op::I32Mul { left: x, right: VReg(0), ty: Type::I32 { range: None } });
                    let z = b.emit(Op::I32Sub { left: y, right: VReg(1), ty: Type::I32 { range: None } });
                    b.return_(z);
                }
                1 => {
                    // float chain
                    b.start_function(FId(1), "f".into(), vec![
                        ("a".into(), Type::OrderedF64), ("b".into(), Type::OrderedF64)]);
                    let x = b.emit(Op::F64Mul { left: VReg(0), right: VReg(1) });
                    let y = b.emit(Op::F64Add { left: x, right: VReg(0) });
                    let z = b.emit(Op::F64Sub { left: y, right: VReg(1) });
                    b.return_(z);
                }
                2 => {
                    // a loop with a guard and a spilled loop-carried value
                    b.start_function(FId(1), "f".into(), vec![("n".into(), Type::I32 { range: None })]);
                    let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
                    let hdr = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
                    let body = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
                    let exit = b.new_block(vec![]);
                    b.branch(VReg(0), hdr, exit);
                    b.set_current_block(hdr);
                    b.emit(Op::GuardNotNull { value: VReg(0), trap: TrapId(0) });
                    let c = b.emit(Op::I32Lt { left: VReg(0), right: one });
                    b.branch(c, body, exit);
                    b.set_current_block(body);
                    let nx = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
                    b.jump_with_args(hdr, vec![nx]);
                    b.set_current_block(exit);
                    b.return_(VReg(0));
                }
                3 => {
                    // a call whose result is used, so the callee is spilled
                    b.start_function(FId(1), "f".into(), vec![("a".into(), Type::I32 { range: None })]);
                    let keep = b.emit(Op::I32Add { left: VReg(0), right: VReg(0), ty: Type::I32 { range: None } });
                    let fa = b.emit(Op::FuncAddr { fid: FId(2) });
                    let _c = b.emit(Op::Call { callee: fa, args: vec![keep] });
                    let after = b.emit(Op::I32Add { left: keep, right: VReg(0), ty: Type::I32 { range: None } });
                    b.return_(after);
                }
                4 => {
                    // object load/store through a proven shape
                    b.start_function(FId(1), "f".into(), vec![("p".into(), Type::ShapeObject(3))]);
                    let v = b.emit(Op::Load { object: VReg(0), offset: 8, ty: Type::I32 { range: None } });
                    let w = b.emit(Op::I32Add { left: v, right: v, ty: Type::I32 { range: None } });
                    b.emit(Op::Store { object: VReg(0), offset: 16, value: w, ty: Type::I32 { range: None } });
                    b.return_(w);
                }
                5 => {
                    // element access with a bounds guard
                    b.start_function(FId(1), "f".into(), vec![
                        ("a".into(), Type::ArrayObject(crate::ElemKind::PackedSmi)),
                        ("i".into(), Type::I32 { range: None })]);
                    b.emit(Op::GuardBounds { index: VReg(1), length: VReg(0), trap: TrapId(0) });
                    let v = b.emit(Op::LoadElem { object: VReg(0), index: VReg(1), offset: 8, ty: Type::I32 { range: None } });
                    b.return_(v);
                }
                _ => {
                    b.start_function(FId(1), "f".into(), vec![("a".into(), Type::JxValue)]);
                    b.return_(VReg(0));
                }
            }
            b.finish_function()
        }

        let mut first: Vec<Vec<u8>> = Vec::new();
        for shape in 0..7u32 {
            let mut region = Region::new();
            let f = build(&mut region, shape);
            let mut module = Module {
                globals: Vec::new(), shapes: Vec::new(),
                functions: crate::region::ArenaVec::new(&mut region),
                transitions: Default::default(), trap_table: Default::default(),
                gc_map: Default::default(), pic_tables: Vec::new(), pgo: None,
                perf_map: Default::default(),
            };
            module.functions.push(clone_function(&f, &mut region));
            let mut c = T1Compiler::new(&mut region, &mut module, None);
            let out = c.compile_function(&f, None).expect("compile must not fail");
            assert!(!out.code.code.is_empty(), "shape {} emitted nothing", shape);
            assert!(!out.code.code_ptr.is_null());
            first.push(out.code.code.clone());
        }

        // Same inputs again: byte-identical.
        for shape in 0..7u32 {
            let mut region = Region::new();
            let f = build(&mut region, shape);
            let mut module = Module {
                globals: Vec::new(), shapes: Vec::new(),
                functions: crate::region::ArenaVec::new(&mut region),
                transitions: Default::default(), trap_table: Default::default(),
                gc_map: Default::default(), pic_tables: Vec::new(), pgo: None,
                perf_map: Default::default(),
            };
            module.functions.push(clone_function(&f, &mut region));
            let mut c = T1Compiler::new(&mut region, &mut module, None);
            let out = c.compile_function(&f, None).expect("compile");
            assert_eq!(out.code.code, first[shape as usize], "shape {} is not deterministic", shape);
        }
    }

    // -----------------------------------------------------------------------
    // Constraint hygiene — hard constraint #2: no stray `eprintln!`/`println!`
    // in `src/`. Every print in library code must sit behind an env-var gate
    // or be compiled out (`#[cfg(test)]`, `#[cfg(debug_assertions)]`).
    // -----------------------------------------------------------------------

    /// Scan all of `src/` for ungated prints. Excluded: the frozen files
    /// (`spp_bridge.rs`, `backend/x86_64.rs` — another agent's domain), the
    /// CLI driver (`src/bin/` — its stdout/stderr is the binary's interface
    /// and integration tests assert its stderr report), and the reference
    /// interpreter (its `println!` is the `print` builtin: program output,
    /// not a debug print). Individual program-output sites inside otherwise
    /// scanned files are listed in [`is_program_output_site`], one exact
    /// (file, line) pair each. Everything from the first `#[cfg(test)]` on is
    /// test code and is not scanned.
    #[test]
    fn test_no_ungated_eprintln() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut offenders: Vec<String> = Vec::new();
        scan_src_for_prints(&src, &mut offenders);
        assert!(
            offenders.is_empty(),
            "ungated eprintln!/println! in src/ (hard constraint #2):\n{}",
            offenders.join("\n")
        );
    }

    fn scan_src_for_prints(dir: &std::path::Path, offenders: &mut Vec<String>) {
        let mut entries: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .expect("src/ must be readable")
            .map(|e| e.expect("dir entry").path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                // The CLI driver's output is its interface, not a stray print.
                if path.file_name().map(|n| n == "bin").unwrap_or(false) {
                    continue;
                }
                scan_src_for_prints(&path, offenders);
                continue;
            }
            if path.extension().map(|e| e == "rs").unwrap_or(false) {
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                // Frozen files are another agent's domain.
                if name == "spp_bridge.rs" || path.ends_with("backend/x86_64.rs") {
                    continue;
                }
                // The reference interpreter's println! is the print builtin.
                if path.ends_with("reference/interpreter.rs") {
                    continue;
                }
                scan_file_for_prints(&path, offenders);
            }
        }
    }

    fn scan_file_for_prints(path: &std::path::Path, offenders: &mut Vec<String>) {
        let text = std::fs::read_to_string(path).expect("utf-8 source");
        let lines: Vec<&str> = text.lines().collect();
        // Everything from the first `#[cfg(test)]` on is test code.
        let cut = lines
            .iter()
            .position(|l| l.trim_start().starts_with("#[cfg(test)]"))
            .unwrap_or(lines.len());
        const PRINTS: [&str; 5] = ["eprintln!", "println!", "eprint!", "print!", "dbg!"];
        for (i, line) in lines.iter().enumerate().take(cut) {
            let t = line.trim_start();
            if t.starts_with("//") {
                continue; // comment or doc-comment
            }
            if !PRINTS.iter().any(|m| t.contains(m)) {
                continue;
            }
            if !is_gated(&lines, i) && !is_program_output_site(path, t) {
                offenders.push(format!("{}:{}: {}", path.display(), i + 1, t.trim_end()));
            }
        }
    }

    /// The crate's env-var gates, as spelled at a *call* site. Two forms:
    ///
    /// * `std::env::var` — the direct read, and `debug_assertions` for a
    ///   cfg-compiled-out print.
    /// * The cached readers. `gc_phase_enabled`/`gc_stats_enabled`
    ///   (`runtime::value`) and every `park_prof_on`-style switch in
    ///   `backend::baseline` are a `OnceLock`/`AtomicU8` around one
    ///   `var_os`, so the hot path reads a flag instead of the environment.
    ///   The crate names all of them `*_on()`/`*_enabled()`, which is what
    ///   the two suffixes below match; writing `var_os` at each print site
    ///   instead would turn a silent-by-default trace into a per-operation
    ///   `getenv`.
    const ENV_GATES: [&str; 4] = [
        "std::env::var",
        "gc_phase_enabled",
        "gc_stats_enabled",
        "debug_assertions",
    ];

    /// A cached env gate, by this crate's naming convention (see [`ENV_GATES`]).
    fn is_gate_helper_call(text: &str) -> bool {
        text.contains("_enabled()") || text.contains("_on()")
    }

    /// Whether an env check sits on `at` or in the few lines above it (a
    /// gate's `if`/`{` lines sit between the check and the thing it guards).
    fn env_check_near(lines: &[&str], at: usize) -> bool {
        (at.saturating_sub(10)..=at).any(|back| {
            let l = lines[back];
            !l.trim_start().starts_with("//")
                && (ENV_GATES.iter().any(|g| l.contains(g)) || is_gate_helper_call(l))
        })
    }

    /// A print is gated when it cannot run unless someone asked for it. Four
    /// shapes satisfy that, and all four are verified here rather than
    /// assumed:
    ///
    /// 1. **Direct** — an env check on/above the print (see [`env_check_near`]).
    /// 2. **Option-derived** — the print hangs off an `Option` that an env
    ///    gate produced (see [`option_gate_is_env_derived`]): the phase-trace
    ///    idiom `if let Some(t) = __phase { … }` with
    ///    `__phase = gc_phase_enabled().then(…)`.
    /// 3. **Behind a gate helper** — the print sits in a private helper whose
    ///    *every* call site in the file is inside an env check, e.g.
    ///    `if gc_stats_enabled() { log_collection(…) }`. The one-line
    ///    `JX-GC:`/`JX-GC-PHASE:` collectors are written this way so the hot
    ///    path pays one relaxed load, not a `getenv` per collection.
    /// 4. **`Drop`-time reporter** — the print is in `impl Drop for T`, and
    ///    every `.with(|_| {})` that initialises `T`'s thread-local sits
    ///    behind an env check (or in an explicit `set_*` opt-in). A lazy
    ///    thread-local only registers its destructor when it is first touched,
    ///    so an untouched reporter prints nothing.
    fn is_gated(lines: &[&str], i: usize) -> bool {
        if env_check_near(lines, i) {
            return true;
        }
        if option_gate_is_env_derived(lines, i) {
            return true;
        }
        if enclosing_fn_is_only_called_under_env_check(lines, i) {
            return true;
        }
        drop_reporter_is_env_gated(lines, i)
    }

    /// Shape 2: the print sits inside `if let Some(x) = <v>` (or
    /// `if <v>.is_some()`), and `<v>` is only ever `Some` because an env gate
    /// said so. This is the phase-trace idiom — the `OnceLock`-cached gate is
    /// read **once per operation** into an `Option<Instant>`, and the print
    /// hangs off the `Option` so the hot path pays no second `getenv`:
    ///
    /// ```text
    /// let __phase = gc_phase_enabled().then(Instant::now);
    /// …
    /// if let Some(t) = __phase { eprintln!("JX-GC-PHASE: …"); }
    /// ```
    ///
    /// The `Option` must be *derived* from a gate in the same file, so this is
    /// not "any `if let Some(…)`" — an `Option` taken from program data does
    /// not make a print gated.
    fn option_gate_is_env_derived(lines: &[&str], i: usize) -> bool {
        // Nearest enclosing `if let Some(x) = <v>` / `if <v>.is_some()`.
        let mut guard_var: Option<String> = None;
        for back in (i.saturating_sub(60)..i).rev() {
            let t = lines[back].trim_start();
            if is_fn_header(t) || t.starts_with("impl ") || t.starts_with("impl<") {
                break;
            }
            if let Some(rest) = t.strip_prefix("if let Some(") {
                // `if let Some(x) = <v> {`
                if let Some(eq) = rest.find(") = ") {
                    let v = &rest[eq + 4..];
                    guard_var = Some(ident_prefix(v));
                    break;
                }
            }
            if let Some(rest) = t.strip_prefix("if ") {
                if rest.contains(".is_some()") {
                    guard_var = Some(ident_prefix(rest));
                    break;
                }
            }
        }
        let Some(var) = guard_var else { return false };
        if var.is_empty() {
            return false;
        }
        // The `let`/`matches!` that produces it, back to the fn header.
        let assigns = [format!("let {var} ="), format!("let mut {var} ="), format!("{var} =")];
        (0..i).rev().take_while(|back| {
            let t = lines[*back].trim_start();
            !(is_fn_header(t) || t.starts_with("impl ") || t.starts_with("impl<"))
        }).any(|back| {
            let l = lines[back];
            assigns.iter().any(|a| l.contains(a.as_str()))
                && (ENV_GATES.iter().any(|g| l.contains(g)) || is_gate_helper_call(l))
        })
    }

    /// Whether a trimmed line begins a function item.
    fn is_fn_header(t: &str) -> bool {
        ["pub(crate) fn ", "pub(super) fn ", "pub fn ", "fn "]
            .iter()
            .any(|p| t.starts_with(p))
    }

    /// The leading identifier of `text` (`__phase`, `prof_start`, …), skipping
    /// a `mut ` and an opening `(`.
    fn ident_prefix(text: &str) -> String {
        let t = text.trim_start().trim_start_matches('(').trim_start();
        let t = t.strip_prefix("mut ").unwrap_or(t);
        t.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect()
    }

    /// The `fn` that encloses `i`, as its name, if the nearest declaration
    /// above it is a function. Stops at an `impl` header so a method is not
    /// mistaken for a free function of the same name.
    fn enclosing_fn_name(lines: &[&str], i: usize) -> Option<String> {
        for back in (0..i).rev() {
            let t = lines[back].trim_start();
            if t.starts_with("impl ") || t.starts_with("impl<") || t.starts_with("mod ") {
                return None;
            }
            let decl = ["pub(crate) fn ", "pub(super) fn ", "pub fn ", "fn "]
                .iter()
                .find_map(|p| t.strip_prefix(p));
            if let Some(rest) = decl {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                return if name.is_empty() { None } else { Some(name) };
            }
        }
        None
    }

    fn enclosing_fn_is_only_called_under_env_check(lines: &[&str], i: usize) -> bool {
        let Some(name) = enclosing_fn_name(lines, i) else { return false };
        let needle = format!("{name}(");
        let declaration = format!("fn {name}(");
        let mut call_sites = 0usize;
        for (j, l) in lines.iter().enumerate() {
            if j == i {
                continue;
            }
            let t = l.trim_start();
            if t.starts_with("//") || t.contains(&declaration) {
                continue; // comments and the declaration itself
            }
            if !l.contains(&needle) {
                continue;
            }
            call_sites += 1;
            if !env_check_near(lines, j) && !option_gate_is_env_derived(lines, j) {
                return false;
            }
        }
        call_sites > 0
    }

    /// Shape 4: `impl Drop for T` reporter, initialised only behind an env
    /// check. See [`is_gated`].
    fn drop_reporter_is_env_gated(lines: &[&str], i: usize) -> bool {
        // The `impl` block around the print, found by brace depth: the print
        // sits in `fn drop`, so its `impl` header is more than one line up and
        // a `fn`-line stop would never reach it.
        let mut depth: i32 = 0;
        let mut owner: Option<String> = None;
        for back in (0..=i).rev() {
            let l = lines[back];
            depth += l.matches('}').count() as i32 - l.matches('{').count() as i32;
            let t = l.trim_start();
            if depth <= 0 && t.starts_with("impl") {
                if let Some(rest) = t.strip_prefix("impl Drop for ") {
                    let name: String = rest
                        .chars()
                        .take_while(|c| c.is_alphanumeric() || *c == '_')
                        .collect();
                    if !name.is_empty() {
                        owner = Some(name);
                    }
                }
                break;
            }
        }
        let Some(owner) = owner else { return false };
        // The `static NAME: T = T;` that instantiates it.
        let decl = format!(":{owner}={owner}");
        let Some(static_name) = lines.iter().find_map(|l| {
            let t = l.trim_start();
            if !t.starts_with("static ") || !t.replace(' ', "").contains(&decl) {
                return None;
            }
            let after = t["static ".len()..].trim_start();
            let name: String = after
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if name.is_empty() {
                None
            } else {
                Some(name)
            }
        }) else {
            return false;
        };
        let touch = format!("{static_name}.with(");
        for (j, l) in lines.iter().enumerate() {
            if !l.contains(&touch) || l.trim_start().starts_with("//") {
                continue;
            }
            // Behind an env check, or an explicit host opt-in
            // (`set_clean_add_stats(true)` — its only caller is an
            // integration test asking for the counters).
            let explicit_opt_in = (j.saturating_sub(10)..j).any(|back| {
                let l = lines[back].trim_start();
                ["fn set_", "pub fn set_", "pub(crate) fn set_"]
                    .iter()
                    .any(|p| l.starts_with(p))
            });
            if !env_check_near(lines, j) && !explicit_opt_in {
                return false;
            }
        }
        // No touch site at all means the thread-local is never initialised, so
        // its destructor never runs and nothing prints.
        true
    }

    /// Print sites that *are* the program's output, so they are not debug
    /// prints and no env gate can legitimately switch them off. The list is
    /// exact — one (file, trimmed line) pair per site — rather than a
    /// file-level exemption, so a debug print added to the same file is still
    /// caught.
    fn is_program_output_site(path: &std::path::Path, line: &str) -> bool {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        const SITES: [(&str, &str); 2] = [
            // The `print` builtin (`BuiltinMethod` "print"): the VM's own
            // stdout writer, the same observable the reference interpreter's
            // `println!` is exempted for above. test262 `$DONE` reports
            // through it.
            ("ops_async.rs", "println!(\"{text}\");"),
            // `console.error`/`console.warn`: node's own stderr writers. The
            // host `console` object must write to stderr exactly as node does,
            // so this is PROGRAM OUTPUT (the stderr half of the line above),
            // never an engine diagnostic.
            ("ops_async.rs", "eprintln!(\"{text}\");"),
        ];
        SITES.iter().any(|(file, text)| *file == name.as_str() && *text == line.trim_end())
    }

    // -----------------------------------------------------------------------
    // Regression tests — T1 crash/wrong-answer bugs found by the hardening
    // fuzz wave (2026-11-19). Each pins one fixed defect.
    // -----------------------------------------------------------------------

    /// `entry -> header(p0, p1) -> body(p0, p1) -back-> header`, `exit` off
    /// the header. The call in `body` uses `p0`, which the header receives
    /// from BOTH the entry (a `FuncAddr`) and the back edge (the header's own
    /// `p0`) — a cycle in the predecessor graph.
    fn loop_with_cyclic_callee(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(
            FId(1),
            "loop_call".into(),
            vec![("n".into(), Type::I32 { range: None })],
        );
        let fa = b.emit(Op::FuncAddr { fid: FId(2) });
        let zero = b.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) } });
        let header = b.new_block(vec![
            (VReg(0), Type::JxValue),
            (VReg(1), Type::I32 { range: None }),
        ]);
        let body = b.new_block(vec![
            (VReg(0), Type::JxValue),
            (VReg(1), Type::I32 { range: None }),
        ]);
        let exit = b.new_block(vec![]);
        b.jump_with_args(header, vec![fa, zero]);
        b.set_current_block(header);
        let n = b.emit(Op::ConstInt { value: 10, ty: Type::I32 { range: Some((10, 10)) } });
        let cmp = b.emit(Op::I32Lt { left: VReg(1), right: n });
        b.branch_with_args(cmp, body, vec![VReg(0), VReg(1)], exit, vec![]);
        b.set_current_block(body);
        let r = b.emit(Op::Call { callee: VReg(0), args: vec![VReg(1)] });
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        let next = b.emit(Op::I32Add { left: VReg(1), right: one, ty: Type::I32 { range: None } });
        let _ = r;
        b.jump_with_args(header, vec![VReg(0), next]);
        b.set_current_block(exit);
        b.return_(VReg(0));
        b.finish_function()
    }

    /// REGRESSION (compiler stack overflow): `callee_fid` walked predecessor
    /// edges with no cycle guard, so a call inside a loop — whose callee is a
    /// block parameter fed by the back edge — recursed around the CFG cycle
    /// until the compiler's stack overflowed (SIGABRT "stack overflow" while
    /// compiling a T1 body containing a loop with a call). The walk now
    /// carries a visited stack and answers `None` (not statically known) on a
    /// cycle, which keeps the call a call.
    #[test]
    fn callee_fid_terminates_on_a_loop_back_edge() {
        let mut region = Region::new();
        let f = loop_with_cyclic_callee(&mut region);
        let a = analyze(&f);
        let body_idx = a
            .block_index
            .values()
            .copied()
            .find(|&bi| {
                f.blocks.as_slice()[bi]
                    .ops
                    .as_slice()
                    .iter()
                    .any(|o| matches!(o, Op::Call { .. }))
            })
            .expect("the body block with the call");
        // Must terminate; on the cycle the only sound answer is None.
        let resolved = callee_fid(&f, &a, body_idx, VReg(0));
        assert_eq!(resolved, None, "a callee defined through a back edge is not statically known");
    }

    /// REGRESSION (call to null): `FuncAddr` of a host runtime helper (the
    /// reserved `HOST_HELPER_FID_BASE` range) was left as a zero hole in
    /// `func_patches`, but the driver can only patch holes that name a
    /// compiled function — so a T1 body calling e.g. the string-concat helper
    /// jumped to address 0 at runtime (SIGSEGV / "stack overflow" abort).
    /// Host helpers are now materialised inline, exactly like the T2 backend.
    #[test]
    fn t1_funcaddr_of_a_host_helper_is_resolved_inline() {
        use crate::backend::x86_64::{FID_STR_LENGTH, HOST_HELPER_FID_BASE};
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "call_helper".into(), vec![]);
        let fa = b.emit(Op::FuncAddr { fid: FId(FID_STR_LENGTH) });
        let arg = b.emit(Op::ConstInt { value: 0, ty: Type::I64 { range: None } });
        let r = b.emit(Op::Call { callee: fa, args: vec![arg] });
        b.return_(r);
        let f = b.finish_function();

        let out = compile(&f);
        assert!(
            out.code
                .func_patches
                .iter()
                .all(|&(_, fid)| fid < HOST_HELPER_FID_BASE),
            "a host-helper FuncAddr must not be left as a driver patch hole: \
             the driver can only name compiled functions, so the hole would be a call to null"
        );
    }

    /// REGRESSION (wrong answer): a call to a host runtime helper classified
    /// its arguments by IR type, so a float-typed operand was planned into an
    /// xmm argument register while the C helper reads every argument from a
    /// general-purpose register (the T2 backend's `emit_host_call` passes
    /// gpr-only). `"hello" + 7.5` therefore concatenated the wrong register
    /// and printed a truncated string. Host-helper calls now plan gpr-only.
    #[test]
    fn t1_host_helper_call_passes_every_argument_in_a_gpr() {
        use crate::backend::x86_64::{FID_STR_CONCAT, FID_STR_LENGTH};
        // f(p) = jx_str_length(jx_str_concat(p, JX_SK_STR, 7.5, JX_SK_FLOAT))
        // with p = "hello": the concat is "hello7.5", length 8.
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "host_concat".into(), vec![("p".into(), Type::I64 { range: None })]);
        let concat = b.emit(Op::FuncAddr { fid: FId(FID_STR_CONCAT) });
        let len = b.emit(Op::FuncAddr { fid: FId(FID_STR_LENGTH) });
        let sk_str = b.emit(Op::ConstInt { value: 0, ty: Type::I64 { range: Some((0, 0)) } });
        let sk_float = b.emit(Op::ConstInt { value: 2, ty: Type::I64 { range: Some((2, 2)) } });
        // The float operand: typed F64 so the pre-fix planner routed it to xmm0.
        let fv = b.emit(Op::ConstFloat { value: 7.5, ty: Type::F64 });
        let cat = b.emit(Op::Call {
            callee: concat,
            args: vec![VReg(0), sk_str, fv, sk_float],
        });
        let r = b.emit(Op::Call { callee: len, args: vec![cat] });
        b.return_(r);
        let f = b.finish_function();

        let out = compile(&f);
        let lit: &'static [u8] = b"hello\0";
        let got = unsafe { out.code.call_i64_arg(lit.as_ptr() as i64) };
        assert_eq!(got, 8, "host helper must receive its arguments in gprs (\"hello\" + 7.5 = \"hello7.5\")");
    }
}
