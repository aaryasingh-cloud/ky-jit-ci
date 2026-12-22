// JX-IR Unified Dispatcher — M4 Tier Dispatcher Refactor (BASELINE.md M4)
//
// This module refactors the original tier dispatch (T1/T2/T3 compilation tiers)
// into a unified dispatcher that routes to two execution paths:
//   - JX-VM (bytecode interpreter) — the generic correctness floor
//   - JX-Metal (native code via LLVM/Cranelift) — the optimizing path
//
// Per BASELINE M4: "Tier Dispatcher Refactor (execution paths ≠ compilation tiers).
// Dispatch to JX-VM (bytecode) + JX-Metal (native). Compilation policies:
// baseline native, optimizing native, adaptive recompilation."
//
// The original tier dispatch logic (compile_with_tiers, demotion latch, resume table)
// is preserved for the native compilation pipeline, while the new UnifiedDispatcher
// provides the runtime dispatch interface.

use crate::reference::interpreter::Value;
use crate::vm::dispatch::{VmDispatcher, CompilationRequest, CompilationPriority, CompilationTrigger};
use crate::backend::metal_dispatch::{MetalDispatcher, InvalidationReason};
use crate::artifact::cache::ArtifactCache;
use crate::artifact::selection::ProfileGuidedSelector;
use crate::vm::interpreter::Interpreter;
use crate::dynamic::proto_invalid::{InvalidationManager, InvalidationResult};
use crate::dynamic::recompile::{RecompilationManager, RecompilationConfig};
use crate::ic::full_ic::IcManager;
use crate::ir::{Module, FId};
use crate::region::Region;

// Re-export the original tier dispatch types and functions for backward compatibility
pub use self::legacy::*;

// ---------------------------------------------------------------------------
// Unified Dispatch Policy
// ---------------------------------------------------------------------------

/// Dispatch policy controlling which execution path to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchPolicy {
    /// Only use bytecode interpreter (JX-VM)
    BytecodeOnly,
    /// Prefer native code (JX-Metal), fall back to bytecode if unavailable
    NativePreferred { fallback_to_bytecode: bool },
    /// Adaptive: use profiles to decide, with recompilation budget
    Adaptive { recompilation_budget_ms: u64 },
}

impl Default for DispatchPolicy {
    fn default() -> Self {
        DispatchPolicy::NativePreferred { fallback_to_bytecode: true }
    }
}

// ---------------------------------------------------------------------------
// Unified Dispatcher
// ---------------------------------------------------------------------------

/// Unified dispatcher that routes execution to either JX-VM (bytecode) or
/// JX-Metal (native) based on the configured policy.
///
/// It also owns the two dynamic-tier runtime hubs:
/// - `proto_invalidation`: the prototype-mutation epoch hub. A write to a
///   real prototype object calls [`UnifiedDispatcher::notify_prototype_write`],
///   which bumps the object's validity-cell epoch and invalidates every IC
///   entry referencing it.
/// - `recompilation`: the bounded T0→T1 recompile-after-drift loop, fed by
///   [`UnifiedDispatcher::record_t0_execution`] / `record_osr_backedge`.
pub struct UnifiedDispatcher {
    pub vm_dispatcher: VmDispatcher,
    pub metal_dispatcher: MetalDispatcher,
    pub policy: DispatchPolicy,
    pub proto_invalidation: InvalidationManager,
    pub recompilation: RecompilationManager,
}

impl UnifiedDispatcher {
    /// Create a new unified dispatcher with the given components.
    pub fn new(vm: Interpreter, cache: ArtifactCache, selector: ProfileGuidedSelector) -> Self {
        let vm_dispatcher = VmDispatcher::new(vm);
        let metal_dispatcher = MetalDispatcher::new(cache, selector);

        UnifiedDispatcher {
            vm_dispatcher,
            metal_dispatcher,
            policy: DispatchPolicy::default(),
            proto_invalidation: InvalidationManager::new(1024),
            recompilation: RecompilationManager::new(RecompilationConfig::default()),
        }
    }

    /// Create a new unified dispatcher with a custom policy.
    pub fn with_policy(vm: Interpreter, cache: ArtifactCache, selector: ProfileGuidedSelector, policy: DispatchPolicy) -> Self {
        let mut dispatcher = Self::new(vm, cache, selector);
        dispatcher.policy = policy;
        dispatcher
    }

    /// Execute a function by func_id with the given arguments.
    ///
    /// Routes to the appropriate execution path based on the current policy.
    pub fn execute(&mut self, func_id: u32, args: &[Value]) -> Result<Value, String> {
        match self.policy {
            DispatchPolicy::BytecodeOnly => {
                self.vm_dispatcher.execute(func_id, args)
            }
            DispatchPolicy::NativePreferred { fallback_to_bytecode } => {
                // Try native first
                match self.metal_dispatcher.execute_native(func_id, args) {
                    Ok(result) => Ok(result),
                    Err(_) if fallback_to_bytecode => {
                        // Fall back to bytecode
                        self.vm_dispatcher.execute(func_id, args)
                    }
                    Err(e) => Err(e),
                }
            }
            DispatchPolicy::Adaptive { recompilation_budget_ms: _ } => {
                // Check if we have a native variant and it's justified by profile
                if self.metal_dispatcher.has_native_variant(func_id) {
                    match self.metal_dispatcher.execute_native(func_id, args) {
                        Ok(result) => Ok(result),
                        Err(_) => {
                            // Native failed, fall back to bytecode
                            self.vm_dispatcher.execute(func_id, args)
                        }
                    }
                } else {
                    // No native variant, execute in bytecode
                    let result = self.vm_dispatcher.execute(func_id, args)?;
                    
                    // Check if we should request compilation based on profile
                    self.maybe_request_compilation(func_id);
                    
                    Ok(result)
                }
            }
        }
    }

    /// Set the dispatch policy.
    pub fn set_policy(&mut self, policy: DispatchPolicy) {
        self.policy = policy;
        
        // Update metal dispatcher budget if adaptive
        if let DispatchPolicy::Adaptive { recompilation_budget_ms } = policy {
            self.metal_dispatcher.set_recompilation_budget(recompilation_budget_ms);
        }
    }

    /// Get the current dispatch policy.
    pub fn policy(&self) -> DispatchPolicy {
        self.policy
    }

    /// Request compilation of a function based on profile data.
    fn maybe_request_compilation(&mut self, func_id: u32) {
        // Check profile selector for compilation decision
        let profile = self.metal_dispatcher.profile_selector().profiles.get(&func_id);
        
        if let Some(profile) = profile {
            // Simple heuristic: compile if function is hot
            if profile.call_count > 1000 {
                self.vm_dispatcher.request_compilation(CompilationRequest {
                    func_id,
                    priority: CompilationPriority::Normal,
                    trigger: CompilationTrigger::ProfileGuided,
                });
            }
        }
    }

    /// Process background compilation queue.
    pub fn process_compilation_queue(&mut self) {
        // Create a temporary MetalBackend for the VM dispatcher to use
        let mut metal_backend = crate::vm::dispatch::MetalBackend::new();
        self.vm_dispatcher.process_compilation_queue(&mut metal_backend);
    }

    /// Invalidate a native variant and fall back to bytecode.
    pub fn invalidate_native(&mut self, func_id: u32, reason: InvalidationReason) {
        self.metal_dispatcher.invalidate_variant(func_id, reason);
    }

    // -------------------------------------------------------------------
    // Dynamic-tier hubs: prototype-mutation invalidation + T0→T1 recompile
    // -------------------------------------------------------------------

    /// A write to a real prototype object: bump the object's validity-cell
    /// epoch and invalidate every IC entry referencing that prototype's
    /// validity cell. `obj` is the heap object that was written; the shape is
    /// read off its live header guard word. An unreadable pointer takes the
    /// conservative global-invalidation path (over-invalidation is safe).
    ///
    /// Besides the caller-supplied `ic_manager`, this also retires the slots
    /// of the process-live PIC tables (the ones the T2 compiler leaked and
    /// moved into the global registry on drop), so a stale entry in generated
    /// code's inline cache can never be hit after the epoch moved.
    pub fn notify_prototype_write(
        &mut self,
        obj: *mut u8,
        ic_manager: &mut IcManager,
    ) -> Option<InvalidationResult> {
        let result = self.proto_invalidation.mutate_prototype_object(obj, ic_manager);
        match &result {
            Some(r) => crate::tiers::t2_pic::invalidate_live_pics_epoch(r.shape, r.new_epoch),
            None => crate::tiers::t2_pic::invalidate_live_pics_all(),
        }
        result
    }

    /// A write to a real prototype object with no caller-supplied IC manager:
    /// routes through the global prototype hub, whose listener retires the
    /// live IC/PIC tables (the ones that outlive `compile_with_tiers`).
    /// Returns `(shape, new_epoch)`, or `None` after the conservative global
    /// invalidation an unreadable pointer takes.
    pub fn notify_prototype_write_live(&mut self, obj: *mut u8) -> Option<(crate::ir::ShapeId, u32)> {
        crate::dynamic::proto_invalid::notify_prototype_write_global(obj)
    }

    /// Record one T0 execution of `fid`; when the hot threshold trips, the
    /// function is recompiled to T1 (bounded, pinned to T2 after
    /// `max_recompiles`). Returns true when this call triggered a recompile.
    pub fn record_t0_execution(
        &mut self,
        region: &mut Region,
        module: &mut Module,
        ic_manager: Option<&mut IcManager>,
        fid: FId,
    ) -> bool {
        self.recompilation.record_t0_execution(region, module, ic_manager, fid)
    }

    /// Record one loop back-edge of `fid` in T0 (same hot threshold).
    pub fn record_osr_backedge(
        &mut self,
        region: &mut Region,
        module: &mut Module,
        ic_manager: Option<&mut IcManager>,
        fid: FId,
        loop_idx: usize,
    ) -> bool {
        self.recompilation.record_osr_backedge(region, module, ic_manager, fid, loop_idx)
    }

    /// The function is executing in T0 again after a deopt/drift from T1:
    /// re-arm the recompile-after-drift loop (still bounded).
    pub fn note_drifted_back_to_t0(&mut self, fid: FId) {
        self.recompilation.note_drifted_back_to_t0(fid);
    }

    /// Get a reference to the VM dispatcher.
    pub fn vm_dispatcher(&mut self) -> &mut VmDispatcher {
        &mut self.vm_dispatcher
    }

    /// Get a reference to the Metal dispatcher.
    pub fn metal_dispatcher(&mut self) -> &mut MetalDispatcher {
        &mut self.metal_dispatcher
    }
}

// ---------------------------------------------------------------------------
// Legacy Tier Dispatch (preserved for native compilation pipeline)
// ---------------------------------------------------------------------------

/// This module contains the original tier dispatch logic (T1/T2/T3 compilation
/// tiers, demotion latch, resume table) preserved for the native compilation
/// pipeline. The new UnifiedDispatcher uses this for compilation decisions
/// but routes execution to JX-VM/JX-Metal at runtime.
pub mod legacy {
    use crate::ir::{Module, Function, Op, VReg, BId, CompiledCode, Profile, TrapId, TrapTable};
    use crate::region::Region;
    use crate::backend::x86_64::{
        X86Codegen, X86Encoder, X86Reg, XmmReg, CondCode, label_block, jx_trap_report,
    };
    use crate::tiers::t1_speculative::{
        T1Compiler, AllocResult, Analysis, Home, GVReg, PhysReg, gvreg_of, resume_recipe,
    };
    use crate::tiers::t2_pic::{T2Compiler, T2Home, T2ResumeInfo};
    use crate::ir::guards::ValueSource;
    use std::collections::HashMap;
    use std::sync::atomic::Ordering;

    // ---------------------------------------------------------------------------
    // Thresholds (Readme Part 4.4 / Part 12.2)
    // ---------------------------------------------------------------------------

    /// Per-trap fire count past which a function demotes to T2 (Readme Part 4.4).
    pub const TRAP_THRESHOLD: u32 = 4096;

    /// Aggregate trap count past which a function demotes to T2 (Readme Part 4.4).
    pub const FN_THRESHOLD: u32 = 65536;

    /// Load-time hotness score at which a function earns T1 (Readme Part 12.2:
    /// `score(fn) ≥ 0.9`).
    pub const T1_SCORE_THRESHOLD: f64 = 0.9;

    /// Bound on how many heap-reserving T2 bodies the code cache installs
    /// (BASELINE §5 "peak + steady-state RAM" admission gate).
    ///
    /// Every function that allocates reserves one fixed bump heap in its
    /// code's data pool (`backend::x86_64`'s `HEAP_SIZE`, 16 MiB, touched at
    /// compile time), so compiling allocating functions is what makes a
    /// many-function program's RSS grow by 16 MiB per function — the 316 MB
    /// peak a small benchmark once showed. Capping the count bounds the code
    /// cache at `MAX_HEAP_RESERVING_BODIES × 16 MiB`; a program above the cap
    /// leaves its allocating functions body-less, which the driver's
    /// null-entry check turns into a whole-program run on the interpreter —
    /// the defined fallback, correct and low-memory. The kernels need at most
    /// one allocating function each, so the cap does not touch them. A single
    /// body that exhausts its own heap still traps `HEAP_OVERFLOW_TRAP`, which
    /// the driver likewise turns into an interpreter re-run.
    pub const MAX_HEAP_RESERVING_BODIES: usize = 4;

    // ---------------------------------------------------------------------------
    // Load-time dispatch decision (Readme Part 12.2)
    // ---------------------------------------------------------------------------

    /// The tier a function dispatches to at load.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DispatchTier {
        /// Speculative, PGO-specialized body.
        T1,
        /// PIC-generic correctness floor.
        T2,
        /// Minimal-size fallback (stale PGO).
        T3,
    }

    /// Load-time PGO staleness for one function (Readme Part 12.2 / 13.1).
    fn pgo_is_stale(func: &Function, profile: &Profile) -> bool {
        let idx = func.id.0 as usize;
        idx >= profile.call_counts.len()
    }

    /// Load-time PGO hotness score in `[0, 1]` (Readme Part 12.2).
    fn pgo_score(func: &Function, profile: &Profile) -> f64 {
        let idx = func.id.0 as usize;
        let count = profile.call_counts.get(idx).copied().unwrap_or(0);
        let max = profile.call_counts.iter().copied().max().unwrap_or(0);
        if max == 0 {
            0.0
        } else {
            (count as f64) / (max as f64)
        }
    }

    /// The load-time dispatch tier for one function (Readme Part 12.2).
    pub fn dispatch_tier(func: &Function, profile: Option<&Profile>) -> DispatchTier {
        match profile {
            None => DispatchTier::T2,
            Some(p) => {
                if pgo_is_stale(func, p) {
                    DispatchTier::T3
                } else if pgo_score(func, p) >= T1_SCORE_THRESHOLD {
                    DispatchTier::T1
                } else {
                    DispatchTier::T2
                }
            }
        }
    }

    // ---------------------------------------------------------------------------
    // The dispatch pointer
    // ---------------------------------------------------------------------------

    /// The body a function currently dispatches to, if any.
    pub fn dispatched_body(func: &Function) -> Option<&CompiledCode> {
        let d = func.dispatch.load(Ordering::Acquire) as *const CompiledCode;
        if d.is_null() {
            return None;
        }
        if let Some(b) = func.body_t1.as_ref() {
            if (b as *const CompiledCode) == d {
                return Some(b);
            }
        }
        if let Some(b) = func.body_t2.as_ref() {
            if (b as *const CompiledCode) == d {
                return Some(b);
            }
        }
        if let Some(b) = func.body_t3.as_ref() {
            if (b as *const CompiledCode) == d {
                return Some(b);
            }
        }
        None
    }

    /// The mutable view of [`dispatched_body`].
    pub fn dispatched_body_mut(func: &mut Function) -> Option<&mut CompiledCode> {
        let d = func.dispatch.load(Ordering::Acquire) as *const CompiledCode;
        if d.is_null() {
            return None;
        }
        if let Some(b) = func.body_t1.as_mut() {
            if (b as *const CompiledCode) == d {
                return Some(b);
            }
        }
        if let Some(b) = func.body_t2.as_mut() {
            if (b as *const CompiledCode) == d {
                return Some(b);
            }
        }
        if let Some(b) = func.body_t3.as_mut() {
            if (b as *const CompiledCode) == d {
                return Some(b);
            }
        }
        None
    }

    // ---------------------------------------------------------------------------
    // compile_with_tiers
    // ---------------------------------------------------------------------------

    /// Compile every function through the three-tier ship and install the bodies
    /// and the load-time dispatch pointer (Readme Part 12.2).
    pub fn compile_with_tiers(
        region: &mut Region,
        module: &mut Module,
        profile: Option<&Profile>,
    ) -> Result<(), String> {
        let n = module.functions.as_slice().len();

        // --- 1. T2 correctness floor for every function ---
        // Every function gets a T2 body, allocating ones included (up to the
        // code-cache bound below). Skipping them (the old allocation filter)
        // pushed whole programs that merely contain an array literal onto the
        // reference interpreter, whose number semantics differ from the
        // compiled path's (float division where the compiled path truncates
        // integers — the nbody checksum divergence), so the compiled path must
        // own them.
        //
        // The cost is the bump heap: it is a fixed reserve with no collector,
        // so a function that allocates past its end traps HEAP_OVERFLOW_TRAP
        // (0x4000_0000). That trap is not fatal: the driver (bin/jx.rs run())
        // catches it and re-runs the whole program on the interpreter, which
        // has a real generational GC — the defined fallback (BASELINE freeze
        // rule: every feature has one). T1 keeps its own stricter filter
        // (t1_speculative.rs): a speculative body that can only trap is not
        // worth installing over the T2 floor.
        //
        // Memory bound: each allocating body reserves one 16 MiB heap in its
        // data pool, so only the first `MAX_HEAP_RESERVING_BODIES` allocating
        // functions get a body; a program with more leaves them all body-less
        // and runs on the interpreter (the driver's null-entry fallback), which
        // keeps peak RSS bounded instead of growing 16 MiB per function.
        //
        // NOTE on the deopt bridge: this floor is compiled BEFORE the T1 pass
        // below, so its trap stubs keep the abort body — the safe default (the
        // loop also explicitly clears any resume addresses an earlier compile
        // of the same fid published, so a repeated `compile_with_tiers` in one
        // process cannot wire a stale walker into this floor). The resumer's
        // walkers rebuild the failing frame per the T1 frame recipe, and this
        // floor's register layout is the PEO allocator's, not T1's, so a
        // floor-frame deopt through those walkers would misread the frame.
        // The T1 pass below publishes each walker's address via
        // `publish_resume_addrs` → `ssa::braun::set_resume_addr` when it emits
        // the resumer, so any X86Codegen body compiled for that fid
        // *afterwards* (a runtime recompile) indexes the flat table and
        // deopts into it.
        let allocating: Vec<bool> = module
            .functions
            .as_slice()
            .iter()
            .map(|f| {
                f.blocks.as_slice().iter().any(|b| {
                    b.ops.as_slice()
                        .iter()
                        .any(|o| matches!(o, Op::AllocObject { .. } | Op::AllocArray { .. }))
                })
            })
            .collect();
        let n_allocating = allocating.iter().filter(|&&a| a).count();
        let allow_heaps = n_allocating <= MAX_HEAP_RESERVING_BODIES;
        for i in 0..n {
            if allocating[i] && !allow_heaps {
                // Over the code-cache bound: this function stays in the
                // interpreter along with the whole program (null entry).
                continue;
            }
            let code = {
                let func = &module.functions.as_slice()[i];
                // P4 deopt bridge: clear any resume addresses an earlier
                // compile of this fid published (the installed trap table
                // names their ids), so this floor's stubs keep the abort
                // body even when `compile_with_tiers` runs twice in one
                // process — the walkers rebuild the failing frame per the
                // T1 frame recipe, and this floor's PEO layout is not T1's,
                // so a floor-frame deopt would misread the frame.
                // Use the force variant to explicitly set 0 = abort.
                publish_resume_addrs_force(func.id, func.trap_table(), &[]);
                if let Err(v) = crate::verify::verify(func) {
                    return Err(format!(
                        "derived-pointer violation in `{}`: VReg {} live across {} at block {} op {}",
                        func.name, v.derived.0, v.across, v.block.0, v.op_index
                    ));
                }
                X86Codegen::new(region, func).compile()
            };
            let func = &mut module.functions.as_mut_slice()[i];
            func.body_t2 = Some(code);
            let t2_ptr = func
                .body_t2
                .as_mut()
                .map(|c| c as *mut CompiledCode)
                .unwrap_or(std::ptr::null_mut());
            func.dispatch.store(t2_ptr, Ordering::Release);
        }

        // --- Decide the load-time tier for every function ---
        let tiers: Vec<DispatchTier> = module
            .functions
            .as_slice()
            .iter()
            .map(|f| dispatch_tier(f, profile))
            .collect();

        // --- 2. T1 speculative bodies for the functions the profile earns ---
        if tiers.iter().any(|&t| t == DispatchTier::T1) {
            let mut targets: Vec<Option<T2ResumeInfo>> =
                (0..tiers.len()).map(|_| None).collect();
            {
                let mut t2 = T2Compiler::new(region, module);
                for i in 0..tiers.len() {
                    if tiers[i] != DispatchTier::T1 {
                        continue;
                    }
                    targets[i] = t2.compile_resume_target(i, &RESUME_CALLEE_SAVED).ok();
                }
            }

            let mut t1 = T1Compiler::new(region, module, profile);
            for i in 0..tiers.len() {
                if tiers[i] != DispatchTier::T1 {
                    continue;
                }
                let out = {
                    let funcs = module.functions.as_slice();
                    t1.compile_function_in(&funcs[i], profile, funcs, targets[i].as_ref())
                };
                if let Ok(o) = out {
                    // P4 deopt bridge: populate the per-trap `resume_addr`
                    // table for this fid from the audited resume entries the
                    // resumer emitted — a trap with a sound resume entry gets
                    // its walker's machine address, so any X86Codegen body
                    // compiled for this fid afterwards deopts into the
                    // resumer; every other trap is 0 = abort (safe default).
                    // (The T2 floor compiled in step 1 above keeps its abort
                    // stubs: its PEO frame layout is not the T1 recipe the
                    // walkers read, so a floor-frame deopt would misread.)
                    let fid = module.functions.as_slice()[i].id;
                    publish_resume_addrs(fid, &o.trap_table, &o.resume_addrs);
                    let func = &mut module.functions.as_mut_slice()[i];
                    func.body_t1 = Some(o.code);
                    func.trap_counts = o
                        .trap_table
                        .traps
                        .iter()
                        .map(|_| std::sync::atomic::AtomicU32::new(0))
                        .collect();
                    func.osr_counters = o
                        .osr_entries
                        .iter()
                        .map(|_| std::sync::atomic::AtomicU32::new(0))
                        .collect();
                    let t1_ptr = func
                        .body_t1
                        .as_mut()
                        .map(|c| c as *mut CompiledCode)
                        .unwrap_or(std::ptr::null_mut());
                    func.dispatch.store(t1_ptr, Ordering::Release);
                }
            }
        }

        // --- 3. T3 for stale PGO ---
        // The minimal-size tier is a bytecode stub that is not wired for execution
        // in this build, so a stale function dispatches to the T2 correctness floor
        // (Readme Part 12.2's "(or t2 in 2-tier)"). `dispatch` already names
        // `body_t2` from step 2, so a stale function needs no further work.

        Ok(())
    }

    // ---------------------------------------------------------------------------
    // Demotion latch (Readme Part 4.4)
    // ---------------------------------------------------------------------------

    /// Record one trap fire against a function (Readme Part 4.4's `++`).
    pub fn record_trap_fire(func: &Function, trap_id: TrapId) {
        let i = trap_id.0 as usize;
        if i < func.trap_counts.len() {
            func.trap_counts[i].fetch_add(1, Ordering::Relaxed);
        }
        func.fn_trap_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Whether a function's trap counters have crossed a demotion threshold.
    pub fn demotion_latched(func: &Function) -> bool {
        if func.fn_trap_total.load(Ordering::Relaxed) > FN_THRESHOLD {
            return true;
        }
        func.trap_counts
            .iter()
            .any(|c| c.load(Ordering::Relaxed) > TRAP_THRESHOLD)
    }

    /// Latch a function to its T2 body permanently (Readme Part 4.4).
    pub fn demote_to_t2(func: &mut Function) {
        if let Some(ref t2) = func.body_t2 {
            let t2_ptr = t2 as *const CompiledCode as *mut CompiledCode;
            func.dispatch.store(t2_ptr, Ordering::Release);
        }
    }

    /// The demotion latch check-and-swap (Readme Part 4.4).
    pub fn check_demotion_latch(func: &mut Function) -> bool {
        if demotion_latched(func) {
            demote_to_t2(func);
            true
        } else {
            false
        }
    }

    // ---------------------------------------------------------------------------
    // The deopt bridge — the T2/T0 resumer
    // ---------------------------------------------------------------------------

    /// The callee-saved registers a resume target and the frame it recovers from
    /// both push and pop.
    pub const RESUME_CALLEE_SAVED: [X86Reg; 5] = [
        X86Reg::Rbx,
        X86Reg::R12,
        X86Reg::R13,
        X86Reg::R14,
        X86Reg::R15,
    ];

    /// Where the rebuilt frame places a live value: the canonical home the T2
    /// resume point reads it from.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum CanonicalHome {
        Gpr(X86Reg),
        Xmm(XmmReg),
        Slot(i32),
        Imm(i64),
    }

    /// One step of a resume: where a value is read from in the failing frame, and
    /// where the rebuilt frame must put it.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct ResumeStep {
        pub vreg: VReg,
        pub source: ValueSource,
        pub dest: CanonicalHome,
    }

    /// One resumable trap: the id a failed guard arrives with, the pre-op T2
    /// point it resumes at, and the recipe that rebuilds the state that point
    /// expects.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ResumeEntry {
        pub trap_id: u32,
        pub resume_offset: usize,
        pub recipe: Vec<u8>,
        pub constants: Vec<i64>,
        pub steps: Vec<ResumeStep>,
    }

    /// Everything the resumer for one function needs.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ResumeTable {
        pub entries: Vec<ResumeEntry>,
        pub t2_base: usize,
        pub t2_frame_bytes: usize,
        pub callee_saved: Vec<X86Reg>,
    }

    impl ResumeTable {
        pub fn empty() -> Self {
            Self { entries: Vec::new(), t2_base: 0, t2_frame_bytes: 0, callee_saved: Vec::new() }
        }

        pub fn entry(&self, trap_id: u32) -> Option<&ResumeEntry> {
            self.entries.iter().find(|e| e.trap_id == trap_id)
        }

        pub fn is_empty(&self) -> bool {
            self.entries.is_empty()
        }
    }

    /// Build the resume table for one function.
    pub fn build_resume_table(
        original: &Function,
        inlined: &Function,
        inlined_any: bool,
        analysis: &Analysis<'_>,
        alloc: &AllocResult,
        traps: &TrapTable,
        t2: &T2ResumeInfo,
    ) -> ResumeTable {
        let empty = ResumeTable {
            entries: Vec::new(),
            t2_base: t2.code.entry_ptr() as usize,
            t2_frame_bytes: t2.frame_bytes,
            callee_saved: t2.callee_saved.clone(),
        };
        if inlined_any {
            return empty;
        }
        if !is_self_contained(inlined) {
            return empty;
        }
        let mut entries: Vec<ResumeEntry> = Vec::new();
        for entry in &traps.traps {
            if entry.id.0 >= i32::MAX as u32 {
                continue;
            }
            let bi = match analysis.block_index_of(entry.block) {
                Some(bi) => bi,
                None => continue,
            };
            let op = match inlined.blocks.as_slice().get(bi).and_then(|b| b.ops.as_slice().get(entry.op_index)) {
                Some(op) => op,
                None => continue,
            };
            if !is_guard_op(op) || guard_op_trap(op) != Some(entry.id) {
                continue;
            }
            if !target_checks_the_same(op) {
                continue;
            }
            let same = original
                .blocks
                .as_slice()
                .get(bi)
                .and_then(|b| b.ops.as_slice().get(entry.op_index))
                .map_or(false, |o| guard_op_trap(o) == Some(entry.id) && is_guard_op(o));
            if !same {
                continue;
            }
            let resume_offset = match t2.resume_offsets.get(&(bi, entry.op_index)) {
                Some(&off) => off,
                None => continue,
            };
            let recipe = resume_recipe(inlined, analysis, alloc, bi, entry.op_index);
            if recipe.bytes != entry.frame_recipe {
                continue;
            }
            let mut consts: HashMap<VReg, i64> = HashMap::new();
            for (i, c) in recipe.constants.iter().enumerate() {
                let mut seen = 0usize;
                for r in crate::ir::guards::parse_recipe(&recipe.bytes).into_iter().flatten() {
                    if r.kind == crate::ir::guards::KIND_CONST && r.b != crate::ir::guards::RECIPE_UNSOUND {
                        if seen == i {
                            consts.insert(r.vreg, *c);
                        }
                        seen += 1;
                    }
                }
            }
            let audit = crate::ir::guards::audit_recipe(
                &recipe.bytes,
                |v| alloc.home_of(gvreg_of(bi, v)).map(ValueSource::of),
                |v| consts.get(&v).copied(),
                |v| match t2.homes.get(&gvreg_of(bi, v)) {
                    Some(T2Home::Slot(off)) => Some(*off),
                    _ => None,
                },
            );
            if !audit.is_sound() {
                continue;
            }
            let t2_live = match t2.live_before.get(&(bi, entry.op_index)) {
                Some(l) => l,
                None => continue,
            };
            let mut want: Vec<GVReg> = recipe.live.clone();
            want.sort_unstable();
            want.dedup();
            let mut have: Vec<GVReg> = t2_live.clone();
            have.sort_unstable();
            have.dedup();
            if want != have {
                continue;
            }
            let mut steps = Vec::with_capacity(audit.records.len());
            let mut complete = true;
            for (r, src) in audit.records.iter().zip(audit.sources.iter()) {
                let (src, home) = match (src, t2.homes.get(&gvreg_of(bi, r.vreg))) {
                    (Some(s), Some(h)) => (*s, CanonicalHome::of(*h)),
                    _ => {
                        complete = false;
                        break;
                    }
                };
                steps.push(ResumeStep { vreg: r.vreg, source: src, dest: home });
            }
            if !complete {
                continue;
            }
            entries.push(ResumeEntry {
                trap_id: entry.id.0,
                resume_offset,
                recipe: recipe.bytes,
                constants: recipe.constants,
                steps,
            });
        }
        entries.sort_by_key(|e| e.trap_id);
        ResumeTable { entries, ..empty }
    }

    impl ValueSource {
        fn of(h: Home) -> Self {
            match h {
                Home::Gpr(r) => ValueSource::Gpr(r as u8),
                Home::Xmm(x) => ValueSource::Xmm(x.0),
                Home::Slot(off) => ValueSource::Slot(off),
            }
        }
    }

    impl CanonicalHome {
        fn of(h: T2Home) -> Self {
            match h {
                T2Home::Gpr(r) => CanonicalHome::Gpr(r),
                T2Home::Xmm(x) => CanonicalHome::Xmm(x),
                T2Home::Slot(off) => CanonicalHome::Slot(off),
                T2Home::Imm(v) => CanonicalHome::Imm(v),
            }
        }
    }

    fn target_checks_the_same(op: &Op) -> bool {
        match op {
            Op::GuardType { expected, .. } => matches!(
                expected,
                crate::ir::Type::ShapeObject(_) | crate::ir::Type::ArrayObject(_)
            ),
            _ => true,
        }
    }

    fn is_self_contained(func: &Function) -> bool {
        !func.blocks.as_slice().iter().any(|b| {
            b.ops.as_slice().iter().any(|o| {
                matches!(
                    o,
                    Op::Call { .. } | Op::TailCall { .. } | Op::FuncAddr { .. } | Op::GlobalBase
                )
            })
        })
    }

    fn is_guard_op(op: &Op) -> bool {
        matches!(
            op,
            Op::GuardType { .. }
                | Op::GuardShape { .. }
                | Op::GuardElemKind { .. }
                | Op::GuardBounds { .. }
                | Op::GuardNotNull { .. }
                | Op::GuardNotUndefined { .. }
        )
    }

    fn guard_op_trap(op: &Op) -> Option<TrapId> {
        match op {
            Op::GuardType { trap, .. }
            | Op::GuardShape { trap, .. }
            | Op::GuardElemKind { trap, .. }
            | Op::GuardBounds { trap, .. }
            | Op::GuardNotNull { trap, .. }
            | Op::GuardNotUndefined { trap, .. } => Some(*trap),
            _ => None,
        }
    }

    const RESUME_SCRATCH: X86Reg = X86Reg::Rax;

    pub fn resumer_entry_label(next_label: &mut u32) -> BId {
        let l = *next_label;
        *next_label += 1;
        label_block(l)
    }

    /// Populate the per-trap `resume_addr` table for `fid` in `ssa::braun`'s
    /// flat registry: every trap in `traps` whose id has a sound (audited)
    /// resume entry in `addrs` gets that walker's machine address, so the
    /// trap stubs of code compiled for this fid deopt into the resumer.
    /// Traps with no sound resume entry (addr == 0) are NOT updated — this
    /// preserves existing resume addresses from a previous T1 compilation,
    /// so that runtime recompiles without a T2 resume target do not clear
    /// the wired resumer. Use `publish_resume_addrs_force` for the T2 floor
    /// clearing which must explicitly set 0 = abort.
    pub fn publish_resume_addrs(fid: crate::ir::FId, traps: &TrapTable, addrs: &[(u32, usize)]) {
        for t in &traps.traps {
            if let Some(&(_, addr)) = addrs.iter().find(|(id, _)| *id == t.id.0) {
                if addr != 0 {
                    crate::ssa::braun::set_resume_addr(fid, t.id.0, addr);
                }
            }
        }
    }

    /// Force-populate the per-trap `resume_addr` table, explicitly setting
    /// `0` = abort for traps not present in `addrs`. This is used for the
    /// T2 correctness floor compilation, which must clear any stale resume
    /// addresses from a previous `compile_with_tiers` run so its stubs keep
    /// the abort body (the T2 floor's PEO frame layout differs from T1's).
    pub fn publish_resume_addrs_force(fid: crate::ir::FId, traps: &TrapTable, addrs: &[(u32, usize)]) {
        for t in &traps.traps {
            let addr = addrs
                .iter()
                .find(|(id, _)| *id == t.id.0)
                .map(|(_, a)| *a)
                .unwrap_or(0);
            crate::ssa::braun::set_resume_addr(fid, t.id.0, addr);
        }
    }

    /// Emit the resumer, returning `(trap_id, walker label)` per resume entry.
    ///
    /// The caller turns each label into a machine address once the buffer is
    /// mapped and publishes it with `ssa::braun::set_resume_addr`, so the
    /// X86Codegen-compiled bodies for the same function deopt into the same
    /// walker (0 = abort stays the default for anything never published).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_resumer(
        enc: &mut X86Encoder,
        table: &ResumeTable,
        failing_frame_bytes: usize,
        callee_saved: &[X86Reg],
        entry: BId,
        block_offsets: &mut HashMap<BId, usize>,
        next_label: &mut u32,
    ) -> Vec<(u32, BId)> {
        block_offsets.insert(entry, enc.current_offset());
        let mut walker_labels: Vec<BId> = Vec::with_capacity(table.entries.len());
        for e in &table.entries {
            enc.mov_ri(X86Reg::Rdi, e.trap_id as i64);
            let next = label_block(fresh(next_label));
            enc.cmp_ri(X86Reg::Rdi, e.trap_id as i32);
            enc.jcc(CondCode::NE, next);
            let walker = label_block(fresh(next_label));
            enc.jmp(walker);
            walker_labels.push(walker);
            block_offsets.insert(next, enc.current_offset());
        }
        enc.mov_ri(RESUME_SCRATCH, jx_trap_report as *const () as i64);
        enc.call_indirect(RESUME_SCRATCH);
        enc.mov_ri(RESUME_SCRATCH, 1);
        enc.exit_function(failing_frame_bytes, callee_saved);

        for (e, &walker) in table.entries.iter().zip(walker_labels.iter()) {
            block_offsets.insert(walker, enc.current_offset());
            emit_walker(enc, e, table.t2_frame_bytes, failing_frame_bytes, table.t2_base);
        }
        table
            .entries
            .iter()
            .map(|e| e.trap_id)
            .zip(walker_labels)
            .collect()
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Move {
        vreg: VReg,
        source: MoveSource,
        dest: MoveDest,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum MoveSource {
        Gpr(u8),
        Xmm(u8),
        Slot(i32),
        Const(i64),
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum MoveDest {
        Gpr(X86Reg),
        Xmm(XmmReg),
        Slot(i32),
    }

    impl Move {
        fn of(step: &ResumeStep) -> Option<Move> {
            let source = match step.source {
                ValueSource::Gpr(b) => MoveSource::Gpr(b),
                ValueSource::Xmm(x) => MoveSource::Xmm(x),
                ValueSource::Slot(off) => MoveSource::Slot(off),
                ValueSource::Const(c) => MoveSource::Const(c),
                ValueSource::InPlace => return None,
            };
            let dest = match step.dest {
                CanonicalHome::Gpr(r) => MoveDest::Gpr(r),
                CanonicalHome::Xmm(x) => MoveDest::Xmm(x),
                CanonicalHome::Slot(off) => MoveDest::Slot(off),
                CanonicalHome::Imm(_) => return None,
            };
            Some(Move { vreg: step.vreg, source, dest })
        }
    }

    fn emit_walker(
        enc: &mut X86Encoder,
        entry: &ResumeEntry,
        t2_frame_bytes: usize,
        failing_frame_bytes: usize,
        t2_base: usize,
    ) {
        let moves: Vec<Move> = entry.steps.iter().filter_map(Move::of).collect();
        let staged_bytes = 8 * moves.len();

        let stage_base = t2_frame_bytes.max(failing_frame_bytes) + staged_bytes;
        enc.lea(X86Reg::Rsp, X86Reg::Rbp, -(stage_base as i32));
        for (k, m) in moves.iter().enumerate() {
            match m.source {
                MoveSource::Gpr(b) => {
                    if let Some(reg) = X86Reg::from_phys_reg(PhysReg(b as u32)) {
                        if reg != X86Reg::Rax {
                            enc.mov_rr(X86Reg::Rax, reg);
                        }
                    }
                }
                MoveSource::Xmm(x) => enc.movq_gpr_from_xmm(X86Reg::Rax, XmmReg(x)),
                MoveSource::Slot(off) => enc.mov_rm(X86Reg::Rax, X86Reg::Rbp, off),
                MoveSource::Const(c) => enc.mov_ri(X86Reg::Rax, c),
            }
            enc.mov_mr(X86Reg::Rsp, 8 * k as i32, X86Reg::Rax);
        }

        for (k, m) in moves.iter().enumerate() {
            enc.mov_rm(X86Reg::Rax, X86Reg::Rsp, 8 * k as i32);
            match m.dest {
                MoveDest::Slot(off) => enc.mov_mr(X86Reg::Rbp, off, X86Reg::Rax),
                MoveDest::Gpr(r) => {
                    if r != X86Reg::Rax {
                        enc.mov_rr(r, X86Reg::Rax);
                    }
                }
                MoveDest::Xmm(x) => enc.movq_xmm_from_gpr(x, X86Reg::Rax),
            }
        }

        enc.lea(X86Reg::Rsp, X86Reg::Rbp, -(t2_frame_bytes as i32));
        enc.movabs_ri(X86Reg::Rax, t2_base as i64);
        enc.add_ri(X86Reg::Rax, entry.resume_offset as i64);
        enc.jmp_indirect(X86Reg::Rax);
    }

    fn fresh(next_label: &mut u32) -> u32 {
        let l = *next_label;
        *next_label += 1;
        l
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::region::ArenaVec;
        use crate::ssa::braun::{BraunBuilder, Op, VReg, FId};
        use crate::tiers::t1_speculative::clone_function;
        use crate::tiers::t1_speculative::T1Compiler as _T1C;

        fn i32_ty() -> crate::ir::Type {
            crate::ir::Type::I32 { range: None }
        }

        fn arith_function(region: &mut Region) -> Function {
            let mut b = BraunBuilder::new(region);
            b.start_function(FId(1), "f".into(), vec![("a".into(), i32_ty())]);
            let one = b.emit(Op::ConstInt { value: 1, ty: i32_ty() });
            let s = b.emit(Op::I32Add { left: VReg(0), right: one, ty: i32_ty() });
            b.return_(s);
            b.finish_function()
        }

        fn empty_module(region: &mut Region) -> Module {
            Module {
                globals: Vec::new(),
                shapes: Vec::new(),
                functions: ArenaVec::new(region),
                transitions: Default::default(),
                trap_table: Default::default(),
                gc_map: Default::default(),
                pic_tables: Vec::new(),
                pgo: None,
                perf_map: Default::default(),
            }
        }

        fn identity_function(region: &mut Region) -> Function {
            let mut b = BraunBuilder::new(region);
            b.start_function(FId(1), "f".into(), vec![("x".into(), crate::ir::Type::JxValue)]);
            b.emit(Op::GuardNotNull {
                value: VReg(0),
                trap: crate::ssa::braun::TrapId(0),
            });
            b.return_(VReg(0));
            b.finish_function()
        }

        fn two_live_values(region: &mut Region) -> Function {
            let mut b = BraunBuilder::new(region);
            b.start_function(
                FId(1),
                "f".into(),
                vec![("a".into(), crate::ir::Type::JxValue), ("b".into(), i32_ty())],
            );
            b.emit(Op::GuardNotNull {
                value: VReg(0),
                trap: crate::ssa::braun::TrapId(0),
            });
            let s = b.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: i32_ty() });
            b.return_(s);
            b.finish_function()
        }

        fn compile_with_resume_target(
            region: &mut Region,
            module: &mut Module,
            i: usize,
        ) -> (T2ResumeInfo, crate::tiers::t1_speculative::T1Output) {
            let t2 = {
                let mut t2c = T2Compiler::new(region, module);
                t2c.compile_resume_target(i, &RESUME_CALLEE_SAVED)
                    .expect("t2 resume target")
            };
            let out = {
                let mut t1 = T1Compiler::new(region, module, None);
                let funcs = module.functions.as_slice();
                t1.compile_function_in(&funcs[i], None, funcs, Some(&t2))
                    .expect("t1 compile")
            };
            (t2, out)
        }

        /// `identity_function` with a distinctive fid: the resume-address
        /// registry is process-global, so this test must not share an fid with
        /// any other test's function.
        fn identity_function_fid(region: &mut Region, fid: FId) -> Function {
            let mut b = BraunBuilder::new(region);
            b.start_function(fid, "f".into(), vec![("x".into(), crate::ir::Type::JxValue)]);
            b.emit(Op::GuardNotNull {
                value: VReg(0),
                trap: crate::ssa::braun::TrapId(0),
            });
            b.return_(VReg(0));
            b.finish_function()
        }

        #[test]
        fn emitting_the_resumer_publishes_resume_addrs_and_the_trap_table() {
            let mut region = Region::new();
            let f = identity_function_fid(&mut region, FId(0x6801));
            let mut module = empty_module(&mut region);
            module.functions.push(clone_function(&f, &mut region));

            let (_t2, out) = compile_with_resume_target(&mut region, &mut module, 0);
            assert!(!out.resume.is_empty(), "the guard is resumable");

            // The resumer's walker address is published in the flat
            // per-function table, and the trap table is installed — what an
            // X86Codegen body compiled for the same fid reads when it lays out
            // its trap stubs.
            let addr = crate::ssa::braun::resume_addr_of(FId(0x6801), 0);
            assert!(addr != 0, "the walker's machine address is published");
            assert!(
                crate::ssa::braun::function_trap_table(FId(0x6801)).is_some(),
                "the trap table carrying the frame recipes is installed"
            );

            // An X86Codegen body compiled for the same fid *after* the resumer
            // was emitted picks the address up: its stub for trap 0 carries the
            // walker address instead of the abort body. (The load-time floor in
            // `compile_with_tiers` is compiled before the T1 pass, so it keeps
            // the abort default — the walker rebuilds the failing frame per the
            // T1 frame recipe, and the floor's PEO layout is not T1's, so a
            // floor-frame deopt through it would misread the frame. Soundness
            // first: the abort trap stays until a floor-layout resume table
            // exists.)
            let mut cg_region = Region::new();
            let floor = crate::backend::x86_64::X86Codegen::new(
                &mut cg_region,
                &module.functions.as_slice()[0],
            )
            .compile();
            assert!(
                floor
                    .code()
                    .windows(8)
                    .any(|w| u64::from_le_bytes(w.try_into().unwrap()) == addr as u64),
                "a post-resumer X86Codegen stub carries the published walker address"
            );

            // The T1 body itself still deopts/resumes correctly through the
            // same walker (the pre-existing deopt-bridge behavior): a failed
            // guard traps cleanly, a passing guard answers on the fast path.
            crate::backend::x86_64::reset_trap();
            let bridged = unsafe { out.code.call_i64_arg(0) };
            assert_eq!(bridged, 1, "the undefined sentinel, as the abort path answers");
            assert_eq!(crate::backend::x86_64::last_trap(), Some(0));

            crate::backend::x86_64::reset_trap();
            let fast = unsafe { out.code.call_i64_arg(7) };
            assert_eq!(fast, 7, "the guard passes and the fast path answers");
            assert!(crate::backend::x86_64::last_trap().is_none());
        }

        /// `compile_with_tiers` populates the per-trap `resume_addr` table for
        /// the T1 bodies it installs: every trap with a sound (audited) resume
        /// entry gets its resumer walker's machine address, so X86Codegen
        /// bodies compiled for the same fid afterwards deopt into the resumer.
        #[test]
        fn compile_with_tiers_populates_the_per_trap_resume_table() {
            let mut region = Region::new();
            let fid = FId(0x6901);
            let f = identity_function_fid(&mut region, fid);
            let mut module = empty_module(&mut region);
            module.functions.push(clone_function(&f, &mut region));
            let mut profile = crate::ssa::braun::Profile::default();
            profile.call_counts = vec![0; fid.0 as usize + 1];
            profile.call_counts[fid.0 as usize] = 100;
            compile_with_tiers(&mut region, &mut module, Some(&profile))
                .expect("compile_with_tiers");

            // The wired trap's walker address is in the flat per-function
            // table, and the trap table carrying the frame recipes is
            // installed.
            let addr = crate::ssa::braun::resume_addr_of(fid, 0);
            assert!(addr != 0, "the walker's machine address is published");
            assert!(
                crate::ssa::braun::function_trap_table(fid).is_some(),
                "the trap table carrying the frame recipes is installed"
            );

            // An X86Codegen body compiled for the same fid *afterwards* picks
            // the address up: its stub for trap 0 carries the walker address.
            let mut cg_region = Region::new();
            let floor = crate::backend::x86_64::X86Codegen::new(
                &mut cg_region,
                &module.functions.as_slice()[0],
            )
            .compile();
            assert!(
                floor
                    .code()
                    .windows(8)
                    .any(|w| u64::from_le_bytes(w.try_into().unwrap()) == addr as u64),
                "a post-compile X86Codegen stub carries the published walker address"
            );

            // The installed T1 body deopts into the resumer cleanly on a
            // failed guard: the trap is recorded, never a signal; a passing
            // guard answers on the fast path.
            let body = dispatched_body(&module.functions.as_slice()[0]).expect("a dispatched body");
            assert!(
                std::ptr::eq(body, module.functions.as_slice()[0].body_t1.as_ref().unwrap()),
                "the dispatch pointer names the T1 body"
            );
            crate::backend::x86_64::reset_trap();
            let bridged = unsafe { body.call_i64_arg(0) };
            assert_eq!(bridged, 1, "the undefined sentinel, as the abort path answers");
            assert_eq!(crate::backend::x86_64::last_trap(), Some(0));
            crate::backend::x86_64::reset_trap();
            let fast = unsafe { body.call_i64_arg(7) };
            assert_eq!(fast, 7, "the guard passes and the fast path answers");
            assert!(crate::backend::x86_64::last_trap().is_none());
        }

        /// A T1 body whose guards have no sound resume entry (here: the
        /// function calls another, so it is not self-contained) keeps
        /// `resume_addr = 0` — the abort stub — even after `compile_with_tiers`
        /// installed the body: the safe default.
        #[test]
        fn compile_with_tiers_keeps_unsound_traps_at_abort() {
            let mut region = Region::new();
            let fid = FId(0x6902);
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(fid, "f".into(), vec![("x".into(), i32_ty())]);
            let fa = b.emit(Op::FuncAddr { fid: FId(0x6903) });
            let c = b.emit(Op::Call { callee: fa, args: vec![VReg(0)] });
            b.emit(Op::GuardNotNull {
                value: c,
                trap: crate::ssa::braun::TrapId(0),
            });
            b.return_(c);
            let f = b.finish_function();
            let mut gb = BraunBuilder::new(&mut region);
            gb.start_function(FId(0x6903), "g".into(), vec![("x".into(), i32_ty())]);
            let one = gb.emit(Op::ConstInt { value: 1, ty: i32_ty() });
            let s = gb.emit(Op::I32Add { left: VReg(0), right: one, ty: i32_ty() });
            gb.return_(s);
            let g = gb.finish_function();

            let mut module = empty_module(&mut region);
            module.functions.push(clone_function(&f, &mut region));
            module.functions.push(clone_function(&g, &mut region));
            let mut profile = crate::ssa::braun::Profile::default();
            profile.call_counts = vec![0; fid.0 as usize + 1];
            profile.call_counts[fid.0 as usize] = 100;
            compile_with_tiers(&mut region, &mut module, Some(&profile))
                .expect("compile_with_tiers");

            assert!(
                module.functions.as_slice()[0].body_t1.is_some(),
                "the T1 body is installed"
            );
            assert_eq!(
                crate::ssa::braun::resume_addr_of(fid, 0),
                0,
                "no sound resume entry: the trap keeps the abort stub"
            );
        }

        #[test]
        fn a_failed_guard_deopts_into_the_resume_target_and_traps_cleanly() {
            let mut region = Region::new();
            let f = identity_function(&mut region);
            let mut module = empty_module(&mut region);
            module.functions.push(clone_function(&f, &mut region));

            let (_t2, out) = compile_with_resume_target(&mut region, &mut module, 0);
            assert!(!out.resume.is_empty(), "the guard is resumable");

            crate::backend::x86_64::reset_trap();
            let bridged = unsafe { out.code.call_i64_arg(0) };
            assert_eq!(bridged, 1, "the undefined sentinel, as the abort path answers");
            assert_eq!(
                crate::backend::x86_64::last_trap(),
                Some(0),
                "the trap is recorded, never a signal"
            );

            crate::backend::x86_64::reset_trap();
            let fast = unsafe { out.code.call_i64_arg(7) };
            assert_eq!(fast, 7, "the guard passes and the fast path answers");
            assert!(crate::backend::x86_64::last_trap().is_none());
        }

        #[test]
        fn the_rebuilt_state_is_exactly_what_the_resume_point_reads() {
            let mut region = Region::new();
            let f = identity_function(&mut region);
            let mut module = empty_module(&mut region);
            module.functions.push(clone_function(&f, &mut region));

            let (mut t2, out) = compile_with_resume_target(&mut region, &mut module, 0);
            let ret = *t2
                .resume_offsets
                .get(&(0, 1))
                .expect("the return op has a machine point");
            t2.resume_offsets.insert((0, 0), ret);

            let bridged = {
                let mut t1 = T1Compiler::new(&mut region, &mut module, None);
                let funcs = module.functions.as_slice();
                t1.compile_function_in(&funcs[0], None, funcs, Some(&t2))
                    .expect("t1 compile")
            };
            assert!(!bridged.resume.is_empty(), "the entry survives the repointing");

            crate::backend::x86_64::reset_trap();
            let got = unsafe { bridged.code.call_i64_arg(0) };
            assert_eq!(got, 0, "the rebuilt canonical state is the argument itself");
            assert!(
                crate::backend::x86_64::last_trap().is_none(),
                "the resumed body ran to its return: the frame survived the rebuild"
            );

            crate::backend::x86_64::reset_trap();
            let got = unsafe { bridged.code.call_i64_arg(0xDEAD_BEEF) };
            assert_eq!(got, 0xDEAD_BEEF, "every bit of the value survives the move");
        }

        #[test]
        fn the_resume_entry_rebuilds_every_value_the_resume_point_needs() {
            let mut region = Region::new();
            let f = two_live_values(&mut region);
            let mut module = empty_module(&mut region);
            module.functions.push(clone_function(&f, &mut region));

            let (_t2, out) = compile_with_resume_target(&mut region, &mut module, 0);
            let table = &out.resume;
            let entry = table.entry(0).expect("the guard is resumable");
            let vregs: Vec<u32> = entry.steps.iter().map(|s| s.vreg.0).collect();
            assert_eq!(vregs, vec![0, 1], "every live value has a step");
            for step in &entry.steps {
                assert!(
                    matches!(
                        step.source,
                        ValueSource::Gpr(_) | ValueSource::Xmm(_) | ValueSource::Slot(_)
                    ),
                    "the source is a home, not a guess: {:?}",
                    step.source
                );
                assert!(
                    matches!(
                        step.dest,
                        CanonicalHome::Gpr(_) | CanonicalHome::Xmm(_) | CanonicalHome::Slot(_)
                    ),
                    "the destination is a canonical home: {:?}",
                    step.dest
                );
            }
            let trap = out
                .trap_table
                .traps
                .iter()
                .find(|t| t.id == crate::ssa::braun::TrapId(0))
                .expect("the guard's trap entry");
            assert_eq!(entry.recipe, trap.frame_recipe);
            assert_eq!(entry.recipe.len() % 3, 0, "3-byte records");
        }

        #[test]
        fn the_resume_table_refuses_a_guard_inside_an_inlined_region() {
            let mut region = Region::new();
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(FId(1), "f".into(), vec![("x".into(), i32_ty())]);
            let fa = b.emit(Op::FuncAddr { fid: FId(2) });
            let c = b.emit(Op::Call { callee: fa, args: vec![VReg(0)] });
            b.emit(Op::GuardNotNull {
                value: c,
                trap: crate::ssa::braun::TrapId(0),
            });
            b.return_(c);
            let f = b.finish_function();

            let mut gb = BraunBuilder::new(&mut region);
            gb.start_function(FId(2), "g".into(), vec![("x".into(), i32_ty())]);
            let one = gb.emit(Op::ConstInt { value: 1, ty: i32_ty() });
            let s = gb.emit(Op::I32Add { left: VReg(0), right: one, ty: i32_ty() });
            gb.return_(s);
            let g = gb.finish_function();

            let mut module = empty_module(&mut region);
            module.functions.push(clone_function(&f, &mut region));
            module.functions.push(clone_function(&g, &mut region));

            let (_t2, out) = compile_with_resume_target(&mut region, &mut module, 0);
            assert!(
                out.resume.is_empty(),
                "a guard inside an inlined region keeps aborting: its numbering no \
                 longer denotes the same point in the body it would resume into"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::interpreter::Interpreter;
    use crate::artifact::cache::ArtifactCache;
    use crate::artifact::selection::ProfileGuidedSelector;
    use std::path::PathBuf;

    fn create_test_cache() -> ArtifactCache {
        ArtifactCache::new(PathBuf::from("/tmp/test_cache_unified")).unwrap()
    }

    #[test]
    fn test_unified_dispatch_policy() {
        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        
        // Test BytecodeOnly policy
        let mut dispatcher = UnifiedDispatcher::with_policy(vm, cache, selector, DispatchPolicy::BytecodeOnly);
        assert_eq!(dispatcher.policy(), DispatchPolicy::BytecodeOnly);
        
        // Test NativePreferred policy
        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::with_policy(vm, cache, selector, DispatchPolicy::NativePreferred { fallback_to_bytecode: true });
        assert_eq!(dispatcher.policy(), DispatchPolicy::NativePreferred { fallback_to_bytecode: true });
        
        // Test Adaptive policy
        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::with_policy(vm, cache, selector, DispatchPolicy::Adaptive { recompilation_budget_ms: 50 });
        assert_eq!(dispatcher.policy(), DispatchPolicy::Adaptive { recompilation_budget_ms: 50 });
    }

    #[test]
    fn test_set_policy() {
        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::new(vm, cache, selector);
        
        dispatcher.set_policy(DispatchPolicy::BytecodeOnly);
        assert_eq!(dispatcher.policy(), DispatchPolicy::BytecodeOnly);
        
        dispatcher.set_policy(DispatchPolicy::NativePreferred { fallback_to_bytecode: false });
        assert_eq!(dispatcher.policy(), DispatchPolicy::NativePreferred { fallback_to_bytecode: false });
    }

    #[test]
    fn test_vm_dispatch_basic() {
        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::new(vm, cache, selector);
        
        // Test that VM dispatcher is accessible
        let _vm_dispatcher = dispatcher.vm_dispatcher();
        assert_eq!(_vm_dispatcher.queue_len(), 0);
    }

    #[test]
    fn test_metal_dispatch_native() {
        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::new(vm, cache, selector);
        
        // Test that Metal dispatcher is accessible
        let _metal_dispatcher = dispatcher.metal_dispatcher();
        assert!(!_metal_dispatcher.has_native_variant(1));
    }

    #[test]
    fn test_compilation_queue() {
        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::new(vm, cache, selector);
        
        dispatcher.vm_dispatcher().request_compilation(CompilationRequest {
            func_id: 1,
            priority: CompilationPriority::Normal,
            trigger: CompilationTrigger::HotCount,
        });
        
        assert_eq!(dispatcher.vm_dispatcher().queue_len(), 1);
    }

    #[test]
    fn test_invalidation() {
        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::new(vm, cache, selector);
        
        // Manually add a native function to test invalidation
        dispatcher.metal_dispatcher().insert_native_function(crate::backend::metal_dispatch::NativeFunction {
            func_id: 1,
            variant_hash: [0u8; 32],
            entry_point: 0x1000,
            frame_size: 64,
            unwind_info: None,
            target_features: crate::backend::metal_dispatch::default_target_features(),
            abi_sig: None,
        });
        dispatcher.metal_dispatcher().native_dispatch.register(1, 0x1000 as *mut u8);
        
        assert!(dispatcher.metal_dispatcher().has_native_variant(1));
        
        dispatcher.invalidate_native(1, InvalidationReason::AssumptionFailed);
        
        assert!(!dispatcher.metal_dispatcher().has_native_variant(1));
    }

    #[test]
    fn test_adaptive_recompilation_budget() {
        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::with_policy(
            vm, cache, selector,
            DispatchPolicy::Adaptive { recompilation_budget_ms: 100 }
        );

        // Check budget is set
        assert_eq!(dispatcher.metal_dispatcher().recompilation_budget(), 100);
        assert!(!dispatcher.metal_dispatcher().is_budget_exhausted());

        dispatcher.metal_dispatcher().record_recompilation_time(50);
        assert!(!dispatcher.metal_dispatcher().is_budget_exhausted());

        dispatcher.metal_dispatcher().record_recompilation_time(60);
        assert!(dispatcher.metal_dispatcher().is_budget_exhausted());

        dispatcher.metal_dispatcher().reset_recompilation_window();
        assert!(!dispatcher.metal_dispatcher().is_budget_exhausted());
    }

    // ------------------------------------------------------------------
    // Dynamic-tier hubs wired into the dispatcher.
    // ------------------------------------------------------------------

    /// A module with one non-allocating function carrying a real T2 body.
    fn module_with_t2(region: &mut Region) -> crate::ir::Module {
        use crate::region::ArenaVec;
        use crate::ssa::braun::BraunBuilder;
        use crate::ir::Op;
        let mut module = crate::ir::Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: ArenaVec::new(region),
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        let mut b = BraunBuilder::new(region);
        b.start_function(crate::ir::FId(1), "f".into(), vec![("a".into(), crate::ir::Type::I32 { range: None })]);
        let one = b.emit(Op::ConstInt { value: 1, ty: crate::ir::Type::I32 { range: None } });
        let s = b.emit(Op::I32Add { left: crate::ir::VReg(0), right: one, ty: crate::ir::Type::I32 { range: None } });
        b.return_(s);
        module.functions.push(b.finish_function());
        let code = crate::backend::x86_64::X86Codegen::new(region, &module.functions.as_slice()[0]).compile();
        let func = &mut module.functions.as_mut_slice()[0];
        func.body_t2 = Some(code);
        let ptr = func.body_t2.as_mut().map(|c| c as *mut crate::ir::CompiledCode).unwrap_or(std::ptr::null_mut());
        func.dispatch.store(ptr, std::sync::atomic::Ordering::Release);
        module
    }

    #[test]
    fn test_dispatcher_prototype_write_invalidates_ic_entries() {
        use crate::gc::generational::{GcConfig, GcHeap};
        use crate::ic::full_ic::IcKind;
        use crate::ir::ShapeId;

        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::new(vm, cache, selector);

        // A real prototype object allocated through the GC heap.
        let mut heap = GcHeap::new(GcConfig { nursery_size: 1 << 20, ..Default::default() });
        let proto = heap.allocate(16, 9, 0);
        assert!(!proto.is_null());
        let proto = proto as *mut u8;
        let guard = crate::backend::x86_64::object_guard_word(proto as *const u8).unwrap();

        let mut ics = IcManager::new();
        ics.get_or_create(IcKind::Load, 0).record(guard, crate::ir::FId(3), 0, vec![(ShapeId(9), 0)]);
        assert_eq!(ics.get_ic(0).unwrap().entry_count(), 1);

        // The write to the prototype object, through the dispatcher hub.
        let result = dispatcher.notify_prototype_write(proto, &mut ics).expect("a real object");
        assert_eq!(result.shape, ShapeId(9));
        assert_eq!(result.new_epoch, 1);
        assert_eq!(ics.get_ic(0).unwrap().entry_count(), 0, "the IC entry referencing the prototype is invalidated");
        assert_eq!(dispatcher.proto_invalidation.get_epoch(ShapeId(9)), 1);
    }

    #[test]
    fn test_dispatcher_prototype_write_also_retires_live_pic_tables() {
        use crate::gc::generational::{GcConfig, GcHeap};
        use crate::ir::{ElemKind, Op, ShapeId, Type, VReg, FId};
        use crate::region::{ArenaVec, Region};
        use crate::ssa::braun::BraunBuilder;
        use crate::tiers::t2_pic::{guard_word, T2Compiler};

        // One caller function → one leaked RuntimePic, which the compiler
        // registers globally when it drops (the post-compile_with_tiers
        // state).
        let mut region = Region::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "h".into(), vec![("a".into(), Type::I32 { range: None })]);
        let g = b.emit(Op::FuncAddr { fid: FId(2) });
        let r = b.emit(Op::Call { callee: g, args: vec![VReg(0)] });
        b.return_(r);
        let func = b.finish_function();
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
        module.functions.push(func);
        let table = {
            let mut t2 = T2Compiler::new(&mut region, &mut module);
            t2.compile_all().expect("compile_all");
            let t = t2.pic_table_mut(0).expect("one table");
            t.publish(guard_word(ShapeId(0x7B01), ElemKind::PackedSmi), 0xAAAA, 0);
            t.publish(guard_word(ShapeId(0x7B02), ElemKind::PackedSmi), 0xBBBB, 0);
            t2.into_pic_tables().pop().expect("one table")
        };

        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::new(vm, cache, selector);

        // A real prototype object carrying shape 0x7B01 in its header.
        let mut heap = GcHeap::new(GcConfig { nursery_size: 1 << 20, ..Default::default() });
        let proto = heap.allocate(16, 0x7B01, 0) as *mut u8;
        assert!(!proto.is_null());

        let mut ics = IcManager::new();
        let result = dispatcher.notify_prototype_write(proto, &mut ics).expect("a real object");
        assert_eq!(result.shape, ShapeId(0x7B01));

        // The dispatcher's write path reached the live tables too: the
        // prototype's slot is retired, the unrelated one still hits.
        let w_proto = guard_word(ShapeId(0x7B01), ElemKind::PackedSmi);
        let w_other = guard_word(ShapeId(0x7B02), ElemKind::PackedSmi);
        assert!(table.probe(w_proto).is_none(), "the live PIC slot for the mutated shape is retired");
        assert!(table.probe(w_other).is_some(), "the unrelated live slot survives");
    }

    #[test]
    fn test_dispatcher_hot_t0_function_recompiles_to_t1_bounded() {
        use std::sync::atomic::Ordering;

        let vm = Interpreter::new();
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = UnifiedDispatcher::new(vm, cache, selector);
        dispatcher.recompilation = RecompilationManager::new(RecompilationConfig {
            hot_threshold: 4,
            max_recompiles: 2,
            profile_window: 100_000,
            min_hotness: 0.0,
        });

        let mut region = Region::new();
        let mut module = module_with_t2(&mut region);
        let fid = crate::ir::FId(1);
        let t2_ptr = module.functions.as_slice()[0].dispatch.load(Ordering::Acquire);

        // Below threshold: nothing happens.
        for _ in 0..3 {
            assert!(!dispatcher.record_t0_execution(&mut region, &mut module, None, fid));
        }
        assert!(module.functions.as_slice()[0].body_t1.is_none());

        // Threshold trips: T1 body installed, dispatch swapped.
        assert!(dispatcher.record_t0_execution(&mut region, &mut module, None, fid));
        let func = &module.functions.as_slice()[0];
        assert!(func.body_t1.is_some());
        let t1_ptr = func.body_t1.as_ref().map(|c| c as *const crate::ir::CompiledCode as *mut crate::ir::CompiledCode).unwrap();
        assert_eq!(func.dispatch.load(Ordering::Acquire), t1_ptr);
        assert_eq!(unsafe { func.body_t1.as_ref().unwrap().call_i64_arg(41) }, 42);

        // Drift back to T0, exhaust the bound → pinned to T2, never again.
        // Each window needs a full hot_threshold (4) executions to fire.
        for _ in 0..3 {
            dispatcher.note_drifted_back_to_t0(fid);
            for _ in 0..4 {
                let _ = dispatcher.record_t0_execution(&mut region, &mut module, None, fid);
            }
            if dispatcher.recompilation.state_of(fid).unwrap().pinned_to_t2 {
                break;
            }
        }
        let state = dispatcher.recompilation.state_of(fid).unwrap();
        assert!(state.pinned_to_t2, "bounded: pinned to T2 after max_recompiles");
        assert!(state.t1_recompile_count.load(Ordering::Relaxed) <= 2);
        assert_eq!(module.functions.as_slice()[0].dispatch.load(Ordering::Acquire), t2_ptr);
        dispatcher.note_drifted_back_to_t0(fid);
        assert!(!dispatcher.record_t0_execution(&mut region, &mut module, None, fid), "no thrashing once pinned");
    }
}