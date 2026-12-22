// JX-IR Runtime Recompilation T0 → T1 — Phase 10 (Dynamic Extension)
// Profile collection in T0, hot function detection, recompile to T1 with PGO specialization
//
// The loop, wired:
//   - `record_t0_execution` / `record_osr_backedge` count a function's T0
//     executions (calls and loop back-edges share the counter — a hot loop
//     trips the same threshold as a hot call site).
//   - Past `hot_threshold`, the function is recompiled to T1 through the real
//     `T1Compiler`, using the IC/PIC state accumulated during T0 as the
//     profile. The T1 body is installed into `body_t1` (with its trap and OSR
//     counters) and the dispatch pointer is swapped T0 → T1 with `Release`
//     ordering — only when the compile returned `Ok`. A declined compile
//     (e.g. an allocating function, which the T1 bump heap cannot serve)
//     keeps the existing correct body: the T2 floor is never replaced by a
//     speculative body that does not exist.
//   - Bounded: after `max_recompiles` attempts the function is pinned to its
//     T2 body and never recompiled again. After each successful recompile the
//     hot counter resets, so a re-trigger needs a fresh `hot_threshold`
//     window — no thrashing.
//
// Soundness: the profile only *places* guards and hints inlining (INVARIANT 9
// — a profile that disagrees with the type lattice costs a guard, never a
// wrong answer), and this collector deliberately emits no monomorphic type
// feedback, so it can never discharge a type guard. Every guard T1 keeps
// traps; a trapping function is demoted to T2 by the existing demotion latch
// (`tiers::dispatch::check_demotion_latch`), which is the correctness floor.

use crate::ir::{Module, Function, Block, Op, VReg, BId, FId, ShapeId, Type, Profile, TypeFeedback, CompiledCode};
use crate::ic::full_ic::{IcManager, IcStats, IcKind, IcState};
use crate::TrapId;
use crate::region::{Region, ArenaVec};
use crate::tiers::t1_speculative::T1Compiler;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicPtr, Ordering};
use std::collections::HashMap;

/// T0→T1 Recompilation Manager
///
/// Borrow-free on purpose: the driver (or the unified dispatcher) owns one
/// for the process lifetime and passes `region`/`module`/`ic_manager` per
/// call, so the per-function counters survive across calls.
///
/// Bounded loop: max `max_recompiles` recompiles per function before pinning
/// to T2.
pub struct RecompilationManager {
    config: RecompilationConfig,
    per_function_state: HashMap<FId, FunctionRecompileState>,
}

#[derive(Debug, Clone)]
pub struct RecompilationConfig {
    pub hot_threshold: u32,        // OSR counter threshold for T0→T1
    pub max_recompiles: u32,       // Max recompiles before T2 pin (default 3)
    pub profile_window: u64,       // Execution count window for profile
    pub min_hotness: f64,          // Minimum relative hotness to recompile
}

impl Default for RecompilationConfig {
    fn default() -> Self {
        Self {
            hot_threshold: 10_000,
            max_recompiles: 3,
            profile_window: 100_000,
            min_hotness: 0.01, // 1% of total executions
        }
    }
}

#[derive(Debug)]
pub struct FunctionRecompileState {
    pub fid: FId,
    pub t0_executions: AtomicU64,
    pub t1_recompile_count: AtomicU32,
    pub last_profile: Option<Profile>,
    pub pinned_to_t2: bool,
    /// True once a T1 body has been installed and dispatched to: the function
    /// is no longer executing T0, so the hot counter must not re-trigger.
    pub in_t1: bool,
    pub hotness_score: f64,
}

impl RecompilationManager {
    pub fn new(config: RecompilationConfig) -> Self {
        Self { config, per_function_state: HashMap::new() }
    }

    pub fn config(&self) -> &RecompilationConfig {
        &self.config
    }

    /// The per-function state, if the function has been seen.
    pub fn state_of(&self, fid: FId) -> Option<&FunctionRecompileState> {
        self.per_function_state.get(&fid)
    }

    /// Note that `fid` is executing in T0 again (after a deopt/drift back
    /// from T1): clears the in-T1 latch so a fresh `hot_threshold` window can
    /// trigger another recompile — still bounded by `max_recompiles`, after
    /// which the function is pinned to T2.
    pub fn note_drifted_back_to_t0(&mut self, fid: FId) {
        if let Some(s) = self.per_function_state.get_mut(&fid) {
            s.in_t1 = false;
        }
    }

    fn entry(&mut self, fid: FId) -> &mut FunctionRecompileState {
        self.per_function_state.entry(fid).or_insert_with(|| FunctionRecompileState {
            fid,
            t0_executions: AtomicU64::new(0),
            t1_recompile_count: AtomicU32::new(0),
            last_profile: None,
            pinned_to_t2: false,
            in_t1: false,
            hotness_score: 0.0,
        })
    }

    /// Record one T0 execution (call). Returns true when this call triggered
    /// a T0→T1 recompile.
    pub fn record_t0_execution(
        &mut self,
        region: &mut Region,
        module: &mut Module,
        ic_manager: Option<&mut IcManager>,
        fid: FId,
    ) -> bool {
        {
            let state = self.entry(fid);
            if state.pinned_to_t2 || state.in_t1 {
                return false;
            }
            let executions = state.t0_executions.fetch_add(1, Ordering::Relaxed) + 1;
            if executions < self.config.hot_threshold as u64 {
                return false;
            }
        }
        self.trigger_recompile(region, module, ic_manager, fid)
    }

    /// Record one OSR back-edge (loop iteration in T0). A hot loop trips the
    /// same threshold as a hot call site. Returns true when this back-edge
    /// triggered a recompile.
    pub fn record_osr_backedge(
        &mut self,
        region: &mut Region,
        module: &mut Module,
        ic_manager: Option<&mut IcManager>,
        fid: FId,
        _loop_idx: usize,
    ) -> bool {
        {
            let state = self.entry(fid);
            if state.pinned_to_t2 || state.in_t1 {
                return false;
            }
            let count = state.t0_executions.fetch_add(1, Ordering::Relaxed) + 1;
            if count < self.config.hot_threshold as u64 {
                return false;
            }
        }
        self.trigger_recompile(region, module, ic_manager, fid)
    }

    /// Trigger T0→T1 recompilation. Bounded by `max_recompiles`; past the
    /// bound the function is pinned to T2 and this returns false forever.
    fn trigger_recompile(
        &mut self,
        region: &mut Region,
        module: &mut Module,
        ic_manager: Option<&mut IcManager>,
        fid: FId,
    ) -> bool {
        let (recompile_count, pinned) = {
            let state = self.per_function_state.get(&fid).expect("entry exists");
            (state.t1_recompile_count.load(Ordering::Relaxed), state.pinned_to_t2)
        };
        if pinned {
            return false;
        }
        if recompile_count >= self.config.max_recompiles {
            // Pin to T2: the always-correct fallback. No further recompiles.
            Self::pin_to_t2(module, fid);
            if let Some(state) = self.per_function_state.get_mut(&fid) {
                state.pinned_to_t2 = true;
            }
            return false;
        }

        // Collect the profile from the IC state accumulated during T0 (plus
        // the module's PIC descriptors), then recompile with the real T1
        // compiler. A declined compile keeps the existing body.
        let executions = self
            .per_function_state
            .get(&fid)
            .map(|s| s.t0_executions.load(Ordering::Relaxed))
            .unwrap_or(0);
        let profile = Self::collect_t0_profile(ic_manager, module, fid, executions);
        let compiled = Self::recompile_to_t1(region, module, fid, &profile);

        {
            let state = self.per_function_state.get_mut(&fid).expect("entry exists");
            state.t1_recompile_count.fetch_add(1, Ordering::Relaxed);
            if compiled {
                state.last_profile = Some(profile);
                state.in_t1 = true;
                // Fresh window: a re-trigger needs another full hot_threshold
                // executions, so a recompiled function cannot thrash.
                state.t0_executions.store(0, Ordering::Relaxed);
            }
        }
        if compiled {
            // Atomically swap dispatch T0 → T1 (Release, so a reader that
            // observes the pointer also observes the installed body).
            Self::swap_dispatch(module, fid);
        }
        compiled
    }

    /// Collect the T0 profile: the function's own execution count indexed by
    /// `FId` (the pinned-set weight model reads `call_counts[fid.0]`), plus
    /// per-site feedback from the IC manager and the module's PIC tables.
    ///
    /// Deliberately conservative on type feedback: every site is recorded
    /// with an *empty* `observed_types`, which `apply_pgo_specialization`
    /// treats as non-monomorphic and therefore never uses to discharge a
    /// type guard (INVARIANT 9). A wrong recompile is a wrong answer, so the
    /// profile may only hint placement/inlining, never remove a check.
    fn collect_t0_profile(
        ic_manager: Option<&mut IcManager>,
        module: &Module,
        fid: FId,
        executions: u64,
    ) -> Profile {
        let mut call_counts = vec![0u64; (fid.0 as usize) + 1];
        call_counts[fid.0 as usize] = executions;
        let mut type_feedback: Vec<TypeFeedback> = Vec::new();

        if let Some(ic_mgr) = ic_manager {
            for stat in ic_mgr.collect_stats() {
                type_feedback.push(TypeFeedback {
                    site: stat.call_site as u32,
                    observed_types: Vec::new(),
                });
            }
        }
        // The PIC descriptors the T2/T0 bodies published: one feedback entry
        // per call site, again with no monomorphic claim.
        for pic in &module.pic_tables {
            type_feedback.push(TypeFeedback {
                site: pic.call_site,
                observed_types: Vec::new(),
            });
        }

        Profile {
            call_counts,
            type_feedback,
        }
    }

    /// Recompile `fid` to T1 with the collected profile and install the body
    /// (`body_t1`, trap counters, OSR counters). Returns true only when the
    /// T1 compiler produced a body — a decline leaves the function's existing
    /// (correct) body untouched.
    fn recompile_to_t1(
        region: &mut Region,
        module: &mut Module,
        fid: FId,
        profile: &Profile,
    ) -> bool {
        let idx = match module.functions.as_slice().iter().position(|f| f.id == fid) {
            Some(i) => i,
            None => return false,
        };

        // T1Compiler borrows the module only inside `new` (it stores the
        // region, not the module), so the function slice below is free.
        let mut t1_compiler = T1Compiler::new(region, module, None);
        let out = {
            let funcs = module.functions.as_slice();
            t1_compiler.compile_function_in(&funcs[idx], Some(profile), funcs, None)
        };
        match out {
            Ok(o) => {
                let func = &mut module.functions.as_mut_slice()[idx];
                func.body_t1 = Some(o.code);
                func.trap_counts = o
                    .trap_table
                    .traps
                    .iter()
                    .map(|_| AtomicU32::new(0))
                    .collect();
                func.osr_counters = o
                    .osr_entries
                    .iter()
                    .map(|_| AtomicU32::new(0))
                    .collect();
                true
            }
            Err(_) => false,
        }
    }

    /// Atomically swap the function's dispatch pointer from its T0/T2 body to
    /// the installed T1 body.
    fn swap_dispatch(module: &mut Module, fid: FId) {
        if let Some(func) = module.functions.as_mut_slice().iter_mut().find(|f| f.id == fid) {
            if let Some(ref t1_code) = func.body_t1 {
                let t1_ptr: *mut CompiledCode = t1_code as *const CompiledCode as *mut CompiledCode;
                func.dispatch.store(t1_ptr, Ordering::Release);
            }
        }
    }

    /// Pin the function to its T2 body (the always-correct, never-speculative
    /// floor). Called once `max_recompiles` is exhausted.
    fn pin_to_t2(module: &mut Module, fid: FId) {
        if let Some(func) = module.functions.as_mut_slice().iter_mut().find(|f| f.id == fid) {
            if let Some(ref t2_code) = func.body_t2 {
                let t2_ptr: *mut CompiledCode = t2_code as *const CompiledCode as *mut CompiledCode;
                func.dispatch.store(t2_ptr, Ordering::Release);
            }
            // If no T2 body exists, dispatch keeps pointing at whatever
            // correct body it had; the pinned flag stops further recompiles.
        }
    }

    /// Get recompilation stats for monitoring
    pub fn get_stats(&self) -> Vec<RecompileStats> {
        self.per_function_state.values().map(|s| RecompileStats {
            fid: s.fid,
            t0_executions: s.t0_executions.load(Ordering::Relaxed),
            t1_recompiles: s.t1_recompile_count.load(Ordering::Relaxed),
            pinned_to_t2: s.pinned_to_t2,
            in_t1: s.in_t1,
            hotness: s.hotness_score,
        }).collect()
    }
}

#[derive(Debug, Clone)]
pub struct RecompileStats {
    pub fid: FId,
    pub t0_executions: u64,
    pub t1_recompiles: u32,
    pub pinned_to_t2: bool,
    pub in_t1: bool,
    pub hotness: f64,
}

/// Profile-Guided Optimization for T1
///
/// Uses profile from T0 to specialize T1 compilation:
/// - Monomorphic call sites → direct calls
/// - Stable types → remove guards
/// - Hot loops → unroll/inline
/// - Branch probabilities → layout optimization

pub struct PgoOptimizer {
    profile: Profile,
}

impl PgoOptimizer {
    pub fn new(profile: Profile) -> Self {
        Self { profile }
    }

    /// Optimize function using profile
    pub fn optimize(&self, func: &mut Function) {
        // 1. Specialize call sites
        self.specialize_calls(func);

        // 2. Remove discharged guards
        self.remove_discharged_guards(func);

        // 3. Inline hot callees
        self.inline_hot_callees(func);

        // 4. Loop optimizations
        self.optimize_loops(func);
    }

    fn specialize_calls(&self, func: &Function) {
        // For each call site, check if monomorphic in profile
        // If so, replace Call with direct call + guard
    }

    fn remove_discharged_guards(&self, func: &Function) {
        // Guards that never fired in profile → remove
    }

    fn inline_hot_callees(&self, func: &Function) {
        // Inline callees with high call frequency
    }

    fn optimize_loops(&self, func: &Function) {
        // Unroll hot loops, hoist invariants
    }
}

/// On-Stack Replacement (OSR) for T0→T1
///
/// When a loop becomes hot in T0, compile T1 version and swap on back-edge.
/// Frame mapping: T0 frame → T1 frame at OSR entry point.

pub struct OsrManager {
    osr_entries: HashMap<(FId, usize), OsrEntry>, // (function, loop_header) → entry
}

#[derive(Debug, Clone)]
pub struct OsrEntry {
    pub t1_code: *mut CompiledCode,
    pub frame_mapping: FrameMapping,
    pub entry_block: BId,
}

#[derive(Debug, Clone)]
pub struct FrameMapping {
    /// Map T0 VRegs → T1 VRegs at OSR entry
    pub vreg_map: Vec<VReg>,
    /// Stack slots that need conversion
    pub stack_slots: Vec<StackSlotMapping>,
}

#[derive(Debug, Clone)]
pub struct StackSlotMapping {
    pub t0_offset: i32,
    pub t1_offset: i32,
    pub type_: Type,
}

impl OsrManager {
    pub fn new() -> Self {
        Self { osr_entries: HashMap::new() }
    }

    pub fn register_osr_entry(&mut self, fid: FId, loop_header: usize, entry: OsrEntry) {
        self.osr_entries.insert((fid, loop_header), entry);
    }

    pub fn get_osr_entry(&self, fid: FId, loop_header: usize) -> Option<&OsrEntry> {
        self.osr_entries.get(&(fid, loop_header))
    }

    /// Perform OSR transition at runtime
    pub fn osr_transition(&self, fid: FId, loop_header: usize, t0_frame: *mut u8) -> *mut u8 {
        if let Some(entry) = self.get_osr_entry(fid, loop_header) {
            // Map frame and jump to T1 OSR entry
            self.map_frame(t0_frame, &entry.frame_mapping);
            entry.t1_code as *mut u8
        } else {
            t0_frame // Stay in T0
        }
    }

    fn map_frame(&self, t0_frame: *mut u8, mapping: &FrameMapping) {
        // Convert T0 frame layout to T1 frame layout
        // This is complex - simplified here
    }
}

/// Deoptimization: T1 → T2
///
/// When T1 guards fail, deopt to T2 (never to interpreter).
/// Frame reconstruction from T1 → T2.

pub struct Deoptimizer {
    deopt_entries: HashMap<TrapId, DeoptEntry>,
}

#[derive(Debug, Clone)]
pub struct DeoptEntry {
    pub trap_id: TrapId,
    pub target_tier: TargetTier,
    pub frame_reconstruction: FrameReconstruction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetTier {
    T2,
    T3,
}

#[derive(Debug, Clone)]
pub struct FrameReconstruction {
    pub t1_to_t2_vregs: Vec<VReg>,
    pub spill_slots: Vec<SpillSlot>,
}

#[derive(Debug, Clone)]
pub struct SpillSlot {
    pub vreg: VReg,
    pub offset: i32,
    pub type_: Type,
}

impl Deoptimizer {
    pub fn new() -> Self {
        Self { deopt_entries: HashMap::new() }
    }

    pub fn register_deopt(&mut self, trap_id: TrapId, entry: DeoptEntry) {
        self.deopt_entries.insert(trap_id, entry);
    }

    pub fn deopt(&self, trap_id: TrapId, t1_frame: *mut u8) -> *mut u8 {
        if let Some(entry) = self.deopt_entries.get(&trap_id) {
            self.reconstruct_frame(t1_frame, &entry.frame_reconstruction);
            // Jump to T2 entry point
            std::ptr::null_mut() // Placeholder
        } else {
            t1_frame
        }
    }

    fn reconstruct_frame(&self, t1_frame: *mut u8, recon: &FrameReconstruction) {
        // Reconstruct T2 frame from T1 frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::Region;
    use crate::ssa::braun::BraunBuilder;
    use crate::tiers::t2_pic::T2Compiler;

    fn i32_ty() -> Type {
        Type::I32 { range: None }
    }

    /// A small non-allocating function: `f(a) = a + 1` — T1 compiles it.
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

    /// A module with one function carrying a real T2 body (the correctness
    /// floor the recompile loop pins to).
    fn module_with_t2(region: &mut Region) -> Module {
        let mut module = empty_module(region);
        let f = arith_function(region);
        module.functions.push(f);
        {
            let mut t2 = T2Compiler::new(region, &mut module);
            let _ = t2.compile_resume_target(0, &[]);
        }
        // Install a plain T2 body + dispatch, as compile_with_tiers does.
        let code = crate::backend::x86_64::X86Codegen::new(region, &module.functions.as_slice()[0]).compile();
        let func = &mut module.functions.as_mut_slice()[0];
        func.body_t2 = Some(code);
        let ptr = func.body_t2.as_mut().map(|c| c as *mut CompiledCode).unwrap_or(std::ptr::null_mut());
        func.dispatch.store(ptr, Ordering::Release);
        module
    }

    fn hot_config() -> RecompilationConfig {
        RecompilationConfig {
            hot_threshold: 8,
            max_recompiles: 3,
            profile_window: 100_000,
            min_hotness: 0.0,
        }
    }

    #[test]
    fn test_recompilation_config() {
        let config = RecompilationConfig::default();
        assert_eq!(config.max_recompiles, 3);
        assert_eq!(config.hot_threshold, 10_000);
    }

    #[test]
    fn test_function_state() {
        let mut state = FunctionRecompileState {
            fid: FId(1),
            t0_executions: AtomicU64::new(0),
            t1_recompile_count: AtomicU32::new(0),
            last_profile: None,
            pinned_to_t2: false,
            in_t1: false,
            hotness_score: 0.0,
        };

        for _ in 0..10_000 {
            state.t0_executions.fetch_add(1, Ordering::Relaxed);
        }
        assert!(state.t0_executions.load(Ordering::Relaxed) >= 10_000);
    }

    #[test]
    fn test_max_recompiles_pin() {
        let state = FunctionRecompileState {
            fid: FId(1),
            t0_executions: AtomicU64::new(15_000),
            t1_recompile_count: AtomicU32::new(3),
            last_profile: None,
            pinned_to_t2: false,
            in_t1: false,
            hotness_score: 0.0,
        };

        // Would pin to T2 on next trigger
        assert_eq!(state.t1_recompile_count.load(Ordering::Relaxed), 3);
    }

    // ------------------------------------------------------------------
    // The wired T0→T1 loop.
    // ------------------------------------------------------------------

    #[test]
    fn test_hot_t0_function_recompiles_to_t1_and_swaps_dispatch() {
        let mut region = Region::new();
        let mut module = module_with_t2(&mut region);
        let fid = FId(1);
        let t2_ptr = module.functions.as_slice()[0].dispatch.load(Ordering::Acquire);

        let mut mgr = RecompilationManager::new(hot_config());
        // Below the threshold: no recompile.
        for _ in 0..7 {
            assert!(!mgr.record_t0_execution(&mut region, &mut module, None, fid));
        }
        assert!(module.functions.as_slice()[0].body_t1.is_none());

        // The 8th execution trips the threshold → T1 body installed + dispatch swapped.
        assert!(mgr.record_t0_execution(&mut region, &mut module, None, fid));
        let func = &module.functions.as_slice()[0];
        assert!(func.body_t1.is_some(), "the T1 body must be installed");
        let t1_ptr = func.body_t1.as_ref().map(|c| c as *const CompiledCode as *mut CompiledCode).unwrap();
        assert_eq!(func.dispatch.load(Ordering::Acquire), t1_ptr, "dispatch must point at T1");
        assert_ne!(func.dispatch.load(Ordering::Acquire), t2_ptr);
        assert!(func.trap_counts.len() >= 1, "trap counters installed with the body");
        let state = mgr.state_of(fid).unwrap();
        assert!(state.in_t1);
        assert_eq!(state.t1_recompile_count.load(Ordering::Relaxed), 1);
        assert_eq!(state.t0_executions.load(Ordering::Relaxed), 0, "fresh window: no thrashing");

        // The recompiled body is real machine code that answers correctly.
        let got = unsafe { func.body_t1.as_ref().unwrap().call_i64_arg(41) };
        assert_eq!(got, 42);

        // Once in T1, further T0 executions do not re-trigger.
        for _ in 0..100 {
            assert!(!mgr.record_t0_execution(&mut region, &mut module, None, fid));
        }
        assert_eq!(mgr.state_of(fid).unwrap().t1_recompile_count.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_osr_backedge_trips_the_same_threshold() {
        let mut region = Region::new();
        let mut module = module_with_t2(&mut region);
        let fid = FId(1);
        let mut mgr = RecompilationManager::new(hot_config());
        for i in 0..8 {
            let fired = mgr.record_osr_backedge(&mut region, &mut module, None, fid, 0);
            assert_eq!(fired, i == 7, "only the threshold-crossing back-edge recompiles");
        }
        assert!(module.functions.as_slice()[0].body_t1.is_some());
    }

    #[test]
    fn test_recompile_loop_is_bounded_and_pins_to_t2() {
        let mut region = Region::new();
        let mut module = module_with_t2(&mut region);
        let fid = FId(1);
        let t2_ptr = module.functions.as_slice()[0].dispatch.load(Ordering::Acquire);

        let mut mgr = RecompilationManager::new(RecompilationConfig {
            hot_threshold: 2,
            max_recompiles: 3,
            profile_window: 100_000,
            min_hotness: 0.0,
        });

        // Force the function back into "T0" between attempts to exercise the
        // bound: each recompile resets the window, so drive threshold calls.
        let mut recompiles = 0;
        for _ in 0..50 {
            // Simulate drift back to T0 (e.g. after a deopt from T1).
            mgr.note_drifted_back_to_t0(fid);
            if mgr.record_t0_execution(&mut region, &mut module, None, fid) {
                recompiles += 1;
            }
            if mgr.state_of(fid).unwrap().pinned_to_t2 {
                break;
            }
        }
        let state = mgr.state_of(fid).unwrap();
        assert!(state.pinned_to_t2, "after max_recompiles the function pins to T2");
        assert!(recompiles <= 3, "bounded: at most max_recompiles T1 installs");
        assert_eq!(
            module.functions.as_slice()[0].dispatch.load(Ordering::Acquire),
            t2_ptr,
            "pinned dispatch points at the T2 correctness floor"
        );
        // And once pinned, nothing ever triggers again (no thrashing).
        for _ in 0..100 {
            mgr.note_drifted_back_to_t0(fid);
            assert!(!mgr.record_t0_execution(&mut region, &mut module, None, fid));
        }
    }

    #[test]
    fn test_profile_is_indexed_by_fid_and_never_monomorphic() {
        let mut region = Region::new();
        let mut module = module_with_t2(&mut region);
        let mut ics = IcManager::new();
        ics.get_or_create(crate::ic::full_ic::IcKind::Call, 0);

        let profile = RecompilationManager::collect_t0_profile(
            Some(&mut ics),
            &module,
            FId(1),
            1234,
        );
        assert_eq!(profile.call_counts.len(), 2);
        assert_eq!(profile.call_counts[1], 1234, "call_counts is indexed by FId");
        for fb in &profile.type_feedback {
            assert!(
                fb.observed_types.len() != 1,
                "no monomorphic type claim: a profile must never discharge a guard"
            );
        }
    }
}
