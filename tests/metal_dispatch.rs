//! The Metal dispatcher's unit-cache write path, narrowed by the corpus plan.
//!
//! `ArtifactCache::put_with_selection` landed with no production caller: the
//! whole-program put it narrows is not the write a JX-Metal build makes. What
//! a Metal build makes is one native unit per compiled function, recorded
//! per-unit — and that write had no way to ask the corpus which of those
//! units are worth paying for.
//!
//! This suite pins the bridge, and the properties that make it safe to have:
//!
//!   1. **A profile narrows what ships, never what runs.** With
//!      `JX_SELECTION_PROFILE` naming a corpus, only the units the plan
//!      chooses are recorded in the artifact cache. Every other compiled
//!      unit is still installed, registered and executing natively — it is
//!      simply not paid for twice.
//!   2. **Off by default, byte for byte.** With no profile in force the
//!      dispatcher writes nothing it did not write before: the units are
//!      compiled, installed and run exactly as they always were.
//!   3. **The budget is the corpus's, and it is honoured.** The plan ranks
//!      the pending units by what the corpus paid for and stops at the
//!      code-size budget, so `bytes_written <= budget` holds by
//!      construction rather than by luck.
//!   4. **A malformed profile fails closed.** A profile that cannot be read
//!      or parsed refuses the whole write by name and installs nothing —
//!      never a silent fallback to shipping everything, or to shipping none.
//!   5. **A profile is a cost hint, never a proof.** Nothing here admits a
//!      unit, weakens a check or reaches the verifier: the units that do
//!      ship go through the cache's own admission chain unchanged, and a
//!      fresh cache on the same root finds and re-validates them.
//!   6. **Deterministic.** The same units and the same profile produce the
//!      same plan, the same writes and the same counts, whatever order the
//!      units were compiled in.
//!
//! Feature-gated on `llvm-backend`: without it there is no native image to
//! compile, record or narrow.
#![cfg(feature = "llvm-backend")]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use jx_ir::artifact::cache::metrics::CacheMetrics;
use jx_ir::artifact::cache::{ArtifactCache, SELECTION_BUDGET_SHARE};
use jx_ir::artifact::selection::{
    self as selection, ProfileGuidedSelector, SELECTION_MIN_HITS_ENV, SELECTION_PROFILE_ENV,
};
use jx_ir::backend::metal_dispatch::{
    backend_by_name, backend_from_flag, backend_label, cranelift_backend_enabled, MetalDispatcher,
    NativeBackend, UnitCacheFlush,
};
use jx_ir::backend::mssa::{BinOp, ConstImm, MType, PcssaFunctionView, PcssaInst, PcssaOp};
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, InstId, ParamId, ValueId};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::reference::interpreter::Value;

/// The three functions most tests compile, and the one answer each returns
/// for the argument 40 — so "the skipped unit still runs natively" is a
/// number, not a hope.
const FUNCS: [u32; 3] = [11, 12, 13];

/// `f(40)` for each of [`FUNCS`], in order: the chain each view builds.
const ANSWERS: [i32; 3] = [125, 204, 62];

/// The default 1 GiB cache a caller that does not say otherwise gets.
const DEFAULT_CACHE_BYTES: u64 = 1_073_741_824;

/// Scratch space for this suite, under the directory this round owns.
fn scratch(tag: &str) -> PathBuf {
    let dir = PathBuf::from("/tmp/opencode/metal-seladopt/tests").join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `JX_SELECTION_*` is process-global and this suite is parallel, so every
/// test that touches it — and every test that compiles a unit, because a
/// compile reads the variable — holds this lock for its duration.
static SELECTION_ENV: Mutex<()> = Mutex::new(());

/// `JX_BACKEND` is process-global too, and `MetalDispatcher::new` reads it.
///
/// A test exercising the second backend must not change what any other test
/// in this process compiles with, so every mutation of the variable — and
/// every construction of a dispatcher, which reads it — happens under this
/// lock.
static BACKEND_ENV: Mutex<()> = Mutex::new(());

/// Save `JX_BACKEND`, set it to `name` (or clear it), and restore on `Drop`.
struct BackendEnv {
    _guard: MutexGuard<'static, ()>,
    old: Option<std::ffi::OsString>,
}

impl BackendEnv {
    /// Take `JX_BACKEND` over, setting it to `name` or clearing it.
    ///
    /// The lock is taken *first*: a test that published its choice before
    /// holding the lock would let another test's dispatcher be built in the
    /// window in between, which is exactly the cross-test contamination this
    /// guard exists to prevent.
    fn acquire(name: Option<&str>) -> Self {
        let guard = BACKEND_ENV.lock().unwrap_or_else(|p| p.into_inner());
        let old = std::env::var_os("JX_BACKEND");
        match name {
            Some(n) => std::env::set_var("JX_BACKEND", n),
            None => std::env::remove_var("JX_BACKEND"),
        }
        BackendEnv {
            _guard: guard,
            old,
        }
    }
}

impl Drop for BackendEnv {
    fn drop(&mut self) {
        match &self.old {
            Some(v) => std::env::set_var("JX_BACKEND", v),
            None => std::env::remove_var("JX_BACKEND"),
        }
    }
}

/// One test's selection environment: held exclusively, changeable in
/// between, and restored on the way out.
///
/// A test that left `JX_SELECTION_PROFILE` set would change the meaning of
/// every later one, so the restore is a `Drop` rather than a step somebody
/// has to remember.
struct SelectionEnv {
    _guard: MutexGuard<'static, ()>,
    old_profile: Option<String>,
    old_min_hits: Option<String>,
}

impl SelectionEnv {
    /// Take the environment over, starting from no profile at all.
    fn acquire() -> Self {
        let old_profile = std::env::var(SELECTION_PROFILE_ENV).ok();
        let old_min_hits = std::env::var(SELECTION_MIN_HITS_ENV).ok();
        std::env::remove_var(SELECTION_PROFILE_ENV);
        std::env::remove_var(SELECTION_MIN_HITS_ENV);
        SelectionEnv {
            _guard: SELECTION_ENV.lock().unwrap_or_else(|p| p.into_inner()),
            old_profile,
            old_min_hits,
        }
    }

    /// Put a corpus profile (and optionally a hit gate) in force.
    fn set(&mut self, profile: Option<&str>, min_hits: Option<&str>) {
        match profile {
            Some(p) => std::env::set_var(SELECTION_PROFILE_ENV, p),
            None => std::env::remove_var(SELECTION_PROFILE_ENV),
        }
        match min_hits {
            Some(p) => std::env::set_var(SELECTION_MIN_HITS_ENV, p),
            None => std::env::remove_var(SELECTION_MIN_HITS_ENV),
        }
    }
}

impl Drop for SelectionEnv {
    fn drop(&mut self) {
        match &self.old_profile {
            Some(p) => std::env::set_var(SELECTION_PROFILE_ENV, p),
            None => std::env::remove_var(SELECTION_PROFILE_ENV),
        }
        match &self.old_min_hits {
            Some(p) => std::env::set_var(SELECTION_MIN_HITS_ENV, p),
            None => std::env::remove_var(SELECTION_MIN_HITS_ENV),
        }
    }
}

/// A corpus profile naming `func_id` with `hits` executions.
fn profile_text(entries: &[(u32, u64)]) -> String {
    let mut text = String::from("key\thits\n");
    for (func_id, hits) in entries {
        text.push_str(&format!("{func_id}\t{hits}\n"));
    }
    text
}

/// Write a corpus profile and return its path.
fn write_profile(dir: &PathBuf, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

/// `f(x: i64) -> i64` as a chain of `steps`, each `x = x OP const`.
///
/// The chain is what makes the units kernel-*shaped* rather than one
/// instruction: several operations, several constants, a real frame. The
/// `func_id` names the function for the reader; the view itself carries no
/// identity, so two functions with the same steps lower identically.
fn chain_view(steps: &[(BinOp, i64)]) -> PcssaFunctionView {
    let ty = MType::I64;
    let mut insts: BTreeMap<InstId, PcssaInst> = BTreeMap::new();
    let mut constants: BTreeMap<ConstantId, (MType, ConstImm)> = BTreeMap::new();
    let mut value_defs = BTreeMap::from([(ValueId(0), ValueDefinition::Parameter(ParamId(0)))]);
    let mut prev = ValueId(0);
    let mut next_value = 1u32;
    let mut next_inst = 0u32;
    let mut next_const = 0u32;
    for (op, imm) in steps {
        let operand = ValueId(next_value);
        next_value += 1;
        let const_id = ConstantId(next_const);
        next_const += 1;
        let result = ValueId(next_value);
        next_value += 1;
        let inst_id = InstId(next_inst);
        next_inst += 1;
        constants.insert(const_id, (ty, ConstImm::Int(*imm)));
        value_defs.insert(operand, ValueDefinition::Constant(const_id));
        insts.insert(
            inst_id,
            PcssaInst {
                id: inst_id,
                op: PcssaOp::Bin {
                    op: *op,
                    ty,
                    a: prev,
                    b: operand,
                },
                ty,
            },
        );
        value_defs.insert(result, ValueDefinition::Instruction(inst_id));
        prev = result;
    }
    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: ty,
        blocks: BTreeMap::from([(BlockId(0), insts.keys().copied().collect())]),
        insts,
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(BlockId(0), Terminator::Return { value: Some(prev) })]),
        value_defs,
        params: vec![(ValueId(0), ty)],
        constants,
        edges: BTreeMap::new(),
    }
}

/// The three views most tests compile.
///
/// Rebuilt rather than cloned so two dispatchers in one process compile
/// byte-identical images: the LLVM module is named after the func_id, so the
/// same func_id and the same view are the same module.
fn views() -> Vec<(u32, PcssaFunctionView)> {
    vec![
        (11, chain_view(&[(BinOp::Add, 2), (BinOp::Mul, 3), (BinOp::Sub, 1)])),
        (12, chain_view(&[(BinOp::Mul, 5), (BinOp::Add, 7), (BinOp::Xor, 3)])),
        (13, chain_view(&[(BinOp::Sub, 9), (BinOp::Shl, 1), (BinOp::Or, 6)])),
    ]
}

/// A chain long enough that the image is real code rather than a folded
/// constant, and mixed enough that no reassociation collapses it.
///
/// `Mul` and `Xor` do not distribute over each other, so every step
/// survives into the emitted image — which is what a budget test needs: a
/// unit whose code is worth budgeting. The values are never executed here,
/// so their magnitude does not matter.
fn kernel_chain(seed: u32, steps: usize) -> Vec<(BinOp, i64)> {
    (0..steps)
        .map(|i| {
            if i % 2 == 0 {
                (BinOp::Mul, 2 * i as i64 + 3 + seed as i64)
            } else {
                (BinOp::Xor, 0x1000 + i as i64 + seed as i64)
            }
        })
        .collect()
}

/// Three kernel-shaped units of comparable size, one per func_id.
fn kernel_views() -> Vec<(u32, PcssaFunctionView)> {
    vec![
        (11, chain_view(&kernel_chain(11, 48))),
        (12, chain_view(&kernel_chain(12, 48))),
        (13, chain_view(&kernel_chain(13, 48))),
    ]
}

/// A dispatcher over a fresh cache at `<scratch>/<tag>`.
///
/// `JX_BACKEND` is cleared for the construction and restored after, under the
/// same lock a test that *sets* it holds — so a suite that is exercising
/// Cranelift cannot silently change what every other test compiles with.
fn dispatcher(tag: &str, max_size_bytes: u64) -> (MetalDispatcher, PathBuf) {
    let root = scratch(tag);
    let cache = ArtifactCache::with_limits(root.clone(), max_size_bytes, 1_000).unwrap();
    let _backend = BackendEnv::acquire(None);
    (
        MetalDispatcher::new(cache, ProfileGuidedSelector::new()),
        root,
    )
}

/// A dispatcher whose backend comes from `JX_BACKEND=<name>`, exactly as a
/// process that exported the variable gets one.
///
/// The returned guard holds the environment lock for the caller's lifetime,
/// so no other test in this process can observe — or overwrite — the choice.
#[cfg(feature = "cranelift-backend")]
fn dispatcher_from_env(
    tag: &str,
    max_size_bytes: u64,
    name: &str,
) -> (MetalDispatcher, PathBuf, BackendEnv) {
    let root = scratch(tag);
    let cache = ArtifactCache::with_limits(root.clone(), max_size_bytes, 1_000).unwrap();
    let env = BackendEnv::acquire(Some(name));
    let dispatcher = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
    (dispatcher, root, env)
}

/// Compile every view in [`views()`] through the real LLVM backend.
fn compile_all(d: &mut MetalDispatcher) {
    compile_views(d, views());
}

/// Compile `views` through the real LLVM backend, in the order given.
fn compile_views(d: &mut MetalDispatcher, views: Vec<(u32, PcssaFunctionView)>) {
    for (func_id, view) in views {
        d.register_pcssa_view(func_id, view);
        d.get_or_compile(func_id)
            .unwrap_or_else(|e| panic!("func_id {func_id} must compile natively: {e}"));
    }
}

/// The cache metrics as they stand.
fn metrics(d: &MetalDispatcher) -> CacheMetrics {
    d.artifact_cache().lock().unwrap().metrics()
}

/// Every unit the cache currently holds for [`FUNCS`], as `(func_id, size)`.
fn cached_units(d: &MetalDispatcher) -> Vec<(u32, usize)> {
    let cache = d.artifact_cache().lock().unwrap();
    let host = d.host_capabilities().clone();
    FUNCS
        .iter()
        .filter_map(|&f| {
            cache
                .find_unit_for_host(f, &host)
                .ok()
                .map(|variant| (f, variant.code_size))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. A profile narrows what ships; the rest still runs natively.
// ---------------------------------------------------------------------------

/// With a profile naming one of three compiled functions, exactly that one
/// is recorded — and the two the corpus never ran still execute natively,
/// because shipping is a cost decision and never an admission one.
#[test]
fn a_profile_narrows_what_ships_and_the_rest_still_runs_natively() {
    let mut env = SelectionEnv::acquire();
    let (mut d, root) = dispatcher("narrows", DEFAULT_CACHE_BYTES);
    compile_all(&mut d);
    // Nothing is written until the write path is asked: the default run is
    // the run it always was.
    assert_eq!(metrics(&d).unit_put.count, 0, "no profile, no write");
    assert!(
        cached_units(&d).is_empty(),
        "compiling must not record units on its own"
    );

    let profile = write_profile(&root, "corpus.tsv", &profile_text(&[(11, 40)]));
    env.set(Some(profile.to_str().unwrap()), None);
    let flush = d.flush_unit_cache().expect("the write must succeed");
    assert_eq!(flush.written, 1, "only the unit the corpus ran ships");
    assert_eq!(flush.skipped, 2, "the other two are accounted for");
    assert_eq!(
        flush.selection_budget_bytes,
        Some(usize::try_from(DEFAULT_CACHE_BYTES / SELECTION_BUDGET_SHARE).unwrap())
    );
    assert!(
        flush.bytes_written <= flush.selection_budget_bytes.unwrap() as u64,
        "the plan commits no more than its budget"
    );

    let m = metrics(&d);
    assert_eq!(m.unit_put.count, 1, "one unit recorded");
    assert_eq!(m.selection_plans, 1, "the decision is recorded");
    assert_eq!(m.selection_selected, 1);
    assert_eq!(m.selection_skipped, 2);
    assert_eq!(
        m.selection_skip_reasons.get("no profile data").copied(),
        Some(2),
        "both omissions carry the same reason kind: {:?}",
        m.selection_skip_reasons
    );

    // The cache holds the chosen unit and only the chosen unit.
    let held = cached_units(&d);
    assert_eq!(held.len(), 1, "one unit in the cache: {held:?}");
    assert_eq!(held[0].0, 11);

    // The two skipped units are installed and running: the corpus plan
    // decided what the artifact pays for, not what this process executes.
    for (&func_id, &expected) in FUNCS.iter().zip(ANSWERS.iter()) {
        let got = d
            .execute_native(func_id, &[Value::Int(40)])
            .unwrap_or_else(|e| panic!("func_id {func_id} must still run natively: {e}"));
        assert_eq!(got, Value::Int(expected), "func_id {func_id} native answer");
    }
}

// ---------------------------------------------------------------------------
// 2. Off by default: every compiled unit is written, and nothing before.
// ---------------------------------------------------------------------------

/// With no profile in force the write path is the per-unit put the cache
/// already offers: every pending unit, in batch order, through the same
/// admission chain — and nothing at all until it is asked.
#[test]
fn without_a_profile_every_compiled_unit_is_written() {
    let _env = SelectionEnv::acquire();
    let (mut d, _root) = dispatcher("noprofile", DEFAULT_CACHE_BYTES);
    compile_all(&mut d);

    // Default off: compiling records nothing.
    assert_eq!(metrics(&d).unit_put.count, 0);
    assert!(cached_units(&d).is_empty());

    let flush = d.flush_unit_cache().expect("the write must succeed");
    assert_eq!(flush.written, 3, "every pending unit is written");
    assert_eq!(flush.skipped, 0, "nothing is skipped without a plan");
    assert_eq!(flush.selection_budget_bytes, None, "no plan ran");
    assert_eq!(
        flush.bytes_written,
        cached_units(&d).iter().map(|(_, size)| *size as u64).sum::<u64>(),
        "the bytes reported are the bytes stored"
    );

    let m = metrics(&d);
    assert_eq!(m.unit_put.count, 3, "three per-unit puts");
    assert_eq!(m.selection_plans, 0, "no selection was recorded");
    assert_eq!(cached_units(&d).len(), 3, "all three are in the cache");
}

// ---------------------------------------------------------------------------
// 3. A profile in force writes during compilation.
// ---------------------------------------------------------------------------

/// The write path is wired, not merely available: with a profile in force a
/// compile records its own unit without a separate call, so a build that
/// never thinks about the artifact cache is still narrowed by the corpus.
#[test]
fn a_profile_in_force_writes_during_compilation() {
    let mut env = SelectionEnv::acquire();
    let (mut d, root) = dispatcher("autowrite", DEFAULT_CACHE_BYTES);
    let profile = write_profile(&root, "corpus.tsv", &profile_text(&[(11, 5)]));
    env.set(Some(profile.to_str().unwrap()), None);

    d.register_pcssa_view(11, views()[0].1.clone());
    d.get_or_compile(11).expect("func_id 11 must compile");

    let m = metrics(&d);
    assert_eq!(m.unit_put.count, 1, "the compile wrote its own unit");
    assert_eq!(m.selection_plans, 1, "through the plan");
    assert_eq!(m.selection_selected, 1);
    assert_eq!(m.selection_skipped, 0);
    assert_eq!(cached_units(&d).len(), 1);
}

// ---------------------------------------------------------------------------
// 4. The plan stops at the code-size budget.
// ---------------------------------------------------------------------------

/// A budget too small for anything refuses everything, by name: the skip
/// reason is the budget's, not a blanket "no".
#[test]
fn the_plan_stops_at_the_code_size_budget() {
    let mut env = SelectionEnv::acquire();
    // A four-byte cache leaves a one-byte selection budget: no unit fits.
    let (mut d, root) = dispatcher("tinybudget", 4);
    compile_all(&mut d);
    let profile = write_profile(
        &root,
        "corpus.tsv",
        &profile_text(&[(11, 9), (12, 5), (13, 1)]),
    );
    env.set(Some(profile.to_str().unwrap()), None);

    let flush = d.flush_unit_cache().expect("the write must succeed");
    assert_eq!(flush.written, 0, "nothing fits a one-byte budget");
    assert_eq!(flush.skipped, 3, "and nothing is dropped silently");
    assert_eq!(flush.bytes_written, 0);
    assert_eq!(flush.selection_budget_bytes, Some(1));

    let m = metrics(&d);
    assert_eq!(m.unit_put.count, 0, "no unit was recorded");
    assert_eq!(m.selection_skipped, 3);
    assert_eq!(
        m.selection_skip_reasons.get("code-size budget exceeded").copied(),
        Some(3),
        "every omission names the budget: {:?}",
        m.selection_skip_reasons
    );
    assert!(cached_units(&d).is_empty(), "the cache is still empty");
}

/// A budget that fits the best-ranked unit and no other takes exactly that
/// one: the ranking is the corpus's, and the budget is what stops it.
#[test]
fn the_budget_takes_the_best_ranked_unit_first() {
    let mut env = SelectionEnv::acquire();
    // Measure the units once, against a cache with room for all of them.
    let (mut measure, _measure_root) = dispatcher("budget-measure", DEFAULT_CACHE_BYTES);
    compile_views(&mut measure, kernel_views());
    let all = measure
        .flush_unit_cache()
        .expect("the measuring write must succeed");
    assert_eq!(all.written, 3);
    // The corpus ranks 11 first (most hits), so its build is the one the
    // budget is sized around. Half again its code leaves room for exactly
    // one of these comparably-sized units and no room for two, and leaves
    // the cache's own byte budget — which charges code *and* metadata —
    // ample room for the one that fits.
    let top = cached_units(&measure)
        .into_iter()
        .find(|(f, _)| *f == 11)
        .map(|(_, size)| size as u64)
        .expect("func_id 11 was written");
    let budget = top + top / 2;
    drop(measure);

    // A cache whose selection budget is that size.
    let (mut d, root) = dispatcher("budget-exact", 4 * budget);
    compile_views(&mut d, kernel_views());
    let profile = write_profile(
        &root,
        "corpus.tsv",
        &profile_text(&[(11, 9), (12, 5), (13, 1)]),
    );
    env.set(Some(profile.to_str().unwrap()), None);

    let flush = d.flush_unit_cache().expect("the write must succeed");
    assert_eq!(flush.written, 1, "only the best-ranked unit fits");
    assert_eq!(flush.skipped, 2);
    assert_eq!(flush.selection_budget_bytes, Some(budget as usize));
    assert!(
        flush.bytes_written <= budget,
        "the budget is honoured: {} bytes",
        flush.bytes_written
    );

    let held = cached_units(&d);
    assert_eq!(held.len(), 1, "one unit stored: {held:?}");
    assert_eq!(held[0].0, 11, "and it is the one the corpus ranked first");
    let m = metrics(&d);
    assert_eq!(m.selection_selected, 1);
    assert_eq!(
        m.selection_skip_reasons.get("code-size budget exceeded").copied(),
        Some(2),
        "the other two name the budget: {:?}",
        m.selection_skip_reasons
    );
}

// ---------------------------------------------------------------------------
// 5. A malformed profile fails closed.
// ---------------------------------------------------------------------------

/// A profile that cannot be parsed refuses the whole write by name and
/// installs nothing — and the units stay queued, so a later pass with a
/// readable profile still ships them.
#[test]
fn a_malformed_profile_refuses_the_write_and_writes_nothing() {
    let mut env = SelectionEnv::acquire();
    let (mut d, root) = dispatcher("malformed", DEFAULT_CACHE_BYTES);
    compile_all(&mut d);
    // A missing header is the first thing the parser refuses.
    let bad = write_profile(&root, "bad.tsv", "11\t40\n");
    env.set(Some(bad.to_str().unwrap()), None);

    let err = d
        .flush_unit_cache()
        .expect_err("a malformed profile must refuse the write");
    assert!(
        err.contains("bad.tsv") && err.contains("selection profile"),
        "the refusal names the profile: {err}"
    );
    assert_eq!(metrics(&d).unit_put.count, 0, "nothing was written");
    assert!(cached_units(&d).is_empty(), "nothing was installed");

    // The batch survived the refusal: a readable profile still ships it.
    let good = write_profile(
        &root,
        "good.tsv",
        &profile_text(&[(11, 40), (12, 4), (13, 2)]),
    );
    env.set(Some(good.to_str().unwrap()), None);
    let flush = d.flush_unit_cache().expect("the retry must succeed");
    assert_eq!(flush.written, 3, "the queued units were not lost");
    assert_eq!(cached_units(&d).len(), 3);
}

// ---------------------------------------------------------------------------
// 6. Determinism.
// ---------------------------------------------------------------------------

/// The same units and the same profile produce the same plan and the same
/// writes, in two independent dispatchers — and in the reverse compile
/// order, because the batch is ordered by (func_id, variant hash) rather
/// than by the order the units happened to be built in.
#[test]
fn the_write_is_deterministic() {
    let mut env = SelectionEnv::acquire();
    let corpus = profile_text(&[(11, 9), (12, 5), (13, 1)]);
    let mut outcomes: Vec<UnitCacheFlush> = Vec::new();
    let mut held: Vec<Vec<(u32, usize)>> = Vec::new();
    for run in 0..2 {
        let (mut d, root) = dispatcher(&format!("determinism-{run}"), DEFAULT_CACHE_BYTES);
        let profile = write_profile(&root, "corpus.tsv", &corpus);
        // Compile with no profile in force, so the batch is whole when the
        // plan runs over it — and the second run compiles in the opposite
        // order, which is the thing being tested.
        env.set(None, None);
        let mut order: Vec<(u32, PcssaFunctionView)> = views();
        if run == 1 {
            order.reverse();
        }
        compile_views(&mut d, order);
        env.set(Some(profile.to_str().unwrap()), None);
        outcomes.push(d.flush_unit_cache().expect("the write must succeed"));
        held.push(cached_units(&d));
    }
    assert_eq!(outcomes[0], outcomes[1], "the same plan, the same writes");
    assert_eq!(held[0], held[1], "the same units, the same sizes");
    assert_eq!(outcomes[0].written, 3, "the corpus named all three");
}

// ---------------------------------------------------------------------------
// 7. What the cache stored is what a fresh cache finds.
// ---------------------------------------------------------------------------

/// A unit the plan shipped is an ordinary cache unit: the index persists, a
/// fresh cache on the same root finds it, this host can run it, and the
/// cache re-validates it — narrowing changed which units ship, never what
/// makes one admissible.
#[test]
fn what_the_cache_stored_is_what_a_fresh_cache_finds() {
    let mut env = SelectionEnv::acquire();
    let (mut d, root) = dispatcher("persist", DEFAULT_CACHE_BYTES);
    compile_all(&mut d);
    let profile = write_profile(&root, "corpus.tsv", &profile_text(&[(12, 30)]));
    env.set(Some(profile.to_str().unwrap()), None);
    d.flush_unit_cache().expect("the write must succeed");

    let (func_id, code_size) = cached_units(&d)
        .into_iter()
        .next()
        .expect("the chosen unit was written");
    assert_eq!(func_id, 12);
    let variant_hash = {
        let cache = d.artifact_cache().lock().unwrap();
        let host = d.host_capabilities().clone();
        cache
            .find_unit_for_host(12, &host)
            .expect("this host can run what it just built")
            .variant_hash
    };
    drop(d);

    // A fresh cache on the same root: the index persisted, and the unit is
    // still there, still runnable, still authenticated.
    let fresh = ArtifactCache::new(root).unwrap();
    let stored = fresh
        .get_unit(12, &variant_hash)
        .expect("a fresh cache finds the shipped unit");
    assert_eq!(stored.code_size, code_size);
    assert_eq!(
        fresh
            .find_unit_for_host(
                12,
                &jx_ir::artifact::selection::HostCapabilities::current([0u8; 32], "llvm")
            )
            .map(|v| v.variant_hash),
        Ok(variant_hash),
        "and this host can still run it"
    );
    // The bytes on disk are the bytes the index names: the file is
    // content-addressed, so a reader can check the claim without trusting
    // the index that made it.
    let shipped = std::fs::read(fresh.root.join("native").join(hex::encode(variant_hash)))
        .expect("the shipped code file is in the cache");
    assert_eq!(
        <[u8; 32]>::from(blake3::hash(&shipped)),
        variant_hash,
        "the stored bytes authenticate"
    );
}

// ---------------------------------------------------------------------------
// 8. The measurement: what the corpus plan is worth on kernel shapes.
// ---------------------------------------------------------------------------

/// Bytes written with and without a profile, over kernel-shaped units.
///
/// This is the number the narrowing is for: the artifact pays for the code
/// the corpus ran, and nothing else. Reported rather than only asserted —
/// the point is the delta, and a delta that ever went negative would be a
/// bug the assertions above would already have caught.
#[test]
fn kernel_shapes_report_bytes_written_with_and_without_a_profile() {
    let mut env = SelectionEnv::acquire();
    // Five kernel-shaped units, one per benchmark kernel, each a distinct
    // chain so the images differ.
    let kernels: [(u32, usize); 5] = [
        (21, 48), // fib
        (22, 52), // mandelbrot
        (23, 40), // spectral
        (24, 56), // fannkuch
        (25, 44), // nbody
    ];

    // Without a profile: every unit is written.
    let (mut plain, _plain_root) = dispatcher("kernels-plain", DEFAULT_CACHE_BYTES);
    for (func_id, steps) in &kernels {
        plain.register_pcssa_view(*func_id, chain_view(&kernel_chain(*func_id, *steps)));
        plain.get_or_compile(*func_id).expect("kernel compiles");
    }
    let plain_flush = plain
        .flush_unit_cache()
        .expect("the plain write must succeed");
    let plain_bytes = plain_flush.bytes_written;
    let plain_units = plain_flush.written;

    // With a profile naming two of the five: only those two are written.
    let (mut narrowed, narrowed_root) = dispatcher("kernels-narrowed", DEFAULT_CACHE_BYTES);
    for (func_id, steps) in &kernels {
        narrowed.register_pcssa_view(*func_id, chain_view(&kernel_chain(*func_id, *steps)));
        narrowed.get_or_compile(*func_id).expect("kernel compiles");
    }
    let profile = write_profile(
        &narrowed_root,
        "corpus.tsv",
        &profile_text(&[(21, 1_000), (25, 900)]),
    );
    env.set(Some(profile.to_str().unwrap()), None);
    let narrowed_flush = narrowed
        .flush_unit_cache()
        .expect("the narrowed write must succeed");
    let narrowed_bytes = narrowed_flush.bytes_written;
    let narrowed_units = narrowed_flush.written;

    println!(
        "kernel shapes: units {plain_units} -> {narrowed_units}, \
         bytes {plain_bytes} -> {narrowed_bytes} \
         ({} bytes not paid for, {:.0}% of the unnarrowed write)",
        plain_bytes - narrowed_bytes,
        if plain_bytes == 0 {
            0.0
        } else {
            100.0 * (plain_bytes - narrowed_bytes) as f64 / plain_bytes as f64
        }
    );

    assert_eq!(plain_units, 5, "without a profile every unit is written");
    assert_eq!(narrowed_units, 2, "with one, only the corpus's two");
    assert!(
        narrowed_bytes < plain_bytes,
        "narrowing writes fewer bytes: {narrowed_bytes} vs {plain_bytes}"
    );
    assert_eq!(
        narrowed_flush.skipped, 3,
        "and the other three are accounted for, not dropped"
    );
}

/// The selection API this path is built on is the read-only one: the plan is
/// a pure function of the profile and the units, which is what makes the
/// determinism claim above checkable.
#[test]
fn the_plan_is_a_pure_function_of_the_profile_and_the_units() {
    use jx_ir::artifact::format::{NativeVariant, TargetFeatures, UnwindInfo};
    use std::collections::HashMap;

    fn variant(func_id: u32, len: usize) -> NativeVariant {
        NativeVariant {
            func_id,
            bytecode_hash: [func_id as u8; 32],
            summary_hashes: vec![],
            target_features: TargetFeatures {
                arch: std::env::consts::ARCH.to_string(),
                features: vec![],
            },
            abi_fingerprint: [0x5A; 32],
            code: vec![0x90; len],
            relocations: Vec::new(),
            stack_maps: Vec::new(),
            unwind_info: UnwindInfo {
                func_id,
                frame_size: 0,
                spill_map: HashMap::new(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
        }
    }

    let available = vec![variant(11, 400), variant(12, 200), variant(13, 100)];
    let corpus = selection::parse_corpus_profile("key\thits\n11\t9\n12\t5\n13\t1\n")
        .expect("the profile parses");
    let first = selection::selection_from_corpus(
        &selection::CorpusHitProfile {
            entries: corpus.clone(),
        },
        &available,
        1_000,
        1,
    );
    // Reversed input, same plan: the ranking is a property of the profile
    // and the units, never of the order they were listed in.
    let mut reversed = available.clone();
    reversed.reverse();
    let second = selection::selection_from_corpus(
        &selection::CorpusHitProfile { entries: corpus },
        &reversed,
        1_000,
        1,
    );
    assert_eq!(first.selected.len(), second.selected.len());
    assert_eq!(
        first.selected.iter().map(|j| j.func_id).collect::<Vec<_>>(),
        second.selected.iter().map(|j| j.func_id).collect::<Vec<_>>(),
    );
    assert_eq!(first.selected_code_bytes, second.selected_code_bytes);
    assert!(first.within_budget());
}
// ---------------------------------------------------------------------------
// 7. Backend selection: LLVM by default, Cranelift when it is asked for.
//
// The Cranelift backend is compiled in by default and shares the whole
// admission pipeline with LLVM — proof checking, guard emission and the C4
// machine-map coverage check all run *before* a backend is chosen. What the
// choice changes is the code generator and nothing else, which is why these
// tests are about the selection surface rather than about code quality:
//
//   1. A name resolves, or it is an error that lists what does resolve.
//   2. A backend that was not compiled in says so, by feature name.
//   3. LLVM is the answer whenever nobody asked for anything else.
//   4. Both backends compile the same view to the same answer.
//   5. The cache cannot serve one backend's unit to the other.
// ---------------------------------------------------------------------------

/// The five kernels and the checksum each must print, on every path.
const KERNELS: [(&str, &str); 5] = [
    ("fib", "832040"),
    ("mandelbrot", "97350000"),
    ("spectral", "0"),
    ("fannkuch", "-29539"),
    ("nbody", "-5902"),
];

/// The kernels the Metal scalar bridge admits, so `--tier=metal-only` runs
/// them natively rather than declining before a backend is ever chosen.
const METAL_KERNELS: [(&str, &str); 2] = [("fib", "832040"), ("mandelbrot", "97350000")];

/// `jx --tier=<tier> <kernel>` with the Metal environment made explicit.
struct KernelRun {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

/// Run the driver on one kernel.
///
/// Every Metal variable is removed first and set only when asked for, so a
/// developer's shell cannot make "the default is LLVM" pass or fail by
/// accident.
fn run_kernel(tier: &str, name: &str, ledger: bool, backend: Option<&str>) -> KernelRun {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"));
    assert!(path.exists(), "bench/jx/{name}.js must exist");
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_jx"));
    command
        .arg(format!("--tier={tier}"))
        .arg(&path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_METAL_LEDGER")
        .env_remove("JX_BACKEND")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if ledger {
        command.env("JX_METAL_LEDGER", "1");
    }
    if let Some(backend) = backend {
        command.env("JX_BACKEND", backend);
    }
    let out = command.output().unwrap_or_else(|e| panic!("spawn jx: {e}"));
    KernelRun {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// Every observability line, in emission order.
fn observability_lines(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| {
            line.starts_with("JX-METAL-LEDGER:") || line.starts_with("JX-METAL-BACKEND:")
        })
        .collect()
}

/// The value of `key=` on one line, or `None` when the key is absent.
fn field(line: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=");
    let start = line.find(&needle)? + needle.len();
    let rest = &line[start..];
    let end = rest.find(' ').unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

/// The first line carrying `prefix`.
fn line_starting_with<'a>(lines: &[&'a str], prefix: &str) -> Option<&'a str> {
    lines.iter().copied().find(|line| line.starts_with(prefix))
}

/// node's answer for the same program.
///
/// `print` is a shell builtin, not a node global, so the shim the other
/// differential suites use is prepended.
fn node_output(source: &str) -> String {
    const NODE_SHIM: &str = "globalThis.print = globalThis.print || console.log;\n";
    // Unique per call: this suite is parallel, and two tests sharing a scratch
    // file would race on its contents.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jx-metal-d4-node-{}-{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("prog.js");
    std::fs::write(&file, format!("{NODE_SHIM}{source}")).unwrap();
    let out = std::process::Command::new("node")
        .arg(&file)
        .output()
        .expect("node must be runnable");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node must run it: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// `"llvm"` resolves in every build, and `"cranelift"` resolves exactly when
/// the backend is compiled in.
#[test]
fn a_backend_name_resolves_exactly_when_that_backend_is_built() {
    assert_eq!(backend_by_name("llvm"), Some(NativeBackend::Llvm));
    assert_eq!(backend_from_flag("llvm"), Ok(NativeBackend::Llvm));
    // Whitespace is not part of a name.
    assert_eq!(backend_from_flag("  llvm\t"), Ok(NativeBackend::Llvm));

    assert_eq!(
        cranelift_backend_enabled(),
        cfg!(feature = "cranelift-backend")
    );
    // Compile-time, not run-time: `NativeBackend::Cranelift` does not exist in
    // a build without the feature, so a run-time `if cfg!(..)` would not
    // compile there — which is the whole point of the else arm.
    #[cfg(feature = "cranelift-backend")]
    {
        assert_eq!(backend_by_name("cranelift"), Some(NativeBackend::Cranelift));
        assert_eq!(
            backend_from_flag("cranelift"),
            Ok(NativeBackend::Cranelift),
            "a compiled-in backend must be selectable"
        );
        assert_eq!(backend_label(NativeBackend::Cranelift), "cranelift");
    }
    #[cfg(not(feature = "cranelift-backend"))]
    {
        assert_eq!(backend_by_name("cranelift"), None);
        let err = backend_from_flag("cranelift").expect_err("not built is an error");
        assert!(
            err.contains("not compiled in") && err.contains("cranelift-backend"),
            "the reason must name the feature, not a typo: {err}"
        );
    }
}

/// An unknown name is an error listing the accepted spellings, and it never
/// silently compiles with a backend the caller did not ask for.
#[test]
fn an_unknown_backend_name_is_an_error_listing_the_accepted_values() {
    for bad in ["", "  ", "clang", "gcc", "LLVM", "Cranelift", "llvm21-metal", "x86_64"] {
        let err = match backend_from_flag(bad) {
            Ok(b) => panic!("{bad:?} must not resolve to a backend, got {b:?}"),
            Err(e) => e,
        };
        assert!(
            err.contains("unknown --backend value"),
            "the error must say the value was not recognised: {err}"
        );
        assert!(
            err.contains("\"llvm\"") && err.contains("\"cranelift\""),
            "the error must list both accepted spellings: {err}"
        );
    }
}

/// LLVM is the default: no `JX_BACKEND`, no flag, no argument — and the
/// dispatcher, the host capabilities and the cache's admission world all say
/// so, because a unit recorded by one backend must never be served to another.
///
/// [`dispatcher`] clears `JX_BACKEND` for the construction under the same lock
/// a test that *sets* it holds, so "nobody asked" is a fact about this
/// dispatcher rather than about the developer's shell.
#[test]
fn llvm_is_the_default_when_nobody_asks_for_anything_else() {
    assert_eq!(NativeBackend::default(), NativeBackend::Llvm);
    assert_eq!(backend_label(NativeBackend::default()), "llvm21-metal");

    let (d, _root) = dispatcher("backend-default", DEFAULT_CACHE_BYTES);
    assert_eq!(d.backend(), NativeBackend::Llvm);
    assert_eq!(d.host_capabilities().backend, "llvm");
    assert_eq!(
        d.artifact_cache().lock().unwrap().current_world().backend,
        "llvm",
        "the cache's admission world must name the default backend"
    );
}

/// `JX_BACKEND=cranelift` selects Cranelift for fresh compilation, and moves
/// every fact the backend is part of with it.
#[cfg(feature = "cranelift-backend")]
#[test]
fn jx_backend_cranelift_selects_cranelift_for_fresh_compilation() {
    let (d, _root, _env) = dispatcher_from_env("backend-env-cranelift", DEFAULT_CACHE_BYTES, "cranelift");
    assert_eq!(d.backend(), NativeBackend::Cranelift);
    assert_eq!(d.host_capabilities().backend, "cranelift");
    assert_eq!(
        d.artifact_cache().lock().unwrap().current_world().backend,
        "cranelift",
        "the cache world moves with the choice, so a unit LLVM recorded is a \
         world mismatch rather than a hit"
    );
}

/// Both backends compile the same view to the same answer.
///
/// The parity rounds proved the interface — the same `PcssaFunctionView` in,
/// the same `NativeFunction` out — so this pins the consequence that matters:
/// picking a backend changes the code generator and nothing a program can
/// observe.
#[cfg(feature = "cranelift-backend")]
#[test]
fn both_backends_compile_the_same_view_to_the_same_answer() {
    // Each `dispatcher` call takes and releases the backend lock itself, so
    // neither of these acquires it: the mutex is not reentrant, and a test
    // that held it while building a dispatcher would deadlock against itself.
    let (mut llvm, _llvm_root) = dispatcher("backend-parity-llvm", DEFAULT_CACHE_BYTES);
    let (mut cl, _cl_root) = dispatcher("backend-parity-cranelift", DEFAULT_CACHE_BYTES);
    cl.set_backend(NativeBackend::Cranelift);

    for (func_id, view) in views() {
        llvm.register_pcssa_view(func_id, view.clone());
        cl.register_pcssa_view(func_id, view);
    }
    for &func_id in FUNCS.iter() {
        let a = llvm
            .execute_native(func_id, &[Value::Int(40)])
            .unwrap_or_else(|e| panic!("func_id {func_id} must compile on LLVM: {e}"));
        let b = cl
            .execute_native(func_id, &[Value::Int(40)])
            .unwrap_or_else(|e| panic!("func_id {func_id} must compile on Cranelift: {e}"));
        assert_eq!(a, b, "func_id {func_id} must answer the same on both backends");
    }
    for (&func_id, &expected) in FUNCS.iter().zip(ANSWERS.iter()) {
        let got = cl
            .execute_native(func_id, &[Value::Int(40)])
            .unwrap_or_else(|e| panic!("func_id {func_id} on Cranelift: {e}"));
        assert_eq!(got, Value::Int(expected), "func_id {func_id} Cranelift answer");
    }
}

/// The per-unit cache key names the backend, so a unit one backend recorded
/// is a clean miss for the other rather than a wrong answer.
#[cfg(feature = "cranelift-backend")]
#[test]
fn the_variant_key_names_the_backend_so_a_cache_cannot_cross_them() {
    let (llvm, _r1) = dispatcher("backend-key-llvm", DEFAULT_CACHE_BYTES);
    let (mut cl, _r2) = dispatcher("backend-key-cranelift", DEFAULT_CACHE_BYTES);
    cl.set_backend(NativeBackend::Cranelift);

    for &func_id in FUNCS.iter() {
        let a = llvm.native_variant_key(func_id);
        let b = cl.native_variant_key(func_id);
        assert_ne!(
            a, b,
            "func_id {func_id} must not share a cache key across backends"
        );
    }
    // The key is a function of the host, so the same backend asks the same
    // question twice and gets the same answer.
    assert_eq!(llvm.native_variant_key(11), llvm.native_variant_key(11));
}

/// The default run is LLVM, end to end, with the ledger naming it.
#[test]
fn the_default_run_is_llvm_and_says_so() {
    let run = run_kernel("metal-only", "fib", true, None);
    assert_eq!(run.code, Some(0), "fib must be admitted: {}", run.stderr);
    assert_eq!(run.stdout, "832040\n", "the checksum must not move");
    let lines = observability_lines(&run.stderr);
    let begin = line_starting_with(&lines, "JX-METAL-LEDGER: begin ")
        .unwrap_or_else(|| panic!("no begin line in: {:?}", lines));
    assert_eq!(field(begin, "backend").as_deref(), Some("llvm21-metal"));
    assert!(
        run.stderr.contains("JX-METAL-BACKEND: llvm21-metal"),
        "the realized label must be LLVM: {}",
        run.stderr
    );
}

/// Both backends run the Metal-admitted kernels to the exact checksum, and
/// the ledger names the backend that actually built the code.
#[test]
fn both_backends_produce_the_kernel_checksums() {
    for (name, want) in METAL_KERNELS {
        for backend in [None, Some("llvm"), Some("cranelift")] {
            let run = run_kernel("metal-only", name, true, backend);
            let label = backend.unwrap_or("default");
            assert_eq!(
                run.code,
                Some(0),
                "{name} must be admitted on {label}: {}",
                run.stderr
            );
            assert_eq!(
                run.stdout,
                format!("{want}\n"),
                "{name} checksum moved on {label}"
            );

            let lines = observability_lines(&run.stderr);
            let begin = line_starting_with(&lines, "JX-METAL-LEDGER: begin ")
                .unwrap_or_else(|| panic!("no begin line for {name} on {label}: {:?}", lines));
            let want_label = match backend {
                Some("cranelift") if cfg!(feature = "cranelift-backend") => "cranelift",
                _ => "llvm21-metal",
            };
            assert_eq!(
                field(begin, "backend").as_deref(),
                Some(want_label),
                "{name} on {label} must name {want_label}"
            );
            let row = line_starting_with(&lines, "JX-METAL-LEDGER: func=1 ")
                .unwrap_or_else(|| panic!("no func=1 row for {name} on {label}: {:?}", lines));
            assert_eq!(field(row, "admitted").as_deref(), Some("yes"));
            let bytes = field(row, "code_bytes")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or_else(|| panic!("code_bytes missing from: {row}"));
            assert!(bytes > 0, "{name} on {label} must report installed code: {row}");
        }
    }
}

/// Cranelift's answers match node's, on every kernel.
///
/// The Metal path admits two of the five; the rest run the generic path, and
/// the point of the comparison is the value rather than the tier — a backend
/// selection must not be able to change what a program computes.
#[test]
fn cranelift_matches_node_on_the_kernels() {
    for (name, want) in KERNELS {
        let source = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js")),
        )
        .unwrap();
        let oracle = node_output(&source);
        assert_eq!(oracle.trim(), want, "node disagrees on {name}: {oracle}");

        let run = run_kernel("metal-only", name, false, Some("cranelift"));
        if run.code == Some(0) {
            assert_eq!(
                run.stdout.trim(),
                want,
                "{name} on Cranelift must match node: {}",
                run.stderr
            );
        } else {
            // A kernel the Metal bridge declines is not a backend failure:
            // it must still produce the right answer on the generic path.
            let generic = run_kernel("hybrid", name, false, Some("cranelift"));
            assert_eq!(generic.code, Some(0), "{name} declined: {}", run.stderr);
            assert_eq!(
                generic.stdout.trim(),
                want,
                "{name} on the generic path must match node"
            );
        }
    }
}


// ===========================================================================
// The tagged receiver: a root handle lands as an object, never as an index
// ===========================================================================
//
// The wire round widened the record: every live location now carries a payload
// tag, and the producer stamps it from the machine value it actually spills.
// `receive_transfer` read the record under the old integer-only vocabulary, so
// a `PTR_ROOT`-tagged word — an object reference — landed in the VM register
// file as `Value::Int(index)`: a number where an object belonged, with no
// error and no decline.
//
// These tests pin the receiver's half of that contract:
//
//   1. **The tag decides the payload.** An integer word transfers as an
//      integer word; a root handle is pinned while the frame is still live,
//      resolved, and transferred as the object it names.
//   2. **The GC-reference map agrees.** An object payload lives in the
//      GC-reference map, and a record that says otherwise is refused.
//   3. **The version is read first.** A record written before payload tags
//      existed carries no tags, so reading its words under the tagged
//      vocabulary would misread them; it is refused, not repaired.
//   4. **Nothing is left pinned.** The receiver's own pins are released on
//      every path — accepted or refused — and the producer's receipts are
//      consumed by the install that accepted them.
//
// The observable is the observer object's `caught` field: the handler writes
// the transferred value into it, so "object, not index" is a field value
// rather than an intention.

use std::collections::HashMap;

use jx_ir::backend::metal_dispatch::transfer_wire::{
    check_payload_tags, JxTransferRecord, JxTransferValue, TransferRecord, LOC_KIND_STACK,
    TRANSFER_STUB_SYMBOL, TRANSFER_WIRE_VERSION,
};
use jx_ir::backend::llvm::LlvmBuilder;
use jx_ir::backend::mssa::continuation::frame::FrameLayout;
use jx_ir::backend::mssa::continuation::{
    build_exit_state_table, exit_live_values_are_transferable, NativeExitIdentity,
    PAYLOAD_TAG_I64, PAYLOAD_TAG_PTR_ROOT, PHASE_EXCEPTIONAL_COMPLETION,
};
use jx_ir::backend::mssa::{MInstId, MOp, MssaFunction, MValueId};
use jx_ir::backend::metal_dispatch::{
    last_transfer_verdict, resolve_runtime_symbol, with_native_exit_receiver, TransferVerdict,
    TRANSFER_DECLINED, TRANSFER_RESUMED,
};
use jx_ir::ir::types::{ElemKind, Type};
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Handler};
use jx_ir::vm::bytecode::{Marker, MarkerKind, Pc};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::verify_module;

/// The bytecode the tagged receiver resumes into: a covered `Throw` whose
/// handler binds the thrown value into the observer's `caught` field.
///
/// `pad` instructions define the thrown register before the throw, so the
/// throw sits at exactly the PC the exit state map derives (`base_pc +
/// instruction id`, with `base_pc == 0`).
fn tagged_throw_module(pad: u32) -> (BytecodeModule, u64) {
    let pad = pad.max(1);
    let mut instrs = Vec::new();
    for _ in 0..pad {
        instrs.push(Instr::Const { dst: 1, k: 0 });
    }
    instrs.push(Instr::Throw { val: 1 });
    let module = BytecodeModule::new(
        vec![BytecodeFunction {
            name: "<tagged-throw>".into(),
            param_count: 0,
            register_count: 5,
            constants: vec![Constant::Int(0), Constant::Str("caught".into())],
            blocks: vec![
                Block { instrs },
                Block {
                    instrs: vec![
                        Instr::Catch { dst: 0 },
                        Instr::GetGlobalEnv { dst: 2 },
                        Instr::Str { dst: 3, k: 1 },
                        Instr::SetProp { dst: 4, obj: 2, key: 3, val: 0 },
                        Instr::Ret { val: 0 },
                    ],
                },
            ],
            handlers: vec![Handler {
                start: Pc::new(0, 0),
                end: Pc::new(1, 0),
                handler: Pc::new(1, 0),
                catch_reg: 0,
            }],
            markers: vec![
                Marker { pc: Pc::new(1, 0), kind: MarkerKind::CatchHandler },
                Marker { pc: Pc::new(1, 2), kind: MarkerKind::Alloc },
                Marker { pc: Pc::new(1, 3), kind: MarkerKind::Alloc },
                Marker { pc: Pc::new(1, 3), kind: MarkerKind::Call },
            ],
            src_map: vec![],
        }],
        0,
    );
    (module, u64::from(pad))
}

/// A VM whose global environment is an observer object with one `caught`
/// field, plus the object the native frame will throw.
struct TaggedVm {
    vm: Interpreter,
    /// The observer the handler writes the transferred value into.
    observer: jx_ir::reference::interpreter::ObjectRef,
    /// The object the native frame throws.
    object: jx_ir::reference::interpreter::ObjectRef,
}

/// Build [`TaggedVm`]: the observer installed as the realm's global
/// environment, and a one-field object to throw.
fn tagged_vm() -> TaggedVm {
    let mut vm = Interpreter::new();
    let shape = vm.heap.create_shape(
        "observer".into(),
        vec!["caught".into()],
        vec![Type::JxValue],
        0,
        ElemKind::PackedObject,
    );
    let observer = vm.heap.allocate(shape, 1);
    vm.global_env = Some(Value::Object(observer));
    let obj_shape = vm.object_shape();
    let object = vm.heap.allocate(obj_shape, 1);
    vm.heap.get_mut(object).fields[0] = Value::Int(4242);
    TaggedVm { vm, observer, object }
}

/// One live value's location in the frame the emitter handed over.
fn tagged_value(value_id: u32, offset: i32, tag: u32) -> JxTransferValue {
    JxTransferValue {
        value_id,
        kind: LOC_KIND_STACK,
        reg_or_const: 0,
        offset,
        reserved: tag,
    }
}

/// A current-version wire record naming `values` and `refs`, resuming at
/// `bytecode_pc` in the exceptional phase.
fn tagged_record(
    identity: NativeExitIdentity,
    values: &[JxTransferValue],
    refs: &[JxTransferValue],
    frame_size: u32,
    bytecode_pc: u64,
) -> JxTransferRecord {
    JxTransferRecord {
        bytecode_hash: identity.bytecode_hash,
        bytecode_pc,
        heap_owner: identity.heap_owner,
        relocation_epoch: identity.relocation_epoch,
        phase: PHASE_EXCEPTIONAL_COMPLETION as u32,
        value_count: values.len() as u32,
        gc_ref_count: refs.len() as u32,
        frame_size,
        state_id: 7,
        exit_tag: u32::MAX - 1,
        bytecode_version: identity.bytecode_version,
        function_id: identity.function_id,
        reserved: TRANSFER_WIRE_VERSION,
        values: values.as_ptr(),
        gc_refs: refs.as_ptr(),
    }
}

/// Call the crate's own `jx_deopt_transfer`: record pointer and live frame
/// pointer in, the receiver's verdict word out.
fn call_receiver(record: &JxTransferRecord, frame: *const u8) -> i32 {
    let address = resolve_runtime_symbol(TRANSFER_STUB_SYMBOL).expect("the receiver resolves");
    // SAFETY: the address is this crate's own `extern "C"` shim, registered
    // with exactly the signature the emitter declares for the symbol.
    let shim: extern "C" fn(*const JxTransferRecord, *const u8) -> i32 =
        unsafe { std::mem::transmute(address) };
    shim(record, frame)
}

/// Hand `record` to the production receiver with `module` and `vm` published,
/// and answer with the verdict word.
fn receive_in_vm(
    module: &BytecodeModule,
    vm: &mut Interpreter,
    record: &JxTransferRecord,
    frame: *const u8,
) -> i32 {
    with_native_exit_receiver(module, vm, |_vm| Ok(call_receiver(record, frame)))
        .expect("publishing a receiver must not fail")
}

/// A root handle transfers as the object it names, not as its index.
///
/// The whole point of the payload tag: the word in the frame is an object
/// reference, and a receiver that read it as an integer would resume the VM
/// holding `Value::Int(index)` — a number where the thrown object belongs.
/// The observer's `caught` field is where that difference becomes visible.
#[test]
fn a_transferred_root_handle_lands_as_an_object_not_an_index() {
    let (module, throw_pc) = tagged_throw_module(0);
    verify_module(&module).expect("the hand-built module must verify");
    let TaggedVm { mut vm, observer, object } = tagged_vm();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);

    let values = [tagged_value(1, -8, PAYLOAD_TAG_PTR_ROOT)];
    let record = tagged_record(identity, &values, &values, 8, throw_pc);
    // The live native frame: one word, and the pointer the emitter hands over
    // is one past its end, so slot 0 sits at `-8`.
    let frame: [u64; 1] = [object.0 as u64];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    let verdict = receive_in_vm(&module, &mut vm, &record, frame_ptr);

    assert_eq!(verdict, TRANSFER_RESUMED, "the VM accepted the tagged continuation");
    assert_eq!(
        vm.heap.get(observer).fields,
        vec![Value::Object(object)],
        "the thrown register must hold the object, never its index as an integer"
    );
    assert_eq!(
        vm.heap.get(object).fields,
        vec![Value::Int(4242)],
        "the object's identity and fields survive the transfer"
    );
    assert!(vm.frames.is_empty(), "the resumed frame must have completed");
    assert_eq!(
        vm.heap.active_root_count(),
        0,
        "no root may leak out of an accepted transfer"
    );
    let _ = frame;
}

/// An integer word still transfers as an integer word.
///
/// The same module, the same PC and the same frame shape as
/// [`a_transferred_root_handle_lands_as_an_object_not_an_index`], with the
/// integer tag: the mapping is the tag's, and the integer path is unchanged.
#[test]
fn a_transferred_integer_word_still_lands_as_an_integer() {
    let (module, throw_pc) = tagged_throw_module(0);
    verify_module(&module).expect("the hand-built module must verify");
    let TaggedVm { mut vm, observer, .. } = tagged_vm();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);

    let values = [tagged_value(1, -8, PAYLOAD_TAG_I64)];
    let record = tagged_record(identity, &values, &[], 8, throw_pc);
    let frame: [u64; 1] = [4242];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    let verdict = receive_in_vm(&module, &mut vm, &record, frame_ptr);

    assert_eq!(verdict, TRANSFER_RESUMED, "the VM accepted the integer continuation");
    assert_eq!(
        vm.heap.get(observer).fields,
        vec![Value::Int(4242)],
        "an integer word must still land as the VM's own integer"
    );
    assert!(vm.frames.is_empty(), "the resumed frame must have completed");
    assert_eq!(vm.heap.active_root_count(), 0, "no root may leak");
    let _ = frame;
}

/// A tag nobody knows is refused, and the VM is never touched.
#[test]
fn a_forged_payload_tag_is_refused_without_touching_the_vm() {
    let (module, throw_pc) = tagged_throw_module(0);
    verify_module(&module).expect("the hand-built module must verify");
    let TaggedVm { mut vm, observer, .. } = tagged_vm();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);

    let values = [tagged_value(1, -8, 7)];
    let record = tagged_record(identity, &values, &[], 8, throw_pc);
    let frame: [u64; 1] = [4242];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    let verdict = receive_in_vm(&module, &mut vm, &record, frame_ptr);

    assert_eq!(verdict, TRANSFER_DECLINED, "an unknown tag must be refused");
    assert_eq!(
        vm.heap.get(observer).fields,
        vec![Value::Undefined],
        "a refused transfer must not run the continuation"
    );
    assert!(vm.frames.is_empty(), "a refused transfer installs nothing");
    assert_eq!(vm.heap.active_root_count(), 0, "a refusal pins nothing");
    assert!(
        vm.resume_installed_native_vm_exit().is_err(),
        "a refused transfer leaves nothing to resume"
    );
    let _ = frame;
}

/// A record written before payload tags existed is refused on its version,
/// before a single word is interpreted.
///
/// The frame holds an object index. A reader that ignored the version would
/// land it as `Value::Int(index)` — exactly the misreading the version exists
/// to make inexpressible.
#[test]
fn an_untagged_record_is_refused_rather_than_misread() {
    let (module, throw_pc) = tagged_throw_module(0);
    verify_module(&module).expect("the hand-built module must verify");
    let TaggedVm { mut vm, observer, object } = tagged_vm();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    let frame: [u64; 1] = [object.0 as u64];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    // A version-0 record whose location carries a root-handle tag: the tag
    // word was required to be zero before the version existed, so this record
    // is not a pre-tag record at all.
    let tagged = [tagged_value(1, -8, PAYLOAD_TAG_PTR_ROOT)];
    let mut forged = tagged_record(identity, &tagged, &tagged, 8, throw_pc);
    forged.reserved = 0;
    let verdict = receive_in_vm(&module, &mut vm, &forged, frame_ptr);
    assert_eq!(verdict, TRANSFER_DECLINED, "a version-0 record must be refused");

    // A version-0 record in the pre-tag shape — every tag zero — is refused on
    // the version too: the reader knows the tagged vocabulary and nothing else.
    let plain = [tagged_value(1, -8, PAYLOAD_TAG_I64)];
    let mut legacy = tagged_record(identity, &plain, &[], 8, throw_pc);
    legacy.reserved = 0;
    let verdict = receive_in_vm(&module, &mut vm, &legacy, frame_ptr);
    assert_eq!(
        verdict, TRANSFER_DECLINED,
        "the version is the gate, not the tag it happens to carry"
    );

    // A future version is refused for the same reason.
    let mut future = tagged_record(identity, &plain, &[], 8, throw_pc);
    future.reserved = TRANSFER_WIRE_VERSION + 1;
    let verdict = receive_in_vm(&module, &mut vm, &future, frame_ptr);
    assert_eq!(verdict, TRANSFER_DECLINED, "an unknown version must be refused");

    assert_eq!(
        vm.heap.get(observer).fields,
        vec![Value::Undefined],
        "no version of a refused record may run the continuation"
    );
    assert!(vm.frames.is_empty(), "nothing was installed");
    assert_eq!(vm.heap.active_root_count(), 0, "nothing was pinned");
    let _ = frame;
}

/// A tag that contradicts the GC-reference map is refused before the word is
/// ever resolved: the receiver declines rather than repairing the record.
#[test]
fn a_tag_that_disagrees_with_the_gc_ref_map_is_refused() {
    let (module, throw_pc) = tagged_throw_module(0);
    verify_module(&module).expect("the hand-built module must verify");
    let TaggedVm { mut vm, observer, object } = tagged_vm();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    let frame: [u64; 1] = [object.0 as u64];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };
    let no_refs: [JxTransferValue; 0] = [];

    // A root handle the GC-ref map does not name.
    let unrooted = [tagged_value(1, -8, PAYLOAD_TAG_PTR_ROOT)];
    let record = tagged_record(identity, &unrooted, &no_refs, 8, throw_pc);
    assert_eq!(
        receive_in_vm(&module, &mut vm, &record, frame_ptr),
        TRANSFER_DECLINED,
        "a root handle outside the GC-ref map must be refused"
    );

    // An integer word the GC-ref map does name.
    let rooted = [tagged_value(1, -8, PAYLOAD_TAG_I64)];
    let record = tagged_record(identity, &rooted, &rooted, 8, throw_pc);
    assert_eq!(
        receive_in_vm(&module, &mut vm, &record, frame_ptr),
        TRANSFER_DECLINED,
        "a rooted integer word must be refused"
    );

    assert_eq!(
        vm.heap.get(observer).fields,
        vec![Value::Undefined],
        "a refused record must not run the continuation"
    );
    assert!(vm.frames.is_empty(), "nothing was installed");
    assert_eq!(vm.heap.active_root_count(), 0, "nothing was pinned");
    let _ = frame;
}

/// A root handle that names no live object is refused, and the pin the first
/// handle took is released with it.
///
/// A half-pinned receipt set is worse than none: a receiver that leaked one
/// would hold a root the VM never asked for.
#[test]
fn a_forged_root_handle_releases_the_pins_already_taken() {
    let (module, throw_pc) = tagged_throw_module(0);
    verify_module(&module).expect("the hand-built module must verify");
    let TaggedVm { mut vm, observer, object } = tagged_vm();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);

    // Two root handles: the first names a live object, the second names
    // nothing. Slots 0 and 1 sit at -16 and -8 from the frame pointer.
    let values = [
        tagged_value(1, -16, PAYLOAD_TAG_PTR_ROOT),
        tagged_value(2, -8, PAYLOAD_TAG_PTR_ROOT),
    ];
    let record = tagged_record(identity, &values, &values, 16, throw_pc);
    let frame: [u64; 2] = [object.0 as u64, 9999];
    let frame_ptr = unsafe { frame.as_ptr().add(2) as *const u8 };

    let verdict = receive_in_vm(&module, &mut vm, &record, frame_ptr);

    assert_eq!(verdict, TRANSFER_DECLINED, "a forged root handle must refuse the whole record");
    assert_eq!(
        vm.heap.active_root_count(),
        0,
        "the pin the first handle took must be released with the refusal"
    );
    assert!(vm.frames.is_empty(), "nothing was installed");
    assert_eq!(
        vm.heap.get(observer).fields,
        vec![Value::Undefined],
        "a refused record must not run the continuation"
    );
    let _ = frame;
}

/// The compiled shape, end to end, through the crate's own receiver.
///
/// The wire round proved the producer side: a try/throw shape with a `Ptr`
/// live set compiles, spills the root handle into a frame the receiver can
/// read, and reaches for the transfer stub instead of the unresolvable
/// generic trap. This is the other half — that record, executed, lands in
/// `jx_deopt_transfer`, which pins the handle, resolves it and resumes the VM
/// with the object intact.
#[test]
fn a_compiled_root_handle_resumes_the_vm_with_the_object_intact() {
    use inkwell::memory_buffer::MemoryBuffer;
    use inkwell::targets::{InitializationConfig, Target};

    // The shape: a try/throw whose live set is a single `Ptr` register. The
    // instruction ids skip 1 so the parameter keeps it.
    let mut mssa = MssaFunction::new(MType::Ptr);
    mssa.params.push((MValueId(1), MType::Ptr));
    let entry = mssa.entry;
    let body = mssa.add_block();
    let catch = mssa.add_block();
    mssa.add_inst_at(
        entry,
        MInstId(0),
        MOp::TryEnter { body, catch, finally: None },
        MType::Void,
    );
    let throw = MInstId(2);
    mssa.add_inst_at(body, throw, MOp::Throw { val: MValueId(1) }, MType::Void);
    mssa.add_inst_at(
        catch,
        MInstId(3),
        MOp::Ret { val: Some(MValueId(1)) },
        MType::Ptr,
    );

    let (module, throw_pc) = tagged_throw_module(throw.0);
    assert_eq!(
        throw_pc, throw.0 as u64,
        "the module's throw PC is the one the exit state map derives"
    );
    verify_module(&module).expect("the hand-built module must verify");
    let TaggedVm { mut vm, observer, object } = tagged_vm();
    vm.heap.get_mut(object).fields[0] = Value::Int(72);

    // The producer's own records, established against this VM's heap: a
    // record that attested to a different heap would be refused on arrival,
    // which is the receiver's job, not a shortcut for a test to take.
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, 0);
    let map = table.get(throw).expect("the throw has a state map");
    assert!(
        exit_live_values_are_transferable(&mssa, map),
        "the Ptr live set must be admissible now that the wire carries a tag"
    );
    let records: HashMap<MInstId, TransferRecord> = table
        .vm_transfer_exits()
        .filter_map(|(inst, map)| {
            TransferRecord::from_exit(map, Some(identity)).map(|record| (inst, record))
        })
        .collect();
    assert_eq!(records.len(), 1, "the throw is the only transferring exit");

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_recv_throw");
    builder.set_transfer_records(records);
    builder
        .build_function(&mssa)
        .unwrap_or_else(|e| panic!("IR build: {e}"));
    let ir = builder
        .module()
        .print_to_string()
        .to_str()
        .unwrap()
        .to_string();
    assert!(
        ir.contains("@jx_deopt_transfer"),
        "the exceptional exit must transfer, got:\n{ir}"
    );

    // JIT it with the crate's own receiver behind the transfer symbol.
    Target::initialize_native(&InitializationConfig::default())
        .map_err(|s| format!("cannot initialize LLVM native target: {s}"))
        .unwrap();
    let llvm_ctx = inkwell::context::Context::create();
    let buf = MemoryBuffer::create_from_memory_range_copy(ir.as_bytes(), "jx_recv_metal");
    let llvm_module = llvm_ctx
        .create_module_from_ir(buf)
        .expect("LLVM accepts the emitted module");
    llvm_module.verify().expect("the LLVM verifier accepts the module");
    let sink = llvm_module
        .get_function("jx_deopt_transfer")
        .expect("the transfer sink is declared");
    let engine = llvm_module
        .create_jit_execution_engine(inkwell::OptimizationLevel::None)
        .expect("the compiled unit could not be jitted");
    let receiver = resolve_runtime_symbol(TRANSFER_STUB_SYMBOL).expect("the receiver resolves");
    engine.add_global_mapping(&sink, receiver as *const () as usize);
    type NativeEntry = unsafe extern "C" fn(*mut core::ffi::c_void) -> *mut core::ffi::c_void;
    let entry = unsafe { engine.get_function::<NativeEntry>("jx_func_0") }
        .expect("the compiled entry is unresolved");

    // The word the native frame spills is the object reference itself.
    let (word, verdict) = with_native_exit_receiver(&module, &mut vm, |_vm| {
        let word = unsafe { entry.call(object.0 as *mut core::ffi::c_void) as usize };
        Ok((word, last_transfer_verdict()))
    })
    .expect("publishing a receiver must not fail");

    assert_eq!(word, 0, "the native frame returned a zero verdict word after transferring");
    assert_eq!(
        verdict,
        TransferVerdict::Resumed,
        "the crate's own receiver accepted the executed state"
    );
    assert_eq!(
        vm.heap.get(observer).fields,
        vec![Value::Object(object)],
        "the VM must resume holding the very object the native frame threw"
    );
    assert_eq!(
        vm.heap.get(object).fields,
        vec![Value::Int(72)],
        "the object's identity and fields survive the transfer"
    );
    assert!(vm.frames.is_empty(), "the resumed frame must have completed");
    assert_eq!(
        vm.heap.active_root_count(),
        0,
        "the receiver's own pin is released, and the producer's receipts were consumed"
    );
}

// ===========================================================================
// The shared codec path: one wire, pinned against hand-written bytes
// ===========================================================================
//
// `metal_dispatch` names the transfer wire through `transfer_wire`, the same
// one-path-per-build shape `artifact::format::jxgm` uses for the GC stack-map
// container: with `llvm-backend` it resolves to the one definition in
// `backend::llvm::gc`, and without it there is no wire at all — the Cranelift
// backend consumes the LLVM definition when it can and produces no transfer
// records when it cannot, so a second copy of the layout here would be a
// second opinion about bytes one receiver reads.
//
// What that buys is checkable: the record a producer spells and the record the
// receiver reads are the *same* bytes in every configuration that can spell
// one, and the bytes are pinned here against the layout rather than against
// the constructor under test.

/// The 112-byte wire image of `record`, read the way the runtime reads it.
fn record_bytes(record: &JxTransferRecord) -> [u8; 112] {
    assert_eq!(
        std::mem::size_of::<JxTransferRecord>(),
        112,
        "the wire record is 112 bytes"
    );
    let mut out = [0u8; 112];
    // SAFETY: `JxTransferRecord` is `#[repr(C)]` and exactly 112 bytes, and
    // `out` is a 112-byte destination: this copies the same words the runtime
    // reads out of the emitter's constant global.
    unsafe {
        std::ptr::copy_nonoverlapping(
            record as *const JxTransferRecord as *const u8,
            out.as_mut_ptr(),
            112,
        );
    }
    out
}

/// The 24-byte wire image of one location.
fn value_bytes(value: &JxTransferValue) -> [u8; 24] {
    assert_eq!(
        std::mem::size_of::<JxTransferValue>(),
        24,
        "one location is 24 bytes"
    );
    let mut out = [0u8; 24];
    // SAFETY: `JxTransferValue` is `#[repr(C)]` and exactly 24 bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            value as *const JxTransferValue as *const u8,
            out.as_mut_ptr(),
            24,
        );
    }
    out
}

/// One little-endian 64-bit word out of a wire image.
fn le_word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("eight bytes"))
}

/// One little-endian 32-bit half-word out of a wire image.
fn le_half(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().expect("four bytes"))
}

/// The record the shared path spells, pinned field by field against the
/// layout the receiver reads.
///
/// The expected bytes below are produced by the *layout*, not by the
/// constructor under test: every field is written out at its own offset, so a
/// field reordered, resized or inserted ahead of another breaks this test
/// rather than silently shipping a record the receiver reads differently.
///
/// The pin holds under `llvm-backend` alone and under the default build,
/// because both resolve the shared path to the one definition in
/// `backend::llvm::gc` — there is no second layout to disagree with.
#[test]
fn the_shared_path_encodes_the_layout_the_receiver_reads() {
    let identity = NativeExitIdentity {
        bytecode_version: 5,
        bytecode_hash: [0xAB; 32],
        heap_owner: 0x0123_4567_89ab_cdef,
        relocation_epoch: 7,
        function_id: 11,
    };
    let values = [
        tagged_value(3, -8, PAYLOAD_TAG_I64),
        tagged_value(9, -16, PAYLOAD_TAG_PTR_ROOT),
    ];
    let refs = [tagged_value(9, -16, PAYLOAD_TAG_PTR_ROOT)];
    let record = tagged_record(identity, &values, &refs, 64, 0xdead_beef);

    let bytes = record_bytes(&record);
    // The identity block, in the order the receiver reads it in.
    assert_eq!(&bytes[0..32], &[0xAB; 32], "bytecode hash");
    assert_eq!(le_word(&bytes[32..40]), 0xdead_beef, "bytecode pc");
    assert_eq!(
        le_word(&bytes[40..48]),
        0x0123_4567_89ab_cdef,
        "heap owner"
    );
    assert_eq!(le_word(&bytes[48..56]), 7, "relocation epoch");
    // phase | value_count << 32
    assert_eq!(
        le_word(&bytes[56..64]),
        u64::from(PHASE_EXCEPTIONAL_COMPLETION as u32) | (2u64 << 32),
        "phase and value count share one word"
    );
    // gc_ref_count | frame_size << 32
    assert_eq!(
        le_word(&bytes[64..72]),
        1 | (64u64 << 32),
        "gc ref count and frame size share one word"
    );
    // state_id | exit_tag << 32
    assert_eq!(
        le_word(&bytes[72..80]),
        7 | (u64::from(u32::MAX - 1) << 32),
        "state id and exit tag share one word"
    );
    // bytecode_version | function_id << 32
    assert_eq!(
        le_word(&bytes[80..88]),
        5 | (11u64 << 32),
        "bytecode version and function id share one word"
    );
    // `reserved` is a `u32` at offset 88 and the four bytes after it are struct
    // padding, so the version is read as a half-word: a full word there would
    // be reading bytes the record never wrote.
    assert_eq!(
        le_half(&bytes[88..92]),
        TRANSFER_WIRE_VERSION,
        "the wire version rides in the former reserved word"
    );
    assert_eq!(
        &bytes[96..104],
        &(values.as_ptr() as usize).to_le_bytes(),
        "the values pointer is the caller's own array"
    );
    assert_eq!(
        &bytes[104..112],
        &(refs.as_ptr() as usize).to_le_bytes(),
        "the gc_refs pointer is the caller's own array"
    );

    // One location, pinned the same way.
    let location = value_bytes(&values[1]);
    assert_eq!(le_half(&location[0..4]), 9, "value id");
    assert_eq!(le_half(&location[4..8]), LOC_KIND_STACK, "kind");
    assert_eq!(le_word(&location[8..16]), 0, "no register or constant");
    assert_eq!(
        le_half(&location[16..20]),
        (-16i32) as u32,
        "frame offset, negative below the frame pointer"
    );
    assert_eq!(
        le_half(&location[20..24]),
        PAYLOAD_TAG_PTR_ROOT,
        "the payload tag rides in the location's former reserved word"
    );
}

/// The decode half: the record the shared path spells reads back as exactly
/// the state the producer put in, and a record this reader cannot interpret
/// is refused rather than repaired.
#[test]
fn the_shared_path_decodes_what_it_encoded_and_refuses_what_it_cannot_read() {
    let identity = NativeExitIdentity {
        bytecode_version: 5,
        bytecode_hash: [0xAB; 32],
        heap_owner: 0x0123_4567_89ab_cdef,
        relocation_epoch: 7,
        function_id: 11,
    };
    let values = [
        tagged_value(3, -8, PAYLOAD_TAG_I64),
        tagged_value(9, -16, PAYLOAD_TAG_PTR_ROOT),
    ];
    let refs = [tagged_value(9, -16, PAYLOAD_TAG_PTR_ROOT)];
    let record = tagged_record(identity, &values, &refs, 64, 0xdead_beef);

    // Encode → decode: the same words come back.
    assert_eq!(record.wire_version(), TRANSFER_WIRE_VERSION);
    assert_eq!(record.check_wire_version(), Ok(TRANSFER_WIRE_VERSION));
    assert_eq!(record.value_locations(), Ok(&values[..]));
    assert_eq!(record.gc_ref_locations(), Ok(&refs[..]));
    assert_eq!(record.bytecode_pc, 0xdead_beef);
    assert_eq!(record.frame_size, 64);
    assert_eq!(record.state_id, 7);
    assert_eq!(record.function_id, 11);
    assert_eq!(record.phase, PHASE_EXCEPTIONAL_COMPLETION as u32);
    assert_eq!(
        check_payload_tags(&record),
        Ok(()),
        "both arrays agree that value 9 is a root handle"
    );

    // A pre-tag record carries no tags, so reading its words under the
    // tagged vocabulary would misread them. It is refused, not repaired.
    let mut untagged = record.clone();
    untagged.reserved = 0;
    let refusal = untagged
        .check_wire_version()
        .expect_err("a version-0 record is not this reader's");
    assert!(
        refusal.contains("transfer wire version 0"),
        "the refusal names the version it saw: {refusal}"
    );

    // A tag this reader does not know is a refusal, never a default. The
    // location array is the caller's own, so the stamp goes in there and the
    // record — which points at it — sees exactly what a producer would write.
    let mut stamped = values;
    stamped[1].reserved = 99;
    let mut unknown_tag = record.clone();
    unknown_tag.values = stamped.as_ptr();
    let refusal = check_payload_tags(&unknown_tag)
        .expect_err("an unknown payload tag is not a guess to make");
    assert!(
        refusal.contains("99"),
        "the refusal names the tag it could not read: {refusal}"
    );
}
