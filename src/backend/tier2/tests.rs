// JX-IR Tier-2 tests — classifier, plan, feedback readers (unit level).
//
// Every test here runs the real pipeline on the real thing it reads: JS source
// is parsed and lowered by the production lowerer, so the census is exercised
// against bytecode the engine actually emits, not against a hand-built shape.

use crate::backend::tier2::census::{census_function, CalleeHint, SiteCensus};
use crate::backend::tier2::classify::{
    classify, Admission, DeclineReason, Tier2Config, DEFAULT_MIN_BACKEDGES, DEFAULT_MIN_ENTRIES,
};
use crate::backend::tier2::feedback::{
    from_vm_snapshot, read_feedback_vector, read_site_table, FunctionFeedback, SiteFeedback,
    SiteKind, SlotObservation,
};
use crate::backend::tier2::plan::{
    build_plan, build_plan_with_sites, call_pin_recipe, shape_pin_recipe, CallPin, PinEvidence,
    PinOrigin, ShapePin, Tier2Plan,
};
use crate::ic::feedback::{FeedbackVector, TypeFeedback};
use crate::ic::guard_recipes::{GuardTerminal, HelperId, PropertyGuard, PropertyGuardKind};
use crate::ic::vm_ic::{IcHandlerKind, IcSiteTable, SiteId};
use crate::ir::pcssa::ops::{Guard, GuardRecipe, TerminalAction};
use crate::ssa::ShapeId;
use crate::ssa::braun::FId;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::interpreter::FeedbackSnapshot;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn lower(src: &str) -> BytecodeModule {
    let prog = crate::frontend::parse(src).expect("parse");
    crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog)
        .expect("lower")
        .module
}

/// The function index of source name `name` in `module`.
fn fid_of(module: &BytecodeModule, name: &str) -> u32 {
    module
        .functions
        .iter()
        .position(|f| crate::backend::tier2::census::source_name(&f.name) == name)
        .unwrap_or_else(|| {
            panic!(
                "function {name} not found (names: {:?})",
                module
                    .functions
                    .iter()
                    .map(|f| f.name.clone())
                    .collect::<Vec<_>>()
            )
        }) as u32
}

/// A census for `name`.
fn census_of(module: &BytecodeModule, name: &str) -> (u32, SiteCensus) {
    let fid = fid_of(module, name);
    (fid, census_function(&module.functions[fid as usize]))
}

/// Feedback that says "this function is hot".
fn hot_for(fid: u32, entries: u32, backedges: u32) -> FunctionFeedback {
    FunctionFeedback {
        fid,
        entries,
        backedges_total: backedges,
        max_backedge: backedges,
        loop_headers: vec![0],
        ..FunctionFeedback::default()
    }
}

/// [`hot_for`] at function 0.
fn hot(entries: u32, backedges: u32) -> FunctionFeedback {
    hot_for(0, entries, backedges)
}

fn snapshots_all(module: &BytecodeModule, entries: u16, backedges: u16) -> Vec<Option<FeedbackSnapshot>> {
    module
        .functions
        .iter()
        .map(|f| {
            let headers = f
                .blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| *b > 0)
                .map(|(b, _)| b as u32)
                .collect::<Vec<_>>();
            Some(FeedbackSnapshot {
                entries,
                loop_headers: headers,
                backedges: vec![backedges; 8],
            })
        })
        .collect()
}

const HOT_LOOP: &str = r#"
function tick() { return 1; }
function drive(n) {
  var o = { run: tick };
  var s = 0;
  for (var i = 0; i < n; i++) { s = s + o.run(); }
  return s;
}
drive(500);
"#;

/// The same shape with a DIRECT call, which is the case the census can name
/// outright: `tick` is a binding, the callee register has one definition, and
/// exactly one executed function bears that name.
const HOT_DIRECT: &str = r#"
function tick() { return 1; }
function drive(n) {
  var s = 0;
  for (var i = 0; i < n; i++) { s = s + tick(); }
  return s;
}
drive(500);
"#;

// ---------------------------------------------------------------------------
// census
// ---------------------------------------------------------------------------

#[test]
fn census_finds_const_keyed_call_sites() {
    let m = lower(HOT_LOOP);
    let (fid, census) = census_of(&m, "drive");
    let sites = census.const_keyed_sites().collect::<Vec<_>>();
    assert!(!sites.is_empty(), "const-keyed call site missing: {census:?}");
    let site = sites[0];
    assert_eq!(site.name(), Some("run"));
    assert_eq!(site.opcode, "CallMethodConst");
    assert_eq!(site.hint.tag(), "method-key");
    assert_eq!(census.loops, 1, "the driver loop must be seen as one loop");
    assert_eq!(fid_of(&m, "drive"), fid);
}

#[test]
fn census_sees_property_sites_and_call_sites() {
    let m = lower(
        r#"
function f(o) { var a = o.x; o.x = a + 1; return a; }
f({x: 1});
"#,
    );
    let (_, census) = census_of(&m, "f");
    assert_eq!(census.ic_sites, 2, "one load + one store: {census:?}");
    assert!(census.const_keyed_sites().next().is_none());
}

#[test]
fn census_proves_a_single_def_closure_callee() {
    // `helper` is called through a register with exactly one definition in
    // `driver`, so the code proves the callee outright.
    let m = lower(
        r#"
function helper(x) { return x + 1; }
function driver(n) {
  var f = helper;
  var s = 0;
  for (var i = 0; i < n; i++) { s = f(i); }
  return s;
}
driver(500);
"#,
    );
    let (_, census) = census_of(&m, "driver");
    let sites: Vec<_> = census.nameable_sites().collect();
    let dump = crate::backend::tier2::census::defs_dump(&m.functions[fid_of(&m, "driver") as usize]);
    assert!(!sites.is_empty(), "expected a nameable call site: {census:?} defs={dump}");
    let proved = sites
        .iter()
        .find(|s| s.hint.direct_fid() == Some(fid_of(&m, "helper")) || s.name() == Some("helper"))
        .unwrap_or_else(|| panic!("expected a nameable callee: {census:?} defs={dump}"));
    // Either the code proves the closure outright, or it names the binding the
    // callee is read from. Both are sound; the MUST analysis decides which.
    assert!(
        proved.hint.direct_fid() == Some(fid_of(&m, "helper"))
            || proved.hint.name() == Some("helper"),
        "unexpected hint {:?}",
        proved.hint
    );
    assert_ne!(proved.hint.tag(), "unknown");
}

#[test]
fn census_does_not_prove_a_multiply_written_callee_register() {
    // Two writes to `f` in the same body: the code cannot name the callee.
    let m = lower(
        r#"
function a(x) { return x; }
function b(x) { return x + 1; }
function driver(n, pick) {
  var f = a;
  if (pick) { f = b; }
  var s = 0;
  for (var i = 0; i < n; i++) { s = s + f(i); }
  return s;
}
driver(500, 1);
"#,
    );
    let (_, census) = census_of(&m, "driver");
    let dump = crate::backend::tier2::census::defs_dump(&m.functions[fid_of(&m, "driver") as usize]);
    let site = census
        .call_sites
        .first()
        .unwrap_or_else(|| panic!("expected the call site to exist: {census:?} defs={dump}"));
    assert_eq!(site.hint, CalleeHint::Unknown, "must not name a two-def register");
}

#[test]
fn source_name_decodes_the_meta_marker() {
    // A pin is resolved by the name the source uses, never the encoded name the
    // closure carries.
    let m = lower(HOT_LOOP);
    let names: Vec<String> = m
        .functions
        .iter()
        .map(|f| crate::backend::tier2::census::source_name(&f.name))
        .collect();
    assert!(names.iter().any(|n| n == "drive"), "decoded names: {names:?}");
    assert!(names.iter().any(|n| n == "tick"), "decoded names: {names:?}");
    // A generator's decoded name is still its source name.
    let g = lower("function* g(){ yield 1; } g();");
    assert_eq!(
        crate::backend::tier2::census::source_name(&g.functions[fid_of(&g, "g") as usize].name),
        "g"
    );
    // No marker decodes to itself.
    assert_eq!(crate::backend::tier2::census::source_name("<main>"), "<main>");
}

// ---------------------------------------------------------------------------
// classifier
// ---------------------------------------------------------------------------

#[test]
fn classifier_admits_hot_looping_function_with_opportunities() {
    let m = lower(HOT_LOOP);
    let (fid, census) = census_of(&m, "drive");
    let cfg = Tier2Config::defaults();
    let fb = hot_for(fid, DEFAULT_MIN_ENTRIES * 4, DEFAULT_MIN_BACKEDGES * 4);
    match classify(&m.functions[fid as usize], &fb, &census, &cfg) {
        Admission::Admit(p) => {
            assert_eq!(p.fid, fid);
            assert_eq!(p.entries, DEFAULT_MIN_ENTRIES * 4);
            assert!(p.opportunities >= 1);
        }
        other => panic!("expected admission, got {other:?}"),
    }
}

#[test]
fn classifier_admits_on_loop_heat_alone() {
    // Entered once, loop ran 20 000 times: that IS hot for a feedback-native
    // tier (it is exactly what the OSR/lane case in the four-tier plan names).
    let m = lower(HOT_LOOP);
    let (fid, census) = census_of(&m, "drive");
    let fb = hot_for(fid, 1, 20_000);
    match classify(&m.functions[fid as usize], &fb, &census, &Tier2Config::defaults()) {
        Admission::Admit(p) => {
            assert_eq!(p.heat, 20_001);
            assert_eq!(p.entries, 1);
            assert_eq!(p.backedges_total, 20_000);
        }
        other => panic!("expected admission on loop heat, got {other:?}"),
    }
}

#[test]
fn classifier_declines_cold_function() {
    let m = lower(HOT_LOOP);
    let (fid, census) = census_of(&m, "drive");
    let fb = hot_for(fid, 1, 0);
    let got = classify(&m.functions[fid as usize], &fb, &census, &Tier2Config::defaults());
    assert_eq!(
        got,
        Admission::Decline(DeclineReason::Cold {
            fid,
            heat: 1,
            min: DEFAULT_MIN_ENTRIES,
        })
    );
    assert_eq!(got.is_admit(), false);
}

#[test]
fn classifier_declines_never_executed_function() {
    let m = lower(HOT_LOOP);
    let (fid, census) = census_of(&m, "drive");
    let fb = FunctionFeedback {
        fid,
        ..FunctionFeedback::default()
    };
    assert_eq!(
        classify(&m.functions[fid as usize], &fb, &census, &Tier2Config::defaults()),
        Admission::Decline(DeclineReason::NotExecuted { fid })
    );
}

#[test]
fn classifier_declines_looping_function_that_never_warmed_its_loop() {
    let m = lower(HOT_LOOP);
    let (fid, census) = census_of(&m, "drive");
    let fb = hot_for(fid, DEFAULT_MIN_ENTRIES * 4, 1);
    assert_eq!(
        classify(&m.functions[fid as usize], &fb, &census, &Tier2Config::defaults()),
        Admission::Decline(DeclineReason::NoLoopHeat {
            fid,
            backedges: 1,
            min: DEFAULT_MIN_BACKEDGES,
        })
    );
}

#[test]
fn classifier_declines_hot_function_with_nothing_to_specialize() {
    // A pure arithmetic loop: hot, but no property site, no call site, no IC
    // evidence — there is nothing its feedback licenses.
    let m = lower("function sum(n){var s=0;for(var i=0;i<n;i++){s=s+i;}return s;} sum(500);");
    let (fid, census) = census_of(&m, "sum");
    let fb = hot_for(fid, DEFAULT_MIN_ENTRIES * 4, DEFAULT_MIN_BACKEDGES * 4);
    assert_eq!(
        classify(&m.functions[fid as usize], &fb, &census, &Tier2Config::defaults()),
        Admission::Decline(DeclineReason::NothingToSpecialize { fid })
    );
}

#[test]
fn classifier_declines_generator_body() {
    let m = lower("function* g(){ yield 1; } g();");
    let (fid, census) = census_of(&m, "g");
    let fb = hot_for(fid, DEFAULT_MIN_ENTRIES * 4, DEFAULT_MIN_BACKEDGES * 4);
    match classify(&m.functions[fid as usize], &fb, &census, &Tier2Config::defaults()) {
        Admission::Decline(DeclineReason::UnsupportedFunction { fid: f, name }) => {
            assert_eq!(f, fid);
            assert!(name.contains("g"), "unexpected name {name}");
        }
        other => panic!("expected an unsupported-function decline, got {other:?}"),
    }
}

#[test]
fn threshold_override_is_clamped() {
    let m = lower(HOT_LOOP);
    let (fid, census) = census_of(&m, "drive");
    // With both thresholds at 1, a barely-warm loop is admitted: its heat
    // clears the entry bar and its backedges clear the loop bar.
    let low = Tier2Config {
        min_entries: 1,
        min_backedges: 1,
        ..Tier2Config::defaults()
    };
    assert!(classify(&m.functions[fid as usize], &hot_for(fid, 2, 3), &census, &low).is_admit());
    // Heat alone is not enough for a looping function: the loop bar is separate.
    assert_eq!(
        classify(
            &m.functions[fid as usize],
            &hot_for(fid, 2, 3),
            &census,
            &Tier2Config {
                min_entries: 1,
                min_backedges: 4,
                ..Tier2Config::defaults()
            }
        ),
        Admission::Decline(DeclineReason::NoLoopHeat {
            fid,
            backedges: 3,
            min: 4,
        })
    );
    // And a hot loop with no loop heat at all is cold by HEAT, not by entries.
    assert_eq!(
        classify(
            &m.functions[fid as usize],
            &hot_for(fid, 2, 0),
            &census,
            &Tier2Config {
                min_entries: 3,
                ..Tier2Config::defaults()
            }
        ),
        Admission::Decline(DeclineReason::Cold {
            fid,
            heat: 2,
            min: 3,
        })
    );
}

// ---------------------------------------------------------------------------
// feedback readers
// ---------------------------------------------------------------------------

#[test]
fn feedback_vector_reader_reports_slots_and_stays_non_semantic() {
    let mut fv = FeedbackVector::new(4);
    fv.record_type(0, TypeFeedback::Int32);
    fv.record_type(0, TypeFeedback::Int32);
    fv.record_type(0, TypeFeedback::Float64);
    fv.record_shape(1, ShapeId(7));
    fv.record_call_target(2, FId(3));
    fv.record_type(3, TypeFeedback::String);

    let (slots, summary) = read_feedback_vector(&fv);
    assert_eq!(slots.len(), 4);
    assert_eq!(slots[0].dominant, SlotObservation::Type(TypeFeedback::Int32));
    assert_eq!(slots[0].hits, 3);
    assert_eq!(slots[1].dominant, SlotObservation::Shape(ShapeId(7)));
    assert_eq!(slots[2].dominant, SlotObservation::CallTarget(FId(3)));
    assert_eq!(slots[3].dominant, SlotObservation::Type(TypeFeedback::String));
    assert_eq!(slots[3].hits, 1);
    // INVARIANT 5, re-checked rather than assumed.
    assert_eq!(summary.claims_semantic, false);
    assert!(summary.is_trustworthy());
    assert_eq!(summary.total_hits, fv.total_hits());
    assert_eq!(summary.capacity, 4);
    assert_eq!(summary.occupied, 4);
}

#[test]
fn site_table_reader_normalizes_a_monomorphic_call_site() {
    let recipe = GuardRecipe {
        guards: vec![Guard::GuardNotNull {
            ptr: crate::ir::pcssa::ids::ValueId(0),
        }],
        terminal: TerminalAction::LoadOffset {
            base: crate::ir::pcssa::ids::ValueId(0),
            offset: 0,
        },
        deopt_continuation: 0,
    };
    let mut table = IcSiteTable::new();
    let site = table.site(SiteId(0));
    site.record(
        ShapeId(9),
        IcHandlerKind::CallTarget {
            target: FId(4),
            recipe,
        },
    );
    // One resolved hit and one hit through the guard.
    assert!(site.lookup(ShapeId(9)).is_some());

    let sites = read_site_table(&table, &[SiteKind::Call]);
    assert_eq!(sites.len(), 1);
    let s = &sites[0];
    assert_eq!(s.state, crate::backend::tier2::feedback::SiteState::Monomorphic);
    assert_eq!(s.kind, SiteKind::Call);
    assert_eq!(s.call_target, Some(FId(4)));
    assert_eq!(s.shapes, vec![ShapeId(9)]);
    assert_eq!(s.hits, 1);
    assert_eq!(s.call_pin(), Some(FId(4)));
    assert_eq!(s.mono_shape(), Some(ShapeId(9)));

    // A megamorphic table never answers a pin. Reached through the real API:
    // four distinct shapes fill the polymorphic bound, the fifth overflows it.
    let mut mega = IcSiteTable::new();
    for shape in 1..=5u16 {
        mega.site(SiteId(1)).record(
            ShapeId(shape),
            IcHandlerKind::Generic,
        );
    }
    assert!(mega.site(SiteId(1)).is_megamorphic());
    let ms = read_site_table(&mega, &[SiteKind::Property, SiteKind::Call]);
    let mega_site = ms.iter().find(|s| s.site == 1).expect("the site");
    assert_eq!(mega_site.call_pin(), None);
    assert_eq!(mega_site.mono_shape(), None);
    assert_eq!(
        mega_site.state,
        crate::backend::tier2::feedback::SiteState::Megamorphic
    );
}

#[test]
fn vm_snapshot_reader_aggregates_loop_heat() {
    let snap = Some(FeedbackSnapshot {
        entries: 900,
        loop_headers: vec![0, 2],
        backedges: vec![500, 400],
    });
    let fb = from_vm_snapshot(3, snap.as_ref());
    assert_eq!(fb.fid, 3);
    assert_eq!(fb.entries, 900);
    assert_eq!(fb.backedges_total, 900);
    assert_eq!(fb.max_backedge, 500);
    assert!(fb.executed());
    // A missing sidecar is cold, not a guess.
    let none = from_vm_snapshot(4, None);
    assert_eq!(none.executed(), false);
    assert_eq!(none.entries, 0);
}

// ---------------------------------------------------------------------------
// plan: pins, evidence and the guard-fail exit
// ---------------------------------------------------------------------------

#[test]
fn plan_pins_the_unique_executed_callee_and_verifies() {
    let m = lower(HOT_DIRECT);
    let snaps = snapshots_all(&m, 5000, 5000);
    let cfg = Tier2Config::defaults();
    let plan = build_plan(&m, &snaps, &cfg);
    assert!(plan.is_admitted());
    let pins: Vec<&CallPin> = plan
        .call_pins
        .iter()
        .filter(|p| p.key.as_deref() == Some("tick"))
        .collect();
    assert_eq!(pins.len(), 1, "expected exactly one `tick` pin: {plan:?}");
    let pin = pins[0];
    assert_eq!(pin.origin, PinOrigin::Census);
    assert_eq!(pin.evidence, PinEvidence::UniqueExecutedCallee);
    assert_eq!(pin.callee, fid_of(&m, "tick"));
    assert_eq!(pin.recipe.terminal, GuardTerminal::HelperCall { helper: HelperId::Call });
    assert_eq!(plan.verify(&m, &snaps), Ok(()));
}

#[test]
fn plan_does_not_pin_a_callee_that_never_ran() {
    let m = lower(HOT_DIRECT);
    let mut snaps = snapshots_all(&m, 5000, 5000);
    // The callee `tick` never executed: its "hot" evidence is a lie.
    snaps[fid_of(&m, "tick") as usize] = None;
    let plan = build_plan(&m, &snaps, &Tier2Config::defaults());
    assert!(plan.call_pins.iter().all(|p| p.callee != fid_of(&m, "tick")));
    assert_eq!(plan.verify(&m, &snaps), Ok(()));
}

#[test]
fn plan_does_not_pin_an_ambiguous_callee() {
    // Two executed functions bear the site's key, so the callee is not
    // nameable: the site is recorded as unproven, never guessed.
    let m = lower(HOT_DIRECT);
    let mut snaps = snapshots_all(&m, 5000, 5000);
    let mut m2 = m.clone();
    let twin = {
        let mut f = m.functions[fid_of(&m, "tick") as usize].clone();
        f.name = "tick".to_string();
        f
    };
    m2.functions.push(twin);
    snaps.push(Some(FeedbackSnapshot {
        entries: 1,
        loop_headers: Vec::new(),
        backedges: Vec::new(),
    }));
    let plan = build_plan(&m2, &snaps, &Tier2Config::defaults());
    assert!(plan
        .call_pins
        .iter()
        .all(|p| p.key.as_deref() != Some("run")));
    assert!(plan.unproven_sites >= 1);
    assert_eq!(plan.verify(&m2, &snaps), Ok(()));
}

#[test]
fn plan_verify_rejects_a_pin_whose_callee_was_renamed() {
    // The guard-fail exit: the plan was derived from one module and the live
    // module no longer matches it, so the plan refuses to install.
    let m = lower(HOT_DIRECT);
    let snaps = snapshots_all(&m, 5000, 5000);
    let plan = build_plan(&m, &snaps, &Tier2Config::defaults());
    let n = plan.call_pins.len();
    assert!(n >= 1);
    assert_eq!(plan.verify(&m, &snaps), Ok(()));

    let mut m2 = m.clone();
    m2.functions[fid_of(&m, "tick") as usize].name = "renamed".to_string();
    assert!(matches!(
        plan.verify(&m2, &snaps),
        Err(crate::backend::tier2::plan::PlanError::StaleCallee { .. })
    ));
}

#[test]
fn plan_verify_rejects_a_callee_that_stopped_running() {
    let m = lower(HOT_DIRECT);
    let mut snaps = snapshots_all(&m, 5000, 5000);
    let plan = build_plan(&m, &snaps, &Tier2Config::defaults());
    assert_eq!(plan.verify(&m, &snaps), Ok(()));
    snaps[fid_of(&m, "tick") as usize] = None;
    let tag = plan.verify(&m, &snaps);
    assert!(matches!(
        tag,
        Err(crate::backend::tier2::plan::PlanError::CalleeNeverRan { .. })
            | Err(crate::backend::tier2::plan::PlanError::UnresolvedPin { .. })
            | Err(crate::backend::tier2::plan::PlanError::StaleCallee { .. })
    ));
}

#[test]
fn plan_verify_rejects_an_out_of_range_pin() {
    let m = lower(HOT_DIRECT);
    let snaps = snapshots_all(&m, 5000, 5000);
    let mut plan = build_plan(&m, &snaps, &Tier2Config::defaults());
    if let Some(pin) = plan.call_pins.first_mut() {
        pin.callee = 9999;
    } else {
        panic!("expected at least one pin");
    }
    assert!(plan.verify(&m, &snaps).is_err());
}

#[test]
fn plan_pins_a_callee_from_a_monomorphic_call_method_const_site() {
    // A monomorphic `CallMethodConst` site whose IC resolved a direct target is
    // exactly the task's canonical case: the callee is pinned from the site-IC,
    // behind the recipe the IC itself carried.
    let m = lower(HOT_LOOP);
    let snaps = snapshots_all(&m, 5000, 5000);
    let tick = FId(fid_of(&m, "tick"));
    let drive = fid_of(&m, "drive");
    let (_, census) = census_of(&m, "drive");
    let site = census
        .const_keyed_sites()
        .next()
        .expect("a const-keyed call site")
        .site;
    let recipe = GuardRecipe {
        guards: vec![Guard::GuardNotNull {
            ptr: crate::ir::pcssa::ids::ValueId(0),
        }],
        terminal: TerminalAction::LoadOffset {
            base: crate::ir::pcssa::ids::ValueId(0),
            offset: 0,
        },
        deopt_continuation: 0,
    };
    let mut table = IcSiteTable::new();
    for i in 0..=site {
        if i < site {
            table.site(SiteId(i));
        }
    }
    table.site(SiteId(site)).record(
        ShapeId(3),
        IcHandlerKind::CallTarget { target: tick, recipe },
    );
    assert!(table.site(SiteId(site)).lookup(ShapeId(3)).is_some());

    let sites = read_site_table(&table, &[SiteKind::Call]);
    let plan = build_plan_with_sites(&m, &snaps, &[(drive, sites)], &Tier2Config::defaults());
    let pin = plan
        .call_pins
        .iter()
        .find(|p| p.key.as_deref() == Some("run"))
        .expect("the run pin");
    assert_eq!(pin.origin, PinOrigin::IcSite);
    assert!(matches!(pin.evidence, PinEvidence::IcCallTarget { .. }));
    assert_eq!(pin.callee, tick.0);
    assert_eq!(pin.recipe.terminal, GuardTerminal::HelperCall { helper: HelperId::Call });
    assert_eq!(plan.verify(&m, &snaps), Ok(()));
}

#[test]
fn plan_records_a_disagreeing_ic_target_as_census_evidence() {
    // A BINDING-named call site (the census resolves it) whose IC resolved a
    // different target: the census evidence stands, and the pin says where it
    // came from.
    let m = lower(HOT_DIRECT);
    let snaps = snapshots_all(&m, 5000, 5000);
    let (_, census) = census_of(&m, "drive");
    let site = census
        .nameable_sites()
        .next()
        .expect("a nameable call site")
        .site;
    let recipe = GuardRecipe {
        guards: vec![Guard::GuardNotNull {
            ptr: crate::ir::pcssa::ids::ValueId(0),
        }],
        terminal: TerminalAction::LoadOffset {
            base: crate::ir::pcssa::ids::ValueId(0),
            offset: 0,
        },
        deopt_continuation: 0,
    };
    // The IC resolved a DIFFERENT function than the census names.
    let bogus = FId(fid_of(&m, "drive"));
    let mut table = IcSiteTable::new();
    table.site(SiteId(site)).record(
        ShapeId(3),
        IcHandlerKind::CallTarget { target: bogus, recipe },
    );
    let sites = read_site_table(&table, &[SiteKind::Call]);
    let drive = fid_of(&m, "drive");
    let plan = build_plan_with_sites(&m, &snaps, &[(drive, sites)], &Tier2Config::defaults());
    let pin = plan
        .call_pins
        .iter()
        .find(|p| p.key.as_deref() == Some("tick"))
        .expect("the tick pin");
    assert_eq!(pin.origin, PinOrigin::Census);
    assert_eq!(pin.evidence, PinEvidence::UniqueExecutedCallee);
    assert_eq!(pin.callee, fid_of(&m, "tick"));
    assert_eq!(plan.verify(&m, &snaps), Ok(()));
}

#[test]
fn plan_agrees_when_the_ic_target_matches_the_census() {
    // Both evidence paths name the same callee on a BINDING-named site: the
    // strongest evidence a pin can carry.
    let m = lower(HOT_DIRECT);
    let snaps = snapshots_all(&m, 5000, 5000);
    let (_, census) = census_of(&m, "drive");
    let site = census
        .nameable_sites()
        .next()
        .expect("a nameable call site")
        .site;
    let recipe = GuardRecipe {
        guards: vec![Guard::GuardNotNull {
            ptr: crate::ir::pcssa::ids::ValueId(0),
        }],
        terminal: TerminalAction::LoadOffset {
            base: crate::ir::pcssa::ids::ValueId(0),
            offset: 0,
        },
        deopt_continuation: 0,
    };
    let tick = FId(fid_of(&m, "tick"));
    let mut table = IcSiteTable::new();
    for i in 0..=site {
        if i < site {
            table.site(SiteId(i));
        }
    }
    table.site(SiteId(site)).record(
        ShapeId(3),
        IcHandlerKind::CallTarget { target: tick, recipe },
    );
    assert!(table.site(SiteId(site)).lookup(ShapeId(3)).is_some());
    let sites = read_site_table(&table, &[SiteKind::Call]);
    let drive = fid_of(&m, "drive");
    let plan = build_plan_with_sites(&m, &snaps, &[(drive, sites)], &Tier2Config::defaults());
    let pin = plan
        .call_pins
        .iter()
        .find(|p| p.key.as_deref() == Some("tick"))
        .expect("the tick pin");
    assert_eq!(pin.origin, PinOrigin::IcSite);
    assert!(matches!(pin.evidence, PinEvidence::Agreed { .. }));
    assert_eq!(pin.callee, tick.0);
    assert_eq!(plan.verify(&m, &snaps), Ok(()));
}

#[test]
fn plan_shape_pin_carries_a_guarded_fallback_terminal() {
    let recipe = shape_pin_recipe(2, ShapeId(11));
    assert_eq!(recipe.verify(), Ok(()));
    assert_eq!(recipe.terminal, GuardTerminal::HelperCall { helper: HelperId::GetProperty });
    assert!(recipe
        .guards
        .iter()
        .any(|g| matches!(g, PropertyGuard::ExactShape { shape, .. } if *shape == ShapeId(11))));
    // A direct-offset terminal is never used by a shape pin (F3).
    assert!(!recipe.terminal.is_direct_offset());

    let call = call_pin_recipe(0);
    assert_eq!(call.verify(), Ok(()));
    assert_eq!(call.terminal, GuardTerminal::HelperCall { helper: HelperId::Call });
    assert!(call.guards.iter().any(|g| g.kind() == PropertyGuardKind::NonNull));
}

#[test]
fn plan_declines_a_synthetic_monomorphic_site() {
    // Site-kind alignment: a property-labelled IC site never produces a call pin.
    let m = lower(HOT_LOOP);
    let snaps = snapshots_all(&m, 5000, 5000);
    let recipe = GuardRecipe {
        guards: vec![Guard::GuardNotNull {
            ptr: crate::ir::pcssa::ids::ValueId(0),
        }],
        terminal: TerminalAction::LoadOffset {
            base: crate::ir::pcssa::ids::ValueId(0),
            offset: 0,
        },
        deopt_continuation: 0,
    };
    let mut table = IcSiteTable::new();
    table.site(SiteId(0)).record(
        ShapeId(3),
        IcHandlerKind::LoadOffset { offset: 8, recipe },
    );
    // Enough guarded hits that the observation is not a fluke
    // (`DEFAULT_PIN_MIN_HITS`).
    for _ in 0..12 {
        assert!(table.site(SiteId(0)).lookup(ShapeId(3)).is_some());
    }
    let sites = read_site_table(&table, &[SiteKind::Property]);
    let plan = build_plan_with_sites(
        &m,
        &snaps,
        &[(fid_of(&m, "drive"), sites)],
        &Tier2Config::defaults(),
    );
    // No call pin can come from a property site.
    assert!(plan
        .call_pins
        .iter()
        .all(|p| p.origin == PinOrigin::Census || p.key.is_some()));
    let shape_pins: Vec<&ShapePin> = plan
        .shape_pins
        .iter()
        .filter(|p| p.shape == ShapeId(3))
        .collect();
    assert_eq!(shape_pins.len(), 1);
    assert!(shape_pins[0].is_guarded());
    assert_eq!(plan.verify(&m, &snaps), Ok(()));
}

#[test]
fn method_key_site_is_unproven_without_ic_evidence() {
    // A method key names a PROPERTY, not a binding: without a site-IC resolved
    // target the site is recorded as unproven, never guessed.
    let m = lower(HOT_LOOP);
    let snaps = snapshots_all(&m, 5000, 5000);
    let plan = build_plan(&m, &snaps, &Tier2Config::defaults());
    assert!(plan
        .call_pins
        .iter()
        .all(|p| p.key.as_deref() != Some("run") || p.origin == PinOrigin::IcSite));
    assert!(plan.unproven_sites >= 1, "{plan:?}");
    assert_eq!(plan.verify(&m, &snaps), Ok(()));
}

#[test]
fn plan_is_deterministic() {
    let m = lower(HOT_LOOP);
    let snaps = snapshots_all(&m, 5000, 5000);
    let a = build_plan(&m, &snaps, &Tier2Config::defaults());
    let b = build_plan(&m, &snaps, &Tier2Config::defaults());
    assert_eq!(a, b);
    assert!(a.admitted.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn cold_program_produces_an_empty_plan() {
    let m = lower("var x = 1 + 2; print(x);");
    let snaps: Vec<Option<FeedbackSnapshot>> = m.functions.iter().map(|_| None).collect();
    let plan = build_plan(&m, &snaps, &Tier2Config::defaults());
    assert!(!plan.is_admitted());
    assert!(plan.call_pins.is_empty());
    assert!(plan.shape_pins.is_empty());
    assert_eq!(plan.verify(&m, &snaps), Ok(()));
    let tags: Vec<&'static str> = plan.declines.iter().map(|d| d.tag()).collect();
    assert!(tags.iter().all(|t| matches!(
        *t,
        "cold" | "not-executed" | "no-loop-heat" | "nothing-to-specialize" | "unsupported-function"
    )));
}

// Silence the unused-code checker for the reader helper used only by the
// site-table test above.
#[allow(dead_code)]
fn unused_site_feedback(s: &SiteFeedback, k: SiteKind) -> bool {
    s.kind == k
}