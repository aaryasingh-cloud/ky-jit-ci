// Contract tests for the CleanAdd lane — the object property ADD fast path
// (`this.field = v` on a fresh ordinary object) in
// `src/vm/ops_objects.rs::vm_fast_ordinary_clean_add`, reached from
// `src/vm/ops_classes.rs::vm_set_prop_walk`.
//
// The lane may only ever be a *shortcut to the same result*: identical own
// property order, shape, descriptor flags, `in` / `hasOwnProperty` answers,
// identical setter / getter / Proxy behaviour, and identical failures on a
// frozen / sealed / non-extensible receiver. Every case below is exercised
// twice — lane on and lane off (`set_clean_add_enabled(false)`; the single
// binary A/B switch `JX_CLEAN_ADD=0` flips the same flag) — and both runs are
// compared with
//
//   * each other, and
//   * `EXPECTED`, the log node v22.24.0 prints for the identical source.
//
// So a case the lane wrongly takes fails here, and so does a regression in the
// generic walk itself.

use jx_ir::runtime::value::Value;
use jx_ir::vm::ops_objects::{clean_add_stats, set_clean_add_enabled, set_clean_add_stats};
use jx_ir::vm::source::run_source;

/// The differential set. Shared with the binary benchmark, so the exact
/// program node and `jx` are compared on is the one this test runs.
const CONTRACT: &str = include_str!("../bench/jx/perf_clean_add_contract.js");

/// node v22.24.0 output of [`CONTRACT`] (`node bench/jx/perf_clean_add_contract.js`).
const EXPECTED: &str = "\
x,y
1|2
true
true
true|true|true
x,y
true
7|true|a
true
6
1
false|7
false|2
2|1|true
false|1
undefined|undefined|undefined
0|0|0
TypeError,TypeError,TypeError
pz=9,undefined
9
1|5|6
3|4
a|b|0,1|3
4|4
b,a,c,e,d
true
true
1|k
42
false|5
true|6
5997000";

/// The lane switch is process-global; serialise the tests that flip it.
static LANE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Hold the switch for one test and restore "lane on" afterwards.
struct Lane {
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl Lane {
    fn set(on: bool) -> Lane {
        let guard = LANE.lock().unwrap_or_else(|e| e.into_inner());
        set_clean_add_enabled(on);
        Lane { _guard: guard }
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        set_clean_add_enabled(true);
    }
}

/// Run the differential set and return the log it built.
///
/// `CONTRACT` ends by printing, so a top-level `return OUT.join("\n")` reads
/// the very same log the binary prints — the file itself stays a plain script
/// that node can run.
fn run_log() -> String {
    let src = format!("{CONTRACT}\nreturn OUT.join(\"\\n\");");
    run_string(&src)
}

fn run_string(src: &str) -> String {
    match run_source(src).unwrap_or_else(|e| panic!("source failed: {e}")) {
        Value::String(s) => s.to_string(),
        other => panic!("expected a String, got {other:?}"),
    }
}

#[test]
fn clean_add_lane_is_observably_identical_to_the_generic_walk() {
    let _lane = Lane::set(true);
    let hit = run_log();
    set_clean_add_enabled(false);
    let generic = run_log();
    set_clean_add_enabled(true);
    assert_eq!(
        generic, EXPECTED,
        "the generic add path must stay node-exact, independent of the lane"
    );
    assert_eq!(
        hit, EXPECTED,
        "the CleanAdd lane must be observably identical to the generic walk"
    );
}

#[test]
fn the_lane_is_actually_taken_for_the_constructor_pattern() {
    // A differential between two identical runs would be vacuous if the lane
    // never answered, so the counters prove it did: the 2000-iteration
    // `new Pair` churn at the end of the contract is 4000 adds, of which only
    // the first add of each (shape, prototype, key) triple derives the proof.
    let _lane = Lane::set(true);
    set_clean_add_stats(true);
    let (hit0, cold0) = clean_add_stats();
    let log = run_log();
    assert_eq!(log, EXPECTED);
    let (hit, cold) = clean_add_stats();
    assert!(
        hit > hit0 + 3000,
        "the constructor adds must hit the recorded proof: {hit0} -> {hit}"
    );
    assert!(cold > cold0, "the first add of each shape must derive it");
    // With the lane off nothing is counted at all: the generic walk ran.
    set_clean_add_enabled(false);
    let before = clean_add_stats();
    let _ = run_log();
    assert_eq!(clean_add_stats(), before, "lane off must not touch the lane");
}

#[test]
fn a_fresh_object_add_is_a_plain_writable_enumerable_configurable_field() {
    let _lane = Lane::set(true);
    let log = run_string(
        r#"
        function Pt(x, y) { this.x = x; this.y = y; }
        let p = new Pt(1, 2);
        let d = Object.getOwnPropertyDescriptor(p, "y");
        let keys = Object.keys(p).join(",");
        let lit = {x: 1, y: 2};
        let sameShape = Object.keys(lit).join(",") === keys;
        [keys, d.writable, d.enumerable, d.configurable, sameShape,
         ("y" in p), p.hasOwnProperty("y"), delete p.y, String(p.y)].join("|")
        "#,
    );
    // node: "x,y|true|true|true|true|true|true|true|undefined"
    assert_eq!(log, "x,y|true|true|true|true|true|true|true|undefined");
}

#[test]
fn an_add_after_a_prototype_mutation_is_not_cached_stale() {
    // The chain proof is keyed on the receiver's live [[Prototype]] and
    // re-validates every hop's shape and link, so a setter installed on the
    // prototype between two adds must be observed by the next add — and its
    // removal must be observed too.
    let _lane = Lane::set(true);
    let log = run_string(
        r#"
        function Pt(x) { this.x = x; }
        let a = new Pt(1);
        function addY(v) { let c = new Pt(v); c.y = v; return c; }
        let before = addY(1).hasOwnProperty("y");
        let proto = Object.getPrototypeOf(a);
        Object.defineProperty(proto, "y", {set(v) { this._y = v; }, configurable: true});
        let c1 = addY(2);
        let during = c1.hasOwnProperty("y") + ":" + c1._y;
        delete proto.y;
        let c2 = addY(3);
        let after = c2.hasOwnProperty("y") + ":" + c2.y;
        [before, during, after].join("|")
        "#,
    );
    assert_eq!(log, "true|false:2|true:3");
}
