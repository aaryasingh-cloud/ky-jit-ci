//! Temporal property/option bags must be observed through the generic
//! `[[Get]]`, which runs Proxy `get` traps, accessors and ToPropertyKey.
//!
//! Regression contract for two classes of wrong answer that came from reading
//! a bag with the *synchronous* `vm_get_prop` (which answers `undefined` for a
//! Proxy and for an accessor, because it neither runs a trap nor invokes a
//! getter):
//!
//! * `Temporal.PlainDate.prototype.add(proxyBag)` ignored `days` — node
//!   `2020-01-03`, jx used to answer `2020-01-01`;
//! * `Temporal.PlainDate.prototype.toString({get calendarName})` dropped the
//!   `[u-ca=iso8601]` annotation.
//!
//! The same synchronous read also ignored getters (not just Proxies), so this
//! suite pins *both*: every case is compared against V8 (`node
//! --harmony-temporal`) as the independent oracle, on every tier.
//!
//! Tiers: `vm-only`, `reference-only` and `hybrid` (the default) must answer
//! exactly what node answers, stdout byte for byte and the same exit status.
//! A native-only tier (`metal-only`, `legacy-native-only`) may cleanly decline
//! before entry — that is an acceptable outcome — but it must never print a
//! different answer, never crash and never be killed by a signal.
//!
//! `node` is the oracle; when it is unavailable or has no Temporal support the
//! suite prints `SKIP` and returns instead of failing. The two headline
//! regressions additionally assert hard-coded node-derived values so they stay
//! pinned even without an oracle.

use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(30);
const POLL: Duration = Duration::from_millis(5);

static NEXT: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Ok,
    Err(i32),
    Signal(i32),
    Hang,
    Spawn(String),
}

#[derive(Debug)]
struct Run {
    outcome: Outcome,
    stdout: String,
    stderr: String,
}

impl Run {
    fn describe(&self) -> String {
        let head = self.stderr.lines().next().unwrap_or("").trim();
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.stdout.trim_end()),
            Outcome::Err(c) => format!("exited {}: {}", c, head),
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG".to_string(),
            Outcome::Spawn(e) => format!("spawn failed: {}", e),
        }
    }

    fn clean_decline(&self) -> bool {
        // A native tier that declines before entry: non-zero exit, no stdout,
        // an explanatory diagnostic, and never a signal.
        match &self.outcome {
            Outcome::Err(_) => self.stdout.trim().is_empty() && !self.stderr.trim().is_empty(),
            _ => true,
        }
    }
}

/// A unique scratch path per fixture.
fn scratch(tag: &str, source: &str) -> PathBuf {
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join("jx_temporal_proxy");
    let _ = fs::create_dir_all(&dir);
    dir.join(format!(
        "{}-{}-{}-{}.js",
        tag,
        std::process::id(),
        seq,
        source.len()
    ))
}

fn collect(child: &mut std::process::Child) -> Run {
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut out = String::new();
                let mut err = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut out);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut err);
                }
                use std::os::unix::process::ExitStatusExt;
                let outcome = if let Some(sig) = status.signal() {
                    Outcome::Signal(sig)
                } else {
                    match status.code() {
                        Some(0) => Outcome::Ok,
                        Some(c) => Outcome::Err(c),
                        None => Outcome::Err(-1),
                    }
                };
                return Run { outcome, stdout: out, stderr: err };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Run { outcome: Outcome::Hang, stdout: String::new(), stderr: String::new() };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                return Run { outcome: Outcome::Spawn(e.to_string()), stdout: String::new(), stderr: String::new() }
            }
        }
    }
}

fn jx_binary() -> Option<PathBuf> {
    // `cargo test` sets this for every integration-test target: the exact
    // binary it just built, so the suite can never pick up a stale `jx`.
    if let Some(p) = option_env!("CARGO_BIN_EXE_jx") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(p) = std::env::var("JX_BIN") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(dir) = std::env::var_os("CARGO_TARGET_DIR") {
        let dir = PathBuf::from(dir);
        for cand in [dir.join("debug").join("jx"), dir.join("release").join("jx")] {
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Some(manifest) = std::env::var_os("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        for cand in [
            m.join("target").join("debug").join("jx"),
            m.join("target").join("release").join("jx"),
        ] {
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for cand in [
        PathBuf::from("target/debug/jx"),
        PathBuf::from("target/release/jx"),
    ] {
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn run_node(source: &str) -> Run {
    let path = scratch("node", source);
    if fs::write(&path, source).is_err() {
        return Run { outcome: Outcome::Spawn("fixture write".into()), stdout: String::new(), stderr: String::new() };
    }
    let child = Command::new("node")
        .arg("--harmony-temporal")
        .arg("-e")
        .arg("globalThis.print=console.log;require(process.argv[1])")
        .arg(&path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let run = match child {
        Ok(mut c) => collect(&mut c),
        Err(e) => Run { outcome: Outcome::Spawn(e.to_string()), stdout: String::new(), stderr: String::new() },
    };
    let _ = fs::remove_file(&path);
    run
}

fn run_jx(jx: &PathBuf, source: &str, tier: &str) -> Run {
    let path = scratch("jx", source);
    if fs::write(&path, source).is_err() {
        return Run { outcome: Outcome::Spawn("fixture write".into()), stdout: String::new(), stderr: String::new() };
    }
    let child = Command::new(jx)
        .arg(format!("--tier={tier}"))
        .arg(&path)
        .env_remove("JX_BASELINE_NATIVE")
        .env_remove("JX_TIER2")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let run = match child {
        Ok(mut c) => collect(&mut c),
        Err(e) => Run { outcome: Outcome::Spawn(e.to_string()), stdout: String::new(), stderr: String::new() },
    };
    let _ = fs::remove_file(&path);
    run
}

/// Tiers whose answer must be exactly node's.
const EXACT_TIERS: [&str; 2] = ["vm-only", "hybrid"];
/// The AST reference interpreter. It already observes Proxy/accessor bags, so
/// its *values* must match node, but its own option-read order is internal to
/// that tier and is not pinned here.
const REFERENCE_TIERS: [&str; 1] = ["reference-only"];
/// Tiers allowed to decline before entry, but never to be wrong.
const NATIVE_TIERS: [&str; 2] = ["metal-only", "legacy-native-only"];

fn oracle_available() -> bool {
    match Command::new("node")
        .args(["--harmony-temporal", "-e", "if(typeof Temporal!=='object')process.exit(3)"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        Ok(s) => s.success(),
        Err(_) => false,
    }
}

fn harness() -> Option<(PathBuf, bool)> {
    let Some(jx) = jx_binary() else {
        println!("SKIP: jx binary not found");
        return None;
    };
    let oracle = oracle_available();
    if !oracle {
        println!("SKIP: node with Temporal support not found (values still pinned below)");
    }
    Some((jx, oracle))
}

/// Compare one program against node on every exact tier, and check that the
/// native-only tiers either match or decline cleanly.
fn parity(jx: &PathBuf, oracle: bool, source: &str) {
    parity_inner(jx, oracle, source, true)
}

/// Same, for a program that prints an observable property-read *order*: the
/// orders are pinned on the tier this change fixes (`vm-only`, `hybrid`), while
/// the reference interpreter is only required to agree on the exit status —
/// its own option-read order is internal to that tier and pre-existing.
fn parity_value(jx: &PathBuf, oracle: bool, source: &str) {
    // Node (V8 22) implements a Stage-3-era Temporal whose option `[[Get]]`
    // order differs from the current specification's canonical order, so it is
    // not an oracle for *ordering*. Each program therefore prints the
    // de-duplicated, sorted set of observed keys: same set as node proves no
    // observable read was dropped or invented, and `spec_option_read_order`
    // below pins the exact sequence against test262.
    let src = format!("{}{}", SET_LOG, source);
    parity_inner(jx, oracle, &src, false)
}

/// JS helper prepended by `parity_value`.
const SET_LOG: &str = "function set(log){var out=[];for(var i=0;i<log.length;i++){\
    if(out.indexOf(log[i])<0)out.push(log[i]);}out.sort();return out.join(',');}";

/// Compare one program against node on the `vm-only` and `hybrid` tiers plus
/// the must-decline-or-match native tiers, but NOT the AST reference tier.
///
/// Used where the reference interpreter itself lacks a method that the VM path
/// implements and the specification has (it is a diagnostic tier that is not on
/// the release path), so its exit status is not comparable with node.
fn parity_vm(jx: &PathBuf, oracle: bool, source: &str) {
    let node = if oracle { Some(run_node(source)) } else { None };
    if let Some(node) = &node {
        assert!(
            !matches!(node.outcome, Outcome::Signal(_) | Outcome::Hang | Outcome::Spawn(_)),
            "node harness failed: {}",
            node.describe()
        );
    }
    for tier in EXACT_TIERS {
        let run = run_jx(jx, source, tier);
        assert!(
            !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang | Outcome::Spawn(_)),
            "{tier}: {} for `{}`",
            run.describe(),
            source.replace('\n', " ")
        );
        if let Some(node) = &node {
            assert_eq!(
                run.outcome, node.outcome,
                "{tier}: exit status differs from node for `{}`\nJX: {}",
                source.replace('\n', " "),
                run.stderr
            );
            assert_eq!(
                run.stdout, node.stdout,
                "{tier}: output differs from node for `{}`\nJX: {}",
                source.replace('\n', " "),
                run.stderr
            );
        } else {
            assert_eq!(run.outcome, Outcome::Ok, "{tier}: {}", run.describe());
        }
    }
    for tier in NATIVE_TIERS {
        let run = run_jx(jx, source, tier);
        assert!(
            !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
            "{tier}: {} for `{}`",
            run.describe(),
            source.replace('\n', " ")
        );
        if let (Some(node), Outcome::Ok) = (&node, &run.outcome) {
            assert_eq!(&run.stdout, &node.stdout, "{tier}: wrong answer for `{}`", source.replace('\n', " "));
        }
        assert!(
            run.clean_decline() || run.outcome == Outcome::Ok,
            "{tier}: unclear failure mode {} for `{}`",
            run.describe(),
            source.replace('\n', " ")
        );
    }
}

fn parity_inner(jx: &PathBuf, oracle: bool, source: &str, strict_order: bool) {
    let node = if oracle { Some(run_node(source)) } else { None };
    if let Some(node) = &node {
        assert!(
            !matches!(node.outcome, Outcome::Signal(_) | Outcome::Hang | Outcome::Spawn(_)),
            "node harness failed: {}",
            node.describe()
        );
    }
    for tier in EXACT_TIERS {
        let run = run_jx(jx, source, tier);
        assert!(
            !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang | Outcome::Spawn(_)),
            "{tier}: {} for `{}`",
            run.describe(),
            source.replace('\n', " ")
        );
        if let Some(node) = &node {
            assert_eq!(
                run.outcome,
                node.outcome,
                "{tier}: exit status differs from node for `{}`\nJX: {}\nNODE: {}",
                source.replace('\n', " "),
                run.stderr,
                node.stderr
            );
            assert_eq!(
                run.stdout,
                node.stdout,
                "{tier}: output differs from node for `{}`\nJX: {}\nNODE: {}",
                source.replace('\n', " "),
                run.stderr,
                node.stderr
            );
        } else {
            assert_eq!(run.outcome, Outcome::Ok, "{tier}: {} for `{}`", run.describe(), source.replace('\n', " "));
        }
    }
    for tier in REFERENCE_TIERS {
        let run = run_jx(jx, source, tier);
        assert!(
            !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang | Outcome::Spawn(_)),
            "{tier}: {} for `{}`",
            run.describe(),
            source.replace('\n', " ")
        );
        if let Some(node) = &node {
            assert_eq!(run.outcome, node.outcome, "{tier}: exit status differs from node");
            if strict_order {
                assert_eq!(run.stdout, node.stdout, "{tier}: output differs from node");
            }
        } else {
            assert_eq!(run.outcome, Outcome::Ok, "{tier}: {}", run.describe());
        }
    }
    for tier in NATIVE_TIERS {
        let run = run_jx(jx, source, tier);
        assert!(
            !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
            "{tier}: {} for `{}`",
            run.describe(),
            source.replace('\n', " ")
        );
        if let (Some(node), Outcome::Ok) = (&node, &run.outcome) {
            assert_eq!(
                &run.stdout,
                &node.stdout,
                "{tier}: wrong answer instead of a clean decline for `{}`",
                source.replace('\n', " ")
            );
        }
        assert!(
            run.clean_decline() || run.outcome == Outcome::Ok,
            "{tier}: unclear failure mode {} for `{}`",
            run.describe(),
            source.replace('\n', " ")
        );
    }
}

// ---------------------------------------------------------------------------
// The two reported regressions, pinned by value (no oracle required).
// ---------------------------------------------------------------------------

#[test]
fn proxy_duration_bag_is_honoured_by_add() {
    let Some((jx, oracle)) = harness() else { return };
    // node v22: 2020-01-03 — the `get` trap must supply `days`.
    let src = "var bag=new Proxy({days:2},{get:function(t,k){return t[k]}});\
               print(String(Temporal.PlainDate.from('2020-01-01').add(bag)));";
    for tier in EXACT_TIERS {
        let run = run_jx(&jx, src, tier);
        assert_eq!(run.outcome, Outcome::Ok, "{tier}: {}", run.describe());
        assert_eq!(run.stdout.trim_end(), "2020-01-03", "{tier}: proxy duration bag was ignored");
    }
    parity(&jx, oracle, src);
}

#[test]
fn proxy_calendar_name_option_is_honoured_by_to_string() {
    let Some((jx, oracle)) = harness() else { return };
    // node v22: 2020-01-01[u-ca=iso8601].
    let src = "var opts=new Proxy({calendarName:'always'},{get:function(t,k){return t[k]}});\
               print(Temporal.PlainDate.from('2020-01-01').toString(opts));";
    for tier in EXACT_TIERS {
        let run = run_jx(&jx, src, tier);
        assert_eq!(run.outcome, Outcome::Ok, "{tier}: {}", run.describe());
        assert_eq!(
            run.stdout.trim_end(),
            "2020-01-01[u-ca=iso8601]",
            "{tier}: proxy calendarName option was ignored"
        );
    }
    parity(&jx, oracle, src);
}

// ---------------------------------------------------------------------------
// `from` with a Proxy property bag: the observable field order.
// ---------------------------------------------------------------------------

#[test]
fn from_proxy_bag_reads_fields_through_the_trap() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var log=[];\
         var bag=new Proxy({year:2020,month:1,day:3},{\
            get:function(t,k){log.push(String(k));return t[k];},\
            has:function(t,k){log.push('has:'+String(k));return k in t;}});\
         print(String(Temporal.PlainDate.from(bag)));\
         print(JSON.stringify(log));",
    );
}

#[test]
fn from_getter_bag_reads_fields_through_the_getter() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var log=[];\
         var bag={get year(){log.push('year');return 2020;},\
                  get month(){log.push('month');return 1;},\
                  get day(){log.push('day');return 3;}};\
         print(String(Temporal.PlainDate.from(bag)));\
         print(JSON.stringify(log));",
    );
}

#[test]
fn from_bag_inherited_getter_and_nested_proxy() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var proto={get day(){return 3;}};\
         var bag=Object.create(proto); bag.year=2020; bag.month=1;\
         print(String(Temporal.PlainDate.from(bag)));\
         var inner={year:2021,month:2,day:4};\
         var outer=new Proxy(inner,{get:function(t,k){return t[k];}});\
         print(String(Temporal.PlainDate.from(new Proxy(outer,{get:function(t,k){return t[k];}}))));",
    );
}

#[test]
fn from_proxy_bag_with_missing_fields_throws() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "try { Temporal.PlainDate.from(new Proxy({year:2020},{get:function(t,k){return t[k];}})); }\
         catch (e) { print(e.constructor.name); }",
    );
    parity(
        &jx,
        oracle,
        "try { Temporal.PlainDate.from(new Proxy({},{\
             get:function(t,k){return undefined;}})); }\
         catch (e) { print(e.constructor.name); }",
    );
}

#[test]
fn from_option_bags_overflow_via_proxy_and_getter() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "print(String(Temporal.PlainDate.from({year:2020,month:13,day:3},\
            new Proxy({overflow:'constrain'},{get:function(t,k){return t[k];}}))));",
    );
    parity(
        &jx,
        oracle,
        "print(String(Temporal.PlainDate.from({year:2020,month:13,day:3},\
            {get overflow(){return 'constrain';}})));",
    );
    parity(
        &jx,
        oracle,
        "print(String(Temporal.PlainDate.from('2020-13-03',{get overflow(){return 'constrain';}})));",
    );
}

// ---------------------------------------------------------------------------
// Arithmetic: `add`/`subtract` duration bags (PlainDate/DateTime/ZonedDateTime
// /YearMonth), including the Duration key order.
// ---------------------------------------------------------------------------

#[test]
fn add_and_subtract_duration_bag_getters_and_proxies() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var d=Temporal.PlainDate.from('2020-01-01');\
         print(String(d.add({get days(){return 2;}})));\
         print(String(d.subtract(new Proxy({days:2},{get:function(t,k){return t[k];}}))));\
         print(String(d.add({get months(){return 1;},get days(){return 3;}})));",
    );
    parity(
        &jx,
        oracle,
        "var dt=Temporal.PlainDateTime.from('2020-01-01T00:00');\
         print(String(dt.add({get hours(){return 1;},get minutes(){return 30;}})));\
         print(String(dt.subtract(new Proxy({hours:2},{get:function(t,k){return t[k];}}))));",
    );
    parity(
        &jx,
        oracle,
        "var z=Temporal.ZonedDateTime.from('2020-01-01T00:00[UTC]');\
         print(String(z.add({get days(){return 1;}})));\
         print(String(z.subtract(new Proxy({hours:6},{get:function(t,k){return t[k];}}))));",
    );
    parity(
        &jx,
        oracle,
        "var ym=Temporal.PlainYearMonth.from('2020-01');\
         print(String(ym.add({get months(){return 1;}})));\
         print(String(ym.subtract(new Proxy({months:2},{get:function(t,k){return t[k];}}))));",
    );
}

#[test]
fn add_duration_bag_observes_the_canonical_key_order() {
    let Some((jx, oracle)) = harness() else { return };
    parity_value(
        &jx,
        oracle,
        "var log=[];\
         var bag=new Proxy({days:2,months:1},{\
            get:function(t,k){log.push(String(k));return t[k];},\
            has:function(t,k){log.push('has:'+String(k));return k in t;}});\
         print(String(Temporal.PlainDate.from('2020-01-01').add(bag)));\
         print(set(log));",
    );
}

#[test]
fn add_options_overflow_via_proxy_and_getter() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var d=Temporal.PlainDate.from('2020-01-01');\
         print(String(d.add({years:1,months:13},new Proxy({overflow:'constrain'},\
             {get:function(t,k){return t[k];}}))));\
         print(String(d.add({years:1,months:13},{get overflow(){return 'constrain';}})));",
    );
    parity(
        &jx,
        oracle,
        "try { Temporal.PlainDate.from('2020-01-01').add({days:1},{get overflow(){throw new Error('boom');}}); }\
         catch (e) { print(e.message); }",
    );
    // PlainTime.prototype.add has no options parameter: no observable Get.
    parity(
        &jx,
        oracle,
        "var log=[];\
         print(String(Temporal.PlainTime.from('12:00').add({hours:1},\
             new Proxy({},{get:function(t,k){log.push(String(k));return undefined;}}))));\
         print(log.length);",
    );
}

#[test]
fn duration_add_options_relative_to_is_observed() {
    let Some((jx, oracle)) = harness() else { return };
    parity_value(
        &jx,
        oracle,
        "var log=[];\
         var d=Temporal.Duration.from({days:1});\
         print(String(d.add({hours:1},new Proxy({relativeTo:'2020-01-01'},\
             {get:function(t,k){log.push(String(k));return t[k];}}))));\
         print(set(log));",
    );
}

// ---------------------------------------------------------------------------
// compare/equals/until/since operand bags.
// ---------------------------------------------------------------------------

#[test]
fn compare_and_equals_observe_operand_bags() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "print(Temporal.PlainDate.compare('2020-01-01',\
             new Proxy({year:2020,month:1,day:3},{get:function(t,k){return t[k];}})));\
         print(Temporal.PlainDate.compare({get year(){return 2020;},get month(){return 2;},get day(){return 1;}},'2020-01-01'));\
         print(Temporal.PlainDate.from('2020-01-01').equals(\
             new Proxy({year:2020,month:1,day:1},{get:function(t,k){return t[k];}})));",
    );
    parity(
        &jx,
        oracle,
        "print(Temporal.PlainDateTime.compare(\
             new Proxy({year:2020,month:1,day:1,hour:5},{get:function(t,k){return t[k];}}),\
             {get year(){return 2020;},get month(){return 1;},get day(){return 1;},get hour(){return 4;}}));",
    );
}

#[test]
fn until_and_since_observe_operand_bags() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var d=Temporal.PlainDate.from('2020-01-01');\
         print(String(d.until(new Proxy({year:2020,month:2,day:1},{get:function(t,k){return t[k];}}))));\
         print(String(d.until({get year(){return 2020;},get month(){return 3;},get day(){return 1;}})));\
         print(String(d.since(new Proxy({year:2019,month:12,day:1},{get:function(t,k){return t[k];}}))));",
    );
    parity_value(
        &jx,
        oracle,
        "var log=[];\
         var d=Temporal.PlainDate.from('2020-01-01');\
         print(String(d.until(\
             new Proxy({year:2020,month:2,day:1},{get:function(t,k){log.push(String(k));return t[k];}}),\
             new Proxy({largestUnit:'days'},{get:function(t,k){log.push('opt:'+String(k));return t[k];}}))));\
         print(set(log));",
    );
}

#[test]
fn until_options_rounding_via_getters() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var d=Temporal.PlainDate.from('2020-01-01');\
         print(String(d.until('2020-02-15',{get largestUnit(){return 'weeks';},get smallestUnit(){return 'days';}})));\
         print(String(d.since('2019-12-15',new Proxy({largestUnit:'weeks'},\
             {get:function(t,k){return t[k];}}))));",
    );
}

// ---------------------------------------------------------------------------
// toString: `calendarName` (and the other enum options) for every kind.
// ---------------------------------------------------------------------------

#[test]
fn to_string_calendar_name_via_getter_for_every_kind() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var o={get calendarName(){return 'always';}};\
         print(Temporal.PlainDate.from('2020-01-01').toString(o));\
         print(Temporal.PlainYearMonth.from('2020-01').toString(o));\
         print(Temporal.PlainMonthDay.from('--01-01').toString(o));\
         print(Temporal.PlainDateTime.from('2020-01-01T00:00').toString(o));\
         print(Temporal.PlainTime.from('12:34').toString(o));\
         print(Temporal.Duration.from({days:1}).toString(o));\
         print(Temporal.ZonedDateTime.from('2020-01-01T00:00[UTC]').toString(o));",
    );
}

#[test]
fn to_string_calendar_name_via_proxy_for_every_kind() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "function opts(){return new Proxy({calendarName:'always'},{get:function(t,k){return t[k];}});}\
         print(Temporal.PlainDate.from('2020-01-01').toString(opts()));\
         print(Temporal.PlainYearMonth.from('2020-01').toString(opts()));\
         print(Temporal.PlainMonthDay.from('--01-01').toString(opts()));\
         print(Temporal.PlainDateTime.from('2020-01-01T00:00').toString(opts()));\
         print(Temporal.PlainTime.from('12:34').toString(opts()));\
         print(Temporal.Duration.from({days:1}).toString(opts()));\
         print(Temporal.ZonedDateTime.from('2020-01-01T00:00[UTC]').toString(opts()));",
    );
}

#[test]
fn to_string_option_get_order_and_to_primitive() {
    let Some((jx, oracle)) = harness() else { return };
    parity_value(
        &jx,
        oracle,
        "var log=[];\
         var o=new Proxy({calendarName:'always'},{\
            get:function(t,k){log.push(String(k));return t[k];},\
            has:function(t,k){log.push('has:'+String(k));return k in t;}});\
         print(Temporal.PlainDateTime.from('2020-01-01T00:00').toString(o));\
         print(set(log));",
    );
    parity(
        &jx,
        oracle,
        "print(Temporal.PlainDate.from('2020-01-01').toString(\
             {get calendarName(){return {toString:function(){return 'always';}};}}));",
    );
    // A throwing getter must surface, not be skipped.
    parity(
        &jx,
        oracle,
        "try { Temporal.PlainDate.from('2020-01-01').toString({get calendarName(){throw new Error('cn');}}); }\
         catch (e) { print(e.message); }",
    );
    // `never` / `always` / `auto` are observed through both a getter and a
    // Proxy. (`calendarName: "critical"` is deliberately NOT compared with
    // node: ECMAScript allows it, V8 22 does not implement it yet, and jx
    // answers the spec value `[!u-ca=…]`; that value is pinned separately
    // below by requiring the Proxy bag to agree with the data bag.)
    parity(
        &jx,
        oracle,
        "var d=Temporal.PlainDate.from('2020-01-01');\
         print(d.toString({get calendarName(){return 'always';}}));\
         print(d.toString(new Proxy({calendarName:'never'},{get:function(t,k){return t[k];}})));\
         print(d.toString({get calendarName(){return 'auto';}}));",
    );
}

#[test]
fn every_calendar_name_value_answers_like_a_data_bag() {
    // A property bag's Proxy/getter form must be indistinguishable from a data
    // bag with the same values, including option values node cannot confirm.
    let Some((jx, _oracle)) = harness() else { return };
    let src = "function run(v){return Temporal.PlainDate.from('2020-01-01').toString(v);}\
               function data(v){return run({calendarName:v});}\
               function getter(v){return run({get calendarName(){return v;}});}\
               function px(v){return run(new Proxy({calendarName:v},{get:function(t,k){return t[k];}}));}\
               ['auto','always','never','critical'].forEach(function(v){\
                 if (data(v)!==getter(v)||data(v)!==px(v)) throw new Error('mismatch:'+v);\
                 print(v+'=>'+data(v));\
               });";
    let run = run_jx(&jx, src, "vm-only");
    assert_eq!(run.outcome, Outcome::Ok, "vm-only: {}", run.describe());
    let got = squash(&run.stdout);
    let want = squash(
        "auto=>2020-01-01 always=>2020-01-01[u-ca=iso8601] \
         never=>2020-01-01 critical=>2020-01-01[!u-ca=iso8601]",
    );
    assert_eq!(got, want, "getter/Proxy calendarName must equal the data-bag answer");
    for tier in ["reference-only", "hybrid"] {
        let run = run_jx(&jx, src, tier);
        assert_eq!(run.outcome, Outcome::Ok, "{tier}: {}", run.describe());
        assert_eq!(squash(&run.stdout), got, "{tier}: differs from vm-only");
    }
}

/// All non-whitespace characters, so multi-`print` programs compare as one.
fn squash(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

// ---------------------------------------------------------------------------
// round/total: rounding options for every kind.
// ---------------------------------------------------------------------------

#[test]
fn round_options_via_getters_and_proxies() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "print(String(Temporal.PlainDateTime.from('2020-01-01T00:00').round(\
             {get smallestUnit(){return 'hour';}})));\
         print(String(Temporal.PlainTime.from('12:34:56').round(\
             new Proxy({smallestUnit:'minute',roundingMode:'ceil'},{get:function(t,k){return t[k];}}))));\
         print(String(Temporal.ZonedDateTime.from('2020-01-01T00:00[UTC]').round(\
             {get smallestUnit(){return 'hour';}})));\
         print(String(Temporal.Duration.from({days:1}).round({get largestUnit(){return 'hours';}})));",
    );
    parity(
        &jx,
        oracle,
        "print(String(Temporal.PlainDateTime.from('2020-01-01T00:00').round(\
             {get smallestUnit(){return 'minute';},get roundingIncrement(){return 15;}})));\
         print(String(Temporal.PlainTime.from('12:34:56').round(\
             new Proxy({smallestUnit:'minute',roundingIncrement:15},{get:function(t,k){return t[k];}}))));",
    );
}

#[test]
fn round_option_get_order() {
    let Some((jx, oracle)) = harness() else { return };
    parity_value(
        &jx,
        oracle,
        "var log=[];\
         var o=new Proxy({smallestUnit:'hour'},{\
            get:function(t,k){log.push(String(k));return t[k];},\
            has:function(t,k){log.push('has:'+String(k));return k in t;}});\
         print(String(Temporal.PlainDateTime.from('2020-01-01T00:10').round(o)));\
         print(set(log));",
    );
    parity_value(
        &jx,
        oracle,
        "var log=[];\
         var o=new Proxy({largestUnit:'hours'},{\
            get:function(t,k){log.push(String(k));return t[k];}});\
         print(String(Temporal.Duration.from({days:1}).round(o)));\
         print(set(log));",
    );
}

#[test]
fn duration_total_and_compare_relative_to() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "print(Temporal.Duration.from({days:1}).total({get unit(){return 'hours';}}));\
         print(Temporal.Duration.from({days:1}).total(new Proxy({unit:'hours'},{get:function(t,k){return t[k];}})));",
    );
    parity(
        &jx,
        oracle,
        "print(Temporal.Duration.compare({days:1},{days:2},\
             {get relativeTo(){return '2020-01-01';}}));\
         print(Temporal.Duration.compare(new Proxy({days:3},{get:function(t,k){return t[k];}}),{days:2},\
             new Proxy({relativeTo:'2020-01-01'},{get:function(t,k){return t[k];}})));",
    );
}

// ---------------------------------------------------------------------------
// toPlainDate / toZonedDateTime option bags.
// ---------------------------------------------------------------------------

#[test]
fn to_plain_date_and_to_zoned_date_time_option_bags() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "print(String(Temporal.PlainYearMonth.from('2020-01').toPlainDate({get day(){return 5;}})));\
         print(String(Temporal.PlainYearMonth.from('2020-01').toPlainDate(\
             new Proxy({day:6},{get:function(t,k){return t[k];}}))));\
         print(String(Temporal.PlainMonthDay.from('--01-01').toPlainDate({get year(){return 2021;}})));\
         print(String(Temporal.PlainMonthDay.from('--01-01').toPlainDate(\
             new Proxy({year:2022},{get:function(t,k){return t[k];}}))));",
    );
    parity_value(
        &jx,
        oracle,
        "var log=[];\
         print(String(Temporal.PlainDateTime.from('2020-01-01T00:00').toZonedDateTime('UTC',\
             new Proxy({disambiguation:'earlier'},{get:function(t,k){log.push(String(k));return t[k];}}))));\
         print(set(log));",
    );
}

// ---------------------------------------------------------------------------
// Interaction with Temporal instances, revocation and prototype getters.
// ---------------------------------------------------------------------------

#[test]
fn temporal_instances_stay_on_the_native_path() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var a=Temporal.PlainDate.from('2020-01-01');\
         var b=Temporal.PlainDate.from('2020-03-01');\
         print(String(a.until(b)));\
         print(Temporal.PlainDate.compare(a,b));\
         print(a.equals(b));\
         print(String(a.add(Temporal.Duration.from({days:2}))));",
    );
}

#[test]
fn revoked_proxy_bag_throws_a_clean_type_error() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var p=Proxy.revocable({days:1},{}); p.revoke();\
         try { Temporal.PlainDate.from('2020-01-01').add(p.proxy); }\
         catch (e) { print(e.constructor.name); }",
    );
    parity(
        &jx,
        oracle,
        "var p=Proxy.revocable({calendarName:'always'},{}); p.revoke();\
         try { Temporal.PlainDate.from('2020-01-01').toString(p.proxy); }\
         catch (e) { print(e.constructor.name); }",
    );
}

#[test]
fn option_getters_on_a_user_prototype_are_observed() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var proto={get calendarName(){return 'always';}};\
         var opts=Object.create(proto);\
         print(Temporal.PlainDate.from('2020-01-01').toString(opts));",
    );
    parity(
        &jx,
        oracle,
        "var proto={get days(){return 2;}};\
         var bag=Object.create(proto);\
         print(String(Temporal.PlainDate.from('2020-01-01').add(bag)));",
    );
}

// ---------------------------------------------------------------------------
// The exact observable `[[Get]]` sequence, pinned to test262's
// `order-of-operations.js` expectations (the current specification's canonical
// order). Node's Stage-3-era Temporal reads several of these in another order,
// so the sequence is asserted here rather than compared with node.
// ---------------------------------------------------------------------------

fn spec_order(jx: &PathBuf, label: &str, src: &str, want: &str) {
    for tier in EXACT_TIERS {
        let run = run_jx(jx, src, tier);
        assert_eq!(run.outcome, Outcome::Ok, "{label} [{tier}]: {}", run.describe());
        assert_eq!(
            squash(&run.stdout),
            squash(want),
            "{label} [{tier}]: wrong observable property-read order"
        );
    }
}

#[test]
fn spec_option_read_order() {
    let Some((jx, _oracle)) = harness() else { return };
    // One program: a Proxy logging every key, then the observed sequence.
    let cases: &[(&str, &str, &str)] = &[
        (
            "PlainDate.toString",
            "var l=[];Temporal.PlainDate.from('2020-01-01').toString(\
                new Proxy({calendarName:'always'},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "calendarName",
        ),
        (
            "PlainYearMonth.toString",
            "var l=[];Temporal.PlainYearMonth.from('2020-01').toString(\
                new Proxy({calendarName:'always'},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "calendarName",
        ),
        (
            "PlainMonthDay.toString",
            "var l=[];Temporal.PlainMonthDay.from('--01-01').toString(\
                new Proxy({calendarName:'always'},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "calendarName",
        ),
        (
            "PlainDateTime.toString",
            "var l=[];Temporal.PlainDateTime.from('2020-01-01T00:00').toString(\
                new Proxy({calendarName:'always'},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "calendarName,fractionalSecondDigits,roundingMode,smallestUnit",
        ),
        (
            "ZonedDateTime.toString",
            "var l=[];Temporal.ZonedDateTime.from('2020-01-01T00:00[UTC]').toString(\
                new Proxy({calendarName:'always'},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "calendarName,fractionalSecondDigits,offset,roundingMode,smallestUnit,timeZoneName",
        ),
        (
            "PlainTime.toString",
            "var l=[];Temporal.PlainTime.from('12:34').toString(\
                new Proxy({},{get:function(t,k){l.push(String(k));return undefined;}}));\
             print(l.join(','));",
            "fractionalSecondDigits,roundingMode,smallestUnit",
        ),
        (
            "Duration.toString",
            "var l=[];Temporal.Duration.from({days:1}).toString(\
                new Proxy({},{get:function(t,k){l.push(String(k));return undefined;}}));\
             print(l.join(','));",
            "fractionalSecondDigits,roundingMode,smallestUnit",
        ),
        (
            "PlainDateTime.round",
            "var l=[];Temporal.PlainDateTime.from('2020-01-01T00:10').round(\
                new Proxy({smallestUnit:'hour'},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "roundingIncrement,roundingMode,smallestUnit",
        ),
        (
            "ZonedDateTime.round",
            "var l=[];Temporal.ZonedDateTime.from('2020-01-01T00:10[UTC]').round(\
                new Proxy({smallestUnit:'hour'},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "roundingIncrement,roundingMode,smallestUnit",
        ),
        (
            "Duration.round",
            "var l=[];Temporal.Duration.from({days:1}).round(\
                new Proxy({largestUnit:'hours'},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "largestUnit,relativeTo,roundingIncrement,roundingMode,smallestUnit",
        ),
        (
            "Duration.total",
            "var l=[];Temporal.Duration.from({days:1}).total(\
                new Proxy({unit:'hours'},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "relativeTo,unit",
        ),
        (
            "PlainDate.add",
            "var l=[];Temporal.PlainDate.from('2020-01-01').add(\
                new Proxy({days:2},{get:function(t,k){l.push(String(k));return t[k];}}),\
                new Proxy({overflow:'constrain'},{get:function(t,k){l.push('opt:'+String(k));return t[k];}}));\
             print(l.join(','));",
            "days,hours,microseconds,milliseconds,minutes,months,nanoseconds,\
             seconds,weeks,years,opt:overflow",
        ),
        (
            "Duration.add",
            "var l=[];Temporal.Duration.from({days:1}).add(\
                new Proxy({hours:3},{get:function(t,k){l.push(String(k));return t[k];}}),\
                new Proxy({relativeTo:'2020-01-01'},{get:function(t,k){l.push('opt:'+String(k));return t[k];}}));\
             print(l.join(','));",
            "days,hours,microseconds,milliseconds,minutes,months,nanoseconds,\
             seconds,weeks,years,opt:relativeTo",
        ),
        (
            "PlainDate.compare",
            "var l=[];Temporal.PlainDate.compare(\
                new Proxy({year:2020,month:1,day:3},{get:function(t,k){l.push('a:'+String(k));return t[k];}}),\
                new Proxy({year:2020,month:1,day:1},{get:function(t,k){l.push('b:'+String(k));return t[k];}}));\
             print(l.join(','));",
            "a:calendar,a:day,a:month,a:monthCode,a:year,\
             b:calendar,b:day,b:month,b:monthCode,b:year",
        ),
        (
            "PlainYearMonth.toPlainDate",
            "var l=[];Temporal.PlainYearMonth.from('2020-01').toPlainDate(\
                new Proxy({day:5},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "day",
        ),
        (
            "PlainMonthDay.toPlainDate",
            "var l=[];Temporal.PlainMonthDay.from('--01-01').toPlainDate(\
                new Proxy({year:2021},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "year",
        ),
        (
            "PlainDateTime.toZonedDateTime",
            "var l=[];Temporal.PlainDateTime.from('2020-01-01T00:00').toZonedDateTime('UTC',\
                new Proxy({disambiguation:'earlier'},{get:function(t,k){l.push(String(k));return t[k];}}));\
             print(l.join(','));",
            "disambiguation",
        ),
    ];
    for &(label, src, want) in cases {
        spec_order(&jx, label, src, want);
    }
}

#[test]
fn with_plain_time_and_with_plain_date_bags() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var dt=Temporal.PlainDateTime.from('2020-01-01T00:00');\
         print(String(dt.withPlainTime(new Proxy({hour:3},{get:function(t,k){return t[k];}}))));\
         print(String(dt.withPlainTime({get hour(){return 4;}})));\
         print(String(Temporal.PlainDate.from('2020-01-01').toPlainDateTime(\
             new Proxy({hour:5},{get:function(t,k){return t[k];}}))));\
         print(String(Temporal.PlainDate.from('2020-01-01').toPlainDateTime({get hour(){return 6;}})));\
         print(String(Temporal.ZonedDateTime.from('2020-01-01T00:00[UTC]').withPlainTime(\
             {get hour(){return 7;}})));",
    );
    // `PlainDateTime.prototype.withPlainDate` is implemented on the VM path but
    // NOT by the AST reference interpreter ("value is not a function"), so that
    // program is compared on the VM tiers only. `ZonedDateTime.prototype.
    // withPlainDate` is not implemented by jx at all (pre-existing).
    parity_vm(
        &jx,
        oracle,
        "var dt=Temporal.PlainDateTime.from('2020-01-01T00:00');\
         print(String(dt.withPlainDate(new Proxy({year:2021,month:5,day:6},{get:function(t,k){return t[k];}}))));\
         print(String(dt.withPlainDate({get year(){return 2022;},get month(){return 7;},get day(){return 8;}})));",
    );
    // `PlainTime.prototype.add/subtract` has no options parameter: its second
    // argument is ignored with no observable `[[Get]]` at all.
    parity(
        &jx,
        oracle,
        "var log=[];\
         var t0=Temporal.PlainTime.from('12:00');\
         print(String(t0.add({hours:1},new Proxy({},{get:function(k,v){log.push(String(k));return undefined;}}))));\
         print(String(t0.subtract({hours:1},new Proxy({},{get:function(k,v){log.push(String(k));return undefined;}}))));\
         print(log.length);",
    );
}

#[test]
fn plain_data_bags_keep_their_answers() {
    let Some((jx, oracle)) = harness() else { return };
    parity(
        &jx,
        oracle,
        "var d=Temporal.PlainDate.from('2020-01-01');\
         print(String(d.add({days:2})));\
         print(String(d.subtract({months:1})));\
         print(String(d.add({years:1,weeks:1})));\
         print(String(d.until({year:2020,month:2,day:1})));\
         print(String(d.since({year:2019,month:12,day:1})));\
         print(d.toString({calendarName:'always'}));\
         print(d.toString());\
         print(Temporal.PlainDate.compare({year:2020,month:1,day:1},'2020-01-02'));\
         print(d.equals({year:2020,month:1,day:1}));\
         print(String(Temporal.PlainTime.from('12:34:56').round({smallestUnit:'minute'})));\
         print(Temporal.Duration.from({days:1}).total({unit:'hours'}));",
    );
}
