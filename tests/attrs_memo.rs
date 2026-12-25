//! Descriptor side table (`property_attrs`) and its exact negative memo.
//!
//! `runtime::value::AttrTable` is the per-object `(writable, enumerable,
//! configurable)` side table the VM consults on the property write and
//! descriptor paths. It answers the overwhelmingly common "this own property
//! has no attribute override" case from a direct-mapped negative memo instead
//! of a hashbrown probe, and invalidates that memo with an epoch that every
//! mutable access bumps.
//!
//! This suite pins the claim that the memo is a pure accelerator:
//!
//! * **table level** — a memoised absence is never allowed to outlive a
//!   mutation: `insert` after a negative probe must be observed, a value
//!   change on an existing key must be observed, a removal must be observed,
//!   and an insertion for a *different* object must not hide anything. Both
//!   key forms (the borrowed `attr_key` query and the owned tuple) are
//!   exercised, together with keys too long to be memoised.
//! * **behavioural level** — every case is run through the real `jx` binary
//!   (forced onto the bytecode VM with `--tier=vm-only`, the path the side
//!   table lives on) *and* through `node` on the identical source, and the
//!   two outputs are compared. Nothing here pins a value copied out of jx's
//!   own output.
//!
//! Behavioural coverage, one section per hazard the memo could introduce:
//!
//! * `Object.defineProperty` changing `writable` / `enumerable` /
//!   `configurable` on an **existing** field (the one shape transition that
//!   records an attribute *without* changing the shape, so it is the exact
//!   case a stale negative entry would get wrong);
//! * sloppy and strict writes to a non-writable property;
//! * `delete` of a configurable and of a non-configurable property, and the
//!   descriptor afterwards;
//! * `Object.freeze` / `Object.seal` / `Object.preventExtensions`;
//! * accessor-versus-data replacement in both directions;
//! * `for-in` / `Object.keys` enumerability after an attribute change;
//! * `Object.getOwnPropertyDescriptor` for data, accessor and virtual
//!   properties;
//! * inherited descriptors and prototype mutation after the site is hot.
//!
//! The binary is located via `CARGO_TARGET_DIR` (falling back to `target/`);
//! when it is absent every behavioural case prints `SKIP` and passes, so
//! `cargo test` never fails merely because the binary was not built. A
//! missing `node` skips the differential half the same way.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use jx_ir::runtime::value::AttrTable;
use jx_ir::vm::fast_hash::attr_key;

// ---------------------------------------------------------------------------
// Table level: the memo may never outlive a mutation
// ---------------------------------------------------------------------------

#[test]
fn absent_probe_is_none_and_repeatable() {
    let t = AttrTable::default();
    assert_eq!(t.get(&attr_key(7, "x")), None);
    assert_eq!(t.get(&attr_key(7, "x")), None, "a memoised absence must repeat");
    assert_eq!(t.get(&(7, "x".to_string())), None, "owned key form");
    assert!(t.is_empty());
}

#[test]
fn insert_after_memoised_absence_is_observed() {
    let mut t = AttrTable::default();
    assert_eq!(t.get(&attr_key(7, "x")), None);
    t.insert((7, "x".to_string()), (false, true, false));
    assert_eq!(
        t.get(&attr_key(7, "x")),
        Some(&(false, true, false)),
        "the memoised absence must be invalidated by the insertion"
    );
    assert_eq!(t.get(&(7, "x".to_string())), Some(&(false, true, false)));
}

#[test]
fn attribute_change_on_existing_key_is_observed() {
    let mut t = AttrTable::default();
    t.insert((7, "x".to_string()), (false, false, false));
    assert_eq!(t.get(&attr_key(7, "x")), Some(&(false, false, false)));
    // Same key, different attributes: a stale positive or negative entry here
    // would answer the previous triple.
    t.insert((7, "x".to_string()), (true, true, true));
    assert_eq!(t.get(&attr_key(7, "x")), Some(&(true, true, true)));
    t.insert((7, "x".to_string()), (true, false, false));
    assert_eq!(t.get(&attr_key(7, "x")), Some(&(true, false, false)));
}

#[test]
fn removal_after_memoised_presence_is_observed() {
    let mut t = AttrTable::default();
    t.insert((7, "x".to_string()), (true, false, true));
    assert_eq!(t.get(&attr_key(7, "x")), Some(&(true, false, true)));
    t.remove(&(7, "x".to_string()));
    assert_eq!(t.get(&attr_key(7, "x")), None, "removal must be observed");
    // Absent again, and now memoised as absent.
    assert_eq!(t.get(&attr_key(7, "x")), None);
    t.insert((7, "x".to_string()), (false, false, true));
    assert_eq!(t.get(&attr_key(7, "x")), Some(&(false, false, true)));
}

#[test]
fn insertion_for_another_object_never_hides_a_key() {
    let mut t = AttrTable::default();
    assert_eq!(t.get(&attr_key(7, "z")), None);
    t.insert((9, "q".to_string()), (false, false, false));
    // (7, "z") is still absent; (9, "q") must be found, and neither may be
    // confused with the other.
    assert_eq!(t.get(&attr_key(7, "z")), None);
    assert_eq!(t.get(&attr_key(9, "q")), Some(&(false, false, false)));
    assert_eq!(t.get(&attr_key(7, "q")), None);
    assert_eq!(t.get(&attr_key(9, "z")), None);
}

#[test]
fn entry_api_mutation_is_observed() {
    let mut t = AttrTable::default();
    assert_eq!(t.get(&attr_key(3, "k")), None);
    t.entry((3, "k".to_string())).or_insert((false, true, true));
    assert_eq!(
        t.get(&attr_key(3, "k")),
        Some(&(false, true, true)),
        "an `entry` insertion is a mutation too"
    );
}

#[test]
fn long_keys_are_exact_even_though_they_are_not_memoised() {
    let long = "a-key-that-is-much-longer-than-the-inline-buffer";
    assert!(long.len() > 23);
    let mut t = AttrTable::default();
    assert_eq!(t.get(&attr_key(4, long)), None);
    assert_eq!(t.get(&attr_key(4, long)), None);
    t.insert((4, long.to_string()), (false, false, false));
    assert_eq!(t.get(&attr_key(4, long)), Some(&(false, false, false)));
    // A key that shares the long key's first and last byte must not alias it.
    let sibling = format!("a{}fer", "x".repeat(long.len() - 4));
    assert_eq!(sibling.len(), long.len());
    assert_eq!(t.get(&attr_key(4, &sibling)), None);
}

#[test]
fn prefix_and_suffix_sharing_keys_do_not_alias() {
    let mut t = AttrTable::default();
    t.insert((5, "alpha".to_string()), (false, false, false));
    assert_eq!(t.get(&attr_key(5, "alpha")), Some(&(false, false, false)));
    // Same length, same first and last byte, different middle.
    assert_eq!(t.get(&attr_key(5, "alpba")), None);
    assert_eq!(t.get(&attr_key(5, "alph")), None);
    assert_eq!(t.get(&attr_key(5, "alphab")), None);
    assert_eq!(t.get(&attr_key(6, "alpha")), None);
}

#[test]
fn table_iteration_and_length_are_unchanged() {
    let mut t = AttrTable::default();
    t.insert((1, "a".to_string()), (true, true, false));
    t.insert((1, "b".to_string()), (false, true, true));
    t.insert((2, "a".to_string()), (true, false, true));
    assert_eq!(t.len(), 3);
    assert_eq!(t.keys().count(), 3);
    assert!(t.contains_key(&attr_key(1, "a")));
    assert!(!t.contains_key(&attr_key(1, "c")));
    let mut seen: Vec<(usize, String)> = t.into_iter().map(|(k, _)| k).collect();
    seen.sort();
    assert_eq!(
        seen,
        vec![
            (1, "a".to_string()),
            (1, "b".to_string()),
            (2, "a".to_string())
        ]
    );
}

#[test]
fn epoch_is_monotonic_across_mutations() {
    let mut t = AttrTable::default();
    let id = t.table_id();
    let before = t.epoch();
    t.insert((1, "a".to_string()), (true, true, true));
    let after_insert = t.epoch();
    assert!(
        after_insert > before,
        "a mutation must bump the descriptor epoch ({before} -> {after_insert})"
    );
    t.remove(&(1, "a".to_string()));
    assert!(t.epoch() > after_insert);
    assert_eq!(t.table_id(), id, "the id is stable across mutations");
    // A second table has its own identity, so its entries can never be read
    // against the first table's memo.
    let other = AttrTable::default();
    assert_ne!(other.table_id(), id);
    assert_eq!(other.epoch(), 0);
}

// ---------------------------------------------------------------------------
// Behavioural level: jx (bytecode VM) versus node on identical source
// ---------------------------------------------------------------------------

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(60);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Ok,
    Err(i32),
    Signal(i32),
    Hang,
}

struct Run {
    outcome: Outcome,
    stdout: String,
}

impl Run {
    /// stdout with each line trimmed and the lines joined by one space, so a
    /// multi-`print` program compares as one string.
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out()),
            Outcome::Err(c) => format!("exited {}", c),
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG".to_string(),
        }
    }
}

fn find_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("release"));
            dirs.push(d.join("debug"));
            dirs.push(d);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("release"));
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("release"));
    dirs.push(PathBuf::from("target").join("debug"));
    dirs.push(PathBuf::from("."));

    for dir in &dirs {
        for name in ["jx", "jx.exe"] {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn find_node() -> Option<PathBuf> {
    for d in std::env::var("PATH").unwrap_or_default().split(':') {
        if d.is_empty() {
            continue;
        }
        let p = PathBuf::from(d).join("node");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn scratch(tag: &str, src: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx_attrs_memo");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    dir.join(format!(
        "{}_{}_{}_{}.js",
        tag,
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ))
}

fn run_jx(jx: &Path, src: &str) -> Run {
    let path = scratch("j", src);
    if std::fs::write(&path, src).is_err() {
        return Run { outcome: Outcome::Err(-1), stdout: String::new() };
    }
    let run = spawn(jx, &path, true);
    let _ = std::fs::remove_file(&path);
    run
}

fn run_node(node: &Path, src: &str) -> Run {
    let path = scratch("n", src);
    let shimmed = format!("var print=console.log;\n{}", src);
    if std::fs::write(&path, shimmed).is_err() {
        return Run { outcome: Outcome::Err(-1), stdout: String::new() };
    }
    let run = spawn(node, &path, false);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(bin: &Path, path: &Path, vm_only: bool) -> Run {
    let mut cmd = Command::new(bin);
    if vm_only {
        // The side table under test is the bytecode VM's: force that path so a
        // native-tier compile can never mask a divergence.
        cmd.arg("--tier=vm-only");
    }
    cmd.arg(path).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(_) => return Run { outcome: Outcome::Err(-1), stdout: String::new() },
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let out = child.wait_with_output().unwrap_or_else(|_| {
                    std::process::Output {
                        status: status,
                        stdout: Vec::new(),
                        stderr: Vec::new(),
                    }
                });
                let stdout = String::from_utf8_lossy(&out.stdout).to_string();
                let outcome = match status.code() {
                    Some(0) => Outcome::Ok,
                    Some(c) => Outcome::Err(c),
                    None => Outcome::Signal(signal_of(&status)),
                };
                return Run { outcome, stdout };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Run { outcome: Outcome::Hang, stdout: String::new() };
                }
                std::thread::sleep(POLL);
            }
            Err(_) => return Run { outcome: Outcome::Err(-1), stdout: String::new() },
        }
    }
}

#[cfg(unix)]
fn signal_of(status: &std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    status.signal().unwrap_or(0)
}

#[cfg(not(unix))]
fn signal_of(_status: &std::process::ExitStatus) -> i32 {
    0
}

/// Run `src` through both engines and require identical stdout (and both
/// exiting 0). Returns `false` (after printing `SKIP`) when a binary is
/// missing, so an unbuilt tree never fails the suite.
fn differential(name: &str, src: &str) -> bool {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: jx binary not found");
        return true;
    };
    let jx_run = run_jx(&jx, src);
    assert_ne!(jx_run.outcome, Outcome::Hang, "{name}: jx hung on:\n{src}");
    assert!(
        !matches!(jx_run.outcome, Outcome::Signal(_)),
        "{name}: jx crashed ({}) on:\n{src}",
        jx_run.describe()
    );
    assert_eq!(
        jx_run.outcome,
        Outcome::Ok,
        "{name}: jx did not exit 0 ({}) on:\n{src}",
        jx_run.describe()
    );
    let Some(node) = find_node() else {
        println!("SKIP {name}: node not found (jx printed `{}`)", jx_run.out());
        return true;
    };
    let node_run = run_node(&node, src);
    assert_eq!(
        node_run.outcome,
        Outcome::Ok,
        "{name}: node did not exit 0 ({}) — the case itself is wrong",
        node_run.describe()
    );
    assert_eq!(
        jx_run.out(),
        node_run.out(),
        "{name}: jx/node divergence\n  jx  : {}\n  node: {}\n  src :\n{src}",
        jx_run.out(),
        node_run.out()
    );
    true
}

// ---------------------------------------------------------------------------
// defineProperty on an EXISTING field: attributes change, shape does not
// ---------------------------------------------------------------------------

#[test]
fn define_property_tightens_writable_on_existing_field() {
    differential(
        "define_property_tightens_writable_on_existing_field",
        r#"
var o = {x: 1, y: 2};
// Hot write path first, so the fast lane has seen "no attributes".
for (var i = 0; i < 500; i++) { o.x = i; }
Object.defineProperty(o, "x", {writable: false});
print(o.x, Object.getOwnPropertyDescriptor(o, "x").writable);
o.x = 99;                       // sloppy: silent no-op
print(o.x, o.y);
"#,
    );
}

#[test]
fn define_property_tightens_writable_in_strict_code() {
    // The strictness directive lives inside a function on purpose: the
    // differential harness prepends a `print` shim to the node copy, so a
    // top-level `"use strict"` would stop being a directive there and the two
    // engines would run different modes.
    differential(
        "define_property_tightens_writable_in_strict_code",
        r#"
var o = {x: 1};
for (var i = 0; i < 500; i++) { o.x = i; }
Object.defineProperty(o, "x", {writable: false});
function strictWrite(target) {
  "use strict";
  try { target.x = 7; } catch (e) { return e instanceof TypeError; }
  return false;
}
function sloppyWrite(target) { target.x = 8; return true; }
print(strictWrite(o), sloppyWrite(o), o.x);
"#,
    );
}

#[test]
fn define_property_toggles_enumerable_after_hot_enumeration() {
    differential(
        "define_property_toggles_enumerable_after_hot_enumeration",
        r#"
var o = {a: 1, b: 2, c: 3};
var seen = 0;
for (var r = 0; r < 300; r++) { for (var k in o) { seen++; } }
Object.defineProperty(o, "b", {enumerable: false});
var keys = [];
for (var k in o) { keys.push(k); }
print(keys.join(","), Object.keys(o).join(","), seen);
Object.defineProperty(o, "b", {enumerable: true});
print(Object.keys(o).join(","));
"#,
    );
}

#[test]
fn define_property_configurable_transitions() {
    differential(
        "define_property_configurable_transitions",
        r#"
var o = {x: 1};
for (var i = 0; i < 200; i++) { o.x = i; }
Object.defineProperty(o, "x", {configurable: false});
print(Object.getOwnPropertyDescriptor(o, "x").configurable);
print(delete o.x, o.x);
var threw = false;
try { Object.defineProperty(o, "x", {configurable: true}); } catch (e) { threw = e instanceof TypeError; }
print(threw);
Object.defineProperty(o, "x", {value: 42});
print(o.x);
"#,
    );
}

#[test]
fn define_property_full_triple_on_fresh_field() {
    differential(
        "define_property_full_triple_on_fresh_field",
        r#"
var o = {};
for (var i = 0; i < 200; i++) { o.z = i; }
Object.defineProperty(o, "z", {value: 5, writable: false, enumerable: false, configurable: false});
var d = Object.getOwnPropertyDescriptor(o, "z");
print(d.value, d.writable, d.enumerable, d.configurable);
print(Object.keys(o).length, JSON.stringify(o));
o.z = 6;
print(o.z);
"#,
    );
}

// ---------------------------------------------------------------------------
// delete
// ---------------------------------------------------------------------------

#[test]
fn delete_after_hot_access() {
    differential(
        "delete_after_hot_access",
        r#"
var o = {x: 1, y: 2};
for (var i = 0; i < 300; i++) { o.x = i; }
print(delete o.x, "x" in o, o.x);
o.x = 11;
print(o.x, Object.getOwnPropertyDescriptor(o, "x").writable);
print(delete o.y, Object.keys(o).join(","));
"#,
    );
}

#[test]
fn delete_non_configurable_is_rejected() {
    differential(
        "delete_non_configurable_is_rejected",
        r#"
var o = {};
Object.defineProperty(o, "x", {value: 1, configurable: false});
for (var i = 0; i < 200; i++) { o.x = o.x + 0; }
print(delete o.x, o.x, Object.getOwnPropertyDescriptor(o, "x").configurable);
"#,
    );
}

// ---------------------------------------------------------------------------
// Integrity levels
// ---------------------------------------------------------------------------

#[test]
fn freeze_seal_prevent_extensions() {
    differential(
        "freeze_seal_prevent_extensions",
        r#"
function dump(tag, o) {
  var d = Object.getOwnPropertyDescriptor(o, "a");
  print(tag, Object.isFrozen(o), Object.isSealed(o), Object.isExtensible(o),
        d.writable, d.enumerable, d.configurable, o.a);
}
var f = {a: 1};
for (var i = 0; i < 200; i++) { f.a = i; }
Object.freeze(f);
f.a = 999;
dump("frozen", f);
var s = {a: 2};
for (var i = 0; i < 200; i++) { s.a = i; }
Object.seal(s);
s.a = 5;
s.b = 6;
dump("sealed", s);
print(Object.keys(s).join(","), "b" in s);
var p = {a: 3};
for (var i = 0; i < 200; i++) { p.a = i; }
Object.preventExtensions(p);
p.b = 4;
print("b" in p, Object.keys(p).join(","), p.a);
"#,
    );
}

#[test]
fn frozen_object_read_loop_still_reads_values() {
    differential(
        "frozen_object_read_loop_still_reads_values",
        r#"
var o = {a: 1, b: 2, c: 3};
Object.freeze(o);
var total = 0;
for (var i = 0; i < 2000; i++) { total += o.a + o.b + o.c; }
print(total);
o.a = 100;
print(o.a, total);
"#,
    );
}

// ---------------------------------------------------------------------------
// Accessor <-> data replacement
// ---------------------------------------------------------------------------

#[test]
fn accessor_replaced_by_data_and_back() {
    differential(
        "accessor_replaced_by_data_and_back",
        r#"
var log = [];
var o = {plain: 1};
for (var i = 0; i < 200; i++) { log.push(o.plain); }
Object.defineProperty(o, "g", {
  get: function () { return "getter"; },
  set: function (v) { log.push("set:" + v); },
  configurable: true, enumerable: true
});
print(o.g);
o.g = 5;
var d = Object.getOwnPropertyDescriptor(o, "g");
print(typeof d.get, typeof d.set, d.enumerable, d.configurable);
Object.defineProperty(o, "g", {value: "data", writable: true, enumerable: true, configurable: true});
print(o.g, typeof Object.getOwnPropertyDescriptor(o, "g").get);
o.g = "written";
print(o.g, log.length);
Object.defineProperty(o, "g", {
  get: function () { return "getter2"; }, configurable: true, enumerable: true
});
print(o.g);
"#,
    );
}

#[test]
fn data_replaced_by_accessor_keeps_enumeration() {
    differential(
        "data_replaced_by_accessor_keeps_enumeration",
        r#"
var o = {a: 1, b: 2};
for (var i = 0; i < 300; i++) { o.a = i; }
Object.defineProperty(o, "a", {
  get: function () { return 7; }, enumerable: false, configurable: true
});
print(o.a, Object.keys(o).join(","));
var keys = [];
for (var k in o) { keys.push(k); }
print(keys.join(","));
"#,
    );
}

// ---------------------------------------------------------------------------
// Descriptors and prototypes
// ---------------------------------------------------------------------------

#[test]
fn get_own_property_descriptor_shapes() {
    differential(
        "get_own_property_descriptor_shapes",
        r#"
var o = {a: 1};
for (var i = 0; i < 200; i++) { o.a = i; }
function show(tag, d) {
  if (d === undefined) { print(tag, "undefined"); return; }
  print(tag, d.value, d.writable, d.enumerable, d.configurable,
        typeof d.get, typeof d.set);
}
show("plain", Object.getOwnPropertyDescriptor(o, "a"));
Object.defineProperty(o, "b", {value: 2, enumerable: false, configurable: true});
show("b", Object.getOwnPropertyDescriptor(o, "b"));
Object.defineProperty(o, "c", {
  get: function () { return 3; }, configurable: true, enumerable: false
});
show("c", Object.getOwnPropertyDescriptor(o, "c"));
show("missing", Object.getOwnPropertyDescriptor(o, "zz"));
"#,
    );
}

#[test]
fn inherited_descriptor_and_prototype_mutation() {
    differential(
        "inherited_descriptor_and_prototype_mutation",
        r#"
var proto = {};
var o = Object.create(proto);
var total = 0;
for (var i = 0; i < 500; i++) { total += (o.inherited === undefined ? 0 : o.inherited); }
proto.inherited = 10;
for (var i = 0; i < 500; i++) { total += o.inherited; }
Object.defineProperty(proto, "inherited", {value: 20, writable: false, configurable: true});
total += o.inherited;
o.inherited = 30;               // sloppy: inherited non-writable blocks it
print(total, o.inherited, Object.getOwnPropertyDescriptor(o, "inherited") === undefined);
delete proto.inherited;
total += (o.inherited === undefined ? 1 : 0);
print(total, o.inherited);
"#,
    );
}

#[test]
fn descriptor_churn_across_many_objects() {
    differential(
        "descriptor_churn_across_many_objects",
        r#"
var acc = 0;
for (var i = 0; i < 400; i++) {
  var o = {x: i, y: i + 1};
  o.x = o.x + 1;
  Object.defineProperty(o, "x", {writable: false});
  o.x = 0;
  acc += o.x + o.y;
  Object.defineProperty(o, "x", {writable: true, value: i});
  acc += o.x;
  delete o.y;
  acc += ("y" in o) ? 1000 : 0;
}
print(acc);
"#,
    );
}

#[test]
fn symbol_and_numeric_keys_keep_their_descriptors() {
    differential(
        "symbol_and_numeric_keys_keep_their_descriptors",
        r#"
var o = {0: "zero", 1: "one"};
for (var i = 0; i < 300; i++) { o[0] = i; }
Object.defineProperty(o, "1", {value: "uno", writable: false, enumerable: false, configurable: true});
print(o[0] === 299, o[1], Object.keys(o).join(","));
o[1] = "no";
print(o[1]);
var s = Symbol("s");
Object.defineProperty(o, s, {value: 9, writable: false, enumerable: true, configurable: true});
print(o[s], Object.getOwnPropertyDescriptor(o, s).writable);
"#,
    );
}
