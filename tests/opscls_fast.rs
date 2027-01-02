//! Map/Set **object-key** acceleration — the differential net for the identity
//! arm of `ops_classes`'s key index.
//!
//! `key_hash` answers `None` for object keys, so an object-keyed Map/Set used
//! to answer every membership question with a linear SameValueZero scan. The
//! identity arm added in `src/vm/ops_classes.rs` buckets object keys by their
//! heap-handle *hint* while keeping the SameValueZero scan as the floor: an
//! identity bucket HIT is re-confirmed against the key actually stored, and an
//! identity MISS is never authoritative (distinct BigInt wrappers compare by
//! digits, and a handle may be recycled).
//!
//! What this suite pins:
//!
//!   * the identity arm changes NO answer: every program below is run under
//!     `JX_MAP_IDX=0` (acceleration off), `=1` (identity compare only) and
//!     `=2` (identity hint index), plus `JX_MAP_INDEX=0` (no index at all),
//!     and all arms must print byte-identical stdout and exit identically;
//!   * object-key membership across the index-rebuild boundary (more keys than
//!     `MAP_INDEX_MIN_ENTRIES`, delete/re-add churn, tombstones);
//!   * SameValueZero edge cases mixed into the same collections: `-0`/`+0`,
//!     every `NaN`, `1n` vs `1n` (distinct wrappers, equal digits), distinct
//!     objects that look alike, and a Proxy used as a key;
//!   * insertion order under iteration and `forEach`, which must keep coming
//!     from the entries array and never from the index.
//!
//! Expected values are the answers node v22.24.0 gives on the identical
//! source (checked before the change, and again on the pre-change binary);
//! node is never spawned. A signal (SIGSEGV/SIGABRT/...) always fails.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Wall-clock budget per program — `timeout 20` semantics (the 300-key cases
/// would take minutes on the linear scan if a regression reintroduced it).
const TIMEOUT: Duration = Duration::from_secs(20);
const POLL: Duration = Duration::from_millis(5);

/// The arms the identity acceleration must be indistinguishable under: the
/// full arm (identity hint index), identity-compare-only, identity off, and
/// the pre-existing exact-hash index switched off entirely.
const ARMS: [(&str, &[(&str, &str)]); 4] = [
    ("id2", &[("JX_MAP_IDX", "2")]),
    ("id1", &[("JX_MAP_IDX", "1")]),
    ("id0", &[("JX_MAP_IDX", "0")]),
    ("noidx", &[("JX_MAP_INDEX", "0")]),
];

#[derive(Debug)]
enum Outcome {
    Ok,
    Err(i32),
    Signal(i32),
    Hang,
    Panic(String),
    Broken(String),
}

struct Run {
    outcome: Outcome,
    stdout: String,
    stderr: String,
}

/// Strip the driver's profiling banner so only guest output is compared.
fn normalize(s: &str) -> String {
    s.lines()
        .filter(|l| !l.contains("hot_path_pins"))
        .map(|l| l.trim_end())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").trim().to_string()
}

fn signal_name(sig: i32) -> &'static str {
    match sig {
        4 => " (SIGILL)",
        6 => " (SIGABRT)",
        7 => " (SIGBUS)",
        8 => " (SIGFPE)",
        11 => " (SIGSEGV)",
        _ => "",
    }
}

fn find_binary() -> Option<PathBuf> {
    let names = ["jx", "jx.exe"];
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("debug"));
            dirs.push(d.clone());
            dirs.push(d.join("release"));
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target").join("release"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
    dirs.push(PathBuf::from("."));
    for dir in &dirs {
        for name in &names {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn tmp_path(tag: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir();
    base.join(format!("jx_opscls_fast_{}_{}_{}.js", std::process::id(), tag, n))
}

fn run_arm(bin: &Path, src: &str, tag: &str, env: &[(&str, &str)]) -> Run {
    let path = tmp_path(tag);
    if let Err(e) = fs::write(&path, src) {
        return Run {
            outcome: Outcome::Broken(format!("cannot write {}: {e}", path.display())),
            stdout: String::new(),
            stderr: String::new(),
        };
    }
    let mut cmd = Command::new(bin);
    cmd.arg(&path).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = fs::remove_file(&path);
            return Run {
                outcome: Outcome::Broken(format!("cannot spawn {}: {e}", bin.display())),
                stdout: String::new(),
                stderr: String::new(),
            };
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {}
            Err(e) => {
                let _ = fs::remove_file(&path);
                return Run {
                    outcome: Outcome::Broken(format!("wait failed: {e}")),
                    stdout: String::new(),
                    stderr: String::new(),
                };
            }
        }
        if start.elapsed() > TIMEOUT {
            let _ = Command::new("kill").arg("-9").arg(child.id().to_string()).status();
            let _ = fs::remove_file(&path);
            return Run { outcome: Outcome::Hang, stdout: String::new(), stderr: String::new() };
        }
        std::thread::sleep(POLL);
    }
    let out = child.wait_with_output();
    let _ = fs::remove_file(&path);
    match out {
        Ok(o) => {
            let stdout = String::from_utf8_lossy(&o.stdout).to_string();
            let stderr = String::from_utf8_lossy(&o.stderr).to_string();
            let outcome = match o.status.code() {
                Some(0) => {
                    if stderr.contains("panicked at") {
                        Outcome::Panic(first_line(&stderr))
                    } else {
                        Outcome::Ok
                    }
                }
                Some(c) => Outcome::Err(c),
                None => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::process::ExitStatusExt;
                        Outcome::Signal(o.status.signal().unwrap_or(0))
                    }
                    #[cfg(not(unix))]
                    {
                        Outcome::Err(-1)
                    }
                }
            };
            Run { outcome, stdout, stderr }
        }
        Err(e) => Run {
            outcome: Outcome::Broken(format!("wait_with_output failed: {e}")),
            stdout: String::new(),
            stderr: String::new(),
        },
    }
}

/// Run `src` under every arm; require identical (and clean) behaviour, then
/// return the shared (stdout, exit code) for the caller's expected-value
/// assertion. `None` means "no binary, skipped".
fn run_all_arms(name: &str, src: &str) -> Result<Option<(String, Option<i32>)>, String> {
    let Some(bin) = find_binary() else {
        println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)");
        return Ok(None);
    };
    let mut baseline: Option<(String, Option<i32>)> = None;
    for (tag, env) in ARMS {
        let run = run_arm(&bin, src, tag, env);
        match &run.outcome {
            Outcome::Ok | Outcome::Err(_) => {}
            Outcome::Signal(sig) => {
                return Err(format!(
                    "{name} [{tag}]: killed by signal {sig}{} — CRASH, not a clean error",
                    signal_name(*sig)
                ))
            }
            Outcome::Hang => return Err(format!("{name} [{tag}]: HANG after {TIMEOUT:?}")),
            Outcome::Panic(m) => return Err(format!("{name} [{tag}]: compiler PANIC: {m}")),
            Outcome::Broken(m) => return Err(format!("{name} [{tag}]: harness error: {m}")),
        }
        let code = match run.outcome {
            Outcome::Ok => None,
            Outcome::Err(c) => Some(c),
            _ => unreachable!(),
        };
        let norm = normalize(&run.stdout);
        match &baseline {
            None => baseline = Some((norm, code)),
            Some((want, want_code)) => {
                if *want != norm || *want_code != code {
                    return Err(format!(
                        "{name} [{tag}]: arm disagrees with the JX_MAP_IDX=2 arm — \
                         expected exit {:?} stdout `{want}`, got exit {code:?} stdout `{norm}` \
                         (the identity arm must be answer-preserving)",
                        want_code
                    ));
                }
            }
        }
    }
    Ok(baseline)
}

fn check(name: &str, src: &str, want: &str) {
    match run_all_arms(name, src) {
        Ok(None) => println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)"),
        Ok(Some((got, code))) => {
            assert_eq!(
                code, None,
                "{name}: every arm exited non-zero ({code:?}); expected success printing `{want}`"
            );
            assert_eq!(got, want, "{name}: guest output mismatch (all arms agreed)");
        }
        Err(e) => panic!("{e}"),
    }
}

fn check_err(name: &str, src: &str) {
    let Some(bin) = find_binary() else {
        println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)");
        return;
    };
    for (tag, env) in ARMS {
        let run = run_arm(&bin, src, tag, env);
        match &run.outcome {
            Outcome::Err(_) => {}
            Outcome::Signal(sig) => panic!(
                "{name} [{tag}]: killed by signal {sig}{} — CRASH, expected a clean error",
                signal_name(*sig)
            ),
            other => panic!(
                "{name} [{tag}]: expected a clean non-zero exit, got {other:?}: {}",
                first_line(&run.stderr)
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Object-key membership across the index boundary
// ---------------------------------------------------------------------------

/// 300 object keys: hits, absent-key misses, then delete/re-add churn.
#[test]
fn object_keys_300_hit_miss_delete_readd() {
    let src = r#"
var keys = [];
var i;
for (i = 0; i < 300; i++) keys.push({ id: i });
var m = new Map();
for (i = 0; i < 300; i++) m.set(keys[i], i);
var s = 0;
for (i = 0; i < 300; i++) s += m.get(keys[i]);
var hits = 0;
for (i = 0; i < 300; i++) if (m.has(keys[i])) hits++;
// Look-alike objects are DIFFERENT keys (identity, not structure).
var lookalike = 0;
for (i = 0; i < 300; i++) if (m.get({ id: i }) === undefined) lookalike++;
// Delete every third key, then re-add it with a new value.
for (i = 0; i < 300; i += 3) if (!m.delete(keys[i])) s += 100000;
for (i = 0; i < 300; i += 3) m.set(keys[i], i * 10);
var after = 0;
for (i = 0; i < 300; i++) after += m.get(keys[i]);
print(s + " " + hits + " " + lookalike + " " + m.size + " " + after);
"#;
    // s = 0+1+…+299 = 44850; hits=300; lookalike=300; size=300;
    // after: entries with i%3==0 now hold 10i, the rest keep i, so
    //   44850 - 14850 + 148500 = 178500  (node v22.24.0's answer).
    check("object_keys_300", src, "44850 300 300 300 178500");
}

/// A Map built up one key at a time (every append past the index threshold),
/// then read back in reverse — the appends must keep the index consistent.
#[test]
fn object_keys_incremental_appends_read_backwards() {
    let src = r#"
var keys = [];
var m = new Map();
var i;
for (i = 0; i < 120; i++) {
  var k = { n: i };
  keys.push(k);
  m.set(k, i * 3 - 7);
}
var s = 0;
for (i = 119; i >= 0; i--) s += m.get(keys[i]);
print(s + " " + m.size);
"#;
    // sum(3i-7 for i in 0..119) = 3*7140 - 7*120 = 21420 - 840 = 20580.
    check("object_keys_incremental", src, "20580 120");
}

/// Set of object keys: insertion order, membership, delete + re-add moves the
/// entry to the end (ES `Set.prototype.add` after `delete`).
#[test]
fn set_object_keys_order_and_readd() {
    let src = r#"
var a = { t: "a" }, b = { t: "b" }, c = { t: "c" };
var s = new Set();
for (var i = 0; i < 30; i++) s.add({ n: i });
s.add(a); s.add(b); s.add(c);
s.delete(b);
s.add(b);
var order = "";
s.forEach(function (v) { order += v.t === undefined ? "." : v.t; });
var hits = 0;
if (s.has(a)) hits++;
if (s.has(b)) hits++;
if (s.has(c)) hits++;
print(s.size + " " + order + " " + hits);
"#;
    // 33 entries; the 30 anonymous ones render ".", then a, c, b.
    check("set_object_keys_order", src, "33 ..............................acb 3");
}

// ---------------------------------------------------------------------------
// SameValueZero edge cases in the same collections
// ---------------------------------------------------------------------------

#[test]
fn same_value_zero_numeric_and_object_edges() {
    let src = r#"
var m = new Map();
m.set(-0, "zero");
var zero = m.get(0);
var nan = m.set(NaN, "nan");
var nanHit = m.get(NaN);
var o1 = {}, o2 = {};
m.set(o1, "one");
m.set(o2, "two");
var distinct = m.get(o1) + m.get(o2);
var absent = m.get({}) === undefined;
print(zero + " " + nanHit + " " + distinct + " " + absent + " " + m.size);
"#;
    check("same_value_zero_edges", src, "zero nan onetwo true 4");
}

/// Two distinct BigInt wrappers with equal digits are ONE key, and the
/// identity hint must never turn that into a miss.
#[test]
fn bigint_keys_compare_by_value() {
    let src = r#"
var m = new Map();
m.set(1n, "a");
m.set(2n, "b");
var hit = m.get(1n) + m.get(2n);
var has = m.has(3n);
m.set(2n, "B");
print(hit + " " + has + " " + m.get(2n) + " " + m.size);
"#;
    check("bigint_keys", src, "ab false B 2");
}

/// A Proxy used as a key: identity of the proxy object, not of its target.
#[test]
fn proxy_key_identity() {
    let src = r#"
var target = {};
var p = new Proxy(target, {});
var q = new Proxy(target, {});
var m = new Map();
m.set(p, "p");
m.set(target, "t");
var a = m.get(p), b = m.get(target), c = m.get(q) === undefined;
print(a + " " + b + " " + c + " " + m.size);
"#;
    check("proxy_key_identity", src, "p t true 2");
}

/// Mixed key kinds in one Map: the identity buckets must not shadow the exact
/// hash buckets for numeric/string/symbol keys interleaved with objects.
#[test]
fn mixed_key_kinds_one_map() {
    let src = r#"
var sym = Symbol("s");
var m = new Map();
var objs = [];
for (var i = 0; i < 40; i++) {
  var o = { i: i };
  objs.push(o);
  m.set(o, "o" + i);
  m.set("k" + i, "s" + i);
  m.set(i, "n" + i);
  m.set(i + 0.5, "f" + i);
}
m.set(sym, "sym");
m.set(true, "bool");
m.set(null, "null");
m.set(undefined, "undef");
var s = 0, bad = 0;
for (i = 0; i < 40; i++) {
  if (m.get(objs[i]) !== "o" + i) bad++;
  if (m.get("k" + i) !== "s" + i) bad++;
  if (m.get(i) !== "n" + i) bad++;
  if (m.get(i + 0.5) !== "f" + i) bad++;
}
if (m.get(sym) !== "sym") bad++;
if (m.get(true) !== "bool") bad++;
if (m.get(null) !== "null") bad++;
if (m.get(undefined) !== "undef") bad++;
print(bad + " " + m.size);
"#;
    check("mixed_key_kinds", src, "0 164");
}

/// `Map` iteration over object keys keeps insertion order from the entries
/// array (never the index), including after deletions (removed keys skipped).
#[test]
fn object_keys_iteration_order_after_delete() {
    let src = r#"
var m = new Map();
var keys = [];
for (var i = 0; i < 40; i++) { var k = { i: i }; keys.push(k); m.set(k, i); }
m.delete(keys[0]);
m.delete(keys[20]);
m.delete(keys[39]);
var seen = [];
m.forEach(function (v, k) { seen.push(v); });
var it = m.entries(), step, cnt = 0;
while (!(step = it.next()).done) { cnt++; }
var vals = 0;
var vit = m.values();
while (!(step = vit.next()).done) { vals += step.value; }
print(seen.join(",") + " | " + cnt + " " + vals);
"#;
    // values 1..38 minus 20 → seen 1..19,21..38, cnt 37, vals 741-20=721.
    check(
        "object_keys_iteration_order",
        src,
        "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38 | 37 721",
    );
}

/// `Map` receiver errors and non-collection receivers stay clean errors.
#[test]
fn receiver_errors_are_clean() {
    check_err(
        "map_get_on_plain_object",
        r#"
var f = Map.prototype.get;
f.call({}, 1);
print("unreachable");
"#,
    );
}
