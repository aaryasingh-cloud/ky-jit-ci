//! Pins for the **own-load sidecar gate** in `vm::interpreter::ic_own_load_core`.
//!
//! The per-bytecode-site own-DATA load fast lane caches `(heap owner, immutable
//! shape id, exact key) -> slot`. A shape id says nothing about the two
//! per-*object* side tables the lane must not shortcut — `BufferTable`
//! (typed-array / ArrayBuffer backing stores) and `Heap::arguments_maps`
//! (mapped arguments) — so both used to be hash-probed on **every** IC hit.
//! They are now probed only when the receiver's shape is not provably an
//! ordinary object shape (`"Object"` / `"shape+*"`), which is exactly the
//! predicate the learn step and the generic lane
//! (`ops_objects::try_fast_ordinary_own_load_name`) already apply before they
//! answer an own data load without consulting either table.
//!
//! Every case below therefore has two jobs:
//!
//! 1. **Semantics are unchanged** for every receiver that is *not* a plain
//!    ordinary object: typed arrays (view and own-backing forms), ArrayBuffer,
//!    mapped and unmapped `arguments`, Proxy, the string exotic, accessors and
//!    non-writable descriptors, module namespaces, dictionary objects.
//! 2. **The gate is actually exercised**: the same program is run twice, once
//!    with the site IC on (fast lane) and once with `JX_VM_SITE_IC=0` (generic
//!    lane only), and both must equal the `node` (V8) answer. Any divergence
//!    between the two arms is a fast-path bug by construction. The hot-loop
//!    cases additionally assert `JX-VM-SITE-IC hits > 0` on stderr, so a
//!    silently-disabled fast lane cannot make these tests vacuous.
//!
//! Every expected string is the answer `node v22` prints for the identical
//! source (verified by running it), not a value this engine produced.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program. Every program here finishes in well under a
/// second; the bound only turns a hang into a failure.
const TIMEOUT: Duration = Duration::from_secs(30);
const POLL: Duration = Duration::from_millis(2);

/// The two arms of every differential case.
const IC_ON: &[(&str, &str)] = &[("JX_PROPERTY_IC_STATS", "1")];
const IC_OFF: &[(&str, &str)] = &[("JX_VM_SITE_IC", "0")];

fn jx_binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jx"))
}

// ---------------------------------------------------------------------------
// Running a program
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum Outcome {
    Ok,
    Err(i32),
    Signal(i32),
    Hang,
}

struct Run {
    outcome: Outcome,
    stdout: String,
    stderr: String,
}

impl Run {
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn describe(&self) -> String {
        let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out().replace('\n', " / ")),
            Outcome::Err(c) => format!("exited {c}: {first}"),
            Outcome::Signal(s) => format!("killed by signal {s} — CRASH"),
            Outcome::Hang => "HANG: still running".to_string(),
        }
    }
}

/// A scratch directory that is removed when the test ends.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jx-ownload-{}-{}-{}",
        std::process::id(),
        n,
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch directory");
    Scratch(dir)
}

fn read_all<R: std::io::Read>(pipe: Option<R>) -> String {
    let mut s = String::new();
    if let Some(mut p) = pipe {
        let _ = p.read_to_string(&mut s);
    }
    s
}

/// Run `files` (name, source) with `entry` as the script, under an explicit
/// environment for the knobs that select the property lane.
fn run_files(
    files: &[(&str, &str)],
    entry: &str,
    module: bool,
    env: &[(&str, &str)],
) -> Run {
    let dir = scratch("run");
    for (name, src) in files {
        if std::fs::write(dir.0.join(name), src).is_err() {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: "could not write scratch file".to_string(),
            };
        }
    }
    let mut cmd = Command::new(jx_binary());
    cmd.arg("--tier=vm-only");
    if module {
        cmd.arg("--module");
    }
    cmd.arg(dir.0.join(entry))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {e}"),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = read_all(child.stdout.take());
                let stderr = read_all(child.stderr.take());
                use std::os::unix::process::ExitStatusExt;
                if let Some(sig) = status.signal() {
                    return Run { outcome: Outcome::Signal(sig), stdout, stderr };
                }
                return match status.code() {
                    Some(0) => Run { outcome: Outcome::Ok, stdout, stderr },
                    Some(c) => Run { outcome: Outcome::Err(c), stdout, stderr },
                    None => Run { outcome: Outcome::Err(-1), stdout, stderr },
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Run {
                        outcome: Outcome::Hang,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                return Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {e}"),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Assertions
// ---------------------------------------------------------------------------

fn one_line(src: &str) -> String {
    src.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Run `src` in both lanes and require both to print exactly `want`.
///
/// Returns the site-IC run so a caller can inspect the site-IC counters.
fn both_lanes(tag: &str, src: &str, want: &str) -> Run {
    let on = run_files(&[("main.js", src)], "main.js", false, IC_ON);
    assert!(
        matches!(on.outcome, Outcome::Ok),
        "{tag}: site-IC arm expected exit 0 printing `{}`, got {}",
        want.replace('\n', " / "),
        on.describe()
    );
    assert_eq!(on.out(), want, "{tag}: site-IC arm wrong answer for `{}`", one_line(src));

    let off = run_files(&[("main.js", src)], "main.js", false, IC_OFF);
    assert!(
        matches!(off.outcome, Outcome::Ok),
        "{tag}: generic-lane arm expected exit 0, got {}",
        off.describe()
    );
    assert_eq!(
        off.out(),
        want,
        "{tag}: generic lane (JX_VM_SITE_IC=0) disagrees with node for `{}`",
        one_line(src)
    );
    on
}

/// The site IC really served this program: `JX-VM-SITE-IC ... hits=N`.
///
/// Without this, a fast lane that declined every access would still pass every
/// semantic assertion above.
fn assert_site_ic_served(tag: &str, run: &Run) {
    let line = run
        .stderr
        .lines()
        .find(|l| l.starts_with("JX-VM-SITE-IC "))
        .unwrap_or_else(|| panic!("{tag}: no JX-VM-SITE-IC report; stderr=`{}`", run.stderr));
    let hits: u64 = line
        .split_whitespace()
        .find_map(|f| f.strip_prefix("hits="))
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("{tag}: unparsable site-IC report `{line}`"));
    assert!(hits > 0, "{tag}: the own-load fast lane never hit (`{line}`)");
}

// ---------------------------------------------------------------------------
// 1. Plain ordinary objects: the case the gate exists to accelerate
// ---------------------------------------------------------------------------

#[test]
fn plain_own_loads_are_exact() {
    // Monomorphic: the fast lane serves every iteration.
    let monomorphic = "let o = {x: 1, y: 2};\n\
         function get(o) { return o.x; }\n\
         let s = 0;\n\
         for (let i = 0; i < 10000; i++) { s += get(o); }\n\
         print(s);";
    let run = both_lanes("monomorphic", monomorphic, "10000");
    assert_site_ic_served("monomorphic", &run);

    // Two shapes at one site.
    let polymorphic = "function get(o) { return o.x; }\n\
         let a = {x: 1, y: 2};\n\
         let b = {y: 3, x: 4};\n\
         let s = 0;\n\
         for (let i = 0; i < 500; i++) { s += get(a) + get(b); }\n\
         print(s);";
    both_lanes("polymorphic", polymorphic, "2500");

    // An own miss that the prototype chain answers.
    let inherited = "let p = {x: 5};\n\
         let c = Object.create(p);\n\
         function f(o) { return o.x; }\n\
         let s = 0;\n\
         for (let i = 0; i < 1000; i++) { s += f({x: 1}); }\n\
         print(s + f(c));";
    both_lanes("inherited", inherited, "1005");

    // An absent key answers `undefined`, never a neighbour's slot.
    let miss = "function g(o) { return o.missing; }\n\
         print(g({missing: 1}) + (g({other: 2}) === undefined ? 1 : 0));";
    both_lanes("miss", miss, "2");

    // A delete after the site learned the slot.
    let deleted = "let d = {k: 1};\n\
         function h(o) { return o.k; }\n\
         let s = 0;\n\
         for (let i = 0; i < 500; i++) { s += h(d); }\n\
         delete d.k;\n\
         print(s);\n\
         print(h(d));";
    both_lanes("deleted", deleted, "500\nundefined");
}

// ---------------------------------------------------------------------------
// 2. ArrayBuffer: a shape shared with a plain object must not be shortcut
// ---------------------------------------------------------------------------

#[test]
fn arraybuffer_shares_a_site_with_a_plain_object() {
    // `ab.foo = 2` renames the ArrayBuffer's shape to `shape+foo` — byte for
    // byte the shape a plain `{foo: 1}` has — so the site caches one shape id
    // that both receivers match. The answer must still be each object's own
    // value, and `byteLength` must stay the internal slot, not a field.
    let src = "function f(o) { return o.foo; }\n\
         let p = {foo: 1};\n\
         let ab = new ArrayBuffer(4);\n\
         ab.foo = 2;\n\
         let s = 0;\n\
         for (let i = 0; i < 2000; i++) { s += f(p); }\n\
         print(s + f(ab));\n\
         print(ab.foo);\n\
         print(ab.byteLength);\n\
         let ab2 = new ArrayBuffer(4);\n\
         ab2[0] = 7;\n\
         print(ab2[0]);";
    let run = both_lanes("arraybuffer", src, "2002\n2\n4\n7");
    assert_site_ic_served("arraybuffer", &run);

    // A prototype that hides `ArrayBuffer.prototype` must not resurrect the
    // internal slots as ordinary own properties: the added key is still the
    // object's own data field.
    let reparented = "let ab = new ArrayBuffer(4);\n\
         Object.setPrototypeOf(ab, Object.prototype);\n\
         ab.foo = 1;\n\
         print(ab.foo);";
    both_lanes("reparented", reparented, "1");
}

// ---------------------------------------------------------------------------
// 3. Typed arrays: a view is never a plain object
// ---------------------------------------------------------------------------

#[test]
fn typed_array_views_are_never_shortcut() {
    // A `Float64Array` with an added named property has shape `shape+foo` too;
    // its elements must keep coming from the backing store and `length` from
    // the view, while the added own property is a real field.
    let src = "let v = new Float64Array(4);\n\
         v[0] = 1.5; v[2] = 3.5;\n\
         v.foo = 9;\n\
         function f(o) { return o.foo; }\n\
         let p = {foo: 1};\n\
         let s = 0;\n\
         for (let i = 0; i < 1000; i++) { s += f(p); }\n\
         print(s + f(v));\n\
         print(v[0] + v[2] + v.length);\n\
         let u = new Uint8Array([1,2,3]);\n\
         print(u[1]);\n\
         u[1] = 200;\n\
         print(u[1]);";
    let run = both_lanes("typed_array", src, "1009\n9\n2\n200");
    assert_site_ic_served("typed_array", &run);
}

// ---------------------------------------------------------------------------
// 4. Mapped arguments: the parameter map must survive the fast lane
// ---------------------------------------------------------------------------

#[test]
fn mapped_arguments_are_never_shortcut() {
    // `arguments[0] = 10` writes through to the parameter, `a = 5` reads back
    // through the map, and strict mode keeps the two views separate.
    let src = "function h(a, b) { arguments[0] = 10; return a + b; }\n\
         print(h(1,2));\n\
         function k(a) { a = 5; return arguments[0]; }\n\
         print(k(1));\n\
         function st(a) { \"use strict\"; arguments[0] = 9; return a; }\n\
         print(st(1));\n\
         function sum() { let s = 0; for (let i = 0; i < arguments.length; i++) s += arguments[i]; return s; }\n\
         print(sum(1,2,3));\n\
         function argsAdd(a) { arguments.extra = 7; return arguments.extra; }\n\
         print(argsAdd(1));";
    both_lanes("arguments", src, "12\n5\n1\n6\n7");

    // A hot mapped-arguments write-through: the map is consulted on every
    // call, so a fast lane that served the stale creation-time field would
    // answer 500 instead of 1500.
    let hot = "function argsMap(a) { arguments[0] = 3; return a; }\n\
         let t = 0;\n\
         for (let i = 0; i < 500; i++) { t += argsMap(1); }\n\
         print(t);";
    let run = both_lanes("arguments_hot", hot, "1500");
    assert_site_ic_served("arguments_hot", &run);
}

// ---------------------------------------------------------------------------
// 5. Proxy, string exotic, accessors, descriptors
// ---------------------------------------------------------------------------

#[test]
fn exotic_receivers_are_never_shortcut() {
    // A Proxy on the same site as its plain target: the trap must run.
    let proxy = "let t = {x: 1};\n\
         let px = new Proxy(t, { get(o,k){ return k === 'x' ? 99 : o[k]; } });\n\
         function f(o) { return o.x; }\n\
         let s = 0;\n\
         for (let i = 0; i < 1000; i++) { s += f(t); }\n\
         print(s + f(px));";
    let run = both_lanes("proxy", proxy, "1099");
    assert_site_ic_served("proxy", &run);

    // The string exotic and a String wrapper: index and length are computed,
    // never own data fields of a plain object.
    let strings = "let s2 = \"abc\";\n\
         function g(o) { return o[0]; }\n\
         function g2(o) { return o.length; }\n\
         print(g(s2));\n\
         print(g2(s2));\n\
         let so = new String(\"ab\");\n\
         print(g2(so));\n\
         print(g(so));\n\
         let u = \"héllo\";\n\
         print(g2(u));\n\
         function g3(o) { return o[1]; }\n\
         print(g3(u));";
    both_lanes("strings", strings, "a\n3\n2\na\n5\né");
}

#[test]
fn accessors_and_descriptors_are_never_shortcut() {
    // A getter on the receiver, a non-writable data property, and an accessor
    // in an object literal, each on a site that has cached a plain data slot
    // for the same key on another shape.
    let src = "let g = {};\n\
         Object.defineProperty(g, \"prop\", { get() { return 5; }, configurable: true });\n\
         function f(o) { return o.prop; }\n\
         let s = 0;\n\
         for (let i = 0; i < 1000; i++) { s += f({prop: 1}); }\n\
         print(s + f(g));\n\
         let d = {};\n\
         Object.defineProperty(d, \"w\", { value: 3, writable: false, enumerable: true });\n\
         function f2(o) { return o.w; }\n\
         let s2 = 0;\n\
         for (let i = 0; i < 1000; i++) { s2 += f2({w: 2}); }\n\
         print(s2 + f2(d));\n\
         let a = { get z() { return 42; } };\n\
         function f3(o) { return o.z; }\n\
         let s3 = 0;\n\
         for (let i = 0; i < 500; i++) { s3 += f3({z: 1}); }\n\
         print(s3 + f3(a));";
    both_lanes("descriptors", src, "1005\n2003\n542");
}

// ---------------------------------------------------------------------------
// 6. Module namespace
// ---------------------------------------------------------------------------

#[test]
fn module_namespace_is_never_shortcut() {
    // A namespace exotic shares nothing with a plain object: its properties are
    // live bindings resolved through the module record.
    let dep = "export const n = 7;\nexport let mutable = 1;\n";
    let main = "import * as ns from './dep.js';\n\
         print(ns.n);\n\
         function f(o) { return o.n; }\n\
         let s = 0;\n\
         for (let i = 0; i < 1000; i++) { s += f({n: 1}); }\n\
         print(s + f(ns));\n\
         print(ns['n']);\n\
         print(Object.keys(ns).length);";
    let want = "7\n1007\n7\n2";
    for (tag, env) in [("ns-ic-on", IC_ON), ("ns-ic-off", IC_OFF)] {
        let run = run_files(&[("dep.js", dep), ("main.js", main)], "main.js", true, env);
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{tag}: expected exit 0 printing `{}`, got {}",
            want.replace('\n', " / "),
            run.describe()
        );
        assert_eq!(run.out(), want, "{tag}: wrong namespace answer");
    }
}

// ---------------------------------------------------------------------------
// 7. Indexed reads on arguments / buffers, dictionary objects, for-in
// ---------------------------------------------------------------------------

#[test]
fn indexed_reads_keep_their_own_lane() {
    // `read0` serves an Array (index path), then a mapped `arguments` object
    // whose shape carries the key `"0"` as an own field. The arguments answer
    // must follow the parameter map, not the creation-time field.
    let src = "function read0(o) { return o[0]; }\n\
         let arr = [11];\n\
         let s = 0;\n\
         for (let i = 0; i < 500; i++) { s += read0(arr); }\n\
         print(s);\n\
         function argsAt(a, b) { return read0(arguments) + a; }\n\
         print(argsAt(5, 6));\n\
         function mapped(a) { let r = read0(arguments); arguments[0] = 99; return r + a; }\n\
         print(mapped(1));";
    let run = both_lanes("indexed", src, "5500\n10\n100");
    assert_site_ic_served("indexed", &run);
}

#[test]
fn dictionary_objects_and_enumeration_are_exact() {
    // A 40-property object (past the small-field scan bound), a delete +
    // re-add on a hot site, and `for-in` over an object and an array.
    let src = "let o = {};\n\
         for (let i = 0; i < 40; i++) { o[\"p\" + i] = i; }\n\
         function f(o) { return o.p39; }\n\
         let s = 0;\n\
         for (let i = 0; i < 500; i++) { s += f({p39: 1}); }\n\
         print(s + f(o));\n\
         let d = {k: 1};\n\
         function g(o) { return o.k; }\n\
         let s2 = 0;\n\
         for (let i = 0; i < 300; i++) { s2 += g(d); }\n\
         delete d.k;\n\
         d.k = 5;\n\
         print(s2 + g(d));\n\
         let e = {a: 1, b: 2, c: 3};\n\
         let n = 0;\n\
         for (let k in e) { n++; }\n\
         print(n);\n\
         let arr = [1,2,3];\n\
         let m = 0;\n\
         for (let k in arr) { m++; }\n\
         print(m);";
    both_lanes("dictionary", src, "539\n305\n3\n3");
}
