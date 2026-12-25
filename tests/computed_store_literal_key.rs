//! `o["x"] = v` — a computed member store whose key is a LITERAL string — is
//! the same operation as `o.x = v`, and must lower to the same store.
//!
//! The storepark analysis measured the computed spelling parking **1.000
//! operation per store**: the lowerer emitted `SetElem` for EVERY computed
//! store (`semantic_to_bytecode.rs`), and the native baseline's `SetElem` lane
//! only covers element receivers, so a named store on an ordinary object
//! declined and delegated the whole operation to the JX-VM (~22 µs, 145× node
//! on a computed-store loop) while `o.x = v` ran inline through `SetPropConst`
//! with zero parks.
//!
//! The relax converts a computed store to the named lane only when the key is
//! a literal string that is **not** a canonical numeric index string
//! (ES §7.1.17) — on an Array/TypedArray `"0"`, `"1.5"`, `"-0"`, `"NaN"`,
//! `"Infinity"` and `"4294967296"` are ELEMENTS, not property names, so those
//! keep `SetElem` byte for byte — and only when the named lane is provably
//! equivalent for the receiver: always in sloppy code, and in strict code only
//! for a provably-object receiver (a strict `PutValue` on a primitive base must
//! throw TypeError, which the computed lane does and the named lane does not).
//!
//! Every expected value below is the `node` v22.24.0 answer for the identical
//! source. Each case is run on the default tier and on `--tier=vm-only`, so a
//! difference between the two execution paths fails here too. If the `jx`
//! binary is not present every test prints `SKIP`; a build without the
//! per-function native tier reports no parks and the park assertions say so
//! instead of failing.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Poll granularity while waiting for a child.
const POLL: Duration = Duration::from_millis(5);

/// `print` in jx, `console.log` in node — without ever *declaring* `print`
/// (a declaration would shadow jx's own global) and without a function
/// expression (a nested closure in `<main>` costs it the native lane, which
/// would hide the per-operation park count this file measures).
const PRELUDE: &str =
    "var OUT = (typeof print === 'function') ? print : console.log;\n";

/// The store loop the park count is measured on. `store` is spliced in.
fn loop_src(store: &str) -> String {
    format!(
        "{PRELUDE}var o = {{x: 0}}; var a = []; var n = 0; \
         for (var i = 0; i < 50000; i++) {{ {store} }} \
         OUT(o.x, a.length, n);\n"
    )
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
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
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out().replace('\n', " | ")),
            Outcome::Err(c) => format!(
                "exited {c}, printed `{}`, stderr `{}`",
                self.out().replace('\n', " | "),
                self.stderr.lines().rev().take(2).collect::<Vec<_>>().join(" | ")
            ),
            Outcome::Signal(s) => format!("died with signal {s}, stderr `{}`", self.stderr),
            Outcome::Hang => "timed out".to_string(),
        }
    }

    /// `vm_op_calls=` from the driver's granular stats line, when the build has
    /// a per-function native tier. `None` means "this build cannot park".
    fn vm_op_calls(&self) -> Option<u64> {
        let line = self.stderr.lines().find(|l| l.contains("JX-GRANULAR-STATS"))?;
        line.split_whitespace()
            .find_map(|f| f.strip_prefix("vm_op_calls="))
            .and_then(|v| v.parse().ok())
    }
}

fn binary() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = option_env!("CARGO_BIN_EXE_jx") {
        candidates.push(PathBuf::from(p));
    }
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            candidates.push(PathBuf::from(&dir).join("release").join("jx"));
            candidates.push(PathBuf::from(&dir).join("debug").join("jx"));
        }
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        candidates.push(PathBuf::from(&m).join("target").join("release").join("jx"));
        candidates.push(PathBuf::from(&m).join("target").join("debug").join("jx"));
    }
    candidates.push(PathBuf::from("target/release/jx"));
    candidates.push(PathBuf::from("target/debug/jx"));
    for p in candidates {
        if p.is_file() {
            return Some(p);
        }
    }
    println!("SKIP: jx binary not found");
    None
}

fn scratch(tag: &str, src: &str) -> Option<PathBuf> {
    let dir = std::env::temp_dir().join("jx_computed_store_literal_key");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("cs_{}_{}_{}.js", std::process::id(), n, tag));
    std::fs::write(&path, src).ok()?;
    Some(path)
}

/// Run one program under the given tier argument (`None` = the default tier)
/// and environment additions.
fn run_with(jx: &Path, tier: Option<&str>, env: &[(&str, &str)], tag: &str, src: &str) -> Run {
    let Some(path) = scratch(tag, src) else {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    };
    let mut cmd = Command::new(jx);
    if let Some(t) = tier {
        cmd.arg(t);
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.arg(&path).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {e}"),
            };
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                use std::io::Read;
                use std::os::unix::process::ExitStatusExt;
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut stdout);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut stderr);
                }
                let _ = std::fs::remove_file(&path);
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
                    let _ = std::fs::remove_file(&path);
                    return Run {
                        outcome: Outcome::Hang,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                return Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {e}"),
                };
            }
        }
    }
}

/// Assert one program answers `want` on the default tier and on the VM tier.
fn expect(jx: &Path, name: &str, body: &str, want: &str) {
    let src = format!("{PRELUDE}{body}");
    let default = run_with(jx, None, &[], name, &src);
    assert_eq!(default.outcome, Outcome::Ok, "{name} (default): {}", default.describe());
    assert_eq!(default.out(), want, "{name} (default)");
    let vm = run_with(jx, Some("--tier=vm-only"), &[], name, &src);
    assert_eq!(vm.outcome, Outcome::Ok, "{name} (vm-only): {}", vm.describe());
    assert_eq!(vm.out(), want, "{name} (vm-only)");
}

/// The node-verified answers for every spelling of a literal-key store.
///
/// Each case is run twice: once with the literal spelling and once with the
/// named spelling (`o.x = v`), asserting the identical output — that is the
/// property the relax must not break.
#[test]
fn literal_key_store_answers_match_the_named_form() {
    let Some(jx) = binary() else { return };
    // (tag, literal spelling, named spelling, node answer)
    let cases: &[(&str, &str, &str, &str)] = &[
        (
            "plain_object",
            "var o = {}; o[\"x\"] = 5; o[\"a b\"] = 6; o[\"01\"] = 7; o[\"-1\"] = 8; o[\"length\"] = 9; \
             OUT(o.x, o[\"a b\"], o[\"01\"], o[\"-1\"], o[\"length\"], Object.keys(o).join(\",\"));",
            "var o = {}; o.x = 5; o[\"a b\"] = 6; o[\"01\"] = 7; o[\"-1\"] = 8; o.length = 9; \
             OUT(o.x, o[\"a b\"], o[\"01\"], o[\"-1\"], o.length, Object.keys(o).join(\",\"));",
            "5 6 7 8 9 x,a b,01,-1,length",
        ),
        (
            "array_numeric_string_is_an_element",
            "var a = []; a[\"0\"] = 7; a[\"2\"] = 9; OUT(a.length, a[0], a[2], a[1], Object.keys(a).join(\",\"));",
            "var a = []; a[0] = 7; a[2] = 9; OUT(a.length, a[0], a[2], a[1], Object.keys(a).join(\",\"));",
            "3 7 9 undefined 0,2",
        ),
        (
            "array_length_string_truncates",
            "var a = [1,2,3]; a[\"length\"] = 1; OUT(a.length, a.join(\",\"), a[1]);",
            "var a = [1,2,3]; a.length = 1; OUT(a.length, a.join(\",\"), a[1]);",
            "1 1 undefined",
        ),
        (
            "typed_array_index_vs_expando",
            "var t = new Float64Array(2); t[\"0\"] = 1.5; t[\"9\"] = 4; t[\"1.5\"] = 9; t[\"-0\"] = 3; t[\"NaN\"] = 1; \
             OUT(t[0], t.length, t[\"9\"], t[\"1.5\"], t[\"-0\"], t[\"NaN\"], Object.keys(t).join(\",\"));",
            "var t = new Float64Array(2); t[0] = 1.5; t[9] = 4; t[\"1.5\"] = 9; t[\"-0\"] = 3; t[\"NaN\"] = 1; \
             OUT(t[0], t.length, t[9], t[\"1.5\"], t[\"-0\"], t[\"NaN\"], Object.keys(t).join(\",\"));",
            "1.5 2 undefined undefined undefined undefined 0,1",
        ),
        (
            "proxy_set_trap_count",
            "var n = 0; \
             var p = new Proxy({}, {set: function(t,k,v,r){ n++; return Reflect.set(t,k,v,r); }}); \
             p[\"z\"] = 8; p.z = 9; p[\"q r\"] = 10; OUT(n, p.z, p[\"q r\"]);",
            "var n = 0; \
             var p = new Proxy({}, {set: function(t,k,v,r){ n++; return Reflect.set(t,k,v,r); }}); \
             p.z = 8; p.z = 9; p[\"q r\"] = 10; OUT(n, p.z, p[\"q r\"]);",
            "3 9 10",
        ),
        (
            "accessor_setter",
            "var seen = []; var s = {}; \
             Object.defineProperty(s, \"acc\", {set: function(v){ seen.push(\"set:\" + v + \":\" + (this === s)); }, \
                                                get: function(){ return 42; }, configurable: true}); \
             s[\"acc\"] = 3; OUT(seen.join(\",\"), s.acc);",
            "var seen = []; var s = {}; \
             Object.defineProperty(s, \"acc\", {set: function(v){ seen.push(\"set:\" + v + \":\" + (this === s)); }, \
                                                get: function(){ return 42; }, configurable: true}); \
             s.acc = 3; OUT(seen.join(\",\"), s.acc);",
            "set:3:true 42",
        ),
        (
            "frozen_and_non_extensible",
            "var f = Object.freeze({a: 1}); f[\"a\"] = 2; f[\"b\"] = 3; \
             var ne = Object.preventExtensions({}); ne[\"n\"] = 1; \
             OUT(f.a, f.b, Object.keys(f).join(\",\"), Object.keys(ne).length);",
            "var f = Object.freeze({a: 1}); f.a = 2; f.b = 3; \
             var ne = Object.preventExtensions({}); ne.n = 1; \
             OUT(f.a, f.b, Object.keys(f).join(\",\"), Object.keys(ne).length);",
            "1 undefined a 0",
        ),
        (
            "keys_order",
            "var k = {}; k.z = 1; k[\"a\"] = 2; k.m = 3; k[\"b c\"] = 4; OUT(Object.keys(k).join(\",\"));",
            "var k = {}; k.z = 1; k.a = 2; k.m = 3; k[\"b c\"] = 4; OUT(Object.keys(k).join(\",\"));",
            "z,a,m,b c",
        ),
        (
            "descriptor_after_store",
            "var d = {}; d[\"x\"] = 1; var g = Object.getOwnPropertyDescriptor(d, \"x\"); \
             OUT(g.value, g.writable, g.enumerable, g.configurable);",
            "var d = {}; d.x = 1; var g = Object.getOwnPropertyDescriptor(d, \"x\"); \
             OUT(g.value, g.writable, g.enumerable, g.configurable);",
            "1 true true true",
        ),
        (
            "inherited_setter",
            "var hits = 0; var proto = {set inh(v){ hits = v; }}; \
             var child = Object.create(proto); child[\"inh\"] = 77; \
             OUT(hits, Object.prototype.hasOwnProperty.call(child, \"inh\"));",
            "var hits = 0; var proto = {set inh(v){ hits = v; }}; \
             var child = Object.create(proto); child.inh = 77; \
             OUT(hits, Object.prototype.hasOwnProperty.call(child, \"inh\"));",
            "77 false",
        ),
        (
            "arguments_object",
            "function af(){ arguments[\"extra\"] = 1; return arguments.length + \":\" + arguments.extra; } OUT(af(1,2));",
            "function af(){ arguments.extra = 1; return arguments.length + \":\" + arguments.extra; } OUT(af(1,2));",
            "2:1",
        ),
        (
            "array_expando",
            "var ae = [1,2]; ae[\"tag\"] = \"t\"; OUT(ae.length, ae.tag, Object.keys(ae).join(\",\"));",
            "var ae = [1,2]; ae.tag = \"t\"; OUT(ae.length, ae.tag, Object.keys(ae).join(\",\"));",
            "2 t 0,1,tag",
        ),
    ];
    for &(tag, lit, named, want) in cases {
        expect(&jx, &format!("{tag}_lit"), lit, want);
        expect(&jx, &format!("{tag}_named"), named, want);
    }
}

/// A computed store with a RUNTIME key keeps the dynamic element path, and a
/// numeric-string key on an array stays an element store — unchanged.
#[test]
fn runtime_key_and_element_stores_are_unchanged() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "runtime_key",
        "var o = {}; var k = \"x\"; o[k] = 9; OUT(o.x, o[k]);",
        "9 9",
    );
    expect(
        &jx,
        "runtime_numeric_key_on_array",
        "var a = []; var k = \"0\"; a[k] = 5; OUT(a.length, a[0]);",
        "1 5",
    );
    expect(
        &jx,
        "literal_numeric_key_on_array",
        "var a = []; a[\"0\"] = 5; a[\"1\"] = 6; OUT(a.length, a[0], a[1], Object.keys(a).join(\",\"));",
        "2 5 6 0,1",
    );
    expect(
        &jx,
        "typed_array_out_of_range_silent",
        "var t = new Float64Array(2); t[\"9\"] = 4; OUT(t[9], t.length, Object.keys(t).join(\",\"));",
        "undefined 2 0,1",
    );
}

/// A primitive receiver: sloppy [[Set]] is a silent no-op, a strict one throws
/// TypeError. The computed lane used to raise for the sloppy case; the relax
/// routes it through the named lane (correct). The strict case stays on the
/// computed lane (fail-closed), which is what throws.
#[test]
fn primitive_receivers_keep_put_value_semantics() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "sloppy_string_primitive",
        "var s = \"abc\"; s[\"x\"] = 1; OUT(s.length, s.x);",
        "3 undefined",
    );
    expect(
        &jx,
        "sloppy_number_primitive",
        "var n = 5; n[\"x\"] = 1; OUT(n, n.x);",
        "5 undefined",
    );
    expect(
        &jx,
        "strict_string_primitive_throws",
        "var r = \"none\"; \
         try { (function(){ \"use strict\"; var q = \"abc\"; q[\"x\"] = 1; })(); } \
         catch (e) { r = e.constructor.name; } OUT(r);",
        "TypeError",
    );
    expect(
        &jx,
        "null_receiver_throws",
        "var r = \"none\"; try { var z = null; z[\"x\"] = 1; } catch (e) { r = e.constructor.name; } OUT(r);",
        "TypeError",
    );
}

/// The measured property: a literal-key store loop parks **nothing**, while the
/// same loop with a runtime key (or with a numeric-string key on an array)
/// still parks one operation per store. Both arms keep their answer.
#[test]
fn literal_key_store_loop_parks_nothing() {
    let Some(jx) = binary() else { return };
    // The runtime park latch and the bottom-frame handoff would cap the park
    // count, hiding the per-operation cost; the measurement arm turns both off.
    const MEASURE: [(&str, &str); 3] = [
        ("JX_TRACE_TIER", "1"),
        ("JX_NATIVE_DEMOTE", "0"),
        ("JX_BL_TAIL_HANDOFF", "0"),
    ];
    let literal = run_with(&jx, None, &MEASURE, "park_lit", &loop_src("o[\"x\"] = i;"));
    let named = run_with(&jx, None, &MEASURE, "park_named", &loop_src("o.x = i;"));
    let runtime = run_with(&jx, None, &MEASURE, "park_dyn", &loop_src("var k = \"x\"; o[k] = i;"));
    let element = run_with(&jx, None, &MEASURE, "park_elem", &loop_src("a[\"0\"] = i;"));
    let element_num = run_with(&jx, None, &MEASURE, "park_elemnum", &loop_src("a[0] = i;"));
    for r in [&literal, &named, &runtime] {
        assert_eq!(r.outcome, Outcome::Ok, "park loop: {}", r.describe());
        assert_eq!(r.out(), "49999 0 0", "park loop answer: {}", r.describe());
    }
    for r in [&element, &element_num] {
        assert_eq!(r.outcome, Outcome::Ok, "park loop: {}", r.describe());
        assert_eq!(r.out(), "0 1 0", "park loop answer: {}", r.describe());
    }
    let Some(lit) = literal.vm_op_calls() else {
        println!("SKIP: this build has no per-function native tier (no parks to count)");
        return;
    };
    let named_parks = named.vm_op_calls().unwrap_or(lit);
    let runtime_parks = runtime.vm_op_calls().unwrap_or(0);
    let element_parks = element.vm_op_calls().unwrap_or(0);
    let element_num_parks = element_num.vm_op_calls().unwrap_or(0);
    // The literal store must cost no more than the named store (both are the
    // same opcode after the relax): a small constant of prologue operations,
    // never one per iteration.
    assert!(
        lit <= named_parks + 32,
        "o[\"x\"] = i must park like o.x = i: literal={lit} named={named_parks}"
    );
    assert!(
        lit < 1000,
        "o[\"x\"] = i must not park per iteration (50000 stores): {lit} parks"
    );
    // The unchanged lanes still pay one park per store — the control arms.
    assert!(
        runtime_parks > 40000,
        "a runtime key must still park per store: {runtime_parks} parks"
    );
    assert!(
        element_parks > 40000,
        "a numeric-string key on an array must still be an element store (park per store): \
         {element_parks} parks"
    );
    // ... and a real element store is still answered natively, so the array
    // control above is measuring the string-key refusal and not a broken lane.
    assert!(
        element_num_parks < 1000,
        "a[0] = i must stay on the native element lane: {element_num_parks} parks"
    );
}
