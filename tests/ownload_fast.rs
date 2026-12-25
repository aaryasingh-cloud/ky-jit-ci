//! Differential pins for the VM's ordinary own-DATA load lane
//! (`Interpreter::try_fast_ordinary_own_load_name`) and the shape-level
//! verdict cache it now consults.
//!
//! The lane answers a property read ONLY when the receiver's live shape proves
//! an existing ordinary own data field (or a dense index object's canonical
//! index), and every other shape — Proxy, accessor, array, typed array,
//! arguments, string exotic, module namespace, environment record — must fall
//! back to the unchanged generic resolution. The cache in front of it stores
//! `(heap owner, immutable shape id, exact key) -> (slot, verdict)`, so the
//! cases below concentrate on the two ways such a cache can go wrong:
//!
//! 1. **A verdict outliving its shape.** Adding, deleting, redefining or
//!    freezing a property must be observed even after the same read has been
//!    served from the cache thousands of times (every shape mutation interns a
//!    NEW shape id, so the old verdict can never apply again).
//! 2. **A shape-level verdict applied to a per-OBJECT fact.** Proxy instances,
//!    the global environment record, accessors and exotic receivers must keep
//!    their own path no matter how hot the shape is.
//!
//! Every expected value is the `node` (V8) answer, produced by running the
//! identical source under node v22.24.0 with `print` bound to
//! `console.log(args.join(' '))`. Each case runs the VM path explicitly
//! (`--tier=vm-only`) so the lane — not the native tier — answers the read.
//!
//! If the `jx` binary is not present every test prints `SKIP` and returns.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program. Every case is a few thousand iterations.
const TIMEOUT: Duration = Duration::from_secs(30);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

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
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out().replace('\n', " | ")),
            Outcome::Err(c) => {
                let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG: still running after 30s".to_string(),
        }
    }
}

fn binary() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = option_env!("CARGO_BIN_EXE_jx") {
        candidates.push(PathBuf::from(p));
    }
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            candidates.push(PathBuf::from(&dir).join("debug").join("jx"));
        }
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        candidates.push(PathBuf::from(m).join("target").join("debug").join("jx"));
    }
    candidates.push(PathBuf::from("target/debug/jx"));
    for p in candidates {
        if p.is_file() {
            return Some(p);
        }
    }
    println!("SKIP: jx binary not found");
    None
}

/// Run `src` under the VM path. Returns the child's outcome.
fn run_js(jx: &Path, src: &str, extra: &[&str]) -> Run {
    let dir = std::env::temp_dir().join("jx_ownload_fast");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("of_{}_{}_{}.js", std::process::id(), n, src.len()));
    if std::fs::write(&path, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let run = spawn(jx, &path, extra);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(jx: &Path, path: &Path, extra: &[&str]) -> Run {
    let mut cmd = Command::new(jx);
    // Tier trace is opt-in (JX_TRACE_TIER) since 2026-12-24: `--tier=…` is a
    // tier SELECTOR, not a request for diagnostics; node writes nothing to
    // stderr, so neither does jx unless this is set. These tests assert which
    // tier answered, so they ask for the trace explicitly.
    cmd.env("JX_TRACE_TIER", "1");
    cmd.arg("--tier=vm-only").args(extra).arg(path);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {}", e),
            }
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
                    stderr: format!("wait failed: {}", e),
                }
            }
        }
    }
}

/// Assert the program exits 0 with exactly the node-verified stdout, and that
/// the VM path (not a fallback tier) executed it.
fn expect(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_js(jx, src, &[]);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want.replace('\n', " | "),
        run.describe()
    );
    assert!(
        run.stderr.contains("JX-TIER: vm"),
        "{}: expected the VM tier to execute the program, stderr was `{}`",
        name,
        run.stderr.replace('\n', " | ")
    );
    assert_eq!(
        run.out(),
        want,
        "{}: wrong output for `{}`",
        name,
        src.replace('\n', " ")
    );
}

// ---------------------------------------------------------------------------
// 1. Warm the cache, then mutate the shape
// ---------------------------------------------------------------------------

#[test]
fn warm_own_read_then_store_and_delete() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "warm_own_read",
        r#"
let o = {alpha:1, beta:2, gamma:3, delta:4};
let t = 0;
for (let i = 0; i < 20000; i++) { t += o.alpha + o.beta + o.gamma + o.delta; }
print(t);
o.alpha = 99;
print(o.alpha, o.beta);
delete o.beta;
print(o.beta, o.alpha);
"#,
        "200000\n99 2\nundefined 99",
    );
}

#[test]
fn cached_own_miss_observes_later_add() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "absent_then_transition",
        r#"
let o = {a:1};
let t = 0;
for (let i = 0; i < 10000; i++) { if (o.zz === undefined) t++; }
print(t);
o.zz = 5;
let s = 0;
for (let i = 0; i < 10000; i++) { s += o.zz; }
print(s, o.zz);
delete o.zz;
print(o.zz);
"#,
        "10000\n50000 5\nundefined",
    );
}

#[test]
fn shared_shape_stays_per_object() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "shared_shape",
        r#"
function mk(v){ return {x:v, y:v*2}; }
let a = mk(1), b = mk(2);
let t = 0;
for (let i = 0; i < 5000; i++) { t += a.x + b.x; }
print(t);
a.x = 100;
print(a.x, b.x, a.y, b.y);
"#,
        "15000\n100 2 2 4",
    );
}

#[test]
fn accessor_defined_after_warm_read() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "accessor_after_warm",
        r#"
let o = {k: 1};
let t = 0;
for (let i = 0; i < 5000; i++) { t += o.k; }
print(t);
let got = 0;
Object.defineProperty(o, "k", {get: function(){ got++; return 77; }});
print(o.k, got, o.k, got);
"#,
        "5000\n77 1 77 2",
    );
}

#[test]
fn delete_own_field_falls_back_to_prototype() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "delete_then_proto",
        r#"
let proto = {z: 9};
let o = Object.create(proto);
o.z = 1;
let t = 0;
for (let i = 0; i < 5000; i++) { t += o.z; }
print(t);
print(delete o.z, o.z);
"#,
        "5000\ntrue 9",
    );
}

// ---------------------------------------------------------------------------
// 2. Accessors, descriptors and integrity
// ---------------------------------------------------------------------------

#[test]
fn accessor_is_never_served_as_data() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "accessor_not_data",
        r#"
let calls = 0;
let o = {d:1};
Object.defineProperty(o, "g", {get: function(){ calls++; return 42; }, configurable:true});
let t = 0;
for (let i = 0; i < 5000; i++) { t += o.d; }
print(t, calls);
let u = 0;
for (let i = 0; i < 10; i++) { u += o.g; }
print(u, calls);
print(Object.getOwnPropertyDescriptor(o, "g").get !== undefined, o.g);
"#,
        "5000 0\n420 10\ntrue 42",
    );
}

#[test]
fn descriptor_and_strict_write() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "descriptor_nonwritable",
        r#"
function strictSet(o, k, v){ "use strict"; o[k] = v; }
let o = {};
Object.defineProperty(o, "k", {value: 3, writable:false, enumerable:false, configurable:true});
let t = 0;
for (let i = 0; i < 5000; i++) { t += o.k; }
print(t);
try { strictSet(o, "k", 4); print("no-throw"); } catch (e) { print("threw", e instanceof TypeError); }
print(o.k, Object.keys(o).length);
Object.defineProperty(o, "k", {get: function(){ return 11; }});
print(o.k);
"#,
        "15000\nthrew true\n3 0\n11",
    );
}

#[test]
fn frozen_object_reads_stay_exact() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "integrity_freeze",
        r#"
function strictSet(o, k, v){ "use strict"; o[k] = v; }
let o = {a:1, b:2};
let t = 0;
for (let i = 0; i < 5000; i++) { t += o.a + o.b; }
print(t);
Object.freeze(o);
print(Object.isFrozen(o), o.a, o.b);
try { strictSet(o, "a", 5); print("no-throw"); } catch (e) { print("threw", e instanceof TypeError); }
print(o.a);
Object.preventExtensions(o);
try { strictSet(o, "c", 6); } catch (e) { print("threw2", e instanceof TypeError); }
print(o.c, Object.isExtensible(o));
"#,
        "15000\ntrue 1 2\nthrew true\n1\nthrew2 true\nundefined false",
    );
}

// ---------------------------------------------------------------------------
// 3. Exotic receivers keep their own path
// ---------------------------------------------------------------------------

#[test]
fn proxy_get_trap_runs_on_every_read() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "proxy_trap",
        r#"
let target = {v: 1};
let gets = 0;
let p = new Proxy(target, {get: function(t,k,r){ gets++; return Reflect.get(t,k,r); }});
let t = 0;
for (let i = 0; i < 100; i++) { t += p.v; }
print(t, gets);
target.v = 5;
print(p.v, gets);
"#,
        "100 100\n5 101",
    );
}

#[test]
fn string_exotic_receiver() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "string_exotic",
        r#"
let s = "abcde";
let t = 0;
for (let i = 0; i < 5000; i++) { t += s.length; }
print(t, s[1], s[99], "x".length);
let w = new String("hi");
print(w.length, w[0], typeof w, w.valueOf());
"#,
        "25000 b undefined 1\n2 h object hi",
    );
}

#[test]
fn typed_array_and_dataview() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "typed_array",
        r#"
let ta = new Uint8Array(4);
ta[0] = 9; ta[1] = 8;
let t = 0;
for (let i = 0; i < 5000; i++) { t += ta[0] + ta[1] + ta.length; }
print(t, ta[2], ta[99], ta.foo);
let dv = new DataView(ta.buffer);
print(dv.byteLength, dv.getUint8(0));
"#,
        "105000 0 undefined undefined\n4 9",
    );
}

#[test]
fn array_length_survives_shape_change() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "array_length",
        r#"
let a = [1,2,3];
let t = 0;
for (let i = 0; i < 5000; i++) { t += a.length; }
print(t);
a.push(4);
print(a.length, a[3]);
a.length = 2;
print(a.length, a[2]);
"#,
        "15000\n4 4\n2 undefined",
    );
}

#[test]
fn arguments_object_mapped_and_unmapped() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "arguments_mapped",
        r#"
function f(a, b) {
  let t = 0;
  for (let i = 0; i < 2000; i++) { t += arguments[0] + arguments[1]; }
  a = 50;
  return [t, arguments[0], arguments.length, arguments[2]];
}
let r = f(1, 2);
print(r[0], r[1], r[2], r[3]);
function g(a) { "use strict"; let t=0; for (let i=0;i<2000;i++){ t += arguments[0]; } a = 99; return [t, arguments[0]]; }
let q = g(1);
print(q[0], q[1]);
"#,
        "6000 50 2 undefined\n2000 1",
    );
}

#[test]
fn dense_index_object() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "dense_index",
        r#"
let o = {};
for (let i = 0; i < 200; i++) { o[i] = i * 2; }
let t = 0;
for (let r = 0; r < 50; r++) { for (let i = 0; i < 200; i++) t += o[i]; }
print(t);
print(o[0], o[199], o[200], o["7"], o.length);
"#,
        "1990000\n0 398 undefined 14 undefined",
    );
}

// ---------------------------------------------------------------------------
// 4. Environment records, TDZ and the global object
// ---------------------------------------------------------------------------

#[test]
fn global_and_closure_environment_reads() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "env_records",
        r#"
var gv = 3;
function read(){ return gv; }
function outer(){
  let x = 7;
  let y = 8;
  return function(){ let t=0; for (let i=0;i<3000;i++){ t += x + y; } return t; };
}
let t = 0;
for (let i = 0; i < 5000; i++) { t += read() + gv; }
print(t);
gv = 4;
print(read(), gv, outer()());
"#,
        "30000\n4 4 45000",
    );
}

#[test]
fn tdz_still_throws_reference_error() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "tdz_let",
        r#"
let ok = false;
try { print(uninit); } catch (e) { ok = e instanceof ReferenceError; }
let uninit = 5;
print(ok, uninit);
let n = 0;
for (let i = 0; i < 3000; i++) { n += uninit; }
print(n);
"#,
        "true 5\n15000",
    );
}

// ---------------------------------------------------------------------------
// 5. Polymorphism, prototype walk and large shapes
// ---------------------------------------------------------------------------

#[test]
fn polymorphic_receivers_keep_their_own_answers() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "polymorphic_shapes",
        r#"
function geta(o){ return o.a; }
let o1 = {a:1}, o2 = {b:0, a:2}, o3 = {c:0, d:0, a:3};
let t = 0;
for (let i = 0; i < 3000; i++) { t += geta(o1) + geta(o2) + geta(o3); }
print(t);
o2.a = 20;
print(geta(o1), geta(o2), geta(o3));
"#,
        "18000\n1 20 3",
    );
}

#[test]
fn inherited_read_then_shadow() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "own_vs_proto",
        r#"
let proto = {v: "proto"};
let o = Object.create(proto);
o.v = "own";
let t = "";
for (let i = 0; i < 3000; i++) { t = o.v; }
print(t);
delete o.v;
print(o.v);
o.v = "again";
print(o.v);
"#,
        "own\nproto\nagain",
    );
}

#[test]
fn prototype_getter_called_every_time() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "proto_getter",
        r#"
let calls = 0;
let proto = {};
Object.defineProperty(proto, "g", {get: function(){ calls++; return 5; }});
let o = Object.create(proto);
let t = 0;
for (let i = 0; i < 2000; i++) { t += o.g; }
print(t, calls);
"#,
        "10000 2000",
    );
}

#[test]
fn large_shape_index_and_delete() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "large_shape",
        r#"
let o = {f0:0,f1:1,f2:2,f3:3,f4:4,f5:5,f6:6,f7:7,f8:8,f9:9,f10:10,f11:11};
let t = 0;
for (let i = 0; i < 3000; i++) { t += o.f0 + o.f5 + o.f11 + o.f6; }
print(t);
print(o.f12, o.missing);
o.f12 = 12;
print(o.f12);
delete o.f5;
print(o.f5);
"#,
        "66000\nundefined undefined\n12\nundefined",
    );
}

#[test]
fn null_prototype_object() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "null_proto",
        r#"
let o = Object.create(null);
o.a = 1;
let t = 0;
for (let i = 0; i < 3000; i++) { t += o.a; }
print(t, o.b, typeof o);
"#,
        "3000 undefined object",
    );
}

#[test]
fn symbol_key_is_never_the_fast_lane() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "symbol_key",
        r#"
let s = Symbol("s");
let o = {[s]: 1, a: 2};
let t = 0;
for (let i = 0; i < 3000; i++) { t += o.a; }
print(t, o[s]);
"#,
        "6000 1",
    );
}

/// Regression pin for the shared-cache discipline: the load lane's cached
/// verdict lives in the SAME table `cached_own_field_slot` answers from, so a
/// lane that declines must never record a bare "no such own field" for a shape
/// whose own properties exist. Function and array objects grow past the
/// inline-scan threshold exactly this way (a closure's own fields are
/// `fid`/`env`/`name`/`length`/`prototype` plus whatever the guest adds), and
/// poisoning their slot entry makes every own read answer `undefined`.
#[test]
fn closure_and_array_own_fields_survive_the_shared_cache() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "closure_own_fields",
        r#"
var f = function(){};
f.k0=0; f.k1=1; f.k2=2; f.k3=3; f.k4=4; f.k5=5; f.k6=6; f.k7=7; f.k8=8; f.k9=9;
print(f.k0, f.k9, f.name, f.length);
var g = function(){};
for (var i = 0; i < 10; i++) { g["k" + i] = i; }
print(g.k0, g.k5, g.k9);
var a = [];
a.n0=0; a.n1=1; a.n2=2; a.n3=3; a.n4=4; a.n5=5; a.n6=6; a.n7=7; a.n8=8; a.n9=9;
print(a.n0, a.n9, a.length, a[0]);
var d = Object.getOwnPropertyDescriptor(f, "k3");
print(d.value, Object.keys(f).length);
var s = 0;
for (var r = 0; r < 1000; r++) { s += f.k0 + f.k9 + g.k5 + a.n9; }
print(s);
var c = function(){};
c.x = 1;
print(c.x, c.name);
"#,
        "0 9 f 0\n0 5 9\n0 9 0 undefined\n3 10\n23000\n1 c",
    );
}

/// The same discipline across a *for-in copy* into a closure, which is how the
/// Test262 harness installs `assert` methods, plus a descriptor check that the
/// value really is the stored one.
#[test]
fn forin_copy_into_function_object() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "forin_into_closure",
        r#"
var m = {a:1, b:2, c:3, d:4, e:5, f:6, g:7, h:8, compareArray:9, z:10};
var o = function(){};
for (var k in m) { o[k] = m[k]; }
print(o.a, o.h, o.compareArray, o.z);
print(o.hasOwnProperty("compareArray"), o.hasOwnProperty("z"), "z" in o);
var s = 0;
for (var r = 0; r < 500; r++) { for (var k2 in m) { s += o[k2]; } }
print(s);
var d = Object.getOwnPropertyDescriptor(o, "compareArray");
print(d.value);
"#,
        "1 8 9 10\ntrue true true\n27500\n9",
    );
}

/// Cache-capacity stress: many distinct shapes read in one loop. Every
/// verdict must stay keyed on its own `(shape, key)` triple, so a bucket
/// collision or eviction can only cost a re-derivation, never an answer.
#[test]
fn many_distinct_shapes_never_alias() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "many_shapes",
        r#"
let objs = [];
for (let i = 0; i < 1500; i++) {
  let o = {};
  for (let k = 0; k < (i % 7); k++) { o["k" + k] = k; }
  o.a = i;
  objs.push(o);
}
let t = 0;
for (let r = 0; r < 4; r++) { for (let i = 0; i < objs.length; i++) { t += objs[i].a; } }
print(t);
print(objs[0].a, objs[1499].a, objs[700].k0, objs[3].k2);
"#,
        "4497000\n0 1499 undefined 2",
    );
}

// ---------------------------------------------------------------------------
// 6. Module namespace (own module, `--module`)
// ---------------------------------------------------------------------------

#[test]
fn module_namespace_reads() {
    let Some(jx) = binary() else { return };
    let dir = std::env::temp_dir().join(format!("jx_ownload_mod_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    if std::fs::create_dir_all(&dir).is_err() {
        println!("SKIP: cannot create fixture directory");
        return;
    }
    let _ = std::fs::write(dir.join("a.js"), "export const n = 7;\nexport let m = 1;\n");
    let main = dir.join("main.js");
    let src = r#"
import * as ns from './a.js';
let t = 0;
for (let i = 0; i < 3000; i++) { t += ns.n; }
print(t, ns.n, ns.then, Object.keys(ns).join(","));
try { ns.n = 9; } catch (e) { print("threw", e instanceof TypeError); }
print(ns.n);
"#;
    if std::fs::write(&main, src).is_err() {
        println!("SKIP: cannot write fixture");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    let run = spawn(&jx, &main, &["--module"]);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "module namespace: expected exit 0, got {}",
        run.describe()
    );
    assert_eq!(
        run.out(),
        "21000 7 undefined m,n\nthrew true\n7",
        "module namespace: wrong output"
    );
}
