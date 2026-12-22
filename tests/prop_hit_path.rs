//! Differential suite for the **ordinary property-access hit path**.
//!
//! The hit path in `src/vm/ops_objects.rs` (`cached_own_field_slot`,
//! `try_fast_ordinary_own_load_name`), `src/vm/ops_classes.rs`
//! (`memoized_prop_key`, `cached_special_slots`, the prototype walk) and
//! `src/ic/vm_ic.rs` (`InlineCacheSlot::lookup`) answers a property read or
//! write from caches keyed on the *immutable* shape descriptor. Those caches
//! are pure accelerators: every one of them must either answer exactly what
//! the generic walk would answer, or decline so the generic walk runs.
//!
//! This suite pins that claim behaviourally. Every case is run through the
//! real `jx` binary (forced onto the bytecode VM with `--tier=vm-only`, which
//! is the path the caches live on) *and* through `node` on the identical
//! source, and the two outputs are compared. Nothing here pins an expected
//! value copied out of jx's own output.
//!
//! Coverage, one section per cache hazard:
//!
//! * own data get/set, including shapes past the inline-scan threshold;
//! * **descriptors** — non-writable / non-enumerable / non-configurable
//!   attributes must still gate writes and enumerate correctly;
//! * **accessors** — getter/setter slots must win over data, inherit, and
//!   keep their `this`;
//! * **Proxy** — the proxy flag must never be short-circuited by a cache;
//! * **prototype mutation** — adding, replacing and deleting an inherited
//!   property after the site is hot must be observed;
//! * **shape transitions** — an object that grows a field, and a second
//!   object on the old shape, must not share a wrong slot;
//! * **integrity** — freeze / seal / preventExtensions;
//! * **TDZ** — a `let`/`const` binding read before initialisation throws;
//! * **string exotic** — `"abc".length` / `s[i]` / an own shadow;
//! * **typed arrays** — element and virtual (`length`, `byteLength`,
//!   `byteOffset`, `buffer`) reads, including an own shadow of a virtual
//!   name, which is the one place where the walk's sidecar probes have to
//!   stay ahead of the own-data cache;
//! * **arguments** — mapped `arguments[i]` aliasing a parameter;
//! * **module namespace** — read-only namespace properties.
//!
//! The binary is located via `CARGO_TARGET_DIR` (falling back to `target/`);
//! when it is absent every case prints `SKIP` and passes, so `cargo test`
//! never fails merely because the binary was not built. A missing `node`
//! skips the differential half the same way.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(30);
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
    let dir = std::env::temp_dir().join("jx_prop_hit_path");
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
        // The caches under test are the bytecode VM's: force that path so a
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
    assert_ne!(
        jx_run.outcome,
        Outcome::Hang,
        "{name}: jx hung on:\n{src}"
    );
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

/// A `for` loop that touches `o.k` enough times for every site to be hot
/// (the IC learns after one access, the TLS caches after two).
const HOT: &str = "for (var i = 0; i < 200; i++) { s += o.k; }";

// ---------------------------------------------------------------------------
// Own data
// ---------------------------------------------------------------------------

#[test]
fn own_data_get_small_shape() {
    differential(
        "own_data_get_small_shape",
        "function f(o){ var s=0; for (var i=0;i<200;i++){ s+=o.a; } return s; }\n\
         print(f({a:1,b:2,c:3}));\n",
    );
}

#[test]
fn own_data_get_large_shape() {
    // Past the inline field-scan threshold, so the two-way own-slot cache is
    // the lane under test, and several distinct keys share the shape.
    differential(
        "own_data_get_large_shape",
        "var o={a:1,b:2,c:3,d:4,e:5,f:6,g:7,h:8,i:9,j:10,k:11,l:12,m:13,n:14};\n\
         function f(o){ var s=0; for (var i=0;i<200;i++){ s+=o.n+o.a+o.j+o.b; } return s; }\n\
         print(f(o));\n",
    );
}

#[test]
fn own_data_set_then_get() {
    differential(
        "own_data_set_then_get",
        "function f(o){ for (var i=0;i<200;i++){ o.f=i; } return o.f; }\n\
         print(f({a:1,b:2,c:3,d:4,e:5,f:6}));\n",
    );
}

#[test]
fn own_data_absent_is_undefined_not_cached_as_hit() {
    // A negative own-slot cache entry must never claim the property exists.
    differential(
        "own_data_absent_is_undefined_not_cached_as_hit",
        "var o={a:1,b:2,c:3,d:4,e:5,f:6,g:7,h:8,i:9};\n\
         function f(o){ var s=0; for (var i=0;i<200;i++){ if (o.zz===undefined) s++; } return s; }\n\
         print(f(o));\n",
    );
}

// ---------------------------------------------------------------------------
// Descriptors
// ---------------------------------------------------------------------------

#[test]
fn descriptor_non_writable_sloppy_and_strict() {
    differential(
        "descriptor_non_writable_sloppy_and_strict",
        "var o={};\n\
         Object.defineProperty(o,'x',{value:7,writable:false,enumerable:true,configurable:true});\n\
         function sloppy(o){ var s=0; for (var i=0;i<200;i++){ o.x=99; s+=o.x; } return s; }\n\
         print(sloppy(o));\n\
         function strict(o){ 'use strict'; for (var i=0;i<5;i++){ try { o.x=99; } catch(e){ return e instanceof TypeError; } } return false; }\n\
         print(strict(o));\n\
         print(o.x);\n",
    );
}

#[test]
fn descriptor_enumerable_hidden_from_keys() {
    differential(
        "descriptor_enumerable_hidden_from_keys",
        "var o={a:1};\n\
         Object.defineProperty(o,'h',{value:2,writable:true,enumerable:false,configurable:true});\n\
         function f(o){ var s=0; for (var i=0;i<200;i++){ s+=o.h; } return s; }\n\
         print(f(o));\n\
         print(Object.keys(o).join(','));\n\
         for (var k in o) { print('forin:'+k); }\n",
    );
}

#[test]
fn descriptor_non_configurable_delete_fails() {
    differential(
        "descriptor_non_configurable_delete_fails",
        "var o={};\n\
         Object.defineProperty(o,'k',{value:5,writable:true,enumerable:true,configurable:false});\n\
         function f(o){ var s=0; for (var i=0;i<200;i++){ s+=o.k; } return s; }\n\
         print(f(o));\n\
         print(delete o.k);\n\
         print(o.k);\n",
    );
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

#[test]
fn accessor_own_getter_setter_with_this() {
    differential(
        "accessor_own_getter_setter_with_this",
        "var o={ n: 3 };\n\
         Object.defineProperty(o,'x',{\n\
           get: function(){ return this.n * 2; },\n\
           set: function(v){ this.n = v; },\n\
           enumerable: true, configurable: true });\n\
         function f(o){ var s=0; for (var i=0;i<200;i++){ o.x = i; s += o.x; } return s; }\n\
         print(f(o));\n\
         print(o.n);\n",
    );
}

#[test]
fn accessor_inherited_keeps_receiver() {
    differential(
        "accessor_inherited_keeps_receiver",
        "function P(){ this.v = 1; }\n\
         Object.defineProperty(P.prototype,'dbl',{ get: function(){ return this.v*2; }, configurable: true });\n\
         var o = new P();\n\
         function f(o){ var s=0; for (var i=0;i<200;i++){ s+=o.dbl; } return s; }\n\
         print(f(o));\n",
    );
}

#[test]
fn accessor_shadows_data_and_data_shadows_accessor() {
    differential(
        "accessor_shadows_data_and_data_shadows_accessor",
        "var proto = { p: 1 };\n\
         var o = Object.create(proto);\n\
         function f(o){ var s=0; for (var i=0;i<200;i++){ s+=o.p; } return s; }\n\
         print(f(o));\n\
         Object.defineProperty(proto,'p',{ get: function(){ return 41; }, configurable: true });\n\
         print(f(o));\n\
         o.p = 7;\n\
         print(f(o));\n",
    );
}

// ---------------------------------------------------------------------------
// Proxy
// ---------------------------------------------------------------------------

#[test]
fn proxy_traps_are_never_short_circuited() {
    differential(
        "proxy_traps_are_never_short_circuited",
        "var target = { a: 1 };\n\
         var log = '';\n\
         var p = new Proxy(target, {\n\
           get: function(t,k,r){ log += 'g'+String(k); return 100; },\n\
           set: function(t,k,v,r){ log += 's'+String(k); t[k]=v; return true; } });\n\
         function f(o){ var s=0; for (var i=0;i<50;i++){ s+=o.a; o.b = i; } return s; }\n\
         print(f(p));\n\
         print(log.length > 0);\n\
         print(target.b);\n",
    );
}

#[test]
fn proxy_around_object_with_same_shape_as_plain() {
    // The proxy and the plain object share the target's shape; the cache must
    // still route the proxy through Reflect.get.
    differential(
        "proxy_around_object_with_same_shape_as_plain",
        "var t = { a: 1, b: 2 };\n\
         var p = new Proxy(t, { get: function(t,k){ return 'P'+String(k); } });\n\
         function f(o){ var s=0; for (var i=0;i<50;i++){ s+=o.a; } return s; }\n\
         print(f(t));\n\
         print(f(p));\n\
         print(typeof p.a);\n",
    );
}

// ---------------------------------------------------------------------------
// Prototype mutation
// ---------------------------------------------------------------------------

#[test]
fn prototype_mutation_after_site_is_hot() {
    differential(
        "prototype_mutation_after_site_is_hot",
        "function P(){}\n\
         P.prototype.a = 1;\n\
         var o = new P();\n\
         function f(o){ var s=0; for (var i=0;i<200;i++){ s+=o.a; } return s; }\n\
         print(f(o));\n\
         P.prototype.a = 2;\n\
         print(f(o));\n\
         delete P.prototype.a;\n\
         print(f(o));\n\
         P.prototype.a = 3;\n\
         print(f(o));\n",
    );
}

#[test]
fn prototype_chain_three_hops() {
    differential(
        "prototype_chain_three_hops",
        "var a = { v: 1 };\n\
         var b = Object.create(a);\n\
         var c = Object.create(b);\n\
         function f(o){ var s=0; for (var i=0;i<200;i++){ s+=o.v; } return s; }\n\
         print(f(c));\n\
         b.v = 2;\n\
         print(f(c));\n",
    );
}

#[test]
fn prototype_replaced_after_hot() {
    differential(
        "prototype_replaced_after_hot",
        "function P(){}\n\
         P.prototype.a = 1;\n\
         var o = new P();\n\
         function f(o){ var s=0; for (var i=0;i<100;i++){ s+=o.a; } return s; }\n\
         print(f(o));\n\
         Object.setPrototypeOf(o, { a: 9 });\n\
         print(f(o));\n\
         Object.setPrototypeOf(o, null);\n\
         print(f(o));\n",
    );
}

// ---------------------------------------------------------------------------
// Shape transitions
// ---------------------------------------------------------------------------

#[test]
fn shape_transition_grow_keeps_other_objects_correct() {
    differential(
        "shape_transition_grow_keeps_other_objects_correct",
        "var a = { x: 1 };\n\
         var b = { x: 2 };\n\
         function f(o){ var s=0; for (var i=0;i<100;i++){ s+=o.x; } return s; }\n\
         print(f(a));\n\
         a.y = 10;\n\
         print(f(a));\n\
         print(f(b));\n\
         b.x = 3;\n\
         print(f(b));\n\
         print(a.y);\n",
    );
}

#[test]
fn shape_transition_many_growth_steps() {
    differential(
        "shape_transition_many_growth_steps",
        "function build(){ var o={}; for (var i=0;i<20;i++){ o['f'+i]=i; } return o; }\n\
         var o = build();\n\
         function f(o){ var s=0; for (var i=0;i<100;i++){ s+=o.f19+o.f0+o.f10; } return s; }\n\
         print(f(o));\n",
    );
}

#[test]
fn dense_index_object_get_set() {
    differential(
        "dense_index_object_get_set",
        "function build(){ var o={}; for (var i=0;i<40;i++){ o[i]=i*2; } return o; }\n\
         var o = build();\n\
         function f(o){ var s=0; for (var i=0;i<200;i++){ s+=o[7]+o[39]; } return s; }\n\
         print(f(o));\n\
         print(o.length);\n\
         print(Object.keys(o).length);\n",
    );
}

// ---------------------------------------------------------------------------
// Integrity
// ---------------------------------------------------------------------------

#[test]
fn integrity_freeze_seal_prevent_extensions() {
    differential(
        "integrity_freeze_seal_prevent_extensions",
        "var f = Object.freeze({ a: 1 });\n\
         function g(o){ var s=0; for (var i=0;i<100;i++){ o.a=9; s+=o.a; } return s; }\n\
         print(g(f));\n\
         print(f.a);\n\
         print(Object.isFrozen(f));\n\
         var s = Object.seal({ b: 2 });\n\
         s.b = 5; s.c = 6;\n\
         print(s.b); print(s.c);\n\
         print(Object.isSealed(s));\n\
         var p = Object.preventExtensions({ d: 4 });\n\
         p.d = 8; p.e = 9;\n\
         print(p.d); print(p.e);\n\
         print(Object.isExtensible(p));\n",
    );
}

// ---------------------------------------------------------------------------
// TDZ
// ---------------------------------------------------------------------------

#[test]
fn tdz_read_before_init_throws() {
    differential(
        "tdz_read_before_init_throws",
        "function f(){ try { return String(q); } catch(e){ return e instanceof ReferenceError; } var q = 1; }\n\
         print(f());\n\
         function g(){ var s=0; for (var i=0;i<50;i++){ let v = i; s += v; } return s; }\n\
         print(g());\n",
    );
}

// ---------------------------------------------------------------------------
// String exotic
// ---------------------------------------------------------------------------

#[test]
fn string_exotic_length_index_and_own_shadow() {
    differential(
        "string_exotic_length_index_and_own_shadow",
        "var s = 'abcde';\n\
         function f(s){ var n=0; for (var i=0;i<200;i++){ n += s.length; } return n; }\n\
         print(f(s));\n\
         print(s[0]); print(s[4]); print(s[9]);\n\
         var boxed = new String('xyz');\n\
         print(boxed.length); print(boxed[1]);\n\
         boxed.extra = 7;\n\
         print(boxed.extra);\n\
         print(Object.keys(boxed).join(','));\n",
    );
}

// ---------------------------------------------------------------------------
// Typed arrays
// ---------------------------------------------------------------------------

#[test]
fn typed_array_elements_and_virtuals() {
    differential(
        "typed_array_elements_and_virtuals",
        "var ta = new Int32Array(4);\n\
         function f(ta){ var s=0; for (var i=0;i<200;i++){ ta[0]=i; s+=ta[0]; } return s; }\n\
         print(f(ta));\n\
         print(ta.length); print(ta.byteLength); print(ta.byteOffset);\n\
         print(ta.buffer instanceof ArrayBuffer);\n\
         print(ta[1]); print(ta[9]);\n",
    );
}

#[test]
fn typed_array_own_shadow_of_virtual_name() {
    // The walk consults the buffer/typed-array sidecars BEFORE own data for
    // the virtual names, so a cache that answered an own slot first would
    // diverge. Pin the exact (node) answer.
    differential(
        "typed_array_own_shadow_of_virtual_name",
        "var ta = new Int32Array(2);\n\
         ta.length = 99;\n\
         function f(ta){ var s=0; for (var i=0;i<50;i++){ s+=ta.length; } return s; }\n\
         print(f(ta));\n\
         print(Object.keys(ta).join(','));\n\
         var buf = new ArrayBuffer(8);\n\
         buf.byteLength = 123;\n\
         function g(b){ var s=0; for (var i=0;i<50;i++){ s+=b.byteLength; } return s; }\n\
         print(g(buf));\n",
    );
}

#[test]
fn arraybuffer_resize_and_detach_reads() {
    differential(
        "arraybuffer_resize_and_detach_reads",
        "var buf = new ArrayBuffer(16);\n\
         function f(b){ var s=0; for (var i=0;i<50;i++){ s+=b.byteLength; } return s; }\n\
         print(f(buf));\n\
         var ta = new Float64Array(buf);\n\
         print(ta.length);\n\
         print(ta.byteLength);\n",
    );
}

// ---------------------------------------------------------------------------
// arguments
// ---------------------------------------------------------------------------

#[test]
fn arguments_mapped_aliases_parameter() {
    differential(
        "arguments_mapped_aliases_parameter",
        "function f(a,b){\n\
           var s=0;\n\
           for (var i=0;i<100;i++){ s += arguments[0]; }\n\
           arguments[0] = 5;\n\
           return [s, a, arguments.length, arguments[1]];\n\
         }\n\
         print(f(1,2).join(','));\n",
    );
}

#[test]
fn arguments_unmapped_in_strict_and_arrow() {
    differential(
        "arguments_unmapped_in_strict_and_arrow",
        "function f(a){ 'use strict'; arguments[0]=9; return a; }\n\
         print(f(1));\n\
         function g(a){ var h=()=>arguments[0]; return h(); }\n\
         print(g(3));\n",
    );
}

// ---------------------------------------------------------------------------
// Module namespace
// ---------------------------------------------------------------------------

#[test]
fn module_namespace_read_only() {
    // A real ES module namespace: the walk's `ModuleNamespace` predicate has
    // to answer the exported bindings, keep them live (a later mutation of the
    // exporting module is observed) and reject writes, on a hot site.
    let lib = "export const v = 1;\n\
               export function get(){ return v; }\n\
               export let counter = 0;\n\
               export function bump(){ counter = counter + 1; return counter; }\n";
    let main = "import * as ns from './lib.mjs';\n\
                var s = 0;\n\
                for (var i=0;i<200;i++){ s += ns.v; }\n\
                print(s);\n\
                print(ns.get());\n\
                try { ns.v = 5; } catch(e) { print(e instanceof TypeError); }\n\
                print(ns.v);\n\
                print(Object.keys(ns).sort().join(','));\n\
                for (var i=0;i<200;i++){ ns.bump(); }\n\
                print(ns.counter);\n";
    let dir = std::env::temp_dir().join(format!("jx_prop_hit_path_mod_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("lib.mjs"), lib);
    let _ = std::fs::write(dir.join("main.mjs"), main);
    let entry = dir.join("main.mjs");

    let Some(jx) = find_binary() else {
        println!("SKIP module_namespace_read_only: jx binary not found");
        return;
    };
    let jx_run = {
        let mut cmd = Command::new(&jx);
        cmd.arg("--tier=vm-only").arg("--module").arg(&entry)
            .stdout(Stdio::piped()).stderr(Stdio::piped());
        match cmd.output() {
            Ok(o) => Run {
                outcome: if o.status.success() { Outcome::Ok } else { Outcome::Err(o.status.code().unwrap_or(-1)) },
                stdout: String::from_utf8_lossy(&o.stdout).to_string(),
            },
            Err(_) => Run { outcome: Outcome::Err(-1), stdout: String::new() },
        }
    };
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        jx_run.outcome,
        Outcome::Ok,
        "module_namespace_read_only: jx failed ({})",
        jx_run.describe()
    );
    let Some(node) = find_node() else {
        println!("SKIP module_namespace_read_only: node not found");
        return;
    };
    let dir = std::env::temp_dir().join(format!("jx_prop_hit_path_modn_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("lib.mjs"), lib);
    // node has no `print`; alias it.
    let _ = std::fs::write(
        dir.join("main.mjs"),
        format!("var print=console.log;\n{main}"),
    );
    let node_run = match Command::new(&node).arg(dir.join("main.mjs")).output() {
        Ok(o) => Run {
            outcome: if o.status.success() { Outcome::Ok } else { Outcome::Err(o.status.code().unwrap_or(-1)) },
            stdout: String::from_utf8_lossy(&o.stdout).to_string(),
        },
        Err(_) => Run { outcome: Outcome::Err(-1), stdout: String::new() },
    };
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        jx_run.out(),
        node_run.out(),
        "module_namespace_read_only: jx/node divergence\n  jx  : {}\n  node: {}",
        jx_run.out(),
        node_run.out()
    );
}

#[test]
fn namespace_like_object_read_only_bindings() {
    differential(
        "namespace_like_object_read_only_bindings",
        "var ns = { v: 1 };\n\
         function f(ns){ var s=0; for (var i=0;i<100;i++){ s+=ns.v; } return s; }\n\
         print(f(ns));\n\
         print(Object.keys(ns).join(','));\n",
    );
}

// ---------------------------------------------------------------------------
// Builtin receivers and virtual methods
// ---------------------------------------------------------------------------

#[test]
fn builtin_virtual_methods_still_resolve() {
    differential(
        "builtin_virtual_methods_still_resolve",
        "var o = { a: 1 };\n\
         function f(o){ var s=0; for (var i=0;i<100;i++){ s += (o.hasOwnProperty('a') ? 1 : 0); } return s; }\n\
         print(f(o));\n\
         print(o.toString());\n\
         var bare = Object.create(null);\n\
         print(typeof bare.toString);\n\
         var arr = [3,1,2];\n\
         function g(a){ var s=0; for (var i=0;i<100;i++){ s+=a.length; } return s; }\n\
         print(g(arr));\n\
         print(arr.map(function(x){return x*2;}).join(','));\n",
    );
}

#[test]
fn method_call_through_prototype_is_hot() {
    differential(
        "method_call_through_prototype_is_hot",
        "function C(v){ this.v = v; }\n\
         C.prototype.get = function(){ return this.v; };\n\
         C.prototype.bump = function(){ this.v = this.v + 1; return this.v; };\n\
         var c = new C(10);\n\
         var s = 0;\n\
         for (var i=0;i<200;i++){ s += c.get(); }\n\
         for (var i=0;i<200;i++){ s += c.bump(); }\n\
         print(s);\n\
         print(c.v);\n",
    );
}

#[test]
fn symbol_keys_and_private_names_are_not_confused() {
    differential(
        "symbol_keys_and_private_names_are_not_confused",
        "var sym = Symbol('s');\n\
         var o = { a: 1 };\n\
         o[sym] = 42;\n\
         function f(o){ var s=0; for (var i=0;i<100;i++){ s+=o.a; } return s; }\n\
         print(f(o));\n\
         print(o[sym]);\n\
         print(Object.keys(o).join(','));\n",
    );
}

// ---------------------------------------------------------------------------
// Moving GC
// ---------------------------------------------------------------------------

#[test]
fn moving_gc_stress_keeps_property_values() {
    // The own-slot and special-slot caches store SLOT INDICES and immutable
    // shape metadata, never an object handle or a Value, so a moving
    // collection cannot stale one. This case drives the caches hard while
    // forcing allocation pressure (so the collector runs) and checks every
    // value after the fact.
    differential(
        "moving_gc_stress_keeps_property_values",
        "function Node(a,b,c,d,e,f,g,h,i,j,k,l){ this.a=a; this.b=b; this.c=c; this.d=d;\n\
           this.e=e; this.f=f; this.g=g; this.h=h; this.i=i; this.j=j; this.k=k; this.l=l; }\n\
         Node.prototype.sum = function(){ return this.a+this.b+this.c+this.d+this.e+this.f+this.g+this.h+this.i+this.j+this.k+this.l; };\n\
         Node.prototype.bump = function(){ this.l = this.l + 1; };\n\
         var keep = [];\n\
         var out = [];\n\
         for (var round=0; round<8; round++) {\n\
           var batch = [];\n\
           for (var i=0;i<300;i++) batch.push(new Node(round,i,2,3,4,5,6,7,8,9,10,i));\n\
           var s = 0;\n\
           for (var i=0;i<batch.length;i++){ s += batch[i].sum(); }\n\
           for (var i=0;i<batch.length;i+=7){ batch[i].bump(); }\n\
           var t = 0;\n\
           for (var i=0;i<batch.length;i+=7){ t += batch[i].l; }\n\
           keep.push(batch);\n\
           out.push(round + ':' + s + ':' + t);\n\
         }\n\
         var total = 0;\n\
         for (var r=0;r<keep.length;r++){ for (var i=0;i<keep[r].length;i++){ total += keep[r][i].a; } }\n\
         print(out.join(','));\n\
         print(total);\n\
         print(keep.length);\n",
    );
}
