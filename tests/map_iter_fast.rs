//! Differential + regression suite for **Map/Set iteration** — the loop-private
//! collection iterator in `src/vm/ops_iter.rs` and the
//! `MapIterator.next` / `SetIterator.next` dispatch in `src/vm/ops_async.rs`.
//!
//! What this pins:
//!
//!  * `for (const x of map)` / `for (const x of set)` still answer EXACTLY as
//!    `node` does: insertion order, `delete`/`clear`/`set` during iteration,
//!    tombstones, live re-visits, `NaN`/`-0` keys, object keys, subclassed
//!    collections, spread / destructuring / `Array.from` / `new Map(m)`;
//!  * a guest-held iterator (`map[Symbol.iterator]()`, `map.keys()`, …) keeps
//!    the public 4-slot record and therefore still hands out a FRESH iterator
//!    result object per `next()` — the loop-private result recycling must never
//!    leak into guest-visible identity;
//!  * the SAME holds for a `for-of` step over such an iterator: the step's
//!    result object may be recycled only because the site proves no guest code
//!    can name it (`ops_iter::at_for_of_step`), so a body that calls
//!    `it.next()` itself keeps getting fresh objects and a result object it
//!    holds is never rewritten under it;
//!  * the elision is fail-closed: a replaced `Symbol.iterator`, an overridden
//!    `%MapIteratorPrototype%.next`, a Proxy receiver, a generator, or a
//!    WeakMap/WeakSet never takes the loop-private lane;
//!  * the per-step brand test and the «kind» classification answer identically
//!    to the generic helpers they replaced (`incompatible collection iterator
//!    receiver` TypeError included).
//!
//! Every strict case is run through the real `jx` binary AND through `node`
//! (v22.x, the oracle) on the identical source, and the two outputs are
//! compared — no golden strings, because an expected value copied out of jx's
//! own output would pin whatever the engine does today, including a wrong
//! answer. Cases where jx's answer is not yet node-exact for reasons outside
//! this lane (a Proxy receiver) are pinned loosely: no crash, no hang, and the
//! two tiers must agree with each other.
//!
//! The binary is located via `CARGO_BIN_EXE_jx` / `CARGO_TARGET_DIR`; when it
//! is absent every test prints `SKIP` and returns, so the suite never fails
//! merely because the binary was not built. A missing `node` skips only the
//! differential half.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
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

    fn crashed(&self) -> bool {
        matches!(self.outcome, Outcome::Signal(_) | Outcome::Hang)
    }
}

fn find_binary() -> Option<PathBuf> {
    // Cargo sets `CARGO_BIN_EXE_<name>` for integration tests and it names the
    // binary built from THIS tree, so the suite can never accidentally test a
    // stale `jx`. The directory scan below is the fallback for a build where
    // the bin target was not part of the test build.
    if let Some(p) = option_env!("CARGO_BIN_EXE_jx") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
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
    dirs.push(PathBuf::from("target").join("release"));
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

/// A tiny non-cryptographic hash, only to keep scratch filenames distinct.
fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn scratch(tag: &str, src: &str) -> Option<PathBuf> {
    let dir = std::env::temp_dir().join("jx_map_iter_fast");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "{}_{}_{}_{}.js",
        tag,
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ));
    match std::fs::write(&path, src) {
        Ok(()) => Some(path),
        Err(_) => None,
    }
}

fn spawn(bin: &Path, path: &Path, args: &[&str]) -> Run {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn: {}", e),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = child
                    .stdout
                    .take()
                    .map(|mut s| {
                        let mut buf = String::new();
                        use std::io::Read;
                        let _ = s.read_to_string(&mut buf);
                        buf
                    })
                    .unwrap_or_default();
                let stderr = child
                    .stderr
                    .take()
                    .map(|mut s| {
                        let mut buf = String::new();
                        use std::io::Read;
                        let _ = s.read_to_string(&mut buf);
                        buf
                    })
                    .unwrap_or_default();
                use std::os::unix::process::ExitStatusExt;
                let outcome = match status.signal() {
                    Some(sig) => Outcome::Signal(sig),
                    None => match status.code() {
                        Some(0) => Outcome::Ok,
                        Some(c) => Outcome::Err(c),
                        None => Outcome::Err(-1),
                    },
                };
                return Run {
                    outcome,
                    stdout,
                    stderr,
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
                let _ = child.kill();
                let _ = child.wait();
                return Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {}", e),
                };
            }
        }
    }
}

/// Run `src` with `jx` under the given extra flags.
fn run_jx(jx: &Path, src: &str, args: &[&str]) -> Run {
    match scratch("c", src) {
        Some(p) => {
            let r = spawn(jx, &p, args);
            let _ = std::fs::remove_file(&p);
            r
        }
        None => Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        },
    }
}

/// Run `src` with node, prepending the `print` shim node does not have.
fn run_node(node: &Path, src: &str) -> Run {
    let shimmed = format!("var print=console.log;\n{}", src);
    match scratch("n", &shimmed) {
        Some(p) => {
            let r = spawn(node, &p, &[]);
            let _ = std::fs::remove_file(&p);
            r
        }
        None => Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        },
    }
}

/// Run one case and assert the engine answers exactly as `node` does.
///
/// TWO tiers are exercised, because they must agree with the oracle:
///
///  * `--tier=vm-only` is the semantic floor and is ALWAYS run. It must exit 0
///    and print exactly what `node` prints. This is the lane the Map/Set
///    iterator fast path lives in, so it is the one that must never drift.
///  * the default (hybrid) tier is run too. When it completes it must print
///    exactly what `node` prints. It may legitimately DECLINE a program the
///    native path cannot replay, and a decline must be a clean non-zero exit:
///    never a signal, never a hang, and never a different answer.
fn check(name: &str, src: &str) {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)");
        return;
    };
    let vm = run_jx(&jx, src, &["--tier=vm-only"]);
    assert!(
        !vm.crashed(),
        "{name}: jx --tier=vm-only {} — a Map/Set step must never crash or hang\nsource:\n{src}",
        vm.describe()
    );
    assert!(
        matches!(&vm.outcome, Outcome::Ok),
        "{name}: jx --tier=vm-only {} — expected a normal completion\nsource:\n{src}",
        vm.describe()
    );
    let hybrid = run_jx(&jx, src, &[]);
    assert!(
        !hybrid.crashed(),
        "{name}: jx (default tier) {} — a decline must be clean, never a crash\nsource:\n{src}",
        hybrid.describe()
    );
    let hybrid_out = match &hybrid.outcome {
        Outcome::Ok => Some(hybrid.out()),
        _ => None,
    };
    match find_node() {
        Some(node) => {
            let want = run_node(&node, src);
            assert!(
                matches!(&want.outcome, Outcome::Ok),
                "{name}: node {} — the oracle must succeed; the case is malformed",
                want.describe()
            );
            assert_eq!(
                vm.out(),
                want.out(),
                "{name}: vm tier and node disagree\n  jx   = {}\n  node = {}\nsource:\n{src}",
                vm.out(),
                want.out()
            );
            match hybrid_out {
                Some(h) => assert_eq!(
                    h,
                    want.out(),
                    "{name}: hybrid tier and node disagree\n  jx   = {}\n  node = {}\nsource:\n{src}",
                    h,
                    want.out()
                ),
                None => println!(
                    "{name}: hybrid tier declined ({}); vm tier matches node",
                    hybrid.describe()
                ),
            }
        }
        None => println!("SKIP {name}: differential half (no node on PATH)"),
    }
}

/// A case whose node-exact answer is not yet guaranteed for reasons OUTSIDE
/// the Map/Set iteration lane (a Proxy receiver). Pinned as: no crash, no
/// hang, and both tiers agree with each other — so the fast path can never
/// turn it into a signal, a hang or a tier-dependent answer.
fn check_tiers_agree(name: &str, src: &str) {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)");
        return;
    };
    let vm = run_jx(&jx, src, &["--tier=vm-only"]);
    assert!(
        !vm.crashed(),
        "{name}: jx --tier=vm-only {} — must never crash or hang\nsource:\n{src}",
        vm.describe()
    );
    let hybrid = run_jx(&jx, src, &[]);
    assert!(
        !hybrid.crashed(),
        "{name}: jx (default tier) {} — must never crash or hang\nsource:\n{src}",
        hybrid.describe()
    );
    match (&vm.outcome, &hybrid.outcome) {
        (Outcome::Ok, Outcome::Ok) => assert_eq!(
            vm.out(),
            hybrid.out(),
            "{name}: the two tiers disagree\nsource:\n{src}"
        ),
        // A decline on either tier is a clean non-zero exit, never a signal.
        _ => println!(
            "{name}: tier declined — vm {}, hybrid {}",
            vm.describe(),
            hybrid.describe()
        ),
    }
}

/// Declare one `#[test]` per strict differential case, so a failure names it.
macro_rules! map_iter_cases {
    ($( $name:ident => $src:expr ),* $(,)?) => {
        $(
            #[test]
            fn $name() { check(stringify!($name), $src); }
        )*
    };
}

map_iter_cases! {
    // ── insertion order / basic shapes ────────────────────────────────────
    map_entries_order => r#"
var m=new Map(); m.set("b",2); m.set("a",1); m.set(3,30); m.set(1,10);
var o=[]; for (var e of m) o.push(e[0]+":"+e[1]+":"+e.length);
print(o.join(",")+"|"+m.size);
"#,
    map_keys_values_entries => r#"
var m=new Map([[1,"x"],[2,"y"]]);
var a=[]; for (var k of m.keys()) a.push(k);
var b=[]; for (var v of m.values()) b.push(v);
var c=[]; for (var e of m.entries()) c.push(e[0]+e[1]);
print(a.join(",")+"|"+b.join(",")+"|"+c.join(","));
"#,
    set_values_order => r#"
var s=new Set([3,1,2,1,3]);
var o=[]; for (var v of s) o.push(v);
var p=[]; for (var w of s.values()) p.push(w);
var q=[]; for (var e of s.entries()) q.push(e[0]+"="+e[1]);
print(o.join(",")+"|"+p.join(",")+"|"+q.join(",")+"|"+s.size);
"#,
    map_iterator_is_itself_iterable => r#"
var m=new Map([[1,2]]); var it=m.entries();
print((it[Symbol.iterator]()===it)+"|"+JSON.stringify(it.next()));
"#,
    empty_collections => r#"
var m=new Map(), s=new Set();
var n=0; for (var x of m) n++; for (var y of s) n++;
var i=m[Symbol.iterator]();
print(n+"|"+i.next().done+"|"+(i.next().value===undefined)+"|"+i.next().done);
"#,

    // ── mutation during iteration ─────────────────────────────────────────
    map_delete_before_cursor => r#"
var m=new Map([[1,10],[2,20],[3,30]]); var o=[];
for (var e of m) { o.push(e[0]); if (e[0]===1) m.delete(1); }
print(o.join(",")+"|"+m.size);
"#,
    map_delete_ahead => r#"
var m=new Map([[1,10],[2,20],[3,30]]); var o=[];
for (var e of m) { o.push(e[0]); if (e[0]===1) m.delete(3); }
print(o.join(","));
"#,
    map_add_during_iteration => r#"
var m=new Map([[1,10]]); var o=[];
for (var e of m) { o.push(e[0]); if (e[0]===1) { m.set(2,20); m.set(3,30); } }
print(o.join(",")+"|"+m.size);
"#,
    map_set_replaces_in_place => r#"
var m=new Map([[1,10],[2,20]]); var o=[];
for (var e of m) { o.push(e[1]); if (e[0]===1) m.set(1,11); }
print(o.join(",")+"|"+m.get(1));
"#,
    map_clear_during_iteration => r#"
var m=new Map([[1,10],[2,20],[3,30]]); var o=[];
for (var e of m) { o.push(e[0]); if (e[0]===1) m.clear(); }
var p=[]; for (var e2 of m) p.push(e2[0]);
print(o.join(",")+"|"+p.length);
"#,
    map_delete_and_readd => r#"
var m=new Map([[1,10],[2,20]]); var o=[];
for (var e of m) { o.push(e[0]); if (e[0]===1) { m.delete(2); m.set(2,22); } }
print(o.join(",")+"|"+m.size);
"#,
    set_add_delete_during => r#"
var s=new Set([1,2,3]); var o=[];
for (var v of s) { o.push(v); if (v===1) { s.delete(2); s.add(4); } }
print(o.join(",")+"|"+s.size);
"#,
    map_done_latches => r#"
var m=new Map([[1,10]]); var it=m[Symbol.iterator]();
var a=it.next(); if (a.done) throw new Error("unexpected done");
if (!it.next().done) throw new Error("expected done");
m.set(2,20);
print(it.next().done+"|"+m.size);
"#,

    // ── key identity ──────────────────────────────────────────────────────
    map_nan_and_signed_zero_keys => r#"
var m=new Map(); m.set(NaN,1); m.set(-0,2); m.set("0",3);
var o=[]; for (var e of m) o.push(String(e[0])+":"+e[1]);
print(o.join(",")+"|"+m.get(0)+"|"+m.get(NaN));
"#,
    map_object_keys => r#"
var a={}, b={}; var m=new Map(); m.set(a,"A"); m.set(b,"B");
var o=[]; for (var e of m) o.push(e[0]===a?"a":e[0]===b?"b":"?");
print(o.join(",")+"|"+(m.get(a))+m.get(b));
"#,
    map_string_keys => r#"
var m=new Map(); m.set("1",1); m.set("01",2); m.set(1,3);
var o=[]; for (var e of m) o.push(typeof e[0]+":"+e[1]);
print(o.join(",")+"|"+m.size);
"#,

    // ── result-object identity (guest-held) ───────────────────────────────
    guest_iter_result_identity => r#"
var m=new Map([[1,10],[2,20]]); var it=m.entries();
var a=it.next(), b=it.next();
print((a===b)+"|"+(a.value===b.value)+"|"+JSON.stringify(a)+"|"+JSON.stringify(b));
"#,
    guest_set_result_identity => r#"
var s=new Set([1,2]); var it=s.values();
var a=it.next(), b=it.next(), c=it.next();
print((a===b)+"|"+(b===c)+"|"+a.value+"|"+c.done+"|"+Object.keys(a).join(","));
"#,
    guest_result_keys_are_plain => r#"
var m=new Map([[1,10]]); var it=m[Symbol.iterator](); var r=it.next();
print(Object.keys(r).join(",")+"|"+Object.getOwnPropertyNames(r).join(","));
"#,
    guest_iterator_survives_loop => r#"
var m=new Map([[1,10],[2,20]]); var it=m.entries();
for (var e of m) { if (e[0]===1) break; }
var r=it.next();
print(r.value[0]+":"+r.value[1]+"|"+r.done);
"#,

    // ── fail-closed: observable protocol changes ──────────────────────────
    custom_symbol_iterator => r#"
var m=new Map([[1,10]]);
m[Symbol.iterator]=function(){ var i=0; return { next:function(){
  return i<2?{value:"x"+(i++),done:false}:{value:undefined,done:true}; } }; };
var o=[]; for (var v of m) o.push(v);
print(o.join(","));
"#,
    proto_next_override_is_seen => r#"
var p=Object.getPrototypeOf(new Map().entries());
var orig=p.next, calls=0;
p.next=function(){ calls++; return orig.call(this); };
var o=[]; for (var e of new Map([[1,10],[2,20]])) o.push(e[0]);
p.next=orig;
print(o.join(",")+"|"+(calls>=3));
"#,
    overridden_next_this_is_the_iterator => r#"
var p=Object.getPrototypeOf(new Map().entries());
var orig=p.next, seen=null;
p.next=function(){ if(seen===null) seen=this; return orig.call(this); };
var n=0; for (var e of new Map([[1,10]])) n++;
p.next=orig;
print(n+"|"+(seen!==null)+"|"+(seen.next===undefined?"own":"proto"));
"#,
    custom_next_on_iterator => r#"
var m=new Map([[1,10],[2,20]]); var it=m.entries(); var real=it.next; var calls=0;
it.next=function(){ calls++; var r=real.call(this); if(!r.done) r.value="wrapped"+r.value[0]; return r; };
var o=[]; for (var v of it) o.push(v);
print(o.join(",")+"|calls="+calls);
"#,
    // The `done` step is a step too: the loop calls the guest `next` for it,
    // and a `TypeError` raised there reaches the loop's own `try` (node:
    // `wrapped1,wrapped2,TE`, three calls).
    custom_next_throws_on_the_done_step => r#"
var m=new Map([[1,10],[2,20]]); var it=m.entries(); var real=it.next; var calls=0;
it.next=function(){ calls++; var r=real.call(this); r.value="wrapped"+r.value[0]; return r; };
var o=[];
try { for (var v of it) o.push(v); } catch(e) { o.push(e instanceof TypeError ? "TE" : "other"); }
print(o.join(",")+"|calls="+calls);
"#,
    // A step's own result object is not a place to hide an observable record:
    // a `for-of` over a GUEST-HELD iterator must share its cursor with
    // the body's own `it.next()` calls (node's live semantics), and the result
    // object the body holds must never be rewritten by a later step.
    for_of_shares_the_cursor_with_the_body => r#"
var m=new Map([[1,10],[2,20],[3,30]]);
var it=m.values(); var held=null; var seen=[];
for (var v of it) { seen.push(v); if (held===null) held=it.next(); }
print(seen.join(",")+"|"+(held?held.value:"-")+"|"+(held.done));
"#,
    for_of_keys_cursor_sharing_keeps_the_held_result => r#"
var m=new Map([[1,10],[2,20],[3,30]]);
var it=m.keys(); var first=null, second=null; var seen=[];
for (var k of it) { seen.push(k); if (first===null) first=it.next(); else if (second===null) second=first; }
print(seen.join(",")+"|"+JSON.stringify(first)+"|"+JSON.stringify(second));
"#,
    generator_interop => r#"
function* g(){ for (var e of new Map([["a",1],["b",2]])) yield e[0]+e[1]; }
var o=[]; for (var v of g()) o.push(v);
print(o.join(","));
"#,
    map_iterator_in_spread => r#"
var m=new Map([[1,10],[2,20]]);
var a=[...m]; var k=[...m.keys()]; var v=[...m.values()];
print(JSON.stringify(a)+"|"+k.join(",")+"|"+v.join(","));
"#,
    map_from_map_and_array_from => r#"
var m=new Map([[1,10],[2,20]]);
var n=new Map(m); var arr=Array.from(m); var arr2=Array.from(m,function(e){return e[0]*100;});
print(n.size+"|"+JSON.stringify(arr)+"|"+arr2.join(","));
"#,
    destructuring_pairs => r#"
var out=[];
for (var [k,v] of new Map([["a",1],["b",2]])) out.push(k+v);
var [x,y]=new Set([7,8]);
print(out.join(",")+"|"+x+"|"+y);
"#,
    nested_loops => r#"
var m=new Map([[1,10],[2,20]]); var o=[];
for (var e of m) { for (var f of m) { if (e[0]!==f[0]) o.push(e[0]+">"+f[0]); } }
print(o.join(","));
"#,
    map_iteration_inside_function => r#"
function sum(m){ var t=0; for (var e of m) t+=e[1]; return t; }
function keys(m){ var a=[]; for (var k of m.keys()) a.push(k); return a.join(","); }
var m=new Map([["a",1],["b",2],["c",3]]);
print(sum(m)+"|"+keys(m));
"#,
    subclassed_map => r#"
class MyMap extends Map {}
var m=new MyMap(); m.set(1,10); m.set(2,20);
var o=[]; for (var e of m) o.push(e[0]);
print(o.join(",")+"|"+(m instanceof Map)+"|"+m.size);
"#,
    weak_collections_still_throw => r#"
var wm=new WeakMap(), ws=new WeakSet();
var t=[];
try { for (var e of wm) {} t.push("wm"); } catch(e) { t.push(e instanceof TypeError ? "wm-TypeError" : "wm-other"); }
try { for (var v of ws) {} t.push("ws"); } catch(e) { t.push(e instanceof TypeError ? "ws-TypeError" : "ws-other"); }
print(t.join(","));
"#,
    wrong_receiver_next_throws => r#"
var mit=Object.getPrototypeOf(new Map().entries()).next;
var sit=Object.getPrototypeOf(new Set().values()).next;
var t=[];
try { mit.call(new Set()); t.push("bad"); } catch(e) { t.push(e instanceof TypeError?"m-TE":"m-other"); }
try { sit.call(new Map()); t.push("bad"); } catch(e) { t.push(e instanceof TypeError?"s-TE":"s-other"); }
try { mit.call({}); t.push("bad"); } catch(e) { t.push(e instanceof TypeError?"o-TE":"o-other"); }
print(t.join(","));
"#,
    map_for_each_unaffected => r#"
var m=new Map([["a",1],["b",2]]); var o=[];
m.forEach(function(v,k,mm){ o.push(k+"="+v+":"+(mm===m)); });
print(o.join(","));
"#,
    map_size_during_iteration => r#"
var m=new Map([[1,10],[2,20]]); var seen=[];
for (var e of m) { seen.push(m.size); if (e[0]===1) m.set(3,30); }
print(seen.join(",")+"|"+m.size);
"#,
}

/// Proxy-wrapped collections: jx's Proxy receiver answer is pinned as
/// "both tiers agree, no crash" because a Proxy `[[MapData]]` lookup is
/// outside this lane (the elision declines a Proxy outright).
#[test]
fn proxy_wrapped_map_tiers_agree() {
    check_tiers_agree(
        "proxy_wrapped_map_tiers_agree",
        r#"
var m=new Map([[1,10],[2,20]]);
var p=new Proxy(m,{});
var t=[];
try { for (var e of p) t.push(e[0]); } catch(e) { t.push("TE"); }
print(t.join(",")+"|"+m.size);
"#,
    );
}

/// The loop-private result object must never reach guest code: a body that
/// captures every value it sees still sees the plain values, and the result
/// objects a guest CAN reach are ordinary `{value, done}` records.
#[test]
fn recycled_result_never_escapes() {
    check(
        "recycled_result_never_escapes",
        r#"
var m=new Map([[1,10],[2,20],[3,30]]);
var seen=[], results=[];
for (var e of m) { seen.push(e[0]); }
var it=m.entries();
var a=it.next(), b=it.next();
results.push(a===b, Object.keys(a).join(","), a.value===b.value);
print(seen.join(",")+"|"+results.join(","));
"#,
    );
}

/// A long loop over a Map/Set must stay linear-ish and exact: 2000 entries,
/// insertion order preserved, and the loop's own values are the entries (not
/// a recycled record that changed underneath).
#[test]
fn long_map_and_set_loops_are_exact() {
    check(
        "long_map_and_set_loops_are_exact",
        r#"
var m=new Map();
for (var i=0;i<2000;i++) m.set(i,i*2);
var sum=0, first=-1, last=-1, n=0;
for (var e of m) { if(first<0) first=e[0]; last=e[0]; sum+=e[1]; n++; }
var s=new Set();
for (var j=0;j<2000;j++) s.add(j);
var sn=0, ssum=0;
for (var v of s) { sn++; ssum+=v; }
print(n+"|"+first+"|"+last+"|"+sum+"|"+sn+"|"+ssum);
"#,
    );
}

// ── allocation counts per step (the reason this lane exists) ──────────────
//
// The heap's own allocation counter is a pure diagnostic (`GcCounters`), so a
// test can pin the recycling exactly instead of inferring it from a runtime.
// Every program is run twice — once with the loop and once without — and the
// difference is the cost of ONE pass; comparing two entry counts cancels the
// one-time cost (the loop-private record, its reusable result object and any
// lazily materialised prototype), leaving the per-step allocations.
//
// Three lanes are pinned here: the loop-private record (`for (var e of m)`,
// `for (var v of s)`), the `for-of` STEP over a guest-visible iterator
// (`for (var v of m.values())`, where the step's result object is recycled at
// the site — `ops_iter::at_for_of_step`), and the guest's own `next()` calls,
// which must keep the spec's fresh object.

use jx_ir::vm::source::run_source_vm;

fn heap_allocations(src: &str) -> u64 {
    let (_, vm) = run_source_vm(src).expect("program runs");
    vm.heap.gc_counters().allocations
}

/// Allocations of one `for (var e of m) { body }` pass over an `n`-entry Map.
fn pass_allocations(n: usize, body: &str, iterable: &str) -> i64 {
    let program = |rounds: usize| {
        format!(
            "var m=new Map(); for (var i=0;i<{n};i++) m.set(i,i*2);\
             var acc=0;\
             for (var r=0;r<{rounds};r++){{ for (var e of {iterable}) {{ {body} }} }}\
             return acc;"
        )
    };
    let once = heap_allocations(&program(1)) as i64;
    let none = heap_allocations(&program(0)) as i64;
    once - none
}

/// Per-step allocations of a `for-of` lane, from two entry counts so every
/// one-time cost cancels.
fn step_allocations(body: &str, iterable: &str) -> i64 {
    let small = pass_allocations(4, body, iterable);
    let large = pass_allocations(12, body, iterable);
    let per_step = (large - small) / 8;
    assert!(
        (large - small) % 8 == 0,
        "per-step allocations are not uniform (4-entry {small}, 12-entry {large})"
    );
    per_step
}

/// The loop-private `entries` lane must allocate ONLY the spec-mandated
/// `[key, value]` array per step: the iterator result object is recycled.
#[test]
fn map_entries_loop_recycles_the_result_object() {
    assert_eq!(
        step_allocations("acc+=e[1];", "m"),
        1,
        "for-of over a Map (entries) must allocate exactly the [key, value] pair per step"
    );
}

/// The `values` lane yields the stored value, so it must allocate NOTHING per
/// step — neither a result object nor a copy.
///
/// `m.values()` hands the loop a GUEST-VISIBLE iterator, so its result object
/// cannot be recycled inside the record (a body that keeps a result object and
/// then calls `it.next()` would see it rewritten — `for_of_shares_the_cursor_
/// with_the_body` pins that). What licenses the zero here is the SITE: the
/// `for-of` head's own `CallThis next()` is immediately followed by
/// `IteratorDone`, so its result object is only ever read by the loop
/// (`ops_iter::at_for_of_step` / `for_of_step_result`), and the interpreter's
/// one `{value, done}` record stands in for the spec's fresh one.
#[test]
fn map_values_loop_allocates_nothing_per_step() {
    assert_eq!(
        step_allocations("acc+=e;", "m.values()"),
        0,
        "for-of over m.values() must allocate nothing per step"
    );
}

/// The `keys` lane, same shape as `values`.
#[test]
fn map_keys_loop_allocates_nothing_per_step() {
    assert_eq!(
        step_allocations("acc+=1;", "m.keys()"),
        0,
        "for-of over m.keys() must allocate nothing per step"
    );
}

/// `m.entries()` allocates exactly the spec's `[key, value]` pair per step,
/// never the result object as well.
#[test]
fn map_entries_call_allocates_only_the_pair_per_step() {
    assert_eq!(
        step_allocations("acc+=e[1];", "m.entries()"),
        1,
        "for-of over m.entries() must allocate exactly the [key, value] pair per step"
    );
}

/// The step lane must not swallow the objects the BODY asks for: a `next()`
/// the body makes itself allocates a fresh result object every time, even
/// while a `for-of` over the same iterator is recycling its own. One body call
/// per pass, so the whole difference against the same loop without it is that
/// one object.
#[test]
fn body_next_keeps_its_own_fresh_result_object() {
    let program = |body: &str| {
        format!(
            "var m=new Map(); for (var i=0;i<8;i++) m.set(i,i*2);\
             var acc=0; var once=0;\
             var it=m.values();\
             for (var v of it) {{ {body} }}\
             return acc;"
        )
    };
    let plain = heap_allocations(&program("acc+=v;")) as i64;
    let with_next = heap_allocations(&program(
        "if (once===0) { once=1; var x=it.next(); if (!x.done) acc+=x.value; } acc+=v;",
    )) as i64;
    assert_eq!(
        with_next - plain,
        1,
        "the body's own next() must still allocate one fresh result object per call"
    );
}

/// Same for a Set, whose `@@iterator` is the `values` lane.
#[test]
fn set_loop_allocates_nothing_per_step() {
    let program = |n: usize, rounds: usize| {
        format!(
            "var s=new Set(); for (var i=0;i<{n};i++) s.add(i);\
             var acc=0;\
             for (var r=0;r<{rounds};r++){{ for (var e of s) {{ acc+=e; }} }}\
             return acc;"
        )
    };
    let once = heap_allocations(&program(12, 1)) as i64;
    let none = heap_allocations(&program(12, 0)) as i64;
    let small_once = heap_allocations(&program(4, 1)) as i64;
    let small_none = heap_allocations(&program(4, 0)) as i64;
    let per_step = ((once - none) - (small_once - small_none)) / 8;
    assert_eq!(per_step, 0, "for-of over a Set must allocate nothing per step");
}

/// A GUEST-HELD iterator must keep the spec's fresh result object per
/// `next()` — the recycling must never leak out of the loop-private lane.
#[test]
fn guest_held_iterator_keeps_fresh_result_objects() {
    let program = |n: usize, rounds: usize| {
        format!(
            "var m=new Map(); for (var i=0;i<{n};i++) m.set(i,i*2);\
             var acc=0;\
             for (var r=0;r<{rounds};r++){{\
               var it=m.entries();\
               for (;;) {{ var res=it.next(); if (res.done) break; acc+=res.value[1]; }}\
             }}\
             return acc;"
        )
    };
    let once = heap_allocations(&program(12, 1)) as i64;
    let none = heap_allocations(&program(12, 0)) as i64;
    let small_once = heap_allocations(&program(4, 1)) as i64;
    let small_none = heap_allocations(&program(4, 0)) as i64;
    let per_step = ((once - none) - (small_once - small_none)) / 8;
    assert!(
        per_step >= 2,
        "a guest-held iterator must allocate a fresh result object AND the pair per step (got {per_step})"
    );
}
