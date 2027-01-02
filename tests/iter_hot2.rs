//! Differential + regression suite for the **for-of / iterator-protocol hot
//! path** — `src/vm/ops_iter.rs`.
//!
//! What this pins, and why it is a differential suite rather than a set of
//! golden strings:
//!
//!  * the loop-private array/string iterator (`make_fast_array_iterator`,
//!    `make_fast_string_iterator`) is only ever handed to a loop whose
//!    `@@iterator` resolved to the pristine `%Array.prototype%` /
//!    `%String.prototype%` builtin, and the loop then recycles ONE iterator
//!    result object instead of allocating a fresh `{value, done}` per step;
//!  * the stepper (`vm_array_iterator_next`, `vm_string_iterator_next`)
//!    resolves the iterator record once per step, derives the target, cursor,
//!    kind and loop-private marker from that single borrow, and reuses the
//!    cached result handle only on a lane that ran no guest code.
//!
//! Every case below is run through the real `jx` binary *and* through `node`
//! (v22.x, the oracle) on the identical source, and the two outputs are
//! compared. An expected value copied out of `jx`'s own output would pin
//! whatever the engine happens to do today — including a wrong answer — so no
//! case carries a golden string. Where `jx` deliberately declines a feature
//! (an indexed accessor on an array needs a callback-capable continuation) the
//! case is pinned as a *clean rejection*: a non-zero exit, no signal, no hang,
//! so the lane can never regress into a crash.
//!
//! The binary is located via `CARGO_TARGET_DIR` (falling back to `target/`);
//! when it is absent every test prints `SKIP` and returns, so the suite never
//! fails merely because the binary was not built. `node` is located on `PATH`
//! and a missing `node` skips only the differential half.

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
    let dir = std::env::temp_dir().join("jx_iter_hot2");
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
///    and print exactly what `node` prints. This is the lane the iterator fast
///    paths live in, so it is the one that must never drift.
///  * the default (hybrid) tier is run too. When it completes it must print
///    exactly what `node` prints. It may legitimately DECLINE a program the
///    native path cannot replay — e.g. `arr_long`, where the pinned-set
///    admission refuses a heap-growth trap once a `push`-grown array passes
///    ~2.5k elements — and a decline must be a clean non-zero exit: never a
///    signal, never a hang, and never a different answer.
fn check(name: &str, src: &str) {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)");
        return;
    };
    let vm = run_jx(&jx, src, &["--tier=vm-only"]);
    assert!(
        !vm.crashed(),
        "{name}: jx --tier=vm-only {} — a for-of step must never crash or hang\nsource:\n{src}",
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

/// Pin a case `jx` deliberately declines: non-zero exit, no signal, no hang.
fn check_clean_rejection(name: &str, src: &str, needle: &str) {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)");
        return;
    };
    let got = run_jx(&jx, src, &["--tier=vm-only"]);
    assert!(
        !got.crashed(),
        "{name}: jx {} — a declined feature must not crash\nsource:\n{src}",
        got.describe()
    );
    match &got.outcome {
        Outcome::Err(_) => {}
        _ => panic!(
            "{name}: jx {} — expected a clean rejection\nsource:\n{src}",
            got.describe()
        ),
    }
    assert!(
        got.stderr.contains(needle),
        "{name}: expected `{needle}` in stderr, got `{}`\nsource:\n{src}",
        got.stderr.trim()
    );
}

/// Declare one `#[test]` per case, so a failure names the case.
macro_rules! iter_cases {
    ($( $name:ident => $src:expr ),* $(,)?) => {
        $(
            #[test]
            fn $name() { check(stringify!($name), $src); }
        )*
    };
}

iter_cases! {
    // ── array lane ────────────────────────────────────────────────────────
    arr_values => r#"
var s=0; for (var v of [1,2,3,4]) s+=v; print(s);
"#,
    arr_break_closes => r#"
var log=[];
var it={}; it[Symbol.iterator]=function(){ var i=0; return {
  next:function(){ return {value:i++,done:i>10}; },
  return:function(){ log.push("return"); return {done:true}; } }; };
for (var v of it) { if (v===2) break; }
print(log.join(","));
"#,
    arr_throw_closes_once => r#"
var n=0;
var it={}; it[Symbol.iterator]=function(){ var i=0; return {
  next:function(){ return {value:i++,done:i>10}; },
  return:function(){ n++; return {done:true}; } }; };
try { for (var v of it) { if (v===2) throw new Error("x"); } } catch(e) {}
print(n);
"#,
    arr_return_closes_once => r#"
var n=0;
var it={}; it[Symbol.iterator]=function(){ var i=0; return {
  next:function(){ return {value:i++,done:i>5}; },
  return:function(){ n++; return {done:true}; } }; };
function f(){ for (var v of it) { if (v===1) return "r"; } }
print(f()+","+n);
"#,
    arr_mutate_during => r#"
var a=[1,2,3]; var out=[];
for (var v of a) { out.push(v); if (a.length<5) a.push(v*10); }
print(out.join(",")+"|"+a.join(","));
"#,
    arr_holes => r#"
var a=[1,,3]; var out=[];
for (var v of a) out.push(v===undefined?"u":v);
print(out.join(","));
"#,
    arr_continue => r#"
var o=[]; for (var v of [1,2,3,4]) { if (v%2) continue; o.push(v); } print(o.join(","));
"#,
    arr_sidecar_named_prop => r#"
var a=[1,2,3]; a.tag="t";
var o=[]; for (var v of a) o.push(v);
print(o.join(",")+"|"+a.tag);
"#,
    arr_strings => r#"
var s=0; for (var x of ["aa","bbb",""]) s+=x.length; print(s);
"#,
    arr_long => r#"
var a=[]; for (var i=0;i<5000;i++) a.push(i*2);
var s=0; for (var v of a) s+=v;
print(s);
"#,
    // ── nested / capture / close ordering ─────────────────────────────────
    nested_same_array => r#"
var a=[1,2]; var o=[];
for (var x of a) for (var y of a) o.push(x*10+y);
print(o.join(","));
"#,
    nested_close_order => r#"
var log=[];
function mk(n){ var it={}; it[Symbol.iterator]=function(){ var i=0; return {
  next:function(){ return {value:n+"-"+i++,done:false}; },
  return:function(){ log.push("r"+n); return {done:true}; } }; }; return it; }
for (var a of mk(1)) { for (var b of mk(2)) { break; } break; }
print(log.join(","));
"#,
    let_capture_per_iteration => r#"
var f=[]; for (let v of [1,2,3]) f.push(function(){return v;});
print(f.map(function(g){return g();}).join(","));
"#,
    // ── string lane ──────────────────────────────────────────────────────
    str_code_points => r#"
var out=[]; for (var c of "a\u{1F600}b") out.push(c.length);
print(out.join(","));
"#,
    str_latin1 => r#"
var o=[]; for (var c of "\u00e9\u00ff") o.push(c.charCodeAt(0));
print(o.join(","));
"#,
    str_lone_surrogate => r#"
var o=[]; for (var c of "\uD800x") o.push(c.charCodeAt(0).toString(16));
print(o.join(","));
"#,
    str_long => r#"
var t=""; for (var i=0;i<2000;i++) t+=String.fromCharCode(97+(i%26));
var n=0; for (var c of t) n+=c.charCodeAt(0);
print(n);
"#,
    // ── Map / Set ────────────────────────────────────────────────────────
    map_entries_keys_values => r#"
var m=new Map([[1,"a"],[2,"b"]]);
var e=[]; for (var p of m) e.push(p[0]+":"+p[1]);
var k=[]; for (var x of m.keys()) k.push(x);
var v=[]; for (var y of m.values()) v.push(y);
print(e.join(",")+"|"+k.join(",")+"|"+v.join(","));
"#,
    map_delete_during => r#"
var m=new Map([[1,"a"],[2,"b"],[3,"c"]]); var o=[];
for (var p of m) { o.push(p[0]); if (p[0]===1) m.delete(2); }
print(o.join(","));
"#,
    map_value_replace => r#"
var m=new Map([[1,"a"],[2,"b"]]); var o=[];
for (var p of m) { o.push(p[1]); m.set(p[0],"z"); }
print(o.join(","));
"#,
    map_iter_held_identity => r#"
var m=new Map([[1,"a"],[2,"b"]]);
var it=m.entries(); var a=it.next(); var b=it.next();
print((a===b)+"|"+a.value[1]+"|"+b.value[1]+"|"+it.next().done);
"#,
    map_long => r#"
var m=new Map(); for (var i=0;i<2000;i++) m.set(i,i*3);
var s=0; for (var p of m) s+=p[1];
print(s);
"#,
    set_values => r#"
var s=new Set([3,1,2]); var o=[]; for (var v of s) o.push(v);
print(o.join(","));
"#,
    set_add_during => r#"
var s=new Set([1]); var o=[];
for (var v of s) { o.push(v); if (v<3) s.add(v+1); }
print(o.join(","));
"#,
    set_of_objects => r#"
var s=new Set([{k:1},{k:2}]); var t=0; for (var o of s) t+=o.k; print(t);
"#,
    // ── generators / delegation ──────────────────────────────────────────
    gen_sum => r#"
function* g(){ yield 1; yield 2; yield 3; }
var s=0; for (var v of g()) s+=v; print(s);
"#,
    gen_break_runs_finally => r#"
var log=[];
function* g(){ try { yield 1; yield 2; } finally { log.push("fin"); } }
for (var v of g()) { if (v===1) break; }
print(log.join(","));
"#,
    yield_star => r#"
function* inner(){ yield 1; yield 2; }
function* outer(){ yield 0; yield* inner(); yield 3; }
var o=[]; for (var v of outer()) o.push(v); print(o.join(","));
"#,
    // ── custom / observable protocols (must keep the generic path) ───────
    custom_iterable => r#"
var o={}; o[Symbol.iterator]=function(){ var i=0; return { next:function(){ return i<3?{value:i++,done:false}:{value:undefined,done:true}; } }; };
var out=[]; for (var v of o) out.push(v); print(out.join(","));
"#,
    custom_symbol_iterator_wins => r#"
var a=[1,2,3];
a[Symbol.iterator]=function(){ var i=0; return { next:function(){ return i<2?{value:"c"+i++,done:false}:{done:true}; } }; };
var o=[]; for (var v of a) o.push(v);
print(o.join(","));
"#,
    proto_iter_midloop_is_not_seen => r#"
var orig=Array.prototype[Symbol.iterator]; var o=[];
for (var v of [1,2,3]) { o.push(v);
  if (v===1) Array.prototype[Symbol.iterator]=function(){ return {next:function(){return {done:true};}}; }; }
Array.prototype[Symbol.iterator]=orig;
print(o.join(","));
"#,
    proto_next_override_is_seen => r#"
var it=[][Symbol.iterator]();
var proto=Object.getPrototypeOf(it);
var orig=proto.next; var n=0;
proto.next=function(){ n++; return orig.call(this); };
var s=0; for (var v of [1,2,3]) s+=v;
proto.next=orig;
print(s+","+n);
"#,
    next_throws_midloop => r#"
var it={}; it[Symbol.iterator]=function(){ var i=0; return {
  next:function(){ if (i===2) throw new Error("boom"); return {value:i++,done:false}; } }; };
var o=[];
try { for (var v of it) o.push(v); } catch(e) { o.push("E:"+e.message); }
print(o.join(","));
"#,
    done_getter_observable => r#"
var n=0;
var it={}; it[Symbol.iterator]=function(){ var i=0; return {
  next:function(){ var d=i>=2; return { get done(){ n++; return d; }, value:i++ }; } }; };
var o=[]; for (var v of it) o.push(v);
print(o.join(",")+"|"+n);
"#,
    value_getter_observable => r#"
var n=0;
var it={}; it[Symbol.iterator]=function(){ var i=0; return {
  next:function(){ var d=i>=2; var val=i++; return { done:d, get value(){ n++; return "v"+val; } }; } }; };
var o=[]; for (var v of it) o.push(v);
print(o.join(",")+"|"+n);
"#,
    // ── result-object identity / shape ───────────────────────────────────
    guest_iter_result_identity => r#"
var it=[1,2][Symbol.iterator]();
var a=it.next(); var b=it.next();
print(a===b); print(a.value+","+b.value);
"#,
    guest_iter_result_shape => r#"
var it=[7][Symbol.iterator]();
var r=it.next();
print(Object.keys(r).join(",")+"|"+(r instanceof Object)+"|"+r.done);
"#,
    iter_brand_and_to_string_tag => r#"
var it=[1][Symbol.iterator]();
print(Object.prototype.toString.call(it));
print(it[Symbol.toStringTag]);
print(typeof it.return);
"#,
    // ── spread / destructuring / collection constructors ─────────────────
    spread_array_string_map => r#"
var a=[...[1,2,3]]; var s=[..."ab"]; var m=[...new Map([[1,2]])];
print(a.join(",")+"|"+s.join(",")+"|"+m.length+"|"+m[0][1]);
"#,
    spread_grow_snapshot => r#"
var a=[1,2,3]; var b=[...a]; a.push(4);
print(b.join(",")+"|"+a.join(","));
"#,
    destructure_map_entries => r#"
var m=new Map([[1,"a"],[2,"b"]]); var o=[];
for (var [k,v] of m) o.push(k+v);
print(o.join(","));
"#,
    destructure_array_rest => r#"
var [x,y,...rest]=[1,2,3,4]; print(x+","+y+","+rest.join(","));
"#,
    from_iterables => r#"
var a=Array.from("abc"); var m=new Map([["k",1]]); var s=new Set([1,1,2]);
print(a.join(",")+"|"+m.get("k")+"|"+s.size);
"#,
    from_map_pairs => r#"
var m=new Map([[1,"a"],[2,"b"]]);
var a=Array.from(m); print(a.length+"|"+a[1][1]);
"#,
    arguments_iterable => r#"
function f(){ var o=[]; for (var v of arguments) o.push(v); return o.join(","); }
print(f(1,2,3));
"#,
}

/// An indexed accessor on an array needs a callback-capable continuation this
/// engine does not have; `jx` declines it with a clean error instead of
/// falling back to a stale dense read. Pinned so the element lane can never
/// regress into a wrong answer or a crash.
#[test]
fn arr_indexed_getter_is_a_clean_rejection() {
    check_clean_rejection(
        "arr_indexed_getter",
        r#"
var a=[1,2,3]; var calls=0;
Object.defineProperty(a,"1",{get:function(){calls++;return 42;},configurable:true});
var o=[]; for (var v of a) o.push(v);
print(o.join(",")+"|"+calls);
"#,
        "indexed getter",
    );
}

/// The loop-private iterator must never leak its recycled result object into
/// guest code: a body that captures every value it sees must still see the
/// plain element values, and a guest-held iterator must still hand out two
/// distinct result objects (`guest_iter_result_identity` above).
#[test]
fn recycled_result_never_escapes() {
    check(
        "recycled_result_never_escapes",
        r#"
var seen=[];
for (var v of [1,2,3]) seen.push(v);
var it=[1,2][Symbol.iterator]();
var a=it.next(), b=it.next();
print(seen.join(",")+"|"+(a===b)+"|"+Object.keys(a).join(","));
"#,
    );
}

/// A `for-of` over an array must observe a *live* length: appending inside the
/// body extends the same iteration, truncating ends it early.
#[test]
fn live_length_semantics() {
    check(
        "live_length_semantics",
        r#"
var a=[1,2]; var o=[];
for (var v of a) { o.push(v); if (o.length<4) a.push(v+10); }
var b=[1,2,3,4]; var p=[];
for (var w of b) { p.push(w); b.length=2; }
print(o.join(",")+"|"+p.join(","));
"#,
    );
}
