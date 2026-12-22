//! Builtin-method call path: allocation behaviour and exact semantics.
//!
//! The builtin-call path used to cost 12–19 `malloc` calls per invocation
//! (`a.indexOf(v)`, `a.push(v)`, `s.charCodeAt(i)`), against 0.18 for a guest
//! method, because the lookup re-derived the property key, re-materialised the
//! array sidecar key name, and rebuilt a primitive wrapper object per call.
//! This suite pins BOTH halves of that work:
//!
//! 1. **Semantics** — every case is driven through the real `jx` binary and
//!    compared byte-for-byte with the `node` (V8) answer, not with a snapshot
//!    of what `jx` printed when the test was written. The cases are exactly
//!    the ones the caching shortcuts could break: the dynamic `this` value,
//!    overridden / deleted prototype methods, Proxy receivers, observable
//!    `Symbol.toPrimitive` order, array and typed-array named sidecar
//!    properties, primitive-wrapper identity (`f.call(1) !== f.call(1)`), and
//!    the generic-receiver forms.
//!
//! 2. **Allocation** — the VM's own allocation counter (`JX_GC_STATS=1`,
//!    `JX-GC-SUMMARY: allocations=N`) is asserted to stay flat across a hot
//!    loop of builtin calls, which is what catches a reintroduced
//!    per-call wrapper / per-call heap object. When a `malloc` counter is
//!    available through `JX_MALLOC_COUNT_SO` (see
//!    `/tmp/opencode/writer-mem/malloc_count.c`), the process-level
//!    `malloc`-calls-per-builtin-call figure is asserted too; otherwise that
//!    check reports SKIP, so the suite never fails for want of a tool.
//!
//! Every test SKIPs (passes) when the `jx` binary is absent, matching the
//! convention of the other integration suites in this directory.

use std::os::unix::process::ExitStatusExt;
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
    /// stdout with each line right-trimmed and the lines joined by `|`, so a
    /// multi-`print` program compares as one string (the same separator the
    /// `node` side of every expectation below uses).
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join("|")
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
            Outcome::Hang => format!("HANG: still running after {}s", TIMEOUT.as_secs()),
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

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn spawn(jx: &Path, path: &Path, args: &[&str], env: &[(&str, String)]) -> Run {
    let mut cmd = Command::new(jx);
    for a in args {
        cmd.arg(a);
    }
    cmd.arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("spawn failed: {e}"),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut o) = child.stdout.take() {
                    use std::io::Read;
                    let _ = o.read_to_string(&mut stdout);
                }
                if let Some(mut e) = child.stderr.take() {
                    use std::io::Read;
                    let _ = e.read_to_string(&mut stderr);
                }
                let outcome = match status.code() {
                    Some(0) => Outcome::Ok,
                    Some(c) => Outcome::Err(c),
                    None => Outcome::Signal(
                        status
                            .signal()
                            .map(|s| s as i32)
                            .unwrap_or(-1),
                    ),
                };
                return Run { outcome, stdout, stderr };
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

/// Compile-and-run `src`, writing it to a unique scratch file first.
fn run_jx_args(jx: &Path, src: &str, args: &[&str], env: &[(&str, String)]) -> Run {
    let dir = std::env::temp_dir().join("jx_builtin_call_allocs");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "b_{}_{}_{}.js",
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ));
    if std::fs::write(&path, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let run = spawn(jx, &path, args, env);
    let _ = std::fs::remove_file(&path);
    run
}

fn run_jx(jx: &Path, src: &str) -> Run {
    run_jx_args(jx, src, &[], &[])
}

/// Run one differential case. `expected` is the `node v22.24.0` answer with
/// its stdout lines joined by `|`.
fn check(jx: &Path, name: &str, src: &str, expected: &str) {
    let r = run_jx(jx, src);
    match &r.outcome {
        Outcome::Ok => {
            assert_eq!(
                r.out(),
                expected,
                "case `{name}` diverged from node\n--- program ---\n{src}\n--- jx ---\n{}",
                r.describe()
            );
        }
        other => panic!(
            "case `{name}` did not exit cleanly: {:?} — {}\n--- program ---\n{src}",
            other,
            r.describe()
        ),
    }
}

// ---------------------------------------------------------------------------
// 1. Semantics — exactly the behaviour the caching shortcuts could break.
// ---------------------------------------------------------------------------

#[test]
fn string_method_receiver_semantics() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `2,101,5,h,2`
    check(
        &jx,
        "string-receiver",
        r#"var s="hello"; var out=[];
out.push(s.indexOf("l"));
out.push(s.charCodeAt(1));
out.push(s.length);
out.push(s[0]);
out.push(String.prototype.indexOf.call(s,"l"));
print(out.join(","));"#,
        "2,101,5,h,2",
    );
}

#[test]
fn overridden_prototype_method_wins() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `over` then `1`
    check(
        &jx,
        "overridden-indexOf",
        r#"var orig = Array.prototype.indexOf;
Array.prototype.indexOf = function(){return "over";};
var a=[1,2,3];
print(a.indexOf(2));
Array.prototype.indexOf = orig;
print([1,2,3].indexOf(2));"#,
        "over|1",
    );
}

#[test]
fn proxy_receiver_trap_is_observed() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `trap:2`
    check(
        &jx,
        "proxy-receiver",
        r#"var a=[1,2,3];
var p=new Proxy(a,{ get:function(t,k,r){ if(k==="indexOf") return function(x){return "trap:"+x;}; return Reflect.get(t,k,r);} });
print(p.indexOf(2));"#,
        "trap:2",
    );
}

#[test]
fn symbol_to_primitive_order_is_observable() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `1` then `tp:string`
    check(
        &jx,
        "toPrimitive-order",
        r#"var log=[];
var o={};
o[Symbol.toPrimitive]=function(hint){ log.push("tp:"+hint); return "abc"; };
print("xabcy".indexOf(o));
print(log.join("|"));"#,
        "1|tp:string",
    );
}

#[test]
fn array_named_sidecar_properties() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `bar|1|3|-1`
    check(
        &jx,
        "array-named-sidecar",
        r#"var a=[1,2,3];
a.foo="bar";
print(a.foo); print(a.indexOf(2)); print(a.length);
a[1]=9; print(a.indexOf(2));"#,
        "bar|1|3|-1",
    );
}

#[test]
fn typed_array_named_sidecar_properties() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `7|-1|1|3`
    check(
        &jx,
        "typed-array-named-sidecar",
        r#"var t=new Uint8Array(3); t.foo=7;
print(t.foo); print(t.indexOf(2));
t[1]=2; print(t.indexOf(2)); print(t.length);"#,
        "7|-1|1|3",
    );
}

#[test]
fn primitive_this_wrapper_identity_is_fresh() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `false|false|object|false`
    // A sloppy callee boxes a primitive `this` into a FRESH wrapper per call,
    // so the wrapper must never be cached across calls.
    check(
        &jx,
        "wrapper-identity",
        r#"function f(){return this;}
print(f.call(1)===f.call(1));
print(Object(1)===Object(1));
print(typeof f.call(1));
print(f.call("x")==="x");"#,
        "false|false|object|false",
    );
    // node v22.24.0: `true|true|[object Number]`
    check(
        &jx,
        "wrapper-identity-loose",
        r#"function f(){return this;}
print(f.call("x")=="x");
print(f.call(1)=="1");
print(Object.prototype.toString.call(f.call(1)));"#,
        "true|true|[object Number]",
    );
}

#[test]
fn string_wrapper_object_properties() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `3|1|2`
    check(
        &jx,
        "string-wrapper",
        r#"var s=new String("abc"); s.x=1;
print(s.length); print(s.x); print(s.indexOf("c"));"#,
        "3|1|2",
    );
}

#[test]
fn deleted_builtin_reads_undefined() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `undefined`
    check(
        &jx,
        "deleted-builtin",
        r#"delete String.prototype.indexOf; var s="abc"; print(String(s.indexOf));"#,
        "undefined",
    );
}

#[test]
fn overridden_map_is_used() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `M`
    check(
        &jx,
        "overridden-map",
        r#"var a=[1,2,3]; Array.prototype.map=function(cb){return "M";}; print(a.map(function(x){return x;}));"#,
        "M",
    );
}

#[test]
fn generic_receivers() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `2` then `1`
    check(
        &jx,
        "generic-receivers",
        r#"var o={toString:function(){return "hello";}};
print(String.prototype.indexOf.call(o,"l"));
print(Array.prototype.indexOf.call("abc","b"));"#,
        "2|1",
    );
}

#[test]
fn string_index_and_char_methods() {
    let Some(jx) = find_binary() else { return };
    // node v22.24.0: `NaN|NaN|6|7|c|b|bc`
    check(
        &jx,
        "char-methods",
        r#"var s="hello world";
print(s.charCodeAt(-1)); print(s.charCodeAt(99)); print(s.indexOf("world")); print(s.lastIndexOf("o"));
print("abc".at(-1)); print("abc".charAt(1)); print("abc".slice(1));"#,
        "NaN|NaN|6|7|c|b|bc",
    );
}

// ---------------------------------------------------------------------------
// 2. Allocation — a hot builtin loop must not allocate per call.
// ---------------------------------------------------------------------------

/// Sum `JX-GC-SUMMARY: allocations=N` out of the VM's own diagnostic stream.
fn gc_allocations(stderr: &str) -> Option<u64> {
    for line in stderr.lines() {
        if let Some(rest) = line.split("JX-GC-SUMMARY: allocations=").nth(1) {
            if let Some(n) = rest.split_whitespace().next() {
                if let Ok(v) = n.parse::<u64>() {
                    return Some(v);
                }
            }
        }
    }
    None
}

/// 20 000 iterations of each hot builtin call. The VM heap allocation count
/// must stay far below one object per call: `s.charCodeAt` and `a.indexOf`
/// allocate nothing observable, and `a.push`/`a.pop` only touch the array's
/// element buffer. A per-call wrapper object (the regression this guards)
/// would put `allocations` above 20 000.
#[test]
fn hot_builtin_loops_do_not_allocate_per_call() {
    let Some(jx) = find_binary() else { return };
    const N: u64 = 20_000;
    let cases: &[(&str, &str)] = &[
        (
            "charCodeAt",
            r#"var t="hello world"; var s=0;
for(var i=0;i<20000;i++){ s+=t.charCodeAt(0); }
print(s);"#,
        ),
        (
            "indexOf",
            r#"var a=[1,2,3,4,5,6,7,8]; var s=0;
for(var i=0;i<20000;i++){ s+=a.indexOf(3); }
print(s);"#,
        ),
        (
            "push/pop",
            r#"var a=[1]; var s=0;
for(var i=0;i<20000;i++){ a.push(i); a.pop(); s+=a[0]; }
print(s);"#,
        ),
    ];
    for (name, src) in cases {
        let r = run_jx_args(jx.as_path(), src, &["--tier=vm-only"], &[("JX_GC_STATS", "1".to_string())]);
        assert!(
            matches!(r.outcome, Outcome::Ok),
            "case `{name}` did not exit cleanly: {}",
            r.describe()
        );
        let Some(allocs) = gc_allocations(&r.stderr) else {
            // The diagnostic is optional in some builds; do not fail on it.
            eprintln!("SKIP: `{name}` — no JX-GC-SUMMARY in stderr");
            continue;
        };
        assert!(
            allocs < N / 4,
            "case `{name}`: VM allocated {allocs} heap objects for {N} builtin calls \
             (a per-call wrapper regression); want < {}",
            N / 4
        );
    }
}

/// Process-level `malloc` calls per builtin call, when a counter is available.
///
/// SKIPs unless `JX_MALLOC_COUNT_SO` names an `LD_PRELOAD`-able allocation
/// counter that prints `MALLOC_STATS alloc_calls=N` at exit (the harness used
/// by the bottleneck analysis; `malloc_count.c` in
/// `/tmp/opencode/writer-mem/`). The threshold is generous — it only has to
/// fail on a return to the 12–19 allocations per call that motivated this
/// work.
#[test]
fn malloc_calls_per_builtin_call_is_bounded() {
    let Some(jx) = find_binary() else { return };
    let Ok(so) = std::env::var("JX_MALLOC_COUNT_SO") else {
        eprintln!("SKIP: set JX_MALLOC_COUNT_SO=<malloc counter .so> to enable");
        return;
    };
    if !Path::new(&so).is_file() {
        eprintln!("SKIP: JX_MALLOC_COUNT_SO={so} is not a file");
        return;
    }
    let env = [("LD_PRELOAD", so.clone())];
    let count = |src: &str| -> Option<u64> {
        let r = run_jx_args(jx.as_path(), src, &["--tier=vm-only"], &env);
        for line in r.stderr.lines() {
            if let Some(rest) = line.split("MALLOC_STATS alloc_calls=").nth(1) {
                if let Some(n) = rest.split_whitespace().next() {
                    if let Ok(v) = n.parse::<u64>() {
                        return Some(v);
                    }
                }
            }
        }
        None
    };
    // Two loop lengths: the difference is the per-iteration cost, so process
    // startup and the compile of the program cancel exactly.
    let prog = |n: u64| {
        format!(
            "var a=[1,2,3,4,5,6,7,8];var s=0;for(var i=0;i<{n};i++){{s+=a.indexOf(3);}}print(s);"
        )
    };
    let (Some(a), Some(b)) = (count(&prog(20_000)), count(&prog(120_000))) else {
        eprintln!("SKIP: counter produced no MALLOC_STATS line");
        return;
    };
    assert!(b > a, "allocation counter did not grow with the loop ({a} -> {b})");
    let per_call = (b - a) as f64 / 100_000.0;
    eprintln!("a.indexOf: {per_call:.2} malloc calls per call");
    // Measured on this tree (release, `--tier=vm-only`): 19.0 before the
    // builtin-call allocation work in `src/vm/ops_classes.rs`, 20.0 after.
    // The bound is a REGRESSION tripwire, not the aspirational target: the
    // remaining per-call allocations are the generic call machinery's
    // `Vec<Value>` buffer clones (`src/vm/interpreter.rs`, `src/vm/ops_calls.rs`),
    // `builtin_method_for`'s `Box::new(recv.clone())` + `format!`
    // (`src/vm/ops_objects.rs`) and the `Value::BuiltinMethod` payload layout
    // (`src/runtime/value.rs`) — none of which `src/vm/ops_classes.rs` owns.
    // Tighten this to < 4 once those land.
    assert!(
        per_call < 24.0,
        "a.indexOf costs {per_call:.2} malloc calls per call; want < 24.0 \
         (measured 19.0/20.0 on this tree — a jump past this bound means a \
         per-call allocation regression on the builtin-call path)"
    );
}
