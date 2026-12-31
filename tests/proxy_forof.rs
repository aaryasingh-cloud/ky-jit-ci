//! `for-of` over a **Proxy** — the differential net for the iterator protocol
//! reached through a Proxy wrapper.
//!
//! A Proxy owns no ordinary shape slots (its only fields are the internal
//! `«proxyTarget»` / `«proxyHandler»` pair). `GetProp` pre-dispatches a Proxy
//! `[[Get]]` through the resumable `Reflect.get` trap machinery, but the
//! `ArrayIterator` reads its `length` and each current index through the
//! *synchronous* internal `vm_get_prop`, which treated a Proxy as an ordinary
//! object and answered `undefined` — so `for (x of new Proxy([1,2,3], {}))`
//! iterated **zero** times (node yields `1,2,3`). This suite pins the fix:
//!
//!   * a Proxy whose handler provably has no `get` trap forwards `[[Get]]` to
//!     its target (ES [[Get]]: GetMethod(handler,"get") undefined ⇒ forward),
//!     so `length`, each index and the `@@iterator` read all answer exactly as
//!     the target would — `for-of`, spread, destructuring, a manual iterator,
//!     `keys`/`entries`, and `Array.prototype.values.call(proxy)`;
//!   * a nested trap-free Proxy forwards through the whole chain with the
//!     original receiver;
//!   * a Proxy wrapping a Map/Set/TypedArray/Generator throws the same brand
//!     `TypeError` node does (the iterator method's brand check sees the Proxy,
//!     not the target);
//!   * a custom `@@iterator`, `IteratorClose` on `break`, and `this` inside
//!     `next` are unchanged.
//!
//! A Proxy whose `get` trap **may** be present cannot be answered by a
//! synchronous reader without running guest code, so it fails **closed** with a
//! clean `TypeError` — never a silently wrong value (node would yield 6; this
//! path declines rather than guess). Every expected value below is node
//! v22.23.3's answer on the identical source; node is never spawned here.
//!
//! The real `jx` binary is driven through `std::process::Command` with a hard
//! 10s budget per program; a signal always fails. The binary is located via
//! `CARGO_TARGET_DIR`; if absent every test prints `SKIP` and returns.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, Debug)]
enum Expect {
    /// stdout, lines joined by one space, must equal this string.
    Out(&'static str),
    /// A clean non-zero exit: no panic, no signal.
    Err,
}

impl Expect {
    fn describe(&self) -> String {
        match self {
            Expect::Out(s) => format!("stdout `{}`", s),
            Expect::Err => "clean error (non-zero exit, no panic, no signal)".to_string(),
        }
    }
}

struct Case {
    name: &'static str,
    src: String,
    expect: Expect,
}

fn case(name: &'static str, src: &str, expect: Expect) -> Case {
    Case { name, src: src.to_string(), expect }
}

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

impl Run {
    fn actual(&self) -> String {
        match &self.outcome {
            Outcome::Ok => {
                let out = normalize(&self.stdout);
                if out.is_empty() {
                    "exited 0, printed nothing".to_string()
                } else {
                    format!("exited 0, printed `{}`", out)
                }
            }
            Outcome::Err(code) => {
                let first = first_line(&self.stderr);
                if first.is_empty() {
                    format!("exited {} (clean error, no output)", code)
                } else {
                    format!("exited {}: {}", code, first)
                }
            }
            Outcome::Signal(sig) => format!(
                "killed by signal {}{} — CRASH, not a clean error",
                sig,
                signal_name(*sig)
            ),
            Outcome::Hang => "HANG: still running after 10s".to_string(),
            Outcome::Panic(m) => format!("compiler PANIC: {}", m),
            Outcome::Broken(m) => format!("harness error: {}", m),
        }
    }
}

fn find_binary() -> Option<PathBuf> {
    let names = ["jx", "jx.exe"];
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("debug"));
            dirs.push(d);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("debug"));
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

fn run_jx(bin: &Path, src: &str, name: &str) -> Run {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!(
        "jx-proxy-forof-{}-{}-{}",
        std::process::id(),
        sanitize(name),
        n
    ));
    let js = base.with_extension("js");
    let outp = base.with_extension("out");
    let errp = base.with_extension("err");

    let broken = |m: String| Run {
        outcome: Outcome::Broken(m),
        stdout: String::new(),
        stderr: String::new(),
    };

    if let Err(e) = fs::write(&js, src) {
        return broken(format!("cannot write {}: {}", js.display(), e));
    }
    let stdout_file = match fs::File::create(&outp) {
        Ok(f) => f,
        Err(e) => return broken(format!("cannot create {}: {}", outp.display(), e)),
    };
    let stderr_file = match fs::File::create(&errp) {
        Ok(f) => f,
        Err(e) => return broken(format!("cannot create {}: {}", errp.display(), e)),
    };

    let mut child = match Command::new(bin)
        .arg(&js)
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            cleanup(&js, &outp, &errp);
            return broken(format!("cannot spawn {}: {}", bin.display(), e));
        }
    };

    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {
                if start.elapsed() >= TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                cleanup(&js, &outp, &errp);
                return broken(format!("wait failed: {}", e));
            }
        }
    };

    let stdout = fs::read_to_string(&outp).unwrap_or_default();
    let stderr = fs::read_to_string(&errp).unwrap_or_default();
    cleanup(&js, &outp, &errp);

    let outcome = match status {
        None => Outcome::Hang,
        Some(s) => {
            if let Some(marker) = panic_marker(&stderr) {
                Outcome::Panic(marker)
            } else if let Some(sig) = exit_signal(&s) {
                Outcome::Signal(sig)
            } else {
                match s.code() {
                    Some(0) => Outcome::Ok,
                    Some(code) => Outcome::Err(code),
                    None => Outcome::Broken("exit status with neither code nor signal".into()),
                }
            }
        }
    };

    Run { outcome, stdout, stderr }
}

fn cleanup(js: &Path, outp: &Path, errp: &Path) {
    let _ = fs::remove_file(js);
    let _ = fs::remove_file(outp);
    let _ = fs::remove_file(errp);
}

#[cfg(unix)]
fn exit_signal(s: &std::process::ExitStatus) -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    s.signal()
}

#[cfg(not(unix))]
fn exit_signal(_s: &std::process::ExitStatus) -> Option<i32> {
    None
}

fn signal_name(sig: i32) -> &'static str {
    match sig {
        4 => " (SIGILL)",
        6 => " (SIGABRT)",
        8 => " (SIGFPE)",
        11 => " (SIGSEGV)",
        _ => "",
    }
}

fn panic_marker(stderr: &str) -> Option<String> {
    for line in stderr.lines() {
        let l = line.trim();
        if l.contains("panicked") || l.contains("fatal runtime error") {
            return Some(l.to_string());
        }
    }
    None
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect()
}

fn normalize(s: &str) -> String {
    s.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").trim().to_string()
}

fn check(expect: &Expect, run: &Run) -> Result<(), String> {
    match expect {
        Expect::Out(want) => match &run.outcome {
            Outcome::Ok => {
                let got = normalize(&run.stdout);
                if got == *want {
                    Ok(())
                } else {
                    Err(format!("printed `{}`, want `{}`", got, want))
                }
            }
            _ => Err(run.actual()),
        },
        Expect::Err => match &run.outcome {
            Outcome::Err(_) => Ok(()),
            Outcome::Ok => Err(format!(
                "exited 0 (printed `{}`), want a clean error",
                normalize(&run.stdout)
            )),
            _ => Err(format!("{} — want a clean error", run.actual())),
        },
    }
}

fn run_group(group: &str, bin: &Path, cases: &[Case]) {
    let mut pass = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for c in cases {
        let run = run_jx(bin, &c.src, c.name);
        match check(&c.expect, &run) {
            Ok(()) => pass += 1,
            Err(why) => failures.push(format!(
                "[{}] {}\n     program : {}\n     expected: {}\n     actual  : {}",
                group,
                c.name,
                oneline(&c.src),
                c.expect.describe(),
                why
            )),
        }
    }

    eprintln!("{}: {}/{} pass", group, pass, cases.len());

    if !failures.is_empty() {
        panic!(
            "group `{}`: {}/{} case(s) FAILED\n\n{}",
            group,
            failures.len(),
            cases.len(),
            failures.join("\n\n")
        );
    }
}

fn oneline(s: &str) -> String {
    let t: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.len() > 160 {
        format!("{}...", &t[..160])
    } else {
        t
    }
}

fn with_binary<F: FnOnce(&Path)>(group: &str, f: F) {
    match find_binary() {
        Some(bin) => f(&bin),
        None => {
            eprintln!("SKIP: jx binary not found (group `{}`)", group);
        }
    }
}

// ---------------------------------------------------------------------------
// A trap-free Proxy forwards `[[Get]]` to its target — the headline fix.
// ---------------------------------------------------------------------------

#[test]
fn proxy_forof_array_core() {
    with_binary("proxy_forof_array_core", |bin| {
        run_group(
            "proxy_forof_array_core",
            bin,
            &[
                case(
                    "forof_sum",
                    "var s=0; for(var x of new Proxy([1,2,3],{})) s+=x; print(s);",
                    Expect::Out("6"),
                ),
                case(
                    "spread",
                    "print([...new Proxy([1,2,3],{})].join(\",\"));",
                    Expect::Out("1,2,3"),
                ),
                case(
                    "destructure",
                    "var [a,b,c]=new Proxy([1,2,3],{}); print(a,b,c);",
                    Expect::Out("1 2 3"),
                ),
                case(
                    "direct_iterator",
                    "var it=new Proxy([1,2,3],{})[Symbol.iterator]();\n\
                     print(it.next().value,it.next().value,it.next().value,it.next().done);",
                    Expect::Out("1 2 3 true"),
                ),
                case(
                    "entries",
                    "var s=0; for(var e of new Proxy([1,2,3],{}).entries()) s+=e[0]+e[1]; print(s);",
                    Expect::Out("9"),
                ),
                case(
                    "keys",
                    "var s=0; for(var k of new Proxy([1,2,3],{}).keys()) s+=k; print(s);",
                    Expect::Out("3"),
                ),
                case(
                    "manual_values_call",
                    "var s=0; for(var v of Array.prototype.values.call(new Proxy([1,2,3],{}))) s+=v; print(s);",
                    Expect::Out("6"),
                ),
                case(
                    "arraylike_object",
                    "var o={length:2,0:\"a\",1:\"b\"};\n\
                     var s=\"\"; for(var v of Array.prototype.values.call(new Proxy(o,{}))) s+=v; print(s);",
                    Expect::Out("ab"),
                ),
                case(
                    "nested_trapfree",
                    "var s=0; for(var x of new Proxy(new Proxy([1,2,3],{}),{})) s+=x; print(s);",
                    Expect::Out("6"),
                ),
                case(
                    "length_forward",
                    "print(new Proxy([1,2,3],{}).length);",
                    Expect::Out("3"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// A custom @@iterator, IteratorClose and `this` inside `next` are unchanged.
// ---------------------------------------------------------------------------

#[test]
fn proxy_forof_custom_iterator() {
    with_binary("proxy_forof_custom_iterator", |bin| {
        run_group(
            "proxy_forof_custom_iterator",
            bin,
            &[
                case(
                    "custom_iterator",
                    "var o={}; o[Symbol.iterator]=function(){var i=0;\n\
                     return {next:function(){return i<3?{value:i++,done:false}:{value:undefined,done:true};}};};\n\
                     var s=0; for(var x of new Proxy(o,{})) s+=x; print(s);",
                    Expect::Out("3"),
                ),
                case(
                    "break_close_once",
                    "var closed=0; var tgt=[1,2,3];\n\
                     tgt[Symbol.iterator]=function(){var i=0;return {next:function(){return {value:i++,done:false};},\n\
                     return:function(){closed++; return {done:true};}};};\n\
                     for(var x of new Proxy(tgt,{})){ if(x===1) break; } print(closed);",
                    Expect::Out("1"),
                ),
                case(
                    "next_this",
                    "var recv=false; var o={};\n\
                     o[Symbol.iterator]=function(){ var it={i:0,next:function(){ recv=(this===it);\n\
                     var r=this.i<1?{value:1,done:false}:{value:undefined,done:true}; this.i++; return r; }}; return it; };\n\
                     var s=0; for(var x of new Proxy(o,{})) s+=x; print(s,recv);",
                    Expect::Out("1 true"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// A Proxy wrapping a brand-checked iterable throws, exactly like node: the
// iterator method sees the Proxy, not its target.
// ---------------------------------------------------------------------------

#[test]
fn proxy_forof_nonarray_proxies_throw() {
    with_binary("proxy_forof_nonarray_proxies_throw", |bin| {
        run_group(
            "proxy_forof_nonarray_proxies_throw",
            bin,
            &[
                case(
                    "map_proxy",
                    "var s=0; for(var x of new Proxy(new Map([[1,2]]),{})) s+=x[1]; print(s);",
                    Expect::Err,
                ),
                case(
                    "set_proxy",
                    "var s=0; for(var x of new Proxy(new Set([1,2]),{})) s+=x; print(s);",
                    Expect::Err,
                ),
                case(
                    "typedarray_proxy",
                    "var s=0; for(var x of new Proxy(new Uint8Array([1,2,3]),{})) s+=x; print(s);",
                    Expect::Err,
                ),
                case(
                    "generator_proxy",
                    "function*g(){yield 1; yield 2;}\n\
                     var s=0; for(var x of new Proxy(g(),{})) s+=x; print(s);",
                    Expect::Err,
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Fail closed: a Proxy whose `get` trap may be present (or a revoked Proxy) is
// NOT answered by the synchronous reader — a clean error, never a wrong value.
// ---------------------------------------------------------------------------

#[test]
fn proxy_forof_trap_present_fails_closed() {
    with_binary("proxy_forof_trap_present_fails_closed", |bin| {
        run_group(
            "proxy_forof_trap_present_fails_closed",
            bin,
            &[
                // node yields 6 here (the trap forwards length/index through
                // Reflect.get). A synchronous reader cannot run the guest trap
                // without a suspended continuation, so it declines instead of
                // silently iterating zero times.
                case(
                    "get_trap_declines",
                    "var h={get:function(t,k,r){return Reflect.get(t,k,r);}};\n\
                     var s=0; for(var x of new Proxy([1,2,3],h)) s+=x; print(s);",
                    Expect::Err,
                ),
                case(
                    "revoked_declines",
                    "var rev=Proxy.revocable([1,2,3],{}); rev.revoke();\n\
                     var s=0; for(var x of rev.proxy) s+=x; print(s);",
                    Expect::Err,
                ),
            ],
        );
    });
}
