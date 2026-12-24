//! Regression suite for the per-call argument-Vec reduction in the JX-VM
//! interpreter (`src/vm/interpreter.rs`).
//!
//! The direct call opcodes (`Call`, `CallThis`, `CallMethod`,
//! `CallMethodConst`) now fill a plain guest closure's frame straight from the
//! caller's argument *registers* instead of first cloning every argument into
//! a scratch `Vec` and then copying that `Vec` into the frame. This suite
//! pins the exact call semantics that change must never disturb: the
//! `arguments` object (mapped and unmapped), rest parameters, default
//! parameters, spread, `Function.prototype.call` / `apply` / `bind`, strict
//! vs. sloppy `this` binding, method receivers, generators, exceptions thrown
//! through calls, recursion, and calls with more arguments than declared
//! parameters.
//!
//! Every expected value is the `node` (V8) answer, verified independently, not
//! a snapshot of what `jx` happens to print today. Each case drives the real
//! `jx` binary through `std::process::Command` with a hard wall-clock budget.
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built in this environment.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(15);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// Running the binary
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
            Outcome::Hang => format!("HANG: still running after {:?}", TIMEOUT),
        }
    }
}

fn find_binary() -> Option<PathBuf> {
    // When cargo builds this integration test it defines `CARGO_BIN_EXE_jx`
    // (the `jx` bin target), and using it guarantees we run exactly the binary
    // cargo just built — no SKIP just because `target/debug/jx` happens to be
    // elsewhere. `option_env!` keeps it optional so the file still compiles if
    // the variable is absent.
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
        for name in ["jx", "jx.exe"] {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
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

fn spawn(jx: &Path, path: &Path) -> Run {
    let mut child = match Command::new(jx)
        // Exercise the JX-VM interpreter path deterministically. The
        // argument-register fast path lives in the VM; the default tier may
        // compile some functions natively, and a pre-existing native strict-
        // `this` divergence (present identically on the base binary) would
        // otherwise mask the VM semantics these cases pin to node.
        .arg("--tier=vm-only")
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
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
                let stdout = child
                    .stdout
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
                let stderr = child
                    .stderr
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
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
                    stderr: format!("wait failed: {}", e),
                }
            }
        }
    }
}

/// Compile and run `src`, writing it to a scratch file first.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_vec_arg_reduce");
    let _ = std::fs::create_dir_all(&dir);
    // A unique name per *call* keeps concurrent test threads from colliding.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "r_{}_{}_{}.js",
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
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

// ---------------------------------------------------------------------------
// Assertions
// ---------------------------------------------------------------------------

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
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
// Call semantics that the argument-register fast path must preserve.
// Each expected string is the V8 (`node`) answer.
// ---------------------------------------------------------------------------

#[test]
fn arguments_object_mapped_and_unmapped() {
    let Some(jx) = binary() else { return };
    // Unmapped: `arguments` exposes every supplied value and the count.
    expect_out(
        &jx,
        "arguments_object",
        "function f(a,b){ return arguments.length + ':' + arguments[0] + ':' + arguments[1] + ':' + arguments[2]; }\nprint(f(1,2,3));",
        "3:1:2:3",
    );
    // Sloppy mapped `arguments`: writing the named parameter aliases the
    // corresponding `arguments` slot.
    expect_out(
        &jx,
        "arguments_mapped",
        "function f(a){ a = 99; return arguments[0]; }\nprint(f(1));",
        "99",
    );
    // `arguments.length` is exact with zero, one and three supplied values.
    expect_out(
        &jx,
        "arguments_length",
        "function f(){ return arguments.length; }\nprint(f()); print(f(1)); print(f(1,2,3));",
        "0 1 3",
    );
}

#[test]
fn rest_parameters() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "rest_params",
        "function f(a, ...r){ return a + ':' + r.join(','); }\nprint(f(1,2,3,4));",
        "1:2,3,4",
    );
    // Rest after a bound prefix (`bind` prepends bound arguments).
    expect_out(
        &jx,
        "rest_with_bind",
        "function f(...args){ return args.length + ':' + args.join(','); }\nvar g = f.bind(null, 1, 2);\nprint(g(3,4));",
        "4:1,2,3,4",
    );
}

#[test]
fn default_parameters() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "default_params",
        "function f(a, b=10, c){ return a+','+b+','+c; }\nprint(f(1)); print(f(1,2)); print(f(1,2,3));",
        "1,10,undefined 1,2,undefined 1,2,3",
    );
}

#[test]
fn spread_call() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "spread_call",
        "function sum(a,b,c){ return a+b+c; }\nvar arr=[1,2,3];\nprint(sum(...arr)); print(sum(...[4,5,6]));",
        "6 15",
    );
}

#[test]
fn apply_call_and_bind() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "apply_and_call",
        "function f(a,b){ return this.v + a + b; }\nvar o={v:100};\nprint(f.call(o,1,2)); print(f.apply(o,[3,4]));",
        "103 107",
    );
    expect_out(
        &jx,
        "bind_partial",
        "function f(a,b){ return this.v + a + b; }\nvar o={v:1000};\nvar g=f.bind(o,10);\nprint(g(20));",
        "1030",
    );
    expect_out(
        &jx,
        "call_with_spread",
        "function f(a,b){ return this.v + a + b; }\nvar o={v:100};\nprint(f.call(o,...[1,2]));",
        "103",
    );
}

#[test]
fn this_binding_strict_and_sloppy() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "this_binding",
        "function sloppy(){ return typeof this; }\nfunction strictf(){ 'use strict'; return this === undefined; }\nprint(sloppy() === 'object' ? 'obj' : sloppy()); print(strictf());",
        "obj true",
    );
}

#[test]
fn method_receiver_is_this() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "method_this",
        "function Ctor(){ this.v=7; }\nCtor.prototype.m=function(a,b){ return this.v+a+b; };\nvar c=new Ctor();\nprint(c.m(1,2));",
        "10",
    );
}

#[test]
fn spread_method_call() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "spread_method_call",
        "var o={v:5, m(a,b){ return this.v+a+b; }};\nprint(o.m(...[1,2]));",
        "8",
    );
}

#[test]
fn generators_preserve_arguments() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "generator",
        "function* gen(a,b){ yield a; yield b; yield a+b; }\nvar g=gen(3,4);\nprint(g.next().value, g.next().value, g.next().value, g.next().done);",
        "3 4 7 true",
    );
}

#[test]
fn exceptions_through_calls() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "exceptions",
        "function f(a){ if(a<0) throw new Error('neg'); return a; }\ntry { f(-1); } catch(e) { print(e.message); }\nprint(f(5));",
        "neg 5",
    );
}

#[test]
fn recursion_exact() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "recursion",
        "function fact(n){ return n<=1 ? 1 : n*fact(n-1); }\nprint(fact(10));",
        "3628800",
    );
}

#[test]
fn more_args_than_params() {
    let Some(jx) = binary() else { return };
    // Extra arguments reach `arguments` even though only `a` is a parameter.
    expect_out(
        &jx,
        "many_args",
        "function f(a){ var s=0; for(var i=0;i<arguments.length;i++) s+=arguments[i]; return s; }\nprint(f(1,2,3,4,5));",
        "15",
    );
}

/// A call-heavy loop that routes integers, an object and a string through the
/// direct-call fast path many times, so the argument-register fill runs under
/// ordinary allocation churn. The checksum is exact.
#[test]
fn call_heavy_loop_checksum() {
    let Some(jx) = binary() else { return };
    let src = "\
function tally(a, b, tag) { return a * 3 + b + tag.length; }
var acc = 0;
var tag = 'x';
for (var i = 0; i < 20000; i++) {
  acc = acc + tally(i, i + 1, tag);
}
print(acc);
";
    // node: sum_{i=0}^{19999} (3i + i + 1 + 1) = sum (4i + 2)
    //     = 4 * (19999*20000/2) + 2*20000 = 799,960,000 + 40,000 = 800,000,000
    expect_out(&jx, "call_heavy_loop", src, "800000000");
}

/// A method-call loop that exercises the `CallMethod`/`CallMethodConst`
/// resolved-callee fast path (receiver binding + argument registers).
#[test]
fn method_loop_checksum() {
    let Some(jx) = binary() else { return };
    let src = "\
function Ctor() { this.v = 0; }
Ctor.prototype.step = function (d, e) { this.v = this.v + d + e; return this.v; };
var o = new Ctor();
var s = 0;
for (var i = 0; i < 10000; i++) { s = o.step(i, 1); }
print(s);
";
    // node: final this.v = sum_{i=0}^{9999} (i + 1) = 10000*10001/2 = 50,005,000
    expect_out(&jx, "method_loop", src, "50005000");
}
