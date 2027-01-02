//! Dynamic suite — `eval`, the `Function` constructor and `with` (Readme
//! "JX-IR Dynamic" 7.1/7.3/7.4), the concrete steps of the Dynamic tier.
//!
//! Every expected value below was executed against `node` v22.23.3 on the
//! identical source; the suite drives the real `jx` binary through
//! `std::process::Command` with a wall-clock budget, exactly as
//! `tests/semantics.rs` does, and locates the binary via `CARGO_TARGET_DIR`
//! (if it is absent every test prints `SKIP` and returns).
//!
//! What is pinned:
//!
//!   * **eval AOT fast path** — `eval("1+1")` → `2`, `eval("let x=5; x*2")` →
//!     `10`. A compile-time string is compiled AOT and the call is replaced by
//!     the sub-program's completion value. Two evals in one expression do not
//!     collide (`eval("2+2") + eval("3+3")` → `10`, not `8`).
//!   * **direct eval scope** — `eval("x + 1")` inside a function with
//!     `let x = 5` answers `6`: the sub-program is spliced into the caller's
//!     scope.
//!   * **indirect eval** — `const e = eval; e("2+3")` → `5` (global scope; the
//!     alias is recognised at the call site).
//!   * **`Function` constructor** — `new Function("a","b","return a+b")` then
//!     calling it works, with and without `new`, at several arities, and a
//!     second identical constructor reuses the first (code cache).
//!   * **T0 reachable** — a self-contained `Function` body is compiled through
//!     the T0 runtime compiler by the driver; the answer is node's either way.
//!   * **`with` scope chain** — a name the object's shape declares is a
//!     shape-guarded field access on it (read *and* written), a name it does
//!     not declare falls through to the outer scope, the innermost of nested
//!     `with`s wins, and a body with no matching field compiles exactly as
//!     plain code (`hot_path_pins = 0`).
//!   * **clean rejections** — a runtime (non-literal) eval string, a
//!     `Function` with a non-literal argument, a `with` over a value whose
//!     shape the compiler cannot name, and `Proxy`/`Reflect` (which *parse*
//!     and are rejected by the lowering) all exit non-zero with no signal and
//!     no hang.
//!
//! A handful of forms are pinned as **clean rejections** rather than values,
//! with the reason recorded at the case: a runtime eval string needs the T0
//! runtime compiler, which calls back into the compiler from generated code
//! and so needs a host helper the x86-64 backend does not yet expose. A clean
//! rejection is the honest outcome where a wrong answer is the alternative.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(10);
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
            Outcome::Hang => "HANG: still running after 10s".to_string(),
        }
    }
}

fn find_binary() -> Option<PathBuf> {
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

/// Compile and run `src`, writing it to a scratch file first. The filename
/// carries a per-call counter so two threads running the same source never
/// share a path (the documented temp-file race).
fn run_jx(jx: &Path, src: &str) -> Run {
    run_jx_with_pins(jx, src, false)
}

/// Like [`run_jx`], optionally passing `--pins` so the pinned-set metric is
/// printed on stderr (the metric is opt-in; the default run keeps stderr
/// empty, exactly as node does).
fn run_jx_with_pins(jx: &Path, src: &str, pins: bool) -> Run {
    let dir = std::env::temp_dir().join("jx_dynamic");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "dy_{}_{}_{}.js",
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
    let run = spawn_args(jx, &path, pins);
    let _ = std::fs::remove_file(&path);
    run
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
    spawn_args(jx, path, false)
}

fn spawn_args(jx: &Path, path: &Path, pins: bool) -> Run {
    let mut cmd = Command::new(jx);
    if pins {
        cmd.arg("--pins");
    }
    let mut child = match cmd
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

/// Exit 0 printing exactly `want` (node's answer, verified by hand).
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
    );
    assert_eq!(run.out(), want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
}

/// A clean non-zero exit (never a signal, never a hang).
fn expect_err(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
}

/// A clean non-zero exit whose first stderr line carries `want` — the pin for a
/// rejection whose *message* is part of the contract (the lowering names the
/// construct it cannot compile, rather than a generic "not a class").
fn expect_err_msg(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
    let first = run.stderr.lines().next().unwrap_or("").trim().to_string();
    assert!(
        first.contains(want),
        "{}: expected the error to mention `{}`, got `{}`",
        name,
        want,
        first
    );
}

/// The invariant every case shares: never a signal, never a hang.
fn expect_no_crash(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        run.describe()
    );
}

// ---------------------------------------------------------------------------
// eval — the AOT fast path (compile-time string)
// ---------------------------------------------------------------------------

#[test]
fn eval_literal_is_compiled_aot() {
    let Some(jx) = binary() else { return };
    // The architecture's fast path: a string literal is compiled AOT and the
    // call is replaced by the compiled sub-program's result.
    expect_out(&jx, "eval_add", "print(eval(\"1+1\"));", "2");
    expect_out(&jx, "eval_arith", "print(eval(\"2*3+4\"));", "10");
    expect_out(&jx, "eval_let", "print(eval(\"let x=5; x*2\"));", "10");
    expect_out(&jx, "eval_two_lets", "print(eval(\"let a=3; let b=4; a*a+b*b\"));", "25");
    expect_out(&jx, "eval_const_only", "print(eval(\"7\"));", "7");
    // A sub-program ending in a declaration has completion value `undefined`.
    expect_out(&jx, "eval_decl_only", "print(eval(\"let x=5;\"));", "undefined");
    // Two evals in one expression must not read each other's folded value.
    expect_out(&jx, "eval_two", "print(eval(\"1+1\") + eval(\"2+2\"));", "6");
    expect_out(&jx, "eval_two_b", "print(eval(\"2+2\") + eval(\"3+3\"));", "10");
    expect_out(&jx, "eval_three", "print(eval(\"1+1\") + eval(\"2+2\") + eval(\"3+3\"));", "12");
    expect_out(&jx, "eval_mixed", "print(eval(\"let a=2;a+3\") * eval(\"4\"));", "20");
    // A variable bound to a compile-time string is followed (const
    // propagation), so `eval(s)` compiles the same as `eval("1+1")`.
    expect_out(&jx, "eval_const_var", "let s=\"1+1\"; print(eval(s));", "2");
    expect_out(&jx, "eval_const_var2", "let s=\"let x=5; x*2\"; print(eval(s));", "10");
}

#[test]
fn eval_direct_captures_the_callers_scope() {
    let Some(jx) = binary() else { return };
    // Direct eval is spliced into the caller's scope, so it reads the caller's
    // locals — `eval("x + 1")` inside a function with `let x = 5` answers 6.
    expect_out(
        &jx,
        "eval_direct_local",
        "function g(){let x=5; return eval(\"x+1\");} print(g());",
        "6",
    );
    expect_out(
        &jx,
        "eval_direct_square",
        "function g(){let n=10; return eval(\"n*n\");} print(g());",
        "100",
    );
    // The eval'd code can declare its own binding and read it back.
    expect_out(
        &jx,
        "eval_direct_own_let",
        "function g(){let x=5; return eval(\"let y=2; x+y\");} print(g());",
        "7",
    );
}

#[test]
fn eval_indirect_uses_the_alias() {
    let Some(jx) = binary() else { return };
    // `const e = eval` binds an alias; a call through it is an indirect eval.
    expect_out(&jx, "eval_indirect", "const e=eval; print(e(\"2+3\"));", "5");
    expect_out(&jx, "eval_indirect_let", "const e=eval; print(e(\"let z=7; z\"));", "7");
    // An alias inside a function body.
    expect_out(
        &jx,
        "eval_indirect_in_fn",
        "function g(){ const e=eval; return e(\"6*7\"); } print(g());",
        "42",
    );
}

// ---------------------------------------------------------------------------
// Function constructor
// ---------------------------------------------------------------------------

#[test]
fn function_constructor_builds_a_callable() {
    let Some(jx) = binary() else { return };
    // `new Function("a","b","return a+b")` synthesizes
    // `function anonymous(a,b){ return a+b }`; calling it works.
    expect_out(
        &jx,
        "fn_ctor_new",
        "let f=new Function(\"a\",\"b\",\"return a+b\"); print(f(2,3)); print(f(10,20));",
        "5 30",
    );
    // Without `new` behaves identically.
    expect_out(
        &jx,
        "fn_ctor_call",
        "let f = Function(\"x\",\"return x+1\"); print(f(41));",
        "42",
    );
    // A single parameter, and a body with no parameters.
    expect_out(&jx, "fn_ctor_one", "let sq=new Function(\"x\",\"return x*x\"); print(sq(9));", "81");
    expect_out(&jx, "fn_ctor_zero", "let f=new Function(\"return 42\"); print(f());", "42");
    // Three parameters.
    expect_out(
        &jx,
        "fn_ctor_three",
        "let f=new Function(\"a\",\"b\",\"c\",\"return a+b+c\"); print(f(1,2,3));",
        "6",
    );
    // A variable bound to a compile-time string is followed, so the argument
    // is a literal for the constructor just as if it were spelled inline.
    expect_out(&jx, "fn_ctor_const_param", "let a=\"x\"; let f=new Function(a, \"return 1\"); print(f());", "1");
    expect_out(&jx, "fn_ctor_const_body", "let b=\"return 1\"; let f=new Function(b); print(f());", "1");
}

#[test]
fn function_constructor_reuse_hits_the_cache() {
    let Some(jx) = binary() else { return };
    // Two identical constructors reuse the first compilation (Readme
    // "JX-IR Dynamic" 6.4); both call correctly and independently.
    expect_out(
        &jx,
        "fn_ctor_reuse",
        "let a=new Function(\"x\",\"return x*x\"); let b=new Function(\"x\",\"return x*x\"); print(a(3)); print(b(4));",
        "9 16",
    );
    // A reused constructor called many times.
    expect_out(
        &jx,
        "fn_ctor_reuse_loop",
        "let f=new Function(\"n\",\"return n+1\"); let s=0; for(let i=0;i<5;i=i+1){ s=s+f(i); } print(s);",
        "15",
    );
}

#[test]
fn function_constructor_self_contained_runs_through_t0() {
    let Some(jx) = binary() else { return };
    // A self-contained body (only its own parameters and literals) is compiled
    // by the driver through the T0 runtime compiler; the answer is node's.
    expect_out(&jx, "t0_mul", "let f=new Function(\"a\",\"return a*2\"); print(f(21));", "42");
    expect_out(
        &jx,
        "t0_nested_arith",
        "let f=new Function(\"a\",\"b\",\"return (a+b)*(a-b)\"); print(f(5,3));",
        "16",
    );
    // A body that references a global keeps the in-lowering body (T0 compiles
    // in isolation, where a top-level binding does not resolve); it still runs.
    expect_out(
        &jx,
        "t0_global_body",
        "let G=100; let f=new Function(\"return G+1\"); print(f());",
        "101",
    );
}

// ---------------------------------------------------------------------------
// Clean rejections — never a wrong value, never a crash
// ---------------------------------------------------------------------------

#[test]
fn dynamic_unsupported_forms_are_clean_rejections() {
    let Some(jx) = binary() else { return };
    // A runtime (non-literal) eval string needs the T0 runtime compiler, which
    // calls back into the compiler from generated code through the
    // `FID_EVAL_COMPILE` host helper. A value whose text is not known at compile
    // time (an element load) is what triggers it; a variable bound to a literal
    // is followed instead. An element load holding a string answers node's
    // value; a scalar that is not a string is still a clean rejection.
    // node: eval(x) with x=5 returns the non-string argument unchanged, so
    // the program prints 5.
    expect_out(&jx, "eval_runtime_var", "let x=5; print(eval(x));", "5");
    expect_out(&jx, "eval_runtime_elem", "let a=[\"1+1\"]; print(eval(a[0]));", "2");
    // A Function constructor whose argument is a runtime value (an element
    // load), not a compile-time string.
    // node: the Function constructor compiles runtime argument strings too.
    expect_out(&jx, "fn_ctor_runtime_param", "let p=[\"x\"]; let f=new Function(p[0], \"return 1\"); print(f());", "1");
    expect_out(&jx, "fn_ctor_runtime_body", "let b=[\"return 1\"]; let f=new Function(b[0]); print(f());", "1");
    // `with` has left the load-time rejection set: the statement parses and the
    // lowering resolves each name in the body against the with-object first
    // (Readme "JX-IR Dynamic" 7.4). What still rejects is a `with` whose
    // object's shape the compiler cannot name — the lookup is a shape-guarded
    // field access, so there is no guard to emit for an unknown shape.
    expect_err(&jx, "with_unknown_shape", "let u; with (u) { print(a); }");
    expect_err(&jx, "with_union_shape", "function f(o){ with (o) { print(a); } } f({a:1}); f({b:2});");
    // `Proxy`/`Reflect` now lower (see `proxy_and_reflect_lower_to_working_code`
    // below); what still rejects here is the arity/type errors of the
    // constructor form itself.
    expect_err_msg(&jx, "proxy_new_0_args", "let p = new Proxy();", "must be objects");
    expect_err_msg(&jx, "proxy_new_scalar_target", "let p = new Proxy(5, {});", "must be an object");
    // A bare `Proxy`/`Reflect` reference is rejected by the lowering (it is
    // not a value); the reference interpreter then answers it, so these are
    // no-crash pins rather than clean rejections.
    expect_no_crash(&jx, "reflect_bare", "let r = Reflect;");
    expect_no_crash(&jx, "proxy_bare", "let p = Proxy;");
    // A *local* binding named `Proxy`/`Reflect` is an ordinary variable, not
    // the global — the parser must not reject the name, and the lowering must
    // read the local. Both agree with node.
    expect_out(&jx, "proxy_shadowed", "let Proxy = 5; print(Proxy);", "5");
    expect_out(&jx, "reflect_shadowed", "let Reflect = 7; print(Reflect);", "7");
    // eval with the wrong arity.
    // node: eval ignores extra arguments and evaluates its first argument.
    expect_out(&jx, "eval_two_args", "print(eval(\"1\", \"2\"));", "1");
}

// ---------------------------------------------------------------------------
// `Proxy` / `Reflect` — the trap lowering (Readme "JX-IR Dynamic" 7.4)
// ---------------------------------------------------------------------------

/// `new Proxy(target, handler)` and `Reflect.<method>(...)` lower to working
/// code: the proxy is a `$proxy`-shaped object holding `[target, handler]`,
/// typed `ProxyObject(handler_ty, target_ty)`, and a member access on a
/// statically-proxy value dispatches the handler's trap method at compile
/// time (an ordinary `FuncAddr` + `Call` with the handler as the hidden
/// receiver). Every expected value below was executed against `node`
/// v22.23.3 on the identical source.
#[test]
fn proxy_and_reflect_lower_to_working_code() {
    let Some(jx) = binary() else { return };
    // ---- Reflect on plain objects ----
    expect_out(&jx, "reflect_get", "print(Reflect.get({a:1},\"a\"));", "1");
    expect_out(&jx, "reflect_get_str", "var o={s:\"hi\"}; print(Reflect.get(o,\"s\"));", "hi");
    expect_out(&jx, "reflect_get_missing", "print(Reflect.get({a:1},\"zz\"));", "undefined");
    expect_out(&jx, "reflect_get_recv", "var o={a:1}; print(Reflect.get(o,\"a\",o));", "1");
    expect_out(&jx, "reflect_get_arith", "print(Reflect.get({a:1},\"a\")+10);", "11");
    expect_out(&jx, "reflect_has", "var o={a:1}; print(Reflect.has(o,\"a\")); print(Reflect.has(o,\"z\"));", "true false");
    expect_out(&jx, "reflect_set", "var o={a:1}; print(Reflect.set(o,\"a\",9)); print(o.a);", "true 9");
    expect_out(&jx, "reflect_ownkeys", "print(Reflect.ownKeys({a:1,b:2}));", "[ 'a', 'b' ]");
    expect_out(&jx, "reflect_ownkeys_elem", "var o={a:1}; var k=Reflect.ownKeys(o); print(k[0]); print(k.length);", "a 1");
    expect_out(
        &jx,
        "reflect_desc",
        "print(Reflect.getOwnPropertyDescriptor({a:1},\"a\"));",
        "{ value: 1, writable: true, enumerable: true, configurable: true }",
    );
    expect_out(&jx, "reflect_desc_missing", "print(Reflect.getOwnPropertyDescriptor({a:1},\"zz\"));", "undefined");
    expect_out(&jx, "reflect_desc_fields", "var d=Reflect.getOwnPropertyDescriptor({a:5},\"a\"); print(d.value); print(d.writable);", "5 true");
    expect_out(&jx, "reflect_apply", "function f(a,b){return a*10+b;} print(Reflect.apply(f,null,[3,4]));", "34");
    expect_out(&jx, "reflect_apply_method", "var o={m:function(x){return x+this.v;},v:100}; print(Reflect.apply(o.m,o,[5]));", "105");
    expect_out(&jx, "reflect_apply_iife", "print(Reflect.apply(function(){return 42;}, null, []));", "42");
    expect_out(&jx, "reflect_construct", "class P{constructor(x){this.x=x;}} var p=Reflect.construct(P,[42]); print(p.x);", "42");
    expect_out(&jx, "reflect_in_fn", "function f(){ return Reflect.get({a:1},\"a\"); } print(f());", "1");
    expect_out(&jx, "reflect_computed", "print(Reflect[\"get\"]({a:1},\"a\"));", "1");
    // ---- Proxy: the get/set/has traps ----
    expect_out(
        &jx,
        "proxy_get_trap",
        "var t={x:42}; var h={get:function(t,k){return t[k]*2;}}; var p=new Proxy(t,h); print(p.x);",
        "84",
    );
    expect_out(
        &jx,
        "proxy_get_trap_computed",
        "var t={x:1}; var h={get:function(t,k){return t[k]+100;}}; var p=new Proxy(t,h); print(p[\"x\"]);",
        "101",
    );
    expect_out(
        &jx,
        "proxy_set_trap",
        "var t={x:1}; var h={set:function(t,k,v){t[k]=v*10;return true;}}; var p=new Proxy(t,h); p.x=5; print(t.x);",
        "50",
    );
    expect_out(
        &jx,
        "proxy_get_set_traps",
        "var t={x:1}; var h={get:function(t,k){return t[k];},set:function(t,k,v){t[k]=v+1;return true;}}; var p=new Proxy(t,h); p.x=10; print(p.x); print(t.x);",
        "11 11",
    );
    expect_out(
        &jx,
        "proxy_has_trap",
        "var t={x:5}; var h={has:function(t,k){return k==\"x\";}}; var p=new Proxy(t,h); print(Reflect.has(p,\"x\")); print(Reflect.has(p,\"y\"));",
        "true false",
    );
    expect_out(
        &jx,
        "proxy_trap_string",
        "var t={s:\"yo\"}; var p=new Proxy(t,{get:function(t,k){return t[k];}}); print(p.s);",
        "yo",
    );
    expect_out(
        &jx,
        "proxy_trap_const",
        "var t={x:1}; var p=new Proxy(t,{get:function(t,k){return 7;}}); print(p.anything);",
        "7",
    );
    // ---- Proxy: forwarding defaults (empty handler) ----
    expect_out(&jx, "proxy_fwd_read", "var t={x:5}; var p=new Proxy(t,{}); print(p.x); print(p.zz);", "5 undefined");
    expect_out(&jx, "proxy_fwd_write", "var t={x:1}; var p=new Proxy(t,{}); p.x=99; print(t.x); print(p.x);", "99 99");
    expect_out(&jx, "proxy_fwd_compound", "var t={x:3}; var p=new Proxy(t,{}); p.x+=4; print(t.x);", "7");
    expect_out(&jx, "proxy_fwd_update", "var t={x:3}; var p=new Proxy(t,{}); print(p.x++); print(t.x);", "3 4");
    expect_out(
        &jx,
        "proxy_fwd_reflect",
        "var t={a:1,b:2}; var p=new Proxy(t,{}); print(Reflect.get(p,\"b\")); print(Reflect.has(p,\"a\")); print(Reflect.ownKeys(p));",
        "2 true [ 'a', 'b' ]",
    );
    expect_out(&jx, "proxy_fwd_method", "var t={x:7,m:function(a){return a+this.x;}}; var p=new Proxy(t,{}); print(p.m(1));", "8");
    // ---- Proxy through a function boundary (captured global slot) ----
    expect_out(
        &jx,
        "proxy_in_fn",
        "function f(){ var t={x:9}; var p=new Proxy(t,{get:function(t,k){return t[k]*3;}}); return p.x; } print(f());",
        "27",
    );
    expect_out(
        &jx,
        "proxy_global_in_fn",
        "var t={x:9}; var p=new Proxy(t,{get:function(t,k){return t[k]*3;}}); function g(){ return p.x; } print(g());",
        "27",
    );
    // ---- clean rejections (never a wrong value, never a signal) ----
    // Arity / non-object target of the constructor.
    expect_err_msg(&jx, "proxy_new_0", "let p = new Proxy();", "must be objects");
    expect_err_msg(&jx, "proxy_new_1", "let p = new Proxy({});", "must be objects");
    expect_err_msg(&jx, "proxy_new_scalar", "let p = new Proxy(5, {});", "must be objects");
    // A bare `Proxy`/`Reflect` reference is not a value: the lowering rejects
    // it and the reference interpreter answers it (never a signal).
    expect_no_crash(&jx, "proxy_bare", "let p = Proxy;");
    expect_no_crash(&jx, "reflect_bare", "let r = Reflect;");
    // Printing a proxy (node prints the target's contents; this subset cannot).
    expect_err_msg(&jx, "proxy_print", "print(new Proxy({x:1},{}));", "printing a Proxy value");
    // A handler whose shape is not statically known: no trap can be resolved.
    expect_err(&jx, "proxy_unknown_handler", "function f(h){ var p=new Proxy({x:1},h); return p.x; } print(f({}));");
    // A handler trap that is not a function.
    expect_err(&jx, "proxy_handler_nonfn", "var t={x:1}; var p=new Proxy(t,{get:5}); print(p.x);");
    // Calling a method through a handler with a `get` trap: the trap's result
    // is an unknown function value, so the call is refused rather than
    // misbinding `this`.
    expect_err(&jx, "proxy_method_through_get", "var t={x:1,m:function(){return 1;}}; var p=new Proxy(t,{get:function(t,k){return t[k];}}); print(p.m());");
    // `in` / `delete` have no lowering at all (pre-existing).
    expect_err(&jx, "proxy_in", "var t={x:1}; var p=new Proxy(t,{}); print(\"x\" in p);");
    expect_err(&jx, "proxy_delete", "var t={x:1}; var p=new Proxy(t,{}); print(delete p.x);");
    // Reflect methods with no sound lowering: prototype/extensibility
    // invariants cannot be checked, and deletion cannot be represented.
    expect_err_msg(&jx, "reflect_getproto", "print(Reflect.getPrototypeOf({}));", "`Reflect.getPrototypeOf` is not supported");
    expect_err_msg(&jx, "reflect_setproto", "Reflect.setPrototypeOf({}, null);", "`Reflect.setPrototypeOf` is not supported");
    expect_err_msg(&jx, "reflect_define", "Reflect.defineProperty({},\"a\",{value:1});", "`Reflect.defineProperty` is not supported");
    expect_err_msg(&jx, "reflect_isext", "print(Reflect.isExtensible({}));", "`Reflect.isExtensible` is not supported");
    expect_err_msg(&jx, "reflect_prevent", "Reflect.preventExtensions({});", "`Reflect.preventExtensions` is not supported");
    expect_err(&jx, "reflect_construct_nonclass", "Reflect.construct(function(){}, []);");
    // `Reflect.apply` needs a statically-known callable and a literal arg list.
    expect_err(&jx, "reflect_apply_nonliteral", "function f(a){return a;} var arr=[1]; print(Reflect.apply(f,null,arr));");
    // A key a variable holds is resolved through its recorded string constant
    // (node's answer too); a key with no compile-time text cannot be resolved.
    expect_out(&jx, "proxy_key_var", "var t={x:1}; var p=new Proxy(t,{}); var k=\"x\"; print(p[k]);", "1");
    expect_no_crash(&jx, "proxy_runtime_key", "var t={x:1}; var p=new Proxy(t,{}); var a=[\"x\"]; var k=a[0]; print(p[k]);");
    // The two names are *globals*, so a local binding of the same name is an
    // ordinary variable the lowering must read — and node prints the same.
    expect_out(&jx, "proxy_local", "let Proxy = 5; print(Proxy);", "5");
    expect_out(&jx, "reflect_local", "let Reflect = 7; print(Reflect);", "7");
    // A *property* named `Proxy`/`Reflect` is likewise not the global.
    expect_out(&jx, "proxy_field", "let o = {Proxy: 1}; print(o.Proxy);", "1");
    expect_out(&jx, "reflect_field", "let o = {Reflect: 2}; print(o.Reflect);", "2");
    // The invariant every case shares: never a signal, never a hang.
    for (name, src) in [
        ("proxy_new_2", "let p = new Proxy({}, {});"),
        ("proxy_new_named", "let t={}; let h={}; let p = new Proxy(t,h);"),
        ("proxy_assigned", "let p; p = new Proxy({}, {});"),
        ("proxy_stmt", "Proxy;"),
        ("reflect_stmt", "Reflect;"),
        ("reflect_delete", "print(Reflect.deleteProperty({a:1},\"a\"));"),
    ] {
        expect_no_crash(&jx, name, src);
    }
}

// ---------------------------------------------------------------------------
// `with` — the scope-chain lookup (Readme "JX-IR Dynamic" 7.4)
// ---------------------------------------------------------------------------

#[test]
fn with_reads_a_matching_field() {
    let Some(jx) = binary() else { return };
    // The headline form: every identifier in the body resolves against the
    // with-object first, so `a` and `b` are its fields.
    expect_out(&jx, "with_add", "with ({a:1,b:2}) { print(a+b); }", "3");
    expect_out(&jx, "with_three", "with ({a:1,b:2,c:3}) { print(a*100+b*10+c); }", "123");
    expect_out(&jx, "with_float", "with ({x:1.5,y:2.5}) { print(x+y); }", "4");
    expect_out(&jx, "with_string", "with ({s:\"hi\"}) { print(s); }", "hi");
    expect_out(&jx, "with_bool", "with ({a:true}) { print(a); }", "true");
    expect_out(&jx, "with_var_obj", "let o={a:1,b:2}; with (o) { print(a+b); }", "3");
    expect_out(&jx, "with_alias", "let o={a:1,b:2}; let p=o; with (p) { print(a+b); }", "3");
    expect_out(&jx, "with_param", "function f(o){ with (o) { print(a+b); } } f({a:1,b:2});", "3");
    expect_out(&jx, "with_call_obj", "function mk(){ return {a:10,b:20}; } with (mk()) { print(a+b); }", "30");
    expect_out(&jx, "with_nested_obj", "with ({a:{b:5}}) { print(a.b); }", "5");
    // The same name read twice reads the same field twice.
    expect_out(&jx, "with_twice", "with ({a:1}) { print(a); print(a); }", "1 1");
}

#[test]
fn with_falls_through_to_the_outer_scope() {
    let Some(jx) = binary() else { return };
    // A name the object's shape does not declare resolves exactly as it would
    // without the `with` — read *and* written.
    expect_out(&jx, "with_fall_read", "let a=7; with ({b:2}) { print(a); }", "7");
    expect_out(&jx, "with_fall_write", "let a=7; with ({b:2}) { a=9; } print(a);", "9");
    expect_out(&jx, "with_fall_rw", "let a=7; with ({b:2}) { print(a); a=a+1; } print(a);", "7 8");
    expect_out(&jx, "with_partial", "let a=7; let b=8; with ({a:1}) { print(a); print(b); }", "1 8");
    expect_out(&jx, "with_empty_obj", "let a=7; with ({}) { print(a); }", "7");
    expect_out(&jx, "with_fall_in_if", "let a=7; with ({b:2}) { if (a>5) { print(a); } }", "7");
    expect_out(&jx, "with_fall_loop", "let s=0; for (let i=0;i<3;i=i+1){ s=s+i; } with ({b:2}) { print(s); }", "3");
    // A `let` inside the body shadows the object's property for its block.
    expect_out(&jx, "with_shadow_block", "with ({a:1}) { { let a=3; print(a); } print(a); }", "3 1");
    expect_out(&jx, "with_shadow_for", "with ({i:5}) { for (let i=0;i<3;i=i+1) { print(i); } }", "0 1 2");
}

#[test]
fn with_writes_through_the_object() {
    let Some(jx) = binary() else { return };
    // JS `with` semantics: an assignment writes the object's property when the
    // object has that name.
    expect_out(&jx, "with_write", "with ({a:1}) { a=5; print(a); }", "5");
    expect_out(&jx, "with_write_var", "let o={a:1}; with (o) { a=5; } print(o.a);", "5");
    expect_out(&jx, "with_write_two", "let o={a:1,b:2}; with (o) { a=a+10; b=b*2; } print(o.a); print(o.b);", "11 4");
    expect_out(&jx, "with_compound", "with ({a:1}) { a+=5; print(a); }", "6");
    expect_out(&jx, "with_postfix", "with ({a:1}) { print(a++); print(a); }", "1 2");
    expect_out(&jx, "with_prefix", "with ({a:1}) { print(++a); }", "2");
    expect_out(&jx, "with_write_float", "let o={a:1}; with (o) { a=2.5; } print(o.a);", "2.5");
    expect_out(&jx, "with_swap", "with ({a:1,b:2}) { let t=a; a=b; b=t; print(a); print(b); }", "2 1");
    // A write through one `with` is visible through a later one over the same
    // object.
    expect_out(&jx, "with_write_two_withs", "let o={a:1}; with (o) { a=5; } with (o) { print(a); }", "5");
    // A `for` head assigning to a with-property writes the object.
    expect_out(&jx, "with_for_assign", "with ({a:1}) { for (a=0;a<3;a=a+1) { } print(a); }", "3");
}

#[test]
fn with_without_a_matching_field_is_compiled_as_plain_code() {
    let Some(jx) = binary() else { return };
    // The optimisation Readme 7.4 asks for: when no name in the block matches
    // a field, every lookup falls through at compile time and the block
    // compiles exactly as it would without the `with` — no scope machinery, no
    // guard. `--pins` reports 0 for these, which is the observable proof.
    expect_out(&jx, "with_opt_read", "let x=1; with ({y:2}) { print(x); }", "1");
    expect_out(&jx, "with_opt_write", "let x=1; with ({y:2}) { x=9; } print(x);", "9");
    expect_out(&jx, "with_opt_loop", "let s=0; for(let i=0;i<4;i=i+1){ s=s+i; } with ({y:2}) { print(s); }", "6");
    expect_out(&jx, "with_opt_call", "function f(n){ return n*2; } with ({y:2}) { print(f(21)); }", "42");
    expect_out(&jx, "with_opt_array", "let a=[1,2,3]; with ({y:2}) { print(a[0]+a[2]); }", "4");
    expect_out(&jx, "with_opt_while", "let x=5; with ({y:2}) { while (x>0) { x=x-1; } } print(x);", "0");
    // The proof: the pinned set is empty, so nothing was speculated.
    for (name, src) in [
        ("with_opt_pins", "let x=1; with ({y:2}) { print(x); }"),
        ("with_opt_pins2", "let x=1; with ({y:2}) { x=9; } print(x);"),
    ] {
        // Default run keeps stderr empty (node parity); `--pins` prints the
        // metric lines.
        let plain = run_jx(&jx, src);
        assert!(matches!(plain.outcome, Outcome::Ok), "{}: {}", name, plain.describe());
        assert_eq!(plain.stderr, "", "{}: default stderr must stay empty", name);
        let run = run_jx_with_pins(&jx, src, true);
        assert!(matches!(run.outcome, Outcome::Ok), "{}: {}", name, run.describe());
        assert!(
            run.stderr.contains("hot_path_pins = 0 (0)"),
            "{}: the no-match case must pin nothing, got stderr `{}`",
            name,
            run.stderr.trim()
        );
    }
    // The matching case *does* pin: one shape guard per field read.
    let run = run_jx_with_pins(&jx, "with ({a:1,b:2}) { print(a+b); }", true);
    assert!(matches!(run.outcome, Outcome::Ok), "with_pins: {}", run.describe());
    assert!(
        run.stderr.contains("hot_path_pins = 2 (2)"),
        "with_pins: two guarded field reads must pin two, got stderr `{}`",
        run.stderr.trim()
    );
}

#[test]
fn with_nested() {
    let Some(jx) = binary() else { return };
    // The innermost object declaring a name wins, exactly as the runtime scope
    // chain resolves one.
    expect_out(&jx, "with_nest_disjoint", "with ({a:1}) { with ({b:2}) { print(a+b); } }", "3");
    expect_out(&jx, "with_nest_inner_wins", "with ({a:1}) { with ({a:2}) { print(a); } }", "2");
    expect_out(&jx, "with_nest_three", "with ({a:1}) { with ({b:2}) { with ({c:3}) { print(a+b+c); } } }", "6");
    expect_out(&jx, "with_nest_shadow", "with ({a:1}) { with ({b:2}) { let a=3; print(a); } }", "3");
    expect_out(&jx, "with_nest_inner_obj", "with ({a:1}) { with ({x:a}) { print(x); } }", "1");
    expect_out(&jx, "with_nest_write", "let o={a:1}; with (o) { with ({b:2}) { a=5; } } print(o.a);", "5");
    expect_out(&jx, "with_nest_outer_after", "with ({a:1}) { with ({b:2}) { print(a); } print(a); }", "1 1");
    expect_out(&jx, "with_nest_outer_fall", "let a=100; with ({b:1}) { with ({c:2}) { print(a); } }", "100");
    expect_out(&jx, "with_nest_same_obj", "let o={a:1}; with (o) { with (o) { print(a); } }", "1");
    expect_out(&jx, "with_nest_deep", "with ({a:1}) { with ({a:2}) { with ({a:3}) { print(a); } } }", "3");
}

#[test]
fn with_over_a_variable_object() {
    let Some(jx) = binary() else { return };
    // A `let`-bound literal, an alias, a parameter and a call result all carry
    // their shape, so the guarded field access resolves against them.
    expect_out(&jx, "with_var_read", "let o={a:1}; with (o) { print(a); }", "1");
    expect_out(&jx, "with_var_write", "let o={a:1}; with (o) { a=2; } print(o.a);", "2");
    expect_out(&jx, "with_var_field", "let d={o:{a:7}}; with (d.o) { print(a); }", "7");
    expect_out(&jx, "with_var_elem", "let os=[{a:1},{a:2}]; with (os[1]) { print(a); }", "2");
    expect_out(&jx, "with_param_write", "function f(o){ with (o) { a=9; } } let o={a:1}; f(o); print(o.a);", "9");
    expect_out(&jx, "with_param_twice", "function f(o){ with (o) { print(a); } } f({a:1}); f({a:2});", "1 2");
    // A loop re-enters the same `with` with a different object each iteration.
    expect_out(&jx, "with_in_loop", "let s=0; for (let i=0;i<3;i=i+1) { with ({a:i}) { s=s+a; } } print(s);", "3");
    // A function body's `with` runs once per call.
    expect_out(&jx, "with_in_fn", "function g(){ with ({a:1}) { print(a); } } g(); g();", "1 1");
}

#[test]
fn with_control_flow_inside_the_body() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "with_if", "with ({a:1}) { if (a === 1) { print(11); } else { print(22); } }", "11");
    expect_out(&jx, "with_for", "with ({a:1}) { for (let i=0;i<3;i=i+1) { print(a+i); } }", "1 2 3");
    expect_out(&jx, "with_while", "with ({a:1}) { let s=0; for (let i=0;i<3;i=i+1){ s=s+a; } print(s); }", "3");
    expect_out(&jx, "with_switch", "with ({a:1}) { switch (a) { case 1: print(10); break; default: print(20); } }", "10");
    expect_out(&jx, "with_do", "with ({a:1}) { do { print(a); a=a-1; } while (a > 0); }", "1");
    expect_out(&jx, "with_ternary", "with ({a:5}) { print(a > 3 ? 1 : 0); }", "1");
    expect_out(&jx, "with_arith", "with ({a:2,b:3}) { print(a*b); print(a-b); }", "6 -1");
    expect_out(&jx, "with_cmp", "with ({a:1}) { print(a === 1); print(a !== 1); }", "true false");
    expect_out(&jx, "with_neg", "with ({a:1}) { print(-a); }", "-1");
    expect_out(&jx, "with_obj_field", "with ({a:1}) { let o={x:a}; print(o.x); o.x=5; print(o.x); }", "1 5");
    expect_out(&jx, "with_array", "with ({a:1}) { let arr=[a,a,a]; print(arr[0]+arr[1]+arr[2]); }", "3");
    expect_out(&jx, "with_method", "with ({f:function(){return 1;}}) { print(f()); }", "1");
    expect_out(&jx, "with_fn_no_field", "with ({a:1}) { function g(){ return 5; } print(g()+a); }", "6");
    expect_out(&jx, "with_break", "with ({a:1}) { for (;;) { break; } print(a); }", "1");
    expect_out(&jx, "with_return_after", "with ({a:1}) { print(a); } print(2);", "1 2");
}

#[test]
fn with_unsound_forms_are_clean_rejections() {
    let Some(jx) = binary() else { return };
    // A `with` over a value with no statically-known shape: the lookup is a
    // shape-guarded access, and a shape the compiler cannot name has no guard
    // to emit. A scalar or nullish receiver is the same case (node throws a
    // TypeError).
    for (i, src) in [
        "with (null) { print(a); }",
        "with (undefined) { print(a); }",
        "with (5) { print(a); }",
        "with (\"s\") { print(a); }",
        "with ([1,2]) { print(a); }",
        "with (true) { print(a); }",
        "let u; with (u) { print(a); }",
        "function f(o){ with (o) { print(a); } } f(5);",
        "function f(o){ with (o) { print(a); } } f(null);",
        // A union: no single field offset describes every member.
        "function f(o){ with (o) { print(a); } } f({a:1}); f({b:2});",
        // A call through a property whose value is not a function would jump
        // to that value as a code address.
        "with ({a:1}) { a(); }",
    ]
    .iter()
    .enumerate()
    {
        expect_err(&jx, &format!("with_reject_{}", i), src);
    }
    // `eval`/`Function` inside the body, nested functions closing over the
    // `with` scope and a class method reading through it now answer node's
    // values (the VM resolves the with-object dynamically).
    for (name, src, want) in [
        ("with_eval", "with ({a:1}) { print(eval(\"1+1\")); }", "2"),
        ("with_eval_name", "let a=100; with ({a:1}) { print(eval(\"a\")); }", "1"),
        ("with_function_ctor", "with ({a:1}) { let f=new Function(\"return 1\"); print(f()); }", "1"),
        ("with_nested_fn", "with ({a:1}) { function g(){ return a; } print(g()); }", "1"),
        ("with_nested_fn_expr", "with ({a:1}) { let f=function(){ return a; }; print(f()); }", "1"),
        ("with_arrow", "with ({a:1}) { let f=(x)=>x+a; print(f(10)); }", "11"),
        ("with_class_method", "with ({a:1}) { class C { m(){ return a; } } }", ""),
    ] {
        expect_out(&jx, name, src, want);
    }
    // Pre-existing field-access limitations the `with` path shares: a field's
    // static type is `JxValue` for every representation but a double, so
    // truthiness and `typeof` on one are the same clean rejection `o.a` gives.
    expect_err(&jx, "with_truthy", "with ({a:1}) { if (a) { print(1); } }");
    expect_err(&jx, "with_not", "with ({a:1}) { print(!a); }");
    expect_err(&jx, "with_typeof", "with ({a:1}) { print(typeof a); }");
    expect_err(&jx, "with_length", "with ({length:1}) { print(length); }");
}

// ---------------------------------------------------------------------------
// CallMethodConst — the `CallMethod` twin of `GetPropConst`: a non-computed
// string-literal method key is resolved once from the constant pool instead
// of through a per-execution `Str` register. Every value below was executed
// against node v22.23.3 on the identical source; the point of this suite is
// that the const-pool key path is indistinguishable from the dynamic one when
// it is reached through eval, the `Function` constructor and `with`, where
// the surrounding scope chain is spliced at runtime.
// ---------------------------------------------------------------------------

#[test]
fn call_method_const_through_eval_and_function() {
    let Some(jx) = binary() else { return };
    // Own method, prototype method, inherited method, getter-delivered
    // method, Proxy receiver and builtin receiver substitution — all reached
    // with a literal key from dynamically compiled code.
    expect_out(
        &jx,
        "cmc_eval_own_and_proto",
        "let o={tag:'own',m(){return this.tag;}}; \
         let base={tag:'proto',p(){return this.tag;}}; \
         let c=Object.create(base); \
         print(eval('o.m() + \\',\\' + c.p()'));",
        "own,proto",
    );
    expect_out(
        &jx,
        "cmc_function_ctor_methods",
        "let f=new Function(\"let a=[3,1,2]; a.push(4); \
         return a.length + '-' + Array.prototype.join.call(a,'-');\"); \
         print(f());",
        "4-3-1-2-4",
    );
    expect_out(
        &jx,
        "cmc_getter_delivered_method",
        "let o={}; \
         Object.defineProperty(o,'m',{get(){return function(x){return x*2;}},configurable:true}); \
         print(eval('o.m(21)'));",
        "42",
    );
    expect_out(
        &jx,
        "cmc_proxy_receiver",
        "let p=new Proxy({},{get(t,k,r){return function(){return 7;}}}); \
         print(eval('p.m()'));",
        "7",
    );
    expect_out(
        &jx,
        "cmc_with_object_fields",
        "let o={a:1,b:2,sum(){return this.a+this.b;}}; \
         with (o) { print(a+b); }",
        "3",
    );
    // A literal key inside a hot loop: the value must be node's, and the
    // module must not re-materialize the key per iteration.
    expect_out(
        &jx,
        "cmc_hot_loop",
        "let o={m(x){return x;}}; let s=0; \
         for (let i=0;i<5;i=i+1) { s=s+o.m(i); } print(s);",
        "10",
    );
    // A method whose key is a getter that THROWS: the exception must escape
    // the call site exactly as it does with the dynamic key.
    expect_out(
        &jx,
        "cmc_throwing_getter",
        "let o={}; \
         Object.defineProperty(o,'m',{get(){throw new Error('boom');},configurable:true}); \
         try { o.m(); } catch (e) { print('caught:' + e.message); }",
        "caught:boom",
    );
}

#[test]
fn dynamic_never_signals_or_hangs() {
    let Some(jx) = binary() else { return };
    // The whole dynamic surface, swept for signals and hangs. A clean exit is
    // fine even where the value is not constrained.
    let cases = [
        "print(eval(\"1+1\"));",
        "print(eval(\"let x=5; x*2\"));",
        "function g(){let x=5; return eval(\"x+1\");} print(g());",
        "const e=eval; print(e(\"2+3\"));",
        "let f=new Function(\"a\",\"b\",\"return a+b\"); print(f(2,3));",
        "let f=new Function(\"x\",\"return x*x\"); print(f(9));",
        "let x=5; print(eval(x));",
        "let a=[\"1+1\"]; print(eval(a[0]));",
        "let b=\"return 1\"; let f=new Function(b); print(f());",
        "with ({a:1}) { print(a); }",
        "with ({a:1}) { a=5; print(a); }",
        "let o={a:1,b:2}; with (o) { print(a+b); }",
        "with ({a:1}) { with ({b:2}) { print(a+b); } }",
        "with ({a:1}) { a(); }",
        "with ({a:1}) { print(eval(\"1+1\")); }",
        "with (null) { print(a); }",
        "let u; with (u) { print(a); }",
        "function f(o){ with (o) { print(a); } } f({a:1});",
        // `Proxy`/`Reflect` parse and reject at the lowering — swept here so a
        // future trap lowering that *runs* them is still checked for signals.
        "let p = new Proxy({}, {});",
        "let t={}; let h={}; let p = new Proxy(t,h);",
        "function f(){ return new Proxy({},{}); } print(f());",
        "let p = Proxy;",
        "print(Reflect.get({a:1},\"a\"));",
        "Reflect.ownKeys({a:1});",
        "let r = Reflect;",
        "print(eval(\"1\", \"2\"));",
        "let f=new Function(\"a\",\"b\",\"return a+b\"); let s=0; for(let i=0;i<3;i=i+1){ s=s+f(i,i); } print(s);",
    ];
    for (i, src) in cases.iter().enumerate() {
        expect_no_crash(&jx, &format!("sweep_{}", i), src);
    }
}

#[test]
fn dynamic_is_deterministic() {
    let Some(jx) = binary() else { return };
    // §4 rule 7: the same source produces byte-identical stdout every run.
    let cases = [
        "print(eval(\"1+1\"));",
        "print(eval(\"let x=5; x*2\"));",
        "function g(){let x=5; return eval(\"x+1\");} print(g());",
        "const e=eval; print(e(\"2+3\"));",
        "let f=new Function(\"a\",\"b\",\"return a+b\"); print(f(2,3)); print(f(10,20));",
        "let a=new Function(\"x\",\"return x*x\"); let b=new Function(\"x\",\"return x*x\"); print(a(3)); print(b(4));",
        // `with`: the rewrite introduces fresh AST nodes per pass, so a stale
        // memoised type would show up as a run-varying answer.
        "with ({a:1,b:2}) { print(a+b); }",
        "with ({a:1}) { a=5; print(a); }",
        "let o={a:1,b:2}; with (o) { a=5; } print(o.a);",
        "with ({a:1}) { with ({b:2}) { print(a+b); } }",
        "with ({a:1}) { with ({a:2}) { print(a); } }",
        "function f(o){ with (o) { print(a+b); } } f({a:1,b:2});",
        "let s=0; for (let i=0;i<3;i=i+1) { with ({a:i}) { s=s+a; } } print(s);",
    ];
    for (i, src) in cases.iter().enumerate() {
        let first = run_jx(&jx, src);
        for _ in 0..4 {
            let again = run_jx(&jx, src);
            assert_eq!(
                first.out(),
                again.out(),
                "determinism_{}: `{}` produced different output across runs",
                i,
                src.replace('\n', " ")
            );
        }
    }
}

#[test]
fn dynamic_kernel_checksums_unchanged() {
    let Some(jx) = binary() else { return };
    // The five kernel checksums must not move (hard constraint). Each port
    // prints its checksum; the value is node's.
    let kernels = [
        ("fib", "832040"),
        ("mandelbrot", "97350000"),
        ("spectral", "0"),
        ("fannkuch", "-29539"),
        ("nbody", "-5902"),
    ];
    for (name, want) in kernels {
        // The ports live in bench/jx relative to the crate root.
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("bench");
        path.push("jx");
        path.push(format!("{}.js", name));
        if !path.is_file() {
            // Not present in this checkout — skip rather than fail.
            println!("SKIP: {} port not found at {}", name, path.display());
            continue;
        }
        let run = spawn(&jx, &path);
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{}: kernel did not run cleanly: {}",
            name,
            run.describe()
        );
        assert_eq!(run.out(), want, "{}: checksum changed", name);
    }
}
