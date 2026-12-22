//! Regression suite for object property access shape propagation.
//!
//! Pins the fix for the "#1 CRITICAL" bug: a property load on anything but a
//! bare variable read field 0, because `lower_expr_typed`'s `Expr::Member` arm
//! returned `shape: None`, so `field_offset_of(None, name)` fell back to
//! offset 8. The load side now carries the receiver's shape exactly as the
//! store side (`lower_assign`) always did:
//!
//!   * a binding whose *type* is `ShapeObject` but whose shape slot is unset
//!     (a parameter typed by its call sites, a call result) — shape from type;
//!   * a non-computed member `o.b` — the inner object's shape, tracked per
//!     field on the synthesised shape;
//!   * a computed member `a[i]` on an array of objects — the element shape.
//!
//! Every expected value is the `node` (V8) answer. The real `jx` binary is
//! driven through `std::process::Command` with a hard wall-clock budget; a
//! program killed by a signal (SIGILL from a failed `GuardShape`, SIGSEGV from
//! dereferencing a mis-loaded field) always fails. A missing binary skips.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, Debug)]
enum Expect {
    /// A top-level `return` value printed as an integer.
    Value(i64),
    /// `print(...)` output, lines joined by one space.
    Out(&'static str),
}

impl Expect {
    fn describe(&self) -> String {
        match self {
            Expect::Value(v) => format!("integer {}", v),
            Expect::Out(s) => format!("output {:?}", s),
        }
    }
}

struct Case {
    name: &'static str,
    src: &'static str,
    expect: Expect,
}

fn find_binary() -> Option<PathBuf> {
    let names = ["jx", "jx.exe"];
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            dirs.push(PathBuf::from(&dir).join("debug"));
            dirs.push(PathBuf::from(dir));
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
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

struct Run {
    signal: Option<i32>,
    panicked: bool,
    stdout: String,
}

fn run_jx(bin: &Path, src: &str, name: &str) -> Run {
    let dir = std::env::temp_dir();
    let js = dir.join(format!("jx_objshape_{}.js", sanitize(name)));
    let outp = dir.join(format!("jx_objshape_{}.out", sanitize(name)));
    let errp = dir.join(format!("jx_objshape_{}.err", sanitize(name)));
    let _ = fs::write(&js, src);

    let child = Command::new(bin)
        .arg(&js)
        .stdout(Stdio::from(fs::File::create(&outp).unwrap()))
        .stderr(Stdio::from(fs::File::create(&errp).unwrap()))
        .spawn();

    let mut child = match child {
        Ok(c) => c,
        Err(_) => {
            let _ = fs::remove_file(&js);
            let _ = fs::remove_file(&outp);
            let _ = fs::remove_file(&errp);
            return Run { signal: None, panicked: true, stdout: String::new() };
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
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let stdout = fs::read_to_string(&outp).unwrap_or_default();
    let stderr = fs::read_to_string(&errp).unwrap_or_default();
    let _ = fs::remove_file(&js);
    let _ = fs::remove_file(&outp);
    let _ = fs::remove_file(&errp);

    let panicked = stderr.lines().any(|l| {
        let l = l.trim();
        l.contains("panicked") || l.contains("fatal runtime error")
    });
    let signal = {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            status.and_then(|s| s.signal())
        }
        #[cfg(not(unix))]
        {
            let _ = status;
            None::<i32>
        }
    };
    Run { signal, panicked, stdout }
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn normalize(s: &str) -> String {
    s.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn run_group(group: &str, bin: &Path, cases: &[Case]) {
    let mut failures: Vec<String> = Vec::new();
    for c in cases {
        let run = run_jx(bin, c.src, c.name);
        let got = normalize(&run.stdout);
        let ok = if run.panicked {
            false
        } else if run.signal.is_some() {
            false
        } else {
            match c.expect {
                Expect::Value(v) => got == v.to_string(),
                Expect::Out(s) => got == s,
            }
        };
        if !ok {
            let why = if run.panicked {
                "compiler panicked".to_string()
            } else if let Some(sig) = run.signal {
                format!("killed by signal {}", sig)
            } else {
                format!("stdout {:?}", got)
            };
            failures.push(format!(
                "[{}] {} — expected {}, {}",
                group,
                c.name,
                c.expect.describe(),
                why
            ));
        }
    }
    if !failures.is_empty() {
        panic!(
            "group `{}`: {}/{} FAILED\n{}",
            group,
            failures.len(),
            cases.len(),
            failures.join("\n")
        );
    }
}

fn with_binary<F: FnOnce(&Path)>(group: &str, f: F) {
    match find_binary() {
        Some(bin) => f(&bin),
        None => eprintln!("SKIP: jx binary not found (group `{}`)", group),
    }
}

// ---------------------------------------------------------------------------
// The required cases from the bug brief.
// ---------------------------------------------------------------------------

#[test]
fn objshape_load_required() {
    with_binary("objshape_load_required", |bin| {
        run_group(
            "objshape_load_required",
            bin,
            &[
                Case { name: "bare_var_two_fields", src: "let o={p:1,q:2}; print(o.p); print(o.q);", expect: Expect::Out("1 2") },
                Case { name: "param_field", src: "function f(x){return x.q;} let o={p:1,q:2}; print(f(o));", expect: Expect::Out("2") },
                Case { name: "array_elem_fields", src: "let a=[{x:1,y:2}]; print(a[0].x); print(a[0].y);", expect: Expect::Out("1 2") },
                Case { name: "nested_two_fields", src: "let o={a:1,b:{c:2,d:3}}; print(o.b.c); print(o.b.d);", expect: Expect::Out("2 3") },
                Case { name: "nested_store_then_load", src: "let o={a:1,b:{c:2,d:3}}; o.b.d = 50; print(o.b.d);", expect: Expect::Out("50") },
                Case { name: "nested_three_deep", src: "let o={a:1,b:{c:2,d:{e:3,f:4}}}; print(o.b.d.e); print(o.b.d.f);", expect: Expect::Out("3 4") },
                Case { name: "last_field", src: "let o={x:1,y:2,z:3,w:4}; print(o.w);", expect: Expect::Out("4") },
                Case { name: "object_literal_arg", src: "function f(o){return o.y;} print(f({x:1,y:2}));", expect: Expect::Out("2") },
                Case { name: "aliased_binding", src: "let o={a:1}; let g=o; print(g.a);", expect: Expect::Out("1") },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// The original repros, including the SIGSEGV case (`o.b.d.e` used to crash:
// it read field 0 of the inner object, got the integer 2, and dereferenced
// it as a pointer).
// ---------------------------------------------------------------------------

#[test]
fn objshape_load_repros() {
    with_binary("objshape_load_repros", |bin| {
        run_group(
            "objshape_load_repros",
            bin,
            &[
                Case { name: "repro_param_q", src: "let o = {p: 1, q: 2}; function f(x) { return x.q; } print(f(o)); print(o.p);", expect: Expect::Out("2 1") },
                Case { name: "repro_array_y", src: "let a = [{x:1, y:2}]; print(a[0].y);", expect: Expect::Out("2") },
                Case { name: "repro_nested_d", src: "let o = {a:1, b:{c:2, d:3}}; print(o.b.d);", expect: Expect::Out("3") },
                Case { name: "repro_three_deep_e_sigsegv", src: "let o = {a:1, b:{c:2, d:{e:3, f:4}}}; print(o.b.d.e);", expect: Expect::Out("3") },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Cases pinned by existing tests — these must keep working.
// ---------------------------------------------------------------------------

#[test]
fn objshape_load_pinned() {
    with_binary("objshape_load_pinned", |bin| {
        run_group(
            "objshape_load_pinned",
            bin,
            &[
                // A top-level `return` is an early error in node v22, so these
                // read the same fields through `print` — the coverage is the
                // shape propagation, not the return form.
                Case { name: "store_then_read_other", src: "let o={a:1,b:2,c:3}; o.b=20; print(o.a);", expect: Expect::Out("1") },
                Case { name: "one_field_nested", src: "let o={a:{b:7}}; print(o.a.b);", expect: Expect::Out("7") },
                Case { name: "two_field_nested", src: "let o={a:{b:{c:5}}}; print(o.a.b.c);", expect: Expect::Out("5") },
                Case { name: "arith_over_fields", src: "let o={x:1,y:2}; print(o.x*10+o.y);", expect: Expect::Out("12") },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Extra shapes around the fix: inner object held in a variable, field order
// where the object field is not last, and a chained store through a nested
// member.
// ---------------------------------------------------------------------------

#[test]
fn objshape_load_extra() {
    with_binary("objshape_load_extra", |bin| {
        run_group(
            "objshape_load_extra",
            bin,
            &[
                Case { name: "inner_in_var", src: "let inner={c:2,d:3}; let o={a:1,b:inner}; print(o.b.c); print(o.b.d); print(o.a);", expect: Expect::Out("2 3 1") },
                Case { name: "object_field_first", src: "let o={b:{c:2,d:3},a:1}; print(o.b.c); print(o.b.d); print(o.a);", expect: Expect::Out("2 3 1") },
                Case { name: "two_inner_objects", src: "let o={x:{p:1,q:2},y:{r:3,s:4}}; print(o.x.p); print(o.x.q); print(o.y.r); print(o.y.s);", expect: Expect::Out("1 2 3 4") },
                Case { name: "param_three_fields", src: "let o={p:1,q:2,r:3}; function f(x){return x.p + x.q + x.r;} print(f(o));", expect: Expect::Out("6") },
                Case { name: "nested_store_chain", src: "let o={a:1,b:{c:2,d:{e:3,f:4}}}; o.b.d.e=99; print(o.b.d.e); print(o.b.d.f);", expect: Expect::Out("99 4") },
                Case { name: "array_elem_nested", src: "let a=[{x:1,y:{z:9}}]; print(a[0].x); print(a[0].y.z);", expect: Expect::Out("1 9") },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Escape analysis + scalar replacement (SROA) over PC-SSA.
//
// The first group is the *promotable* half: objects that provably never leave
// the frame, which SROA breaks into registers. The allocation is gone, so any
// mistake in the field bookkeeping shows up as a wrong value or a crash — not
// as a missed optimization.
//
// The second group is the adversarial half: every one of these hands the
// pointer somewhere the analysis cannot follow, and the only acceptable
// outcome is that the real allocation survives. A pass that promotes any of
// them is unsound.
// ---------------------------------------------------------------------------

#[test]
fn objshape_sroa_promoted() {
    with_binary("objshape_sroa_promoted", |bin| {
        run_group(
            "objshape_sroa_promoted",
            bin,
            &[
                Case { name: "local_two_fields", src: "let o={a:1,b:2}; print(o.a); print(o.b);", expect: Expect::Out("1 2") },
                Case { name: "local_four_fields", src: "let o={a:1,b:2,c:3,d:4}; print(o.d); print(o.a);", expect: Expect::Out("4 1") },
                Case { name: "local_write_then_read", src: "let o={a:1,b:2}; o.a=100; print(o.a); print(o.b);", expect: Expect::Out("100 2") },
                Case { name: "local_swap", src: "let o={a:1,b:2}; let t=o.a; o.a=o.b; o.b=t; print(o.a); print(o.b);", expect: Expect::Out("2 1") },
                Case { name: "local_arith_over_fields", src: "let o={x:1,y:2,z:3}; print(o.x*10+o.y+o.z);", expect: Expect::Out("15") },
                Case { name: "local_in_loop", src: "let s=0; for (let i=0;i<5;i=i+1) { let o={a:i,b:i*2}; s=s+o.a+o.b; } print(s);", expect: Expect::Out("30") },
                Case { name: "local_in_callee", src: "function mk(i){ let o={v:i}; return o.v; } let s=0; for (let i=0;i<4;i=i+1) { s=s+mk(i); } print(s);", expect: Expect::Out("6") },
                Case { name: "local_nested_inner", src: "let o={a:1,b:{c:2,d:3}}; print(o.b.c); print(o.b.d); print(o.a);", expect: Expect::Out("2 3 1") },
                Case { name: "local_after_call", src: "let o={a:1,b:2}; function touch(){return 0;} touch(); print(o.a+o.b);", expect: Expect::Out("3") },
                Case { name: "local_unwritten_field", src: "let o={a:1,b:2}; print(o.c);", expect: Expect::Out("undefined") },
            ],
        );
    });
}

#[test]
fn objshape_sroa_escaping() {
    with_binary("objshape_sroa_escaping", |bin| {
        run_group(
            "objshape_sroa_escaping",
            bin,
            &[
                // Escapes by return: the caller sees the object.
                Case { name: "escape_return", src: "function mk(){ return {p:1,q:2}; } let o=mk(); print(o.p); print(o.q);", expect: Expect::Out("1 2") },
                // Escapes by store into another object.
                Case { name: "escape_store", src: "let inner={c:2}; let o={a:1,b:inner}; print(o.b.c); print(o.a);", expect: Expect::Out("2 1") },
                // Escapes by capture: the callee may retain it.
                Case { name: "escape_call", src: "let o={p:1,q:2}; function f(x){return x.q;} print(f(o)); print(o.p);", expect: Expect::Out("2 1") },
                // Escapes by throw: the handler is outside the frame.
                Case { name: "escape_throw", src: "try { let o={m:1}; throw o; } catch (e) { print(e.m); }", expect: Expect::Out("1") },
                // Escapes by identity observation.
                Case { name: "escape_identity", src: "let o={a:1}; let p={a:1}; print(o===o); print(o===p);", expect: Expect::Out("true false") },
                // Escapes by closure capture.
                Case { name: "escape_closure", src: "let o={a:1}; let f=function(){ return o.a; }; print(f());", expect: Expect::Out("1") },
                // Escapes by self-reference.
                Case { name: "escape_selfref", src: "let o={a:1}; o.self=o; print(o.self.a);", expect: Expect::Out("1") },
                // A getter is user code: the read is not effect-free.
                Case { name: "escape_getter", src: "let o={get a(){ return 42; }}; print(o.a);", expect: Expect::Out("42") },
                // Five fields: no escape, but too many to carry in registers.
                Case { name: "too_many_fields", src: "let o={a:1,b:2,c:3,d:4,e:5}; print(o.a+o.e);", expect: Expect::Out("6") },
                // A dynamic key means the offsets no longer name the fields.
                Case { name: "dynamic_key", src: "let o={a:1,b:2}; let k='b'; print(o[k]);", expect: Expect::Out("2") },
                // Deletion changes the shape under the analysis.
                Case { name: "delete_field", src: "let o={a:1,b:2}; delete o.b; print(o.a); print(o.b);", expect: Expect::Out("1 undefined") },
            ],
        );
    });
}
