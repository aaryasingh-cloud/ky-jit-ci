//! Regression suite for the last three correctness gaps in the final audit
//! sweep (`tests/final_audit.rs`): a function returning an object literal
//! (`ob_ret`), an array literal whose elements have distinct shape ids
//! (`ar_of_objs`), and `typeof` on something the static type cannot resolve
//! (`mx_typeof`).
//!
//! ## `ob_ret`
//!
//! The shape for a returned literal is registered while the *callee* is
//! lowered, and the callee is lowered after the caller in the pending-function
//! queue — so at the time the caller is lowered the shape does not exist yet
//! and `field_offset_of` falls back to field 0. The boundary fixed point
//! re-lowers the whole program, so the second pass can see the shape, but only
//! because the shape registry and its id counter now survive the per-pass
//! reset: an id that meant one shape in pass 1 and another in pass 2 would make
//! the caller's `GuardShape` test a header word the callee no longer writes.
//!
//! ## `ar_of_objs`
//!
//! `lower_array` used to compute one common element shape, which two elements
//! with different field-name lists never share. It now records the shape of
//! *each* element, so a compile-time-constant index resolves to that element's
//! own shape; an index that is not constant needs the one shape every element
//! shares, and when they do not the program is rejected rather than reading
//! field 0. Elements that do share a layout share a shape id (see `ObjSig`),
//! which is what keeps a variable index working on `[{v:1},{v:2}]`.
//!
//! ## `mx_typeof`
//!
//! A bare `typeof` lowers to the name string its static type proves, so
//! `print(typeof 1)` writes `number` instead of the pointer in the register.
//! A type the boundary proofs have not settled is folded optimistically (as
//! `"number"`) so the probe pass can finish and learn it, and
//! `check_types_resolved` rejects the program once they have converged.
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
    /// `print(...)` output, lines joined by one space.
    Out(&'static str),
    /// A clean rejection: non-zero exit, no panic, no signal.
    Err,
}

impl Expect {
    fn describe(&self) -> String {
        match self {
            Expect::Out(s) => format!("output {:?}", s),
            Expect::Err => "a clean error".to_string(),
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
    exit_ok: bool,
}

fn run_jx(bin: &Path, src: &str, name: &str) -> Run {
    let dir = std::env::temp_dir();
    let js = dir.join(format!("jx_lastgaps_{}.js", sanitize(name)));
    let outp = dir.join(format!("jx_lastgaps_{}.out", sanitize(name)));
    let errp = dir.join(format!("jx_lastgaps_{}.err", sanitize(name)));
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
            return Run { signal: None, panicked: true, stdout: String::new(), exit_ok: false };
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
    let exit_ok = status.map(|s| s.success()).unwrap_or(false);
    Run { signal, panicked, stdout, exit_ok }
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
                Expect::Out(s) => run.exit_ok && got == s,
                Expect::Err => !run.exit_ok,
            }
        };
        if !ok {
            let why = if run.panicked {
                "compiler panicked".to_string()
            } else if let Some(sig) = run.signal {
                format!("killed by signal {}", sig)
            } else if matches!(c.expect, Expect::Err) {
                format!("exited 0 (printed {:?})", got)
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
// ob_ret — a function returning an object literal
// ---------------------------------------------------------------------------

#[test]
fn lastgaps_ob_ret() {
    with_binary("lastgaps_ob_ret", |bin| {
        run_group(
            "lastgaps_ob_ret",
            bin,
            &[
                Case { name: "two_fields", src: "function mk(){return {a:1,b:2};} let o=mk(); print(o.a); print(o.b);", expect: Expect::Out("1 2") },
                Case { name: "three_fields_last", src: "function mk(){return {x:1,y:2,z:3};} let o=mk(); print(o.z);", expect: Expect::Out("3") },
                Case { name: "nested_literal", src: "function mk(){return {a:{b:5}};} let o=mk(); print(o.a.b);", expect: Expect::Out("5") },
                Case { name: "through_a_callee", src: "function mk(){return {a:1};} function use(){let o=mk(); return o.a;} print(use());", expect: Expect::Out("1") },
                Case { name: "forward_reference", src: "let o = mk2(); function mk2(){return {p:1,q:2};} print(o.q);", expect: Expect::Out("2") },
                Case { name: "call_result_field", src: "function m1(){return {a:1,b:2};} print(m1().b); print(m1().a);", expect: Expect::Out("2 1") },
                Case { name: "two_callees_same_shape", src: "function m1(){return {a:1,b:2};} function m2(){return {a:3,b:4};} print(m1().b); print(m2().a);", expect: Expect::Out("2 3") },
                Case { name: "deep_chain", src: "function mk(){return {a:{b:{c:9}}};} print(mk().a.b.c);", expect: Expect::Out("9") },
                Case { name: "returned_then_local", src: "function mk(){return {p:1,q:2};} let o=mk(); let p={p:9,q:8}; print(o.q); print(p.p);", expect: Expect::Out("2 9") },
                // The pre-existing paths must keep working.
                Case { name: "keep_plain_object", src: "let o={a:1,b:2}; print(o.b);", expect: Expect::Out("2") },
                Case { name: "keep_param_object", src: "function f(x){return x.q;} let o={p:1,q:2}; print(f(o));", expect: Expect::Out("2") },
                Case { name: "keep_array_of_one", src: "let a=[{x:1,y:2}]; print(a[0].y);", expect: Expect::Out("2") },
                Case { name: "keep_nested_object", src: "let o={a:1,b:{c:2,d:3}}; print(o.b.d);", expect: Expect::Out("3") },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// ar_of_objs — an array literal whose elements have distinct shape ids
// ---------------------------------------------------------------------------

#[test]
fn lastgaps_ar_of_objs() {
    with_binary("lastgaps_ar_of_objs", |bin| {
        run_group(
            "lastgaps_ar_of_objs",
            bin,
            &[
                Case { name: "distinct_shapes", src: "let a=[{x:1},{y:2}]; print(a[0].x); print(a[1].y);", expect: Expect::Out("1 2") },
                Case { name: "same_shape", src: "let a=[{x:1},{x:2}]; print(a[0].x); print(a[1].x);", expect: Expect::Out("1 2") },
                Case { name: "same_shape_two_fields", src: "let a=[{x:1,y:2},{x:3,y:4}]; print(a[0].y); print(a[1].y);", expect: Expect::Out("2 4") },
                Case { name: "audit_case", src: "let a = [{x: 1, y: 2}, {x: 3, y: 4}]; print(a[0].x); print(a[0].y); print(a[1].x); print(a[1].y);", expect: Expect::Out("1 2 3 4") },
                Case { name: "nested_arrays", src: "let a=[[1,2],[3,4]]; print(a[1][0]);", expect: Expect::Out("3") },
                Case { name: "single_element", src: "let a=[{x:1}]; print(a[0].x);", expect: Expect::Out("1") },
                Case { name: "constant_folded_index", src: "let a=[{x:1},{y:2}]; let i=0; print(a[i].x);", expect: Expect::Out("1") },
                Case { name: "three_distinct", src: "let a=[{a:1},{b:2},{c:3}]; print(a[0].a); print(a[2].c);", expect: Expect::Out("1 3") },
                Case { name: "array_of_arrays_of_objects", src: "let a=[[{x:1}],[{y:2}]]; print(a[0][0].x); print(a[1][0].y);", expect: Expect::Out("1 2") },
                Case { name: "returned_array", src: "function mk(){return [{p:1},{q:2}];} let a=mk(); print(a[0].p); print(a[1].q);", expect: Expect::Out("1 2") },
                Case { name: "element_store", src: "let a=[{v:1},{v:2}]; a[0].v=10; print(a[0].v); print(a[1].v);", expect: Expect::Out("10 2") },
                Case { name: "variable_index_shared_layout", src: "let a=[{v:1},{v:2},{v:3}]; let s=0; for(let i=0;i<3;i=i+1){s=s+a[i].v;} print(s);", expect: Expect::Out("6") },
                Case { name: "variable_index_second_field", src: "function g(n){ let a=[{x:1,y:2},{x:3,y:4}]; return a[n].y; } print(g(1));", expect: Expect::Out("4") },
                Case { name: "variable_index_in_callee", src: "let a=[{x:1},{x:2}]; function f(k){return a[k].x;} print(f(1));", expect: Expect::Out("2") },
                Case { name: "variable_index_second_field_in_callee", src: "let a=[{x:1,y:2},{x:3,y:4}]; function f(k){return a[k].y;} print(f(1));", expect: Expect::Out("4") },
                Case { name: "aliased_binding", src: "let a=[{x:1}]; let b=a; print(b[0].x);", expect: Expect::Out("1") },
                Case { name: "aliased_uniform", src: "let a=[{v:1},{v:2}]; let b=a; print(b[1].v);", expect: Expect::Out("2") },
                // A variable index over elements with *different* layouts
                // resolves per element: node reads `x` off the first and
                // `undefined` off the second, never field 0 of the wrong shape.
                Case { name: "variable_index_distinct", src: "let a=[{x:1},{y:2}]; function f(k){return a[k].x;} print(f(0));", expect: Expect::Out("1") },
                Case { name: "loop_index_distinct", src: "let a=[{x:1},{y:2}]; for (let i=0;i<2;i=i+1) { print(a[i].x); }", expect: Expect::Out("1 undefined") },
                // The pre-existing paths must keep working.
                Case { name: "keep_uniform", src: "let a=[{x:1,y:2}]; print(a[0].y);", expect: Expect::Out("2") },
                Case { name: "keep_ints", src: "let a=[1,2,3]; print(a[0]+a[1]+a[2]);", expect: Expect::Out("6") },
                Case { name: "keep_mixed", src: "let a=[1,2.5,3]; print(a[0]+0.5);", expect: Expect::Out("1.5") },
                Case { name: "keep_store", src: "let a=[1,2,3]; a[1]=2.5; print(a[0]); print(a[1]); print(a[2]);", expect: Expect::Out("1 2.5 3") },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// mx_typeof — `typeof` on something the static type cannot resolve
// ---------------------------------------------------------------------------

#[test]
fn lastgaps_mx_typeof() {
    with_binary("lastgaps_mx_typeof", |bin| {
        run_group(
            "lastgaps_mx_typeof",
            bin,
            &[
                // The audit case: a bare `typeof` prints its name.
                Case { name: "audit_case", src: "print(typeof 1);", expect: Expect::Out("number") },
                Case { name: "bare_int", src: "let x=5; print(typeof x);", expect: Expect::Out("number") },
                Case { name: "bare_float", src: "print(typeof 1.5);", expect: Expect::Out("number") },
                Case { name: "bare_string", src: "print(typeof \"s\");", expect: Expect::Out("string") },
                Case { name: "bare_boolean", src: "print(typeof true);", expect: Expect::Out("boolean") },
                Case { name: "bare_undefined", src: "print(typeof undefined);", expect: Expect::Out("undefined") },
                Case { name: "bare_null", src: "print(typeof null);", expect: Expect::Out("object") },
                Case { name: "bare_function", src: "function f(){return 1;} print(typeof f);", expect: Expect::Out("function") },
                Case { name: "bare_array", src: "let a=[1,2]; print(typeof a);", expect: Expect::Out("object") },
                Case { name: "bare_object", src: "let o={x:1}; print(typeof o);", expect: Expect::Out("object") },
                Case { name: "bare_stored", src: "let t = typeof 1; print(t);", expect: Expect::Out("number") },
                // The folded comparisons must keep working.
                Case { name: "cmp_int", src: "function g(v){return typeof v === \"number\";} print(g(5)); print(g(7));", expect: Expect::Out("true true") },
                Case { name: "cmp_float", src: "function g(v){return typeof v === \"number\";} print(g(1.5));", expect: Expect::Out("true") },
                Case { name: "cmp_var", src: "let x=5; print(typeof x === \"number\");", expect: Expect::Out("true") },
                Case { name: "cmp_literal", src: "print(typeof 5 === \"number\");", expect: Expect::Out("true") },
                Case { name: "cmp_string", src: "print(typeof \"s\" === \"string\");", expect: Expect::Out("true") },
                Case { name: "cmp_function", src: "function f(){return 1;} print(typeof f === \"function\");", expect: Expect::Out("true") },
                Case { name: "cmp_array", src: "let a=[1,2]; print(typeof a === \"object\");", expect: Expect::Out("true") },
                Case { name: "cmp_object", src: "let o={x:1}; print(typeof o === \"object\");", expect: Expect::Out("true") },
                Case { name: "cmp_boolean", src: "print(typeof true === \"boolean\");", expect: Expect::Out("true") },
                // `typeof` of a parameter is settled per call, so the two call
                // sites disagreeing on int vs string each answer node's value.
                Case { name: "mixed_call_sites", src: "function g(v){return typeof v === \"number\";} print(g(5)); print(g(\"s\"));", expect: Expect::Out("true false") },
                // A field load's type is read at runtime.
                Case { name: "field_load", src: "let o={x:1}; print(typeof o.x);", expect: Expect::Out("number") },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Out of scope: these must keep erroring cleanly, never answer wrongly.
// ---------------------------------------------------------------------------

#[test]
fn lastgaps_out_of_scope_clean_errors() {
    with_binary("lastgaps_out_of_scope_clean_errors", |bin| {
        run_group(
            "lastgaps_out_of_scope_clean_errors",
            bin,
            &[
                Case { name: "math", src: "print(Math.abs(-5));", expect: Expect::Out("5") },
                Case { name: "class", src: "class C { m() { return 1; } } print(new C().m());", expect: Expect::Out("1") },
                Case { name: "this", src: "let o = {v: 5, m: function () { return this.v; } }; print(o.m());", expect: Expect::Out("5") },
                // Arrays grow now (2026-10-22): both used to be `Expect::Err`
                // and now agree with node. Pinned at length by
                // `tests/arraygrow.rs` and `tests/bounds.rs`.
                Case { name: "array_growth", src: "let a = []; for (let i = 0; i < 3; i = i + 1) { a[i] = i; } print(a.length);", expect: Expect::Out("3") },
                Case { name: "push", src: "let a=[1]; a.push(2); print(a.length);", expect: Expect::Out("2") },
                Case { name: "switch_on_string", src: "let s=\"a\"; switch(s){case \"a\": print(1); break; default: print(2);}", expect: Expect::Out("1") },
            ],
        );
    });
}
