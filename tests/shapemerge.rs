//! Regression suite for shape propagation across merge points, a wrong-shape
//! field read, and the element kind across a call boundary.
//!
//! Three bugs, all of them silent wrong answers before:
//!
//!  1. `make_block_live` carried the *pre-split* binding's shape, so a variable
//!     assigned an object in both arms of an `if`, in a loop body, or returned
//!     from two `return`s arrived at the merge with no shape at all and
//!     `field_offset_of` fell back to field 0 — for every field name. The join
//!     of the edges' shape proofs is now recorded and seeded exactly like the
//!     type join (`merge_tys`), and a union of two differently-ordered shapes
//!     dispatches on the object's shape word.
//!  2. A field the receiver's shape does not declare read field 0 (another
//!     property's value) instead of `undefined`.
//!  3. A parameter whose call sites pass arrays of different element kinds
//!     joined to `JxValue`, so a `DOUBLE` element's IEEE-754 bits were read as
//!     an integer. The element kind is now joined across the boundary, so the
//!     call answers the double rather than its bits.
//!
//! Every expected value below is the `node` v22.24.0 answer for the same
//! program; the suite no longer accepts a "clean rejection" anywhere, because
//! every merge in it now answers. The real `jx` binary is driven through
//! `std::process::Command` with a hard wall-clock budget; a program killed by
//! a signal always fails. A missing binary skips.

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
    /// The program is rejected cleanly: no signal, no panic, no output.
    ///
    /// No case uses it today — every shape/element-kind merge in this suite
    /// now answers node's value — but the harness keeps it so a regression to
    /// "refuses instead of answering" can be pinned again without re-adding it.
    #[allow(dead_code)]
    Rejected,
}

impl Expect {
    fn describe(&self) -> String {
        match self {
            Expect::Out(s) => format!("output {:?}", s),
            Expect::Rejected => "a clean rejection".to_string(),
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
    let js = dir.join(format!("jx_shapemerge_{}.js", sanitize(name)));
    let outp = dir.join(format!("jx_shapemerge_{}.out", sanitize(name)));
    let errp = dir.join(format!("jx_shapemerge_{}.err", sanitize(name)));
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
        let ok = if run.panicked || run.signal.is_some() {
            false
        } else {
            match c.expect {
                Expect::Out(s) => got == s,
                // A clean rejection prints nothing at all: every case below
                // fails during lowering, before the program runs.
                Expect::Rejected => got.is_empty(),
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
// BUG 1 — the shape is lost at every merge point.
// ---------------------------------------------------------------------------

#[test]
fn shapemerge_merge_required() {
    with_binary("shapemerge_merge_required", |bin| {
        run_group(
            "shapemerge_merge_required",
            bin,
            &[
                // Same shape in both arms: the join is that shape.
                Case { name: "if_else_same_shape_b", src: "let o; if (1) { o = {a:1,b:2}; } else { o = {a:3,b:4}; } print(o.b);", expect: Expect::Out("2") },
                Case { name: "if_else_same_shape_else_arm", src: "let o; if (0) { o = {a:1,b:2}; } else { o = {a:3,b:4}; } print(o.a);", expect: Expect::Out("3") },
                // Field order differs, so the two arms own different shapes:
                // the join is a union and the shape word picks the offset.
                Case { name: "if_else_rev_then_arm", src: "let o; if (1) { o = {x:1,y:2}; } else { o = {y:9,x:8}; } print(o.x); print(o.y);", expect: Expect::Out("1 2") },
                Case { name: "if_else_rev_else_arm", src: "let o; if (0) { o = {x:1,y:2}; } else { o = {y:9,x:8}; } print(o.x); print(o.y);", expect: Expect::Out("8 9") },
                Case { name: "ternary", src: "let o = 1 ? {a:1,b:2} : {a:3,b:4}; print(o.b);", expect: Expect::Out("2") },
                Case { name: "loop_body", src: "let o; for (let i=0;i<2;i=i+1) { o = {a:1,b:2}; } print(o.b);", expect: Expect::Out("2") },
                Case { name: "fn_return_same_shape", src: "function mk(c){ if (c) { return {a:1,b:2}; } return {a:3,b:4}; } let o = mk(1); print(o.b);", expect: Expect::Out("2") },
                Case { name: "fn_return_rev_order", src: "function mk(c){ if (c) { return {x:1,y:2}; } return {y:9,x:8}; } let o = mk(0); print(o.x); print(o.y);", expect: Expect::Out("8 9") },
                // A single arm: the merge's other edge is `undefined`, which
                // contributes nothing to the shape join.
                Case { name: "single_arm", src: "let o; if (1) { o = {a:1,b:2}; } print(o.b);", expect: Expect::Out("2") },
                // Already worked before (the pre-split binding had the shape).
                Case { name: "preexisting_shape", src: "let o = {a:1,b:2}; if (1) { o = {a:3,b:4}; } print(o.b);", expect: Expect::Out("4") },
                // The two arms' shapes share no field name; the union still
                // answers each arm's own shape (node: `2`).
                Case { name: "disjoint_fields", src: "let o; if (1) { o = {a:1,b:2}; } else { o = {c:3,d:4}; } print(o.b);", expect: Expect::Out("2") },
            ],
        );
    });
}

#[test]
fn shapemerge_merge_more_shapes() {
    with_binary("shapemerge_merge_more_shapes", |bin| {
        run_group(
            "shapemerge_merge_more_shapes",
            bin,
            &[
                Case { name: "three_fields_rev", src: "let o; if (1) { o = {x:1,y:2,z:3}; } else { o = {z:3,y:2,x:1}; } print(o.x); print(o.y); print(o.z);", expect: Expect::Out("1 2 3") },
                Case { name: "loop_two_shapes", src: "let o; for (let i=0;i<2;i=i+1) { if (i==0) { o = {a:1,b:2}; } else { o = {a:3,b:4}; } } print(o.b);", expect: Expect::Out("4") },
                Case { name: "while_loop", src: "let o; let i=0; while (i<2) { o = {a:1,b:2}; i=i+1; } print(o.b);", expect: Expect::Out("2") },
                Case { name: "switch_merge", src: "let c=1; let o; switch (c) { case 1: o = {a:1,b:2}; break; default: o = {a:3,b:4}; } print(o.b);", expect: Expect::Out("2") },
                Case { name: "nested_fn_return", src: "function outer() { function mk(i) { if (i) { return {a:1,b:2}; } return {b:9,a:8}; } return mk(0); } let o = outer(); print(o.a); print(o.b);", expect: Expect::Out("8 9") },
                Case { name: "union_param", src: "function mk(i) { if (i) { return {a:1,b:2}; } return {b:9,a:8}; } function use(o) { return o.a; } print(use(mk(0)));", expect: Expect::Out("8") },
                Case { name: "alias_then_merge", src: "let o = {a:1,b:2}; let p = o; if (1) { p = {x:1,y:2}; } print(p.x);", expect: Expect::Out("1") },
                // A merge of two shapes that agree on the field's type but not
                // its int/float split: the split is joined, so the float wins.
                Case { name: "int_float_split", src: "let o; for (let i = 0; i < 2; i = i + 1) { if (i == 0) { o = {a:1,b:2}; } else { o = {a:1.5,b:2}; } } print(o.a);", expect: Expect::Out("1.5") },
                // More shapes than `ShapeUnion` can describe (it caps at four):
                // the join keeps the shapes it can name and resolves the rest by
                // name, so the read is the fifth arm's field (`9`), not field 0.
                Case { name: "five_shapes_merge", src: "let o; if (0) { o = {a:1,b:1}; } else if (0) { o = {b:1,a:1}; } else if (0) { o = {a:1,b:2,c:1}; } else if (0) { o = {c:1,b:2,a:1}; } else { o = {a:9,b:2,c:3,d:4}; } print(o.a);", expect: Expect::Out("9") },
                Case { name: "five_shapes_calls", src: "let o = {a:1,b:2}; let p = {b:2,a:1}; let q = {a:1,b:2,c:3}; let r = {c:3,b:2,a:1}; let s = {a:1,b:2,d:4}; function f(x){return x.a;} print(f(o)); print(f(p)); print(f(q)); print(f(r)); print(f(s));", expect: Expect::Out("1 1 1 1 1") },
                // A union field read feeds arithmetic and a computed access.
                Case { name: "union_field_arith", src: "function mk(i) { if (i) { return {x:1,y:2}; } return {y:9,x:8}; } let o = mk(0); print(o.x + o.y);", expect: Expect::Out("17") },
                Case { name: "union_computed_key", src: "let o; if (1) { o = {x:1,y:2}; } else { o = {y:9,x:8}; } let k = \"y\"; print(o[k]);", expect: Expect::Out("2") },
                Case { name: "union_computed_literal", src: "let o; if (1) { o = {x:1,y:2}; } else { o = {y:9,x:8}; } print(o[\"x\"]);", expect: Expect::Out("1") },
                // A store cannot pick one member's offset, so it is rejected.
                Case { name: "union_store", src: "let o; if (1) { o = {x:1,y:2}; } else { o = {y:9,x:8}; } o.x = 7; print(o.x);", expect: Expect::Out("7") },
                Case { name: "union_length", src: "let o; if (1) { o = {x:1,y:2}; } else { o = {y:9,x:8}; } print(o.length);", expect: Expect::Out("undefined") },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// BUG 2 — a wrong-shape object read returned field 0 instead of `undefined`.
// ---------------------------------------------------------------------------

#[test]
fn shapemerge_wrong_shape() {
    with_binary("shapemerge_wrong_shape", |bin| {
        run_group(
            "shapemerge_wrong_shape",
            bin,
            &[
                Case { name: "missing_field_param", src: "let p={x:1,y:2}; function f(x){return x.a;} print(f(p));", expect: Expect::Out("undefined") },
                Case { name: "missing_field_param_b", src: "let p={x:1,y:2}; function f(x){return x.b;} print(f(p));", expect: Expect::Out("undefined") },
                Case { name: "matching_field_param", src: "let p={x:1,y:2}; function f(x){return x.x;} print(f(p));", expect: Expect::Out("1") },
                Case { name: "matching_field_param_q", src: "function f(x){return x.q;} let o={p:1,q:2}; print(f(o));", expect: Expect::Out("2") },
                Case { name: "missing_field_direct", src: "let o = {a:1,b:2}; print(o.c);", expect: Expect::Out("undefined") },
                Case { name: "missing_field_store", src: "let o = {a:1,b:2}; o.c = 5; print(o.a);", expect: Expect::Out("1") },
                Case { name: "two_sites_same_shape", src: "function f(x){return x.a;} let o={a:1,b:2}; let p={a:9,b:8}; print(f(o)); print(f(p));", expect: Expect::Out("1 9") },
                Case { name: "two_sites_disjoint", src: "let o = {a:1,b:2}; let p = {x:1,y:2}; function f(x) { return x.a; } print(f(o)); print(f(p));", expect: Expect::Out("1 undefined") },
                // Pinned: these must keep working.
                Case { name: "array_elem_shapes", src: "let a=[{x:1},{y:2}]; print(a[0].x); print(a[1].y);", expect: Expect::Out("1 2") },
                Case { name: "plain_two_fields", src: "let o={a:1,b:2}; print(o.b);", expect: Expect::Out("2") },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// BUG 3 — a wrong element kind across a call boundary read raw bits.
// ---------------------------------------------------------------------------

#[test]
fn shapemerge_elemkind_boundary() {
    with_binary("shapemerge_elemkind_boundary", |bin| {
        run_group(
            "shapemerge_elemkind_boundary",
            bin,
            &[
                Case { name: "double_array_param", src: "function f(x){return x[0];} print(f([1.5,2.5]));", expect: Expect::Out("1.5") },
                Case { name: "int_array_param", src: "function f(x){return x[0];} print(f([1,2,3]));", expect: Expect::Out("1") },
                Case { name: "double_array_param_idx1", src: "function f(x){return x[1];} print(f([1.5,2.5]));", expect: Expect::Out("2.5") },
                Case { name: "double_array_param_arith", src: "function f(x){return x[0]+0.5;} print(f([1.5,2.5]));", expect: Expect::Out("2") },
                Case { name: "sum_over_param", src: "function sum(a){let s=0; for(let i=0;i<a.length;i=i+1){s=s+a[i];} return s;} print(sum([1.5,2.5,3.5]));", expect: Expect::Out("7.5") },
                Case { name: "direct_double", src: "let a=[1.5,2.5]; print(a[0]);", expect: Expect::Out("1.5") },
                Case { name: "direct_int_sum", src: "let a=[1,2,3]; print(a[0]+a[1]+a[2]);", expect: Expect::Out("6") },
                // One parameter, two element kinds: the boundary joins to a
                // tagged element load, so each call answers its own array
                // instead of reading the double's bits as an integer.
                Case { name: "mixed_kinds_calls", src: "let a = [1,2,3]; let b = [1.5,2.5,3.5]; function f(x) { return x[0]; } print(f(a)); print(f(b));", expect: Expect::Out("1 1.5") },
                Case { name: "mixed_kinds_calls_idx1", src: "let a = [1,2,3]; let b = [1.5,2.5]; function f(x) { return x[1]; } print(f(a)); print(f(b));", expect: Expect::Out("2 2.5") },
                // The same collapse at a merge point.
                Case { name: "mixed_kinds_merge", src: "let a; if (0) { a = [1,2,3]; } else { a = [1.5,2.5]; } print(a[0]);", expect: Expect::Out("1.5") },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Pinned by the brief: these must keep working.
// ---------------------------------------------------------------------------

#[test]
fn shapemerge_pinned() {
    with_binary("shapemerge_pinned", |bin| {
        run_group(
            "shapemerge_pinned",
            bin,
            &[
                Case { name: "two_fields", src: "let o={a:1,b:2}; print(o.b);", expect: Expect::Out("2") },
                Case { name: "nested", src: "let o={a:1,b:{c:2,d:3}}; print(o.b.d);", expect: Expect::Out("3") },
                Case { name: "param_field", src: "function f(x){return x.q;} let o={p:1,q:2}; print(f(o));", expect: Expect::Out("2") },
                Case { name: "array_of_objs", src: "let a=[{x:1},{y:2}]; print(a[0].x); print(a[1].y);", expect: Expect::Out("1 2") },
                Case { name: "fn_return_shape", src: "function mk(){return {a:1,b:2};} let o=mk(); print(o.b);", expect: Expect::Out("2") },
                Case { name: "store_then_read_other", src: "let o={a:1,b:2,c:3}; o.b=20; print(o.a);", expect: Expect::Out("1") },
                Case { name: "float_field_arith", src: "let o = {a:1.5}; print(o.a + 1.0);", expect: Expect::Out("2.5") },
            ],
        );
    });
}
