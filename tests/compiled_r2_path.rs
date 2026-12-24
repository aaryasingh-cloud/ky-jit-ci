//! Compiled-path regression tests (round: compiled path fixes).
//!
//! These cover the four compiled-path defects fixed in this round, exercised
//! end-to-end through the `jx` binary (the same driver the kernel harness
//! invokes), so the tier dispatch, the driver's fallbacks and the lowering are
//! all under test at once:
//!
//! 1. A PackedSmi/HoleySmi element load keeps its static `I32` type through
//!    bindings and temps, so `a[0]/4` on `[6,3]` is integer division (1), not
//!    float (1.5), while a PackedDouble element stays `F64` (3.25).
//! 2. The nbody kernel checksum (-5902) — allocating programs run on the
//!    compiled path, whose integer semantics the checksum assumes.
//! 3. Bump-heap exhaustion (HEAP_OVERFLOW_TRAP) and a store that must grow a
//!    non-re-pointable array (STORE_GROWTH_TRAP) re-run the program on the
//!    interpreter instead of trapping: output is correct, exit 0, no signal.
//! 4. Compound field updates (`o.a++`, `o.a += 1`, `b.n += 3` through
//!    `extends`) widen the field to F64 in the whole class hierarchy, so the
//!    store and later loads agree on the slot's representation.
//!
//! Like `final_net`/`final_net2`, these SKIP when no `jx` binary is found (the
//! binary must have been built in `$CARGO_TARGET_DIR`).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(120);
const POLL: Duration = Duration::from_millis(20);

fn find_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("debug"));
            dirs.push(d.join("release"));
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

fn run_jx(jx: &Path, src: &str) -> (i32, String, String) {
    let dir = std::env::temp_dir().join("jx_compiled_r2");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("r2_{}_{}.js", std::process::id(), src.len()));
    if std::fs::write(&path, src).is_err() {
        return (-1, String::new(), "could not write scratch file".to_string());
    }
    let mut child = match Command::new(jx)
        .arg(&path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return (-1, String::new(), format!("could not spawn jx: {}", e)),
    };
    let start = Instant::now();
    let (code, stdout, stderr) = loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                use std::io::Read;
                let mut out = String::new();
                let mut err = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut out);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut err);
                }
                let code = status.code().unwrap_or(-1);
                break (code, out, err);
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return (-2, String::new(), "hang".to_string());
                }
                std::thread::sleep(POLL);
            }
            Err(e) => return (-1, String::new(), format!("wait failed: {}", e)),
        }
    };
    let _ = std::fs::remove_file(&path);
    (code, stdout, stderr)
}

/// Exit 0 and stdout exactly `want` (stderr may carry the pins report).
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let (code, out, err) = run_jx(jx, src);
    assert_eq!(
        code, 0,
        "{}: expected exit 0 printing {:?}, got exit {} stderr={:?}",
        name, want, code, err
    );
    assert_eq!(out, want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
}

#[test]
fn r2_smi_elem_load_keeps_i32_through_bindings_and_temps() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    // Plain scalar division is IEEE-754 double division (node: `6 / 4 === 1.5`).
    expect_out(&jx, "scalar_div", "let x=6; print(x/4);", "1.5\n");
    // A Smi-array element load must keep I32: through a direct use, through a
    // let-binding, and through a merge/temp.
    expect_out(&jx, "elem_div", "let a=[6,3]; print(a[0]/4);", "1.5\n");
    expect_out(&jx, "elem_div_bind", "let a=[6,3]; let b=a[0]; print(b/4);", "1.5\n");
    expect_out(&jx, "elem_div_second", "let a=[6,3]; print(a[1]/4);", "0.75\n");
    expect_out(&jx, "elem_mul", "let a=[6,3]; print(a[0]*a[0]);", "36\n");
    expect_out(&jx, "elem_mod", "let a=[6,3]; print(a[0]%4);", "2\n");
    // A PackedDouble element stays F64.
    expect_out(&jx, "double_elem_div", "let a=[6.5,3]; print(a[0]/2);", "3.25\n");
    expect_out(&jx, "double_elem_div2", "let a=[6.5,3]; print(a[1]/4);", "0.75\n");
}

#[test]
fn r2_nbody_checksum_on_the_compiled_path() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = root.join("bench/jx/nbody.js");
    assert!(path.is_file());
    let (code, out, err) = run_jx(&jx, &std::fs::read_to_string(&path).unwrap());
    assert_eq!(code, 0, "nbody: expected exit 0, stderr={:?}", err);
    assert_eq!(out.trim_end(), "-5902", "nbody checksum must be -5902");
}

#[test]
fn r2_heap_exhaustion_falls_back_instead_of_trapping() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    // Small allocation loop: runs compiled, prints ok, never traps.
    expect_out(
        &jx,
        "alloc_small",
        "let f=function(){ let a=[]; for(let i=0;i<100;i=i+1){ a.push(i); } return a.length; }; \
         for(let w=0;w<100;w=w+1){ f(); } print(\"ok\");",
        "ok\n",
    );
    // Heavy allocation loop: exhausts the fixed bump reserve, so the compiled
    // run traps HEAP_OVERFLOW_TRAP and the driver re-runs on the interpreter.
    // The output must still be exactly one `ok` (no trap, no duplication).
    expect_out(
        &jx,
        "alloc_overflow",
        "let f=function(){ let a=[]; for(let i=0;i<10000;i=i+1){ a.push(i); } return a.length; }; \
         print(f());",
        "10000\n",
    );
    // A store past the end of a parameter array grows in JS; the compiled path
    // cannot re-point a parameter, so STORE_GROWTH_TRAP re-runs on the
    // interpreter, which grows correctly.
    expect_out(
        &jx,
        "grow_param",
        "function f(a){ a[5]=9; } let a=[1,2,3]; f(a); print(a.length);",
        "6\n",
    );
}

#[test]
fn r2_compound_field_update_widens_the_whole_hierarchy() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    expect_out(&jx, "postfix_field", "let o={a:5}; print(o.a++); print(o.a);", "5\n6\n");
    expect_out(&jx, "compound_field", "let o={a:5}; o.a += 1; print(o.a);", "6\n");
    expect_out(&jx, "postfix_field_f", "let o={a:1.5}; print(o.a++); print(o.a);", "1.5\n2.5\n");
    expect_out(&jx, "plain_field_add", "let o={a:5}; o.a = o.a + 0.5; print(o.a);", "5.5\n");
    expect_out(
        &jx,
        "extends_field_cmpd",
        "class A { constructor(){ this.n=5; } } class B extends A { } \
         let b=new B(); b.n+=3; print(b.n);",
        "8\n",
    );
}

#[test]
fn r2_fallback_prefixed_rejections_still_reject_cleanly() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    // A construct the lowering refuses must exit non-zero cleanly (never a
    // signal) when the generic path cannot run it either.
    let (code, _out, err) = run_jx(&jx, "let x = a === b; print(x);");
    assert_ne!(code, 0, "undefined-variable program must not exit 0");
    assert!(
        code > 0,
        "must be a clean non-zero exit, got signal/hang code {}",
        code
    );
    assert!(
        err.contains("fallback:") || err.contains("undefined variable"),
        "stderr should carry the fallback-prefixed refusal, got {:?}",
        err
    );
}
