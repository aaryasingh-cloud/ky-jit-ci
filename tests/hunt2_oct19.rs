//! hunt2_oct19 — second differential bug-hunt regression net (2026-10-20).
//!
//! Every case below was executed against the freshly built `jx` binary
//! (md5 `30a36a4da1061b71bcf8dea095a72cc8`) AND against `node` v22.23.3 on the
//! identical source, and both agreed byte-for-byte (after per-line trim and
//! space-join). The expected value hardcoded here is node's verified output.
//! `node` is never spawned from this test.
//!
//! Two source sets, pinned together:
//!   * `t1_*` — the Task-1 regression sweep: the behaviors fixed earlier today
//!     (compound assignment with floats, fractional index, nested strings,
//!     nested-object sum, bool/null/undefined printing, cross-type stores,
//!     variable-bound calls, computed member, for-of of strings, ++/--,
//!     truthiness, string relational, loose ==, Math) re-verified green.
//!   * the rest — a 476-program differential hunt over closures, mixed
//!     objects/arrays, strings, Math combinations, control flow and print of
//!     every value type. Only the cases that AGREED with node are pinned here;
//!     every disagreement (crash/hang/wrong-value/clean-rejection) is recorded
//!     in the hunt report and deliberately NOT pinned.
//!
//! KNOWN-OPEN items intentionally excluded from this net (they still disagree
//! with node on the verified binary and are owned elsewhere): object/array/
//! function `print` emitting a raw pointer (item 29, another agent is fixing
//! it), `-0` from integer arithmetic (item 28), an out-of-bounds read bound to
//! a variable (item 34), a bool captured from a global through a function
//! (item 29), and int-into-bool field stores (item 25, a clean rejection).
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(15);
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
            Outcome::Err(c) => format!("exited {} (clean error)", c),
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG: still running after 15s".to_string(),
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

fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_hunt2");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "h2_{}_{}_{}.js",
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ));
    if std::fs::write(&path, src).is_err() {
        return Run { outcome: Outcome::Err(-1), stdout: String::new() };
    }
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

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
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return Run { outcome: Outcome::Err(-1), stdout: String::new() },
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
                let _ = child.stderr.take();
                use std::os::unix::process::ExitStatusExt;
                if let Some(sig) = status.signal() {
                    return Run { outcome: Outcome::Signal(sig), stdout };
                }
                return match status.code() {
                    Some(0) => Run { outcome: Outcome::Ok, stdout },
                    Some(c) => Run { outcome: Outcome::Err(c), stdout },
                    None => Run { outcome: Outcome::Err(-1), stdout },
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Run { outcome: Outcome::Hang, stdout: String::new() };
                }
                std::thread::sleep(POLL);
            }
            Err(_) => return Run { outcome: Outcome::Err(-1), stdout: String::new() },
        }
    }
}

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

/// Exit 0 printing exactly `want`.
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

// ---------------------------------------------------------------------------
// regression_t1 (36 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_regression_t1() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "t1_ca_float_add", "let x=1; x+=2.5; print(x);", "3.5");
    expect_out(&jx, "t1_ca_float_add2", "let x=1.5; x+=2; print(x);", "3.5");
    expect_out(&jx, "t1_frac_idx", "let a=[10,20,30,40]; let i=2.5; print(a[i]);", "undefined");
    expect_out(&jx, "t1_nested_str", "let a = [[\"x\"],[\"y\"]]; print(a[0][0]);", "x");
    expect_out(&jx, "t1_nested_obj", "let m=[[{v:1},{v:2}],[{v:3},{v:4}]]; let s=0; for(let i=0;i<2;i=i+1){for(let j=0;j<2;j=j+1){s=s+m[i][j].v;}} print(s);", "10");
    expect_out(&jx, "t1_pr_true", "print(true);", "true");
    expect_out(&jx, "t1_pr_false", "print(false);", "false");
    expect_out(&jx, "t1_pr_null", "let x=null; print(x);", "null");
    expect_out(&jx, "t1_pr_undef", "print(undefined);", "undefined");
    expect_out(&jx, "t1_undef_plus1", "let x=undefined; print(x+1);", "NaN");
    expect_out(&jx, "t1_null_plus1", "let x=null; print(x+1);", "1");
    expect_out(&jx, "t1_xs_str_to_int", "let a=[\"x\",\"y\"]; a[0]=9; print(a[0]);", "9");
    expect_out(&jx, "t1_xs_int_to_str", "let a=[1,2]; a[0]=\"x\"; print(a[0]);", "x");
    expect_out(&jx, "t1_xs_int_to_bool", "let a=[1,2]; a[0]=true; print(a[0]);", "true");
    expect_out(&jx, "t1_xs_int_to_undef", "let a=[1]; a[0]=undefined; print(a[0]);", "undefined");
    expect_out(&jx, "t1_arr_null", "let a=[null]; print(a[0]);", "null");
    expect_out(&jx, "t1_arr_float_store", "let a=[1,2,3]; for(let i=0;i<3;i=i+1){ a[i]=i+0.5; } print(a[0]);", "0.5");
    expect_out(&jx, "t1_vb_call_float", "let f = function(x){ return x * 1.5; }; print(f(2));", "3");
    expect_out(&jx, "t1_arrow_float", "let f = (x) => x; print(f(1.5));", "1.5");
    expect_out(&jx, "t1_computed_member", "let o = {a: 1.5}; print(o[\"a\"]);", "1.5");
    expect_out(&jx, "t1_forof_strs", "for (const s of [\"x\",\"y\"]) { print(s); }", "x y");
    expect_out(&jx, "t1_postinc_int", "let x=5; print(x++); print(x);", "5 6");
    expect_out(&jx, "t1_postinc_float", "let x=1.5; print(x++); print(x);", "1.5 2.5");
    expect_out(&jx, "t1_postinc_field", "let o={a:5}; print(o.a++); print(o.a);", "5 6");
    expect_out(&jx, "t1_truth_not_float", "print(!0.5);", "false");
    expect_out(&jx, "t1_truth_not_emptystr", "print(!\"\");", "true");
    expect_out(&jx, "t1_truth_nan_if", "if (0.0/0.0) {print(1);} else {print(2);}", "2");
    expect_out(&jx, "t1_strrel_lt", "print(\"b\" < \"a\");", "false");
    expect_out(&jx, "t1_strrel_le", "print(\"a\" <= \"a\");", "true");
    expect_out(&jx, "t1_loose_num_str", "print(1 == \"1\");", "true");
    expect_out(&jx, "t1_loose_null_undef", "print(null == undefined);", "true");
    expect_out(&jx, "t1_loose_null_false", "print(null == false);", "false");
    expect_out(&jx, "t1_math_abs", "print(Math.abs(-5));", "5");
    expect_out(&jx, "t1_math_min", "print(Math.min(5,3,8,1,9,2));", "1");
    expect_out(&jx, "t1_math_max", "print(Math.max(5,3,8,1,9,2));", "9");
    expect_out(&jx, "t1_math_floor", "print(Math.floor(2.7));", "2");
}

// ---------------------------------------------------------------------------
// closures (20 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_closures() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "cl_local_counter", "function mk(){ let c=0; return function(){ c=c+1; return c; }; } let f=mk(); print(f()); print(f()); print(f());", "1 2 3");
    expect_out(&jx, "cl_local_capture", "function outer(){ let l=5; return function(){ return l; }; } let f=outer(); print(f());", "5");
    expect_out(&jx, "cl_local_two", "function outer(){ let a=1; let b=2; return function(){ return a+b; }; } print(outer()());", "3");
    expect_out(&jx, "cl_global", "let g=5; function inner(){ return g; } print(inner());", "5");
    expect_out(&jx, "cl_global_mut", "let g=5; function rd(){ return g; } g=7; print(rd());", "7");
    expect_out(&jx, "cl_nested3", "function a(){ let x=1; return function b(){ let y=2; return function c(){ return x+y; }; }; } print(a()()());", "3");
    expect_out(&jx, "cl_cap_loopvar", "let s=0; for(let i=0;i<5;i=i+1){ s=s+i; } print(s);", "10");
    expect_out(&jx, "cl_iife", "print((function(){ return 42; })());", "42");
    expect_out(&jx, "cl_iife_arg", "print((function(x){ return x*2; })(21));", "42");
    expect_out(&jx, "cl_iife_arrow", "print((()=>{ return 7; })());", "7");
    expect_out(&jx, "cl_arrow_var", "let f=(x)=>x+1; print(f(10));", "11");
    expect_out(&jx, "cl_arrow_arg", "function ap(g){ return g(5); } print(ap((x)=>x*x));", "25");
    expect_out(&jx, "cl_arrow_ret", "function mk(){ return (x)=>x*3; } print(mk()(5));", "15");
    expect_out(&jx, "cl_arrow_field", "let o={f:(x)=>x+100}; print(o.f(1));", "101");
    expect_out(&jx, "cl_arrow_arr", "let a=[(x)=>x, (x)=>x*2]; print(a[1](5));", "10");
    expect_out(&jx, "cl_arrow_nobody", "let f=()=>99; print(f());", "99");
    expect_out(&jx, "cl2_local", "function o(){ let n=10; return function(){ n=n+5; return n; }; } let f=o(); print(f()); print(f());", "15 20");
    expect_out(&jx, "cl2_global", "let counter=0; function inc(){ counter=counter+1; return counter; } print(inc()); print(inc());", "1 2");
    expect_out(&jx, "cl2_iife_compute", "print((function(n){ let r=1; for(let i=1;i<=n;i=i+1){ r=r*i; } return r; })(5));", "120");
    expect_out(&jx, "cl2_capture_arr", "function mk(){ let a=[1,2,3]; return function(i){ return a[i]; }; } let f=mk(); print(f(0)); print(f(2));", "1 3");
}

// ---------------------------------------------------------------------------
// objects_arrays (14 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_objects_arrays() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "oa_aooa", "let a=[{v:[1,2]},{v:[3,4]}]; print(a[0].v[0]); print(a[1].v[1]);", "1 4");
    expect_out(&jx, "oa_obj_arr_field", "let o={items:[10,20,30]}; print(o.items[1]);", "20");
    expect_out(&jx, "oa_obj_arr_sum", "let o={items:[1,2,3,4]}; let s=0; for(let i=0;i<4;i=i+1){ s=s+o.items[i]; } print(s);", "10");
    expect_out(&jx, "oa_mut_field_arr", "let o={a:[1,2,3]}; o.a[1]=99; print(o.a[1]);", "99");
    expect_out(&jx, "oa_deep4", "let o={a:{b:{c:{d:42}}}}; print(o.a.b.c.d);", "42");
    expect_out(&jx, "oa_deep_arr", "let a=[[[[5]]]]; print(a[0][0][0][0]);", "5");
    expect_out(&jx, "oa_deep_mix", "let o={grid:[[{v:1},{v:2}],[{v:3},{v:4}]]}; print(o.grid[1][0].v);", "3");
    expect_out(&jx, "oa_merge_if", "let o; if(1){ o={a:1,b:2}; } else { o={a:3,b:4}; } print(o.a); print(o.b);", "1 2");
    expect_out(&jx, "oa_merge_loop", "let o; for(let i=0;i<2;i=i+1){ if(i==0){ o={a:1,b:2}; } else { o={a:3,b:4}; } } print(o.a); print(o.b);", "3 4");
    expect_out(&jx, "oa_merge_tern", "let c=1; let o = c ? {a:1,b:2} : {a:3,b:4}; print(o.a); print(o.b);", "1 2");
    expect_out(&jx, "oa_merge_ret", "function mk(x){ if(x){ return {a:1,b:2}; } return {a:3,b:4}; } let o=mk(1); print(o.a); print(o.b);", "1 2");
    expect_out(&jx, "oa_obj_arg", "function f(o){ return o.x+o.y; } print(f({x:3,y:4}));", "7");
    expect_out(&jx, "oa_obj_ret", "function mk(){ return {p:1,q:2,r:3}; } let o=mk(); print(o.p+o.q+o.r);", "6");
    expect_out(&jx, "oa_obj_nested_call", "function mk(){ return {inner:{val:7}}; } print(mk().inner.val);", "7");
}

// ---------------------------------------------------------------------------
// strings (14 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_strings() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "str_eq_lit", "print(\"abc\" === \"abc\");", "true");
    expect_out(&jx, "str_eq_lit_ne", "print(\"abc\" === \"abd\");", "false");
    expect_out(&jx, "str_var_var_eq", "let s=\"abc\"; let t=\"abc\"; print(s === t);", "true");
    expect_out(&jx, "str_var_var_ne", "let s=\"abc\"; let t=\"abd\"; print(s === t);", "false");
    expect_out(&jx, "str_field", "let o={s:\"hi\"}; print(o.s);", "hi");
    expect_out(&jx, "str_elem", "let a=[\"x\",\"y\",\"z\"]; print(a[1]);", "y");
    expect_out(&jx, "str_global", "let g=\"glob\"; print(g);", "glob");
    expect_out(&jx, "str_param", "function f(s){ return s; } print(f(\"param\"));", "param");
    expect_out(&jx, "str_ret", "function f(){ return \"ret\"; } print(f());", "ret");
    expect_out(&jx, "str_nested_arr", "let a=[[\"x\"],[\"y\"]]; print(a[0][0]); print(a[1][0]);", "x y");
    expect_out(&jx, "str_typeof_lit", "print(typeof \"hi\");", "string");
    expect_out(&jx, "str_typeof_var", "let s=\"hi\"; print(typeof s);", "string");
    expect_out(&jx, "str_rel_gt", "print(\"a\" > \"b\");", "false");
    expect_out(&jx, "str_rel_var", "let s=\"b\"; let t=\"a\"; print(s < t);", "false");
}

// ---------------------------------------------------------------------------
// math (56 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_math() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "math_nested", "print(Math.abs(Math.min(-5, -3)));", "5");
    expect_out(&jx, "math_as_index", "let a=[10,20,30,40]; print(a[Math.abs(-2)]);", "30");
    expect_out(&jx, "math_as_field", "let o={a:Math.max(1,2,3)}; print(o.a);", "3");
    expect_out(&jx, "math_as_elem", "let a=[Math.floor(2.7), Math.ceil(2.1)]; print(a[0]); print(a[1]);", "2 3");
    expect_out(&jx, "math_as_arg", "function f(x){ return x+1; } print(f(Math.abs(-4)));", "5");
    expect_out(&jx, "math_mixed_intfloat", "print(Math.max(1, 2.5, 2)); print(Math.min(3, 1.5, 2));", "2.5 1.5");
    expect_out(&jx, "math_neg_zero", "print(Math.sign(-0));", "-0");
    expect_out(&jx, "math_sign_pos", "print(Math.sign(5)); print(Math.sign(-5)); print(Math.sign(0));", "1 -1 0");
    expect_out(&jx, "math_min0", "print(Math.min());", "Infinity");
    expect_out(&jx, "math_min1", "print(Math.min(7));", "7");
    expect_out(&jx, "math_pow", "print(Math.pow(2,10));", "1024");
    expect_out(&jx, "math_pi", "print(Math.PI);", "3.141592653589793");
    expect_out(&jx, "math_e", "print(Math.E);", "2.718281828459045");
    expect_out(&jx, "math_floor_neg", "print(Math.floor(-2.5));", "-3");
    expect_out(&jx, "math_round_half", "print(Math.round(2.5)); print(Math.round(-2.5));", "3 -2");
    expect_out(&jx, "math_trunc", "print(Math.trunc(3.9)); print(Math.trunc(-3.9));", "3 -3");
    expect_out(&jx, "math_abs_float", "print(Math.abs(-2.5));", "2.5");
    expect_out(&jx, "math_in_loop", "let s=0; for(let i=0;i<5;i=i+1){ s=s+Math.abs(i-2); } print(s);", "6");
    expect_out(&jx, "math_chain", "print(Math.floor(Math.abs(-7.9)));", "7");
    expect_out(&jx, "mbf_abs_172", "print(Math.abs(-2));", "2");
    expect_out(&jx, "mbf_abs_173", "print(Math.abs(0));", "0");
    expect_out(&jx, "mbf_abs_174", "print(Math.abs(3));", "3");
    expect_out(&jx, "mbf_abs_175", "print(Math.abs(-100));", "100");
    expect_out(&jx, "mbf_floor_178", "print(Math.floor(3.0));", "3");
    expect_out(&jx, "mbf_floor_179", "print(Math.floor(0.9));", "0");
    expect_out(&jx, "mbf_floor_180", "print(Math.floor(-0.5));", "-1");
    expect_out(&jx, "mbf_ceil_181", "print(Math.ceil(2.1));", "3");
    expect_out(&jx, "mbf_ceil_182", "print(Math.ceil(-2.5));", "-2");
    expect_out(&jx, "mbf_ceil_183", "print(Math.ceil(3.0));", "3");
    expect_out(&jx, "mbf_ceil_184", "print(Math.ceil(0.1));", "1");
    expect_out(&jx, "mbf_round_185", "print(Math.round(2.5));", "3");
    expect_out(&jx, "mbf_round_186", "print(Math.round(2.4));", "2");
    expect_out(&jx, "mbf_round_187", "print(Math.round(-2.5));", "-2");
    expect_out(&jx, "mbf_round_188", "print(Math.round(3.5));", "4");
    expect_out(&jx, "mbf_round_189", "print(Math.round(0.5));", "1");
    expect_out(&jx, "mbf_trunc_190", "print(Math.trunc(3.9));", "3");
    expect_out(&jx, "mbf_trunc_191", "print(Math.trunc(-3.9));", "-3");
    expect_out(&jx, "mbf_trunc_192", "print(Math.trunc(2.1));", "2");
    expect_out(&jx, "mbf_trunc_193", "print(Math.trunc(0.5));", "0");
    expect_out(&jx, "mbf_sign_194", "print(Math.sign(5));", "1");
    expect_out(&jx, "mbf_sign_195", "print(Math.sign(-5));", "-1");
    expect_out(&jx, "mbf_sign_196", "print(Math.sign(0));", "0");
    expect_out(&jx, "mbf_sign_197", "print(Math.sign(0.0));", "0");
    expect_out(&jx, "mb_min2", "print(Math.min(3,1));", "1");
    expect_out(&jx, "mb_min3", "print(Math.min(3,1,2));", "1");
    expect_out(&jx, "mb_min5", "print(Math.min(9,3,7,1,5));", "1");
    expect_out(&jx, "mb_max2", "print(Math.max(3,1));", "3");
    expect_out(&jx, "mb_max3", "print(Math.max(3,1,2));", "3");
    expect_out(&jx, "mb_max5", "print(Math.max(9,3,7,1,5));", "9");
    expect_out(&jx, "mb_minf", "print(Math.min(2.5,1.5,3.5));", "1.5");
    expect_out(&jx, "mb_maxf", "print(Math.max(2.5,1.5,3.5));", "3.5");
    expect_out(&jx, "mb_pow2", "print(Math.pow(2,8));", "256");
    expect_out(&jx, "mb_pow3", "print(Math.pow(3,4));", "81");
    expect_out(&jx, "mb_pow0", "print(Math.pow(5,0));", "1");
    expect_out(&jx, "mb_ln2", "print(Math.LN2);", "0.6931471805599453");
    expect_out(&jx, "mb_sqrt2", "print(Math.SQRT2);", "1.4142135623730951");
}

// ---------------------------------------------------------------------------
// control_flow (31 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_control_flow() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "cf_switch_fall", "let x=2; switch(x){ case 1: print(1); case 2: print(2); case 3: print(3); break; default: print(9); }", "2 3");
    expect_out(&jx, "cf_switch_default", "let x=9; switch(x){ case 1: print(1); break; default: print(99); }", "99");
    expect_out(&jx, "cf_switch_multi", "let x=1; let s=0; switch(x){ case 1: s=s+1; case 2: s=s+2; case 3: s=s+3; break; } print(s);", "6");
    expect_out(&jx, "cf_break_nested", "let c=0; for(let i=0;i<3;i=i+1){ for(let j=0;j<3;j=j+1){ if(j==1){ break; } c=c+1; } } print(c);", "3");
    expect_out(&jx, "cf_continue_nested", "let s=0; for(let i=0;i<3;i=i+1){ for(let j=0;j<3;j=j+1){ if(j==1){ continue; } s=s+1; } } print(s);", "6");
    expect_out(&jx, "cf_dowhile", "let i=0; do { print(i); i=i+1; } while(i<3);", "0 1 2");
    expect_out(&jx, "cf_dowhile_once", "let i=10; do { print(i); i=i+1; } while(i<3);", "10");
    expect_out(&jx, "cf_float_counter", "let s=0.0; for(let i=0.0;i<3.0;i=i+1.0){ s=s+0.5; } print(s);", "1.5");
    expect_out(&jx, "cf_float_while", "let x=0.0; while(x<2.5){ x=x+0.5; } print(x);", "2.5");
    expect_out(&jx, "cf_mut_arr", "let a=[0,0,0]; for(let i=0;i<3;i=i+1){ a[i]=i*i; } print(a[0]); print(a[1]); print(a[2]);", "0 1 4");
    expect_out(&jx, "cf_mut_obj", "let o={v:0}; for(let i=0;i<5;i=i+1){ o.v=o.v+i; } print(o.v);", "10");
    expect_out(&jx, "cf_while_mut", "let a=[1,2,3]; let i=0; while(i<3){ a[i]=a[i]*10; i=i+1; } print(a[0]); print(a[2]);", "10 30");
    expect_out(&jx, "lp_sum_int", "let s=0; for(let i=0;i<10;i=i+1){ s=s+i; } print(s);", "45");
    expect_out(&jx, "lp_sum_float", "let s=0.0; for(let i=0;i<10;i=i+1){ s=s+0.5; } print(s);", "5");
    expect_out(&jx, "lp_prod", "let p=1; for(let i=1;i<=5;i=i+1){ p=p*i; } print(p);", "120");
    expect_out(&jx, "lp_while_sum", "let s=0; let i=0; while(i<100){ s=s+i; i=i+1; } print(s);", "4950");
    expect_out(&jx, "lp_dowhile_sum", "let s=0; let i=0; do { s=s+i; i=i+1; } while(i<10); print(s);", "45");
    expect_out(&jx, "lp_nested_sum", "let s=0; for(let i=0;i<3;i=i+1){ for(let j=0;j<3;j=j+1){ s=s+i*j; } } print(s);", "9");
    expect_out(&jx, "lp_break", "let s=0; for(let i=0;i<100;i=i+1){ if(i>=5){break;} s=s+i; } print(s);", "10");
    expect_out(&jx, "lp_continue", "let s=0; for(let i=0;i<10;i=i+1){ if(i%2==0){continue;} s=s+i; } print(s);", "25");
    expect_out(&jx, "lp_count_down", "let s=0; for(let i=10;i>0;i=i-1){ s=s+1; } print(s);", "10");
    expect_out(&jx, "lp_step2", "let s=0; for(let i=0;i<10;i=i+2){ s=s+i; } print(s);", "20");
    expect_out(&jx, "lp_float_acc", "let s=0.0; for(let i=1;i<=4;i=i+1){ s=s+i*0.25; } print(s);", "2.5");
    expect_out(&jx, "lp_arr_build", "let a=[0,0,0,0,0]; for(let i=0;i<5;i=i+1){ a[i]=i*i; } print(a[4]);", "16");
    expect_out(&jx, "lp_arr_sum", "let a=[1,2,3,4,5]; let s=0; for(let i=0;i<a.length;i=i+1){ s=s+a[i]; } print(s);", "15");
    expect_out(&jx, "cf2_switch_gap", "let x=3; switch(x){ case 1: print(1); break; case 3: print(3); break; case 5: print(5); break; default: print(0); }", "3");
    expect_out(&jx, "cf2_switch_first", "let x=1; switch(x){ case 1: print(10); break; case 2: print(20); break; }", "10");
    expect_out(&jx, "cf2_ifelse_chain", "let x=5; if(x<0){print(0-1);}else if(x==0){print(0);}else{print(1);}", "1");
    expect_out(&jx, "cf2_nested_if", "let x=5; let y=10; if(x>0){ if(y>0){ print(1); } }", "1");
    expect_out(&jx, "cf2_while_break", "let i=0; while(true){ i=i+1; if(i>=5){break;} } print(i);", "5");
    expect_out(&jx, "cf2_do_while_cond", "let i=0; let c=0; do { c=c+1; i=i+1; } while(i<3); print(c);", "3");
}

// ---------------------------------------------------------------------------
// print (18 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_print() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "pv_int", "print(42);", "42");
    expect_out(&jx, "pv_negint", "print(0-7);", "-7");
    expect_out(&jx, "pv_float", "print(3.14);", "3.14");
    expect_out(&jx, "pv_float_neg", "print(0-2.5);", "-2.5");
    expect_out(&jx, "pv_bool_cmp", "print(1<2); print(2<1);", "true false");
    expect_out(&jx, "pv_str", "print(\"hello\");", "hello");
    expect_out(&jx, "pv_inf_like", "print(1e20);", "100000000000000000000");
    expect_out(&jx, "pv_small_float", "print(0.1+0.2);", "0.30000000000000004");
    expect_out(&jx, "pv_typeof_num", "print(typeof 1); print(typeof 1.5);", "number number");
    expect_out(&jx, "pv_typeof_bool", "print(typeof true);", "boolean");
    expect_out(&jx, "pv_typeof_undef", "print(typeof undefined);", "undefined");
    expect_out(&jx, "pv_typeof_str", "print(typeof \"x\");", "string");
    expect_out(&jx, "pr_seq", "print(1); print(2); print(3);", "1 2 3");
    expect_out(&jx, "pr_expr", "print(2*3+1);", "7");
    expect_out(&jx, "pr_neg", "print(0-42);", "-42");
    expect_out(&jx, "pr_big", "print(1000000);", "1000000");
    expect_out(&jx, "pr_str_seq", "print(\"a\"); print(\"b\");", "a b");
    expect_out(&jx, "pr_mixed_seq", "print(1); print(1.5); print(true); print(null); print(undefined);", "1 1.5 true null undefined");
}

// ---------------------------------------------------------------------------
// arithmetic (174 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_arithmetic() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "ar_mixed1", "print(1 + 2.5);", "3.5");
    expect_out(&jx, "ar_mixed2", "print(2.5 + 1);", "3.5");
    expect_out(&jx, "ar_mixed3", "print(3 * 1.5);", "4.5");
    expect_out(&jx, "ar_neg_float", "print(0 - 3.5);", "-3.5");
    expect_out(&jx, "ar_div_float", "print(7.5 / 2.5);", "3");
    expect_out(&jx, "ar_cmp_mixed", "print(1 < 2.5); print(2.5 <= 2.5); print(3 > 2.5);", "true true true");
    expect_out(&jx, "ar_i_0", "print(2 + 1);", "3");
    expect_out(&jx, "ar_i_1", "print(2 - 1);", "1");
    expect_out(&jx, "ar_i_2", "print(2 * 1);", "2");
    expect_out(&jx, "ar_i_3", "print(2 + 2);", "4");
    expect_out(&jx, "ar_i_4", "print(2 - 2);", "0");
    expect_out(&jx, "ar_i_5", "print(2 * 2);", "4");
    expect_out(&jx, "ar_i_6", "print(2 + 3);", "5");
    expect_out(&jx, "ar_i_7", "print(2 - 3);", "-1");
    expect_out(&jx, "ar_i_8", "print(2 * 3);", "6");
    expect_out(&jx, "ar_i_9", "print(2 + 5);", "7");
    expect_out(&jx, "ar_i_10", "print(2 - 5);", "-3");
    expect_out(&jx, "ar_i_11", "print(2 * 5);", "10");
    expect_out(&jx, "ar_i_12", "print(3 + 1);", "4");
    expect_out(&jx, "ar_i_13", "print(3 - 1);", "2");
    expect_out(&jx, "ar_i_14", "print(3 * 1);", "3");
    expect_out(&jx, "ar_i_15", "print(3 + 2);", "5");
    expect_out(&jx, "ar_i_16", "print(3 - 2);", "1");
    expect_out(&jx, "ar_i_17", "print(3 * 2);", "6");
    expect_out(&jx, "ar_i_18", "print(3 + 3);", "6");
    expect_out(&jx, "ar_i_19", "print(3 - 3);", "0");
    expect_out(&jx, "ar_i_20", "print(3 * 3);", "9");
    expect_out(&jx, "ar_i_21", "print(3 + 5);", "8");
    expect_out(&jx, "ar_i_22", "print(3 - 5);", "-2");
    expect_out(&jx, "ar_i_23", "print(3 * 5);", "15");
    expect_out(&jx, "ar_i_24", "print(7 + 1);", "8");
    expect_out(&jx, "ar_i_25", "print(7 - 1);", "6");
    expect_out(&jx, "ar_i_26", "print(7 * 1);", "7");
    expect_out(&jx, "ar_i_27", "print(7 + 2);", "9");
    expect_out(&jx, "ar_i_28", "print(7 - 2);", "5");
    expect_out(&jx, "ar_i_29", "print(7 * 2);", "14");
    expect_out(&jx, "ar_i_30", "print(7 + 3);", "10");
    expect_out(&jx, "ar_i_31", "print(7 - 3);", "4");
    expect_out(&jx, "ar_i_32", "print(7 * 3);", "21");
    expect_out(&jx, "ar_i_33", "print(7 + 5);", "12");
    expect_out(&jx, "ar_i_34", "print(7 - 5);", "2");
    expect_out(&jx, "ar_i_35", "print(7 * 5);", "35");
    expect_out(&jx, "ar_i_36", "print(10 + 1);", "11");
    expect_out(&jx, "ar_i_37", "print(10 - 1);", "9");
    expect_out(&jx, "ar_i_38", "print(10 * 1);", "10");
    expect_out(&jx, "ar_i_39", "print(10 + 2);", "12");
    expect_out(&jx, "ar_i_40", "print(10 - 2);", "8");
    expect_out(&jx, "ar_i_41", "print(10 * 2);", "20");
    expect_out(&jx, "ar_i_42", "print(10 + 3);", "13");
    expect_out(&jx, "ar_i_43", "print(10 - 3);", "7");
    expect_out(&jx, "ar_i_44", "print(10 * 3);", "30");
    expect_out(&jx, "ar_i_45", "print(10 + 5);", "15");
    expect_out(&jx, "ar_i_46", "print(10 - 5);", "5");
    expect_out(&jx, "ar_i_47", "print(10 * 5);", "50");
    expect_out(&jx, "ar_f_48", "print(1.5 + 0.5);", "2");
    expect_out(&jx, "ar_f_49", "print(1.5 - 0.5);", "1");
    expect_out(&jx, "ar_f_50", "print(1.5 * 0.5);", "0.75");
    expect_out(&jx, "ar_f_51", "print(1.5 + 1.5);", "3");
    expect_out(&jx, "ar_f_52", "print(1.5 - 1.5);", "0");
    expect_out(&jx, "ar_f_53", "print(1.5 * 1.5);", "2.25");
    expect_out(&jx, "ar_f_54", "print(1.5 + 2.0);", "3.5");
    expect_out(&jx, "ar_f_55", "print(1.5 - 2.0);", "-0.5");
    expect_out(&jx, "ar_f_56", "print(1.5 * 2.0);", "3");
    expect_out(&jx, "ar_f_57", "print(2.5 + 0.5);", "3");
    expect_out(&jx, "ar_f_58", "print(2.5 - 0.5);", "2");
    expect_out(&jx, "ar_f_59", "print(2.5 * 0.5);", "1.25");
    expect_out(&jx, "ar_f_60", "print(2.5 + 1.5);", "4");
    expect_out(&jx, "ar_f_61", "print(2.5 - 1.5);", "1");
    expect_out(&jx, "ar_f_62", "print(2.5 * 1.5);", "3.75");
    expect_out(&jx, "ar_f_63", "print(2.5 + 2.0);", "4.5");
    expect_out(&jx, "ar_f_64", "print(2.5 - 2.0);", "0.5");
    expect_out(&jx, "ar_f_65", "print(2.5 * 2.0);", "5");
    expect_out(&jx, "ar_f_66", "print(3.5 + 0.5);", "4");
    expect_out(&jx, "ar_f_67", "print(3.5 - 0.5);", "3");
    expect_out(&jx, "ar_f_68", "print(3.5 * 0.5);", "1.75");
    expect_out(&jx, "ar_f_69", "print(3.5 + 1.5);", "5");
    expect_out(&jx, "ar_f_70", "print(3.5 - 1.5);", "2");
    expect_out(&jx, "ar_f_71", "print(3.5 * 1.5);", "5.25");
    expect_out(&jx, "ar_f_72", "print(3.5 + 2.0);", "5.5");
    expect_out(&jx, "ar_f_73", "print(3.5 - 2.0);", "1.5");
    expect_out(&jx, "ar_f_74", "print(3.5 * 2.0);", "7");
    expect_out(&jx, "ar_m_75", "print(1 + 0.5);", "1.5");
    expect_out(&jx, "ar_m2_76", "print(0.5 + 1);", "1.5");
    expect_out(&jx, "ar_m_77", "print(1 - 0.5);", "0.5");
    expect_out(&jx, "ar_m2_78", "print(0.5 - 1);", "-0.5");
    expect_out(&jx, "ar_m_79", "print(1 * 0.5);", "0.5");
    expect_out(&jx, "ar_m2_80", "print(0.5 * 1);", "0.5");
    expect_out(&jx, "ar_m_81", "print(1 + 1.5);", "2.5");
    expect_out(&jx, "ar_m2_82", "print(1.5 + 1);", "2.5");
    expect_out(&jx, "ar_m_83", "print(1 - 1.5);", "-0.5");
    expect_out(&jx, "ar_m2_84", "print(1.5 - 1);", "0.5");
    expect_out(&jx, "ar_m_85", "print(1 * 1.5);", "1.5");
    expect_out(&jx, "ar_m2_86", "print(1.5 * 1);", "1.5");
    expect_out(&jx, "ar_m_89", "print(1 - 2.5);", "-1.5");
    expect_out(&jx, "ar_m2_90", "print(2.5 - 1);", "1.5");
    expect_out(&jx, "ar_m_91", "print(1 * 2.5);", "2.5");
    expect_out(&jx, "ar_m2_92", "print(2.5 * 1);", "2.5");
    expect_out(&jx, "ar_m_93", "print(2 + 0.5);", "2.5");
    expect_out(&jx, "ar_m2_94", "print(0.5 + 2);", "2.5");
    expect_out(&jx, "ar_m_95", "print(2 - 0.5);", "1.5");
    expect_out(&jx, "ar_m2_96", "print(0.5 - 2);", "-1.5");
    expect_out(&jx, "ar_m_97", "print(2 * 0.5);", "1");
    expect_out(&jx, "ar_m2_98", "print(0.5 * 2);", "1");
    expect_out(&jx, "ar_m_99", "print(2 + 1.5);", "3.5");
    expect_out(&jx, "ar_m2_100", "print(1.5 + 2);", "3.5");
    expect_out(&jx, "ar_m_101", "print(2 - 1.5);", "0.5");
    expect_out(&jx, "ar_m2_102", "print(1.5 - 2);", "-0.5");
    expect_out(&jx, "ar_m_103", "print(2 * 1.5);", "3");
    expect_out(&jx, "ar_m2_104", "print(1.5 * 2);", "3");
    expect_out(&jx, "ar_m_105", "print(2 + 2.5);", "4.5");
    expect_out(&jx, "ar_m2_106", "print(2.5 + 2);", "4.5");
    expect_out(&jx, "ar_m_107", "print(2 - 2.5);", "-0.5");
    expect_out(&jx, "ar_m2_108", "print(2.5 - 2);", "0.5");
    expect_out(&jx, "ar_m_109", "print(2 * 2.5);", "5");
    expect_out(&jx, "ar_m2_110", "print(2.5 * 2);", "5");
    expect_out(&jx, "ar_m_111", "print(3 + 0.5);", "3.5");
    expect_out(&jx, "ar_m2_112", "print(0.5 + 3);", "3.5");
    expect_out(&jx, "ar_m_113", "print(3 - 0.5);", "2.5");
    expect_out(&jx, "ar_m2_114", "print(0.5 - 3);", "-2.5");
    expect_out(&jx, "ar_m_115", "print(3 * 0.5);", "1.5");
    expect_out(&jx, "ar_m2_116", "print(0.5 * 3);", "1.5");
    expect_out(&jx, "ar_m_117", "print(3 + 1.5);", "4.5");
    expect_out(&jx, "ar_m2_118", "print(1.5 + 3);", "4.5");
    expect_out(&jx, "ar_m_119", "print(3 - 1.5);", "1.5");
    expect_out(&jx, "ar_m2_120", "print(1.5 - 3);", "-1.5");
    expect_out(&jx, "ar_m2_122", "print(1.5 * 3);", "4.5");
    expect_out(&jx, "ar_m_123", "print(3 + 2.5);", "5.5");
    expect_out(&jx, "ar_m2_124", "print(2.5 + 3);", "5.5");
    expect_out(&jx, "ar_m_125", "print(3 - 2.5);", "0.5");
    expect_out(&jx, "ar_m2_126", "print(2.5 - 3);", "-0.5");
    expect_out(&jx, "ar_m_127", "print(3 * 2.5);", "7.5");
    expect_out(&jx, "ar_m2_128", "print(2.5 * 3);", "7.5");
    expect_out(&jx, "cmp_129", "print(1 < 2);", "true");
    expect_out(&jx, "cmp_130", "print(1 <= 2);", "true");
    expect_out(&jx, "cmp_131", "print(1 > 2);", "false");
    expect_out(&jx, "cmp_132", "print(1 >= 2);", "false");
    expect_out(&jx, "cmp_133", "print(1 == 2);", "false");
    expect_out(&jx, "cmp_134", "print(1 != 2);", "true");
    expect_out(&jx, "cmp_135", "print(2 < 1);", "false");
    expect_out(&jx, "cmp_136", "print(2 <= 1);", "false");
    expect_out(&jx, "cmp_137", "print(2 > 1);", "true");
    expect_out(&jx, "cmp_138", "print(2 >= 1);", "true");
    expect_out(&jx, "cmp_139", "print(2 == 1);", "false");
    expect_out(&jx, "cmp_140", "print(2 != 1);", "true");
    expect_out(&jx, "cmp_141", "print(1 < 1);", "false");
    expect_out(&jx, "cmp_142", "print(1 <= 1);", "true");
    expect_out(&jx, "cmp_143", "print(1 > 1);", "false");
    expect_out(&jx, "cmp_144", "print(1 >= 1);", "true");
    expect_out(&jx, "cmp_145", "print(1 == 1);", "true");
    expect_out(&jx, "cmp_146", "print(1 != 1);", "false");
    expect_out(&jx, "cmp_147", "print(1.5 < 2);", "true");
    expect_out(&jx, "cmp_148", "print(1.5 <= 2);", "true");
    expect_out(&jx, "cmp_149", "print(1.5 > 2);", "false");
    expect_out(&jx, "cmp_150", "print(1.5 >= 2);", "false");
    expect_out(&jx, "cmp_151", "print(1.5 == 2);", "false");
    expect_out(&jx, "cmp_152", "print(1.5 != 2);", "true");
    expect_out(&jx, "cmp_153", "print(2 < 1.5);", "false");
    expect_out(&jx, "cmp_154", "print(2 <= 1.5);", "false");
    expect_out(&jx, "cmp_155", "print(2 > 1.5);", "true");
    expect_out(&jx, "cmp_156", "print(2 >= 1.5);", "true");
    expect_out(&jx, "cmp_157", "print(2 == 1.5);", "false");
    expect_out(&jx, "cmp_158", "print(2 != 1.5);", "true");
    expect_out(&jx, "cmp_159", "print(1.5 < 1.5);", "false");
    expect_out(&jx, "cmp_160", "print(1.5 <= 1.5);", "true");
    expect_out(&jx, "cmp_161", "print(1.5 > 1.5);", "false");
    expect_out(&jx, "cmp_162", "print(1.5 >= 1.5);", "true");
    expect_out(&jx, "cmp_163", "print(1.5 == 1.5);", "true");
    expect_out(&jx, "cmp_164", "print(1.5 != 1.5);", "false");
    expect_out(&jx, "cmp_165", "print(3 < 2.9);", "false");
    expect_out(&jx, "cmp_166", "print(3 <= 2.9);", "false");
    expect_out(&jx, "cmp_167", "print(3 > 2.9);", "true");
    expect_out(&jx, "cmp_168", "print(3 >= 2.9);", "true");
    expect_out(&jx, "cmp_169", "print(3 == 2.9);", "false");
    expect_out(&jx, "cmp_170", "print(3 != 2.9);", "true");
}

// ---------------------------------------------------------------------------
// functions (20 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_functions() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "call_nested", "function f(x){return x+1;} function g(x){return x*2;} print(f(g(5)));", "11");
    expect_out(&jx, "call_rec_fib", "function fib(n){ if(n<2){return n;} return fib(n-1)+fib(n-2); } print(fib(15));", "610");
    expect_out(&jx, "call_rec_fact", "function fact(n){ if(n<=1){return 1;} return n*fact(n-1); } print(fact(10));", "3628800");
    expect_out(&jx, "call_arr_arg", "function sum(a){ let s=0; for(let i=0;i<a.length;i=i+1){ s=s+a[i]; } return s; } print(sum([1,2,3,4,5]));", "15");
    expect_out(&jx, "call_arr_ret", "function mk(){ return [1,2,3]; } let a=mk(); print(a[0]+a[1]+a[2]);", "6");
    expect_out(&jx, "call_obj_chain", "function a(o){ return o.v+1; } function b(o){ return a(o)*2; } print(b({v:5}));", "12");
    expect_out(&jx, "fn_id", "function f(x){ return x; } print(f(42));", "42");
    expect_out(&jx, "fn_add", "function f(a,b){ return a+b; } print(f(3,4));", "7");
    expect_out(&jx, "fn_5params", "function f(a,b,c,d,e){ return a+b+c+d+e; } print(f(1,2,3,4,5));", "15");
    expect_out(&jx, "fn_7params", "function f(a,b,c,d,e,g,h){ return a+b+c+d+e+g+h; } print(f(1,2,3,4,5,6,7));", "28");
    expect_out(&jx, "fn_float_ret", "function f(){ return 3.14; } print(f());", "3.14");
    expect_out(&jx, "fn_float_param", "function f(x){ return x*2.0; } print(f(1.5));", "3");
    expect_out(&jx, "fn_rec", "function f(n){ if(n<=0){return 0;} return n+f(n-1); } print(f(100));", "5050");
    expect_out(&jx, "fn_bool_ret", "function f(x){ return x>0; } print(f(5)); print(f(0-1));", "true false");
    expect_out(&jx, "fn_arr_param", "function f(a){ return a[0]+a[1]; } print(f([10,20]));", "30");
    expect_out(&jx, "fn_obj_param", "function f(o){ return o.x*o.y; } print(f({x:3,y:4}));", "12");
    expect_out(&jx, "fn_nested_call", "function sq(x){ return x*x; } function cube(x){ return x*sq(x); } print(cube(3));", "27");
    expect_out(&jx, "fn_arrow2", "let f=(a,b)=>a+b; print(f(3,4));", "7");
    expect_out(&jx, "fn_arrow_float", "let f=(x)=>x*1.5; print(f(2));", "3");
    expect_out(&jx, "fn_higher", "function apply(f,x){ return f(x); } print(apply((n)=>n+1, 10));", "11");
}

// ---------------------------------------------------------------------------
// collections (18 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_collections() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "arr_read", "let a=[10,20,30]; print(a[0]); print(a[1]); print(a[2]);", "10 20 30");
    expect_out(&jx, "arr_write", "let a=[1,2,3]; a[1]=99; print(a[1]);", "99");
    expect_out(&jx, "arr_nested", "let a=[[1,2],[3,4]]; print(a[0][0]); print(a[1][1]);", "1 4");
    expect_out(&jx, "arr_nested3", "let a=[[[1],[2]],[[3],[4]]]; print(a[1][0][0]);", "3");
    expect_out(&jx, "arr_len", "let a=[1,2,3,4]; print(a.length);", "4");
    expect_out(&jx, "arr_neg", "let a=[0-5,10,0-3]; print(a[0]); print(a[2]);", "-5 -3");
    expect_out(&jx, "arr_float", "let a=[1.5,2.5,3.5]; print(a[0]); print(a[2]);", "1.5 3.5");
    expect_out(&jx, "arr_str", "let a=[\"a\",\"b\",\"c\"]; print(a[0]); print(a[2]);", "a c");
    expect_out(&jx, "arr_mixed_idx", "let a=[5,10,15,20]; let i=2; print(a[i]);", "15");
    expect_out(&jx, "arr_sum_obj", "let a=[{v:1},{v:2},{v:3}]; let s=0; for(let i=0;i<3;i=i+1){ s=s+a[i].v; } print(s);", "6");
    expect_out(&jx, "obj_read", "let o={a:1,b:2,c:3}; print(o.a); print(o.b); print(o.c);", "1 2 3");
    expect_out(&jx, "obj_write", "let o={a:1}; o.a=5; print(o.a);", "5");
    expect_out(&jx, "obj_nested", "let o={a:{b:{c:9}}}; print(o.a.b.c);", "9");
    expect_out(&jx, "obj_float_field", "let o={x:1.5,y:2.5}; print(o.x); print(o.y);", "1.5 2.5");
    expect_out(&jx, "obj_computed", "let o={a:1,b:2}; print(o[\"a\"]); print(o[\"b\"]);", "1 2");
    expect_out(&jx, "obj_arr_field", "let o={data:[1,2,3]}; print(o.data[1]);", "2");
    expect_out(&jx, "obj_many", "let o={a:1,b:2,c:3,d:4,e:5}; print(o.a+o.b+o.c+o.d+o.e);", "15");
    expect_out(&jx, "obj_field_arith", "let o={a:10,b:3}; print(o.a-o.b); print(o.a*o.b);", "7 30");
}

// ---------------------------------------------------------------------------
// mixed_edge (61 cases)
// ---------------------------------------------------------------------------

#[test]
fn hunt2_mixed_edge() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "mix_ca_sub_float", "let x=5; x-=2.5; print(x);", "2.5");
    expect_out(&jx, "mix_ca_mul_float", "let x=2; x*=1.5; print(x);", "3");
    expect_out(&jx, "mix_ca_div", "let x=10; x/=2; print(x);", "5");
    expect_out(&jx, "mix_ca_mod", "let x=10; x%=3; print(x);", "1");
    expect_out(&jx, "mix_ca_field", "let o={a:1}; o.a+=2.5; print(o.a);", "3.5");
    expect_out(&jx, "mix_ca_elem", "let a=[1,2,3]; a[0]+=0.5; print(a[0]);", "1.5");
    expect_out(&jx, "mix_preinc", "let x=5; print(++x); print(x);", "6 6");
    expect_out(&jx, "mix_predec", "let x=5; print(--x); print(x);", "4 4");
    expect_out(&jx, "mix_float_idx", "let a=[10,20,30,40]; let i=2.0; print(a[i]);", "30");
    expect_out(&jx, "mix_oob", "let a=[1,2,3]; print(a[5]);", "undefined");
    expect_out(&jx, "mix_oob_nested", "let a=[[1,2],[3,4]]; print(a[1][5]);", "undefined");
    expect_out(&jx, "mix_computed", "let o={a:1.5}; let k=\"a\"; print(o[k]);", "1.5");
    expect_out(&jx, "mix_computed_int", "let o={a:1,b:2}; let k=\"b\"; print(o[k]);", "2");
    expect_out(&jx, "mix_varcall", "function f(){ return 2.5; } let g=f; print(g());", "2.5");
    expect_out(&jx, "mix_varcall_int", "function f(x){ return x+1; } let g=f; print(g(10));", "11");
    expect_out(&jx, "mix_forof_str", "let a=[\"x\",\"y\"]; for(const s of a){ print(s); }", "x y");
    expect_out(&jx, "mix_forof_bool", "let a=[true,false]; for(const b of a){ print(b); }", "true false");
    expect_out(&jx, "mix_forof_float", "let a=[1.5,2.5]; for(const x of a){ print(x); }", "1.5 2.5");
    expect_out(&jx, "mix_loose_zerofalse", "print(0 == false);", "true");
    expect_out(&jx, "mix_truth_notundef", "print(!undefined);", "true");
    expect_out(&jx, "mix_truth_if_str", "let s=\"\"; if(s){print(1);}else{print(0);}", "0");
    expect_out(&jx, "mix_truth_if_nan", "if(0.0/0.0){print(1);}else{print(2);}", "2");
    expect_out(&jx, "mix_andor_float", "let x=0.5; print(x && 1);", "1");
    expect_out(&jx, "mix_or_float", "let x=0.0; print(x || 7);", "7");
    expect_out(&jx, "mix_xs_int_double", "let a=[1,2.5,3]; a[0]=9; print(a[0]);", "9");
    expect_out(&jx, "edge_forin_obj", "let o={a:1,b:2}; for(const k in o){ print(k); }", "a b");
    expect_out(&jx, "edge_tern_chain", "let x=2; print(x==1?10:x==2?20:30);", "20");
    expect_out(&jx, "edge_tern_arr", "let c=1; let a=[c?5:6, 7]; print(a[0]); print(a[1]);", "5 7");
    expect_out(&jx, "edge_and_val", "print(1 && 2); print(0 && 2);", "2 0");
    expect_out(&jx, "edge_or_val", "print(0 || 5); print(3 || 5);", "5 3");
    expect_out(&jx, "edge_cmp_and", "print(1<2 && 3<4); print(1<2 && 3>4);", "true false");
    expect_out(&jx, "edge_mod_neg", "print(0-7 % 2);", "-1");
    expect_out(&jx, "edge_mod_pos", "print(7 % 3);", "1");
    expect_out(&jx, "edge_bigloop", "let s=0; for(let i=0;i<1000;i=i+1){ s=s+i; } print(s);", "499500");
    expect_out(&jx, "edge_floatprec", "print(0.1 + 0.2);", "0.30000000000000004");
    expect_out(&jx, "edge_empty_fn", "function f(){} print(f());", "undefined");
    expect_out(&jx, "edge_ret_void", "function f(){ return; } print(f());", "undefined");
    expect_out(&jx, "edge_multi_ret", "function f(x){ if(x>0){return 1;} return 0-1; } print(f(5)); print(f(0-5));", "1 -1");
    expect_out(&jx, "edge_const", "const x=5; print(x);", "5");
    expect_out(&jx, "edge_const_arr", "const a=[1,2,3]; print(a[1]);", "2");
    expect_out(&jx, "edge_reassign", "let x=1; x=2; x=3; print(x);", "3");
    expect_out(&jx, "edge_shadow_block", "let x=1; { let x=2; print(x); } print(x);", "2 1");
    expect_out(&jx, "edge_neg_elem", "let a=[0-1, 0-2, 3]; print(a[0]); print(a[1]);", "-1 -2");
    expect_out(&jx, "edge_arr_len", "let a=[1,2,3,4,5]; print(a.length);", "5");
    expect_out(&jx, "edge_arr_len_nested", "let a=[[1,2],[3,4,5]]; print(a[0].length); print(a[1].length);", "2 3");
    expect_out(&jx, "edge_cmp_all", "print(1<2); print(1<=1); print(2>1); print(2>=2); print(1==1); print(1!=2);", "true true true true true true");
    expect_out(&jx, "edge_cmp_float", "print(1.5<2); print(2.5>=2.5); print(3.0>2.9);", "true true true");
    expect_out(&jx, "edge_unary_neg", "let x=5; print(0-x); print(0-3.5);", "-5 -3.5");
    expect_out(&jx, "edge_bool_combo", "print(true && true); print(true && false); print(true || false); print(!true);", "true false true false");
    expect_out(&jx, "edge_bool_not", "print(!0); print(!1); print(!5);", "true false false");
    expect_out(&jx, "mx2_float_in_obj_arith", "let o={a:1.5,b:2.5}; print(o.a+o.b);", "4");
    expect_out(&jx, "mx2_int_float_field", "let o={a:1,b:2.5}; print(o.a+o.b);", "3.5");
    expect_out(&jx, "mx2_arr_of_float_sum", "let a=[1.5,2.5,3.5]; let s=0.0; for(let i=0;i<3;i=i+1){ s=s+a[i]; } print(s);", "7.5");
    expect_out(&jx, "mx2_nested_loop_arr", "let m=[[1,2,3],[4,5,6]]; let s=0; for(let i=0;i<2;i=i+1){ for(let j=0;j<3;j=j+1){ s=s+m[i][j]; } } print(s);", "21");
    expect_out(&jx, "mx2_obj_in_arr_loop", "let a=[{v:1},{v:2},{v:3}]; let s=0; for(const o of a){ s=s+o.v; } print(s);", "6");
    expect_out(&jx, "mx2_cond_arith", "let x=5; print(x>0 ? x : 0-x);", "5");
    expect_out(&jx, "mx2_compound_field_float", "let o={v:1.5}; o.v+=1.5; print(o.v);", "3");
    expect_out(&jx, "mx2_bool_field_print", "let o={flag:true}; print(o.flag);", "true");
    expect_out(&jx, "mx2_null_field_print", "let o={n:null}; print(o.n);", "null");
    expect_out(&jx, "mx2_undef_arith", "let x=undefined; print(x+5);", "NaN");
    expect_out(&jx, "mx2_null_arith", "let x=null; print(x+5);", "5");
}
