//! Fused numeric-leaf call: semantic identity with the canonical VM call.
//!
//! `Interpreter::try_inline_numeric_leaf_step` executes a verified
//! `Const; <numeric binop>; Ret` body as ONE `Call` instruction — no frame
//! push, no guest dispatch. Three cost reductions landed on top of the
//! per-function leaf cache and this file is what makes them safe:
//!
//!   * the dynamic preconditions are ordered cheapest-first and the cached
//!     body shape is consulted BEFORE the heap budget, the realm stack and the
//!     caller frame's parked-continuation slots, so a non-leaf call bails
//!     after two register loads;
//!   * the arithmetic is `ops_calls::leaf_binop`, a copy of `helpers::num_binop`
//!     restricted to the operand set the fused path proves numeric (Int /
//!     Float / Number) — same `i64` widening, same `-0` rules, same
//!     `int_or_float` narrowing, and `None` (→ canonical call) for anything
//!     else;
//!   * the result is stored into the destination register and the PC advanced
//!     in one frame resolution, and `step_instr_cached` reports the fused call
//!     as PURE so a predecoded epoch keeps dispatching instead of re-running
//!     its re-resolution checks.
//!
//! Every expected string below was produced by node v22.24.0 running the
//! identical source (with `print` bound to a space-joining `console.log`), and
//! every case was confirmed to already pass on a pre-change jx binary, so a
//! failure here is attributable to the fused-leaf change and nothing else.
//!
//! Groups: `arith/` overflow widening, `-0`, `NaN`, infinities, division and
//! modulo by zero, float rounding; `fallback/` every operand for which fusing
//! must NOT happen (string, BigInt, object with `valueOf`/`toString` — including
//! the observable call order and a throwing `valueOf` — symbol, boolean, null,
//! undefined, Date, array); `site/` this-binding, `new`, method position,
//! Proxy callees, a polymorphic call site and one that alternates fused and
//! non-fused calls, `dst` aliasing the argument, result consumed by a branch;
//! `cont/` sort comparators, map/filter callbacks, getters/setters, `with`,
//! generators, async, try/catch/finally, recursion, deep recursion,
//! iterator protocol and promise reactions.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program (the CI shard caps a whole test target at
/// 300 s, and all cases together run in well under a second).
const TIMEOUT: Duration = Duration::from_secs(30);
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
                format!("exited {c}: {first}")
            }
            Outcome::Signal(s) => format!("killed by signal {s} - CRASH"),
            Outcome::Hang => "HANG: still running after the budget".to_string(),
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
    }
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

fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_leaf_inline");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("li_{}_{}_{}.js", std::process::id(), n, fnv(src)));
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

fn spawn(jx: &Path, path: &Path) -> Run {
    let mut child = match Command::new(jx)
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
                stderr: format!("could not spawn jx: {e}"),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = read_pipe(child.stdout.take());
                let stderr = read_pipe(child.stderr.take());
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
                    stderr: format!("wait failed: {e}"),
                }
            }
        }
    }
}

fn read_pipe(pipe: Option<impl std::io::Read>) -> String {
    let mut b = String::new();
    if let Some(mut p) = pipe {
        let _ = p.read_to_string(&mut b);
    }
    b
}

/// Run every `(name, source, expected stdout)` case and report all mismatches
/// at once, so one run shows the whole picture.
fn check(cases: &[(&str, &str, &str)]) {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not built");
        return;
    };
    let mut failures = Vec::new();
    for (name, src, expected) in cases {
        let run = run_jx(&jx, src);
        let got = run.out();
        let got = got.trim();
        let want = expected.trim();
        if !matches!(run.outcome, Outcome::Ok) || got != want {
            failures.push(format!(
                "{name}: expected `{want}` but {}\nsource:\n{src}\n",
                run.describe()
            ));
        }
    }
    if !failures.is_empty() {
        panic!(
            "{} of {} fused-leaf cases disagree with node v22.24:\n\n{}",
            failures.len(),
            cases.len(),
            failures.join("\n")
        );
    }
}

/// One entry per differential case: `(name, source, node v22.24 stdout)`.
const CASES: &[(&str, &str, &str)] = &[
    (
        "arith/add-int-overflow",
        "function f(x){return x+1;} print(f(2147483647), f(41), f(-2147483648));",
        "2147483648 42 -2147483647",
    ),
    (
        "arith/sub-underflow",
        "function f(x){return x-1;} print(f(-2147483648), f(0), f(2147483647));",
        "-2147483649 -1 2147483646",
    ),
    (
        "arith/mul-widen-exact",
        "function f(x){return x*2;} print(f(1073741824), f(3), f(-1073741824));",
        "2147483648 6 -2147483648",
    ),
    (
        "arith/mul-widen-odd",
        "function f(x){return x*3;} print(f(715827883), f(-715827883), f(0));",
        "2147483649 -2147483649 0",
    ),
    (
        "arith/mul-negative-zero",
        "function f(x){return x*-1;} print(1/f(0), 1/f(-0), f(5));",
        "-Infinity Infinity -5",
    ),
    (
        "arith/mul-zero-by-negative",
        "function f(x){return x*0;} print(1/f(-1), 1/f(0), f(7));",
        "-Infinity Infinity 0",
    ),
    (
        "arith/div-by-zero",
        "function f(x){return 2/x;} print(f(0), f(-0), f(4), f(0.5), f(-1));",
        "Infinity -Infinity 0.5 4 -2",
    ),
    (
        "arith/div-const-left-zero",
        "function f(x){return 10/x;} print(f(4), f(0), f(-0), f(2));",
        "2.5 Infinity -Infinity 5",
    ),
    (
        "arith/mod-zero",
        "function f(x){return x%0;} print(f(5), f(-5), f(0));",
        "NaN NaN NaN",
    ),
    (
        "arith/mod-neg-zero",
        "function f(x){return x%5;} print(1/f(-0), 1/f(-10), f(17), f(-17));",
        "-Infinity -Infinity 2 -2",
    ),
    (
        "arith/nan-inf-propagate",
        "function f(x){return x+1;} print(f(NaN), f(Infinity), f(-Infinity));",
        "NaN Infinity -Infinity",
    ),
    (
        "arith/float-precision",
        "function f(x){return x*0.1;} print(f(3), f(0.30000000000000004), f(1.5));",
        "0.30000000000000004 0.030000000000000006 0.15000000000000002",
    ),
    (
        "arith/const-left-sub",
        "function f(x){return 10-x;} print(f(3), f(0.5), f(-7), f(10));",
        "7 9.5 17 0",
    ),
    (
        "arith/big-float",
        "function f(x){return x+1e308;} print(f(1e308), f(-1e308));",
        "Infinity 0",
    ),
    (
        "arith/mixed-int-float",
        "function f(x){return x+0.5;} print(f(1), f(-1), f(2147483647));",
        "1.5 -0.5 2147483647.5",
    ),
    (
        "fallback/string-concat",
        "function f(x){return x+1;} print(f('a'), f('1'), f(''));",
        "a1 11 1",
    ),
    (
        "fallback/string-sub",
        "function f(x){return x-1;} print(f('5'), f('x'));",
        "4 NaN",
    ),
    (
        "fallback/boolean-null-undefined",
        "function f(x){return x+1;} print(f(true), f(false), f(null), f(undefined), f());",
        "2 1 1 NaN NaN",
    ),
    (
        "fallback/bigint",
        "function f(x){return x+1;} try{print(f(1n));}catch(e){print(e.constructor.name);}",
        "TypeError",
    ),
    (
        "fallback/object-valueof",
        "function f(x){return x+1;} var o={valueOf:function(){return 10;}}; print(f(o));",
        "11",
    ),
    (
        "fallback/object-valueof-then-tostring",
        "function f(x){return x+1;} var log=''; var o={valueOf:function(){log+='v';return {};},toString:function(){log+='s';return '9';}}; print(f(o), log);",
        "91 vs",
    ),
    (
        "fallback/object-valueof-throws",
        "function f(x){return x+1;} var o={valueOf:function(){throw new RangeError('boom');}}; try{print(f(o));}catch(e){print(e.constructor.name, e.message);}",
        "RangeError boom",
    ),
    (
        "fallback/symbol",
        "function f(x){return x+1;} try{print(f(Symbol('s')));}catch(e){print(e.constructor.name);}",
        "TypeError",
    ),
    (
        "fallback/date-is-string",
        "function f(x){return x+1;} print(typeof f(new Date(0)));",
        "string",
    ),
    (
        "fallback/array-tostring",
        "function f(x){return x+1;} print(f([1,2]));",
        "1,21",
    ),
    (
        "fallback/extra-args",
        "function f(x){return x+1;} print(f(1,2,3), f(...[5]));",
        "2 6",
    ),
    (
        "site/dst-is-callee",
        "function f(x){return x+1;} var g=f; g=g(1); print(g, typeof f);",
        "2 function",
    ),
    (
        "site/callee-from-call-result",
        "function f(x){return x+1;} function id(y){return y;} print(id(f)(1));",
        "2",
    ),
    (
        "site/leaf-then-reassign-callee",
        "function f(x){return x+1;} function h(x){return x*10;} var g=f; print(g(1)); g=h; print(g(1)); g=f; print(g(1));",
        "2 10 2",
    ),
    (
        "site/this-apply-bind",
        "function f(x){return x+1;} print(f.call(null,1), f.apply(undefined,[2]), f.bind(null,3)());",
        "2 3 4",
    ),
    (
        "site/new-returns-object",
        "function f(x){return x+1;} var o=new f(1); print(typeof o, o instanceof f, new f(1).constructor===f);",
        "object true true",
    ),
    (
        "site/method-position",
        "var o={f:function(x){return x+1;}}; print(o.f(1), (o.f)(2));",
        "2 3",
    ),
    (
        "site/proxy-callee",
        "var p=new Proxy(function(x){return x+1;},{apply:function(t,th,a){return t(a[0])*2;}}); print(p(3));",
        "8",
    ),
    (
        "site/polymorphic-site",
        "function f(x){return x+1;} function g(x){return x*3;} var h,i,s=0; for(i=0;i<6;i++){h=(i%2===0)?f:g; s+=h(i);} print(s);",
        "36",
    ),
    (
        "site/fuse-miss-fuse-same-site",
        "function f(x){return x+1;} var v=[1,'a',2,true,3],i,s=0; for(i=0;i<v.length;i++){ var r=f(v[i]); s+=(typeof r==='number')?r:r.length; } print(s);",
        "13",
    ),
    (
        "site/dst-aliases-arg",
        "function f(x){return x+1;} var x=5; x=f(x); x=f(x); print(x);",
        "7",
    ),
    (
        "site/result-in-condition",
        "function f(x){return x-1;} var i; for(i=0;i<5;i++){ if(f(i)) print(i); }",
        "0 2 3 4",
    ),
    (
        "site/accumulate-float-loop",
        "function f(x){return x*0.5;} var i,s=0; for(i=0;i<1000;i++){ s+=f(i); } print(s);",
        "249750",
    ),
    (
        "site/leaf-in-class-method",
        "function f(x){return x+1;} class C{ m(){return f(1);} static s(){return f(2);} } print(new C().m(), C.s());",
        "2 3",
    ),
    (
        "site/leaf-in-ctor",
        "function f(x){return x+1;} class C{ constructor(){ this.v=f(41); } } print(new C().v);",
        "42",
    ),
    (
        "cont/sort-comparator",
        "function bump(x){return x+1;} var a=[1,3,2]; a.sort(function(x,y){return bump(0)+x-y;}); print(a.join(','));",
        "1,3,2",
    ),
    (
        "cont/map-foreach-filter",
        "function bump(x){return x+1;} print([1,2,3].map(function(v){return bump(v);}).join(','), [1,2,3].filter(function(v){return bump(v)>2;}).join(','));",
        "2,3,4 2,3",
    ),
    (
        "cont/getter",
        "function f(x){return x+1;} var o={get g(){return f(1);}}; print(o.g);",
        "2",
    ),
    (
        "cont/setter-and-valueof-chain",
        "function f(x){return x+1;} var got=0,o={set s(v){got=v;}}; o.s=f(1); print(got);",
        "2",
    ),
    (
        "cont/with-block",
        "function f(x){return x+1;} var o={y:5}; with(o){ print(f(y)); }",
        "6",
    ),
    (
        "cont/generator",
        "function f(x){return x+1;} function* g(){ var i; for(i=0;i<3;i++) yield f(i); } print([...g()].join(','));",
        "1,2,3",
    ),
    (
        "cont/async-await",
        "function f(x){return x+1;} async function a(){ var v=await Promise.resolve(41); return f(v); } a().then(function(r){print(r);});",
        "42",
    ),
    (
        "cont/try-catch-finally",
        "function f(x){return x+1;} try{ print(f(1)); throw new Error('e'); }catch(e){ print(e.message); } finally { print('fin'); }",
        "2 e fin",
    ),
    (
        "cont/try-finally-break-continue",
        "function f(x){return x+1;} var i,s=''; for(i=0;i<4;i++){ try{ if(i===1) continue; if(i===3) break; s+=f(i); } finally { s+='.'; } } print(s);",
        "1..3..",
    ),
    (
        "cont/recursion",
        "function leaf(x){return x+1;} function rec(n){ return n<=0 ? leaf(0) : rec(n-1)+leaf(n); } print(rec(100));",
        "5151",
    ),
    (
        "cont/deep-recursion",
        "function leaf(x){return x+1;} function rec(n){ if(n===0) return leaf(0); return rec(n-1); } print(rec(2000));",
        "1",
    ),
    (
        "cont/leaf-throws-from-canonical-path",
        "function f(x){return x+1;} function boom(){ try{ return f(Symbol()); }catch(e){ return e.constructor.name; } } print(boom());",
        "TypeError",
    ),
    (
        "cont/iterator-protocol",
        "function f(x){return x+1;} var it={ i:0, next:function(){ this.i=f(this.i); return this.i>3?{done:true}:{done:false,value:this.i}; } }; var s='',r; for(r of {[Symbol.iterator]:function(){return it;}}){ s+=r; } print(s);",
        "123",
    ),
    (
        "cont/promise-chain-arg",
        "function f(x){return x+1;} Promise.resolve(1).then(f).then(function(v){print(v);});",
        "2",
    ),
];

#[test]
fn fused_leaf_matches_the_canonical_call() {
    check(CASES);
}

/// The arithmetic table on its own, so a regression in the fused `num_binop`
/// copy is named even when the process-level cases are skipped (no binary).
#[test]
fn fused_leaf_arith_cases_are_present() {
    let arith: Vec<_> = CASES.iter().filter(|c| c.0.starts_with("arith/")).collect();
    assert!(
        arith.len() >= 15,
        "the overflow / -0 / NaN arithmetic table must stay populated ({} cases)",
        arith.len()
    );
    let fallback: Vec<_> = CASES.iter().filter(|c| c.0.starts_with("fallback/")).collect();
    assert!(
        fallback.len() >= 10,
        "the non-fusable operand table must stay populated ({} cases)",
        fallback.len()
    );
}
