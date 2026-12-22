//! Call / return cost-path contract suite.
//!
//! Every case below drives the real `jx` binary (located through
//! `CARGO_TARGET_DIR`) and asserts the exact stdout that node v22.24 prints for
//! the identical source. The suite exists because the VM's per-call work was
//! rewritten for cost — the fused numeric-leaf verdict is now cached per
//! function id, the env-chain read is memoized, and the return path dispatches
//! the promise-continuation family once instead of thirteen times. Each of
//! those shortcuts must be invisible: this file pins the observable semantics
//! that they could plausibly break.
//!
//! Groups:
//!   * `leaf`      — the fused `Const; binop; Ret` call path, including every
//!                   input for which fusing must NOT happen (string, BigInt,
//!                   object, non-numeric coercion, overflow widening).
//!   * `envread`   — the memoized environment read: shadowing, mutation between
//!                   reads, TDZ, `with`, `delete`, prototype fallthrough,
//!                   nested closures, per-call fresh env heads.
//!   * `returnctx` — a callee's value landing in every continuation shape the
//!                   return fast path recognizes, plus the shapes it must not.
//!   * `callsem`   — this-binding, `super`, `new`, call/apply/bind, Proxy
//!                   callees, cross-realm wrappers, exceptions, recursion
//!                   depth, generators and async suspension.
//!
//! Nothing here is pinned from jx itself: `node` produced every expected
//! string, and no assertion was relaxed to make a case pass.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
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
    let dir = std::env::temp_dir().join("jx_call_cost");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("cc_{}_{}_{}.js", std::process::id(), n, fnv(src)));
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
/// at once so one run shows the whole picture.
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
            "{} of {} call-cost cases disagree with node:\n\n{}",
            failures.len(),
            cases.len(),
            failures.join("\n")
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Fused numeric leaf: `function f(x){ return <op with one constant>; }`
// ---------------------------------------------------------------------------

const LEAF: &[(&str, &str, &str)] = &[
    ("leaf/add-int", "function one(x){return x+1;} print(one(41));", "42"),
    (
        "leaf/add-int-overflow-widens",
        "function one(x){return x+1;} print(one(2147483647));",
        "2147483648",
    ),
    (
        "leaf/add-int-underflow-widens",
        "function one(x){return x-1;} print(one(-2147483648));",
        "-2147483649",
    ),
    ("leaf/add-float", "function one(x){return x+1;} print(one(1.5));", "2.5"),
    ("leaf/add-neg-zero", "function one(x){return x+1;} print(one(-0));", "1"),
    (
        "leaf/add-string-falls-back",
        "function one(x){return x+1;} print(one('a'));",
        "a1",
    ),
    (
        "leaf/add-bool-falls-back",
        "function one(x){return x+1;} print(one(true));",
        "2",
    ),
    (
        "leaf/add-null-falls-back",
        "function one(x){return x+1;} print(one(null));",
        "1",
    ),
    (
        "leaf/add-undefined-nan",
        "function one(x){return x+1;} print(one(undefined));",
        "NaN",
    ),
    (
        "leaf/add-object-valueof",
        "function one(x){return x+1;} var o={valueOf:function(){return 10;}}; print(one(o));",
        "11",
    ),
    (
        "leaf/add-object-tostring-order",
        "function one(x){return x+1;} var log=''; var o={valueOf:function(){log+='v';return 1;},toString:function(){log+='s';return 'x';}}; print(one(o), log);",
        "2 v",
    ),
    (
        "leaf/add-bigint",
        "function one(x){return x+1;} try { print(one(1n)); } catch(e){ print(e.constructor.name); }",
        "TypeError",
    ),
    (
        "leaf/sub-const-right",
        "function s(x){return x-10;} print(s(3));",
        "-7",
    ),
    (
        "leaf/sub-const-left",
        "function s(x){return 10-x;} print(s(3));",
        "7",
    ),
    (
        "leaf/sub-float-precision",
        "function s(x){return x-1;} print(s(0.1));",
        "-0.9",
    ),
    (
        "leaf/mul-overflow-infinity",
        "function m(x){return x*3;} print(m(1e308));",
        "Infinity",
    ),
    ("leaf/mul-neg", "function m(x){return x*3;} print(m(-2));", "-6"),
    (
        "leaf/div-zero",
        "function d(x){return 2/x;} print(d(0), d(-0), d(4));",
        "Infinity -Infinity 0.5",
    ),
    ("leaf/mod", "function r(x){return x%5;} print(r(17), r(-17));", "2 -2"),
    (
        "leaf/mod-zero",
        "function r(x){return x%0;} print(r(5));",
        "NaN",
    ),
    (
        "leaf/leaf-is-exact-for-each-op",
        "function a(x){return x+7;} function b(x){return x-7;} function c(x){return x*7;} function d(x){return x/7;} function e(x){return x%7;} print(a(1),b(1),c(1),d(1),e(1));",
        "8 -6 7 0.14285714285714285 1",
    ),
    (
        "leaf/not-a-leaf-two-params",
        "function two(x,y){return x+1;} print(two(1,2));",
        "2",
    ),
    (
        "leaf/not-a-leaf-no-const",
        "function add(x,y){return x+y;} print(add(1,2));",
        "3",
    ),
    (
        "leaf/not-a-leaf-observable-body",
        "function one(x){return x+1;} var n=0; function two(x){n++;return x+1;} print(two(1), n);",
        "2 1",
    ),
    (
        "leaf/leaf-arg-is-fresh-each-call",
        "function one(x){return x+1;} var s=0; for(var i=0;i<5;i++){ s=one(s); } print(s);",
        "5",
    ),
    (
        "leaf/leaf-reentrant-through-valueof",
        "function one(x){return x+1;} var o={valueOf:function(){return one(1);}}; print(one(o));",
        "3",
    ),
];

// ---------------------------------------------------------------------------
// 2. Environment reads: the memoized `GetEnv` path.
// ---------------------------------------------------------------------------

const ENVREAD: &[(&str, &str, &str)] = &[
    (
        "env/global-read-loop",
        "var g=1; function f(){ var s=0; for(var i=0;i<10;i++){ s=s+g; } return s; } print(f());",
        "10",
    ),
    (
        "env/global-mutated-between-reads",
        "var g=1; function f(){ var s=0; for(var i=0;i<5;i++){ s=s+g; g=g+1; } return s; } print(f(), g);",
        "15 6",
    ),
    (
        "env/global-shadowed-by-local",
        "var g=1; function f(){ var g=2; return g; } print(f(), g);",
        "2 1",
    ),
    (
        "env/global-shadowed-in-block",
        "var g=1; function f(){ { let g=9; return g; } } print(f(), g);",
        "9 1",
    ),
    (
        "env/outer-closure-binding-mutated",
        "function mk(){ var n=0; return function(){ n=n+1; return n; }; } var c=mk(); print(c(),c(),c());",
        "1 2 3",
    ),
    (
        "env/two-levels-of-closure",
        "function a(){ var x=1; return function(){ var y=2; return function(){ return x+y; }; }; } print(a()()());",
        "3",
    ),
    (
        "env/fresh-env-head-per-call",
        "var g=5; function f(k){ var t=k*2; return function(){ return t+g; }; } print(f(1)(), f(2)());",
        "7 9",
    ),
    (
        "env/tdz-read-throws",
        "function f(){ try { return x; } catch(e){ return e.constructor.name; } let x=1; } print(f());",
        "ReferenceError",
    ),
    (
        "env/tdz-after-init-reads",
        "function f(){ let x=1; for(var i=0;i<3;i++){ x=x+1; } return x; } print(f());",
        "4",
    ),
    (
        "env/const-binding",
        "const k=3; function f(){ var s=0; for(var i=0;i<4;i++){ s=s+k; } return s; } print(f());",
        "12",
    ),
    (
        "env/with-shadows-global",
        "var g=1; function f(){ var o={g:7}; with(o){ return g; } } print(f(), g);",
        "7 1",
    ),
    (
        "env/with-unscopables-blocks",
        "var g=1; function f(){ var o={g:7}; o[Symbol.unscopables]={g:true}; with(o){ return g; } } print(f());",
        "1",
    ),
    (
        "env/global-function-called-in-loop",
        "function one(x){ return x+1; } function f(){ var s=0; for(var i=0;i<10;i++){ s=one(s); } return s; } print(f());",
        "10",
    ),
    (
        "env/global-function-reassigned",
        "function one(x){ return x+1; } function f(){ var s=0; for(var i=0;i<3;i++){ s=one(s); } return s; } var first=f(); one=function(x){return x+10;}; print(first, f());",
        "3 30",
    ),
    (
        "env/global-record-shape-change-invalidates",
        "function f(){ var s=0; for(var i=0;i<3;i++){ s=s+h; } return s; } h=2; print(f()); globalThis.extra=1; print(f(), extra); extra=extra+1; print(f(), extra); delete globalThis.extra; print(f(), typeof extra);",
        "6 6 1 6 2 6 undefined",
    ),
    (
        "env/prototype-name-is-not-a-binding",
        "function f(){ var s=0; for(var i=0;i<3;i++){ s=s+(typeof hasOwnProperty==='function'?1:0); } return s; } print(f());",
        "3",
    ),
    (
        "env/read-undefined-binding-is-not-missing",
        "var u; function f(){ var s=0; for(var i=0;i<3;i++){ s=s+(u===undefined?1:0); } return s; } print(f());",
        "3",
    ),
    (
        "env/global-getter-reads-each-time",
        "var hits=0; Object.defineProperty(globalThis,'gg',{get:function(){hits++;return hits;}}); function f(){ var s=0; for(var i=0;i<3;i++){ s=s+gg; } return s; } print(f(), hits);",
        "6 3",
    ),
    (
        "env/catch-binding-shadow",
        "var e='outer'; function f(){ try { throw 'inner'; } catch(e){ return e; } } print(f(), e);",
        "inner outer",
    ),
    (
        "env/function-name-self-reference",
        "function rec(n){ return n<=1?1:n*rec(n-1); } print(rec(5));",
        "120",
    ),
];

// ---------------------------------------------------------------------------
// 3. Return-value continuations: every shape the fast path recognizes, plus
//    the shapes it must leave alone.
// ---------------------------------------------------------------------------

const RETURNCTX: &[(&str, &str, &str)] = &[
    ("ret/call-to-dst", "function f(){return 3;} var a=f(); print(a);", "3"),
    ("ret/arith-operand", "function f(){return 3;} print(f()+1, f()*2, -f());", "4 6 -3"),
    ("ret/relational", "function f(){return 3;} print(f()<4, f()>=4);", "true false"),
    (
        "ret/equality",
        "function f(){return 3;} print(f()==3, f()===3, f()!=4);",
        "true true true",
    ),
    (
        "ret/bitwise",
        "function f(){return 6;} print(f()&3, f()|1, f()^1, f()<<1, f()>>1, f()>>>1);",
        "2 7 7 12 3 3",
    ),
    (
        "ret/condition",
        "function f(n){return n>0;} print(f(1)?'y':'n', f(-1)?'y':'n');",
        "y n",
    ),
    (
        "ret/property-key",
        "function f(){return 'k';} var o={k:9}; print(o[f()]);",
        "9",
    ),
    (
        "ret/property-read",
        "function f(){return {k:9};} print(f().k);",
        "9",
    ),
    (
        "ret/string-concat",
        "function f(){return 'x';} print(f()+'y');",
        "xy",
    ),
    (
        "ret/typeof",
        "function f(){return 1;} print(typeof f());",
        "number",
    ),
    (
        "ret/in-operator",
        "function f(){return 'k';} print(f() in {k:1});",
        "true",
    ),
    (
        "ret/setter-result-is-rhs",
        "var seen=0; var o={set p(v){seen=v;}}; function f(){return 5;} o.p=f(); print(seen, o.p=f());",
        "5 5",
    ),
    (
        "ret/call-chain-argument",
        "function g(x){return x+1;} function f(){return 1;} print(g(f()));",
        "2",
    ),
    (
        "ret/nested-call-results",
        "function g(x){return x*2;} function f(x){return x+1;} print(g(f(g(1))));",
        "6",
    ),
    (
        "ret/return-inside-finally-runs-finally",
        "function f(){ try { return 1; } finally { print('fin'); } } print(f());",
        "fin 1",
    ),
    (
        "ret/finally-overrides-return",
        "function f(){ try { return 1; } finally { return 2; } } print(f());",
        "2",
    ),
    (
        "ret/throw-through-caller",
        "function g(){ throw new TypeError('boom'); } function f(){ try { g(); } catch(e){ return e.message; } } print(f());",
        "boom",
    ),
    (
        "ret/return-from-catch",
        "function f(){ try { throw 1; } catch(e){ return e+1; } } print(f());",
        "2",
    ),
    (
        "ret/method-call-on-result",
        "function f(){return 'ab';} print(f().toUpperCase());",
        "AB",
    ),
    (
        "ret/void-call",
        "function f(){return 1;} print(void f());",
        "undefined",
    ),
];

// ---------------------------------------------------------------------------
// 4. Call semantics that the cost work must not disturb.
// ---------------------------------------------------------------------------

const CALLSEM: &[(&str, &str, &str)] = &[
    (
        "sem/this-method",
        "var o={v:7,m:function(){return this.v;}}; print(o.m());",
        "7",
    ),
    (
        "sem/this-unbound-sloppy-is-global",
        "var v=1; function f(){ return typeof this; } print(f());",
        "object",
    ),
    (
        "sem/this-strict-undefined",
        "'use strict'; function f(){ return this===undefined; } print(f());",
        "true",
    ),
    (
        "sem/this-primitive-boxed-sloppy",
        "function f(){ return typeof this; } print(f.call(5));",
        "object",
    ),
    (
        "sem/this-primitive-strict-unboxed",
        "'use strict'; function f(){ return typeof this; } print(f.call(5));",
        "number",
    ),
    (
        "sem/call-apply-bind",
        "function f(a,b){return this.v+a+b;} var o={v:1}; print(f.call(o,2,3), f.apply(o,[2,3]), f.bind(o,2)(3));",
        "6 6 6",
    ),
    (
        "sem/bound-this-wins",
        "function f(){return this.v;} var o={v:1}; var g=f.bind(o); var p={v:2}; print(g.call(p));",
        "1",
    ),
    (
        "sem/new-basic",
        "function C(x){ this.x=x; } var c=new C(3); print(c.x, c instanceof C);",
        "3 true",
    ),
    (
        "sem/new-returns-object",
        "function C(){ this.x=1; return {y:2}; } var c=new C(); print(c.y, c.x);",
        "2 undefined",
    ),
    (
        "sem/new-ignores-primitive",
        "function C(){ this.x=1; return 5; } print(new C().x);",
        "1",
    ),
    (
        "sem/class-ctor-and-super",
        "class A{ constructor(x){ this.x=x; } m(){ return this.x+1; } } class B extends A{ constructor(x){ super(x*2); } m(){ return super.m()+1; } } print(new B(3).m());",
        "8",
    ),
    (
        "sem/derived-must-call-super",
        "class A{} class B extends A{ constructor(){ } } try { new B(); } catch(e){ print(e.constructor.name); }",
        "ReferenceError",
    ),
    (
        "sem/proxy-apply-trap",
        "var log=''; var p=new Proxy(function(x){return x+1;},{apply:function(t,th,a){log+='A';return Reflect.apply(t,th,a)*2;}}); print(p(1), log);",
        "4 A",
    ),
    (
        "sem/proxy-get-then-call",
        "var p=new Proxy({m:function(){return 5;}},{get:function(t,k){return t[k];}}); print(p.m());",
        "5",
    ),
    (
        "sem/revoked-proxy-throws",
        "var r=Proxy.revocable(function(){return 1;},{}); r.revoke(); try { r.proxy(); } catch(e){ print(e.constructor.name); }",
        "TypeError",
    ),
    (
        "sem/shadowrealm-evaluate",
        "var sr=new ShadowRealm(); print(sr.evaluate('1+2'));",
        "3",
    ),
    (
        "sem/shadowrealm-wrapped-function",
        "var sr=new ShadowRealm(); var f=sr.evaluate('(function(x){return x*2;})'); print(f(21));",
        "42",
    ),
    (
        "sem/recursion-depth-rangeerror",
        "function f(n){ return f(n+1); } try { f(0); } catch(e){ print(e.constructor.name); }",
        "RangeError",
    ),
    (
        "sem/recursion-sum",
        "function f(n){ return n===0?0:n+f(n-1); } print(f(500));",
        "125250",
    ),
    (
        "sem/generator-basic",
        "function* g(){ yield 1; yield 2; return 3; } var it=g(); print(it.next().value, it.next().value, JSON.stringify(it.next()));",
        "1 2 {\"value\":3,\"done\":true}",
    ),
    (
        "sem/generator-no-body-before-next",
        "var log=''; function* g(){ log+='body'; yield 1; } var it=g(); log+='after'; print(log, it.next().value);",
        "after 1",
    ),
    (
        "sem/generator-throw-into",
        "function* g(){ try { yield 1; } catch(e){ print('caught',e); } } var it=g(); it.next(); it.throw('x');",
        "caught x",
    ),
    (
        "sem/async-await-order",
        "var log=''; async function f(){ log+='a'; await null; log+='b'; return 1; } f().then(function(v){ log+=v; print(log); }); log+='c';",
        "acb1",
    ),
    (
        "sem/promise-then-chain",
        "Promise.resolve(1).then(function(v){return v+1;}).then(function(v){ print(v); });",
        "2",
    ),
    (
        "sem/arguments-object",
        "function f(a,b){ return arguments.length+':'+arguments[0]+':'+a; } print(f(1,2,3));",
        "3:1:1",
    ),
    (
        "sem/rest-params",
        "function f(a,...r){ return a+':'+r.join(','); } print(f(1,2,3));",
        "1:2,3",
    ),
    (
        "sem/default-params",
        "function f(a,b=a+1){ return a+b; } print(f(1));",
        "3",
    ),
    (
        "sem/getter-method-call",
        "var o={ get m(){ return function(){ return 4; }; } }; print(o.m());",
        "4",
    ),
    (
        "sem/constructor-returning-function",
        "function C(){ return function(){ return 9; }; } print(new C()());",
        "9",
    ),
    (
        "sem/call-on-function-prototype",
        "print(typeof Function.prototype.call.call(function(){return 1;}));",
        "number",
    ),
];

// ---------------------------------------------------------------------------

#[test]
fn fused_numeric_leaf_is_exact() {
    check(LEAF);
}

#[test]
fn environment_read_memo_is_transparent() {
    check(ENVREAD);
}

#[test]
fn return_continuations_are_unchanged() {
    check(RETURNCTX);
}

#[test]
fn call_semantics_are_unchanged() {
    check(CALLSEM);
}
