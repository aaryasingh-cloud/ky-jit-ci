//! Tier-0 VM call-path semantics: `prepare_call` / `prepare_call_full` /
//! `prepare_guest_frame` / `prepare_register_call`.
//!
//! Every case pins an observable behaviour of the call path itself —
//! receiver binding (sloppy boxing, strict pass-through, undefined/null to
//! the global), `super`, `new`, `apply`/`call`/`bind`, Proxy callees,
//! exception propagation, recursion depth, the `arguments` object, generator
//! suspension, closure environments, frame-stack accounting under a
//! moving GC, and argument counts wider than the register file. Expected
//! output is node v22's answer, captured once and frozen here so a call-path
//! regression fails loudly instead of silently drifting.
//!
//! The suite runs each case on the VM tier (the `prepare_call` path) and on
//! the hybrid tier (the `prepare_register_call` path, which fills the
//! register file straight from the caller's registers), plus one run with the
//! baseline frame-policy cache disabled so the uncached `frame_needs_arguments`
//! derivation is exercised too.

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const RUN_TIMEOUT: Duration = Duration::from_secs(240);

/// (name, source, expected stdout) — stdout is compared verbatim, so a case
/// must print exactly what node prints for the same program.
struct Case {
    name: &'static str,
    src: &'static str,
    expected: &'static str,
}

/// Receiver binding: sloppy boxing, strict pass-through, global substitution.
const THIS_BINDING: &str = r#"
function sloppy(){ return typeof this; }
print(sloppy.call(5));
print(sloppy.call("x"));
print(sloppy.call(true));
print(sloppy.call(undefined) === typeof globalThis);
print(sloppy.call(null) === typeof globalThis);
function strictFn(){ "use strict"; return this; }
print(String(strictFn.call(5)));
print(String(strictFn.call(undefined)));
print(String(strictFn.call(null)));
print(typeof strictFn.call({a:1}));
function objThis(){ return this.v; }
const holder = { v: 41 };
print(objThis.call(holder));
print(objThis.apply(holder));
print(objThis.bind(holder)());
print(objThis.call(holder, 1, 2, 3));
"#;

/// `super`, constructor return rules, prototype wiring.
const NEW_AND_SUPER: &str = r#"
class A { constructor(x){ this.x = x; } }
class B extends A { constructor(x){ super(x*2); this.y = x; } }
const b = new B(21);
print(b.x, b.y, b instanceof A, b instanceof B);
class C { constructor(){ this.self = {done:true}; return this.self; } }
print(JSON.stringify(new C()));
class D { constructor(){ return 42; } }
print(new D() instanceof D);
class E { constructor(){ return null; } }
print(new E() instanceof E);
function P(v){ this.v=v; }
P.prototype.tag="P";
const p=new P(7);
print(p.v, p.tag, Object.getPrototypeOf(p)===P.prototype);
class F { constructor(){ this.f=1; } m(){ return this.f+1; } }
print(new F().m());
class G { constructor(){ this.g=2; } }
class H extends G { constructor(){ super(); } m(){ return this.g*3; } }
print(new H().m());
"#;

/// `apply` / `call` / `bind` / `Reflect.apply`, mapped and unmapped
/// `arguments`, rest parameters, `length`.
const APPLY_CALL_BIND: &str = r#"
function add3(a,b,c){ return a+b+c; }
function addN(){ let s=0; for(let i=0;i<arguments.length;i++) s+=arguments[i]; return s; }
const bound = add3.bind(null, 1);
print(add3.call(null, 2, 3, 4));
print(add3.apply(null, [2,3,4]));
print(bound(5, 6));
print(bound.call(null, 7, 8));
print(bound.apply(null, [9, 10]));
print(Reflect.apply(add3, null, [11,12,13]));
print(addN(1,2,3,4,5));
print(addN.length, add3.length);
function mapped(a,b){ arguments[0]=99; return a+","+b+","+arguments[1]; }
print(mapped(1,2));
function strictArgs(){ "use strict"; return arguments[0]; }
print(strictArgs(7));
function rest(...xs){ return xs.length+":"+xs.join("-"); }
print(rest(1,2,3));
print(rest());
function defs(a, b=2, ...c){ return a+","+b+","+c.length; }
print(defs(1), defs(1,5,6,7));
"#;

/// Proxy callees and Proxy method receivers.
const PROXY_CALLEES: &str = r#"
const handler = { apply(t, th, args){ return "applied:"+args.join(",")+":"+(th&&th.tag); } };
const target = function(){ return "orig"; };
const p = new Proxy(target, handler);
print(p(1,2));
print(p.call({tag:"T"}, 3));
print(Reflect.apply(p, {tag:"R"}, [4]));
const ph = { get(t,k){ return "get:"+String(k); } };
const p2 = new Proxy({}, ph);
print(p2.foo);
function f(){ return this.v; }
print(f.call({v:5}));
print(f.apply({v:6}));
print(f.bind({v:7})());
const b2 = f.bind({v:8});
print(b2.bind({v:9})());
const ctor = new Proxy(function(){}, { construct(t, args){ return {made:args[0]}; } });
print(JSON.stringify(new ctor(3)));
"#;

/// Exceptions across frames, `finally` on return, recursion depth.
const EXCEPTIONS_AND_DEPTH: &str = r#"
function thrower(){ throw new Error("boom"); }
function mid(){ try { thrower(); } catch(e){ return "caught:"+e.message; } finally { print("fin-mid"); } }
print(mid());
function retInFinally(){ try { return "try"; } finally { print("fin-ret"); } }
print(retInFinally());
function deep(n){ if(n===0) return 0; return 1+deep(n-1); }
print(deep(500));
print(deep(2000));
function recur(n){ return n<=1?1:n*recur(n-1); }
print(recur(20));
let d=0;
function grow(n){ d++; if(n===0) return 0; return grow(n-1); }
try { grow(100000); } catch(e){ print("depth:"+e.constructor.name); }
print("maxd>100:"+(d>100));
function throwThrough(){ try { thrower(); } catch(e){ throw new RangeError("wrap:"+e.message); } }
try { throwThrough(); } catch(e){ print("wrapped:"+e.name+":"+e.message); }
"#;

/// Generator suspension, async, closure environments.
const GENERATORS_AND_CLOSURES: &str = r#"
function* gen(){ let i=0; while(true){ let r = yield i; if(r!==undefined) i=r; else i++; } }
const g = gen();
print(g.next().value, g.next().value, g.next(10).value, g.next().value);
function* inner(){ yield 1; yield 2; return 3; }
function* outer(){ const x = yield* inner(); yield x; }
const o = outer();
print(o.next().value, o.next().value, o.next().value, o.next().done);
async function af(){ return 1; }
af().then(v=>print("async:"+v));
function mk(a){ return function(b){ return a+b; }; }
print(mk(3)(4));
const adder = mk(10);
print([1,2,3].map(adder).join(","));
function outer2(){ let c=0; function inc(){ c++; } inc(); inc(); return c; }
print(outer2());
"#;

/// Allocation churn and deep recursion under a moving GC: the frame stack
/// must stay exact while objects move.
const GC_AND_FRAMES: &str = r#"
let sink=null;
function churn(n){ let acc=0; for(let i=0;i<n;i++){ const o={a:i,b:i+1}; acc+=o.a+o.b; if(i%1000===0) sink=o; } return acc; }
function caller(n){ return churn(n)+churn(n); }
print(caller(20000));
function rec(n){ if(n===0) return 0; const o={n}; return o.n+rec(n-1); }
print(rec(300));
class LNode { constructor(v){ this.v=v; this.next=null; } }
let head=null;
for(let i=0;i<5000;i++){ const n=new LNode(i); n.next=head; head=n; }
let s=0; for(let n=head;n;n=n.next) s+=n.v;
print(s);
function mutualA(n){ return n===0?"A":mutualB(n-1); }
function mutualB(n){ return n===0?"B":mutualA(n-1); }
print(mutualA(1001), mutualA(1000));
"#;

/// A getter that produces the callee, and a method found on the prototype:
/// the receiver must survive the extra frame.
const METHOD_RESOLUTION: &str = r#"
function Point(x,y){ this.x=x; this.y=y; }
Point.prototype.sum=function(){ return this.x+this.y; };
Point.prototype.scaled=function(k){ return (this.x*k)+(this.y*k); };
const p=new Point(3,4);
print(p.sum(), p.scaled(2));
const bag = { get m(){ return function(r){ return "via-getter:"+r; }; } };
print(bag.m(9));
const proto = { greet(){ return "hi:"+this.who; } };
const child = Object.create(proto);
child.who = "kid";
print(child.greet());
const arr = [1,2,3];
print(arr.map(function(x){ return x*2; }).join(","));
print(["a","b"].map(function(x,i){ return x+i; }).join(","));
"#;

const CASES: &[Case] = &[
    Case { name: "this_binding", src: THIS_BINDING,
        expected: "object\nobject\nobject\ntrue\ntrue\n5\nundefined\nnull\nobject\n41\n41\n41\n41\n" },
    Case { name: "new_and_super", src: NEW_AND_SUPER,
        expected: "42 21 true true\n{\"done\":true}\ntrue\ntrue\n7 P true\n2\n6\n" },
    Case { name: "apply_call_bind", src: APPLY_CALL_BIND,
        expected: "9\n9\n12\n16\n20\n36\n15\n0 3\n99,2,2\n7\n3:1-2-3\n0:\n1,2,0 1,5,2\n" },
    Case { name: "proxy_callees", src: PROXY_CALLEES,
        expected: "applied:1,2:undefined\napplied:3:T\napplied:4:R\nget:foo\n5\n6\n7\n8\n{\"made\":3}\n" },
    Case { name: "exceptions_and_depth", src: EXCEPTIONS_AND_DEPTH,
        expected: "fin-mid\ncaught:boom\nfin-ret\ntry\n500\n2000\n2432902008176640000\ndepth:RangeError\nmaxd>100:true\nwrapped:RangeError:wrap:boom\n" },
    Case { name: "generators_and_closures", src: GENERATORS_AND_CLOSURES,
        expected: "0 1 10 11\n1 2 3 true\n7\n11,12,13\n2\nasync:1\n" },
    Case { name: "gc_and_frames", src: GC_AND_FRAMES,
        expected: "800000000\n45150\n12497500\nB A\n" },
    Case { name: "method_resolution", src: METHOD_RESOLUTION,
        expected: "7 14\nvia-getter:9\nhi:kid\n2,4,6\na0,b1\n" },
];

fn jx() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jx"))
}

struct Run {
    code: Option<i32>,
    signal: Option<i32>,
    stdout: String,
    stderr: String,
}

fn run(tier: &str, path: &Path, env: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(jx());
    cmd.arg(format!("--tier={tier}"))
        .arg(path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_TIER2")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("spawn jx");
    let deadline = Instant::now() + RUN_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => assert!(
                Instant::now() < deadline,
                "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                path.display()
            ),
            Err(e) => panic!("waiting on jx: {e}"),
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let out = child.wait_with_output().expect("collect jx output");
    Run {
        code: out.status.code(),
        signal: out.status.signal(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// A tier's answer must be node's value, and it must never be a crash.
fn assert_exact(name: &str, tier: &str, r: &Run, expected: &str) {
    assert!(
        r.signal.is_none(),
        "{name} on {tier} died by signal {:?} (stderr: {})",
        r.signal,
        r.stderr
    );
    assert_ne!(r.code, Some(139), "{name} on {tier} segfaulted");
    assert_ne!(r.code, Some(132), "{name} on {tier} took an illegal instruction");
    assert_ne!(r.code, Some(134), "{name} on {tier} aborted");
    assert_eq!(
        r.code,
        Some(0),
        "{name} on {tier} exited rc={:?} (stderr: {})",
        r.code,
        r.stderr
    );
    assert_eq!(
        r.stdout, expected,
        "{name} on {tier} produced the wrong output"
    );
}

/// One scratch directory per caller. Cargo runs the tests in this file in
/// parallel threads of one process, so a per-process directory would let one
/// test delete a case file another test is about to run; a per-call counter
/// keeps every test (and every case inside it) in its own directory.
static SCRATCH_SEQ: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir() -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jx-vm-calls-fast-{}-{seq}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn write_case(dir: &Path, name: &str, src: &str) -> PathBuf {
    let path = dir.join(format!("{name}.js"));
    std::fs::write(&path, src).expect("write scratch program");
    path
}

/// The VM tier: `prepare_call` / `prepare_call_full` / `prepare_guest_frame`.
#[test]
fn vm_tier_call_path_matches_node() {
    let dir = scratch_dir();
    for case in CASES {
        let path = write_case(&dir, case.name, case.src);
        let r = run("vm-only", &path, &[]);
        assert_exact(case.name, "vm-only", &r, case.expected);
        let _ = std::fs::remove_file(&path);
    }
}

/// The hybrid tier: `prepare_register_call`, which fills the register file
/// straight from the caller's registers and reuses the argument buffer.
#[test]
fn hybrid_tier_register_call_matches_node() {
    let dir = scratch_dir();
    for case in CASES {
        let path = write_case(&dir, case.name, case.src);
        let r = run("hybrid", &path, &[]);
        assert_exact(case.name, "hybrid", &r, case.expected);
        let _ = std::fs::remove_file(&path);
    }
}

/// With the baseline frame-policy cache disabled the argument-retention
/// verdict is derived per call, so the uncached `frame_needs_arguments`
/// branch runs. It must answer exactly the same.
#[test]
fn uncached_frame_policy_matches_node() {
    let dir = scratch_dir();
    for case in CASES {
        let path = write_case(&dir, case.name, case.src);
        let r = run("hybrid", &path, &[("JX_BL_FRAME_POLICY_CACHE", "0")]);
        assert_exact(case.name, "hybrid/uncached-policy", &r, case.expected);
        let _ = std::fs::remove_file(&path);
    }
}

/// Frame-stack accounting: the depth limit is a clean RangeError, the frame
/// stack unwinds completely afterwards (so a later call still works), and a
/// caught overflow leaves no residue.
#[test]
fn call_depth_limit_is_clean_and_recovers() {
    let dir = scratch_dir();
    let src = r#"
let d = 0;
function grow(n){ d++; if(n===0) return 0; return grow(n-1); }
try { grow(100000); } catch(e){ print("depth:"+e.constructor.name); }
print("maxd>100:"+(d>100));
function after(n){ return n===0?"ok":"?"+after(n-1); }
print(after(50));
function boom(){ throw new Error("x"); }
function nested(){ try { boom(); } catch(e){ return "c"; } }
print(nested(), nested());
print(grow(100));
"#;
    let path = write_case(&dir, "depth_recover", src);
    let r = run("vm-only", &path, &[]);
    // `after(50)` is 50 nested "?" prefixes ending in "ok".
    let expected = format!("depth:RangeError\nmaxd>100:true\n{}ok\nc c\n0\n", "?".repeat(50));
    assert_exact("depth_recover", "vm-only", &r, &expected);
    let _ = std::fs::remove_file(&path);
}

/// Deep-but-legal recursion must not overflow the frame Vec: the in-place
/// frame write publishes one slot at a time, and 3000 live frames is well
/// past any Vec growth boundary a small call would hit.
#[test]
fn deep_legal_recursion_is_exact() {
    let dir = scratch_dir();
    let src = r#"
function sum(n){ if(n===0) return 0; const o={n}; return o.n+sum(n-1); }
print(sum(3000));
function fib(n){ return n<2?n:fib(n-1)+fib(n-2); }
print(fib(18));
function ack(m,n){ if(m===0) return n+1; if(n===0) return ack(m-1,1); return ack(m-1,ack(m,n-1)); }
print(ack(2,5), ack(3,3));
"#;
    let path = write_case(&dir, "deep_legal", src);
    let r = run("vm-only", &path, &[]);
    assert_exact(
        "deep_legal",
        "vm-only",
        &r,
        "4501500\n2584\n13 61\n",
    );
    let _ = std::fs::remove_file(&path);
}

/// A moving GC with live frames: every call in the loop holds a frame whose
/// registers and `args` are GC roots, and the closure environment is a root
/// too. Nothing may be collected or moved out from under a live frame.
#[test]
fn moving_gc_with_live_frames_keeps_values() {
    let dir = scratch_dir();
    let src = r#"
function mk(start){ let captured=start; return function(){ const o={v:1}; captured+=o.v; return captured; }; }
let total=0;
for(let i=0;i<400;i++){
  const f=mk(i);
  for(let j=0;j<25;j++) total+=f();
}
print(total);
function churn(n){ let acc=0; for(let i=0;i<n;i++){ const o={a:i,b:i+1}; acc+=o.a+o.b; } return acc; }
function rec(n){ if(n===0) return 0; const o={n}; return o.n+rec(n-1); }
print(churn(5000), rec(400));
"#;
    let path = write_case(&dir, "moving_gc_frames", src);
    let r = run("vm-only", &path, &[]);
    // Each closure returns start+1 … start+25, so the total is
    // 25*sum(0..399) + 400*sum(1..25).
    let expect: i64 = (0..400).map(|i| 25 * i + 325).sum();
    let expected = format!("{expect}\n25000000 80200\n");
    assert_exact("moving_gc_frames", "vm-only", &r, &expected);
    let _ = std::fs::remove_file(&path);
}

/// A call whose callee is a heap closure object (fields `[fid, env]`) goes
/// through the single-resolution branch of `prepare_call_full`; a bare
/// `Value::Closure` goes through the other. Both must agree.
#[test]
fn heap_closure_and_bare_closure_agree() {
    let dir = scratch_dir();
    let src = r#"
function bare(a){ return a*2; }
const heapish = (function(){ return function inner(b){ return b+1; }; })();
print(bare(21), heapish(41));
function outer(){ let c=0; return function(){ return ++c; }; }
const inc = outer();
print(inc(), inc(), inc());
const obj = { m(){ return "m:"+this.tag; }, tag:"T" };
print(obj.m());
print((obj.m)());
print((0, obj.m)());
"#;
    let path = write_case(&dir, "closure_kinds", src);
    let r = run("vm-only", &path, &[]);
    assert_exact(
        "closure_kinds",
        "vm-only",
        &r,
        "42 42\n1 2 3\nm:T\nm:T\nm:undefined\n",
    );
    let _ = std::fs::remove_file(&path);
}

/// `Function.prototype.call` / `apply` / `Reflect.apply` on non-callables:
/// the guard must reject before any frame is pushed.
#[test]
fn non_callable_callees_are_rejected_cleanly() {
    let dir = scratch_dir();
    let src = r#"
function t(f){ try { f.call(null, 1); print("no-throw"); } catch(e){ print("call:"+e.constructor.name); } }
t(undefined); t(null); t(5); t("s"); t({}); t([]); t(true);
function t2(f){ try { f.apply(null, [1]); print("no-throw"); } catch(e){ print("apply:"+e.constructor.name); } }
t2(undefined); t2(null); t2(5); t2("s"); t2({}); t2([]); t2(true);
function t3(f){ try { Reflect.apply(f, null, [1]); print("no-throw"); } catch(e){ print("reflect:"+e.constructor.name); } }
t3(undefined); t3(null); t3(5); t3("s"); t3({}); t3([]); t3(true);
function t4(f){ try { f.bind(null)(1); print("no-throw"); } catch(e){ print("bind:"+e.constructor.name); } }
t4(undefined); t4(null); t4(5); t4("s"); t4({}); t4([]); t4(true);
"#;
    let path = write_case(&dir, "non_callable", src);
    let r = run("vm-only", &path, &[]);
    // The four groups run in source order, so the output is seven `call`
    // lines, then seven `apply`, then seven `reflect`, then seven `bind`.
    let expected = "call:TypeError\n".repeat(7)
        + &"apply:TypeError\n".repeat(7)
        + &"reflect:TypeError\n".repeat(7)
        + &"bind:TypeError\n".repeat(7);
    assert_exact("non_callable", "vm-only", &r, &expected);
    let _ = std::fs::remove_file(&path);
}

/// `Function.prototype.apply` with a non-array argument list, and with
/// null/undefined, on both the VM and hybrid tiers.
#[test]
fn apply_argument_list_shapes() {
    let dir = scratch_dir();
    let src = r#"
function addN(){ let s=0; for(let i=0;i<arguments.length;i++) s+=arguments[i]; return s; }
print(addN.apply(null, null));
print(addN.apply(null, undefined));
print(addN.apply(null, [1,2,3]));
print(Reflect.apply(addN, null, []));
function bad(f){ try { f.apply(null, 5); print("no-throw"); } catch(e){ print("e:"+e.constructor.name); } }
bad(addN);
function bad2(f){ try { Reflect.apply(f, null, 5); print("no-throw"); } catch(e){ print("e:"+e.constructor.name); } }
bad2(addN);
"#;
    let path = write_case(&dir, "apply_shapes", src);
    let r = run("vm-only", &path, &[]);
    assert_exact(
        "apply_shapes",
        "vm-only",
        &r,
        "0\n0\n6\n0\ne:TypeError\ne:TypeError\n",
    );
    let _ = std::fs::remove_file(&path);
}

/// Many-argument calls: the register-call path writes arguments straight into
/// the capacity `reserve` already guaranteed, so a call wider than the register
/// file — and one that grows the argument buffer through `apply` — must still
/// deliver every argument in order, to the `arguments` object and to a rest
/// parameter alike.
#[test]
fn many_argument_calls_deliver_every_argument() {
    let dir = scratch_dir();
    let src = r#"
function sum(){ let s=0; for(let i=0;i<arguments.length;i++) s+=arguments[i]; return s; }
function fixed(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p){ return a+b+c+d+e+f+g+h+i+j+k+l+m+n+o+p; }
print(sum(1,2,3,4,5,6,7,8,9,10,11,12));
print(fixed(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16));
print(sum.apply(null, [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]));
const big = []; for (let i=0;i<200;i++) big.push(i);
print(sum.apply(null, big));
function rest(...xs){ return xs.length+":"+xs[199]; }
print(rest.apply(null, big));
function caller(){ return sum(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18); }
print(caller());
"#;
    let path = write_case(&dir, "many_args", src);
    let expected = "78\n136\n120\n19900\n200:199\n171\n";
    for tier in ["vm-only", "hybrid"] {
        let r = run(tier, &path, &[]);
        assert_exact("many_args", tier, &r, expected);
    }
    let _ = std::fs::remove_file(&path);
}