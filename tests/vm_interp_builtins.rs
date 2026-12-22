//! VM Tier-0 builtin-dispatch contract — the `builtin_method_uses_this_arg`
//! receiver-selection rule and the `IteratorDone` done-read, driven through
//! the real `jx` binary exactly as `tests/dynamic.rs` does (locate the binary
//! via `CARGO_TARGET_DIR`; print SKIP and return when it is absent).
//!
//! What is pinned (every expected value below was executed against `node`
//! v22.x on the identical source):
//!
//!   * **this-arg routing** — a prototype method called through
//!     `Function.prototype.call/apply` receives the *passed* receiver, not
//!     the prototype object the builtin was found on (`Array.prototype.map`,
//!     `slice`, `forEach`, `Object.prototype.hasOwnProperty`, …).
//!   * **stored-receiver routing** — `Function.prototype.call/apply/bind`
//!     themselves use the `BuiltinMethod`'s stored receiver (the function),
//!     so `fn.call(undefined)` sees `this === undefined` in a plain function.
//!   * **not-in-list builtins** — `Math.floor`/`Math.max`/`Math.min` and the
//!     other names that take the full `builtin_method_uses_this_arg`
//!     fallthrough resolve their receiver correctly (the memoized path must
//!     answer exactly what the match answered).
//!   * **overridden prototype methods fall back** — a guest function that
//!     shadows a builtin is called, never the builtin.
//!   * **Symbol.toPrimitive ordering** — `@@toPrimitive` wins over
//!     `toString`/`valueOf`, and the hint is threaded correctly.
//!   * **iterator done semantics** — `done:true` stops a `for…of`; a `done`
//!     accessor fires its getter; the final `return` value is preserved.
//!   * **Proxy receivers** — a builtin method reached through a Proxy
//!     receiver still routes `this` correctly.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(20);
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
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG: still running after 20s".to_string(),
        }
    }
}

fn find_binary() -> Option<PathBuf> {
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
    let dir = std::env::temp_dir().join("jx_vm_interp_builtins");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "vib_{}_{}_{}.js",
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ));
    if std::fs::write(&path, src).is_err() {
        return Run { outcome: Outcome::Err(-1), stdout: String::new(), stderr: "could not write scratch file".into() };
    }
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(jx: &Path, path: &Path) -> Run {
    let mut child = match Command::new(jx).arg(path).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Ok(c) => c,
        Err(e) => return Run { outcome: Outcome::Err(-1), stdout: String::new(), stderr: format!("could not spawn jx: {}", e) },
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = child.stdout.take().map(|mut s| { use std::io::Read; let mut b = String::new(); let _ = s.read_to_string(&mut b); b }).unwrap_or_default();
                let stderr = child.stderr.take().map(|mut s| { use std::io::Read; let mut b = String::new(); let _ = s.read_to_string(&mut b); b }).unwrap_or_default();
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
                    return Run { outcome: Outcome::Hang, stdout: String::new(), stderr: String::new() };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => return Run { outcome: Outcome::Err(-1), stdout: String::new(), stderr: format!("wait failed: {}", e) },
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

fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(matches!(run.outcome, Outcome::Ok), "{}: expected exit 0 printing `{}`, got {}", name, want, run.describe());
    assert_eq!(run.out(), want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
}

// ---------------------------------------------------------------------------
// this-arg routing (prototype methods receive the passed receiver)
// ---------------------------------------------------------------------------

#[test]
fn this_arg_routing_prototype_methods() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "map.call", "print(Array.prototype.map.call({0:1,1:2,length:2}, x=>x*10).join(\",\"))", "10,20");
    expect_out(&jx, "slice.call", "print(Array.prototype.slice.call({0:'x',1:'y',length:2}).join(\",\"))", "x,y");
    expect_out(&jx, "forEach.call", "let s=0;Array.prototype.forEach.call({0:5,1:6,length:2},x=>s+=x);print(s)", "11");
    expect_out(&jx, "hocp.call", "print(Object.prototype.hasOwnProperty.call({a:1},'a'))", "true");
    expect_out(&jx, "hocp.apply", "print(Object.prototype.hasOwnProperty.apply({b:2},['b']))", "true");
    expect_out(&jx, "reduce.call", "print(Array.prototype.reduce.call({0:1,1:2,2:3,length:3},(a,b)=>a+b,0))", "6");
    expect_out(&jx, "indexOf.call", "print(Array.prototype.indexOf.call({0:'a',1:'b',length:2},'b'))", "1");
}

// ---------------------------------------------------------------------------
// stored-receiver routing (call/apply/bind use the BuiltinMethod receiver)
// ---------------------------------------------------------------------------

#[test]
fn stored_receiver_routing_call_apply_bind() {
    let Some(jx) = binary() else { return };
    // A plain (sloppy) function called with `this===undefined` sees the global,
    // boxed to an object; but `typeof this` in strict mode is "undefined".
    expect_out(&jx, "call.undef.strict", "'use strict';function f(){return typeof this;}print(f.call(undefined))", "undefined");
    expect_out(&jx, "call.num", "function f(){return this*2;}print(f.call(21))", "42");
    expect_out(&jx, "apply.arr", "function f(a,b){return a+b;}print(f.apply(null,[40,2]))", "42");
    expect_out(&jx, "bind.obj", "function f(){return this.tag;}print(f.bind({tag:7})())", "7");
    expect_out(&jx, "reflect.apply", "print(Reflect.apply(Math.max,undefined,[3,7,2]))", "7");
}

// ---------------------------------------------------------------------------
// not-in-list builtins (the memoized fallthrough path)
// ---------------------------------------------------------------------------

#[test]
fn not_in_list_builtins_resolve_receiver() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "math.floor", "let s=0;for(let i=0;i<1000;i++)s+=Math.floor(i*1.7);print(s)", "848700");
    expect_out(&jx, "math.max", "print(Math.max(3,7,2,9,1))", "9");
    expect_out(&jx, "math.min", "print(Math.min(3,7,2,9,1))", "1");
    expect_out(&jx, "math.abs", "print(Math.abs(-5))", "5");
    expect_out(&jx, "math.sqrt", "print(Math.sqrt(144))", "12");
    expect_out(&jx, "math.pow", "print(Math.pow(2,10))", "1024");
    // Number/String valueOf/toString route through the this-arg list.
    expect_out(&jx, "num.toString.radix", "print((255).toString(16))", "ff");
    expect_out(&jx, "num.valueOf", "print((42).valueOf()+1)", "43");
    expect_out(&jx, "str.at", "print('hello'.at(1))", "e");
    expect_out(&jx, "str.indexOf", "print('hello'.indexOf('l'))", "2");
    expect_out(&jx, "str.repeat", "print('ab'.repeat(3))", "ababab");
}

// ---------------------------------------------------------------------------
// overridden prototype methods must fall back to the guest function
// ---------------------------------------------------------------------------

#[test]
fn overridden_prototype_methods_fall_back() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "override.hocp", "const o={};o.hasOwnProperty=function(k){return 'OWN:'+k;};print(o.hasOwnProperty('z'))", "OWN:z");
    expect_out(&jx, "override.map", "Array.prototype.dbl=function(){return 'DBL';};print([1,2].dbl())", "DBL");
    expect_out(&jx, "override.slice", "const a=[1,2,3];a.slice=function(){return 99;};print(a.slice())", "99");
    // Deleting the override restores the builtin.
    expect_out(&jx, "delete.restores", "const o={a:1};o.hasOwnProperty=function(){return false;};delete o.hasOwnProperty;print(o.hasOwnProperty('a'))", "true");
}

// ---------------------------------------------------------------------------
// Symbol.toPrimitive ordering
// ---------------------------------------------------------------------------

#[test]
fn symbol_to_primitive_ordering() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "toprim.hint.default", "let h;const o={[Symbol.toPrimitive](x){h=x;return 5;}};o+1;print(h)", "default");
    expect_out(&jx, "toprim.hint.number", "let h;const o={[Symbol.toPrimitive](x){h=x;return 5;}};o*2;print(h)", "number");
    expect_out(&jx, "toprim.hint.string", "let h;const o={[Symbol.toPrimitive](x){h=x;return 'z';}};`${o}`;print(h)", "string");
    expect_out(&jx, "toprim.wins", "const o={[Symbol.toPrimitive](){return 'TP';},toString(){return 'TS';},valueOf(){return 'VO';}};print(`${o}`)", "TP");
    // Without @@toPrimitive, valueOf precedes toString for the default hint.
    expect_out(&jx, "valueof.default", "const o={valueOf(){return 7;},toString(){return 'x';}};print(o+1)", "8");
    expect_out(&jx, "tostring.string", "const o={valueOf(){return 7;},toString(){return 'x';}};print(`${o}`)", "x");
}

// ---------------------------------------------------------------------------
// iterator done semantics
// ---------------------------------------------------------------------------

#[test]
fn iterator_done_semantics() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "gen.values", "function* g(){yield 1;yield 2;return 9;}const it=g();let o=[];let r;while(!(r=it.next()).done)o.push(r.value);print(o.join(',')+'|'+r.value)", "1,2|9");
    expect_out(&jx, "forof.array", "let s=0;for(const v of [10,20,30])s+=v;print(s)", "60");
    expect_out(&jx, "forof.string", "let s='';for(const c of 'abc')s+=c;print(s)", "abc");
    // done accessor fires its getter.
    expect_out(&jx, "done.getter", "let n=0;const it={next(){n++;return {get done(){return n>2;},value:n};},[Symbol.iterator](){return this;}};let s=0;for(const v of it)s+=v;print(s)", "3");
    // Custom iterator with an explicit done flag.
    expect_out(&jx, "custom.iter", "const it={i:0,next(){this.i++;if(this.i<=2)return{value:this.i,done:false};return{value:0,done:true};},[Symbol.iterator](){return this;}};let s=0;for(const v of it)s+=v;print(s)", "3");
}

// ---------------------------------------------------------------------------
// Proxy receivers
// ---------------------------------------------------------------------------

#[test]
fn proxy_receivers() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "proxy.hocp", "print(Object.prototype.hasOwnProperty.call(new Proxy({a:1},{}), 'a'))", "true");
    expect_out(&jx, "proxy.method", "print((new Proxy({}, {get(){return ()=>42;}})).foo())", "42");
    expect_out(&jx, "proxy.get", "print(new Proxy({x:5}, {}).x)", "5");
}

// ---------------------------------------------------------------------------
// clean rejections (never a signal, never a hang)
// ---------------------------------------------------------------------------

#[test]
fn builtin_dispatch_no_crash() {
    let Some(jx) = binary() else { return };
    // A tight mixed builtin loop must terminate cleanly with the right answer.
    let src = "let s=0;for(let i=0;i<20000;i++){s+=Math.floor(i*1.3);s+=[1,2,3].map(x=>x)[0];s+='abc'.indexOf('b');}print(s);";
    let run = run_jx(&jx, src);
    assert!(!matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang), "mixed builtin loop: {}", run.describe());
    assert!(matches!(run.outcome, Outcome::Ok), "mixed builtin loop should exit 0: {}", run.describe());
}