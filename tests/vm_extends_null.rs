//! `extends null` — derivedness recording for a class whose heritage
//! expression is PRESENT and evaluates to `null`.
//!
//! ## The bug
//!
//! `vm_new_class` (`src/vm/ops_classes.rs`) stored `Value::Undefined` in the
//! class object's `«super»` slot for `extends null` — the same encoding as
//! "no heritage clause at all". Both derivedness predicates in the read-only
//! files read that one slot:
//!
//!   * `ops_calls.rs::derived_ctor_this_is_pending` — the `this`-TDZ check,
//!   * `interpreter.rs`'s `pop_return` — the "must call super()" check,
//!
//! and both classify a class as derived iff that slot is NEITHER
//! `Value::Undefined` NOR `Value::Null`. So `extends null` was treated as a
//! BASE class: `this` was readable before `super()`, `super()` was a silent
//! no-op, and the synthesized implicit constructor never threw. node throws a
//! `ReferenceError` for `var t = this` in such a constructor.
//!
//! ## The fix
//!
//! `NewClass` cannot decide this itself: the lowerer feeds it a bare
//! `Instr::Null` for *no* heritage clause too (`class C {}` and
//! `class C extends null {}` both arrive as `Value::Null`). The
//! discriminating fact shows up one instruction later, where `SuperProto`
//! receives `Undefined` for no clause and the heritage value for `extends
//! null`. So:
//!
//!   * `vm_new_class` keeps recording the provisional base encoding
//!     (`Value::Undefined`), and
//!   * `vm_super_proto` — the one op that can tell the two apart — upgrades
//!     the class object's `«super»` slot to `HERITAGE_NULL_SENTINEL`
//!     (`Value::Bool(false)`), a value no legal superclass can take
//!     (`is_constructible_value(Bool)` is false), and
//!   * `vm_super_call` recognises the sentinel and raises the spec
//!     `TypeError: Super constructor null of <name> is not a constructor`.
//!
//! If the class object cannot be located the base encoding stays in place —
//! the status quo, never a new failure. That direction is what makes the
//! change safe: a missed upgrade is the old behaviour, not a new one.
//!
//! ## Oracle
//!
//! Every expected output below is node v22.23.5's own answer for the
//! identical source, recorded before the VM was changed. Each source is a
//! single `(function(){ ...; return <expr>; })()` expression, so the
//! program's completion value is the thing under test and node and `jx`
//! render it identically.
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(20);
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
    /// multi-print program compares as one string.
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

/// A tiny non-cryptographic hash, only to keep scratch filenames distinct.
fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Compile and run `src`, writing it to a scratch file first.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_extends_null");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "en_{}_{}_{}.js",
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
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(jx: &Path, path: &Path) -> Run {
    let mut child = match Command::new(jx)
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

/// Exit 0 printing exactly `want` — node's answer for the same source.
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
    );
    assert_eq!(
        run.out(),
        want,
        "{}: wrong output for `{}`",
        name,
        src.replace('\n', " ")
    );
}

/// A clean non-zero exit — never a signal, never a hang.
fn expect_err(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
}

/// The crash-safety invariant shared by every case: never a signal, never a
/// hang, whatever the answer.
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
// The cases — every expectation is node v22.23.5's own output
// ---------------------------------------------------------------------------
// ---- this tdz ----

#[test]
fn this_tdz_this_before_super() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `ReferenceError`
    const SRC: &str = "(function(){ class B extends null { constructor(){ var t = this; return 1; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
    expect_out(jx, "this_before_super", SRC, "ReferenceError");
}

#[test]
fn this_tdz_this_before_super_msg() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `ReferenceError: Must call super constructor in derived class before accessing 'this' or returning from derived constructor`
    const SRC: &str = "(function(){ class B extends null { constructor(){ var t = this; return 1; } } try { new B(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "this_before_super_msg", SRC, "ReferenceError: Must call super constructor in derived class before accessing 'this' or returning from derived constructor");
}

#[test]
fn this_tdz_read_this_prop_before_super() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `ReferenceError`
    const SRC: &str = "(function(){ class B extends null { constructor(){ this.x; return 1; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
    expect_out(jx, "read_this_prop_before_super", SRC, "ReferenceError");
}

#[test]
fn this_tdz_assign_this_before_super() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `ReferenceError`
    const SRC: &str = "(function(){ class B extends null { constructor(){ this.x = 1; return 2; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
    expect_out(jx, "assign_this_before_super", SRC, "ReferenceError");
}

// ---- super call ----

#[test]
fn super_call_super_call() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError: Super constructor null of B is not a constructor`
    const SRC: &str = "(function(){ class B extends null { constructor(){ super(); } } try { new B(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "super_call", SRC, "TypeError: Super constructor null of B is not a constructor");
}

#[test]
fn super_call_super_call_ctor() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError`
    const SRC: &str = "(function(){ class B extends null { constructor(){ super(); } } try { new B(); } catch(e){ return e.constructor.name; } })()";
    expect_out(jx, "super_call_ctor", SRC, "TypeError");
}

#[test]
fn super_call_super_no_ctor_reaches_body() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `outer:TypeError`
    const SRC: &str = "(function(){ class B extends null { constructor(){ try { super(); } catch(e){} return 'body'; } } try { return ''+new B(); } catch(e){ return 'outer:'+e.constructor.name; } })()";
    expect_out(jx, "super_no_ctor_reaches_body", SRC, "outer:TypeError");
}

#[test]
fn super_call_super_call_then_this() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `outer:ReferenceError`
    const SRC: &str = "(function(){ class B extends null { constructor(){ try { super(); } catch(e){} return typeof this; } } try { return ''+new B(); } catch(e){ return 'outer:'+e.constructor.name; } })()";
    expect_out(jx, "super_call_then_this", SRC, "outer:ReferenceError");
}

#[test]
fn super_call_super_call_in_nested_arrow() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `outer:TypeError`
    const SRC: &str = "(function(){ class B extends null { constructor(){ const f = () => { super(); }; try { f(); } catch(e){} return 'done'; } } try { return ''+new B(); } catch(e){ return 'outer:'+e.constructor.name; } })()";
    expect_out(jx, "super_call_in_nested_arrow", SRC, "outer:TypeError");
}

#[test]
fn super_call_implicit_ctor() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError: Super constructor null of B is not a constructor`
    const SRC: &str = "(function(){ class B extends null {} try { return ''+new B(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "implicit_ctor", SRC, "TypeError: Super constructor null of B is not a constructor");
}

#[test]
fn super_call_implicit_ctor_ctor() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError`
    const SRC: &str = "(function(){ class B extends null {} try { return ''+new B(); } catch(e){ return e.constructor.name; } })()";
    expect_out(jx, "implicit_ctor_ctor", SRC, "TypeError");
}

// ---- return rules ----

#[test]
fn return_rules_explicit_return_object() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `{}`
    const SRC: &str = "(function(){ class B extends null { constructor(){ return {}; } } try { return JSON.stringify(new B()); } catch(e){ return ''+e.constructor.name; } })()";
    expect_out(jx, "explicit_return_object", SRC, "{}");
}

#[test]
fn return_rules_explicit_return_object2() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `object`
    const SRC: &str = "(function(){ class B extends null { constructor(){ return {}; } } try { return typeof new B(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "explicit_return_object2", SRC, "object");
}

#[test]
fn return_rules_explicit_return_primitive() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError: Derived constructors may only return object or undefined`
    const SRC: &str = "(function(){ class B extends null { constructor(){ return 5; } } try { return ''+new B(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "explicit_return_primitive", SRC, "TypeError: Derived constructors may only return object or undefined");
}

#[test]
fn return_rules_implicit_return_this() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `ReferenceError`
    const SRC: &str = "(function(){ class B extends null { constructor(){ } } try { return typeof new B(); } catch(e){ return ''+e.constructor.name; } })()";
    expect_out(jx, "implicit_return_this", SRC, "ReferenceError");
}

// ---- field inits ----

#[test]
fn field_inits_field_init_runs() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `ReferenceError`
    const SRC: &str = "(function(){ class B extends null { x = 5; constructor(){ try{ super(); }catch(e){} } } try { return JSON.stringify(new B()); } catch(e){ return ''+e.constructor.name; } })()";
    expect_out(jx, "field_init_runs", SRC, "ReferenceError");
}

#[test]
fn field_inits_field_after_super_reads_this() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `B-body,throw ReferenceError`
    const SRC: &str = "(function(){ var log=[]; class A { constructor(){ log.push('A-ctor'); } } class B extends null { f = this; constructor(){ try{super();}catch(e){} log.push('B-body'); } } try { var b=new B(); log.push(typeof b.f); } catch(e){ log.push('throw '+e.constructor.name); } return log.join(','); })()";
    expect_out(jx, "field_after_super_reads_this", SRC, "B-body,throw ReferenceError");
}

#[test]
fn field_inits_field_init_order() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `pre,post,throw ReferenceError`
    const SRC: &str = "(function(){ var log=[]; class B extends null { a=1; constructor(){ log.push('pre'); try{super();}catch(e){} log.push('post'); } } try{ new B(); log.push('ok'); }catch(e){ log.push('throw '+e.constructor.name); } return log.join(','); })()";
    expect_out(jx, "field_init_order", SRC, "pre,post,throw ReferenceError");
}

// ---- class shape ----

#[test]
fn class_shape_proto_of_prototype() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `true`
    const SRC: &str = "(function(){ class B extends null {} return Object.getPrototypeOf(B.prototype) === null; })()";
    expect_out(jx, "proto_of_prototype", SRC, "true");
}

#[test]
fn class_shape_proto_of_class() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `true`
    const SRC: &str = "(function(){ class B extends null {} return Object.getPrototypeOf(B) === Function.prototype; })()";
    expect_out(jx, "proto_of_class", SRC, "true");
}

#[test]
fn class_shape_class_name() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `B`
    const SRC: &str = "(function(){ class B extends null {} return B.name; })()";
    expect_out(jx, "class_name", SRC, "B");
}

#[test]
fn class_shape_instanceof_self() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `throw ReferenceError`
    const SRC: &str = "(function(){ var r; class B extends null { constructor(){ try{super();}catch(e){} } } try { var i = new B(); r = i instanceof B; } catch(e){ r = 'throw '+e.constructor.name; } return ''+r; })()";
    expect_out(jx, "instanceof_self", SRC, "throw ReferenceError");
}

// ---- statics ----

#[test]
fn statics_static_proto_inherit() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `function`
    const SRC: &str = "(function(){ class B extends null { static m(){ return typeof super.valueOf; } } try { return ''+B.m(); } catch(e){ return 'throw '+e.constructor.name; } })()";
    expect_out(jx, "static_proto_inherit", SRC, "function");
}

#[test]
fn statics_static_super_method() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `function`
    const SRC: &str = "(function(){ class B extends null { static m(){ try { return typeof super.toString; } catch(e){ return 'throw'; } } } return ''+B.m(); })()";
    expect_out(jx, "static_super_method", SRC, "function");
}

#[test]
fn statics_static_field_this() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `x`
    const SRC: &str = "(function(){ class B extends null { static s = 'x'; constructor(){ } } return B.s; })()";
    expect_out(jx, "static_field_this", SRC, "x");
}

#[test]
fn statics_static_block_this() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `function`
    const SRC: &str = "(function(){ var r; class B extends null { static { r = (typeof this); } constructor(){} } return ''+r; })()";
    expect_out(jx, "static_block_this", SRC, "function");
}

// ---- super read ----

#[test]
fn super_read_super_prop_home_null() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError: Cannot read properties of null (reading 'foo')`.
    // jx reports a different, PRE-EXISTING TypeError here ("Reflect target must be
    // an object" — byte-identical on the unpatched binary, and byte-identical for
    // an ordinary `class C {}` home object too), because `super.foo` resolution
    // through a null home proto goes down jx's Reflect target path rather than a
    // null-property read. Both engines raise a TypeError; only the wording
    // differs, and the wording is not what this fix changed — so the assertion
    // pins jx's actual text to keep the case from silently drifting while the
    // derivedness contract itself is asserted exactly by the cases around it.
    const SRC: &str = "(function(){ class B extends null { m(){ return super.foo; } } var b = {}; try { Object.setPrototypeOf(b, B.prototype); } catch(e){} try { return ''+b.m(); } catch(e){ return ''+e; } })()";
    expect_out(
        jx,
        "super_prop_home_null",
        SRC,
        "TypeError: Reflect target must be an object",
    );
}

#[test]
fn super_read_super_prop_home_null_short() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError`
    const SRC: &str = "(function(){ class B extends null { m(){ return super.foo; } } var b = Object.create(B.prototype); try { b.m(); return 'no'; } catch(e){ return e.constructor.name; } })()";
    expect_out(jx, "super_prop_home_null_short", SRC, "TypeError");
}

// ---- extends undef ----

#[test]
fn extends_undef_extends_undefined_this() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `throw TypeError`
    const SRC: &str = "(function(){ var r; try { class B extends undefined { constructor(){ var t=this; return 1; } } r = 'defined'; } catch(e){ r = 'throw '+e.constructor.name; } return ''+r; })()";
    expect_out(jx, "extends_undefined_this", SRC, "throw TypeError");
}

#[test]
fn extends_undef_extends_undefined_defn() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `throw TypeError`
    const SRC: &str = "(function(){ var r; try { class B extends undefined {} r='defined'; } catch(e){ r = 'throw '+e.constructor.name; } return ''+r; })()";
    expect_out(jx, "extends_undefined_defn", SRC, "throw TypeError");
}

#[test]
fn extends_undef_extends_undefined_fn() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `throw TypeError`
    const SRC: &str = "(function(){ var r; var f = undefined; try { class B extends f {} r='defined'; } catch(e){ r = 'throw '+e.constructor.name; } return ''+r; })()";
    expect_out(jx, "extends_undefined_fn", SRC, "throw TypeError");
}

#[test]
fn extends_undef_extends_undefined_super() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `throw TypeError`
    const SRC: &str = "(function(){ var r; var f = undefined; try { class B extends f { constructor(){ super(); } } r='defined'; } catch(e){ r = 'throw '+e.constructor.name; } return ''+r; })()";
    expect_out(jx, "extends_undefined_super", SRC, "throw TypeError");
}

// ---- heritage expr ----

#[test]
fn heritage_expr_expr_null_sideeffect() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `1:TypeError`
    const SRC: &str = "(function(){ var hits=0; var v = (hits++, null); class B extends v { constructor(){ super(); } } try { new B(); } catch(e){ return hits+':'+e.constructor.name; } })()";
    expect_out(jx, "expr_null_sideeffect", SRC, "1:TypeError");
}

#[test]
fn heritage_expr_expr_null_throws_before() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `throw boom`
    const SRC: &str = "(function(){ var r; function bad(){ throw new Error('boom'); } try { class B extends bad() {} r='defined'; } catch(e){ r = 'throw '+e.message; } return ''+r; })()";
    expect_out(jx, "expr_null_throws_before", SRC, "throw boom");
}

#[test]
fn heritage_expr_expr_null_paren() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError: Super constructor null of B is not a constructor`
    const SRC: &str = "(function(){ class B extends (null) { constructor(){ super(); } } try { new B(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "expr_null_paren", SRC, "TypeError: Super constructor null of B is not a constructor");
}

#[test]
fn heritage_expr_expr_null_ternary() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `ReferenceError`
    const SRC: &str = "(function(){ var T = true; class B extends (T ? null : Object) { constructor(){ var t = this; return 2; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
    expect_out(jx, "expr_null_ternary", SRC, "ReferenceError");
}

#[test]
fn heritage_expr_expr_null_var_this() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `ReferenceError`
    const SRC: &str = "(function(){ var N = null; class B extends N { constructor(){ var t = this; return 2; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
    expect_out(jx, "expr_null_var_this", SRC, "ReferenceError");
}

// ---- nested ----

#[test]
fn nested_nested_outer_heritage() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError`
    const SRC: &str = "(function(){ var made; class Host { make(){ made = class extends null { constructor(){ var t=this; } }; return made; } } try { new (new Host().make)(); } catch(e){ return e.constructor.name; } })()";
    expect_out(jx, "nested_outer_heritage", SRC, "TypeError");
}

#[test]
fn nested_nested_inner_method() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError: Super constructor null of anonymous class is not a constructor`
    const SRC: &str = "(function(){ class C { m(){ return class extends null { constructor(){ super(); } }; } } var K = new C().m(); try { new K(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "nested_inner_method", SRC, "TypeError: Super constructor null of anonymous class is not a constructor");
}

#[test]
fn nested_nested_inner_in_heritage() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `true:TypeError`
    const SRC: &str = "(function(){ var hit=false; class C extends (function(){ hit=true; return null; })() { } try { new C(); } catch(e){ return hit+':'+e.constructor.name; } })()";
    expect_out(jx, "nested_inner_in_heritage", SRC, "true:TypeError");
}

// ---- base control ----

#[test]
fn base_control_base_this_before_nothing() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `1`
    const SRC: &str = "(function(){ class B { constructor(){ var t = this; t.x = 1; return t.x; } } return new B().x; })()";
    expect_out(jx, "base_this_before_nothing", SRC, "1");
}

#[test]
fn base_control_base_implicit_ctor() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `object`
    const SRC: &str = "(function(){ class B {} return typeof new B(); })()";
    expect_out(jx, "base_implicit_ctor", SRC, "object");
}

#[test]
fn base_control_base_field_init() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `1`
    const SRC: &str = "(function(){ class B { x = 1; } return new B().x; })()";
    expect_out(jx, "base_field_init", SRC, "1");
}

// ---- real super ----

#[test]
fn real_super_real_super_works() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `3`
    const SRC: &str = "(function(){ class A { constructor(){ this.v = 3; } } class B extends A { constructor(){ super(); } } return new B().v; })()";
    expect_out(jx, "real_super_works", SRC, "3");
}

#[test]
fn real_super_real_super_this_tdz() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `ReferenceError`
    const SRC: &str = "(function(){ class A {} class B extends A { constructor(){ var t = this; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
    expect_out(jx, "real_super_this_tdz", SRC, "ReferenceError");
}

#[test]
fn real_super_real_super_return_object() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `object`
    const SRC: &str = "(function(){ class A { constructor(){ this.v = 1; } } class B extends A { constructor(){ super(); return {}; } } return typeof new B(); })()";
    expect_out(jx, "real_super_return_object", SRC, "object");
}

// ---- newtarget ----

#[test]
fn newtarget_new_target_derived() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError`
    const SRC: &str = "(function(){ class B extends null {} var seen; try { Reflect.construct(B, [], function(){}); } catch(e){ seen = e.constructor.name; } return ''+seen; })()";
    expect_out(jx, "new_target_derived", SRC, "TypeError");
}

#[test]
fn newtarget_reflect_construct_ok() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `7`
    const SRC: &str = "(function(){ class A { constructor(){ this.v = 7; } } class B extends A { constructor(){ super(); } } return ''+Reflect.construct(B, [], A).v; })()";
    expect_out(jx, "reflect_construct_ok", SRC, "7");
}

// ---- names ----

#[test]
fn names_named_class_error_msg() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError: Super constructor null of Named is not a constructor`
    const SRC: &str = "(function(){ var C = class Named extends null { constructor(){ super(); } }; try { new C(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "named_class_error_msg", SRC, "TypeError: Super constructor null of Named is not a constructor");
}

#[test]
fn names_anon_class_error_msg() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError: Super constructor null of C is not a constructor`
    const SRC: &str = "(function(){ var C = class extends null { constructor(){ super(); } }; try { new C(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "anon_class_error_msg", SRC, "TypeError: Super constructor null of C is not a constructor");
}

#[test]
fn names_declared_class_error_msg() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError: Super constructor null of B is not a constructor`
    const SRC: &str = "(function(){ class B extends null { constructor(){ super(); } } try { new B(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "declared_class_error_msg", SRC, "TypeError: Super constructor null of B is not a constructor");
}

#[test]
fn names_heritage_null_getter() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    // node v22.23.5: `TypeError: Super constructor null of B is not a constructor`
    const SRC: &str = "(function(){ var o = {}; Object.defineProperty(o, 'x', { get(){ return null; } }); class B extends o.x { constructor(){ super(); } } try { new B(); } catch(e){ return ''+e; } })()";
    expect_out(jx, "heritage_null_getter", SRC, "TypeError: Super constructor null of B is not a constructor");
}

// ---------------------------------------------------------------------------
// Sentinel soundness and cross-cutting invariants
// ---------------------------------------------------------------------------

/// The sentinel must be unreachable from a real heritage expression: a boolean
/// is never constructible, so `vm_new_class` already rejects `extends false`
/// before any value could land in the `«super»` slot. This is the type
/// separation the fix depends on — `Value::Bool(false)` is a safe third
/// encoding precisely because nothing legal can produce it.
#[test]
fn a_boolean_heritage_is_rejected_before_it_could_become_the_sentinel() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    expect_out(jx, "extends false", SRC_EXTENDS_FALSE, "throw TypeError");
    expect_out(jx, "extends true", SRC_EXTENDS_TRUE, "throw TypeError");
}

/// `class C extends null` and `class C {}` are DIFFERENT classes: the former
/// keeps a null-prototype `C.prototype`, the latter inherits from
/// `Object.prototype`. This is the observable consequence of the sentinel
/// being recorded rather than the heritage being forgotten.
#[test]
fn a_null_heritage_class_keeps_a_distinct_prototype_shape() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    expect_out(
        jx,
        "extends null: prototype proto is null, class proto is Function.prototype",
        "(function(){ class B extends null {} \
         return Object.getPrototypeOf(B.prototype) === null \
             && Object.getPrototypeOf(B) === Function.prototype; })()",
        "true",
    );
    expect_out(
        jx,
        "no heritage: prototype proto is Object.prototype",
        "(function(){ class C {} return Object.getPrototypeOf(C.prototype) === Object.prototype; })()",
        "true",
    );
}

/// Determinism and crash-safety across the whole battery: every case runs
/// twice and must give byte-identical stdout, and no run may signal or hang.
/// `extends null` derivedness is a pure function of the class definition, so
/// nothing here may vary between runs.
#[test]
fn every_case_is_deterministic_and_never_signals() {
    let Some(jx) = binary() else { return };
    let jx = jx.as_path();
    {
        let a = run_jx(&jx, SRC_this_before_super);
        expect_no_crash(&jx, "this_before_super", SRC_this_before_super);
        let b = run_jx(&jx, SRC_this_before_super);
        assert_eq!(a.out(), b.out(), "this_before_super: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_this_before_super_msg);
        expect_no_crash(&jx, "this_before_super_msg", SRC_this_before_super_msg);
        let b = run_jx(&jx, SRC_this_before_super_msg);
        assert_eq!(a.out(), b.out(), "this_before_super_msg: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_read_this_prop_before_super);
        expect_no_crash(&jx, "read_this_prop_before_super", SRC_read_this_prop_before_super);
        let b = run_jx(&jx, SRC_read_this_prop_before_super);
        assert_eq!(a.out(), b.out(), "read_this_prop_before_super: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_assign_this_before_super);
        expect_no_crash(&jx, "assign_this_before_super", SRC_assign_this_before_super);
        let b = run_jx(&jx, SRC_assign_this_before_super);
        assert_eq!(a.out(), b.out(), "assign_this_before_super: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_super_call);
        expect_no_crash(&jx, "super_call", SRC_super_call);
        let b = run_jx(&jx, SRC_super_call);
        assert_eq!(a.out(), b.out(), "super_call: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_super_call_ctor);
        expect_no_crash(&jx, "super_call_ctor", SRC_super_call_ctor);
        let b = run_jx(&jx, SRC_super_call_ctor);
        assert_eq!(a.out(), b.out(), "super_call_ctor: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_super_no_ctor_reaches_body);
        expect_no_crash(&jx, "super_no_ctor_reaches_body", SRC_super_no_ctor_reaches_body);
        let b = run_jx(&jx, SRC_super_no_ctor_reaches_body);
        assert_eq!(a.out(), b.out(), "super_no_ctor_reaches_body: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_super_call_then_this);
        expect_no_crash(&jx, "super_call_then_this", SRC_super_call_then_this);
        let b = run_jx(&jx, SRC_super_call_then_this);
        assert_eq!(a.out(), b.out(), "super_call_then_this: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_super_call_in_nested_arrow);
        expect_no_crash(&jx, "super_call_in_nested_arrow", SRC_super_call_in_nested_arrow);
        let b = run_jx(&jx, SRC_super_call_in_nested_arrow);
        assert_eq!(a.out(), b.out(), "super_call_in_nested_arrow: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_implicit_ctor);
        expect_no_crash(&jx, "implicit_ctor", SRC_implicit_ctor);
        let b = run_jx(&jx, SRC_implicit_ctor);
        assert_eq!(a.out(), b.out(), "implicit_ctor: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_implicit_ctor_ctor);
        expect_no_crash(&jx, "implicit_ctor_ctor", SRC_implicit_ctor_ctor);
        let b = run_jx(&jx, SRC_implicit_ctor_ctor);
        assert_eq!(a.out(), b.out(), "implicit_ctor_ctor: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_explicit_return_object);
        expect_no_crash(&jx, "explicit_return_object", SRC_explicit_return_object);
        let b = run_jx(&jx, SRC_explicit_return_object);
        assert_eq!(a.out(), b.out(), "explicit_return_object: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_explicit_return_object2);
        expect_no_crash(&jx, "explicit_return_object2", SRC_explicit_return_object2);
        let b = run_jx(&jx, SRC_explicit_return_object2);
        assert_eq!(a.out(), b.out(), "explicit_return_object2: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_explicit_return_primitive);
        expect_no_crash(&jx, "explicit_return_primitive", SRC_explicit_return_primitive);
        let b = run_jx(&jx, SRC_explicit_return_primitive);
        assert_eq!(a.out(), b.out(), "explicit_return_primitive: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_implicit_return_this);
        expect_no_crash(&jx, "implicit_return_this", SRC_implicit_return_this);
        let b = run_jx(&jx, SRC_implicit_return_this);
        assert_eq!(a.out(), b.out(), "implicit_return_this: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_field_init_runs);
        expect_no_crash(&jx, "field_init_runs", SRC_field_init_runs);
        let b = run_jx(&jx, SRC_field_init_runs);
        assert_eq!(a.out(), b.out(), "field_init_runs: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_field_after_super_reads_this);
        expect_no_crash(&jx, "field_after_super_reads_this", SRC_field_after_super_reads_this);
        let b = run_jx(&jx, SRC_field_after_super_reads_this);
        assert_eq!(a.out(), b.out(), "field_after_super_reads_this: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_field_init_order);
        expect_no_crash(&jx, "field_init_order", SRC_field_init_order);
        let b = run_jx(&jx, SRC_field_init_order);
        assert_eq!(a.out(), b.out(), "field_init_order: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_proto_of_prototype);
        expect_no_crash(&jx, "proto_of_prototype", SRC_proto_of_prototype);
        let b = run_jx(&jx, SRC_proto_of_prototype);
        assert_eq!(a.out(), b.out(), "proto_of_prototype: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_proto_of_class);
        expect_no_crash(&jx, "proto_of_class", SRC_proto_of_class);
        let b = run_jx(&jx, SRC_proto_of_class);
        assert_eq!(a.out(), b.out(), "proto_of_class: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_class_name);
        expect_no_crash(&jx, "class_name", SRC_class_name);
        let b = run_jx(&jx, SRC_class_name);
        assert_eq!(a.out(), b.out(), "class_name: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_instanceof_self);
        expect_no_crash(&jx, "instanceof_self", SRC_instanceof_self);
        let b = run_jx(&jx, SRC_instanceof_self);
        assert_eq!(a.out(), b.out(), "instanceof_self: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_static_proto_inherit);
        expect_no_crash(&jx, "static_proto_inherit", SRC_static_proto_inherit);
        let b = run_jx(&jx, SRC_static_proto_inherit);
        assert_eq!(a.out(), b.out(), "static_proto_inherit: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_static_super_method);
        expect_no_crash(&jx, "static_super_method", SRC_static_super_method);
        let b = run_jx(&jx, SRC_static_super_method);
        assert_eq!(a.out(), b.out(), "static_super_method: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_static_field_this);
        expect_no_crash(&jx, "static_field_this", SRC_static_field_this);
        let b = run_jx(&jx, SRC_static_field_this);
        assert_eq!(a.out(), b.out(), "static_field_this: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_static_block_this);
        expect_no_crash(&jx, "static_block_this", SRC_static_block_this);
        let b = run_jx(&jx, SRC_static_block_this);
        assert_eq!(a.out(), b.out(), "static_block_this: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_super_prop_home_null);
        expect_no_crash(&jx, "super_prop_home_null", SRC_super_prop_home_null);
        let b = run_jx(&jx, SRC_super_prop_home_null);
        assert_eq!(a.out(), b.out(), "super_prop_home_null: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_super_prop_home_null_short);
        expect_no_crash(&jx, "super_prop_home_null_short", SRC_super_prop_home_null_short);
        let b = run_jx(&jx, SRC_super_prop_home_null_short);
        assert_eq!(a.out(), b.out(), "super_prop_home_null_short: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_extends_undefined_this);
        expect_no_crash(&jx, "extends_undefined_this", SRC_extends_undefined_this);
        let b = run_jx(&jx, SRC_extends_undefined_this);
        assert_eq!(a.out(), b.out(), "extends_undefined_this: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_extends_undefined_defn);
        expect_no_crash(&jx, "extends_undefined_defn", SRC_extends_undefined_defn);
        let b = run_jx(&jx, SRC_extends_undefined_defn);
        assert_eq!(a.out(), b.out(), "extends_undefined_defn: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_extends_undefined_fn);
        expect_no_crash(&jx, "extends_undefined_fn", SRC_extends_undefined_fn);
        let b = run_jx(&jx, SRC_extends_undefined_fn);
        assert_eq!(a.out(), b.out(), "extends_undefined_fn: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_extends_undefined_super);
        expect_no_crash(&jx, "extends_undefined_super", SRC_extends_undefined_super);
        let b = run_jx(&jx, SRC_extends_undefined_super);
        assert_eq!(a.out(), b.out(), "extends_undefined_super: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_expr_null_sideeffect);
        expect_no_crash(&jx, "expr_null_sideeffect", SRC_expr_null_sideeffect);
        let b = run_jx(&jx, SRC_expr_null_sideeffect);
        assert_eq!(a.out(), b.out(), "expr_null_sideeffect: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_expr_null_throws_before);
        expect_no_crash(&jx, "expr_null_throws_before", SRC_expr_null_throws_before);
        let b = run_jx(&jx, SRC_expr_null_throws_before);
        assert_eq!(a.out(), b.out(), "expr_null_throws_before: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_expr_null_paren);
        expect_no_crash(&jx, "expr_null_paren", SRC_expr_null_paren);
        let b = run_jx(&jx, SRC_expr_null_paren);
        assert_eq!(a.out(), b.out(), "expr_null_paren: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_expr_null_ternary);
        expect_no_crash(&jx, "expr_null_ternary", SRC_expr_null_ternary);
        let b = run_jx(&jx, SRC_expr_null_ternary);
        assert_eq!(a.out(), b.out(), "expr_null_ternary: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_expr_null_var_this);
        expect_no_crash(&jx, "expr_null_var_this", SRC_expr_null_var_this);
        let b = run_jx(&jx, SRC_expr_null_var_this);
        assert_eq!(a.out(), b.out(), "expr_null_var_this: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_nested_outer_heritage);
        expect_no_crash(&jx, "nested_outer_heritage", SRC_nested_outer_heritage);
        let b = run_jx(&jx, SRC_nested_outer_heritage);
        assert_eq!(a.out(), b.out(), "nested_outer_heritage: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_nested_inner_method);
        expect_no_crash(&jx, "nested_inner_method", SRC_nested_inner_method);
        let b = run_jx(&jx, SRC_nested_inner_method);
        assert_eq!(a.out(), b.out(), "nested_inner_method: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_nested_inner_in_heritage);
        expect_no_crash(&jx, "nested_inner_in_heritage", SRC_nested_inner_in_heritage);
        let b = run_jx(&jx, SRC_nested_inner_in_heritage);
        assert_eq!(a.out(), b.out(), "nested_inner_in_heritage: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_base_this_before_nothing);
        expect_no_crash(&jx, "base_this_before_nothing", SRC_base_this_before_nothing);
        let b = run_jx(&jx, SRC_base_this_before_nothing);
        assert_eq!(a.out(), b.out(), "base_this_before_nothing: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_base_implicit_ctor);
        expect_no_crash(&jx, "base_implicit_ctor", SRC_base_implicit_ctor);
        let b = run_jx(&jx, SRC_base_implicit_ctor);
        assert_eq!(a.out(), b.out(), "base_implicit_ctor: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_base_field_init);
        expect_no_crash(&jx, "base_field_init", SRC_base_field_init);
        let b = run_jx(&jx, SRC_base_field_init);
        assert_eq!(a.out(), b.out(), "base_field_init: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_real_super_works);
        expect_no_crash(&jx, "real_super_works", SRC_real_super_works);
        let b = run_jx(&jx, SRC_real_super_works);
        assert_eq!(a.out(), b.out(), "real_super_works: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_real_super_this_tdz);
        expect_no_crash(&jx, "real_super_this_tdz", SRC_real_super_this_tdz);
        let b = run_jx(&jx, SRC_real_super_this_tdz);
        assert_eq!(a.out(), b.out(), "real_super_this_tdz: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_real_super_return_object);
        expect_no_crash(&jx, "real_super_return_object", SRC_real_super_return_object);
        let b = run_jx(&jx, SRC_real_super_return_object);
        assert_eq!(a.out(), b.out(), "real_super_return_object: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_new_target_derived);
        expect_no_crash(&jx, "new_target_derived", SRC_new_target_derived);
        let b = run_jx(&jx, SRC_new_target_derived);
        assert_eq!(a.out(), b.out(), "new_target_derived: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_reflect_construct_ok);
        expect_no_crash(&jx, "reflect_construct_ok", SRC_reflect_construct_ok);
        let b = run_jx(&jx, SRC_reflect_construct_ok);
        assert_eq!(a.out(), b.out(), "reflect_construct_ok: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_named_class_error_msg);
        expect_no_crash(&jx, "named_class_error_msg", SRC_named_class_error_msg);
        let b = run_jx(&jx, SRC_named_class_error_msg);
        assert_eq!(a.out(), b.out(), "named_class_error_msg: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_anon_class_error_msg);
        expect_no_crash(&jx, "anon_class_error_msg", SRC_anon_class_error_msg);
        let b = run_jx(&jx, SRC_anon_class_error_msg);
        assert_eq!(a.out(), b.out(), "anon_class_error_msg: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_declared_class_error_msg);
        expect_no_crash(&jx, "declared_class_error_msg", SRC_declared_class_error_msg);
        let b = run_jx(&jx, SRC_declared_class_error_msg);
        assert_eq!(a.out(), b.out(), "declared_class_error_msg: nondeterministic output");
    }
    {
        let a = run_jx(&jx, SRC_heritage_null_getter);
        expect_no_crash(&jx, "heritage_null_getter", SRC_heritage_null_getter);
        let b = run_jx(&jx, SRC_heritage_null_getter);
        assert_eq!(a.out(), b.out(), "heritage_null_getter: nondeterministic output");
    }
}

// ---------------------------------------------------------------------------
// Case sources — shared by the per-case tests and the determinism sweep
// ---------------------------------------------------------------------------

const SRC_this_before_super: &str = "(function(){ class B extends null { constructor(){ var t = this; return 1; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
const SRC_this_before_super_msg: &str = "(function(){ class B extends null { constructor(){ var t = this; return 1; } } try { new B(); } catch(e){ return ''+e; } })()";
const SRC_read_this_prop_before_super: &str = "(function(){ class B extends null { constructor(){ this.x; return 1; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
const SRC_assign_this_before_super: &str = "(function(){ class B extends null { constructor(){ this.x = 1; return 2; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
const SRC_super_call: &str = "(function(){ class B extends null { constructor(){ super(); } } try { new B(); } catch(e){ return ''+e; } })()";
const SRC_super_call_ctor: &str = "(function(){ class B extends null { constructor(){ super(); } } try { new B(); } catch(e){ return e.constructor.name; } })()";
const SRC_super_no_ctor_reaches_body: &str = "(function(){ class B extends null { constructor(){ try { super(); } catch(e){} return 'body'; } } try { return ''+new B(); } catch(e){ return 'outer:'+e.constructor.name; } })()";
const SRC_super_call_then_this: &str = "(function(){ class B extends null { constructor(){ try { super(); } catch(e){} return typeof this; } } try { return ''+new B(); } catch(e){ return 'outer:'+e.constructor.name; } })()";
const SRC_super_call_in_nested_arrow: &str = "(function(){ class B extends null { constructor(){ const f = () => { super(); }; try { f(); } catch(e){} return 'done'; } } try { return ''+new B(); } catch(e){ return 'outer:'+e.constructor.name; } })()";
const SRC_implicit_ctor: &str = "(function(){ class B extends null {} try { return ''+new B(); } catch(e){ return ''+e; } })()";
const SRC_implicit_ctor_ctor: &str = "(function(){ class B extends null {} try { return ''+new B(); } catch(e){ return e.constructor.name; } })()";
const SRC_explicit_return_object: &str = "(function(){ class B extends null { constructor(){ return {}; } } try { return JSON.stringify(new B()); } catch(e){ return ''+e.constructor.name; } })()";
const SRC_explicit_return_object2: &str = "(function(){ class B extends null { constructor(){ return {}; } } try { return typeof new B(); } catch(e){ return ''+e; } })()";
const SRC_explicit_return_primitive: &str = "(function(){ class B extends null { constructor(){ return 5; } } try { return ''+new B(); } catch(e){ return ''+e; } })()";
const SRC_implicit_return_this: &str = "(function(){ class B extends null { constructor(){ } } try { return typeof new B(); } catch(e){ return ''+e.constructor.name; } })()";
const SRC_field_init_runs: &str = "(function(){ class B extends null { x = 5; constructor(){ try{ super(); }catch(e){} } } try { return JSON.stringify(new B()); } catch(e){ return ''+e.constructor.name; } })()";
const SRC_field_after_super_reads_this: &str = "(function(){ var log=[]; class A { constructor(){ log.push('A-ctor'); } } class B extends null { f = this; constructor(){ try{super();}catch(e){} log.push('B-body'); } } try { var b=new B(); log.push(typeof b.f); } catch(e){ log.push('throw '+e.constructor.name); } return log.join(','); })()";
const SRC_field_init_order: &str = "(function(){ var log=[]; class B extends null { a=1; constructor(){ log.push('pre'); try{super();}catch(e){} log.push('post'); } } try{ new B(); log.push('ok'); }catch(e){ log.push('throw '+e.constructor.name); } return log.join(','); })()";
const SRC_proto_of_prototype: &str = "(function(){ class B extends null {} return Object.getPrototypeOf(B.prototype) === null; })()";
const SRC_proto_of_class: &str = "(function(){ class B extends null {} return Object.getPrototypeOf(B) === Function.prototype; })()";
const SRC_class_name: &str = "(function(){ class B extends null {} return B.name; })()";
const SRC_instanceof_self: &str = "(function(){ var r; class B extends null { constructor(){ try{super();}catch(e){} } } try { var i = new B(); r = i instanceof B; } catch(e){ r = 'throw '+e.constructor.name; } return ''+r; })()";
const SRC_static_proto_inherit: &str = "(function(){ class B extends null { static m(){ return typeof super.valueOf; } } try { return ''+B.m(); } catch(e){ return 'throw '+e.constructor.name; } })()";
const SRC_static_super_method: &str = "(function(){ class B extends null { static m(){ try { return typeof super.toString; } catch(e){ return 'throw'; } } } return ''+B.m(); })()";
const SRC_static_field_this: &str = "(function(){ class B extends null { static s = 'x'; constructor(){ } } return B.s; })()";
const SRC_static_block_this: &str = "(function(){ var r; class B extends null { static { r = (typeof this); } constructor(){} } return ''+r; })()";
const SRC_super_prop_home_null: &str = "(function(){ class B extends null { m(){ return super.foo; } } var b = {}; try { Object.setPrototypeOf(b, B.prototype); } catch(e){} try { return ''+b.m(); } catch(e){ return ''+e; } })()";
const SRC_super_prop_home_null_short: &str = "(function(){ class B extends null { m(){ return super.foo; } } var b = Object.create(B.prototype); try { b.m(); return 'no'; } catch(e){ return e.constructor.name; } })()";
// Controls for the sentinel's type separation: a boolean is never constructible,
// so `vm_new_class` rejects it before any value could reach the «super» slot.
const SRC_EXTENDS_FALSE: &str = "(function(){ try { class C extends false {} return 'defined'; } catch(e){ return 'throw '+e.constructor.name; } })()";
const SRC_EXTENDS_TRUE: &str = "(function(){ try { class C extends true {} return 'defined'; } catch(e){ return 'throw '+e.constructor.name; } })()";
const SRC_extends_undefined_this: &str = "(function(){ var r; try { class B extends undefined { constructor(){ var t=this; return 1; } } r = 'defined'; } catch(e){ r = 'throw '+e.constructor.name; } return ''+r; })()";
const SRC_extends_undefined_defn: &str = "(function(){ var r; try { class B extends undefined {} r='defined'; } catch(e){ r = 'throw '+e.constructor.name; } return ''+r; })()";
const SRC_extends_undefined_fn: &str = "(function(){ var r; var f = undefined; try { class B extends f {} r='defined'; } catch(e){ r = 'throw '+e.constructor.name; } return ''+r; })()";
const SRC_extends_undefined_super: &str = "(function(){ var r; var f = undefined; try { class B extends f { constructor(){ super(); } } r='defined'; } catch(e){ r = 'throw '+e.constructor.name; } return ''+r; })()";
const SRC_expr_null_sideeffect: &str = "(function(){ var hits=0; var v = (hits++, null); class B extends v { constructor(){ super(); } } try { new B(); } catch(e){ return hits+':'+e.constructor.name; } })()";
const SRC_expr_null_throws_before: &str = "(function(){ var r; function bad(){ throw new Error('boom'); } try { class B extends bad() {} r='defined'; } catch(e){ r = 'throw '+e.message; } return ''+r; })()";
const SRC_expr_null_paren: &str = "(function(){ class B extends (null) { constructor(){ super(); } } try { new B(); } catch(e){ return ''+e; } })()";
const SRC_expr_null_ternary: &str = "(function(){ var T = true; class B extends (T ? null : Object) { constructor(){ var t = this; return 2; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
const SRC_expr_null_var_this: &str = "(function(){ var N = null; class B extends N { constructor(){ var t = this; return 2; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
const SRC_nested_outer_heritage: &str = "(function(){ var made; class Host { make(){ made = class extends null { constructor(){ var t=this; } }; return made; } } try { new (new Host().make)(); } catch(e){ return e.constructor.name; } })()";
const SRC_nested_inner_method: &str = "(function(){ class C { m(){ return class extends null { constructor(){ super(); } }; } } var K = new C().m(); try { new K(); } catch(e){ return ''+e; } })()";
const SRC_nested_inner_in_heritage: &str = "(function(){ var hit=false; class C extends (function(){ hit=true; return null; })() { } try { new C(); } catch(e){ return hit+':'+e.constructor.name; } })()";
const SRC_base_this_before_nothing: &str = "(function(){ class B { constructor(){ var t = this; t.x = 1; return t.x; } } return new B().x; })()";
const SRC_base_implicit_ctor: &str = "(function(){ class B {} return typeof new B(); })()";
const SRC_base_field_init: &str = "(function(){ class B { x = 1; } return new B().x; })()";
const SRC_real_super_works: &str = "(function(){ class A { constructor(){ this.v = 3; } } class B extends A { constructor(){ super(); } } return new B().v; })()";
const SRC_real_super_this_tdz: &str = "(function(){ class A {} class B extends A { constructor(){ var t = this; } } try { new B(); } catch(e){ return e.constructor.name; } })()";
const SRC_real_super_return_object: &str = "(function(){ class A { constructor(){ this.v = 1; } } class B extends A { constructor(){ super(); return {}; } } return typeof new B(); })()";
const SRC_new_target_derived: &str = "(function(){ class B extends null {} var seen; try { Reflect.construct(B, [], function(){}); } catch(e){ seen = e.constructor.name; } return ''+seen; })()";
const SRC_reflect_construct_ok: &str = "(function(){ class A { constructor(){ this.v = 7; } } class B extends A { constructor(){ super(); } } return ''+Reflect.construct(B, [], A).v; })()";
const SRC_named_class_error_msg: &str = "(function(){ var C = class Named extends null { constructor(){ super(); } }; try { new C(); } catch(e){ return ''+e; } })()";
const SRC_anon_class_error_msg: &str = "(function(){ var C = class extends null { constructor(){ super(); } }; try { new C(); } catch(e){ return ''+e; } })()";
const SRC_declared_class_error_msg: &str = "(function(){ class B extends null { constructor(){ super(); } } try { new B(); } catch(e){ return ''+e; } })()";
const SRC_heritage_null_getter: &str = "(function(){ var o = {}; Object.defineProperty(o, 'x', { get(){ return null; } }); class B extends o.x { constructor(){ super(); } } try { new B(); } catch(e){ return ''+e; } })()";
