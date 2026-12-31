//! Pins for the **register copy / drop** path in `vm::interpreter`.
//!
//! Two code-generation-only changes are exercised here:
//!
//! 1. `Interpreter::get_reg`, the `Mov`/`CheckTDZ` copy lanes, the own-load IC
//!    hit and the call-argument read now copy through
//!    `ops_objects::clone_value` (the same clone with the trivially copyable
//!    variants inlined) instead of the outlined `Value::clone`.
//! 2. `Interpreter::set_reg`, `set_reg_step` and the decoded dispatch lanes
//!    overwrite a register slot through `Interpreter::store_value`, which skips
//!    the outlined `drop_glue::<Value>` call when the value being replaced owns
//!    no Rust allocation (`String`/`Utf16String`/`BuiltinMethod` are the only
//!    owning variants; every other variant is a scalar or an arena index).
//!
//! Neither change may alter an answer, so every case below is a differential
//! against the exact text `node v22` prints for the same source, and each case
//! is run on **two independent execution paths** (`--tier=vm-only`, which is
//! the bytecode interpreter this file's changes live in, and the default
//! hybrid tier) so a copy that wrongly moves a live value cannot hide behind a
//! single path.
//!
//! The programs are chosen for the one failure mode these changes could
//! introduce — a *move* where the source is still live:
//!
//! * a register read AGAIN after being copied (`Mov`, `CheckTDZ`, IC hit),
//! * the same object aliased through two registers, then mutated through one,
//! * identity (`===`) of a returned value against its source,
//! * `String`/`Utf16String`/bound-method values (the variants that own a Rust
//!   allocation) being replaced in a register, which must still be released
//!   exactly once and must never corrupt a still-live copy,
//! * getters/setters, closures, `arguments`, spread, generators, `try`/`catch`/
//!   `finally`, and loops whose induction variable is a TDZ-checked binding.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program. Every program here finishes in well under a
/// second; the bound only turns a hang into a failure.
const TIMEOUT: Duration = Duration::from_secs(60);
const POLL: Duration = Duration::from_millis(2);

/// The two execution paths every program must agree on.
const TIERS: &[&str] = &["vm-only", "hybrid"];

fn jx_binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jx"))
}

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
            .join("\n")
    }

    fn describe(&self) -> String {
        let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out().replace('\n', " / ")),
            Outcome::Err(c) => format!("exited {c}: {first}"),
            Outcome::Signal(s) => format!("killed by signal {s} — CRASH"),
            Outcome::Hang => "HANG: still running".to_string(),
        }
    }
}

/// A scratch directory that is removed when the test ends.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jx-valueclone-{}-{}-{}",
        std::process::id(),
        n,
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch directory");
    Scratch(dir)
}

fn read_all<R: std::io::Read>(pipe: Option<R>) -> String {
    let mut s = String::new();
    if let Some(mut p) = pipe {
        let _ = p.read_to_string(&mut s);
    }
    s
}

fn run_program(src: &str, tier: &str) -> Run {
    let dir = scratch("run");
    let entry = dir.0.join("main.js");
    if std::fs::write(&entry, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let mut cmd = Command::new(jx_binary());
    cmd.arg(format!("--tier={tier}"))
        .arg(&entry)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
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
                let stdout = read_all(child.stdout.take());
                let stderr = read_all(child.stderr.take());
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

fn one_line(src: &str) -> String {
    src.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Run `src` on every tier and require each to print exactly `want`.
fn exact(tag: &str, src: &str, want: &str) {
    for tier in TIERS {
        let run = run_program(src, tier);
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{tag} [{tier}]: expected exit 0 printing `{}`, got {}",
            want.replace('\n', " / "),
            run.describe()
        );
        assert_eq!(
            run.out(),
            want,
            "{tag} [{tier}]: wrong answer for `{}`",
            one_line(src)
        );
    }
}

// ---------------------------------------------------------------------------
// 1. A register read AGAIN after being copied (the move-vs-clone hazard)
// ---------------------------------------------------------------------------

/// `Mov`/`CheckTDZ` copy a register. The source is live afterwards, so both
/// registers must keep observing the SAME object, and a write through either
/// must be visible through the other.
#[test]
fn a_copied_register_stays_aliased() {
    let src = "let o = {n: 1};\n\
         let p = o;\n\
         p.n = 2;\n\
         print(o.n);\n\
         o.n = 3;\n\
         print(p.n);\n\
         print(o === p);";
    exact("alias", src, "2\n3\ntrue");
}

/// The copy is made repeatedly in a loop (the hot lane) and every copy keeps
/// referring to the one object.
#[test]
fn loop_copies_of_one_object_stay_identical() {
    let src = "const o = {v: 0};\n\
         let same = 0;\n\
         for (let i = 0; i < 2000; i++) {\n\
           const q = o;\n\
           q.v = q.v + 1;\n\
           if (q === o) same++;\n\
         }\n\
         print(o.v);\n\
         print(same);";
    exact("loop-alias", src, "2000\n2000");
}

/// A `let` in a loop body is a TDZ-checked binding (`CheckTDZ dst, src`): the
/// value is copied into the binding's register and the initializer's register
/// is read again afterwards.
#[test]
fn tdz_binding_copies_do_not_steal_the_initializer() {
    let src = "let keep = {k: 1};\n\
         let s = 0;\n\
         for (let i = 0; i < 100; i++) {\n\
           let b = keep;\n\
           b.k = b.k + 1;\n\
           s += keep.k;\n\
         }\n\
         print(keep.k);\n\
         print(s);";
    // keep.k ends at 101; s = 2+3+...+101 = 5150
    exact("tdz-copy", src, "101\n5150");
}

/// Two locals initialised from one register, then both read.
#[test]
fn two_bindings_from_one_initializer() {
    let src = "const a = 'shared';\n\
         let s = '';\n\
         for (let i = 0; i < 3; i++) {\n\
           const x = a;\n\
           const y = a;\n\
           s = s + x + y;\n\
         }\n\
         print(s);\n\
         print(a);";
    exact("two-bindings", src, "sharedsharedsharedsharedsharedshared\nshared");
}

// ---------------------------------------------------------------------------
// 2. Return-value identity and the call paths
// ---------------------------------------------------------------------------

/// A returned value must be the caller's exact value (identity, not a copy of
/// a copy): the return register is dead after `Ret`, which is exactly the
/// place a careless move would corrupt.
#[test]
fn return_value_identity_is_preserved() {
    let src = "function id(v) { return v; }\n\
         const o = {t: 1};\n\
         const a = id(o);\n\
         const b = id(a);\n\
         print(a === o, b === o);\n\
         b.t = 9;\n\
         print(o.t);\n\
         function mk() { return {z: 1}; }\n\
         const m = mk();\n\
         m.z = 2;\n\
         print(m.z);";
    exact("ret-identity", src, "true true\n9\n2");
}

/// The callee's parameter is a copy of the argument: mutating the parameter
/// must not mutate the caller's binding, and vice versa — but both still point
/// at one object when the argument IS an object.
#[test]
fn call_arguments_are_copied_not_stolen() {
    let src = "function f(x) { x = x + 1; return x; }\n\
         let n = 5;\n\
         print(f(n), n);\n\
         function g(o) { o.k = 2; }\n\
         const obj = {k: 1};\n\
         g(obj);\n\
         print(obj.k);\n\
         function h(a, b) { return a === b; }\n\
         const shared = {};\n\
         print(h(shared, shared));";
    exact("args", src, "6 5\n2\ntrue");
}

/// A method call passes its receiver as `this`; the receiver register is live
/// after the call and must still be the same object.
#[test]
fn method_receiver_survives_the_call() {
    let src = "const o = {\n\
           v: 0,\n\
           bump() { this.v = this.v + 1; return this; }\n\
         };\n\
         let s = 0;\n\
         for (let i = 0; i < 1000; i++) { s += (o.bump() === o ? 1 : 0); }\n\
         print(o.v);\n\
         print(s);";
    exact("method-this", src, "1000\n1000");
}

// ---------------------------------------------------------------------------
// 3. The owning variants: String / Utf16String / bound method
// ---------------------------------------------------------------------------

/// `String` is an `Arc` payload, so a replaced string register must release it
/// exactly once — no double free, no use of a stale copy.
#[test]
fn string_registers_replaced_in_a_loop() {
    let src = "let s = 'a';\n\
         let last = '';\n\
         for (let i = 0; i < 5000; i++) {\n\
           const prev = s;\n\
           s = prev + 'b';\n\
           last = prev;\n\
         }\n\
         print(s.length);\n\
         print(last.length);\n\
         print(s.slice(0, 3), s.slice(-2));";
    exact("strings", src, "5001\n5000\nabb bb");
}

/// A string kept in one register while another register holding the same
/// string is overwritten must still read back the original text.
#[test]
fn string_aliases_survive_a_replaced_sibling() {
    let src = "const keep = 'hello';\n\
         let other = keep;\n\
         let s = '';\n\
         for (let i = 0; i < 1000; i++) {\n\
           other = 'x';\n\
           s = keep;\n\
         }\n\
         print(other);\n\
         print(s);\n\
         print(keep.toUpperCase());";
    exact("string-alias", src, "x\nhello\nHELLO");
}

/// Bound methods (`Value::BuiltinMethod`, a `Box<Value>` + `String`) are the
/// third owning variant: a method value copied into another register and then
/// overwritten must not free the still-live copy, and the receiver must still
/// answer correctly afterwards.
#[test]
fn bound_method_values_survive_overwrite() {
    let src = "const s = 'abc';\n\
         let f = s.toUpperCase;\n\
         for (let i = 0; i < 500; i++) {\n\
           const g = f;\n\
           f = 'r' + i;\n\
         }\n\
         print(f);\n\
         print(s.toUpperCase());";
    exact("bound-method", src, "r499\nABC");
}

// ---------------------------------------------------------------------------
// 4. Observable accessors, closures, arguments, spread
// ---------------------------------------------------------------------------

/// A getter runs guest code between the read and the store of the destination
/// register: the receiver register must still be live afterwards.
#[test]
fn getters_and_setters_observe_the_live_receiver() {
    let src = "let log = [];\n\
         const o = {\n\
           _v: 1,\n\
           get v() { log.push('g' + this._v); return this._v; },\n\
           set v(x) { log.push('s' + x); this._v = x; }\n\
         };\n\
         let total = 0;\n\
         for (let i = 0; i < 50; i++) { total += o.v; o.v = i; }\n\
         print(total);\n\
         print(log.length);\n\
         print(o._v);\n\
         print(log[0], log[1]);";
    exact("accessors", src, "1177\n100\n49\ng1 s0");
}

/// Closures capture bindings, not copies: after the loop the captured value is
/// the final one, and the captured object is the same object.
#[test]
fn closures_capture_the_binding_not_a_snapshot() {
    let src = "let n = 0;\n\
         const inc = () => { n = n + 1; return n; };\n\
         for (let i = 0; i < 10; i++) inc();\n\
         print(n);\n\
         const obj = {k: 1};\n\
         const get = () => obj;\n\
         get().k = 7;\n\
         print(obj.k);\n\
         const fns = [];\n\
         for (let i = 0; i < 3; i++) { const j = i; fns.push(() => j); }\n\
         print(fns[0](), fns[1](), fns[2]());";
    exact("closures", src, "10\n7\n0 1 2");
}

/// `arguments` and spread copy values; mutating a spread copy must not touch
/// the source array, and `arguments` must stay readable after the call.
#[test]
fn arguments_and_spread_copy_values() {
    let src = "function sum() {\n\
           let t = 0;\n\
           for (let i = 0; i < arguments.length; i++) t += arguments[i];\n\
           return t;\n\
         }\n\
         print(sum(1, 2, 3));\n\
         const arr = [1, 2, 3];\n\
         const copy = [...arr];\n\
         copy[0] = 99;\n\
         print(arr[0], copy[0]);\n\
         const o = {a: 1};\n\
         const spread = {...o};\n\
         spread.a = 5;\n\
         print(o.a, spread.a);";
    exact("args-spread", src, "6\n1 99\n1 5");
}

// ---------------------------------------------------------------------------
// 5. Generators, try/catch/finally, loops
// ---------------------------------------------------------------------------

/// A generator suspends and resumes; the yielded values are copies and the
/// generator's own locals must survive the suspension.
#[test]
fn generator_values_survive_suspension() {
    let src = "function* gen() {\n\
           const o = {n: 0};\n\
           for (let i = 0; i < 3; i++) { o.n = i; yield o; }\n\
           return o.n;\n\
         }\n\
         const it = gen();\n\
         let seen = '';\n\
         let step = it.next();\n\
         while (!step.done) { seen += step.value.n; step.value.n = 100; step = it.next(); }\n\
         print(seen);\n\
         print(step.value);";
    // The consumer mutates the yielded object, so the generator's own
    // binding observes it: the `return` value is 100, not 2.
    exact("generator", src, "012\n100");
}

/// `try`/`catch`/`finally` unwinds through the same register file: the
/// finally block must see the live binding and the catch must bind the thrown
/// value exactly once.
#[test]
fn try_catch_finally_keep_live_bindings() {
    let src = "let log = '';\n\
         function f(n) {\n\
           const o = {n};\n\
           try {\n\
             if (n > 1) throw o;\n\
             log += 'ok';\n\
           } catch (e) {\n\
             log += 'c' + e.n;\n\
             e.n = 9;\n\
           } finally {\n\
             log += 'f' + o.n;\n\
           }\n\
           return o.n;\n\
         }\n\
         print(f(1), f(2));\n\
         print(log);";
    exact("try", src, "1 9\nokf1c2f9");
}

/// The scalar hot lanes (`Add`/`BitAnd`/comparisons/`Not`) overwrite their
/// destination register on every iteration; a loop must still compute the
/// exact sum, and the loop's accumulator must be read again each time.
#[test]
fn scalar_loops_overwrite_destinations_exactly() {
    let src = "let total = 0;\n\
         for (let i = 0; i < 100000; i++) {\n\
           total += (i & 7) + (i % 3);\n\
           if (!(i < 99999)) total += 1;\n\
         }\n\
         print(total);\n\
         let f = 0;\n\
         for (let i = 0; i < 1000; i++) f = f + 0.5;\n\
         print(f);\n\
         let neg = 1;\n\
         for (let i = 0; i < 100; i++) neg = -neg;\n\
         print(neg);";
    // The exact text node v22 prints for this source.
    exact("scalars", src, "450000\n500\n1");
}

/// The same value copied through many registers, then all read back.
#[test]
fn many_register_copies_all_read_back() {
    let src = "const o = {tag: 'x'};\n\
         let s = 0;\n\
         for (let i = 0; i < 200; i++) {\n\
           let a = o, b = a, c = b, d = c, e = d;\n\
           if (e === o) s++;\n\
           e.tag = e.tag === 'x' ? 'y' : 'x';\n\
         }\n\
         print(s);\n\
         print(o.tag);";
    // The tag flips once per iteration, so 200 flips restore `x`.
    exact("many-copies", src, "200\nx");
}
