//! `class`, `this` and `new` — the JX-IR class lowering.
//!
//! A class is not a new kind of value in this compiler. Its instances are
//! ordinary `AllocObject` allocations of one shape; its constructor and its
//! methods are ordinary functions whose hidden leading parameter is the
//! instance (exactly the slot the closure `$env` parameter already uses);
//! `new C(args)` is the allocation followed by a call of the constructor with
//! the fresh object in that parameter; and `o.m(args)` is a call of the method
//! with `o` in it. Nothing here needs an IR op the object-literal and closure
//! paths did not already have.
//!
//! Every expected value below was taken from node v22.23.3 running the
//! identical source. The forms this subset cannot represent are pinned as
//! *clean* non-zero exits — never a wrong answer, never a signal, never a hang —
//! and each of those is a form node itself rejects (a temporal-dead-zone use, a
//! `TypeError` for `this` in a plain function, …) or a form with no
//! representation here (`get`/`set`, class fields, class expressions).
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(10);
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
            Outcome::Err(c) => {
                let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG: still running after 10s".to_string(),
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

/// Compile and run `src`, writing it to a scratch file first.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_classes");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "cl_{}_{}_{}.js",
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

/// A tiny non-cryptographic hash, only to keep scratch filenames distinct.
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
    assert_eq!(run.out(), want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
}

/// Exit 0 with any output — the program ran to completion. Used where the
/// contract under test is only "this is legal here" and the printed value is a
/// separate, pre-existing divergence from node recorded elsewhere.
fn expect_ok(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected a clean run, got {}",
        name,
        run.describe()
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

/// The crash-safety invariant shared by every case.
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
// The constructor, fields set through `this`, and a method reading them
// ---------------------------------------------------------------------------

#[test]
fn classes_constructor_field_and_method() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "ctor_field_method",
        "class C { constructor(a) { this.a = a; } m() { return this.a; } }\n\
         let o = new C(5);\nprint(o.a);\nprint(o.m());",
        "5 5",
    );
    // The same class with a float and a negative field.
    expect_out(
        &jx,
        "ctor_float_field",
        "class C { constructor(a) { this.a = a; } m() { return this.a; } }\n\
         let o = new C(2.5);\nprint(o.a);\nprint(o.m());",
        "2.5 2.5",
    );
    // A field assigned a literal rather than a parameter.
    expect_out(
        &jx,
        "ctor_literal_field",
        "class C { constructor() { this.a = 7; } m() { return this.a; } }\n\
         print(new C().a);\nprint(new C().m());",
        "7 7",
    );
}

#[test]
fn classes_multiple_fields_and_methods() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "two_fields_two_methods",
        "class P { constructor(x,y){ this.x=x; this.y=y; } \
         sum(){ return this.x+this.y; } twice(){ return this.sum()*2; } }\n\
         let p = new P(3,4);\nprint(p.sum());\nprint(p.twice());",
        "7 14",
    );
    // Three fields, and a method that reads them in a different order.
    expect_out(
        &jx,
        "three_fields",
        "class P { constructor(a,b,c){ this.a=a; this.b=b; this.c=c; } \
         rev(){ return this.c*100 + this.b*10 + this.a; } }\n\
         print(new P(1,2,3).rev());",
        "321",
    );
    // A method calling another method through `this`, two levels deep.
    expect_out(
        &jx,
        "method_calls_method",
        "class P { constructor(v){ this.v=v; } a(){ return this.v+1; } \
         b(){ return this.a()*2; } c(){ return this.b()+this.a(); } }\n\
         print(new P(1).c());",
        "6",
    );
}

#[test]
fn classes_method_with_parameters_and_arithmetic() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "method_params",
        "class Q { constructor(v){ this.v=v; } addk(k){ return this.v + k*2; } \
         scale(a,b){ return this.v*a+b; } }\n\
         let q = new Q(10);\nprint(q.addk(5));\nprint(q.scale(3,1));",
        "20 31",
    );
    // Arithmetic on a float field.
    expect_out(
        &jx,
        "method_float_arithmetic",
        "class Q { constructor(v){ this.v=v; } half(){ return this.v/2.0; } \
         addk(k){ return this.v+k; } }\n\
         let q = new Q(1.5);\nprint(q.half());\nprint(q.addk(0.25));",
        "0.75 1.75",
    );
}

#[test]
fn classes_constructor_arities() {
    let Some(jx) = binary() else { return };
    // No arguments at all.
    expect_out(
        &jx,
        "ctor_no_args",
        "class R { constructor(){ this.z = 7; } get(){ return this.z; } }\n\
         print(new R().get());\nprint(new R().z);",
        "7 7",
    );
    // Several arguments.
    expect_out(
        &jx,
        "ctor_several_args",
        "class S { constructor(a,b,c){ this.a=a; this.b=b; this.c=c; } \
         tot(){ return this.a+this.b+this.c; } }\n\
         print(new S(1,2,3).tot());\nprint(new S(10,20,30).a);",
        "6 10",
    );
    // A missing argument is `undefined`, exactly as node defines it.
    expect_out(
        &jx,
        "ctor_missing_arg",
        "class C { constructor(a){ this.a=a; } }\nprint(new C().a);",
        "undefined",
    );
}

#[test]
fn classes_instances_do_not_share_state() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "two_instances",
        "class C { constructor(a) { this.a = a; } m() { return this.a; } }\n\
         let i1 = new C(1);\nlet i2 = new C(2);\n\
         print(i1.a);\nprint(i2.a);\nprint(i1.m());\nprint(i2.m());",
        "1 2 1 2",
    );
    // A write through one instance must not be visible through the other.
    expect_out(
        &jx,
        "instances_independent_after_write",
        "class C { constructor(a) { this.a = a; } m() { return this.a; } }\n\
         let i1 = new C(1);\nlet i2 = new C(2);\ni1.a = 9;\n\
         print(i1.a);\nprint(i2.a);\nprint(i2.m());",
        "9 2 2",
    );
    // Many instances, accumulated through a loop.
    expect_out(
        &jx,
        "instances_in_a_loop",
        "class C { constructor(a) { this.a = a; } m() { return this.a; } }\n\
         let s = 0;\nfor (let i = 0; i < 5; i = i + 1) { let o = new C(i); s = s + o.m(); }\n\
         print(s);",
        "10",
    );
}

#[test]
fn classes_a_class_is_a_value() {
    let Some(jx) = binary() else { return };
    // `let K = C` aliases the class; `new K(1)` constructs through the alias.
    expect_out(
        &jx,
        "class_alias",
        "class C { constructor(a) { this.a = a; } m() { return this.a; } }\n\
         let K = C;\nlet k1 = new K(9);\nprint(k1.a);\nprint(k1.m());",
        "9 9",
    );
    // The class's own name is visible inside a method body, as in JS.
    expect_out(
        &jx,
        "class_name_inside_a_method",
        "class C { constructor(a) { this.a = a; } \
         clone() { return new C(this.a); } }\n\
         let o = new C(4);\nprint(o.clone().a);",
        "4",
    );
}

// ---------------------------------------------------------------------------
// What a method can hand back
// ---------------------------------------------------------------------------

#[test]
fn classes_method_return_kinds() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "returns_object",
        "class T { constructor(){ this.n = 1; } obj(){ return {a:this.n, b:this.n+1}; } }\n\
         let t = new T();\nprint(t.obj());\nprint(t.obj().b);",
        "{ a: 1, b: 2 } 2",
    );
    expect_out(
        &jx,
        "returns_array",
        "class T { constructor(){ this.n = 1; } arr(){ return [this.n, this.n+1]; } }\n\
         let t = new T();\nprint(t.arr());\nprint(t.arr()[1]);",
        "[ 1, 2 ] 2",
    );
    expect_out(
        &jx,
        "returns_float",
        "class T { constructor(){ this.n = 1; } fl(){ return 1.5; } \
         half(){ return this.n / 2.0; } }\n\
         let t = new T();\nprint(t.fl());\nprint(t.half());",
        "1.5 0.5",
    );
    expect_out(
        &jx,
        "returns_bool",
        "class T { constructor(){ this.n = 1; } bo(){ return true; } lt(x){ return this.n < x; } }\n\
         let t = new T();\nprint(t.bo());\nprint(t.lt(5));\nprint(t.lt(0));",
        "true true false",
    );
    expect_out(
        &jx,
        "returns_string",
        "class T { constructor(){ this.n = 1; } st(){ return \"hi\"; } }\n\
         let t = new T();\nprint(t.st());",
        "hi",
    );
    // The instance itself.
    expect_out(
        &jx,
        "returns_this",
        "class I { constructor(v){ this.v=v; } self(){ return this; } }\n\
         print(new I(3).self().v);",
        "3",
    );
}

// ---------------------------------------------------------------------------
// Where the result of `new` may be read from
// ---------------------------------------------------------------------------

#[test]
fn classes_new_result_positions() {
    let Some(jx) = binary() else { return };
    let pre = "class C { constructor(a) { this.a = a; } m(){ return this.a; } }\n";
    expect_out(
        &jx,
        "in_a_variable",
        &format!("{}let o = new C(3);\nprint(o.a);", pre),
        "3",
    );
    expect_out(
        &jx,
        "in_a_field",
        &format!("{}let holder = {{c: new C(4)}};\nprint(holder.c.a);", pre),
        "4",
    );
    expect_out(
        &jx,
        "in_an_array_element",
        &format!("{}let arr = [new C(5), new C(6)];\nprint(arr[0].a);\nprint(arr[1].a);", pre),
        "5 6",
    );
    expect_out(
        &jx,
        "in_a_parameter",
        &format!("{}function take(x){{ return x.a; }}\nprint(take(new C(7)));", pre),
        "7",
    );
    expect_out(
        &jx,
        "chained",
        &format!("{}print(new C(8).m());", pre),
        "8",
    );
    // A method call through each of those positions.
    expect_out(
        &jx,
        "method_through_a_field",
        &format!("{}let holder = {{c: new C(4)}};\nprint(holder.c.m());", pre),
        "4",
    );
    expect_out(
        &jx,
        "method_through_an_element",
        &format!("{}let arr = [new C(5)];\nprint(arr[0].m());", pre),
        "5",
    );
    expect_out(
        &jx,
        "method_through_a_parameter",
        &format!("{}function call(o){{ return o.m(); }}\nprint(call(new C(6)));", pre),
        "6",
    );
}

// ---------------------------------------------------------------------------
// `this` in a nested function
// ---------------------------------------------------------------------------

#[test]
fn classes_arrow_functions_capture_this() {
    let Some(jx) = binary() else { return };
    // An arrow captures `this` lexically, so it sees the instance.
    expect_out(
        &jx,
        "arrow_captures_this",
        "class U { constructor(v){ this.v=v; } mk(){ let f = () => this.v; return f(); } }\n\
         print(new U(42).mk());",
        "42",
    );
    // …and resolves the right field when the class has several.
    expect_out(
        &jx,
        "arrow_captures_this_second_field",
        "class W { constructor(p,q){ this.p=p; this.q=q; } \
         mk(){ let f = () => this.q; return f(); } }\n\
         print(new W(1,2).mk());",
        "2",
    );
    // Two levels of nesting.
    expect_out(
        &jx,
        "nested_arrows",
        "class H { constructor(v){ this.v=v; } \
         run(){ let f = () => { let g = () => this.v; return g(); }; return f(); } }\n\
         print(new H(11).run());",
        "11",
    );
    // Two live instances: each arrow sees its own.
    expect_out(
        &jx,
        "arrows_are_per_instance",
        "class U { constructor(v){ this.v=v; } mk(){ let f = () => this.v; return f; } }\n\
         let a = new U(1);\nlet b = new U(2);\n\
         print(a.mk()());\nprint(b.mk()());\nprint(a.mk()());",
        "1 2 1",
    );
}

// ---------------------------------------------------------------------------
// Declaration position
// ---------------------------------------------------------------------------

#[test]
fn classes_declaration_position() {
    let Some(jx) = binary() else { return };
    // A class is *not* hoisted: JS puts the name in its temporal dead zone
    // until the declaration has run, so a use that precedes it is a
    // `ReferenceError` — a clean non-zero exit here, matching node's outcome
    // class rather than its message.
    expect_err(
        &jx,
        "use_before_declaration",
        "print(new C(1).a);\nclass C { constructor(a){ this.a=a; } }",
    );
    // A function declared *before* the class but *called* after it sees the
    // class, because the class's declaration has run by then.
    expect_out(
        &jx,
        "used_by_a_later_function",
        "function mk(){ return new L(8).g(); }\n\
         class L { constructor(a){ this.a=a; } g(){ return this.a; } }\n\
         print(mk());",
        "8",
    );
    // A class declared inside a function body.
    expect_out(
        &jx,
        "class_inside_a_function",
        "function mk(n){ class L { constructor(a){ this.a=a; } g(){ return this.a*2; } } \
         return new L(n).g(); }\nprint(mk(3));\nprint(mk(4));",
        "6 8",
    );
    // Two classes with identical field lists are two shapes, not one.
    expect_out(
        &jx,
        "two_classes_same_field_names",
        "class A { constructor(v){ this.v=v; } }\nclass B { constructor(v){ this.v=v; } }\n\
         print(new A(1).v);\nprint(new B(2).v);",
        "1 2",
    );
}

// ---------------------------------------------------------------------------
// Inheritance
// ---------------------------------------------------------------------------

#[test]
fn classes_inheritance() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "extends_super_args",
        "class A { constructor(a){ this.a=a; } m(){ return this.a; } }\n\
         class B extends A { constructor(a,b){ super(a); this.b=b; } \
         m(){ return super.m() + this.b; } n(){ return this.a + this.b; } }\n\
         let b = new B(1,2);\nprint(b.m());\nprint(b.n());\nprint(b.a);\nprint(b.b);",
        "3 3 1 2",
    );
    // A derived class that declares no constructor forwards its parent's
    // parameters through `super`, exactly as JS does.
    expect_out(
        &jx,
        "extends_implicit_constructor",
        "class A { constructor(a){ this.a=a; } m(){ return this.a; } }\n\
         class D extends A { }\nlet d = new D(5);\nprint(d.m());\nprint(d.a);",
        "5 5",
    );
    // An inherited method runs against the derived instance.
    expect_out(
        &jx,
        "inherited_method",
        "class A { constructor(a){ this.a=a; } m(){ return this.a*10; } }\n\
         class D extends A { }\nprint(new D(5).m());",
        "50",
    );
    // An override wins over the inherited method of the same name.
    expect_out(
        &jx,
        "override_wins",
        "class A { constructor(a){ this.a=a; } m(){ return this.a; } }\n\
         class B extends A { constructor(a){ super(a); } m(){ return this.a*100; } }\n\
         print(new B(2).m());",
        "200",
    );
    // `super.m()` reaches the parent's implementation from the override.
    expect_out(
        &jx,
        "super_method_from_override",
        "class A { constructor(a){ this.a=a; } m(){ return this.a; } }\n\
         class B extends A { constructor(a){ super(a); } m(){ return super.m()+1; } }\n\
         print(new B(2).m());",
        "3",
    );
    // Three levels.
    expect_out(
        &jx,
        "three_levels",
        "class A { constructor(a){ this.a=a; } m(){ return this.a; } }\n\
         class B extends A { constructor(a){ super(a); } }\n\
         class C extends B { constructor(a){ super(a); this.c=a+1; } \
         m(){ return super.m()+this.c; } }\n\
         print(new C(1).m());",
        "3",
    );
}

// ---------------------------------------------------------------------------
// Static methods
// ---------------------------------------------------------------------------

#[test]
fn classes_static_methods() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "static_methods",
        "class E { constructor(v){ this.v=v; } static make(v){ return new E(v); } \
         static two(){ return 2; } }\nprint(E.make(3).v);\nprint(E.two());",
        "3 2",
    );
    // A static method inherited by a derived class.
    expect_out(
        &jx,
        "static_inherited",
        "class E { static two(){ return 2; } }\nclass F extends E { }\nprint(F.two());",
        "2",
    );
}

// ---------------------------------------------------------------------------
// A method as a value
// ---------------------------------------------------------------------------

#[test]
fn classes_method_as_a_value() {
    let Some(jx) = binary() else { return };
    // `g.call(o)` supplies the receiver explicitly — the one way a method read
    // as a value is called with one.
    expect_out(
        &jx,
        "method_call_with_receiver",
        "class M { constructor(v){ this.v=v; } g(){ return this.v; } }\n\
         let m = new M(7);\nlet fn = m.g;\nprint(fn.call(m));",
        "7",
    );
    // Called with no receiver at all, the hidden `this` parameter would be
    // uninitialised — node throws a `TypeError`, so this is a clean rejection.
    expect_err(
        &jx,
        "method_called_without_receiver",
        "class M { constructor(v){ this.v=v; } g(){ return this.v; } }\n\
         let m = new M(7);\nlet fn = m.g;\nprint(fn());",
    );
}

// ---------------------------------------------------------------------------
// Fields, mutation and recursion
// ---------------------------------------------------------------------------

#[test]
fn classes_fields_of_every_representation() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "float_field",
        "class J { constructor(f){ this.f=f; } get2(){ return this.f*2; } }\n\
         print(new J(1.5).get2());\nprint(new J(1.5).f);",
        "3 1.5",
    );
    expect_out(
        &jx,
        "bool_string_null_fields",
        "class K { constructor(){ this.b=true; this.s=\"x\"; this.n=null; } }\n\
         let k = new K();\nprint(k.b);\nprint(k.s);\nprint(k.n);",
        "true x null",
    );
    // A field written through a method, read back through the instance.
    expect_out(
        &jx,
        "mutation_through_a_method",
        "class G { constructor(v){ this.v=v; } bump(){ this.v = this.v + 1; return this.v; } }\n\
         let g = new G(1);\nprint(g.bump());\nprint(g.bump());\nprint(g.v);",
        "2 3 3",
    );
    // A recursive method.
    expect_out(
        &jx,
        "recursive_method",
        "class F { constructor(){ this.c = 0; } \
         cnt(n){ if (n <= 0) { return this.c; } this.c = this.c + n; return this.cnt(n-1); } }\n\
         print(new F().cnt(4));",
        "10",
    );
    // An instance field that shadows a method of the same name is the field in
    // JS, so calling it is a `TypeError` there and a clean rejection here.
    expect_err(
        &jx,
        "field_shadows_method",
        "class C { constructor(){ this.v = 5; } v(){ return 99; } }\n\
         let c = new C();\nprint(c.v());",
    );
}

// ---------------------------------------------------------------------------
// An object literal's function-valued property is a method too
// ---------------------------------------------------------------------------

#[test]
fn classes_object_literal_methods() {
    let Some(jx) = binary() else { return };
    // `this` inside a function-valued property of an object literal is the
    // object, exactly as it is inside a class method — the same hidden-receiver
    // mechanism, reached through the shape's field table instead of a class's
    // method table.
    expect_out(
        &jx,
        "object_method",
        "let o = {v: 5, m: function () { return this.v; } };\nprint(o.m());",
        "5",
    );
    expect_out(
        &jx,
        "object_method_several_fields",
        "let p = {a: 1, b: 2, sum: function () { return this.a + this.b; }};\nprint(p.sum());",
        "3",
    );
    expect_out(
        &jx,
        "object_method_with_parameters",
        "let q = {x: 3, get2: function (k) { return this.x * k; }};\nprint(q.get2(4));",
        "12",
    );
    // Two literals whose method bodies differ must not share a shape, or a
    // call through one would run the other's body.
    expect_out(
        &jx,
        "two_object_methods",
        "let t = {m: function () { return 1; }};\nlet u = {m: function () { return 2; }};\n\
         print(t.m());\nprint(u.m());",
        "1 2",
    );
    // A method reached through an array element and through a call's return.
    expect_out(
        &jx,
        "object_method_through_an_element",
        "let a = [{v: 9, g: function () { return this.v; }}];\nprint(a[0].g());",
        "9",
    );
    expect_out(
        &jx,
        "object_method_through_a_call",
        "function mk(){ return {g: function () { return 7; }}; }\nprint(mk().g());",
        "7",
    );
    // A class field the constructor filled with a function is an ordinary
    // callable value.
    expect_out(
        &jx,
        "class_field_holding_a_function",
        "class C { constructor(){ this.f = function () { return 1; }; } }\n\
         let c = new C();\nprint(c.f());",
        "1",
    );
}

// ---------------------------------------------------------------------------
// Printing an instance
// ---------------------------------------------------------------------------

#[test]
fn classes_printing_an_instance() {
    let Some(jx) = binary() else { return };
    // node renders `C { a: 5 }` — it names the class. The printer now does the
    // same: the shape's constructor name is carried to the print table
    // (`JxPrintShape::ctor`, from the lowering's own `ShapeInfo::name`) on the
    // compiled tier, and read off `proto.constructor`'s own `name` on the VM
    // tier, so both tiers answer node's text.
    expect_out(
        &jx,
        "print_instance",
        "class C { constructor(a) { this.a = a; } m() { return this.a; } }\n\
         let o = new C(5);\nprint(o);\nprint(new C(7));",
        "C { a: 5 } C { a: 7 }",
    );
    // A derived instance carries both fields, and the *immediate* constructor's
    // name — never the base class's.
    expect_out(
        &jx,
        "print_derived_instance",
        "class A { constructor(a){ this.a=a; } }\n\
         class B extends A { constructor(a,b){ super(a); this.b=b; } }\n\
         print(new B(1,2));",
        "B { a: 1, b: 2 }",
    );
}

// ---------------------------------------------------------------------------
// Clean rejections — every one of these is a form node itself rejects, or a
// form with no representation in this subset. None may answer wrongly, signal
// or hang.
// ---------------------------------------------------------------------------

#[test]
fn classes_clean_rejections() {
    let Some(jx) = binary() else { return };
    // `this` inside a plain (non-arrow) function: JS gives it its own `this`,
    // which is `undefined` in a class method — node throws a `TypeError`.
    //
    // KNOWN ENGINE BUG (not fixable in `tests/`): a class body is strict mode,
    // so `f()` inside `bad()` must bind `this` to `undefined` and `this.v` must
    // throw node's `TypeError: Cannot read properties of undefined (reading
    // 'v')`. jx still binds the sloppy global here and prints `undefined`, so
    // the rejection stays asserted — the fix is the strict-mode `this` binding
    // in the VM/lowering, not this expectation.
    expect_err(
        &jx,
        "this_in_a_plain_nested_function",
        "class V { constructor(v){ this.v=v; } \
         bad(){ let f = function(){ return this.v; }; return f(); } }\n\
         print(new V(1).bad());",
    );
    // `this` outside any method is the sloppy global object (node exits 0
    // and prints the global; the driver renders it as `{}`). The program must
    // run, not be rejected.
    expect_ok(&jx, "this_at_top_level", "print(this);");
    expect_ok(&jx, "this_in_a_function", "function f(){ return this; }\nprint(f());");
    // Accessors, class fields and class expressions now answer node's values.
    expect_out(
        &jx,
        "getter",
        "class F { constructor(v){ this.v=v; } get dbl(){ return this.v*2; } }\n\
         print(new F(4).dbl);",
        "8",
    );
    expect_out(
        &jx,
        "setter",
        "class G { constructor(){ this._v = 0; } set val(x){ this._v = x; } }\n\
         let g = new G();\ng.val = 9;\nprint(g._v);",
        "9",
    );
    expect_out(&jx, "class_field", "class H { x = 3; }\nprint(new H().x);", "3");
    expect_out(
        &jx,
        "class_expression",
        "let X = class { constructor(a){ this.a=a; } };\nprint(new X(4).a);",
        "4",
    );
    // `new` on anything that is not a class constructor.
    expect_out(&jx, "new_on_a_plain_function", "function Pf(){ this.x = 1; }\nprint(new Pf().x);", "1");
    expect_err(&jx, "new_on_a_number", "print(new 5());");
    // A constructor that hands back a value would replace the instance the
    // caller allocated.
    expect_out(&jx, "constructor_returning_a_value", "class C { constructor(a){ this.a=a; return {b:2}; } }\nprint(new C(1).b);", "2");
    // A field added in a method answers node's value (dynamic property add).
    expect_out(
        &jx,
        "field_assigned_only_in_a_method",
        "class C { constructor(){ this.a = 1; } m(){ this.b = 2; return this.b; } }\n\
         print(new C().m());",
        "2",
    );
    // `extends` a name that is not a class.
    expect_err(
        &jx,
        "extends_a_non_class",
        "class C { }\nclass D extends 5 { }\nprint(new D());",
    );
    // A member of the class itself that is not a static method.
    expect_out(&jx, "static_field", "class C { constructor(){ } }\nprint(C.x);", "undefined");
    // Two constructors.
    expect_err(
        &jx,
        "two_constructors",
        "class C { constructor(){ this.a=1; } constructor(b){ this.b=b; } }\nprint(new C().a);",
    );
    // A duplicated method name.
    expect_out(&jx, "duplicate_method", "class C { m(){ return 1; } m(){ return 2; } }\nprint(new C().m());", "2");
}

#[test]
fn classes_never_signal_or_hang() {
    let Some(jx) = binary() else { return };
    // Every form above, plus the awkward ones, under the one invariant that
    // matters most: a clean exit, never a signal, never a hang.
    let cases: &[(&str, &str)] = &[
        (
            "deep_method_chain",
            "class C { constructor(a){ this.a=a; } m(){ return this.a; } }\n\
             let o = new C(1);\nprint(o.m());\nprint(o.m());\nprint(o.m());",
        ),
        (
            "method_on_a_fresh_instance_in_a_condition",
            "class C { constructor(a){ this.a=a; } m(){ return this.a; } }\n\
             if (new C(1).m() === 1) { print(1); } else { print(0); }",
        ),
        (
            "instance_in_a_while_loop",
            "class C { constructor(a){ this.a=a; } m(){ return this.a; } }\n\
             let i = 0;\nlet s = 0;\nwhile (i < 3) { s = s + new C(i).m(); i = i + 1; }\nprint(s);",
        ),
        (
            "method_returning_an_instance_of_another_class",
            "class A { constructor(a){ this.a=a; } }\n\
             class B { constructor(){ this.inner = new A(9); } }\
             get(){ return this.inner.a; } }\nprint(new B().get());",
        ),
        (
            "nested_class_in_a_method",
            "class F { constructor(){ this.v=1; } \
             mk(){ class Inner { constructor(x){ this.x=x; } } return new Inner(this.v); } }\n\
             print(new F().mk().x);",
        ),
        (
            "class_after_a_return_in_a_function",
            "function f(){ class C { constructor(){ this.a=1; } } return new C().a; }\nprint(f());",
        ),
        (
            "many_instances_in_a_loop",
            "class C { constructor(a){ this.a=a; } m(){ return this.a; } }\n\
             let s = 0;\nfor (let i = 0; i < 50; i = i + 1) { s = s + new C(i).m(); }\nprint(s);",
        ),
    ];
    for (name, src) in cases {
        expect_no_crash(&jx, name, src);
    }
}

// ---------------------------------------------------------------------------
// The rest of the language must not move
// ---------------------------------------------------------------------------

#[test]
fn classes_must_not_regress() {
    let Some(jx) = binary() else { return };
    // A spot-check across every feature the class lowering touches or could
    // plausibly disturb: objects, arrays, closures, arithmetic, printing.
    let cases: &[(&str, &str, &str)] = &[
        ("compound_float", "let x = 1; x += 2.5; print(x);", "3.5"),
        ("float_index", "let a=[10,20,30,40]; let i=2.5; print(a[i]);", "undefined"),
        ("nested_strings", "let a = [[\"x\"],[\"y\"]]; print(a[0][0]);", "x"),
        ("print_true", "print(true);", "true"),
        ("print_false", "print(false);", "false"),
        ("print_null", "let x=null; print(x);", "null"),
        ("undefined_arith", "let x=undefined; print(x+1);", "NaN"),
        ("print_undefined", "print(undefined);", "undefined"),
        ("object_fields", "let o = {a: true, b: 7}; print(o.a); print(o.b);", "true 7"),
        ("double_array_store", "let a = [1, 2.5, 3]; a[0] = 9; print(a[0]);", "9"),
        (
            "nested_objects_loop",
            "let m = [[{v:1},{v:2}],[{v:3},{v:4}]]; let s = 0; \
             for (let i = 0; i < 2; i = i + 1) { for (let j = 0; j < 2; j = j + 1) \
             { s = s + m[i][j].v; } } print(s);",
            "10",
        ),
        ("oob_length", "let a=[[1,2]]; print(a[5].length);", ""),
        ("bool_through_array", "let r=[{a:true}]; print(r[0].a);", "true"),
        ("bool_elements", "let a=[true,false]; print(a[0]); print(a[1]);", "true false"),
        ("nested_oob", "let a=[[1,2]]; print(a[0][5]);", "undefined"),
        ("cross_type_store", "let a=[\"x\",\"y\"]; a[0]=9; print(a[0]);", "9"),
        ("null_element", "let a=[null]; print(a[0]);", "null"),
        ("variable_bound_call", "let f = function(x){ return x * 1.5; }; print(f(2));", "3"),
        ("computed_member", "let o = {a: 1.5}; print(o[\"a\"]);", "1.5"),
        ("for_of_strings", "let a=[\"x\",\"y\"]; for (const v of a) { print(v); }", "x y"),
        ("postfix_inc", "let x=5; print(x++); print(x);", "5 6"),
        ("field_postfix_inc", "let o={a:5}; print(o.a++); print(o.a);", "5 6"),
        ("not_float", "print(!0.5);", "false"),
        ("string_relational", "print(\"b\" < \"a\");", "false"),
        ("loose_eq", "print(1 == \"1\");", "true"),
        ("strict_eq_null", "print(null === 0);", "false"),
        ("neg_zero", "print(0 * -1);", "-0"),
        ("math_abs", "print(Math.abs(-5));", "5"),
        ("math_max", "print(Math.max(1,2,3,4,5,6,7,8));", "8"),
        ("bitand", "print(5 & 3);", "1"),
        ("shl", "print(1 << 4);", "16"),
        ("print_object", "print({a:1});", "{ a: 1 }"),
        ("print_array", "print([1,2]);", "[ 1, 2 ]"),
        (
            "closure_factory",
            "function mk(a){ return function(b){ return a+b; }; } let f=mk(3); print(f(4));",
            "7",
        ),
        (
            "self_recursion",
            "function self(n){ if(n<=0){return true;} return self(n-1); } print(self(5));",
            "true",
        ),
        (
            "param_field",
            "let o={a:\"s\"}; function gg(p){return p.a;} print(gg({a:1}));",
            "1",
        ),
        (
            "for_let_shadow",
            "let i=100; for(let i=0;i<3;i=i+1){ } print(i);",
            "100",
        ),
        (
            "closure_float_local",
            "function outer(){ let l=1.5; return function(){ return l; }; } print(outer()());",
            "1.5",
        ),
        (
            "closure_local_recursion",
            "function mk(a){ let f=function(n){ if(n<=0){return a;} return f(n-1); }; return f; } \
             let g=mk(7); print(g(3));",
            "7",
        ),
    ];
    for (name, src, want) in cases {
        if want.is_empty() {
            // A clean non-zero exit is the contract for that one.
            expect_err(&jx, name, src);
        } else {
            expect_out(&jx, name, src, want);
        }
    }
    // Unbounded recursion still traps cleanly rather than aborting.
    expect_err(
        &jx,
        "unbounded_recursion",
        "function f(n){ return f(n+1); } print(f(0));",
    );
}

// ---------------------------------------------------------------------------
// The `this` temporal dead zone of a derived constructor (ES 8.1.1.3.4)
//
// A derived constructor's `this` binding is uninitialised until `super()`
// completes. Every read before then is a ReferenceError — node v22.23.5
// throws for each case below, and so does this build. A base constructor
// initialises its receiver at entry, so the same reads are legal there.
// ---------------------------------------------------------------------------

/// A clean non-zero exit reporting the derived-constructor rule.
fn expect_super_required(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
    let first = run.stderr.lines().next().unwrap_or("").trim().to_string();
    assert!(
        first.contains("ReferenceError")
            && first.contains("Must call super constructor in derived class before accessing 'this'"),
        "{}: expected the derived-constructor ReferenceError, got `{}`",
        name,
        first
    );
}

#[test]
fn derived_ctor_this_before_super_throws() {
    let Some(jx) = binary() else { return };
    // The reported repro: `var t = this` before `super()`.
    expect_super_required(
        &jx,
        "this_var_before_super",
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { constructor(){ var t = this; super(); } }\n\
         new B();",
    );
    // The read in an arithmetic position, behind a property read, behind a
    // write, behind a destructuring pattern, and behind `typeof`.
    expect_super_required(
        &jx,
        "this_expr_before_super",
        "class A {}\nclass B extends A { constructor(){ var x = 1 + (this?1:2); super(); } }\nnew B();",
    );
    expect_super_required(
        &jx,
        "this_prop_read_before_super",
        "class A {}\nclass B extends A { constructor(){ var v = this.foo; super(); } }\nnew B();",
    );
    expect_super_required(
        &jx,
        "this_prop_write_before_super",
        "class A {}\nclass B extends A { constructor(){ this.foo = 1; super(); } }\nnew B();",
    );
    expect_super_required(
        &jx,
        "this_destructure_before_super",
        "class A {}\nclass B extends A { constructor(){ var {x} = this; super(); } }\nnew B();",
    );
    expect_super_required(
        &jx,
        "typeof_this_before_super",
        "class A {}\nclass B extends A { constructor(){ var t = typeof this; super(); } }\nnew B();",
    );
    // A computed key evaluated in the constructor body, a template literal, a
    // spread, and an optional chain all read the receiver.
    expect_super_required(
        &jx,
        "computed_key_this_before_super",
        "class A {}\n\
         class B extends A { constructor(){ var C = class extends A { [this.k](){} }; super(); } }\n\
         new B();",
    );
    expect_super_required(
        &jx,
        "this_template_before_super",
        "class A {}\nclass B extends A { constructor(){ var s = `${this}`; super(); } }\nnew B();",
    );
    expect_super_required(
        &jx,
        "this_spread_before_super",
        "class A {}\nclass B extends A { constructor(){ var a = [...this]; super(); } }\nnew B();",
    );
    expect_super_required(
        &jx,
        "this_optional_chain_before_super",
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { constructor(){ var v = this?.a; super(); } }\nnew B();",
    );
    // Direct eval in the constructor body inherits the receiver.
    expect_super_required(
        &jx,
        "eval_this_before_super",
        "class A {}\nclass B extends A { constructor(){ var v = eval('this'); super(); } }\nnew B();",
    );
    // Nested constructors: the inner one throws, the outer never runs.
    expect_super_required(
        &jx,
        "nested_derived_ctor_before_super",
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { constructor(){ class C extends A { constructor(){ var t=this; super(); } } \
         new C(); super(); } }\n\
         new B();",
    );
    // `super.m` / `super.m()` / `super.m = v` evaluate the receiver first.
    expect_super_required(
        &jx,
        "super_method_read_before_super",
        "class A { m(){ return 7; } }\n\
         class B extends A { constructor(){ var v = super.m; super(); } }\nnew B();",
    );
    expect_super_required(
        &jx,
        "super_method_write_before_super",
        "class A {}\nclass B extends A { constructor(){ super.x = 1; super(); } }\nnew B();",
    );
    // The throw is catchable in the constructor body.
    expect_super_required(
        &jx,
        "try_catch_around_this_before_super",
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { constructor(){ try { var t = this; } catch(e) { throw e; } super(); } }\n\
         new B();",
    );
}

#[test]
fn derived_ctor_this_after_super_is_legal() {
    let Some(jx) = binary() else { return };
    // Every form above is legal once `super()` has completed.
    expect_out(
        &jx,
        "this_after_super",
        "class A { constructor(){ this.a=5; } }\n\
         class B extends A { constructor(){ super(); var t = this; print(t.a); } }\n\
         new B();",
        "5",
    );
    expect_out(
        &jx,
        "this_write_after_super",
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { constructor(){ super(); this.b = this.a + 1; print(this.b); } }\n\
         new B();",
        "2",
    );
    expect_out(
        &jx,
        "typeof_this_after_super",
        "class A {}\nclass B extends A { constructor(){ super(); print(typeof this); } }\nnew B();",
        "object",
    );
    expect_out(
        &jx,
        "eval_this_after_super",
        "class A { constructor(){ this.a=3; } }\n\
         class B extends A { constructor(){ super(); print(eval('this.a')); } }\nnew B();",
        "3",
    );
    expect_out(
        &jx,
        "super_method_after_super",
        "class A { m(){ return 7; } }\n\
         class B extends A { constructor(){ super(); print(super.m()); } }\nnew B();",
        "7",
    );
    // An instance created by a superclass that returns an exotic object is the
    // receiver after `super()`.
    expect_out(
        &jx,
        "this_after_super_returns_object",
        "class A { constructor(){ return {tag:'A'}; } }\n\
         class B extends A { constructor(){ super(); print(this.tag); } }\nnew B();",
        "A",
    );
}

#[test]
fn derived_ctor_arrow_inherits_the_dead_zone() {
    let Some(jx) = binary() else { return };
    // An arrow has no own `this`, so it reads the constructor's binding — and
    // that binding is still uninitialised.
    expect_super_required(
        &jx,
        "arrow_called_before_super",
        "class A {}\n\
         class B extends A { constructor(){ var f = () => this; var v = f(); super(); } }\n\
         new B();",
    );
    expect_super_required(
        &jx,
        "nested_arrow_before_super",
        "class A {}\n\
         class B extends A { constructor(){ var f = () => (() => this)(); var v = f(); super(); } }\n\
         new B();",
    );
    // …but the very same arrow called after `super()` sees the instance,
    // whether it was created before or after the call.
    expect_out(
        &jx,
        "arrow_created_before_super_called_after",
        "class A { constructor(){ this.a=8; } }\n\
         class B extends A { constructor(){ var f = () => this.a; super(); print(f()); } }\n\
         new B();",
        "8",
    );
    expect_out(
        &jx,
        "arrow_created_after_super",
        "class A { constructor(){ this.a=9; } }\n\
         class B extends A { constructor(){ super(); var f = () => this.a; print(f()); } }\n\
         new B();",
        "9",
    );
    // A nested NON-arrow function has its own `this`, so it is never part of
    // the dead zone. (Which receiver it gets — node: `undefined`, this build:
    // the global object — is a separate pre-existing gap in the nested
    // function's strict-mode receiver, not this rule.)
    expect_ok(
        &jx,
        "nested_function_this_before_super",
        "class A {}\n\
         class B extends A { constructor(){ function g(){ return typeof this; } print(g()); super(); } }\n\
         new B();",
    );
    // `super()` itself inside an arrow binds the enclosing constructor.
    expect_out(
        &jx,
        "super_inside_arrow",
        "class A { constructor(){ this.a=4; } }\n\
         class B extends A { constructor(){ var f = () => { super(); }; f(); print(this.a); } }\n\
         new B();",
        "4",
    );
}

#[test]
fn base_constructor_this_is_initialised_at_entry() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "base_ctor_this",
        "class A { constructor(){ var t = this; print(typeof t); } }\nnew A();",
        "object",
    );
    expect_out(
        &jx,
        "base_ctor_this_write",
        "class A { constructor(){ this.x = this; print('ok'); } }\nnew A();",
        "ok",
    );
    // A plain class with no heritage clause is a base constructor.
    expect_out(
        &jx,
        "no_heritage_ctor_this",
        "class A { constructor(){ print(this.constructor === A); } }\nnew A();",
        "true",
    );
    // The superclass constructor frame during `super()` is its own (base)
    // binding, so `this` is readable there.
    expect_out(
        &jx,
        "super_ctor_reads_this",
        "class A { constructor(){ this.a = this.n(); } n(){ return 6; } }\n\
         class B extends A { constructor(){ super(); print(this.a); } }\nnew B();",
        "6",
    );
    // A deeper chain: each link initialises in turn.
    expect_out(
        &jx,
        "three_level_chain",
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { constructor(){ super(); this.b=2; } }\n\
         class C extends B { constructor(){ super(); this.c=3; } }\n\
         var c = new C(); print(c.a); print(c.b); print(c.c);",
        "1 2 3",
    );
}

#[test]
fn derived_ctor_static_blocks_and_fields() {
    let Some(jx) = binary() else { return };
    // `this` in a static block is the class, not an instance.
    expect_out(
        &jx,
        "static_block_this",
        "class A { static { var t = this; } }\nprint('ok');",
        "ok",
    );
    // A static method's receiver is not part of any instance dead zone. (The
    // receiver identity itself — `this === A` in a static method — is a
    // separate pre-existing gap in the static-member lowering, not this rule.)
    expect_ok(
        &jx,
        "static_method_this",
        "class A { static m(){ return typeof this; } }\nprint(A.m());",
    );
    // Instance field initializers still run: the receiver they read is the one
    // the constructor is building.
    expect_out(
        &jx,
        "field_initializer_constant",
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { f = 5; constructor(){ super(); print(this.f); } }\nnew B();",
        "5",
    );
    expect_out(
        &jx,
        "private_field_initializer",
        "class A { constructor(arg){ return arg; } }\n\
         class C extends A { #x; constructor(arg){ super(arg); } }\n\
         var q = new C(); print('ok');",
        "ok",
    );
    expect_out(
        &jx,
        "private_field_value",
        "class A { constructor(){ this.a=1; } }\n\
         class C extends A { #x = 3; constructor(){ super(); print(this.#x); } }\nnew C();",
        "3",
    );
    // An implicit derived constructor forwards to `super()` and then runs the
    // field initializers.
    expect_out(
        &jx,
        "implicit_derived_ctor_fields",
        "class A { constructor(v){ this.v=v; } }\n\
         class B extends A { f = 2; }\n\
         var b = new B(5); print(b.v); print(b.f);",
        "5 2",
    );
}

#[test]
fn derived_ctor_this_dead_zone_instances_are_independent() {
    let Some(jx) = binary() else { return };
    // One instance can complete while the next one is still uninitialised,
    // and a plain instance built in between is unaffected.
    expect_out(
        &jx,
        "independent_instances",
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { constructor(){ super(); this.b=2; } }\n\
         class C extends A { constructor(){ var t=this; super(); } }\n\
         var b = new B(); print(b.a + b.b);\n\
         try { new C(); print('no-throw'); } catch(e) { print('THROW ' + e.constructor.name); }\n\
         var b2 = new B(); print(b2.a + b2.b);",
        "3 THROW ReferenceError 3",
    );
}
