//! Differential pins for the INHERITED-property load path ("prototype walk").
//!
//! A property read that misses the receiver's own fields walks the prototype
//! chain, and at every hop the VM resolves the hop's own data slot, its `«m»`
//! method slot, its `«get»`/`«set»` accessor slots and the synthesized builtin
//! table before moving to the next link. The fast lanes in front of that walk
//! (`try_fast_ordinary_own_load_name`, `cached_own_field_slot`,
//! `builtin_method_for`, and the prechecked entry into `get_prop_object`) are
//! only allowed to skip work — never to change an answer.
//!
//! The cases below concentrate on the two ways such a lane can go wrong:
//!
//! 1. **A verdict outliving its holder.** A read served thousands of times
//!    from an inherited slot must still observe a later write, delete,
//!    redefine, freeze or `Object.setPrototypeOf` on the prototype.
//! 2. **A fast answer replacing an observable one.** Prototype getters and
//!    setters (with the correct `this`), descriptor flags, a Proxy in the
//!    chain, string/typed-array exotics, array holes, module-namespace-like
//!    frozen bags, symbol keys and `Object.create(null)` must keep their own
//!    paths no matter how hot the shape is.
//!
//! Every expected value is the `node` (V8 v22.24.0) answer for the identical
//! source, with `print` bound to `console.log(args.join(' '))`. Each case runs
//! the VM path explicitly (`--tier=vm-only`) so the bytecode VM answers the
//! read rather than the native tier. The one place where jx still deviates
//! from node (a null-prototype receiver synthesizing
//! `ObjectProto.hasOwnProperty`) is called out inline and excluded from the
//! pinned output; it is pre-existing and outside this lane.
//!
//! If the `jx` binary is not present every test prints `SKIP` and returns.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program. Every case is a few thousand iterations.
const TIMEOUT: Duration = Duration::from_secs(30);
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
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out().replace('\n', " | ")),
            Outcome::Err(c) => {
                let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG: still running after 30s".to_string(),
        }
    }
}

fn binary() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = option_env!("CARGO_BIN_EXE_jx") {
        candidates.push(PathBuf::from(p));
    }
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            candidates.push(PathBuf::from(&dir).join("debug").join("jx"));
        }
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        candidates.push(PathBuf::from(m).join("target").join("debug").join("jx"));
    }
    candidates.push(PathBuf::from("target/debug/jx"));
    for p in candidates {
        if p.is_file() {
            return Some(p);
        }
    }
    println!("SKIP: jx binary not found");
    None
}

/// Run `src` under the VM path. Returns the child's outcome.
fn run_js(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_protowalk_fast");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("pw_{}_{}_{}.js", std::process::id(), n, src.len()));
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
    let mut cmd = Command::new(jx);
    // Tier trace is opt-in (JX_TRACE_TIER); `--tier=…` no longer implies it.
    cmd.env("JX_TRACE_TIER", "1");
    cmd.arg("--tier=vm-only").arg(path);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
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
                use std::io::Read;
                use std::os::unix::process::ExitStatusExt;
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut stdout);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut stderr);
                }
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

/// Assert the program exits 0 with exactly the node-verified stdout, and that
/// the VM path (not a fallback tier) executed it.
fn expect(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_js(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want.replace('\n', " | "),
        run.describe()
    );
    assert!(
        run.stderr.contains("JX-TIER: vm"),
        "{}: expected the VM tier to execute the program, stderr was `{}`",
        name,
        run.stderr.replace('\n', " | ")
    );
    assert_eq!(
        run.out(),
        want,
        "{}: wrong output for `{}`",
        name,
        src.replace('\n', " ")
    );
}

// ---------------------------------------------------------------------------
// inherited_data_deep_chain
// ---------------------------------------------------------------------------

#[test]
fn inherited_data_deep_chain() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "inherited_data_deep_chain",
        r#"function sum(o, n) { let s = 0; for (let i = 0; i < n; i++) s += o.value; return s; }
let root = { value: 7 };
let a = Object.create(root), b = Object.create(a), c = Object.create(b), d = Object.create(c);
print(sum(d, 1000));
print(sum(c, 1), sum(b, 1), sum(a, 1), sum(root, 1));
print(d.value, c.value, b.value, a.value);"#,
        r#"7000
7 7 7 7
7 7 7 7"#,
    );
}

// ---------------------------------------------------------------------------
// inherited_shadowing_walk_order
// ---------------------------------------------------------------------------

#[test]
fn inherited_shadowing_walk_order() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "inherited_shadowing_walk_order",
        r#"let root = { v: 1 };
let mid = Object.create(root);
let leaf = Object.create(mid);
print(leaf.v);
mid.v = 2;
print(leaf.v, mid.v, root.v);
leaf.v = 3;
print(leaf.v, mid.v, root.v);
delete leaf.v;
print(leaf.v);
delete mid.v;
print(leaf.v);"#,
        r#"1
2 2 1
3 2 1
2
1"#,
    );
}

// ---------------------------------------------------------------------------
// prototype_getter_this_binding
// ---------------------------------------------------------------------------

#[test]
fn prototype_getter_this_binding() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "prototype_getter_this_binding",
        r#"let proto = { get who() { return this.name; } };
let a = Object.create(proto); a.name = "a";
let b = Object.create(proto); b.name = "b";
let t = [];
for (let i = 0; i < 5; i++) { t.push(a.who, b.who); }
print(t.join(","));"#,
        r#"a,b,a,b,a,b,a,b,a,b"#,
    );
}

// ---------------------------------------------------------------------------
// prototype_setter_receives_receiver
// ---------------------------------------------------------------------------

#[test]
fn prototype_setter_receives_receiver() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "prototype_setter_receives_receiver",
        r#"let log = [];
let proto = { set slot(v) { log.push("set:" + v + ":" + (this === child)); } };
let child = Object.create(proto);
for (let i = 0; i < 3; i++) child.slot = i;
print(log.join(" "));
print(Object.prototype.hasOwnProperty.call(child, "slot"));
print(child.slot);"#,
        r#"set:0:true set:1:true set:2:true
false
undefined"#,
    );
}

// ---------------------------------------------------------------------------
// inherited_descriptor_flags
// ---------------------------------------------------------------------------

#[test]
fn inherited_descriptor_flags() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "inherited_descriptor_flags",
        r#"let proto = {};
Object.defineProperty(proto, "ro", { value: 5, writable: false, enumerable: false, configurable: false });
let o = Object.create(proto);
let s = 0;
for (let i = 0; i < 4; i++) s += o.ro;
print(s);
print(JSON.stringify(Object.getOwnPropertyDescriptor(proto, "ro")));
print(Object.keys(o).length, "ro" in o, o.hasOwnProperty("ro"));"#,
        r#"20
{"value":5,"writable":false,"enumerable":false,"configurable":false}
0 true false"#,
    );
}

// ---------------------------------------------------------------------------
// proxy_in_prototype_chain
// ---------------------------------------------------------------------------

#[test]
fn proxy_in_prototype_chain() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "proxy_in_prototype_chain",
        r#"let target = { value: 11 };
let proto = new Proxy(target, {});
let o = Object.create(proto);
let s = 0;
for (let i = 0; i < 4; i++) s += o.value;
print(s);
print("value" in o, o.hasOwnProperty("value"));"#,
        r#"44
true false"#,
    );
}

// ---------------------------------------------------------------------------
// frozen_prototype_still_reads
// ---------------------------------------------------------------------------

#[test]
fn frozen_prototype_still_reads() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "frozen_prototype_still_reads",
        r#"let proto = Object.freeze({ value: 9 });
let o = Object.create(proto);
let s = 0;
for (let i = 0; i < 6; i++) s += o.value;
print(s);
try { o.value = 1; } catch (e) { print("throw:" + e.constructor.name); }
print(o.value, proto.value);"#,
        r#"54
9 9"#,
    );
}

// ---------------------------------------------------------------------------
// prototype_mutation_mid_loop
// ---------------------------------------------------------------------------

#[test]
fn prototype_mutation_mid_loop() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "prototype_mutation_mid_loop",
        r#"let proto = { value: 1 };
let o = Object.create(proto);
let out = [];
for (let i = 0; i < 6; i++) {
  out.push(o.value);
  if (i === 2) proto.value = 100;
  if (i === 4) delete proto.value;
}
print(out.join(","));"#,
        r#"1,1,1,100,100,"#,
    );
}

// ---------------------------------------------------------------------------
// prototype_link_swap_mid_loop
// ---------------------------------------------------------------------------

#[test]
fn prototype_link_swap_mid_loop() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "prototype_link_swap_mid_loop",
        r#"let p1 = { value: 1 };
let p2 = { value: 2 };
let o = Object.create(p1);
let out = [];
for (let i = 0; i < 6; i++) {
  out.push(o.value);
  if (i === 2) Object.setPrototypeOf(o, p2);
}
print(out.join(","));"#,
        r#"1,1,1,2,2,2"#,
    );
}

// ---------------------------------------------------------------------------
// miss_then_undefined_and_in
// ---------------------------------------------------------------------------

#[test]
fn miss_then_undefined_and_in() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "miss_then_undefined_and_in",
        r#"let o = Object.create({ present: 1 });
let n = 0;
for (let i = 0; i < 8; i++) if (o.absent === undefined) n++;
print(n);
print(o.absent, "absent" in o, "present" in o, o.hasOwnProperty("absent"));"#,
        r#"8
undefined false true false"#,
    );
}

// ---------------------------------------------------------------------------
// in_operator_deep_chain
// ---------------------------------------------------------------------------

#[test]
fn in_operator_deep_chain() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "in_operator_deep_chain",
        r#"let root = { a: 1 };
let m = Object.create(root);
let leaf = Object.create(m);
print("a" in leaf, "a" in m, "a" in root);
delete root.a;
print("a" in leaf, "a" in root);"#,
        r#"true true true
false false"#,
    );
}

// ---------------------------------------------------------------------------
// deep_chain_terminal_undefined
// ---------------------------------------------------------------------------

#[test]
fn deep_chain_terminal_undefined() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "deep_chain_terminal_undefined",
        r#"let o = {};
for (let i = 0; i < 20; i++) o = Object.create(o);
let n = 0;
for (let i = 0; i < 5; i++) if (o.nope === undefined) n++;
print(n);
print(o.nope);"#,
        r#"5
undefined"#,
    );
}

// ---------------------------------------------------------------------------
// method_inherited_then_overridden
// ---------------------------------------------------------------------------

#[test]
fn method_inherited_then_overridden() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "method_inherited_then_overridden",
        r#"function Proto() {}
Proto.prototype.greet = function () { return "proto:" + this.tag; };
let o = Object.create(Proto.prototype);
o.tag = "o";
let out = [];
for (let i = 0; i < 4; i++) out.push(o.greet());
print(out.join(","));
o.greet = function () { return "own:" + this.tag; };
print(o.greet());"#,
        r#"proto:o,proto:o,proto:o,proto:o
own:o"#,
    );
}

// ---------------------------------------------------------------------------
// string_exotic_inherited
// ---------------------------------------------------------------------------

#[test]
fn string_exotic_inherited() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "string_exotic_inherited",
        r#"let s = "abc";
let out = [];
for (let i = 0; i < 4; i++) out.push(s.length, s[1], s.charAt(0));
print(out.join(","));"#,
        r#"3,b,a,3,b,a,3,b,a,3,b,a"#,
    );
}

// ---------------------------------------------------------------------------
// typed_array_inherited_read
// ---------------------------------------------------------------------------

#[test]
fn typed_array_inherited_read() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "typed_array_inherited_read",
        r#"let ta = new Float64Array(4);
ta[0] = 1.5; ta[3] = 4.5;
let out = [];
for (let i = 0; i < 4; i++) out.push(ta.length, ta[0], ta[3]);
print(out.join(","));
print(ta instanceof Float64Array);"#,
        r#"4,1.5,4.5,4,1.5,4.5,4,1.5,4.5,4,1.5,4.5
true"#,
    );
}

// ---------------------------------------------------------------------------
// array_hole_falls_to_prototype
// ---------------------------------------------------------------------------

#[test]
fn array_hole_falls_to_prototype() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "array_hole_falls_to_prototype",
        r#"Object.defineProperty(Array.prototype, "5", { value: 42, configurable: true });
let a = [1, 2, 3];
print(a.length, a[5]);
let n = 0;
for (let i = 0; i < 4; i++) if (a[5] === 42) n++;
print(n);
delete Array.prototype[5];
print(a[5]);"#,
        r#"3 42
4
undefined"#,
    );
}

// ---------------------------------------------------------------------------
// integrity_freeze_blocks_add_then_read
// ---------------------------------------------------------------------------

#[test]
fn integrity_freeze_blocks_add_then_read() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "integrity_freeze_blocks_add_then_read",
        r#"let proto = { value: 1 };
let o = Object.create(proto);
Object.preventExtensions(o);
let s = 0;
for (let i = 0; i < 4; i++) s += o.value;
print(s);
try { o.extra = 1; } catch (e) { print("throw:" + e.constructor.name); }
print(o.extra, "extra" in o);"#,
        r#"4
undefined false"#,
    );
}

// ---------------------------------------------------------------------------
// null_prototype_no_inherited_builtins
// ---------------------------------------------------------------------------

#[test]
fn null_prototype_no_inherited_builtins() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "null_prototype_no_inherited_builtins",
        r#"let o = Object.create(null);
o.x = 1;
let s = 0;
for (let i = 0; i < 4; i++) s += o.x;
print(s);
// NOTE: jx currently synthesizes ObjectProto.hasOwnProperty even for a
// null-prototype receiver (pre-existing, reproduced on the base binary and
// outside this lane), so only the parts that agree with node are pinned here.
print(o.toString, o.missing, Object.getPrototypeOf(o));"#,
        r#"4
undefined undefined null"#,
    );
}

// ---------------------------------------------------------------------------
// accessor_pair_on_prototype
// ---------------------------------------------------------------------------

#[test]
fn accessor_pair_on_prototype() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "accessor_pair_on_prototype",
        r#"let proto = {};
let store = 0;
Object.defineProperty(proto, "p", {
  get() { return store * 2; },
  set(v) { store = v; },
  configurable: true,
});
let o = Object.create(proto);
let out = [];
for (let i = 0; i < 4; i++) { o.p = i; out.push(o.p); }
print(out.join(","));
print(o.hasOwnProperty("p"));"#,
        r#"0,2,4,6
false"#,
    );
}

// ---------------------------------------------------------------------------
// class_prototype_method_inherited
// ---------------------------------------------------------------------------

#[test]
fn class_prototype_method_inherited() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "class_prototype_method_inherited",
        r#"class Base { constructor() { this.k = 2; } get doubled() { return this.k * 2; } m() { return "m" + this.k; } }
class Derived extends Base { constructor() { super(); } }
let d = new Derived();
let out = [];
for (let i = 0; i < 4; i++) out.push(d.doubled, d.m(), d.k);
print(out.join(","));
print(d instanceof Base, Object.getPrototypeOf(d) === Derived.prototype);"#,
        r#"4,m2,2,4,m2,2,4,m2,2,4,m2,2
true true"#,
    );
}

// ---------------------------------------------------------------------------
// module_namespace_style_reads
// ---------------------------------------------------------------------------

#[test]
fn module_namespace_style_reads() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "module_namespace_style_reads",
        r#"let ns = { a: 1, b: 2 };
Object.freeze(ns);
let s = 0;
for (let i = 0; i < 5; i++) s += ns.a + ns.b;
print(s);
print("a" in ns, ns.hasOwnProperty("a"), ns.c);"#,
        r#"15
true true undefined"#,
    );
}

// ---------------------------------------------------------------------------
// getter_this_is_receiver_not_holder
// ---------------------------------------------------------------------------

#[test]
fn getter_this_is_receiver_not_holder() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "getter_this_is_receiver_not_holder",
        r#"let holder = { get x() { return this === holder ? "holder" : "other"; } };
let o = Object.create(holder);
print(o.x, holder.x);
let p = Object.create(o);
print(p.x);"#,
        r#"other holder
other"#,
    );
}

// ---------------------------------------------------------------------------
// inherited_symbol_key
// ---------------------------------------------------------------------------

#[test]
fn inherited_symbol_key() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "inherited_symbol_key",
        r#"let sym = Symbol("s");
let proto = {};
proto[sym] = 5;
let o = Object.create(proto);
let s = 0;
for (let i = 0; i < 4; i++) s += o[sym];
print(s, o[sym]);"#,
        r#"20 5"#,
    );
}

// ---------------------------------------------------------------------------
// for_of_inherited_values
// ---------------------------------------------------------------------------

#[test]
fn for_of_inherited_values() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "for_of_inherited_values",
        r#"let proto = { extra: 1 };
let a = [10, 20, 30];
let s = 0;
for (let r = 0; r < 3; r++) for (const v of a) s += v;
print(s);
print(a.length, a[0], a[2]);"#,
        r#"180
3 10 30"#,
    );
}

// ---------------------------------------------------------------------------
// warm_then_redefine_as_accessor
// ---------------------------------------------------------------------------

#[test]
fn warm_then_redefine_as_accessor() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "warm_then_redefine_as_accessor",
        r#"let proto = { value: 1 };
let o = Object.create(proto);
let s = 0;
for (let i = 0; i < 5000; i++) s += o.value;
print(s);
Object.defineProperty(proto, "value", { get() { return 100; }, configurable: true });
print(o.value);
Object.defineProperty(proto, "value", { value: 9, writable: false, configurable: true });
print(o.value);"#,
        r#"5000
100
9"#,
    );
}

// ---------------------------------------------------------------------------
// warm_then_intermediate_shadows
// ---------------------------------------------------------------------------

#[test]
fn warm_then_intermediate_shadows() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "warm_then_intermediate_shadows",
        r#"let root = { value: 1 };
let mid = Object.create(root);
let leaf = Object.create(mid);
let s = 0;
for (let i = 0; i < 5000; i++) s += leaf.value;
print(s);
mid.value = 2;
print(leaf.value, mid.value, root.value);
Object.defineProperty(mid, "value", { get() { return 3; }, configurable: true });
print(leaf.value);"#,
        r#"5000
2 2 1
3"#,
    );
}

// ---------------------------------------------------------------------------
// warm_then_freeze_prototype
// ---------------------------------------------------------------------------

#[test]
fn warm_then_freeze_prototype() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "warm_then_freeze_prototype",
        r#"let proto = { value: 4 };
let o = Object.create(proto);
let s = 0;
for (let i = 0; i < 5000; i++) s += o.value;
print(s);
Object.freeze(proto);
print(o.value, Object.isFrozen(proto));
delete proto.value;
print(o.value);"#,
        r#"20000
4 true
4"#,
    );
}
