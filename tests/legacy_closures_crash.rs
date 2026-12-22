//! Legacy-native closures — the crash on the default hybrid lane, and the
//! shared-cell defect it exposed.
//!
//! ## 1. The reported SIGSEGV
//!
//! `jx <prog>` on the default hybrid lane (and on `--tier=hybrid` /
//! `--tier=legacy-native-only`) jumped to a closure *cell* as if it were a code
//! address: exit 132 (SIGILL) on the default lane, 139 (SIGSEGV) on the other
//! two. The VM lane answered correctly. Minimal repro:
//!
//! ```js
//! function make(start) { return function (n) { return start + n; }; }
//! var f = make(7);
//! function drive() { return f(1); }
//! print(drive());
//! ```
//!
//! A closure cell is `[code address, enclosing cell]`, and a call through one
//! must jump to `cell+8` while handing the body the cell itself as its hidden
//! leading `$env` parameter. Inside `drive`, `f` is a *captured global*: its
//! value lives in the shared globals area, so the name has no scope binding in
//! that body — and `expr_is_closure_cell`'s `Var` arm answered `JxValue` for a
//! name with no binding instead of the global slot's type. The slot keeps the
//! closure shape, so `callee_is_closure`'s fallbacks (`value_fid`, the
//! defining-op test) also missed, and the emitted `call` jumped into the heap
//! object. The fix reads a binding-free `Var` through `type_of`, which answers
//! the captured global's slot type — the same value `type_of` already returned
//! everywhere else.
//!
//! ## 2. The shared-cell defect (wrong answers, found while minimizing)
//!
//! Two closures created in one frame each got their *own* environment object,
//! and the enclosing frame kept reading a captured local out of its own
//! register:
//!
//! ```js
//! function f() { var n = 0; var inc = function () { n = n + 1; }; inc(); return n; }
//! print(f());   // native: 0, node: 1
//! ```
//!
//! One environment record per activation, shared by every closure the
//! activation creates, is what JS defines; the fix boxes the local into the
//! frame's cell (reads and writes go through it) and reuses that cell for
//! every closure created in the frame whose captured names are a prefix of it.

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Run {
    code: Option<i32>,
    /// The signal that killed the process, when one did. `code` is `None` for a
    /// signal death — `ExitStatus::code()` answers `None` rather than 128+sig —
    /// so a crash is invisible to any check that only reads `code`.
    signal: Option<i32>,
    stdout: String,
    stderr: String,
}

const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

const TIERS: &[&str] = &["vm-only", "hybrid", "legacy-native-only"];

/// One program: its name, its source, and node v22.23.5's answer.
struct Case {
    name: &'static str,
    src: &'static str,
    node: &'static str,
}

fn jx() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jx"))
}

fn run(tier: &str, path: &Path) -> Run {
    let mut child = Command::new(jx())
        .arg(format!("--tier={tier}"))
        .arg(path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_TIER2")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn jx");
    let deadline = std::time::Instant::now() + RUN_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                    path.display()
                );
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => panic!("waiting on jx: {e}"),
        }
    }
    let out = child.wait_with_output().expect("collect jx output");
    Run {
        code: out.status.code(),
        signal: out.status.signal(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn run_src(tier: &str, src: &str, tag: u32) -> Run {
    let dir = std::env::temp_dir().join(format!("jx-legacy-closures-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path: PathBuf = dir.join(format!("s_{tag}.js"));
    std::fs::write(&path, src).expect("write scratch program");
    let r = run(tier, &path);
    let _ = std::fs::remove_file(&path);
    r
}

/// What a tier may answer: node's value, or a decline — and a decline is the
/// answer only when it is clean (a non-zero exit, nothing printed, no signal).
/// A crash is never acceptable, and neither is a wrong value.
fn assert_answers_or_declines(name: &str, tier: &str, r: &Run, node: &str) {
    let declined = r.code != Some(0);
    if declined {
        // A signal death is not a decline: `code` is `None` for it, so the
        // signal has to be read off the status directly.
        assert!(
            r.signal.is_none(),
            "{name} on {tier} died by signal {:?} (stderr: {})",
            r.signal,
            r.stderr
        );
        assert_ne!(r.code, Some(139), "{name} on {tier} segfaulted");
        assert_ne!(r.code, Some(132), "{name} on {tier} took an illegal instruction");
        assert!(r.code.map_or(false, |c| c > 0 && c < 128),
            "{name} on {tier} exited by signal (rc={:?}, stderr={})", r.code, r.stderr);
        assert!(
            r.stdout.is_empty(),
            "{name} on {tier} declined (rc={:?}) yet printed `{}`",
            r.code,
            r.stdout
        );
        assert!(
            !r.stderr.contains("SIGSEGV") && !r.stderr.contains("core"),
            "{name} on {tier} crashed: {}",
            r.stderr
        );
        return;
    }
    assert_eq!(
        r.stdout, node,
        "{name} on {tier} does not answer node's value"
    );
}

/// Run one case on all three tiers, asserting each of them.
fn check_case(c: &Case, tag: u32) {
    for tier in TIERS {
        let r = run_src(tier, c.src, tag);
        assert_answers_or_declines(c.name, tier, &r, c.node);
    }
}

/// Run one case on all three tiers and demand node's value from each of them:
/// these must compile and answer, not decline — a decline here would be a
/// silent coverage loss, and a wrong value a soundness defect.
fn check_exact(c: &Case, tag: u32) {
    for tier in TIERS {
        let r = run_src(tier, c.src, tag);
        assert_eq!(
            r.code,
            Some(0),
            "{} on {tier} did not run (rc={:?}, stderr={})",
            c.name,
            r.code,
            r.stderr
        );
        assert_eq!(r.stdout, c.node, "{} on {tier} does not answer node", c.name);
    }
}

// ---------------------------------------------------------------------------
// 1. The reported crash: a closure called through a captured global
// ---------------------------------------------------------------------------

#[test]
fn a_closure_called_through_a_captured_global_answers_node() {
    // The minimal repro itself: the SIGSEGV, on the shape that exposed it.
    check_exact(
        &Case {
            name: "factory_result_called_from_another_function",
            src: "function make(start) { return function (n) { return start + n; }; }\n\
                  var f = make(7);\n\
                  function drive() { return f(1); }\n\
                  print(drive());\n",
            node: "8\n",
        },
        1,
    );
    // The reported program: `make(7)/make(9)` plus a 9000-iteration loop.
    check_exact(
        &Case {
            name: "two_factories_and_a_9000_loop",
            src: "function make(start) { return function (n) { return start + n; }; }\n\
                  var f = make(7), g = make(9);\n\
                  function drive(n) { var s = 0; for (var i = 0; i < n; i++) { s += f(i) + g(i); } return s; }\n\
                  print(\"drive=\" + drive(9000));\n",
            node: "drive=81135000\n",
        },
        2,
    );
    // The same call in the frame that owns the global store — the shape that
    // already worked, pinned so it stays working.
    check_exact(
        &Case {
            name: "factory_result_called_in_the_same_frame",
            src: "function make(start) { return function (n) { return start + n; }; }\n\
                  var f = make(7);\n\
                  print(f(1));\n",
            node: "8\n",
        },
        3,
    );
    // Two functions reading the same closure global; the second call must not
    // disturb the first (both loads come out of the shared slot).
    check_exact(
        &Case {
            name: "two_callers_of_one_closure_global",
            src: "function make(start) { return function (n) { return start + n; }; }\n\
                  var f = make(7);\n\
                  function drive() { return f(1); }\n\
                  function other() { return f(2); }\n\
                  print(drive() + other());\n",
            node: "17\n",
        },
        4,
    );
    // A closure global reached through an `if`, so the read is a merge.
    check_exact(
        &Case {
            name: "closure_global_under_a_branch",
            src: "function make(start) { return function (n) { return start + n; }; }\n\
                  var f = make(7);\n\
                  function drive(k) { if (k) { return f(1); } return 0; }\n\
                  print(drive(1));\n",
            node: "8\n",
        },
        5,
    );
    // The closure global is reassigned to another closure before the call.
    check_case(
        &Case {
            name: "closure_global_reassigned_to_a_closure",
            src: "function make(start) { return function (n) { return start + n; }; }\n\
                  var f = make(7);\n\
                  var g = make(9);\n\
                  f = g;\n\
                  function drive() { return f(1); }\n\
                  print(drive());\n",
            node: "10\n",
        },
        6,
    );
    // The closure global is reassigned to a plain function: two call shapes
    // reach one name, which the lowering refuses rather than emit one of them.
    check_case(
        &Case {
            name: "closure_global_reassigned_to_a_plain_function",
            src: "function make(s) { return function (n) { return s + n; }; }\n\
                  function plain(n) { return n; }\n\
                  var f = make(7);\n\
                  f = plain;\n\
                  function drive() { return f(1); }\n\
                  print(drive());\n",
            node: "1\n",
        },
        7,
    );
    // A closure global reassigned to an object: the call can only throw.
    check_case(
        &Case {
            name: "closure_global_reassigned_to_an_object",
            src: "function make(start) { return function (n) { return start + n; }; }\n\
                  var f = make(7);\n\
                  f = { a: 1 };\n\
                  function drive() { return f(1); }\n\
                  print(drive());\n",
            node: "",
        },
        8,
    );
}

// ---------------------------------------------------------------------------
// 2. The shared cell: one environment record per activation
// ---------------------------------------------------------------------------

#[test]
fn one_cell_is_shared_by_every_closure_of_an_activation() {
    // The minimal wrong answer: a closure mutates a local the frame reads back.
    check_exact(
        &Case {
            name: "mutation_through_a_closure_is_visible_to_the_frame",
            src: "function f() { var n = 0; var inc = function () { n = n + 1; }; inc(); return n; }\n\
                  print(f());\n",
            node: "1\n",
        },
        10,
    );
    // Two closures over one local: one writes, one reads.
    check_exact(
        &Case {
            name: "two_closures_share_the_captured_local",
            src: "function f() { var n = 0; var inc = function () { n = n + 1; }; var get = function () { return n; }; inc(); inc(); return get(); }\n\
                  print(f());\n",
            node: "2\n",
        },
        11,
    );
    // A write and a read through two closures, in the other order.
    check_exact(
        &Case {
            name: "setter_then_getter",
            src: "function f() { var n = 5; var get = function () { return n; }; var set = function (v) { n = v; }; set(9); return get(); }\n\
                  print(f());\n",
            node: "9\n",
        },
        12,
    );
    // Two closures handed out of the frame, called after it returned.
    check_exact(
        &Case {
            name: "two_closures_outlive_the_frame",
            src: "function mk() { var n = 1; var a = function () { n = n + 1; }; var b = function () { return n; }; return [a, b]; }\n\
                  var p = mk(); p[0](); p[0](); print(p[1]());\n",
            node: "3\n",
        },
        13,
    );
    // The same through two object fields.
    check_exact(
        &Case {
            name: "two_closures_in_object_fields",
            src: "function make() { var n = 0; return { inc: function () { n = n + 1; return n; }, get: function () { return n; } }; }\n\
                  var c = make();\n\
                  print(c.inc()); print(c.inc()); print(c.get());\n",
            node: "1\n2\n2\n",
        },
        14,
    );
    // Two closures over one local, the frame reading it between calls.
    check_exact(
        &Case {
            name: "frame_reads_the_local_between_calls",
            src: "function outer() { var n = 0; var f = function () { n = n + 1; return n; }; var g = function () { return n; }; f(); var a = n; f(); return a + g(); }\n\
                  print(outer());\n",
            node: "4\n",
        },
        15,
    );
    // A captured local a nested closure mutates, read by the frame after a
    // second closure was created over the same local.
    check_exact(
        &Case {
            name: "counter_and_reader_of_the_same_local",
            src: "function counter() { var n = 0; return function () { n = n + 1; return n; }; }\n\
                  var c1 = counter(); var c2 = counter();\n\
                  print(c1()); print(c1()); print(c2()); print(c2());\n",
            node: "1\n2\n1\n2\n",
        },
        16,
    );
    // The counter idiom that already worked, pinned: one closure, no frame
    // read back.
    check_exact(
        &Case {
            name: "counter_still_compiles",
            src: "function makeCounter() { var n = 0; return function () { n = n + 1; return n; }; }\n\
                  var c = makeCounter();\n\
                  print(c()); print(c()); print(c());\n",
            node: "1\n2\n3\n",
        },
        17,
    );
    // A closure that captures a local written by the frame after its creation.
    check_exact(
        &Case {
            name: "frame_write_after_closure_creation",
            src: "function t() { var x = 1; var f = function () { return x; }; x = 2; return f() + x; }\n\
                  print(t());\n",
            node: "4\n",
        },
        18,
    );
    // A closure in a loop over a *local*, called after the loop — one cell per
    // iteration must not be assumed, and the values must not be shared either.
    check_exact(
        &Case {
            name: "closures_over_a_block_local_in_a_loop",
            src: "function mk() { var out = []; for (var j = 0; j < 2; j = j + 1) { let k = j; out.push(function () { return k; }); } return out[0]() + out[1](); }\n\
                  print(mk());\n",
            node: "1\n",
        },
        19,
    );
    // A closure over a local created inside a nested block: the frame reads
    // the local after the block, so the read must go through the cell too.
    check_exact(
        &Case {
            name: "closure_created_in_a_nested_block",
            src: "function f() { var n = 0; if (true) { var inc = function () { n = n + 1; }; inc(); } return n; }\n\
                  print(f());\n",
            node: "1\n",
        },
        20,
    );
}

// ---------------------------------------------------------------------------
// 3. The closures battery: every shape answers node on every lane
// ---------------------------------------------------------------------------

#[test]
fn the_closures_battery_answers_node_or_declines_cleanly() {
    // Capturing environments, nested closures, closures in loops, IIFEs,
    // closures returned from functions, closures as arguments, methods that
    // hand back closures, and recursion through a closure binding.
    let cases: &[Case] = &[
        Case {
            name: "counter_factory",
            src: "function makeCounter() { var n = 0; return function () { n = n + 1; return n; }; }\n\
                  var c = makeCounter(); print(c()); print(c()); print(c());\n",
            node: "1\n2\n3\n",
        },
        Case {
            name: "adder_factory",
            src: "function outer(x) { return function (y) { return x + y; }; }\n\
                  var add5 = outer(5); print(add5(10)); print(add5(20));\n",
            node: "15\n25\n",
        },
        Case {
            name: "closures_in_a_var_loop",
            src: "var fns = [];\n\
                  for (var i = 0; i < 3; i = i + 1) { fns.push(function () { return i; }); }\n\
                  print(fns[0]()); print(fns[1]()); print(fns[2]());\n",
            node: "3\n3\n3\n",
        },
        Case {
            name: "iife",
            src: "var r = (function () { return 42; })(); print(r);\n",
            node: "42\n",
        },
        Case {
            name: "curried_adder",
            src: "function adder(a) { return function (b) { return function (c) { return a + b + c; }; }; }\n\
                  print(adder(1)(2)(3));\n",
            node: "6\n",
        },
        Case {
            name: "once_wrapper",
            src: "function once(f) { var done = false; return function (v) { if (done) { return 0; } done = true; return f(v); }; }\n\
                  var sq = once(function (x) { return x * x; });\n\
                  print(sq(3)); print(sq(4)); print(sq(5));\n",
            node: "9\n0\n0\n",
        },
        Case {
            name: "closures_in_a_let_loop",
            src: "var fns = [];\n\
                  for (let i = 0; i < 3; i = i + 1) { fns.push(() => i); }\n\
                  print(fns[0]()); print(fns[1]()); print(fns[2]());\n",
            node: "0\n1\n2\n",
        },
        Case {
            name: "method_handing_back_a_closure",
            src: "function Obj(v) { this.v = v; }\n\
                  Obj.prototype.get = function () { return this.v; };\n\
                  var o = new Obj(7); print(o.get());\n",
            node: "7\n",
        },
        Case {
            name: "object_field_closure",
            src: "var obj = { mk: function (a) { return function (b) { return a * b; }; } };\n\
                  var t = obj.mk(3); print(t(4));\n",
            node: "12\n",
        },
        Case {
            name: "closure_passed_as_an_argument",
            src: "function apply(f, x) { return f(x); }\n\
                  print(apply(function (n) { return n + 1; }, 41));\n",
            node: "42\n",
        },
        Case {
            name: "recursive_closure",
            src: "var fact = function (n) { if (n <= 1) { return 1; } return n * fact(n - 1); };\n\
                  print(fact(5));\n",
            node: "120\n",
        },
        Case {
            name: "three_levels_of_nesting",
            src: "function outer() { var a = 1; function mid() { var b = 2; return function () { return a + b; }; } return mid(); }\n\
                  print(outer()());\n",
            node: "3\n",
        },
        Case {
            name: "closure_stored_in_a_map",
            src: "var m = new Map(); m.set(\"a\", function () { return 5; }); print(m.get(\"a\")());\n",
            node: "5\n",
        },
        Case {
            name: "closure_in_an_array_called",
            src: "var a = [function (x) { return x * 2; }]; print(a[0](21));\n",
            node: "42\n",
        },
        Case {
            name: "closure_returning_a_closure_called_immediately",
            src: "function f() { return function () { return 1; }; }\n\
                  print(f()());\n",
            node: "1\n",
        },
        Case {
            name: "nested_recursive_factories",
            src: "function nest(n) { if (n === 0) { return function () { return 0; }; } var inner = nest(n - 1); return function () { return inner() + 1; }; }\n\
                  var h = nest(3); print(h()); print(h());\n",
            node: "3\n3\n",
        },
        Case {
            name: "methode_returning_closure_over_this",
            src: "function O(v) { this.v = v; }\n\
                  O.prototype.get = function () { var self = this; return function () { return self.v; }; };\n\
                  var o = new O(3); print(o.get()());\n",
            node: "3\n",
        },
        Case {
            name: "arrow_in_method_captures_this",
            src: "function C() { this.x = 1; }\n\
                  C.prototype.m = function () { var f = () => this.x; return f; };\n\
                  var c = new C(); var g = c.m(); print(g());\n",
            node: "1\n",
        },
        Case {
            name: "closure_over_a_captured_closure",
            src: "function outer() { var n = 0; var f = function () { n = n + 1; return n; }; var g = function () { return f(); }; return g; }\n\
                  var h = outer(); print(h()); print(h());\n",
            node: "1\n2\n",
        },
        Case {
            name: "closure_captures_a_parameter_recursively",
            src: "function a(n) { var b = function () { return n <= 0 ? 0 : n + a(n - 1)(); }; return b; }\n\
                  print(a(3)());\n",
            node: "6\n",
        },
        Case {
            name: "two_independent_counters",
            src: "function counter() { var n = 0; return function () { n = n + 1; return n; }; }\n\
                  var c1 = counter(); var c2 = counter();\n\
                  print(c1()); print(c1()); print(c2()); print(c1());\n",
            node: "1\n2\n1\n3\n",
        },
        Case {
            name: "composition_of_two_closures",
            src: "function compose(f, g) { return function (x) { return f(g(x)); }; }\n\
                  var inc = function (x) { return x + 1; };\n\
                  var dbl = function (x) { return x * 2; };\n\
                  print(compose(inc, dbl)(5));\n",
            node: "11\n",
        },
        Case {
            name: "closures_over_a_local_in_a_loop",
            src: "function outer() { var s = 0; var fns = []; for (var i = 0; i < 3; i = i + 1) { fns.push(function () { s = s + i; }); } for (var j = 0; j < 3; j = j + 1) { fns[j](); } return s; }\n\
                  print(outer());\n",
            node: "9\n",
        },
    ];
    for (i, c) in cases.iter().enumerate() {
        check_case(c, 100 + i as u32);
    }
}

// ---------------------------------------------------------------------------
// 4. A captured *parameter* must keep one home per activation
// ---------------------------------------------------------------------------

#[test]
fn a_captured_parameter_is_not_shared_between_activations() {
    // The recursive case: an inner invocation of the same function must not
    // overwrite the outer activation's captured parameter.
    check_exact(
        &Case {
            name: "recursive_captured_parameter",
            src: "function f(n) { var g = function () { return n; }; if (n > 0) { f(n - 1); } return g(); }\n\
                  print(f(2));\n",
            node: "2\n",
        },
        200,
    );
    // Two live activations of the same factory, each with its own parameter.
    check_exact(
        &Case {
            name: "two_activations_of_one_factory",
            src: "function f(n) { var g = function () { return n; }; return g; }\n\
                  var a = f(1); var b = f(2); print(a()); print(b());\n",
            node: "1\n2\n",
        },
        201,
    );
}

// ---------------------------------------------------------------------------
// 5. The default lane: a SIGSEGV on an indexed read (found 2026-12-17)
// ---------------------------------------------------------------------------

/// Every lane the driver can be asked for, including the *default* one — the
/// lane with no `--tier` flag, which is what `jx prog.js` runs and which the
/// three tiers above never exercise.
const LANES: &[&str] = &["default", "vm-only", "hybrid", "legacy-native-only"];

/// Run one program on one lane. `default` is the lane with no flag at all.
fn run_lane(lane: &str, path: &Path) -> Run {
    match lane {
        "default" => {
            let mut child = Command::new(jx())
                .arg(path)
                .env_remove("JX_FORCE_VM")
                .env_remove("JX_TIER2")
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .expect("spawn jx");
            let deadline = std::time::Instant::now() + RUN_TIMEOUT;
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) => {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "{} on the default lane did not finish within {RUN_TIMEOUT:?}",
                            path.display()
                        );
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                    Err(e) => panic!("waiting on jx: {e}"),
                }
            }
            let out = child.wait_with_output().expect("collect jx output");
            Run {
                code: out.status.code(),
                signal: out.status.signal(),
                stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
            }
        }
        other => run(other, path),
    }
}

fn run_src_on(lane: &str, src: &str, tag: u32) -> Run {
    let dir = std::env::temp_dir().join(format!("jx-legacy-closures-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path: PathBuf = dir.join(format!("lane_{tag}.js"));
    std::fs::write(&path, src).expect("write scratch program");
    let r = run_lane(lane, &path);
    let _ = std::fs::remove_file(&path);
    r
}

/// The one thing every lane owes on every program: it must not die by a
/// signal. A crash is never an answer, and neither is a wrong value — but a
/// wrong value at least leaves the process alive to be caught by the value
/// assertions, while a signal ends the run with nothing to assert against.
///
/// `ExitStatus::code()` is `None` when a signal killed the process, so the
/// signal is the only thing that can see it; reading `code` alone would let
/// every crash through as a "decline".
fn assert_no_signal(name: &str, lane: &str, r: &Run) {
    assert!(
        r.signal.is_none(),
        "{name} on {lane} died by signal {:?} (stderr: {})",
        r.signal,
        r.stderr
    );
    for sig in [139, 132, 133, 134, 135, 136, 138] {
        assert_ne!(
            r.code,
            Some(sig),
            "{name} on {lane} died by signal {sig} (stderr: {})",
            r.stderr
        );
    }
    assert!(
        r.code.is_none() || r.code < Some(128),
        "{name} on {lane} exited by signal (rc={:?}, stderr: {})",
        r.code,
        r.stderr
    );
}

/// A lane may answer node's value or decline cleanly; it may never crash.
fn check_lane(c: &Case, lane: &str, tag: u32) {
    let r = run_src_on(lane, c.src, tag);
    assert_no_signal(c.name, lane, &r);
    assert_answers_or_declines(c.name, lane, &r, c.node);
}

/// Every lane, no crash, and node's value wherever a lane answers.
fn check_all_lanes(c: &Case, tag: u32) {
    for lane in LANES {
        check_lane(c, lane, tag);
    }
}

/// The closures battery on the *default* lane too. These are the shapes that
/// answer node on every lane today; they are the regression floor for the
/// closure-cell call convention (`call [cell+8]` with the cell itself as the
/// hidden `$env`), which is what the SIGSEGV in §1 was.
#[test]
fn the_closures_battery_answers_node_on_the_default_lane_too() {
    let cases: &[Case] = &[
        Case {
            name: "counter_factory",
            src: "function makeCounter() { var n = 0; return function () { n = n + 1; return n; }; }\n\
                  var c = makeCounter(); print(c()); print(c()); print(c());\n",
            node: "1\n2\n3\n",
        },
        Case {
            name: "adder_factory",
            src: "function outer(x) { return function (y) { return x + y; }; }\n\
                  var add5 = outer(5); print(add5(10)); print(add5(20));\n",
            node: "15\n25\n",
        },
        Case {
            name: "curried_adder",
            src: "function adder(a) { return function (b) { return function (c) { return a + b + c; }; }; }\n\
                  print(adder(1)(2)(3));\n",
            node: "6\n",
        },
        Case {
            name: "closure_called_through_a_captured_global",
            src: "function make(start) { return function (n) { return start + n; }; }\n\
                  var f = make(7);\n\
                  function drive() { return f(1); }\n\
                  print(drive());\n",
            node: "8\n",
        },
        Case {
            name: "closure_called_through_a_captured_global_after_a_merge",
            src: "function make(start) { return function (n) { return start + n; }; }\n\
                  var f = make(7);\n\
                  function drive(x) { var y = x + 1; return f(y); }\n\
                  print(drive(1)); print(drive(2));\n",
            node: "9\n10\n",
        },
        Case {
            name: "iife",
            src: "var r = (function () { return 42; })(); print(r);\n",
            node: "42\n",
        },
        Case {
            name: "recursive_closure_binding",
            src: "var fact = function self(n) { return n <= 1 ? 1 : n * self(n - 1); };\n\
                  print(fact(5));\n",
            node: "120\n",
        },
        Case {
            name: "closure_in_a_let_loop",
            src: "var fns = [];\n\
                  for (let i = 0; i < 3; i = i + 1) { fns.push(() => i); }\n\
                  print(fns[0]()); print(fns[1]()); print(fns[2]());\n",
            node: "0\n1\n2\n",
        },
    ];
    for (i, c) in cases.iter().enumerate() {
        check_all_lanes(c, 300 + i as u32);
    }
}

// ---------------------------------------------------------------------------
// 6. The indexed-read SIGSEGV: a parameter typed from its call sites
// ---------------------------------------------------------------------------

// The minimal repro, and it needs no closure at all:
//
// ```js
// function g(b) { return b[0]; }
// print(g([1]));
// print(g(-2));
// ```
//
// node answers `1` then `undefined`. Every native lane — the default lane,
// `--tier=hybrid` and `--tier=legacy-native-only` alike — dies with SIGSEGV
// (rc=139). `--tier=vm-only` and `--tier=reference-only` answer node.
//
// Root cause, measured on the 2026-12-17 tree (line numbers as of that date;
// `src/lower/ast_to_ssa.rs` is being edited concurrently, so re-locate by the
// symbol names if they have moved):
//
// * `param_types_of` (`src/lower/ast_to_ssa.rs:251`) joins the argument types
//   each call site proves for one parameter. `ArrayObject(PackedSmi)` from
//   `g([1])` joins `I32` from `g(-2)` through `Type::join`
//   (`src/ir/types.rs:96`), whose catch-all arm (`src/ir/types.rs:158`) answers
//   `JxValue` — so `g`'s `b` is honestly `JxValue`, exactly as the IR dump
//   shows (`fn g(b) block 0(%0:JxValue)`).
// * `lower_member`'s catch-all arm (`src/lower/ast_to_ssa.rs:17917`) then takes
//   the *array element* path for that `JxValue` receiver and emits exactly one
//   guard: `guard_receiver_not_undef` at `src/lower/ast_to_ssa.rs:17990`
//   (defined at `:23260`, emitting `Op::GuardNotUndefined`).
//   `lower_bounds_checked_load` (`:18043`) then emits `Op::ArrayLength` at
//   `:18127` (reads the receiver's header word as a count) and `Op::LoadElem`
//   at `:18141` (indexes off it), so a non-array receiver is dereferenced as a
//   pointer.
// * The check that *does* catch this shape — `repr_conflict`
//   (`src/lower/ast_to_ssa.rs:1470`, "an array and an integer reach the same
//   value; no single representation") — runs on *value* merges, never on the
//   parameter boundary, and `boundary_mix_error` (`:312`) only rejects an
//   integer/float or a number/sentinel mix. An array beside a number is
//   neither, so nothing declines and nothing guards.
//
// The same hole is reachable through a closure cell — which is why it belongs
// in this file — and it also answers *wrong values* rather than declining when
// the second call site's argument happens to be a readable non-array (an
// object, a string, `undefined`): `g([1]); g({})` answers `1` then `1`, where
// node answers `1` then `undefined`.
//
// NOTE on the closure-cell variant: it segfaults on the tree bin
// (`/tmp/opencode/target-audit/debug/jx`, built 10:07) but answers node on a
// private `--no-default-features` build of the 12:31 tree. `src/lower/` is being
// edited concurrently, so the manifestation is build-sensitive; the two
// closure-free repros below segfault on both.
//
// These tests are `#[ignore]`d because the defect is unfixed: they are the
// repro, and `cargo test --test legacy_closures_crash -- --ignored` runs them.
// Un-ignore them (and delete this note) once the receiver is guarded.

/// The minimal repro: two call sites, one array and one number.
#[test]
#[ignore = "live SIGSEGV on the default/hybrid/legacy-native lanes: an indexed read on a parameter typed JxValue from disagreeing call sites"]
fn indexed_read_on_a_parameter_typed_from_disagreeing_call_sites_segfaults() {
    let c = Case {
        name: "array_then_number",
        src: "function g(b) { return b[0]; }\n\
              print(g([1]));\n\
              print(g(-2));\n",
        node: "1\nundefined\n",
    };
    for lane in LANES {
        let r = run_src_on(lane, c.src, 400);
        assert_no_signal(c.name, lane, &r);
        if r.code == Some(0) {
            assert_eq!(r.stdout, c.node, "{c} on {lane} does not answer node", c = c.name);
        }
    }
}

/// The same, with the call sites in the other order.
#[test]
#[ignore = "live SIGSEGV on the default/hybrid/legacy-native lanes: an indexed read on a parameter typed JxValue from disagreeing call sites"]
fn indexed_read_on_a_parameter_typed_from_disagreeing_call_sites_segfaults_either_order() {
    let c = Case {
        name: "number_then_array",
        src: "function g(b) { return b[0]; }\n\
              print(g(-2));\n\
              print(g([1]));\n",
        node: "undefined\n1\n",
    };
    for lane in LANES {
        let r = run_src_on(lane, c.src, 401);
        assert_no_signal(c.name, lane, &r);
        if r.code == Some(0) {
            assert_eq!(r.stdout, c.node, "{c} on {lane} does not answer node", c = c.name);
        }
    }
}

/// The hole reached through a closure cell: the captured global's call is
/// lowered correctly (the IR shows `load [cell+8]` and the cell itself as the
/// hidden `$env`), and the crash is one level in, on the argument.
#[test]
#[ignore = "live SIGSEGV on the default/hybrid/legacy-native lanes: an indexed read on a parameter typed JxValue from disagreeing call sites"]
fn indexed_read_through_a_closure_cell_segfaults() {
    let c = Case {
        name: "closure_argument_indexed",
        src: "function mk(a) { return function (b) { return a + b[0]; }; }\n\
              var f = mk(7);\n\
              print(f([1]));\n\
              print(f(-2));\n",
        node: "8\nNaN\n",
    };
    for lane in LANES {
        let r = run_src_on(lane, c.src, 402);
        assert_no_signal(c.name, lane, &r);
        if r.code == Some(0) {
            assert_eq!(r.stdout, c.node, "{c} on {lane} does not answer node", c = c.name);
        }
    }
}

/// The wrong-answer twin: a second call site whose argument is a *readable*
/// non-array does not crash, it answers with the first element of whatever the
/// pointer happens to name. `g({})` answers `1`; node answers `undefined`.
#[test]
#[ignore = "live wrong answer on the default/hybrid/legacy-native lanes: an indexed read on a parameter typed JxValue from disagreeing call sites"]
fn indexed_read_on_a_parameter_answers_the_wrong_element() {
    let c = Case {
        name: "array_then_object",
        src: "function g(b) { return b[0]; }\n\
              print(g([1]));\n\
              print(g({}));\n",
        node: "1\nundefined\n",
    };
    for lane in LANES {
        let r = run_src_on(lane, c.src, 403);
        assert_no_signal(c.name, lane, &r);
        if r.code == Some(0) {
            assert_eq!(r.stdout, c.node, "{c} on {lane} does not answer node", c = c.name);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Two more live closure defects on the native lanes (found 2026-12-17)
// ---------------------------------------------------------------------------

// Both of these are *wrong answers*, not crashes, and both are reachable only
// through the native lanes — `--tier=vm-only` and `--tier=reference-only` answer
// node. They are pinned here, `#[ignore]`d, for the same reason as §6: the
// defect is live and the fix is not in this change.

/// A closure called through a captured global, from a block that is *not* the
/// callee's entry block, with an argument the unary minus typed as a double.
///
/// ```js
/// function make(start) { return function (n) { return start + n; }; }
/// var f = make(7);
/// function drive(x) { if (x > 0) { return f(x); } return f(-x); }
/// print(drive(1)); print(drive(-2));
/// ```
///
/// node answers `8` then `9`. The native lanes answer `8` then
/// `4611686018427387911` — `2^62 + 7`, i.e. the captured `start` plus a tagged
/// word read where the argument should be. The IR is right (both call sites
/// emit `load [cell+8]` and the cell as the hidden `$env`), so the defect is at
/// the boundary: `-x` on an `I32` is lowered as an `F64` negation
/// (`I32ToF64; constf -0; f64sub`), and that double is handed to the cell call
/// without being converted to the callee's parameter representation. The
/// entry-block call site passes an `I32` and answers correctly, which is what
/// makes it look value-dependent rather than representation-dependent.
/// `f(0 - x)` (an `I32` subtract) answers correctly, and so does a plain
/// non-closure callee — the conversion exists on the direct-call path only.
#[test]
#[ignore = "live wrong answer on the default/hybrid/legacy-native lanes: an F64 argument reaches a closure-cell call unconverted"]
fn a_double_argument_to_a_closure_cell_call_is_not_converted() {
    let c = Case {
        name: "negated_argument_through_a_captured_global",
        src: "function make(start) { return function (n) { return start + n; }; }\n\
              var f = make(7);\n\
              function drive(x) { if (x > 0) { return f(x); } return f(-x); }\n\
              print(drive(1)); print(drive(-2));\n",
        node: "8\n9\n",
    };
    for lane in LANES {
        let r = run_src_on(lane, c.src, 404);
        assert_no_signal(c.name, lane, &r);
        if r.code == Some(0) {
            assert_eq!(r.stdout, c.node, "{c} on {lane} does not answer node", c = c.name);
        }
    }
}

/// Two closures created in one frame must share one environment record, so a
/// write through one is visible to the other and to the frame that made them.
///
/// ```js
/// function f() { var n = 0; var inc = function () { n = n + 1; }; var get = function () { return n; }; inc(); inc(); return get(); }
/// print(f());
/// ```
///
/// node answers `2`. The native lanes answer `0` — each closure got its own
/// environment, and the frame kept reading `n` out of its own register. This is
/// the defect §2 of this file's header documents as fixed; it is *not* fixed on
/// the current tree, and the pre-existing test
/// `one_cell_is_shared_by_every_closure_of_an_activation` fails on it.
#[test]
#[ignore = "live wrong answer on the default/hybrid/legacy-native lanes: one environment record per activation is not shared"]
fn two_closures_of_one_activation_do_not_share_the_captured_local() {
    let c = Case {
        name: "two_closures_share_the_captured_local",
        src: "function f() { var n = 0; var inc = function () { n = n + 1; }; var get = function () { return n; }; inc(); inc(); return get(); }\n\
              print(f());\n",
        node: "2\n",
    };
    for lane in LANES {
        let r = run_src_on(lane, c.src, 405);
        assert_no_signal(c.name, lane, &r);
        if r.code == Some(0) {
            assert_eq!(r.stdout, c.node, "{c} on {lane} does not answer node", c = c.name);
        }
    }
}

/// The pre-existing coverage loss behind the failing §1 test: two functions
/// calling one closure global compile, but the second caller's frame has no
/// native entry, so `--tier=legacy-native-only` declines the whole program
/// (`native function entry missing; verified bytecode fallback`) instead of
/// running it. A clean decline is an acceptable answer; `check_exact` in §1
/// demands the program run, which is why that test fails today.
#[test]
#[ignore = "live coverage loss on legacy-native-only: the second caller of a closure global has no native entry"]
fn two_callers_of_one_closure_global_declines_on_legacy_native_only() {
    let c = Case {
        name: "two_callers_of_one_closure_global",
        src: "function make(start) { return function (n) { return start + n; }; }\n\
              var f = make(7);\n\
              function drive() { return f(1); }\n\
              function other() { return f(2); }\n\
              print(drive()); print(other());\n",
        node: "8\n9\n",
    };
    for lane in LANES {
        let r = run_src_on(lane, c.src, 406);
        assert_no_signal(c.name, lane, &r);
        if r.code == Some(0) {
            assert_eq!(r.stdout, c.node, "{c} on {lane} does not answer node", c = c.name);
        }
    }
}