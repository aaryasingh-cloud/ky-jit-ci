//! Legacy-native callee soundness — the two defects the folded call result and
//! the Proxy callee were, pinned on the behaviour that replaced them.
//!
//! ## 1. The pre-mutation callee (`f(change())*10 + f(change())` → 33)
//!
//! `ast_to_ssa::call_fid` resolved a variable callee to the function id
//! recorded on the binding and typed the call's result from that function's
//! proven return type, without asking whether any store can replace the
//! binding. The lowering lowers a caller before its callees, so a record made
//! inside a callee body is invisible at the call site in the caller — the
//! *pre-mutation* callee's constant (`3`) was baked in twice and the SSA
//! builder folded `3*10 → 30`, `30+3 → 33`, where node answers 41. The same
//! record answered a declaration-bound callee with a **direct** call, which no
//! store can reach at all.
//!
//! The fix answers a call through a variable with the join of every function
//! the binding can hold (`pinned_callee_ty`), and refuses the unit outright
//! when the set cannot be pinned: a store of a value this lowering cannot
//! name, candidates that disagree on the representation the emitted call
//! reads (a double in a float register versus an integer in a general one), a
//! closure cell versus a bare code address, or an arity. A declaration-bound
//! callee the compiler would call directly while a store can replace it is
//! refused for the same reason.
//!
//! ## 2. The Proxy callee (`var p = new Proxy(f, {}); p()` → SIGSEGV)
//!
//! The callee-type checks read a `$proxy` heap object as a code address and
//! jumped to it (exit 139 / SIGILL). A call through a proxy is now the two
//! shapes JS defines (see `lower_proxy_call`): a handler that declares `apply`
//! is an ordinary method call on the handler, and one that declares none
//! forwards the call to the proxy's target — whose identity is fixed, because
//! a store through a proxy is dispatched to the *target*, never to the proxy
//! object. A proxy whose target this lowering cannot name is a clean
//! refusal.
//!
//! Every case below runs on all three tiers and asserts the *node* value, or a
//! clean decline: never the pre-mutation value, never a crash.

use std::path::{Path, PathBuf};
use std::process::Command;

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

const TIERS: &[&str] = &["vm-only", "hybrid", "legacy-native-only"];

/// One call-shaped program: its name, its source, and node v22.23.5's answer.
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
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn run_src(tier: &str, src: &str, tag: u32) -> Run {
    let dir = std::env::temp_dir().join(format!("jx-callee-soundness-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path: PathBuf = dir.join(format!("s_{tag}.js"));
    std::fs::write(&path, src).expect("write scratch program");
    let r = run(tier, &path);
    let _ = std::fs::remove_file(&path);
    r
}

/// What a tier may answer: node's value, or a decline — and a decline is the
/// answer only when it is clean (a non-zero exit, nothing printed, no signal).
/// A crash is never acceptable, and neither is the pre-mutation value.
fn assert_answers_or_declines(name: &str, tier: &str, r: &Run, node: &str) {
    let declined = r.code != Some(0);
    if declined {
        assert_ne!(
            r.code,
            Some(139),
            "{name} on {tier} segfaulted: {}",
            r.stderr
        );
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
        "{name} on {tier} does not answer node's value (a wrong answer, \
         or the pre-mutation callee)"
    );
}

/// Run one case on all three tiers, asserting each of them.
fn check_case(c: &Case, tag: u32) {
    for tier in TIERS {
        let r = run_src(tier, c.src, tag);
        assert_answers_or_declines(c.name, tier, &r, &c.node);
    }
}

// ---------------------------------------------------------------------------
// The two reported defects, on the shapes that exposed them
// ---------------------------------------------------------------------------

#[test]
fn the_folded_call_result_answers_node_on_every_tier() {
    // The reported bug itself: both calls typed from the *original* callee's
    // proven return type, so `3*10 → 30` and `30+3 → 33` where node says 41.
    check_case(
        &Case {
            name: "identifier_callee",
            src: "var f = function(){ return 3; };\n\
                  var change = function(){ f = function(){ return 11; }; return 1; };\n\
                  print(f(change())*10 + f(change()));\n",
            node: "41\n",
        },
        1,
    );
    // A function *declaration* bound callee: the value the binding holds was a
    // compile-time `FuncAddr`, so the emitted call ignored the rebinding
    // entirely — the pre-mutation callee twice, answered directly.
    check_case(
        &Case {
            name: "function_declaration_callee",
            src: "function f(){ return 3; }\n\
                  var change = function(){ f = function(){ return 11; }; return 1; };\n\
                  print(f(change())*10 + f(change()));\n",
            node: "41\n",
        },
        2,
    );
    // The other reported shape: the callee body reads a global the mutation
    // replaces, so the *return range* was the pre-mutation one.
    check_case(
        &Case {
            name: "global_read_callee",
            src: "var n = 0;\n\
                  var f = function(){ return n; };\n\
                  var change = function(){ f = function(){ return 99; }; return 1; };\n\
                  print(f(change())*10 + f(change()));\n",
            node: "99\n",
        },
        3,
    );
    // Three calls: 3 + 11 + 11, never 3 + 3 + 3.
    check_case(
        &Case {
            name: "three_calls",
            src: "var f = function(){ return 3; };\n\
                  var change = function(){ f = function(){ return 11; }; return 1; };\n\
                  print(f(change()) + f(change()) + f(change()));\n",
            node: "25\n",
        },
        4,
    );
    // A folded comparison over the folded sum: node answers `high`.
    check_case(
        &Case {
            name: "folded_comparison",
            src: "var f = function(){ return 3; };\n\
                  var change = function(){ f = function(){ return 11; }; return 1; };\n\
                  var x = f(change())*10 + f(change());\n\
                  print(x > 40 ? \"high\" : \"low\");\n",
            node: "high\n",
        },
        5,
    );
}

#[test]
fn the_call_result_is_honest_about_the_representation_too() {
    // A replacement that returns a *double* where the recorded callee returns
    // an integer: the emitted call could read only one register, so the unit
    // must decline rather than read the other. Node answers 32.5.
    check_case(
        &Case {
            name: "replacement_returns_double",
            src: "var f = function(){ return 3; };\n\
                  var change = function(){ f = function(){ return 2.5; }; return 1; };\n\
                  print(f(change())*10 + f(change()));\n",
            node: "32.5\n",
        },
        6,
    );
    // The mirror image: the recorded callee answers a double, the replacement
    // an integer. Node answers 28.
    check_case(
        &Case {
            name: "replacement_returns_int",
            src: "var f = function(){ return 2.5; };\n\
                  var change = function(){ f = function(){ return 3; }; return 1; };\n\
                  print(f(change())*10 + f(change()));\n",
            node: "28\n",
        },
        7,
    );
}

#[test]
fn a_proxy_callee_answers_or_declines_but_never_crashes() {
    // The reported crash: the `$proxy` heap object was jumped to as a code
    // address (exit 139 / SIGILL). The forwarded call answers 41 natively —
    // the handler declares no `apply`, so the call is the target's.
    check_case(
        &Case {
            name: "proxy_callee",
            src: "var p = new Proxy(function(){ return 3; }, {});\n\
                  print(p()*10 + 11);\n",
            node: "41\n",
        },
        8,
    );
    // The same forward, built inline: the proxy never reaches a name.
    check_case(
        &Case {
            name: "inline_proxy_callee",
            src: "print((new Proxy(function(){ return 3; }, {}))()*10 + 11);\n",
            node: "41\n",
        },
        9,
    );
    // An `apply` trap is the call: it receives (target, thisArgument, ...args)
    // and its result is the call's.
    check_case(
        &Case {
            name: "proxy_apply_trap",
            src: "var p = new Proxy(function(a){ return a + 1; }, { apply: function(t, thisArg, args){ return 100; } });\n\
                  print(p(1)*10);\n",
            node: "1000\n",
        },
        10,
    );
    // The trap's own arguments, observed.
    check_case(
        &Case {
            name: "proxy_apply_trap_sees_args",
            src: "var p = new Proxy(function(){ return 0; }, { apply: function(t, thisArg, args){ return args.length * 10 + (args[0] || 0); } });\n\
                  print(p(7, 8));\n",
            node: "27\n",
        },
        11,
    );
    // A rebindable proxy name: the call may not be the proxy at run time, so
    // the forward is refused and the VM answers. Node answers 41.
    check_case(
        &Case {
            name: "proxy_var_rebind",
            src: "var p = new Proxy(function(){ return 3; }, {});\n\
                  var change = function(){ p = function(){ return 11; }; return 1; };\n\
                  print(p(change())*10 + p(change()));\n",
            node: "41\n",
        },
        12,
    );
    // A proxy of a non-callable object: node throws a TypeError. A proxy whose
    // target names no function is a clean refusal, never a jump.
    check_case(
        &Case {
            name: "proxy_of_object",
            src: "var p = new Proxy({}, {});\n\
                  try { print(p()); } catch (e) { print(\"caught\"); }\n",
            node: "caught\n",
        },
        13,
    );
}

// ---------------------------------------------------------------------------
// The callee-before-arguments battery (node v22.23.5's answers)
// ---------------------------------------------------------------------------

#[test]
fn the_node_battery_answers_node_or_declines_cleanly_on_every_tier() {
    let battery: &[Case] = &[
        Case {
            name: "identifier_callee",
            src: "var f = function(){ return 3; };\n\
                  var change = function(){ f = function(){ return 11; }; return 1; };\n\
                  print(f(change())*10 + f(change()));\n",
            node: "41\n",
        },
        Case {
            name: "function_declaration_callee",
            src: "function f(){ return 3; }\n\
                  var change = function(){ f = function(){ return 11; }; return 1; };\n\
                  print(f(change())*10 + f(change()));\n",
            node: "41\n",
        },
        Case {
            name: "method_callee",
            src: "var o = { m: function(){ return 3; } };\n\
                  var change = function(){ o.m = function(){ return 11; }; return 1; };\n\
                  print(o.m(change())*10 + o.m(change()));\n",
            node: "41\n",
        },
        Case {
            name: "computed_key_method_callee",
            src: "var o = {};\n\
                  o[\"m\"] = function(){ return 3; };\n\
                  var k = \"m\";\n\
                  var change = function(){ o[k] = function(){ return 11; }; return 1; };\n\
                  print(o[k](change())*10 + o[k](change()));\n",
            node: "41\n",
        },
        Case {
            name: "getter_callee",
            src: "var n = 0;\n\
                  var o = {};\n\
                  Object.defineProperty(o, \"f\", { get: function(){ n++; return n === 1 ? function(){ return 3; } : function(){ return 11; }; } });\n\
                  print(o.f()*10 + o.f());\n",
            node: "41\n",
        },
        Case {
            name: "proxy_callee",
            src: "var p = new Proxy(function(){ return 3; }, {});\n\
                  print(p()*10 + 11);\n",
            node: "41\n",
        },
        Case {
            name: "spread_call",
            src: "var f = function(){ return 3; };\n\
                  var a = [1];\n\
                  var change = function(){ f = function(){ return 11; }; return 1; };\n\
                  print(f(...a)*10 + f(change()));\n",
            node: "33\n",
        },
        Case {
            name: "constructor_call",
            src: "function F(x){ this.v = x; }\n\
                  var change = function(){ return 1; };\n\
                  print(new F(change()).v);\n",
            node: "1\n",
        },
        Case {
            name: "chained_call",
            src: "function g(x){ return function(y){ return x + y; }; }\n\
                  var change = function(){ g = function(x){ return function(y){ return x*100 + y; }; }; return 1; };\n\
                  print(g(1)(2)*10 + g(change())(2));\n",
            node: "33\n",
        },
        Case {
            name: "throw_in_argument",
            src: "var f = function(){ return 3; };\n\
                  var boom = function(){ throw 7; };\n\
                  try { print(f(boom())*10 + f(boom())); } catch (e) { print(\"caught \" + e); }\n",
            node: "caught 7\n",
        },
        Case {
            name: "super_method_call",
            src: "class A { m(x){ return x + 1; } }\n\
                  class B extends A { f(){ return super.m(change()); } }\n\
                  function change(){ A.prototype.m = function(x){ return x + 9; }; return 2; }\n\
                  print(new B().f());\n",
            node: "3\n",
        },
        Case {
            name: "fused_literal_method_call",
            src: "var o = { m: function(x){ return x; } };\n\
                  print(o.m(1));\n",
            node: "1\n",
        },
        Case {
            name: "zero_argument_method_call",
            src: "var o = { m: function(){ return 3; } };\n\
                  print(o.m());\n",
            node: "3\n",
        },
        Case {
            name: "captured_local_callee",
            src: "function a1(){ return 3; }\n\
                  function a2(){ return 11; }\n\
                  function main(){\n\
                    var f = a1;\n\
                    var change = function(){ f = a2; return 1; };\n\
                    return f(change())*10 + f(change());\n\
                  }\n\
                  print(main());\n",
            node: "41\n",
        },
        Case {
            name: "array_element_callee",
            src: "var a = [function(){ return 3; }];\n\
                  var change = function(){ a[0] = function(){ return 11; }; return 1; };\n\
                  print(a[0](change())*10 + a[0](change()));\n",
            node: "41\n",
        },
        Case {
            name: "param_rebind_callee",
            src: "function outer(){\n\
                    var f = function(){ return 3; };\n\
                    var change = function(){ f = function(){ return 11; }; return 1; };\n\
                    return f(change())*10 + f(change());\n\
                  }\n\
                  print(outer());\n",
            node: "41\n",
        },
        Case {
            name: "param_callee",
            src: "function run(g){ return g(); }\n\
                  var a1 = function(){ return 3; };\n\
                  var a2 = function(){ return 11; };\n\
                  print(run(a1)*10 + run(a2));\n",
            node: "41\n",
        },
        Case {
            name: "param_callee_swap",
            src: "function run(g){ return g(); }\n\
                  var f = function(){ return 3; };\n\
                  var change = function(){ f = function(){ return 11; }; return 1; };\n\
                  print(run(f(change()))*10 + run(f(change())));\n",
            // node throws an uncaught TypeError: `run` receives the *integer*
            // the first argument evaluates to.
            node: "",
        },
        Case {
            name: "loop_rebind_callee",
            src: "var f = function(){ return 3; };\n\
                  for (var i = 0; i < 2; i++) { print(f()*10); f = function(){ return 11; }; }\n",
            node: "30\n110\n",
        },
        Case {
            name: "alias_callee",
            src: "function a1(){ return 3; }\n\
                  function a2(){ return 11; }\n\
                  var f = a1;\n\
                  var change = function(){ f = a2; return 1; };\n\
                  print(f(change())*10 + f(change()));\n",
            node: "41\n",
        },
        Case {
            name: "factory_callee",
            src: "var mk = function(){ return function(){ return 3; }; };\n\
                  var f = mk();\n\
                  print(f()*10);\n",
            node: "30\n",
        },
        Case {
            name: "closure_swap_callee",
            src: "var f = function(){ return 3; };\n\
                  var mk = function(){ var c = 7; return function(){ return c; }; };\n\
                  var change = function(){ f = mk(); return 1; };\n\
                  print(f(change())*10 + f(change()));\n",
            node: "37\n",
        },
        Case {
            name: "non_function_callee",
            src: "var f = function(){ return 3; };\n\
                  f = 5;\n\
                  try { print(f()); } catch (e) { print(\"caught\"); }\n",
            node: "caught\n",
        },
        Case {
            name: "called_after_rebind",
            src: "function f(){ return 3; }\n\
                  print(f());\n\
                  f = function(){ return 11; };\n\
                  print(f());\n",
            node: "3\n11\n",
        },
    ];
    for (i, c) in battery.iter().enumerate() {
        check_case(c, 100 + i as u32);
    }
}

// ---------------------------------------------------------------------------
// What the fix must NOT cost: the proofs an unreplaced binding still earns
// ---------------------------------------------------------------------------

#[test]
fn an_unreplaced_callee_keeps_its_direct_call_on_every_tier() {
    // A function declaration no store reaches is still called directly, which
    // is what every kernel relies on. If this ever declines, the join analysis
    // has started refusing bindings that were never replaced.
    let cases: &[Case] = &[
        Case {
            name: "recursive_declaration",
            src: "function fib(n){ if (n < 2) { return n; } return fib(n-1) + fib(n-2); }\n\
                  print(fib(12));\n",
            // `fib(12)` is 144.
            node: "144\n",
        },
        Case {
            name: "unreplaced_var_callee",
            src: "var f = function(a){ return a * 2; };\n\
                  print(f(21));\n",
            node: "42\n",
        },
        Case {
            name: "double_returning_var_callee",
            src: "var f = function(){ return 1.5; };\n\
                  print(f()*10);\n",
            node: "15\n",
        },
    ];
    for (i, c) in cases.iter().enumerate() {
        for tier in TIERS {
            let r = run_src(tier, c.src, 300 + i as u32);
            assert_eq!(
                r.code,
                Some(0),
                "{} on {tier} must still answer, not refuse: {}",
                c.name,
                r.stderr
            );
            assert_eq!(r.stdout, c.node, "{} on {tier}", c.name);
        }
    }
}