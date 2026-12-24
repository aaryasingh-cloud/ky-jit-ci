//! Tier-1 (baseline native) ⇄ JX-VM agreement for a callable's `[[SourceText]]`.
//!
//! `Function.prototype.toString` answers the exact source text the front end
//! retained (ES §20.2.4.6), and a class object answers its **class** text
//! because the constructor function's source range *is* the class
//! (ES §15.7.14). Both are observable through every implicit conversion
//! (`String(fn)`, `` `${fn}` ``, `fn + ""`, `print(fn)`), so a tier that
//! answers a different text is a wrong answer, not a style difference.
//!
//! The `unit` suite runs the JX-VM only. The **default `jx` tier** is the
//! baseline native tier (BASELINE R3-R4, `backend::baseline`), which executes
//! a body's native code and parks the operations it has no lane for on the
//! JX-VM — so a divergence that exists only there is invisible to every
//! VM-only suite. This file therefore runs **both** execution paths over the
//! same lowered module and pins every answer to node v22.24.0.
//!
//! Nothing here is a tolerance: the expected strings are byte-for-byte what
//! node prints, and a fallback (`function f() { [native code] }`) where node
//! prints source is a failure, not an accepted alternative.

use jx_ir::backend::baseline::CompiledUnit;
use jx_ir::frontend;
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::interpreter::Interpreter;

/// The program both paths run. One expression, so the completion value is the
/// answer to compare; the class declarations feed the last two cases.
const PROGRAM: &str = r#"class C { constructor(x) { this.x = x; } m() { return this.x; } }
(class A{ m(){} }).toString()
+ "|" + (class A{ get g(){ return 1 } }).toString()
+ "|" + (class A{ static s(){} }).toString()
+ "|" + (class{}).toString()
+ "|" + (class A{ x=1 }).toString()
+ "|" + String(function f(a){return a})
+ "|" + C.prototype.m.toString()
+ "|" + C.prototype.constructor.toString()
"#;

/// What node v22.24.0 answers for [`PROGRAM`], in the same order. Measured
/// with `node -e "<PROGRAM>"`; the identical source text is what makes the
/// comparison exact (a class's text is its own span, whitespace included).
const EXPECTED: &str = "class A{ m(){} }\
|class A{ get g(){ return 1 } }\
|class A{ static s(){} }\
|class{}\
|class A{ x=1 }\
|function f(a){return a}\
|m() { return this.x; }\
|class C { constructor(x) { this.x = x; } m() { return this.x; } }";

/// The case labels, in the order they appear in [`PROGRAM`].
const CASES: [&str; 8] = [
    "class object (implicit ctor + method)",
    "class object (implicit ctor + getter)",
    "class object (implicit ctor + static method)",
    "anonymous class object",
    "class object (implicit ctor + field)",
    "String(function f(a){return a})",
    "method toString",
    "C.prototype.constructor.toString()",
];

/// Lower `src` and run it **either** on the JX-VM (`native == false`) or on the
/// baseline native tier (`native == true`), with the same retained-source table
/// the `jx` driver installs before any tier runs.
///
/// The native arm proves it really executed natively (`native_calls`) and that
/// it really used the runtime-handler park (`vm_op_calls`), because those are
/// the two halves where a `[[SourceText]]` divergence can hide: the park swaps
/// the interpreter's module for the synthetic resume module.
fn run(src: &str, native: bool) -> String {
    let prog = frontend::parse(src).expect("parse");
    let lowered = BytecodeLowerer::lower_program(&prog).expect("lower");
    jx_ir::vm::verify_module(&lowered.module).expect("verify");
    let mut vm = Interpreter::new();
    vm.eval_cache
        .set_fn_sources(&lowered.fn_sources, &lowered.module.functions);
    let value = if native {
        let mut unit = CompiledUnit::compile(&lowered.module).expect("tier-1 compile");
        assert!(
            unit.stats().functions_compiled > 0,
            "the native arm must emit machine code, not decline"
        );
        let out = unit.run_program(&mut vm).expect("tier-1 run");
        let s = unit.stats();
        // `vm_op_calls` is incremented by `jx_bl_vm_op`/`jx_bl_op` — the
        // runtime handlers only a *native* body reaches — so a non-zero count
        // proves this answer travelled through the native tier's own
        // park-and-resume machinery rather than being answered by the
        // interpreter. (The entry activation itself is not counted by
        // `native_calls`, which counts nested native-to-native calls.)
        assert!(
            s.vm_op_calls > 0,
            "the native arm must execute a native body (vm_op_calls=0 means the \
             interpreter answered, so this test would prove nothing)"
        );
        out
    } else {
        vm.run(&lowered.module).expect("vm run")
    };
    match &value {
        Value::String(s) => s.to_string(),
        other => panic!("expected a String completion, got {other:?}"),
    }
}

/// Report the first differing case with its label — the CI log is the only
/// evidence a later reader has.
fn assert_case_by_case(actual: &str, tier: &str) {
    let got: Vec<&str> = actual.split('|').collect();
    let want: Vec<&str> = EXPECTED.split('|').collect();
    assert_eq!(
        got.len(),
        want.len(),
        "{tier}: expected {} answers, got {}: {actual:?}",
        want.len(),
        got.len()
    );
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g,
            w,
            "{tier} diverges on case {} ({}): node answers {w:?}, {tier} answered {g:?}",
            i + 1,
            CASES[i]
        );
    }
}

/// The headline gate: the default (native) tier and the JX-VM must answer the
/// same text as node for every callable shape, including a class object whose
/// implicit constructor is not the first function of the module.
#[test]
fn tier1_and_the_vm_agree_with_node_on_callable_source_text() {
    let vm_only = run(PROGRAM, false);
    assert_case_by_case(&vm_only, "the JX-VM");
    let tier1 = run(PROGRAM, true);
    assert_case_by_case(&tier1, "tier-1 (native)");
    assert_eq!(
        tier1, vm_only,
        "the native tier must answer exactly the text the JX-VM answers"
    );
}

/// The `jx` binary, when the harness built one: the *default* tier and
/// `--tier=vm-only` must print the identical answer for the identical program.
/// Absent binary = nothing to compare, so the test skips instead of failing the
/// shard (the repository's convention for binary-driving suites).
#[test]
fn the_jx_default_tier_and_vm_only_print_the_same_callable_source_text() {
    use std::path::PathBuf;
    use std::process::Command;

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
    let Some(jx) = dirs.iter().map(|d| d.join("jx")).find(|p| p.is_file()) else {
        eprintln!("SKIP: no `jx` binary in the harness target dir");
        return;
    };

    let path = std::env::temp_dir().join(format!(
        "jx_tier1_callable_source_{}.js",
        std::process::id()
    ));
    std::fs::write(&path, PROGRAM).expect("write scratch program");

    let run = |args: &[&str], env: &[(&str, &str)]| -> String {
        let mut cmd = Command::new(&jx);
        cmd.arg(&path).args(args).env_remove("JX_BASELINE_NATIVE");
        for (k, v) in env {
            cmd.env(k, v);
        }
        let out = cmd.output().expect("run jx");
        assert!(
            out.status.success(),
            "jx {:?} {:?} failed: {}",
            args,
            env,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim_end().to_string()
    };

    let default_tier = run(&[], &[]);
    let vm_only = run(&["--tier=vm-only"], &[]);
    // The default tier only takes the native path for a program its admission
    // cost model admits, so force the per-function native unit as well: the
    // gate is about the tier's answer, not about the admission policy.
    let forced = run(&[], &[("JX_GRANULAR_FALLBACK", "1")]);
    let _ = std::fs::remove_file(&path);

    assert_eq!(
        vm_only, EXPECTED,
        "`--tier=vm-only` must answer node's text"
    );
    assert_eq!(
        default_tier, vm_only,
        "the default tier must answer exactly what `--tier=vm-only` answers"
    );
    assert_eq!(
        forced, vm_only,
        "the forced per-function native tier must answer exactly what `--tier=vm-only` answers"
    );
}
