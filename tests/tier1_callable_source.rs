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
//! Every shape is run at **three module offsets** (the case alone, and behind
//! one and two leading declarations). That is not decoration: the defect this
//! file was written for lost the retained text of whichever function landed on
//! module function id 1, and the answer to "which shape is broken" was simply
//! "whichever shape sits at id 1" — a named function expression, a class's
//! implicit constructor, a method, an arrow …
//!
//! Nothing here is a tolerance: the expected strings are byte-for-byte what
//! node prints, and a fallback (`function f() { [native code] }`) where node
//! prints source is a failure, not an accepted alternative.

use jx_ir::backend::baseline::CompiledUnit;
use jx_ir::frontend;
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::interpreter::Interpreter;

/// One callable shape: the declarations it needs, the expression that names
/// the callable, and node v22.24.0's `Function.prototype.toString` answer.
struct Shape {
    label: &'static str,
    setup: &'static str,
    expr: &'static str,
    want: &'static str,
}

/// The shape list. Every expected string was measured with node v22.24.0 on the
/// identical source (`node -e '<program>'`); the identical text is what makes
/// the comparison exact, whitespace included.
const SHAPES: &[Shape] = &[
    Shape {
        label: "named function expression",
        setup: "var g = function named(y){return y};",
        expr: "g",
        want: "function named(y){return y}",
    },
    Shape {
        label: "anonymous function expression",
        setup: "",
        expr: "(function (y){return y})",
        want: "function (y){return y}",
    },
    Shape {
        label: "anonymous function expression with an inferred name",
        setup: "var f1 = function (y){return y};",
        expr: "f1",
        want: "function (y){return y}",
    },
    Shape {
        label: "arrow with an inferred name",
        setup: "var a1 = (x)=>x*2;",
        expr: "a1",
        want: "(x)=>x*2",
    },
    Shape {
        label: "bare arrow",
        setup: "",
        expr: "((x)=>x*2)",
        want: "(x)=>x*2",
    },
    Shape {
        label: "object-literal method shorthand",
        setup: "var o1 = { m(x){return x} };",
        expr: "o1.m",
        want: "m(x){return x}",
    },
    Shape {
        label: "getter",
        setup: "var o2 = { get g(){return 1} };",
        expr: "Object.getOwnPropertyDescriptor(o2, \"g\").get",
        want: "get g(){return 1}",
    },
    Shape {
        label: "setter",
        setup: "var o3 = { set s(v){ this._v = v } };",
        expr: "Object.getOwnPropertyDescriptor(o3, \"s\").set",
        want: "set s(v){ this._v = v }",
    },
    Shape {
        label: "generator declaration",
        setup: "function* gen(){ yield 1 }",
        expr: "gen",
        want: "function* gen(){ yield 1 }",
    },
    Shape {
        label: "async function declaration",
        setup: "async function af(){ return 1 }",
        expr: "af",
        want: "async function af(){ return 1 }",
    },
    Shape {
        label: "async generator declaration",
        setup: "async function* ag(){ yield 1 }",
        expr: "ag",
        want: "async function* ag(){ yield 1 }",
    },
    Shape {
        label: "function created by eval",
        setup: "",
        expr: "eval(\"(function e(){return 1})\")",
        want: "function e(){return 1}",
    },
    Shape {
        label: "arrow created by eval",
        setup: "",
        expr: "eval(\"((q)=>q)\")",
        want: "(q)=>q",
    },
    Shape {
        label: "function created by the Function constructor",
        setup: "",
        expr: "new Function(\"a\",\"return a\")",
        want: "function anonymous(a\n) {\nreturn a\n}",
    },
    Shape {
        label: "class expression assigned to a variable",
        setup: "var K = class Q{ m(){} };",
        expr: "K",
        want: "class Q{ m(){} }",
    },
    Shape {
        label: "function value in an object literal",
        setup: "var o4 = { f: function inner(){ return 1 } };",
        expr: "o4.f",
        want: "function inner(){ return 1 }",
    },
    Shape {
        label: "class declaration with a method",
        setup: "class Decl { m(){} }",
        expr: "Decl",
        want: "class Decl { m(){} }",
    },
    Shape {
        label: "class declaration with a method and a getter",
        setup: "class Decl2 { m(){} get g(){ return 1 } }",
        expr: "Decl2.prototype.constructor",
        want: "class Decl2 { m(){} get g(){ return 1 } }",
    },
    Shape {
        label: "plain function declaration",
        setup: "function plain(x){ return x }",
        expr: "plain",
        want: "function plain(x){ return x }",
    },
    Shape {
        label: "function whose body holds a template literal",
        setup: "function tpl(s){ return `v=${s}` }",
        expr: "tpl",
        want: "function tpl(s){ return `v=${s}` }",
    },
    Shape {
        label: "class with a private field",
        setup: "var R = class R{ #p = 1; get p(){ return this.#p } };",
        expr: "R",
        want: "class R{ #p = 1; get p(){ return this.#p } }",
    },
    // Fail-closed: a builtin and a bound function have no [[SourceText]], so
    // the spec's NativeFunction form is the only honest answer. A tier that
    // invents text here would be worse than one that falls back.
    Shape {
        label: "builtin (no source — must keep the NativeFunction form)",
        setup: "",
        expr: "Array.prototype.map",
        want: "function map() { [native code] }",
    },
    Shape {
        label: "%Function.prototype% (no source — NativeFunction form)",
        setup: "",
        expr: "Function.prototype",
        want: "function () { [native code] }",
    },
    Shape {
        label: "bound function (no source — NativeFunction form)",
        setup: "function plain2(x){ return x }",
        expr: "plain2.bind(null)",
        want: "function () { [native code] }",
    },
];

/// `shape`'s program with `pad` leading declarations, answering
/// `String(<callable>)` as its completion value.
///
/// `pad` chooses the module function id the shape lands on (0, 1, 2 …), which
/// is exactly the axis the native tier used to lose.
fn program(shape: &Shape, pad: usize) -> String {
    let mut src = String::new();
    for i in 0..pad {
        src.push_str(&format!("function pad{i}(){{}}\n"));
    }
    if !shape.setup.is_empty() {
        src.push_str(shape.setup);
        src.push('\n');
    }
    src.push_str(shape.expr);
    src.push_str(".toString()\n");
    src
}

/// The whole shape list as one program: every callable's text joined by `|`,
/// as the completion value (the binary gate's input).
///
/// Every shape's declarations are hoisted above the joined expression — a
/// declaration cannot appear in the middle of a `+` chain (that is a syntax
/// error, and a spliced one silently evaluates as `NaN`).
fn all_shapes_program() -> (String, String) {
    let mut setups = String::new();
    let mut expr = String::new();
    let mut want = String::new();
    for (i, s) in SHAPES.iter().enumerate() {
        if !s.setup.is_empty() {
            setups.push_str(s.setup);
            setups.push('\n');
        }
        if i > 0 {
            expr.push_str(" + \"|\" + ");
            want.push('|');
        }
        expr.push_str(s.expr);
        expr.push_str(".toString()");
        want.push_str(s.want);
    }
    (format!("{setups}{expr}\n"), want)
}

/// Lower `src` and run it **either** on the JX-VM (`native == false`) or on the
/// baseline native tier (`native == true`), with the same retained-source table
/// the `jx` driver installs before any tier runs.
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
        // `vm_op_calls` is incremented by the runtime handlers
        // (`jx_bl_vm_op`/`jx_bl_op`) that only a *native* body reaches, so a
        // non-zero count proves this answer travelled through the native
        // tier's own park-and-resume machinery instead of the interpreter.
        assert!(
            unit.stats().vm_op_calls > 0,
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

/// The headline gate: for every shape, at module offsets 0, 1 and 2, the JX-VM
/// and the native tier must both answer exactly node's text.
#[test]
fn tier1_and_the_vm_agree_with_node_for_every_callable_shape() {
    for shape in SHAPES {
        for pad in [0usize, 1, 2] {
            let src = program(shape, pad);
            let vm_only = run(&src, false);
            assert_eq!(
                vm_only, shape.want,
                "the JX-VM diverges from node on `{}` at module offset {pad}: \
                 node answers {:?}, the JX-VM answered {:?}\nprogram:\n{src}",
                shape.label, shape.want, vm_only
            );
            let tier1 = run(&src, true);
            assert_eq!(
                tier1, shape.want,
                "tier-1 (native) diverges from node on `{}` at module offset {pad}: \
                 node answers {:?}, tier-1 answered {:?}\nprogram:\n{src}",
                shape.label, shape.want, tier1
            );
            assert_eq!(
                tier1, vm_only,
                "tier-1 and the JX-VM must answer the same text for `{}` at module offset {pad}",
                shape.label
            );
        }
    }
}

/// The `jx` binary, when the harness built one: the **default** tier,
/// `--tier=vm-only` and a forced per-function native run must print the
/// identical answer for the identical program. Absent binary = nothing to
/// compare, so the test skips instead of failing the shard (the repository's
/// convention for binary-driving suites).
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

    let (src, want) = all_shapes_program();
    let path = std::env::temp_dir().join(format!(
        "jx_tier1_callable_source_{}.js",
        std::process::id()
    ));
    std::fs::write(&path, &src).expect("write scratch program");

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

    assert_eq!(vm_only, want, "`--tier=vm-only` must answer node's text");
    assert_eq!(
        default_tier, vm_only,
        "the default tier must answer exactly what `--tier=vm-only` answers"
    );
    assert_eq!(
        forced, vm_only,
        "the forced per-function native tier must answer exactly what `--tier=vm-only` answers"
    );
}
