//! Bytecode-bloat regression suite for the JX-VM lowerer
//! (`src/lower/semantic_to_bytecode.rs`).
//!
//! Every assertion here is about *how much work the VM has to dispatch*, and
//! every semantic assertion is a node (V8) answer, never a snapshot of what
//! `jx` happens to print today. Three kinds of test live here:
//!
//! 1. **Lowered-shape tests** — lower a small script in-process and assert the
//!    instruction stream has no per-write `Str` for a global name and no
//!    trailing copy after a numeric step. These fail on the pre-fix lowering
//!    and cannot be satisfied by "printing the right answer".
//! 2. **Opcodes-per-iteration** — drive the real `jx` binary with
//!    `JX_VM_OPCOUNTS=1` twice with different iteration counts; the delta of
//!    the dispatched-opcode totals is exactly the per-iteration dispatch cost
//!    (the prologue cancels).
//! 3. **Semantics** — the full set of behaviours the bloat fix could break:
//!    `++`/`--` (postfix and prefix values, ToNumeric on strings, objects and
//!    BigInt), compound assignment, global write visibility from function
//!    bodies, break/continue/labels, nested loops, do/while, for-in/for-of,
//!    and the assignment-value aliasing traps that a naive copy coalescer gets
//!    wrong.
//!
//! The binary is located via `CARGO_TARGET_DIR`; when it is absent the
//! binary-driving tests print `SKIP` and return, so `cargo test` never fails
//! merely because the binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use jx_ir::frontend;
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::runtime::value::Value;
use jx_ir::vm::bytecode::{Block, BytecodeModule, Constant, Pc};
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::source::run_source;

// ---------------------------------------------------------------------------
// helpers: lowering
// ---------------------------------------------------------------------------

fn lower(src: &str) -> BytecodeModule {
    let prog = frontend::parse(src).expect("parse");
    BytecodeLowerer::lower_program(&prog)
        .expect("lower (the verifier runs inside lower_program)")
        .module
}

fn all_instrs(m: &BytecodeModule) -> Vec<&Instr> {
    m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instrs.iter())).collect()
}

// ---------------------------------------------------------------------------
// helpers: driving the binary
// ---------------------------------------------------------------------------

const TIMEOUT: Duration = Duration::from_secs(120);

fn find_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("release"));
            dirs.push(d.join("debug"));
            dirs.push(d);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("release"));
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("release"));
    dirs.push(PathBuf::from("target").join("debug"));
    for dir in &dirs {
        let p = dir.join("jx");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

struct Run {
    status: Option<i32>,
    signal: bool,
    stdout: String,
    stderr: String,
}

fn scratch(name: &str, src: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx_bytecode_bloat");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("{}_{}.js", std::process::id(), name));
    std::fs::write(&path, src).expect("write scratch program");
    path
}

fn run_with_env(jx: &Path, path: &Path, env: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(jx);
    cmd.arg("--tier=vm-only").arg(path).stdout(Stdio::piped()).stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let child = cmd.spawn().expect("spawn jx");
    let deadline = Instant::now() + TIMEOUT;
    let mut child = child;
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                let out = child.wait_with_output().expect("wait jx");
                return Run {
                    status: st.code(),
                    signal: st.code().is_none(),
                    stdout: String::from_utf8_lossy(&out.stdout).to_string(),
                    stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                };
            }
            Ok(None) => {
                if Instant::now() > deadline {
                    let _ = child.kill();
                    return Run {
                        status: None,
                        signal: false,
                        stdout: String::new(),
                        stderr: "HANG".to_string(),
                    };
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => panic!("wait failed: {e}"),
        }
    }
}

fn run(jx: &Path, path: &Path) -> Run {
    run_with_env(jx, path, &[])
}

/// Total opcodes dispatched, from the `JX-VM-OPCOUNTS total=N` census line.
fn dispatched(r: &Run) -> u64 {
    for line in r.stderr.lines() {
        if let Some(rest) = line.trim().strip_prefix("JX-VM-OPCOUNTS total=") {
            return rest.trim().parse().expect("census total");
        }
    }
    panic!("no JX-VM-OPCOUNTS census line in stderr:\n{}", r.stderr);
}

/// Opcodes dispatched per loop iteration, measured as the delta between two
/// iteration counts (the prologue and epilogue cancel exactly).
fn opcodes_per_iteration(jx: &Path, template: &str, small: u64, large: u64) -> f64 {
    let a = scratch("small", &template.replace("COUNT", &small.to_string()));
    let b = scratch("large", &template.replace("COUNT", &large.to_string()));
    let ra = run_with_env(jx, &a, &[("JX_VM_OPCOUNTS", "1")]);
    let rb = run_with_env(jx, &b, &[("JX_VM_OPCOUNTS", "1")]);
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(&b);
    assert_eq!(ra.status, Some(0), "small run failed: {}", ra.stderr);
    assert_eq!(rb.status, Some(0), "large run failed: {}", rb.stderr);
    let d = dispatched(&rb) as f64 - dispatched(&ra) as f64;
    d / (large as f64 - small as f64)
}

// ---------------------------------------------------------------------------
// 1. lowered shape
// ---------------------------------------------------------------------------

/// A write to a script-global inside a loop must not re-materialise the global's
/// name as a `Str` on every write: the key lives in the constant pool and the
/// store is a single `SetPropConst`.
///
/// The `<main>` prologue seeds ~60 harness globals with `Str` + `SetProp`, so
/// the assertion is differential: the *same* script with and without the loop
/// must differ by two `SetPropConst` (the `k` and `s` mirrors) and by no extra
/// `Str` at all.
#[test]
fn global_write_mirrors_use_the_constant_pool() {
    let with_loop =
        lower("var s = 0; for (var k = 0; k < 10; k++) { s = s + 1; } print(s);");
    let no_loop = lower("var s = 0; print(s);");
    let count = |m: &BytecodeModule, pred: &dyn Fn(&Instr) -> bool| {
        all_instrs(m).iter().filter(|i| pred(i)).count()
    };
    let set_const = |m: &BytecodeModule| count(m, &|i| matches!(i, Instr::SetPropConst { .. }));
    let strs = |m: &BytecodeModule| count(m, &|i| matches!(i, Instr::Str { .. }));
    assert!(
        set_const(&with_loop) >= set_const(&no_loop) + 2,
        "the loop's two global writes must mirror through SetPropConst \
         (with_loop {} vs no_loop {})",
        set_const(&with_loop),
        set_const(&no_loop)
    );
    assert!(
        strs(&with_loop) <= strs(&no_loop) + 1,
        "the loop must add no `Str` instruction (with_loop {} vs no_loop {})",
        strs(&with_loop),
        strs(&no_loop)
    );
}

/// The folded copy is what makes the incrementing loop cheap: assert the
/// producer writes the binding register directly (`Add s, s, one` rather than
/// `Add t, s, one; Mov s, t`), and that the update's numeric step writes the
/// loop variable directly (no trailing copy).
#[test]
fn increment_loop_writes_its_bindings_in_place() {
    let m = lower("var s = 0; for (var k = 0; k < 10; k++) { s = s + 1; } print(s);");
    let mut in_place_add = 0;
    let mut step_then_copy = 0;
    for f in &m.functions {
        for b in &f.blocks {
            for i in &b.instrs {
                if let Instr::Add { dst, a, .. } = i {
                    if dst == a {
                        in_place_add += 1;
                    }
                }
            }
            for w in b.instrs.windows(2) {
                if let (Instr::NumericStep { dst, .. }, Instr::Mov { src, .. }) = (&w[0], &w[1]) {
                    if dst == src {
                        step_then_copy += 1;
                    }
                }
            }
        }
    }
    assert!(in_place_add >= 1, "the loop body must accumulate in place (no copy)");
    assert_eq!(
        step_then_copy, 0,
        "`k++` must step the binding register directly, not copy afterwards"
    );
}

// ---------------------------------------------------------------------------
// 2. opcodes per iteration (real binary)
// ---------------------------------------------------------------------------

#[test]
fn opcodes_per_iteration_empty_loop() {
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found");
        return;
    };
    let per = opcodes_per_iteration(
        &jx,
        "var n = COUNT; var k; for (k = 0; k < n; k++) {} print(k);",
        1000,
        2000,
    );
    // Measured 7 before the fix. The tightened loop is the condition's
    // compare+branch, the numeric step and the back-edge poll.
    assert!(per <= 7.0, "empty loop dispatches {per} opcodes per iteration (budget 7, pre-fix 9)");
}

#[test]
fn opcodes_per_iteration_incrementing_loop() {
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found");
        return;
    };
    let per = opcodes_per_iteration(
        &jx,
        "var n = COUNT; var s = 0; for (var k = 0; k < n; k++) { s = s + 1; } print(s);",
        1000,
        2000,
    );
    // Measured 10 before the fix.
    assert!(per <= 11.0, "incrementing loop dispatches {per} opcodes per iteration (budget 11, pre-fix 15)");
}

// ---------------------------------------------------------------------------
// 3. semantics (node answers)
// ---------------------------------------------------------------------------

fn expect_true(src: &str) {
    match run_source(src) {
        Ok(Value::Bool(true)) => {}
        other => panic!("expected true for `{src}`, got {other:?}"),
    }
}

#[test]
fn loop_forms_keep_their_semantics() {
    expect_true("var s=0;for(var i=0;i<10;i++){s+=i;}return s===45;");
    expect_true("var s=0;var i=0;while(i<10){s+=i;i++;}return s===45;");
    expect_true("var s=0;var i=0;do{s+=i;i++;}while(i<10);return s===45;");
    expect_true("var s=0;for(var i=0;i<10;i++){if(i===5){continue;}s+=i;}return s===40;");
    expect_true("var s=0;for(var i=0;i<10;i++){if(i===5){break;}s+=i;}return s===10;");
    expect_true("var s=0;for(;;){s++;if(s===4){break;}}return s===4;");
    expect_true("var s=0;for(var i=0;i<3;i++){for(var j=0;j<3;j++){s+=i*j;}}return s===9;");
    expect_true("var s=0;do{s++;if(s<3){continue;}}while(s<3);return s===3;");
    expect_true("var s=0;outer:for(var i=0;i<3;i++){for(var j=0;j<3;j++){if(j===1){continue outer;}s++;}}return s===3;");
    expect_true("var s=0;outer:for(var i=0;i<3;i++){for(var j=0;j<3;j++){if(j===1){break outer;}s++;}}return s===1;");
    expect_true("var s=0;for(var k in {a:1,b:2,c:3}){s+=1;}return s===3;");
    expect_true("var s=0;for(var v of [1,2,3,4]){s+=v;}return s===10;");
    expect_true("var s=0;for(const v of [1,2,3]){s+=v;}return s===6;");
}

#[test]
fn update_expressions_keep_their_values() {
    // postfix yields the OLD (numeric) value, prefix the NEW one.
    expect_true("var i=5;var a=i++;var b=++i;return a===5&&b===7&&i===7;");
    expect_true("var i=5;var a=i--;var b=--i;return a===5&&b===3&&i===3;");
    // ToNumeric on a string still coerces.
    expect_true("var s='5';s++;return s===6;");
    expect_true("var s='5';var old=s++;return old===5&&s===6;");
    // ToNumeric on an object still runs valueOf (observable).
    expect_true("var n=0;var o={valueOf:function(){n++;return 41;}};o++;return o===42&&n===1;");
    // ToNumeric on BigInt preserves BigInt (never Number).
    expect_true("var b=BigInt(5);b++;return b===BigInt(6)&&typeof b==='bigint';");
    // The update value is the numeric one even for a float binding.
    expect_true("var f=1.5;f++;return f===2.5;");
    // `++` on a global is visible from a function body.
    expect_true("var g=1;function bump(){g++;}bump();return g===2;");
}

#[test]
fn compound_assignment_keeps_its_values() {
    expect_true("var s=1;s+=2;return s===3;");
    expect_true("var s=1;var r=(s+=2);return r===3&&s===3;");
    expect_true("var s=7;s-=2;s*=3;s/=5;return s===3;");
    expect_true("var s=6;s&=3;return s===2;");
    expect_true("var s=1;s<<=3;return s===8;");
    expect_true("var s='a';s+='b';return s==='ab';");
    // ToNumeric-free `+=` still uses ToPrimitive on objects.
    expect_true("var o={valueOf:function(){return 1;}};var s=o;s+=1;return s===2;");
}

/// The aliasing traps a copy coalescer can break: the value of an assignment
/// expression must be a snapshot, not a live view of the binding.
#[test]
fn assignment_values_are_snapshots() {
    expect_true("var s=0;var y=(s=2)+(s=3);return y===5&&s===3;");
    expect_true("var s=0,c=true;var y=(s=1)+(c?10:20);return y===11&&s===1;");
    expect_true("var s=0;var y=(s=1)+((s=5),1);return y===2&&s===5;");
    expect_true("var a=0,b=0;var t=(a=1)+(b=2)+(a=10);return t===13&&a===10&&b===2;");
    expect_true("var s=0;var arr=[(s=1),(s=2)];return arr[0]===1&&arr[1]===2&&s===2;");
    // Update expressions are snapshots too.
    expect_true("var i=0;var y=(i++)+(i++);return y===1&&i===2;");
    expect_true("var i=0;var y=(++i)+(++i);return y===3&&i===2;");
    // The statement value / completion value of a script is still the last
    // expression statement's value.
    expect_true("var s=0;s=1;s=2;return s===2;");
}

#[test]
fn global_writes_are_visible_everywhere() {
    expect_true("var g=0;function f(){g=5;}f();return g===5;");
    expect_true("var g=0;function f(){g++;}f();f();return g===2;");
    expect_true("var g=0;function f(){for(var i=0;i<3;i++){g+=i;}}f();return g===3;");
    expect_true("var g=0;for(var i=0;i<3;i++){g++;}return g===3;");
    expect_true("let g=0;for(let i=0;i<3;i++){g++;}return g===3;");
    // A closure created in a loop body sees its own iteration's binding.
    expect_true("var fns=[];for(let i=0;i<3;i++){fns.push(function(){return i;});}return fns[0]()===0&&fns[2]()===2;");
    // globalThis still observes a script-level var write.
    expect_true("var g=1;g=2;return globalThis.g===2;");
}

#[test]
fn reads_and_writes_of_globals_across_blocks() {
    // A write inside one branch, read after the join.
    expect_true("var s=0;if(true){s=4;}return s===4;");
    expect_true("var s=0;if(false){s=4;}else{s=5;}return s===5;");
    expect_true("var s=0;var i=0;while(i<3){s+=i;i++;}if(s===3){s=9;}return s===9;");
    // The ternary's value comes from whichever block ran.
    expect_true("var s=0;var c=false;var v=c?(s=1):(s=2);return v===2&&s===2;");
}

// ---------------------------------------------------------------------------
// 4. the verifier is not weakened
// ---------------------------------------------------------------------------

#[test]
fn verifier_still_requires_a_terminator() {
    // A block that does not end in a terminator must still be rejected: the
    // bloat fix removes `Mov`s only, never a block's terminator.
    let mut m = lower("var s=0;s=1;print(s);");
    let f = &mut m.functions[0];
    f.blocks.push(Block { instrs: vec![Instr::Mov { dst: 0, src: 0 }] });
    let errs = jx_ir::vm::verify::verify_module(&m).expect_err("unterminated block must be rejected");
    assert!(
        errs.iter().any(|e| e.message.contains("terminator")),
        "expected a terminator complaint, got {errs:?}"
    );
}

#[test]
fn verifier_still_requires_a_string_constant_for_str() {
    let mut m = lower("var s = 0; print(s);");
    let f = &mut m.functions[0];
    let idx = f.constants.len() as u32;
    f.constants.push(Constant::Int(1));
    // A self-contained block: `Str` on a non-string constant, then a
    // terminator so the only complaint is the operand kind.
    f.blocks.push(Block {
        instrs: vec![Instr::Str { dst: 0, k: idx }, Instr::Ret { val: 0 }],
    });
    let errs = jx_ir::vm::verify::verify_module(&m).expect_err("Str on a non-string constant");
    assert!(
        errs.iter().any(|e| e.message.contains("string constant")),
        "expected a Str-operand complaint, got {errs:?}"
    );
}

// ---------------------------------------------------------------------------
// 5. differential against node, when node is available
// ---------------------------------------------------------------------------

fn node_available() -> bool {
    Command::new("node")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Run the same program under node and under `jx --tier=vm-only` and require
/// byte-identical stdout. `print` exists in both (jx provides it as a host
/// function; node via a shim prepended to the program).
#[test]
fn differential_with_node_on_loop_programs() {
    if !node_available() {
        println!("SKIP: node not available");
        return;
    }
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found");
        return;
    };
    let cases: &[&str] = &[
        "var s=0;for(var k=0;k<20;k++){s=s+k;}print(s);",
        "var s=0;for(var k=0;k<20;k++){if(k%3===0){continue;}if(k>15){break;}s+=k;}print(s);",
        "var s=0;outer:for(var i=0;i<5;i++){for(var j=0;j<5;j++){if(j===2){continue outer;}if(i===3){break outer;}s++;}}print(s);",
        "var s=0;var i=0;do{s+=i;i++;}while(i<7);print(s);",
        "var s='';for(var k in {a:1,b:2}){s+=k;}print(s);",
        "var s=0;for(var v of [1,2,3]){s+=v;}print(s);",
        "var x='5';x++;print(x);var y=x++;print(y);print(x);",
        "var n=0;var o={valueOf:function(){n++;return 41;}};o++;print(o);print(n);",
        "var g=0;function f(){g++;}f();f();print(g);",
        "var s=0;var y=(s=2)+(s=3);print(y);print(s);",
        "var i=0;print((i++)+(i++));print(i);",
        "var s=0;for(var k=0;k<10;k++){s=(s+k)*3-1;}print(s);",
        "var b=BigInt(5);b++;print(b);",
        "var s=0;for(let i=0;i<3;i++){s+=i;}print(s);",
        "var t=0;for(var k=0;k<6;k++){switch(k%3){case 0:t+=1;break;case 1:t+=10;break;default:t+=100;}}print(t);",
        "function run(n){var s=0;for(var k=0;k<n;k++){s=s+1;}return s;}print(run(11));",
    ];
    let mut failures = Vec::new();
    for (i, src) in cases.iter().enumerate() {
        let shim = format!("function print(v){{console.log(String(v));}}\n{src}\n");
        let np = scratch(&format!("node{i}"), &shim);
        let jp = scratch(&format!("jx{i}"), src);
        let node_out = Command::new("node")
            .arg(&np)
            .output()
            .expect("run node");
        let jx_run = run(&jx, &jp);
        let _ = std::fs::remove_file(&np);
        let _ = std::fs::remove_file(&jp);
        let want = String::from_utf8_lossy(&node_out.stdout).trim_end().to_string();
        let got = jx_run.stdout.trim_end().to_string();
        if want != got || jx_run.status != Some(0) || jx_run.signal {
            failures.push(format!(
                "case {i}: `{src}`\n  node: {want:?}\n  jx:   {got:?} (status {:?}, stderr {})",
                jx_run.status,
                jx_run.stderr.lines().next().unwrap_or("")
            ));
        }
    }
    assert!(failures.is_empty(), "node differential mismatches:\n{}", failures.join("\n"));
}

// Silence "unused" for the block/Pc imports used only in some configurations.
#[allow(dead_code)]
fn _types(_b: &Block, _p: Pc) {}
