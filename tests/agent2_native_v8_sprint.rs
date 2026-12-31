// Agent 2: original JS semantics take precedence over legacy native admission.
// Node is the independent oracle. Native declines are allowed and must occur
// before any guest JS side effect; never re-execute guest effects after decline.
use std::fs;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn eval(source: &str, tier: &str) -> (Output, Output) {
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("jx-agent2-v8-{}-{seq}.js", std::process::id()));
    fs::write(&path, source).expect("write fixture");
    let node = Command::new("node")
        .arg("--jitless")
        .arg("-e")
        .arg("globalThis.print=console.log;require(process.argv[1])")
        .arg(&path)
        .output()
        .expect("node oracle");
    let jx = Command::new(env!("CARGO_BIN_EXE_jx"))
        .arg(format!("--tier={tier}"))
        .arg(&path)
        .env("JX_TRACE_TIER", "1")
        .env_remove("JX_BASELINE_NATIVE")
        .env_remove("JX_TIER2")
        .output()
        .expect("JX candidate");
    let _ = fs::remove_file(path);
    (node, jx)
}

fn assert_parity(source: &str, tier: &str, requires_vm: bool) {
    let (node, jx) = eval(source, tier);
    assert_eq!(
        jx.status.code(),
        node.status.code(),
        "{tier}: {source}\nJX: {}",
        String::from_utf8_lossy(&jx.stderr)
    );
    assert_eq!(
        jx.stdout,
        node.stdout,
        "{tier}: {source}\nJX: {}",
        String::from_utf8_lossy(&jx.stderr)
    );
    if requires_vm && tier == "hybrid" {
        let stderr = String::from_utf8_lossy(&jx.stderr);
        assert!(
            stderr.contains("JX-TIER-ENTER: vm") && !stderr.contains("JX-TIER-ENTER: compiled"),
            "unsafe case entered native tier: {stderr}"
        );
    }
}

#[test]
fn rhs_rebind_after_lhs_value_cannot_crash_native() {
    let src = r#"let o={n:5}; print(o["n"]+(o={n:"z"}).n);"#;
    assert_parity(src, "vm-only", false);
    assert_parity(src, "hybrid", true);
}
#[test]
fn tagged_dynamic_join_requires_checked_conversion() {
    let src = r#"function f(x,p){var v;if(x)v=null;else v=true;return p+v}print(f(1,"x"));print(f(0,"z"));"#;
    assert_parity(src, "vm-only", false);
    assert_parity(src, "hybrid", true);
}
#[test]
fn custom_tostring_callback_is_not_elided() {
    let src = r#"let o={toString(){print("cb");return "z"}};print(String(o));"#;
    assert_parity(src, "vm-only", false);
    assert_parity(src, "hybrid", true);
}
#[test]
fn prototype_getter_must_run_once() {
    let src = r#"let o={};Object.setPrototypeOf(o,{get n(){print("getter");return 7;}});print("x"+o["n"]);"#;
    assert_parity(src, "vm-only", false);
    assert_parity(src, "hybrid", true);
}
#[test]
fn literal_computed_primitive_has_safe_native_admission() {
    let src = r#"let o={n:5};print("x"+o["n"]);print(o["n"]+"x");"#;
    assert_parity(src, "vm-only", false);
    let (node, jx) = eval(src, "hybrid");
    assert_eq!(jx.stdout, node.stdout);
    assert_eq!(jx.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&jx.stderr).contains("JX-TIER-ENTER: compiled"));
}
#[test]
fn pure_tagged_constant_dispatch_remains_eligible() {
    let src = r#"function f(x){var v;if(x)v=null;else v=true;print(""+v)}f(1);f(0);"#;
    assert_parity(src, "vm-only", false);
    assert_parity(src, "hybrid", false);
}
#[test]
fn symbol_implicit_tostring_throws_typeerror() {
    // `+` applies ToString when either operand is a String, and ToString of a
    // Symbol is a TypeError (ES §7.1.17). The VM's concat lane cannot throw,
    // so `vm::coerce::needs_coercion` now routes a Symbol into the coercion
    // machinery and `helpers::add` rejects it; the previous answer was the
    // string "Symbol(1)" (the engine's internal id).
    let src = r#"try{print("x"+Symbol("s"))}catch(e){print(e.name)}"#;
    assert_parity(src, "vm-only", false);
    assert_parity(src, "hybrid", false);
}
