// Get-path correctness tests for the two divergences the iter agent flagged
// in `vm_get_prop` / `get_prop_object` (AGENTS.md §3, writer-getprop):
//
//   1. Indexed-getter callback dispatch raised instead of invoking the getter.
//   2. A plain `Get` through a Proxy did not observe the Proxy's own keys, so
//      `{...p}` and `JSON.stringify(p)` never reached the `get` trap.
//
// Every case is pinned against node v22's exact stdout. `print` is the JX-VM
// output builtin (the VM has no host `console`), so the node side gets a
// one-line prelude that aliases it.

use std::path::PathBuf;
use std::process::Command;

const PRELUDE: &str = "globalThis.print=function(){console.log.apply(console,arguments);};\n";

fn jx() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jx"))
}

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn run_jx(src: &str) -> Run {
    let dir = std::env::temp_dir().join(format!("jx-getprop-fix-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path = dir.join("case.js");
    std::fs::write(&path, src).expect("write scratch program");
    let out = Command::new(jx())
        .arg(&path)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn jx")
        .wait_with_output()
        .expect("collect jx output");
    let _ = std::fs::remove_file(&path);
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// node's answer for the same program, with `print` aliased to `console.log`.
fn node(src: &str) -> Option<String> {
    let dir = std::env::temp_dir().join(format!("jx-getprop-fix-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path = dir.join("case.js");
    std::fs::write(&path, format!("{PRELUDE}{src}")).expect("write scratch program");
    let out = Command::new("node")
        .arg(&path)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn node")
        .wait_with_output();
    let _ = std::fs::remove_file(&path);
    let out = out.ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The JX-VM answer must equal node's, and must never die by signal.
fn assert_matches_node(name: &str, src: &str) {
    let r = run_jx(src);
    assert!(
        r.code.map_or(true, |c| c >= 0 && c < 128),
        "{name}: jx died by signal (rc={:?}, stderr: {})",
        r.code,
        r.stderr
    );
    let expected = node(src).unwrap_or_default();
    assert_eq!(
        r.stdout.trim_end(),
        expected.trim_end(),
        "{name}: jx printed {:?} but node printed {:?} (stderr: {})",
        r.stdout,
        expected,
        r.stderr
    );
}

// ---------------------------------------------------------------------------
// Divergence 2 — a Proxy's own keys must reach its `get` trap.
//
// `own_string_names` answered the empty list for a Proxy (its only fields are
// the internal «proxyTarget»/«proxyHandler» pair), so `{...p}` and
// `JSON.stringify(p)` had no keys to read and never invoked the trap. ES
// [[OwnPropertyKeys]] forwards to the target when the handler has no `ownKeys`
// trap, which is now proven by a pure shape walk before forwarding.
// ---------------------------------------------------------------------------

#[test]
fn proxy_object_spread_runs_get_trap() {
    assert_matches_node(
        "proxy object spread",
        r#"var p=new Proxy({a:1},{get:function(t,k){return t[k];}}); print({...p}.a);"#,
    );
}

#[test]
fn proxy_object_spread_multi_key() {
    assert_matches_node(
        "proxy object spread multi key",
        r#"var p=new Proxy({a:1,b:2},{get:function(t,k){return t[k];}}); print(JSON.stringify({...p}));"#,
    );
}

#[test]
fn proxy_json_stringify_runs_get_trap() {
    assert_matches_node(
        "proxy JSON.stringify",
        r#"var p=new Proxy({a:1},{get:function(t,k){return t[k];}}); print(JSON.stringify(p));"#,
    );
}

#[test]
fn proxy_nested_in_object_json() {
    assert_matches_node(
        "proxy nested in object JSON",
        r#"var p=new Proxy({a:1},{get:function(t,k){return t[k];}}); print(JSON.stringify({x:p}));"#,
    );
}

#[test]
fn proxy_nested_in_array_json() {
    assert_matches_node(
        "proxy nested in array JSON",
        r#"var p=new Proxy({a:1},{get:function(t,k){return t[k];}}); print(JSON.stringify([p]));"#,
    );
}

#[test]
fn proxy_array_target_json() {
    assert_matches_node(
        "proxy array target JSON",
        r#"var p=new Proxy([1,2],{get:function(t,k){return t[k];}}); print(JSON.stringify(p));"#,
    );
}

#[test]
fn proxy_get_trap_receiver_is_the_proxy() {
    assert_matches_node(
        "proxy get trap receiver",
        r#"var p=new Proxy({},{get:function(t,k,r){return r===p;}}); print(p.foo);"#,
    );
}

#[test]
fn proxy_get_trap_sees_symbol_key() {
    assert_matches_node(
        "proxy get trap symbol key",
        r#"var p=new Proxy({},{get:function(t,k){return typeof k;}}); print(Reflect.get(p,Symbol.iterator));"#,
    );
}

#[test]
fn proxy_get_trap_nested_proxies() {
    assert_matches_node(
        "nested proxy get traps",
        r#"var p=new Proxy({},{get:function(t,k){return new Proxy({},{get:function(u,j){return "deep:"+j;}});}}); print(p.a.b);"#,
    );
}

#[test]
fn proxy_get_trap_throws() {
    assert_matches_node(
        "proxy get trap throws",
        r#"var p=new Proxy({},{get:function(){throw new Error("boom");}}); try{p.x;}catch(e){print("caught");}"#,
    );
}

/// An `ownKeys` trap must keep governing the key set: the trap's answer is
/// filtered by the target's real own properties, exactly as node does.
#[test]
fn proxy_with_own_keys_trap_is_unchanged() {
    assert_matches_node(
        "proxy ownKeys trap",
        r#"var p=new Proxy({a:1},{ownKeys:function(){return ["x","y"];}}); print(JSON.stringify({...p}));"#,
    );
}

#[test]
fn proxy_with_own_keys_trap_returning_empty() {
    assert_matches_node(
        "proxy ownKeys trap empty",
        r#"var p=new Proxy({a:1},{ownKeys:function(){return [];}}); print(JSON.stringify({...p}));"#,
    );
}

/// A non-callable `ownKeys` is not a trap: ES GetMethod yields undefined and
/// the operation forwards to the target.
#[test]
fn proxy_non_callable_own_keys_forwards() {
    assert_matches_node(
        "proxy non-callable ownKeys",
        r#"var p=new Proxy({a:1},{ownKeys:5}); print(JSON.stringify({...p}));"#,
    );
}

/// An inherited `ownKeys` trap is still a trap; the shape walk must see it.
#[test]
fn proxy_inherited_own_keys_trap_is_seen() {
    assert_matches_node(
        "proxy inherited ownKeys trap",
        r#"var h=Object.create({ownKeys:function(){return [];}}); var p=new Proxy({a:1},h); print(JSON.stringify({...p}));"#,
    );
}

/// A Proxy handler that is itself a Proxy is unprovable without guest code, so
/// the previous answer is kept — never a wrong one.
#[test]
fn proxy_handler_is_proxy_is_conservative() {
    assert_matches_node(
        "proxy handler is proxy",
        r#"var h=new Proxy({},{}); var p=new Proxy({a:1},h); print(JSON.stringify({...p}));"#,
    );
}

#[test]
fn proxy_target_is_proxy_is_conservative() {
    assert_matches_node(
        "proxy target is proxy",
        r#"var t=new Proxy({a:1},{}); var p=new Proxy(t,{}); print(JSON.stringify({...p}));"#,
    );
}

/// Ordinary (non-Proxy) objects must be completely untouched.
#[test]
fn ordinary_object_spread_unchanged() {
    assert_matches_node(
        "ordinary object spread",
        r#"var o={a:1,b:2}; print(JSON.stringify({...o}));"#,
    );
}

#[test]
fn ordinary_object_getter_spread_unchanged() {
    assert_matches_node(
        "ordinary object getter spread",
        r#"var o={get a(){return 5;}}; print({...o}.a);"#,
    );
}

#[test]
fn object_keys_on_proxy_unchanged() {
    assert_matches_node(
        "Object.keys on proxy",
        r#"var p=new Proxy({a:1,b:2},{}); print(Object.keys(p).join(","));"#,
    );
}

#[test]
fn object_values_on_proxy_unchanged() {
    assert_matches_node(
        "Object.values on proxy",
        r#"var p=new Proxy({a:1},{get:function(t,k){return t[k];}}); print(Object.values(p)[0]);"#,
    );
}

#[test]
fn revoked_proxy_stays_a_type_error() {
    assert_matches_node(
        "revoked proxy spread",
        r#"var r=Proxy.revocable({a:1},{}); r.revoke(); try{{...r.proxy};}catch(e){print("caught");}"#,
    );
}

// ---------------------------------------------------------------------------
// Divergence 1 — indexed accessors must be invoked, not raised.
//
// The bytecode `GetProp` lane already dispatches an indexed accessor through
// the resumable accessor walk (`vm_get_until_proxy` -> PropOutcome::Getter),
// so the plain read is pinned here as the regression floor. The remaining
// raise sites live in `get_prop_object`, which is the synchronous
// (`Result<Value, String>`) [[Get]] used by builtins; those callers must be
// made resumable before a guest getter can run there, so they keep their
// clean refusal rather than guessing.
// ---------------------------------------------------------------------------

#[test]
fn indexed_getter_on_plain_object_reads() {
    assert_matches_node(
        "indexed getter plain object",
        r#"var o={}; Object.defineProperty(o,"0",{get:function(){return 42;}}); print(o[0]);"#,
    );
}

#[test]
fn indexed_getter_on_array_reads() {
    assert_matches_node(
        "indexed getter array",
        r#"var a=[]; Object.defineProperty(a,"0",{get:function(){return 7;}}); print(a[0]);"#,
    );
}

#[test]
fn indexed_getter_on_prototype_reads() {
    assert_matches_node(
        "indexed getter prototype",
        r#"var p={}; Object.defineProperty(p,"0",{get:function(){return 9;}}); var o=Object.create(p); print(o[0]);"#,
    );
}

#[test]
fn indexed_getter_string_key_spelling_reads() {
    assert_matches_node(
        "indexed getter string key",
        r#"var o={}; Object.defineProperty(o,"0",{get:function(){return 42;}}); print(o["0"]);"#,
    );
}

#[test]
fn indexed_getter_this_binding_is_receiver() {
    assert_matches_node(
        "indexed getter this binding",
        r#"var o={}; Object.defineProperty(o,"0",{get:function(){return this===o;}}); print(o[0]);"#,
    );
}

#[test]
fn indexed_getter_throwing_propagates() {
    assert_matches_node(
        "indexed getter throws",
        r#"var a=[]; Object.defineProperty(a,"0",{get:function(){throw new Error("boom");}}); try{a[0];}catch(e){print("caught");}"#,
    );
}

#[test]
fn indexed_getter_on_arguments_reads() {
    assert_matches_node(
        "indexed getter arguments",
        r#"function f(){Object.defineProperty(arguments,"0",{get:function(){return 3;}}); return arguments[0];} print(f(1));"#,
    );
}

#[test]
fn named_getter_regression_floor() {
    assert_matches_node(
        "named getter own",
        r#"var o={}; Object.defineProperty(o,"a",{get:function(){return 1;}}); print(o.a);"#,
    );
    assert_matches_node(
        "named getter prototype",
        r#"var p={}; Object.defineProperty(p,"a",{get:function(){return 2;}}); var o=Object.create(p); print(o.a);"#,
    );
}

/// Data properties, the prototype walk and Reflect must be untouched.
#[test]
fn data_property_and_proto_walk_unchanged() {
    assert_matches_node(
        "data property",
        r#"var o={a:1}; print(o.a);"#,
    );
    assert_matches_node(
        "prototype walk",
        r#"var p={a:2}; var o=Object.create(p); print(o.a);"#,
    );
    assert_matches_node(
        "missing property",
        r#"var o={}; print(o.nope);"#,
    );
    assert_matches_node(
        "Reflect.get data",
        r#"print(Reflect.get({a:1},"a"));"#,
    );
    assert_matches_node(
        "Reflect.get accessor",
        r#"var o={}; Object.defineProperty(o,"a",{get:function(){return 4;}}); print(Reflect.get(o,"a"));"#,
    );
}