//! WeakMap lowering probes: the SSA lowering (src/lower/ast_to_ssa.rs) must
//! accept the supported forms and cleanly reject the rest, independent of
//! the x86-64 codegen (another agent's domain). The binary-driven pins live
//! in tests/collections.rs (`weakmap_core`).

use jx_ir::frontend;
use jx_ir::lower::AstLowerer;
use jx_ir::region::Region;

fn lowers(src: &str) -> bool {
    let prog = match frontend::parse(src) {
        Ok(p) => p,
        Err(_) => return false,
    };
    let mut region = Region::new();
    AstLowerer::new(&mut region).lower_program(&prog).is_ok()
}

#[test]
fn probe_weakmap_supported_forms_lower() {
    let ok = [
        "var wm = new WeakMap(); var k = {}; wm.set(k, 42); print(wm.get(k));",
        "var wm = new WeakMap(); var k = {}; var k2 = {}; wm.set(k, 1).set(k2, 2); print(wm.get(k));",
        "var wm = new WeakMap(); var k = {}; print(wm.get(k)); print(wm.has(k)); print(wm.delete(k));",
        "var wm = new WeakMap(); var k = {}; wm.set(k, 's'); print(wm.get(k));",
        "var wm = new WeakMap(); var k = {}; wm.set(k, 2.5); print(wm.get(k));",
        "var wm = new WeakMap(); var k = {}; wm.set(k, true); print(wm.get(k));",
        "var wm = new WeakMap(); var k = {}; var v = {x: 1}; wm.set(k, v); print(wm.get(k) === v);",
        "var wm = new WeakMap(); var k = {}; wm.set(k, undefined); print(wm.has(k));",
        "var wm = new WeakMap(); function f() { return 1; } wm.set(f, 9); print(wm.get(f));",
        "var wm = new WeakMap(); var m = new Map(); wm.set(m, 3); print(wm.get(m));",
        "var wm = new WeakMap(); print(wm); print(typeof wm);",
        "var k = {}; var k2 = {}; var wm = new WeakMap([[k, 1], [k2, 'two']]); print(wm.get(k));",
        "var wm = new WeakMap(); var k = {}; wm.set(k, 'cap'); function g() { return wm.get(k); } print(g());",
        "var wm = new WeakMap(); var k = {}; function g() { wm.set(k, 5); } g(); print(wm.get(k));",
        "var wm = new WeakMap(); var k = {}; wm.set(k, 42); print(wm.get(k) === undefined); print(wm.get({}) === undefined);",
        "var wm = new WeakMap(); var a = {}; var b = {}; for (var i = 0; i < 2; i++) { if (i == 0) { wm.set(a, 10); } else { wm.set(b, 20); } } print(wm.get(a)); print(wm.get(b));",
        "var wm = new WeakMap(); function g(key) { wm.set(key, 77); return wm.get(key); } var k = {}; print(g(k));",
        "var wm = new WeakMap(); var k = {}; wm.set(k, 42); var v = wm.get(k); print(v);",
    ];
    for src in ok {
        assert!(lowers(src), "should lower: {}", src);
    }
}

#[test]
fn probe_weakmap_rejected_forms_are_clean_errors() {
    let err = [
        "var wm = new WeakMap(); wm.set(1, 'x');",
        "var wm = new WeakMap(); wm.set('s', 1);",
        "var wm = new WeakMap(); wm.set(null, 1);",
        "var wm = new WeakMap(); wm.set(true, 1);",
        "var wm = new WeakMap(); wm.set(1.5, 1);",
        "var wm = new WeakMap(); var k = {}; wm.set(k, 1); print(wm.get(1));",
        "var wm = new WeakMap(); print(wm.has('s'));",
        "var wm = new WeakMap(); print(wm.delete(null));",
        "var wm = new WeakMap(); var k = {}; wm.set(k, 1); print(wm.size);",
        "var wm = new WeakMap(); wm.clear();",
        "var wm = new WeakMap(); wm.forEach(function (v, k) {});",
        "var wm = new WeakMap(); for (var x of wm) { print(x); }",
        "var wm = new WeakMap(); for (var x of wm.keys()) { print(x); }",
        "var e = [[{}, 1]]; var wm = new WeakMap(e);",
        "var wm = new WeakMap(); var k = {}; wm.set(k, 1); wm.set({}, 'a'); var v = wm.get(k); print(v);",
    ];
    for src in err {
        assert!(!lowers(src), "should cleanly reject: {}", src);
    }
}
