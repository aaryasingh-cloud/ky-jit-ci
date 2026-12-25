// VM Tier-0 property-access hot-path tests (src/vm/ops_objects.rs).
//
// Covers the three fast lanes this file owns and proves they are
// semantically EXACT against the generic paths they short-circuit:
//
//   1. `vm_get_prop_ref`'s primitive-String `s.length` lane (answers
//      before `prop_key` clones the key String).
//   2. `set_prop_object`'s single-borrow receiver predicates (module
//      namespace + string exotic folded into one heap resolution).
//   3. `get_prop_object`'s one-resolution-per-hop prototype walk (the
//      proto link / class «super» slot read from the hop's first borrow).
//
// Every assertion below is a node-verified value (differential set in
// /tmp/opencode/writer-props/diff), so a regression in any lane fails here
// even when the generic path would still answer correctly.

use jx_ir::runtime::object::set_proto_link;
use jx_ir::runtime::value::{ObjectRef, Value};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::source::run_source;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn js(src: &str) -> Value {
    run_source(src).unwrap_or_else(|e| panic!("source failed: {e}\n{src}"))
}

fn js_bool(src: &str) -> bool {
    match js(src) {
        Value::Bool(b) => b,
        other => panic!("expected Bool, got {other:?}\n{src}"),
    }
}

fn js_int(src: &str) -> i64 {
    match js(src) {
        Value::Int(i) => i as i64,
        Value::Float(f) => f as i64,
        Value::Number(f) => f as i64,
        other => panic!("expected number, got {other:?}\n{src}"),
    }
}

fn js_str(src: &str) -> String {
    match js(src) {
        Value::String(s) => s.to_string(),
        other => panic!("expected String, got {other:?}\n{src}"),
    }
}

fn fresh(vm: &mut Interpreter) -> ObjectRef {
    match vm.vm_new_object().expect("ordinary object") {
        Value::Object(r) => r,
        other => panic!("expected object, got {other:?}"),
    }
}

fn get(vm: &mut Interpreter, obj: ObjectRef, key: &str) -> Value {
    vm.vm_get_prop(Value::Object(obj), Value::String(key.into()))
        .unwrap_or_else(|e| panic!("get {key}: {e}"))
}

fn set(vm: &mut Interpreter, obj: ObjectRef, key: &str, val: Value) {
    vm.vm_set_prop(Value::Object(obj), Value::String(key.into()), val)
        .unwrap_or_else(|e| panic!("set {key}: {e}"));
}

// ---------------------------------------------------------------------------
// 1. primitive-String `s.length` fast lane
// ---------------------------------------------------------------------------

#[test]
fn string_length_fast_lane_ascii() {
    // ASCII: length is the byte length, O(1).
    assert_eq!(js_int(r#"let s="hello"; s.length"#), 5);
    assert_eq!(js_int(r#"let s=""; s.length"#), 0);
    assert_eq!(js_int(r#""x".length"#), 1);
    // A long ASCII string: still byte length, no per-char decode.
    let long = "a".repeat(500);
    assert_eq!(js_int(&format!(r#"let s="{long}"; s.length"#)), 500);
}

#[test]
fn string_length_fast_lane_counts_utf16_units() {
    // Astral scalar = 2 UTF-16 units.
    assert_eq!(js_int(r#"let s="a\u{1F600}b"; s.length"#), 4);
    // Lone surrogate = 1 unit.
    assert_eq!(js_int(r#"let s="\uD800"; s.length"#), 1);
    // BMP non-ASCII = 1 unit.
    assert_eq!(js_int(r#"let s="é"; s.length"#), 1);
    // Mixed.
    assert_eq!(js_int(r#"let s="é\u{1F600}"; s.length"#), 3);
}

#[test]
fn string_length_fast_lane_observably_identical_in_a_loop() {
    // The lane must answer exactly what the generic path answered, on every
    // iteration, for a value that changes identity mid-loop.
    assert_eq!(
        js_int(
            r#"
            let total = 0;
            let ss = ["ab", "abc", "a\u{1F600}b", ""];
            for (let i = 0; i < 4; i++) total += ss[i].length * 10;
            total
            "#
        ),
        (2 + 3 + 4 + 0) * 10
    );
}

#[test]
fn string_index_and_methods_are_not_regressed() {
    // The lane only answers "length"; every other string key keeps the
    // original observable algorithm.
    assert_eq!(js_str(r#"let s="hello"; s[0]"#), "h");
    assert_eq!(js_str(r#"let s="hello"; s[4]"#), "o");
    assert!(matches!(js(r#"let s="hello"; s[5]"#), Value::Undefined));
    // String-keyed index spelling (canonicalized by the dispatcher).
    assert_eq!(js_str(r#"let s="hello"; s["0"]"#), "h");
    assert_eq!(js_str(r#"let s="hello"; s["4"]"#), "o");
    // Methods still bind.
    assert_eq!(js_str(r#"let s="hello"; s.toUpperCase()"#), "HELLO");
    assert_eq!(js_str(r#"let s="hello"; s.charAt(1)"#), "e");
    // @@iterator still resolves.
    assert_eq!(
        js_str(r#"let s="ab"; let out=""; for (const c of s) out += c; out"#),
        "ab"
    );
}

#[test]
fn string_length_on_a_utf16_string_value() {
    // A string that cannot be represented as UTF-8 becomes Utf16String; its
    // length arm is the units length (the fast lane only covers String, so
    // this proves the generic arm is still exact for the exotic value).
    assert_eq!(js_int(r#"let s="\uD800\uD800"; s.length"#), 2);
}

// ---------------------------------------------------------------------------
// 2. own-property load / store fast lanes
// ---------------------------------------------------------------------------

#[test]
fn own_load_existing_slot_is_exact() {
    let mut vm = Interpreter::new();
    let o = fresh(&mut vm);
    set(&mut vm, o, "alpha", Value::Int(1));
    set(&mut vm, o, "beta", Value::Int(2));
    assert!(matches!(get(&mut vm, o, "alpha"), Value::Int(1)));
    assert!(matches!(get(&mut vm, o, "beta"), Value::Int(2)));
    // Overwrite in place (same slot, no transition).
    set(&mut vm, o, "alpha", Value::Int(10));
    assert!(matches!(get(&mut vm, o, "alpha"), Value::Int(10)));
    // A missing own key is undefined, not an error.
    assert!(matches!(get(&mut vm, o, "gamma"), Value::Undefined));
}

#[test]
fn own_store_new_field_transitions_and_shares_shapes() {
    let mut vm = Interpreter::new();
    let a = fresh(&mut vm);
    let b = fresh(&mut vm);
    set(&mut vm, a, "x", Value::Int(1));
    set(&mut vm, a, "y", Value::Int(2));
    set(&mut vm, b, "x", Value::Int(3));
    set(&mut vm, b, "y", Value::Int(4));
    // Same key sequence ⇒ same shape id ⇒ the transition IC hits.
    let sa = vm.heap.get_shape(vm.heap.get(a).shape_id).unwrap().id;
    let sb = vm.heap.get_shape(vm.heap.get(b).shape_id).unwrap().id;
    assert_eq!(sa, sb, "identical key sequences must share one shape");
    assert!(matches!(get(&mut vm, a, "y"), Value::Int(2)));
    assert!(matches!(get(&mut vm, b, "y"), Value::Int(4)));
}

#[test]
fn own_load_through_the_indexed_cache_path() {
    // A shape with more than OWN_LINEAR_SCAN_MAX (8) fields resolves through
    // the thread-local 2-way slot cache, not the linear scan.
    let mut vm = Interpreter::new();
    let o = fresh(&mut vm);
    for i in 0..12 {
        set(&mut vm, o, &format!("field{i}"), Value::Int(i));
    }
    for i in 0..12 {
        assert!(
            matches!(get(&mut vm, o, &format!("field{i}")), Value::Int(v) if v == i as i32),
            "field{i} must read back exactly"
        );
    }
    // A key longer than OWN_KEY_INLINE (23) resolves through the per-shape
    // hash index.
    let long = "k".repeat(40);
    set(&mut vm, o, &long, Value::Int(77));
    assert!(matches!(get(&mut vm, o, &long), Value::Int(77)));
}

#[test]
fn own_store_read_only_and_integrity_paths() {
    // Sloppy mode: a non-writable own property write is a silent no-op.
    assert_eq!(
        js_int(
            r#"
            let o = {};
            Object.defineProperty(o, "x", {value: 1, writable: false});
            o.x = 2;
            o.x
            "#
        ),
        1
    );
    // Strict mode: the same write throws.
    assert_eq!(
        js_str(
            r#"
            function f() {
                "use strict";
                let o = {};
                Object.defineProperty(o, "x", {value: 1, writable: false});
                try { o.x = 2; } catch (e) { return e.constructor.name; }
                return "no-throw";
            }
            f()
            "#
        ),
        "TypeError"
    );
    // Frozen: a write to an existing key is a no-op and an add is rejected,
    // both observable without throwing in sloppy mode.
    assert_eq!(
        js_int(
            r#"
            let o = Object.freeze({a: 1});
            o.a = 2; o.b = 3;
            (o.a === 1 ? 10 : 0) + (o.b === undefined ? 1 : 0)
            + (Object.isFrozen(o) ? 100 : 0)
            "#
        ),
        111
    );
}

#[test]
fn sealed_object_allows_write_blocks_add() {
    assert_eq!(
        js_int(
            r#"
            let o = Object.seal({a: 1});
            o.a = 5; o.b = 9;
            (o.a === 5 ? 10 : 0) + (o.b === undefined ? 1 : 0) + (Object.isSealed(o) ? 100 : 0)
            "#
        ),
        111
    );
}

#[test]
fn descriptors_round_trip_exactly() {
    assert_eq!(
        js_str(
            r#"
            let o = {};
            Object.defineProperty(o, "x", {value: 7, enumerable: true, writable: false, configurable: false});
            let d = Object.getOwnPropertyDescriptor(o, "x");
            [d.value, d.writable, d.enumerable, d.configurable].join(",")
            "#
        ),
        "7,false,true,false"
    );
    // Redefining a non-configurable property with an incompatible descriptor throws.
    assert_eq!(
        js_str(
            r#"
            let o = {};
            Object.defineProperty(o, "x", {value: 1, configurable: false});
            try {
                Object.defineProperty(o, "x", {value: 2});
            } catch (e) { return e.constructor.name; }
            "no-throw"
            "#
        ),
        "TypeError"
    );
}

// ---------------------------------------------------------------------------
// 3. prototype-chain walk (one resolution per hop)
// ---------------------------------------------------------------------------

#[test]
fn inherited_read_walks_the_chain() {
    let mut vm = Interpreter::new();
    let top = fresh(&mut vm);
    set(&mut vm, top, "value", Value::Int(7));
    let mid = fresh(&mut vm);
    set_proto_link(vm.heap.get_mut(mid), Some(top));
    let leaf = fresh(&mut vm);
    set_proto_link(vm.heap.get_mut(leaf), Some(mid));
    assert!(matches!(get(&mut vm, leaf, "value"), Value::Int(7)));
    // Own shadows inherited.
    set(&mut vm, leaf, "value", Value::Int(9));
    assert!(matches!(get(&mut vm, leaf, "value"), Value::Int(9)));
    // Deleting the own field re-exposes the inherited one.
    assert!(js_bool(r#"let o={a:1}; let p=Object.create(o); p.a=2; delete p.a; p.a===1"#));
}

#[test]
fn prototype_mutation_is_observed_by_the_walk() {
    // The hop's proto link is read per walk, so a mid-walk prototype swap is
    // honored (this is exactly what the hoisted read must not break).
    assert_eq!(
        js_int(
            r#"
            let a = {x: 1};
            let b = Object.create(a);
            let first = b.x;
            a.x = 99;
            let second = b.x;
            Object.setPrototypeOf(b, {x: 5});
            let third = b.x;
            first * 10000 + second * 100 + third
            "#
        ),
        19905
    );
}

#[test]
fn proto_miss_returns_undefined_and_object_prototype_methods_resolve() {
    assert!(matches!(
        js(r#"let p={x:1}; let c=Object.create(p); c.missing"#),
        Value::Undefined
    ));
    // A miss must still find Object.prototype builtins up the chain.
    assert!(js_bool(r#"let o={}; o.hasOwnProperty("nope") === false"#));
    assert!(js_bool(r#"let o={a:1}; o.hasOwnProperty("a") === true"#));
    // A null-prototype object inherits nothing.
    assert!(js_bool(r#"let o=Object.create(null); o.x === undefined"#));
}

#[test]
fn deep_chain_walk_is_exact() {
    // 8 hops: exercises the walk loop well past the first prototype.
    assert_eq!(
        js_int(
            r#"
            let o = {v: 3};
            for (let i = 0; i < 8; i++) o = Object.create(o);
            o.v
            "#
        ),
        3
    );
}

// ---------------------------------------------------------------------------
// 4. accessors, Proxy and exotic receivers keep the correct path
// ---------------------------------------------------------------------------

#[test]
fn accessors_dispatch_through_the_walk() {
    assert_eq!(js_int(r#"let o={_v:5, get v(){return this._v*2}}; o.v"#), 10);
    assert_eq!(
        js_int(
            r#"
            let o = {_v: 0, set v(x) { this._v = x + 1; }, get v() { return this._v; }};
            o.v = 10;
            o.v
            "#
        ),
        11
    );
    // An inherited accessor runs with the receiver as `this`.
    assert_eq!(
        js_int(
            r#"
            let proto = {get g() { return 42; }};
            let o = Object.create(proto);
            o.g
            "#
        ),
        42
    );
    // A throwing getter propagates.
    assert_eq!(
        js_str(
            r#"
            let o = {};
            Object.defineProperty(o, "b", {get() { throw new TypeError("g"); }, configurable: true});
            try { o.b; } catch (e) { return e.constructor.name; }
            "no-throw"
            "#
        ),
        "TypeError"
    );
}

#[test]
fn proxy_get_and_set_are_not_short_circuited() {
    assert_eq!(
        js_str(r#"let p=new Proxy({},{get(t,k){return "p:"+k}}); p.foo"#),
        "p:foo"
    );
    assert_eq!(
        js_str(
            r#"
            let log = [];
            let p = new Proxy({}, {set(t, k, v) { log.push(k + "=" + v); return true; }});
            p.a = 1; p.b = 2;
            log.join(",")
            "#
        ),
        "a=1,b=2"
    );
    assert!(js_bool(r#"let p=new Proxy({},{has(t,k){return k==="yes"}}); ("yes" in p) && !("no" in p)"#));
}

#[test]
fn string_exotic_wrapper_properties() {
    // A String wrapper object is a string exotic: own "length" and indices,
    // read-only.
    assert_eq!(js_int(r#"let w=new String("abc"); w.length"#), 3);
    assert_eq!(js_str(r#"let w=new String("abc"); w[0]"#), "a");
    assert_eq!(js_str(r#"let w=new String("abc"); w[2]"#), "c");
    // Writing an own string-exotic property is rejected in strict mode.
    assert_eq!(
        js_str(
            r#"
            function f() {
                "use strict";
                let w = new String("abc");
                try { w[0] = "z"; } catch (e) { return e.constructor.name; }
                return "no-throw";
            }
            f()
            "#
        ),
        "TypeError"
    );
    // The wrapper still inherits String.prototype methods.
    assert_eq!(js_str(r#"let w=new String("abc"); w.toUpperCase()"#), "ABC");
}

#[test]
fn typed_array_properties() {
    assert_eq!(
        js_int(
            r#"
            let t = new Float64Array(4);
            t[0] = 1.5; t[3] = 2.5;
            (t[0] === 1.5 ? 1 : 0) * 10 + (t[3] === 2.5 ? 1 : 0)
            "#
        ),
        11
    );
    assert_eq!(js_int(r#"new Float64Array(4).byteLength"#), 32);
    assert_eq!(js_int(r#"new Float64Array(4).BYTES_PER_ELEMENT"#), 8);
    // An out-of-bounds read is undefined; a named property write works.
    assert!(js_bool(r#"let t=new Float64Array(2); t[5] === undefined"#));
    assert!(js_bool(r#"let t=new Float64Array(2); t.foo = 7; t.foo === 7"#));
}

#[test]
fn arguments_object_properties() {
    assert_eq!(
        js_str(
            r#"
            function f() { return arguments.length + "," + arguments[0] + "," + arguments[1]; }
            f(10, 20)
            "#
        ),
        "2,10,20"
    );
    // Mapped arguments: a write through `arguments` is visible in the parameter.
    assert_eq!(
        js_int(
            r#"
            function f(a) { arguments[0] = 99; return a; }
            f(1)
            "#
        ),
        99
    );
}

#[test]
fn class_heritage_and_super_property() {
    assert_eq!(
        js_str(
            r#"
            class A { greet() { return "A"; } }
            class B extends A {}
            new B().greet()
            "#
        ),
        "A"
    );
    // `super.x` reads through the home object's prototype: the hop's class
    // «super» slot must resolve exactly.
    assert_eq!(
        js_int(
            r#"
            class A { get x() { return 7; } }
            class B extends A { get x() { return super.x + 1; } }
            new B().x
            "#
        ),
        8
    );
    // A static member on the superclass is reachable through the class link.
    assert_eq!(
        js_int(
            r#"
            class A { static s = 5; }
            class B extends A {}
            B.s
            "#
        ),
        5
    );
}

// ---------------------------------------------------------------------------
// 5. key spellings and exotic key kinds
// ---------------------------------------------------------------------------

#[test]
fn numeric_and_symbol_keys() {
    // Numeric string keys on an ordinary object are own named properties.
    assert!(js_bool(r#"let o={}; o[0]="a"; o[1]="b"; o[0]==="a" && o[1]==="b""#));
    assert_eq!(
        js_str(r#"let o={}; o[0]="a"; o[1]="b"; Object.keys(o).join("|")"#),
        "0|1"
    );
    // Symbol keys never collide with string keys.
    assert!(js_bool(r#"let s=Symbol("k"); let o={}; o[s]=5; o[s]===5 && o["s"]===undefined"#));
}

#[test]
fn array_named_and_index_properties() {
    assert!(js_bool(r#"let a=[1,2,3]; a.foo=9; a.foo===9 && a.length===3"#));
    // The string-keyed index spelling reads the backing store.
    assert!(js_bool(r#"let a=[1,2,3]; a["1"]===2"#));
    // Setting length truncates.
    assert!(js_bool(r#"let a=[1,2,3,4,5]; a.length=2; a.length===2 && a[3]===undefined"#));
    // A hole reads as undefined and is not `in`.
    assert!(js_bool(r#"let a=[1,,3]; a[1]===undefined && !(1 in a)"#));
    // Array.prototype methods resolve through the walk.
    assert_eq!(js_str(r#"let a=[1,2]; a.join("-")"#), "1-2");
}

#[test]
fn shadowing_across_the_chain() {
    assert!(js_bool(r#"let o={a:1}; let p=Object.create(o); p.a=2; p.a===2 && o.a===1"#));
}

#[test]
fn getter_on_prototype_then_data_overwrite() {
    // An accessor own property replaced by a data property (and vice versa)
    // must be observed by later reads through the chain.
    assert_eq!(
        js_int(
            r#"
            let o = {get v() { return 1; }};
            let c = Object.create(o);
            let first = c.v;
            delete o.v;
            o.v = 2;
            let second = c.v;
            first * 10 + second
            "#
        ),
        12
    );
}

#[test]
fn define_many_properties_then_read() {
    assert!(js_bool(
        r#"
        let o = {};
        Object.defineProperties(o, {
            a: {value: 1, enumerable: true},
            b: {value: 2, enumerable: true}
        });
        o.a === 1 && o.b === 2 && Object.keys(o).join("") === "ab"
        "#
    ));
}

#[test]
fn in_operator_and_for_in_order() {
    assert!(js_bool(r#"let o={a:1}; let p=Object.create(o); ("a" in p) && !("b" in p) && ("toString" in p)"#));
    assert_eq!(
        js_str(
            r#"
            let o = {a: 1, b: 2};
            let p = Object.create(o);
            p.c = 3;
            let k = [];
            for (let x in p) k.push(x);
            k.sort().join(",")
            "#
        ),
        "a,b,c"
    );
}

// ---------------------------------------------------------------------------
// 6. direct fast-lane probes (the exact functions this file owns)
// ---------------------------------------------------------------------------

#[test]
fn fast_own_load_name_declines_exotic_and_marker_keys() {
    // The own-data fast lane (reached through `vm_get_prop`) must decline
    // private-marker keys and missing keys, and answer ordinary own fields.
    let mut vm = Interpreter::new();
    let o = fresh(&mut vm);
    set(&mut vm, o, "a", Value::Int(1));
    // A private key is never resolved as an own field: the brand check fails
    // with a TypeError instead of a wrong value.
    let err = vm
        .vm_get_prop(Value::Object(o), Value::String("«priv»#secret".into()))
        .expect_err("private key must not resolve as an own field");
    assert!(
        err.contains("TypeError") && err.contains("private"),
        "expected a private-brand TypeError, got: {err}"
    );
    // An ordinary own key answers directly.
    assert!(matches!(get(&mut vm, o, "a"), Value::Int(1)));
    // A missing key is undefined, not an error.
    assert!(matches!(get(&mut vm, o, "zzz"), Value::Undefined));
}

#[test]
fn set_prop_object_folds_receiver_predicates_without_losing_them() {
    // A plain object store is unaffected by the folded module-namespace /
    // string-exotic predicates (both answered from the walk's single borrow).
    let mut vm = Interpreter::new();
    let o = fresh(&mut vm);
    set(&mut vm, o, "k", Value::Int(1));
    set(&mut vm, o, "k", Value::Int(2));
    assert!(matches!(get(&mut vm, o, "k"), Value::Int(2)));

    // A String wrapper (a string exotic: «prim» first field holding the
    // primitive) must still reject an own-index write — the folded predicate
    // did not swallow the exotic path. In sloppy mode the rejection is
    // `Ok(false)`; in strict mode it is a TypeError.
    let wrapper_shape = vm.heap.create_shape(
        "StringObj".into(),
        vec!["«prim»".into()],
        vec![jx_ir::vm::helpers::dynamic_field_type()],
        0,
        jx_ir::ir::types::ElemKind::PackedObject,
    );
    let w = vm.heap.allocate(wrapper_shape, 1);
    vm.heap.get_mut(w).fields[0] = Value::String("abc".into());
    let rejected = match vm.vm_set_prop(Value::Object(w), Value::Int(0), Value::String("z".into())) {
        Ok(false) => true,
        Ok(true) => false,
        Err(e) => {
            assert!(e.contains("read-only"), "unexpected error: {e}");
            true
        }
    };
    assert!(rejected, "string-exotic own write must be rejected");
    // The wrapper's own index still reads the original primitive.
    assert!(matches!(get(&mut vm, w, "0"), Value::String(s) if s == "a"));
    // `length` is a non-enumerable own data property of the exotic.
    assert!(matches!(get(&mut vm, w, "length"), Value::Number(n) if n == 3.0));
}

#[test]
fn get_prop_object_hop_reads_proto_link_from_one_borrow() {
    // Build a 3-hop chain and read through it many times: the hoisted proto
    // link must answer identically on every read (no stale-link drift).
    let mut vm = Interpreter::new();
    let top = fresh(&mut vm);
    set(&mut vm, top, "v", Value::Int(3));
    let mid = fresh(&mut vm);
    set_proto_link(vm.heap.get_mut(mid), Some(top));
    let leaf = fresh(&mut vm);
    set_proto_link(vm.heap.get_mut(leaf), Some(mid));
    for _ in 0..50 {
        assert!(matches!(get(&mut vm, leaf, "v"), Value::Int(3)));
    }
    // Mutating the middle link is observed on the next read.
    let other = fresh(&mut vm);
    set(&mut vm, other, "v", Value::Int(4));
    set_proto_link(vm.heap.get_mut(leaf), Some(other));
    assert!(matches!(get(&mut vm, leaf, "v"), Value::Int(4)));
}

// ---------------------------------------------------------------------------
// 7. GC safety: cached facts survive a moving collection
// ---------------------------------------------------------------------------

#[test]
fn property_fast_lanes_survive_a_moving_collection() {
    // The fast lanes cache only (heap owner, shape id, slot) — never a raw
    // address — so a collection that relocates objects cannot stale them.
    let mut vm = Interpreter::new();
    let o = fresh(&mut vm);
    for i in 0..10 {
        set(&mut vm, o, &format!("f{i}"), Value::Int(i));
    }
    // Churn the heap so the collector runs and relocates.
    for _ in 0..200 {
        let junk = fresh(&mut vm);
        set(&mut vm, junk, "pad", Value::Int(1));
    }
    for i in 0..10 {
        assert!(
            matches!(get(&mut vm, o, &format!("f{i}")), Value::Int(v) if v == i as i32),
            "field{i} must survive collection"
        );
    }
    // A store after collection still lands in the right slot.
    set(&mut vm, o, "f3", Value::Int(33));
    assert!(matches!(get(&mut vm, o, "f3"), Value::Int(33)));
}