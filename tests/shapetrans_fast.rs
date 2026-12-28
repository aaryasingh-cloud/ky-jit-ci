//! Exactness suite for the **shape-transition PIC** on property adds.
//!
//! `src/vm/ops_objects.rs` caches only the immutable relation
//!
//!     (heap owner, parent shape id, added property name) -> child shape id
//!
//! and reuses the child shape when a repeated add meets the same parent shape
//! and the same key — which is what a constructor (`this.x = v`) does on every
//! instantiation. That cache is a pure accelerator: every hit must produce
//! byte-for-byte the shape, slot order, value and failure behaviour the
//! generic `create_shape` transition would produce, and every case the cache
//! cannot prove must fall back to it.
//!
//! Coverage, one section per hazard:
//!
//! * field ORDER and repeated adds (the slot the cache reuses must be the
//!   appended one, and `Object.keys` order must not change);
//! * a second object on the same parent shape, and a second parent shape with
//!   the same key (two different transitions must not alias);
//! * keys longer than the cache's inline buffer (never cached, still exact);
//! * array-index keys (dense index objects) vs named keys;
//! * accessors — own and inherited — must still win over an own data add;
//! * `__proto__` (an inherited accessor, never a plain field);
//! * symbol and private keys;
//! * integrity levels — `preventExtensions` / `seal` / `freeze` must still
//!   refuse or throw;
//! * non-writable inherited data;
//! * Proxy receivers (the trap must run);
//! * mapped `arguments`;
//! * the same program run twice in one process (the cache is thread-local and
//!   therefore warm on the second run — the answer must not change).

use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

/// Run `src` and require `true`. Panics with the engine's own error message
/// (and the source) when the program fails or answers anything else.
fn yes(name: &str, src: &str) {
    match run_source(src) {
        Ok(Value::Bool(true)) => {}
        Ok(other) => panic!("{name}: expected true, got {other:?}\n{src}"),
        Err(e) => panic!("{name}: engine error `{e}`\n{src}"),
    }
}

// ---------------------------------------------------------------------------
// Field order and repeated adds
// ---------------------------------------------------------------------------

#[test]
fn constructor_churn_preserves_field_order() {
    // 400 instantiations of the same constructor: the transition cache answers
    // 800 adds from one recorded (shape, key) relation per field.
    yes(
        "constructor_churn_preserves_field_order",
        r#"
        function Pt(x,y){ this.x=x; this.y=y; }
        var last=null;
        for (var i=0;i<400;i++){ last=new Pt(i,i+1); }
        var k=Object.keys(last);
        if (k.length!==2 || k[0]!=="x" || k[1]!=="y") return false;
        if (last.x!==399 || last.y!==400) return false;
        // Every instance shares the same final shape: writing an existing
        // field on one must not be visible on another.
        var a=new Pt(1,2), b=new Pt(3,4);
        a.x=9;
        return a.x===9 && b.x===3 && Object.keys(a).join(",")==="x,y";
    "#,
    );
}

#[test]
fn add_then_delete_then_add_again() {
    // delete removes the slot; the next add must append at the END, exactly as
    // the generic transition does, not reinsert at the deleted position.
    yes(
        "add_then_delete_then_add_again",
        r#"
        function build(n){
            var o={};
            for (var i=0;i<n;i++){ o["f"+i]=i; }
            return o;
        }
        var o=build(200);
        if (Object.keys(o).length!==200) return false;
        if (o.f0!==0 || o.f199!==199) return false;
        delete o.f0;
        o.again=1;
        var k=Object.keys(o);
        return k.length===200 && k[k.length-1]==="again" && o.f0===undefined;
    "#,
    );
}

#[test]
fn two_parent_shapes_same_key_do_not_alias() {
    // `{a}` + key "z" and `{b}` + key "z" are different transitions. A cache
    // keyed only on the key would hand back the wrong child shape (slot 1 of a
    // 1-field object is still slot 1, so check the NAMES, not just values).
    yes(
        "two_parent_shapes_same_key_do_not_alias",
        r#"
        var one={a:1}, two={b:2};
        for (var i=0;i<300;i++){ one.z=i; two.z=i; }
        var k1=Object.keys(one), k2=Object.keys(two);
        if (k1.join(",")!=="a,z") return false;
        if (k2.join(",")!=="b,z") return false;
        if (one.a!==1 || two.b!==2) return false;
        // A third object on the `{a}` parent shape must reuse the same
        // transition and land "z" at slot 1.
        var three={a:7};
        three.z=8;
        return three.a===7 && three.z===8 && Object.keys(three).join(",")==="a,z";
    "#,
    );
}

#[test]
fn long_keys_are_never_cached_but_still_exact() {
    // 40-byte names exceed the cache's inline key buffer, so these adds always
    // take the generic transition. They must still produce the right order.
    yes(
        "long_keys_are_never_cached_but_still_exact",
        r#"
        var name="a_very_long_property_name_that_exceeds_buffers";
        function make(v){ var o={}; o[name]=v; o.short=v+1; return o; }
        var last=null;
        for (var i=0;i<300;i++){ last=make(i); }
        var k=Object.keys(last);
        if (k.length!==2 || k[0]!==name || k[1]!=="short") return false;
        return last[name]===299 && last.short===300;
    "#,
    );
}

// ---------------------------------------------------------------------------
// Index keys vs named keys
// ---------------------------------------------------------------------------

#[test]
fn dense_index_adds_stay_in_index_order() {
    // A canonical-index key takes the dense index-object path, not the named
    // transition. Interleaving both must keep the spec's ordering (indices
    // ascending, then insertion order for the named ones).
    yes(
        "dense_index_adds_stay_in_index_order",
        r#"
        function fill(n){
            var o={};
            for (var i=0;i<n;i++){ o[i]=i*2; }
            return o;
        }
        var o=fill(300);
        if (Object.keys(o).length!==300) return false;
        if (o[0]!==0 || o[299]===undefined) return false;
        if (o["5"]!==10) return false;
        var mixed={};
        mixed.b=1; mixed[0]=2; mixed.a=3; mixed[1]=4;
        return Object.keys(mixed).join(",")==="0,1,b,a";
    "#,
    );
}

#[test]
fn index_jump_keeps_named_fields() {
    // A jump past the dense prefix stops the index path and must fall back to a
    // named transition without disturbing the existing fields.
    yes(
        "index_jump_keeps_named_fields",
        r#"
        var o={};
        o.a=1;
        for (var i=0;i<50;i++){ o[i]=i; }
        o.b=2;
        o[1000]=3;
        var k=Object.keys(o);
        if (k.length!==53) return false;
        // Integer-like keys sort first, ascending; the named ones keep
        // insertion order after them.
        if (k[50]!=="1000" || k[51]!=="a" || k[52]!=="b") return false;
        return o.a===1 && o.b===2 && o[1000]===3 && o[7]===7;
    "#,
    );
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

#[test]
fn own_accessor_still_wins_over_data_add() {
    // An own getter/setter pair must intercept the write on every iteration —
    // the transition cache must never install a data field behind it.
    yes(
        "own_accessor_still_wins_over_data_add",
        r#"
        var hits=0;
        var o={};
        Object.defineProperty(o,"v",{get:function(){return 7;},set:function(x){hits=x;},configurable:true});
        for (var i=0;i<300;i++){ o.v=i; }
        if (hits!==299) return false;
        if (o.v!==7) return false;
        // Still an accessor, no own data slot was created.
        var d=Object.getOwnPropertyDescriptor(o,"v");
        return typeof d.get==="function" && d.value===undefined;
    "#,
    );
}

#[test]
fn inherited_setter_still_wins_over_data_add() {
    // The prototype-chain walk must run before any add, so an inherited setter
    // keeps firing after the site is hot.
    yes(
        "inherited_setter_still_wins_over_data_add",
        r#"
        var seen=[];
        var proto={};
        Object.defineProperty(proto,"w",{set:function(x){seen.push(x);},configurable:true});
        function Child(){}
        Child.prototype=proto;
        for (var i=0;i<300;i++){ var c=new Child(); c.w=i; }
        if (seen.length!==300) return false;
        if (seen[0]!==0 || seen[299]!==299) return false;
        var c=new Child(); c.w=1;
        return !Object.prototype.hasOwnProperty.call(c,"w");
    "#,
    );
}

#[test]
fn inherited_non_writable_data_blocks_the_add() {
    yes(
        "inherited_non_writable_data_blocks_the_add",
        r#"
        var proto={};
        Object.defineProperty(proto,"ro",{value:1,writable:false,configurable:true,enumerable:true});
        function Child(){}
        Child.prototype=proto;
        var c=new Child();
        // Sloppy: silent no-op, no own field.
        c.ro=2;
        if (Object.prototype.hasOwnProperty.call(c,"ro")) return false;
        if (c.ro!==1) return false;
        // Strict: TypeError.
        var threw=false;
        try { (function(){ "use strict"; var d=new Child(); d.ro=3; })(); }
        catch(e){ if (e instanceof TypeError) threw=true; }
        return threw;
    "#,
    );
}

#[test]
fn proto_key_is_an_accessor_not_a_field() {
    // `__proto__` is an inherited accessor on Object.prototype. Repeated
    // assignments must keep changing the prototype and never create a data
    // field called "__proto__" — including after the object grew fields.
    yes(
        "proto_key_is_an_accessor_not_a_field",
        r#"
        function grow(n){ var o={}; for (var i=0;i<n;i++){ o["k"+i]=i; } return o; }
        var o=grow(100);
        var p={marker:1};
        for (var i=0;i<50;i++){ o.__proto__=p; }
        if (Object.getPrototypeOf(o)!==p) return false;
        if (Object.keys(o).indexOf("__proto__")>=0) return false;
        if (o.marker!==1) return false;
        if (Object.prototype.hasOwnProperty.call(o,"__proto__")) return false;
        return Object.keys(o).length===100;
    "#,
    );
}

// ---------------------------------------------------------------------------
// Symbol and private keys
// ---------------------------------------------------------------------------

#[test]
fn symbol_keys_add_once_and_are_reused() {
    yes(
        "symbol_keys_add_once_and_are_reused",
        r#"
        var s=Symbol("tag");
        function make(v){ var o={}; o[s]=v; return o; }
        var last=null;
        for (var i=0;i<300;i++){ last=make(i); }
        if (last[s]!==299) return false;
        if (Object.keys(last).length!==0) return false;
        if (Object.getOwnPropertySymbols(last).length!==1) return false;
        // Re-assigning the same symbol must overwrite, not append.
        last[s]=1;
        return Object.getOwnPropertySymbols(last).length===1 && last[s]===1;
    "#,
    );
}

#[test]
fn private_fields_keep_their_brand() {
    yes(
        "private_fields_keep_their_brand",
        r#"
        class Box {
            #v;
            constructor(v){ this.#v=v; }
            get(){ return this.#v; }
            set(v){ this.#v=v; }
        }
        var b=null;
        for (var i=0;i<300;i++){ b=new Box(i); }
        if (b.get()!==299) return false;
        b.set(5);
        if (b.get()!==5) return false;
        var other=new Box(1);
        var threw=false;
        try { Box.prototype.get.call({}); } catch(e){ if (e instanceof TypeError) threw=true; }
        return threw && Object.keys(b).length===0;
    "#,
    );
}

// ---------------------------------------------------------------------------
// Integrity levels
// ---------------------------------------------------------------------------

#[test]
fn prevent_extensions_refuses_the_add() {
    yes(
        "prevent_extensions_refuses_the_add",
        r#"
        function churn(){
            for (var i=0;i<200;i++){ var o={}; o.a=i; }
            return true;
        }
        churn();
        var o={a:1};
        Object.preventExtensions(o);
        o.b=2;                              // sloppy: silent no-op
        if (Object.prototype.hasOwnProperty.call(o,"b")) return false;
        if (o.b!==undefined) return false;
        var threw=false;
        try { (function(){ "use strict"; var d={a:1}; Object.preventExtensions(d); d.b=2; })(); }
        catch(e){ if (e instanceof TypeError) threw=true; }
        if (!threw) return false;
        // Existing writable field still writable.
        o.a=9;
        return o.a===9;
    "#,
    );
}

#[test]
fn frozen_and_sealed_objects_refuse_new_fields() {
    yes(
        "frozen_and_sealed_objects_refuse_new_fields",
        r#"
        function churn(){ for (var i=0;i<200;i++){ var o={}; o.a=i; o.b=i; } return 1; }
        churn();
        var f=Object.freeze({a:1});
        f.b=2; f.a=9;
        if (f.b!==undefined || f.a!==1) return false;
        var s=Object.seal({a:1});
        s.b=2; s.a=5;
        if (s.b!==undefined || s.a!==5) return false;
        var threw=false;
        try { (function(){ "use strict"; var d=Object.freeze({}); d.x=1; })(); }
        catch(e){ if (e instanceof TypeError) threw=true; }
        return threw;
    "#,
    );
}

// ---------------------------------------------------------------------------
// Exotic receivers
// ---------------------------------------------------------------------------

#[test]
fn proxy_trap_still_runs_for_adds() {
    yes(
        "proxy_trap_still_runs_for_adds",
        r#"
        var log=[];
        var target={};
        var p=new Proxy(target,{
            set:function(t,k,v){ log.push(k); t[k]=v; return true; }
        });
        for (var i=0;i<300;i++){ p.k=i; }
        if (log.length!==300) return false;
        if (target.k!==299) return false;
        return p.k===299;
    "#,
    );
}

#[test]
fn mapped_arguments_still_alias_parameters() {
    yes(
        "mapped_arguments_still_alias_parameters",
        r#"
        function f(a){
            for (var i=0;i<300;i++){ arguments[0]=i; }
            return a;
        }
        if (f(1)!==299) return false;
        // A non-mapped arguments object keeps its own fields.
        function g(){ "use strict"; arguments[0]=5; return arguments[0]; }
        return g(1)===5;
    "#,
    );
}

// ---------------------------------------------------------------------------
// Determinism: a warm cache must answer the same as a cold one
// ---------------------------------------------------------------------------

#[test]
fn second_run_in_the_same_process_agrees_with_the_first() {
    // The transition cache is thread-local, so the second `run_source` starts
    // with a cache warmed by the first. Both must produce identical output.
    const SRC: &str = r#"
        function Pt(x,y){ this.x=x; this.y=y; }
        var s=[];
        for (var i=0;i<200;i++){ var p=new Pt(i,i+1); s.push(p.x+p.y); }
        var o={};
        for (var i=0;i<200;i++){ o["f"+i]=i; }
        return s.join(",")+"|"+Object.keys(o).join(",");
    "#;
    let first = run_source(SRC).expect("first run");
    let second = run_source(SRC).expect("second run");
    assert_eq!(first, second, "warm shape-transition cache changed the answer");
    let Value::String(s) = first else { panic!("expected a string result, got {first:?}") };
    assert!(s.as_str().starts_with("1,3,5"), "unexpected prefix: {}", s.as_str());
    assert!(s.as_str().ends_with("f197,f198,f199"), "unexpected suffix: {}", s.as_str());
}

#[test]
fn interleaved_shapes_do_not_leak_between_objects() {
    // Two constructors whose field lists differ only in ORDER must keep their
    // own transitions; a mis-keyed cache would give one the other's slot.
    yes(
        "interleaved_shapes_do_not_leak_between_objects",
        r#"
        function AB(){ this.a=1; this.b=2; }
        function BA(){ this.b=2; this.a=1; }
        var x=null,y=null;
        for (var i=0;i<300;i++){ x=new AB(); y=new BA(); }
        if (Object.keys(x).join(",")!=="a,b") return false;
        if (Object.keys(y).join(",")!=="b,a") return false;
        if (x.a!==1 || x.b!==2 || y.a!==1 || y.b!==2) return false;
        // A third field appended to each must land at its own index.
        x.c=3; y.c=3;
        return Object.keys(x).join(",")==="a,b,c" && Object.keys(y).join(",")==="b,a,c";
    "#,
    );
}

#[test]
fn class_field_initialisers_keep_their_order() {
    yes(
        "class_field_initialisers_keep_their_order",
        r#"
        class P {
            x = 1;
            y = 2;
            constructor(z){ this.z=z; }
        }
        var last=null;
        for (var i=0;i<300;i++){ last=new P(i); }
        var k=Object.keys(last);
        if (k.join(",")!=="x,y,z") return false;
        if (last.x!==1 || last.y!==2 || last.z!==299) return false;
        // Inherited class field: the derived object keeps its own order.
        class Q extends P { w = 4; }
        var q=new Q(3);
        return Object.keys(q).join(",")==="x,y,z,w" && q.w===4;
    "#,
    );
}
