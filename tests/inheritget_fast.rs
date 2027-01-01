// JX-VM inherited-property read — semantic regression tests for the
// inherited-load verdict cache in `src/vm/ops_classes.rs`
// (`INHERIT_CACHE` / `inherit_cache_lookup` / `inherit_cache_store`).
//
// The generic builtin-method / inherited-property walk
// (`vm_get_until_proxy_prechecked` → `get_prop_or_accessor_walk`) re-proved
// every prototype hop on every read: header, shape, shape class, own-data slot
// cache, special-slot cache and the synthesized-builtin table. The verdict
// cache stores the *shape* of a completed walk (the exact per-hop shape ids
// plus the holder's own-data slot, or a proven chain miss) and re-verifies it
// against the LIVE heap on every reuse.
//
// These tests pin the exact observable behaviour of every case the cache must
// either serve or refuse: inherited data, prototype getters/setters with the
// right `this`, descriptor flags, a Proxy anywhere in the chain, frozen
// prototypes, prototype replacement/addition/deletion *mid-loop*, shadowing,
// polymorphic receivers, string-exotic and typed-array hops, a terminal miss,
// `in` / `hasOwnProperty`, and two interpreters back to back (the cache is
// thread-local, so a warm entry from one heap must never answer for another).
//
// Every expectation below was captured from node v22.24 AND from the
// pre-change jx binary on the same source, so a mismatch here means THIS
// change drifted, not that the engine was already wrong.

use jx_ir::runtime::value::Value;

fn run(src: &str) -> Value {
    jx_ir::vm::source::run_source(src).expect("vm run failed")
}

fn s(src: &str) -> String {
    match run(src) {
        Value::String(s) => s.to_string(),
        Value::Utf16String(u) => String::from_utf16_lossy(&u),
        other => format!("{other:?}"),
    }
}

// ── inherited data: the cached verdict must read the LIVE holder ─────────────

#[test]
fn inherited_data_load_reads_the_live_holder_value() {
    assert_eq!(
        s(r#"
        var holder = { x: 1 };
        var a = Object.create(holder); var b = Object.create(a); var c = Object.create(b);
        var out = "";
        for (var i = 0; i < 4; i++) out += c.x;
        holder.x = 2;
        for (var i = 0; i < 4; i++) out += c.x;
        return out;
    "#),
        "11112222"
    );
}

#[test]
fn inherited_own_shadowing_midloop_is_observed() {
    assert_eq!(
        s(r#"
        var holder = { x: "proto" };
        var leaf = Object.create(Object.create(holder));
        var out = "";
        for (var i = 0; i < 2; i++) out += leaf.x;
        leaf.x = "own";
        for (var i = 0; i < 2; i++) out += leaf.x;
        delete leaf.x;
        for (var i = 0; i < 2; i++) out += leaf.x;
        return out;
    "#),
        "protoprotoownownprotoproto"
    );
}

#[test]
fn polymorphic_receivers_stay_exact() {
    assert_eq!(
        s(r#"
        var proto = { p: 3 };
        var a = Object.create(Object.create(proto));
        var b = Object.create(Object.create(proto));
        a.only = 1;
        var out = "";
        for (var i = 0; i < 3; i++) out += a.p + ":" + b.p + ",";
        return out;
    "#),
        "3:3,3:3,3:3,"
    );
}

// ── prototype MUTATION: replacement, addition, deletion, accessor install ───

#[test]
fn prototype_replacement_midloop_is_observed() {
    assert_eq!(
        s(r#"
        var p1 = { x: "A" }; var p2 = { x: "B" };
        var mid = Object.create(p1); var top = Object.create(mid);
        var out = "";
        for (var i = 0; i < 3; i++) out += top.x;
        mid.__proto__ = p2;
        for (var i = 0; i < 3; i++) out += top.x;
        return out;
    "#),
        "AAABBB"
    );
}

#[test]
fn prototype_add_and_delete_midloop_is_observed() {
    assert_eq!(
        s(r#"
        var holder = {};
        var leaf = Object.create(Object.create(Object.create(holder)));
        var out = "";
        for (var i = 0; i < 2; i++) out += String(leaf.k) + ",";
        holder.k = 9;
        for (var i = 0; i < 2; i++) out += String(leaf.k) + ",";
        delete holder.k;
        for (var i = 0; i < 2; i++) out += String(leaf.k) + ",";
        return out;
    "#),
        "undefined,undefined,9,9,undefined,undefined,"
    );
}

#[test]
fn accessor_installed_on_the_prototype_midloop_is_observed() {
    assert_eq!(
        s(r#"
        var holder = { x: 1 };
        var leaf = Object.create(Object.create(holder));
        var out = "";
        for (var i = 0; i < 2; i++) out += leaf.x;
        Object.defineProperty(holder, "x", { get: function () { return this === leaf ? "acc" : "other"; } });
        for (var i = 0; i < 2; i++) out += leaf.x;
        return out;
    "#),
        "11accacc"
    );
}

#[test]
fn object_create_null_chain_is_observed() {
    assert_eq!(
        s(r#"
        var holder = { x: 7 };
        var leaf = Object.create(holder);
        holder.__proto__ = null;
        var out = "";
        for (var i = 0; i < 3; i++) out += leaf.x + ":" + String(leaf.nope) + ",";
        return out;
    "#),
        "7:undefined,7:undefined,7:undefined,"
    );
}

// ── accessors inherited through the chain (never served from the cache) ─────

#[test]
fn inherited_getter_receives_the_receiver_as_this() {
    assert_eq!(
        s(r#"
        var proto = { get who() { return "g:" + this.tag; } };
        var leaf = Object.create(Object.create(proto));
        leaf.tag = "L";
        var out = "";
        for (var i = 0; i < 3; i++) out += leaf.who + ",";
        var leaf2 = Object.create(Object.create(proto));
        leaf2.tag = "M";
        for (var i = 0; i < 3; i++) out += leaf2.who + ",";
        return out;
    "#),
        "g:L,g:L,g:L,g:M,g:M,g:M,"
    );
}

#[test]
fn inherited_setter_runs_with_the_receiver_as_this() {
    assert_eq!(
        s(r#"
        var log = "";
        var proto = { set v(x) { log += this.tag + "=" + x + ";"; }, get v() { return "read"; } };
        var leaf = Object.create(Object.create(proto));
        leaf.tag = "L";
        var out = "";
        for (var i = 0; i < 2; i++) { leaf.v = i; out += leaf.v + ","; }
        return log + "|" + out;
    "#),
        "L=0;L=1;|read,read,"
    );
}

#[test]
fn inherited_data_with_restrictive_descriptor_flags() {
    assert_eq!(
        s(r#"
        var proto = {};
        Object.defineProperty(proto, "h", { value: 7, writable: false, enumerable: false, configurable: false });
        var leaf = Object.create(Object.create(proto));
        var out = "";
        for (var i = 0; i < 3; i++) out += leaf.h;
        leaf.h = 8;
        out += "|" + leaf.h + "|" + Object.keys(leaf).length + "|" + leaf.hasOwnProperty("h");
        return out;
    "#),
        "777|7|0|false"
    );
}

// ── exotic hops: Proxy traps, string exotic, typed array, frozen prototypes ─

#[test]
fn proxy_in_the_prototype_chain_still_traps() {
    assert_eq!(
        s(r#"
        var hits = 0;
        var target = { x: 1 };
        var px = new Proxy(target, { get: function (t, k, r) { hits++; return 42; } });
        var leaf = Object.create(Object.create(px));
        var out = "";
        for (var i = 0; i < 3; i++) out += leaf.x + ",";
        return out + "|" + hits;
    "#),
        "42,42,42,|3"
    );
}

#[test]
fn string_exotic_hop_stays_exact() {
    assert_eq!(
        s(r#"
        var w = new String("ab");
        var leaf = Object.create(w);
        var out = "";
        for (var i = 0; i < 2; i++) out += leaf[0] + leaf.length + ",";
        return out;
    "#),
        "a2,a2,"
    );
}

#[test]
fn typed_array_hop_stays_exact() {
    assert_eq!(
        s(r#"
        var ta = new Uint8Array(4); ta[2] = 9;
        var leaf = Object.create(ta);
        var out = "";
        for (var i = 0; i < 2; i++) out += leaf[2] + ":";
        return out;
    "#),
        "9:9:"
    );
}

#[test]
fn frozen_prototypes_keep_answering() {
    assert_eq!(
        s(r#"
        var proto = Object.freeze({ x: 5 });
        var leaf = Object.create(Object.create(proto));
        var out = "";
        for (var i = 0; i < 3; i++) out += leaf.x;
        return out;
    "#),
        "555"
    );
    assert_eq!(
        s(r#"
        var proto = { x: 2 };
        var mid = Object.create(proto);
        var leaf = Object.freeze(Object.create(mid));
        var out = "";
        for (var i = 0; i < 3; i++) out += leaf.x;
        Object.freeze(mid); Object.freeze(proto);
        for (var i = 0; i < 3; i++) out += leaf.x;
        return out;
    "#),
        "222222"
    );
}

// ── terminal miss, `in`, `hasOwnProperty`, synthesized builtins, deep chain ─

#[test]
fn terminal_miss_in_and_hasownproperty() {
    assert_eq!(
        s(r#"
        var holder = { x: 1 };
        var leaf = Object.create(Object.create(holder));
        var out = "";
        for (var i = 0; i < 3; i++) out += String(leaf.nope) + ",";
        out += ("nope" in leaf) + "," + ("x" in leaf) + "," + leaf.hasOwnProperty("x") + "," + leaf.hasOwnProperty("nope");
        return out;
    "#),
        "undefined,undefined,undefined,false,true,false,false"
    );
}

#[test]
fn object_prototype_builtins_still_resolve_through_a_plain_chain() {
    assert_eq!(
        s(r#"
        var leaf = Object.create(Object.create(Object.create({ x: 1 })));
        var out = "";
        for (var i = 0; i < 3; i++) out += String(leaf) + "," + leaf.hasOwnProperty("x") + ",";
        return out;
    "#),
        "[object Object],false,[object Object],false,[object Object],false,"
    );
}

#[test]
fn deep_chain_and_inherited_method() {
    assert_eq!(
        s(r#"
        var root = { m: function () { return "m"; }, x: "deep" };
        var cur = root;
        for (var d = 0; d < 8; d++) cur = Object.create(cur);
        var leaf = cur;
        var out = "";
        for (var i = 0; i < 2; i++) out += leaf.x + "," + leaf.m() + ";";
        return out;
    "#),
        "deep,m;deep,m;"
    );
}

#[test]
fn inherited_method_call_uses_the_receiver_as_this() {
    assert_eq!(
        s(r#"
        var holder = { m: function () { return this.tag; } };
        var leaf = Object.create(Object.create(holder));
        leaf.tag = "T";
        var out = "";
        for (var i = 0; i < 3; i++) out += leaf.m() + ",";
        return out;
    "#),
        "T,T,T,"
    );
}

// ── explicit receivers, symbol/numeric string keys, more mid-loop mutation ──

#[test]
fn reflect_get_with_an_explicit_receiver() {
    assert_eq!(
        s(r#"
        var proto = { d: 1, get g() { return "g:" + this.tag; } };
        var leaf = Object.create(Object.create(proto));
        leaf.tag = "leaf";
        var other = { tag: "other" };
        var out = "";
        for (var i = 0; i < 3; i++) out += Reflect.get(leaf, "d") + ":" + Reflect.get(leaf, "g") + ":" + Reflect.get(leaf, "g", other) + ",";
        return out;
    "#),
        "1:g:leaf:g:other,1:g:leaf:g:other,1:g:leaf:g:other,"
    );
}

#[test]
fn symbol_and_numeric_string_keys_inherited() {
    assert_eq!(
        s(r#"
        var k = Symbol("kk");
        var holder = {};
        holder[k] = "sym";
        var leaf = Object.create(Object.create(holder));
        var out = "";
        for (var i = 0; i < 3; i++) out += leaf[k] + ",";
        return out;
    "#),
        "sym,sym,sym,"
    );
    assert_eq!(
        s(r#"
        var holder = {};
        holder["1"] = "one";
        var leaf = Object.create(Object.create(holder));
        var out = "";
        for (var i = 0; i < 2; i++) out += leaf[1] + ":" + leaf["1"] + ",";
        return out;
    "#),
        "one:one,one:one,"
    );
}

#[test]
fn set_prototype_of_midloop_and_holder_delete_midloop() {
    assert_eq!(
        s(r#"
        var p1 = { x: "A" }; var p2 = { x: "B" };
        var mid = Object.create(p1); var top = Object.create(mid);
        var out = "";
        for (var i = 0; i < 2; i++) out += top.x;
        Object.setPrototypeOf(mid, p2);
        for (var i = 0; i < 2; i++) out += top.x;
        return out;
    "#),
        "AABB"
    );
    assert_eq!(
        s(r#"
        var holder = { x: "h" };
        var mid = Object.create(holder);
        mid.y = 1;
        var top = Object.create(Object.create(mid));
        var out = "";
        for (var i = 0; i < 2; i++) out += top.x;
        delete mid.x;
        delete holder.x;
        for (var i = 0; i < 2; i++) out += String(top.x);
        return out;
    "#),
        "hhundefinedundefined"
    );
}

// ── the cache is thread-local: a warm entry must not answer for another heap ─

#[test]
fn a_warm_entry_never_answers_for_another_heap() {
    assert_eq!(
        s(r#"
        var h = { x: 1 };
        var l = Object.create(Object.create(h));
        var o = "";
        for (var i = 0; i < 4; i++) o += l.x;
        return o;
    "#),
        "1111"
    );
    // Same source shape, different heap: values, prototypes and shapes are all
    // re-interned, so the previous heap's verdict must not be reused.
    assert_eq!(
        s(r#"
        var h = { x: "z" };
        var l = Object.create(Object.create(h));
        var o = "";
        for (var i = 0; i < 4; i++) o += l.x;
        return o;
    "#),
        "zzzz"
    );
    assert_eq!(
        s(r#"
        var h = { y: 5 };
        var l = Object.create(Object.create(h));
        var o = "";
        for (var i = 0; i < 4; i++) o += String(l.x) + ",";
        return o;
    "#),
        "undefined,undefined,undefined,undefined,"
    );
}
