//! Regression coverage for guarded property and lexical dispatch.
use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

fn check(source: &str) {
    match run_source(source) {
        Ok(Value::Bool(true)) => {}
        other => panic!("expected true, got {other:?}\n{source}"),
    }
}

#[test]
fn warmed_store_observes_descriptor_changes() {
    check(r#"(function () {
        var o = {x: 0}, seen = 0;
        function put(v) { o.x = v; }
        for (var i = 0; i < 20; ++i) put(i);
        Object.defineProperty(o, "x", {get: function () { return 42; },
            set: function (v) { seen = v; }, configurable: true});
        put(17);
        return seen === 17 && o.x === 42;
    })()"#);
}

#[test]
fn warmed_read_observes_prototype_and_proxy() {
    check(r#"(function () {
        var proto = {x: 4}, o = Object.create(proto);
        o.x = 1;
        function read(v) { return v.x; }
        for (var i = 0; i < 20; ++i) read(o);
        delete o.x;
        Object.defineProperty(proto, "x", {get: function () { return 7; }, configurable: true});
        var count = 0, proxy = new Proxy(o, {get: function (t, k) { count++; return 9; }});
        return read(o) === 7 && read(proxy) === 9 && count === 1;
    })()"#);
}

#[test]
fn named_array_properties_remain_distinct() {
    check(r#"(function () {
        var a = [1, 2];
        function put(v) { a.label = v; }
        for (var i = 0; i < 20; ++i) put(i);
        Object.defineProperty(a, "label", {value: 31, writable: false, configurable: true});
        put(99);
        return a.label === 31 && a.length === 2 && a[1] === 2;
    })()"#);
}

#[test]
fn long_constant_keys_do_not_alias() {
    check(r#"(function () {
        var o = {"prop-9lblb5-1m3ikvm": 1, "prop-qp88i3-1x056ba": 2};
        function read() { return o["prop-9lblb5-1m3ikvm"] + o["prop-qp88i3-1x056ba"]; }
        function write(v) { o["prop-9lblb5-1m3ikvm"] = v; }
        for (var i = 0; i < 20; ++i) { write(i); read(); }
        return read() === 21;
    })()"#);
}

#[test]
fn captured_lexical_reads_and_tdz() {
    check(r#"(function () {
        let x = 3;
        function read() { return x; }
        var sum = 0;
        for (var i = 0; i < 20; ++i) { x = i; sum += read(); }
        var tdz = false;
        try { (function () { return y; let y; })(); }
        catch (e) { tdz = e.name === "ReferenceError"; }
        return sum === 190 && tdz;
    })()"#);
}

#[test]
fn string_prototype_override_is_observable() {
    check(r#"(function () {
        var original = String.prototype.charAt;
        try {
            function read(s) { return s.charAt(0); }
            for (var i = 0; i < 20; ++i) read("abc");
            String.prototype.charAt = function () { return "override"; };
            return read("abc") === "override";
        } finally { String.prototype.charAt = original; }
    })()"#);
}


#[test]
fn inline_cache_rejects_sentinels_and_hash_collisions() {
    use jx_ir::ic::vm_ic::{InlineCacheSlot, OwnDataSiteEntry};
    let a = "prop-9lblb5-1m3ikvm";
    let b = "prop-qp88i3-1x056ba";
    let mut site = InlineCacheSlot::new();
    assert!(!site.learn(OwnDataSiteEntry::EMPTY));
    assert!(!site.learn_for_key(OwnDataSiteEntry::EMPTY, ""));
    assert!(site.learn_for_key(OwnDataSiteEntry::new(1, 7, 2, a), a));
    assert!(site.lookup(0, 0, "").is_none());
    assert!(site.lookup(1, 7, b).is_none());
    assert!(site.learn_for_key(OwnDataSiteEntry::new(1, 8, 3, a), a));
    assert!(site.lookup(0, 0, "").is_none());
    assert!(site.lookup(1, 8, b).is_none());
    assert!(site.learn_for_key(OwnDataSiteEntry::new(1, 7, 4, b), b));
    assert!(site.lookup(1, 7, a).is_none());
    assert_eq!(site.lookup(1, 7, b).map(|e| e.slot), Some(4));
}
