// JX-VM Tier-0 builtin-call dispatch — semantic regression tests for the
// per-shape classification memo in `src/vm/ops_classes.rs`
// (`cached_shape_class` / `SHAPE_CLASS_CACHE`).
//
// The generic builtin-method / inherited-property walk
// (`vm_get_until_proxy_prechecked` → `get_prop_or_accessor_walk`) classifies
// every prototype hop's shape (module namespace, String exotic, DataView /
// typed-array view, ordinary, array) on every property read. That
// classification is a pure function of the immutable (heap owner, shape id)
// pair, so it is memoized in a direct-mapped thread-local table. These tests
// pin the EXACT observable behaviour across every classified shape class and
// every builtin-call receiver/this-arg rule, so a stale, colliding or
// wrongly-keyed cache entry fails loudly rather than silently mis-resolving a
// property.
//
// Every case runs through `run_source` (the real bytecode VM path) and returns
// one string compared exactly. Expectations were captured from node v22; the
// same cases are byte-identical on the pre-change binary, so a failure means
// THIS change drifted.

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

// ── Object.prototype builtins: receiver substitution (this-arg) rules ────────

#[test]
fn object_proto_builtins_this_arg() {
    assert_eq!(
        s(r#"
        var obj = { a: 1, b: 2 };
        var out = "";
        out += obj.hasOwnProperty("a") + "," + obj.hasOwnProperty("zzz") + "," + obj.propertyIsEnumerable("b");
        out += "," + Object.prototype.hasOwnProperty.call(obj, "a");
        out += "," + obj.toString() + "," + (obj.valueOf() === obj);
        return out;
    "#),
        "true,false,true,true,[object Object],true"
    );
}

// ── Array method resolution + receiver substitution ──────────────────────────

#[test]
fn array_method_resolution() {
    assert_eq!(
        s(r#"
        var arr = [10, 20, 30, 40];
        var out = "";
        out += arr.map(function (x) { return x + 1; }) + "," + arr.filter(function (x) { return x > 20; });
        out += "," + arr.indexOf(30) + "," + arr.includes(99) + "," + arr.reduce(function (a, b) { return a + b; }, 0);
        out += "," + arr.slice(1, 3) + "," + arr.join("-") + "," + [3, 1, 2].sort().join(",");
        return out;
    "#),
        "11,21,31,41,30,40,2,false,100,20,30,10-20-30-40,1,2,3"
    );
}

// ── An own override on the receiver MUST win over the builtin (the walk must
//    find the own slot before the synthesized builtin), and deleting it must
//    restore the builtin. A shape-class memo must not skip the own-slot scan.

#[test]
fn overridden_proto_method_falls_back_to_override() {
    assert_eq!(
        s(r#"
        var ov = [1, 2, 3];
        ov.indexOf = function (x) { return 777; };
        var a = ov.indexOf(2);
        var ov2 = { x: 1 };
        ov2.hasOwnProperty = function () { return "own"; };
        var b = ov2.hasOwnProperty("x");
        delete ov2.hasOwnProperty;
        var c = ov2.hasOwnProperty("x");
        return a + "," + b + "," + c;
    "#),
        "777,own,true"
    );
}

// ── String wrapper object (string_exotic shape classification) ──────────────

#[test]
fn string_wrapper_exotic_shape() {
    assert_eq!(
        s(r#"
        var sw = new String("hello");
        var out = "";
        out += sw.length + "," + sw.charAt(1) + "," + sw[0] + "," + sw.indexOf("ll") + "," + sw.toUpperCase() + "," + sw.slice(1, 3);
        return out;
    "#),
        "5,e,h,2,HELLO,el"
    );
}

// ── Primitive string builtins ───────────────────────────────────────────────

#[test]
fn primitive_string_builtins() {
    assert_eq!(
        s(r#"
        var ps = "the quick brown fox";
        var out = "";
        out += ps.charAt(4) + "," + ps.indexOf("brown") + "," + ps.split(" ").length + "," + ps.slice(0, 3) + "," + ps.replace("fox", "cat");
        return out;
    "#),
        "q,10,4,the,the quick brown cat"
    );
}

// ── Typed arrays (typed_array / is_view classification) ─────────────────────

#[test]
fn typed_array_dispatch() {
    assert_eq!(
        s(r#"
        var u8 = new Uint8Array([1, 2, 3, 4]);
        var out = "";
        out += u8.length + "," + u8[2] + "," + u8.indexOf(3) + "," + Array.prototype.slice.call(u8).join(",");
        var f64 = new Float64Array(3); f64[0] = 1.5; f64[1] = 2.5;
        out += "," + (f64[0] + f64[1]) + "," + (u8.buffer instanceof ArrayBuffer);
        return out;
    "#),
        "4,3,2,1,2,3,4,4,true"
    );
}

// ── DataView (is_view classification) ──────────────────────────────────────

#[test]
fn dataview_view_class() {
    assert_eq!(
        s(r#"
        var dv = new DataView(new ArrayBuffer(8));
        dv.setFloat64(0, 3.14);
        var a = dv.getFloat64(0);
        dv.setUint8(0, 255);
        var b = dv.getUint8(0);
        return a + "," + b;
    "#),
        "3.14,255"
    );
}

// ── Proxy receiver: the walk must hand off to the trap, never classify the
//    proxy target's shape as the receiver's shape.

#[test]
fn proxy_receiver_trap() {
    assert_eq!(
        s(r#"
        var px = new Proxy({}, { get: function (t, k) { return k === "magic" ? 42 : t[k]; } });
        var px2 = new Proxy({ a: 1 }, {});
        return px.magic + "," + px2.a;
    "#),
        "42,1"
    );
}

// ── Symbol.toPrimitive hint ordering (number / string / default) ────────────

#[test]
fn symbol_to_primitive_ordering() {
    assert_eq!(
        s(r#"
        var prim = { [Symbol.toPrimitive]: function (hint) { return hint === "number" ? 42 : (hint === "string" ? "S" : "def"); } };
        return (+prim) + "," + (`${prim}`) + "," + (prim + "");
    "#),
        "42,S,def"
    );
}

// ── Math builtins (no receiver walk) ────────────────────────────────────────

#[test]
fn math_builtins() {
    assert_eq!(
        s(r#"
        return Math.floor(3.7) + "," + Math.max(1, 5, 3) + "," + Math.abs(-9);
    "#),
        "3,5,9"
    );
}

// ── The direct target of the change: interleave property reads across EVERY
//    classified shape class in a hot loop. Each iteration re-classifies the
//    same five shapes through the memo; a stale, colliding or wrongly-guarded
//    entry would mis-resolve one class and drift the checksum. The loop makes
//    any single mis-resolution compound, so the exact sum 5001 pins the memo.

#[test]
fn shape_class_memo_is_stable_across_all_classes() {
    assert_eq!(
        s(r#"
        var u8 = new Uint8Array([9, 8, 7]);
        var dv = new DataView(new ArrayBuffer(8)); dv.setUint8(0, 5);
        var sw = new String("abc");
        var o = { p: 1, q: 2 };
        var arr = [4, 5, 6];
        var acc = 0;
        for (var i = 0; i < 200; i++) {
            acc += u8[i % 3];
            acc += dv.getUint8(0);
            acc += sw.length;
            acc += o.p + o.q;
            acc += arr[1];
            acc += o.hasOwnProperty("p") ? 1 : 0;
        }
        return String(acc);
    "#),
        "5001"
    );
}

// ── A freshly-created shape (never seen by the memo) must classify correctly
//    on its FIRST read (the miss path recomputes from the live heap), and a
//    later read of the same shape must agree (the hit path).

#[test]
fn fresh_shape_miss_then_hit_agree() {
    assert_eq!(
        s(r#"
        function Box(n) { this.n = n; }
        var b = new Box(7);
        var first = b.n;
        var u8 = new Uint8Array([1, 2]); var ta1 = u8[0];
        var u8b = new Uint8Array([3, 4]); var ta2 = u8b[1];
        return first + "," + ta1 + "," + ta2 + "," + b.n;
    "#),
        "7,1,4,7"
    );
}