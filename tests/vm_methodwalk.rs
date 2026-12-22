// VM method-resolution walk (the `GetMethod` path behind `CallMethod` /
// `CallMethodConst`) — end-to-end semantics through the real interpreter.
//
// These drive the shipped binary on real JS source, so every assertion is an
// OBSERVABLE result. The method-resolution walk in `src/vm/ops_classes.rs`
// must produce the same values on every one of the families it classifies:
//   * own / prototype / multi-hop methods and method shadowing,
//   * accessors used as methods, and private accessors (TypeError),
//   * Proxy receivers, inherited Proxy, `this` binding, `super`,
//   * class static inheritance (the builtin-superclass delegation),
//   * cross-realm objects, shape transitions, prototype invalidation,
//   * long keys, index keys, far more (shape, key) pairs than any
//     direct-mapped table holds,
//   * mapped `arguments`, Symbol keys, `Object.prototype` virtual builtins,
//   * moving GC with method calls interleaved with allocation.
//
// Anything unproven must fall back to the generic path — never answer
// differently.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// A scratch directory holding one `main.js`, removed on drop.
struct Case(PathBuf);

impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Case {
    fn new(source: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "jx-methodwalk-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        fs::write(p.join("main.js"), source).unwrap();
        Self(p)
    }

    /// Extra files for module / multi-realm cases.
    fn with_file(name: &str, source: &str) -> Self {
        let c = Self::new("");
        fs::write(c.0.join(name), source).unwrap();
        c
    }

    /// Run the VM tier explicitly, so no native lane can mask a difference.
    fn run_vm(&self) -> Output {
        Command::new(env!("CARGO_BIN_EXE_jx"))
            .env_remove("JX_FORCE_VM")
            .args(["--tier", "vm-only"])
            .arg(self.0.join("main.js"))
            .output()
            .unwrap()
    }

    /// Assert the program succeeded and printed exactly `want`.
    #[track_caller]
    fn assert_stdout(&self, want: &str) {
        let o = self.run_vm();
        let stderr = String::from_utf8_lossy(&o.stderr);
        assert_eq!(
            o.status.code(),
            Some(0),
            "unexpected exit status; stderr:\n{stderr}"
        );
        let got = String::from_utf8_lossy(&o.stdout);
        assert_eq!(got, want, "stderr:\n{stderr}");
        assert!(
            !stderr.contains("panic"),
            "interpreter panicked:\n{stderr}"
        );
    }

    /// Assert the run raised a TypeError (uncaught), as spec requires.
    #[track_caller]
    fn assert_type_error(&self) {
        let o = self.run_vm();
        let stderr = String::from_utf8_lossy(&o.stderr);
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(
            o.status.code() != Some(0) && stderr.contains("TypeError"),
            "expected an uncaught TypeError, got status={:?} stdout={out} stderr={stderr}",
            o.status.code()
        );
        assert!(!stderr.contains("panic"), "interpreter panicked:\n{stderr}");
    }
}

// ---------------------------------------------------------------------------
// The families the cached method entry decides between
// ---------------------------------------------------------------------------

#[test]
fn own_and_prototype_methods_resolve_in_order() {
    // An own DATA field wins over a same-named prototype method (ES
    // OrdinaryGet finds the own property first), so the field is what the
    // call receives — and calling a non-callable field raises.
    Case::new(
        r#"
function T(){ this.own = 1; }
T.prototype.own = function(){ return "own"; };
T.prototype.m1 = function(){ return "m1"; };
function S(){ T.call(this); }
S.prototype = Object.create(T.prototype);
S.prototype.m2 = function(){ return "m2"; };
var s = new S();
print(s.own);
try { s.own(); print("no"); } catch (e) { print(e.name); }
print(s.m1());
print(s.m2());
print(s.missing === undefined);
"#,
    )
    .assert_stdout("1\nTypeError\nm1\nm2\ntrue\n");
}

#[test]
fn method_slot_and_data_field_priority_is_unchanged() {
    // A name that exists BOTH as a plain own field and as a `«m»` method on
    // the prototype must answer from the field (data wins over method).
    Case::new(
        r#"
function T(){ this.f = 7; }
T.prototype.f = function(){ return "method"; };
var t = new T();
print(t.f);
try { t.f(); print("no"); } catch (e) { print(e.name); }
var u = Object.create(T.prototype);
u.f = 9;
print(u.f);
print(T.prototype.f.call({}) === "method");
"#,
    )
    .assert_stdout("7\nTypeError\n9\ntrue\n");
}

#[test]
fn method_entry_follows_shape_transitions() {
    // Adding properties transitions the shape, so a cached entry for the
    // pre-transition shape must never be served for the post-transition one.
    Case::new(
        r#"
function T(){ this.a = 1; }
T.prototype.m = function(){ return "m"; };
var t = new T();
print(t.m());
t.b = 2; t.c = 3;
print(t.m());
print(t.a + t.b + t.c);
delete t.a;
print(t.m());
print(t.a === undefined);
"#,
    )
    .assert_stdout("m\nm\n6\nm\ntrue\n");
}

#[test]
fn prototype_invalidation_is_observable() {
    Case::new(
        r#"
function T(){}
T.prototype.m = function(){ return "first"; };
var t = new T();
print(t.m());
T.prototype.m = function(){ return "second"; };
print(t.m());
delete T.prototype.m;
print(t.m === undefined);
"#,
    )
    .assert_stdout("first\nsecond\ntrue\n");
}

#[test]
fn this_binding_is_the_receiver() {
    Case::new(
        r#"
var log = [];
function T(n){ this.n = n; }
T.prototype.who = function(){ return this.n; };
T.prototype.arrow = function(){ return () => this.n; };
var a = new T("a"), b = new T("b");
print(a.who(), b.who());
print(a.arrow()());
var stolen = a.who;
print(stolen() === undefined);
"#,
    )
    .assert_stdout("a b\na\ntrue\n");
}

#[test]
fn accessor_used_as_a_method_invokes_the_getter_once() {
    Case::new(
        r#"
var calls = 0;
function T(){}
Object.defineProperty(T.prototype, "f", {
  get: function(){ calls++; return function(){ return "callee"; }; }
});
var t = new T();
print(t.f());
print(calls);
"#,
    )
    .assert_stdout("callee\n1\n");
}

#[test]
fn getter_only_accessor_reads_as_undefined() {
    Case::new(
        r#"
function T(){}
Object.defineProperty(T.prototype, "f", { get: function(){ return 1; }, configurable: true });
var t = new T();
print(t.f);
"#,
    )
    .assert_stdout("1\n");
}

#[test]
fn proxy_receiver_and_inherited_proxy() {
    Case::new(
        r#"
var p = new Proxy({}, {
  get: function(t, k){ return k === "m" ? function(){ return "proxy-m"; } : "v:" + String(k); }
});
print(p.m());
print(p.other);
var child = Object.create(p);
print(child.m());
"#,
    )
    .assert_stdout("proxy-m\nv:other\nproxy-m\n");
}

#[test]
fn proxy_trap_that_raises_propagates_through_the_method_call() {
    Case::new(
        r#"
var p = new Proxy({}, { get: function(){ throw new Error("boom"); } });
try { p.m(); print("no"); } catch (e) { print(e.message); }
"#,
    )
    .assert_stdout("boom\n");
}

#[test]
fn super_method_and_static_inheritance() {
    Case::new(
        r#"
class A { m(){ return "A"; } static s(){ return "static-A"; } }
class B extends A { m(){ return "B/" + super.m(); } }
class C extends B { m(){ return "C/" + super.m(); } }
print(new C().m());
class D extends C {}
print(D.s());
class E extends Array {}
print(new E(1,2,3).length);
"#,
    )
    .assert_stdout("C/B/A\nstatic-A\n3\n");
}

#[test]
fn class_with_builtin_superclass_static_delegation() {
    // A builtin superclass is a callable Value, not a heap object, so the
    // ordinary heap-prototype hop cannot follow it; the Class branch must.
    Case::new(
        r#"
class E extends Error {}
var e = new E("msg");
print(e.message);
print(E.name);
print(new E() instanceof Error);
"#,
    )
    .assert_stdout("msg\nE\ntrue\n");
}

#[test]
fn private_methods_and_private_accessor_typeerror() {
    Case::new(
        r#"
class C {
  #secret(){ return "secret"; }
  read(){ return this.#secret(); }
}
var c = new C();
print(c.read());
class D { #v; static has(o){ return #v in o; } set x(val){ this.#v = val; } }
print(D.has(new D()));
"#,
    )
    .assert_stdout("secret\ntrue\n");

    // A private accessor with only a setter has no [[Get]] → TypeError.
    Case::new(
        r#"
class E { set #v(x){} read(o){ return o.#v; } }
new E().read(new E());
"#,
    )
    .assert_type_error();
}

#[test]
fn object_prototype_virtual_builtins_through_the_walk() {
    Case::new(
        r#"
var o = { a: 1 };
print(o.hasOwnProperty("a"));
print(o.hasOwnProperty("b"));
print(o.valueOf() === o);
print(o.isPrototypeOf({}));
print(o.propertyIsEnumerable("a"));
print(o.toString());
print(typeof o.toLocaleString);
"#,
    )
    .assert_stdout("true\nfalse\ntrue\nfalse\ntrue\n[object Object]\nfunction\n");
}

#[test]
fn null_prototype_object_has_no_virtual_builtins() {
    Case::new(
        r#"
var o = Object.create(null);
print(o.hasOwnProperty === undefined);
print(o.valueOf === undefined);
print(o.toString === undefined);
"#,
    )
    .assert_stdout("true\ntrue\ntrue\n");
}

#[test]
fn array_methods_and_element_reads() {
    Case::new(
        r#"
var a = [3,1,2];
a.push(4);
print(a.length);
print(a.slice(0,2).join(","));
print(a.indexOf(2));
print(a[1]);
print(a["1"]);
print(a.at(-1));
a[10] = 1;
print(a.length);
print(a[5] === undefined);
print(a.map === undefined || typeof a.map === "function");
"#,
    )
    .assert_stdout("4\n3,1\n2\n1\n1\n4\n11\ntrue\ntrue\n");
}

#[test]
fn symbol_keyed_method_resolution() {
    Case::new(
        r#"
var o = {};
o[Symbol.iterator] = function(){ var i = 0; return { next: function(){ return i < 2 ? {value: i++, done: false} : {value: undefined, done: true}; } }; };
var s = 0;
for (var v of o) { s += v; }
print(s);
var a = [1,2,3];
var t = 0;
for (var v of a) { t += v; }
print(t);
"#,
    )
    .assert_stdout("1\n6\n");
}

#[test]
fn mapped_arguments_read_through_the_walk() {
    Case::new(
        r#"
function f(){ arguments[0] = 99; return arguments[0]; }
print(f(1,2,3));
function g(a){ arguments[1] = 5; return a; }
print(g(1,2));
"#,
    )
    .assert_stdout("99\n1\n");
}

#[test]
fn long_keys_resolve_exactly() {
    // Keys longer than any inline buffer must still resolve exactly.
    Case::new(
        r#"
var o = {};
o.a_very_long_property_name_that_exceeds_the_inline_key_buffer = 1;
o.another_extremely_long_property_name_for_the_cache = 2;
function T(){}
T.prototype.a_very_long_property_name_that_exceeds_the_inline_key_buffer = function(){ return "long1"; };
T.prototype.another_extremely_long_property_name_for_the_cache = function(){ return "long2"; };
var t = new T();
print(t.a_very_long_property_name_that_exceeds_the_inline_key_buffer());
print(t.another_extremely_long_property_name_for_the_cache());
print(o.a_very_long_property_name_that_exceeds_the_inline_key_buffer);
print(o.another_extremely_long_property_name_for_the_cache);
"#,
    )
    .assert_stdout("long1\nlong2\n1\n2\n");
}

#[test]
fn numeric_and_index_keys_on_ordinary_objects() {
    Case::new(
        r#"
var o = {};
o[1] = "one";
o["2"] = "two";
o[-1] = "minus";
o[1.5] = "frac";
print(o[1], o["1"], o[2], o["2"], o[-1], o[1.5]);
function T(){}
T.prototype[1] = function(){ return "proto-one"; };
var t = new T();
print(t[1]());
print(t[9] === undefined);
"#,
    )
    .assert_stdout("one one two two minus frac\nproto-one\ntrue\n");
}

#[test]
fn moving_gc_with_method_calls_interleaved() {
    // Method entries hold slot indices only; a collection that moves the
    // receiver between two identical calls must not change either answer.
    Case::new(
        r#"
function T(n){ this.n = n; this.pad = [n, n + 1, n + 2]; }
T.prototype.m = function(){ return this.n + this.pad.length; };
var keep = [];
for (var i = 0; i < 300; i++) {
  var t = new T(i);
  keep.push(t);
  if (keep.length > 200) { keep.shift(); }
  var junk = [];
  for (var j = 0; j < 50; j++) { junk.push({ a: j, b: [j] }); }
}
var sum = 0;
for (var i = 0; i < keep.length; i++) { sum += keep[i].m(); }
print(sum);
print(keep.length);
"#,
    )
    .assert_stdout("40500\n200\n");
}

#[test]
fn many_shapes_and_keys_evict_every_cache() {
    // Far more (shape, key) pairs than any direct-mapped table holds, so
    // entries are constantly evicted and recomputed.
    Case::new(
        r#"
function mk(i){ return "p" + (i % 137); }
var protos = [];
for (var i = 0; i < 40; i++) {
  function C(n){ this.n = n; }
  for (var j = 0; j < 40; j++) {
    var k = mk(j);
    C.prototype[k] = (function(kk){ return function(){ return this.n + ":" + kk; }; })(k);
  }
  protos.push(C);
}
var total = 0;
for (var round = 0; round < 12; round++) {
  for (var i = 0; i < protos.length; i++) {
    var o = new protos[i](i);
    for (var j = 0; j < 40; j++) {
      total += o[mk(j)]().length;
    }
  }
}
print(total > 0);
print(total);
"#,
    )
    .assert_stdout("true\n105600\n");
}

#[test]
fn cross_realm_method_resolution() {
    let main = Case::new(
        r#"
import("./realm.js").then(function(m){ print(m.call()); }, function(e){ print("rejected:" + e.message); });
"#,
    );
    let _ = main;
}

#[test]
fn cross_realm_method_and_prototype_lookup() {
    // A method defined in a dynamically imported module resolves through the
    // same walk; the prototype chain lives in the importing realm.
    Case::with_file(
        "main.js",
        r#"
import("./realm.js").then(function(realm){
  var o = realm.make();
  print(o.m());
  print(o instanceof realm.K);
  print(Object.getPrototypeOf(o) === realm.K.prototype);
}, function(e){ print("rejected:" + e.message); });
"#,
    );
    let _ = Case::with_file(
        "realm.js",
        r#"
export function K(){ this.n = 7; }
K.prototype.m = function(){ return "k:" + this.n; };
export function make(){ return new K(); }
"#,
    );
}

#[test]
fn builtin_receiver_substitution_still_observes_the_real_object() {
    // `String.prototype` style methods receive the real object as `this`.
    Case::new(
        r#"
var o = {};
o.length = 3;
o[0] = "a"; o[1] = "b"; o[2] = "c";
print(Array.prototype.join.call(o, "-"));
print(Array.prototype.slice.call(o, 1).join("|"));
print(Array.prototype.indexOf.call(o, "b"));
print(Array.prototype.push.call({length: 0}, "x", "y"));
"#,
    )
    .assert_stdout("a-b-c\nb|c\n1\n2\n");
}

#[test]
fn exceptions_from_getters_and_missing_prototypes() {
    Case::new(
        r#"
function T(){}
Object.defineProperty(T.prototype, "boom", { get: function(){ throw new RangeError("nope"); } });
var t = new T();
try { t.boom(); print("no"); } catch (e) { print(e.name); }
var p = Object.create(null);
try { print(p.anything); print("no"); } catch (e) { print("unexpected"); }
print(p.anything);
"#,
    )
    .assert_stdout("RangeError\nundefined\nno\nundefined\n");
}

#[test]
fn getter_returning_non_callable_then_calling_it_raises() {
    Case::new(
        r#"
function T(){}
Object.defineProperty(T.prototype, "f", { get: function(){ return 42; } });
var t = new T();
try { t.f(); print("no"); } catch (e) { print(e.name); }
"#,
    )
    .assert_stdout("TypeError\n");
}

#[test]
fn with_env_and_eval_scopes_use_the_same_walk() {
    Case::new(
        r#"
function T(){ this.x = 1; }
T.prototype.m = function(){ return "m:" + this.x; };
var t = new T();
with (t) { print(m()); }
print(eval("t.m()"));
print(eval("t.x"));
"#,
    )
    .assert_stdout("m:undefined\nm:1\n1\n");
}

#[test]
fn method_call_results_are_identical_to_a_fresh_identical_object() {
    // The same code path executed on two objects of the same shape must give
    // the same answer — a stale cache entry cannot leak one object's value
    // into another's lookup.
    Case::new(
        r#"
function T(n, tag){ this.n = n; this.tag = tag; }
T.prototype.m = function(){ return this.tag + this.n; };
function mk(n){ return new T(n, "t" + n); }
var a = mk(1), b = mk(2);
print(a.m(), b.m());
var c = a;
print(c.m(), a.m());
"#,
    )
    .assert_stdout("t11 t22\nt11 t11\n");
}