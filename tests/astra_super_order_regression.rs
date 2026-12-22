//! Checks that superclass method lookup precedes argument side effects.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use jx_ir::{frontend::parse_script_only,
    lower::semantic_to_bytecode::BytecodeLowerer, runtime::value::Value,
    vm::{interpreter::Interpreter, verify::verify_module}};
use jx_ir::backend::baseline::CompiledUnit;

/// Lower, structurally verify, then run `source` on BOTH execution paths
/// (JX-VM interpreter and the Tier-1 baseline native unit) and return the
/// value of the global `out` binding from each. Every adversarial case is
/// asserted against a node v22.23.5 oracle value.
fn run_both(source: &str) -> (Value, Value) {
    let module = BytecodeLowerer::lower_program(&parse_script_only(source).unwrap()).unwrap().module;
    verify_module(&module).unwrap();
    let read_out = |vm: &Interpreter| {
        let Value::Object(global) = vm.global_env.clone().unwrap() else { panic!("missing global") };
        let object = jx_ir::vm::helpers::heap_get(&vm.heap, global).unwrap();
        let shape = vm.heap.get_shape(object.shape_id).unwrap();
        let slot = shape.field_names.iter().position(|name| name == "out").unwrap();
        object.fields[slot].clone()
    };
    let mut vm = Interpreter::new();
    vm.run(&module).unwrap();
    let vm_result = read_out(&vm);
    let mut native = Interpreter::new();
    CompiledUnit::compile(&module).unwrap().run_program(&mut native).unwrap();
    let native_result = read_out(&native);
    (vm_result, native_result)
}

/// Assert that both execution paths produce exactly `expected` for `source`.
fn assert_both(source: &str, expected: Value) {
    let (vm_result, native_result) = run_both(source);
    assert_eq!((vm_result, native_result), (expected.clone(), expected), "\n{source}");
}

#[test]
fn captures_super_method_before_argument_mutates_prototype() {
    let source = r#"
        class A { m(x) { return x + 1; } }
        class B extends A { f() { return super.m(change()); } }
        function change() { A.prototype.m = function(x) { return x + 9; }; return 2; }
        var b = new B(); var out = b.f() * 10 + b.f();
    "#;
    let module = BytecodeLowerer::lower_program(&parse_script_only(source).unwrap()).unwrap().module;
    verify_module(&module).unwrap();
    let read_out = |vm: &Interpreter| {
        let Value::Object(global) = vm.global_env.clone().unwrap() else { panic!("missing global") };
        let object = jx_ir::vm::helpers::heap_get(&vm.heap, global).unwrap();
        let shape = vm.heap.get_shape(object.shape_id).unwrap();
        let slot = shape.field_names.iter().position(|name| name == "out").unwrap();
        object.fields[slot].clone()
    };
    let mut vm = Interpreter::new();
    vm.run(&module).unwrap();
    let vm_result = read_out(&vm);
    let mut native = Interpreter::new();
    CompiledUnit::compile(&module).unwrap().run_program(&mut native).unwrap();
    let native_result = read_out(&native);
    assert_eq!((vm_result, native_result), (Value::Int(41), Value::Int(41)), "method lookup must occur before change()");
}

// Adversarial battery — every expected value is the node v22.23.5 oracle.

/// A prototype getter runs once, before the argument replaces it.
#[test]
fn super_getter_runs_before_argument_replaces_it() {
    assert_both(r#"
        var calls = 0;
        var A = class {};
        Object.defineProperty(A.prototype, 'm', {configurable:true, get:function(){ calls++; return function(x){ return x+1; }; }});
        function mut(){ Object.defineProperty(A.prototype,'m',{configurable:true,writable:true,value:function(x){return x+9;}}); return 2; }
        class B extends A { f(){ return super.m(mut()); } }
        var b = new B();
        var out = b.f()*10 + b.f() + calls;
    "#, Value::Int(42));
}

/// A Proxy as the super base: its `get` trap precedes the argument.
#[test]
fn proxy_super_base_trap_precedes_argument() {
    assert_both(r#"
        var order = 0;
        var target = { m: function(x){ return x+1; } };
        var p = new Proxy(target, { get: function(tk,k,r){ order = order*10+1; return function(x){ return x*3; }; } });
        class A {}
        class B extends A { f(){ return super.m(side()); } }
        function side(){ order = order*10+2; return 2; }
        Object.setPrototypeOf(B.prototype, p);
        var out = new B().f()*1000 + order;
    "#, Value::Int(6012));
}

/// A throwing lookup must not evaluate the arguments.
#[test]
fn exception_during_lookup_does_not_evaluate_arguments() {
    assert_both(r#"
        var argRan = 0; var which = 0;
        class A {}
        Object.defineProperty(A.prototype,'m',{configurable:true,get:function(){ throw 'lookup'; }});
        class B extends A { f(){ try { super.m((argRan=1,2)); } catch(e){ which = 1; } } }
        new B().f(); var out = which*10 + argRan;
    "#, Value::Int(10));
}

/// A throwing argument happens after the lookup already ran.
#[test]
fn exception_during_argument_happens_after_lookup() {
    assert_both(r#"
        var lookupRan = 0; var which = 0;
        class A { m(x){ return x; } }
        Object.defineProperty(A.prototype,'m',{configurable:true,get:function(){ lookupRan = 1; return function(x){ return x; }; }});
        class B extends A { f(){ try { super.m(th()); } catch(e){ which = 1; } } }
        function th(){ throw 'arg'; }
        new B().f(); var out = which*10 + lookupRan;
    "#, Value::Int(11));
}

/// Two-level inheritance: the home object is `C.prototype`, `m` lives on `A.prototype`.
#[test]
fn inherited_super_call_walks_two_levels() {
    assert_both(r#"
        class A { m(x){ return x+1; } }
        class B extends A {}
        class C extends B { f(){ return super.m(change()); } }
        function change(){ A.prototype.m = function(x){ return x+9; }; return 2; }
        var c = new C();
        var out = c.f()*10 + c.f();
    "#, Value::Int(41));
}

/// Spread arguments also run after the lookup.
#[test]
fn super_call_with_spread_arguments_captures_first() {
    assert_both(r#"
        class A { m(x){ return x+1; } }
        class B extends A { f(){ return super.m(...spread()); } }
        function spread(){ A.prototype.m = function(x){ return x+9; }; return [2]; }
        var b = new B();
        var out = b.f()*10 + b.f();
    "#, Value::Int(41));
}

/// `super.m(...)` inside a derived constructor captures before `change()`.
#[test]
fn super_method_in_derived_constructor() {
    assert_both(r#"
        class A { m(x){ return x+1; } }
        class B extends A { constructor(){ super(); this.v = super.m(change()); } }
        function change(){ A.prototype.m = function(x){ return x+9; }; return 2; }
        var out = new B().v;
    "#, Value::Int(3));
}

/// A computed key that retargets the home object's prototype must be
/// evaluated BEFORE GetSuperBase walks the (new) prototype.
#[test]
fn computed_key_mutating_home_prototype_call() {
    assert_both(r#"
        class A { m(x){ return x+1; } }
        class B extends A { f(){ return super[mut()](5); } }
        function mut(){ Object.setPrototypeOf(B.prototype, { m: function(x){ return x*7; } }); return 'm'; }
        var out = new B().f();
    "#, Value::Int(35));
}

/// The same ordering for a plain `super[...]` read (no call).
#[test]
fn computed_key_mutating_home_prototype_read() {
    assert_both(r#"
        class A { m(x){ return x+1; } }
        class B extends A { f(){ return super[mut()].call(this, 5); } }
        function mut(){ Object.setPrototypeOf(B.prototype, { m: function(x){ return x*7; } }); return 'm'; }
        var out = new B().f();
    "#, Value::Int(35));
}

/// A computed key that replaces the method: the lookup must see the new one.
#[test]
fn computed_key_replacing_method_is_used_by_lookup() {
    assert_both(r#"
        var calls = 0;
        var A = class {};
        Object.defineProperty(A.prototype,'m',{configurable:true,get:function(){ calls++; return function(x){ return x+1; }; }});
        class B extends A { f(){ return super[mut()](5); } }
        function mut(){ Object.defineProperty(A.prototype,'m',{configurable:true,writable:true,value:function(x){ return x*7; }}); return 'm'; }
        var out = new B().f()*1000 + calls;
    "#, Value::Int(35000));
}

/// Static super method call: the home object is the class itself.
#[test]
fn static_super_method_call_captures_first() {
    assert_both(r#"
        class A { static m(x){ return x+1; } }
        class B extends A { static f(){ return super.m(change()); } }
        function change(){ A.m = function(x){ return x+9; }; return 2; }
        var out = B.f()*10 + B.f();
    "#, Value::Int(41));
}

/// `super.v = side()`: the value expression precedes the super setter.
#[test]
fn super_set_value_precedes_setter() {
    assert_both(r#"
        var n = 0;
        var A = class {};
        Object.defineProperty(A.prototype,'v',{configurable:true,set:function(x){ n = n*10+2; }});
        class B extends A { f(){ super.v = side(); } }
        function side(){ n = n*10+1; return 7; }
        var b = new B(); b.f(); var out = n;
    "#, Value::Int(12));
}

/// The first super argument is captured before the second runs.
#[test]
fn first_super_argument_captured_before_second() {
    assert_both(r#"
        var a = 1;
        class A { m(x,y){ return x*10+y; } }
        class B extends A { f(){ return super.m(a, (a=2, 2)); } }
        var out = new B().f();
    "#, Value::Int(12));
}

/// The captured method survives the first argument replacing it.
#[test]
fn captured_method_survives_first_argument_mutation() {
    assert_both(r#"
        class A { m(x){ return x+1; } }
        class B extends A { f(){ return super.m(mut1(), mut2()); } }
        function mut1(){ A.prototype.m = function(x){ return x+9; }; return 2; }
        function mut2(){ return 3; }
        var out = new B().f();
    "#, Value::Int(3));
}

/// Class-field-lexical `this` plus super: the receiver is the instance.
#[test]
fn super_call_binds_the_derived_instance() {
    assert_both(r#"
        class A { m(x){ return x + this.bonus; } }
        class B extends A { constructor(){ super(); this.bonus = 10; } f(){ return super.m(2); } }
        var out = new B().f();
    "#, Value::Int(12));
}

/// A getter returning a callable Proxy is still callable through `super`.
#[test]
fn super_getter_returning_callable_proxy() {
    assert_both(r#"
        class A {}
        Object.defineProperty(A.prototype,'m',{configurable:true,get:function(){ return new Proxy(function(x){ return x+5; }, {}); }});
        class B extends A { f(){ return super.m(1); } }
        var out = new B().f();
    "#, Value::Int(6));
}

// Ordinary calls carry the same evaluation-order obligation (C9-C11).

/// Ordinary method call: GetValue of the callee precedes the arguments.
#[test]
fn ordinary_method_call_captures_callee_first() {
    assert_both(r#"
        var o = { m: function(x){ return x+1; } };
        function change(){ o.m = function(x){ return x+9; }; return 2; }
        var out = o.m(change())*10 + o.m(change());
    "#, Value::Int(41));
}

/// Ordinary identifier call: the callee register precedes the arguments.
#[test]
fn ordinary_identifier_call_captures_callee_first() {
    assert_both(r#"
        function f(x){ return x+1; }
        function change(){ f = function(x){ return x+9; }; return 2; }
        var out = f(change())*10 + f(change());
    "#, Value::Int(41));
}

/// The receiver is captured before an argument mutates it.
#[test]
fn ordinary_receiver_captured_before_argument_mutation() {
    assert_both(r#"
        var o = { n: 1, m: function(){ return this.n; } };
        function change(){ o.n = 42; return 0; }
        var out = o.m(change());
    "#, Value::Int(42));
}

/// Ordinary call: the first argument is captured before the second runs.
#[test]
fn ordinary_first_argument_captured_before_second() {
    assert_both(r#"
        var a = 1;
        function m(x,y){ return x*10+y; }
        var out = m(a, (a=2,2));
    "#, Value::Int(12));
}