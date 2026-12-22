//! VM-only checks of shared guest-call dispatch and return continuations.
use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

fn check(src: &str) {
    assert_eq!(run_source(src).expect("VM-only execution"), Value::Bool(true));
}

#[test]
fn nested_bound_call_and_apply() {
    check("function f(x,y){return this.base+x+y;} var g=f.bind({base:10},2); return g.call({base:99},3)===15 && g.apply(null,[4])===16;");
}

#[test]
fn getter_returned_callable_keeps_receiver_and_runs_once() {
    check("var n=0; var o={x:6,get f(){n++;return function(y){return this.x+y;};}}; return o.f(7)===13 && n===1;");
}

#[test]
fn nested_callback_preserves_thrown_value() {
    check("var e={}; function f(){throw e;} function g(){return f.call(null);} try{g();return false;}catch(x){return x===e;}");
}

#[test]
fn builtin_apply_uses_same_guest_receiver_dispatch() {
    check("return String.prototype.charAt.call('abc',1)==='b' && Array.prototype.join.apply([1,2],[':'])==='1:2';");
}

#[test]
fn nested_bind_preserves_original_receiver_and_argument_order() {
    check("function f(a,b,c){return this.x+a+b+c;}var g=f.bind({x:10},1).bind({x:99},2);return g.call(null,3)===16&&g.apply(null,[4])===17;");
}
#[test]
fn bound_function_uses_target_prototype() {
    check("function f(){return 1;}var p={marker:7};Object.setPrototypeOf(f,p);var g=Function.prototype.bind.call(f,null);return Object.getPrototypeOf(g)===p&&g.marker===7&&g()===1;");
}
#[test]
fn apply_reads_array_like_getters_in_order() {
    check("var log='';function f(a,b){return this.x+a+b;}var o={get length(){log+='l';return 2;},get 0(){log+='a';return 3;},get 1(){log+='b';return 4;}};return f.apply({x:2},o)===9&&log==='lab';");
}
#[test]
fn apply_rejects_primitive_argument_list() {
    check("function f(){}try{f.apply(null,'abc');return false;}catch(e){return e.name==='TypeError';}");
}
#[test]
fn apply_preserves_getter_throw_and_skips_target() {
    check("var e={},called=false;function f(){called=true;}try{f.apply(null,{length:1,get 0(){throw e;}});return false;}catch(v){return v===e&&!called;}");
}
#[test]
fn apply_nullish_list_is_empty() {
    check("function f(){return arguments.length;}return f.apply(null,null)===0&&f.apply(null,undefined)===0;");
}
