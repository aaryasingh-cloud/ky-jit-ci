use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src: &str) { assert_eq!(run_source(src), Ok(Value::Bool(true))); }
#[test]
fn getter_called_once_with_correct_receivers() {
    check("var n=0,recv=false,v=0;var o={get [Symbol.iterator](){n++;recv=this===o;return function(){recv=recv&&this===o;var k=0;return {next:function(){return k++?{done:true}:{done:false,value:7};}};};}};for(var x of o){v=x;}return n===1&&recv&&v===7;");
}
#[test]
fn getter_throw_preserves_identity_and_does_not_poison_next_call() {
    check("var e={},o={get [Symbol.iterator](){throw e;}},ok=false;try{for(var x of o){}}catch(v){ok=v===e;}var a={f:function(){return 3;}};return ok&&a.f()===3;");
}
#[test]
fn noncallable_getter_rejected() {
    check("var n=0,o={get [Symbol.iterator](){n++;return 7;}},ok=false;try{for(var x of o){}}catch(e){ok=e.name==='TypeError';}return ok&&n===1;");
}
#[test]
fn primitive_iterator_rejected() {
    check("var o={},ok=false;o[Symbol.iterator]=function(){return 'bad';};try{for(var x of o){}}catch(e){ok=e.name==='TypeError';}return ok;");
}
#[test]
fn destructuring_invokes_iterator_getter() {
    check("var n=0,o={get [Symbol.iterator](){n++;return function(){return [9][Symbol.iterator]();};}};var [x]=o;return x===9&&n===1;");
}
#[test]
fn nested_iteration_in_getter() {
    check("var n=0,o={get [Symbol.iterator](){for(var v of [1,2]){n+=v;}return function(){return [4][Symbol.iterator]();};}};for(var x of o){n+=x;}return n===7;");
}
#[test]
fn proxy_done_true_skips_value() {
    check("var log='',o={};o[Symbol.iterator]=function(){return {next:function(){return new Proxy({},{get:function(t,k){log+=k;return true;}});}};};for(var x of o){return false;}return log==='done';");
}
#[test]
fn proxy_done_false_reads_value_in_order() {
    check("var log='',n=0,sum=0,o={};o[Symbol.iterator]=function(){return {next:function(){if(n++)return {done:true};return new Proxy({},{get:function(t,k){log+=k;return k==='done'?false:23;}});}};};for(var x of o){sum+=x;}return log==='donevalue'&&sum===23;");
}
#[test]
fn proxy_done_throw_preserves_identity() {
    check("var e={},o={},closed=0,ok=false;o[Symbol.iterator]=function(){return {next:function(){return new Proxy({},{get:function(){throw e;}});},return:function(){closed++;return {};}};};try{for(var x of o){}}catch(v){ok=v===e;}return ok&&closed===0;");
}
#[test]
fn callable_iterator_result_is_an_object() {
    check("var o={};o[Symbol.iterator]=function(){return {next:function(){var f=function(){};f.done=true;return f;}};};for(var x of o){return false;}return true;");
}
#[test]
fn bigint_zero_done_is_false() {
    check("var n=0,o={},sum=0;o[Symbol.iterator]=function(){return {next:function(){return n++?{done:1n}:{done:0n,value:5};}};};for(var x of o){sum+=x;}return sum===5;");
}
#[test]
fn bigint_zero_done_getter_is_false() {
    check("var n=0,o={},sum=0;o[Symbol.iterator]=function(){return {next:function(){return n++?{done:true}:{get done(){return 0n;},value:8};}};};for(var x of o){sum+=x;}return sum===8;");
}
#[test]
fn bigint_iterator_result_is_primitive() {
    check("var o={};o[Symbol.iterator]=function(){return {next:function(){return 1n;}};};try{for(var x of o){return false;}}catch(e){return e.name==='TypeError';}return false;");
}
#[test]
fn proxy_callable_iterator_method() {
    check("var o={},n=0;o[Symbol.iterator]=new Proxy(function(){return [3][Symbol.iterator]();},{apply:function(t,r,a){n++;return t();}});var sum=0;for(var x of o){sum+=x;}return n===1&&sum===3;");
}
