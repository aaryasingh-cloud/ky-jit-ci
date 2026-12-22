use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn direct_eval_inherits_arguments(){check("function f(a){eval('arguments[0]=4');return a===4;}return f(1);");}
#[test] fn strict_eval_rejects_assignment(){check("function f(){'use strict';try{eval('arguments=10');}catch(e){return e.name==='SyntaxError';}return false;}return f(1);");}
#[test] fn strict_eval_nested_function_inherits_strictness(){check("function f(){'use strict';try{eval('(function(){arguments=10;})()');}catch(e){return e.name==='SyntaxError';}return false;}return f();");}
#[test] fn eval_script_goal_rejects_module(){check("try{eval('export var a=1');return false;}catch(e){return e.name==='SyntaxError';}");}
#[test] fn eval_nested_function_own_arguments(){check("function f(a){return eval('(function(b){return arguments[0];})(7)')===7&&a===2;}return f(2);");}
#[test] fn eval_cache_distinguishes_strictness(){check("function f(){return eval('arguments=3');}function g(){'use strict';try{eval('arguments=3');}catch(e){return e.name==='SyntaxError';}return false;}return f()===3&&g();");}
#[test] fn eval_completion_without_synthetic_directive(){check("function f(){'use strict';return eval('')===undefined&&eval('1;')===1;}return f();");}
#[test] fn captured_catch_binding_is_seeded(){check("function f(){try{eval('0');throw 7;}catch(e){return e===7;}}return f();");}
#[test] fn captured_catch_closures_share_binding(){check("function f(){var x,y;try{eval('0');throw 7;}catch(e){x=function(){return e;};y=function(v){e=v;};}y(9);return x()===9;}return f();");}
#[test] fn captured_catch_binding_shadows_outer_parameter(){check("function f(e){try{eval('0');throw 7;}catch(e){e=9;if(e!==9)return false;}return e===2;}return f(2);");}
#[test] fn captured_catch_bindings_are_distinct(){check("function f(){var a,b;try{eval('0');throw 1;}catch(e){a=function(){return e;};}try{throw 2;}catch(e){b=function(){return e;};}return a()===1&&b()===2;}return f();");}
#[test] fn eval_reads_catch_binding(){check("function f(){try{throw 7;}catch(e){return eval('e')===7;}}return f();");}
#[test] fn eval_writes_catch_binding(){check("function f(e){try{throw 7;}catch(e){eval('e=9');if(e!==9)return false;}return e===2;}return f(2);");}
#[test] fn eval_throw_restores_outer_environment(){check("function f(e){try{try{throw 7;}catch(e){eval('throw 9');}}catch(x){if(x!==9)return false;}return eval('e')===2;}return f(2);");}
#[test] fn eval_extra_arguments_are_evaluated(){check("function f(){var s='1',n=0;var v=eval(s,(s='2'),++n);return v===1&&s==='2'&&n===1;}return f();");}
