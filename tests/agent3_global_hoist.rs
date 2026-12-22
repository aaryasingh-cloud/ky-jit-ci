use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn nested_declaration_not_global(){check("function outer(){function hidden(){return 7;}return hidden();}outer()===7&&typeof hidden==='undefined'&&!('hidden' in globalThis);");}
#[test] fn nested_same_name_does_not_replace_global(){check("function f(){return 1;}function outer(){function f(){return 2;}return f();}f()===1&&outer()===2&&f()===1;");}
#[test] fn parameter_eval_arguments_declaration_does_not_leak(){check("function f(p=eval('var arguments')){function arguments(){}}var ok=false;try{f();}catch(e){ok=e.name==='SyntaxError';}ok&&!('arguments' in globalThis);");}
#[test] fn top_level_hoist_still_precedes_execution(){check("var result=f();function f(){return 7;}result===7;");}
#[test] fn top_level_duplicate_last_wins(){check("var result=f();function f(){return 1;}function f(){return 2;}result===2;");}
