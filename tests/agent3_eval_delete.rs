use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn new_eval_var_deletable(){check("function f(){return eval('var x=7; delete x')&&typeof x==='undefined';}f();");}
#[test] fn new_eval_function_deletable(){check("function f(){return eval('function g(){return 7;} delete g')&&typeof g==='undefined';}f();");}
#[test] fn escaped_closure_observes_deleted_binding(){check("function f(){return eval('var x=7; var g=function(){return x;}; delete x; g');}var g=f(),ok=false;try{g();}catch(e){ok=e.name==='ReferenceError';}ok;");}
#[test] fn existing_parameter_not_deletable(){check("function f(x){return eval('var x; delete x')===false&&x===7;}f(7);");}
#[test] fn existing_var_not_deletable(){check("function f(){var x=7;return eval('var x; delete x')===false&&x===7;}f();");}
#[test] fn eval_global_deletion(){check("(0,eval)('var evalNew=7');var ok=(0,eval)('delete evalNew');ok&&!('evalNew' in globalThis);");}
#[test] fn deleted_binding_can_be_redeclared(){check("function f(){eval('var x=1; delete x');return eval('var x=2;x')===2;}f();");}
