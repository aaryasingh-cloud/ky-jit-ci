use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn new_var_stays_in_caller(){check("function f(){eval('var fresh=7');return fresh===7;}return f()&&typeof fresh==='undefined';");}
#[test] fn redeclaration_preserves_existing_var(){check("function f(){var x=7;eval('var x');return x===7;}return f();");}
#[test] fn declaration_shadows_outer_var(){check("var x=1;function f(){eval('var x=7');return x===7;}return f()&&x===1;");}
#[test] fn var_hoist_precedes_statement_execution(){check("function f(){return eval('x===undefined; var x');}return f();");}
#[test] fn eval_function_local_to_caller(){check("function f(){eval('function g(){return 7;}');return g()===7;}return f()&&typeof g==='undefined';");}
#[test] fn closure_observes_later_eval_var_write(){check("function f(){var g=eval('var x=3;(function(){return x;})');eval('x=7');return g()===7;}return f();");}
#[test] fn destructuring_var_uses_caller_environment(){check("function f(){eval('var [x,y]=[2,3]');return x+y===5;}return f()&&typeof x==='undefined';");}
#[test] fn for_of_var_uses_caller_environment(){check("function f(){eval('for(var x of [1,2,3]){}');return x===3;}return f()&&typeof x==='undefined';");}
#[test] fn lexical_declaration_conflict_is_syntax_error(){check("function f(){let x=1;try{eval('var x=7');}catch(e){return e.name==='SyntaxError'&&x===1;}return false;}return f();");}
#[test] fn conflict_checked_before_creating_bindings(){check("function f(){let z=1;try{eval('var a=7,z=8');}catch(e){return e.name==='SyntaxError'&&typeof a==='undefined'&&z===1;}return false;}return f();");}
#[test] fn eval_typeof_missing_name(){check("function f(){return eval('typeof noSuchEvalName')==='undefined';}return f();");}
#[test] fn var_redeclaration_preserves_builtin(){check("var saved=Object;(0,eval)('var Object');return Object===saved;");}
