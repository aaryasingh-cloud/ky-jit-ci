use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn block_eval_reads_local(){check("function f(){var x=1;{let x=7;if(eval('x')!==7)return false;}return x===1;}return f();");}
#[test] fn block_eval_updates_local(){check("function f(){var x=1;{let x=7;eval('x=9');if(x!==9)return false;}return x===1;}return f();");}
#[test] fn block_eval_rejects_var_conflict(){check("function f(){{let x=7;try{eval('var x=9');}catch(e){return e.name==='SyntaxError'&&x===7;}}return false;}return f();");}
#[test] fn block_eval_tdz(){check("function f(){var x=1;{try{eval('x');}catch(e){return e.name==='ReferenceError';}let x=7;}return false;}return f();");}
#[test] fn block_eval_declares_function_var(){check("function f(){{let x=7;eval('var y=x');}return y===7;}return f()&&typeof y==='undefined';");}
#[test] fn block_eval_closure_keeps_binding(){check("function f(){var g;{let x=7;g=eval('(function(){return x;})');x=9;}return g()===9;}return f();");}
#[test] fn arrow_param_eval_does_not_see_body_var(){check("var old=globalThis.arguments;var f=(p=eval(\"var arguments='param'\"))=>{var arguments='local';return arguments==='local';};return f()&&globalThis.arguments===old;");}
#[test] fn arrow_param_eval_does_not_see_body_lexical(){check("var old=globalThis.arguments;var f=(p=eval(\"var arguments='param'\"))=>{let arguments='local';return arguments==='local';};return f()&&globalThis.arguments===old;");}
#[test] fn arrow_param_eval_does_not_see_body_function(){check("var old=globalThis.arguments;var f=(p=eval(\"var arguments='param'\"))=>{function arguments(){}return typeof arguments==='function';};return f()&&globalThis.arguments===old;");}
#[test] fn function_param_eval_arguments_conflict(){check("function f(p=eval('var arguments=7')){}try{f();}catch(e){return e.name==='SyntaxError';}return false;");}
#[test] fn parameter_eval_lexical_conflict(){check("function f(x,p=eval('var x=7')){}try{f(1);}catch(e){return e.name==='SyntaxError';}return false;");}
