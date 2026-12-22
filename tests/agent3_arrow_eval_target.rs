use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn arrow_eval_inherits_ordinary_target(){check("function f(){return (()=>eval('new.target'))()===undefined;}f();");}
#[test] fn arrow_eval_inherits_constructor_target(){check("var seen;function F(){seen=(()=>eval('new.target'))();}new F();seen===F;");}
#[test] fn escaped_arrow_eval_retains_target(){check("var g;function F(){g=()=>eval('new.target');}new F();g()===F;");}
#[test] fn script_arrow_does_not_grant_target(){check("var g=()=>eval('new.target'),ok=false;try{g();}catch(e){ok=e.name==='SyntaxError';}ok;");}
