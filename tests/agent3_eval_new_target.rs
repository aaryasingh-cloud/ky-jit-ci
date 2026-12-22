use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn direct_eval_new_target_call(){check("function f(){return eval('new.target')===undefined;}return f();");}
#[test] fn direct_eval_new_target_construct(){check("var seen;function f(){seen=eval('new.target');}new f();return seen===f;");}
#[test] fn strict_direct_eval_new_target(){check("var seen;function f(){'use strict';seen=eval('new.target');}new f();return seen===f;");}
#[test] fn nested_eval_preserves_new_target(){check("var seen;function f(){seen=eval(\"eval('new.target')\");}new f();return seen===f;");}
#[test] fn cache_does_not_grant_indirect_eval_context(){check("function f(){return eval('new.target')===undefined;}if(!f())return false;var e=eval;try{e('new.target');}catch(x){return x.name==='SyntaxError';}return false;");}
#[test] fn nested_function_has_own_target(){check("var seen;function f(){seen=eval('(function(){return new.target;})()');}new f();return seen===undefined;");}
