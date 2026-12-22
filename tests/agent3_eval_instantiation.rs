use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn strict_source_var_does_not_escape(){check("function f(){var x=1;return eval(\"'use strict';var x=2;x\")===2&&x===1;}return f();");}
#[test] fn strict_caller_var_does_not_escape(){check("function f(){'use strict';var x=1;return eval('var x=2;x')===2&&x===1;}return f();");}
#[test] fn strict_eval_hoists_var(){check("function f(){return eval(\"'use strict';x===undefined;var x;\");}return f();");}
#[test] fn strict_eval_function_does_not_escape(){check("function f(){return eval(\"'use strict';function g(){return 3;}g()\")===3&&typeof g==='undefined';}return f();");}
#[test] fn strict_eval_escaped_closure_keeps_local(){check("function f(){var x=1;var g=eval(\"'use strict';var x=7;(function(){return x;})\");return g()===7&&x===1;}return f();");}
#[test] fn nested_eval_function_var_does_not_escape(){check("function f(){var x=1;return eval('(function(){var x=7;return x;})()')===7&&x===1;}return f();");}
#[test] fn nested_eval_function_assign_does_not_escape(){check("function f(){var x=1;return eval('(function(x){x=7;return x;})(2)')===7&&x===1;}return f();");}
#[test] fn strict_eval_assignment_to_existing_binding(){check("function f(){var x=1;eval(\"'use strict';x=7\");return x===7;}return f();");}
#[test] fn strict_eval_assignment_to_missing_binding_throws(){check("function f(){try{eval(\"'use strict';missingEvalBinding=1\");}catch(e){return e.name==='ReferenceError'&&typeof missingEvalBinding==='undefined';}return false;}return f();");}
#[test] fn strict_eval_lexical_binding_is_private(){check("function f(){var x=1;return eval(\"'use strict';let x=7;x\")===7&&x===1;}return f();");}
#[test] fn strict_eval_class_typeof_tdz(){check("function f(){'use strict';try{eval('typeof C; class C {}');}catch(e){return e.name==='ReferenceError';}return false;}return f();");}
#[test] fn sloppy_eval_lexical_tdz_shadows_outer(){check("function f(){var x=1;try{eval('x; let x=7');}catch(e){return e.name==='ReferenceError'&&x===1;}return false;}return f();");}
#[test] fn sloppy_eval_lexical_closure_keeps_binding(){check("function f(){var x=1;var g=eval('let x=7;(function(){return x;})');return g()===7&&x===1;}return f();");}
