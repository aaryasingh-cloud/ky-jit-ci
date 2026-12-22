use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn object_method_eval_super_tracks_proto(){check("var o={m(){return eval('super.x');}};var a=o.m();Object.setPrototypeOf(o,{x:7});a===undefined&&o.m()===7;");}
#[test] fn borrowed_method_preserves_home(){check("var o={m(){return eval('super.x');}},p={m:o.m};Object.setPrototypeOf(o,{x:7});Object.setPrototypeOf(p,{x:9});p.m()===7;");}
#[test] fn nested_eval_preserves_home(){check("var o={m(){return eval(\"eval('super.x')\");}};Object.setPrototypeOf(o,{x:7});o.m()===7;");}
#[test] fn ordinary_nested_function_has_no_super_context(){check("var o={m(){function f(){return eval('super.x');}try{f();}catch(e){return e.name==='SyntaxError';}return false;}};o.m();");}
#[test] fn indirect_eval_has_no_super_context(){check("var o={m(){var e=eval;try{e('super.x');}catch(x){return x.name==='SyntaxError';}return false;}};o.m();");}
#[test] fn direct_object_super_read(){check("var o={m(){return super.x;}};Object.setPrototypeOf(o,{x:7});o.m()===7;");}
