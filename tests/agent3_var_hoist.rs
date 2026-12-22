use jx_ir::{runtime::value::Value,vm::source::run_source};
fn check(s:&str){assert_eq!(run_source(s),Ok(Value::Bool(true)));}
#[test] fn local_before_declaration(){check("var x=9;function f(){var a=x;var x=2;return a===undefined&&x===2;}f();");}
#[test] fn nested_block_var_hoisted(){check("var x=9;function f(){var a=x;if(false){var x=2;}return a===undefined&&x===undefined;}f();");}
#[test] fn parameters_not_reset(){check("function f(x){var x;return x===7;}f(7);");}
#[test] fn parameter_default_sees_outer(){check("var x=9;function f(a=x){var x=2;return a===9&&x===2;}f();");}
#[test] fn captured_hoisted_var(){check("var x=9;function f(){var g=()=>x;var a=g();var x=2;return a===undefined&&g()===2;}f();");}
#[test] fn with_unscopables_before_decl(){check("var x=9;function f(){var a;with({x:7,[Symbol.unscopables]:{x:true}}){a=x;}var x=2;return a===undefined&&x===2;}f();");}
