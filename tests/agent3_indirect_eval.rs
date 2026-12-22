use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn indirect_eval_updates_script_register(){check("var x=23,initial;(0,eval)('initial=x;var x=45;');x===45&&initial===23;");}
#[test] fn alias_eval_updates_script_register(){check("var x=23,e=eval;e('x=45');x===45;");}
#[test] fn nested_alias_eval_updates_global(){check("var x=1;function f(){var e=eval;e('x=2');}f();x===2;");}
#[test] fn indirect_eval_new_binding_read(){check("(0,eval)('var evalFresh=7');evalFresh===7;");}
#[test] fn script_var_descriptor_preserved(){check("var x=23;(0,eval)('var x=45');var d=Object.getOwnPropertyDescriptor(globalThis,'x');d.value===45&&d.writable&&d.enumerable&&!d.configurable;");}
#[test] fn eval_created_global_is_configurable(){check("(0,eval)('var evalFresh=7');var d=Object.getOwnPropertyDescriptor(globalThis,'evalFresh');d.value===7&&d.writable&&d.enumerable&&d.configurable;");}
#[test] fn indirect_eval_strict_caller_stays_sloppy(){check("'use strict';var x=1;(0,eval)('var static; x=2');x===2;");}
