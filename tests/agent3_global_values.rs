use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn global_direct_eval_this(){check("eval('this')===globalThis;");}
#[test] fn strict_script_direct_eval_this(){check("'use strict';eval('this')===globalThis;");}
#[test] fn immutable_global_descriptors(){check("var ok=true;for(var n of ['NaN','Infinity','undefined']){var d=Object.getOwnPropertyDescriptor(globalThis,n);ok=ok&&!d.writable&&!d.enumerable&&!d.configurable;}ok;");}
#[test] fn eval_cannot_replace_nan(){check("var ok=false;try{eval('function NaN(){}');}catch(e){ok=e.name==='TypeError';}ok&&Number.isNaN(globalThis.NaN);");}
#[test] fn eval_preflight_preserves_global_atomicity(){check("var ok=false;try{eval('var mustNotExist;function NaN(){}');}catch(e){ok=e.name==='TypeError';}ok&&!Object.prototype.hasOwnProperty.call(globalThis,'mustNotExist');");}
