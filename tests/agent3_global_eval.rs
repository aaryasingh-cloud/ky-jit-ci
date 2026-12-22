use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn global_function_nonconfigurable_rejected(){check("Object.defineProperty(globalThis,'evalLocked',{value:1,writable:false,configurable:false});try{(0,eval)('function evalLocked(){}');}catch(e){return e.name==='TypeError'&&globalThis.evalLocked===1;}return false;");}
#[test] fn global_function_configurable_redefined(){check("Object.defineProperty(globalThis,'evalConfig',{value:1,writable:false,enumerable:false,configurable:true});(0,eval)('function evalConfig(){return 7;}');var d=Object.getOwnPropertyDescriptor(globalThis,'evalConfig');return d.writable&&d.enumerable&&d.configurable&&d.value()===7;");}
#[test] fn global_function_nonconfigurable_writable(){check("Object.defineProperty(globalThis,'evalWritable',{value:1,writable:true,enumerable:true,configurable:false});(0,eval)('function evalWritable(){return 7;}');var d=Object.getOwnPropertyDescriptor(globalThis,'evalWritable');return d.writable&&d.enumerable&&!d.configurable&&d.value()===7;");}
#[test] fn global_decl_preflight_is_atomic(){check("Object.defineProperty(globalThis,'evalLocked',{value:1,writable:false,configurable:false});try{(0,eval)('var evalFresh;function evalLocked(){}');}catch(e){return e.name==='TypeError'&&!Object.prototype.hasOwnProperty.call(globalThis,'evalFresh');}return false;");}
#[test] fn global_eval_last_function_wins(){check("return (0,eval)('f();function f(){return 1;}function f(){return 2;}')===2;");}
#[test] fn local_eval_last_function_wins(){check("function g(){return eval('f();function f(){return 1;}function f(){return 2;}');}return g()===2;");}
#[test] fn strict_eval_last_function_wins(){check("function g(){return eval(\"'use strict';f();function f(){return 1;}function f(){return 2;}\");}return g()===2;");}
