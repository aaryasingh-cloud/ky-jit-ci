//! Explicit cleanup continuation metadata and multi-block finally semantics.
use jx_ir::runtime::value::Value;
use jx_ir::vm::{source::{run_source,run_source_vm},bytecode::{BytecodeModule, MarkerKind, Pc},helpers::heap_get,verify::verify_module};
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;

#[test]
fn branching_finally_on_return() {
    assert_eq!(run_source("var x=0;function f(){try{return 7;}finally{if(true){x=1;}else{x=2;}}}var v=f();return v===7 && x===1;"),Ok(Value::Bool(true)));
}
#[test]
fn finally_loop_on_return() {
    assert_eq!(run_source("var x=0;function f(){try{return 7;}finally{for(var i=0;i<3;i++){x++;}}}var v=f();return v===7 && x===3;"),Ok(Value::Bool(true)));
}
#[test]
fn branching_finally_on_break() {
    assert_eq!(run_source("var x=0;for(var i=0;i<4;i++){try{break;}finally{if(i===0){x=9;}}}return x===9;"),Ok(Value::Bool(true)));
}
#[test]
fn branching_finally_on_continue() {
    assert_eq!(run_source("var x=0;for(var i=0;i<3;i++){try{continue;}finally{if(i<2){x++;}}}return x===2;"),Ok(Value::Bool(true)));
}
#[test]
fn nested_finally_on_return() {
    assert_eq!(run_source("var x='';function f(){try{try{return 7;}finally{if(true){x+='a';}}}finally{if(true){x+='b';}}}var v=f();return v===7 && x==='ab';"),Ok(Value::Bool(true)));
}
#[test]
fn catch_rethrow_is_not_finally() {
    assert_eq!(run_source("var x=0;function f(){try{return 7;}catch(e){x=1;throw e;}}var v=f();return v===7 && x===0;"),Ok(Value::Bool(true)));
}
#[test]
fn finally_abrupt_override() {
    assert_eq!(run_source("function f(){try{return 7;}finally{if(true){return 8;}}}return f()===8;"),Ok(Value::Bool(true)));
}
#[test]
fn branching_finally_through_await() {
    let (v,vm)=run_source_vm("var x=0;async function f(){try{return 7;}finally{await 0;if(true){x=1;}}}return f().then(function(v){return v===7 && x===1;});").unwrap();
    let Value::Object(o)=v else {panic!("expected Promise")};
    let fields=&heap_get(&vm.heap,o).unwrap().fields;
    assert_eq!(fields.first(),Some(&Value::String("fulfilled".into())));
    assert_eq!(fields.get(1),Some(&Value::Bool(true)));
}
#[test]
fn markers_roundtrip_and_reject_invalid_resume() {
    let src="function f(){try{return 7;}catch(e){throw e;}finally{if(true){print('a');}}} f();";
    let p=jx_ir::frontend::parse(src).unwrap();
    let module=BytecodeLowerer::lower_program(&p).unwrap().module;
    let mut decoded=BytecodeModule::decode(&module.encode()).unwrap();
    assert_eq!(module,decoded);
    verify_module(&decoded).unwrap();
    let func=decoded.functions.iter_mut().find(|f|f.markers.iter().any(|m|matches!(m.kind,MarkerKind::FinallyResume{..}))).unwrap();
    assert!(func.markers.iter().any(|m|m.kind==MarkerKind::CatchHandler));
    let m=func.markers.iter_mut().find(|m|matches!(m.kind,MarkerKind::FinallyResume{..})).unwrap();
    m.kind=MarkerKind::FinallyResume{handler:Pc::new(u32::MAX,0)};
    assert!(verify_module(&decoded).is_err());
}
