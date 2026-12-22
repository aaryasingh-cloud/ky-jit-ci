use jx_ir::{frontend,lower::semantic_to_bytecode::BytecodeLowerer,vm::interpreter::Interpreter,runtime::value::Value};
fn check(prelude:&str,body:&str){let p=frontend::parse_script_only(prelude).unwrap();let m=frontend::parse_module_program(body).unwrap();let a=BytecodeLowerer::lower_program(&p).unwrap();let b=BytecodeLowerer::lower_isolated_module(&m).unwrap();let mut vm=Interpreter::new();vm.run(&a.module).unwrap();assert_eq!(vm.run_next_verified(&b.module),Ok(Value::Bool(true)));}
#[test] fn prelude_closure_identity_and_mutation(){check("var n=2;function inc(){return ++n;}var old=inc;","inc===old&&inc()===3&&globalThis.n===3;");}
#[test] fn module_bindings_do_not_leak(){check("var x=1;","var x=7;let y=8;function f(){return x+y;}f()===15&&globalThis.x===1&&!('y' in globalThis)&&!('f' in globalThis);");}
#[test] fn module_top_level_this_and_eval(){check("var saved=this;","this===undefined&&eval('this')===undefined&&saved===globalThis;");}
#[test] fn module_direct_eval_strict(){check("var result=0;","var ok=false;try{eval('result=3;var static;');}catch(e){ok=e.name==='SyntaxError';}ok&&result===0;");}
#[test] fn module_indirect_eval_remains_script(){check("var result=0;","(0,eval)('var static;result=3');result===3;");}
#[test] fn module_eval_cannot_export_local_var(){check("var result=0;","eval('var hidden=7');typeof hidden==='undefined'&&!('hidden' in globalThis);");}
#[test] fn module_linkage_is_not_silently_ignored(){for s in ["import './x.js';","export * from './x.js';","import.meta;"]{let m=frontend::parse_module_program(s).unwrap();assert!(BytecodeLowerer::lower_isolated_module(&m).is_err(),"{s}");}}
#[test] fn module_eval_import_export_early_errors(){check("var sentinel=7;","var n=0;for(var s of ['import x from \"x\"','export default null;']){try{eval(s);}catch(e){if(e.name==='SyntaxError')n++;}}n===2&&sentinel===7;");}

#[test] fn dependency_free_module_top_level_await(){check("var n=0;","let x=await Promise.resolve(7);n=x;this===undefined&&globalThis.n===7&&!('x' in globalThis);");}
#[test] fn isolated_local_exports(){check("var n=0;","export var x=7;export function f(){return x;}export {x as alias};n=f();n===7&&!('x' in globalThis)&&!('f' in globalThis);");}
#[test] fn isolated_default_expression_runs(){check("var n=0;","export default (n=7);n===7;");}
#[test] fn module_registry_links_cycle_and_retries(){
    use jx_ir::vm::modules::{ModuleRegistry,ModuleStatus,ImportEntry,ExportEntry};
    let p=frontend::parse_script_only("").unwrap();
    let b=BytecodeLowerer::lower_program(&p).unwrap().module;
    let mut r=ModuleRegistry::new();
    let a=r.register(b.clone());let b=r.register(b);
    r.add_export(a,ExportEntry{exported_name:"x".into(),local_binding:"x".into()}).unwrap();
    r.add_import(a,ImportEntry{module:b,imported_name:"y".into(),local_binding:"y".into()}).unwrap();
    r.add_import(b,ImportEntry{module:a,imported_name:"x".into(),local_binding:"x".into()}).unwrap();
    assert!(r.link(a).is_err());
    for id in [a,b]{assert_eq!(r.get(id).unwrap().status,ModuleStatus::Unlinked);}
    r.add_export(b,ExportEntry{exported_name:"y".into(),local_binding:"y".into()}).unwrap();
    assert_eq!(r.link(a).unwrap(),vec![b,a]);
    assert!(r.link(a).unwrap().is_empty());
}
