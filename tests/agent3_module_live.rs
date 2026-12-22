use jx_ir::{frontend,lower::semantic_to_bytecode::BytecodeLowerer,runtime::value::Value,vm::{interpreter::Interpreter,modules::{ModuleRegistry,ModuleId,ImportEntry,ExportEntry,IndirectExport,ModuleStatus}}};
fn unit(r:&mut ModuleRegistry,s:&str)->ModuleId{
    let p=frontend::parse_module_program(s).unwrap();
    r.register(BytecodeLowerer::lower_linked_module(&p).unwrap().module)
}
fn vm()->Interpreter{
    let p=frontend::parse_script_only("").unwrap();
    let mut vm=Interpreter::new();
    vm.run(&BytecodeLowerer::lower_program(&p).unwrap().module).unwrap();vm
}
fn export(r:&mut ModuleRegistry,id:ModuleId,name:&str){r.add_export(id,ExportEntry{exported_name:name.into(),local_binding:name.into()}).unwrap();}
fn import(r:&mut ModuleRegistry,id:ModuleId,target:ModuleId,name:&str,local:&str){r.add_import(id,ImportEntry{module:target,imported_name:name.into(),local_binding:local.into()}).unwrap();}
#[test] fn reads_live_export_after_mutation(){
    let mut r=ModuleRegistry::new();
    let a=unit(&mut r,"export let n=1;export function inc(){n++;}");
    export(&mut r,a,"n");export(&mut r,a,"inc");
    let b=unit(&mut r,"import {n as x,inc} from './a.js';let before=x;inc();before===1&&x===2&&typeof globalThis.n==='undefined';");
    import(&mut r,b,a,"n","x");import(&mut r,b,a,"inc","inc");
    assert_eq!(vm().run_linked_modules(&mut r,b),Ok(Value::Bool(true)));
    assert_eq!(r.get(a).unwrap().status,ModuleStatus::Evaluated);
}
#[test] fn import_is_immutable(){
    let mut r=ModuleRegistry::new();let a=unit(&mut r,"export let n=7;");export(&mut r,a,"n");
    let b=unit(&mut r,"import {n} from './a.js';let ok=false;try{n=9;}catch(e){ok=e instanceof TypeError;}ok&&n===7;");
    import(&mut r,b,a,"n","n");assert_eq!(vm().run_linked_modules(&mut r,b),Ok(Value::Bool(true)));
}
#[test] fn reexport_preserves_original_binding(){
    let mut r=ModuleRegistry::new();let a=unit(&mut r,"export let n=7;export function inc(){n++;}");export(&mut r,a,"n");export(&mut r,a,"inc");
    let b=unit(&mut r,"export {n as value,inc} from './a.js';");
    for (name,out) in [("n","value"),("inc","inc")]{r.add_indirect_export(b,IndirectExport{module:a,imported_name:name.into(),exported_name:out.into()}).unwrap();}
    let c=unit(&mut r,"import {value,inc} from './b.js';inc();value===8;");
    import(&mut r,c,b,"value","value");import(&mut r,c,b,"inc","inc");
    assert_eq!(vm().run_linked_modules(&mut r,c),Ok(Value::Bool(true)));
}
#[test] fn closure_observes_live_import(){
    let mut r=ModuleRegistry::new();let a=unit(&mut r,"export let n=1;export function inc(){n++;}");export(&mut r,a,"n");export(&mut r,a,"inc");
    let b=unit(&mut r,"import {n,inc} from './a.js';let read=()=>n;let before=read();inc();before===1&&read()===2;");
    import(&mut r,b,a,"n","n");import(&mut r,b,a,"inc","inc");
    assert_eq!(vm().run_linked_modules(&mut r,b),Ok(Value::Bool(true)));
}
#[test] fn cyclic_hoisted_functions_are_available(){
    let mut r=ModuleRegistry::new();
    let a=unit(&mut r,"import {get} from './b.js';export function answer(){return 7;}get()===7;");
    let b=unit(&mut r,"import {answer} from './a.js';export function get(){return answer();}if(answer()!==7)throw 9;");
    export(&mut r,a,"answer");export(&mut r,b,"get");
    import(&mut r,a,b,"get","get");import(&mut r,b,a,"answer","answer");
    assert_eq!(vm().run_linked_modules(&mut r,a),Ok(Value::Bool(true)));
    assert_eq!(r.get(a).unwrap().status,ModuleStatus::Evaluated);assert_eq!(r.get(b).unwrap().status,ModuleStatus::Evaluated);
}
#[test] fn cyclic_import_tdz_and_var_hoist(){
    let mut r=ModuleRegistry::new();
    let a=unit(&mut r,"import {ok} from './b.js';export let x=7;export var y=8;ok()&&x===7&&y===8;");
    let b=unit(&mut r,"import {x,y} from './a.js';let t=false;try{x;}catch(e){t=e instanceof ReferenceError;}let v=y===undefined;export function ok(){return t&&v&&x===7&&y===8;}");
    for name in ["x","y"]{export(&mut r,a,name);import(&mut r,b,a,name,name);}
    export(&mut r,b,"ok");import(&mut r,a,b,"ok","ok");
    assert_eq!(vm().run_linked_modules(&mut r,a),Ok(Value::Bool(true)));
}
