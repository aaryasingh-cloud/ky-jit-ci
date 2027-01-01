use jx_ir::reference::interpreter::Value;
use jx_ir::vm::source::run_source_vm;
use jx_ir::vm::semantic_property::SemanticPropertyOp as Op;
use jx_ir::vm::ops_async::BuiltinOutcome;

fn direct(out:BuiltinOutcome)->Value{
 match out { BuiltinOutcome::Direct(v)=>v, other=>panic!("unexpected async result: {other:?}") }
}

#[test]
fn canonical_semantics_property_get_set_has_delete_own_descriptor() {
 let (_,mut vm)=run_source_vm("return 1;").expect("verified source");
 let module=vm.module.as_ref().unwrap().clone();
 let obj=vm.vm_new_object().unwrap();
 let key=Value::String("alpha".into());
 assert_eq!(direct(vm.vm_semantic_property(&module,Op::OrdinarySet,obj.clone(),key.clone(),Value::Int(27),None).unwrap()),Value::Bool(true));
 assert_eq!(direct(vm.vm_semantic_property(&module,Op::OrdinaryGet,obj.clone(),key.clone(),Value::Undefined,None).unwrap()),Value::Int(27));
 assert_eq!(direct(vm.vm_semantic_property(&module,Op::HasProperty,obj.clone(),key.clone(),Value::Undefined,None).unwrap()),Value::Bool(true));
 let desc=direct(vm.vm_semantic_property(&module,Op::GetOwnProperty,obj.clone(),key.clone(),Value::Undefined,None).unwrap());
 assert_eq!(vm.vm_get_prop(desc,Value::String("value".into())).unwrap(),Value::Int(27));
 assert_eq!(direct(vm.vm_semantic_property(&module,Op::Delete,obj.clone(),key.clone(),Value::Undefined,None).unwrap()),Value::Bool(true));
 assert_eq!(direct(vm.vm_semantic_property(&module,Op::HasProperty,obj.clone(),key,Value::Undefined,None).unwrap()),Value::Bool(false));
}

#[test]
fn canonical_semantics_prototype_define_and_property_key() {
 let (_,mut vm)=run_source_vm("return 1;").expect("verified source");
 let module=vm.module.as_ref().unwrap().clone();
 let obj=vm.vm_new_object().unwrap();
 let proto=vm.vm_new_object().unwrap();
 assert_eq!(direct(vm.vm_semantic_property(&module,Op::SetPrototypeOf,obj.clone(),Value::Undefined,proto.clone(),None).unwrap()),Value::Bool(true));
 assert_eq!(direct(vm.vm_semantic_property(&module,Op::GetPrototypeOf,obj.clone(),Value::Undefined,Value::Undefined,None).unwrap()),proto);
 let desc=vm.vm_new_object().unwrap();
 vm.vm_set_prop(desc.clone(),Value::String("value".into()),Value::String("hello".into())).unwrap();
 vm.vm_set_prop(desc.clone(),Value::String("writable".into()),Value::Bool(true)).unwrap();
 vm.vm_set_prop(desc.clone(),Value::String("configurable".into()),Value::Bool(true)).unwrap();
 let defined=vm.vm_semantic_property(&module,Op::DefineOwnProperty,obj.clone(),Value::String("k".into()),desc,None).unwrap();
 assert_eq!(direct(defined),Value::Bool(true));
 assert_eq!(direct(vm.vm_semantic_property(&module,Op::OrdinaryGet,obj,Value::String("k".into()),Value::Undefined,None).unwrap()),Value::String("hello".into()));
 assert_eq!(direct(vm.vm_semantic_property(&module,Op::ToPropertyKey,Value::Undefined,Value::Int(17),Value::Undefined,None).unwrap()),Value::String("17".into()));
}

#[test]
fn canonical_to_property_key_preserves_symbol_unicode_and_negative_zero(){
 use jx_ir::vm::semantic_property::vm_primitive_to_property_key as key;
 assert_eq!(key(Value::Symbol(7)).unwrap(),Value::Symbol(7));
 assert_eq!(key(Value::Float(-0.0)).unwrap(),Value::String("0".into()));
 assert_eq!(key(Value::Number(2147483648.0)).unwrap(),Value::String("2147483648".into()));
 assert_eq!(key(Value::Utf16String(vec![0xd800].into())).unwrap(),Value::Utf16String(vec![0xd800].into()));
}
