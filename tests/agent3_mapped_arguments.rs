use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn bidirectional_alias(){check("function f(a){arguments[0]=2;if(a!==2)return false;a=3;return arguments[0]===3;}return f(1);");}
#[test] fn escaped_alias(){check("function f(a){return {args:arguments,set:function(v){a=v;},get:function(){return a;}};}var x=f(1);x.set(2);if(x.args[0]!==2)return false;x.args[0]=3;return x.get()===3;");}
#[test] fn duplicate_parameter_last_only(){check("function f(a,a){arguments[0]=7;if(a!==2)return false;arguments[1]=8;return a===8&&arguments[0]===7;}return f(1,2);");}
#[test] fn missing_duplicate_does_not_map_first(){check("function f(a,a){arguments[0]=7;return a===undefined&&arguments[0]===7;}return f(1);");}
#[test] fn deletion_severs_alias(){check("function f(a){delete arguments[0];a=2;arguments[0]=3;return a===2&&arguments[0]===3;}return f(1);");}
#[test] fn descriptor_value_and_writable(){check("function f(a){a=4;if(Object.getOwnPropertyDescriptor(arguments,'0').value!==4)return false;Object.defineProperty(arguments,'0',{value:5});if(a!==5)return false;Object.defineProperty(arguments,'0',{writable:false});a=9;return arguments[0]===5;}return f(1);");}
#[test] fn accessor_redefinition_severs_alias(){check("function f(a){Object.defineProperty(arguments,'0',{get:function(){return 7;}});a=9;return arguments[0]===7&&a===9;}return f(1);");}
#[test] fn strict_and_non_simple_unmapped(){check("function f(a){'use strict';arguments[0]=2;return a===1;}function g(a=1){arguments[0]=2;return a===1;}return f(1)&&g(1);");}
#[test] fn arguments_brand_and_iteration(){check("function f(a,b){a=3;var sum=0;for(var x of arguments){sum+=x;}return sum===5&&!Array.isArray(arguments)&&Object.prototype.toString.call(arguments)==='[object Arguments]';}return f(1,2);");}
#[test] fn freeze_snapshots_alias(){check("function f(a){a=4;Object.freeze(arguments);a=7;return arguments[0]===4&&a===7;}return f(1);");}
#[test] fn mapped_environment_survives_compacting_gc(){
    use jx_ir::vm::source::run_source_vm;
    let (_,mut vm)=run_source_vm("function f(a){return arguments;}var keep=f(2);return true;").expect("VM source");
    let env=vm.global_env.clone().expect("global env");
    let Value::Object(args)=vm.vm_get_prop(env,Value::String("keep".into())).unwrap() else {panic!("arguments object")};
    let map=vm.heap.arguments_map(args).expect("parameter map").clone();
    let shape=vm.heap.get(map.env).shape_id;
    for _ in 0..3000 {vm.heap.allocate(shape,0);}
    let stats=vm.collect_garbage(&[]);
    assert!(stats.compacted);
    let Value::Object(args)=vm.vm_get_prop(vm.global_env.clone().unwrap(),Value::String("keep".into())).unwrap() else {panic!("remapped arguments object")};
    assert_eq!(vm.heap.mapped_argument_value(args,"0"),Some(Value::Int(2)));
    assert!(vm.vm_set_prop(Value::Object(args),Value::String("0".into()),Value::Int(6)).unwrap());
    assert_eq!(vm.heap.mapped_argument_value(args,"0"),Some(Value::Int(6)));
}
#[test] fn rejected_descriptor_preserves_alias(){check("function f(a){Object.defineProperty(arguments,'0',{configurable:false});var ok=false;try{Object.defineProperty(arguments,'0',{get:function(){return 7;}});}catch(e){ok=e.name==='TypeError';}a=5;return ok&&arguments[0]===5;}return f(1);");}
#[test] fn missing_actual_argument_is_not_mapped(){check("function f(a,b){arguments[1]=7;return b===undefined&&arguments[1]===7;}return f(1);");}
#[test] fn shape_transitions_preserve_other_aliases(){check("function f(a,b){Object.defineProperty(arguments,'0',{get:function(){return 7;}});delete arguments[0];arguments.extra=8;b=9;return arguments[1]===9&&Object.prototype.toString.call(arguments)==='[object Arguments]';}return f(1,2);");}
#[test] fn verifier_rejects_malformed_parameter_mapping(){
    let prog=jx_ir::frontend::parse("function f(a){return arguments;}f(1);").unwrap();
    let mut module=jx_ir::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog).unwrap().module;
    let f=module.functions.iter_mut().find(|f|f.name.contains("«mapped-args:")).expect("mapped function metadata");
    let start=f.name.find("«mapped-args:").unwrap();
    f.name.truncate(start);
    f.name.push_str("«mapped-args:2:[]»f");
    assert!(jx_ir::vm::verify_module(&module).is_err());
}
#[test] fn strict_arguments_brand_and_descriptor(){check("function f(a){'use strict';var d=Object.getOwnPropertyDescriptor(arguments,'callee');return !Array.isArray(arguments)&&Object.prototype.toString.call(arguments)==='[object Arguments]'&&d.configurable===false&&d.enumerable===false&&typeof d.get==='function'&&d.get===d.set;}return f(1);");}
#[test] fn strict_callee_read_and_write_throw(){check("function f(){'use strict';var n=0;try{arguments.callee;}catch(e){if(e.name==='TypeError')n++;}try{arguments.callee=1;}catch(e){if(e.name==='TypeError')n++;}return n===2;}return f();");}
#[test] fn non_simple_sloppy_callee_is_poisoned(){check("function f(a=1){try{arguments.callee=4;}catch(e){return e.name==='TypeError';}return false;}return f();");}
#[test] fn parameterless_sloppy_callee_and_brand(){check("function f(){return arguments.callee===f&&!Array.isArray(arguments)&&Object.prototype.toString.call(arguments)==='[object Arguments]';}return f();");}
#[test] fn direct_eval_can_see_arguments(){check("function f(a){eval('arguments[0]=4');return a===4;}return f(1);");}
#[test] fn strict_arguments_length_is_not_array_length(){check("function f(a){'use strict';arguments[4]=5;return arguments.length===1&&arguments[4]===5;}return f(1);");}
#[test] fn non_simple_arguments_iteration(){check("function f(a=1){var n=0;for(var x of arguments)n+=x;return n===6&&!Array.isArray(arguments);}return f(2,4);");}
#[test] fn numeric_setter_redefinition_invokes_setter(){check("function f(a){var n=0;Object.defineProperty(arguments,'0',{set:function(v){n++;},enumerable:true,configurable:true});arguments[0]=7;return n===1&&a===0&&arguments[0]===undefined;}return f(0);");}
#[test] fn arguments_iterator_has_array_values_identity(){check("function f(a){var d=Object.getOwnPropertyDescriptor(arguments,Symbol.iterator);return d.value===[1][Symbol.iterator]&&d.writable&&!d.enumerable&&d.configurable;}return f(1);");}
