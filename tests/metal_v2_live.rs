//! Real LLVM machine-code -> JX-VM V2 execution, not a constructed fixture.
//! The JIT emits native instructions, stores actual values to stack spills,
//! and invokes the installed VM receiver *while the native frame is alive*.
#![cfg(feature = "llvm-backend")]

use jx_ir::backend::llvm::native_v2::MetalV2ScalarRegion;
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::verify::verify_module;

fn module_for(constants:Vec<Constant>, instrs:Vec<Instr>, registers:u32)->BytecodeModule {
    let markers = instrs.iter().enumerate().flat_map(|(index, inst)| {
        let op=inst.opcode();
        let pc=Pc::new(0,index as u32);
        let mut markers=Vec::new();
        if op.may_allocate(){markers.push(Marker{pc,kind:MarkerKind::Alloc});}
        if op.may_call(){markers.push(Marker{pc,kind:MarkerKind::Call});}
        if op.is_safepoint(){markers.push(Marker{pc,kind:MarkerKind::Safepoint});}
        markers
    }).collect();
    let module=BytecodeModule::new(vec![BytecodeFunction {
        name:"<main>".into(),param_count:0,register_count:registers,
        constants,blocks:vec![Block{instrs}],
        handlers:vec![],markers,src_map:vec![],
    }],0);
    verify_module(&module).expect("valid verified register bytecode");
    module
}

#[test]
fn compiled_v2_actual_add_state_and_exact_non_entry_pc_resume() {
    let m=module_for(vec![Constant::Int(19),Constant::Int(23)],
        vec![
            Instr::Const{dst:0,k:0},Instr::Const{dst:1,k:1},
            Instr::Add{dst:2,a:0,b:1},Instr::Ret{val:2},
        ],3);
    let scalar=MetalV2ScalarRegion::compile(&m).unwrap();
    assert!(scalar.llvm_ir().contains("add nsw i32"));
    assert!(scalar.llvm_ir().contains("@llvm.frameaddress(i32 0)"));
    assert!(scalar.llvm_ir().contains("@jx_v2_runtime_transfer"));
    let mut vm=Interpreter::new();
    // This MUST be an actual JIT'd LLVM function invocation, and the native
    // receiver must install the next bytecode instruction, not rerun Const/Add.
    assert_eq!(scalar.run_and_resume(&m,&mut vm),Ok(Value::Int(42)));
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    assert_eq!(vm.heap.active_root_count(),0);
}

#[test]
fn compiled_v2_negative_zero_is_preserved_bit_exact_after_native_spill() {
    let m=module_for(vec![Constant::Float(-0.0)],
        vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}],1);
    let region=MetalV2ScalarRegion::compile(&m).unwrap();
    let mut vm=Interpreter::new();
    let Value::Float(actual)=region.run_and_resume(&m,&mut vm).unwrap() else {
        panic!("native-to-VM value variant changed")
    };
    assert_eq!(actual.to_bits(),(-0.0f64).to_bits());
}

#[test]
fn compiled_v2_nan_payload_is_not_lost_to_float_partial_eq() {
    let bits=0x7ff8_0000_0000_1eaf;
    let m=module_for(vec![Constant::Float(f64::from_bits(bits))],
        vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}],1);
    let region=MetalV2ScalarRegion::compile(&m).unwrap();
    let mut vm=Interpreter::new();
    let Value::Float(actual)=region.run_and_resume(&m,&mut vm).unwrap() else {
        panic!("native-to-VM NaN type changed")
    };
    assert_eq!(actual.to_bits(),bits);
}

#[test]
fn compiled_v2_signed_i32_arithmetic_reconstructs_from_executed_machine_code() {
    let m=module_for(vec![Constant::Int(-32),Constant::Int(8)],
        vec![Instr::Const{dst:0,k:0},Instr::Const{dst:1,k:1},
             Instr::Add{dst:2,a:0,b:1},Instr::Ret{val:2}],3);
    let compiled=MetalV2ScalarRegion::compile(&m).unwrap();
    let mut vm=Interpreter::new();
    assert_eq!(compiled.run_and_resume(&m,&mut vm),Ok(Value::Int(-24)));
}

#[test]
fn compiled_v2_rejects_unproven_numeric_widening_before_native_execution() {
    let m=module_for(vec![Constant::Int(i32::MAX as i64),Constant::Int(2)],
        vec![Instr::Const{dst:0,k:0},Instr::Const{dst:1,k:1},
             Instr::Add{dst:2,a:0,b:1},Instr::Ret{val:2}],3);
    assert!(MetalV2ScalarRegion::compile(&m).unwrap_err().contains("widen"));
    let mut vm=Interpreter::new();
    // Rejection before native execution leaves the generic path permitted.
    // It must still handle the correctly widened ECMAScript Number.
    assert!(vm.run(&m).is_ok());
}

#[test]
fn compiled_v2_rejects_stale_installed_bytecode_and_does_not_execute() {
    let m1=module_for(vec![Constant::Int(15)],
        vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}],1);
    let m2=module_for(vec![Constant::Int(16)],
        vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}],1);
    let compiled=MetalV2ScalarRegion::compile(&m1).unwrap();
    let mut vm=Interpreter::new();
    assert!(compiled.run_and_resume(&m2,&mut vm).unwrap_err().contains("identity"));
    assert_eq!(vm.run(&m2),Ok(Value::Int(16)));
}

#[test]
fn compiled_v2_declines_object_root_and_does_not_cast_semantic_index_to_handle() {
    let m=module_for(vec![Constant::Int(7)],
        vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}],1);
    let compiled=MetalV2ScalarRegion::compile(&m).unwrap();
    let mut vm=Interpreter::new();
    let shape=vm.object_shape();
    let obj=vm.heap.allocate(shape,0);
    vm.global_env=Some(Value::Object(obj));
    assert!(compiled.run_and_resume(&m,&mut vm).unwrap_err().contains("live or foreign"));
    assert_eq!(vm.heap.active_root_count(),0);
}

/// Real native entry block raises the original JS scalar from an LLVM
/// spill. The existing VM's own handler graph executes the catch/finally;
/// the compiled Throw opcode is not replayed.
fn throw_module(finally: bool) -> BytecodeModule {
    use jx_ir::vm::bytecode::{Handler, MarkerKind};
    let blocks = if finally {
        vec![
            Block { instrs: vec![Instr::Const{dst:0,k:0},Instr::Throw{val:0}] },
            Block { instrs: vec![Instr::Catch{dst:4},Instr::Ret{val:4}] },
            Block { instrs: vec![
                Instr::Catch{dst:1},Instr::Const{dst:2,k:1},
                Instr::Add{dst:3,a:1,b:2},Instr::Throw{val:3},
            ]},
        ]
    }else{
        vec![
            Block { instrs:vec![Instr::Const{dst:0,k:0},Instr::Throw{val:0}] },
            Block { instrs:vec![Instr::Catch{dst:1},Instr::Ret{val:1}] },
        ]
    };
    let handlers = if finally {
        vec![
            Handler{start:Pc::new(0,0),end:Pc::new(0,2),
                    handler:Pc::new(2,0),catch_reg:1},
            Handler{start:Pc::new(2,0),end:Pc::new(2,4),
                    handler:Pc::new(1,0),catch_reg:4},
        ]
    }else{
        vec![Handler{start:Pc::new(0,0),end:Pc::new(0,2),
                     handler:Pc::new(1,0),catch_reg:1}]
    };
    let mut markers=Vec::new();
    for (b,block) in blocks.iter().enumerate(){
        for (i,instr) in block.instrs.iter().enumerate(){
            let pc=Pc::new(b as u32,i as u32);
            let op=instr.opcode();
            if matches!(instr,Instr::Catch{..}) {
                markers.push(Marker{pc,kind:MarkerKind::CatchHandler});
            }
            if op.may_allocate(){markers.push(Marker{pc,kind:MarkerKind::Alloc});}
            if op.may_call(){markers.push(Marker{pc,kind:MarkerKind::Call});}
            if op.is_safepoint(){markers.push(Marker{pc,kind:MarkerKind::Safepoint});}
        }
    }
    let module=BytecodeModule::new(vec![BytecodeFunction {
        name:"<main>".into(),param_count:0,register_count:if finally{5}else{2},
        constants:vec![Constant::Int(5),Constant::Int(100)],
        blocks,handlers,markers,src_map:vec![],
    }],0);
    verify_module(&module).expect("native Throw test must have actual verified handlers");
    module
}

#[test]
fn compiled_v2_native_throw_enters_real_vm_catch_without_rethrowing() {
    let m=throw_module(false);
    let region=MetalV2ScalarRegion::compile(&m).unwrap();
    assert!(region.llvm_ir().contains("i32 2, i64 1, i32 0"));
    let mut vm=Interpreter::new();
    assert_eq!(region.run_and_resume(&m,&mut vm),Ok(Value::Int(5)));
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
}

#[test]
fn compiled_v2_native_throw_runs_existing_finally_and_outer_catch() {
    let m=throw_module(true);
    let region=MetalV2ScalarRegion::compile(&m).unwrap();
    let mut vm=Interpreter::new();
    assert_eq!(region.run_and_resume(&m,&mut vm),Ok(Value::Int(105)));
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
}

#[test]
fn compiled_v2_native_uncaught_throw_fails_closed_and_forbids_replay() {
    let m=module_for(vec![Constant::Int(91)],
       vec![Instr::Const{dst:0,k:0},Instr::Throw{val:0}],1);
    let region=MetalV2ScalarRegion::compile(&m).unwrap();
    let mut vm=Interpreter::new();
    assert!(region.run_and_resume(&m,&mut vm).is_err());
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
}

/// The *executed native CALL instruction* invokes the existing register VM
/// to run a real verified JavaScript closure (not a Rust fixture's counter).
/// Its returned i32 flows into a compiled physical spill. The V2 transfer
/// must describe AfterCall(origin), then the VM executes Ret and cannot
/// replay that guest call.
fn guest_call_module() -> BytecodeModule {
    let main=BytecodeFunction {
        name:"<main>".into(),param_count:0,register_count:2,
        constants:vec![],
        blocks:vec![Block{instrs:vec![
            Instr::Closure{dst:1,fid:1},
            Instr::Call{dst:0,callee:1,args:vec![]},
            Instr::Ret{val:0},
        ]}],
        handlers:vec![],
        markers:vec![
            Marker{pc:Pc::new(0,0),kind:MarkerKind::Alloc},
            Marker{pc:Pc::new(0,1),kind:MarkerKind::Alloc},
            Marker{pc:Pc::new(0,1),kind:MarkerKind::Call},
        ],
        src_map:vec![],
    };
    let guest=BytecodeFunction {
        name:"guest".into(),param_count:0,register_count:1,
        constants:vec![Constant::Int(81)],
        blocks:vec![Block{instrs:vec![
            Instr::Const{dst:0,k:0},Instr::Ret{val:0},
        ]}],
        handlers:vec![],markers:vec![],src_map:vec![],
    };
    let m=BytecodeModule::new(vec![main,guest],0);
    verify_module(&m).expect("compiled native guest callback must be real verified JX-VM bytecode");
    m
}

#[test]
fn compiled_v2_calls_existing_guest_vm_once_and_resumes_after_call() {
    let m=guest_call_module();
    let region=MetalV2ScalarRegion::compile(&m).unwrap();
    assert!(region.llvm_ir().contains("@jx_v2_guest_call"));
    assert!(region.llvm_ir().contains("call i64 @jx_v2_guest_call"));
    let mut vm=Interpreter::new();
    assert_eq!(region.run_and_resume(&m,&mut vm),Ok(Value::Int(81)));
    // The compiled function accepted only one actual guest-call event and
    // one V2 transfer; a second attempt to enter JS would repeat an effect.
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    assert_eq!(vm.heap.active_root_count(),0);
}

#[test]
fn compiled_v2_refuses_unproven_guest_functions_before_native_entry() {
    let mut m=guest_call_module();
    // Changed semantic result (non-integer); the target no longer satisfies
    // the explicitly checked scalar, no-root, no-suspension guest summary.
    m.functions[1].constants[0]=Constant::Str("dynamic".into());
    verify_module(&m).unwrap();
    assert!(MetalV2ScalarRegion::compile(&m).unwrap_err().contains("summary"));
}


#[test]
fn compiled_v2_new_ordinary_object_is_same_native_gc_owner_as_vm() {
    let m=module_for(vec![],
        vec![Instr::NewObject{dst:0},Instr::Ret{val:0}],1);
    let compiled=MetalV2ScalarRegion::compile(&m).expect("verified native object allocation");
    assert!(compiled.llvm_ir().contains("call i64 @jx_v2_allocate_ordinary"));
    let mut vm=Interpreter::new();
    let Value::Object(obj)=compiled.run_and_resume(&m,&mut vm).unwrap() else {
        panic!("native compiled object identity did not survive VM continuation");
    };
    assert!(vm.heap.physically_owned_ordinary_count()>=1);
    let physical=vm.heap.pin_physical_root(obj).expect("native GC owns the ordinary VM object");
    assert!(vm.heap.native_physical_heap().unwrap().resolve_native_handle(physical).is_some());
    assert!(vm.heap.native_physical_heap_mut().unwrap().release_native_handle(physical));
    assert_eq!(vm.heap.active_root_count(),0,"native entry aliases and canonical receipts must be relinquished");
    vm.vm_set_prop(Value::Object(obj),Value::String("afterMetal".into()),Value::Int(88))
        .unwrap();
    assert_eq!(vm.vm_get_prop(Value::Object(obj),Value::String("afterMetal".into())),
        Ok(Value::Int(88)));
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
}

#[test]
fn compiled_v2_native_property_mutation_survives_real_native_moving_gc_and_vm_resume() {
    let m=module_for(
        vec![Constant::Str("count".into()),Constant::Int(41)],
        vec![
            Instr::NewObject{dst:0},
            Instr::Str{dst:1,k:0},
            Instr::Const{dst:2,k:1},
            Instr::SetProp{dst:3,obj:0,key:1,val:2},
            Instr::GetProp{dst:4,obj:0,key:1},
            Instr::Ret{val:0},
        ],5);
    let compiled=MetalV2ScalarRegion::compile(&m).expect("native own-data-property bridge");
    let ir=compiled.llvm_ir();
    assert!(ir.contains("@jx_v2_allocate_ordinary"));
    assert!(ir.contains("@jx_v2_set_own_int_prop"));
    assert!(ir.contains("@jx_v2_get_own_int_prop"));
    assert!(ir.contains("call i32 @jx_v2_native_gc_poll"));
    let mut vm=Interpreter::new();
    let Value::Object(obj)=compiled.run_and_resume_with_forced_native_gc(&m,&mut vm)
        .expect("actual native nursery relocation + same VM object identity")
    else{panic!("returned identity is not the allocated ordinary object")};
    assert_eq!(vm.vm_get_prop(Value::Object(obj),Value::String("count".into())),
        Ok(Value::Int(41)),"native helper mutation must reach the same physical ordinary object");
    let alias=vm.heap.pin_physical_root(obj).expect("object remains in the one native GC owner");
    assert!(vm.heap.native_physical_heap().unwrap().resolve_native_handle(alias).is_some());
    assert!(vm.heap.native_physical_heap_mut().unwrap().release_native_handle(alias));
    assert_eq!(vm.heap.active_root_count(),0,"both ownership layers cleaned after actual compiled return");
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
}

#[test]
fn compiled_v2_native_thrown_ordinary_object_preserves_identity_through_vm_catch() {
    let mut m=throw_module(false);
    m.functions[0].blocks[0].instrs[0]=Instr::NewObject{dst:0};
    m.functions[0].markers.push(Marker{pc:Pc::new(0,0),kind:MarkerKind::Alloc});
    verify_module(&m).expect("native object throw with real VM catch handler");
    let compiled=MetalV2ScalarRegion::compile(&m)
        .expect("ordinary object is born as a physically pinned native allocation");
    let mut vm=Interpreter::new();
    let Value::Object(obj)=compiled.run_and_resume(&m,&mut vm)
        .expect("native object thrown into existing JX-VM catch/finally machinery")
    else{panic!("VM Catch did not preserve the original thrown object identity")};
    let root=vm.heap.pin_physical_root(obj).expect("caught object still has native physical owner");
    assert!(vm.heap.native_physical_heap().unwrap().resolve_native_handle(root).is_some());
    assert!(vm.heap.native_physical_heap_mut().unwrap().release_native_handle(root));
    assert_eq!(vm.heap.active_root_count(),0);
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
}

#[test]
fn compiled_v2_two_canonical_objects_alias_and_identity_survive_native_moving_gc() {
    // Two allocations MUST create different JS objects. Mov preserves an
    // alias, and StrictEq must compare the actual native receipt words.
    let m=module_for(
        vec![Constant::Str("count".into()),Constant::Int(41),Constant::Int(72)],
        vec![
            Instr::NewObject{dst:0},
            Instr::Mov{dst:1,src:0},
            Instr::StrictEq{dst:2,a:0,b:1},
            Instr::NewObject{dst:3},
            Instr::StrictEq{dst:4,a:0,b:3},
            Instr::Str{dst:5,k:0},
            Instr::Const{dst:6,k:1},
            Instr::SetProp{dst:7,obj:1,key:5,val:6},
            Instr::Const{dst:8,k:2},
            Instr::SetProp{dst:9,obj:3,key:5,val:8},
            Instr::GetProp{dst:10,obj:0,key:5},
            Instr::GetProp{dst:11,obj:3,key:5},
            Instr::Ret{val:3},
        ],12,
    );
    let compiled=MetalV2ScalarRegion::compile(&m).expect("bounded multi-object native admission");
    assert!(compiled.llvm_ir().matches("@jx_v2_allocate_ordinary(ptr %hostctx)").count()>=2);
    assert!(compiled.llvm_ir().contains("icmp eq i64"));
    let mut vm=Interpreter::new();
    let Value::Object(second)=compiled.run_and_resume_with_forced_native_gc(&m,&mut vm)
        .expect("both native objects must survive independent moving collections")
    else {panic!("object return identity lost")};
    assert_eq!(vm.vm_get_prop(Value::Object(second),Value::String("count".into())),Ok(Value::Int(72)));
    assert_eq!(vm.heap.active_root_count(),0);
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
}

#[test]
fn compiled_v2_multi_object_identity_is_machine_computed_and_vm_consistent() {
    for (alias,expected) in [(true,true),(false,false)] {
        let mut insts=vec![Instr::NewObject{dst:0}];
        if alias {insts.push(Instr::Mov{dst:1,src:0});}
        else {insts.push(Instr::NewObject{dst:1});}
        insts.extend([Instr::StrictEq{dst:2,a:0,b:1},Instr::Ret{val:2}]);
        let m=module_for(vec![],insts,3);
        let compiled=MetalV2ScalarRegion::compile(&m).expect("proven strict object identity");
        let mut vm=Interpreter::new();
        assert_eq!(compiled.run_and_resume_with_forced_native_gc(&m,&mut vm),Ok(Value::Bool(expected)));
        assert_eq!(vm.heap.active_root_count(),0);
        assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    }
}

#[test]
fn f38_preentry_prototype_own_key_must_fall_back_before_native_effects() {
    use jx_ir::backend::metal_dispatch::{
        dispatch_verified_bytecode_v2, VerifiedBytecodeTier
    };
    let m=module_for(
        vec![Constant::Str("count".into()),Constant::Int(41)],
        vec![
            Instr::NewObject{dst:0},Instr::Str{dst:1,k:0},
            Instr::Const{dst:2,k:1},
            Instr::SetProp{dst:3,obj:0,key:1,val:2},
            Instr::GetProp{dst:4,obj:0,key:1},
            Instr::Ret{val:0},
        ],5
    );
    let region=MetalV2ScalarRegion::compile(&m).expect("statically admissible own write");
    let mut vm=Interpreter::new();
    let proto=vm.object_prototype();
    assert_eq!(
        vm.vm_set_prop(Value::Object(proto),Value::String("count".into()),Value::Int(99)),
        Ok(true),
    );
    let physical_before=vm.heap.physically_owned_ordinary_count();
    let preflight_error=region.preflight_vm(&m,&mut vm).unwrap_err();
    assert!(preflight_error.contains("inherited"), "actual preflight refusal: {preflight_error}");
    assert!(region.run_and_resume(&m,&mut vm).unwrap_err().contains("inherited"));
    assert_eq!(vm.heap.physically_owned_ordinary_count(),physical_before,
        "a pre-entry decline must not allocate the guest object");
    // A refusal *before* machine entry permits exact strict-bytecode execution.
    let (returned,tier)=dispatch_verified_bytecode_v2(&m,&mut vm,true)
        .expect("pre-entry shape guard must select VM-only");
    assert!(matches!(tier,VerifiedBytecodeTier::Vm));
    let Value::Object(obj)=returned else {panic!("VM result must be an object")};
    assert_eq!(
        vm.vm_get_prop(Value::Object(obj),Value::String("count".into())),
        Ok(Value::Int(41)),
    );
    assert_eq!(
        vm.vm_get_prop(Value::Object(proto),Value::String("count".into())),
        Ok(Value::Int(99)),
        "inherited property must remain untouched",
    );
    assert_eq!(vm.heap.active_root_count(),0,"preflight must not leak canonical receipts");
}

#[test]
fn f38_preentry_rejects_inherited_accessor_slot_without_dispatching_it() {
    let m=module_for(
        vec![Constant::Str("count".into()),Constant::Int(1)],
        vec![
            Instr::NewObject{dst:0},Instr::Str{dst:1,k:0},
            Instr::Const{dst:2,k:1},Instr::SetProp{dst:3,obj:0,key:1,val:2},
            Instr::Ret{val:0},
        ],4,
    );
    let region=MetalV2ScalarRegion::compile(&m).expect("literal key compiles");
    let mut vm=Interpreter::new();
    let proto=vm.object_prototype();
    vm.vm_define_field(
        Value::Object(proto),Value::String("«set»count".into()),Value::Undefined
    ).expect("install inert internal accessor-shaped slot for structural guard");
    let preflight_error=region.preflight_vm(&m,&mut vm).unwrap_err();
    assert!(preflight_error.contains("inherited"), "actual preflight refusal: {preflight_error}");
    assert!(region.run_and_resume(&m,&mut vm).is_err());
    assert_eq!(vm.heap.active_root_count(),0);
}

#[test]
fn f38_preentry_rejects_exotic_prototype_before_native_guest_effects() {
    use jx_ir::runtime::object::set_proto_link;
    let m=module_for(vec![Constant::Str("count".into()),Constant::Int(1)],vec![
        Instr::NewObject{dst:0},Instr::Str{dst:1,k:0},
        Instr::Const{dst:2,k:1},Instr::SetProp{dst:3,obj:0,key:1,val:2},
        Instr::Ret{val:0},
    ],4);
    let native=MetalV2ScalarRegion::compile(&m).expect("compile own-data path");
    let mut vm=Interpreter::new();
    let proto=vm.object_prototype();
    let exotic_shape=vm.heap.create_shape("Proxy".into(),vec![],vec![],0,
        jx_ir::ir::types::ElemKind::PackedObject);
    let exotic=vm.heap.allocate(exotic_shape,0);
    set_proto_link(vm.heap.get_mut(proto),Some(exotic));
    let count=vm.heap.physically_owned_ordinary_count();
    let e=native.preflight_vm(&m,&mut vm).unwrap_err();
    assert!(e.contains("exotic"),"{e}");
    assert!(native.run_and_resume(&m,&mut vm).unwrap_err().contains("exotic"));
    assert_eq!(vm.heap.physically_owned_ordinary_count(),count,
        "native entry refused before allocation or own-property effects");
    assert_eq!(vm.heap.active_root_count(),0);
}

#[test]
fn f38_preentry_rejects_unsupported_prototype_chain_without_native_effects() {
    use jx_ir::runtime::object::set_proto_link;
    let m=module_for(vec![Constant::Str("count".into()),Constant::Int(1)],vec![
        Instr::NewObject{dst:0},Instr::Str{dst:1,k:0},
        Instr::Const{dst:2,k:1},Instr::SetProp{dst:3,obj:0,key:1,val:2},
        Instr::Ret{val:0},
    ],4);
    let native=MetalV2ScalarRegion::compile(&m).expect("compile own-data path");
    let mut vm=Interpreter::new();
    let mut previous=vm.object_prototype();
    for _ in 0..70 {
        let Value::Object(next)=vm.vm_new_object().expect("ordinary proto chain") else {
            panic!("new object must have semantic ObjectRef")
        };
        set_proto_link(vm.heap.get_mut(previous),Some(next));
        previous=next;
    }
    set_proto_link(vm.heap.get_mut(previous),None);
    let count=vm.heap.physically_owned_ordinary_count();
    let e=native.preflight_vm(&m,&mut vm).unwrap_err();
    assert!(e.contains("unbounded"),"{e}");
    assert!(native.run_and_resume(&m,&mut vm).unwrap_err().contains("unbounded"));
    assert_eq!(vm.heap.physically_owned_ordinary_count(),count,
        "no extra allocation after pre-entry prototype-chain refusal");
    assert_eq!(vm.heap.active_root_count(),0);
}

#[test]
fn f38_eight_native_allocations_survive_forced_moving_gc_and_exact_vm_handoff() {
    // Eight source-order LLVM allocations occupy distinct physical roots;
    // each poll relocates its live object while all earlier roots survive.
    // Real machine receipt identity, own writes and exact VM return all need
    // to agree with strict VM-only execution. This is not a simulated heap.
    let mut instrs=(0..8).map(|dst|Instr::NewObject{dst}).collect::<Vec<_>>();
    instrs.extend([
        Instr::Str{dst:8,k:0},Instr::Const{dst:9,k:1},
        Instr::SetProp{dst:10,obj:0,key:8,val:9},
        Instr::SetProp{dst:11,obj:7,key:8,val:9},
        Instr::GetProp{dst:12,obj:0,key:8},
        Instr::GetProp{dst:13,obj:7,key:8},
        Instr::StrictEq{dst:14,a:0,b:7},
        Instr::Ret{val:7},
    ]);
    let m=module_for(vec![Constant::Str("count".into()),Constant::Int(83)],instrs,15);
    let native=MetalV2ScalarRegion::compile(&m)
        .expect("exact eight-object native stack/root proof");
    assert_eq!(native.llvm_ir().matches("call i64 @jx_v2_allocate_ordinary(ptr %hostctx)").count(),8);
    let mut vm=Interpreter::new();
    let Value::Object(native_object)=native.run_and_resume_with_forced_native_gc(&m,&mut vm)
        .expect("eight native objects must survive real nursery collections")
    else {panic!("native return must retain canonical ObjectRef")};
    assert_eq!(vm.vm_get_prop(Value::Object(native_object),Value::String("count".into())),
        Ok(Value::Int(83)));
    assert_eq!(vm.heap.active_root_count(),0,"no leaked canonical root receipts");
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    let mut baseline=Interpreter::new();
    let Value::Object(expected)=baseline.run(&m).expect("strict VM control")
    else {panic!("VM-only returned non-object")};
    assert_eq!(baseline.vm_get_prop(Value::Object(expected),Value::String("count".into())),
        Ok(Value::Int(83)));
}

#[test]
fn f39_eight_live_canonical_roots_survive_own_guard_deopt_without_replay() {
    // Create eight semantic objects in real LLVM, mutate the last one,
    // relocate nursery at every native allocation safepoint, then fail the
    // own-slot guard and reconstruct the VM before the observable GetProp.
    let mut instructions=(0..8).map(|dst|Instr::NewObject{dst}).collect::<Vec<_>>();
    instructions.extend([
        Instr::Str{dst:8,k:0},Instr::Const{dst:9,k:1},
        Instr::SetProp{dst:10,obj:7,key:8,val:9},
        Instr::Str{dst:11,k:2},
        Instr::GetProp{dst:12,obj:7,key:11}, // native guard exits before this read
        Instr::Ret{val:7},
    ]);
    let m=module_for(vec![Constant::Str("count".into()),Constant::Int(83),
        Constant::Str("absent".into())],instructions,13);
    let native=MetalV2ScalarRegion::compile(&m)
        .expect("F39 bounded deopt with eight native-held objects");
    assert!(native.llvm_ir().contains("@jx_v2_guard_own_missing"));
    let mut vm=Interpreter::new();
    let Value::Object(result)=native.run_and_resume_with_forced_native_gc(&m,&mut vm)
        .expect("eight roots, moving GC, guarded deopt and VM continuation")
    else {panic!("semantic native-to-VM return identity lost")};
    assert_eq!(vm.vm_get_prop(Value::Object(result),Value::String("count".into())),Ok(Value::Int(83)));
    assert_eq!(vm.vm_get_prop(Value::Object(result),Value::String("absent".into())),Ok(Value::Undefined));
    assert_eq!(vm.heap.active_root_count(),0,"all eight native owner receipts released");
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    let mut baseline=Interpreter::new();
    let Value::Object(expected)=baseline.run(&m).expect("VM-only F39 control")
    else {panic!("VM-only return is not object")};
    assert_eq!(baseline.vm_get_prop(Value::Object(expected),Value::String("count".into())),Ok(Value::Int(83)));
    assert_eq!(baseline.vm_get_prop(Value::Object(expected),Value::String("absent".into())),Ok(Value::Undefined));
}

#[test]
fn compiled_v2_declines_overwritten_or_too_many_native_roots() {
    let m=module_for(vec![],vec![Instr::NewObject{dst:0},Instr::NewObject{dst:0},Instr::Ret{val:0}],1);
    assert!(MetalV2ScalarRegion::compile(&m).unwrap_err().contains("overwrite"));
    // The eighth root is supported, but a ninth allocation must decline
    // BEFORE any guest allocation or native instruction executes.
    let mut insts=(0..9).map(|dst|Instr::NewObject{dst}).collect::<Vec<_>>();
    insts.push(Instr::Ret{val:8});
    let m=module_for(vec![],insts,9);
    assert!(MetalV2ScalarRegion::compile(&m).unwrap_err().contains("limit"));
}

#[test]
fn f39_real_native_guard_miss_restores_exact_pc_and_canonical_object_without_replay() {
    let m=module_for(vec![Constant::Str("count".into()),Constant::Int(41),Constant::Str("absent".into())],vec![
        Instr::NewObject{dst:0},
        Instr::Str{dst:1,k:0},
        Instr::Const{dst:2,k:1},
        Instr::SetProp{dst:3,obj:0,key:1,val:2},
        Instr::Str{dst:4,k:2},
        Instr::GetProp{dst:5,obj:0,key:4}, // actual native guard fails here
        Instr::Ret{val:0},
    ],6);
    let native=MetalV2ScalarRegion::compile(&m).expect("F39 exact mid-function guard admission");
    assert!(native.llvm_ir().contains("@jx_v2_guard_own_missing"));
    let mut vm=Interpreter::new();
    let Value::Object(obj)=native.run_and_resume_with_forced_native_gc(&m,&mut vm)
        .expect("native property write, forced moving GC, guard exit, VM continuation")
    else{panic!("VM did not return adopted canonical object")};
    assert_eq!(vm.vm_get_prop(Value::Object(obj),Value::String("count".into())),Ok(Value::Int(41)));
    assert_eq!(vm.vm_get_prop(Value::Object(obj),Value::String("absent".into())),Ok(Value::Undefined));
    assert_eq!(vm.heap.active_root_count(),0,"no leaked native roots on guarded deopt");
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    // VM-only must expose the same return value and own properties.
    let mut control=Interpreter::new();
    let Value::Object(vm_obj)=control.run(&m).expect("strict bytecode control") else {panic!("VM control not object")};
    assert_eq!(control.vm_get_prop(Value::Object(vm_obj),Value::String("count".into())),Ok(Value::Int(41)));
    assert_eq!(control.vm_get_prop(Value::Object(vm_obj),Value::String("absent".into())),Ok(Value::Undefined));
}

#[test]
fn f39_guard_rejects_unproven_exotic_property_before_native_entry() {
    let m=module_for(vec![Constant::Str("__proto__".into())],vec![
        Instr::NewObject{dst:0},Instr::Str{dst:1,k:0},
        Instr::GetProp{dst:2,obj:0,key:1},Instr::Ret{val:2}
    ],3);
    assert!(MetalV2ScalarRegion::compile(&m).is_err(),"exotic key cannot be raw-guarded");
}

#[test]
fn compiled_v2_denies_native_object_access_on_unproven_prototype_key() {
    let m=module_for(vec![Constant::Str("__proto__".into()),Constant::Int(3)],
        vec![
            Instr::NewObject{dst:0},Instr::Str{dst:1,k:0},
            Instr::Const{dst:2,k:1},
            Instr::SetProp{dst:3,obj:0,key:1,val:2},Instr::Ret{val:0},
        ],4);
    let e=MetalV2ScalarRegion::compile(&m).unwrap_err();
    assert!(e.contains("prototype/constructor"),"{e}");
}

/// The V2 path is selected by the shared Metal dispatcher, not invoked
/// directly by a test-only native runtime driver.
#[test]
fn production_metal_dispatcher_runs_live_llvm_v2_then_exact_vm_pc() {
    use jx_ir::backend::metal_dispatch::{
        dispatch_verified_bytecode_v2,VerifiedBytecodeTier
    };
    let m=module_for(vec![Constant::Int(22),Constant::Int(20)],
        vec![
            Instr::Const{dst:0,k:0},Instr::Const{dst:1,k:1},
            Instr::Add{dst:2,a:0,b:1},Instr::Ret{val:2},
        ],3);
    let mut vm=Interpreter::new();
    let (result,tier)=dispatch_verified_bytecode_v2(&m,&mut vm,true).unwrap();
    assert_eq!(tier,VerifiedBytecodeTier::MetalV2);
    assert_eq!(result,Value::Int(42));
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
}

#[test]
fn production_metal_dispatcher_falls_back_only_before_native_entry() {
    use jx_ir::backend::metal_dispatch::{
        dispatch_verified_bytecode_v2,VerifiedBytecodeTier
    };
    let m=module_for(vec![Constant::Int(42)],
        vec![
            Instr::Const{dst:0,k:0},Instr::Mov{dst:1,src:0},
            Instr::Ret{val:1},
        ],2);
    assert!(MetalV2ScalarRegion::compile(&m).is_err());
    let mut vm=Interpreter::new();
    let (result,tier)=dispatch_verified_bytecode_v2(&m,&mut vm,true).unwrap();
    assert_eq!(tier,VerifiedBytecodeTier::Vm);
    assert_eq!(result,Value::Int(42));
    let mut explicitly_vm=Interpreter::new();
    let (result,tier)=dispatch_verified_bytecode_v2(&m,&mut explicitly_vm,false).unwrap();
    assert_eq!(tier,VerifiedBytecodeTier::Vm);
    assert_eq!(result,Value::Int(42));
}

#[test]
fn production_dispatcher_respects_explicit_vm_only_even_when_native_is_admissible() {
    use jx_ir::backend::metal_dispatch::{
        dispatch_verified_bytecode_v2,VerifiedBytecodeTier
    };
    let m=module_for(vec![Constant::Int(14)],
        vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}],1);
    assert!(MetalV2ScalarRegion::compile(&m).is_ok());
    let mut vm=Interpreter::new();
    let (result,tier)=dispatch_verified_bytecode_v2(&m,&mut vm,false).unwrap();
    assert_eq!(tier,VerifiedBytecodeTier::Vm);
    assert_eq!(result,Value::Int(14));
    assert_eq!(vm.heap.active_root_count(),0);
}

#[test]
fn production_dispatcher_rejects_native_uncaught_exception_without_replay() {
    use jx_ir::backend::metal_dispatch::dispatch_verified_bytecode_v2;
    let m=module_for(vec![Constant::Int(404)],
        vec![Instr::Const{dst:0,k:0},Instr::Throw{val:0}],1);
    let mut vm=Interpreter::new();
    let err=dispatch_verified_bytecode_v2(&m,&mut vm,true).unwrap_err();
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"),"{err}");
}

/// Source scripts not yet representable as the closed-world V2 native slice
/// MUST still execute on the production JX bytecode path. They can never
/// receive a fabricated native compatibility credit.
#[test]
fn production_dispatcher_keeps_real_lowered_javascript_on_verified_vm_when_unproven() {
    use jx_ir::backend::metal_dispatch::{
        dispatch_verified_bytecode_v2,VerifiedBytecodeTier
    };
    use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
    let source="let x = 40; x + 2;";
    let program=jx_ir::frontend::parse(source).unwrap();
    let module=BytecodeLowerer::lower_program(&program).unwrap().module;
    assert!(MetalV2ScalarRegion::compile(&module).is_err());
    let mut vm=Interpreter::new();
    let (result,tier)=dispatch_verified_bytecode_v2(&module,&mut vm,true).unwrap();
    assert_eq!(tier,VerifiedBytecodeTier::Vm);
    assert!(!matches!(result,Value::Undefined));
}

/// An actual LLVM CALL invokes the same JX-VM generator entry, parks its
/// activation at GenParamBound, and transfers the returned Generator object
/// through the live V2 scalar spill. Its body must NOT execute until the
/// host resumes the original parked frame. This is a compiled CALLER across
/// VM suspension, not yet native compilation of the generator body.
fn native_generator_guest_module() -> BytecodeModule {
    let main=BytecodeFunction {
        name:"<main>".into(),param_count:0,register_count:2,
        constants:vec![],
        blocks:vec![Block{instrs:vec![
            Instr::Closure{dst:1,fid:1},
            Instr::Call{dst:0,callee:1,args:vec![]},
            Instr::Ret{val:0}
        ]}],
        handlers:vec![],
        markers:vec![
            Marker{pc:Pc::new(0,0),kind:MarkerKind::Alloc},
            Marker{pc:Pc::new(0,1),kind:MarkerKind::Alloc},
            Marker{pc:Pc::new(0,1),kind:MarkerKind::Call},
        ],src_map:vec![],
    };
    let mut guest=BytecodeFunction {
        name:"«gen»nativeGuest".into(),param_count:0,register_count:2,
        constants:vec![Constant::Int(7),Constant::Int(11)],
        blocks:vec![Block{instrs:vec![
            Instr::GenParamBound,
            Instr::Const{dst:0,k:0},
            Instr::Yield{dst:1,val:0},
            Instr::Const{dst:0,k:1},
            Instr::Ret{val:0}
        ]}],handlers:vec![],markers:vec![],src_map:vec![],
    };
    for (i,instr) in guest.blocks[0].instrs.iter().enumerate(){
        let pc=Pc::new(0,i as u32);
        let op=instr.opcode();
        if op.may_allocate(){guest.markers.push(Marker{pc,kind:MarkerKind::Alloc});}
        if op.may_call(){guest.markers.push(Marker{pc,kind:MarkerKind::Call});}
        if op.is_safepoint(){guest.markers.push(Marker{pc,kind:MarkerKind::Safepoint});}
    }
    let m=BytecodeModule::new(vec![main,guest],0);
    verify_module(&m).expect("one actual native-to-VM generator suspension");
    m
}

#[test]
fn compiled_v2_caller_initiates_real_vm_suspended_generator_and_resumes_later() {
    let m=native_generator_guest_module();
    let compiled=MetalV2ScalarRegion::compile(&m)
        .expect("verified machine-callable zero-arg synchronous generator");
    assert!(compiled.llvm_ir().contains("call i64 @jx_v2_guest_generator_call"));
    let mut vm=Interpreter::new();
    let Value::Object(gen)=compiled.run_and_resume(&m,&mut vm)
        .expect("native Call must return the actual parked VM Generator")
    else {panic!("compiled call did not preserve the actual Generator object")};
    assert!(vm.suspended_gens.contains_key(&gen.0));
    assert_eq!(vm.heap.active_root_count(),0);
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    let returned=Value::Object(gen);
    assert_eq!(vm.resume_native_guest_generator_next(&returned,Value::Undefined),
        Ok((Value::Int(7),false)),"first next must execute the parked guest Yield");
    assert_eq!(vm.resume_native_guest_generator_next(&returned,Value::Int(19)),
        Ok((Value::Int(11),true)),"second next must complete the same parked guest");
    assert_eq!(vm.heap.active_root_count(),0);
}

#[test]
fn compiled_v2_generator_guest_call_declines_unproven_yield_effects_before_entry() {
    let mut m=native_generator_guest_module();
    m.functions[1].blocks[0].instrs[3]=Instr::NewObject{dst:0};
    m.functions[1].markers.push(Marker{
        pc:Pc::new(0,3),kind:MarkerKind::Alloc
    });
    verify_module(&m).expect("valid guest generator but unproven allocating body");
    assert!(MetalV2ScalarRegion::compile(&m)
        .unwrap_err().contains("scalar-only no-root summary"));
}

#[test]
fn compiled_generator_body_segments_native_enter_yield_and_reenter_after_suspend() {
    use jx_ir::backend::llvm::native_v2::MetalV2GeneratorSegments;
    let m=native_generator_guest_module();
    let caller=MetalV2ScalarRegion::compile(&m).unwrap();
    let body=MetalV2GeneratorSegments::compile(&m,1).unwrap();
    assert!(body.initial_ir().contains("store volatile i64 7"));
    assert!(body.resumed_ir().contains("store volatile i64 11"));
    assert!(body.initial_ir().contains("call i32 @jx_v2_generator_segment_commit"));
    assert!(body.resumed_ir().contains("call i32 @jx_v2_generator_segment_commit"));
    let mut vm=Interpreter::new();
    let gen=caller.run_and_resume(&m,&mut vm).unwrap();
    let Value::Object(id)=gen else {panic!("native Call returned no Generator identity")};
    assert_eq!(vm.suspended_gens.get(&id.0).unwrap().frame.pc,Pc::new(0,1));
    assert_eq!(body.native_next(&m,&mut vm,&gen,Value::Undefined),
        Ok((Value::Int(7),false)),
        "first real LLVM body segment must execute, then actual VM Yield must park");
    assert_eq!(vm.suspended_gens.get(&id.0).unwrap().frame.pc,Pc::new(0,3));
    assert_eq!(body.native_next(&m,&mut vm,&gen,Value::Int(19)),
        Ok((Value::Int(11),true)),
        "second real LLVM native entry must resume the SAME parked frame at exact PC");
    assert!(!vm.suspended_gens.contains_key(&id.0));
    assert_eq!(vm.heap.active_root_count(),0);
    assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
}

#[test]
fn compiled_generator_osr_rejects_stale_bytecode_before_native_reentry() {
    use jx_ir::backend::llvm::native_v2::MetalV2GeneratorSegments;
    let m=native_generator_guest_module();
    let compiled=MetalV2ScalarRegion::compile(&m).unwrap();
    let segments=MetalV2GeneratorSegments::compile(&m,1).unwrap();
    let mut vm=Interpreter::new();
    let gen=compiled.run_and_resume(&m,&mut vm).unwrap();
    let Value::Object(id)=gen else {panic!("no generator")};
    let mut replaced=m.clone();
    replaced.functions[1].constants[0]=Constant::Int(99);
    verify_module(&replaced).unwrap();
    assert!(segments.native_next(&replaced,&mut vm,&gen,Value::Undefined)
        .unwrap_err().contains("identity"));
    assert_eq!(vm.suspended_gens.get(&id.0).unwrap().frame.pc,Pc::new(0,1),
        "unverified native reentry must not corrupt parked state");
    assert_eq!(segments.native_next(&m,&mut vm,&gen,Value::Undefined),
        Ok((Value::Int(7),false)));
}

// A generator caller compiled by LLVM, whose body has an exact scalar
// addition after the first Yield. The second LLVM entry MUST load the
// preserved r0 value from the parked VM frame; repeating an immediate
// constant is not acceptable evidence of native continuation.
fn native_generator_with_arithmetic(first:i64)->BytecodeModule{
    let mut module=native_generator_guest_module();
    module.functions[1].constants[0]=Constant::Int(first);
    module.functions[1].blocks[0].instrs[3]=Instr::Add{dst:0,a:0,b:0};
    let func=&mut module.functions[1];
    func.markers.clear();
    for (i,instr) in func.blocks[0].instrs.iter().enumerate(){
        let pc=Pc::new(0,i as u32);
        let op=instr.opcode();
        if op.may_allocate(){func.markers.push(Marker{pc,kind:MarkerKind::Alloc});}
        if op.may_call(){func.markers.push(Marker{pc,kind:MarkerKind::Call});}
        if op.is_safepoint(){func.markers.push(Marker{pc,kind:MarkerKind::Safepoint});}
    }
    verify_module(&module).expect("real verified sync-generator with integer addition");
    module
}

#[test]
fn compiled_native_generator_arithmetic_consumes_register_saved_across_yield() {
    use jx_ir::backend::llvm::native_v2::MetalV2GeneratorSegments;
    for (start,completed) in [(7,14),(-13,-26),(0,0),(i32::MAX/2,i32::MAX-1)] {
        let module=native_generator_with_arithmetic(start as i64);
        let compiled_caller=MetalV2ScalarRegion::compile(&module).unwrap();
        let body=MetalV2GeneratorSegments::compile(&module,1).unwrap();
        assert!(body.resumed_ir().contains("add nsw i32 %saved, %saved"),
            "LLVM emitted no genuine arithmetic on preserved guest state");
        assert!(body.resumed_ir().contains("trunc i64 %saved_r0 to i32"));
        let mut vm=Interpreter::new();
        let generator=compiled_caller.run_and_resume(&module,&mut vm).unwrap();
        let Value::Object(id)=generator else {panic!("compiled Call failed to yield a Generator")};
        assert_eq!(body.native_next(&module,&mut vm,&generator,Value::Undefined),
            Ok((Value::Int(start),false)));
        assert_eq!(vm.suspended_gens.get(&id.0).unwrap().frame.regs[0],Value::Int(start));
        // JS Generator next(v) only binds the Yield destination r1;
        // the second native segment must use preserved r0, not v.
        assert_eq!(body.native_next(&module,&mut vm,&generator,Value::Int(999)),
            Ok((Value::Int(completed),true)));
        assert_eq!(vm.heap.active_root_count(),0);
        assert!(!vm.suspended_gens.contains_key(&id.0));
    }
}

#[test]
fn compiled_native_generator_doubling_rejects_overflow_and_modified_saved_register() {
    use jx_ir::backend::llvm::native_v2::MetalV2GeneratorSegments;
    let overflow=native_generator_with_arithmetic(i32::MAX as i64);
    assert!(MetalV2ScalarRegion::compile(&overflow).is_err(),
        "LLVM nsw cannot represent JS Add overflowing i32");
    assert!(MetalV2GeneratorSegments::compile(&overflow,1).is_err());

    let module=native_generator_with_arithmetic(15);
    let compiled_caller=MetalV2ScalarRegion::compile(&module).unwrap();
    let body=MetalV2GeneratorSegments::compile(&module,1).unwrap();
    let mut vm=Interpreter::new();
    let generator=compiled_caller.run_and_resume(&module,&mut vm).unwrap();
    let Value::Object(id)=generator else {panic!("native Call yielded no generator")};
    assert_eq!(body.native_next(&module,&mut vm,&generator,Value::Undefined),
        Ok((Value::Int(15),false)));
    vm.suspended_gens.get_mut(&id.0).unwrap().frame.regs[0]=Value::Int(19);
    assert!(body.native_next(&module,&mut vm,&generator,Value::Undefined)
        .unwrap_err().contains("certified prior segment"),
        "native OSR must reject changed preserved state before executing effects");
    assert_eq!(vm.suspended_gens.get(&id.0).unwrap().frame.pc,Pc::new(0,3));
    vm.suspended_gens.get_mut(&id.0).unwrap().frame.regs[0]=Value::Int(15);
    assert_eq!(body.native_next(&module,&mut vm,&generator,Value::Int(1)),
        Ok((Value::Int(30),true)));
}

#[test]
fn compiled_generator_arithmetic_survives_semantic_moving_gc_between_native_entries() {
    use jx_ir::backend::llvm::native_v2::MetalV2GeneratorSegments;
    let module=native_generator_with_arithmetic(17);
    let caller=MetalV2ScalarRegion::compile(&module).unwrap();
    let body=MetalV2GeneratorSegments::compile(&module,1).unwrap();
    let mut vm=Interpreter::new();
    let ordinary=vm.object_shape();
    for _ in 0..420 {vm.heap.allocate(ordinary,0);}
    let Value::Object(original)=caller.run_and_resume(&module,&mut vm).unwrap()
        else {panic!("no actual Generator returned by native Call")};
    let strong=vm.heap.pin_root(original).unwrap();
    let generator=Value::Object(original);
    assert_eq!(body.native_next(&module,&mut vm,&generator,Value::Undefined),
        Ok((Value::Int(17),false)));
    let stats=vm.collect_garbage(&[]);
    assert!(stats.compacted,"must actually compact the semantic heap");
    let remapped=vm.heap.resolve_root(strong)
        .expect("parked Generator canonical receipt must survive semantic compaction");
    assert_ne!(original,remapped,"nursery junk should be removed ahead of live Generator");
    let moved=Value::Object(remapped);
    assert!(vm.suspended_gens.contains_key(&remapped.0),
        "parked Generator must be remapped under the existing VM's GC");
    assert_eq!(body.native_next(&module,&mut vm,&moved,Value::Int(222)),
        Ok((Value::Int(34),true)),
        "second LLVM entry must read the relocated Generator frame's preserved r0");
    assert!(vm.heap.release_root(strong));
    assert_eq!(vm.heap.active_root_count(),0);
}
