from pathlib import Path
assert Path("reports/agent1-runtime-evidence/jx-round19").exists(), "freeze R19 first"
p=Path("src/vm/helpers.rs")
s=p.read_text()
needle="    #[test]\n    fn prototype_links_survive_collection() {"
assert s.count(needle)==1
s=s.replace(needle,'''    #[test]
    fn proxy_and_array_sidecar_flags_survive_actual_compaction() {
        use crate::runtime::object::{PropertyDesc,ARRAY_LENGTH_OVERRIDE,ARRAY_NAMED_PROPERTIES,PROXY_INSTANCE};
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        allocate_garbage(&mut vm,shape,3000);
        let arr=vm.vm_array_from_values(vec![Value::Int(1),Value::Int(2)]).expect("array");
        let Value::Object(a)=arr else{panic!("expected array")};
        assert_eq!(vm.heap.get(a).flags&(ARRAY_LENGTH_OVERRIDE|ARRAY_NAMED_PROPERTIES),0);
        let child=vm.heap.allocate(shape,1);
        vm.heap.get_mut(child).fields[0]=Value::Int(99);
        vm.heap.set_array_named_property(a,"keep".into(),PropertyDesc{
            value:Some(Value::Object(child)),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()});
        vm.heap.set_array_logical_length(a,1000000);
        let handler=vm.vm_new_object().expect("handler");
        let pair=vm.vm_make_revocable(Value::Object(a),handler).expect("revocable");
        vm.frames.push(frame_with_regs(vec![Value::Object(a),pair]));
        let stats=collect(&mut vm);
        assert!(stats.compacted,"test must exercise moving collection");
        let Value::Object(a)=vm.frames[0].regs[0] else{panic!("missing remapped array")};
        let pair=vm.frames[0].regs[1].clone();
        assert_eq!(vm.heap.array_length(a),1000000);
        assert_eq!(vm.heap.get(a).flags&(ARRAY_LENGTH_OVERRIDE|ARRAY_NAMED_PROPERTIES),ARRAY_LENGTH_OVERRIDE|ARRAY_NAMED_PROPERTIES);
        let d=vm.heap.array_named_property(a,"keep").expect("live named property");
        let Some(Value::Object(child))=d.value else{panic!("missing remapped sidecar child")};
        assert_eq!(vm.heap.get(child).fields[0],Value::Int(99));
        let proxy=vm.vm_get_prop(pair.clone(),Value::String("proxy".into())).expect("proxy");
        let Value::Object(proxy_id)=proxy else{panic!("not proxy")};
        assert_ne!(vm.heap.get(proxy_id).flags&PROXY_INSTANCE,0);
        assert!(vm.vm_is_proxy(&proxy));
        assert_eq!(vm.heap.get(proxy_id).fields[0],Value::Object(a));
        let revoke=vm.vm_get_prop(pair,Value::String("revoke".into())).expect("revoke");
        let Value::Object(revoke_id)=revoke else{panic!("not revoker")};
        vm.vm_call_revoker(revoke_id).expect("revoke once");
        vm.vm_call_revoker(revoke_id).expect("revoke twice");
        assert!(vm.vm_is_proxy(&proxy));
        assert_eq!(vm.heap.get(proxy_id).fields,vec![Value::Null,Value::Null]);
        vm.heap.remove_array_named_property(a,"keep");
        vm.heap.set_array_logical_length(a,2);
        assert_eq!(vm.heap.get(a).flags&(ARRAY_LENGTH_OVERRIDE|ARRAY_NAMED_PROPERTIES),0);
        assert_eq!(vm.heap.array_length_override(a),None);
        assert!(vm.heap.array_named(a).is_none());
    }

'''+needle,1)
p.write_text(s)
