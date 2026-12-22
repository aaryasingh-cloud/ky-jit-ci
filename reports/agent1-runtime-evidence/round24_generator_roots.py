from pathlib import Path
p=Path("src/vm/interpreter.rs");s=p.read_text()
a=s.index("/// AsyncFunction Await continuation.")
s=s[:a]+'''impl SuspendedGen {
    pub(crate) fn trace_pending(&self, roots: &mut Vec<ObjectRef>) {
        crate::vm::helpers::push_opt_value_roots(
            self.pending.as_ref().and_then(|p|p.value.as_ref()), roots);
    }
    pub(crate) fn remap_pending(&mut self, remap: &[usize]) -> bool {
        crate::vm::helpers::remap_opt_value_mut(
            self.pending.as_mut().and_then(|p|p.value.as_mut()), remap)
    }
}

'''+s[a:]
# Private interpreter state is tested in its defining module.
s+='''
#[cfg(test)]
mod agent1_generator_gc_tests {
    use super::*;

    #[test]
    fn parked_completion_is_a_moving_gc_root() {
        for completion in [Completion::Return,Completion::Throw] {
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        for _ in 0..3000 {vm.heap.allocate(shape,1);}
        let prog=crate::frontend::parse("function* g(){yield 1;} var it=g();it.next();").expect("parse");
        let lowered=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog).expect("lower");
        crate::vm::verify_module(&lowered.module).expect("verify");
        vm.run(&lowered.module).expect("run");
        assert_eq!(vm.suspended_gens.len(),1);
        let keep=vm.heap.allocate(shape,1);
        vm.heap.get_mut(keep).fields[0]=Value::Int(12345);
        vm.suspended_gens.values_mut().next().unwrap().pending=Some(PendingUnwind{
            completion,value:Some(Value::Object(keep)),resume_pc:None,target:None});
        assert!(!vm.suspended_gens.values().next().unwrap().frame.gc_roots().contains(&keep));
        assert!(!vm.frames.iter().any(|f|f.gc_roots().contains(&keep)));
        let stats=vm.collect_garbage(&[]);
        assert!(stats.compacted);
        let pending=vm.suspended_gens.values().next().unwrap().pending.as_ref().unwrap();
        let Some(Value::Object(moved))=pending.value else{panic!("missing pending root")};
        assert_ne!(moved,keep);
        assert_eq!(vm.heap.get(moved).fields[0],Value::Int(12345));
        }
    }
}
'''
p.write_text(s)
p=Path("src/vm/helpers.rs");s=p.read_text()
needle="        roots.extend(s.frame.gc_roots());"
assert s.count(needle)==1
s=s.replace(needle,needle+"\n        s.trace_pending(&mut roots);",1)
needle="        s.frame.remap_refs(remap);"
assert s.count(needle)==1
s=s.replace(needle,needle+"\n        assert!(s.remap_pending(remap), \"live suspended completion must relocate\");",1)
p.write_text(s)
