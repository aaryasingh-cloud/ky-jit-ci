use jx_ir::{frontend,lower::semantic_to_bytecode::BytecodeLowerer,vm::interpreter::{Interpreter,AsyncAuditSnapshot}};
fn audit(s:&str)->AsyncAuditSnapshot{
    let p=frontend::parse_script_only(s).unwrap();
    let b=BytecodeLowerer::lower_program(&p).unwrap();
    let mut vm=Interpreter::new();
    assert!(vm.async_audit_snapshot().is_none());
    vm.enable_rejection_audit().unwrap();
    vm.run(&b.module).unwrap();
    let a=vm.async_audit_snapshot().unwrap();
    assert_eq!(a.runnable_jobs,0);assert_eq!(a.active_frames,0);
    assert!(!a.active_job&&!a.root_awaiting);
    a
}
#[test]fn bare_rejection(){assert_eq!(audit("Promise.reject(1);").unhandled_rejections,1);}
#[test]fn handled_rejection(){assert_eq!(audit("Promise.reject(1).catch(()=>0);").unhandled_rejections,0);}
#[test]fn late_handler_same_checkpoint(){assert_eq!(audit("var p=Promise.reject(1);Promise.resolve().then(()=>p.catch(()=>0));").unhandled_rejections,0);}
#[test]fn propagation_is_one_rejection(){assert_eq!(audit("Promise.reject(1).then(()=>0);").unhandled_rejections,1);}
#[test]fn callback_throw(){assert_eq!(audit("Promise.resolve().then(()=>{throw 7;});").unhandled_rejections,1);}
#[test]fn pending_waiter_reported(){let a=audit("new Promise(()=>{}).then(()=>0);");assert_eq!(a.pending_reactions,1);assert_eq!(a.unhandled_rejections,0);}
#[test]fn await_rejection_caught(){assert_eq!(audit("async function f(){try{await Promise.reject(1);}catch(e){}}f();").unhandled_rejections,0);}
#[test]fn generator_request_rejection(){assert_eq!(audit("async function* f(){throw 7;}f().next();").unhandled_rejections,1);}
#[test]fn rejection_with_handler_registered_before_settlement(){assert_eq!(audit("var reject;var p=new Promise((r,j)=>reject=j);p.catch(()=>0);reject(1);").unhandled_rejections,0);}
#[test]fn expression_arrow_updates_global_binding(){let a=audit("var n=0;(()=>n=7)();if(n!==7)throw new Error('stale global binding');");assert_eq!(a.unhandled_rejections,0);}
#[test]fn gc_preserves_unhandled_rejection(){
    let p=frontend::parse_script_only("Promise.reject(1);for(var i=0;i<1024;i++){({x:i});}").unwrap();
    let b=BytecodeLowerer::lower_program(&p).unwrap();
    let mut vm=Interpreter::new();vm.enable_rejection_audit().unwrap();
    vm.run(&b.module).unwrap();let before=vm.async_audit_snapshot().unwrap();
    assert_eq!(before.unhandled_rejections,1);
    let _=vm.collect_garbage(&[]);
    assert_eq!(vm.async_audit_snapshot().unwrap(),before);
}
