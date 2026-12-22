//! Spec-aligned Atomics.waitAsync pending registrations, driven by the VM job
//! queue at safepoints. No AST/reference interpreter or synthetic pass.
use crate::reference::interpreter::Value;
use crate::runtime::buffer::SharedBacking;
use crate::vm::interpreter::Interpreter;
use std::sync::Arc;
use std::time::Instant;

pub(crate) struct AsyncAtomicWaiter {
    pub promise:Value,
    pub backing:Arc<SharedBacking>,
    pub id:u64,
    pub deadline:Option<Instant>,
}

impl Interpreter {
    /// Wakeups enqueue Promise fulfillment before processing further guest
    /// microtasks. All wait-list observation is under SharedBacking's mutex.
    pub(crate) fn vm_atomics_async_poll(&mut self)->Result<bool,String>{
        let mut settled=Vec::new();
        let now=Instant::now();
        let mut index=0;
        while index<self.atomics_async_waiters.len(){
            let w=&self.atomics_async_waiters[index];
            let result=if w.backing.waiter_woken(w.id){Some("ok")}
                else if w.deadline.is_some_and(|end|now>=end){Some("timed-out")}
                else if w.backing.dead.load(std::sync::atomic::Ordering::SeqCst){
                    Some("timed-out")
                }else{None};
            if let Some(result)=result {
                let w=self.atomics_async_waiters.swap_remove(index);
                w.backing.remove_waiter(w.id);
                settled.push((w.promise,result));
            }else{index+=1;}
        }
        let any=!settled.is_empty();
        for (p,result) in settled {
            self.vm_settle_job_promise(p,false,Value::String(result.into()))?;
        }
        Ok(any)
    }
    /// An unused, unresolved waitAsync Promise does not keep a VM alive.
    /// An observed pending waiter, however, requires a host-event checkpoint.
    pub(crate) fn vm_atomics_async_is_observed(&self)->bool{
        self.root_awaiting && !self.atomics_async_waiters.is_empty()
            || self.atomics_async_waiters.iter().any(|w|
                self.promise_waiters.iter().any(|j|j.source==w.promise))
    }
}
