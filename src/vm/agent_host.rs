//! VM-native Test262 agent host. No AST interpreter or stand-in results.
//! Every guest agent receives a separate JX register VM, sharing only Arc
//! SharedArrayBuffer storage and primitive host report/broadcast channels.
use super::interpreter::Interpreter;
use super::ops_async::BuiltinOutcome;
use crate::reference::interpreter::Value;
use crate::runtime::buffer::SharedBacking;
use std::collections::{HashMap,VecDeque};
use std::sync::{Arc,Condvar,Mutex};
use std::sync::atomic::{AtomicU64,Ordering};
use std::time::{Duration,Instant};

#[derive(Clone)]
enum BroadcastArg { None, Int(i32), Num(f64), BigInt(String) }
struct Agent {
    started:bool,
    alive:bool,
    retrieved:bool,
    inbox:VecDeque<(Arc<SharedBacking>,BroadcastArg)>,
    handle:Option<std::thread::JoinHandle<()>>,
}
struct HostState {
    agents:HashMap<u64,Agent>,
    reports:VecDeque<String>,
    backing:Vec<Arc<SharedBacking>>,
    shutting_down:bool,
}
pub(crate) struct AgentHost {
    state:Mutex<HostState>,
    cond:Condvar,
    next:AtomicU64,
    epoch:Instant,
}
impl AgentHost {
    pub(crate) fn new()->Arc<Self>{
        Arc::new(Self{
            state:Mutex::new(HostState{
                agents:HashMap::new(),reports:VecDeque::new(),backing:Vec::new(),shutting_down:false,
            }),cond:Condvar::new(),next:AtomicU64::new(1),epoch:Instant::now(),
        })
    }
    fn start(self:&Arc<Self>,script:String)->Result<(),String>{
        let id=self.next.fetch_add(1,Ordering::Relaxed);
        self.state.lock().unwrap().agents.insert(id,Agent{
            started:false,alive:true,retrieved:true,inbox:VecDeque::new(),handle:None,
        });
        let host=self.clone();
        let thread=std::thread::Builder::new().name(format!("jx-test262-agent-{id}"))
            .stack_size(16*1024*1024)
            .spawn(move||vm_agent_main(host,id,script))
            .map_err(|e|format!("Error: agent spawn failed: {e}"))?;
        let mut state=self.state.lock().unwrap();
        state.agents.get_mut(&id).ok_or("agent record missing")?.handle=Some(thread);
        while !state.shutting_down && !state.agents.get(&id).is_none_or(|a|a.started){
            state=self.cond.wait(state).unwrap();
        }
        Ok(())
    }
    fn broadcast(&self,back:Arc<SharedBacking>,val:BroadcastArg){
        let mut state=self.state.lock().unwrap();
        if !state.backing.iter().any(|b|Arc::ptr_eq(b,&back)){
            state.backing.push(back.clone());
        }
        for a in state.agents.values_mut(){
            if a.alive {a.retrieved=false;a.inbox.push_back((back.clone(),val.clone()));}
        }
        self.cond.notify_all();
        while !state.shutting_down && state.agents.values().any(|a|a.alive&&!a.retrieved){
            state=self.cond.wait(state).unwrap();
        }
    }
    fn report(&self,val:String){
        self.state.lock().unwrap().reports.push_back(val);
        self.cond.notify_all();
    }
    fn get_report(&self)->Option<String>{self.state.lock().unwrap().reports.pop_front()}
    fn leaving(&self,id:u64){
        if let Some(a)=self.state.lock().unwrap().agents.get_mut(&id){a.alive=false;}
        self.cond.notify_all();
    }
    fn epoch_ms(&self)->f64{self.epoch.elapsed().as_secs_f64()*1000.0}
    pub(crate) fn shutdown(&self){
        let (backings,handles)={
            let mut state=self.state.lock().unwrap();
            state.shutting_down=true;
            let backs=std::mem::take(&mut state.backing);
            let handles=state.agents.values_mut().filter_map(|a|a.handle.take()).collect::<Vec<_>>();
            (backs,handles)
        };
        for back in backings {back.kill();}
        self.cond.notify_all();
        for h in handles {let _=h.join();}
    }
}
fn vm_agent_main(host:Arc<AgentHost>,id:u64,source:String){
    let mut vm=Interpreter::new();
    vm.agent_host=Some(host.clone());
    vm.agent_id=Some(id);
    {
        let mut state=host.state.lock().unwrap();
        if let Some(a)=state.agents.get_mut(&id){a.started=true;}
    }
    host.cond.notify_all();
    let entry=||->Result<crate::vm::bytecode::BytecodeModule,String>{
        let program=crate::frontend::parse_script_only(&source)?;
        Ok(crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&program)?.module)
    };
    match entry().and_then(|m|vm.run(&m)){
        Ok(_)=>{},
        Err(e)=>{
            host.report(format!("JX_AGENT_ERROR:{e}"));
            host.leaving(id);return;
        }
    }
    loop {
        let item={
            let mut state=host.state.lock().unwrap();
            loop{
                if state.shutting_down || state.agents.get(&id).is_none_or(|a|!a.alive){break None;}
                if let Some(item)=state.agents.get_mut(&id).and_then(|a|{
                    let item=a.inbox.pop_front();
                    if item.is_some(){a.retrieved=true;}
                    item
                }){break Some(item);}
                state=host.cond.wait(state).unwrap();
            }
        };
        host.cond.notify_all();
        let Some((back,arg))=item else{break};
        if let Some(cb)=vm.agent_broadcast_callback.clone(){
            let res=(||->Result<(),String>{
                let sab=vm.vm_agent_share_buffer(back)?;
                let v=match arg {
                    BroadcastArg::None=>Value::Undefined,
                    BroadcastArg::Int(i)=>Value::Int(i),
                    BroadcastArg::Num(n)=>Value::Number(n),
                    BroadcastArg::BigInt(s)=>vm.vm_make_bigint(s),
                };
                vm.vm_agent_invoke(cb,vec![sab,v])
            })();
            if let Err(e)=res {host.report(format!("JX_AGENT_ERROR:{e}"));host.leaving(id);break;}
        }else {
            host.report("JX_AGENT_ERROR:receiveBroadcast callback missing".into());
            host.leaving(id);break;
        }
    }
    host.leaving(id);
}
impl Interpreter {
    pub(crate) fn vm_agent_share_buffer(&mut self,back:Arc<SharedBacking>)->Result<Value,String>{
        let obj=self.vm_alloc_buffer_max("SharedArrayBuffer",back.byte_len(),back.max())?;
        let Value::Object(o)=obj else{return Err("SharedArrayBuffer VM creation returned non-object".into())};
        self.buffers.insert_shared(o.0,back);
        Ok(obj)
    }
    fn vm_agent_host(&mut self)->Arc<AgentHost>{
        if let Some(h)=&self.agent_host {h.clone()}
        else{let h=AgentHost::new();self.agent_host=Some(h.clone());h}
    }
    pub(crate) fn vm_agent_method(&mut self,name:&str,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let host=self.vm_agent_host();
        let answer=match name {
            "start"=>{
                let script=match args.first(){
                    Some(Value::String(s))=>s.clone(),
                    Some(Value::Utf16String(u))=>String::from_utf16_lossy(u).into(),
                    _=>return Err("TypeError: $262.agent.start expects script string".into()),
                };
                host.start(script.to_string())?;
                Value::Undefined
            }
            "broadcast"=>{
                let Some(Value::Object(o))=args.first() else{
                    return Err("TypeError: $262.agent.broadcast requires SharedArrayBuffer".into());
                };
                let backing=self.buffers.shared_backing(o.0)
                    .ok_or("TypeError: $262.agent.broadcast requires SharedArrayBuffer")?;
                let val=match args.get(1){
                    None|Some(Value::Undefined)=>BroadcastArg::None,
                    Some(Value::Int(i))=>BroadcastArg::Int(*i),
                    Some(v) if crate::vm::helpers::bigint_digits(&self.heap,v).is_some()=>
                        BroadcastArg::BigInt(crate::vm::helpers::bigint_digits(&self.heap,v).unwrap().to_string()),
                    Some(v)=>{
                        let n=crate::runtime::coercion::primitive_to_number(v)
                            .ok_or("TypeError: broadcast value needs primitive conversion")??;
                        BroadcastArg::Num(n)
                    }
                };
                host.broadcast(backing,val);
                Value::Undefined
            }
            "getReport"=>host.get_report().map(|s| Value::String(s.into())).unwrap_or(Value::Null),
            "receiveBroadcast"=>{
                let value=args.first().cloned().unwrap_or(Value::Undefined);
                if !self.reflect_callable(&value){return Err("TypeError: receiveBroadcast requires callable".into());}
                self.agent_broadcast_callback=Some(value);
                Value::Undefined
            }
            "report"=>{
                let val=args.first().cloned().unwrap_or(Value::Undefined);
                host.report(match val{Value::String(s)=>s.to_string(),Value::Utf16String(u)=>String::from_utf16_lossy(&u),v=>self.render_val(&v)});
                Value::Undefined
            }
            "sleep"=>{
                let ms=args.first().and_then(|v|crate::runtime::coercion::primitive_to_number(v).and_then(Result::ok)).unwrap_or(0.);
                std::thread::sleep(Duration::from_secs_f64((ms.max(0.).min(60_000.))/1000.));
                Value::Undefined
            }
            "monotonicNow"=>Value::Number(host.epoch_ms()),
            "leaving"=>{host.leaving(self.agent_id.unwrap_or(0));Value::Undefined},
            _=>return Err(format!("TypeError: unknown $262.agent method: {name}")),
        };
        Ok(BuiltinOutcome::Direct(answer))
    }
}
