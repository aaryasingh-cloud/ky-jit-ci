//! Independent ShadowRealm heaps, with a synchronous, reentrant callable
//! membrane. No ObjectRef or closure environment index is shared across
//! heaps. Only primitive payloads and opaque callable export IDs cross.
use super::{Interpreter,Value,ObjectRef,FnDef,Stmt,symbol_key,well_known_symbol};
use super::property_ops::PropertyDesc;
use std::collections::HashMap;
use std::sync::{Arc,Mutex,mpsc,atomic::{AtomicU64,Ordering}};
use std::path::PathBuf;

static NEXT_REALM:AtomicU64=AtomicU64::new(1);
#[derive(Clone)]
enum SymbolWire{WellKnown(u64),Registered(Vec<u16>),Unique(u64,u64,Option<String>)}
enum Wire{
    Undefined,Null,Bool(bool),Number(f64),String(Vec<u16>),BigInt(String),Symbol(SymbolWire),
    Callable{export:u64,name:Vec<u16>,length:f64},
}
enum Request{
    Eval(String),
    Call{export:u64,args:Vec<Wire>},
    Import{base:PathBuf,spec:String,name:String},
}
enum Message{Request(Request),Response(Result<Wire,RemoteError>),Stop}
#[derive(Debug)]
enum RemoteError{Syntax(String),Type(String)}
impl RemoteError{
    fn diagnostic(self)->String{match self{Self::Syntax(s)=>format!("SyntaxError: {s}"),Self::Type(s)=>format!("TypeError: {s}")}}
}
#[derive(Clone)]
struct Endpoint{tx:mpsc::Sender<Message>,rx:Arc<Mutex<mpsc::Receiver<Message>>>}
impl Endpoint{
    fn pair()->(Self,Self){
        let (at,ar)=mpsc::channel();let(bt,br)=mpsc::channel();
        (Self{tx:at,rx:Arc::new(Mutex::new(br))},Self{tx:bt,rx:Arc::new(Mutex::new(ar))})
    }
    fn receive(&self)->Result<Message,RemoteError>{
        self.rx.lock().map_err(|_|RemoteError::Type("realm channel poisoned".into()))?.recv().map_err(|_|RemoteError::Type("realm disconnected".into()))
    }
    fn send(&self,msg:Message)->Result<(),RemoteError>{
        self.tx.send(msg).map_err(|_|RemoteError::Type("realm disconnected".into()))
    }
}
#[derive(Clone,Copy)]
pub(super) struct RemoteCallable{peer:u64,export:u64}
#[derive(Default)]
pub(super) struct RealmState{
    id:u64,
    children:HashMap<u64,Box<Interpreter>>,
    objects:HashMap<usize,u64>,
    endpoints:HashMap<u64,Endpoint>,
    exports:HashMap<u64,Value>,
    next_export:u64,
    pub(super) wrappers:HashMap<usize,RemoteCallable>,
    symbols:HashMap<(u64,u64),u64>,
    symbol_origins:HashMap<u64,(u64,u64)>,
    depth:usize,
}
impl Interpreter{
    fn realm_id(&mut self)->u64{
        if self.shadow_realms.id==0{self.shadow_realms.id=NEXT_REALM.fetch_add(1,Ordering::Relaxed);}
        self.shadow_realms.id
    }
    pub(super) fn shadow_realm_proto(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("ShadowRealm"){return *p;}
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap());
        let keys=vec!["constructor".into(),"evaluate".into(),"importValue".into(),tag.clone()];
        let shape=self.heap.create_shape("ShadowRealmPrototype".into(),keys,vec![],0,crate::ir::types::ElemKind::PackedObject);
        let p=self.heap.allocate(shape,4);
        let native=|m:&str|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m.into()};
        self.heap.get_mut(p).fields=vec![native("ShadowRealm"),native("ShadowRealmProto.evaluate"),native("ShadowRealmProto.importValue"),Value::String("ShadowRealm".into())];
        let op=self.object_prototype();crate::vm::helpers::set_proto_link(self.heap.get_mut(p),Some(op));
        for key in ["constructor","evaluate","importValue"]{self.property_attrs.insert((p.0,key.into()),(true,false,true));}
        self.property_attrs.insert((p.0,tag),(false,false,true));
        self.builtin_protos.insert("ShadowRealm".into(),p);p
    }
    pub(super) fn shadow_construct(&mut self,new_target:Value)->Result<Value,String>{
        let p=match self.get_prop(new_target,Value::String("prototype".into()))?{
            Value::Object(p)=>p,_=>self.shadow_realm_proto()
        };
        let mut child=Box::new(Interpreter::new());
        child.source_path=self.source_path.clone();
        // Host harness hooks are not copied from the caller's environment.
        // The new realm owns its own globals, intrinsics and module records.
        for name in ["$262","$DONE","$DONOTEVALUATE","Test262Error","assert"]{
            child.envs[0].vars.remove(name);child.global_key_order.retain(|n|n!=name);
            child.property_attrs.remove(&(child.global_obj.0,name.into()));
        }
        let op=child.object_prototype();
        crate::vm::helpers::set_proto_link(child.heap.get_mut(child.global_obj),Some(op));
        let peer=child.realm_id();
        let shape=self.heap.create_shape("ShadowRealm".into(),vec![],vec![],0,crate::ir::types::ElemKind::PackedObject);
        let obj=self.heap.try_allocate(shape,0)?;
        crate::vm::helpers::set_proto_link(self.heap.get_mut(obj),Some(p));
        self.shadow_realms.children.insert(peer,child);
        self.shadow_realms.objects.insert(obj.0,peer);
        Ok(Value::Object(obj))
    }
    fn realm_encode(&mut self,v:Value)->Result<Wire,String>{
        if let Some(d)=self.bigint_digits(&v){return Ok(Wire::BigInt(d));}
        Ok(match v{
            Value::Undefined=>Wire::Undefined,Value::Null=>Wire::Null,Value::Bool(b)=>Wire::Bool(b),
            Value::Int(n)=>Wire::Number(n as f64),Value::Float(n)|Value::Number(n)=>Wire::Number(n),
            Value::String(s)=>Wire::String(s.encode_utf16().collect()),Value::Utf16String(u)=>Wire::String(u.to_vec()),
            Value::Symbol(id)=>{
                let symbol=if id>=u64::MAX-15{SymbolWire::WellKnown(id)}
                else if let Some(k)=self.symbol_registry.key_for(id){SymbolWire::Registered(k.to_vec())}
                else{
                    let (origin,original)=match self.shadow_realms.symbol_origins.get(&id){Some(pair)=>*pair,None=>(self.realm_id(),id)};
                    SymbolWire::Unique(origin,original,self.symbol_desc(id))
                };
                Wire::Symbol(symbol)
            }
            f if self.is_callable(&f)=>{
                let key=Value::String("length".into());
                let length=if self.property_current(&f,&key)?.is_some(){
                    match self.get_prop(f.clone(),key)?{
                        Value::Number(n)|Value::Float(n)=>if n.is_nan(){0.}else{n.trunc().max(0.)},
                        Value::Int(n)=>n.max(0) as f64,_=>0.
                    }
                }else{0.};
                let name=self.get_prop(f.clone(),Value::String("name".into()))?.string_units().unwrap_or_default();
                let export=self.shadow_realms.next_export;
                self.shadow_realms.next_export=export.checked_add(1).ok_or("RangeError: realm export limit")?;
                self.shadow_realms.exports.insert(export,f);
                Wire::Callable{export,name,length}
            }
            _=>return Err("TypeError: ShadowRealm boundary permits only primitives and callable objects".into()),
        })
    }
    fn realm_decode(&mut self,peer:u64,v:Wire)->Result<Value,String>{
        Ok(match v{
            Wire::Undefined=>Value::Undefined,Wire::Null=>Value::Null,Wire::Bool(b)=>Value::Bool(b),
            Wire::Number(n)=>Value::Number(n),Wire::String(u)=>Value::from_utf16_units(u),
            Wire::BigInt(d)=>self.make_bigint_decimal(&d),
            Wire::Symbol(s)=>match s{
                SymbolWire::WellKnown(id)=>Value::Symbol(id),
                SymbolWire::Registered(k)=>self.call_method(Value::Null,"Symbol.for",vec![Value::from_utf16_units(k)])?,
                SymbolWire::Unique(origin,id,desc)=>{
                    if origin==self.realm_id(){Value::Symbol(id)}
                    else if let Some(local)=self.shadow_realms.symbols.get(&(origin,id)){Value::Symbol(*local)}
                    else{
                        let local=self.next_symbol;self.next_symbol+=1;
                        self.symbol_descs.insert(local,desc);
                        self.shadow_realms.symbols.insert((origin,id),local);
                        self.shadow_realms.symbol_origins.insert(local,(origin,id));
                        Value::Symbol(local)
                    }
                }
            },
            Wire::Callable{export,name,length}=>{
                // The caller receives a new nonconstructible callable with
                // the local Function.prototype and no target own properties.
                let func=self.functions.len();let env=0;
                self.functions.push(std::sync::Arc::new(FnDef{params:vec![],body:Stmt::Block(vec![]),name:String::from_utf16(&name).ok(),is_generator:false,is_async:false,is_arrow:true,expr_body:false,strict:true}));
                self.shadow_realms.wrappers.insert(func,RemoteCallable{peer,export});
                for (key,value) in [("name",Value::from_utf16_units(name)),("length",Value::Number(length))]{
                    self.fn_descriptors.insert((func,env,key.into()),Some(PropertyDesc{value:Some(value),writable:Some(false),enumerable:Some(false),configurable:Some(true),..Default::default()}));
                }
                Value::Closure{func,env}
            }
        })
    }
    fn realm_handle(&mut self,peer:u64,req:Request)->Result<Wire,RemoteError>{
        let result=match req{
            Request::Eval(source)=>{
                // Distinguish parse-time syntax errors from any abrupt
                // completion produced by executing code in the other realm.
                let ctx=self.eval_parse_context(false);
                if let Err(e)=crate::frontend::parse_eval_script(&source,&ctx){return Err(RemoteError::Syntax(e));}
                self.perform_eval(Value::String(source.into()),false)
            }
            Request::Call{export,args}=>{
                let target=self.shadow_realms.exports.get(&export).cloned().ok_or_else(||RemoteError::Type("invalid wrapped function".into()))?;
                let args=args.into_iter().map(|v|self.realm_decode(peer,v)).collect::<Result<Vec<_>,_>>();
                args.and_then(|args|self.call_scoped(target,args,Some(Value::Undefined)))
            }
            Request::Import{base,spec,name}=>{
                self.module_import_job(base,spec,super::module_runtime::ImportPhase::Evaluation,super::module_runtime::ModuleKind::JavaScript).and_then(|ns|{
                    let key=Value::String(name.into());
                    if self.property_current(&ns,&key)?.is_none(){return Err("TypeError: missing module export".into());}
                    self.get_prop(ns,key)
                })
            }
        };
        match result.and_then(|v|self.realm_encode(v)){
            Ok(v)=>Ok(v),
            Err(_)=>{self.pending_exception=None;Err(RemoteError::Type("ShadowRealm execution or wrapping failed".into()))}
        }
    }
    fn realm_exchange(&mut self,peer:u64,ep:Endpoint,req:Request)->Result<Wire,RemoteError>{
        if self.shadow_realms.depth>=128{return Err(RemoteError::Type("wrapped function recursion limit".into()));}
        self.shadow_realms.depth+=1;
        let result=(||{
            ep.send(Message::Request(req))?;
            loop{match ep.receive()?{
                Message::Response(result)=>return result,
                Message::Request(request)=>{
                    let result=self.realm_handle(peer,request);
                    ep.send(Message::Response(result))?;
                }
                Message::Stop=>return Err(RemoteError::Type("realm stopped".into()))
            }}
        })();
        self.shadow_realms.depth-=1;result
    }
    fn realm_worker(&mut self,peer:u64,ep:Endpoint){
        self.shadow_realms.endpoints.insert(peer,ep.clone());
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            loop{
                match ep.receive(){
                    Ok(Message::Request(request))=>{
                        let result=self.realm_handle(peer,request);
                        if ep.send(Message::Response(result)).is_err(){break;}
                    }
                    _=>break,
                }
            }
        }));
        self.shadow_realms.endpoints.remove(&peer);
        if result.is_err(){let _=ep.send(Message::Response(Err(RemoteError::Type("realm execution aborted".into()))));}
    }
    fn realm_request(&mut self,peer:u64,req:Request)->Result<Value,String>{
        let result=if let Some(ep)=self.shadow_realms.endpoints.get(&peer).cloned(){
            self.realm_exchange(peer,ep,req)
        }else{
            let mut child=self.shadow_realms.children.remove(&peer).ok_or("TypeError: unknown ShadowRealm")?;
            let parent=self.realm_id();
            let (local,remote)=Endpoint::pair();
            self.shadow_realms.endpoints.insert(peer,local.clone());
            let result=std::thread::scope(|scope|{
                match std::thread::Builder::new().stack_size(64*1024*1024).spawn_scoped(scope,||child.realm_worker(parent,remote)){
                    Ok(worker)=>{
                        let result=self.realm_exchange(peer,local.clone(),req);
                        let _=local.send(Message::Stop);
                        if worker.join().is_err(){return Err(RemoteError::Type("realm worker aborted".into()));}
                        result
                    }
                    Err(_)=>Err(RemoteError::Type("cannot start realm execution".into()))
                }
            });
            self.shadow_realms.endpoints.remove(&peer);
            self.shadow_realms.children.insert(peer,child);
            result
        };
        match result{
            Ok(v)=>self.realm_decode(peer,v),
            Err(e)=>Err(e.diagnostic())
        }
    }
    pub(super) fn shadow_invoke(&mut self,target:RemoteCallable,args:Vec<Value>)->Result<Value,String>{
        let args=args.into_iter().map(|v|self.realm_encode(v)).collect::<Result<Vec<_>,_>>()?;
        self.realm_request(target.peer,Request::Call{export:target.export,args})
    }
    pub(super) fn shadow_method(&mut self,receiver:Value,op:&str,args:Vec<Value>)->Result<Value,String>{
        let peer=match receiver{
            Value::Object(o)=>self.shadow_realms.objects.get(&o.0).copied(),
            _=>None
        }.ok_or("TypeError: incompatible ShadowRealm receiver")?;
        match op{
            "evaluate"=>{
                let source=match args.first(){
                    Some(Value::String(s))=>s.clone(),
                    Some(Value::Utf16String(_))=>return Err("SyntaxError: ill-formed source text is not supported".into()),
                    _=>return Err("TypeError: ShadowRealm source must be a string".into()),
                };
                self.realm_request(peer,Request::Eval(source.to_string()))
            }
            "importValue"=>{
                let spec=self.js_string_conversion(args.first().unwrap_or(&Value::Undefined))?;
                let name=match args.get(1){Some(Value::String(s))=>s.clone(),_=>return Err("TypeError: export name must be a string".into())};
                let base=self.module_referrer();
                let result=self.realm_request(peer,Request::Import{base,spec,name:name.to_string()});
                Ok(self.promise_from_completion(result))
            }
            _=>Err("TypeError: unknown ShadowRealm method".into())
        }
    }
}
