//! Opt-in native Test262 evidence. Guest stdout is never the evidence channel.
//! This audit covers the reference interpreter only, not the VM or JIT.
use super::{Interpreter,Value};
use crate::frontend;
use serde::Serialize;
use std::{collections::HashSet,path::Path};

#[derive(Default)]
pub(super) struct AuditState {
    pub enabled: bool,
    pub assertion_ids: HashSet<(usize,usize)>,
    pub assertions: u64,
    pub done_id: Option<(usize,usize)>,
    pub done_success: u64,
    pub done_failure: u64,
    pub printed_completion_markers: u64,
    pub done_capture_failed: bool,
    pub unsupported_host_calls: u64,
    pub sm_shell_root: Option<std::path::PathBuf>,
    pub sm_shared_test_root: Option<std::path::PathBuf>,
    pub sm_load_depth: usize,
    pub sm_module_evaluating: bool,
    pub jsc_shell: bool,
    pub d8_root: Option<std::path::PathBuf>,
    pub d8_load_depth: usize,
    pub d8_native_syntax: bool,
}

#[derive(Serialize,Default,Debug)]
pub struct AuditReport {
    pub protocol: u32,
    pub audit_revision: u32,
    pub tier: &'static str,
    pub phase: &'static str,
    pub outcome: &'static str,
    pub error_type: Option<String>,
    pub error_evidence: &'static str,
    pub diagnostic: Option<String>,
    pub parse_completed: bool,
    pub setup_completed: bool,
    pub link_completed: bool,
    pub evaluation_completed: bool,
    pub assertions_entered: u64,
    pub async_success: u64,
    pub async_failure: u64,
    pub async_helper_captured: bool,
    pub printed_completion_markers: u64,
    pub queued_jobs: usize,
    pub unhandled_rejections: usize,
    pub unsupported_host_calls: u64,
}

impl Interpreter {
    pub(super) fn audit_call_entry(&mut self, f: &Value, args: &[Value]) {
        if !self.audit.enabled { return; }
        if let Value::Closure{func,env}=f {
            if self.audit.done_id == Some((*func,*env)) {
                let failed = self.to_bool(args.first().cloned().unwrap_or(Value::Undefined));
                if failed { self.audit.done_failure=self.audit.done_failure.saturating_add(1); }
                else { self.audit.done_success=self.audit.done_success.saturating_add(1); }
            }
            if self.audit.assertion_ids.contains(&(*func,*env)) {
                self.audit.assertions=self.audit.assertions.saturating_add(1);
            }
        }
    }
    pub(super) fn audit_print(&mut self, args:&[Value]) {
        if !self.audit.enabled { return; }
        if let Some(Value::String(s))=args.first() {
            // Diagnostic only. Guest-controlled stdout cannot confer a pass.
            if s=="Test262:AsyncTestComplete" || s.starts_with("Test262:AsyncTestFailure:") {
                self.audit.printed_completion_markers=self.audit.printed_completion_markers.saturating_add(1);
            }
        }
    }
    pub(super) fn audit_host_call(&mut self, method:&str, args:&[Value])->Result<(),String>{
        if !self.audit.enabled {return Ok(());}
        // createRealm/GC remain unimplemented (not independent realms / not
        // a real collector). The agent host is real (threads + shared SAB +
        // cross-thread Atomics), so exactly these $262.agent methods count
        // as supported; anything else under $262.agent stays unsupported.
        const AGENT_IMPL:&[&str]=&[
            "start","broadcast","getReport","sleep","monotonicNow",
            "receiveBroadcast","report","leaving",
        ];
        let unsupported=matches!(method,"$262.createRealm"|"$262.gc")
            || method=="$262.agent"
            || method.strip_prefix("$262.agent.").is_some_and(|n|!AGENT_IMPL.contains(&n))
            || (method=="$262" && matches!(args.first(),Some(Value::String(s)) if matches!(s.as_str(),"createRealm"|"gc"|"agent")));
        if unsupported {
            self.audit.unsupported_host_calls+=1;
            return Err("Error: audit host capability unavailable".into());
        }
        Ok(())
    }
    fn audit_capture_assertions(&mut self) {
        if let Some(a)=self.lookup_var("assert") {
            let mut ids=Vec::new();
            if let Value::Closure{func,env}=a {ids.push((func,env));}
            for name in ["sameValue","notSameValue","throws","compareArray"] {
                if let Ok(Value::Closure{func,env})=self.get_prop(a.clone(),Value::String(name.into())){
                    ids.push((func,env));
                }
            }
            self.audit.assertion_ids.extend(ids);
        }
        if let Some(Value::Closure{func,env})=self.lookup_var("compareArray"){
            self.audit.assertion_ids.insert((func,env));
        }
    }
    fn audit_snapshot(&self,r:&mut AuditReport) {
        r.assertions_entered=self.audit.assertions;
        r.async_success=self.audit.done_success;
        r.async_failure=self.audit.done_failure;
        r.async_helper_captured=self.audit.done_id.is_some()&&!self.audit.done_capture_failed;
        r.printed_completion_markers=self.audit.printed_completion_markers;
        r.queued_jobs=self.promise_jobs.len();
        r.unhandled_rejections=self.unhandled_rejections.len();
        r.unsupported_host_calls=self.audit.unsupported_host_calls;
    }
    fn audit_exception(&self,r:&mut AuditReport,e:String) {
        r.outcome="error";
        // Only actual thrown error objects get constructor-shape evidence.
        // String-only errors, stale pending exceptions and custom objects are
        // deliberately not credited as confirmed negative-test exceptions.
        if let Some(Value::Object(o))=&self.pending_exception {
            if self.is_error_object(*o) && self.uncaught_err(&Value::Object(*o))==e {
                if let Some(name)=self.shape_name(*o) {
                    let proto=crate::vm::helpers::proto_of(self.heap.get(*o));
                    if self.builtin_protos.get(&name).copied()==proto && proto.is_some() {
                        r.error_type=Some(name);
                        r.error_evidence="error_object_shape";
                    }
                }
            }
        }
        if r.error_type.is_none() {r.error_evidence="unclassified_diagnostic";}
        r.diagnostic=Some(e);
        self.audit_snapshot(r);
    }
    pub fn test262_audit(source:&str,path:&Path,headers:&[(String,bool)],module:bool,parse_only:bool)->AuditReport {
        Self::test262_audit_with_shells(source,path,headers,module,parse_only,None,false)
    }

    // Opt-in shell compatibility, separate from the official Test262 host.
    fn audit_sm_install(&mut self,root:&Path,path:&Path)->Result<(),String>{
        let root=root.canonicalize().map_err(|e|format!("invalid shell root: {e}"))?;
        let path=path.canonicalize().map_err(|e|format!("invalid shell source: {e}"))?;
        // The caller may explicitly supply SpiderMonkey's js/src test-tree
        // root. jit-test/lib/non262.js loads ../../tests/non262/shell.js.
        // Admit these two real test directories, not arbitrary siblings or
        // the rest of the source checkout. Ordinary single-root callers
        // retain their original narrow boundary.
        let (root, shared)=if root.join("jit-test/lib").is_dir() && root.join("tests/non262/shell.js").is_file(){
            let jit=root.join("jit-test").canonicalize().map_err(|e|e.to_string())?;
            let tests=root.join("tests").canonicalize().map_err(|e|e.to_string())?;
            if !jit.starts_with(&root)||!tests.starts_with(&root){return Err("shell test roots escape permitted directory".into());}
            (jit,Some(tests))
        }else{(root,None)};
        if !root.is_dir() || !(path.starts_with(&root)||shared.as_ref().is_some_and(|p|path.starts_with(p))) {
            return Err("shell source outside permitted root".into());
        }
        self.audit.sm_shell_root=Some(root.clone());
        self.audit.sm_shared_test_root=shared;
        for name in ["load","loadRelativeToScript","read","snarf","readRelativeToScript","drainJobQueue","evaluate","detachArrayBuffer"]{
            let value=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("ShellSM.{}",if name=="snarf"{"read"}else{name})};
            let global=Value::Object(self.global_obj);
            let desc=super::property_ops::PropertyDesc{value:Some(value),writable:Some(true),enumerable:Some(false),configurable:Some(true),..Default::default()};
            if !self.property_define_normalized(&global,&Value::String(name.into()),&desc)?{return Err("shell global installation failed".into());}
        }
        // These bindings are provided as const declarations by the upstream
        // jit-test command builder. Preserve their lexical scope.
        let lib=format!("{}/",root.join("lib").display());
        let script=format!("{}/",path.parent().ok_or("missing script directory")?.display());
        let prelude=format!("const platform={};const libdir={};const scriptdir={};",
            serde_json::to_string(std::env::consts::OS).map_err(|e|e.to_string())?,
            serde_json::to_string(&lib).map_err(|e|e.to_string())?,
            serde_json::to_string(&script).map_err(|e|e.to_string())?);
        let program=frontend::parse_script_only(&prelude)?;
        self.run_script_record(&program)?;
        Ok(())
    }
    pub(super) fn audit_sm_call(&mut self,method:&str,args:Vec<Value>)->Result<Value,String>{
        let Some(root)=self.audit.sm_shell_root.clone() else {
            return self.raise_native_error("TypeError","shell API not enabled".into());
        };
        if method=="drainJobQueue"{
            if self.audit.sm_module_evaluating{return self.raise_native_error("Error","Can't drain the job queue when executing the top level of a module".into());}
            self.promise_drain_jobs()?;
            return Ok(Value::Undefined);
        }
        if method=="detachArrayBuffer"{
            return self.detach_array_buffer(&args.first().cloned().unwrap_or(Value::Undefined));
        }
        if method=="evaluate"{
            let Some(source @ (Value::String(_)|Value::Utf16String(_)))=args.first().cloned() else{
                return self.raise_native_error("Error","evaluate: invalid arguments".into());
            };
            if matches!(&source,Value::Utf16String(u) if String::from_utf16(u).is_err()){
                self.audit.unsupported_host_calls+=1;
                return self.raise_native_error("Error","evaluate: unsupported unpaired source code unit".into());
            }
            let mut no_result=false;
            if let Some(options)=args.get(1){
                if !self.property_is_object(options){return self.raise_native_error("Error","evaluate: invalid arguments".into());}
                // Admit only the options whose behavior is actually supplied.
                // Global/realm switching, debugger and stencil flags are not
                // approximated. Check inherited properties too.
                let mut current=options.clone();
                let mut depth=0;
                while self.property_is_object(&current){
                    if depth>=64{self.audit.unsupported_host_calls+=1;return self.raise_native_error("Error","evaluate: option prototype limit".into());}
                    let ordinary_proto=self.object_prototype();
                    if depth>0 && matches!(&current,Value::Object(o) if *o==ordinary_proto){break;}
                    for key in self.property_own_keys(&current)?{
                        if !matches!(&key,Value::String(k) if matches!(k.as_str(),"global"|"noScriptRval")){
                            self.audit.unsupported_host_calls+=1;
                            return self.raise_native_error("Error","evaluate: unsupported option".into());
                        }
                    }
                    current=self.property_get_prototype(&current)?;
                    depth+=1;
                }
                let global=self.get_prop(options.clone(),Value::String("global".into()))?;
                if !matches!(global,Value::Undefined) && !self.same_value(&global,&Value::Object(self.global_obj)){
                    self.audit.unsupported_host_calls+=1;
                    return self.raise_native_error("Error","evaluate: independent realm unavailable".into());
                }
                let v=self.get_prop(options.clone(),Value::String("noScriptRval".into()))?;
                no_result=self.to_bool(v);
            }
            if self.audit.sm_load_depth>=64{
                self.audit.unsupported_host_calls+=1;
                return self.raise_native_error("RangeError","evaluate nesting limit exceeded".into());
            }
            self.audit.sm_load_depth+=1;
            let result=self.host_eval_script(source);
            self.audit.sm_load_depth-=1;
            let value=result?;
            return Ok(if no_result{Value::Undefined}else{value});
        }
        let relative=matches!(method,"loadRelativeToScript"|"readRelativeToScript");
        let load=matches!(method,"load"|"loadRelativeToScript");
        if !load && !matches!(method,"read"|"snarf"|"readRelativeToScript"){return Err("unknown shell API".into());}
        let binary=if !load{
            match args.get(1){
                None=>false,
                Some(Value::String(mode))=>mode=="binary",
                _=>return self.raise_native_error("Error","snarf: invalid arguments".into()),
            }
        }else{false};
        if !load && args.is_empty(){return self.raise_native_error("Error","read requires a filename".into());}
        let count=if load{args.len()}else{1};
        for arg in args.iter().take(count){
            let filename=self.js_string_conversion(arg)?;
            let candidate=std::path::PathBuf::from(&filename);
            let candidate=if relative && !candidate.is_absolute(){
                self.source_path.as_deref().and_then(Path::parent).unwrap_or(Path::new(".")).join(candidate)
            }else{candidate};
            let p=match candidate.canonicalize(){
                Ok(p) if (p.starts_with(&root)||self.audit.sm_shared_test_root.as_ref().is_some_and(|r|p.starts_with(r)))&&p.is_file()=>p,
                _=>return self.raise_native_error("Error",format!("can't open {filename}")),
            };
            // Explicit resource bound; rejected calls cannot receive pass credit.
            if std::fs::metadata(&p).map_err(|e|e.to_string())?.len()>16*1024*1024{
                self.audit.unsupported_host_calls+=1;
                return self.raise_native_error("RangeError","shell source exceeds resource limit".into());
            }
            if binary{
                let bytes=match std::fs::read(&p){Ok(b)=>b,Err(_)=>return self.raise_native_error("Error",format!("can't open {filename}"))};
                // Return a genuine Uint8Array with its ordinary live byte
                // backing, not a JS array or a string of encoded bytes.
                let value=self.typed_array_ctor("Uint8Array",&[Value::Number(bytes.len() as f64)])?;
                let Value::Object(view)=value else{return Err("binary read view allocation failed".into());};
                let (buffer,offset,_)=self.view_info(view).ok_or("binary read view missing backing")?;
                self.buffers.with_bytes_mut(buffer.0,|dst|dst[offset..offset+bytes.len()].copy_from_slice(&bytes)).ok_or("binary read backing detached")?;
                self.ta_load_fields(view);
                return Ok(Value::Object(view));
            }
            let text=match std::fs::read_to_string(&p){Ok(s)=>s,Err(_)=>return self.raise_native_error("Error",format!("can't open {filename}"))};
            if !load{return Ok(Value::String(text));}
            if self.audit.sm_load_depth>=64{return self.raise_native_error("RangeError","shell load nesting limit exceeded".into());}
            let previous=self.source_path.replace(p);
            self.audit.sm_load_depth+=1;
            let result=self.host_eval_script(Value::String(text));
            self.audit.sm_load_depth-=1;
            self.source_path=previous;
            result?;
        }
        Ok(Value::Undefined)
    }
    pub fn test262_audit_with_sm_shell(source:&str,path:&Path,headers:&[(String,bool)],module:bool,parse_only:bool,sm_root:Option<&Path>)->AuditReport {
        Self::test262_audit_with_shells(source,path,headers,module,parse_only,sm_root,false)
    }
    fn audit_jsc_install(&mut self)->Result<(),String>{
        self.audit.jsc_shell=true;
        let value=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"ShellJSC.drainMicrotasks".into()};
        let desc=super::property_ops::PropertyDesc{value:Some(value),writable:Some(true),enumerable:Some(false),configurable:Some(true),..Default::default()};
        if !self.property_define_normalized(&Value::Object(self.global_obj),&Value::String("drainMicrotasks".into()),&desc)?{return Err("JSC shell installation failed".into());}
        Ok(())
    }
    pub(super) fn audit_jsc_drain_microtasks(&mut self)->Result<Value,String>{
        if !self.audit.jsc_shell{return self.raise_native_error("TypeError","JSC shell API not enabled".into());}
        self.promise_drain_jobs()?;
        Ok(Value::Undefined)
    }
    pub fn test262_audit_with_shells(source:&str,path:&Path,headers:&[(String,bool)],module:bool,parse_only:bool,sm_root:Option<&Path>,jsc_shell:bool)->AuditReport {
        Self::test262_audit_with_vendor_shells(source,path,headers,module,parse_only,sm_root,jsc_shell,None,false)
    }
    fn audit_d8_install(&mut self,root:&Path,path:&Path)->Result<(),String>{
        let root=root.canonicalize().map_err(|e|e.to_string())?;
        let test=root.join("test/mjsunit").canonicalize().map_err(|e|e.to_string())?;
        let path=path.canonicalize().map_err(|e|e.to_string())?;
        if !test.starts_with(&root)||!path.starts_with(&test){return Err("d8 test source outside permitted root".into());}
        self.audit.d8_root=Some(root);
        let execute=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"ShellD8.file.execute".into()};
        let file=self.make_object_value(vec![("execute".into(),execute)]);
        let d8=self.make_object_value(vec![("file".into(),file)]);
        let desc=super::property_ops::PropertyDesc{value:Some(d8),writable:Some(true),enumerable:Some(false),configurable:Some(true),..Default::default()};
        if !self.property_define_normalized(&Value::Object(self.global_obj),&Value::String("d8".into()),&desc)?{return Err("d8 host installation failed".into());}
        Ok(())
    }
    pub(super) fn audit_d8_execute(&mut self,args:Vec<Value>)->Result<Value,String>{
        let Some(root)=self.audit.d8_root.clone() else{return self.raise_native_error("TypeError","d8 shell not enabled".into());};
        let test=root.join("test").canonicalize().map_err(|e|e.to_string())?;
        for arg in args{
            let name=self.js_string_conversion(&arg)?;
            let candidate=root.join(&name);
            let path=match candidate.canonicalize(){
                Ok(p) if p.starts_with(&test)&&test.starts_with(&root)&&p.is_file()=>p,
                _=>return self.raise_native_error("Error",format!("Error loading file: {name}")),
            };
            if std::fs::metadata(&path).map_err(|e|e.to_string())?.len()>16*1024*1024||self.audit.d8_load_depth>=64{
                self.audit.unsupported_host_calls+=1;
                return self.raise_native_error("RangeError","d8 script resource limit exceeded".into());
            }
            let text=std::fs::read_to_string(&path).map_err(|e|e.to_string())?;
            let prev=self.source_path.replace(path);self.audit.d8_load_depth+=1;
            let result=if self.audit.d8_native_syntax{
                match frontend::parse_d8_audit(&text,false){
                    Ok(program)=>self.run_script_record(&program),
                    Err(e)=>{
                        // Unknown native syntax inside a loaded script must not
                        // satisfy an untyped negative assertion.
                        if e.contains("unsupported d8 intrinsic"){self.audit.unsupported_host_calls+=1;}
                        self.raise_native_error("SyntaxError",e)
                    }
                }
            }else{self.host_eval_script(Value::String(text))};
            self.audit.d8_load_depth-=1;self.source_path=prev;
            result?;
        }
        Ok(Value::Undefined)
    }
    pub(super) fn audit_d8_intrinsic(&mut self,op:&str,args:Vec<Value>)->Result<Value,String>{
        if self.audit.d8_root.is_none()||!self.audit.d8_native_syntax{
            self.audit.unsupported_host_calls+=1;
            return self.raise_native_error("TypeError","d8 native syntax not enabled".into());
        }
        match op{
            "ArrayBufferDetach"=>{
                if args.get(1).is_some_and(|v|!matches!(v,Value::Undefined)){
                    return self.raise_native_error("TypeError","Provided key doesn't match [[ArrayBufferDetachKey]]".into());
                }
                self.detach_array_buffer(&args.first().cloned().unwrap_or(Value::Undefined))
            }
            "PerformMicrotaskCheckpoint"=>{self.promise_drain_jobs()?;Ok(Value::Undefined)}
            "Is64Bit"=>Ok(Value::Bool(usize::BITS==64)),
            _=>{self.audit.unsupported_host_calls+=1;self.raise_native_error("Error","unsupported d8 intrinsic".into())}
        }
    }
    pub fn test262_audit_with_vendor_shells(source:&str,path:&Path,headers:&[(String,bool)],module:bool,parse_only:bool,sm_root:Option<&Path>,jsc_shell:bool,d8_root:Option<&Path>,d8_native_syntax:bool)->AuditReport {
        let mut r=AuditReport{protocol:1,audit_revision:2,tier:"reference_interpreter",phase:"parse",outcome:"incomplete",error_evidence:"none",..Default::default()};
        let parse=|s:&str| if d8_native_syntax&&d8_root.is_some(){frontend::parse_d8_audit(s,module)}else if module {frontend::parse_module_program(s)} else {frontend::parse_script_only(s)};
        let program=match parse(source) {
            Ok(p)=>p,
            Err(e)=>{r.outcome="error";r.error_type=Some("SyntaxError".into());r.error_evidence="parser_result";r.diagnostic=Some(e);return r;}
        };
        r.parse_completed=true;
        if parse_only {r.outcome="success";return r;}
        let mut i=Self::new();
        i.audit.enabled=true;
        i.strict_unhandled_rejections=true;
        i.strict_async_semantics=true;
        i.set_source_path(path);
        r.phase="setup";
        if jsc_shell{
            if let Err(e)=i.audit_jsc_install(){i.audit_exception(&mut r,e);return r;}
        }
        if let Some(root)=sm_root{
            if let Err(e)=i.audit_sm_install(root,path){i.audit_exception(&mut r,e);return r;}
        }
        if let Some(root)=d8_root{
            if let Err(e)=i.audit_d8_install(root,path){i.audit_exception(&mut r,e);return r;}
            i.audit.d8_native_syntax=d8_native_syntax;
        }
        for (h,is_done_helper) in headers {
            let p=match if i.audit.d8_native_syntax{frontend::parse_d8_audit(h,false)}else{frontend::parse_script_only(h)} {
                Ok(p)=>p,Err(e)=>{r.outcome="error";r.diagnostic=Some(e);return r;}
            };
            // The helper files are independent script evaluations; strictness
            // of one Script Record must not leak into the next.
            i.envs[i.current_env].strict=false;
            i.pending_exception=None;
            if let Err(e)=i.run_program(&p) {i.audit_exception(&mut r,e);return r;}
            if *is_done_helper {
                // Capture the official closure immediately, before guest includes
                // can replace its binding. Identity includes its lexical environment.
                match i.lookup_var("$DONE") {
                    Some(Value::Closure{func,env})=>i.audit.done_id=Some((func,env)),
                    _=>i.audit.done_capture_failed=true,
                }
            }
        }
        i.envs[i.current_env].strict=false;
        i.audit_capture_assertions();
        if d8_root.is_some(){
            // Capture the actual mjsunit assertion closures installed by
            // the upstream harness, not the names at guest call sites.
            for name in ["assertEquals","assertSame","assertNotSame","assertTrue","assertFalse","assertThrows","assertThrowsEquals","assertDoesNotThrow","assertArrayEquals","assertInstanceof","assertNull","assertNotNull","assertUndefined","assertNotUndefined","assertUnreachable","assertMatches","assertEqualsDelta"]{
                if let Some(Value::Closure{func,env})=i.lookup_var(name){i.audit.assertion_ids.insert((func,env));}
            }
        }
        i.audit.assertions=0;
        i.audit.done_success=0;i.audit.done_failure=0;i.audit.printed_completion_markers=0;
        i.pending_exception=None;
        r.setup_completed=true;
        if module {
            // Link and evaluation use the actual module runtime, in the same
            // realm and stack-sized worker as ordinary script execution.
            r.phase="resolution";
            let result=std::thread::scope(|scope| {
                std::thread::Builder::new().stack_size(512*1024*1024)
                    .spawn_scoped(scope,|| i.audit_module_link(&program))
                    .map_err(|e|e.to_string())?
                    .join().map_err(|_|"module link worker panicked".to_string())?
            });
            if let Err(e)=result {
                i.audit_exception(&mut r,e);
                // The current linker returns String, not structured JS errors.
                // Resolution errors are observed but cannot get typed credit.
                return r;
            }
            r.link_completed=true;
            i.audit.sm_module_evaluating=true;
            r.phase="runtime";
            i.pending_exception=None;
            let result=std::thread::scope(|scope| {
                std::thread::Builder::new().stack_size(512*1024*1024)
                    .spawn_scoped(scope,|| {let result=i.audit_module_evaluate();i.audit.sm_module_evaluating=false;result})
                    .map_err(|e|e.to_string())?
                    .join().map_err(|_|"module evaluation worker panicked".to_string())?
            });
            if let Err(e)=result{i.audit_exception(&mut r,e);return r;}
        } else {
            r.phase="runtime";
            if let Err(e)=i.run_program(&program){i.audit_exception(&mut r,e);return r;}
        }
        r.evaluation_completed=true;
        r.outcome="success";
        i.audit_snapshot(&mut r);
        r
    }
}
