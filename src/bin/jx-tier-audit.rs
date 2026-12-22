//! Dedicated tier audit child. No fallback, no guest stdout as verdict.
//! VM completion preserves numeric bits and UTF-16 code units. The native
//! C ABI exposes only a raw i64, not a general ECMAScript Value.
#[cfg(feature = "test262-audit")]
mod audit {
    use jx_ir::reference::interpreter::Value;
    use serde_json::{json, Value as Json};
    use std::{ffi::CStr, fs::{self, OpenOptions}, io::Write, path::PathBuf, process::ExitCode};

    fn primitive(v: &Value) -> Json {
        match v {
            Value::Undefined => json!({"kind":"undefined"}),
            Value::Null => json!({"kind":"null"}),
            Value::Bool(b) => json!({"kind":"boolean","value":b}),
            Value::Int(n) => number(*n as f64),
            Value::Float(n) | Value::Number(n) => number(*n),
            Value::String(s) => json!({"kind":"string","utf16":s.encode_utf16().collect::<Vec<_>>()}),
            Value::Utf16String(s) => json!({"kind":"string","utf16":s}),
            _ => json!({"kind":"unsupported_nonprimitive"}),
        }
    }
    fn number(n:f64)->Json {
        // NaN payloads are not observable through SameValue, but preserve -0.
        let bits = if n.is_nan() { f64::NAN.to_bits() } else { n.to_bits() };
        json!({"kind":"number","bits":format!("{bits:016x}")})
    }
    fn error(tier:&str,phase:&str,msg:String,entered:bool)->Json {
        json!({"protocol":1,"tier":tier,"phase":phase,"outcome":"error","execution_entered":entered,"execution_completed":false,"diagnostic":msg})
    }
    fn vm(source:&str)->Json {
        let program=match jx_ir::frontend::parse_script_only(source) {
            Ok(p)=>p,Err(e)=>return error("vm","parse",e,false)
        };
        let lowered=match jx_ir::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&program) {
            Ok(m)=>m,Err(e)=>return error("vm","lower",e,false)
        };
        if let Err(e)=jx_ir::vm::verify_module(&lowered.module) {
            return error("vm","verify",format!("{e:?}"),false)
        }
        let mut interp=jx_ir::vm::Interpreter::new();
        match interp.run(&lowered.module) {
            Ok(v)=>json!({"protocol":1,"tier":"vm","phase":"runtime","outcome":"success","execution_entered":true,"execution_completed":true,"frames_remaining":interp.frames.len(),"uncaught_present":interp.uncaught.is_some(),"completion":primitive(&v)}),
            Err(e)=>{
                let mut j=error("vm","runtime",e,true);
                j["uncaught_present"]=json!(interp.uncaught.is_some());
                if let Some(v)=interp.uncaught.as_ref(){j["uncaught_value"]=primitive(v);}
                j
            }
        }
    }
    fn ffi_error()->Option<String>{
        let p=jx_ir::ffi::jx_last_error();
        if p.is_null(){None}else{Some(unsafe{CStr::from_ptr(p)}.to_string_lossy().into_owned())}
    }
    fn compiled(source:&str)->Json {
        if let Err(e)=jx_ir::frontend::parse_script_only(source) {
            return error("compiled_ffi","parse",e,false)
        }
        let code=jx_ir::ffi::jx_compile(source.as_ptr(),source.len());
        if code.is_null(){return error("compiled_ffi","compile",ffi_error().unwrap_or_else(||"null compile result".into()),false)}
        let ty=jx_ir::ffi::audit_completion_type(code);
        let result=jx_ir::ffi::jx_execute(code);
        let err=ffi_error();
        jx_ir::ffi::jx_free(code);
        if let Some(e)=err{return error("compiled_ffi","runtime",e,true)}
        use jx_ir::Type;
        // Only scalar representations supported by the actual backend ABI.
        // Never read an object/string pointer or treat a raw 1 as undefined
        // without a representation proof from the same compile.
        let completion=match ty.as_ref(){
            Some(Type::I32 { .. }) if i32::try_from(result).is_ok()=>Some(number(result as f64)),
            Some(Type::U32 { .. }) if u32::try_from(result).is_ok()=>Some(number(result as f64)),
            Some(Type::I64 { .. }) if result.unsigned_abs() <= (1u64<<53)=>Some(number(result as f64)),
            Some(Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64)=>Some(number(f64::from_bits(result as u64))),
            Some(Type::Bool) if result==0 || result==1=>Some(json!({"kind":"boolean","value":result==1})),
            Some(Type::Null) if result==0=>Some(json!({"kind":"null"})),
            Some(Type::Undefined) if result==1=>Some(json!({"kind":"undefined"})),
            _=>None,
        };
        json!({"protocol":1,"audit_revision":2,"tier":"compiled_ffi","phase":"runtime","outcome":"success","execution_entered":true,"execution_completed":true,"raw_i64":result.to_string(),"raw_bits":format!("{:016x}",result as u64),"abi":"raw_sysv_i64","representation_proof":ty,"completion":completion})
    }
    pub fn main()->ExitCode {
        let mut args=std::env::args().skip(1);
        let (mut source,mut evidence,mut tier)=(None,None,None);
        while let Some(a)=args.next(){
            match a.as_str(){
                "--source" if source.is_none()=>source=args.next().map(PathBuf::from),
                "--evidence" if evidence.is_none()=>evidence=args.next().map(PathBuf::from),
                "--tier" if tier.is_none()=>tier=args.next(),
                _=>return ExitCode::from(2),
            }
        }
        let (Some(source),Some(evidence),Some(tier))=(source,evidence,tier) else{return ExitCode::from(2)};
        if tier!="vm"&&tier!="compiled_ffi"{return ExitCode::from(2)}
        let source=match fs::read_to_string(source){Ok(s)=>s,Err(_)=>return ExitCode::from(2)};
        // Open exclusively before executing. A crash leaves an empty file,
        // never a fabricated completion record.
        let mut output=match OpenOptions::new().write(true).create_new(true).open(evidence){Ok(f)=>f,Err(_)=>return ExitCode::from(2)};
        let t=tier.clone();
        let report=match std::thread::Builder::new().stack_size(512*1024*1024).spawn(move||if t=="vm"{vm(&source)}else{compiled(&source)}){
            Ok(h)=>match h.join(){Ok(v)=>v,Err(_)=>error(&tier,"internal","audit thread panicked".into(),false)},
            Err(e)=>error(&tier,"internal",e.to_string(),false)
        };
        if serde_json::to_writer(&mut output,&report).is_err()||output.write_all(b"\n").is_err()||output.sync_all().is_err(){return ExitCode::from(2)}
        ExitCode::SUCCESS
    }
}
#[cfg(feature="test262-audit")]
fn main()->std::process::ExitCode{audit::main()}
#[cfg(not(feature="test262-audit"))]
fn main()->std::process::ExitCode{std::process::ExitCode::from(2)}
