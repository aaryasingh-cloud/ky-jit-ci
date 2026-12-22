//! Isolated native Test262 reference-tier audit child.
//! Requires a fresh, supervisor-owned evidence path; never trusts stdout.
#[cfg(feature="test262-audit")]
fn main()->std::process::ExitCode {
    use std::{fs::{self,OpenOptions},io::Write,path::PathBuf,process::ExitCode};
    let mut args=std::env::args().skip(1);
    let (mut input,mut evidence)=(None,None);
    let mut module=false;let mut strict=false;let mut parse_only=false;
    let mut headers=Vec::new();
    let mut sm_root:Option<PathBuf>=None;
    let mut jsc_shell=false;
    let mut d8_root:Option<PathBuf>=None;
    let mut d8_native_syntax=false;
    while let Some(a)=args.next(){
        match a.as_str(){
            "--source"=>input=args.next().map(PathBuf::from),
            "--evidence"=>evidence=args.next().map(PathBuf::from),
            "--include"=>match args.next(){Some(p)=>headers.push(PathBuf::from(p)),None=>return ExitCode::from(2)},
            "--sm-shell-root"=>match args.next(){Some(p)=>sm_root=Some(PathBuf::from(p)),None=>return ExitCode::from(2)},
            "--jsc-shell"=>jsc_shell=true,
            "--d8-shell-root"=>match args.next(){Some(p)=>d8_root=Some(PathBuf::from(p)),None=>return ExitCode::from(2)},
            "--d8-native-syntax"=>d8_native_syntax=true,
            "--module"=>module=true,
            "--strict"=>strict=true,
            "--parse-only"=>parse_only=true,
            _=>return ExitCode::from(2),
        }
    }
    let (Some(input),Some(evidence))=(input,evidence) else{return ExitCode::from(2)};
    if (d8_native_syntax&&d8_root.is_none())||(module&&strict)||(usize::from(jsc_shell)+usize::from(sm_root.is_some())+usize::from(d8_root.is_some())>1){return ExitCode::from(2);}
    let mut source=match fs::read_to_string(&input){Ok(s)=>s,Err(_)=>return ExitCode::from(2)};
    if strict{source.insert_str(0,"\"use strict\";\n");}
    let headers:Vec<(String,bool)>=match headers.iter().map(|p| {
        fs::read_to_string(p).map(|s|(s,p.file_name().and_then(|n|n.to_str())==Some("doneprintHandle.js")))
    }).collect::<Result<_,_>>(){Ok(h)=>h,Err(_)=>return ExitCode::from(2)};
    let report=jx_ir::reference::interpreter::Interpreter::test262_audit_with_vendor_shells(&source,&input,&headers,module,parse_only,sm_root.as_deref(),jsc_shell,d8_root.as_deref(),d8_native_syntax);
    let mut f=match OpenOptions::new().write(true).create_new(true).open(&evidence){Ok(f)=>f,Err(_)=>return ExitCode::from(2)};
    if serde_json::to_writer(&mut f,&report).is_err()||f.write_all(b"\n").is_err()||f.sync_all().is_err(){return ExitCode::from(2);}
    ExitCode::SUCCESS
}
#[cfg(not(feature="test262-audit"))]
fn main()->std::process::ExitCode {
    eprintln!("jx-test262 requires --features test262-audit");
    std::process::ExitCode::from(2)
}
