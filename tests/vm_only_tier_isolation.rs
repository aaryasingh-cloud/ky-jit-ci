//! Explicit VM lane must never execute AST or native guest code.
use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Case(PathBuf);
impl Drop for Case {fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
impl Case {
    fn new(source:&str)->Self {
        let p=std::env::temp_dir().join(format!("jx-vm-isolation-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&p).unwrap();
        fs::write(p.join("main.js"),source).unwrap();
        Self(p)
    }
    fn run(&self,args:&[&str],force:bool)->Output{
        let mut cmd=Command::new(env!("CARGO_BIN_EXE_jx"));
        cmd.env_remove("JX_FORCE_VM").env_remove("JX_VM_AUDIT_ASYNC").env("JX_TRACE_TIER","1");
        if force{cmd.env("JX_FORCE_VM","1");}
        cmd.args(args).arg(self.0.join("main.js")).output().unwrap()
    }
}
fn verify(o:Output,code:i32,stdout:&str,entered:bool,completed:bool){
    let stderr=String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(),Some(code),"{stderr}");
    assert_eq!(String::from_utf8_lossy(&o.stdout),stdout,"{stderr}");
    let entries:Vec<_>=stderr.lines().filter(|l|l.starts_with("JX-TIER-ENTER:")).collect();
    let exits:Vec<_>=stderr.lines().filter(|l|l.starts_with("JX-TIER:")).collect();
    assert_eq!(entries,if entered{vec!["JX-TIER-ENTER: vm"]}else{vec![]},"{stderr}");
    assert_eq!(exits,if completed{vec!["JX-TIER: vm"]}else{vec![]},"{stderr}");
    assert!(!stderr.lines().any(|l|l.starts_with("JX-BACKEND:")),"{stderr}");
}
#[test]fn module_sensitive_scripts_never_escape_vm(){
    for source in ["if(false){import('./missing.js');}print(42);",
                   "if(false)eval(\"import('./missing.js')\");print(42);"]{
        verify(Case::new(source).run(&["--tier=vm-only"],false),0,"42\n",true,true);
    }
}
#[test]fn dynamic_scope_never_escapes_vm(){
    verify(Case::new("function f(){eval('var x=42');return x;}print(f());").run(&["--tier","vm-only"],false),0,"42\n",true,true);
}
#[test]fn force_vm_uses_same_lane(){
    verify(Case::new("if(false){import('./missing.js');}print(42);").run(&[],true),0,"42\n",true,true);
}
#[test]fn runtime_failure_does_not_replay(){
    verify(Case::new("print(17);throw new TypeError('stop');").run(&["--tier=vm-only"],false),1,"17\n",true,false);
}
#[test]fn parse_only_never_enters_guest(){
    verify(Case::new("print(42);").run(&["--tier=vm-only","--parse-only"],false),0,"",false,false);
    verify(Case::new("let = ;").run(&["--tier=vm-only","--parse-only"],false),1,"",false,false);
}
#[test]fn graph_and_prelude_use_one_vm_entry(){
    let case=Case::new("import {x} from './dep.js';print(x+seed);");
    fs::write(case.0.join("dep.js"),"export const x=40;").unwrap();
    let pre=case.0.join("prelude.js");
    fs::write(&pre,"var seed=2;").unwrap();
    verify(case.run(&["--tier=vm-only","--module","--prelude",pre.to_str().unwrap()],false),0,"42\n",true,true);
}
#[test]fn missing_module_refuses_before_entry(){
    verify(Case::new("import './missing.js';print(42);").run(&["--tier=vm-only","--module"],false),1,"",false,false);
}
#[test]fn incompatible_native_options_refuse_before_entry(){
    for flag in ["--check","--dump-ir","--lower-err"]{
        verify(Case::new("print(42);").run(&["--tier=vm-only",flag],false),2,"",false,false);
    }
}
