use std::{fs,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
fn run(src:&str,args:&[&str])->Output{
 let p=std::env::temp_dir().join(format!("jx-agent3-tier-{}-{}.js",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::write(&p,src).unwrap();
 let o=Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1").args(args).arg(&p).output().unwrap();fs::remove_file(p).unwrap();o
}
fn vm(src:&str,args:&[&str],out:&str){
 let o=run(src,args);let e=String::from_utf8_lossy(&o.stderr);
 assert!(o.status.success(),"{e}");assert_eq!(String::from_utf8_lossy(&o.stdout),out);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test]fn strict_eval_is_vm_only(){vm("\"use strict\";try{eval('var static;');}catch(e){print(e.name);}",&["--tier=vm-only"],"SyntaxError\n");}
#[test]fn dead_dynamic_import_is_vm_only(){vm("if(false) import('./missing.js');print(42);",&["--tier=vm-only"],"42\n");}
#[test]fn hybrid_eval_uses_vm(){vm("\"use strict\";try{eval('var static;');}catch(e){print(e.name);}",&["--tier=hybrid"],"SyntaxError\n");}
#[test]fn standalone_module_isolation(){vm("let x=7;print(this===undefined,typeof globalThis.x);",&["--tier=vm-only","--module"],"true undefined\n");}
#[test]fn standalone_top_level_await(){vm("let x=await Promise.resolve(7);print(x,this===undefined,typeof globalThis.x);",&["--tier=vm-only","--module"],"7 true undefined\n");}
#[test]fn module_linkage_declines_before_execution(){
 let o=run("print(42);import './missing.js';",&["--tier=vm-only","--module"]);
 let e=String::from_utf8_lossy(&o.stderr);assert!(!o.status.success());assert!(o.stdout.is_empty());assert!(!e.contains("JX-TIER-ENTER:"));
}
#[test]fn native_only_module_declines_before_execution(){
 let o=run("print(42);",&["--tier=metal-only","--module"]);
 let e=String::from_utf8_lossy(&o.stderr);assert!(!o.status.success());assert!(o.stdout.is_empty());assert!(!e.contains("JX-TIER-ENTER:"));
}
#[test]fn local_export_isolated(){vm("export let x=7;print(x,typeof globalThis.x);",&["--tier=vm-only","--module"],"7 undefined\n");}
#[test]fn module_await_rejection_caught(){vm("try{await Promise.reject(9);}catch(e){print(e);}",&["--tier=vm-only","--module"],"9\n");}
#[test]fn module_await_preserves_lexical_this(){vm("let x=await Promise.resolve(5);let f=()=>this;print(x,f()===undefined,typeof arguments);",&["--tier=vm-only","--module"],"5 true undefined\n");}
#[test]fn module_pending_entry_not_completed(){
 let o=run("await new Promise(()=>{});print(42);",&["--tier=vm-only","--module"]);
 let e=String::from_utf8_lossy(&o.stderr);assert!(!o.status.success());assert!(o.stdout.is_empty());assert!(e.contains("JX-TIER-ENTER: vm"));assert!(!e.contains("JX-TIER: vm"));
}
