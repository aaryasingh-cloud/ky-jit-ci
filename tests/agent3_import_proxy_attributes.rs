//! ImportCall Proxy attribute enumeration through the existing verified VM
//! Object.keys, ownKeys/getOwnPropertyDescriptor and Reflect.get continuations.
use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(source:&str)->Fixture{
 let p=std::env::temp_dir().join(format!("jx-import-proxy-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::create_dir(&p).unwrap();fs::write(p.join("a.js"),"export const n=7;").unwrap();fs::write(p.join("main.js"),source).unwrap();Fixture(p)
}
fn run(f:&Fixture)->Output{
 Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1")
 .args(["--tier=vm-only","--module"]).arg(f.0.join("main.js")).output().unwrap()
}
fn check(out:Output,expected:&str){
 let e=String::from_utf8_lossy(&out.stderr);
 assert!(out.status.success(),"unexpected VM failure: {e}");
 assert_eq!(String::from_utf8_lossy(&out.stdout),expected);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test]fn proxy_ownkeys_empty_succeeds(){
 let f=fixture("let calls=0;let attrs=new Proxy({},{ownKeys(){calls++;return [];}});let ns=await import('./a.js',{with:attrs});print(calls,ns.n);");
 check(run(&f),"1 7\n");
}
#[test]fn proxy_ownkeys_throw_rejects_with_original_identity(){
 let f=fixture("let thrown={code:91};let count=0;let bag=new Proxy({},{ownKeys(){count++;throw thrown;}});let p=import('./a.js',{with:bag});print('returned',typeof p.then);try{await p;print('bad')}catch(e){print(e===thrown,count);}");
 check(run(&f),"returned function\ntrue 1\n");
}
#[test]fn proxy_descriptor_throw_rejects_with_original_identity(){
 let f=fixture("let thrown={code:34};let bag=new Proxy({},{ownKeys(){return ['x']},getOwnPropertyDescriptor(){throw thrown}});try{await import('./a.js',{with:bag});print('bad')}catch(e){print(e===thrown);}");
 check(run(&f),"true\n");
}
#[test]fn proxy_filters_symbol_and_non_enumerable_names(){
 let f=fixture("let s=Symbol('s'),gets=0,descs=0;let bag=new Proxy({},{ownKeys(){return [s,'hidden']},getOwnPropertyDescriptor(t,k){descs++;return {configurable:true,enumerable:false,value:'x'}},get(){gets++;throw new Error('not called')}});let ns=await import('./a.js',{with:bag});print(ns.n,descs,gets);");
 check(run(&f),"7 1 0\n");
}
#[test]fn proxy_enumerable_key_triggers_get_then_unsupported_rejection(){
 let f=fixture("let log='';let bag=new Proxy({},{ownKeys(){log+='k';return ['type']},getOwnPropertyDescriptor(){log+='d';return {configurable:true,enumerable:true,value:'json'}},get(t,k){log+='g';return 'json'}});try{await import('./a.js',{with:bag});print('bad')}catch(e){print(e instanceof TypeError,log);}");
 check(run(&f),"true kdg\n");
}
#[test]fn proxy_nonstring_value_rejected_after_get(){
 let f=fixture("let calls=0;let bag=new Proxy({},{ownKeys(){return ['type']},getOwnPropertyDescriptor(){return {configurable:true,enumerable:true,value:'x'}},get(){calls++;return 32}});try{await import('./a.js',{with:bag});print('bad')}catch(e){print(e instanceof TypeError,calls);}");
 check(run(&f),"true 1\n");
}
#[test]fn proxy_order_of_multiple_value_reads_preserved(){
 let f=fixture("let log='';let bag=new Proxy({},{ownKeys(){return ['b','a']},getOwnPropertyDescriptor(t,k){return {configurable:true,enumerable:true,value:'x'}},get(t,k){log+=k;return 'x'}});try{await import('./a.js',{with:bag});print('bad')}catch(e){print(e instanceof TypeError,log);}");
 check(run(&f),"true ba\n");
}

#[test]fn proxy_reentrant_import_retains_module_identity(){
 let f=fixture("let nested;let attrs=new Proxy({},{ownKeys(){nested=import('./a.js');return []}});let a=await import('./a.js',{with:attrs}),b=await nested;print(a===b,a.n);");
 check(run(&f),"true 7\n");
}
#[test]fn revoked_proxy_rejects_promise_not_synchronous_throw(){
 let f=fixture("let r=Proxy.revocable({},{});r.revoke();let p;try{p=import('./a.js',{with:r.proxy});print('returned')}catch(e){print('bad sync')};try{await p;print('bad resolve')}catch(e){print(e instanceof TypeError)}");
 check(run(&f),"returned\ntrue\n");
}
