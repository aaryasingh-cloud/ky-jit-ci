use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(source:&str)->Fixture{
 let p=std::env::temp_dir().join(format!("jx-import-getter-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::create_dir(&p).unwrap();
 fs::write(p.join("a.js"),"export const n=7;").unwrap();
 fs::write(p.join("main.js"),source).unwrap();
 Fixture(p)
}
fn run(f:&Fixture)->Output{
 Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1")
 .args(["--tier=vm-only","--module"]).arg(f.0.join("main.js")).output().unwrap()
}
fn check(o:Output,expect:&str){
 let e=String::from_utf8_lossy(&o.stderr);
 assert!(o.status.success(),"{e}");
 assert_eq!(String::from_utf8_lossy(&o.stdout),expect);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test]fn getter_returns_undefined_once(){
 let f=fixture("let calls=0;let options={get with(){calls++;return undefined;}};let ns=await import('./a.js',options);print(calls,ns.n);");
 check(run(&f),"1 7\n");
}
#[test]fn getter_throws_original_object_into_import_promise(){
 let f=fixture("let original={code:123};let calls=0;let options={get with(){calls++;throw original;}};let p;try{p=import('./a.js',options);print('promise');}catch(e){print('sync throw');}try{await p;}catch(e){print(e===original);}print(calls);");
 check(run(&f),"promise\ntrue\n1\n");
}
#[test]fn getter_returns_invalid_with_type_as_rejected_promise(){
 let f=fixture("let calls=0;let options={get with(){calls++;return 23;}};try{await import('./a.js',options);print('unexpected');}catch(e){print(e instanceof TypeError);}print(calls);");
 check(run(&f),"true\n1\n");
}
#[test]fn getter_returns_empty_attribute_object(){
 let f=fixture("let calls=0;let options={get with(){calls++;return {};}};let ns=await import('./a.js',options);print(calls,ns.n);");
 check(run(&f),"1 7\n");
}
#[test]
fn getter_receives_actual_options_this(){
 let f=fixture("let opts={get with(){print(this===opts);return undefined;}};print((await import('./a.js',opts)).n);");
 check(run(&f),"true\n7\n");
}
#[test]
fn inherited_getter_observable_once(){
 let f=fixture("let calls=0;let parent={get with(){calls++;print('parent');return undefined;}};let opts=Object.create(parent);let ns=await import('./a.js',opts);print(calls,ns.n);");
 check(run(&f),"parent\n1 7\n");
}
#[test]
fn reentrant_import_from_getter_retains_cache(){
 let f=fixture("let calls=0;let p2;let opts={get with(){calls++;p2=import('./a.js');print('getter');return undefined;}};let p=import('./a.js',opts);let ns=await p;let ns2=await p2;print(calls,ns===ns2,ns.n);");
 check(run(&f),"getter\n1 true 7\n");
}
#[test]
fn getter_returns_null_prototype_attribute_bag(){
 let f=fixture("let opts={get with(){return Object.create(null);}};print((await import('./a.js',opts)).n);");
 check(run(&f),"7\n");
}
#[test]
fn getter_side_effect_is_synchronous_before_import_returns_promise(){
 let f=fixture("let calls=0;let opts={get with(){calls++;return undefined;}};let p=import('./a.js',opts);print('sync',calls);await p;print('after',calls);");
 check(run(&f),"sync 1\nafter 1\n");
}
