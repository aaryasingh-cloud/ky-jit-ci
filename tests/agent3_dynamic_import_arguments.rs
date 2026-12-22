use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(body:&str)->Fixture{
 let p=std::env::temp_dir().join(format!("jx-import-args-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::create_dir(&p).unwrap();
 fs::write(p.join("a.js"),"export const n=7;").unwrap();
 fs::write(p.join("main.js"),body).unwrap();Fixture(p)
}
fn run(f:&Fixture)->Output{
 Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1")
     .args(["--tier=vm-only","--module"]).arg(f.0.join("main.js")).output().unwrap()
}
fn check(o:Output,expect:&str){
 let stderr=String::from_utf8_lossy(&o.stderr);
 assert!(o.status.success(),"{stderr}");
 assert_eq!(String::from_utf8_lossy(&o.stdout),expect);
 assert_eq!(stderr.lines().filter(|s|s.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
 assert_eq!(stderr.lines().filter(|s|s.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test]fn undefined_options_preserves_success(){let f=fixture("print((await import('./a.js',undefined)).n);");check(run(&f),"7\n");}
#[test]fn empty_options_preserves_success(){let f=fixture("print((await import('./a.js',{})).n);");check(run(&f),"7\n");}
#[test]fn undefined_with_attribute_preserves_success(){let f=fixture("print((await import('./a.js',{with:undefined})).n);");check(run(&f),"7\n");}
#[test]fn empty_with_attribute_preserves_success(){let f=fixture("print((await import('./a.js',{with:{}})).n);");check(run(&f),"7\n");}
#[test]fn invalid_options_reject_promise_not_throw(){let f=fixture("let p;try{p=import('./a.js',null);print('returned');}catch(e){print('wrong sync');}try{await p;}catch(e){print(e instanceof TypeError);}print('continued');");check(run(&f),"returned\ntrue\ncontinued\n");}
#[test]fn invalid_with_attribute_rejects_promise(){let f=fixture("try{await import('./a.js',{with:7});print('wrong');}catch(e){print(e instanceof TypeError);}print('continued');");check(run(&f),"true\ncontinued\n");}
#[test]fn unsupported_with_attribute_rejects_promise(){let f=fixture("try{await import('./a.js',{with:{type:'json'}});print('wrong');}catch(e){print(e instanceof TypeError);}print('continued');");check(run(&f),"true\ncontinued\n");}
#[test]fn symbol_specifier_rejects_promise_not_throw(){let f=fixture("let p;try{p=import(Symbol('a'));print('returned');}catch(e){print('wrong sync');}try{await p;}catch(e){print(e instanceof TypeError);}print('continued');");check(run(&f),"returned\ntrue\ncontinued\n");}
#[test]fn numeric_specifier_converts_before_host_resolution(){let f=fixture("let p;try{p=import(123);print('returned');}catch(e){print('wrong sync');}try{await p;}catch(e){print(e instanceof Error);}print('continued');");check(run(&f),"returned\ntrue\ncontinued\n");}
#[test]
fn bigint_options_reject_promise(){
 let f=fixture("try{await import('./a.js',1n);print('unexpected');}catch(e){print(e instanceof TypeError);}print('continued');");
 check(run(&f),"true\ncontinued\n");
}
#[test]
fn bigint_with_attributes_reject_promise(){
 let f=fixture("try{await import('./a.js',{with:1n});print('unexpected');}catch(e){print(e instanceof TypeError);}print('continued');");
 check(run(&f),"true\ncontinued\n");
}
#[test]
fn option_getter_executes_exactly_once(){
 let f=fixture("let opts={get with(){print('getter ran');return undefined;}};let p=import('./a.js',opts);p.then(ns=>print(ns.n));");
 check(run(&f),"getter ran\n7\n");
}
#[test]
fn attribute_getter_is_not_silently_skipped(){
 let f=fixture("let opts={with:{get type(){print('getter ran');return 'json';}}};import('./a.js',opts).catch(e=>print(e instanceof TypeError));");
 check(run(&f),"getter ran\ntrue\n");
}
