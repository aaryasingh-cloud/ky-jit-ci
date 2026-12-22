//! String-hint ImportCall specifier ToPrimitive via verified JX-VM guest frames.
use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(src:&str)->Fixture{
 let p=std::env::temp_dir().join(format!("jx-import-spec-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::create_dir(&p).unwrap();
 fs::write(p.join("a.js"),"export const n=7;").unwrap();
 fs::write(p.join("main.js"),src).unwrap();
 Fixture(p)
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
#[test] fn to_string_throw_preserves_rejected_identity(){
 let f=fixture("let error={code:9},calls=0;let p=import({toString(){calls++;throw error;}},{});print('returned',typeof p.then);try{await p;print('bad')}catch(e){print(e===error,calls);}");
 check(run(&f),"returned function\ntrue 1\n");
}
#[test] fn to_string_throw_with_trailing_argument_absent(){
 let f=fixture("let error={code:9};let p=import({toString(){throw error;}});try{await p;print('bad');}catch(e){print(e===error);}");
 check(run(&f),"true\n");
}
#[test] fn to_string_returns_relative_module(){
 let f=fixture("let calls=0;let spec={toString(){calls++;return './a.js'}};print((await import(spec)).n,calls);");
 check(run(&f),"7 1\n");
}
#[test] fn symbol_to_primitive_gets_string_hint(){
 let f=fixture("let spec={[Symbol.toPrimitive](hint){print(hint);return './a.js';}};print((await import(spec)).n);");
 check(run(&f),"string\n7\n");
}
#[test] fn string_method_getter_returns_callable_with_correct_receiver(){
 let f=fixture("let spec={get toString(){print('get');return function(){print(this===spec);return './a.js'}}};print((await import(spec)).n);");
 check(run(&f),"get\ntrue\n7\n");
}
#[test] fn object_to_string_then_value_of_fallback(){
 let f=fixture("let spec={toString(){print('str');return {}},valueOf(){print('value');return './a.js'}};print((await import(spec)).n);");
 check(run(&f),"str\nvalue\n7\n");
}
#[test] fn to_primitive_nonprimitive_rejects_typeerror(){
 let f=fixture("let spec={[Symbol.toPrimitive](){return {}}};try{await import(spec);print('bad')}catch(e){print(e instanceof TypeError)}");
 check(run(&f),"true\n");
}
#[test] fn to_primitive_getter_throw_preserves_identity(){
 let f=fixture("let err={x:7};let spec={get [Symbol.toPrimitive](){throw err;}};try{await import(spec);print('bad')}catch(e){print(e===err)}");
 check(run(&f),"true\n");
}
#[test] fn noncallable_to_string_tries_value_of(){
 let f=fixture("let spec={toString:123,valueOf(){print('value');return './a.js'}};print((await import(spec)).n);");
 check(run(&f),"value\n7\n");
}

#[test] fn conversion_precedes_options_getter(){
 let f=fixture("let seen='';let spec={toString(){seen+='s';return './a.js'}};let opts={get with(){seen+='o';return undefined;}};print((await import(spec,opts)).n,seen);");
 check(run(&f),"7 so\n");
}
#[test] fn thrown_conversion_skips_options_getter(){
 let f=fixture("let seen='',err={code:1};let spec={toString(){seen+='s';throw err}};let opts={get with(){seen+='o';return undefined;}};try{await import(spec,opts);print('bad')}catch(e){print(e===err,seen)}");
 check(run(&f),"true s\n");
}
#[test] fn reentrant_import_from_specifier_retains_cache(){
 let f=fixture("let nested;let spec={toString(){nested=import('./a.js');return './a.js'}};let a=await import(spec),b=await nested;print(a===b,a.n);");
 check(run(&f),"true 7\n");
}
