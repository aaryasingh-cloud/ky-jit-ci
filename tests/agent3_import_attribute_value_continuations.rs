//! ImportCall attribute getters execute through the existing verified VM call ABI.
use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(code:&str)->Fixture{
    let p=std::env::temp_dir().join(format!("jx-attr-getter-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
    fs::create_dir(&p).unwrap();
    fs::write(p.join("a.js"),"export const n=7;").unwrap();
    fs::write(p.join("main.js"),code).unwrap();
    Fixture(p)
}
fn run(f:&Fixture)->Output{
    Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1")
        .args(["--tier=vm-only","--module"]).arg(f.0.join("main.js")).output().unwrap()
}
fn check(out:Output,expected:&str){
    let e=String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(),"unexpected failure: {e}");
    assert_eq!(String::from_utf8_lossy(&out.stdout),expected);
    assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
    assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test] fn value_getter_throw_preserves_original_identity(){
    let f=fixture("let thrown={code:9};let calls=0;try{await import('./a.js',{with:{get ''(){calls++;throw thrown;}}});print('bad');}catch(e){print(e===thrown,calls);}");
    check(run(&f),"true 1\n");
}
#[test] fn value_getter_nonstring_rejects_typeerror(){
    let f=fixture("let calls=0;try{await import('./a.js',{with:{get type(){calls++;return 27;}}});print('bad');}catch(e){print(e instanceof TypeError,calls);}");
    check(run(&f),"true 1\n");
}
#[test] fn value_getter_string_still_rejects_unsupported_attribute(){
    let f=fixture("let calls=0;try{await import('./a.js',{with:{get type(){calls++;return 'json';}}});print('bad');}catch(e){print(e instanceof TypeError,calls);}");
    check(run(&f),"true 1\n");
}
#[test] fn multiple_getters_each_execute_once_in_key_order(){
    let f=fixture("let trace='';try{await import('./a.js',{with:{get a(){trace+='a';return 'x';},get b(){trace+='b';return 'y';}}});print('bad');}catch(e){print(trace,e instanceof TypeError);}");
    check(run(&f),"ab true\n");
}
#[test] fn options_and_attribute_getters_chain_once(){
    let f=fixture("let trace='';let opts={get with(){trace+='o';return {get x(){trace+='x';return 'y';}};}};try{await import('./a.js',opts);print('bad');}catch(e){print(trace,e instanceof TypeError);}");
    check(run(&f),"ox true\n");
}

#[test] fn empty_string_accessor_is_enumerable(){
    let f=fixture("let x={get ''(){return 1;}};print(Object.keys(x).length,JSON.stringify(Object.keys(x)[0]));");
    check(run(&f),"1 \"\"\n");
}
