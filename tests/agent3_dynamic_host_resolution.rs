use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(files:&[(&str,&str)])->Fixture{
    let p=std::env::temp_dir().join(format!("jx-host-resolution-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
    fs::create_dir(&p).unwrap();
    for (name,text) in files{fs::write(p.join(name),text).unwrap();}
    Fixture(p)
}
fn run(f:&Fixture)->Output{
    Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1")
        .args(["--tier=vm-only","--module"]).arg(f.0.join("main.js")).output().unwrap()
}
fn check(o:Output,expected:&str){
    let e=String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success(),"{e}");
    assert_eq!(String::from_utf8_lossy(&o.stdout),expected);
    assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
    assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test]
fn nested_missing_dependency_rejects_and_scheduler_continues(){
    let f=fixture(&[("a.js","import './missing.js';print('unexpected');"),("good.js","export let n=7;"),
        ("main.js","let p=import('./a.js');try{await p;print('unexpected success');}catch(e){print(e instanceof Error && e.code==='ERR_MODULE_NOT_FOUND');}let ns=await import('./good.js');print(ns.n);")]);
    // node v22.24.0: a missing module anywhere in the newly loaded graph is
    // ERR_MODULE_NOT_FOUND, and the scheduler keeps running afterwards.
    check(run(&f),"true\n7\n");
}
#[test]
fn nested_bare_specifier_rejects(){
    let f=fixture(&[("a.js","import 'bare-package';print('unexpected');"),("main.js","try{await import('./a.js');print('unexpected success');}catch(e){print(e instanceof TypeError);}print('continued');")]);
    check(run(&f),"true\ncontinued\n");
}
#[test]
fn nested_syntax_error_keeps_distinct_error_kind(){
    let f=fixture(&[("a.js","import './bad.js';"),("bad.js","break;"),("main.js","try{await import('./a.js');print('unexpected success');}catch(e){print(e instanceof SyntaxError);}print('continued');")]);
    check(run(&f),"true\ncontinued\n");
}
#[test]
fn static_missing_dependency_does_not_emit_syntax_phase_or_execute(){
    let f=fixture(&[("main.js","import './missing.js';print('unexpected');")]);
    let o=run(&f);let e=String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success());assert!(o.stdout.is_empty());
    assert!(!e.contains("JX-MODULE-ERROR:"));assert!(!e.contains("JX-TIER-ENTER:"));
    assert!(e.contains("cannot resolve module"));
}
#[test]
fn direct_import_of_directory_rejects_and_continues(){
    let f=fixture(&[("main.js","try{await import('./dir');print('unexpected success');}catch(e){print(e.constructor.name+'|'+e.code);}print('continued');")]);
    fs::create_dir(f.0.join("dir")).unwrap();
    // node v22.24.0: a directory specifier is ERR_UNSUPPORTED_DIR_IMPORT, an
    // `Error` (ES modules have no directory/index resolution).
    check(run(&f),"Error|ERR_UNSUPPORTED_DIR_IMPORT\ncontinued\n");
}
#[test]
fn direct_import_of_invalid_utf8_rejects_and_continues(){
    let f=fixture(&[("main.js","try{await import('./bad.js');print('unexpected success');}catch(e){print(e.constructor.name+'|'+e.message);}print('continued');")]);
    fs::write(f.0.join("bad.js"),[0xff,0xfe]).unwrap();
    // node v22.24.0: bytes that are not valid UTF-8 are a guest SyntaxError
    // ("Invalid or unexpected token"), never a host read failure.
    check(run(&f),"SyntaxError|Invalid or unexpected token\ncontinued\n");
}
#[cfg(unix)]
#[test]
fn direct_import_of_symlink_cycle_rejects_and_continues(){
    let f=fixture(&[("main.js","let p;try{p=import('./cycle.js');print('returned');}catch(e){print('unexpected synchronous throw');}try{await p;}catch(e){print(e.constructor.name+'|'+e.code);}print('continued');")]);
    std::os::unix::fs::symlink("cycle.js",f.0.join("cycle.js")).unwrap();
    // node v22.24.0: a link that cannot be stat'ed is ERR_MODULE_NOT_FOUND.
    check(run(&f),"returned\nError|ERR_MODULE_NOT_FOUND\ncontinued\n");
}
