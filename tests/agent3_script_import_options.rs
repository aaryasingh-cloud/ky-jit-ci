use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(source:&str)->Fixture{
 let p=std::env::temp_dir().join(format!("jx-script-import-options-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::create_dir(&p).unwrap();
 fs::write(p.join("a.js"),"export const n=7;").unwrap();
 fs::write(p.join("main.js"),source).unwrap();
 Fixture(p)
}
fn run(f:&Fixture)->Output{
 Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1")
 .args(["--tier=vm-only"]).arg(f.0.join("main.js")).output().unwrap()
}
fn check(o:Output,expected:&str){
 let stderr=String::from_utf8_lossy(&o.stderr);
 assert!(o.status.success(),"{stderr}");
 assert_eq!(String::from_utf8_lossy(&o.stdout),expected);
 assert_eq!(stderr.lines().filter(|s|s.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
 assert_eq!(stderr.lines().filter(|s|s.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test]fn script_import_with_empty_options_preserves_fifo(){
 let f=fixture("import('./a.js',{with:{}}).then(ns=>print(ns.n));print('sync');");
 check(run(&f),"sync\n7\n");
}
#[test]fn script_import_invalid_options_rejects_asynchronously(){
 let f=fixture("import('./a.js',{with:7}).catch(e=>print(e instanceof TypeError));print('sync');");
 check(run(&f),"sync\ntrue\n");
}
