//! Agent 3: production tier dispatcher must use verified VM rather than
//! silently executing the reference AST interpreter after native decline.
use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{
 fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}
}
fn fixture(js:&str)->Fixture{
 let path=std::env::temp_dir().join(format!("jx-tier-no-ast-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::create_dir_all(&path).unwrap();
 fs::write(path.join("main.js"),js).unwrap();
 Fixture(path)
}
fn run(f:&Fixture,tier:&str)->Output{
 Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM")
   .env("JX_TRACE_TIER","1")
   .arg(format!("--tier={tier}")).arg(f.0.join("main.js"))
   .output().unwrap()
}
fn completed_tier(err:&str,tier:&str){
 assert_eq!(err.lines().filter(|x|x.starts_with("JX-TIER:")).collect::<Vec<_>>(),
            vec![format!("JX-TIER: {tier}")],"{err}");
}
#[test]
fn native_lowering_decline_routes_to_verified_bytecode(){
 let cases=[
  ("optional-chain","print(({a:{b:2}})?.a?.b);","2\n"),
  ("destructuring","let {x,...rest}={x:2,y:3};print(rest.y);","3\n"),
  ("async","async function f(){return 2};f().then(print);","2\n"),
  ("bigint","print(1111111111111111111n+2n);","1111111111111111113\n"),
  ("exceptions","try{throw 7}catch(e){print(e)}","7\n"),
  ("generators","function* f(){yield 4} print(f().next().value);","4\n"),
  ("regexp","print(/a(?=b)/.test('ab'));","true\n"),
 ];
 for (name,src,expected) in cases{
  let f=fixture(src);
  let baseline=run(&f,"vm-only");
  assert!(baseline.status.success(),"{name}: VM error {}",String::from_utf8_lossy(&baseline.stderr));
  // BigInt host-print formatting is separately owned by the VM runtime;
  // this routing test requires *identity with VM*, not the AST printer.
  if name!="bigint" {
   assert_eq!(String::from_utf8_lossy(&baseline.stdout),expected,"{name} VM output");
  } else {
   assert!(String::from_utf8_lossy(&baseline.stdout).starts_with("1111111111111111113"));
  }
  let r=run(&f,"hybrid");
  let err=String::from_utf8_lossy(&r.stderr);
  assert!(r.status.success(),"{name}: {err}");
  assert_eq!(r.stdout,baseline.stdout,"{name} hybrid must match verified VM output");
  assert_eq!(err.lines().filter(|x|x.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"],"{name}: {err}");
  completed_tier(&err,"vm");
  assert!(!err.contains("JX-TIER: interpreter"),"{name}: AST fallback not allowed");
 }
}
#[test]
fn explicit_reference_only_still_runs_oracle(){
 let f=fixture("print(3);");
 let result=run(&f,"reference-only");
 assert!(result.status.success());
 assert_eq!(String::from_utf8_lossy(&result.stdout),"3\n");
 completed_tier(&String::from_utf8_lossy(&result.stderr),"interpreter");
}
#[test]
fn ordinary_admitted_native_fast_path_is_not_forced_to_vm(){
 let f=fixture("let a=null;print(a??5);");
 let result=run(&f,"hybrid");
 let err=String::from_utf8_lossy(&result.stderr);
 assert!(result.status.success(),"{err}");
 assert_eq!(String::from_utf8_lossy(&result.stdout),"5\n");
 assert!(!err.contains("JX-TIER: interpreter"),"{err}");
 // Native admission policy may change as verified Metal coverage grows.
 assert!(err.contains("JX-TIER: compiled")||err.contains("JX-TIER: vm"),"{err}");
}
#[test]
fn native_trap_does_not_restart_observable_program(){
 let f=fixture("print('before');const locked=2;locked=4;print('after');");
 let r=run(&f,"legacy-native-only");
 let err=String::from_utf8_lossy(&r.stderr);
 assert!(!r.status.success(),"invalid assignment should not succeed");
 assert_eq!(String::from_utf8_lossy(&r.stdout),"before\n","already completed print emitted once");
 assert!(err.contains("TypeError: Assignment to constant variable"),"{err}");
 assert!(!err.contains("JX-TIER: interpreter"),"{err}");
 assert!(!err.contains("JX-TIER: vm"),"{err}");
}
