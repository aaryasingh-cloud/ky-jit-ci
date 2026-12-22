use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_file(&self.0);}}
fn run(src:&str)->Output{
 let f=Fixture(std::env::temp_dir().join(format!("jx-unary-{}-{}.js",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed))));
 fs::write(&f.0,src).unwrap();
 Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1")
 .arg("--tier=vm-only").arg(&f.0).output().unwrap()
}
fn check(o:Output,s:&str){
 let e=String::from_utf8_lossy(&o.stderr);
 assert!(o.status.success(),"{e}");
 assert_eq!(String::from_utf8_lossy(&o.stdout),s);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test]fn unary_minus_coerces_undefined_to_nan(){
 check(run("print(Number.isNaN(-undefined),Number.isNaN(-void 0));"),"true true\n");
}
#[test]fn unary_minus_preserves_signed_zero(){
 check(run("print(Object.is(-0,-0),Object.is(-null,-0),Object.is(-false,-0));"),"true true true\n");
}
#[test]fn unary_minus_primitive_boolean_and_string(){
 check(run("print(-true,-'2',Number.isNaN(-'abc'),-0.5);"),"-1 -2 true -0.5\n");
}
#[test]fn unary_minus_bigint_uses_bigint_arithmetic(){
 check(run("print(-1n===-1n,typeof -1n);"),"true bigint\n");
}
