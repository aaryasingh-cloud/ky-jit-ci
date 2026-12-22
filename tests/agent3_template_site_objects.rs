//! Certified tagged-template object semantics in existing register-based JX-VM.
use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(src:&str)->Fixture{
 let p=std::env::temp_dir().join(format!("jx-template-site-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::create_dir(&p).unwrap();fs::write(p.join("a.js"),"export const n=7;").unwrap();fs::write(p.join("main.js"),src).unwrap();Fixture(p)
}
fn run(f:&Fixture)->Output{
 Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1")
 .args(["--tier=vm-only","--module"]).arg(f.0.join("main.js")).output().unwrap()
}
fn check(out:Output,expected:&str){
 let e=String::from_utf8_lossy(&out.stderr);
 assert!(out.status.success(),"unexpected VM error: {e}");
 assert_eq!(String::from_utf8_lossy(&out.stdout),expected);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test]fn template_site_import_specifier_executes(){
 let f=fixture("let ns=await import((a=>a[0])`./a.js`);print(ns.n);");
 check(run(&f),"7\n");
}
#[test]fn template_site_cooked_raw_frozen(){
 let f=fixture("function tag(v){print(v[0],v.raw[0],Object.isFrozen(v),Object.isFrozen(v.raw));return v[0]};print(tag`hello`);");
 check(run(&f),"hello hello true true\nhello\n");
}
#[test]fn template_site_identity_reused_across_calls(){
 let f=fixture("function tag(t){return t};function f(){return tag`x`};print(f()===f());");
 check(run(&f),"true\n");
}
#[test]fn separate_template_sites_have_distinct_identity(){
 let f=fixture("function tag(t){return t};let a=tag`x`,b=tag`x`;print(a!==b);");
 check(run(&f),"true\n");
}
#[test]fn raw_preserves_literal_escapes(){
 let f=fixture("function tag(v){print(JSON.stringify(v[0]),JSON.stringify(v.raw[0]))};tag`a\\nb`;");
 check(run(&f),"\"a\\nb\" \"a\\\\nb\"\n");
}
#[test]fn substitutions_evaluate_left_to_right(){
 let f=fixture("let trace='';function sub(v){trace+=v;return v};function tag(t,a,b){print(t.length,a,b,trace)};tag`a${sub(1)}b${sub(2)}c`;");
 check(run(&f),"3 1 2 12\n");
}
#[test]fn raw_property_has_frozen_non_enumerable_descriptor(){
 let f=fixture("function tag(t){return t};let a=tag`hello`;let d=Object.getOwnPropertyDescriptor(a,'raw');print(d.enumerable,d.writable,d.configurable,Object.isExtensible(a),Object.isExtensible(a.raw));");
 check(run(&f),"false false false false false\n");
}
#[test]fn invalid_escape_in_tag_has_undefined_cooked(){
 let f=fixture("function tag(t){print(t[0]===undefined,JSON.stringify(t.raw[0]))};tag`\\8`;");
 check(run(&f),"true \"\\\\8\"\n");
}
