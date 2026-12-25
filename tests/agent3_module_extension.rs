use jx_ir::{frontend::parse_module_program,vm::modules::{load_source_graph,extend_source_graph,ModuleStatus,ResolvedBinding,ExportResolution}};
use std::{fs,path::PathBuf,sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(files:&[(&str,&str)])->Fixture{
 let p=std::env::temp_dir().join(format!("jx-module-extension-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::create_dir(&p).unwrap();
 for (n,s) in files{fs::write(p.join(n),s).unwrap();}
 Fixture(p)
}
#[test]fn extension_reuses_canonical_dependency_and_status(){
 let f=fixture(&[("base.js","export let n=7;"),("extra.js","export {n} from './base.js';")]);
 let (mut r,base)=load_source_graph(&f.0.join("base.js"),&parse_module_program("export let n=7;").unwrap()).unwrap();
 r.set_status(base,ModuleStatus::Evaluating).unwrap();r.set_status(base,ModuleStatus::Evaluated).unwrap();
 let extra=extend_source_graph(&mut r,&f.0.join("extra.js"),&parse_module_program("export {n} from './base.js';").unwrap()).unwrap();
 assert_ne!(base,extra);assert_eq!(r.records.len(),2);
 assert_eq!(r.get(base).unwrap().status,ModuleStatus::Evaluated);
 assert_eq!(r.resolve_binding(extra,"n").unwrap(),ExportResolution::Binding(ResolvedBinding::Local{module:base,name:"n".into()}));
 let same=extend_source_graph(&mut r,&f.0.join("./extra.js"),&parse_module_program("export {n} from './base.js';").unwrap()).unwrap();
 assert_eq!(same,extra);assert_eq!(r.records.len(),2);
}
#[test]fn failed_extension_rolls_back_new_records_and_ids(){
 let f=fixture(&[("base.js","export let n=7;"),("bad.js","import {missing} from './child.js';"),("child.js","export let x=1;"),("good.js","export let z=2;")]);
 let (mut r,base)=load_source_graph(&f.0.join("base.js"),&parse_module_program("export let n=7;").unwrap()).unwrap();
 assert!(extend_source_graph(&mut r,&f.0.join("bad.js"),&parse_module_program("import {missing} from './child.js';").unwrap()).is_err());
 assert_eq!(r.records.len(),1);assert_eq!(r.get(base).unwrap().status,ModuleStatus::Linked);
 let good=extend_source_graph(&mut r,&f.0.join("good.js"),&parse_module_program("export let z=2;").unwrap()).unwrap();
 assert_eq!(good.0,base.0+1);
}

#[test]fn host_resolution_failure_is_transactional(){
 let f=fixture(&[("base.js","export let n=7;"),("bad.js","import './child.js';import './missing.js';"),("child.js","export let x=1;"),("good.js","export let z=2;")]);
 let (mut r,base)=load_source_graph(&f.0.join("base.js"),&parse_module_program("export let n=7;").unwrap()).unwrap();
 r.set_status(base,ModuleStatus::Evaluating).unwrap();r.set_status(base,ModuleStatus::Evaluated).unwrap();
 let err=extend_source_graph(&mut r,&f.0.join("bad.js"),&parse_module_program("import './child.js';import './missing.js';").unwrap()).unwrap_err();
 // A missing child is `Unresolvable` with node's code (a dynamic import of
 // this graph rejects with `code: "ERR_MODULE_NOT_FOUND"`); either way it is
 // a host resolution failure, never an internal one.
 assert!(matches!(err,jx_ir::vm::modules::GraphLoadError::Unresolvable{code:"ERR_MODULE_NOT_FOUND",..}
     |jx_ir::vm::modules::GraphLoadError::HostResolution(_)));
 assert!(err.to_string().starts_with("TypeError: "));
 assert_eq!(r.records.len(),1);assert_eq!(r.get(base).unwrap().status,ModuleStatus::Evaluated);
 let good=extend_source_graph(&mut r,&f.0.join("good.js"),&parse_module_program("export let z=2;").unwrap()).unwrap();
 assert_eq!(good.0,base.0+1);
}
