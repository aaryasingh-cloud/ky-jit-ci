use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(module_source:&str,main_source:&str)->Fixture{
 let p=std::env::temp_dir().join(format!("jx-source-phase-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::create_dir(&p).unwrap();
 fs::write(p.join("dep.js"),"export default 12;export const n=34;").unwrap();
 fs::write(p.join("a.js"),module_source).unwrap();
 fs::write(p.join("main.js"),main_source).unwrap();
 Fixture(p)
}
fn run(f:&Fixture,module:bool)->Output{
 let mut cmd=Command::new(env!("CARGO_BIN_EXE_jx"));
 cmd.env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1").arg("--tier=vm-only");
 if module{cmd.arg("--module");}
 cmd.arg(f.0.join("main.js")).output().unwrap()
}
fn check_pass(o:Output,expect:&str){
 let e=String::from_utf8_lossy(&o.stderr);
 assert!(o.status.success(),"{e}");
 assert_eq!(String::from_utf8_lossy(&o.stdout),expect);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test]fn source_phase_request_rejects_import_without_syntax_error(){
 let f=fixture("import source x from './dep.js';export const ok=1;",
               "try{await import('./a.js');print('unexpected');}catch(e){print(e instanceof TypeError);print(e instanceof SyntaxError);}print('continued');");
 check_pass(run(&f,true),"true\nfalse\ncontinued\n");
}
#[test]fn source_phase_from_binding_request_is_not_default_import(){
 let f=fixture("import source from from './dep.js';export const ok=1;",
               "try{await import('./a.js');print('unexpected');}catch(e){print(e instanceof TypeError);}print('continued');");
 check_pass(run(&f,true),"true\ncontinued\n");
}
#[test]fn source_phase_named_source_binding_is_not_default_import(){
 let f=fixture("import source source from './dep.js';export const ok=1;",
               "try{await import('./a.js');print('unexpected');}catch(e){print(e instanceof TypeError);}print('continued');");
 check_pass(run(&f,true),"true\ncontinued\n");
}
#[test]fn default_binding_named_source_still_links(){
 let f=fixture("export default 0;",
               "import source from './dep.js';print(source);");
 check_pass(run(&f,true),"12\n");
}
#[test]fn default_binding_source_with_named_clause_still_links(){
 let f=fixture("export default 0;",
               "import source, {n} from './dep.js';print(source,n);");
 check_pass(run(&f,true),"12 34\n");
}
#[test]fn source_phase_static_entry_is_host_error_not_parser_syntax_error(){
 let f=fixture("export default 0;","import source x from './dep.js';print('unexpected');");
 let o=run(&f,true);
 let e=String::from_utf8_lossy(&o.stderr);
 assert!(!o.status.success(),"{e}");
 assert!(o.stdout.is_empty());
 assert!(e.contains("jx: TypeError: source-phase ModuleSource representation unavailable"),"{e}");
 assert!(!e.contains("JX-MODULE-ERROR: resolution SyntaxError"),"{e}");
 assert!(!e.contains("JX-TIER-ENTER:"),"{e}");
}
#[test]
fn source_phase_newline_grammar_stays_source_phase(){
 let f=fixture("import\nsource\nx\nfrom './dep.js';export const ok=1;",
               "try{await import('./a.js');print('unexpected');}catch(e){print(e instanceof TypeError);}print('after');");
 check_pass(run(&f,true),"true\nafter\n");
}
#[test]
fn unavailable_source_phase_does_not_poison_later_dynamic_import(){
 let f=fixture("import source x from './dep.js';export const ok=1;",
               "try{await import('./a.js');}catch(e){print(e instanceof TypeError);}print((await import('./dep.js')).default);");
 check_pass(run(&f,true),"true\n12\n");
}
#[test]
fn source_phase_binding_may_be_locally_reexported_before_host_rejection(){
 let f=fixture("import source x from './dep.js';export {x};",
               "try{await import('./a.js');print('unexpected');}catch(e){print(e instanceof TypeError);print(e instanceof SyntaxError);}");
 check_pass(run(&f,true),"true\nfalse\n");
}
#[test]
fn duplicate_source_phase_binding_remains_syntax_early_error(){
 let f=fixture("import source x from './dep.js';let x=1;",
               "try{await import('./a.js');print('unexpected');}catch(e){print(e instanceof SyntaxError);print(e instanceof TypeError);}");
 check_pass(run(&f,true),"true\nfalse\n");
}
#[test]
fn unsupported_attribute_syntax_error_precedes_unavailable_module_source(){
 let f=fixture("import source x from './dep.js' with { type:'json' };",
               "try{await import('./a.js');print('unexpected');}catch(e){print(e instanceof SyntaxError);print(e instanceof TypeError);}");
 check_pass(run(&f,true),"true\nfalse\n");
}
#[test]
fn source_phase_unicode_line_terminators_are_lexical_whitespace(){
 let f=fixture("import\n\u{2028}\u{2029}source\n\u{2028}\u{2029}y from './dep.js';",
               "try{await import('./a.js');print('unexpected');}catch(e){print(e instanceof TypeError);print(e instanceof SyntaxError);}");
 check_pass(run(&f,true),"true\nfalse\n");
}
