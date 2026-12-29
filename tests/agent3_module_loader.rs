use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn fixture(files:&[(&str,&str)])->Fixture{
 let p=std::env::temp_dir().join(format!("jx-agent3-graph-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
 fs::create_dir(&p).unwrap();
 for (name,text) in files{fs::write(p.join(name),text).unwrap();}
 Fixture(p)
}
fn run(f:&Fixture,extra:&[&str])->Output{
 Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1").args(["--tier=vm-only","--module"]).args(extra).arg(f.0.join("main.js")).output().unwrap()
}
fn check(o:Output,expected:&str){
 let e=String::from_utf8_lossy(&o.stderr);assert!(o.status.success(),"{e}");
 assert_eq!(String::from_utf8_lossy(&o.stdout),expected);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>(),vec!["JX-TIER-ENTER: vm"]);
 assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: vm"]);
}
#[test] fn live_named_import(){
 let f=fixture(&[("a.js","export let n=1;export function inc(){n++;}"),("main.js","import {n,inc} from './a.js';print(n);inc();print(n,typeof globalThis.n);")]);
 check(run(&f,&[]),"1\n2 undefined\n");
}
#[test] fn default_expression_is_snapshot(){
 let f=fixture(&[("a.js","export let n=1;export default n;export function inc(){n++;}"),("main.js","import d,{n,inc} from './a.js';inc();print(d,n);")]);
 check(run(&f,&[]),"1 2\n");
}
#[test] fn canonical_path_once_and_dependency_order(){
 let f=fixture(&[("a.js","print('a');export let x=7;"),("b.js","print('b');"),("main.js","export {x} from './a.js';import './b.js';import '././a.js';print('main');")]);
 check(run(&f,&[]),"a\nb\nmain\n");
}
#[test] fn star_reexport_live(){
 let f=fixture(&[("a.js","export let n=1;export function inc(){n++;}"),("b.js","export * from './a.js';"),("main.js","import {n,inc} from './b.js';inc();print(n);")]);
 check(run(&f,&[]),"2\n");
}
#[test] fn missing_export_before_side_effect(){
 let f=fixture(&[("a.js","print('unexpected');export let n=1;"),("main.js","import {missing} from './a.js';print('unexpected root');")]);
 let o=run(&f,&[]);let e=String::from_utf8_lossy(&o.stderr);
 assert!(!o.status.success());assert!(o.stdout.is_empty());assert!(!e.contains("JX-TIER-ENTER:"));
}
#[test] fn ambiguous_star_before_side_effect(){
 let f=fixture(&[("a.js","print('unexpected');export let n=1;"),("b.js","export let n=2;"),("c.js","export * from './a.js';export * from './b.js';"),("main.js","import {n} from './c.js';print(n);")]);
 let o=run(&f,&[]);let e=String::from_utf8_lossy(&o.stderr);
 assert!(!o.status.success());assert!(o.stdout.is_empty());assert!(e.contains("ambiguous export"));assert!(!e.contains("JX-TIER-ENTER:"));
}
#[test] fn empty_named_reexport_loads_dependency(){
 let f=fixture(&[("a.js","print('dependency');"),("main.js","export {} from './a.js';print('entry');")]);
 check(run(&f,&[]),"dependency\nentry\n");
}
#[test] fn synchronous_graph_has_one_job_checkpoint(){
 let f=fixture(&[("a.js","print('a');Promise.resolve().then(()=>print('job'));export let n=1;"),("main.js","import {n} from './a.js';print('root',n);")]);
 check(run(&f,&[]),"a\nroot 1\njob\n");
}
#[test] fn prelude_shares_realm_with_dependency(){
 let f=fixture(&[("harness.js","var n=7;"),("a.js","export function read(){return n;}"),("main.js","import {read} from './a.js';print(read());")]);
 check(run(&f,&["--prelude",f.0.join("harness.js").to_str().unwrap()]),"7\n");
}
#[test] fn cyclic_function_and_tdz(){
 let f=fixture(&[("a.js","import {read} from './main.js';print(read());export let value=7;"),("main.js","import {value} from './a.js';export function read(){return 9;}print(value);")]);
 check(run(&f,&[]),"9\n7\n");
}
#[test] fn namespace_live_identity_and_descriptor(){
 let f=fixture(&[("a.js","export let n=1;export function inc(){n++;}"),("b.js","export * as ns from './a.js';"),("main.js","import * as a from './a.js';import {ns} from './b.js';print(a===ns,a.n);a.inc();let d=Object.getOwnPropertyDescriptor(a,'n');print(a.n,d.value,d.writable,d.enumerable,d.configurable);")]);
 check(run(&f,&[]),"true 1\n2 2 true true false\n");
}
#[test] fn namespace_exotic_integrity(){
 let f=fixture(&[("a.js","export let n=1;"),("main.js","import * as a from './a.js';let caught=false;try{a.n=7;}catch(e){caught=e instanceof TypeError;}print(caught,a.n,Reflect.set(a,'n',1),Reflect.set(a,'other',1));print(Reflect.defineProperty(a,'n',{value:1}),Reflect.defineProperty(a,'n',{value:2}),Reflect.defineProperty(a,'n',{writable:false}));print(Reflect.deleteProperty(a,'n'),Reflect.deleteProperty(a,'other'),Object.getPrototypeOf(a)===null,Object.isExtensible(a),Object.isSealed(a),Object.isFrozen(a));print(Object.prototype.toString.call(a),a[Symbol.toStringTag]);")]);
 check(run(&f,&[]),"true 1 false false\ntrue false false\nfalse true true false true false\n[object Module] Module\n");
}
#[test] fn namespace_key_order_and_ambiguity(){
 let f=fixture(&[("a.js","let n=1;export {n as '2',n as '10',n as x};export default n;"),("b.js","export let x=2;export let z=3;"),("c.js","export * from './a.js';export * from './b.js';"),("main.js","import * as ns from './c.js';print(Object.keys(ns).join(','),Reflect.ownKeys(ns).length,ns[10],ns[2],('x' in ns),('default' in ns));")]);
 check(run(&f,&[]),"10,2,z 4 1 1 false false\n");
}
#[test] fn namespace_tdz_in_cycle(){
 let f=fixture(&[("a.js","import * as ns from './main.js';let caught=false;try{ns.x;}catch(e){caught=e instanceof ReferenceError;}print(caught,'x' in ns,Reflect.ownKeys(ns).join===undefined?0:Reflect.ownKeys(ns).length);"),("main.js","import './a.js';export let x=7;")]);
 check(run(&f,&[]),"true true 2\n");
}
#[test] fn captured_module_const_is_immutable(){
 let f=fixture(&[("main.js","const n=7;let caught=false;try{(()=>n=9)();}catch(e){caught=e instanceof TypeError;}print(caught,n);")]);
 check(run(&f,&[]),"true 7\n");
}
#[test] fn module_class_binding_is_mutable(){
 let f=fixture(&[("main.js","class C{};C=null;print(C===null,typeof globalThis.C);")]);
 check(run(&f,&[]),"true undefined\n");
}
#[test] fn default_expression_names(){
 let f=fixture(&[("a.js","export default (function(){return 1;});"),("b.js","export default class{}"),("main.js","import f from './a.js';import C from './b.js';print(f.name,C.name,f());")]);
 check(run(&f,&[]),"default default 1\n");
}
#[test] fn namespace_for_in_tdz_and_instanceof(){
 let f=fixture(&[("main.js","import * as ns from './main.js';let caught=false;try{for(let k in ns){throw 7;}}catch(e){caught=e instanceof ReferenceError;}print(caught,ns instanceof Object);export let x=7;")]);
 check(run(&f,&[]),"true false\n");
}
#[cfg(unix)]
#[test] fn symlinked_dependency_preserves_relative_module_identity(){
 let origin=fixture(&[("dep.js","export {x} from './main.js';export let y=3;"),("main.js","export let x=99;")]);
 let overlay=fixture(&[("main.js","import {y} from './dep.js';import * as ns from './dep.js';export let x=7;print(y,ns.x);")]);
 std::os::unix::fs::symlink(origin.0.join("dep.js"),overlay.0.join("dep.js")).unwrap();
 check(run(&overlay,&[]),"3 7\n");
}
#[test] fn async_graph_sibling_releases_pending_module(){
 let f=fixture(&[("setup.js","export let release;export let p=new Promise(r=>release=r);"),("a.js","import {p} from './setup.js';print('a start');await p;print('a end');export let n=7;"),("b.js","import {release} from './setup.js';print('b');release();"),("main.js","import {n} from './a.js';import './b.js';print('root',n);")]);
 check(run(&f,&[]),"a start\nb\na end\nroot 7\n");
}
#[test] fn async_graph_fulfillment_job_order(){
 let f=fixture(&[("a.js","print('start');await 0;print('resume');Promise.resolve().then(()=>print('job'));"),("b.js","import './a.js';print('b');"),("main.js","import './b.js';print('root');")]);
 check(run(&f,&[]),"start\nresume\njob\nb\nroot\n");
}
#[test] fn async_graph_dfs_parent_order(){
 let f=fixture(&[("a.js","await 0;print('a');"),("b.js","import './a.js';print('b');"),("c.js","import './a.js';print('c');"),("d.js","import './b.js';import './c.js';print('d');"),("main.js","import './b.js';import './c.js';import './d.js';print('root');")]);
 check(run(&f,&[]),"a\nb\nc\nd\nroot\n");
}
#[test] fn async_graph_external_import_waits_for_whole_cycle(){
 let f=fixture(&[("a.js","import './b.js';print('a start');await 0;print('a end');"),("b.js","import './a.js';print('b start');await 0;print('b end');"),("c.js","import './b.js';print('c');"),("main.js","import './a.js';import './c.js';print('root');")]);
 check(run(&f,&[]),"b start\nb end\na start\na end\nc\nroot\n");
}
#[test] fn async_graph_rejection_prevents_dependent_body(){
 let f=fixture(&[("a.js","await Promise.reject(new TypeError('dependency'));"),("main.js","import './a.js';print('unexpected');")]);
 let o=run(&f,&[]);let e=String::from_utf8_lossy(&o.stderr);
 assert!(!o.status.success());assert!(o.stdout.is_empty());assert!(e.contains("TypeError: dependency"));assert!(!e.contains("JX-TIER: vm"));
}
#[test] fn async_graph_pending_is_not_completion(){
 let f=fixture(&[("a.js","await new Promise(()=>{});"),("main.js","import './a.js';print('unexpected');")]);
 let o=run(&f,&[]);let e=String::from_utf8_lossy(&o.stderr);
 assert!(!o.status.success());assert!(o.stdout.is_empty());assert!(e.contains("module graph remains pending"));assert!(!e.contains("JX-TIER: vm"));
}
#[test] fn import_meta_identity_and_lexical_owner(){
 let f=fixture(&[("a.js","export const meta=import.meta;export function get(){return import.meta;}"),("main.js","import {meta,get} from './a.js';import.meta.x=7;print(import.meta===import.meta,meta===get(),meta!==import.meta,import.meta.x,Object.getPrototypeOf(import.meta)===null,import.meta.url.slice(-8)==='/main.js',meta.url.slice(-5)==='/a.js');")]);
 check(run(&f,&[]),"true true true 7 true true true\n");
}
#[test] fn isolated_import_meta_mutation(){
 let f=fixture(&[("main.js","let m=import.meta;Object.defineProperty(m,'x',{value:7,configurable:true});print(m.x,delete m.x,typeof m.x);")]);
 check(run(&f,&[]),"7 true undefined\n");
}
#[test] fn cached_import_returns_live_namespace_asynchronously(){
 let f=fixture(&[("a.js","export let n=1;export function inc(){n++;}"),("main.js","import * as ns from './a.js';let p=import('./a.js');let q=import('././a.js');print(p!==q);p.then(x=>{x.inc();print(x===ns,x.n);});q.then(x=>print(x===ns,x.n));print('sync');")]);
 check(run(&f,&[]),"true\nsync\ntrue 2\ntrue 2\n");
}
#[test] fn cached_import_waits_for_async_dependency(){
 let f=fixture(&[("setup.js","export let release;export let p=new Promise(r=>release=r);"),("a.js","import {p} from './setup.js';print('a start');await p;export let n=7;print('a end');"),("b.js","import {release} from './setup.js';import('./a.js').then(ns=>print('dynamic',ns.n));print('b');release();"),("main.js","import './a.js';import './b.js';print('root');")]);
 check(run(&f,&[]),"a start\nb\na end\nroot\ndynamic 7\n");
}
#[test] fn cached_import_from_exported_closure_uses_lexical_path(){
 let f=fixture(&[("a.js","export let n=7;"),("b.js","import './a.js';export function get(){return import('./a.js');}"),("main.js","import {get} from './b.js';let ns=await get();print(ns.n);")]);
 check(run(&f,&[]),"7\n");
}
#[test] fn uncached_dynamic_import_executes_once(){
 let f=fixture(&[("a.js","print('loaded');export let n=7;"),("main.js","let a=import('./a.js'),b=import('././a.js');print('sync');let x=await a,y=await b;print(x===y,x.n);")]);
 check(run(&f,&[]),"sync\nloaded\ntrue 7\n");
}
#[test] fn uncached_dynamic_import_rejection_preserves_identity(){
 let f=fixture(&[("a.js","export let reason={};throw reason;"),("main.js","let a=import('./a.js'),b=import('./a.js');let x=await a.catch(e=>e),y=await b.catch(e=>e);print(x===y,typeof x);")]);
 check(run(&f,&[]),"true object\n");
}
#[test] fn uncached_async_import_and_reused_dependency(){
 let f=fixture(&[("base.js","print('base');export let n=7;"),("a.js","import {n} from './base.js';await 0;export let value=n;"),("main.js","import './base.js';let x=await import('./a.js');print(x.value);")]);
 check(run(&f,&[]),"base\n7\n");
}
#[test] fn uncached_dynamic_import_link_failure_rejects(){
 let f=fixture(&[("base.js","export let n=7;"),("a.js","import {missing} from './base.js';print('unexpected');"),("main.js","let x=await import('./a.js').catch(e=>e);print(x instanceof SyntaxError);")]);
 check(run(&f,&[]),"true\n");
}
#[test] fn uncached_import_from_promise_job_after_root(){
 let f=fixture(&[("a.js","export let n=7;"),("main.js","Promise.resolve().then(()=>import('./a.js')).then(ns=>print(ns.n));print('root');")]);
 check(run(&f,&[]),"root\n7\n");
}
#[test] fn dynamic_await_rejection_has_original_error(){
 let f=fixture(&[("a.js","await Promise.reject(new TypeError('dependency'));"),("main.js","await import('./a.js');print('unexpected');")]);
 let o=run(&f,&[]);let e=String::from_utf8_lossy(&o.stderr);
 assert!(!o.status.success());assert!(o.stdout.is_empty());assert!(e.contains("TypeError: dependency"));assert!(e.contains("JX-MODULE-ERROR: runtime"));assert!(!e.contains("JX-TIER: vm"));
}
#[test] fn resolution_phase_marker_is_not_guest_execution(){
 let f=fixture(&[("a.js","export let n=1;"),("main.js","import {missing} from './a.js';print('unexpected');")]);
 let o=run(&f,&[]);let e=String::from_utf8_lossy(&o.stderr);assert!(!o.status.success());assert!(o.stdout.is_empty());
 assert!(e.contains("JX-MODULE-ERROR: resolution SyntaxError"));assert!(!e.contains("JX-TIER-ENTER:"));
}
#[test] fn dependency_parse_failure_has_resolution_phase(){
 let f=fixture(&[("a.js","break;"),("main.js","import './a.js';print('unexpected');")]);
 let o=run(&f,&[]);let e=String::from_utf8_lossy(&o.stderr);assert!(!o.status.success());assert!(o.stdout.is_empty());
 assert!(e.contains("JX-MODULE-ERROR: resolution SyntaxError"));assert!(!e.contains("JX-TIER-ENTER:"));
}
#[test] fn unsupported_loader_failure_not_certified_as_syntax_error(){
 let f=fixture(&[("main.js","import './missing.js';")]);
 let o=run(&f,&[]);let e=String::from_utf8_lossy(&o.stderr);assert!(!o.status.success());
 assert!(!e.contains("JX-MODULE-ERROR:"));assert!(!e.contains("JX-TIER-ENTER:"));
}
#[test] fn runtime_phase_marker_requires_actual_abrupt_completion(){
 let f=fixture(&[("main.js","throw new TypeError('actual');")]);
 let o=run(&f,&[]);let e=String::from_utf8_lossy(&o.stderr);assert!(!o.status.success());
 assert!(e.contains("JX-MODULE-ERROR: runtime"));assert!(e.contains("TypeError: actual"));assert!(e.contains("JX-TIER-ENTER: vm"));assert!(!e.contains("JX-TIER: vm"));
}
#[test] fn function_constructor_cannot_switch_to_module_goal(){
 let f=fixture(&[("main.js","let count=0;for(let s of ['import.meta','a=import.meta']){try{Function(s);}catch(e){if(e instanceof SyntaxError)count++;}}print(count);")]);
 check(run(&f,&[]),"2\n");
}
#[test] fn namespace_descriptor_symbol_keys(){
 let f=fixture(&[("main.js","import * as ns from './main.js';export var x;let sym=Symbol('label');print(sym.toString(),Symbol.iterator.toString(),sym.description,Symbol.keyFor(sym));print(Reflect.defineProperty(ns,sym,{}),Reflect.defineProperty(ns,Symbol.toStringTag,{value:'Module'}));print(Symbol.prototype.toString.call(Symbol.for('key')),String(Symbol('z')),Symbol().description===undefined);")]);
 check(run(&f,&[]),"Symbol(label) Symbol(Symbol.iterator) label undefined\nfalse true\nSymbol(key) Symbol(z) true\n");
}
#[test] fn super_namespace_receiver_tdz(){
 let f=fixture(&[("main.js","import * as ns from './main.js';class A{constructor(){return ns;}}class B extends A{constructor(){super();super.foo=14;}}let caught=false;try{new B();}catch(e){caught=e instanceof ReferenceError;}print(caught);export let foo=42;")]);
 check(run(&f,&[]),"true\n");
}
#[test] fn super_set_and_get_use_actual_receiver(){
 let f=fixture(&[("main.js","class A{get x(){return this.n;}set x(v){this.n=v;}}class B extends A{constructor(){super();this.n=1;}run(){super.x=7;super.x+=2;return super.x;}}let b=new B();print(b.run(),b.n,A.prototype.n);")]);
 check(run(&f,&[]),"9 9 undefined\n");
}
#[test] fn super_data_write_does_not_mutate_home(){
 let f=fixture(&[("main.js","class A{};A.prototype.x=1;class B extends A{run(){super.x=7;return this.x;}}let b=new B();print(b.run(),A.prototype.x);")]);
 check(run(&f,&[]),"7 1\n");
}
#[test] fn awaited_builtin_constructor_dispatch(){
 let f=fixture(&[("main.js","print((new (await Number)).valueOf(),(new (await String)).valueOf()==='',(new (await Boolean)).valueOf(),(new (await Array)).length,(new (await Map)).size,(new (await Set)).size);")]);
 check(run(&f,&[]),"0 true false 0 0 0\n");
}
#[test] fn first_class_builtin_constructor_and_spread(){
 let f=fixture(&[("main.js","let N=Number,A=Array,S=Set;print(new N(7).valueOf(),new A(...[3]).length,new S(...[[1,2]]).size);let caught=false;try{let C=Symbol;new C();}catch(e){caught=e instanceof TypeError;}print(caught);")]);
 check(run(&f,&[]),"7 3 2\ntrue\n");
}
#[test] fn nested_class_resolves_enclosing_private_name(){
 let f=fixture(&[("main.js","class Outer{#x=42;f(){let self=this;return class Inner{g(){return self.#x;}};}}let Inner=new Outer().f();print(new Inner().g());")]);
 check(run(&f,&[]),"42\n");
}
#[test] fn nested_private_name_shadowing(){
 let f=fixture(&[("main.js","class Outer{#x=42;#y=9;f(){let self=this;return class Inner{#x=7;g(){return [this.#x,self.#y,(()=>self.#y)()];}};}}let Inner=new Outer().f();print(new Inner().g().join(','));")]);
 check(run(&f,&[]),"7,9,9\n");
}
#[test] fn native_uncaught_constructor_identity_and_spoof_control(){
 let f=fixture(&[("harness.js","function CustomFailure(){}"),("main.js","throw new CustomFailure();")]);
 let o=run(&f,&["--prelude",f.0.join("harness.js").to_str().unwrap()]);let e=String::from_utf8_lossy(&o.stderr);
 assert!(!o.status.success());assert!(e.contains("JX-UNCAUGHT-CONSTRUCTOR: CustomFailure"));
 fs::write(f.0.join("main.js"),"throw {name:'CustomFailure',constructor:CustomFailure};").unwrap();
 let o=run(&f,&["--prelude",f.0.join("harness.js").to_str().unwrap()]);let e=String::from_utf8_lossy(&o.stderr);
 assert!(!o.status.success());assert!(!e.contains("JX-UNCAUGHT-CONSTRUCTOR: CustomFailure"));
}
#[test] fn static_unknown_import_attribute_is_resolution_syntax_error(){
 let f=fixture(&[("a.js","print('unexpected dependency');"),("main.js","import './a.js' with {unknown:'value'};print('unexpected root');")]);
 let o=run(&f,&[]);let e=String::from_utf8_lossy(&o.stderr);
 assert!(!o.status.success());assert!(o.stdout.is_empty());assert!(e.contains("JX-MODULE-ERROR: resolution SyntaxError"));assert!(e.contains("unsupported import attribute key"));assert!(!e.contains("JX-TIER-ENTER:"));
 fs::write(f.0.join("main.js"),"import './a.js' with {};print('root');").unwrap();
 check(run(&f,&[]),"unexpected dependency\nroot\n");
}
#[test] fn dynamic_import_host_resolution_rejects_not_throws(){
 let f=fixture(&[("main.js","let p;try{p=import('bare-package');print('returned');}catch(e){print('unexpected sync throw');}try{await p;}catch(e){print(e instanceof TypeError);}try{await import('./absent.js');}catch(e){print(e instanceof Error && e.code==='ERR_MODULE_NOT_FOUND');}")]);
 check(run(&f,&[]),"returned\ntrue\ntrue\n");
}
#[test] fn native_promise_capability_resolves_once(){
 let f=fixture(&[("main.js","let c=Promise.withResolvers();print(Object.keys(c).join(','));c.resolve(7);c.reject(9);c.resolve(8);print(await c.promise);let ok=false;try{let f=Promise.withResolvers;f();}catch(e){ok=e instanceof TypeError;}print(ok);")]);
 check(run(&f,&[]),"promise,resolve,reject\n7\ntrue\n");
}
#[test] fn script_dynamic_import_preserves_global_bindings(){
 let f=fixture(&[("a.js","export let n=globalThis.n;export let strict=this===undefined;"),("main.js","var n=7;print(this===globalThis,globalThis.n);import('./a.js').then(ns=>print(ns.n,ns.strict,typeof globalThis.import));")]);
 let o=Command::new(env!("CARGO_BIN_EXE_jx")).env("JX_TRACE_TIER","1").args(["--tier=vm-only"]).arg(f.0.join("main.js")).output().unwrap();
 check(o,"true 7\n7 true undefined\n");
}
#[test] fn script_pending_dynamic_import_shares_cache(){
 let f=fixture(&[("a.js","globalThis.started();await globalThis.pending;export let x=7;"),("b.js","export let y=9;"),("main.js","let release,start;globalThis.pending=new Promise(r=>release=r);let ready=new Promise(r=>start=r);globalThis.started=start;async function run(){let p=import('./a.js');await ready;let q=import('./a.js');let b=await import('./b.js');print(b.y);release();let a=await p,c=await q;print(a===c,a.x);}run();")]);
 let o=Command::new(env!("CARGO_BIN_EXE_jx")).env("JX_TRACE_TIER","1").args(["--tier=vm-only"]).arg(f.0.join("main.js")).output().unwrap();
 check(o,"9\ntrue 7\n");
}
