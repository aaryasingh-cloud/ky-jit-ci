use jx_ir::runtime::value::Value;
use jx_ir::vm::{helpers::heap_get,source::{run_source,run_source_vm}};
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
fn async_check(src:&str){let (v,vm)=run_source_vm(src).expect("VM execution");let Value::Object(o)=v else{panic!("expected Promise")};let f=&heap_get(&vm.heap,o).unwrap().fields;assert_eq!(f.first(),Some(&Value::String("fulfilled".into())),"{f:?}");assert_eq!(f.get(1),Some(&Value::Bool(true)),"{f:?}");}
#[test] fn prototype_chain(){check("async function* f(){}async function* g(){}var p=Object.getPrototypeOf(f);var q=p.prototype;Object.getPrototypeOf(g)===p&&Object.getPrototypeOf(f.prototype)===q&&Object.getPrototypeOf(f())===f.prototype&&q.constructor===p;");}
#[test] fn method_descriptors(){check("async function* f(){}var p=Object.getPrototypeOf(f).prototype;var d=Object.getOwnPropertyDescriptor(p,'next');d.value===p.next&&d.writable&&!d.enumerable&&d.configurable&&p.next.name==='next'&&p.next.length===1;");}
#[test] fn wrong_receiver_rejected(){async_check("async function* f(){}var p=Object.getPrototypeOf(f).prototype;return p.next.call(null).catch(function(e){return e instanceof TypeError;});");}
#[test] fn sync_generator_receiver_rejected(){async_check("async function* f(){}function* g(){}var p=Object.getPrototypeOf(f).prototype;return p.throw.call(g(),7).catch(function(e){return e instanceof TypeError;});");}
#[test] fn iterator_result_proto(){async_check("async function* f(){yield 7;}return f().next().then(function(r){return Object.getPrototypeOf(r)===Object.prototype&&Object.prototype.hasOwnProperty.call(r,'done')&&r.value===7;});");}
#[test] fn method_identity(){check("async function* f(){}var a=f(),b=f(),p=Object.getPrototypeOf(f).prototype;a.next===b.next&&a.next===p.next&&!Object.prototype.hasOwnProperty.call(a,'next');");}
#[test] fn prototype_override_observed(){check("async function* f(){}var p=Object.getPrototypeOf(f).prototype;p.next=function(){return 7;};f().next()===7;");}
