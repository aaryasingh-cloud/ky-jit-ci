use jx_ir::runtime::value::Value;
use jx_ir::vm::{helpers::heap_get,source::run_source_vm};
fn check(src:&str){let(v,vm)=run_source_vm(src).expect("VM execution");let Value::Object(o)=v else{panic!("expected promise")};let f=&heap_get(&vm.heap,o).unwrap().fields;assert_eq!(f.first(),Some(&Value::String("fulfilled".into())),"{f:?}");assert_eq!(f.get(1),Some(&Value::Bool(true)),"{f:?}");}
#[test] fn async_arrow_suspends(){check("var a=0;var p=(async()=>{await 0;a=1;return true;})();var before=a===0;return p.then(v=>before&&a===1&&v);");}
#[test] fn async_arrow_single_param(){check("var f=async x=>await x+1;return f(7).then(v=>v===8&&f.length===1);");}
#[test] fn async_arrow_no_parameter(){check("var f=async()=>7;return f().then(v=>v===7&&f.length===0);");}
#[test] fn async_arrow_parameter_capture(){check("var f=async x=>{await 0;return ()=>x;};return f(7).then(g=>g()===7);");}
#[test] fn async_generator_named_expression(){check("var f=async function* g(){g=1;return g;};return (async()=>{return (await (await f()).next()).value===f;})();");}
#[test] fn bare_return_no_extra_await(){check("var a=[];async function* f(){return;}var p=Promise.resolve().then(()=>a.push(1)).then(()=>a.push(3));f().next().then(()=>a.push(2));return p.then(()=>a.join(',')==='1,2,3');");}
#[test] fn await_constructor_getter_once(){check("var n=0,p=Promise.resolve(7);Object.defineProperty(p,'constructor',{get(){n++;return Promise;}});return (async function(){var v=await p;return v===7&&n===1;})();");}
#[test] fn await_constructor_abrupt_identity(){check("var e={},p=Promise.resolve(7);Object.defineProperty(p,'constructor',{get(){throw e;}});return (async function(){try{await p;}catch(v){return v===e;}return false;})();");}
#[test] fn with_unscopables_data(){check("var v=1;globalThis[Symbol.unscopables]={v:true};async function* g(x){with(globalThis){if(v!==undefined)throw 1;}var v=x;with(globalThis){v=20;}return v===20&&globalThis.v===1;}return g(10).next().then(r=>r.value);");}
