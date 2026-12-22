use jx_ir::{runtime::value::Value,vm::source::{run_source,run_source_vm}};
fn check(src:&str){assert_eq!(run_source(src),Ok(Value::Bool(true)));}
#[test] fn return_finally_overrides_value(){check("function* f(){try{yield 1;}finally{return 9;}}var g=f();g.next();var r=g.return(7);r.value===9&&r.done&&g.next().value===undefined;");}
#[test] fn reentrant_throw_is_typeerror(){check("function* f(){try{g.throw(3);}catch(e){yield e.name;}}var g=f();g.next().value==='TypeError';");}
#[test] fn reentrant_return_is_typeerror(){check("function* f(){try{g.return(3);}catch(e){yield e.name;}}var g=f();g.next().value==='TypeError';");}
#[test] fn nested_resume_cannot_resume_outer(){check("function* a(){yield b().next().value;}function* b(){try{g.next();}catch(e){yield e.name;}}var g=a();g.next().value==='TypeError';");}
#[test] fn yield_queue_does_not_retain_consumed_objects(){let (v,vm)=run_source_vm("function* f(){for(var i=0;i<1000;i++)yield {i:i};}var g=f();for(var i=0;i<1000;i++)g.next();g;").unwrap();let Value::Object(o)=v else{panic!("expected generator")};let h=jx_ir::vm::helpers::heap_get(&vm.heap,o).unwrap();let Value::Object(q)=h.fields[0] else{panic!("expected queue")};assert!(jx_ir::vm::helpers::heap_get(&vm.heap,q).unwrap().fields.is_empty());}
#[test] fn repeated_done_stays_undefined(){check("function* f(){yield 1;yield 2;return 7;}var g=f();g.next().value===1&&g.next().value===2&&g.next().value===7&&g.next().value===undefined&&g.next().done;");}
