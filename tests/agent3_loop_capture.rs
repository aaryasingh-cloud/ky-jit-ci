use jx_ir::{runtime::value::Value,vm::source::run_source};
fn check(s:&str){assert_eq!(run_source(s),Ok(Value::Bool(true)));}
#[test] fn captured_loop_advances(){check("var a=[];for(let i=0;i<3;i++){a.push(()=>i);if(a.length>5)break;}a.length===3&&a[0]()===0&&a[1]()===1&&a[2]()===2;");}
#[test] fn continue_copies_iteration(){check("var a=[],n=0;for(let i=0;i<4;i++){if(++n>8)break;if(i===1)continue;a.push(()=>i);}a.length===3&&a[0]()===0&&a[1]()===2&&a[2]()===3;");}
#[test] fn mutation_does_not_change_previous_iteration(){check("var a=[],n=0;for(let i=0;i<4;i++){if(++n>8)break;a.push(()=>i);if(i===0)i=1;}a.length===3&&a[0]()===1&&a[1]()===2&&a[2]()===3;");}
#[test] fn nested_loops_capture_outer_and_inner(){check("var a=[],n=0;for(let i=0;i<2;i++){if(++n>8)break;for(let j=0;j<2;j++){if(++n>8)break;a.push(()=>i*10+j);}}a.length===4&&a[0]()===0&&a[1]()===1&&a[2]()===10&&a[3]()===11;");}
