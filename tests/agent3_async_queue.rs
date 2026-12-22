use jx_ir::runtime::value::Value;
use jx_ir::vm::{helpers::heap_get,source::run_source_vm};
#[test]
fn drains_large_request_queue_in_order_and_releases_entries(){
    // Unroll to isolate queue behavior from unrelated loop-capture bugs.
    let mut src="var resolve;var gate=new Promise(function(r){resolve=r;});async function* f(){await gate;".to_string();
    for i in 0..128 {src.push_str(&format!("yield {i};"));}
    src.push_str("return 128;}var g=f(),ok=true,count=0;");
    for i in 0..129 {src.push_str(&format!("g.next().then(function(r){{ok=ok&&r.value==={i}&&r.done==={};count++;}});",i==128));}
    src.push_str("var end=g.next().then(function(r){return [g,ok&&count===129&&r.done];});resolve();return end;");
    let (v,vm)=run_source_vm(&src).expect("VM execution");
    let Value::Object(p)=v else{panic!("promise")};
    let promise=&heap_get(&vm.heap,p).unwrap().fields;
    assert_eq!(promise[0],Value::String("fulfilled".into()));
    let Value::Object(result)=promise[1] else{panic!("result array")};
    let fields=&heap_get(&vm.heap,result).unwrap().fields;
    assert_eq!(fields[1],Value::Bool(true));
    let Value::Object(g)=fields[0] else{panic!("generator")};
    let g=&heap_get(&vm.heap,g).unwrap().fields;
    let Value::Object(q)=g[0] else{panic!("queue")};
    assert!(heap_get(&vm.heap,q).unwrap().fields.is_empty());
    assert_eq!(g[2],Value::Number(0.0));
}
