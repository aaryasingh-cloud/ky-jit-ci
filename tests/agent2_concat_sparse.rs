use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn concat_large_sparse_default_result(){
    let s=r#"
       var a=Array(10000000);a[9999999]=3;
       var b=a.concat([4,,6]);
       return b.length===10000003 && !(0 in b) && b[9999999]===3 && b[10000000]===4 && !(10000001 in b) && b[10000002]===6;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
