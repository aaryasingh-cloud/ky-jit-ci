use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn shared_generic_array_tostring_dispatch(){
    let s=r#"
      var a=new Uint8Array([1,2]), f=Uint8Array.prototype.toString;
      if(f!==Array.prototype.toString||a.toString()!=="1,2")return false;
      var n=0,obj={get join(){n++;return function(){return this;};}};
      if(f.call(obj)!==obj||n!==1)return false;
      a.join=function(){return 42;};
      if(a.toString()!==42)return false;
      if(f.call({join:0,[Symbol.toStringTag]:"Custom"})!=="[object Custom]")return false;
      var arr=[1,2];if(arr.toString()!=="1,2")return false;
      arr.join=function(){return "override";};
      if(arr.toString()!=="override")return false;
      var caught=false;try{f.call(null);}catch(e){caught=e instanceof TypeError;}
      return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
