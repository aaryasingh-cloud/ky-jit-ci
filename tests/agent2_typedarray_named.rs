use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typedarray_named_properties_preserve_index_storage(){
    let s=r#"
      var t=new Int32Array([1,0,42]), reads=0;
      Object.defineProperty(t,"constructor",{get:function(){reads++;throw "constructor";},configurable:true});
      var a=Array.prototype.flatMap.call(t,function(v){return v;});
      if(a.join(",")!=="1,0,42"||reads!==0||t.length!==3||!(t instanceof Int32Array))return false;
      t.extra=7;
      if(t.extra!==7||t.length!==3||Object.keys(t).join(",")!=="0,1,2,extra")return false;
      var d=Object.getOwnPropertyDescriptor(t,"0");
      if(!d.writable||!d.configurable||!d.enumerable||d.value!==1)return false;
      t["1"]=6;
      Object.defineProperty(t,"2",{value:8});
      if(t[1]!==6||t[2]!==8||delete t[0])return false;
      return delete t.extra && !("extra" in t) && t.length===3;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
