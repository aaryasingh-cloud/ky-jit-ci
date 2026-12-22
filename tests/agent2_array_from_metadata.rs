use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn from_static_descriptor_and_object_constructor(){
    let s=r#"
       var d=Object.getOwnPropertyDescriptor(Array,"from");
       if(d.value!==Array.from||!d.writable||d.enumerable||!d.configurable)return false;
       if(Array.from.call(Object,[]).constructor!==Object)return false;
       var a=Array.from.call(Object,{length:3,0:4,2:7});
       if(a.length!==3||a.valueOf()!==3||a[0]!==4||!(1 in a)||a[1]!==undefined||a[2]!==7)return false;
       var p=Object.getOwnPropertyDescriptor(Object.prototype,"constructor");
       return p.value===Object&&p.writable&&!p.enumerable&&p.configurable;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
