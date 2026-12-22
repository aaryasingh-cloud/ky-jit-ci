use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typedarray_fixed_length_extensibility_is_not_copied(){
    let s=r#"
      var a=new Uint8Array([1,2]);a.extra=4;
      if(Object.preventExtensions(a)!==a||Object.isExtensible(a))return false;
      a[0]=9;a.extra=8;
      if(a[0]!==9||a.extra!==8||Reflect.defineProperty(a,"newProp",{value:1}))return false;
      var b=new Uint8Array(a);
      if(!Object.isExtensible(b)||b[0]!==9||"extra" in b)return false;
      var c=new Int8Array(0);c.name="x";
      if(Object.freeze(c)!==c||!Object.isFrozen(c)||!Object.isSealed(c))return false;
      var d=Object.getOwnPropertyDescriptor(c,"name");
      return d.value==="x"&&!d.configurable&&!d.writable;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
