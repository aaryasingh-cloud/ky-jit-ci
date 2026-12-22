use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn concrete_constructor_metadata_and_immutable_sort(){
    let s=r#"
      for(var C of [Uint8Array,Float64Array,BigInt64Array]){
        var n=C.BYTES_PER_ELEMENT,d=Object.getOwnPropertyDescriptor(C,"BYTES_PER_ELEMENT");
        if(n!==(C===Uint8Array?1:8)||d.value!==n||d.writable||d.configurable||d.enumerable)return false;
        var b=new ArrayBuffer(0*n).transferToImmutable(),a=new C(b),calls=0,caught=false;
        try{a.sort(function(){calls++;return 0;});}catch(e){caught=e instanceof TypeError;}
        if(!caught||calls!==0)return false;
      }
      return true;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
