use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typedarray_number_conversion_edges(){
    let s=r#"
      var a=new Uint8Array([-1.9,NaN,Infinity]);
      if(a[0]!==255||a[1]!==0||a[2]!==0)return false;
      var c=new Uint8ClampedArray([2.5,3.5,NaN,300]);
      if(c[0]!==2||c[1]!==4||c[2]!==0||c[3]!==255)return false;
      if(new Uint32Array([-1])[0]!==4294967295)return false;
      if(new Int32Array([4294967295])[0]!==-1)return false;
      var f=new Float32Array([16777217,NaN,-0,Infinity]);
      if(f[0]!==16777216||!Number.isNaN(f[1])||1/f[2]!==-Infinity||f[3]!==Infinity)return false;
      var h=new Float16Array([2049,-0]);
      if(h.BYTES_PER_ELEMENT!==2||h[0]!==2048||1/h[1]!==-Infinity)return false;
      var x=new Uint8Array(1);x[0]=2.9;
      return x[0]===2;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
