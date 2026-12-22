use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typedarray_index_and_bigint_copy(){
    let s=r#"
      if(new Uint8Array(NaN).length!==0||new Uint8Array(-0.5).length!==0||new Uint8Array(3.9).length!==3)return false;
      if(new Uint8Array("2").length!==2||new Uint8Array(true).length!==1)return false;
      var a=new Int32Array([256,257]),b=new Uint8Array(a);
      a[1]=8;
      if(b[0]!==0||b[1]!==1)return false;
      var big=new BigUint64Array([-1n,18446744073709551617n,true,"7"]);
      if(big[0]!==18446744073709551615n||big[1]!==1n||big[2]!==1n||big[3]!==7n)return false;
      var signed=new BigInt64Array(big);
      if(signed[0]!==-1n||new BigInt64Array(2)[1]!==0n)return false;
      var count=0;
      try{new Uint8Array(big);}catch(e){if(e instanceof TypeError)count++;}
      try{new BigInt64Array([1]);}catch(e){if(e instanceof TypeError)count++;}
      try{new Uint8Array(Infinity);}catch(e){if(e instanceof RangeError)count++;}
      return count===3;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
