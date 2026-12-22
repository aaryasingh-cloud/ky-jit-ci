use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn shared_dataview_bytes_endian_and_numeric_conversion(){
    let s=r#"
       var b=new ArrayBuffer(16), a=new DataView(b), c=new DataView(b,2,12);
       a.setUint32(2,0x12345678);
       if(c.getUint8(0)!==0x12||c.getUint32(0,true)!==0x78563412)return false;
       c.setInt16(1,-2,true);
       if(a.getUint8(3)!==254||a.getInt16(3,true)!==-2)return false;
       c.setFloat16(0,-0);if(1/c.getFloat16(0)!==-Infinity)return false;
       c.setBigInt64(4,-1n,true);
       if(a.getBigUint64(6,true)!==18446744073709551615n)return false;
       var count=0;
       try{c.getUint32(10);}catch(e){if(e instanceof RangeError)count++;}
       try{c.setBigInt64(0,1);}catch(e){if(e instanceof TypeError)count++;}
       try{DataView.prototype.getUint8.call({},0);}catch(e){if(e instanceof TypeError)count++;}
       return count===3;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
