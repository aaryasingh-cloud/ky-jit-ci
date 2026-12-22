use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn fixed_buffer_and_view_metadata(){
    let s=r#"
       var b=new ArrayBuffer(9.9);
       var d=new DataView(b,2,4);
       if(b.byteLength!==9||b.maxByteLength!==9||b.resizable!==false||b.detached!==false)return false;
       if(d.buffer!==b||d.byteOffset!==2||d.byteLength!==4||new DataView(b,9).byteLength!==0)return false;
       var count=0;
       try{new DataView(b,8,2);}catch(e){if(e instanceof RangeError)count++;}
       try{new ArrayBuffer(-1);}catch(e){if(e instanceof RangeError)count++;}
       return count===2;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
