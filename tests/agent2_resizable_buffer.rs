use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn resizable_tracking_and_fixed_views(){
    let s=r#"
        var b=new ArrayBuffer(8,{maxByteLength:24});
        var a=new Uint16Array(b,2), c=new Uint16Array(b,2,3), d=new DataView(b,2), f=new DataView(b,2,6);
        a[0]=123;a[2]=456;
        if(!b.resizable||b.maxByteLength!==24||a.length!==3||d.byteLength!==6)return false;
        b.resize(4);
        if(a.length!==1||a[0]!==123||c.length!==0||c.byteOffset!==0||d.byteLength!==2)return false;
        var caught=false;try{f.getUint8(0);}catch(e){caught=e instanceof TypeError;}
        if(!caught)return false;
        b.resize(10);
        if(a.length!==4||c.length!==3||a[2]!==0||f.byteLength!==6)return false;
        var shared=new SharedArrayBuffer(4,{maxByteLength:12}), v=new Uint8Array(shared);
        shared.grow(8);
        if(v.length!==8||v[7]!==0)return false;
        caught=false;try{shared.grow(2);}catch(e){caught=e instanceof RangeError;}
        return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
