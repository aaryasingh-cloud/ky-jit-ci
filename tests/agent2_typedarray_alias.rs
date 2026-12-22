use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn buffer_backed_typedarray_alias_and_copy(){
    let s=r#"
        var b=new ArrayBuffer(16), a=new Uint8Array(b), c=new Uint16Array(b,2,3), d=new DataView(b);
        c[0]=0x1234;
        if(a[2]!==0x34||a[3]!==0x12||d.getUint16(2,true)!==0x1234)return false;
        d.setUint8(3,0x56);
        if(c[0]!==0x5634||c.buffer!==b||c.byteOffset!==2||c.byteLength!==6||c.length!==3)return false;
        if(Object.keys(c).join(",")!=="0,1,2"||!(2 in c)||3 in c||Reflect.deleteProperty(c,"0"))return false;
        if(Object.getOwnPropertyDescriptor(c,"0").value!==0x5634)return false;
        var copy=new Uint16Array(c);c[0]=0;
        if(copy[0]!==0x5634||copy.buffer===b)return false;
        var big=new BigInt64Array(b,8,1);big[0]=-1n;
        if(d.getBigUint64(8,true)!==18446744073709551615n)return false;
        var e=c.values();c[0]=9;
        return e.next().value===9;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
