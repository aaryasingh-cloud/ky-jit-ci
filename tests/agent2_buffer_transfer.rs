use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn buffer_transfer_detaches_aliases_and_preserves_bytes(){
    let s=r#"
        var b=new ArrayBuffer(4,{maxByteLength:8}), a=new Uint8Array(b), d=new DataView(b);
        a[0]=55;a[3]=99;
        var caught=false;
        try{b.transfer(9);}catch(e){caught=e instanceof RangeError;}
        if(!caught||b.detached||a[3]!==99)return false;
        var c=b.transfer(6);
        if(!b.detached||b.byteLength!==0||a.length!==0||a[0]!==undefined||c.byteLength!==6||!c.resizable||c.maxByteLength!==8)return false;
        caught=false;try{d.getUint8(0);}catch(e){caught=e instanceof TypeError;}
        if(!caught)return false;
        var v=new Uint8Array(c);
        if(v[0]!==55||v[3]!==99||v[5]!==0)return false;
        var f=c.transferToFixedLength(2);
        if(!c.detached||f.resizable||new Uint8Array(f)[0]!==55)return false;
        var i=f.transferToImmutable();
        if(!f.detached||!i.immutable||new DataView(i).getUint8(0)!==55)return false;
        caught=false;try{new DataView(i).setUint8(0,9);}catch(e){caught=e instanceof TypeError;}
        return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
