use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typed_set_overlap_and_arraylike_order(){
    let s=r#"
       var b=new ArrayBuffer(16), dst=new Uint32Array(b), src=new Uint32Array(b,0,3);
       dst[0]=1;dst[1]=2;dst[2]=3;dst.set(src,1);
       if(dst[0]!==1||dst[1]!==1||dst[2]!==2||dst[3]!==3)return false;
       var log=[], input={get length(){log.push("length");return 2;},get 0(){log.push("get0");return {valueOf:function(){log.push("value0");return 7;}};},get 1(){log.push("get1");return dst[0]+1;}};
       dst.set(input,{valueOf:function(){log.push("offset");return 0;}});
       if(log.join(",")!=="offset,length,get0,value0,get1"||dst[0]!==7||dst[1]!==8)return false;
       var f=new Float32Array(b), raw=new Uint32Array(b);
       raw[0]=0x7fa12345;f.set(new Float32Array(b,0,1),2);
       if(raw[2]!==0x7fa12345)return false;
       var a=new Uint8Array([1,2,3]);a.set(new Uint16Array([256,258]),1);
       if(a[0]!==1||a[1]!==0||a[2]!==2)return false;
       var caught=false;try{a.set(new BigInt64Array(1));}catch(e){caught=e instanceof TypeError;}
       return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
