use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typed_mutation_preserves_raw_bits_and_observable_conversion(){
    let s=r#"
       var b=new ArrayBuffer(16), a=new Float32Array(b), raw=new Uint32Array(b);
       raw[0]=0x7fa12345;raw[1]=0x80000000;raw[2]=0x3f800000;raw[3]=0;
       if(a.reverse()!==a||raw[3]!==0x7fa12345||raw[2]!==0x80000000)return false;
       a.copyWithin(0,2,4);
       if(raw[0]!==0x80000000||raw[1]!==0x7fa12345)return false;
       var log=[], count=0;
       a.fill({valueOf:function(){log.push("v");count++;return 3;}},{valueOf:function(){log.push("s");return 1;}},{valueOf:function(){log.push("e");return 3;}});
       if(log.join(",")!=="v,s,e"||count!==1||a[1]!==3||a[2]!==3||a.at(-2)!==3)return false;
       var c=new BigInt64Array(3);c.fill(-2n);if(c[2]!==-2n)return false;
       var r=new ArrayBuffer(4,{maxByteLength:8}), t=new Uint8Array(r);
       t.fill(7,{valueOf:function(){r.resize(2);return 0;}});
       if(t.length!==2||t[1]!==7)return false;
       var caught=false;try{Uint8Array.prototype.reverse.call([]);}catch(e){caught=e instanceof TypeError;}
       return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
