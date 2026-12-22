use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn change_by_copy_ignores_species_and_observes_conversion(){
    let s=r#"
        var a=new Uint16Array([1,2,3]),log=[];
        Object.defineProperty(a,"constructor",{get:function(){throw "species";}});
        var r=a.toReversed();
        if(r[0]!==3||r[2]!==1||a[0]!==1||r.buffer===a.buffer)return false;
        var w=a.with({valueOf:function(){log.push("index");return -1;}},{valueOf:function(){log.push("value");return 42;}});
        if(w[2]!==42||a[2]!==3||log.join(",")!=="index,value")return false;
        var marker={},caught=false;
        try{a.with(999,{valueOf:function(){throw marker;}});}catch(e){caught=e===marker;}
        if(!caught)return false;
        var b=new BigInt64Array([1n,-2n]);if(b.toReversed()[0]!==-2n||b.with(0,3n)[0]!==3n)return false;
        var buf=new ArrayBuffer(4,{maxByteLength:8}),v=new Uint8Array(buf);
        v[0]=7;v[1]=8;
        var c=v.with(1,{valueOf:function(){buf.resize(2);return 9;}});
        if(c.length!==4||c[0]!==7||c[1]!==9||c[2]!==0)return false;
        caught=false;try{v.with(1,{valueOf:function(){buf.resize(0);return 1;}});}catch(e){caught=e instanceof RangeError;}
        return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
