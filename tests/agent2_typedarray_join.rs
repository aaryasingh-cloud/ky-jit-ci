use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typed_join_string_hint_and_live_elements(){
    let s=r#"
        var a=new Float64Array([1,-0,NaN,Infinity]);
        if(a.join()!=="1,0,NaN,Infinity")return false;
        var g=new BigInt64Array([1n,-2n]);
        if(g.join("|")!=="1|-2")return false;
        var log=[],sep={toString:function(){log.push("string");return "\uD800";},valueOf:function(){throw "wrong hint";}};
        var j=g.join(sep);
        if(j.length!==4||j.charCodeAt(1)!==55296||log.join(",")!=="string")return false;
        var b=new ArrayBuffer(3,{maxByteLength:8}),v=new Uint8Array(b);
        v[0]=7;v[1]=8;v[2]=9;
        var r=v.join({[Symbol.toPrimitive]:function(h){if(h!=="string")throw "wrong hint";b.resize(1);return ":";}});
        if(r!=="7::")return false;
        var caught=false;try{new Uint8Array(0).join(Symbol());}catch(e){caught=e instanceof TypeError;}
        return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
