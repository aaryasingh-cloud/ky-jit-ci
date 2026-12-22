use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn complete_encoding_family_shared_runtime(){
    let s=r#"
        var a=Uint8Array.fromHex("00aaff");
        if(a.toHex()!=="00aaff"||a.toBase64()!=="AKr/")return false;
        if(Uint8Array.fromBase64("AKr_",{alphabet:"base64url"}).toHex()!=="00aaff")return false;
        if(new Uint8Array([255]).toBase64({alphabet:"base64url",omitPadding:true})!=="_w")return false;
        var b=new Uint8Array(4),r=b.setFromBase64("AQIDBAUG");
        if(r.read!==4||r.written!==3||b.toHex()!=="01020300")return false;
        var caught=false;try{b.setFromHex("aaffzz00");}catch(e){caught=e instanceof SyntaxError;}
        if(!caught||b.toHex()!=="aaff0300")return false;
        var log=[],v=new Uint8Array(2);
        var d=v.setFromBase64("AAE=",{get alphabet(){log.push("a");return "base64";},get lastChunkHandling(){log.push("l");return "strict";}});
        return d.written===2&&v[1]===1&&log.join("")==="al";
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
