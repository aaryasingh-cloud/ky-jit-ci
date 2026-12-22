use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn buffer_length_and_maximum_observable_order(){
    let s=r#"
        var log=[], marker={};
        var len={valueOf:function(){log.push("length");return 4;}};
        var options={get maxByteLength(){log.push("get");return {valueOf:function(){log.push("maximum");return 8;}};}};
        var b=new ArrayBuffer(len,options);
        if(log.join(",")!=="length,get,maximum"||b.byteLength!==4||b.maxByteLength!==8||!b.resizable)return false;
        var C=SharedArrayBuffer;
        var c=new C(len,options);
        if(c.byteLength!==4||c.maxByteLength!==8||!c.growable)return false;
        var d=new ArrayBuffer(0,{maxByteLength:{valueOf:function(){return undefined;}}});
        if(!d.resizable||d.maxByteLength!==0)return false;
        log=[];var caught=false;
        try{new ArrayBuffer({valueOf:function(){return -1;}},options);}catch(e){caught=e instanceof RangeError;}
        if(!caught||log.length!==0)return false;
        caught=false;
        try{new ArrayBuffer(1,{get maxByteLength(){throw marker;}});}catch(e){caught=e===marker;}
        return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
