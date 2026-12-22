use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn buffer_method_coercion_and_live_validation(){
    let s=r#"
       var b=new ArrayBuffer(4,{maxByteLength:12}),log=[],marker={};
       b.resize({valueOf:function(){log.push("resize");return 8;}});
       if(b.byteLength!==8||log.join(",")!=="resize")return false;
       var c=b.transfer({valueOf:function(){log.push("transfer");return 6;}});
       if(!b.detached||c.byteLength!==6||log.join(",")!=="resize,transfer")return false;
       var f=new ArrayBuffer(4),caught=false;
       try{f.resize({valueOf:function(){throw marker;}});}catch(e){caught=e instanceof TypeError;}
       if(!caught)return false;
       caught=false;try{c.transfer({valueOf:function(){throw marker;}});}catch(e){caught=e===marker;}
       if(!caught||c.detached)return false;
       var d=c.transfer({valueOf:function(){return undefined;}});
       if(d.byteLength!==0||!c.detached)return false;
       var g=new SharedArrayBuffer(4,{maxByteLength:8});
       g.grow({valueOf:function(){return 7;}});
       return g.byteLength===7;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
