use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn dataview_observable_coercion_and_detachment(){
    let s=r#"
      var b=new ArrayBuffer(8), d=new DataView(b), log=[], marker={};
      var off={valueOf:function(){log.push("offset");return 1;}};
      var val={valueOf:function(){log.push("value");return 258;}};
      d.setUint16(off,val,true);
      if(log.join(",")!=="offset,value"||d.getUint16(1,true)!==258)return false;
      log=[];var caught=false;
      try{d.setUint16({valueOf:function(){return -1;}},val);}catch(e){caught=e instanceof RangeError;}
      if(!caught||log.length!==0)return false;
      caught=false;
      try{d.setUint16(100,{valueOf:function(){throw marker;}});}catch(e){caught=e===marker;}
      if(!caught)return false;
      caught=false;try{d.getUint8({valueOf:function(){$262.detachArrayBuffer(b);return 0;}});}catch(e){caught=e instanceof TypeError;}
      if(!caught||!b.detached)return false;
      var s=new SharedArrayBuffer(4);caught=false;try{$262.detachArrayBuffer(s);}catch(e){caught=e instanceof TypeError;}
      return caught&&s.byteLength===4;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
