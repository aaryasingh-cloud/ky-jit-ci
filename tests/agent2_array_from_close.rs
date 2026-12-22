use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn from_iterator_close_preserves_original_throw(){
    let s=r#"
       var marker={}, other={}, log=[];
       var iter={next:function(){return {value:1,done:false};}};
       Object.defineProperty(iter,"return",{get:function(){log.push("get");return function(){log.push("close");throw other;};}});
       var src={ [Symbol.iterator]:function(){return iter;} };
       var caught=false;
       try{Array.from(src,function(){throw marker;});}catch(e){caught=e===marker;}
       if(!caught||log.join(",")!=="get,close")return false;
       log=[];
       function C(){Object.defineProperty(this,"0",{value:9,configurable:false});}
       caught=false;
       try{Array.from.call(C,src);}catch(e){caught=e instanceof TypeError;}
       if(!caught||log.join(",")!=="get,close")return false;
       log=[];
       iter.next=function(){throw marker;};
       caught=false;try{Array.from(src);}catch(e){caught=e===marker;}
       return caught&&log.length===0;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
