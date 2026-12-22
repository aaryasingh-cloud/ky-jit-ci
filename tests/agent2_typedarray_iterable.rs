use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typedarray_iterables_collect_before_conversion_arraylike_interleaves(){
    let s=r#"
       var log=[], i=0;
       var src={ [Symbol.iterator]:function(){return {next:function(){
          log.push("next"+i);
          if(i===2)return {done:true};
          var v=++i;return {value:{valueOf:function(){log.push("convert"+v);return v;}},done:false};
       }};} };
       var a=new Uint8Array(src);
       if(a.length!==2||a[0]!==1||a[1]!==2||log.join(",")!=="next0,next1,next2,convert1,convert2")return false;
       log=[];
       var obj={length:{valueOf:function(){log.push("length");return 2;}}};
       Object.defineProperty(obj,"0",{get:function(){log.push("get0");return {valueOf:function(){log.push("convert0");return 260;}};}});
       Object.defineProperty(obj,"1",{get:function(){log.push("get1");return 7;}});
       var b=new Uint8Array(obj);
       if(b[0]!==4||b[1]!==7||log.join(",")!=="length,get0,convert0,get1")return false;
       var marker={}, caught=false;
       try{new Int32Array({length:1,0:{valueOf:function(){throw marker;}}});}catch(e){caught=e===marker;}
       if(!caught)return false;
       var c=new Int32Array([1,,3]);
       return c.length===3&&c[1]===0;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
