use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn from_arraylike_iterable_mapper_and_constructor(){
    let s=r#"
        var log=[], obj={0:5,length:3};
        Object.defineProperty(obj,"1",{get:function(){log.push("get");return 8;}});
        var ctx={};
        var a=Array.from(obj,function(v,i){"use strict";if(this!==ctx||arguments.length!==2)throw "mapper";log.push(i);return v;},ctx);
        if(a.length!==3||a[0]!==5||a[1]!==8||!(2 in a)||a[2]!==undefined||log.join(",")!=="0,get,1,2")return false;
        var b=Array.from([1,,3]);
        if(b.length!==3||!(1 in b)||b[1]!==undefined||b[2]!==3)return false;
        var iter={ [Symbol.iterator]:function(){var i=0;return {next:function(){return i<2?{value:++i,done:false}:{done:true};}};}};
        if(Array.from(iter,function(v,i){return v+i;}).join(",")!=="1,3")return false;
        var c=Array.from("A😀");if(c.length!==2||c[1]!=="😀")return false;
        var made;
        function C(n){made=this;this.initial=n;}
        var d=Array.from.call(C,{0:4,length:1});
        return d===made&&d.initial===1&&d[0]===4&&d.length===1;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
