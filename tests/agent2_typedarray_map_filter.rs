use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn map_filter_species_order_and_conversion(){
    let s=r#"
      var a=new Uint8Array([1,2,3]),log=[],result;
      var ctor={};
      Object.defineProperty(ctor,Symbol.species,{get:function(){log.push("species");return function(n){result=new Uint16Array(n);return result;};}});
      a.constructor=ctor;
      var m=a.map(function(v,i){log.push("map"+i);return {valueOf:function(){log.push("value"+i);return v*100;}};});
      if(m!==result||m[2]!==300||log.join(",")!=="species,map0,value0,map1,value1,map2,value2")return false;
      log=[];
      var f=a.filter(function(v,i){log.push("filter"+i);return v>1;});
      if(f!==result||f.length!==2||f[0]!==2||f[1]!==3||log.join(",")!=="filter0,filter1,filter2,species")return false;
      var b=new BigInt64Array([1n,2n]);if(b.map(v=>v+1n)[1]!==3n)return false;
      var caught=false;a.constructor={[Symbol.species]:Array};try{a.map(v=>v);}catch(e){caught=e instanceof TypeError;}
      return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
