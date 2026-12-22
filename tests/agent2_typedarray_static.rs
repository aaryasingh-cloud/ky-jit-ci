use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn static_typed_constructors_and_observable_order(){
    let s=r#"
      var a=Uint8Array.of(1,256,259);
      if(a.length!==3||a[1]!==0||a[2]!==3)return false;
      if(Uint8Array.from!==Int16Array.from||Uint8Array.of!==Int16Array.of)return false;
      var log=[],ctx={x:10};
      var src={get length(){log.push("length");return 2;},get 0(){log.push("get0");return 1;},get 1(){log.push("get1");return 2;}};
      function C(n){log.push("ctor"+n);return new Uint16Array(n);}
      var out=Uint8Array.from.call(C,src,function(v,i){log.push("map"+i);return {valueOf:()=>{log.push("value"+i);return this.x+v;}};},ctx);
      if(!(out instanceof Uint16Array)||out[0]!==11||out[1]!==12||log.join(",")!=="length,ctor2,get0,map0,value0,get1,map1,value1")return false;
      var g=BigInt64Array.from([1n,2n],x=>x+1n);
      if(g[0]!==2n||g[1]!==3n)return false;
      var b=Uint8Array.from("123",x=>+x);
      if(b.length!==3||b[2]!==3)return false;
      var caught=false;try{Uint8Array.of.call(function(){return {};},1);}catch(e){caught=e instanceof TypeError;}
      return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
