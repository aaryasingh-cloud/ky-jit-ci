use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn date_constructor_observable_coercion(){
 let s=r#"
   var log=[];
   var a={valueOf(){log.push("v");return 2000;},toString(){log.push("s");return "bad";}};
   var b={valueOf(){log.push("v2");return 0;}};
   var d=new Date(a,b,1);
   if(log.join(",")!=="v,v2"||d.getUTCFullYear()!==2000)return false;
   log=[];
   var one={ [Symbol.toPrimitive](hint){log.push(hint);return "1970-01-01T00:00:00.000Z";} };
   if(new Date(one).getTime()!==0||log.join(",")!=="default")return false;
   var d0=new Date(1234);if(new Date(d0).getTime()!==1234)return false;
   var caught=false;try{new Date({[Symbol.toPrimitive](){return {};}});}catch(e){caught=e instanceof TypeError;}
   return caught;
 "#;
 assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
