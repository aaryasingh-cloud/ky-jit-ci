use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn date_static_observable_coercion(){
 let s=r#"
   var log=[];
   var y={valueOf(){log.push("y");return 1970;}},m={valueOf(){log.push("m");return 0;}};
   if(Date.UTC(y,m)!==0||log.join("")!=="ym")return false;
   log=[];
   var p={toString(){log.push("s");return "1970-01-01T00:00:00.000Z";},valueOf(){log.push("v");return 1;}};
   if(Date.parse(p)!==0||log.join("")!=="s")return false;
   var caught=false;try{Date.UTC({[Symbol.toPrimitive](){throw "x";}});}catch(e){caught=e==="x";}
   if(!caught)return false;
   caught=false;try{Date.parse(Symbol());}catch(e){caught=e instanceof TypeError;}
   return caught;
 "#;
 assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
