use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn regexp_test_uses_original_source(){
 let s=r#"
   var e=new RegExp("");if(e.source!=="(?:)"||!e.test(""))return false;
   var slash=new RegExp("/");if(slash.source!=="\\/"||!slash.test("/"))return false;
   var nl=new RegExp("\n");if(nl.source!=="\\n"||!nl.test("\n"))return false;
   var g=new RegExp("a","g");
   if(!g.test("ba")||g.lastIndex!==2||g.test("ba")||g.lastIndex!==0)return false;
   return true;
 "#;
 assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
