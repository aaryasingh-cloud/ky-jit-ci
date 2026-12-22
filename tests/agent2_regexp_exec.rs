use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn regexp_exec_materializes_match(){
 let s=r#"
   var r=/^(a)(?<x>b)$/d,m=r.exec("ab");
   if(m[0]!=="ab"||m[1]!=="a"||m[2]!=="b"||m.index!==0||m.input!=="ab"||m.groups.x!=="b")return false;
   if(m.indices[0][0]!==0||m.indices[0][1]!==2||m.indices[2][0]!==1)return false;
   if(/x/.exec("a")!==null)return false;
   var g=/a/g;if(g.exec("ba").index!==1||g.lastIndex!==2||g.exec("ba")!==null||g.lastIndex!==0)return false;
   return true;
 "#;
 assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
