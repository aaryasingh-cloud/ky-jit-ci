use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn search_comparison_and_live_indices(){
    let s=r#"
      var a=new Float64Array([NaN,-0,2,2]);
      if(!a.includes(NaN)||a.indexOf(NaN)!==-1||a.indexOf(0)!==1||a.lastIndexOf(2)!==3)return false;
      if(a.lastIndexOf(2,undefined)!==-1||a.lastIndexOf(2,-2)!==2||a.lastIndexOf(2,-5)!==-1||a.includes(2,Infinity))return false;
      var g=new BigInt64Array([1n,2n,1n]);
      if(g.indexOf(1n)!==0||g.lastIndexOf(1n)!==2||g.includes(1)||g.includes("1"))return false;
      var count=0;
      if(new Uint8Array(0).includes(1,{valueOf:function(){count++;return 0;}})||count!==0)return false;
      var b=new ArrayBuffer(4,{maxByteLength:8}), v=new Uint8Array(b);
      v[0]=7;v[3]=9;
      if(!v.includes(undefined,{valueOf:function(){b.resize(1);return 0;}})||v.indexOf(undefined)!==-1)return false;
      b.resize(4);
      var off={valueOf:function(){b.transfer();return 0;}};
      if(v.indexOf(7,off)!==-1)return false;
      return true;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
