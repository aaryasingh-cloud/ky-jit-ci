use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn concat_species_spreadability_and_holes(){
    let s=r#"
      var a=[1,,3], b=[4,,], log=[];
      var r=a.concat(b,7);
      if(r.length!==6||r[0]!==1||1 in r||r[2]!==3||r[3]!==4||4 in r||r[5]!==7)return false;
      var x={0:8,length:2};
      Object.defineProperty(x,Symbol.isConcatSpreadable,{get:function(){log.push("spread");return true;}});
      Object.defineProperty(x,"length",{get:function(){log.push("length");return {valueOf:function(){log.push("coerce");return 2;}};}});
      var c=[].concat(x);
      if(c.length!==2||c[0]!==8||1 in c||log.join(",")!=="spread,length,coerce")return false;
      var nested=[2];nested[Symbol.isConcatSpreadable]=false;
      if([].concat(nested)[0]!==nested)return false;
      var made;
      function S(n){if(n!==0)throw "length";made=this;}
      a.constructor={[Symbol.species]:S};
      var d=a.concat([5]);
      return d===made&&d.length===4&&d[0]===1&&!(1 in d)&&d[3]===5;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
