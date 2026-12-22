use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn fresh_results_dense_and_custom_species_observable(){
    let s=r#"
       var a=[];for(var i=0;i<20000;i++)a.push(i);
       var b=a.filter(function(x){return x%2===0;});
       var c=a.map(function(x){return x+1;});
       if(b.length!==10000||b[9999]!==19998||c.length!==20000||c[19999]!==20000)return false;
       var d=Object.getOwnPropertyDescriptor(b,"1");
       if(!d.configurable||!d.writable||!d.enumerable||d.value!==2)return false;
       var result;function S(){result=this;Object.defineProperty(this,"0",{value:17,configurable:false});}
       var x=[3];x.constructor={[Symbol.species]:S};
       var caught=false;try{x.map(function(v){return v;});}catch(e){caught=e instanceof TypeError;}
       return caught&&result[0]===17;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
