use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn wrapper_valueof_brand_and_array_callback_this(){
    let s=r#"
      if([1].map(function(){return this.valueOf();},false)[0]!==false)return false;
      if([1].map(function(){return this.valueOf();},101)[0]!==101)return false;
      if([1].map(function(){return this.valueOf();},"abc")[0]!=="abc")return false;
      if(Number.prototype.valueOf()!==0||Boolean.prototype.valueOf()!==false||String.prototype.valueOf()!=="")return false;
      var count=0;
      try{Number.prototype.valueOf.call({});}catch(e){if(e instanceof TypeError)count++;}
      try{Boolean.prototype.valueOf.call(1);}catch(e){if(e instanceof TypeError)count++;}
      try{String.prototype.valueOf.call(false);}catch(e){if(e instanceof TypeError)count++;}
      return count===3;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
