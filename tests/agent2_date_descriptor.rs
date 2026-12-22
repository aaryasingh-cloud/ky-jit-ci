use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn date_function_arity_own_prototype_attributes(){
    let s=r#"
      if(Date.length!==7)return false;
      const d=Object.getOwnPropertyDescriptor(Date,'prototype');
      if(!d||d.value!==Date.prototype||d.writable||d.enumerable||d.configurable)return false;
      if(!Date.hasOwnProperty('prototype')||Date.propertyIsEnumerable('prototype'))return false;
      if(delete Date.prototype!==false)return false;
      return Object.getOwnPropertyDescriptor(Date,'UTC').value===Date.UTC;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
