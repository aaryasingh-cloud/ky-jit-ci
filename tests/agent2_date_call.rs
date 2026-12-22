use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn date_called_as_function_ignores_arguments(){
    let s=r#"
      let called=false,evil={valueOf(){called=true;throw Error('bad');},toString(){called=true;throw Error('bad');}};
      const x=Date(evil),y=Date();
      return typeof x==='string'&&typeof y==='string'&&!called&&x.indexOf('GMT')>=0;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
