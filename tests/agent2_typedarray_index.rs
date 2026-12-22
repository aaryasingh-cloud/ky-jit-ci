use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typedarray_numeric_keys_and_generic_callbacks(){
    let s=r#"
        var t=new Int32Array([1,0,42]);
        if(t["0"]!==1||t["2"]!==42||!(0 in t)||!("2" in t))return false;
        if("3" in t||"-0" in t||"-1" in t||"NaN" in t||"1.5" in t)return false;
        if(t["-0"]!==undefined||t["3"]!==undefined)return false;
        var a=Array.prototype.flatMap.call(t,function(v,i,o){if(o!==t)throw "receiver";return [v,i];});
        return a.join(",")==="1,0,0,1,42,2";
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
