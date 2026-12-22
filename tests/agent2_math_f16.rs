use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn f16round_shared_binary16_conversion(){
    let s=r#"
        return Math.f16round(1.00048828125)===1 &&
            Math.f16round(1.00146484375)===1.001953125 &&
            Math.f16round(65504)===65504 &&
            Math.f16round(65520)===Infinity &&
            Math.f16round(0.000000059604644775390625)===0.000000059604644775390625 &&
            1/Math.f16round(-0.0000000298023223876953125)===-Infinity &&
            1/Math.f16round(-0)===-Infinity &&
            Number.isNaN(Math.f16round(NaN));
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
