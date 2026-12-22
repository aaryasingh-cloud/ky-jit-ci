use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn numeric_prefix_primitive_semantics(){
    let s=r#"
        if(parseInt(12345678901234567890n)!==12345678901234567890) return false;
        if(parseFloat(123n)!==123 || parseInt("12\uD80034")!==12) return false;
        if(parseFloat("1.5\uD800e2")!==1.5) return false;
        var n=0;
        try{parseInt(Symbol());}catch(e){if(e instanceof TypeError)n++;}
        try{parseFloat(Symbol());}catch(e){if(e instanceof TypeError)n++;}
        try{parseInt("10",2n);}catch(e){if(e instanceof TypeError)n++;}
        try{parseInt("10",Symbol());}catch(e){if(e instanceof TypeError)n++;}
        return n===4 && 1/parseFloat("-0")===-Infinity;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
