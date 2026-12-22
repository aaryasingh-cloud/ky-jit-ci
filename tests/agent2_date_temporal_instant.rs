use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn date_to_temporal_instant_preserves_nanosecond_limits(){
    let script=r#"
        for (let t of [0,123456789,-123456789,-8640000000000000,8640000000000000]) {
            let expected=BigInt(t)*1000000n;
            if(new Date(t).toTemporalInstant().epochNanoseconds!==expected)return false;
        }
        let e=false;try{new Date(NaN).toTemporalInstant();}catch(x){e=x instanceof RangeError;}
        return e;
    "#;
    assert_eq!(run_source(script).unwrap(),Value::Bool(true));
}
