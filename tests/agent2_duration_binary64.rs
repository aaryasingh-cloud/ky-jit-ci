use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
#[test]
fn duration_uses_binary64_integer_slots_for_followup_operations(){
    let src=r#"
        let a=new Temporal.Instant(0n);
        let b=new Temporal.Instant(18446744073709551616n);
        for(let [op,sign] of [['until',1],['since',-1]]){
            let d=a[op](b,{largestUnit:'microseconds'});
            if(d.microseconds!==18446744073709552*sign)return false;
            if(d.toString()!==(sign===1?'PT18446744073.709552616S':'-PT18446744073.709552616S'))return false;
            if(Temporal.Duration.compare(d.add({microseconds:1}),d)!==0)return false;
        }
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(),Value::Bool(true));
}
