use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;
#[test]
fn instant_to_zoned_iso_shared_semantics(){
    let src=r#"
        const instant=new Temporal.Instant(0n);
        for(const [zone,expected] of [['UTC','UTC'],['+01:30','+01:30']]){
            const z=instant.toZonedDateTimeISO(zone);
            if(z.calendarId!=='iso8601'||z.timeZoneId!==expected||z.epochNanoseconds!==0n)return false;
        }
        const a=instant.toZonedDateTimeISO('UTC');
        if(instant.toZonedDateTimeISO(a).timeZoneId!=='UTC')return false;
        for(const v of [null,true,1,1n,Symbol(),{},new Temporal.Duration()]){
            let threw=false;try{instant.toZonedDateTimeISO(v);}catch(e){threw=e instanceof TypeError;}
            if(!threw)return false;
        }
        for(const zone of ['', '-12:12:59', '+15:59:00']){
            let threw=false;try{instant.toZonedDateTimeISO(zone);}catch(e){threw=e instanceof RangeError;}
            if(!threw)return false;
        }
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(),Value::Bool(true));
}
