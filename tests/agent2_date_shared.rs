use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn canonical_date_calendar_and_parse(){
    let s=r#"
      if(Date.UTC(1970)!==0||Date.UTC()===Date.UTC())return false;
      if(Date.UTC(99,0,1)!==915148800000)return false;
      if(Date.parse("1970-01-01T00:00:00.000Z")!==0)return false;
      if(Date.parse("Thu, 01 Jan 1970 00:00:00 GMT")!==0)return false;
      var d=new Date(Date.UTC(2000,1,29));
      if(d.toISOString()!=="2000-02-29T00:00:00.000Z")return false;
      if(d.setUTCFullYear(2001)!==983404800000||d.getUTCMonth()!==2||d.getUTCDate()!==1)return false;
      if(new Date(d).getTime()!==d.getTime())return false;
      var bad=new Date(NaN);
      if(bad.setUTCMonth(3)===bad.getTime())return false;
      return new Date(-1).toISOString()==="1969-12-31T23:59:59.999Z";
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
