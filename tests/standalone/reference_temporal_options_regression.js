function check(v,m){if(!v)throw new Error(m);}
function throws(ctor,f,m){let ok=false;try{f()}catch(e){ok=e instanceof ctor;}check(ok,m);}
let p=new Temporal.PlainDate(2000,5,2);
check(p.withCalendar("T15:23:30").calendarId==="iso8601","calendar time syntax");
throws(RangeError,()=>p.withCalendar(""),"empty calendar identifier");
throws(RangeError,()=>Temporal.PlainDate.from({year:1500,month:1,day:1,calendar:"islamic"}),"unsupported unspecified islamic calendar");
let dt=new Temporal.PlainDateTime(2000,5,2);
check(dt.toZonedDateTime("UTC",()=>{}).epochNanoseconds===957225600000000000n,"callable options accepted");
let count=0;
check(dt.toZonedDateTime("UTC",{disambiguation:{toString(){count++;return "compatible";}}}).epochNanoseconds===957225600000000000n&&count===1,"disambiguation uses ToString once");
throws(RangeError,()=>dt.toZonedDateTime("UTC",{disambiguation:null}),"disambiguation invalid string");
throws(RangeError,()=>new Temporal.ZonedDateTime(0n,"1997-12-04T12:34[+01:00]"),"constructor takes zone identifier only");
let ym=new Temporal.PlainYearMonth(2005,2);
check(ym.toPlainDate({day:{valueOf(){return 17.8;}}}).day===17,"coerced day");
throws(TypeError,()=>ym.toPlainDate({}),"missing day");
throws(RangeError,()=>ym.toPlainDate({day:Infinity}),"infinite day");
let md=new Temporal.PlainMonthDay(5,2);
check(md.toPlainDate({year:{valueOf(){return 2000.7;}}}).year===2000,"coerced year");
throws(TypeError,()=>md.toPlainDate({}),"missing year");
let d=new Temporal.Duration(0,0,0,0,1);
throws(RangeError,()=>d.round({}),"round requires a unit");
throws(RangeError,()=>d.total(()=>{}),"callable total options missing unit");
check(d.toLocaleString("en")===new Intl.DurationFormat("en").format(d),"native duration locale formatting");
print("REFERENCE_TEMPORAL_OPTIONS_OK");
