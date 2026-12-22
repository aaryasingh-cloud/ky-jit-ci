function check(v){if(!v)throw new Error("Instant zone");}
const i=new Temporal.Instant(9007199254740993n);
const z=i.toZonedDateTimeISO("America/New_York");
check(z.epochNanoseconds===9007199254740993n);
check(z.calendarId==="iso8601");
check(z.timeZoneId==="America/New_York");
check(i.toZonedDateTimeISO("UtC").timeZoneId==="UTC");
check(i.toZonedDateTimeISO("+01:30").timeZoneId==="+01:30");
check(i.toZonedDateTimeISO(z).timeZoneId==="America/New_York");
let bad=false;try{i.toZonedDateTimeISO({toString(){throw new Error("must not coerce");}});}catch(e){bad=e instanceof TypeError;}check(bad);
print("AGENT4_INSTANT_ZONE_OK");
