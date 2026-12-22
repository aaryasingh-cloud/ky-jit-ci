function check(x) { if (!x) throw new Error("Temporal.Now integration"); }
const n = Temporal.Now;
check(typeof n === "object");
check(Object.getPrototypeOf(n) === Object.prototype);
let d = Object.getOwnPropertyDescriptor(Temporal,"Now");
check(d.writable && !d.enumerable && d.configurable);
for (const k of ["instant","timeZoneId","plainDateISO","plainTimeISO","plainDateTimeISO","zonedDateTimeISO"]) {
  let p = Object.getOwnPropertyDescriptor(n,k);
  check(p.writable && !p.enumerable && p.configurable);
  check(typeof p.value === "function");
  check(p.value.length === 0);
}
check(typeof n.timeZoneId() === "string");
check(n.instant().epochNanoseconds > 0n);
check(n.plainDateISO("UTC").calendarId === "iso8601");
check(n.zonedDateTimeISO("UTC").timeZoneId === "UTC");
let rejected = false;
try { n.plainDateISO(null); } catch(e) { rejected = e instanceof TypeError; }
check(rejected);
print("AGENT4_NOW_INTEGRATION_OK");
