function check(actual, expected) {
  if (actual !== expected) throw Error("expected " + expected + ", got " + actual);
}
const d = new Intl.DurationFormat("en", {style:"digital"});
check(d.format({hours:12,minutes:34,seconds:1290,milliseconds:567}), "12:34:1290.567");
check(d.format({seconds:1001,nanoseconds:9007199254740991}), "0:00:9008200.254740991");
const long = new Intl.DurationFormat("en",{style:"long"});
check(long.format({seconds:0}), "");
check(long.format({hours:2}), "2 hours");
const p = long.formatToParts({hours:2});
check(p[1].unit,"hour");
check(p.map(x=>x.value).join(""),long.format({hours:2}));
let threw=false;
try {new Intl.NumberFormat("en",{useGrouping:1});} catch(e){threw=e instanceof RangeError;}
check(threw,true);
print("reference_duration_exact OK");
