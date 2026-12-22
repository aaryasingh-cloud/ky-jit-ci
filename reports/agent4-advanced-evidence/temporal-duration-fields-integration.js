function check(v){if(!v)throw new Error("Duration field conversion");}
const i=new Temporal.Instant(0n),D=Temporal.Duration;
const n=9007199254740990976;
check(i.add(D.from({nanoseconds:n})).epochNanoseconds===9007199254740990976n);
check(i.subtract({nanoseconds:n}).epochNanoseconds===-9007199254740990976n);
let calls=[];
const o=new Proxy({seconds:{valueOf(){calls.push("convert");return 1;}}},{get(t,k){calls.push(k);return t[k];}});
check(i.add(o).epochNanoseconds===1000000000n);
check(calls.join(",")==="days,hours,microseconds,milliseconds,minutes,months,nanoseconds,seconds,convert,weeks,years");
let count=0,ok=false;try{i.add({seconds:{valueOf(){count++;return Infinity;}}});}catch(e){ok=e instanceof RangeError;}check(count===1&&ok);
const d=new Temporal.Instant(18446744073709551616n).since(i,{largestUnit:"microseconds"});
check(d.microseconds===18446744073709552);
check(d.toString()==="PT18446744073.709552616S");
check(D.compare(d.add({microseconds:1}),d)===0);
print("AGENT4_DURATION_FIELDS_OK");
