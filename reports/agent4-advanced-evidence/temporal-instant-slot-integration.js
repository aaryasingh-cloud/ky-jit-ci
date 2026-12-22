function check(v){if(!v)throw new Error("epoch slot");}
const I=Temporal.Instant, z=new Temporal.ZonedDateTime(1000000000987654321n,"UTC");
let called=0;
Object.defineProperty(z,"toString",{get(){called++;throw new Error("must not read");}});
const i=I.from(z);
check(i.epochNanoseconds===1000000000987654321n);
check(i.equals(z)&&I.compare(i,z)===0&&called===0);
i.extra=7;
check(i.round({smallestUnit:"second",roundingMode:"trunc"}).epochNanoseconds===1000000000000000000n);
let failed=false;try{I.prototype.round.call({__jxTemporalEpochNanoseconds:"0"},"second");}catch(e){failed=e instanceof TypeError;}check(failed);
print("AGENT4_EPOCH_SLOTS_OK");
