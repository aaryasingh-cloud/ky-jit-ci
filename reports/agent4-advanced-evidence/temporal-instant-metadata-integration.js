function check(v){if(!v)throw new Error("Instant metadata");}
const I=Temporal.Instant;
for(const f of [I.fromEpochMilliseconds,I.fromEpochNanoseconds,I.prototype.toZonedDateTimeISO]){
 check(Object.isExtensible(f));
 check(Object.prototype.toString.call(f)==="[object Function]");
 check(Object.getPrototypeOf(f)===Function.prototype);
 check(!f.hasOwnProperty("prototype"));
 check(f.prototype===undefined);
}
let called=false;
class Derived extends I {constructor(...args){called=true;super(...args);}}
check(Derived.fromEpochNanoseconds(17n).epochNanoseconds===17n);
check(Object.getPrototypeOf(Derived.fromEpochMilliseconds(3))===I.prototype);
check(!called);
class Further extends Derived {}
check(Further.fromEpochNanoseconds(19n).epochNanoseconds===19n);
print("AGENT4_INSTANT_METADATA_OK");
