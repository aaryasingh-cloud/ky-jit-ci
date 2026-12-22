function check(v){if(!v)throw new Error("Instant factory");}
const I=Temporal.Instant;
check(I.fromEpochMilliseconds(-217175010876).epochNanoseconds===-217175010876000000n);
check(I.fromEpochNanoseconds(9007199254740993n).epochNanoseconds===9007199254740993n);
check(I.fromEpochMilliseconds("0x10").epochNanoseconds===16000000n);
let log="";
check(I.fromEpochMilliseconds({[Symbol.toPrimitive](hint){log+=hint;return 12;}}).epochNanoseconds===12000000n && log==="number");
for(const x of [NaN,Infinity,1.5,8640000000000001]){
 let ok=false;try{I.fromEpochMilliseconds(x);}catch(e){ok=e instanceof RangeError;}check(ok);
}
let ok=false;try{I.fromEpochMilliseconds(1n);}catch(e){ok=e instanceof TypeError;}check(ok);
check(I.fromEpochNanoseconds.call(null,2n).epochNanoseconds===2n);
let d=Object.getOwnPropertyDescriptor(I,"fromEpochNanoseconds");
check(d.value===I.fromEpochNanoseconds && d.writable && !d.enumerable && d.configurable);
print("AGENT4_INSTANT_FACTORY_OK");
