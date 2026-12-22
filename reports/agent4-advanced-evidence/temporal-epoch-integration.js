function check(v){if(!v)throw new Error("Temporal epoch");}
for(const x of [undefined,null,42,Symbol()]){
 let caught=false;try{new Temporal.Instant(x);}catch(e){caught=e instanceof TypeError;}check(caught);
}
check(new Temporal.Instant("0x10").epochNanoseconds===16n);
check(new Temporal.Instant(true).epochNanoseconds===1n);
check(new Temporal.Instant(9007199254740993n).epochNanoseconds===9007199254740993n);
let log="";
let obj={[Symbol.toPrimitive](hint){log+=hint;return 17n;}};
check(new Temporal.Instant(obj).epochNanoseconds===17n && log==="number");
log="";
let other={valueOf(){log+="v";return {};},toString(){log+="s";return "19";}};
check(new Temporal.Instant(...[other]).epochNanoseconds===19n && log==="vs");
let thrown={};let same=false;try{new Temporal.Instant({valueOf(){throw thrown;}});}catch(e){same=e===thrown;}check(same);
check(new Temporal.Instant(2n,Symbol()).epochNanoseconds===2n);
print("AGENT4_EPOCH_OK");
