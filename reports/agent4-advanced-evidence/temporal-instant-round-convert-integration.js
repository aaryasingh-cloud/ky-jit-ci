function check(v){if(!v)throw new Error("Instant round/convert");}
const I=Temporal.Instant,i=new I(1234567890n);
check(i.round({smallestUnit:"millisecond",roundingIncrement:2.9,roundingMode:"trunc"}).epochNanoseconds===1234000000n);
let log="";
check(i.round({get roundingIncrement(){log+="i";return {valueOf(){log+="v";return 1;}};},get roundingMode(){log+="m";return "trunc";},get smallestUnit(){log+="u";return "second";}}).epochNanoseconds===1000000000n);
check(log==="ivmu");
let marker={},same=false;try{i.round({get roundingMode(){throw marker;}});}catch(e){same=e===marker;}check(same);
let text="1970-01-01T00:00:00Z",calls="";
check(I.from({[Symbol.toPrimitive](h){calls+=h;return text;}}).epochNanoseconds===0n);
check(I.compare({toString(){calls+="a";return text;}},{toString(){calls+="b";return text;}})===0);
check(new I(0n).equals({toString(){calls+="c";return text;}}));
check(calls==="stringabc");
for(const x of [1,null,undefined,true,1n,{toString(){return 5;}}]){
 let ok=false;try{I.from(x);}catch(e){ok=e instanceof TypeError;}check(ok);
}
check(I.from(new I(9n).toZonedDateTimeISO("UTC")).epochNanoseconds===9n);
print("AGENT4_INSTANT_ROUND_CONVERT_OK");
