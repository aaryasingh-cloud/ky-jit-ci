function check(v){if(!v)throw new Error("Instant difference");}
const i=new Temporal.Instant(0n),j=new Temporal.Instant(1234567890n);
let log="";
const options={get largestUnit(){log+="l";return "second";},get roundingIncrement(){log+="i";return {valueOf(){log+="v";return 2.9;}};},get roundingMode(){log+="m";return "halfExpand";},get smallestUnit(){log+="s";return "millisecond";}};
const d=i.until({toString(){log+="t";return "1970-01-01T00:00:01.234567890Z";}},options);
check(log==="tlivms");check(d.seconds===1&&d.milliseconds===234);
check(j.since(i).seconds===1);
let error={},caught=false;try{i.until({toString(){throw error;}},{get largestUnit(){throw new Error("must not read");}});}catch(e){caught=e===error;}check(caught);
print("AGENT4_INSTANT_DIFFERENCE_OK");
