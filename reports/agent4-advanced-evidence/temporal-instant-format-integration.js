function check(v){if(!v)throw new Error("Instant formatting");}
const i=new Temporal.Instant(1234567890n);
check(i.toString({fractionalSecondDigits:3})==="1970-01-01T00:00:01.234Z");
check(i.toString({fractionalSecondDigits:3,roundingMode:"halfExpand"})==="1970-01-01T00:00:01.235Z");
check(i.toString({timeZone:"+01:30",smallestUnit:"second"})==="1970-01-01T01:30:01+01:30");
let log="";
i.toString({get fractionalSecondDigits(){log+="f";return {toString(){log+="c";return "auto";}};},get roundingMode(){log+="r";return "trunc";},get smallestUnit(){log+="s";return "second";},get timeZone(){log+="t";return "UTC";}});
check(log==="fcrst");
let marker={},same=false;try{i.toString({get roundingMode(){throw marker;}});}catch(e){same=e===marker;}check(same);
print("AGENT4_INSTANT_FORMAT_OK");
