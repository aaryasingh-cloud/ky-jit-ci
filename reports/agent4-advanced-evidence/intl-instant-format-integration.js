function check(v){if(!v)throw new Error("Intl Instant formatting");}
const i=new Temporal.Instant(957270896987650000n);
const a=i.toLocaleString("en-US",{dateStyle:"short",timeZone:"UTC"});
const b=i.toLocaleString("en-GB",{dateStyle:"short",timeZone:"UTC"});
check(typeof a==="string"&&typeof b==="string"&&a!==b);
let log="";
const locales={get length(){log+="l";return 2;},get 0(){log+="a";return {toString(){log+="s";return "en-GB";}};},get 1(){log+="b";return "en-US";}};
const o={get localeMatcher(){log+="m";return "lookup";},get timeZone(){log+="z";return "UTC";},get dateStyle(){log+="d";return "short";}};
check(i.toLocaleString(locales,o)===b&&log==="lasbmzd");
let marker={},same=false;try{i.toLocaleString("en",{get timeZone(){throw marker;}});}catch(e){same=e===marker;}check(same);
let caught=false;try{i.toLocaleString("en",{dateStyle:"short",year:"numeric"});}catch(e){caught=e instanceof TypeError;}check(caught);
print("AGENT4_INTL_INSTANT_FORMAT_OK",a,b);
