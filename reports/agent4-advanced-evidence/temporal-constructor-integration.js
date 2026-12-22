function check(v){if(!v)throw new Error("Temporal constructor");}
check(new Temporal.Duration().years===0);
check(new Temporal.PlainDate(2024,2,29).day===29);
check(new Temporal.PlainDate(...[2024,2,29]).day===29);
let original=Temporal.Duration;
let called=0;
Temporal.Duration=function(){called++; this.ok=true;};
check(new Temporal.Duration().ok && called===1);
Temporal.Duration=original;
let rejected=false;
try{Temporal.Now.plainDateISO(new Temporal.Duration());}catch(e){rejected=e instanceof TypeError;}
check(rejected);
print("AGENT4_TEMPORAL_CONSTRUCTOR_OK");
