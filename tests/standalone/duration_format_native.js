const out=typeof console==="object"?s=>console.log(s):print;
const df=new Intl.DurationFormat("en",{style:"digital",hoursDisplay:"auto"});
const cases=[[{minutes:1,seconds:2},"01:02"],[{days:1,minutes:1,seconds:2},"1 day, 01:02"],[{minutes:-1,seconds:-2},"-01:02"]];
for(const [d,v] of cases){
 const got=df.format(d), parts=df.formatToParts(d);
 if(got!==v||parts.map(x=>x.value).join("")!==got)throw Error("duration: "+got);
}
out("DURATION_NATIVE_OK");
