function eq(a,b){if(a!==b)throw Error("expected "+b+" got "+a);}
let d=new Date(Date.UTC(2020,0,1,12,2,3,456));
let f=new Intl.DateTimeFormat("en",{minute:"numeric",second:"numeric",fractionalSecondDigits:2,timeZone:"UTC"});
eq(f.format(d),"02:03.45");
eq(f.formatToParts(d).map(x=>x.type).join(","),"minute,literal,second,literal,fractionalSecond");
let noon=new Date(Date.UTC(2020,0,1,12));eq(new Intl.DateTimeFormat("en",{dayPeriod:"long",timeZone:"UTC"}).format(noon),"noon");
eq(new Intl.DateTimeFormat("en",{dayPeriod:"long",hour:"numeric",timeZone:"UTC"}).format(noon),"12 noon");
eq(new Intl.DisplayNames("en",{type:"calendar",fallback:"none"}).of("gregory"),"Gregorian Calendar");
eq(typeof new Intl.DisplayNames("fr",{type:"dateTimeField",fallback:"none"}).of("month"),"string");
eq(new Temporal.PlainTime(0,0).toLocaleString("en",{hourCycle:"h24"}).includes("24:00:00"),true);
print("REFERENCE_INTL_DATE_SUBSETS_OK");
