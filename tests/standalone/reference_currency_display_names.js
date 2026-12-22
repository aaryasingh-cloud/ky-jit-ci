function eq(a,b){if(a!==b)throw Error("expected "+b+" got "+a);}
let en=new Intl.DisplayNames("en-US",{type:"currency",fallback:"none"});
eq(en.of("usd"),"US Dollar");eq(en.of("ZZZ"),undefined);
eq(new Intl.DisplayNames("fr",{type:"currency"}).of("USD"),"dollar des États-Unis");
eq(new Intl.DisplayNames("zh-TW",{type:"currency"}).of("USD"),"美元");
let ids=Intl.supportedValuesOf("currency");
eq(ids.length>150,true);eq(ids.includes("USD"),true);
eq(ids.join(","),ids.slice().sort().join(","));
for(let c of ids){eq(typeof en.of(c),"string");eq(new Intl.NumberFormat("en",{style:"currency",currency:c}).resolvedOptions().currency,c);}
print("REFERENCE_CURRENCY_DISPLAY_NAMES_OK");
