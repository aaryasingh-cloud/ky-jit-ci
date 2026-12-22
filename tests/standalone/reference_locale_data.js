function check(x,m){if(!x)throw Error(m)}
function eq(a,b){return JSON.stringify(a)===JSON.stringify(b)}
check(eq(new Intl.Locale("th").getCalendars(),new Intl.Locale("th-TH").getCalendars()),"likely calendar region");
check(new Intl.Locale("en-US-u-rg-thzzzz").getCalendars()[0]==="buddhist","override calendar region");
check(new Intl.Locale("fr-CA").getHourCycles()[0]==="h23","language hour cycle");
check(new Intl.Locale("en-CA").getHourCycles()[0]==="h12","region hour cycle");
check(new Intl.Locale("en-US-u-rg-gbzzzz").getHourCycles()[0]==="h23","hour region override");
check(new Intl.Locale("en-US").getTimeZones().includes("America/New_York"),"time zones");
check(new Intl.Locale("en").getTimeZones()===undefined,"no region");
check(new Intl.Locale("de").getCollations().includes("phonebk"),"collation metadata");
check(new Intl.Collator("de-u-co-phonebk",{collation:"pinyin"}).resolvedOptions().collation==="phonebk","unsupported collation option");
check(new Intl.Collator("en-u-kn-false",{numeric:true}).resolvedOptions().locale==="en","numeric locale resolution");
check(new Intl.Collator("en-u-kf-lower",{caseFirst:"upper"}).resolvedOptions().locale==="en","caseFirst locale resolution");
check(new Intl.Collator("en",{ignorePunctuation:false}).compare(""," ")===-1,"punctuation nonignorable");
print("REFERENCE_LOCALE_DATA_OK");
