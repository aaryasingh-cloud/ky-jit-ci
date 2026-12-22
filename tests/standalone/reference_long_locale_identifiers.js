function eq(a,b){if(!Object.is(a,b))throw Error("expected "+String(b)+" got "+String(a));}
let a=new Intl.Locale("AbCdEfGh-Latn-us-u-nu-arab");
eq(a.toString(),"abcdefgh-Latn-US-u-nu-arab");eq(a.language,"abcdefgh");eq(a.baseName,"abcdefgh-Latn-US");
eq(a.getNumberingSystems().join(","),"arab");eq(a.getTextInfo().direction,"ltr");
let b=new Intl.Locale("abcde");eq(b.maximize().script,undefined);eq(b.getTextInfo().direction,undefined);eq(b.getNumberingSystems().join(","),"latn");eq(b.getCollations().join(","),"emoji,eor");
eq(new Intl.Locale("abcdefgh-Arab").getTextInfo().direction,"rtl");
eq(new Intl.Locale("abcdefgh-Zzzz").getTextInfo().direction,undefined);
eq(new Intl.Locale("en-US",{language:"ABCDEF",calendar:"buddhist"}).toString(),"abcdef-US-u-ca-buddhist");
eq(new Intl.Locale("abcdefgh-Arab",{language:"fr"}).toString(),"fr-Arab");
eq(Intl.getCanonicalLocales(["ABCDEFGH","abcdefgh","en-US"]).join(","),"abcdefgh,en-US");
eq(Intl.NumberFormat.supportedLocalesOf(["abcdefgh"]).length,0);
let bad=false;try{new Intl.Locale("abcdefgh-!")}catch(e){bad=e instanceof RangeError;}eq(bad,true);
print("REFERENCE_LONG_LOCALE_IDENTIFIERS_OK");
