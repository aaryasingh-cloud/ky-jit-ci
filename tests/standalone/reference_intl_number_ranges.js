function check(actual,expected){
 if(actual!==expected)throw Error("Expected "+expected+" got "+actual);
}
let nf=new Intl.NumberFormat("en-US");
check(nf.formatRange("987654321987654321","987654321987654322"),"987,654,321,987,654,321–987,654,321,987,654,322");
check(nf.formatRange(1,1),"~1");
let c=new Intl.NumberFormat("en-US",{style:"currency",currency:"USD",maximumFractionDigits:0});
check(c.formatRange(3,5),"$3 – $5");
check(c.formatRange(2.9,3.1),"~$3");
check(c.formatRangeToParts(3,5).map(x=>x.source).join(","),"startRange,startRange,shared,endRange,endRange");
check(new Intl.NumberFormat("zh-TW").format(NaN),"非數值");
check(new Intl.NumberFormat("en",{notation:"compact"}).formatToParts(1000000).some(p=>p.type==="compact"),true);
check(new Intl.NumberFormat("en",{style:"unit",unit:"kilometer-per-hour"}).format(987),"987 km/h");
check((88776655n).toLocaleString("de-DE",{maximumSignificantDigits:4}),"88.780.000");
check((12345).toLocaleString("en-US"),"12,345");
let reads=0;
try{nf.formatRange(NaN,{valueOf(){reads++;return 1;}})}catch(e){check(e instanceof RangeError,true);}
check(reads,1);
print("REFERENCE_INTL_NUMBER_RANGES_OK");
