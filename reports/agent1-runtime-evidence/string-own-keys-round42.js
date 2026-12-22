function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
eq(Object.keys("abc").join(","),"0,1,2");
eq(Object.getOwnPropertyNames("").join(","),"length");
eq(Object.getOwnPropertyNames("a\uD83D\uDE00").join(","),"0,1,2,length");
eq(Object.keys("\uD800").join(","),"0");
eq(Object.getOwnPropertyNames("\uD800").join(","),"0,length");
eq(Object.keys(42).length,0);eq(Object.getOwnPropertyNames(true).length,0);
var caught=false;try{Object.keys(null);}catch(e){caught=e instanceof TypeError;}eq(caught,true);
print("PASS");
