function eq(a,b){if(!Object.is(a,b))throw Error("expected "+b+" got "+a);}
eq(eval("(function(){if(0)return\n;else return true;})()"),true);
eq(eval("(function(){return\n;})()"),undefined);
let lone=String.fromCharCode(0xd800);
eq(eval("`"+lone+"`"),lone);
let raw=eval("(s=>s.raw[0])`"+lone+"`");eq(raw,lone);
eq(eval("`x"+lone+"${1}y`"),"x"+lone+"1y");
eq(/[\d-a-z]+/.exec("az1-3y")[0],"az1-3");
eq(Date.parse(new Date(1995).toString()),1000);
eq(Date.parse("Dec ((27) 26 (24)) 25 1995 1:30 PM UTC"),819898200000);
eq(Date.parse("Dec 25 1995 1:30 (PM)) UTC"),NaN);
eq(Date.parse("Dec 25 1995 1:30 PM GMT-0800"),819927000000);
eq(Date.parse("1/2/2000 12:34:56 GMT+0530"),946796696000);
print("REFERENCE_LEGACY_DATE_AND_ASI_OK");
