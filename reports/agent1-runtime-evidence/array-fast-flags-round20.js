function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var a=[1,2];eq(a.length,2);eq(a[1],2);a.name=7;eq(a.name,7);eq(a.length,2);delete a.name;eq(a.name,undefined);
a[1000000]=9;eq(a.length,1000001);eq(a[1000000],9);a.length=2;eq(a.length,2);eq(a[1000000],undefined);a.push(3);eq(a.length,3);eq(a[2],3);
var keep={x:12};a.keep=keep;a[1000000]=keep;
for(var i=0;i<100000;i++){var o={n:i};}
eq(a.keep,keep);eq(a[1000000],keep);eq(a.length,1000001);
var rev=Proxy.revocable(a,{});eq(rev.proxy.keep,keep);rev.revoke();
var caught=false;try{rev.proxy.keep;}catch(e){caught=e instanceof TypeError;}eq(caught,true);
print("PASS");
