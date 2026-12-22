function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var sym=Symbol("x");
function check(o,p){
 eq(o.valueOf(),p);
 o.extra=1;
 eq(o.valueOf(),p);
 Object.seal(o);eq(o.valueOf(),p);
 Object.freeze(o);eq(o.valueOf(),p);
 eq(Object.isFrozen(o),true);
}
check(new String("abc"),"abc");
check(new Number(4),4);
check(new Boolean(true),true);
check(Object(sym),sym);
print("PASS");
