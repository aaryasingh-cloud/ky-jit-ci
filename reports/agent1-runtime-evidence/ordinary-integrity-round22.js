function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function check(o){
 o.extra=4;eq(Object.seal(o),o);eq(Object.isSealed(o),true);
 eq(Object.isExtensible(o),false);eq(Object.getOwnPropertyDescriptor(o,"extra").configurable,false);
 o.extra=5;eq(o.extra,5);eq(Object.isFrozen(o),false);
 eq(Object.freeze(o),o);eq(Object.isFrozen(o),true);eq(Object.getOwnPropertyDescriptor(o,"extra").writable,false);
 o.extra=6;eq(o.extra,5);
}
var f=function(x){return x+1;};check(f);eq(f(2),3);eq(f.length,1);
var s=new String("abc");check(s);eq(s[0],"a");eq(s.length,3);
check(new Number(4));check(new Boolean(true));check(Object(Symbol("x")));
print("PASS");
