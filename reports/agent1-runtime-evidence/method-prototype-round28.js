function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var calls=[],child,marker={};
var target={m:function(x,y){eq(this,child);return x+y;}};
var handler={get:function(t,k,r){eq(this,handler);eq(r,child);calls.push(k);
 if(k==="boom")throw marker;
 return Reflect.get(t,k,r);}};
child=Object.create(new Proxy(new Proxy(target,handler),{}));
eq(child.m(2,3),5);eq(child.m(...[4,5]),9);eq(child["m"](1,2),3);
child.own=function(){eq(this,child);return 42;};eq(child.own(),42);
var caught=false;try{child.boom();}catch(e){eq(e,marker);caught=true;}eq(caught,true);
eq(calls.join(","),"m,m,m,boom");
print("PASS");
