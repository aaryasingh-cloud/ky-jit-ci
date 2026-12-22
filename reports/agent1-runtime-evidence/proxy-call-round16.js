function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function typeError(f){var threw=false;try{f();}catch(e){threw=e instanceof TypeError;}eq(threw,true);}
function f(x,y){return this.v+x+y;}
var recv={v:10},p,h={apply(t,r,a){eq(this,h);eq(t,f);eq(r,recv);eq(a.length,2);return Reflect.apply(t,r,a)+1;}};
p=new Proxy(f,h);eq(typeof p,"function");eq(Reflect.apply(p,recv,[2,3]),16);
recv.m=p;eq(recv.m(2,3),16);
var plain=new Proxy(f,{});eq(Reflect.apply(plain,recv,[2,3]),15);
var noCall=new Proxy({},{apply(){return 7;}});eq(typeof noCall,"object");typeError(function(){noCall();});
var r=Proxy.revocable(f,{});eq(typeof r.proxy,"function");eq(Reflect.apply(r.proxy,recv,[2,3]),15);r.revoke();eq(typeof r.proxy,"function");typeError(function(){Reflect.apply(r.proxy,recv,[2,3]);});
var arr=Proxy.revocable([],{});eq(Array.isArray(arr.proxy),true);arr.revoke();typeError(function(){Array.isArray(arr.proxy);});
var obj=new Proxy({x:1},{});eq(Object.prototype.hasOwnProperty.call(obj,"x"),true);eq(Object.prototype.propertyIsEnumerable.call(obj,"x"),true);
print("PASS");
