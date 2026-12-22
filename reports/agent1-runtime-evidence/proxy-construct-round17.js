function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function typeError(f){var threw=false;try{f();}catch(e){threw=e instanceof TypeError;}eq(threw,true);}
var seen, p, h;
function F(x){this.x=x;seen=new.target;}
h={construct(t,a,n){eq(this,h);eq(t,F);eq(a[0],7);eq(n,p);return {x:8};}};
p=new Proxy(F,h);eq((new p(7)).x,8);
var q=new Proxy(F,{}),o=new q(4);eq(o.x,4);eq(seen,q);eq(Object.getPrototypeOf(o),F.prototype);
var G=function(){};o=Reflect.construct(q,[5],G);eq(o.x,5);eq(seen,G);eq(Object.getPrototypeOf(o),G.prototype);
var r=new Proxy(F,{get(t,k){return k==="prototype"?G.prototype:t[k];}});o=new r(6);eq(o.x,6);eq(seen,r);eq(Object.getPrototypeOf(o),G.prototype);
typeError(function(){new (new Proxy(F,{construct(){return 1;}}))();});
typeError(function(){new (new Proxy(()=>0,{construct(){return {};}}))();});
var rev=Proxy.revocable(F,{});rev.revoke();typeError(function(){new rev.proxy();});
var token={},caught=false;try{new (new Proxy(F,{get construct(){throw token;}}))();}catch(e){eq(e,token);caught=true;}eq(caught,true);
print("PASS");
