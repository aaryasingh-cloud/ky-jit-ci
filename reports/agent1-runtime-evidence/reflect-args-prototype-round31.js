function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var source,log=[],marker={};
source=Object.create(new Proxy({length:2,0:5,1:7},{
 get(t,k,r){eq(r,source);log.push(k);return Reflect.get(t,k,r);}
}));
var recv={};
eq(Reflect.apply(function(a,b){eq(this,recv);return a+b;},recv,source),12);
eq(log.join(","),"length,0,1");
log=[];
function C(a,b){this.v=a+b;}
eq(Reflect.construct(C,source).v,12);eq(log.join(","),"length,0,1");
source=Object.create(new Proxy({length:2,0:5},{
 get(t,k,r){if(k==="1")throw marker;return Reflect.get(t,k,r);}
}));
var called=false,caught=false;try{Reflect.apply(function(){called=true;},null,source);}catch(e){eq(e,marker);caught=true;}eq(caught,true);eq(called,false);
print("PASS");
