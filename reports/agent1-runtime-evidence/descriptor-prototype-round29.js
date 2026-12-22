function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var log=[],source,target={},marker={};
var p=new Proxy({value:9,writable:true},{
 has(t,k){log.push("h:"+k);return Reflect.has(t,k);},
 get(t,k,r){eq(r,source);log.push("g:"+k);return Reflect.get(t,k,r);}
});
source=Object.create(p);
Object.defineProperty(target,"x",source);
eq(target.x,9);target.x=10;eq(target.x,10);
eq(log.join(","),"h:enumerable,h:configurable,h:value,g:value,h:writable,g:writable,h:get,h:set");
source=Object.create(new Proxy({},{
 has(t,k){if(k==="value")throw marker;return false;}
}));
var caught=false;try{Reflect.defineProperty(target,"y",source);}catch(e){eq(e,marker);caught=true;}
eq(caught,true);eq(Object.prototype.hasOwnProperty.call(target,"y"),false);
print("PASS");
