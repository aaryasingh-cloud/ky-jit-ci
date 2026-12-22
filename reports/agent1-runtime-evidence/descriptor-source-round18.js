function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var o={},log=[],key={toString(){log.push("key");return "x";}};
var d={get enumerable(){log.push("e");return true;},get configurable(){log.push("c");return true;},get value(){log.push("v");return 7;},get writable(){log.push("w");return true;}};
eq(Object.defineProperty(o,key,d),o);eq(o.x,7);eq(log.join(","),"key,e,c,v,w");
log=[];var proxy=new Proxy({enumerable:true,configurable:true,value:8,writable:true},{
 has(t,k){log.push("h:"+k);return k in t;},
 get(t,k){log.push("g:"+k);return t[k];}
});
eq(Object.defineProperty(o,"y",proxy),o);eq(o.y,8);
eq(log.join(","),"h:enumerable,g:enumerable,h:configurable,g:configurable,h:value,g:value,h:writable,g:writable,h:get,h:set");
function source(){};source.value=9;eq(Object.defineProperty(o,"z",source),o);eq(o.z,9);
var token={},caught=false;try{Object.defineProperty(o,"r",new Proxy({}, {has(){throw token;}}));}catch(e){eq(e,token);caught=true;}eq(caught,true);eq("r" in o,false);
var target=new Proxy({}, {getOwnPropertyDescriptor(){return new Proxy({value:11,configurable:true},{});}});
eq(Reflect.getOwnPropertyDescriptor(target,"a").value,11);
print("PASS");
