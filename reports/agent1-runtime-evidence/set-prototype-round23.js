function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var target={},calls=[],child,marker={};
var handler={set(t,k,v,r){eq(this,handler);eq(t,target);eq(r,child);calls.push(k);
 if(k==="reject")return false;if(k==="boom")throw marker;
 return Reflect.defineProperty(r,k,{value:v,writable:true,configurable:true});}};
child=Object.create(new Proxy(new Proxy(target,handler),{}));
child.x=3;child[0]=4;eq(child.x,3);eq(child[0],4);
child.x=5;eq(child.x,5);
child.reject=1;eq(Object.prototype.hasOwnProperty.call(child,"reject"),false);
var caught=false;try{(function(){"use strict";child.reject=2;})();}catch(e){caught=e instanceof TypeError;}eq(caught,true);
caught=false;try{child.boom=1;}catch(e){eq(e,marker);caught=true;}eq(caught,true);
eq(calls.join(","),"x,0,reject,reject,boom");
print("PASS");
