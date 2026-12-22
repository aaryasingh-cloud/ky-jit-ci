let total=0;
function failOnWrite(obj,key,val) {
 "use strict";
 try { obj[key]=val; return false; } catch(e) { return e instanceof TypeError; }
}
let a={n:1};
Object.defineProperty(a,"n",{value:1,writable:false,configurable:true});
if(failOnWrite(a,"n",99))total+=1;
if(a.n===1)total+=2;
let b={};
Object.preventExtensions(b);
if(failOnWrite(b,"new",8))total+=4;
if(b.new===undefined)total+=8;
let proxy=new Proxy({x:1},{set(t,k,v,r){total+=16;return false;}});
if(failOnWrite(proxy,"x",2))total+=32;
let c={};
Object.defineProperty(c,"value",{set(v){total+=v;},configurable:true});
c.value=3;if(c.value===undefined)total+=64;
let object={x:1};
Object.seal(object);
if(failOnWrite(object,"missing",3))total+=128;
object.x=4;
if(object.x===4)total+=256;
print(total);
