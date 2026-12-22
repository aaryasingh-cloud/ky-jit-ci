let out = 0;
let a = {n:1};
if(a.n===1) out+=1;
let base = {p:2};
Object.setPrototypeOf(a,base);
if(a.p===2)out+=2;
Object.defineProperty(a,"q",{get(){out+=4;return 3;},configurable:true});
if(a.q===3)out+=8;
Object.defineProperty(a,"q",{get(){return 7;},configurable:true});
if(a.q===7)out+=16;
a.q=9;
if(a.q===7)out+=32;
let proxy = new Proxy({x:13},{
 get(t,k,r){out+=64;return Reflect.get(t,k,r);}
});
if(proxy.x===13)out+=128;
let obj=Object.create(null);
if(obj.z===undefined)out+=256;
let ar=[0,1,2];if(ar[1]===1)out+=512;
let t=new Int8Array(1);t[0]=127;if(t[0]===127)out+=1024;
let f=function(){}; if(typeof f.toString==="function")out+=2048;
class C{get v(){return 17;}};let c=new C(); if(c.v===17)out+=4096;
let key={toString(){out+=8192;return "n";}};if(a[key]===1)out+=16384;
print(out);
