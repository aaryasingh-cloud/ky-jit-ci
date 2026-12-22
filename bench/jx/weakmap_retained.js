const out = typeof console === "object" ? s=>console.log(s) : print;
const start = Date.now();
let checks=0;
const m=new WeakMap(), keys=[];
for(let i=0;i<10000;i++){const k={i};m.set(k,{k,i});if(i%10===0)keys.push(k);}
for(const k of keys){const v=m.get(k);if(v.k!==k||v.i!==k.i)throw Error("bad weak map lookup");checks+=2;}
out("WEAKMAP_COMPLETE checks="+checks+" ms="+(Date.now()-start));
