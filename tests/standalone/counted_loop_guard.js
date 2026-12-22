const out = typeof console === "object" ? s=>console.log(s) : print;
function check(ok,label){if(!ok)throw Error(label);}
{
 const m=new WeakMap(),keys=[];
 for(let i=0;i<160;i++){const k={i};m.set(k,{k,i});if(i%4===0)keys.push(k);}
 check(keys.length===40,"length");
 for(const k of keys){const v=m.get(k);check(v.k===k&&v.i===k.i,"identity");}
}
{
 const a=[];
 for(let i=200;i>=100;i--){const x={n:i};a.push(x);}
 check(a.length===101&&a[0].n===200&&a[100].n===100,"descending");
}
{
 const a=[]; let called=0;
 a.push=function(v){called++;return 99;};
 for(let i=0;i<100;i++){a.push({i});}
 check(called===100&&a.length===0,"overridden push");
}
{
 const m=new WeakMap();let called=0;
 m.set=function(k,v){called++;return this;};
 for(let i=0;i<100;i++){const k={i};m.set(k,i);}
 check(called===100,"overridden WeakMap set");
}
{
 const a=[];let called=0;
 Object.defineProperty(a,"push",{get(){called++;return Array.prototype.push;}});
 for(let i=0;i<100;i++){a.push(i);}
 check(called===100&&a.length===100,"getter");
}
{
 const a=[];let setter=0;
 Object.defineProperty(Array.prototype,"0",{configurable:true,set(v){setter=v;}});
 try{for(let i=0;i<100;i++){a.push(i+1);}}
 finally{delete Array.prototype[0];}
 check(setter===1&&a.length===100&&!Object.hasOwn(a,"0"),"inherited setter");
}
{
 const a=[];for(let i=0;i<100;i++){a.push(()=>i);}
 check(a[0]()===0&&a[99]()===99,"captured induction");
}
{
 const a=[];for(let i=0;i<100;i++){const x={i};if(i%2===0){}else{a.push(x);}}
 check(a.length===50&&a[0].i===1&&a[49].i===99,"empty branch");
}
{
 const a=[];let caught=false;
 try{for(let i=0;i<100;i++){a.push(k);const k=1;}}catch(e){caught=e instanceof ReferenceError;}
 check(caught&&a.length===0,"TDZ");
}
{
 const a=[1,2];let count=0;
 for(const v of a){count+=v;if(v===1)a.push(3);}
 check(count===6,"live iterator");
 const b=[1,2];const iter=b.values();const next=iter.next;
 check(next.call(iter).value===1&&next.call(iter).value===2&&next.call(iter).done,"direct iterator results");
}
{
 const a=[];for(let i=0;i<100;i++){a.push({v:i});}
 let writes=0,gets=0,sum=0;
 Object.defineProperty(a[30],"v",{get(){gets++;return 30;}});
 for(const x of a){writes+=1;sum+=x.v;}
 check(writes===100&&gets===1&&sum===4950,"guard replay");
}
{
 const a=[];for(let i=0;i<100;i++){a.push({v:i});}
 let writes=0,caught=false;
 try{for(const x of a){writes+=1;if(x.v===40)throw Error("stop");}}
 catch(e){caught=e.message==="stop";}
 check(caught&&writes===41,"abrupt replay");
}
out("COUNTED_LOOP_GUARDS_OK");
